import torch
import torch.nn.functional as F

from transformer_language_model.nn import (
    Embedding, Linear, MultiHeadSelfAttention, RMSNorm, RoPE, SwiGLU, TransformerBlock,
    TransformerLM, cross_entropy,
    softmax, scaled_dot_product_attention,
)


def test_linear():
    layer = Linear(8, 16)
    x = torch.randn(2, 5, 8)
    assert layer.weight.shape == (16, 8)
    torch.testing.assert_close(layer(x), F.linear(x, layer.weight))


def test_embedding():
    emb = Embedding(10, 4)
    ids = torch.tensor([[1, 2], [3, 1]])
    assert emb(ids).shape == (2, 2, 4)
    torch.testing.assert_close(emb(ids), F.embedding(ids, emb.weight))


def test_rmsnorm():
    norm = RMSNorm(8)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)  # non-ones so the gain is actually tested
    x = torch.randn(2, 5, 8)
    torch.testing.assert_close(norm(x), F.rms_norm(x, (8,), norm.weight, 1e-5))


def test_rmsnorm_keeps_dtype():
    x = torch.randn(2, 5, 8, dtype=torch.float16)
    assert RMSNorm(8)(x).dtype == torch.float16


def test_swiglu():
    ff = SwiGLU(8, 16)
    x = torch.randn(2, 5, 8)
    expected = F.linear(F.silu(F.linear(x, ff.w1.weight)) * F.linear(x, ff.w3.weight), ff.w2.weight)
    assert ff(x).shape == (2, 5, 8)
    torch.testing.assert_close(ff(x), expected)


def test_softmax():
    x = torch.randn(2, 5, 7)
    for dim in (0, 1, -1):
        torch.testing.assert_close(softmax(x, dim), torch.softmax(x, dim))
    # big values must not overflow to nan
    big = x + 1000
    assert not softmax(big, -1).isnan().any()
    torch.testing.assert_close(softmax(big, -1), torch.softmax(big, -1))


def test_attention():
    Q, K, V = (torch.randn(2, 4, 8) for _ in range(3))
    mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))  # causal: no peeking ahead
    for m in (None, mask):
        expected = F.scaled_dot_product_attention(Q, K, V, attn_mask=m)
        torch.testing.assert_close(scaled_dot_product_attention(Q, K, V, m), expected)


def test_rope():
    rope = RoPE(theta=10000, d_k=8, max_seq_len=16)
    x = torch.randn(2, 5, 8)
    pos = torch.arange(5)

    # reference: treat each pair as a complex number and multiply by e^(i * angle)
    angles = pos[:, None] / 10000 ** (torch.arange(4) * 2 / 8)
    pairs = torch.view_as_complex(x.reshape(2, 5, 4, 2))
    expected = torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(-2)
    torch.testing.assert_close(rope(x, pos), expected)

    # q·k only depends on how far apart the positions are
    q, k = torch.randn(8), torch.randn(8)
    def score(i, j):
        return rope(q, torch.tensor(i)) @ rope(k, torch.tensor(j))
    torch.testing.assert_close(score(3, 1), score(10, 8))


def _reference_mha(mha, x, rope=None):
    # same weights, but torch's built-in causal attention does the work
    def split(t):
        return t.view(2, 6, 4, 4).transpose(1, 2)
    q, k, v = (split(F.linear(x, p.weight)) for p in (mha.q_proj, mha.k_proj, mha.v_proj))
    if rope is not None:
        pos = torch.arange(6)
        q, k = rope(q, pos), rope(k, pos)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return F.linear(out.transpose(1, 2).reshape(2, 6, 16), mha.output_proj.weight)


def test_mha_no_rope():
    mha = MultiHeadSelfAttention(d_model=16, num_heads=4)
    x = torch.randn(2, 6, 16)
    torch.testing.assert_close(mha(x), _reference_mha(mha, x))


def test_mha_with_rope():
    mha = MultiHeadSelfAttention(d_model=16, num_heads=4, max_seq_len=32, theta=10000)
    x = torch.randn(2, 6, 16)
    torch.testing.assert_close(mha(x), _reference_mha(mha, x, rope=mha.rope))
    # per-batch positions, shape (batch, seq), give the same answer
    pos = torch.arange(6).expand(2, 6)
    torch.testing.assert_close(mha(x, pos), mha(x))


def test_transformer_block():
    block = TransformerBlock(d_model=16, num_heads=4, d_ff=32, max_seq_len=32, theta=10000)
    with torch.no_grad():  # make the two norms different so mixing them up would fail
        block.attention_norm.weight.uniform_(0.5, 1.5)
        block.ff_norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(2, 6, 16)

    # pre-norm block, written out by hand from its own parts
    y = x + block.attention(block.attention_norm(x))
    expected = y + block.feed_forward(block.ff_norm(y))

    assert block(x).shape == x.shape
    torch.testing.assert_close(block(x), expected)


def test_transformer_lm():
    # TinyStories settings from the handout
    model = TransformerLM(vocab_size=10000, context_length=256, d_model=512, num_layers=4,
                          num_heads=16, d_ff=1344, rope_theta=10000)
    assert sum(p.numel() for p in model.parameters()) == 22_696_448

    ids = torch.randint(0, 10000, (2, 12))
    assert model(ids).shape == (2, 12, 10000)  # one score per vocab word, per position


def test_transformer_lm_is_causal():
    # changing a later token must not change the predictions for earlier positions
    model = TransformerLM(vocab_size=50, context_length=16, d_model=16, num_layers=2,
                          num_heads=4, d_ff=32, rope_theta=10000)
    ids = torch.randint(0, 50, (1, 8))
    changed = ids.clone()
    changed[0, -1] = (ids[0, -1] + 1) % 50
    torch.testing.assert_close(model(ids)[:, :-1], model(changed)[:, :-1])


def test_cross_entropy():
    logits = torch.randn(2, 5, 10)            # (batch, seq, vocab)
    targets = torch.randint(0, 10, (2, 5))    # correct token id at each position
    # torch wants (N, vocab) and (N,), so flatten batch and seq together
    expected = F.cross_entropy(logits.view(-1, 10), targets.view(-1))
    torch.testing.assert_close(cross_entropy(logits, targets), expected)

    # huge scores must not overflow to inf/nan
    big = logits * 1000
    expected = F.cross_entropy(big.view(-1, 10), targets.view(-1))
    torch.testing.assert_close(cross_entropy(big, targets), expected)
