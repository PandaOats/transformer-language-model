import torch
import torch.nn.functional as F

from transformer_language_model.nn import (
    Embedding, Linear, RMSNorm, SwiGLU, softmax, scaled_dot_product_attention,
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
    torch.testing.assert_close(softmax(x + 1000, -1), torch.softmax(x, -1))


def test_attention():
    Q, K, V = (torch.randn(2, 4, 8) for _ in range(3))
    mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))  # causal: no peeking ahead
    for m in (None, mask):
        expected = F.scaled_dot_product_attention(Q, K, V, attn_mask=m)
        torch.testing.assert_close(scaled_dot_product_attention(Q, K, V, m), expected)
