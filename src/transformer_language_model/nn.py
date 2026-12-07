import torch
import math

class Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()

        self.weight = torch.nn.Parameter(
            torch.empty((out_features, in_features), device = device, dtype = dtype)
            )

        std = (2 / (in_features + out_features)) ** 0.5
        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3*std, b=3*std, generator=None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()

        self.weight = torch.nn.Parameter(
            torch.empty((num_embeddings, embedding_dim), device = device, dtype = dtype)
            )

        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=1, a=-3, b=3, generator=None)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()

        self.eps = eps
        self.weight = torch.nn.Parameter(
            torch.ones(d_model, device = device, dtype = dtype)
            )

        #self.RMS = lambda a: ((sum(a**2) / d_model) + self.eps) ** 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        result = ( x.pow(2).mean(dim=-1, keepdim=True) + self.eps ) ** 0.5      # RMS results
        result = x * self.weight / result

        return result.to(in_dtype)

def rounding_to_n(x, n) -> int:
    negative = False
    if x < 0:
        negative = True
        x *= -1

    decimal, integer = math.modf(x / n)
    if decimal >= 0.5:
        integer += 1

    result = int(integer * n) # Should be an int even without casting?
    return -result if negative else result

def SiLU(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        #self.d_ff = rounding_to_n(8 * d_model / 3, 64)
        self.d_ff = d_ff

        self.w1 = Linear(d_model, self.d_ff, device=device, dtype=dtype)
        self.w3 = Linear(d_model, self.d_ff, device=device, dtype=dtype)

        self.w2 = Linear(self.d_ff, d_model, device=device, dtype=dtype)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(
            SiLU(self.w1(x)) * self.w3(x)
            )
class RoPE(torch.nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor
    
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        assert d_k % 2 == 0, "RoPE needs an even d_k"

        k = torch.arange(d_k // 2, device=device)
        speeds = 1 / theta ** (2 * k / d_k)
        positions = torch.arange(max_seq_len, device=device)
        angles = positions[:, None] * speeds

        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]

        x1 = x[..., 0::2]
        x2 = x[..., 1::2]

        new1 = x1 * cos - x2 * sin
        new2 = x1 * sin + x2 * cos

        return torch.stack([new1, new2], dim=-1).flatten(-2)

def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    exps = torch.exp( torch.sub(x, x.max(dim=dim, keepdim=True).values) ) 

    total = torch.sum(exps, dim=dim, keepdim=True)

    return torch.div(exps, total)

def scaled_dot_product_attention(Q, K, V, mask=None) -> torch.Tensor:
    d_k = Q.shape[-1]
    # K transpose should only flip last 2 dimenions
    attention_pre_softmax = (Q @ K.transpose(-2, -1)) / (d_k ** 0.5)
    if mask is not None:
        attention_pre_softmax = attention_pre_softmax.masked_fill(~mask, -float("INF"))

    return softmax(attention_pre_softmax, dim=-1) @ V

class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int | None = None,
                 theta: float | None = None, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must split evenly into heads"

        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        self.rope = None
        if theta is not None:
            assert max_seq_len is not None, "RoPE needs max_seq_len"
            self.rope = RoPE(theta, self.d_k, max_seq_len, device=device)

    def split_heads(self, t: torch.Tensor) -> torch.Tensor:
        return t.view(*t.shape[:-1], self.num_heads, self.d_k).transpose(-3, -2)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.shape[-2]

        Q = self.split_heads(self.q_proj(x))
        K = self.split_heads(self.k_proj(x))
        V = self.split_heads(self.v_proj(x))

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)

            positions = token_positions[..., None, :]
            Q = self.rope(Q, positions)
            K = self.rope(K, positions)

        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        out = scaled_dot_product_attention(Q, K, V, mask)

        out = out.transpose(-3, -2).reshape(x.shape)
        return self.output_proj(out)

class TransformerBlock(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta, device=None, dtype=None):
        super().__init__()
        self.attention_norm = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.ff_norm = RMSNorm(d_model=d_model, device=device, dtype=dtype)

        self.attention = MultiHeadSelfAttention(d_model=d_model, num_heads = num_heads, max_seq_len=max_seq_len, 
                                                theta=theta, device=device, dtype=dtype)
        
        self.feed_forward = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(self, x, token_positions=None):
        attention_output = x + self.attention(self.attention_norm(x), token_positions)

        return attention_output + self.feed_forward(self.ff_norm(attention_output))

class TransformerLM(torch.nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers,
                 num_heads, d_ff, rope_theta, device=None, dtype=None):
        super().__init__()

        self.token_embedding = Embedding(num_embeddings=vocab_size, embedding_dim=d_model, device=device, dtype=dtype)

        self.transformer_blocks = torch.nn.ModuleList([TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, 
                                                   max_seq_len=context_length, theta=rope_theta, device=device, dtype=dtype) 
                                                   for _ in range(num_layers)])

        self.final_norm = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)


    def forward(self, token_ids):
        x = self.token_embedding(token_ids)
        for block in self.transformer_blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)

def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    shifted = logits - logits.max(dim=-1, keepdim=True).values

    log_sum_exp = shifted.exp().sum(dim=-1).log()
    target_logit = shifted.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    return (log_sum_exp - target_logit).mean()