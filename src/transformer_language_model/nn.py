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
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        pass

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        return torch.empty()

def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    exps = torch.exp( torch.sub(x, x.max(dim=dim, keepdim=True).values) ) 

    total = torch.sum(exps, dim=dim, keepdim=True)

    return torch.div(exps, total)

def scaled_dot_product_attention(Q, K, V, mask=None) -> torch.Tensor:
    d_k = Q.shape[-1]
    # K transpose should only flip last 2 dimenions
    attention_pre_softmax = (Q @ K.transpose(-2, -1)) / (d_k ** 0.5)
    if mask is not None:
        for row, row_val in enumerate(mask):
            for col, col_val in enumerate(row_val):
                if not col_val:
                    attention_pre_softmax[..., row, col] = -float("INF")
    return softmax(attention_pre_softmax, dim=-1) @ V