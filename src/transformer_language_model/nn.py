import byte_bpe_tokenizer
import torch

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