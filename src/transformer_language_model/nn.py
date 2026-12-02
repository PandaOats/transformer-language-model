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
