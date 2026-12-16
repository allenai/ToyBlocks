import torch
import torch.nn as nn


class DyT(nn.Module):
    """Dynamic Tanh, a drop-in replacement for LayerNorm/RMSNorm (https://arxiv.org/abs/2503.10622).

    Computes ``weight * tanh(alpha * x) + bias`` with a learned scalar ``alpha`` and a
    per-channel affine over the last dimension.
    """

    def __init__(
        self,
        normalized_shape: int,
        alpha_init: float = 0.5,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), device=device))
        self.weight = nn.Parameter(torch.ones(normalized_shape, device=device))
        self.bias = nn.Parameter(torch.zeros(normalized_shape, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * torch.tanh(self.alpha * x) + self.bias