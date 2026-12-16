import torch
import torch.nn as nn
import torch.nn.functional as F


def swiglu(x: torch.Tensor) -> torch.Tensor:
    """Apply a SwiGLU gate to a projection with two equal-sized halves."""
    gate, value = x.chunk(2, dim=-1)
    return F.silu(gate) * value


class SwiGLU(nn.Module):
    """Module wrapper around :func:`swiglu`; halves the last dimension."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swiglu(x)