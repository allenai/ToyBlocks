import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from toyblocks.rl.models.modules import DyT, swiglu
from toyblocks.rl.models.types import NetworkConfig


@dataclass
class ReZeroMLPArchConfig:
    n_blocks: int
    """number of ReZero residual blocks"""
    block_feature_dim: int
    """feature dimension used throughout the residual blocks"""
    block_expansion: int = 1
    """SwiGLU hidden expansion factor"""
    alpha_init: float = 0.0
    """initial value of each learned residual scale"""
    output_mode: Literal["activation", "linear"] = "activation"
    """return normalized block features or follow them with a linear projection"""
    output_features: int | None = None
    """output dimension when output_mode is linear"""
    layer_norm_eps: float = 1e-5
    """layer norm epsilon"""
    norm: Literal["layernorm", "dyt"] = "layernorm"
    """normalization used for the input norm and block norms"""

    def __post_init__(self):
        assert self.block_expansion > 0, "block_expansion must be positive"


@dataclass
class ReZeroMLPConfig(NetworkConfig):
    type = "rezero_mlp"
    arch_cfg: ReZeroMLPArchConfig


class UnitLinear(nn.Linear):
    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class UnitLayerNorm(nn.LayerNorm):
    @torch.no_grad()
    def normalize_parameters(self) -> None:
        feature_dim = self.weight.shape[-1]
        norm_factor = math.sqrt(feature_dim) * torch.rsqrt(
            (self.weight.square() + self.bias.square()).sum(dim=-1, keepdim=True) + 1e-8
        )
        self.weight.mul_(norm_factor)
        self.bias.mul_(norm_factor)


class UnitDyT(DyT):
    @torch.no_grad()
    def normalize_parameters(self) -> None:
        feature_dim = self.weight.shape[-1]
        norm_factor = math.sqrt(feature_dim) * torch.rsqrt(
            (self.weight.square() + self.bias.square()).sum(dim=-1, keepdim=True) + 1e-8
        )
        self.weight.mul_(norm_factor)
        self.bias.mul_(norm_factor)


class UnitRMSNorm(nn.RMSNorm):
    @torch.no_grad()
    def normalize_parameters(self) -> None:
        feature_dim = self.weight.shape[-1]
        norm_factor = math.sqrt(feature_dim) * torch.rsqrt(
            self.weight.square().sum(dim=-1, keepdim=True) + 1e-8
        )
        self.weight.mul_(norm_factor)


def _make_norm(
    norm: str, feature_dim: int, eps: float, device: torch.device | None = None
) -> nn.Module:
    if norm == "layernorm":
        return UnitLayerNorm(feature_dim, eps=eps, device=device)
    if norm == "dyt":
        return UnitDyT(feature_dim, device=device)
    raise ValueError(f"invalid norm: {norm!r}")


class ReZeroBlock(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        expansion: int,
        alpha_init: float,
        eps: float,
        norm: str = "layernorm",
        device: torch.device | None = None,
    ):
        super().__init__()
        expanded_dim = feature_dim * expansion
        self.w1 = UnitLinear(feature_dim, expanded_dim * 2, bias=False, device=device)
        self.norm1 = _make_norm(norm, expanded_dim * 2, eps, device=device)
        self.w2 = UnitLinear(expanded_dim, feature_dim * 2, bias=False, device=device)
        self.norm2 = _make_norm(norm, feature_dim * 2, eps, device=device)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), device=device))

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        del training
        residual = x
        x = swiglu(self.norm1(self.w1(x)))
        x = swiglu(self.norm2(self.w2(x)))
        return residual + self.alpha * x

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.w1.normalize_parameters()
        self.norm1.normalize_parameters()
        self.w2.normalize_parameters()
        self.norm2.normalize_parameters()


class ReZeroMLP(nn.Module):
    def __init__(
        self,
        config: ReZeroMLPConfig,
        sample_input: torch.Tensor,
        device: torch.device | None = None,
    ):
        super().__init__()
        assert sample_input.ndim == 2, "sample_input must have shape (batch_size, input_dim)"

        arch_cfg = config.arch_cfg
        assert arch_cfg.n_blocks > 0, "n_blocks must be positive"
        assert arch_cfg.block_feature_dim > 0, "block_feature_dim must be positive"
        assert arch_cfg.output_mode in ("activation", "linear"), "invalid output_mode"
        if arch_cfg.output_mode == "linear":
            assert arch_cfg.output_features is not None and arch_cfg.output_features > 0, (
                "invalid output_features"
            )

        self.input_norm = _make_norm(
            arch_cfg.norm, sample_input.shape[1], arch_cfg.layer_norm_eps, device=device
        )
        self.input_proj = UnitLinear(
            sample_input.shape[1], arch_cfg.block_feature_dim, bias=False, device=device
        )
        self.blocks = nn.ModuleList(
            ReZeroBlock(
                arch_cfg.block_feature_dim,
                arch_cfg.block_expansion,
                arch_cfg.alpha_init,
                arch_cfg.layer_norm_eps,
                norm=arch_cfg.norm,
                device=device,
            )
            for _ in range(arch_cfg.n_blocks)
        )
        self.post_norm = UnitRMSNorm(arch_cfg.block_feature_dim, eps=1e-6, device=device)
        self.output_linear = None
        if arch_cfg.output_mode == "linear":
            self.output_linear = UnitLinear(
                arch_cfg.block_feature_dim, arch_cfg.output_features, bias=True, device=device
            )

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        x = self.input_proj(self.input_norm(x))
        for block in self.blocks:
            x = block(x, training=training)
        x = self.post_norm(x)
        if self.output_linear is not None:
            x = self.output_linear(x)
        return x

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.input_norm.normalize_parameters()
        self.input_proj.normalize_parameters()
        for block in self.blocks:
            block.normalize_parameters()
        self.post_norm.normalize_parameters()
        if self.output_linear is not None:
            self.output_linear.normalize_parameters()