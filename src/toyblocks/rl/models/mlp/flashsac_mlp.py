import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from toyblocks.rl.models.types import NetworkConfig


@dataclass
class FlashSACMLPArchConfig:
    n_blocks: int
    """number of residual blocks"""
    block_feature_dim: int
    """feature dimension used throughout the residual blocks"""
    block_expansion: int = 4
    """hidden expansion factor within each inverted residual block"""
    output_mode: Literal["activation", "linear"] = "activation"
    """apply only the final activation or follow it with a linear projection"""
    output_features: int | None = None
    """output dimension when output_mode is linear"""
    activation: nn.Module | str = "relu"
    """activation within residual blocks and before the output"""
    batch_norm_momentum: float = 0.01
    """batch norm running-stat update momentum"""
    batch_norm_eps: float = 1e-5
    """batch norm epsilon"""

    def __post_init__(self):
        assert self.block_expansion > 0, "block_expansion must be positive"


@dataclass
class FlashSACMLPConfig(NetworkConfig):
    type = "flashsac_mlp"
    arch_cfg: FlashSACMLPArchConfig


class UnitLinear(nn.Linear):
    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class UnitBatchNorm(nn.BatchNorm1d):
    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        return F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=training,
            momentum=self.momentum,
            eps=self.eps,
        )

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


class FlashSACBlock(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        expansion: int,
        activation: type[nn.Module],
        momentum: float,
        eps: float,
        device: torch.device | None = None,
    ):
        super().__init__()
        expanded_dim = feature_dim * expansion
        self.layers = nn.ModuleList(
            (
                UnitLinear(feature_dim, expanded_dim, bias=False, device=device),
                UnitLinear(expanded_dim, feature_dim, bias=False, device=device),
            )
        )
        self.norms = nn.ModuleList(
            (
                UnitBatchNorm(expanded_dim, momentum=momentum, eps=eps, device=device),
                UnitBatchNorm(feature_dim, momentum=momentum, eps=eps, device=device),
            )
        )
        self.activation = activation()

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        residual = x
        for layer, norm in zip(self.layers, self.norms, strict=True):
            x = layer(x)
            x = norm(x, training=training)
            x = self.activation(x)
        return residual + x

    @torch.no_grad()
    def normalize_parameters(self):
        for layer in self.layers:
            layer.normalize_parameters()
        for norm in self.norms:
            norm.normalize_parameters()


class FlashSACMLP(nn.Module):
    def __init__(
        self,
        config: FlashSACMLPConfig,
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

        self.momentum = arch_cfg.batch_norm_momentum
        self.eps = arch_cfg.batch_norm_eps
        self.input_norm = UnitBatchNorm(
            sample_input.shape[1], momentum=self.momentum, eps=self.eps, device=device
        )
        self.input_proj = UnitLinear(
            sample_input.shape[1], arch_cfg.block_feature_dim, bias=False, device=device
        )
        self.blocks = nn.ModuleList(
            FlashSACBlock(
                arch_cfg.block_feature_dim,
                arch_cfg.block_expansion,
                arch_cfg.activation,
                self.momentum,
                self.eps,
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
        x = self.input_norm(x, training=training)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x, training=training)
        x = self.post_norm(x)
        if self.output_linear is not None:
            x = self.output_linear(x)
        return x

    @torch.no_grad()
    def normalize_parameters(self):
        self.input_norm.normalize_parameters()
        self.input_proj.normalize_parameters()
        for block in self.blocks:
            block.normalize_parameters()
        self.post_norm.normalize_parameters()
        if self.output_linear is not None:
            self.output_linear.normalize_parameters()