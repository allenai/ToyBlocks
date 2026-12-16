import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from toyblocks.rl.models.types import NetworkConfig


@dataclass
class XQCMLPArchConfig:
    n_blocks: int
    """number of residual blocks"""
    block_feature_dim: int
    """feature dimension used throughout the residual blocks"""
    block_layers: int = 2
    """num layers per block (min 2)"""
    output_mode: Literal["activation", "linear"] = "activation"
    """apply only the final activation or follow it with a linear projection"""
    output_features: int | None = None
    """output dimension when output_mode is linear"""
    activation: nn.Module | str = "relu"
    """activation within residual blocks and before the output"""
    residual_scaling: bool = True
    """scale residual branches by the inverse square root of the number of blocks"""
    pre_residual_activation: bool = False
    """apply activation before each residual addition instead of after it"""
    batch_norm_momentum: float = 0.001
    """FlashSAC batch norm momentum, equivalent to Flax momentum=0.99"""
    batch_norm_eps: float = 1e-5
    """batch norm epsilon"""

    def __post_init__(self):
        assert self.block_layers >= 2, "need at least two layers for block design"


@dataclass
class XQCMLPConfig(NetworkConfig):
    type = "xqc_mlp"
    arch_cfg: XQCMLPArchConfig


class UnitLinear(nn.Linear):
    @torch.no_grad()
    def normalize_parameters(self):
        self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class UnitBatchNorm(nn.BatchNorm1d):
    @torch.no_grad()
    def normalize_parameters(self):
        feature_dim = self.weight.shape[-1]
        norm_factor = math.sqrt(feature_dim) * torch.rsqrt(
            (self.weight.square() + self.bias.square()).sum(dim=-1, keepdim=True) + 1e-8
        )
        self.weight.mul_(norm_factor)
        self.bias.mul_(norm_factor)


class XQCBlock(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_layers: int,
        activation: type[nn.Module],
        momentum: float,
        eps: float,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.num_layers = num_layers
        assert self.num_layers >= 2
        self.layers = nn.ModuleList(
            UnitLinear(feature_dim, feature_dim, bias=False, device=device)
            for _ in range(self.num_layers)
        )
        self.norms = nn.ModuleList(
            UnitBatchNorm(feature_dim, momentum=momentum, eps=eps, device=device)
            for _ in range(self.num_layers)
        )
        self.activation = activation()

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        for i in range(self.num_layers - 1):
            x = self.layers[i](x)
            norm = self.norms[i]
            x = F.batch_norm(
                x,
                norm.running_mean,
                norm.running_var,
                norm.weight,
                norm.bias,
                training=training,
                momentum=self.momentum,
                eps=self.eps,
            )
            x = self.activation(x)

        x = self.layers[-1](x)
        norm = self.norms[-1]
        x = F.batch_norm(
            x,
            norm.running_mean,
            norm.running_var,
            norm.weight,
            norm.bias,
            training=training,
            momentum=self.momentum,
            eps=self.eps,
        )
        return x

    @torch.no_grad()
    def normalize_parameters(self):
        for layer in self.layers:
            layer.normalize_parameters()
        for norm in self.norms:
            norm.normalize_parameters()


class XQCMLP(nn.Module):
    def __init__(
        self, config: XQCMLPConfig, sample_input: torch.Tensor, device: torch.device | None = None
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
        self.input_proj = None
        if sample_input.shape[1] != arch_cfg.block_feature_dim:
            self.input_proj = UnitLinear(
                sample_input.shape[1], arch_cfg.block_feature_dim, bias=False, device=device
            )
        self.input_norm = UnitBatchNorm(
            arch_cfg.block_feature_dim, momentum=self.momentum, eps=self.eps, device=device
        )
        self.blocks = nn.ModuleList(
            XQCBlock(
                arch_cfg.block_feature_dim,
                arch_cfg.block_layers,
                arch_cfg.activation,
                self.momentum,
                self.eps,
                device=device,
            )
            for _ in range(arch_cfg.n_blocks)
        )
        self.residual_scale = (
            1.0 / math.sqrt(arch_cfg.n_blocks) if arch_cfg.residual_scaling else 1.0
        )
        self.pre_residual_activation = arch_cfg.pre_residual_activation
        self.activation = arch_cfg.activation()
        self.output_linear = None
        if arch_cfg.output_mode == "linear":
            self.output_linear = UnitLinear(
                arch_cfg.block_feature_dim, arch_cfg.output_features, bias=True, device=device
            )

    def forward(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        if self.input_proj is not None:
            x = self.input_proj(x)
        x = F.batch_norm(
            x,
            self.input_norm.running_mean,
            self.input_norm.running_var,
            self.input_norm.weight,
            self.input_norm.bias,
            training=training,
            momentum=self.momentum,
            eps=self.eps,
        )
        for block in self.blocks:
            residual = x
            x = block(x, training=training)
            if self.pre_residual_activation:
                x = self.activation(x)
            x = residual + self.residual_scale * x
            if not self.pre_residual_activation:
                x = self.activation(x)
        if self.output_linear is not None:
            x = self.output_linear(x)
        return x

    @torch.no_grad()
    def normalize_parameters(self):
        if self.input_proj is not None:
            self.input_proj.normalize_parameters()
        self.input_norm.normalize_parameters()
        for block in self.blocks:
            block.normalize_parameters()
        if self.output_linear is not None:
            self.output_linear.normalize_parameters()