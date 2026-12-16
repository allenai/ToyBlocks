"""
File for building torch neural networks from configs
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from dacite import from_dict

if TYPE_CHECKING:
    from toyblocks.rl.models.types import NetworkConfig

ACTIVATIONS = dict(
    relu=nn.ReLU,
    gelu=nn.GELU,
    tanh=nn.Tanh,
    sigmoid=nn.Sigmoid,
    log_softmax=nn.LogSoftmax,
    elu=nn.ELU,
)


def activation_to_fn(activation: str | None) -> Callable | None:
    if activation is None:
        return None
    if activation in ACTIVATIONS:
        return ACTIVATIONS[activation]
    else:
        raise ValueError(
            f"{activation} is not handled as an activation. Handled activations are {list(ACTIVATIONS.keys())}"
        )


def build_network_from_cfg(
    config: NetworkConfig,
    sample_input: torch.Tensor,
    device: torch.device | None = None,
) -> tuple[nn.Module, torch.Tensor]:  # type: ignore
    """build any nn.Module from a sample input and a config. We check `config.type` to see what nn module to build. String type used to enable exporting to human readable config formats

    Returns the nn.Module as well as the sample output of the network
    """
    with torch.no_grad():
        if config.type == "mlp":
            from toyblocks.rl.models.mlp.mlp import MLP, MLPConfig

            config = from_dict(data_class=MLPConfig, data=asdict(config))
            config.arch_cfg.activation = activation_to_fn(config.arch_cfg.activation)  # type: ignore
            config.arch_cfg.output_activation = activation_to_fn(config.arch_cfg.output_activation)  # type: ignore
            net = MLP(config, sample_input, device=device)
        elif config.type == "xqc_mlp":
            from toyblocks.rl.models.mlp.xqc_mlp import XQCMLP, XQCMLPConfig

            config = from_dict(data_class=XQCMLPConfig, data=asdict(config))
            config.arch_cfg.activation = activation_to_fn(config.arch_cfg.activation)  # type: ignore
            net = XQCMLP(config, sample_input, device=device)
        elif config.type == "flashsac_mlp":
            from toyblocks.rl.models.mlp.flashsac_mlp import FlashSACMLP, FlashSACMLPConfig

            config = from_dict(data_class=FlashSACMLPConfig, data=asdict(config))
            config.arch_cfg.activation = activation_to_fn(config.arch_cfg.activation)  # type: ignore
            net = FlashSACMLP(config, sample_input, device=device)
        elif config.type == "rezero_mlp":
            from toyblocks.rl.models.mlp.rezero_mlp import ReZeroMLP, ReZeroMLPConfig

            config = from_dict(data_class=ReZeroMLPConfig, data=asdict(config))
            net = ReZeroMLP(config, sample_input, device=device)
        elif config.type == "d4pg_cnn":
            from toyblocks.rl.models.vision.d4pg_cnn import D4PGCNN, D4PGCNNConfig

            config = from_dict(data_class=D4PGCNNConfig, data=asdict(config))
            config.arch_cfg.activation = activation_to_fn(config.arch_cfg.activation)  # type: ignore
            net = D4PGCNN(config, sample_input, device=device)
        elif config.type == "resnet_encoder":
            from toyblocks.rl.models.vision.resnet_encoder import (
                ResNetEncoder,
                ResNetEncoderConfig,
            )

            config = from_dict(data_class=ResNetEncoderConfig, data=asdict(config))
            net = ResNetEncoder(config, sample_input, device=device)
        elif config.type == "dinov2_encoder":
            from toyblocks.rl.models.vision.dinov2_encoder import (
                Dinov2Encoder,
                Dinov2EncoderConfig,
            )

            config = from_dict(data_class=Dinov2EncoderConfig, data=asdict(config))
            net = Dinov2Encoder(config, sample_input, device=device)
        elif config.type == "clip_encoder":
            from toyblocks.rl.models.vision.clip_encoder import (
                ClipEncoder,
                ClipEncoderConfig,
            )

            config = from_dict(data_class=ClipEncoderConfig, data=asdict(config))
            net = ClipEncoder(config, sample_input, device=device)
        else:
            raise ValueError(f"{config.type} is not an available network type.")
    return net, net(sample_input)