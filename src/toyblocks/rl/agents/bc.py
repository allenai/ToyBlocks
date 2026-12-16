from dataclasses import dataclass, field

import gymnasium as gym
import torch
import torch.nn as nn

from toyblocks.rl.agents.sac import Identity
from toyblocks.rl.models.builder import build_network_from_cfg
from toyblocks.rl.models.common import weight_init
from toyblocks.rl.models.mlp.flashsac_mlp import UnitLinear as FlashSACUnitLinear
from toyblocks.rl.models.mlp.rezero_mlp import UnitLinear as ReZeroUnitLinear
from toyblocks.rl.models.mlp.xqc_mlp import UnitLinear as XQCUnitLinear
from toyblocks.rl.models.types import NetworkConfig


@dataclass
class BCNetworkConfig:
    shared_backbone: NetworkConfig | None = None
    """the backbone network. Data is first processed through this network before being passed to the actor network."""
    actor_input_proj: NetworkConfig | None = None
    """actor input proj"""
    actor: NetworkConfig = field(default_factory=NetworkConfig)
    """the actor network"""

    # TODO: recurrent needs an on policy history-aware buffer so we can update hidden states per sample
    recurrent: bool = False
    """if toggled, add an LSTM between the encoder and the actor network"""

    std: float | None = None
    """frozen std of gaussian noise added to actions when forward is called with sample=True
    (dagger rollouts); get_eval_action stays the deterministic mean. None disables. Not learned."""


class Agent(nn.Module):
    def __init__(
        self,
        config: BCNetworkConfig,
        sample_obs: torch.Tensor,
        sample_act: torch.Tensor,
        single_action_space: gym.spaces.Box,
        device=None,
    ):
        super().__init__()
        with torch.no_grad():
            nets = []
            if config.shared_backbone is not None:
                encoder, x = build_network_from_cfg(
                    config.shared_backbone, sample_obs, device=device
                )
            else:
                encoder = Identity()
                x = encoder(sample_obs)
            nets.append(encoder)

            self.lstm = None
            if config.recurrent:
                self.lstm = nn.LSTMCell(x.shape[1], 512, device=device)
                x = self.lstm(x)[0]

            if config.actor_input_proj:
                input_proj, x = build_network_from_cfg(config.actor_input_proj, x, device=device)
                nets.append(input_proj)

            actor_feature_net, x = build_network_from_cfg(config.actor, x, device=device)
            nets.append(actor_feature_net)

            if config.actor.type == "flashsac_mlp":
                self._normalize_heads = True
                actor_head = FlashSACUnitLinear(
                    x.shape[1], sample_act.shape[1], bias=True, device=device
                )
            elif config.actor.type == "rezero_mlp":
                self._normalize_heads = True
                actor_head = ReZeroUnitLinear(
                    x.shape[1], sample_act.shape[1], bias=True, device=device
                )
            elif config.actor.type in ("xqc_mlp", "xqc_mlp_old"):
                self._normalize_heads = True
                actor_head = XQCUnitLinear(
                    x.shape[1], sample_act.shape[1], bias=True, device=device
                )
            else:
                self._normalize_heads = False
                actor_head = nn.Linear(x.shape[1], sample_act.shape[1], bias=True, device=device)
            nets.append(actor_head)

            self.net = nn.Sequential(*nets)

        # frozen: a plain float, never a parameter, so it stays out of the optimizer/state_dict
        self.action_std: float | None = config.std

        self._eval_hidden = None

        # h, l = single_action_space.high, single_action_space.low  # noqa: E741
        # self.register_buffer(
        #     "action_scale", torch.tensor((h - l) / 2.0, dtype=torch.float32, device=device)
        # )
        # self.register_buffer(
        #     "action_bias", torch.tensor((h + l) / 2.0, dtype=torch.float32, device=device)
        # )

        self.apply(weight_init)
        self.normalize_parameters()

    def forward(
        self,
        obs,
        hidden=None,
        training: bool = False,
        return_frozen: bool = False,
        frozen_features: dict[str, torch.Tensor] | None = None,
        sample: bool = False,
    ):
        obs = self.net[0](
            obs, training=training, return_frozen=return_frozen, frozen_features=frozen_features
        )
        if return_frozen:
            obs, frozen = obs
        if self.lstm is not None:
            hidden = self.lstm(obs, hidden)
            obs = hidden[0]
        for net in self.net[1:-1]:
            obs = net(obs, training=training)
        mean = self.net[-1](obs)
        if sample and self.action_std is not None:
            mean = mean + torch.randn_like(mean) * self.action_std
        if self.lstm is not None:
            if return_frozen:
                return mean, hidden, frozen
            return mean, hidden
        if return_frozen:
            return mean, frozen
        return mean
        # return torch.tanh(mean) * self.action_scale + self.action_bias

    def get_eval_action(self, obs):
        if self.lstm is not None:
            action, self._eval_hidden = self(obs, self._eval_hidden, training=False)
            return action
        return self(obs, training=False)

    def reset(self, dones: torch.Tensor | None = None):
        if self.lstm is None or self._eval_hidden is None:
            return
        if dones is None:
            self._eval_hidden = None
        else:
            for hidden in self._eval_hidden:
                hidden[dones] = 0.0

    def force_adam(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        encoder = self.net[0]
        params.extend(encoder.force_adam())
        if self.lstm is not None:
            params.extend(self.lstm.parameters())
        return params

    @torch.no_grad()
    def normalize_parameters(self):
        pass
        # for net in self.net[:-1]:
        #     net.normalize_parameters()
        # if self._normalize_heads:
        #     self.net[-1].normalize_parameters()