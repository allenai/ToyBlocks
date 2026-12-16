import copy
import math
from dataclasses import dataclass, field

import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDictParams, from_modules

from toyblocks.rl.models.builder import build_network_from_cfg
from toyblocks.rl.models.common import weight_init
from toyblocks.rl.models.mlp.flashsac_mlp import UnitLinear as FlashSACUnitLinear
from toyblocks.rl.models.mlp.rezero_mlp import UnitLinear as ReZeroUnitLinear
from toyblocks.rl.models.mlp.xqc_mlp import UnitLinear as XQCUnitLinear
from toyblocks.rl.models.types import NetworkConfig


@dataclass
class SACNetworkConfig:
    shared_backbone: NetworkConfig | None = None
    """the shared backbone network. Data is first processed through this network before being passed to the actor and critic networks."""
    actor_input_proj: NetworkConfig | None = None
    """actor input proj"""
    actor: NetworkConfig = field(default_factory=NetworkConfig)
    """the actor network"""
    critic_input_proj: NetworkConfig | None = None
    """critic input proj"""
    critic: NetworkConfig = field(default_factory=NetworkConfig)
    """the critic network"""


class SoftQNetwork(nn.Module):
    def __init__(
        self,
        config: SACNetworkConfig,
        x: torch.Tensor,
        sample_act: torch.Tensor,
        num_bins: int = 1,
        min_v: float = -5.0,
        max_v: float = 5.0,
        device=None,
    ):
        super().__init__()
        self.input_proj = None
        if config.critic_input_proj:
            self.input_proj, x = build_network_from_cfg(
                config.critic_input_proj, torch.cat([x, sample_act], dim=1), device=device
            )
        else:
            x = torch.cat([x, sample_act], dim=1)
        self.net, x = build_network_from_cfg(config.critic, x, device=device)

        if config.critic.type == "flashsac_mlp":
            self._normalize_heads = True
            self.head = FlashSACUnitLinear(x.shape[1], num_bins, bias=True, device=device)
        elif config.critic.type == "rezero_mlp":
            self._normalize_heads = True
            self.head = ReZeroUnitLinear(x.shape[1], num_bins, bias=True, device=device)
        elif config.critic.type in ("xqc_mlp", "xqc_mlp_old"):
            self._normalize_heads = True
            self.head = XQCUnitLinear(x.shape[1], num_bins, bias=True, device=device)
        else:
            self._normalize_heads = False
            self.head = nn.Linear(x.shape[1], num_bins, bias=True, device=device)

        self.register_buffer("atoms", torch.linspace(min_v, max_v, num_bins, device=device))

        self.apply(weight_init)
        self.normalize_parameters()

    def forward(self, x, a, training: bool = False):
        x = torch.cat([x, a], dim=1)
        if self.input_proj is not None:
            x = self.input_proj(x, training=training)
        x = self.net(x, training=training)
        logits = self.head(x)
        if logits.shape[-1] == 1:
            return logits.squeeze(-1), None
        log_probs = F.log_softmax(logits, dim=-1)
        return (log_probs.exp() * self.atoms).sum(-1), log_probs

    @torch.no_grad()
    def normalize_parameters(self):
        if self.input_proj is not None:
            self.input_proj.normalize_parameters()
        self.net.normalize_parameters()
        if self._normalize_heads:
            self.head.normalize_parameters()


class Actor(nn.Module):
    def __init__(
        self,
        config: SACNetworkConfig,
        log_std_range: tuple[float, float],
        sample_q_obs: torch.Tensor,
        sample_act: torch.Tensor,
        single_action_space: gym.spaces.Box,
        device=None,
    ):
        super().__init__()
        self.input_proj = None
        if config.actor_input_proj:
            self.input_proj, sample_q_obs = build_network_from_cfg(
                config.actor_input_proj, sample_q_obs, device=device
            )
        self.actor_feature_net, actor_sample_obs = build_network_from_cfg(
            config.actor, sample_q_obs, device=device
        )
        if config.actor.type == "flashsac_mlp":
            self._normalize_heads = True
            self.actor_head = FlashSACUnitLinear(
                actor_sample_obs.shape[1], sample_act.shape[1], bias=True, device=device
            )
            self.actor_logstd = FlashSACUnitLinear(
                actor_sample_obs.shape[1], sample_act.shape[1], bias=True, device=device
            )
        elif config.actor.type == "rezero_mlp":
            self._normalize_heads = True
            self.actor_head = ReZeroUnitLinear(
                actor_sample_obs.shape[1], sample_act.shape[1], bias=True, device=device
            )
            self.actor_logstd = ReZeroUnitLinear(
                actor_sample_obs.shape[1], sample_act.shape[1], bias=True, device=device
            )
        elif config.actor.type in ("xqc_mlp", "xqc_mlp_old"):
            self._normalize_heads = True
            self.actor_head = XQCUnitLinear(
                actor_sample_obs.shape[1], sample_act.shape[1], bias=True, device=device
            )
            self.actor_logstd = XQCUnitLinear(
                actor_sample_obs.shape[1], sample_act.shape[1], bias=True, device=device
            )
        else:
            self._normalize_heads = False
            self.actor_head = nn.Linear(
                actor_sample_obs.shape[1], sample_act.shape[1], bias=True, device=device
            )
            self.actor_logstd = nn.Linear(
                actor_sample_obs.shape[1], sample_act.shape[1], bias=True, device=device
            )

        h, l = single_action_space.high, single_action_space.low  # noqa: E741
        self.register_buffer(
            "action_scale", torch.tensor((h - l) / 2.0, dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "action_bias", torch.tensor((h + l) / 2.0, dtype=torch.float32, device=device)
        )
        self._logstd_min = log_std_range[0]
        self._logstd_max = log_std_range[1]

        self.apply(weight_init)
        self.normalize_parameters()

    def forward(self, actor_features, training: bool = False):
        if self.input_proj is not None:
            actor_features = self.input_proj(actor_features, training=training)
        actor_features = self.actor_feature_net(actor_features, training=training)
        mean = self.actor_head(actor_features)
        log_std = self.actor_logstd(actor_features)
        log_std = log_std.clamp(self._logstd_min, self._logstd_max)
        return mean, log_std

    def get_eval_action(self, actor_features):
        if self.input_proj is not None:
            actor_features = self.input_proj(actor_features, training=False)
        if self.actor_feature_net is not None:
            actor_features = self.actor_feature_net(actor_features, training=False)
        mean = self.actor_head(actor_features)
        action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action

    def get_action_and_value(self, obs, training: bool = False):
        mean, log_std = self(obs, training=training)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # for reparameterization trick (mean + std * N(0,1))
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        log_prob -= 2.0 * (math.log(2.0) - x_t - F.softplus(-2.0 * x_t))
        log_prob -= torch.log(self.action_scale)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean

    def get_action(self, obs, noise=None):
        mean, log_std = self(obs, training=False)
        std = log_std.exp()
        if noise is None:
            noise = torch.randn_like(mean)
        x_t = mean + std * noise
        y_t = torch.tanh(x_t)
        return y_t * self.action_scale + self.action_bias

    @torch.no_grad()
    def normalize_parameters(self):
        if self.input_proj is not None:
            self.input_proj.normalize_parameters()
        self.actor_feature_net.normalize_parameters()
        if self._normalize_heads:
            self.actor_head.normalize_parameters()
            self.actor_logstd.normalize_parameters()


class CorrelatedActionNoise(nn.Module):
    """FlashSAC noise repetition with durations drawn from a truncated zeta distribution."""

    def __init__(self, action_shape, zeta_mu: float = 2.0, zeta_max: int = 16, device=None):
        super().__init__()
        durations = torch.arange(1, zeta_max + 1, dtype=torch.float32, device=device)
        cdf = (durations**-zeta_mu).cumsum(0)
        cdf = cdf / cdf[-1]
        cdf[-1] = 1.0
        self.register_buffer("cdf", cdf, persistent=False)
        self.register_buffer(
            "noise", torch.zeros(action_shape, dtype=torch.float32, device=device), persistent=False
        )
        self.register_buffer(
            "repeat", torch.zeros((), dtype=torch.int32, device=device), persistent=False
        )
        self.register_buffer(
            "count", torch.zeros((), dtype=torch.int32, device=device), persistent=False
        )

    def forward(self):
        resample = self.count >= self.repeat
        new_repeat = (
            torch.searchsorted(self.cdf, torch.rand((), device=self.cdf.device), right=True).to(
                self.repeat.dtype
            )
            + 1
        )
        self.noise.copy_(torch.where(resample, torch.randn_like(self.noise), self.noise))
        self.repeat.copy_(torch.where(resample, new_repeat, self.repeat))
        self.count.copy_(torch.where(resample, torch.ones_like(self.count), self.count + 1))
        return self.noise


class Identity(nn.Module):
    def forward(
        self,
        obs: dict,
        training: bool = False,
        return_frozen: bool = False,
        frozen_features: dict[str, torch.Tensor] | None = None,
    ):
        b, ss, d = obs["state"].shape
        out = obs["state"].reshape(b, ss * d)
        if return_frozen:
            return out, None
        return out

    def normalize_parameters(self):
        pass


class Agent(nn.Module):
    def __init__(
        self,
        config: SACNetworkConfig,
        sample_obs: torch.Tensor,
        sample_act: torch.Tensor,
        single_action_space: gym.spaces.Box,
        device=None,
        num_q: int = 2,
        num_bins: int = 1,
        min_v: float = -5.0,
        max_v: float = 5.0,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        if config.shared_backbone is not None:
            self.shared_encoder, _ = build_network_from_cfg(
                config.shared_backbone, sample_obs, device=device
            )
            self.shared_encoder.apply(weight_init)
            self.shared_encoder.normalize_parameters()
            self.target_encoder, _ = build_network_from_cfg(
                config.shared_backbone, sample_obs, device=device
            )
            self.target_encoder.load_state_dict(self.shared_encoder.state_dict())
        else:
            self.shared_encoder = Identity()
            self.target_encoder = Identity()
        with torch.no_grad():
            sample_q_obs = self.shared_encoder(sample_obs)

            ### set up q networks ###

            qnets = [
                SoftQNetwork(
                    config, sample_q_obs, sample_act, num_bins, min_v, max_v, device=device
                )
                for _ in range(num_q)
            ]
            qnet_state = from_modules(*qnets, as_module=True)
            parameter_keys = [tuple(name.split(".")) for name, _ in qnet_state.named_parameters()]
            buffer_keys = [
                tuple(name.split(".")) if "." in name else name
                for name, _ in qnet_state.named_buffers()
            ]
            self.qnet_params = TensorDictParams(qnet_state.data.select(*parameter_keys))
            self.qnet_buffers = TensorDictParams(
                qnet_state.data.select(*buffer_keys), no_convert=True
            )
            self.qnet_target_params = TensorDictParams(
                self.qnet_params.data.clone(), no_convert=True
            )
            self.qnet_target_buffers = TensorDictParams(
                self.qnet_buffers.data.clone(), no_convert=True
            )
            object.__setattr__(self, "qnet", copy.deepcopy(qnets[0]).to("meta"))

            ### set up actor networks ###
            self.actor = Actor(
                config,
                (log_std_min, log_std_max),
                sample_q_obs,
                sample_act,
                single_action_space,
                device=device,
            )