from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributions import Normal


@dataclass
class GRPONetworkConfig:
    init_std: float = 0.001
    """initial value of the state-independent action std (DoorMan distills the student with std frozen at 0.001)"""
    max_std: float = 1.0
    """the std is clamped from above to this value before every distribution update (DoorMan `max_noise_std`)"""


class Agent(nn.Module):
    """GRPO wrapper around a deterministic policy.

    Nothing is initialized here except the action std. The wrapped policy is called blindly with the
    same signature as the BC agent (`obs, hidden, training, return_frozen, frozen_features`) and its
    output mean is used as the mean of a diagonal Gaussian whose std is a learnable `nn.Parameter`.
    """

    def __init__(
        self,
        config: GRPONetworkConfig,
        policy: nn.Module,
        act_dim: int,
        device=None,
    ):
        super().__init__()
        self.policy = policy
        self.recurrent = getattr(policy, "lstm", None) is not None
        self.max_std = config.max_std
        self.std = nn.Parameter(torch.full((act_dim,), config.init_std, device=device))
        Normal.set_default_validate_args(False)

    def _mean(
        self,
        obs,
        hidden=None,
        training: bool = False,
        return_frozen: bool = False,
        frozen_features: dict[str, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, dict[str, torch.Tensor] | None
    ]:
        out = self.policy(
            obs,
            hidden,
            training=training,
            return_frozen=return_frozen,
            frozen_features=frozen_features,
        )
        frozen = None
        if self.recurrent:
            if return_frozen:
                mean, hidden, frozen = out
            else:
                mean, hidden = out
        else:
            hidden = None
            if return_frozen:
                mean, frozen = out
            else:
                mean = out
        return mean, hidden, frozen

    @torch.no_grad()
    def clamp_std(self) -> None:
        self.std.clamp_(max=self.max_std)

    def distribution(self, mean: torch.Tensor) -> Normal:
        return Normal(mean, mean * 0.0 + self.std)

    def sample_action(
        self,
        obs,
        hidden=None,
        return_frozen: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
        dict[str, torch.Tensor] | None,
    ]:
        """rollout action: sample from Normal(policy mean, std). Returns (action, log_prob, mean, hidden, frozen)."""
        self.clamp_std()
        mean, hidden, frozen = self._mean(obs, hidden, training=False, return_frozen=return_frozen)
        dist = self.distribution(mean)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, mean, hidden, frozen

    def log_prob_entropy(
        self,
        obs,
        actions: torch.Tensor,
        hidden=None,
        frozen_features: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """update-time evaluation of stored actions. Returns (log_prob, entropy, mean, hidden).

        NOTE: the std clamp is left to the caller (eager, before the update) so this compiles.
        """
        mean, hidden, _ = self._mean(
            obs, hidden, training=True, return_frozen=False, frozen_features=frozen_features
        )
        dist = self.distribution(mean)
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), mean, hidden

    def kl(
        self, old_mean: torch.Tensor, old_std: torch.Tensor, new_mean: torch.Tensor
    ) -> torch.Tensor:
        """closed-form KL(old || new) between the diagonal Gaussians, mean over the batch (rsl_rl form)."""
        new_std = self.std
        kl = torch.sum(
            torch.log(new_std / old_std + 1.0e-5)
            + (torch.square(old_std) + torch.square(old_mean - new_mean))
            / (2.0 * torch.square(new_std))
            - 0.5,
            dim=-1,
        )
        return kl.mean()

    def get_eval_action(self, obs):
        return self.policy.get_eval_action(obs)

    def reset(self, dones: torch.Tensor | None = None):
        if hasattr(self.policy, "reset"):
            self.policy.reset(dones)