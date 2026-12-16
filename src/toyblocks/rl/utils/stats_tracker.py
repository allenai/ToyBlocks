"""EpisodeStatsTracker: generic per-env min/max/mean aggregation of arbitrary
``info["stats"]`` tensors across vectorized RL episodes.

ToyBlocks envs (see ``BaseEnv.evaluate``) expose a ``stats`` dict of
``[num_envs]`` tensors every step, whose keys vary per task and aren't known
ahead of time. Since envs are vectorized and reset at different times, getting
an episode-level min/max/mean per key requires a running per-env accumulator
that's only flushed for the envs that actually finished this step. This is
reused across trainers (SAC, PPO, ...) so that logic lives in one place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from toyblocks.rl.logger.logger import Logger


class EpisodeStatsTracker:
    """Accumulates per-env min/max/mean of ``info["stats"]`` tensors between episode resets.

    Usage::

        tracker = EpisodeStatsTracker(num_envs, device)
        ...
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)
        if "stats" in infos:
            tracker.update(infos["stats"])
        if "final_info" in infos:
            tracker.pop_and_log(infos["_final_info"], logger, global_step)
    """

    def __init__(self, num_envs: int, device: torch.device | str):
        self._num_envs = num_envs
        self._device = torch.device(device)
        self._min: dict[str, torch.Tensor] = {}
        self._max: dict[str, torch.Tensor] = {}
        self._sum: dict[str, torch.Tensor] = {}
        self._count: dict[str, torch.Tensor] = {}

    def _ensure_key(self, key: str) -> None:
        if key in self._sum:
            return
        self._min[key] = torch.full((self._num_envs,), float("inf"), device=self._device)
        self._max[key] = torch.full((self._num_envs,), float("-inf"), device=self._device)
        self._sum[key] = torch.zeros(self._num_envs, device=self._device)
        self._count[key] = torch.zeros(self._num_envs, device=self._device)

    def update(self, stats: dict[str, torch.Tensor]) -> None:
        """Fold one step's ``info["stats"]`` into the running per-env accumulators.

        New keys (e.g. only present when a task feature is enabled) are picked
        up automatically the first time they appear.
        """
        for key, value in stats.items():
            value = value.float()
            self._ensure_key(key)
            self._min[key] = torch.minimum(self._min[key], value)
            self._max[key] = torch.maximum(self._max[key], value)
            self._sum[key] += value
            self._count[key] += 1

    def pop(self, done_mask: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        """Return ``{key: {"min", "max", "mean"}}`` per-env tensors for the envs marked
        in ``done_mask``, then reset those envs' accumulators for the next episode.

        A key is omitted for envs that received zero ``update()`` calls since
        their last reset (e.g. an env that reset without stepping).
        """
        result: dict[str, dict[str, torch.Tensor]] = {}
        for key in self._sum:
            count = self._count[key][done_mask]
            valid = count > 0
            if bool(valid.any()):
                result[key] = {
                    "min": self._min[key][done_mask][valid],
                    "max": self._max[key][done_mask][valid],
                    "mean": self._sum[key][done_mask][valid] / count[valid],
                }
            self._min[key][done_mask] = float("inf")
            self._max[key][done_mask] = float("-inf")
            self._sum[key][done_mask] = 0.0
            self._count[key][done_mask] = 0.0
        return result

    def pop_and_log(
        self,
        done_mask: torch.Tensor,
        logger: Logger,
        step: int,
        prefix: str = "stats",
    ) -> None:
        """``pop()`` the finished envs and log each key's min/max/mean (averaged
        across the envs that finished this step) via ``logger.add_scalar``.
        """
        for key, agg in self.pop(done_mask).items():
            _prefix = prefix
            if key.startswith("reward"):
                _prefix += "_reward"
            logger.add_scalar(f"{_prefix}/{key}_min", agg["min"].mean().item(), step)
            logger.add_scalar(f"{_prefix}/{key}_max", agg["max"].mean().item(), step)
            logger.add_scalar(f"{_prefix}/{key}_mean", agg["mean"].mean().item(), step)