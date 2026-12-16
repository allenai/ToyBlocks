"""Run an eval env with the sim settings vecgen datagen uses on Isaac Lab 3 / Newton.

Datagen does not tick through ``BaseEnv``'s controller defaults: :class:`~toyblocks.vecgen.sim.VecSim`
rewrites the robot config's PD gains, zeroes the mimic followers' effort limit, tunes the Newton
gripper and stiffens the grasp contacts when it is built, and runs every episode at the ``medium``
stiffness profile.

:class:`DatagenArmControl` reproduces those settings around an eval env with absolute arm joint
targets: it builds a ``VecSim`` on the env (the build-time tweaks) and re-applies the profile after
every reset. It does not touch the actions. Datagen folds its target feed-forward and friction
compensation into the commanded joint targets (:meth:`VecSim.command_arm`), and the recorder stores
those latched targets, so a recorded or predicted target is sent to the joint as it is (sim and
real alike); adding feed-forward here again would count it twice.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import torch
from torch import Tensor

from toyblocks.eval.pd_mode_controller import ABS_JOINT_CONTROL_MODES


class DatagenArmControl(gym.Wrapper):
    """Datagen-equivalent sim settings (gains profile, gripper and contact tweaks) for eval."""

    def __init__(self, env: gym.Env, profile: str = "medium") -> None:
        super().__init__(env)
        from toyblocks.vecgen.sim import VecSim

        base = env.unwrapped
        mode = base.robot.control_mode
        if mode not in ABS_JOINT_CONTROL_MODES:
            raise ValueError(
                f"DatagenArmControl needs an absolute arm joint control mode {ABS_JOINT_CONTROL_MODES}, "
                f"got {mode!r}"
            )
        self.base_env = base
        self.device = torch.device(base.device)
        self.vsim = VecSim(env, self.device)  # build-time gains / mimic / gripper / contact tweaks
        self.profile = profile
        self._all = torch.arange(self.vsim.num_envs, device=self.device)
        self.vsim.apply_profile(profile)

    def _restart(self, env_ids: Tensor) -> None:
        """New episode in ``env_ids``: run profile back on."""
        if env_ids.numel() == 0:
            return
        self.vsim.apply_profile(self.profile, env_ids)

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        obs, info = self.env.reset(**kwargs)
        self._restart(self._all)
        return obs, info

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, dict]:
        obs, rew, terminated, truncated, info = self.env.step(action)
        done = torch.as_tensor(terminated, device=self.device) | torch.as_tensor(
            truncated, device=self.device
        )
        self._restart(done.nonzero(as_tuple=False).squeeze(-1))
        return obs, rew, terminated, truncated, info
