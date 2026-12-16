from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym
import torch
from tensordict import TensorDictBase

if TYPE_CHECKING:
    from toyblocks.tasks.base_env import BaseEnv


# TODO: i just saw _after_state_reset actually resets the controller. decide if we should keep vels + controller values, or just let it stay zeroed out (e.g. for complex interaction states)
class StateResetWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        state_filepaths: list[str | Path],
        buffer_device: torch.device | str = "cpu",
        sample_dr: bool = False,
        is_relative: bool = True,
    ) -> None:
        self.base_env: BaseEnv = env.unwrapped
        super().__init__(env)

        if len(state_filepaths) == 0:
            raise ValueError("state_filepaths must contain at least one path")

        self.buffer_device = torch.device(buffer_device)
        self.sample_dr = sample_dr
        self.is_relative = is_relative
        expected_structure = None
        for path in state_filepaths:
            state_buffer = torch.load(path, weights_only=False, mmap=True, map_location="cpu")
            assert isinstance(state_buffer, TensorDictBase), (
                f"Expected {path} to contain a TensorDict, got {type(state_buffer)}"
            )
            assert state_buffer.batch_dims == 1, (
                f"Expected {path} to have one batch dimension, got {state_buffer.batch_size}"
            )
            assert len(state_buffer) > 0, f"Expected {path} to contain at least one state"

            structure = self._get_structure(state_buffer)
            if expected_structure is None:
                expected_structure = structure
            else:
                assert structure == expected_structure, (
                    f"State TensorDict structure in {path} does not match {state_filepaths[0]}"
                )
            del state_buffer

        state_buffers = [
            torch.load(path, weights_only=False, map_location=self.buffer_device).to(
                self.buffer_device
            )
            for path in state_filepaths
        ]
        self.state_buffer = torch.cat(state_buffers, dim=0)

        # Intercept the environment's reset primitive rather than only the
        # public reset() call. BaseEnv uses _reset_idx for both explicit resets
        # and partial auto-resets, so this preserves its final-observation and
        # episode-info handling while ensuring every new episode samples state.
        self._base_reset_idx = self.base_env._reset_idx

        def _reset_idx(env_ids, options: dict | None = None):
            num_states = self.num_envs if env_ids is None else len(env_ids)
            reset_options = {} if options is None else options.copy()
            reset_to_states_cfg = dict(reset_options.get("reset_to_states") or {})
            reset_to_states_cfg["states"] = self.sample_states(num_states).to_dict()
            reset_to_states_cfg.setdefault("sample_dr", self.sample_dr)
            reset_to_states_cfg.setdefault("is_relative", self.is_relative)
            reset_options["reset_to_states"] = reset_to_states_cfg
            return self._base_reset_idx(env_ids, reset_options)

        self.base_env._reset_idx = _reset_idx

    @staticmethod
    def _get_structure(state_buffer: TensorDictBase) -> dict:
        structure = {}
        for key, value in state_buffer.items(include_nested=True, leaves_only=True):
            assert isinstance(value, torch.Tensor), (
                f"Expected state TensorDict leaf {key!r} to be a tensor, got {type(value)}"
            )
            structure[key] = (value.shape[state_buffer.batch_dims :], value.dtype)
        return structure

    def sample_states(self, num_states: int) -> TensorDictBase:
        indices = torch.randint(len(self.state_buffer), (num_states,), device=self.buffer_device)
        return self.state_buffer[indices].to(self.device)

    @property
    def num_envs(self):
        return self.base_env.num_envs

    @property
    def device(self):
        return self.base_env.device