from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import gymnasium as gym
import torch
from tensordict import TensorDict

from toyblocks.rl.envs.constants import PIXEL_OBS_KEYS
from toyblocks.rl.utils.image_processing import squish_resize

if TYPE_CHECKING:
    from toyblocks.tasks.base_env import BaseEnv


OBS_KEY_SEPARATOR = "."
STACK_KEY_SEPARATOR = "::"


class ObsBuilder:
    """Env-free core of MakeObsWrapper: key filtering, state concat, and frame stacking."""

    def __init__(
        self,
        sample_raw_obs,
        policy_obs_keys: dict[str, list[str]],
        stack_keys: list[tuple[str, str, int] | tuple[str, str, int, tuple[int, int]]]
        | None = None,
        num_envs: int = 1,
        device=None,
        camera_size: int | None = None,
    ) -> None:
        self.num_envs = num_envs
        self.device = device
        # squish + downsample every pixel source to this size; None keeps the render resolution
        self.camera_size = camera_size

        self.policy_obs_keys = {k: sorted(v) for k, v in policy_obs_keys.items()}
        requested_obs_keys = {key for keys in self.policy_obs_keys.values() for key in keys}
        raw_obs = self._flatten_obs(sample_raw_obs)
        self.pixel_obs_sources = {
            pixel_key: sorted(
                key for key in raw_obs if key.rsplit(OBS_KEY_SEPARATOR, maxsplit=1)[-1] == pixel_key
            )
            for pixel_key in PIXEL_OBS_KEYS
        }
        for pixel_key, source_keys in self.pixel_obs_sources.items():
            if pixel_key in requested_obs_keys:
                assert len(source_keys) > 0, (
                    f"Requested {pixel_key!r}, but the environment has no {pixel_key} observations"
                )
            else:
                assert len(source_keys) == 0, (
                    f"The environment has {pixel_key} observations {source_keys}, but {pixel_key!r} "
                    "was not requested"
                )

        self.stack_specs = {}
        if stack_keys is not None:
            for spec in stack_keys:
                assert isinstance(spec, tuple) and len(spec) in (3, 4), spec
                policy_key, obs_key, stack_num = spec[:3]
                # optional 4th element: (lo, hi) latency range in control steps
                latency = tuple(spec[3]) if len(spec) == 4 else (0, 0)
                assert isinstance(policy_key, str), spec
                assert isinstance(obs_key, str), spec
                assert isinstance(stack_num, int), spec
                assert (
                    len(latency) == 2
                    and all(isinstance(x, int) for x in latency)
                    and 0 <= latency[0] <= latency[1]
                ), spec

                if stack_num <= 0:
                    warnings.warn(
                        f"Ignoring stack spec with non-positive stack size: {spec}", stacklevel=2
                    )
                    continue
                if (policy_key, obs_key) in self.stack_specs:
                    warnings.warn(f"Ignoring duplicate stack spec: {spec}", stacklevel=2)
                    continue

                self.stack_specs[(policy_key, obs_key)] = (stack_num, latency)

        new_obs = self._pre_stack_obs(sample_raw_obs)

        self._td_stack_keys = []
        self._stack_hists = []

        valid_stack_keys = set()
        stack_groups = {}

        for policy_key, obs_dict in new_obs.items():
            assert isinstance(obs_dict, (dict, TensorDict)), (
                f"{policy_key=} {type(obs_dict)=} invalid"
            )

            for obs_key in obs_dict.keys():  # noqa: SIM118
                td_key = (policy_key, obs_key)
                valid_stack_keys.add(td_key)

                if td_key not in self.stack_specs:
                    continue

                stack_num, latency = self.stack_specs[td_key]
                stack_groups.setdefault((stack_num, latency), []).append(td_key)

        missing = set(self.stack_specs.keys()) - valid_stack_keys
        if len(missing) > 0:
            warnings.warn(
                f"Ignoring stack specs for unavailable obs keys: {sorted(missing)}", stacklevel=2
            )

        td_new_obs = TensorDict(new_obs, device=self.device, batch_size=(self.num_envs,))

        self._stack_sizes: list[int] = []
        self._stack_latencies: list[tuple[int, int]] = []
        self._latency_steps: list[torch.Tensor | None] = []

        for (stack_size, latency), td_stack_keys in stack_groups.items():
            self._td_stack_keys.append(td_stack_keys)
            # history holds latency[1] extra frames; the served stack is a per-env slice
            self._stack_hists.append(
                td_new_obs.select(*td_stack_keys).unsqueeze(0).repeat(stack_size + latency[1], 1)
                * 0
            )
            self._stack_sizes.append(stack_size)
            self._stack_latencies.append(latency)
            self._latency_steps.append(
                torch.randint(latency[0], latency[1] + 1, (self.num_envs,), device=self.device)
                if latency[1] > 0
                else None
            )

        self.init_obs = self._stack_obs(new_obs)

    def build(self, observation: dict, **kwargs) -> dict:
        return self._stack_obs(self._pre_stack_obs(observation), **kwargs)

    def reset(self, env_idx) -> None:
        for group_idx, stack_hist in enumerate(self._stack_hists):
            stack_hist[:, env_idx] *= 0
            self._resample_latency(group_idx, env_idx)

    def _resample_latency(self, group_idx: int, env_idx) -> None:
        """Draw a fresh per-env latency for the given envs (mask or index tensor)."""
        steps = self._latency_steps[group_idx]
        if steps is None:
            return
        lo, hi = self._stack_latencies[group_idx]
        env_rows = torch.arange(self.num_envs, device=self.device)[env_idx]
        steps[env_rows] = torch.randint(lo, hi + 1, (len(env_rows),), device=self.device)

    def _slice_latency(self, group_idx: int, stacked: TensorDict) -> TensorDict:
        """Drop each env's newest k frames and serve the `stack` frames before them."""
        stack_size = self._stack_sizes[group_idx]
        hist_len = stack_size + self._stack_latencies[group_idx][1]
        steps = self._latency_steps[group_idx]
        start = hist_len - steps - stack_size  # (num_envs,)
        idx = start.unsqueeze(1) + torch.arange(stack_size, device=self.device).unsqueeze(0)
        env_arange = torch.arange(self.num_envs, device=self.device).unsqueeze(1)
        sliced = {
            td_key: stacked.get(td_key)[env_arange, idx]
            for td_key in self._td_stack_keys[group_idx]
        }
        return TensorDict(sliced, device=self.device, batch_size=(self.num_envs, stack_size))

    def _flatten_obs(self, observation: dict) -> dict:
        return (
            TensorDict(observation, device=self.device, batch_size=(self.num_envs,))
            .flatten_keys(separator=OBS_KEY_SEPARATOR)
            .to_dict()
        )

    def _resize_pixels(self, image: torch.Tensor) -> torch.Tensor:
        if self.camera_size is None:
            return image
        return squish_resize(image, self.camera_size)

    def _pre_stack_obs(self, observation: dict):
        observation = self._flatten_obs(observation)
        pixel_obs = {
            pixel_key: torch.cat(
                [self._resize_pixels(observation[key]) for key in source_keys], dim=-1
            )
            for pixel_key, source_keys in self.pixel_obs_sources.items()
            if len(source_keys) > 0
        }

        new_observation = {}
        for policy_key, obs_keys in self.policy_obs_keys.items():
            policy_obs = {}
            state_obs = {}
            for obs_key in obs_keys:
                if obs_key in PIXEL_OBS_KEYS:
                    policy_obs[obs_key] = pixel_obs[obs_key]
                else:
                    state_obs[obs_key] = observation[obs_key]

            if len(state_obs) > 0:
                policy_obs["state"] = torch.cat(
                    [value.reshape(self.num_envs, -1) for value in state_obs.values()], dim=-1
                )

            new_observation[policy_key] = policy_obs

        return new_observation

    def _stack_obs(
        self,
        observation: dict,
        update_stack_hists: bool = True,
        reset_env_idx=None,
        update_env_idx=None,
    ):
        if len(self._stack_hists) == 0:
            return observation

        observation = TensorDict(observation, device=self.device, batch_size=(self.num_envs,))
        flat_observation = observation.flatten_keys(separator=STACK_KEY_SEPARATOR)

        for group_idx, (td_stack_keys, stack_hist) in enumerate(
            zip(self._td_stack_keys, self._stack_hists)
        ):
            stack_obs = observation.select(*td_stack_keys)
            latency_max = self._stack_latencies[group_idx][1]

            if reset_env_idx is not None:
                stack_hist[:, reset_env_idx] *= 0
                self._resample_latency(group_idx, reset_env_idx)

            if update_stack_hists:
                if update_env_idx is None:
                    stack_hist[:-1] = stack_hist[1:].clone()
                    stack_hist[-1] = stack_obs
                else:
                    stack_hist[:-1, update_env_idx] = stack_hist[1:, update_env_idx].clone()
                    stack_hist[-1, update_env_idx] = stack_obs[update_env_idx]
                if reset_env_idx is not None and latency_max > 0:
                    # backfill so the newest SERVED frame is the first frame for any k
                    stack_hist[-(latency_max + 1) : -1, reset_env_idx] = stack_obs[reset_env_idx]
                next_stack_hist = stack_hist
            else:
                next_stack_hist = torch.cat([stack_hist[1:], stack_obs.unsqueeze(0)], dim=0)

            stacked = next_stack_hist.transpose(1, 0)
            if latency_max > 0:
                stacked = self._slice_latency(group_idx, stacked)
            flat_stack_hist = stacked.contiguous().flatten_keys(separator=STACK_KEY_SEPARATOR)
            flat_observation.update(flat_stack_hist)

        ret = flat_observation.unflatten_keys(STACK_KEY_SEPARATOR)
        return ret.to_dict()


class MakeObsWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        policy_obs_keys: dict[str, list[str]],
        stack_keys: list[tuple[str, str, int] | tuple[str, str, int, tuple[int, int]]]
        | None = None,
        camera_size: int | None = None,
    ) -> None:
        self.base_env: BaseEnv = env.unwrapped
        super().__init__(env)
        self._builder = ObsBuilder(
            self.base_env._init_raw_obs,
            policy_obs_keys,
            stack_keys,
            self.num_envs,
            self.device,
            camera_size=camera_size,
        )
        self.base_env.update_observation_space(self._builder.init_obs)

    def step(self, *args: object, **kwargs):
        obs, rew, term, trunc, info = super().step(*args, **kwargs)
        reset_env_idx = None
        if "final_observation" in info:
            info["final_observation"] = self._builder.build(
                info["final_observation"], update_stack_hists=False
            )
            reset_env_idx = info["_final_info"]

        obs = self._builder.build(obs, reset_env_idx=reset_env_idx)
        return obs, rew, term, trunc, info

    def reset(self, *args: object, options: dict | None = None, **kwargs):
        if (options is not None) and ("env_idx" in options):
            env_idx = options["env_idx"]
        else:
            env_idx = torch.arange(self.num_envs, device=self.device)

        obs, info = super().reset(*args, options=options, **kwargs)
        return self._builder.build(obs, reset_env_idx=env_idx, update_env_idx=env_idx), info

    @property
    def num_envs(self):
        return self.base_env.num_envs

    @property
    def device(self):
        return self.base_env.device