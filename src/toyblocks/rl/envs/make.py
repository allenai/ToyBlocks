"""Utilities for constructing GPU-vectorized ToyBlocks environments."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import tensordict
import torch
import tyro
from gymnasium import spaces

if TYPE_CHECKING:
    from toyblocks.tasks.base_env import BaseEnv
    from toyblocks.tasks.base_env_cfg import BaseEnvCfg


@dataclass
class EnvMeta:
    num_envs: int
    sample_obs: tensordict.TensorDict
    sample_acts: torch.Tensor
    obs_space: spaces.Space
    single_obs_space: spaces.Space
    act_space: spaces.Space
    single_act_space: spaces.Space
    env_suite: str = "toyblocks"
    max_episode_steps: int | None = None
    reward_mode: str | None = None
    step_dt: float | None = None
    """Seconds per env step (``sim.dt * decimation``); ``1 / step_dt`` is the real-time video fps."""


@dataclass
class EnvConfig:
    """Arguments needed to construct a ToyBlocks environment for RL."""

    disable_fabric: bool = False
    """Disable fabric and use USD I/O operations."""
    headless: bool = False
    """Force display off at all times."""
    enable_cameras: bool = False
    """Enable camera sensors and relevant extension dependencies."""
    device: str = "cuda:0"
    """Device used for simulation."""
    verbose: bool = False
    """Enable verbose-level SimulationApp output."""
    info: bool = False
    """Enable info-level SimulationApp output."""
    experience: str = ""
    """Experience file passed to the SimulationApp."""
    kit_args: str = ""
    """Additional Omniverse Kit arguments."""
    rendering_mode: str = "balanced"
    """Rendering mode passed to the SimulationApp."""

    task: str = "ToyBlocks-Lift-v0"
    """Gymnasium environment ID."""

    num_envs: int = 512
    """Number of environments simulated in parallel on the GPU."""
    seed: int = 1
    """Seed used by the environment and its first reset."""

    obs_mode: str | None = None
    """Observation mode requested from the task (e.g. ``"rgb+state"``). If None, the task default is kept."""
    control_mode: str | None = None
    """Robot control mode requested from the task (e.g. ``"arm_joint_no_gripper"``). If None, the task default is kept."""
    ignore_terminations: bool | None = None
    """Ignore terminations. If None, populated by ToyBlocks environment."""
    max_episode_steps: int | None = None
    """Max episode steps before truncation. If None, populated by ToyBlocks environment."""

    record_video_path: str | None = None
    """Directory in which to record episodes, or ``None`` to disable recording."""
    record_episode_kwargs: dict[str, Any] = field(default_factory=dict)
    """Additional arguments passed to ToyBlocks's episode recorder."""
    zoom_out_viewer: bool = False
    """whether to zoom out viewer to see all envs"""

    wrappers: list[Callable[[gym.Env], gym.Wrapper]] = field(default_factory=list)
    """Wrappers applied after environment construction and before recording."""

    env_cfg: Any = field(init=False, default=None, repr=False)
    """Task-specific environment configuration populated at runtime."""
    _post_parse_cfg_args: list[str] = field(init=False, default_factory=list)
    """CLI args tyro applies onto ``env_cfg`` in ``setup``, e.g. ``["--control-mode", "arm_joint_no_gripper"]``."""

    # TODO: i really dont like these hook sort of things but let's just use it until i add my own override mechanism...
    env_cfg_hook: Any = field(init=False, default=None, repr=False)
    """Optional callable run on the resolved ``env_cfg`` before the env is built, for settings
    that are baked in at construction. Set programmatically (visual_dr.install uses it to apply a
    flag yaml's build-time half); ``init=False`` keeps it off the CLI."""

    def setup(self):
        from isaaclab_tasks.utils import parse_env_cfg

        self.env_cfg: BaseEnvCfg = parse_env_cfg(self.task)
        # NOTE: any args which cannot be set until parse_env_cfg are applied here
        if self._post_parse_cfg_args:
            self.env_cfg = tyro.cli(
                type(self.env_cfg), default=self.env_cfg, args=self._post_parse_cfg_args
            )

        sim_device = torch.device(self.device)
        assert sim_device.type == "cuda", (
            f"ToyBlocks RL environments require CUDA, got {self.device!r}"
        )
        self.env_cfg.sim.device = self.device

        self.env_cfg.scene.num_envs = self.num_envs
        self.env_cfg.sim.use_fabric = not self.disable_fabric
        self.env_cfg.seed = self.seed
        if self.record_video_path is not None:
            self.env_cfg.always_spawn_cameras = True

        if self.obs_mode is not None:
            self.env_cfg.obs_mode = self.obs_mode

        if self.control_mode is not None:
            self.env_cfg.robot.control_mode = self.control_mode

        if self.control_mode is not None:
            self.env_cfg.robot.control_mode = self.control_mode

        if self.ignore_terminations is not None:
            self.env_cfg.ignore_terminations = self.ignore_terminations
        else:
            self.ignore_terminations = self.env_cfg.ignore_terminations

        step_dt = self.env_cfg.sim.dt * self.env_cfg.decimation
        if self.max_episode_steps is not None:
            self.env_cfg.episode_length_s = self.max_episode_steps * step_dt
        else:
            self.max_episode_steps = math.ceil(self.env_cfg.episode_length_s / step_dt)
            self.env_cfg.episode_length_s = self.max_episode_steps * step_dt


def make_env_from_config(
    env_config: EnvConfig, env_cfg_hook: Callable[[Any], None] | None = None
) -> tuple[BaseEnv, EnvMeta]:
    """Construct an environment from an :class:`EnvConfig`.

    ``env_cfg_hook`` runs on the resolved ``env_cfg`` AFTER ``setup()`` and BEFORE the env is
    built, for settings that are baked in at construction and cannot be changed afterwards
    (scene.env_spacing, camera resolutions, the table-randomization knobs). Optional, so every
    existing call site is unaffected.
    """

    import toyblocks.tasks  # noqa: F401 -- register ToyBlocks Gym environments

    env_config.setup()
    # Both sources run: the config-carried hook (set programmatically) and the explicit argument.
    for _hook in (getattr(env_config, "env_cfg_hook", None), env_cfg_hook):
        if _hook is not None:
            _hook(env_config.env_cfg)

    return make_env(
        task=env_config.task,
        env_cfg=env_config.env_cfg,
        num_envs=env_config.num_envs,
        seed=env_config.seed,
        record_video_path=env_config.record_video_path,
        record_episode_kwargs=env_config.record_episode_kwargs,
        zoom_out_viewer=env_config.zoom_out_viewer,
        wrappers=env_config.wrappers,
    )


def _get_observation_device(value: Mapping) -> torch.device:
    devices: set[torch.device] = set()

    def collect_devices(child) -> None:
        if isinstance(child, torch.Tensor):
            devices.add(child.device)
        elif isinstance(child, Mapping):
            for nested_child in child.values():
                collect_devices(nested_child)
        else:
            raise AssertionError(f"Expected observation leaves to be tensors, got {type(child)}")

    collect_devices(value)
    assert devices, "Expected the observation dictionary to contain tensors"
    assert all(device.type == "cuda" for device in devices), (
        f"Expected observations on a CUDA device, got {sorted(map(str, devices))}"
    )
    assert len(devices) == 1, (
        f"Expected all observations on one CUDA device, got {sorted(map(str, devices))}"
    )
    return next(iter(devices))


def make_env(
    task: str,
    env_cfg: BaseEnvCfg,
    num_envs: int,
    seed: int,
    record_video_path: str | None = None,
    record_episode_kwargs: dict[str, Any] | None = None,
    zoom_out_viewer: bool = False,
    wrappers: Sequence[Callable[[gym.Env], gym.Wrapper]] = (),
) -> tuple[gym.Env, EnvMeta]:
    """Create a GPU-vectorized ToyBlocks environment.

    ToyBlocks environments perform their own vectorization. Runtime settings are
    written to the native environment config before it is passed directly to
    :func:`gymnasium.make`.
    """

    render_mode = "rgb_array" if record_video_path is not None else None
    env: gym.Env = gym.make(id=task, cfg=env_cfg, render_mode=render_mode)
    for wrapper in wrappers:
        env = wrapper(env)
    base_env: BaseEnv = env.unwrapped

    if record_video_path is not None:
        if num_envs > 1 and zoom_out_viewer:
            from toyblocks.utils.dataset_recording_utils import _frame_all_envs_in_viewport

            _frame_all_envs_in_viewport(base_env)

        from toyblocks.wrappers.record_episode import RecordEpisode

        recorder_kwargs = dict(record_episode_kwargs or {})
        recorder_kwargs.setdefault("save_trajectory", False)
        recorder_kwargs.setdefault("max_steps_per_video", base_env.max_episode_length)
        recorder_kwargs.setdefault("video_fps", round(1 / (env_cfg.decimation * env_cfg.sim.dt)))
        recorder_kwargs.setdefault("video_env_ids", tuple(range(num_envs)))
        recorder_kwargs.setdefault("info_on_video", True)
        recorder_kwargs.setdefault("video_camera", "front_camera")
        env = RecordEpisode(env, output_dir=record_video_path, **recorder_kwargs)

    obs, _ = env.reset(seed=seed)
    assert isinstance(obs, dict), f"Expected ToyBlocks observations to be a dict, got {type(obs)}"
    obs_device = _get_observation_device(obs)
    obs = tensordict.TensorDict(obs, batch_size=(num_envs,), device=obs_device)

    sample_obs = obs[0:1]
    sample_acts = env.action_space.sample()[0:1]
    if not isinstance(sample_acts, torch.Tensor):
        sample_acts = torch.as_tensor(sample_acts, device=sample_obs.device)

    return env, EnvMeta(
        num_envs=base_env.num_envs,
        obs_space=env.observation_space,
        single_obs_space=env.unwrapped.single_observation_space,
        act_space=env.action_space,
        single_act_space=env.unwrapped.single_action_space,
        sample_obs=sample_obs,
        sample_acts=sample_acts,
        max_episode_steps=base_env.max_episode_length,
        step_dt=env_cfg.sim.dt * env_cfg.decimation,
    )