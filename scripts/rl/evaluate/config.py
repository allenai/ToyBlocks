from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from toyblocks.rl.envs.constants import ENV_POLICY_KEYS, PIXEL_OBS_KEYS
from toyblocks.rl.envs.make import EnvConfig
from toyblocks.rl.envs.wrappers import MakeObsWrapper, StateResetWrapper
from toyblocks.rl.logger.logger import LoggerConfig
from toyblocks.rl.utils.image_aug import ImageAugConfig


@dataclass
class StateResetConfig:
    state_filepaths: list[str | Path] = field(default_factory=list)
    """paths to TensorDict state buffers"""
    buffer_device: str = "cpu"
    """state reset buffer device"""
    sample_dr: bool = False
    """whether to apply episodic domain randomization after loading a reset state"""
    is_relative: bool = True
    """whether reset states are stored relative to each environment origin"""


@dataclass
class EvalConfig:
    seed: int
    """seed for the experiment"""
    env: EnvConfig
    """evaluation environment configuration"""
    checkpoint: str
    """path to the trained checkpoint to evaluate"""
    logger: LoggerConfig = field(default_factory=LoggerConfig)
    """logger configuration"""

    policy_obs_key: str = "state"
    """obs key for policy from dict obs"""
    pixel_stack: int = 1
    """number of observations stacked for every pixel observation key"""
    pixel_latency: tuple[int, int] = (0, 0)
    """pixel latency in timesteps, sampled per-env"""
    camera_size: int | None = None
    """squish + downsample rendered images to this size; None keeps the render resolution"""
    state_stack: int = 1
    """number of observations stacked for the state observation key"""

    num_eval_steps: int | None = None
    """number of steps to run; defaults to one episode length"""

    image_aug: ImageAugConfig = field(default_factory=ImageAugConfig)
    """episodic image aug"""
    state_reset: StateResetConfig | None = None
    """optional reset-to-recorded-states config, disabled by default"""

    def setup(self):
        """run any code before the eval script runs"""

        assert self.checkpoint, "checkpoint must be set to a trained checkpoint path"
        assert self.env.ignore_terminations is not False, (
            "Evaluation environments must ignore terminations for fair evals"
        )
        self.env.ignore_terminations = True

        if self.num_eval_steps is not None:
            self.env.record_episode_kwargs["max_steps_per_video"] = self.num_eval_steps

        policy_obs_keys = ENV_POLICY_KEYS[self.env.task][self.policy_obs_key]
        assert 0 <= self.pixel_latency[0] <= self.pixel_latency[1], self.pixel_latency
        stack_keys = [
            ("policy", key, self.pixel_stack, tuple(self.pixel_latency))
            for key in policy_obs_keys
            if key in PIXEL_OBS_KEYS
        ]
        if any(key not in PIXEL_OBS_KEYS for key in policy_obs_keys):
            stack_keys.append(("policy", "state", self.state_stack))
        make_obs_wrapper_cls = partial(
            MakeObsWrapper,
            policy_obs_keys={"policy": policy_obs_keys},
            stack_keys=stack_keys,
            camera_size=self.camera_size,
        )
        self.env.wrappers.append(make_obs_wrapper_cls)

        if self.image_aug.enabled:
            assert any(key in PIXEL_OBS_KEYS for key in policy_obs_keys), (
                "image_aug requires a policy_obs_key with pixel observations"
            )

        if self.state_reset is not None:
            assert len(self.state_reset.state_filepaths) > 0, (
                "state_filepaths must contain at least one path"
            )
            self.state_reset.state_filepaths = [
                Path(path) for path in self.state_reset.state_filepaths
            ]
            for path in self.state_reset.state_filepaths:
                assert path.exists(), f"State reset file does not exist: {path}"

            state_reset_wrapper_cls = partial(
                StateResetWrapper,
                state_filepaths=self.state_reset.state_filepaths,
                buffer_device=self.state_reset.buffer_device,
                sample_dr=self.state_reset.sample_dr,
                is_relative=self.state_reset.is_relative,
            )
            self.env.wrappers.append(state_reset_wrapper_cls)


toyblocks_eval_configs: dict[str, tuple[str, EvalConfig]] = {
    "toyblocks-state": (
        "ToyBlocks state-based SAC evaluation",
        EvalConfig(
            seed=0,
            checkpoint="",
            policy_obs_key="state",
            env=EnvConfig(
                task="ToyBlocks-ROnRed-v0",
                num_envs=16,
                ignore_terminations=True,
                headless=True,
                rendering_mode="balanced",
                enable_cameras=True,
                record_video_path="eval_videos",
                record_episode_kwargs=dict(
                    save_trajectory=False,
                    info_on_video=True,
                ),
            ),
        ),
    ),
    "toyblocks-state-visual": (
        "ToyBlocks state-visual (DAgger student) evaluation",
        EvalConfig(
            seed=0,
            checkpoint="",
            policy_obs_key="state-visual",
            env=EnvConfig(
                task="ToyBlocks-ROnRed-v0",
                num_envs=16,
                obs_mode="rgb+state",
                ignore_terminations=True,
                headless=True,
                rendering_mode="balanced",
                enable_cameras=True,
                record_video_path="eval_videos",
                record_episode_kwargs=dict(
                    save_trajectory=False,
                    info_on_video=False,
                ),
            ),
        ),
    ),
}