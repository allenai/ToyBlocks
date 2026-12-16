import copy
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal

from toyblocks.rl.agents.sac import SACNetworkConfig
from toyblocks.rl.envs.constants import ENV_POLICY_KEYS, PIXEL_OBS_KEYS
from toyblocks.rl.envs.make import EnvConfig
from toyblocks.rl.envs.wrappers import MakeObsWrapper, StateResetWrapper
from toyblocks.rl.logger.logger import LoggerConfig
from toyblocks.rl.models.types import NetworkConfig
from toyblocks.rl.utils import config as config_utils


@dataclass
class SACHyperparametersConfig:
    gamma: float = 0.8
    """the discount factor gamma"""
    reward_normalization: Literal["auto"] | float | None = "auto"
    """how to scale rewards before computing TD targets: "auto" normalizes by the running
    standard deviation of discounted returns, a float uses that fixed scale (e.g. 1/(1-gamma)
    when rewards are known to be bounded in [0, 1] and bootstrapping never stops at episode
    ends), and None disables reward scaling entirely"""
    bootstrap: Literal["always", "truncate", "never"] = "truncate"
    """when to bootstrap the TD target"""
    tau: float = 0.005
    """target smoothing coefficient"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 3e-4
    """the learning rate of the Q network network optimizer"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    target_network_frequency: int = 2
    """the frequency of updates for the target nerworks"""
    alpha: float = 0.01
    """Entropy regularization coefficient."""
    # target_sigma: float = 0.15
    # """temp target sigma to scale target entropy"""
    alpha_lr: float = 3e-4
    """the learning rate of the entropy coefficient optimizer"""
    autotune: bool = True
    """automatic tuning of the entropy coefficient"""
    ensemble_reduction: str = "min"
    """the reduction to use for ensembling the Q-values when updating the actor. min is the original SAC implementation, mean function is used by REDQ"""
    min_q: int = 2
    """num Q for min Q-target"""
    num_q: int = 2
    """num Q-functions in ensemble"""
    num_bins: int = 101
    """number of atoms in the categorical critic"""
    min_v: float = -5.0
    """minimum categorical critic support; tune this to the raw discounted-return scale"""
    max_v: float = 5.0
    """maximum categorical critic support; tune this to the raw discounted-return scale"""
    log_std_max: float = 2.0
    """the maximum value of the log std"""
    log_std_min: float = -10.0
    """the minimum value of the log std"""
    actor_noise_zeta_mu: float = 2.0
    """exponent of the truncated zeta distribution used for FlashSAC action-noise repetition"""
    actor_noise_zeta_max: int = 16
    """maximum number of environment steps for which FlashSAC repeats one action-noise sample"""

    def __post_init__(self):
        assert self.num_bins > 1, "categorical critic requires at least two atoms"
        assert self.min_v < self.max_v, "categorical critic support must have min_v < max_v"
        assert 0 < self.min_q <= self.num_q, "min_q must be between one and num_q"
        assert self.actor_noise_zeta_mu > 0, "actor_noise_zeta_mu must be positive"
        assert self.actor_noise_zeta_max >= 1, "actor_noise_zeta_max must be at least one"
        if self.num_q > 2:
            assert self.ensemble_reduction == "mean", (
                "large Q-ensembles should use mean ensemble reduction"
            )


@dataclass
class BufferConfig:
    size: int = 1_024_000
    """the replay memory buffer size"""
    data_cuda: bool = False
    """if toggled, sample and state data will default to cuda:current, else cpu"""
    pixels_cuda: bool = False
    """if toggled, pixel data will default to cuda:current, else cpu"""
    store_async: bool = True
    """store batches in buffer async"""
    prefetch_queue_len: int | None = 4
    """prefetch queue length for async buffer sampling, disabled if None"""


@dataclass
class OfflineDataConfig:
    sample_ratio: float = 0.1
    """ratio of buffer offline data uses when sampling"""
    buffer_size: int = 1_024_000
    """size of offline buffer"""

    path: str | Path | None = None
    """path to load offline data from. If it doesn't exist yet (e.g. teacher-collected data with
    save=True and no path given), it is used as the save destination instead"""
    save: bool = False
    """if toggled and offline data is collected from a teacher rollout (i.e. path does not exist),
    save the resulting buffer to path so it can be reused without recollecting. If path is None,
    it is filled in at train time with a default path under the run's exp directory"""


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
class DistillConfig:
    offline_data: OfflineDataConfig | None = None
    """offline data config for rlpd"""
    state_reset: StateResetConfig | None = None
    """offline reset config for state reset distillation"""
    teacher_ckpt: str | Path | None = None
    """path to a teacher policy checkpoint, used to fill the offline buffer via teacher rollout
    when offline_data.path is not provided, or (later) for state reset collection"""
    teacher_obs_key: str | None = None
    """obs key for the teacher policy from dict obs; required if teacher_ckpt is set"""
    teacher_pixel_stack: int = 1
    """number of observations stacked for every teacher pixel observation key"""
    teacher_pixel_latency: tuple[int, int] = (0, 0)
    """teacher pixel latency in timesteps, sampled per-env"""
    teacher_state_stack: int = 1
    """number of observations stacked for the teacher state observation key"""
    teacher_state_latency: tuple[int, int] = (0, 0)
    """teacher state latency in timesteps, sampled per-env"""


EmptyEnvConfig = config_utils.empty_shell(EnvConfig)


@dataclass
class SACTrainConfig:
    seed: int
    """seed for the experiment"""
    env: EnvConfig
    """training environment configuration"""
    eval_env: EmptyEnvConfig = field(default_factory=EmptyEnvConfig)  # type: ignore
    """evaluation overrides applied to the resolved training environment"""
    eval_env_train_distribution: EmptyEnvConfig | None = None  # type: ignore
    """optional training-distribution evaluation overrides"""
    network: SACNetworkConfig = field(default_factory=SACNetworkConfig)
    """actor critic neural net configurations"""
    logger: LoggerConfig = field(default_factory=LoggerConfig)
    """logger configurations"""
    sac: SACHyperparametersConfig = field(default_factory=SACHyperparametersConfig)
    """sac hyperparameters"""

    policy_obs_key: str = "state"
    """obs key for training policy from dict obs"""
    pixel_stack: int = 1
    """number of observations stacked for every pixel observation key"""
    pixel_latency: tuple[int, int] = (0, 0)
    """pixel latency in timesteps, sampled per-env"""
    state_stack: int = 1
    """number of observations stacked for the state observation key"""
    state_latency: tuple[int, int] = (0, 0)
    """state latency in timesteps, sampled per-env"""

    total_timesteps: int = 10_000_000
    """total timesteps to train for"""
    steps_per_env_per_iteration: int = 1
    """number of steps per environment per training iteration (also known as number of parallel env steps)"""
    grad_steps_per_iteration: int = 2
    """number of gradient steps per training iteration"""
    batch_size: int = 2048
    """the batch size of sample from the replay memory"""
    learning_starts: int | None = None
    """timestep to start learning"""

    buffer: BufferConfig = field(default_factory=BufferConfig)
    """replay buffer config"""
    distill: DistillConfig | None = None
    """teacher-student distill config, disabled if None"""

    # to be filled in runtime
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""
    steps_per_iteration: int = 0
    """number of environment samples collected per training iteration (computed in runtime)"""
    utd: float = 0.0
    """the update to data ratio (computed in runtime)"""
    per_env_buffer_size: int = 0
    """the replay memory buffer size per environment (computed in runtime)"""

    eval_freq: int = 5_120_000
    """evaluation frequency in terms of timesteps"""
    save_freq: int | None = None
    """checkpoint save frequency in terms of timesteps. None -> eval_freq (or env.num_envs * 10_000 if eval is disabled); 0 disables periodic saves"""

    num_eval_steps: int | None = None
    """the number of steps to run in each evaluation environment during evaluation"""
    save_model_backups: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    checkpoint: str | None = None
    """path to a pretrained checkpoint file to start training from"""
    auto_resume: bool = False
    """if an earlier --auto_resume attempt of this run (e.g. one that crashed or was killed) left
    models/latest.pt in the experiment directory, continue from it and from its W&B run instead of
    starting over; logger.clear_out is skipped when resuming"""

    max_time_s: int | None = None
    """the maximum time to run the training for. If not specified, the training will run until total_timesteps"""

    cudagraphs: bool = True
    """whether to use cudagraphs"""
    cudagraphs_warmup: int = 2
    """warmup steps for cudagraphs"""
    compile: bool = True
    """whether to use torch.compile"""
    amp: Literal["bfloat16", "float16"] | None = None
    """mixed-precision mode for actor and critic updates"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""

    name: str = "sac"

    def __post_init__(self):
        self.steps_per_iteration = self.steps_per_env_per_iteration * self.env.num_envs
        self.utd = self.grad_steps_per_iteration / self.steps_per_iteration
        self.per_env_buffer_size = self.buffer.size // self.env.num_envs
        self.num_iterations = self.total_timesteps // self.steps_per_iteration
        self.replay_ratio = (
            self.grad_steps_per_iteration * self.batch_size / self.steps_per_iteration
        )
        self.target_network_updates_per_iteration = (
            self.grad_steps_per_iteration / self.sac.target_network_frequency
        )

    def setup(self):
        """run any code before any of the SAC training script runs"""

        self.eval_env: EnvConfig = config_utils.apply_overrides(self.env, self.eval_env)
        assert self.eval_env.ignore_terminations is True, (
            "Evaluation environments must ignore terminations for fair evals"
        )

        if self.save_freq is None:
            self.save_freq = self.eval_freq if self.eval_freq > 0 else self.env.num_envs * 10_000
        if self.eval_env_train_distribution is not None:
            self.eval_env_train_distribution: EnvConfig = config_utils.apply_overrides(
                self.env, self.eval_env_train_distribution
            )
            assert self.eval_env_train_distribution.ignore_terminations is True, (
                "Evaluation environments must ignore terminations for fair evals"
            )

        for network_cfg in (
            self.network.actor,
            self.network.actor_input_proj,
            self.network.critic,
            self.network.critic_input_proj,
        ):
            if network_cfg is None:
                continue
            if network_cfg.type in ("flashsac_mlp", "xqc_mlp"):
                network_cfg.arch_cfg["batch_norm_momentum"] = max(
                    1 - (1 - 0.02) ** (1 / self.grad_steps_per_iteration), 0.001
                )

        if self.num_eval_steps is not None:
            self.eval_env.record_episode_kwargs["max_steps_per_video"] = self.num_eval_steps
            if self.eval_env_train_distribution is not None:
                self.eval_env_train_distribution.record_episode_kwargs["max_steps_per_video"] = (
                    self.num_eval_steps
                )

        if self.learning_starts is None:
            self.learning_starts = self.env.num_envs * 32

        assert not any(
            isinstance(x, MakeObsWrapper)
            or (
                isinstance(x, partial)
                and isinstance(x.func, type)
                and issubclass(x.func, MakeObsWrapper)
            )
            for x in [
                self.env.wrappers,
                self.eval_env.wrappers,
                *(
                    [self.eval_env_train_distribution.wrappers]
                    if self.eval_env_train_distribution is not None
                    else []
                ),
            ]
        )
        policy_obs_keys = ENV_POLICY_KEYS[self.env.task][self.policy_obs_key]
        policy_obs_keys_by_key = {"policy": policy_obs_keys}
        assert 0 <= self.pixel_latency[0] <= self.pixel_latency[1], self.pixel_latency
        assert 0 <= self.state_latency[0] <= self.state_latency[1], self.state_latency
        stack_keys = [
            ("policy", key, self.pixel_stack, tuple(self.pixel_latency))
            for key in policy_obs_keys
            if key in PIXEL_OBS_KEYS
        ]
        if any(key not in PIXEL_OBS_KEYS for key in policy_obs_keys):
            stack_keys.append(("policy", "state", self.state_stack, tuple(self.state_latency)))

        if self.distill and self.distill.teacher_obs_key is not None:
            teacher_obs_keys = ENV_POLICY_KEYS[self.env.task][self.distill.teacher_obs_key]
            policy_obs_keys_by_key["teacher"] = teacher_obs_keys
            assert (
                0 <= self.distill.teacher_pixel_latency[0] <= self.distill.teacher_pixel_latency[1]
            ), self.distill.teacher_pixel_latency
            assert (
                0 <= self.distill.teacher_state_latency[0] <= self.distill.teacher_state_latency[1]
            ), self.distill.teacher_state_latency
            stack_keys += [
                (
                    "teacher",
                    key,
                    self.distill.teacher_pixel_stack,
                    tuple(self.distill.teacher_pixel_latency),
                )
                for key in teacher_obs_keys
                if key in PIXEL_OBS_KEYS
            ]
            if any(key not in PIXEL_OBS_KEYS for key in teacher_obs_keys):
                stack_keys.append(
                    (
                        "teacher",
                        "state",
                        self.distill.teacher_state_stack,
                        tuple(self.distill.teacher_state_latency),
                    )
                )

        make_obs_wrapper_cls = partial(
            MakeObsWrapper,
            policy_obs_keys=policy_obs_keys_by_key,
            stack_keys=stack_keys,
        )
        self.env.wrappers.append(make_obs_wrapper_cls)
        self.eval_env.wrappers.append(make_obs_wrapper_cls)
        if self.eval_env_train_distribution is not None:
            self.eval_env_train_distribution.wrappers.append(make_obs_wrapper_cls)

        if self.distill and self.distill.state_reset:
            assert len(self.distill.state_reset.state_filepaths) > 0, (
                "state_filepaths must contain at least one path"
            )
            self.distill.state_reset.state_filepaths = [
                Path(path) for path in self.distill.state_reset.state_filepaths
            ]
            for path in self.distill.state_reset.state_filepaths:
                assert path.exists(), f"State reset file does not exist: {path}"

            state_reset_wrapper_cls = partial(
                StateResetWrapper,
                state_filepaths=self.distill.state_reset.state_filepaths,
                buffer_device=self.distill.state_reset.buffer_device,
                sample_dr=self.distill.state_reset.sample_dr,
                is_relative=self.distill.state_reset.is_relative,
            )
            self.env.wrappers.append(state_reset_wrapper_cls)
            if self.eval_env_train_distribution is not None:
                self.eval_env_train_distribution.wrappers.append(state_reset_wrapper_cls)

        if self.distill and self.distill.offline_data:
            if self.distill.offline_data.path is not None:
                self.distill.offline_data.path = Path(self.distill.offline_data.path)
            if (
                self.distill.offline_data.path is None
                or not config_utils.resolve_path(self.distill.offline_data.path).exists()
            ):
                assert self.distill.teacher_ckpt is not None, (
                    "Offline data requires either an existing buffer path to load, or a "
                    "teacher checkpoint to collect from"
                )

        if self.distill and self.distill.teacher_ckpt is not None:
            assert self.distill.teacher_obs_key is not None, (
                "teacher_obs_key must be set when teacher_ckpt is provided"
            )
            self.distill.teacher_ckpt = Path(self.distill.teacher_ckpt)
            assert config_utils.resolve_path(self.distill.teacher_ckpt).exists(), (
                f"Teacher checkpoint does not exist: {self.distill.teacher_ckpt}"
            )


toyblocks_configs: dict[str, tuple[str, SACTrainConfig]] = {
    "toyblocks-state": (
        "ToyBlocks State based SAC training",
        SACTrainConfig(
            seed=0,
            policy_obs_key="state",
            buffer=BufferConfig(size=10_240_000),
            amp="float16",
            env=EnvConfig(
                task="ToyBlocks-ROnRed-v0",
                num_envs=1024,
                ignore_terminations=True,
                headless=True,
            ),
            eval_env=EmptyEnvConfig(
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
            network=SACNetworkConfig(
                actor=NetworkConfig(
                    type="rezero_mlp",
                    arch_cfg=dict(
                        n_blocks=2,
                        block_feature_dim=128,
                        output_mode="activation",
                    ),
                ),
                critic=NetworkConfig(
                    type="rezero_mlp",
                    arch_cfg=dict(
                        n_blocks=2,
                        block_feature_dim=256,
                        output_mode="activation",
                    ),
                ),
            ),
        ),
    ),
}


def _add_train_distribution_eval(config: SACTrainConfig) -> None:
    eval_env = copy.deepcopy(config.eval_env)
    eval_env.record_video_path = "eval_videos_train_distribution"
    config.eval_env_train_distribution = eval_env


_cfg_name = "toyblocks-state-distill-offline_data"
toyblocks_configs[_cfg_name] = (
    "ToyBlocks state-based training with offline data",
    copy.deepcopy(toyblocks_configs["toyblocks-state"][1]),
)
toyblocks_configs[_cfg_name][1].distill = DistillConfig(
    offline_data=OfflineDataConfig(),
)

_cfg_name = "toyblocks-state-distill-state_reset"
toyblocks_configs[_cfg_name] = (
    "ToyBlocks state-based training with state resets",
    copy.deepcopy(toyblocks_configs["toyblocks-state"][1]),
)
toyblocks_configs[_cfg_name][1].distill = DistillConfig(
    state_reset=StateResetConfig(),
)
_add_train_distribution_eval(toyblocks_configs[_cfg_name][1])

_cfg_name = "toyblocks-state-distill-offline_data+state_reset"
toyblocks_configs[_cfg_name] = (
    "ToyBlocks state-based training with offline data and state resets",
    copy.deepcopy(toyblocks_configs["toyblocks-state"][1]),
)
toyblocks_configs[_cfg_name][1].distill = DistillConfig(
    offline_data=OfflineDataConfig(),
    state_reset=StateResetConfig(),
)
_add_train_distribution_eval(toyblocks_configs[_cfg_name][1])