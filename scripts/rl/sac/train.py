from __future__ import annotations

import os

os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"

import copy
import dataclasses
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.optim as optim
import tqdm
from tensordict import TensorDict, from_module
from tensordict.nn import CudaGraphModule, TensorDictModule

from toyblocks.rl.agents.make import make_policy
from toyblocks.rl.agents.replay import (
    TORCHRL_REPLAY_BUFFER_SUFFIX,
    StateVisualAsyncReplayBuffer,
    TorchRLReplayBuffer,
)
from toyblocks.rl.agents.sac import Actor, CorrelatedActionNoise, Identity
from toyblocks.rl.agents.sac import Agent as SACAgent
from toyblocks.rl.envs.constants import PIXEL_OBS_KEYS
from toyblocks.rl.envs.make import make_env_from_config
from toyblocks.rl.logger.logger import Logger
from toyblocks.rl.models.builder import build_network_from_cfg
from toyblocks.rl.utils import config as config_utils
from toyblocks.rl.utils.stats_tracker import EpisodeStatsTracker

if TYPE_CHECKING:
    from .config import SACTrainConfig


def make_torchrl_rb(
    size: int,
    *,
    batch_size: int,
    storage_device: torch.device,
    output_device: torch.device,
    prefetch: int | None,
    pin_memory: bool,
    seed: int | None,
) -> TorchRLReplayBuffer:
    return TorchRLReplayBuffer(
        size,
        batch_size=batch_size,
        storage_device=storage_device,
        output_device=output_device,
        prefetch=prefetch,
        pin_memory=pin_memory,
        seed=seed,
    )


def make_async_rb(
    size: int,
    *,
    num_envs: int,
    horizon: int,
    sample_obs: TensorDict,
    act_dim: int,
    state_keys: list[str] | None,
    pixel_keys: list[str] | None,
    batch_size: int,
    pixel_device: torch.device,
    data_device: torch.device,
    output_device: torch.device,
    store_async: bool,
    prefetch_queue_len: int | None,
    seed: int | None,
) -> StateVisualAsyncReplayBuffer:
    return StateVisualAsyncReplayBuffer(
        size,
        num_envs=num_envs,
        horizon=horizon,
        sample_obs=sample_obs,
        act_dim=act_dim,
        state_keys=state_keys,
        pixel_keys=pixel_keys,
        batch_size=batch_size,
        pixel_device=pixel_device,
        data_device=data_device,
        output_device=output_device,
        store_async=store_async,
        prefetch_queue_len=prefetch_queue_len,
        seed=seed,
    )


RESUME_MARKER = "resume.json"


def _resume_target(config: SACTrainConfig) -> tuple[str, str | None] | None:
    """``(latest.pt path, W&B run id)`` left by an earlier ``--auto_resume`` attempt of this run
    (same ``logger.workspace``/``logger.exp_name``), or None."""
    exp_path = os.path.join(config.logger.workspace, config.logger.exp_name)
    ckpt_path = os.path.join(exp_path, "models", "latest.pt")
    marker_path = os.path.join(exp_path, RESUME_MARKER)
    if not (os.path.exists(ckpt_path) and os.path.exists(marker_path)):
        return None
    with open(marker_path) as f:
        marker: dict[str, str | None] = json.load(f)
    return ckpt_path, marker.get("wandb_id")


def main(config: SACTrainConfig):
    # background setup and seeding
    config.setup()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.deterministic = config.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and config.cuda else "cpu")
    use_amp = config.amp is not None
    use_fp16 = config.amp == "float16"
    if use_amp and device.type != "cuda":
        raise RuntimeError(f"AMP mode {config.amp!r} requires CUDA")
    if config.amp == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bfloat16 AMP is not supported by the selected CUDA device")
    autocast_dtype = {
        None: None,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[config.amp]

    ### Initialize logger ###
    # before Logger(): logger.clear_out would delete the checkpoint being resumed
    resume = _resume_target(config) if config.auto_resume else None
    if resume is not None:
        config.checkpoint, config.logger.wandb_id = resume
        config.logger.clear_out = False
        print(
            f"auto_resume: continuing from {config.checkpoint} (W&B run {config.logger.wandb_id})"
        )
    orig_config = copy.deepcopy(config)
    logger = Logger(config.logger)

    model_path = os.path.join(logger.workspace, logger.exp_name, "models")
    os.makedirs(model_path, exist_ok=True)
    if config.env.record_video_path is not None:
        config.env.record_video_path = os.path.join(
            logger.workspace, logger.exp_name, config.env.record_video_path
        )
    if config.eval_env.record_video_path is not None:
        config.eval_env.record_video_path = os.path.join(
            logger.workspace, logger.exp_name, config.eval_env.record_video_path
        )
    if (
        config.eval_env_train_distribution is not None
        and config.eval_env_train_distribution.record_video_path is not None
    ):
        config.eval_env_train_distribution.record_video_path = os.path.join(
            logger.workspace,
            logger.exp_name,
            config.eval_env_train_distribution.record_video_path,
        )

    ### Create Environments ###
    envs, env_meta = make_env_from_config(config.env)
    if config.eval_freq > 0:
        from toyblocks.rl.utils.evaluator import Evaluator

        def on_rendering_video_saved(video_id: int, mp4_path: Path) -> None:
            env_cfg = config.env.env_cfg
            logger.add_video(
                "eval/video",
                mp4_path,
                global_step,
                fps=round(1 / (env_cfg.decimation * env_cfg.sim.dt)),
            )

        def on_rendering_video_saved_train_distribution(video_id: int, mp4_path: Path) -> None:
            env_cfg = config.env.env_cfg
            logger.add_video(
                "eval_train_distribution/video",
                mp4_path,
                global_step,
                fps=round(1 / (env_cfg.decimation * env_cfg.sim.dt)),
            )

        evaluator, eval_env_meta = Evaluator.init(
            config.eval_env, on_rendering_video_saved=on_rendering_video_saved
        )
        if config.eval_env_train_distribution is not None:
            evaluator_train_distribution, eval_env_train_distribution_meta = Evaluator.init(
                config.eval_env_train_distribution,
                on_rendering_video_saved=on_rendering_video_saved_train_distribution,
            )

    # backfill the max episode steps of the env
    config.env.max_episode_steps = env_meta.max_episode_steps
    if config.eval_freq > 0:
        config.eval_env.max_episode_steps = eval_env_meta.max_episode_steps
        if config.eval_env_train_distribution is not None:
            config.eval_env_train_distribution.max_episode_steps = (
                eval_env_train_distribution_meta.max_episode_steps
            )
        if config.num_eval_steps is None:
            config.num_eval_steps = config.eval_env.max_episode_steps

    logger.init(config, orig_config)
    print("Config: ", config)
    if config.auto_resume:
        with open(os.path.join(logger.exp_path, RESUME_MARKER), "w") as f:
            json.dump(
                {"wandb_id": logger.run.id if logger.run is not None else None},
                f,
            )

    ### Load Checkpoint ###
    checkpoint = None
    if config.checkpoint:
        checkpoint = torch.load(config_utils.resolve_path(config.checkpoint), map_location=device)
    grad_scaler = torch.amp.GradScaler(device=device.type, enabled=use_fp16)
    if use_fp16 and checkpoint is not None and checkpoint.get("grad_scaler"):
        grad_scaler.load_state_dict(checkpoint["grad_scaler"])
    if use_fp16:
        grad_scaler.scale(torch.ones((), device=device))

    ### Create Agent ###
    agent = SACAgent(
        config.network,
        env_meta.sample_obs["policy"],
        env_meta.sample_acts,
        env_meta.single_act_space,
        device=device,
        num_q=config.sac.num_q,
        num_bins=config.sac.num_bins,
        min_v=config.sac.min_v,
        max_v=config.sac.max_v,
        log_std_min=config.sac.log_std_min,
        log_std_max=config.sac.log_std_max,
    )
    if checkpoint:
        agent.load_state_dict(checkpoint["agent"])

    q_optimizer = optim.Adam(
        list(agent.qnet_params.parameters()) + list(agent.shared_encoder.parameters()),
        lr=config.sac.q_lr,
        capturable=config.cudagraphs and not config.compile and not use_fp16,
    )
    actor_optimizer = optim.Adam(
        list(agent.actor.parameters()),
        lr=config.sac.policy_lr,
        capturable=config.cudagraphs and not config.compile and not use_fp16,
    )
    if checkpoint is not None:
        q_optimizer.load_state_dict(checkpoint["q_optimizer"])
        actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])

    # we don't store actor_detach in the Agent class since we don't need to save a duplicate actor set of weights
    actor_detach = Actor(
        config.network,
        (config.sac.log_std_min, config.sac.log_std_max),
        agent.shared_encoder(env_meta.sample_obs["policy"]).detach(),
        env_meta.sample_acts,
        env_meta.single_act_space,
        device=device,
    )
    from_module(agent.actor).data.to_module(actor_detach)
    action_noise = CorrelatedActionNoise(
        (config.env.num_envs, *env_meta.single_act_space.shape),
        zeta_mu=config.sac.actor_noise_zeta_mu,
        zeta_max=config.sac.actor_noise_zeta_max,
        device=device,
    )
    policy = TensorDictModule(
        actor_detach.get_action, in_keys=["obs", "noise"], out_keys=["action"]
    )
    # compile encoders
    if config.network.shared_backbone is not None:
        shared_encoder_detach, _ = build_network_from_cfg(
            config.network.shared_backbone, env_meta.sample_obs["policy"], device=device
        )
        from_module(agent.shared_encoder).data.to_module(shared_encoder_detach)
        shared_encoder = TensorDictModule(
            shared_encoder_detach.forward, in_keys=["obs"], out_keys=["obs"]
        )
    else:
        shared_encoder = Identity()

    if checkpoint is not None:
        agent.load_state_dict(checkpoint["agent"])
        q_optimizer.load_state_dict(checkpoint["q_optimizer"])
        actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])

    if config.eval_freq > 0:
        evaluator.set_policy(agent.actor, agent.shared_encoder)
        if config.eval_env_train_distribution is not None:
            evaluator_train_distribution.set_policy(agent.actor, agent.shared_encoder)

    # Automatic entropy tuning
    if config.sac.autotune:
        target_entropy = (
            -torch.prod(torch.Tensor(env_meta.single_act_space.shape).to(device)).item() / 2
        )  # * math.log(2 * math.pi * math.e * config.sac.target_sigma**2)
        log_alpha = torch.full((1,), math.log(config.sac.alpha), requires_grad=True, device=device)
        alpha = log_alpha.detach().exp()
        a_optimizer = optim.Adam(
            [log_alpha], lr=config.sac.alpha_lr, capturable=config.cudagraphs and not config.compile
        )
        if checkpoint is not None:
            log_alpha.data = checkpoint["log_alpha"]
            alpha.copy_(log_alpha.detach().exp())
            a_optimizer.load_state_dict(checkpoint["a_optimizer"])
    else:
        alpha = torch.as_tensor(config.sac.alpha, device=device)

    if isinstance(config.sac.reward_normalization, float):
        static_reward_scale = torch.as_tensor(
            config.sac.reward_normalization, dtype=torch.float64, device=device
        )
    elif config.sac.reward_normalization == "auto":
        reward_returns = torch.zeros(config.env.num_envs, dtype=torch.float64, device=device)
        reward_mean = torch.zeros((), dtype=torch.float64, device=device)
        reward_var = torch.ones((), dtype=torch.float64, device=device)
        reward_count = torch.zeros((), dtype=torch.float64, device=device)
        reward_max = torch.zeros((), dtype=torch.float64, device=device)
        if checkpoint is not None and "reward_normalizer" in checkpoint:
            reward_mean.copy_(checkpoint["reward_normalizer"]["mean"])
            reward_var.copy_(checkpoint["reward_normalizer"]["var"])
            reward_count.copy_(checkpoint["reward_normalizer"]["count"])
            reward_max.copy_(checkpoint["reward_normalizer"]["max"])

    sample_obs: TensorDict = TensorDict(
        env_meta.sample_obs["policy"], batch_size=(1,), device=device
    )
    sample_obs = sample_obs.repeat(config.env.num_envs)
    state_keys = [k for k in sample_obs.keys() if k not in PIXEL_OBS_KEYS]  # noqa: SIM118
    pixel_keys = [k for k in sample_obs.keys() if k in PIXEL_OBS_KEYS]  # noqa: SIM118
    pixel_device = torch.device(
        "cuda" if torch.cuda.is_available() and config.buffer.pixels_cuda else "cpu"
    )
    data_device = torch.device(
        "cuda" if torch.cuda.is_available() and config.buffer.data_cuda else "cpu"
    )

    online_batch_size = config.batch_size
    offline_rb = None
    if config.distill and config.distill.offline_data:
        offline_config = config.distill.offline_data
        offline_batch_size = round(config.batch_size * offline_config.sample_ratio)
        online_batch_size -= offline_batch_size
        if offline_config.save and offline_config.path is None:
            offline_config.path = Path(logger.exp_path) / "buffers" / "offline_data.pt"
        offline_path = (
            config_utils.resolve_path(offline_config.path)
            if offline_config.path is not None
            else None
        )
        offline_path_exists = offline_path is not None and offline_path.exists()

        if offline_path_exists and offline_path.suffix == TORCHRL_REPLAY_BUFFER_SUFFIX:
            if pixel_keys:
                raise ValueError("TorchRL offline replay buffers do not support pixel observations")
            offline_rb = make_torchrl_rb(
                offline_config.buffer_size,
                batch_size=offline_batch_size,
                storage_device=data_device,
                output_device=device,
                prefetch=config.buffer.prefetch_queue_len,
                pin_memory=data_device.type == "cpu",
                seed=config.seed + 12345,
            )
        else:
            offline_rb = make_async_rb(
                offline_config.buffer_size,
                num_envs=config.env.num_envs,
                horizon=env_meta.max_episode_steps,
                sample_obs=sample_obs,
                act_dim=env_meta.sample_acts.shape[1],
                state_keys=state_keys or None,
                pixel_keys=pixel_keys or None,
                batch_size=offline_batch_size,
                pixel_device=pixel_device,
                data_device=data_device,
                output_device=device,
                store_async=False,
                prefetch_queue_len=config.buffer.prefetch_queue_len,
                seed=config.seed + 12345,
            )

        if offline_path_exists:
            print("====== Load offline data ======", flush=True)
            offline_rb.load(offline_path)
            print("========== done load ==========", flush=True)
        else:
            assert config.distill.teacher_ckpt is not None, (
                "Offline data requires either a buffer path or a teacher checkpoint"
            )
            print("====== Collecting offline data from teacher ======", flush=True)
            teacher_policy = make_policy(
                config_utils.resolve_path(config.distill.teacher_ckpt),
                env_meta.sample_obs["teacher"],
                env_meta.sample_acts,
                env_meta.single_act_space,
                device,
            )
            teacher_reset_obs = envs.reset(seed=config.seed + 34567)[0]
            teacher_obs = teacher_reset_obs["teacher"]
            teacher_policy_obs = teacher_reset_obs["policy"]
            teacher_pbar = tqdm.trange(0, offline_rb.max_size, desc="offline data collected")
            while not offline_rb.is_full():
                teacher_actions = teacher_policy(teacher_obs)
                (
                    next_teacher_step_obs,
                    teacher_rewards,
                    teacher_terminations,
                    teacher_truncations,
                    teacher_infos,
                ) = envs.step(teacher_actions)
                next_teacher_policy_obs = next_teacher_step_obs["policy"]
                if isinstance(next_teacher_policy_obs, dict):
                    next_teacher_policy_obs = TensorDict(
                        next_teacher_policy_obs, batch_size=config.env.num_envs, device=device
                    )
                real_next_teacher_policy_obs = next_teacher_policy_obs.clone()

                need_final_obs = teacher_truncations | teacher_terminations
                if "final_info" in teacher_infos:
                    final_obs = teacher_infos["final_observation"]["policy"]
                    if isinstance(final_obs, dict):
                        final_obs = TensorDict(
                            final_obs, batch_size=config.env.num_envs, device=device
                        )
                    real_next_teacher_policy_obs[need_final_obs] = final_obs[need_final_obs]

                offline_rb.extend(
                    TensorDict(
                        {
                            "observations": teacher_policy_obs,
                            "next_observations": real_next_teacher_policy_obs,
                            "actions": teacher_actions,
                            "rewards": teacher_rewards,
                            "terminations": teacher_terminations,
                            "truncations": teacher_truncations,
                        },
                        batch_size=config.env.num_envs,
                        device=device,
                    )
                )
                teacher_obs = next_teacher_step_obs["teacher"]
                teacher_policy_obs = next_teacher_policy_obs
                teacher_pbar.update(config.env.num_envs)
            print("========== offline rb loaded ==========", flush=True)

            if offline_config.save:
                offline_path.parent.mkdir(parents=True, exist_ok=True)
                print(f"====== Saving offline data to {offline_path} ======", flush=True)
                offline_rb.save(offline_path)
                print("========== done save ==========", flush=True)

    if config.env.ignore_terminations:
        rb = make_async_rb(
            config.buffer.size,
            num_envs=config.env.num_envs,
            horizon=env_meta.max_episode_steps,
            sample_obs=sample_obs,
            act_dim=env_meta.sample_acts.shape[1],
            state_keys=state_keys or None,
            pixel_keys=pixel_keys or None,
            batch_size=online_batch_size,
            pixel_device=pixel_device,
            data_device=data_device,
            output_device=device,
            store_async=config.buffer.store_async,
            prefetch_queue_len=config.buffer.prefetch_queue_len,
            seed=config.seed + 23456,
        )
    else:
        rb = make_torchrl_rb(
            config.buffer.size,
            batch_size=online_batch_size,
            storage_device=data_device,
            output_device=device,
            prefetch=config.buffer.prefetch_queue_len,
            pin_memory=data_device.type == "cpu",
            seed=config.seed + 23456,
        )

    def batched_qf(params, buffers, encoded_obs, action, training):
        with (
            params.to_module(agent.qnet, preserve_module_state=False),
            buffers.to_module(
                agent.qnet,
                preserve_module_state=False,
            ),
        ):
            return agent.qnet(encoded_obs, action, training=training)

    def normalize_q_parameters():
        agent.shared_encoder.normalize_parameters()
        with (
            agent.qnet_params.to_module(agent.qnet, preserve_module_state=False),
            agent.qnet_buffers.to_module(
                agent.qnet,
                preserve_module_state=False,
            ),
        ):
            agent.qnet.normalize_parameters()

    def normalize_actor_parameters():
        agent.actor.normalize_parameters()

    def update_main(data):
        q_optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            obs_all = torch.cat([data["observations"], data["next_observations"]], dim=0)
            with torch.no_grad():
                next_state_actions, next_state_log_pi, _ = agent.actor.get_action_and_value(
                    agent.shared_encoder(data["next_observations"], training=False)
                )
                action_all = torch.cat([data["actions"], next_state_actions], dim=0)
                target_encoded_obs = agent.target_encoder(obs_all, training=True)
                target_q_values, target_log_probs = torch.vmap(
                    batched_qf, (0, 0, None, None, None)
                )(
                    agent.qnet_target_params,
                    agent.qnet_target_buffers,
                    target_encoded_obs,
                    action_all,
                    True,
                )
                batch_size = data.batch_size[0]
                if config.sac.num_q != config.sac.min_q:
                    selected_indices = data["selected_indices"][0]
                    next_q_values = target_q_values[:, batch_size:][selected_indices]
                    next_q_log_probs = target_log_probs[:, batch_size:][selected_indices]
                else:
                    next_q_values = target_q_values[:, batch_size:]
                    next_q_log_probs = target_log_probs[:, batch_size:]
                min_indices = next_q_values.argmin(dim=0)
                target_log_probs = torch.gather(
                    next_q_log_probs,
                    dim=0,
                    index=min_indices.reshape(1, -1, 1).expand(1, -1, config.sac.num_bins),
                ).squeeze(0)

                atoms = agent.qnet_buffers["atoms"][0].reshape(1, -1)
                if config.sac.bootstrap == "always":
                    stop_bootstrap = torch.zeros_like(data["terminations"])
                elif config.sac.bootstrap == "truncate":
                    stop_bootstrap = data["terminations"] & ~data["truncations"]
                elif config.sac.bootstrap == "never":
                    stop_bootstrap = data["terminations"] | data["truncations"]
                else:
                    raise NotImplementedError(f"{config.sac.bootstrap=} not implemented")
                target_atoms = data["rewards"].reshape(-1, 1) + (
                    (~stop_bootstrap.reshape(-1, 1)).float()
                    * config.sac.gamma
                    * (atoms - alpha * next_state_log_pi)
                )
                clipped_target_atoms = target_atoms.clamp(config.sac.min_v, config.sac.max_v)
                clip_percentage = (
                    ((target_atoms < config.sac.min_v) | (target_atoms > config.sac.max_v))
                    .float()
                    .mean()
                )
                b = (clipped_target_atoms - config.sac.min_v) / (
                    (config.sac.max_v - config.sac.min_v) / (config.sac.num_bins - 1)
                )
                lower = b.floor().long()
                upper = (lower + 1).clamp(max=config.sac.num_bins - 1)
                frac = b - lower
                target_distribution = target_log_probs.exp()
                target_probs = torch.zeros_like(target_distribution).scatter_add(
                    1, lower, target_distribution * (1.0 - frac)
                )
                target_probs = target_probs.scatter_add(1, upper, target_distribution * frac)

            encoded_obs = agent.shared_encoder(obs_all, training=True)
            _, qf_log_probs = torch.vmap(batched_qf, (0, 0, None, None, None))(
                agent.qnet_params,
                agent.qnet_buffers,
                encoded_obs,
                action_all,
                True,
            )
            qf_loss = -(target_probs * qf_log_probs[:, :batch_size]).sum(-1).mean(-1).sum()

        if use_fp16:
            grad_scaler.scale(qf_loss).backward()
        else:
            qf_loss.backward()
            q_optimizer.step()
            normalize_q_parameters()
        return TensorDict(qf_loss=qf_loss.detach(), q_clip_percentage=clip_percentage.detach())

    def update_pol(data):
        actor_optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            with torch.no_grad():
                encoded_obs = agent.shared_encoder(data["observations"], training=False)
            pi, log_pi, _ = agent.actor.get_action_and_value(encoded_obs, training=True)
            agent.qnet_params.requires_grad_(False)
            qf_pi, _ = torch.vmap(batched_qf, (0, 0, None, None, None))(
                agent.qnet_params,
                agent.qnet_buffers,
                encoded_obs,
                pi,
                False,
            )
            agent.qnet_params.requires_grad_(True)
            if config.sac.ensemble_reduction == "min":
                qf = qf_pi.min(0).values
            elif config.sac.ensemble_reduction == "mean":
                qf = qf_pi.mean(0)
            else:
                raise ValueError(f"Invalid ensembling reduction: {config.sac.ensemble_reduction}")
            actor_loss = ((alpha * log_pi) - qf.unsqueeze(-1)).mean()

        if use_fp16:
            grad_scaler.scale(actor_loss).backward()
        else:
            actor_loss.backward()
            actor_optimizer.step()
            normalize_actor_parameters()

        alpha_loss = torch.zeros_like(actor_loss)
        if config.sac.autotune:
            a_optimizer.zero_grad()
            alpha_loss = (-log_alpha.exp() * (log_pi.detach() + target_entropy)).mean()

            alpha_loss.backward()
            a_optimizer.step()
        return TensorDict(
            alpha=alpha.detach(), actor_loss=actor_loss.detach(), alpha_loss=alpha_loss.detach()
        )

    normalize_q_after_step = normalize_q_parameters
    normalize_actor_after_step = normalize_actor_parameters
    if config.compile:
        mode = None  # "reduce-overhead" if not args.cudagraphs else None
        update_main = torch.compile(update_main, mode=mode)
        update_pol = torch.compile(update_pol, mode=mode)
        if use_fp16:
            normalize_q_after_step = torch.compile(normalize_q_after_step, mode=mode)
            normalize_actor_after_step = torch.compile(normalize_actor_after_step, mode=mode)
        action_noise = torch.compile(action_noise, mode=mode)
        policy = torch.compile(policy, mode=mode)
        # eval_policy = torch.compile(eval_policy, mode=mode)
        shared_encoder = torch.compile(shared_encoder, mode=mode)

    if config.cudagraphs:
        update_main = CudaGraphModule(
            update_main, in_keys=[], out_keys=[], warmup=config.cudagraphs_warmup
        )
        update_pol = CudaGraphModule(
            update_pol, in_keys=[], out_keys=[], warmup=config.cudagraphs_warmup
        )
        if use_fp16:
            normalize_q_after_step = CudaGraphModule(
                normalize_q_after_step,
                warmup=config.cudagraphs_warmup,
                device=device,
            )
            normalize_actor_after_step = CudaGraphModule(
                normalize_actor_after_step,
                warmup=config.cudagraphs_warmup,
                device=device,
            )
        action_noise = CudaGraphModule(action_noise, warmup=config.cudagraphs_warmup, device=device)
        policy = CudaGraphModule(policy, warmup=config.cudagraphs_warmup, device=device)
        # shared_encoder = CudaGraphModule(shared_encoder)
        req_cudagraph_steps = config.cudagraphs_warmup + 1
        n_cudagraph_steps = dict(update_main=0, update_pol=0, action_noise=0, policy=0)
        if use_fp16:
            n_cudagraph_steps.update(normalize_q=0, normalize_actor=0)
        done_capturing = False
    else:
        done_capturing = True

    if done_capturing:
        rb.start_async()
        if offline_rb:
            offline_rb.start_async()

    # TRY NOT TO MODIFY: start the game
    obs = envs.reset(seed=config.seed)[0][
        "policy"
    ]  # in Gymnasium, seed is given to reset() instead of seed()
    stats_tracker = EpisodeStatsTracker(config.env.num_envs, device)
    global_step = logger.current_step
    if resume is not None:
        # W&B drops steps below its last logged one; without W&B the checkpoint holds the count
        global_step = max(global_step, int(checkpoint.get("global_step", 0)))
    global_update = 0
    # learning_has_started = global_step > config.learning_starts
    # NOTE: we should recollect some online samples when resuming
    learning_has_started = False
    config.num_iterations = (config.total_timesteps - global_step) // config.steps_per_iteration

    def check_freq(freq):
        return (global_step % freq < config.steps_per_iteration) or (
            iteration == config.num_iterations
        )

    def save(ckpt_name):
        ckpt_dict = dict(
            agent=agent.state_dict(),
            q_optimizer=q_optimizer.state_dict(),
            actor_optimizer=actor_optimizer.state_dict(),
            #
            policy_type="sac",
            agent_kwargs=dict(
                num_q=config.sac.num_q,
                num_bins=config.sac.num_bins,
                min_v=config.sac.min_v,
                max_v=config.sac.max_v,
                log_std_min=config.sac.log_std_min,
                log_std_max=config.sac.log_std_max,
            ),
            network_config=dataclasses.asdict(config.network),
            global_step=global_step,
        )
        if use_fp16:
            ckpt_dict["grad_scaler"] = grad_scaler.state_dict()
        if config.sac.autotune:
            ckpt_dict.update(
                alpha=alpha.data,
                log_alpha=log_alpha.data,
                a_optimizer=a_optimizer.state_dict(),
            )
        if config.sac.reward_normalization == "auto":
            ckpt_dict["reward_normalizer"] = dict(
                mean=reward_mean,
                var=reward_var,
                count=reward_count,
                max=reward_max,
            )
        save_path = os.path.join(model_path, ckpt_name)
        # write then rename: a preemption mid-save must not leave a truncated latest.pt to resume
        tmp_path = save_path + ".tmp"
        torch.save(ckpt_dict, tmp_path)
        os.replace(tmp_path, save_path)
        print(f"model saved to {save_path}")
        if logger.run is not None:
            logger.run.save(save_path, base_path=model_path, policy="now")

    pbar = tqdm.tqdm(range(config.total_timesteps))
    cumulative_times = defaultdict(float)
    start_time = time.perf_counter()
    print("=== Starting SAC Training ===")
    for iteration in range(1, config.num_iterations + 1):  # noqa: B007
        if not done_capturing:
            done_capturing = all(v >= req_cudagraph_steps for v in n_cudagraph_steps.values())
            if done_capturing:
                rb.start_async()
                if offline_rb:
                    offline_rb.start_async()

        if config.eval_freq > 0 and check_freq(config.eval_freq) and done_capturing:
            agent.eval()
            stime = time.perf_counter()

            eval_metrics = evaluator.run(config.num_eval_steps)
            for k, mean in eval_metrics.items():
                if logger is not None:
                    logger.add_scalar(f"eval/{k}", mean, global_step)
            if config.eval_env_train_distribution is not None:
                eval_metrics_train_distribution = evaluator_train_distribution.run(
                    config.num_eval_steps
                )
                for k, mean in eval_metrics_train_distribution.items():
                    if logger is not None:
                        logger.add_scalar(f"eval_train_distribution/{k}", mean, global_step)
            pbar.set_description(
                f"success_once: {eval_metrics['success_once']:.2f}, "
                f"return: {eval_metrics['return']:.2f}"
            )
            agent.train()
            if logger is not None:
                eval_time = time.perf_counter() - stime
                cumulative_times["eval_time"] += eval_time
                logger.add_scalar("time/eval_time", eval_time, global_step)

        if config.save_freq > 0 and check_freq(config.save_freq):
            save("latest.pt")
            if config.save_model_backups:
                save(f"ckpt_{global_step}.pt")
        rollout_time = time.perf_counter()
        for _ in range(config.steps_per_env_per_iteration):
            global_step += 1 * config.env.num_envs

            if not learning_has_started:
                actions = torch.tensor(
                    env_meta.act_space.sample(), dtype=torch.float32, device=device
                )
            else:
                actions = policy(
                    obs=shared_encoder(obs=obs),
                    noise=action_noise(),
                )  # for some reason obs=obs is needed here, but not later
                if not done_capturing:
                    n_cudagraph_steps["action_noise"] += 1
                    n_cudagraph_steps["policy"] += 1

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, rewards, terminations, truncations, infos = envs.step(actions)
            if "final_info" in infos and "stats" in infos["final_info"]:
                stats_tracker.update(infos["final_info"]["stats"])
            elif "stats" in infos:
                stats_tracker.update(infos["stats"])
            next_obs = next_obs["policy"]
            if isinstance(next_obs, dict):
                next_obs = TensorDict(next_obs, batch_size=config.env.num_envs, device=device)
            real_next_obs = next_obs.clone()

            need_final_obs = truncations | terminations  # always need final obs when episode ends
            if config.sac.reward_normalization == "auto":
                reward_returns.mul_(config.sac.gamma)
                reward_returns.add_(rewards)
                reward_max.copy_(torch.maximum(reward_max, reward_returns.abs().max()))
                batch_var, batch_mean = torch.var_mean(reward_returns, correction=0)
                batch_count = reward_returns.numel()
                delta = batch_mean - reward_mean
                total_count = reward_count + batch_count
                reward_var.copy_(
                    (
                        reward_var * (reward_count + 1e-4)
                        + batch_var * batch_count
                        + delta.square() * reward_count * batch_count / total_count
                    )
                    / total_count
                )
                reward_mean.add_(delta * batch_count / total_count)
                reward_count.copy_(total_count)
                reward_returns.masked_fill_(need_final_obs, 0)
            if "final_info" in infos:
                final_info = infos["final_info"]
                done_mask = infos["_final_info"]
                final_obs = infos["final_observation"]["policy"]
                if isinstance(final_obs, dict):
                    final_obs = TensorDict(final_obs, batch_size=config.env.num_envs, device=device)
                real_next_obs[need_final_obs] = final_obs[need_final_obs]
                for k, v in final_info["episode"].items():
                    logger.add_scalar(f"train/{k}", v[done_mask].float().mean(), global_step)
                stats_tracker.pop_and_log(done_mask, logger, global_step, prefix="train_stats")

            transition = TensorDict(
                {
                    "observations": obs,
                    "next_observations": real_next_obs,
                    "actions": actions.detach(),
                    "rewards": rewards,
                    "terminations": terminations,
                    "truncations": truncations,
                },
                batch_size=config.env.num_envs,
                device=device,
            )
            rb.extend(transition)

            obs = next_obs
        rollout_time = time.perf_counter() - rollout_time
        cumulative_times["rollout_time"] += rollout_time
        pbar.update(config.steps_per_iteration)

        if global_step < config.learning_starts:
            continue

        update_time = time.perf_counter()
        learning_has_started = True
        for _ in range(config.grad_steps_per_iteration):
            global_update += 1

            if offline_rb:
                online_data = rb.sample()
                offline_data = offline_rb.sample()
                data = torch.cat([online_data, offline_data], dim=0)
            else:
                data = rb.sample()

            if config.sac.reward_normalization is not None:
                if config.sac.reward_normalization == "auto":
                    reward_scale = torch.maximum(
                        (reward_var + 1e-8).sqrt(),
                        reward_max / max(abs(config.sac.min_v), abs(config.sac.max_v)),
                    ).to(data["rewards"])
                else:
                    reward_scale = static_reward_scale.to(data["rewards"])
                data["rewards"] = data["rewards"] / reward_scale
            if config.sac.num_q != config.sac.min_q:
                data["selected_indices"] = torch.randperm(config.sac.num_q, device=device)[
                    : config.sac.min_q
                ].expand(data.batch_size[0], -1)

            metrics = update_main(data)
            if use_fp16:
                grad_scaler.step(q_optimizer)
                grad_scaler.update()
                normalize_q_after_step()
            if not done_capturing:
                n_cudagraph_steps["update_main"] += 1
                if use_fp16:
                    n_cudagraph_steps["normalize_q"] += 1

            if global_update % config.sac.policy_frequency == 0:
                metrics.update(update_pol(data))
                if use_fp16:
                    grad_scaler.step(actor_optimizer)
                    grad_scaler.update()
                    normalize_actor_after_step()
                if not done_capturing:
                    n_cudagraph_steps["update_pol"] += 1
                    if use_fp16:
                        n_cudagraph_steps["normalize_actor"] += 1
                if config.sac.autotune:
                    alpha.copy_(log_alpha.detach().exp())

            # update the target networks
            if global_update % config.sac.target_network_frequency == 0:
                with torch.no_grad():
                    for target_param, online_param in zip(
                        agent.target_encoder.parameters(), agent.shared_encoder.parameters()
                    ):
                        target_param.lerp_(online_param, config.sac.tau)

                    # lerp is defined as x' = x + w (y-x), which is equivalent to x' = (1-w) x + w y
                    agent.qnet_target_params.lerp_(agent.qnet_params.data, config.sac.tau)

        update_time = time.perf_counter() - update_time
        cumulative_times["update_time"] += update_time

        for k, v in metrics.items():
            logger.add_scalar(f"losses/{k}", v, global_step)
        if config.sac.reward_normalization is not None:
            logger.add_scalar("losses/reward_scale", reward_scale, global_step)
        logger.add_scalar(
            "time/SPS", int(global_step / (time.perf_counter() - start_time)), global_step
        )
        logger.add_scalar("time/step", global_step, global_step)
        logger.add_scalar("time/update_time", update_time, global_step)
        logger.add_scalar("time/rollout_time", rollout_time, global_step)
        logger.add_scalar(
            "time/rollout_fps", config.steps_per_iteration / rollout_time, global_step
        )
        for k, v in cumulative_times.items():
            logger.add_scalar(f"time/total_{k}", v, global_step)
        logger.add_scalar(
            "time/total_rollout+update_time",
            cumulative_times["rollout_time"] + cumulative_times["update_time"],
            global_step,
        )
        if config.max_time_s is not None:
            if sum(cumulative_times.values()) > config.max_time_s:
                print(f"=== Exceeded {config.max_time_s} seconds, ending training early ===")
                break
    save("final_ckpt.pt")
    logger.close()
    envs.close()
    if config.eval_freq > 0:
        evaluator.close()
        if config.eval_env_train_distribution is not None:
            evaluator_train_distribution.close()
    rb.close()
    if offline_rb is not None:
        offline_rb.close()


if __name__ == "__main__":
    from toyblocks.rl.utils.config import config_cli

    from .config import toyblocks_configs

    config: SACTrainConfig = config_cli(toyblocks_configs)

    from toyblocks.cli.isaac_app import launch_app_no_cli

    simulation_app = launch_app_no_cli(
        headless=config.env.headless,
        enable_cameras=config.env.enable_cameras,
        device=config.env.device,
        experience=config.env.experience,
        kit_args=config.env.kit_args,
        rendering_mode=config.env.rendering_mode,
    )

    main(config)

    simulation_app.close()
    print(f"Successfully trained {config.env.task} with SAC, gracefully shut down.")