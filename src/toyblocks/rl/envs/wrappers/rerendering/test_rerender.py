"""Visual check of the rerendering pipeline: roll a state-based policy (e.g. sac_flip.pt)
under full visual + camera randomization and save per-env camera videos to disk.

Run from the repo root:
    python -m toyblocks.rl.envs.wrappers.rerendering.test_rerender
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import tyro

from toyblocks.rl.envs.wrappers.rerendering.rerender import RerenderConfig


@dataclass
class TestRerenderConfig:
    ckpt: str = "runs/sac_flip.pt"
    """state-based policy checkpoint used to produce the trajectories"""
    task: str = "ToyBlocks-Flip-v0"
    """gymnasium task id"""
    num_envs: int = 2
    """number of parallel envs (each gets its own video files)"""
    episodes: int = 5
    """number of lockstep episodes to record (each is one env horizon)"""
    state_stack: int = 3
    """state frame stacking expected by the policy checkpoint"""
    seed: int = 0
    """env + visual randomization seed"""
    out_dir: str = "runs/rerender_test"
    """output directory for videos"""
    fps: int = 25
    """video framerate"""
    rerender: RerenderConfig = field(
        default_factory=lambda: RerenderConfig(
            enabled=True, hdri_dir="TAMP/assets/environments/polyhaven"
        )
    )
    """visual randomization config; all components on and HDRIs enabled by default"""


def main(config: TestRerenderConfig) -> None:
    from functools import partial

    import imageio.v2 as imageio
    import numpy as np
    import torch

    import toyblocks.tasks  # noqa: F401 -- register ToyBlocks Gym environments
    from toyblocks.rl.agents.make import make_policy
    from toyblocks.rl.envs.constants import ENV_POLICY_KEYS
    from toyblocks.rl.envs.make import EnvConfig, make_env
    from toyblocks.rl.envs.wrappers import MakeObsWrapper
    from toyblocks.rl.utils import config as config_utils
    from toyblocks.rl.envs.wrappers.rerendering.rerender import RerenderWrapper

    state_keys = ENV_POLICY_KEYS[config.task]["state"]
    env_config = EnvConfig(
        task=config.task,
        num_envs=config.num_envs,
        seed=config.seed,
        obs_mode="rgb+state",
        enable_cameras=True,
        rendering_mode="performance",
        ignore_terminations=True,
        headless=True,
        wrappers=[
            partial(RerenderWrapper, config=config.rerender),
            # "policy" feeds the state-based checkpoint; "viz" exposes the randomized
            # rgb frames (all cameras concatenated on the channel dim, 3 channels each)
            partial(
                MakeObsWrapper,
                policy_obs_keys={"policy": state_keys, "viz": ["rgb"]},
                stack_keys=[("policy", "state", config.state_stack)],
            ),
        ],
    )
    env_config.setup()
    envs, env_meta = make_env(
        task=env_config.task,
        env_cfg=env_config.env_cfg,
        num_envs=env_config.num_envs,
        seed=env_config.seed,
        record_video_path=env_config.record_video_path,
        record_episode_kwargs=env_config.record_episode_kwargs,
        zoom_out_viewer=env_config.zoom_out_viewer,
        wrappers=env_config.wrappers,
    )
    device = torch.device(env_config.device)

    policy = make_policy(
        config_utils.resolve_path(config.ckpt),
        env_meta.sample_obs["policy"],
        env_meta.sample_acts,
        env_meta.single_act_space,
        device,
    )

    camera_names = sorted(envs.unwrapped.cameras.keys())
    num_steps = config.episodes * env_meta.max_episode_steps
    frames: list[np.ndarray] = []
    successes: list[float] = []

    obs, _ = envs.reset(seed=config.seed)
    frames.append(obs["viz"]["rgb"].cpu().numpy())
    with torch.no_grad():
        for _ in range(num_steps):
            actions = policy(obs["policy"])
            obs, _, _, _, infos = envs.step(actions)
            frames.append(obs["viz"]["rgb"].cpu().numpy())
            if "final_info" in infos:
                done_mask = infos["_final_info"]
                success = infos["final_info"]["episode"]["success_once"][done_mask]
                successes.append(success.float().mean().item())
                print(f"episode {len(successes)}: success_once={successes[-1]:.2f}", flush=True)

    out_dir = Path(config_utils.resolve_path(config.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    video = np.stack(frames)  # (T, N, H, W, 3 * num_cameras)
    for cam_idx, cam_name in enumerate(camera_names):
        cam_video = video[..., cam_idx * 3 : (cam_idx + 1) * 3]
        for env_idx in range(config.num_envs):
            path = out_dir / f"env{env_idx}_{cam_name}.mp4"
            imageio.mimwrite(path, list(cam_video[:, env_idx]), fps=config.fps)
            print(f"wrote {path}", flush=True)

    mean_success = f"{np.mean(successes):.2f}" if successes else "n/a"
    print(
        f"done: {config.episodes} episodes x {config.num_envs} envs, "
        f"mean success_once={mean_success}",
        flush=True,
    )
    envs.close()


if __name__ == "__main__":
    config: TestRerenderConfig = tyro.cli(TestRerenderConfig)
    config_dict = dataclasses.asdict(config)
    print("Config:", config_dict)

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