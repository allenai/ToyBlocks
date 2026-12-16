from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from toyblocks.rl.agents.make import make_agent
from toyblocks.rl.logger.logger import Logger
from toyblocks.rl.utils import config as config_utils
from toyblocks.rl.utils.evaluator import Evaluator

if TYPE_CHECKING:
    from .config import EvalConfig


def main(config: EvalConfig):
    config.setup()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(config.env.device)

    ### Initialize logger ###
    orig_config = copy.deepcopy(config)
    logger = Logger(config.logger)
    if config.env.record_video_path is not None:
        config.env.record_video_path = os.path.join(
            logger.workspace, logger.exp_name, config.env.record_video_path
        )

    def on_rendering_video_saved(video_id: int, mp4_path: Path) -> None:
        logger.add_video(
            f"eval/video_{video_id}",
            mp4_path,
            config.num_eval_steps,
            fps=round(1 / env_meta.step_dt),
        )

    ### Create Environment (Isaac runs in the evaluator's subprocess) ###
    config.env.seed = config.seed
    evaluator, env_meta = Evaluator.init(config.env, config.image_aug, on_rendering_video_saved)
    if config.num_eval_steps is None:
        config.num_eval_steps = env_meta.max_episode_steps

    logger.init(config, orig_config)
    print("Config: ", config)

    ### Load Agent ###
    agent, policy_type = make_agent(
        config_utils.resolve_path(config.checkpoint),
        env_meta.sample_obs["policy"].to(device),
        env_meta.sample_acts.to(device),
        env_meta.single_act_space,
        device,
    )
    if policy_type == "sac":
        evaluator.set_policy(agent.actor, agent.shared_encoder)
    else:
        evaluator.set_policy(agent)

    ### Rollout ###
    print(f"=== Evaluating {config.env.task} for {config.num_eval_steps} steps ===")
    eval_metrics = evaluator.run(config.num_eval_steps)
    for k, mean in eval_metrics.items():
        logger.add_scalar(f"eval/{k}", mean, config.num_eval_steps)
        print(f"eval/{k}: {mean:.4f}")

    evaluator.close()
    logger.close()


if __name__ == "__main__":
    from toyblocks.rl.utils.config import config_cli

    from .config import EvalConfig, toyblocks_eval_configs

    config: EvalConfig = config_cli(toyblocks_eval_configs)

    main(config)
    print(f"Successfully evaluated {config.env.task}, gracefully shut down.")