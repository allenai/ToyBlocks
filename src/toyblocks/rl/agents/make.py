from collections.abc import Callable
from pathlib import Path
from typing import Any

import dacite
import gymnasium as gym
import torch
from tensordict import TensorDict
from torch import nn


def make_agent(
    checkpoint: str | Path,
    sample_obs: TensorDict,
    sample_acts: torch.Tensor,
    single_act_space: gym.spaces.Box,
    device: torch.device | str,
) -> tuple[nn.Module, str]:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

    policy_type = ckpt["policy_type"]

    if policy_type == "sac":
        from toyblocks.rl.agents.sac import Agent as SACAgent
        from toyblocks.rl.agents.sac import SACNetworkConfig

        network_config = dacite.from_dict(SACNetworkConfig, ckpt["network_config"])
        agent_kwargs = ckpt["agent_kwargs"]
        agent = SACAgent(
            network_config,
            sample_obs,
            sample_acts,
            single_act_space,
            device=device,
            **agent_kwargs,
        )
    elif policy_type == "bc":
        from toyblocks.rl.agents.bc import Agent as BCAgent
        from toyblocks.rl.agents.bc import BCNetworkConfig

        network_config = dacite.from_dict(BCNetworkConfig, ckpt["network_config"])
        agent = BCAgent(
            network_config,
            sample_obs,
            sample_acts,
            single_act_space,
            device=device,
        )
    elif policy_type == "grpo":
        from toyblocks.rl.agents.bc import Agent as BCAgent
        from toyblocks.rl.agents.bc import BCNetworkConfig
        from toyblocks.rl.agents.grpo_distill import Agent as GRPOAgent
        from toyblocks.rl.agents.grpo_distill import GRPONetworkConfig

        inner_network_config = dacite.from_dict(BCNetworkConfig, ckpt["inner_network_config"])
        network_config = dacite.from_dict(GRPONetworkConfig, ckpt["network_config"])
        student = BCAgent(
            inner_network_config,
            sample_obs,
            sample_acts,
            single_act_space,
            device=device,
        )
        agent = GRPOAgent(network_config, student, sample_acts.shape[1], device=device)
    # elif policy_type == "ppo":
    #     agent = PPOAgent(...)
    else:
        raise ValueError(f"Unsupported policy type: {policy_type!r}")

    agent.load_state_dict(ckpt["agent"])
    agent.requires_grad_(False)
    agent.eval()
    return agent, policy_type


def make_policy(
    checkpoint: str | Path,
    sample_obs: TensorDict,
    sample_acts: torch.Tensor,
    single_act_space: gym.spaces.Box,
    device: torch.device | str,
) -> Callable[[Any], torch.Tensor]:
    agent, policy_type = make_agent(checkpoint, sample_obs, sample_acts, single_act_space, device)

    # NOTE: dumb little hack to keep act fn output but also allow resets. maybe switch to modules always
    if policy_type in ("bc", "grpo"):
        policy = torch.inference_mode()(agent.get_eval_action)
        policy.reset = torch.inference_mode()(agent.reset)
        return policy

    return torch.inference_mode()(
        lambda obs: agent.actor.get_eval_action(agent.shared_encoder(obs))
    )