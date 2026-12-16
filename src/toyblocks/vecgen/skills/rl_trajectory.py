"""RL checkpoint loading and the pseudo env behind the RL skills.

The parts of ``toyblocks.tamp.blocks.executors.base_rl_trajectory`` that
:mod:`toyblocks.vecgen.skills.rl` uses (``PseudoEnv``, ``load_rl_agent``,
``_validate_obs_widths``), copied without the TAMP ``ArgExecutor`` base and config: the
checkpoint directory is set with :func:`set_checkpoint_dir` instead of
``tmp3.Config.ConfigLoader.get_config().CHECKPOINT_DIR``.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import torch

from toyblocks.utils import common_utils

if TYPE_CHECKING:
    from toyblocks.tasks.base_env import BaseEnv
    from toyblocks.tasks.base_env_cfg import BaseEnvCfg

_CHECKPOINT_DIR: Path | None = None


def set_checkpoint_dir(path: str | Path) -> None:
    """Directory holding ``<ckpt_name>/{final_ckpt.pt, config.json}``."""
    global _CHECKPOINT_DIR
    _CHECKPOINT_DIR = Path(path)


def checkpoint_dir() -> Path:
    if _CHECKPOINT_DIR is None:
        raise RuntimeError("RL checkpoint directory not set; call set_checkpoint_dir() first")
    return _CHECKPOINT_DIR


class _FakeContactData:
    """Mimics the ``.data`` of an IsaacLab ContactSensor """
    def __init__(self, num_envs: int, device):
        self.force_matrix_w = torch.zeros(num_envs, 1, 1, 3, device=device)


class FakeContactSensor:
    """Spoof a finger contact sensor that always reports 0 force."""
    def __init__(self, num_envs: int, device):
        self.data = _FakeContactData(num_envs, device)

class PseudoEnv:
    def __init__(self, rl_env: BaseEnv, base_env: BaseEnv):
        self.rl_env = rl_env
        self.rl_env._tracker_stats = {}
        self.rl_env.scene = base_env.scene
        # share base_env's sim so the config-setup-only env's device property (self.sim.device) resolves
        self.rl_env.sim = base_env.sim
        # _get_obs_robot() reads self.robot for ee_pos, but the RL env was built with
        # config_setup_only=True, which returns before _setup_scene assigns it. The two
        # robots are asserted identical in load_rl_agent.
        self.rl_env.robot = base_env.robot
        self.rl_env._finger_contact_sensors = [
            FakeContactSensor(base_env.num_envs, base_env.device),
            FakeContactSensor(base_env.num_envs, base_env.device),
        ]
        # _get_obs_privileged() reads these, but BaseEnv allocates them after the
        # config_setup_only return. Point at base_env's live randomization values; they
        # reach only the critic, which is unused at inference.
        self.rl_env.table_friction = base_env.table_friction
        self.rl_env.block_friction = base_env.block_friction
        self._base_env = base_env
        # DirectRLEnv.__init__ and BaseEnv._after_scene_setup (both skipped by config_setup_only)
        # normally set these; borrow them from the live base env
        for _attr, _val in (
            ("num_envs", base_env.num_envs),
            ("device", base_env.device),
            ("kinematics", base_env.kinematics),
            ("_ee_tip_offset", base_env._ee_tip_offset),
            ("_gripper_single_joint_ids", base_env._gripper_single_joint_ids),
        ):
            try:
                setattr(self.rl_env, _attr, _val)
            except AttributeError:
                pass  # read-only property on the env base; resolves via the shared scene/cfg

    def _compute_intermediate_values(self):
        # TODO: unclear to me why the pointer to base_env.joint_pos doesn't seem to be updated correctly.
        self.rl_env.joint_pos = self._base_env.robot.data.joint_pos
        self.rl_env.joint_vel = self._base_env.robot.data.joint_vel
        self.rl_env.joint_targets = self._base_env.robot.data.joint_pos_target
        # joint_target_action_* obs read joint_target_actions (the commanded-target buffer), which
        # BaseEnv.__init__ allocates after the config_setup_only return; mirror the live base env.
        self.rl_env.joint_target_actions = self._base_env.joint_target_actions
        # Recompute the table frame from the shared scene so table_quat/table_top_pos are current.
        if not hasattr(self.rl_env, "table_quat"):
            self.rl_env.table_quat = torch.zeros(
                self._base_env.num_envs, 4, device=self._base_env.device
            )
            self.rl_env.table_top_pos = torch.zeros(
                self._base_env.num_envs, 3, device=self._base_env.device
            )
        self.rl_env._refresh_table_frame(self._base_env.scene._ALL_INDICES)
        from isaaclab.utils.math import quat_apply

        data = self.rl_env.robot.articulation.data
        body_id = self.rl_env.kinematics.body_id
        self.rl_env.ee_tip_quat = data.body_quat_w.torch[:, body_id]
        self.rl_env.ee_tip_pos = (
            data.body_pos_w.torch[:, body_id]
            + quat_apply(
                self.rl_env.ee_tip_quat,
                self.rl_env._ee_tip_offset.expand(self.rl_env.num_envs, -1),
            )
            - self.rl_env.scene.env_origins
        )
        self.rl_env._compute_intermediate_values()

    def get_observations(self):
        rl_obs_dict = self.rl_env._get_observations()
        # This path bypasses FlattenObservationWrapper, so apply the same agent-group
        # allowlist here before anything flattens the dict.
        rl_obs_dict["agent"] = self.rl_env.rl_agent_obs(rl_obs_dict["agent"])
        return rl_obs_dict

    def evaluate(self):
        return self.rl_env.evaluate()


class BaseRLTrajectory:
    rl_task_id: str
    ckpt_name: str
    last_obs_dict: dict = None
    last_obs: torch.Tensor = None
    gripper_hold_target: float = 0.0

    def __init__(self, argument_name):
        self.argument_name = argument_name
        # assert self.rl_task_id in gym.registry, f"RL task {self.rl_task_id} not found in gymnasium registry. Make sure the task is imported and the name is correct."

    def load_rl_agent(self, simulator: Any):
        """Load RL checkpoint and data needed for constructing observations"""
        self.env_spec = gym.registry[self.rl_task_id]
        module_path, class_name = self.env_spec.entry_point.split(":")
        rl_env_class: type[BaseEnv] = getattr(importlib.import_module(module_path), class_name)
        module_path, class_name = self.env_spec.kwargs["env_cfg_entry_point"].split(":")
        cfg_class: type[BaseEnvCfg] = getattr(importlib.import_module(module_path), class_name)
        # TODO: read env config from checkpoint data?
        # only need to read env config from ckpt data if user modifies env when doing RL training, which hopefully is not common...?
        # otherwise we need to find a way to serialize isaac env config dataclasses, not everything can serialize to json it seems

        cfg = cfg_class()
        cfg = self.modify_env_cfg(cfg)
        rl_env = rl_env_class(cfg, config_setup_only=True)
        self._pseudo_env = PseudoEnv(rl_env, simulator.base_env)

        ckpt_path = checkpoint_dir() / self.ckpt_name
        with open(ckpt_path / "config.json", "r") as f:
            rl_config = json.load(f)
        if "env" in rl_config:  # new RL stack (wandb config dump): SAC + stacked policy obs
            self._load_sac_agent(simulator, ckpt_path, rl_config)
            return
        self.policy_type = "legacy"
        policy_state_dict = torch.load(str(ckpt_path / "final_ckpt.pt"))
        # Deferred: base_env_cfg pulls in isaaclab, and this module is imported by the
        # sim-free planning stage (scripts/generate_plans.py).
        from toyblocks.rl.agents import _AGENTS, AttentionMLPAgent
        from toyblocks.tasks.base_env_cfg import rl_agent_obs_keys_from_recorded_env_cfg

        # Safe to mutate cfg after rl_env_class(cfg, config_setup_only=True): that
        # constructor returns before super().__init__, so no obs space is cached yet.
        cfg.rl_agent_obs_keys = rl_agent_obs_keys_from_recorded_env_cfg(rl_config["env_cfg"])
        # An asymmetric-critic checkpoint was trained on a flat obs whose tail is the
        # privileged group, and the agent strips exactly priv_dim features off that tail
        # for the actor -- so the pseudo env has to emit the group or the actor's slice
        # eats real features. Read from priv_dim (not env_cfg["asymmetric_critic"]) so the
        # width emitted and the width stripped cannot disagree.
        cfg.asymmetric_critic = rl_config["agent_kwargs"].get("priv_dim", 0) > 0
        AgentCls = _AGENTS[rl_config["args"]["agent_type"]]
        if AgentCls == AttentionMLPAgent:
            agent_kwargs = {k: v for k, v in rl_config["agent_kwargs"].items() if k not in ("dist_start_idx", "K_obs")}
            self.rl_agent = AttentionMLPAgent(
                **agent_kwargs,
                dist_start_idx=rl_config["agent_kwargs"]["dist_start_idx"],
                K_obs=rl_config["env_cfg"]["num_distractors"],
                device=simulator.base_env.device
            )
        else:
            self.rl_agent = AgentCls(**rl_config["agent_kwargs"], device=simulator.base_env.device)
        self.rl_agent.load_state_dict(policy_state_dict)
        self.rl_agent.eval()
        # Widths the checkpoint was trained at, validated against the first real
        # observation in step(). n_obs is the total across all obs groups;
        # dist_start_idx (attention checkpoints only) is the agent group's width.
        self._expected_n_obs = rl_config["agent_kwargs"]["n_obs"]
        self._expected_agent_obs_width = rl_config["agent_kwargs"].get("dist_start_idx")
        self._obs_widths_validated = False
        self._rl_agent_control_mode = rl_config["env_cfg"]["control_mode"]
        assert simulator.base_env.robot.id == rl_config["env_cfg"]["robot_id"], f"Robot ID in RL config ({rl_config['env_cfg']['robot_id']}) does not match the robot ID in the environment ({simulator.base_env.robot.id})"

    def _load_sac_agent(self, simulator: Any, ckpt_path: Path, rl_config: dict) -> None:
        """Load a new-RL-stack checkpoint (``toyblocks.rl``: SAC agent, ``MakeObsWrapper``
        policy obs with a stacked state group), as the TAMP ``BaseRLTrajectory.load_rl_agent``
        on this branch. Sets ``rl_agent``, ``obs_builder`` (per-env obs history),
        ``max_episode_steps`` and the control mode."""
        import numpy as np
        from tensordict import TensorDict

        from toyblocks.rl.agents.make import make_agent
        from toyblocks.rl.envs.constants import ENV_POLICY_KEYS, PIXEL_OBS_KEYS
        from toyblocks.rl.envs.wrappers.make_obs import ObsBuilder

        # the wandb config dump wraps every top-level entry as {"value": ...}; the trainer's own
        # <run>/config.json (toyblocks.rl logger) is the plain config dump
        wandb_dump = "_wandb" in rl_config

        def _cfg(key: str, default: Any = None) -> Any:
            entry = rl_config.get(key)
            if entry is None:
                return default
            return entry["value"] if wandb_dump else entry

        base_env = simulator.base_env
        device = base_env.device
        env_run_cfg = _cfg("env")
        env_cfg_json = env_run_cfg["env_cfg"]
        self._rl_agent_control_mode = (
            env_run_cfg.get("control_mode") or env_cfg_json["robot"]["control_mode"]
        )
        expected_robot_id = env_cfg_json["robot"]["robot_id"]
        assert base_env.robot.id == expected_robot_id, (
            f"Robot ID in RL config ({expected_robot_id}) does not match the environment "
            f"({base_env.robot.id})"
        )
        self.max_episode_steps = int(env_run_cfg.get("max_episode_steps") or 0) or None
        policy_obs_key = _cfg("policy_obs_key", "state")
        state_stack = int(_cfg("state_stack", 1))
        state_latency = tuple(_cfg("state_latency", (0, 0)))
        pixel_stack = int(_cfg("pixel_stack", 1))
        pixel_latency = tuple(_cfg("pixel_latency", (0, 0)))

        base_env.set_robot_control_mode(self._rl_agent_control_mode)
        # a sample observation for the obs builder and agent shapes: bind placeholder targets
        # (the runner re-binds the real per-env targets when a batch starts)
        from types import SimpleNamespace

        placeholder_obj = next(n for n in base_env.scene.rigid_objects if n.startswith("block"))
        placeholder_pose = SimpleNamespace(
            position=torch.zeros(1, 3, device=device),
            quaternion=torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device),
        )
        env_ids = list(range(base_env.num_envs))
        env_data = {e: {"obj": placeholder_obj, "target_pose": placeholder_pose} for e in env_ids}
        rl_env = self._pseudo_env.rl_env
        self._setup_asset_references(base_env, rl_env, env_data, env_ids=env_ids)
        self.prepare_rl_env(base_env, rl_env, env_data, env_ids)
        self._pseudo_env._compute_intermediate_values()
        raw_obs = rl_env._get_observations()
        policy_obs_keys = ENV_POLICY_KEYS[self.rl_task_id][policy_obs_key]
        stack_keys = [
            ("policy", k, pixel_stack, pixel_latency) for k in policy_obs_keys if k in PIXEL_OBS_KEYS
        ]
        if any(k not in PIXEL_OBS_KEYS for k in policy_obs_keys):
            stack_keys.append(("policy", "state", state_stack, state_latency))
        self.obs_builder = ObsBuilder(
            raw_obs,
            {"policy": policy_obs_keys},
            stack_keys=stack_keys,
            num_envs=base_env.num_envs,
            device=device,
            camera_size=_cfg("camera_size", None),
        )
        sample_obs = TensorDict(
            self.obs_builder.build(raw_obs, update_stack_hists=False),
            batch_size=[base_env.num_envs],
            device=device,
        )["policy"][0:1]
        ckpt_file = next(
            (ckpt_path / n for n in ("final_ckpt.pt", "latest.pt") if (ckpt_path / n).exists()),
            None,
        )
        if ckpt_file is None:
            raise FileNotFoundError(f"No final_ckpt.pt or latest.pt in {ckpt_path}")
        # the checkpoint carries no action space: the action width is the actor head's
        state = torch.load(str(ckpt_file), map_location=device, weights_only=False)
        n_act = int(state["agent"]["actor.action_scale"].shape[0])
        act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(n_act,), dtype=np.float32)
        self.rl_agent, self.policy_type = make_agent(
            str(ckpt_file), sample_obs, torch.zeros(1, n_act, device=device), act_space, device
        )
        self.rl_agent.eval()
        self._obs_widths_validated = True

    def policy_action(self, obs: Any) -> torch.Tensor:
        """Deterministic action for a batch of policy observations."""
        if self.policy_type == "legacy":
            return self.rl_agent.get_deterministic_action(obs)
        return self.rl_agent.actor.get_eval_action(self.rl_agent.shared_encoder(obs))

    def modify_env_cfg(self, env_cfg: BaseEnvCfg) -> BaseEnvCfg:
        """Modify the environment configuration for the RL environment. By default the RL skill executors will
        read the environment configuration from the RL checkpoint. There are use cases where e.g you want to
        loosen a success condition's threshold, you can do that here"""
        return env_cfg

    def _setup_asset_references(self, base_env: BaseEnv, rl_env: BaseEnv, other_generated_values: dict, env_ids: Sequence[int]):
        """
        Set attributes of the pseudo RL environment so the RL environments observation generation functions can be run correctly

        This is called once before the RL policy is executed
        """
        raise NotImplementedError()

    def _validate_obs_widths(self, obs_dict: dict, obs: torch.Tensor) -> None:
        """Check the live observation matches the widths the checkpoint was trained at.

        Runs once, on the first real observation -- the widths depend on the scene, so
        they are not knowable at load time. A mismatch means ``rl_agent_obs_keys`` was
        derived wrongly from the checkpoint config, which would otherwise feed a
        silently misaligned vector into a wrongly-sized ``nn.Linear``.
        """
        if self._obs_widths_validated:
            return
        self._obs_widths_validated = True
        n_obs = obs.shape[-1]
        if n_obs != self._expected_n_obs:
            raise ValueError(
                f"{type(self).__name__}: checkpoint {self.ckpt_name!r} expects "
                f"n_obs={self._expected_n_obs} but the environment produced {n_obs}. "
                f"Derived rl_agent_obs_keys={list(self._pseudo_env.rl_env.cfg.rl_agent_obs_keys)}."
            )
        if self._expected_agent_obs_width is None:
            return
        agent_width = common_utils.flatten_state_dict(obs_dict["agent"]).shape[-1]
        if agent_width != self._expected_agent_obs_width:
            raise ValueError(
                f"{type(self).__name__}: checkpoint {self.ckpt_name!r} expects an agent "
                f"observation group of width {self._expected_agent_obs_width} "
                f"(dist_start_idx) but the environment produced {agent_width}. "
                f"Derived rl_agent_obs_keys={list(self._pseudo_env.rl_env.cfg.rl_agent_obs_keys)}."
            )
