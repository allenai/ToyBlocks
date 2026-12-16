"""RL skills: the existing checkpoints and RL executors behind a ``policy`` phase.

The RL executors' checkpoint loading and pseudo env (``BaseRLTrajectory.load_rl_agent``,
``prepare_rl_env``; ported from TAMP into :mod:`~toyblocks.vecgen.skills.rl_trajectory`)
are reused unchanged. ``RLRunner`` owns one executor and its
pseudo-env per policy and, each tick, builds ONE observation batch and runs ONE forward
pass for every env running that policy, then reads back the per-env joint deltas. Envs
may act on different blocks: the pseudo env's ``block`` is a gathered proxy whose row
``e`` is env ``e``'s own target block (the old coordinator re-pointed the block and
stepped one env at a time).

Checkpoints live in ``<domain>/checkpoints/<name>/{final_ckpt.pt, config.json}``; the
checkpoint directory is pointed there the way ``execute_plans.py`` points TAMP's.
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from pathlib import Path
from typing import Any

import torch
from curobo.types import Pose
from torch import Tensor

from toyblocks.vecgen.engine import EngineContext
from toyblocks.vecgen.math import quat_inverse, quat_mul, quat_yaw, wxyz_to_xyzw
from toyblocks.vecgen.sim import GRIPPER_WAIT_TICKS
from toyblocks.vecgen.skills._tamp_adapters import SlotSim
from toyblocks.vecgen.skills.base import PhaseRequest, Skill
from toyblocks.vecgen.skills.reorient_trajectory import ReOrientTrajectory
from toyblocks.vecgen.skills.rl_trajectory import checkpoint_dir, set_checkpoint_dir
from toyblocks.vecgen.skills.rotate_trajectory import RotateTrajectory
from toyblocks.vecgen.symbolic.predicates import ORI_NAMES, ORI_QUATERNIONS, ori_index, ori_of

log = logging.getLogger("vecgen.rl")

RL_MAX_STEPS = 100  # execute_plans.py register_rl_policy
RL_GRIPPER_SETTLE_TICKS = 5  # orchestrator _GRIPPER_SETTLE_STEPS = 20 physics steps
FLIP_GRIPPER_OPENING = 0.72  # the flip checkpoint's initial_gripper_opening (fingers closed)
# moving handoff: the fingers start closing this many ticks before the policy takes over (they
# reach 90% of the close in ~15 ticks), so they stay open for the rest of the approach and
# cannot grab a block the arm passes on the way
HANDOFF_GRIPPER_LEAD_TICKS = 20
RETRACT_HEIGHT = 0.05  # LiftTrajectory.LIFT_HEIGHT: the action's retract step after the policy
RETRACT_ROWS = 10
FLIP_SHIFT = 0.06  # ReOrientPoseGenerator.get_new_pose
FLIP_DIR_XY = {
    "forward": (-1.0, 0.0),
    "backward": (1.0, 0.0),
    "left_flip": (0.0, -1.0),
    "right_flip": (0.0, 1.0),
}
START_BASE_QUAT = (0.0, -0.7071, 0.7071, 0.0)
# PreRLPoseGenerator: robotiq base above the block top (base->pad 0.172 + training pad clearance)
PRE_RL_BASE_ABOVE_TOP = 0.179
# ReOrientPoseGenerator.FACE_FAKE_QUATERNIONS: the relative quaternion of each flip direction
FACE_FAKE_QUATERNIONS = {
    "backward": [-0.7071, 0.0, -0.7071, 0.0],
    "forward": [-0.7071, 0.0, 0.7071, 0.0],
    "left_flip": [0.7071, 0.7071, 0.0, 0.0],
    "right_flip": [0.7071, -0.7071, 0.0, 0.0],
}
START_OFFSETS = [(x, y) for x in (-0.01, 0.0, 0.01) for y in (-0.01, 0.0, 0.01)]


class _Field:
    """A tensor behind the Isaac Lab 3 ``.torch`` accessor of asset data fields."""

    def __init__(self, t: Tensor) -> None:
        self.torch = t


class _GatheredData:
    """The ``.data`` of :class:`_GatheredBlock`: per-env pose of each env's own block (sim
    layout: world frame, xyzw)."""

    def __init__(self, n: int, device: torch.device) -> None:
        self.root_pos_w = _Field(torch.zeros(n, 3, device=device))
        self.root_quat_w = _Field(torch.zeros(n, 4, device=device))
        self.root_pose_w = _Field(torch.zeros(n, 7, device=device))


class _GatheredBlock:
    """Stands in for ``rl_env.block`` so one observation build serves envs acting on
    different blocks: row ``e`` holds env ``e``'s target block. ``obs_utils`` reads the
    bounding box through its cache keyed by ``cfg.prim_path``; ``bbox`` is registered there."""

    def __init__(self, sim: Any, key: str) -> None:
        from types import SimpleNamespace

        n = sim.base_env.num_envs
        self.data = _GatheredData(n, sim.device)
        self.bbox = torch.zeros(n, 2, 3, device=sim.device)
        self.cfg = SimpleNamespace(prim_path=key, spawn=None)
        self.device = sim.device
        self._scene = sim.base_env.scene

    def refresh(self, by_block: dict[str, list[int]]) -> None:
        for name, envs in by_block.items():
            obj = self._scene[name]
            idx = torch.tensor(envs, dtype=torch.long, device=self.device)
            self.data.root_pos_w.torch[idx] = obj.data.root_pos_w.torch[idx]
            self.data.root_quat_w.torch[idx] = obj.data.root_quat_w.torch[idx]
            self.data.root_pose_w.torch[idx] = obj.data.root_pose_w.torch[idx]


class _SimAdapter:
    """What ``BaseRLTrajectory`` reads from the simulator: ``base_env``."""

    def __init__(self, sim: Any) -> None:
        self.base_env = sim.base_env
        self.device = sim.device


def configure_checkpoint_dir(domain_path: str | Path) -> None:
    """Point the RL checkpoint directory at ``<domain>/checkpoints`` (execute_plans.py)."""
    set_checkpoint_dir(Path(domain_path).resolve() / "checkpoints")


def ckpt_stiffness_profile(ckpt_name: str, sim: Any | None = None) -> str:
    """Stiffness profile an RL window runs under: the PD gains recorded in the
    checkpoint's config.json, registered as ``ckpt:<name>``; else the profile matched to
    the checkpoint's robot id (``execute_plans._ckpt_stiffness_profile``). A new-RL-stack
    checkpoint without recorded gains trained on the robot config's own gains, so its
    profile is those (``sim._cfg_gains``)."""
    from dataclasses import replace

    from toyblocks.robots.actuator_profiles import (
        gains_to_joint_vectors,
        load_gains_from_checkpoint_config,
    )
    from toyblocks.utils.stiffness_profiles import (
        get_profile,
        profile_for_robot_id,
        register_profile,
    )

    cfg_path = checkpoint_dir() / ckpt_name / "config.json"
    raw = json.loads(cfg_path.read_text())
    if "env" in raw and not raw.get("actuator_gains") and sim is not None:
        arm = [int(i) for i in sim.arm_ids]
        kp = torch.zeros(len(arm))
        kd = torch.zeros(len(arm))
        for joint_ids, k, d in sim._cfg_gains:
            for col, j in enumerate(joint_ids):
                if j in arm:
                    kp[arm.index(j)] = float(k[0, col])
                    kd[arm.index(j)] = float(d[0, col])
        name = f"ckpt:{ckpt_name}"
        register_profile(
            name,
            replace(get_profile("softer"), stiffness=tuple(kp.tolist()), damping=tuple(kd.tolist())),
        )
        log.info("%s: robot config PD gains (stiffness=%s)", ckpt_name, kp.tolist())
        return name
    try:
        robot_id = json.loads(cfg_path.read_text())["env_cfg"]["robot_id"]
    except Exception as exc:  # pre-gains checkpoint
        warnings.warn(f"Could not read robot_id from {cfg_path}: {exc}", stacklevel=2)
        robot_id = None
    fallback = profile_for_robot_id(robot_id)
    gains = load_gains_from_checkpoint_config(cfg_path)
    if not gains:
        log.info(
            "%s: no gains in config.json; RL window runs the '%s' profile", ckpt_name, fallback
        )
        return fallback
    try:
        vectors = gains_to_joint_vectors(gains)
    except Exception as exc:
        warnings.warn(
            f"Could not derive arm PD gains for {ckpt_name} ({exc}); using '{fallback}'",
            stacklevel=2,
        )
        return fallback
    name = f"ckpt:{ckpt_name}"
    register_profile(name, replace(get_profile(fallback), **vectors))
    log.info("%s: PD gains from config.json (stiffness=%s)", ckpt_name, vectors["stiffness"])
    return name


class RLRunner:
    """One executor + pseudo-env per policy; per-env step and termination.

    For a new-RL-stack checkpoint (``executor.policy_type != "legacy"``), each env's first
    policy step re-anchors the arm controller's virtual target to the current joint
    positions and clears that env's stacked-observation history (an RL episode reset), and
    the episode ends on the RL env's ``reached_pose`` or after the training episode length.
    """

    def __init__(self, executor: Any, sim: Any, max_steps: int = RL_MAX_STEPS) -> None:
        self.executor = executor
        self.sim = sim
        self.adapter = _SimAdapter(sim)
        self._max_steps = max_steps
        self.env_data: dict[int, dict[str, Any]] = {}
        self.steps: dict[int, int] = {}
        self.profile: str | None = None
        self.proxy: _GatheredBlock | None = None
        self._fresh: set[int] = set()
        self._loaded = False
        # moving handoff: an env's first policy step anchors the virtual target at the arm's
        # commanded target (the plan's last feed-forward target, leading the moving arm) instead
        # of its joint positions, as the moving-start training resets do
        self.handoff = False

    @property
    def max_steps(self) -> int:
        return getattr(self.executor, "max_episode_steps", None) or self._max_steps

    @property
    def legacy(self) -> bool:
        return getattr(self.executor, "policy_type", "legacy") == "legacy"

    def load(self) -> None:
        if not self._loaded:
            self.executor.load_rl_agent(self.adapter)
            self.profile = ckpt_stiffness_profile(self.executor.ckpt_name, self.sim)
            self._loaded = True

    @property
    def settle_ticks(self) -> int:
        """Ticks to hold still after switching to the checkpoint's gains and gripper opening
        (the profile's settle_steps, as the orchestrator's SETTLING_STIFFNESS state, at least
        the gripper settle)."""
        from toyblocks.utils.stiffness_profiles import get_profile

        steps = get_profile(self.profile).settle_steps if self.profile else 0
        return max(RL_GRIPPER_SETTLE_TICKS, (steps + 3) // 4)

    def start(self, env_ids: list[int], env_data: dict[int, dict[str, Any]]) -> None:
        self.load()
        self.env_data.update(env_data)
        for e in env_ids:
            self.steps[e] = 0
            self._fresh.add(e)
        base_env = self.sim.base_env
        rl_env = self.executor._pseudo_env.rl_env
        # every env observes its own target block: the pseudo env's block becomes the
        # gathered proxy, and the per-env block sizes / bounding boxes come from each
        # env's real block (prepare_rl_env measured env_ids[0]'s block for all of them)
        from toyblocks.utils import obs_utils

        self.executor._setup_asset_references(base_env, rl_env, self.env_data, env_ids=env_ids)
        if self.proxy is None:
            self.proxy = _GatheredBlock(self.sim, f"vecgen://rl/{id(self)}")
        self.proxy.refresh(self._by_block(env_ids))
        for e in env_ids:
            obj = base_env.scene[self.env_data[e]["obj"]]
            bbox = obs_utils.get_bounding_box(obj)[e]
            self.proxy.bbox[e] = bbox
            rl_env.block_sizes[e] = bbox[1] - bbox[0]
        obs_utils._BBOX_CACHE[self.proxy.cfg.prim_path] = self.proxy.bbox
        rl_env.block = self.proxy
        self.executor.prepare_rl_env(base_env, rl_env, self.env_data, env_ids)
        if hasattr(self.executor, "reset_episode_buffers"):
            self.executor.reset_episode_buffers(rl_env, env_ids)

    def _by_block(self, env_ids: list[int]) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = {}
        for e in env_ids:
            groups.setdefault(self.env_data[e]["obj"], []).append(e)
        return groups

    def _observe(self, env_ids: list[int]) -> None:
        """Refresh the gathered block for ``env_ids`` and recompute the RL env's values."""
        rl_env = self.executor._pseudo_env.rl_env
        assert self.proxy is not None
        self.proxy.refresh(self._by_block(env_ids))
        ids = torch.tensor(env_ids, dtype=torch.long, device=self.sim.device)
        # the goal sits at the block's live height (as _compute_goals)
        rl_env.goal_pos[ids, 2] = self.proxy.data.root_pos_w.torch[ids, 2]
        rl_env.table_penetration = torch.zeros(rl_env.num_envs, device=self.sim.device)
        # executors that mirror more of the live scene (the push / align distractor slots)
        refresh = getattr(self.executor, "refresh_observed", None)
        if refresh is not None:
            refresh(self.sim.base_env, rl_env, env_ids)
        self.sim.base_env.set_robot_control_mode(self.executor._rl_agent_control_mode)
        self.executor._pseudo_env._compute_intermediate_values()

    def step(self, env_ids: list[int]) -> Tensor:
        """Absolute arm targets ``[B, 7]``: one observation build and one forward pass for
        all envs of this policy (``BaseRLTrajectory.step`` for a batch of envs)."""
        if self.legacy:
            return self._step_legacy(env_ids)
        from tensordict import TensorDict

        base_env = self.sim.base_env
        art = base_env.robot.articulation
        dev = self.sim.device
        ids = torch.tensor(env_ids, dtype=torch.long, device=dev)
        arm = base_env.robot.controller["arm"]
        base_env.set_robot_control_mode(self.executor._rl_agent_control_mode)
        fresh = [e for e in env_ids if e in self._fresh]
        fresh_ids = torch.tensor(fresh, dtype=torch.long, device=dev) if fresh else None
        if fresh:
            # RL episode reset: the virtual target restarts at the joint positions (or, on a
            # moving handoff, at the commanded target) and the commanded-target history (the
            # joint_target_action obs) at that target
            anchor = (
                art.actuators.target_command.position.torch
                if self.handoff
                else art.data.joint_pos.torch
            )
            arm._target[fresh_ids] = anchor[fresh_ids][:, arm._joint_ids]
            art.actuators.target_command.set_position_index(
                value=arm._target[fresh_ids], joint_ids=arm._joint_ids, env_ids=fresh_ids
            )
            base_env._reset_ctrl_target_hist(fresh_ids)
            self._fresh.difference_update(fresh)
        self._observe(env_ids)
        raw = self.executor._pseudo_env.rl_env._get_observations()
        built = self.executor.obs_builder.build(raw, reset_env_idx=fresh_ids, update_env_idx=ids)
        obs = TensorDict(built, batch_size=[base_env.num_envs], device=dev)["policy"]
        saved = art.actuators.target_command.position.torch.clone()
        with torch.no_grad():
            action = self.executor.policy_action(obs)
            full = torch.zeros_like(action)
            full[ids] = action[ids]
            # the RL controller turns the action into the next virtual target and queues it
            # in the commanded-target history; envs off this policy get a zero action, and
            # every env's commanded targets are restored (the engine commands them itself)
            base_env._pre_physics_step(full)
        target = arm._target[ids].clone()
        art.actuators.target_command.set_position_index(value=saved)
        for e in env_ids:
            self.steps[e] = self.steps.get(e, 0) + 1
        return target

    def _step_legacy(self, env_ids: list[int]) -> Tensor:
        from toyblocks.utils import common_utils

        base_env = self.sim.base_env
        robot = base_env.robot
        ids = torch.tensor(env_ids, dtype=torch.long, device=self.sim.device)
        self._observe(env_ids)
        obs_dict = self.executor._pseudo_env.get_observations()
        obs = common_utils.flatten_state_dict(obs_dict)[ids]
        if not self.executor._obs_widths_validated:
            self.executor._validate_obs_widths(obs_dict, obs[:1])
        original = robot.data.joint_pos_target.clone()
        original[ids, 7:] = self.executor.gripper_hold_target
        robot.articulation.set_joint_position_target(original)
        with torch.no_grad():
            action = self.executor.rl_agent.get_deterministic_action(obs)
            full = torch.zeros(base_env.num_envs, action.shape[-1], device=action.device)
            full[ids] = action
            base_env._pre_physics_step(full)
            base_env._apply_action()
        delta = robot.controller["arm"].processed_actions[ids, :7].clone()
        robot.articulation.set_joint_position_target(original)
        robot.write_data_to_sim()
        for e in env_ids:
            self.steps[e] = self.steps.get(e, 0) + 1
        return self.sim.joint_pos()[ids] + delta

    def done(self, env_ids: list[int]) -> Tensor:
        """True where the policy reached its goal or hit the step cap."""
        ids = torch.tensor(env_ids, dtype=torch.long, device=self.sim.device)
        self._observe(env_ids)
        rl_env = self.executor._pseudo_env.rl_env
        if self.legacy:
            ok = self.executor._pseudo_env.evaluate()["success"].reshape(-1)[ids].bool()
        else:  # RotateEnv.evaluate success without distractors
            ok = rl_env.reached_pose[ids].bool()
        capped = torch.tensor(
            [self.steps.get(e, 0) >= self.max_steps for e in env_ids], device=self.sim.device
        )
        for e, s, c in zip(env_ids, ok.tolist(), capped.tolist(), strict=True):
            if s or c:
                log.debug(
                    "env %d: rl %s after %d steps (ori err %.1f deg, pos err %.1f mm)",
                    e,
                    "success" if s else "step cap",
                    self.steps.get(e, 0),
                    math.degrees(float(rl_env.axis_angle_error[e].norm()))
                    if hasattr(rl_env, "axis_angle_error")
                    else float("nan"),
                    1000.0 * float(rl_env.pos_error[e, :2].norm())
                    if hasattr(rl_env, "pos_error")
                    else float("nan"),
                )
        return ok | capped

    def stop(self, env_ids: list[int]) -> None:
        for e in env_ids:
            self.env_data.pop(e, None)
            self.steps.pop(e, None)
            self._fresh.discard(e)


def _start_pose(
    ctx: EngineContext, env_ids: Tensor, j: Tensor, height: float | Tensor
) -> tuple[Tensor, Tensor]:
    """Pre-skill pose above the block with the gripper yawed by the block's residual yaw
    (PreReorientRLPoseGenerator / PreRLPoseGenerator), IK-checked over 9 xy offsets."""
    b = int(env_ids.numel())
    dev = ctx.device
    ar = torch.arange(b, device=dev)
    blk = ctx.block_poses()[env_ids][ar, j]
    h = torch.as_tensor(height, dtype=torch.float32, device=dev).expand(b)
    q_now = ctx.sim.joint_pos()[env_ids]
    qz, qw = blk[:, 6], blk[:, 3]
    world_yaw = 2.0 * torch.atan2(qz, qw)
    delta = world_yaw - torch.round(world_yaw / (math.pi / 2)) * (math.pi / 2)
    start_q = quat_mul(quat_yaw(delta), torch.tensor(START_BASE_QUAT, device=dev).expand(b, 4))
    ctx.geo.update_worlds(ctx.block_poses(), ctx.table_pose(), env_ids=env_ids)
    ok = torch.zeros(b, dtype=torch.bool, device=dev)
    chosen = torch.zeros(b, 7, device=dev)
    for dx, dy in START_OFFSETS:
        todo = ~ok
        if not bool(todo.any()):
            break
        sub = ar[todo]
        goal = torch.zeros(int(sub.numel()), 7, device=dev)
        goal[:, 0] = blk[sub, 0] + dx
        goal[:, 1] = blk[sub, 1] + dy
        goal[:, 2] = blk[sub, 2] + h[sub]
        goal[:, 3:7] = start_q[sub]
        ok_c, _q, perr, rerr = ctx.geo.ik(env_ids[sub], goal, seeds=q_now[sub])
        acc = ok_c | ((perr <= 0.005) & (rerr <= 0.05))
        chosen[sub[acc]] = goal[acc]
        ok[sub[acc]] = True
    return ok, chosen


def _handoff_range(handoff_ticks: int | tuple[int, int]) -> tuple[int, int]:
    """``n`` -> ``(n, n)``; ``(lo, hi)`` clamped to ``0 <= lo <= hi``."""
    lo, hi = (handoff_ticks, handoff_ticks) if isinstance(handoff_ticks, int) else handoff_ticks
    lo, hi = max(0, int(lo)), max(0, int(hi))
    return min(lo, hi), hi


def _sample_handoff(handoff_range: tuple[int, int], n: int) -> Tensor:
    """Per-env handoff tick counts ``[n]``, uniform in ``[lo, hi]``."""
    lo, hi = handoff_range
    return torch.randint(lo, hi + 1, (n,))


class FlipRL(Skill):
    """``flip(block, direction, ori, ori2)`` with the ``flip`` checkpoint (ReOrientTrajectory RL path)."""

    name = "flip"
    phases = ["start", "rl", "retract", "settle"]
    retry_from_live = True

    def __init__(
        self, sim: Any, max_steps: int = RL_MAX_STEPS, handoff_ticks: int | tuple[int, int] = 0
    ) -> None:
        """``handoff_ticks`` > 0 (or a ``(lo, hi)`` range with hi > 0): moving handoff. The
        policy takes over ``handoff_ticks`` ticks before the approach plan ends (drawn per
        episode, uniform in ``[lo, hi]``) and starts with no settle; the gripper closes to
        the flip opening over the plan's last ticks (needs a checkpoint trained with moving
        starts)."""
        self.executor = ReOrientTrajectory("reorient_traj")
        self.runner = RLRunner(self.executor, sim, max_steps)
        self.handoff_range = _handoff_range(handoff_ticks)
        self.handoff_ticks = self.handoff_range[1]
        self.runner.handoff = self.handoff_ticks > 0

    def begin(self, ctx: EngineContext, env_ids: Tensor, args: list[tuple[str, ...]]) -> Tensor:
        dev = ctx.device
        j = torch.tensor([ctx.block_index[a[0]] for a in args], dtype=torch.long, device=dev)
        ok, start = _start_pose(ctx, env_ids, j, 0.2111)
        poses = ctx.block_poses()[env_ids]
        ar = torch.arange(int(env_ids.numel()), device=dev)
        blk = poses[ar, j]
        for i, e in enumerate(env_ids.tolist()):
            name, d, o, o2 = args[i]
            # reorient goal: the target face keeping the block's spawn yaw, shifted 6 cm along
            # the flip direction (ReOrientPoseGenerator.get_values)
            q_blk = blk[i, 3:7]
            face_to = ORI_QUATERNIONS.to(dev)[ori_index(o2)]
            if o in ORI_NAMES:
                face_from = ORI_QUATERNIONS.to(dev)[ori_index(o)]
                rand_yaw = quat_mul(q_blk[None], quat_inverse(face_from)[None])
                q_goal = quat_mul(rand_yaw, face_to[None])[0]
            else:
                q_goal = face_to
            # same hemisphere as the block: training goals are yaw * flip * sym with the flip's
            # w = cos(45 deg) > 0, so goal * block^-1 always has w > 0; the ori table's signs
            # are arbitrary, and a negated goal (same pose) is out of distribution for the policy
            if quat_mul(q_goal[None], quat_inverse(q_blk)[None])[0, 0] < 0:
                q_goal = -q_goal
            pos = blk[i, :3].clone()
            dx, dy = FLIP_DIR_XY[d]
            pos[0] += FLIP_SHIFT * dx
            pos[1] += FLIP_SHIFT * dy
            fake = torch.tensor(FACE_FAKE_QUATERNIONS[d], device=dev)
            ctx.params[e].update(
                {
                    "block": int(j[i]),
                    "obj": name,
                    "direction": d,
                    "ori2": o2,
                    "start_pose": start[i].clone(),
                    "env_data": {
                        "obj": name,
                        # the RL env reads sim-layout quaternions (xyzw); vecgen is wxyz
                        "target_pose": Pose(
                            position=pos.reshape(1, 3),
                            quaternion=wxyz_to_xyzw(q_goal.reshape(1, 4)),
                        ),
                        "reorient_pose_rel": Pose(
                            position=blk[i, :3].reshape(1, 3), quaternion=fake.reshape(1, 4)
                        ),
                        "robot": "robot",
                        "initial_gripper_opening": FLIP_GRIPPER_OPENING,
                    },
                }
            )
        return ok

    def request(self, ctx: EngineContext, phase: str, env_ids: Tensor) -> PhaseRequest:
        envs = env_ids.tolist()
        if phase == "start":
            goals = torch.stack([ctx.params[e]["start_pose"] for e in envs])
            if self.handoff_ticks > 0:
                return PhaseRequest(
                    "plan",
                    "reorient_start_traj",
                    goals=goals,
                    gripper_target=FLIP_GRIPPER_OPENING,
                    cut_tail=_sample_handoff(self.handoff_range, len(envs)),
                    gripper_lead=HANDOFF_GRIPPER_LEAD_TICKS,
                )
            return PhaseRequest("plan", "reorient_start_traj", goals=goals)
        if phase == "rl":
            self.runner.load()
            return PhaseRequest(
                "policy",
                "reorient_traj",
                gripper_target=FLIP_GRIPPER_OPENING,
                ticks=0 if self.handoff_ticks > 0 else self.runner.settle_ticks,
                extra={
                    "runner": self.runner,
                    "env_data": {e: ctx.params[e]["env_data"] for e in envs},
                    "profile": self.runner.profile,
                },
            )
        if phase == "retract":
            return _retract_request(ctx, env_ids, "reorient_retract_traj")
        if phase == "settle":
            return PhaseRequest("hold", "reorient_retract_traj", ticks=3)
        raise ValueError(phase)

    def verify(self, ctx: EngineContext, env_ids: Tensor) -> Tensor:
        envs = env_ids.tolist()
        j = torch.tensor(
            [ctx.params[e]["block"] for e in envs], dtype=torch.long, device=ctx.device
        )
        idx = torch.tensor([ori_index(ctx.params[e]["ori2"]) for e in envs], device=ctx.device)
        q = ctx.block_poses()[env_ids][torch.arange(len(envs), device=ctx.device), j, 3:7]
        return ori_of(q, idx)

    def hl_name(self) -> str:
        return "reorient"


class RotateRL(Skill):
    """``rotate(block, direction, ori, ori2)`` with the ``rotate`` checkpoint (one or two sub-goals).

    Non-prehensile, as the TAMP rotate action on this branch: cuRobo plans to the pre-RL
    pose above the block (PreRLPoseGenerator), the gripper closes there in free space to the
    checkpoint's hold opening (``gripper_close_fraction`` of the finger travel), the policy
    turns the block (one RL episode per sub-goal), then the arm retracts and the gripper
    opens.
    """

    name = "rotate"
    phases = ["start", "close", "rl_0", "rl_1", "retract", "open", "settle"]
    retry_from_live = True

    def __init__(
        self, sim: Any, max_steps: int = RL_MAX_STEPS, handoff_ticks: int | tuple[int, int] = 0
    ) -> None:
        """``handoff_ticks`` > 0 (or a ``(lo, hi)`` range with hi > 0): moving handoff. The
        policy takes over ``handoff_ticks`` ticks before the approach plan ends (drawn per
        episode, uniform in ``[lo, hi]``) and every RL episode starts with no settle; the
        gripper closes to the hold opening over the plan's last ticks (no separate close
        phase; needs a checkpoint trained with moving starts)."""
        self.executor = RotateTrajectory("rotate_traj")
        self.runner = RLRunner(self.executor, sim, max_steps)
        self.handoff_range = _handoff_range(handoff_ticks)
        self.handoff_ticks = self.handoff_range[1]
        self.runner.handoff = self.handoff_ticks > 0

    def skips(self, ctx: EngineContext, phase: str, env: int) -> bool:
        return self.handoff_ticks > 0 and phase == "close"

    def begin(self, ctx: EngineContext, env_ids: Tensor, args: list[tuple[str, ...]]) -> Tensor:
        dev = ctx.device
        j = torch.tensor([ctx.block_index[a[0]] for a in args], dtype=torch.long, device=dev)
        ar = torch.arange(int(env_ids.numel()), device=dev)
        half_h = ctx.geo.sizes[env_ids][ar, j, 2] / 2.0
        ok, start = _start_pose(ctx, env_ids, j, half_h + PRE_RL_BASE_ABOVE_TOP)
        blk = ctx.block_poses()[env_ids][ar, j]
        fsim = SlotSim(ctx.sim)
        for i, e in enumerate(env_ids.tolist()):
            name, d, o, o2 = args[i]
            target = ORI_QUATERNIONS.to(dev)[ori_index(o2)]
            subs = self.executor._rotate_sub_targets(fsim, {"obj": name, "ori": o}, e, target)[:2]
            # each sub-goal in the hemisphere of the pose it starts from (as FlipRL.begin): the
            # training goal is yaw_delta * block, so goal * start^-1 always has w > 0
            prev = blk[i, 3:7]
            for k, sq in enumerate(subs):
                sq = sq.to(dev)
                if quat_mul(sq[None], quat_inverse(prev)[None])[0, 0] < 0:
                    sq = -sq
                subs[k] = prev = sq
            pos = blk[i, :3]
            datas = [
                {
                    "obj": name,
                    # the RL env reads sim-layout quaternions (xyzw); vecgen is wxyz
                    "target_pose": Pose(
                        position=pos.reshape(1, 3),
                        quaternion=wxyz_to_xyzw(sq.reshape(1, 4).to(dev)),
                    ),
                    "robot": "robot",
                }
                for sq in subs
            ]
            ctx.params[e].update(
                {
                    "block": int(j[i]),
                    "obj": name,
                    "direction": d,
                    "ori2": o2,
                    "start_pose": start[i].clone(),
                    "env_datas": datas,
                }
            )
        return ok

    def request(self, ctx: EngineContext, phase: str, env_ids: Tensor) -> PhaseRequest:
        envs = env_ids.tolist()
        if phase == "start":
            goals = torch.stack([ctx.params[e]["start_pose"] for e in envs])
            if self.handoff_ticks > 0:
                self.runner.load()
                return PhaseRequest(
                    "plan",
                    "rotate_start_traj",
                    goals=goals,
                    gripper_target=self.executor.gripper_hold_target,
                    cut_tail=_sample_handoff(self.handoff_range, len(envs)),
                    gripper_lead=HANDOFF_GRIPPER_LEAD_TICKS,
                )
            return PhaseRequest("plan", "rotate_start_traj", goals=goals)
        if phase == "close":
            self.runner.load()
            return PhaseRequest(
                "gripper",
                "rotate_gripper_close_traj",
                gripper_target=self.executor.gripper_hold_target,
                ticks=GRIPPER_WAIT_TICKS,
            )
        if phase.startswith("rl_"):
            s = int(phase.rsplit("_", 1)[1])
            active = {
                e: ctx.params[e]["env_datas"][s]
                for e in envs
                if len(ctx.params[e]["env_datas"]) > s
            }
            if not active:
                return PhaseRequest("hold", "rotate_traj", ticks=1)
            ok = torch.tensor([e in active for e in envs], device=ctx.device)
            return PhaseRequest(
                "policy",
                "rotate_traj",
                gripper_target=self.executor.gripper_hold_target,
                ticks=0 if self.handoff_ticks > 0 else self.runner.settle_ticks,
                ok=ok,
                extra={"runner": self.runner, "env_data": active, "profile": self.runner.profile},
            )
        if phase == "retract":
            return _retract_request(ctx, env_ids, "rotate_retract_traj")
        if phase == "open":
            return PhaseRequest(
                "gripper", "rotate_retract_traj", closed=False, ticks=GRIPPER_WAIT_TICKS
            )
        if phase == "settle":
            return PhaseRequest("hold", "rotate_retract_traj", ticks=3)
        raise ValueError(phase)

    def verify(self, ctx: EngineContext, env_ids: Tensor) -> Tensor:
        envs = env_ids.tolist()
        j = torch.tensor(
            [ctx.params[e]["block"] for e in envs], dtype=torch.long, device=ctx.device
        )
        idx = torch.tensor([ori_index(ctx.params[e]["ori2"]) for e in envs], device=ctx.device)
        q = ctx.block_poses()[env_ids][torch.arange(len(envs), device=ctx.device), j, 3:7]
        return ori_of(q, idx)

    def hl_name(self) -> str:
        return "rotate"


def _retract_request(ctx: EngineContext, env_ids: Tensor, label: str) -> PhaseRequest:
    """Lift the end-effector straight up out of contact (all blocks excluded, as LiftTrajectory)."""
    ee = ctx.sim.ee_pose()[env_ids].clone()
    ee[:, 2] += RETRACT_HEIGHT
    excl = torch.ones(
        int(env_ids.numel()), len(ctx.block_names), dtype=torch.bool, device=ctx.device
    )
    return PhaseRequest("ik_interp", label, goals=ee, ticks=RETRACT_ROWS, exclude=excl)
