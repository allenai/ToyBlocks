"""Push + align: slide a block flush onto one side of another with two closed-loop policies.

``push_align(a, b, side)`` (domain actions ``push_align_<side>``):

1. ``approach``: cuRobo plans to the pre-skill pose above ``a`` (as the RL rotate), then
   ``close`` closes the gripper to the policies' hold opening in free space.
2. ``push``: the push policy (long range, ~3 cm accurate) drives ``a`` to a staging point
   :data:`~toyblocks.vecgen.symbolic.sides.ALIGN_STAGE_DISTANCE` out from the goal along
   the side's normal: inside the align policy's training range and clear of ``b``.
3. ``lift``: the arm lifts straight up off the table to just above ``a``'s top, where the
   align env starts its gripper (within a few cm of the block in xy, any yaw).
4. ``align``: the align policy (short range, ~1 cm / 0.2 rad accurate) drives ``a`` to the
   goal flush beside ``b`` (1 mm gap, ``a`` turned to ``b``'s edge yaw), as its training
   env's distractor column 0 sits beside the goal.
5. ``retract`` / ``open`` / ``settle``.

Steps 2-3 are skipped when the align policy alone can reach the goal
(:func:`~toyblocks.vecgen.symbolic.sides.needs_push`). When ``b`` itself is in the way of
the push to the staging point, a ``detour`` push first takes ``a`` to a point beside ``b``. Blocks in the push path are moved
aside beforehand by the planner (``in_push_path`` facts, :mod:`~toyblocks.vecgen.symbolic.derived`).

Each policy is a runner with the :class:`~toyblocks.vecgen.skills.rl.RLRunner` interface:
an RL checkpoint (``<domain>/checkpoints/{push,align}``; run.py ``--rl-skills push_align``)
or, until checkpoints exist, :class:`ScriptedPushRunner`, a closed-loop scripted pusher
standing in for both. The RL executors feed the policies the real scene: the pushed block,
the goal pose, and (for distractor-trained checkpoints) the nearest other blocks as the
env's distractors, with their motion since the policy started.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import torch
from curobo.types import Pose
from torch import Tensor

from toyblocks.vecgen.engine import EngineContext
from toyblocks.vecgen.math import (
    quat_apply,
    quat_inverse,
    quat_mul,
    quat_yaw,
    quat_z_axis,
    world_extents,
    wxyz_to_xyzw,
)
from toyblocks.vecgen.sim import GRIPPER_WAIT_TICKS, TICK_DT
from toyblocks.vecgen.skills.base import PhaseRequest, Skill
from toyblocks.vecgen.skills.rl import PRE_RL_BASE_ABOVE_TOP, _retract_request, _start_pose
from toyblocks.vecgen.skills.rl_trajectory import BaseRLTrajectory, checkpoint_dir
from toyblocks.vecgen.symbolic.sides import edge_yaw, push_plan, side_satisfied

log = logging.getLogger("vecgen.push_align")

PUSH_MAX_STEPS = 300  # 12 s of policy control (the push env's episode is 6 s)
ALIGN_MAX_STEPS = 150  # the align env's horizon
# distractor candidates: other blocks within this xy distance of the pushed block and this
# height difference (parked blocks of superset packages sit far away / below the table)
DISTRACTOR_MAX_XY = 0.8
DISTRACTOR_MAX_DZ = 0.3
GRAVEYARD_Z = -2.0  # world z of an unused distractor slot (masked out of the observation)
# after the push: lift by the block's height + this (the tips start ~1 cm above the table)
LIFT_CLEARANCE = 0.03
LIFT_ROWS = 15
# a push that turns the block's up axis by more than this tipped it onto another face: the
# align goal then turns the live orientation, as there is no start face left to keep
KEEP_FACE_MAX_TILT = math.radians(20.0)


def keep_start_face(goal_q: Tensor, start_q: Tensor, live_q: Tensor, q_b: Tensor) -> Tensor:
    """Align goal orientation ``[4]`` (wxyz) that keeps the face the block showed before the push.

    :func:`~toyblocks.vecgen.symbolic.sides.side_goal_pose` turns the *live* orientation by the
    smallest yaw onto b's edge yaw, so a push that spun the block past 45 deg would end it a
    quarter turn off (a readable letter shows a side face). This turns the *start* orientation
    from its edge yaw to b's, unfolded: both edge yaws lie within 45 deg of the same table axis,
    so the block keeps its orientation class (a fold to +-45 deg would turn a block 30 deg one
    way of the axis against b 30 deg the other way across the 45 deg boundary). The turn stays
    under 90 deg, the align policy's training range; the result is in the live quaternion's
    hemisphere. ``goal_q`` when the push tipped the block (up axis turned more than
    :data:`KEEP_FACE_MAX_TILT`)."""
    rel = quat_mul(live_q, quat_inverse(start_q))
    if float(quat_z_axis(rel)[2].clamp(-1.0, 1.0).acos()) > KEEP_FACE_MAX_TILT:
        return goal_q
    delta = edge_yaw(q_b) - edge_yaw(start_q)
    q = quat_mul(quat_yaw(delta), start_q)
    return -q if float((q * live_q).sum()) < 0.0 else q

# ---------------------------------------------------------------- RL executors

#: per-env buffers the push / align / rotate envs allocate in _after_scene_setup, which a
#: config_setup_only pseudo env skips; NaN = "no best mark yet" (reset_episode_buffers)
_NAN_BUFFERS = (
    "_last_reach_dist",
    "_last_pos_err",
    "_last_pos_dist",
    "_last_pos_fine",
    "_last_pos_inner",
    "_last_ori_err",
    "_last_ori_fine",
    "_last_ori_inner",
    "_reach_mark",
    "_pos_mark",
    "_ori_mark",
)
_FLAG_BUFFERS = ("_in_success", "_oriented_once", "_reach_achieved")
_ACTION_BUFFERS = ("actions", "prev_actions", "prev_prev_actions")


def checkpoint_task(ckpt_name: str) -> str | None:
    """The env id a checkpoint was trained on (``env.task`` of its config.json; wandb dumps
    wrap entries in ``{"value": ...}``), or None."""
    path = checkpoint_dir() / ckpt_name / "config.json"
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    env = raw.get("env")
    if isinstance(env, dict) and "value" in env and "_wandb" in raw:
        env = env["value"]
    task = env.get("task") if isinstance(env, dict) else None
    return task if isinstance(task, str) else None


class _Field:
    def __init__(self, t: Tensor) -> None:
        self.torch = t


class _SlotData:
    def __init__(self, n: int, device: torch.device) -> None:
        self.root_pos_w = _Field(torch.zeros(n, 3, device=device))
        quat = torch.zeros(n, 4, device=device)
        quat[:, 3] = 1.0  # sim layout xyzw
        self.root_quat_w = _Field(quat)


class _DistractorSlot:
    """Stands in for one ``rl_env.distractors[i]``: row ``e`` holds the real block assigned to
    env ``e``'s slot ``i`` (world frame, sim layout), or a pose below the floor when unused."""

    def __init__(self, n: int, device: torch.device) -> None:
        self.data = _SlotData(n, device)


class GoalPoseRLTrajectory(BaseRLTrajectory):
    """Executor of a goal-pose RL policy (the push and align envs).

    The pseudo env (built from the checkpoint's training env, ``env.task`` in its
    config.json when that env is registered) observes env ``e``'s pushed block and goal; with
    a distractor-trained env, its distractor slots are the real blocks nearest the pushed
    one (at most the env's ``num_distractors``), their spawn poses those at the policy's
    start, and the geodesic distance field is rebuilt around them."""

    def __init__(self, argument_name: str, ckpt_name: str | None = None) -> None:
        super().__init__(argument_name)
        if ckpt_name:
            self.ckpt_name = ckpt_name
        self._assigned: dict[int, list[str]] = {}

    def load_rl_agent(self, simulator: Any) -> None:
        task = checkpoint_task(self.ckpt_name)
        if task and task in gym.registry and task != self.rl_task_id:
            log.info("%s: checkpoint trained on %s", self.ckpt_name, task)
            self.rl_task_id = task
        super().load_rl_agent(simulator)

    def _setup_asset_references(self, base_env: Any, rl_env: Any, env_data: dict, env_ids: Any = None) -> None:
        rl_env.block = base_env.scene[env_data[env_ids[0]]["obj"]]
        if not hasattr(rl_env, "block_sizes"):
            block_size = torch.tensor(rl_env.dr_cfg.block_size, device=base_env.device, dtype=torch.float32)
            rl_env.block_sizes = block_size.unsqueeze(0).expand(base_env.num_envs, -1).clone()
        from toyblocks.utils import obs_utils

        bbox = obs_utils.get_bounding_box(rl_env.block)
        rl_env.block_sizes[env_ids] = bbox[env_ids, 1] - bbox[env_ids, 0]

    def prepare_rl_env(self, base_env: Any, rl_env: Any, env_data: dict, active_env_ids: Any) -> None:
        n, dev = base_env.num_envs, base_env.device
        ids = list(active_env_ids)
        for name in _NAN_BUFFERS:
            if not hasattr(rl_env, name):
                setattr(rl_env, name, torch.full((n,), float("nan"), device=dev))
        for name in _FLAG_BUFFERS:
            if not hasattr(rl_env, name):
                setattr(rl_env, name, torch.zeros(n, dtype=torch.bool, device=dev))
        for name in ("last_tcp_pos", "last_last_tcp_pos"):
            if not hasattr(rl_env, name):
                setattr(rl_env, name, torch.full((n, 3), float("nan"), device=dev))
        if not hasattr(rl_env, "tcp_rate_max"):
            rl_env.tcp_rate_max = torch.zeros(n, device=dev)
        for name, shape in (("goal_pos", (n, 3)), ("goal_quat", (n, 4)), ("table_height_offset", (n,))):
            if not hasattr(rl_env, name):
                setattr(rl_env, name, torch.zeros(*shape, device=dev))
        art = rl_env.robot.articulation
        if not hasattr(rl_env, "_tracking_joint_ids"):
            rl_env._tracking_joint_ids = [
                i for i, jn in enumerate(art.joint_names) if not any(k in jn for k in ("finger", "knuckle"))
            ]
        if not hasattr(rl_env, "_finger_joint_ids"):
            rl_env._finger_joint_ids, _ = art.find_joints(["finger_joint"])
        finger_upper = art.data.joint_pos_limits.torch[0, rl_env._finger_joint_ids, 1]
        self.gripper_hold_target = float(rl_env.cfg.robot.gripper_close_fraction * finger_upper)
        n_act = len(rl_env.kinematics.joint_ids)
        for name in _ACTION_BUFFERS:
            if not hasattr(rl_env, name):
                setattr(rl_env, name, torch.zeros(n, n_act, device=dev))
        # goal poses are env-local (the env's goal_pos is world minus env_origins), quats xyzw
        rl_env.goal_pos[ids] = torch.stack([env_data[e]["target_pose"].position for e in ids]).squeeze(1)
        rl_env.goal_quat[ids] = torch.stack([env_data[e]["target_pose"].quaternion for e in ids]).squeeze(1)
        table = base_env.scene.rigid_objects["workspace_table"].data.root_pose_w.torch
        rl_env.table_height_offset[ids] = table[ids, 2]
        rl_env.goal_pos[ids, 2] = rl_env.block.data.root_pos_w.torch[ids, 2]
        rl_env.table_penetration = torch.zeros(n, device=dev)
        if getattr(rl_env.cfg, "enable_distractors", False):
            self._start_distractors(base_env, rl_env, env_data, ids)

    def reset_episode_buffers(self, rl_env: Any, env_ids: Any) -> None:
        """The env's _reset_episode_buffers for the pseudo env: best-distance marks and rate
        trackers restart."""
        for name in _NAN_BUFFERS:
            if hasattr(rl_env, name):
                getattr(rl_env, name)[env_ids] = float("nan")
        for name in _FLAG_BUFFERS:
            if hasattr(rl_env, name):
                getattr(rl_env, name)[env_ids] = False
        rl_env.last_tcp_pos[env_ids] = float("nan")
        rl_env.last_last_tcp_pos[env_ids] = float("nan")
        rl_env.tcp_rate_max[env_ids] = 0.0
        for name in _ACTION_BUFFERS:
            getattr(rl_env, name)[env_ids] = 0.0

    # ---- distractors
    def _start_distractors(self, base_env: Any, rl_env: Any, env_data: dict, ids: list[int]) -> None:
        n, dev = base_env.num_envs, base_env.device
        d = int(rl_env.cfg.num_distractors)
        if len(getattr(rl_env, "distractors", [])) != d or not isinstance(rl_env.distractors[0], _DistractorSlot):
            rl_env.distractors = [_DistractorSlot(n, dev) for _ in range(d)]
            rl_env.distractors_init_pos = torch.zeros(n, d, 3, device=dev)
            rl_env.distractors_init_quat = torch.zeros(n, d, 4, device=dev)
            rl_env.active_distractor_mask = torch.zeros(n, d, dtype=torch.bool, device=dev)
            if rl_env.cfg.use_geodesic_map:
                gn = rl_env.cfg.geodesic_grid_n
                rl_env.geodesic_cell_pos = torch.zeros(n, gn, gn, 3, device=dev)
                rl_env.geodesic_dist_field = torch.zeros(n, gn, gn, device=dev)
                rl_env.geodesic_blocked = torch.zeros(n, gn, gn, dtype=torch.bool, device=dev)
        scene = base_env.scene
        for e in ids:
            moved = scene[env_data[e]["obj"]].data.root_pos_w.torch[e]
            near: list[tuple[float, str]] = []
            for name in env_data[e].get("others", ()):
                p = scene[name].data.root_pos_w.torch[e]
                dxy = float((p[:2] - moved[:2]).norm())
                if dxy < DISTRACTOR_MAX_XY and abs(float(p[2] - moved[2])) < DISTRACTOR_MAX_DZ:
                    near.append((dxy, name))
            self._assigned[e] = [name for _, name in sorted(near)[:d]]
        self.refresh_observed(base_env, rl_env, ids)
        idx = torch.tensor(ids, dtype=torch.long, device=dev)
        pos = torch.stack([s.data.root_pos_w.torch for s in rl_env.distractors], dim=1)
        quat = torch.stack([s.data.root_quat_w.torch for s in rl_env.distractors], dim=1)
        rl_env.distractors_init_pos[idx] = pos[idx]
        rl_env.distractors_init_quat[idx] = quat[idx]
        for e in ids:
            rl_env.active_distractor_mask[e] = False
            rl_env.active_distractor_mask[e, : len(self._assigned[e])] = True
        if rl_env.cfg.use_geodesic_map:
            if not hasattr(rl_env, "table_quat"):
                rl_env.table_quat = torch.zeros(n, 4, device=dev)
                rl_env.table_top_pos = torch.zeros(n, 3, device=dev)
            rl_env._refresh_table_frame(scene._ALL_INDICES)
            goal_w = rl_env.goal_pos[idx] + scene.env_origins[idx]
            rl_env._compute_geodesic_field(idx, goal_w, rl_env.table_quat[idx], rl_env.table_top_pos[idx])

    def refresh_observed(self, base_env: Any, rl_env: Any, env_ids: list[int]) -> None:
        """Copy each env's assigned blocks into the distractor slots (every observation)."""
        if not getattr(rl_env.cfg, "enable_distractors", False) or not hasattr(rl_env, "distractors"):
            return
        scene = base_env.scene
        dev = base_env.device
        for i, slot in enumerate(rl_env.distractors):
            groups: dict[str, list[int]] = {}
            empty: list[int] = []
            for e in env_ids:
                names = self._assigned.get(e, [])
                (groups.setdefault(names[i], []) if i < len(names) else empty).append(e)
            for name, envs in groups.items():
                idx = torch.tensor(envs, dtype=torch.long, device=dev)
                data = scene[name].data
                slot.data.root_pos_w.torch[idx] = data.root_pos_w.torch[idx]
                slot.data.root_quat_w.torch[idx] = data.root_quat_w.torch[idx]
            if empty:
                idx = torch.tensor(empty, dtype=torch.long, device=dev)
                slot.data.root_pos_w.torch[idx] = scene.env_origins[idx]
                slot.data.root_pos_w.torch[idx, 2] = GRAVEYARD_Z
                slot.data.root_quat_w.torch[idx] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)


class PushTrajectory(GoalPoseRLTrajectory):
    rl_task_id: str = "ToyBlocks-Push-Distractors-v0"
    ckpt_name: str = "push"


class AlignTrajectory(GoalPoseRLTrajectory):
    rl_task_id: str = "ToyBlocks-Align-Distractors-v0"
    ckpt_name: str = "align"


# ---------------------------------------------------------------- scripted stand-in

# robotiq_arg2f_base_link (the IK / ee_pose link) to the closed finger tips
EE_TO_TIP = 0.173
PAD_CLEARANCE = 0.012  # finger pad half thickness + margin behind the block face
APPROACH_HEIGHT = 0.03  # tip clearance over the block top while moving behind it
TIP_ABOVE_BOTTOM = 0.012  # tip height above the block's bottom face while pushing
PUSH_LEAD = 0.015  # the commanded tip leads the contact point by this much
MOVE_SPEED = 0.15  # m/s, free moves behind / down to the block
REACH_TOL = 0.004  # m, a free move's waypoint counts as reached
# the Robotiq fingers close along the base link's x axis (outer knuckles at x = +-0.031,
# fr3_model_full_robotiq_2f85_kinematics.urdf) and their linkage reaches ~4 cm out along it,
# so the pusher turns that axis across the push and pushes with the pad edges
FINGER_AXIS_LOCAL = (1.0, 0.0, 0.0)
TURN_SPEED = 1.5  # rad/s, wrist turn to that yaw while moving behind the block


class ScriptedPushRunner:
    """Closed-loop scripted pusher with the :class:`~toyblocks.vecgen.skills.rl.RLRunner`
    interface, standing in for a push / align checkpoint.

    From the pose above the block it turns the wrist so the closed pads face the push and moves
    the fingers behind the block (opposite the goal), lowers them to just above the table, then pushes towards the goal at ``speed``,
    re-aiming every tick at the block's live position, until the block is within
    ``tolerance`` of the goal (xy) or ``max_steps`` ticks pass. Orientation is not
    controlled. Each tick solves batched IK for the commanded end-effector pose, which
    moves at most ``speed`` (``MOVE_SPEED`` off contact) per tick. The skill sets ``ctx``.
    """

    settle_ticks = 0
    profile: str | None = None

    def __init__(self, name: str, tolerance: float, speed: float, max_steps: int) -> None:
        self.name = name
        self.tolerance = tolerance
        self.speed = speed
        self.max_steps = max_steps
        self.ctx: EngineContext | None = None
        self.steps: dict[int, int] = {}
        self._env: dict[int, dict[str, Any]] = {}

    def load(self) -> None:
        pass

    def start(self, env_ids: list[int], env_data: dict[int, dict[str, Any]]) -> None:
        assert self.ctx is not None, "ScriptedPushRunner.ctx is set by the skill"
        ids = torch.tensor(env_ids, dtype=torch.long, device=self.ctx.device)
        ee = self.ctx.sim.ee_pose()[ids]
        q = self.ctx.sim.joint_pos()[ids]
        poses = self.ctx.block_poses()[ids]
        axis = torch.tensor(FINGER_AXIS_LOCAL, device=self.ctx.device)
        for i, e in enumerate(env_ids):
            j = self.ctx.block_index[env_data[e]["obj"]]
            goal = env_data[e]["goal"][:2].to(self.ctx.device)
            u = goal - poses[i, j, :2]
            finger = quat_apply(ee[i, 3:7], axis)[:2]
            # yaw that turns the finger axis across the push (either way round: the smaller turn)
            turn = math.atan2(float(u[1]), float(u[0])) + math.pi / 2 - math.atan2(float(finger[1]), float(finger[0]))
            turn = (turn + math.pi / 2) % math.pi - math.pi / 2
            self.steps[e] = 0
            self._env[e] = {
                "block": j,
                "goal": goal,
                "stage": "over",
                "cmd": ee[i].clone(),
                "turn": turn,
                "q": q[i].clone(),
                "dist": float("inf"),
            }

    def step(self, env_ids: list[int]) -> Tensor:
        ctx = self.ctx
        assert ctx is not None
        dev = ctx.device
        ids = torch.tensor(env_ids, dtype=torch.long, device=dev)
        poses = ctx.block_poses()[ids]
        sizes = ctx.geo.sizes[ids]
        goals = []
        for i, e in enumerate(env_ids):
            st = self._env[e]
            j = st["block"]
            p, ext = poses[i, j], world_extents(poses[i, j, 3:7], sizes[i, j])
            to_goal = st["goal"] - p[:2]
            st["dist"] = float(to_goal.norm())
            u = to_goal / to_goal.norm().clamp(min=1e-6)
            half = 0.5 * float(ext[:2].max())
            behind = p[:2] - u * (half + PAD_CLEARANCE)
            tip_push = float(p[2] - ext[2] / 2 + TIP_ABOVE_BOTTOM)
            tip_over = float(p[2] + ext[2] / 2 + APPROACH_HEIGHT)
            cmd = st["cmd"]
            if st["stage"] == "over":
                want, step = torch.cat([behind, cmd.new_tensor([tip_over + EE_TO_TIP])]), MOVE_SPEED
            elif st["stage"] == "down":
                want, step = torch.cat([behind, cmd.new_tensor([tip_push + EE_TO_TIP])]), MOVE_SPEED
            else:
                lead = p[:2] - u * (half + PAD_CLEARANCE - PUSH_LEAD)
                want, step = torch.cat([lead, cmd.new_tensor([tip_push + EE_TO_TIP])]), self.speed
            delta = want - cmd[:3]
            dn = float(delta.norm())
            lim = step * TICK_DT
            cmd[:3] = want if dn <= lim else cmd[:3] + delta * (lim / dn)
            if st["turn"] != 0.0:
                dyaw = max(-TURN_SPEED * TICK_DT, min(TURN_SPEED * TICK_DT, st["turn"]))
                cmd[3:7] = quat_mul(quat_yaw(cmd.new_tensor(dyaw)), cmd[3:7])
                st["turn"] -= dyaw
            reached = float((want - cmd[:3]).norm()) < REACH_TOL and st["turn"] == 0.0
            if st["stage"] in ("over", "down") and reached:
                st["stage"] = "down" if st["stage"] == "over" else "push"
            goals.append(cmd.clone())
        goal_t = torch.stack(goals)
        q_now = torch.stack([self._env[e]["q"] for e in env_ids])
        ok, q, perr, rerr = ctx.geo.ik(ids, goal_t, seeds=q_now)
        accept = ok | ((perr <= 0.005) & (rerr <= 0.05))
        out = torch.where(accept[:, None], q, q_now)
        for i, e in enumerate(env_ids):
            self._env[e]["q"] = out[i].clone()
            self.steps[e] = self.steps.get(e, 0) + 1
        return out

    def done(self, env_ids: list[int]) -> Tensor:
        flags = []
        for e in env_ids:
            st = self._env[e]
            reached = st["stage"] == "push" and st["dist"] <= self.tolerance
            capped = self.steps.get(e, 0) >= self.max_steps
            if reached or capped:
                log.debug(
                    "env %d: scripted %s %s after %d ticks (%.1f mm from goal)",
                    e, self.name, "reached" if reached else "step cap", self.steps.get(e, 0), 1000 * st["dist"],
                )
            flags.append(reached or capped)
        return torch.tensor(flags, dtype=torch.bool, device=self.ctx.device if self.ctx else "cpu")

    def stop(self, env_ids: list[int]) -> None:
        for e in env_ids:
            self._env.pop(e, None)
            self.steps.pop(e, None)


def scripted_runners() -> tuple[ScriptedPushRunner, ScriptedPushRunner]:
    """Stand-ins for the push (3 cm, fast) and align (5 mm, slow) checkpoints."""
    return (
        ScriptedPushRunner("push", tolerance=0.03, speed=0.06, max_steps=PUSH_MAX_STEPS),
        ScriptedPushRunner("align", tolerance=0.005, speed=0.02, max_steps=ALIGN_MAX_STEPS),
    )


# ---------------------------------------------------------------- skill


class PushAlign(Skill):
    """``push_align(a, b, side)``: push ``a`` near ``b`` with the push runner, then align it flush
    on ``side`` of ``b`` with the align runner (see the module docstring)."""

    name = "push_align"
    phases = ["approach", "close", "detour", "push", "lift", "align", "retract", "open", "settle"]
    retry_from_live = True
    _PUSH_ONLY = frozenset({"detour", "push", "lift"})

    def __init__(self, push_runner: Any, align_runner: Any) -> None:
        self.push_runner = push_runner
        self.align_runner = align_runner
        # env -> the blocks the planner would clear from that env's push paths now (the driver's
        # derived ``in_push_path`` facts); None: no check at begin
        self.blockers_fn: Callable[[int], list[str]] | None = None

    def _hold(self, runner: Any) -> tuple[float | None, bool | None]:
        """(gripper_target, closed) to hold during a runner's phase: an RL checkpoint's hold
        opening, else fully closed."""
        executor = getattr(runner, "executor", None)
        if executor is not None:
            runner.load()
            return float(executor.gripper_hold_target), None
        return None, True

    def _live(self, ctx: EngineContext, env_ids: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Live poses and sizes of each env's pushed block and target ``[B, 7]`` / ``[B, 3]``."""
        envs = env_ids.tolist()
        ar = torch.arange(len(envs), device=ctx.device)
        ja = torch.tensor([ctx.params[e]["block"] for e in envs], dtype=torch.long, device=ctx.device)
        jb = torch.tensor([ctx.params[e]["target"] for e in envs], dtype=torch.long, device=ctx.device)
        poses = ctx.block_poses()[env_ids]
        sizes = ctx.geo.sizes[env_ids]
        return poses[ar, ja], poses[ar, jb], sizes[ar, ja], sizes[ar, jb]

    def _plans(self, ctx: EngineContext, env_ids: Tensor) -> list[dict[str, Tensor]]:
        """Each env's push plan (:func:`~toyblocks.vecgen.symbolic.sides.push_plan`) from the
        live poses (the target may have been nudged since begin)."""
        pa, pb, sa, sb = self._live(ctx, env_ids)
        return [push_plan(pa[i], pb[i], sa[i], sb[i], ctx.params[e]["side"]) for i, e in enumerate(env_ids.tolist())]

    def _targets(self, ctx: EngineContext, env_ids: Tensor, phase: str) -> Tensor:
        """Goal pose ``[B, 7]`` of a policy phase: the detour / staging point keeping the block's
        orientation (push env goals do), or the flush goal for the align, turned to keep the face
        the block showed at begin (:func:`keep_start_face`)."""
        pa, pb = self._live(ctx, env_ids)[:2]
        out = pa.clone()
        for i, (e, plan) in enumerate(zip(env_ids.tolist(), self._plans(ctx, env_ids), strict=True)):
            if phase == "align":
                out[i] = plan["goal"]
                out[i, 3:7] = keep_start_face(plan["goal"][3:7], ctx.params[e]["start_quat"], pa[i, 3:7], pb[i, 3:7])
            else:
                out[i, :2] = plan["detour_xy"] if phase == "detour" else plan["stage"]
        return out

    def _env_data(self, ctx: EngineContext, e: int, pose: Tensor) -> dict[str, Any]:
        name = ctx.params[e]["obj"]
        return {
            "obj": name,
            # the RL env reads sim-layout quaternions (xyzw); vecgen is wxyz
            "target_pose": Pose(position=pose[:3].reshape(1, 3), quaternion=wxyz_to_xyzw(pose[3:7].reshape(1, 4))),
            "goal": pose.clone(),
            "robot": "robot",
            "others": [n for n in ctx.block_names if n != name],
        }

    def begin(self, ctx: EngineContext, env_ids: Tensor, args: list[tuple[str, ...]]) -> Tensor:
        dev = ctx.device
        envs = env_ids.tolist()
        for i, e in enumerate(envs):
            a, b, side = args[i]
            ctx.params[e].update({"block": ctx.block_index[a], "target": ctx.block_index[b], "obj": a, "side": side})
        pa, _pb, sa, _sb = self._live(ctx, env_ids)
        ja = torch.tensor([ctx.params[e]["block"] for e in envs], dtype=torch.long, device=dev)
        half_h = world_extents(pa[:, 3:7], sa)[:, 2] / 2.0
        ok, start = _start_pose(ctx, env_ids, ja, half_h + PRE_RL_BASE_ABOVE_TOP)
        for i, (e, plan) in enumerate(zip(envs, self._plans(ctx, env_ids), strict=True)):
            push, detour = bool(plan["push"]), bool(plan["detour"])
            ctx.params[e].update(
                {"push": push, "detour": detour, "start_pose": start[i].clone(), "start_quat": pa[i, 3:7].clone()}
            )
            log.debug("env %d: push_align %s %s %s (push %s, detour %s, %.0f mm to goal)", e, *args[i], push, detour,
                      1000 * float((pa[i, :2] - plan["goal"][:2]).norm()))
        if self.blockers_fn is not None:
            for i, e in enumerate(envs):
                blockers = self.blockers_fn(e) if bool(ok[i]) else []
                if blockers:
                    # a or b moved since FF planned (or something was knocked in): the engine
                    # re-plans from the live state, which clears them first
                    ctx.params[e]["_replan"] = f"push path blocked by {blockers}"
        return ok

    def skips(self, ctx: EngineContext, phase: str, env: int) -> bool:
        if phase == "detour" and not ctx.params[env]["detour"]:
            return True
        return phase in self._PUSH_ONLY and not ctx.params[env]["push"]

    def request(self, ctx: EngineContext, phase: str, env_ids: Tensor) -> PhaseRequest:
        envs = env_ids.tolist()
        for runner in (self.push_runner, self.align_runner):
            if hasattr(runner, "ctx"):
                runner.ctx = ctx
        if phase == "approach":
            goals = torch.stack([ctx.params[e]["start_pose"] for e in envs])
            return PhaseRequest("plan", "push_align_approach_traj", goals=goals)
        if phase == "close":
            target, closed = self._hold(self.push_runner)
            return PhaseRequest(
                "gripper", "push_align_close_traj", gripper_target=target, closed=closed, ticks=GRIPPER_WAIT_TICKS
            )
        if phase in ("detour", "push", "align"):
            runner = self.align_runner if phase == "align" else self.push_runner
            target, _closed = self._hold(runner)
            poses = self._targets(ctx, env_ids, phase)
            return PhaseRequest(
                "policy",
                f"{phase}_traj",
                gripper_target=target,
                ticks=runner.settle_ticks,
                extra={
                    "runner": runner,
                    "env_data": {e: self._env_data(ctx, e, poses[i]) for i, e in enumerate(envs)},
                    "profile": runner.profile,
                },
            )
        if phase == "lift":
            # the fingers push just above the table: lift them clear of the block's top so the
            # align policy starts above it, as in its training env
            pa, _pb, sa, _sb = self._live(ctx, env_ids)
            ee = ctx.sim.ee_pose()[env_ids].clone()
            ee[:, 2] += world_extents(pa[:, 3:7], sa)[:, 2] + LIFT_CLEARANCE
            excl = torch.ones(len(envs), len(ctx.block_names), dtype=torch.bool, device=ctx.device)
            return PhaseRequest("ik_interp", "push_lift_traj", goals=ee, ticks=LIFT_ROWS, exclude=excl)
        if phase == "retract":
            return _retract_request(ctx, env_ids, "push_align_retract_traj")
        if phase == "open":
            return PhaseRequest("gripper", "push_align_retract_traj", closed=False, ticks=GRIPPER_WAIT_TICKS)
        if phase == "settle":
            return PhaseRequest("hold", "push_align_retract_traj", ticks=3)
        raise ValueError(phase)

    def verify(self, ctx: EngineContext, env_ids: Tensor) -> Tensor:
        pa, pb, sa, sb = self._live(ctx, env_ids)
        return torch.stack(
            [side_satisfied(pa[i], pb[i], sa[i], sb[i], ctx.params[e]["side"]) for i, e in enumerate(env_ids.tolist())]
        )


def build_push_align(sim: Any, rl: bool, ckpts: tuple[str, str] = ("push", "align")) -> PushAlign:
    """The skill with RL runners on the ``ckpts`` checkpoints, or the scripted stand-ins."""
    if not rl:
        return PushAlign(*scripted_runners())
    from toyblocks.vecgen.skills.rl import RLRunner

    return PushAlign(
        RLRunner(PushTrajectory("push_traj", ckpts[0]), sim, PUSH_MAX_STEPS),
        RLRunner(AlignTrajectory("align_traj", ckpts[1]), sim, ALIGN_MAX_STEPS),
    )


__all__ = [
    "AlignTrajectory",
    "GoalPoseRLTrajectory",
    "PushAlign",
    "PushTrajectory",
    "ScriptedPushRunner",
    "build_push_align",
    "checkpoint_task",
    "scripted_runners",
]

