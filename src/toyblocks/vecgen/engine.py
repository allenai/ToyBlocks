"""The lockstep engine: programs -> skills -> batched geometry -> segment tables -> sim.

Per tick: gather one target row per env, write all targets, step the sim, record.
At segment boundaries (only), envs are grouped by (skill, phase) and their next
segments are produced with batched IK / planning. At skill boundaries the effect is
verified on the live state; failing envs restore the pre-skill snapshot and retry with
freshly sampled parameters, or give up after ``max_attempts``.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict, deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from toyblocks.utils.reset_states_io import describe_spawn_profile
from toyblocks.vecgen.fr3_limits import TAU_MAX as FR3_TAU_MAX
from toyblocks.vecgen.fr3_limits import limit_usage, velocity_ratio
from toyblocks.vecgen.geometry import Geometry
from toyblocks.vecgen.motion_stats import MotionStats
from toyblocks.vecgen.program import EnvProgramState, Phase, Program, SkillCall
from toyblocks.vecgen.segments import (
    Segment,
    SegmentTable,
    finite_difference_ff,
    min_jerk_rows,
    resample_rows,
    retime_faster,
    retime_faster_keep_tail,
    retime_slower,
)
from toyblocks.vecgen.sim import GRIPPER_WAIT_TICKS, TICK_DT, VecSim
from toyblocks.vecgen.skills.base import PhaseRequest, Skill
from toyblocks.vecgen.symbolic.predicates import goal_facts_satisfied

log = logging.getLogger("vecgen")
FR3_MAX_RETIME = 4.0  # cap on the slow-down applied to keep a plan inside the FR3 velocity limits
FR3_MAX_SPEEDUP = 3.0  # cap on the uniform speed-up of a plan toward the FR3 limits
# RL moving handoff under the FR3 speed-up: rows beyond the cut tail (and the gripper lead) that
# keep the plan's stock timing, and the rows over which the speed-up ramps down into them, so
# the policy takes over at the arrival speed it was trained on
HANDOFF_STOCK_MARGIN_ROWS = 5
HANDOFF_BLEND_ROWS = 10


@dataclass
class EngineConfig:
    max_attempts: int = 3
    reset_settle_ticks: int = 4
    done_hold_ticks: int = 25  # the orchestrator's DoneMarker (100 physics steps)
    segment_capacity: int = 1500
    target_ff: bool = True
    # cancel the arm's joint friction in motion-planned commands so it reaches the planned
    # grasp / place poses (VecSim.friction_comp_offset); RL skill policies are left as trained
    friction_comp: bool = True
    profile: str = "medium"
    verify_settle_ticks: int = 3
    max_episode_ticks: int = 6000
    max_replans: int = 2  # FF re-plans from the live state after a skill's retries run out
    # Re-plan from the live state when a finished action moved a block it does not involve by
    # more than disturb_pos_m or turned it by more than disturb_rot_deg (the eval's collision
    # rule), e.g. a rotate that knocked a neighbour off its stack: the rest of the plan
    # assumed that block's old pose and orientation. Budgeted apart from max_replans.
    disturb_replan: bool = True
    disturb_pos_m: float = 0.02
    disturb_rot_deg: float = 15.0
    max_disturb_replans: int = 3
    # end the episode as a failure instead of re-planning when an action disturbs a block it
    # does not involve (needs disturb_replan, which records the action's start poses)
    fail_on_disturbance: bool = False
    async_workers: int = 4  # worker threads for skills' async_phases (0 = build on the sim thread)
    plan_gather_ticks: int = (
        8  # how long a plan request may wait for others to batch with (0 = never)
    )
    plan_gather_min: int = 4  # rows that end the wait early
    # keep every env busy until the episode target is met; episodes still in flight at
    # that point are closed as failures ("cut: episode target reached") instead of being
    # drained by a shrinking set of live envs
    cut_tail: bool = False
    # start every reset state at most once: an env whose scene profile has no unstarted
    # state left idles instead of cycling them (multi-problem packages, whose episode
    # target is one episode per reset state)
    reset_states_once: bool = False
    # ik_interp moves (pick lift, place lower, retreat) follow the straight EE line: IK at
    # this many waypoints, each seeded from the previous solution, and the joint path runs
    # through them. A waypoint whose joints move more than ik_line_max_step (rad, any
    # joint) from the previous one is an IK branch switch: re-solved up to ik_line_retries
    # times, then the phase fails (retry / re-plan) instead of sweeping the arm sideways.
    # A path that still leaves the line by more than ik_line_max_dev (checked by FK) is
    # re-solved with a waypoint per row, and fails if it is still off.
    ik_line_waypoints: int = 5
    ik_line_max_step: float = 0.3
    ik_line_retries: int = 2
    ik_line_max_dev: float = 0.005  # m: how far the EE path may leave the straight line
    # solve transport plans on a planner thread while the sim keeps stepping the other envs
    # (the pool call is one CUDA-graph replay, so the thread releases the GIL while it runs)
    async_plans: bool = True
    # run FF for newly assigned envs on a thread while they settle (the tick never waits)
    async_programs: bool = True
    # speed-ups for the segments the engine times itself (cuRobo plans are timed by the
    # planner's joint limits, Geometry(motion_limits=...)): ik_interp segments run in
    # ceil(ticks / interp_speed) rows, gripper waits in round(ticks * gripper_ticks_scale),
    # holds (segment holds, "hold" requests, the episode's done hold) in round(ticks *
    # hold_scale), and "rows" segments (scripted flip / rotate) are resampled rows_speed x faster
    interp_speed: float = 1.0
    gripper_ticks_scale: float = 1.0
    hold_scale: float = 1.0
    rows_speed: float = 1.0
    # ik_interp timing: "linear" joint rows (no feed-forward) or "smooth" minimum-jerk rows
    # carrying velocity / acceleration for target feed-forward (less lag at speed)
    interp_profile: str = "linear"
    # with "smooth": time each ik_interp move from its joint distance so its peak joint velocity
    # / acceleration stay within these limits (min-jerk peaks at 1.875 d/T and 5.77 d/T^2),
    # never longer than the skill's stock duration; None = ceil(ticks / interp_speed) rows
    interp_max_accel: float | None = None
    interp_max_vel: float = 2.0
    # give "rows" segments (scripted flip / rotate) finite-difference velocity / acceleration so
    # target feed-forward folds their dynamics into the joint target like planned segments
    rows_ff: bool = False
    # check planned (cuRobo) segments against fr3_margin x the FR3 position-dependent joint
    # velocity limits and slow down any that exceed them (None = no check)
    fr3_margin: float | None = None
    # with fr3_margin: first speed each planned segment up uniformly until its binding
    # velocity / acceleration / jerk reaches fr3_margin x the FR3 limit (cuRobo's plans leave
    # slack: median peak acceleration ~45% of the limit), capped at FR3_MAX_SPEEDUP
    fr3_time_optimal: bool = False
    # cap velocities at Franka's suggested rectangular limits too (fr3_limits.QD_BOX)
    fr3_velocity_box: bool = False
    # collect per-label tracking errors (MotionStats) while running
    track_stats: bool = False
    # joint-7 caps (rad/s, rad/s^2) on plans that carry a block (PhaseRequest.carry): the
    # speed-up stops at them and faster plans are slowed down. None: no cap
    carry_j7_max_vel: float | None = None
    carry_j7_max_accel: float | None = None


@dataclass
class EpisodeRecord:
    env_id: int
    episode_id: int
    reset_state_id: int
    success: bool
    reason: str
    ticks: int
    skills: int


@dataclass
class EngineContext:
    """Everything skills may read or update between ticks."""

    sim: VecSim
    geo: Geometry
    device: torch.device
    block_names: list[str]
    block_index: dict[str, int]
    sizes: Tensor  # [N, K, 3]
    held: Tensor  # [N] block index held, -1 for none
    params: list[dict[str, Any]]
    rng: torch.Generator
    problem_goal: list[Any] = field(default_factory=list)
    # goal facts per problem id (problem streaming); ``problem_goal`` is the fallback
    problem_goals: dict[str, list[Any]] = field(default_factory=dict)
    # per-env program state (read-only for skills: e.g. a place looks at what comes next)
    states: list[Any] = field(default_factory=list)

    def block_poses(self) -> Tensor:
        return self.sim.object_poses(self.block_names)

    def table_pose(self) -> Tensor:
        return self.sim.object_pose("workspace_table")


class Recorder:
    """Optional recording hooks; the default implementation records nothing."""

    def start_episode(
        self, env_id: int, episode_id: int, reset_state_id: int, hl_state: tuple[str, ...] = ()
    ) -> None: ...

    def set_goal(self, env_id: int, goal_text: str) -> None:
        """The goal of the episode just started (play data picks one per episode)."""

    def symbolic(
        self, env_id: int, hl: str, hl_args: tuple[str, ...], ll: str, hl_state: tuple[str, ...] = ()
    ) -> None:
        """A skill starts: its PDDL action and args, the LL label, and ``hl_state``, the
        symbolic state that action starts from (empty when unknown: the last one stands)."""

    def step(self, env_ids: Tensor) -> None: ...

    def frame_mark(self, env_id: int) -> int:
        """A position in env ``env_id``'s recorded frames, for :meth:`drop_since`."""
        return 0

    def drop_since(self, env_id: int, mark: int) -> None:
        """Leave the frames recorded since ``mark`` out of the episode (an undone attempt)."""

    def end_episode(self, env_id: int, success: bool, error: str) -> None: ...

    def finalize(self) -> None: ...


def _slice_state(state: Any, i: int) -> Any:
    """Row ``i`` of a batched state dict (tensors keep a leading batch dim of 1)."""
    if isinstance(state, dict):
        return {k: _slice_state(v, i) for k, v in state.items()}
    if torch.is_tensor(state):
        return state[i : i + 1].clone()
    return state


class Engine:
    def __init__(
        self,
        sim: VecSim,
        geo: Geometry,
        skills: dict[str, Skill],
        program_fn: Callable[[int, int], Program | None],
        cfg: EngineConfig,
        recorder: Recorder | None = None,
        seed: int = 0,
        replan_fn: Callable[[int], Program | None] | None = None,
        programs_fn: Callable[[list[int], list[int]], list[Program | None]] | None = None,
    ) -> None:
        self.sim = sim
        self.replan_fn = replan_fn
        self.programs_fn = programs_fn
        self.geo = geo
        self.skills = skills
        self.program_fn = program_fn
        self.cfg = cfg
        self.rec = recorder or Recorder()
        n = sim.num_envs
        dev = sim.device
        self.n = n
        self.device = dev
        self.table = SegmentTable(n, geo.dof, cfg.segment_capacity, dev)
        self.states = [EnvProgramState(e) for e in range(n)]
        self.phase_idx = [0] * n
        self.snapshots: dict[int, dict[str, Any]] = {}
        # block poses [K, 7] when the env's current action began with an empty hand
        self._action_start_poses: dict[int, Tensor] = {}
        self.motion_stats: MotionStats | None = MotionStats() if cfg.track_stats else None
        self.episode_ticks = torch.zeros(n, dtype=torch.long, device=dev)
        self.next_episode = 0
        self.num_reset_states = sim.num_reset_states()
        # reset states per env spawn slot (matched by profile value), handed out in order:
        # every reset state runs once before any repeats, also when envs finish out of
        # step (streamed problems)
        self._env_slot: list[int] = sim.env_slots()
        self._rs_by_slot: dict[int, list[int]] = sim.reset_states_by_slot()
        self._rs_queue: dict[int, deque[int]] = {
            slot: deque(q) for slot, q in self._rs_by_slot.items()
        }
        # reset states already started (reset_states_once): a state whose profile values
        # match several slots sits in each of their queues
        self._started: set[int] = set()
        self.records: list[EpisodeRecord] = []
        self.ticks = 0
        self.timing: dict[str, float] = defaultdict(float)
        rng = torch.Generator(device="cpu")
        rng.manual_seed(seed)
        self.ctx = EngineContext(
            sim=sim,
            geo=geo,
            device=dev,
            block_names=sim.block_names,
            block_index={name: j for j, name in enumerate(sim.block_names)},
            sizes=geo.sizes,
            held=torch.full((n,), -1, dtype=torch.long, device=dev),
            params=[{} for _ in range(n)],
            states=self.states,
            rng=rng,
        )
        self._ids = torch.arange(n, device=dev)
        self._pending_boundary: list[int] = []
        self._begun: set[int] = set()
        self._wait_since: dict[int, int] = {}
        self._workers = ThreadPoolExecutor(
            max_workers=max(1, cfg.async_workers), thread_name_prefix="vecgen-build"
        )
        self._async: list[tuple[Future, Skill, str, list[int]]] = []
        # envs driven by a closed-loop policy instead of the segment table:
        # env -> (runner, settle ticks left, profile to restore or None)
        self._policy: dict[int, tuple[Any, int, str | None]] = {}
        # transport plans in flight: (future, plan rows, request owners)
        self._planner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vecgen-plan")
        self._planner.submit(geo.mark_main_thread).result()
        self._ff_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vecgen-ff")
        self._programs: list[tuple[Future, list[int], list[int]]] = []
        self._program_pending: set[int] = set()  # envs whose FF result is still due
        self._settled: set[int] = set()  # pending envs whose reset settle already ended
        self._plans: list[
            tuple[
                Future,
                list[tuple[int, int, PhaseRequest, Skill, str]],
                dict[int, tuple[PhaseRequest, Skill]],
            ]
        ] = []

    # ------------------------------------------------------------------ run
    def run(self, episodes: int, max_ticks: int | None = None) -> list[EpisodeRecord]:
        """Run until ``episodes`` episodes have ended (or ``max_ticks``)."""
        self.target_episodes = episodes
        self.sim.apply_profile(self.cfg.profile)
        t_start = time.time()
        while len(self.records) < episodes:
            if max_ticks is not None and self.ticks >= max_ticks:
                break
            if (
                self.cfg.reset_states_once
                and self._live_episodes() == 0
                and not any(self._unstarted(s) for s in self._rs_queue)
            ):
                log.info("every reset state has run once; stopping at %d episodes", len(self.records))
                break
            self.tick()
        if self.cfg.cut_tail:
            cut = [e for e in range(self.n) if self.states[e].phase is not Phase.IDLE]
            for e in cut:
                if "_outcome" not in self.ctx.params[e]:
                    self.ctx.params[e]["_outcome"] = (False, "cut: episode target reached")
                self._close_episode(e)
            log.info("cut %d in-flight episodes at the episode target", len(cut))
        wall = time.time() - t_start
        log.info(
            "engine: %d episodes in %d ticks, %.1f s (%.1f ms/tick), timing %s",
            len(self.records),
            self.ticks,
            wall,
            1000 * wall / max(1, self.ticks),
            {k: round(v, 1) for k, v in self.timing.items()},
        )
        return self.records

    # ----------------------------------------------------------------- tick
    def tick(self) -> None:
        t0 = time.perf_counter()
        self._fire_gripper_events()
        pos, vel, acc, commanded, finished = self.table.gather(
            self.sim.joint_pos() if self.table.needs_joint_pos() else None
        )
        ids = self._ids[commanded]
        grip_due = self.table.gripper_due
        if bool(grip_due.any()):  # a plan's delayed gripper command (moving RL handoff)
            self.sim.command_gripper_value(self.table.grip_val[grip_due], self._ids[grip_due])
        if ids.numel():
            ff = self.table.ff[ids]
            fc = self.cfg.friction_comp
            if self.cfg.target_ff and bool(ff.any()):
                self.sim.command_arm(pos[ids][ff], ids[ff], vel[ids][ff], acc[ids][ff], True, friction_comp=fc)
                if bool((~ff).any()):
                    self.sim.command_arm(pos[ids][~ff], ids[~ff], target_ff=False, friction_comp=fc)
            else:
                self.sim.command_arm(pos[ids], ids, target_ff=False, friction_comp=fc)
            self.sim.flush()
        policy_ids = self._step_policies()
        t1 = time.perf_counter()
        self.sim.step()
        t2 = time.perf_counter()
        if self.motion_stats is not None and ids.numel():
            self._track(pos, ids, finished)
        self.ticks += 1
        if policy_ids.numel():
            ids = torch.cat([ids, policy_ids])
            commanded = commanded.clone()
            commanded[policy_ids] = True
        self.episode_ticks += commanded.long()
        self.rec.step(ids)
        t3 = time.perf_counter()
        finished = finished.clone()
        for e in self._policy_done():
            finished[e] = True
        done_ids = self._ids[finished]
        if done_ids.numel():
            self._on_segments_finished(done_ids)
        self._assign_idle()
        self._dispatch_ready()
        t4 = time.perf_counter()
        self.timing["command"] += t1 - t0
        self.timing["sim"] += t2 - t1
        self.timing["record"] += t3 - t2
        self.timing["dispatch"] += t4 - t3

    def _fire_gripper_events(self) -> None:
        """Issue the mid-segment gripper commands due this tick (``Segment.event_row``)."""
        ev = self.table.pop_events()
        if ev is None:
            return
        ids, closed, target = ev
        explicit = ~torch.isnan(target)
        if bool(explicit.any()):
            self.sim.command_gripper_value(target[explicit], ids[explicit])
        if bool((~explicit).any()):
            self.sim.command_gripper(closed[~explicit], ids[~explicit])
        self.sim.flush()

    def _track(self, pos: Tensor, ids: Tensor, finished: Tensor) -> None:
        """Record how far the scripted envs ``ids`` are from this tick's commanded rows."""
        assert self.motion_stats is not None
        q = self.sim.joint_pos()[ids]
        fin = finished[ids]
        ee_des = ee = None
        if bool(fin.any()):
            both = torch.cat([pos[ids][fin], q[fin]])
            poses = self.geo.fk(both)
            ee_des, ee = poses[: int(fin.sum())], poses[int(fin.sum()) :]
        labels = [self.table.labels[e] for e in ids.tolist()]
        self.motion_stats.update(labels, pos[ids], q, self.sim.joint_vel()[ids], fin, ee_des, ee)

    def _interp_ticks(self, ticks: int) -> int:
        return max(2, math.ceil(ticks / self.cfg.interp_speed))

    def _limited_min_jerk(
        self, start: Tensor, goal: Tensor, stock_ticks: int
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
        """Per-env min-jerk rows timed by ``interp_max_vel`` / ``interp_max_accel``."""
        assert self.cfg.interp_max_accel is not None
        d = (goal - start).abs().amax(-1)
        t = torch.maximum(
            1.875 * d / self.cfg.interp_max_vel, torch.sqrt(5.774 * d / self.cfg.interp_max_accel)
        )
        n = ((t / TICK_DT).ceil().long() + 1).clamp(min=3, max=max(3, stock_ticks)).tolist()
        rows, vel, acc = [], [], []
        for k, steps in enumerate(n):
            r, v, a = min_jerk_rows(start[k : k + 1], goal[k : k + 1], int(steps), TICK_DT)
            rows.append(r[0])
            vel.append(v[0])
            acc.append(a[0])
        return rows, vel, acc

    def _carry_j7_usage(self, req: PhaseRequest, vel: Tensor, acc: Tensor) -> float:
        """Joint-7 velocity / sqrt(acceleration) usage of the carry caps for a ``carry`` plan
        (a uniform retime by ``1 / usage`` lands the binding one on its cap); 0 otherwise."""
        if not req.carry or self.cfg.carry_j7_max_vel is None:
            return 0.0
        usage = float(vel[:, 6].abs().max()) / self.cfg.carry_j7_max_vel
        if self.cfg.carry_j7_max_accel is not None:
            usage = max(usage, (float(acc[:, 6].abs().max()) / self.cfg.carry_j7_max_accel) ** 0.5)
        return usage

    def _smooth_along(
        self, start: Tensor, goal: Tensor, path: Tensor, stock_ticks: int
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
        """Per-env rows, velocity and acceleration that follow the joint ``path``
        (``[B, T, D]``, e.g. the IK line) with a minimum-jerk time scaling. Timed like
        :meth:`_limited_min_jerk` (start-goal joint distance under ``interp_max_vel`` /
        ``interp_max_accel``) when ``interp_max_accel`` is set, else ``_interp_ticks``."""
        b, t_path, _ = path.shape
        if self.cfg.interp_max_accel is not None:
            d = (goal - start).abs().amax(-1)
            t = torch.maximum(
                1.875 * d / self.cfg.interp_max_vel,
                torch.sqrt(5.774 * d / self.cfg.interp_max_accel),
            )
            n = ((t / TICK_DT).ceil().long() + 1).clamp(min=3, max=max(3, stock_ticks)).tolist()
        else:
            n = [max(3, self._interp_ticks(stock_ticks))] * b
        max_acc = 2.0 * (self.cfg.interp_max_accel or 8.0)
        max_vel = 2.0 * self.cfg.interp_max_vel
        rows, vel, acc = [], [], []
        for k, steps in enumerate(n):
            tau = torch.linspace(0.0, 1.0, int(steps), device=path.device, dtype=path.dtype)
            x = (10 * tau**3 - 15 * tau**4 + 6 * tau**5) * (t_path - 1)
            i0 = x.floor().long().clamp(max=t_path - 2)
            w = (x - i0.to(x.dtype)).unsqueeze(-1)
            r = path[k, i0] * (1.0 - w) + path[k, i0 + 1] * w
            v, a = finite_difference_ff(r, TICK_DT, max_vel, max_acc)
            v[0] = v[-1] = 0.0
            a[0] = a[-1] = 0.0
            rows.append(r)
            vel.append(v)
            acc.append(a)
        return rows, vel, acc

    def _gripper_ticks(self, ticks: int) -> int:
        return max(1, round(ticks * self.cfg.gripper_ticks_scale))

    def _hold_ticks(self, ticks: int, minimum: int = 0) -> int:
        return max(minimum, round(ticks * self.cfg.hold_scale))

    # ---------------------------------------------------------- policies
    def _step_policies(self) -> Tensor:
        """Command one closed-loop step for every env in a ``policy`` phase.

        The first ``settle`` ticks after activation hold the arm still (gripper opening
        and gains settle, as the old orchestrator's stiffness/gripper settle states);
        then each tick the runner returns absolute arm targets from the policy's
        action. Returns the ids of all policy-driven envs (stepped or settling).
        """
        if not self._policy:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        by_runner: dict[int, tuple[Any, list[int]]] = {}
        for e, (runner, settle, profile) in list(self._policy.items()):
            if settle > 0:
                self._policy[e] = (runner, settle - 1, profile)
                continue
            by_runner.setdefault(id(runner), (runner, []))[1].append(e)
        t0 = time.perf_counter()
        for runner, envs in by_runner.values():
            ids = torch.tensor(envs, dtype=torch.long, device=self.device)
            targets = runner.step(envs)
            self.sim.command_arm(targets, ids, target_ff=False)
        if by_runner:
            self.sim.flush()
        self.timing["policy"] += time.perf_counter() - t0
        return torch.tensor(sorted(self._policy), dtype=torch.long, device=self.device)

    def _policy_done(self) -> list[int]:
        """Envs whose policy reached its goal or step cap this tick; they leave the policy."""
        if not self._policy:
            return []
        by_runner: dict[int, tuple[Any, list[int]]] = {}
        for e, (runner, settle, _profile) in self._policy.items():
            if settle <= 0 and runner.steps.get(e, 0) > 0:
                by_runner.setdefault(id(runner), (runner, []))[1].append(e)
        done: list[int] = []
        for runner, envs in by_runner.values():
            flags = runner.done(envs)
            finished = [e for e, f in zip(envs, flags.tolist(), strict=True) if f]
            if not finished:
                continue
            runner.stop(finished)
            done.extend(finished)
        for e in done:
            _runner, _settle, profile = self._policy.pop(e)
            if profile is not None:
                self.sim.apply_profile(self.cfg.profile, torch.tensor([e], device=self.device))
        return done

    # -------------------------------------------------------- boundaries
    def _on_segments_finished(self, env_ids: Tensor) -> None:
        """Advance phases; verify at skill end."""
        by_skill: dict[str, list[int]] = defaultdict(list)
        for e in env_ids.tolist():
            st = self.states[e]
            if "_special" in self.ctx.params[e]:  # post-reset settle / done hold
                self._finish_special(e)
            elif st.phase is Phase.EXECUTING and st.current is not None:
                by_skill[st.current.name].append(e)
        for name, envs in by_skill.items():
            skill = self.skills[name]
            ids = torch.tensor(envs, dtype=torch.long, device=self.device)
            phase = skill.phases[self.phase_idx[envs[0]]] if envs else ""
            # all envs in a group share the phase index only if they entered together;
            # regroup by phase index to be safe
            by_phase: dict[int, list[int]] = defaultdict(list)
            for e in envs:
                by_phase[self.phase_idx[e]].append(e)
            for pidx, envs_p in by_phase.items():
                ids = torch.tensor(envs_p, dtype=torch.long, device=self.device)
                phase = skill.phases[pidx]
                skill.after_phase(self.ctx, phase, ids)
                last = pidx == len(skill.phases) - 1
                for e in envs_p:
                    self.phase_idx[e] = pidx + 1
                    self.states[e].phase = Phase.VERIFY if last else Phase.READY
                if last:
                    self._pending_boundary.extend(envs_p)
        if self._pending_boundary:
            self._verify_pending()

    def _skip_noop_phases(self) -> None:
        """Move READY envs past the phases their skill reports as no-ops (``Skill.skips``).

        No segment is installed for a skipped phase, so it costs no tick and records no frame.
        An env skipped past its skill's last phase is verified right away.
        """
        for e in range(self.n):
            st = self.states[e]
            if st.phase is not Phase.READY or st.current is None or e not in self._begun:
                continue
            skill = self.skills.get(st.current.name)
            if skill is None:
                continue
            n_phases = len(skill.phases)
            while self.phase_idx[e] < n_phases and skill.skips(
                self.ctx, skill.phases[self.phase_idx[e]], e
            ):
                self.phase_idx[e] += 1
            if self.phase_idx[e] == n_phases:
                st.phase = Phase.VERIFY
                self._pending_boundary.append(e)
        if self._pending_boundary:
            self._verify_pending()

    def _verify_pending(self) -> None:
        envs = self._pending_boundary
        self._pending_boundary = []
        by_skill: dict[str, list[int]] = defaultdict(list)
        for e in envs:
            st = self.states[e]
            if st.current is not None:
                by_skill[st.current.name].append(e)
        for name, envs_s in by_skill.items():
            ids = torch.tensor(envs_s, dtype=torch.long, device=self.device)
            ok = self.skills[name].verify(self.ctx, ids)
            for i, e in enumerate(envs_s):
                st = self.states[e]
                if bool(ok[i]):
                    done_call = st.current
                    if done_call is not None and done_call.name == "push_align":
                        st.aligned.update(done_call.args[:2])
                    st.advance()
                    self.phase_idx[e] = 0
                    self._begun.discard(e)
                    disturbed = self._disturbed_blocks(e, done_call)
                    why = f"{done_call} disturbed {disturbed}"
                    if disturbed and self.cfg.fail_on_disturbance:
                        self._end_episode(e, False, why)
                        continue
                    if st.phase is Phase.SUCCESS:
                        unmet = self._unmet_goals(e)
                        # a goal undone by a nudge below the disturbance thresholds (a pushed
                        # pair's tolerance is tighter) also gets a re-plan
                        why = why if disturbed else f"goal not satisfied: {unmet}"
                        if unmet and self._replan(e, why, disturbance=True):
                            continue
                        if unmet:
                            self._end_episode(e, False, f"goal not satisfied: {unmet}")
                        else:
                            self._end_episode(e, True, "")
                    elif disturbed:
                        # keeps the current program when FF finds no new plan
                        self._replan(e, why, disturbance=True)
                else:
                    self._retry_or_fail(e, f"{name} effect check failed")

    def _disturbed_blocks(self, e: int, done_call: SkillCall | None) -> list[str]:
        """Blocks the action that just ended in env ``e`` does not involve but moved more than
        ``cfg.disturb_pos_m`` or turned more than ``cfg.disturb_rot_deg`` since it began.

        Only checked once the action is over (hand empty); a pick hands its start poses on to
        its place. Blocks named in the action's PDDL arguments are the ones it moves on purpose.
        """
        if not self.cfg.disturb_replan or int(self.ctx.held[e]) >= 0:
            return []
        start = self._action_start_poses.pop(e, None)
        if start is None or done_call is None:
            return []
        involved = set(done_call.hl_args or done_call.args)
        now = self.ctx.block_poses()[e]
        moved = (now[:, :3] - start[:, :3]).norm(dim=-1) > self.cfg.disturb_pos_m
        dot = (now[:, 3:7] * start[:, 3:7]).sum(dim=-1).abs().clamp(max=1.0)
        turned = 2.0 * torch.acos(dot) > torch.deg2rad(torch.tensor(self.cfg.disturb_rot_deg))
        hit = torch.nan_to_num((moved | turned).float()).bool()
        return [
            b for j, b in enumerate(self.ctx.block_names) if bool(hit[j]) and b not in involved
        ]

    def _unmet_goals(self, e: int) -> list[str]:
        """Goal facts of the problem that do not hold in env ``e`` (empty when no goal is set)."""
        st = self.states[e]
        goal = self.ctx.problem_goal
        if st.program is not None and st.program.problem_id in self.ctx.problem_goals:
            goal = self.ctx.problem_goals[st.program.problem_id]
        if not goal:
            return []
        ids = torch.tensor([e], device=self.device)
        ok = goal_facts_satisfied(
            goal,
            self.ctx.block_index,
            self.ctx.block_poses()[ids],
            self.ctx.sizes[ids],
            self.ctx.table_pose()[ids],
        )
        return [str(f) for f, good in zip(goal, ok, strict=True) if not bool(good[0])]

    def _retry_or_fail(self, e: int, reason: str) -> None:
        st = self.states[e]
        ids = torch.tensor([e], device=self.device)
        skill = self.skills.get(st.current.name) if st.current is not None else None
        from_live = bool(skill is not None and skill.retry_from_live)
        if st.retry(self.cfg.max_attempts, reason):
            snap = self.snapshots.get(e)
            if snap is not None and not from_live:
                state, held, spheres, mark = snap
                # the undone attempt never happened as far as the dataset is concerned: the
                # restored state continues from the frame recorded before it
                self.rec.drop_since(e, mark)
                self.sim.restore(state, ids)
                closed = torch.tensor([held >= 0], dtype=torch.bool, device=self.device)
                self.sim.command_gripper(closed, ids)
                self.sim.flush()
                self.ctx.held[e] = held
                self.geo.set_attachment_of(e, spheres)
            self.phase_idx[e] = 0
            self._begun.discard(e)
            log.info("env %d: retry %d of %s (%s)", e, st.attempts, st.current, reason)
        elif self._replan(e, reason):
            return
        else:
            if int(self.ctx.held[e]) >= 0:
                self.geo.detach(ids)
                self.ctx.held[e] = -1
            self._end_episode(e, False, reason)

    def _replan(self, e: int, reason: str, disturbance: bool = False) -> bool:
        """Re-plan env ``e`` from its live symbolic state; True when a new program is installed.

        ``disturbance``: the re-plan follows an action that disturbed other blocks (budget
        ``cfg.max_disturb_replans``) rather than a skill whose retries ran out (``max_replans``).
        """
        st = self.states[e]
        if self.replan_fn is None or st.program is None:
            return False
        if disturbance and st.disturb_replans >= self.cfg.max_disturb_replans:
            return False
        if not disturbance and st.replans >= self.cfg.max_replans:
            return False
        if int(self.ctx.held[e]) >= 0:  # drop whatever is in hand before re-planning
            self.geo.detach(torch.tensor([e], device=self.device))
            self.ctx.held[e] = -1
            self.sim.command_gripper(
                torch.zeros(1, dtype=torch.bool, device=self.device),
                torch.tensor([e], device=self.device),
            )
            self.sim.flush()
        prog = self.replan_fn(e)
        if disturbance:
            st.disturb_replans += 1
        else:
            st.replans += 1
        if prog is None or len(prog) == 0:
            return False
        st.program = Program(list(prog.skills), st.program.problem_id, st.program.reset_state_id)
        st.pc = 0
        st.attempts = 0
        st.phase = Phase.READY
        self.phase_idx[e] = 0
        self._begun.discard(e)
        self.ctx.params[e] = {}
        log.info(
            "env %d: re-planned from live state after %s: %s",
            e,
            reason,
            " ; ".join(str(s) for s in prog.skills),
        )
        return True

    def _finish_special(self, e: int) -> None:
        st = self.states[e]
        kind = self.ctx.params[e].pop("_special", None)
        if kind == "settle":
            if e in self._program_pending:  # FF not back yet: hold until it is
                self._settled.add(e)
                st.phase = Phase.WAITING
            else:
                st.phase = Phase.READY
        elif kind == "done":
            self._close_episode(e)
        else:
            st.phase = Phase.READY

    # ---------------------------------------------------------- episodes
    def _assign_idle(self) -> None:
        idle = [e for e in range(self.n) if self.states[e].phase is Phase.IDLE]
        if self.cfg.reset_states_once:
            idle = [e for e in idle if self._unstarted(self._env_slot[e])]
        if not idle:
            return
        if self.cfg.cut_tail:
            assign = idle if len(self.records) < self.target_episodes else []
        else:
            if len(self.records) + self._live_episodes() >= self.target_episodes:
                return
            assign = idle[
                : max(0, self.target_episodes - len(self.records) - self._live_episodes())
            ]
        if not assign:
            return
        rids = [self._next_reset_state(e) for e in assign]
        if self.cfg.reset_states_once:  # envs of one profile may outnumber its unstarted states
            assign = [e for e, r in zip(assign, rids) if r is not None]
            rids = [r for r in rids if r is not None]
            if not assign:
                return
        ids = torch.tensor(assign, dtype=torch.long, device=self.device)
        inst = torch.tensor(rids, dtype=torch.long, device=self.device)
        self.sim.reset_to_instances(ids, inst)
        self.sim.command_gripper(
            torch.zeros(len(assign), dtype=torch.bool, device=self.device), ids
        )
        self.sim.flush()
        self.sim.forward()
        self.geo.detach(ids)
        self.ctx.held[ids] = -1
        q = self.sim.joint_pos()[ids]
        segs = []
        progs: list[Program | None]
        pending = self.programs_fn is not None and self.cfg.async_programs
        if pending:  # FF runs on a thread while the envs settle; placeholder programs now
            inst_list = inst.tolist()
            self._programs.append(
                (self._ff_pool.submit(self.programs_fn, assign, inst_list), assign, inst_list)
            )
            progs = [Program([], "pending", int(inst[i])) for i in range(len(assign))]
        elif self.programs_fn is not None:  # batched: facts from the live scene, FF in parallel
            progs = self.programs_fn(assign, inst.tolist())
        else:
            progs = [self.program_fn(e, int(inst[i])) for i, e in enumerate(assign)]
        for i, e in enumerate(assign):
            st = self.states[e]
            prog = progs[i]
            self.ctx.params[e] = {}
            if pending:
                self._program_pending.add(e)
                self._settled.discard(e)
            elif prog is None or len(prog) == 0:
                st.assign(Program([], "none", int(inst[i])), self.next_episode)
                self.next_episode += 1
                self._end_episode(e, False, "no program")
                continue
            st.assign(prog, self.next_episode)
            self.next_episode += 1
            self.episode_ticks[e] = 0
            self.phase_idx[e] = 0
            self._begun.discard(e)
            self._wait_since.pop(e, None)
            if not pending:  # a pending env opens its recording when its program (and state) arrives
                self.rec.start_episode(e, st.episode_id, int(inst[i]), prog.skills[0].hl_state)
            st.phase = Phase.EXECUTING
            self.ctx.params[e]["_special"] = "settle"
            segs.append(
                (
                    e,
                    Segment(
                        q[i : i + 1].expand(1, -1).clone(),
                        hold=self.cfg.reset_settle_ticks,
                        label="reset_settle",
                    ),
                )
            )
        if segs:
            self.table.install([e for e, _ in segs], [s for _, s in segs])

    def _live_episodes(self) -> int:
        return sum(1 for st in self.states if st.phase not in (Phase.IDLE,))

    def _next_reset_state(self, e: int) -> int | None:
        """The next unused reset state recorded under env ``e``'s spawned scene profile
        (baked into the env at spawn); a profile's states cycle once all have run, or with
        ``reset_states_once`` None is returned instead."""
        slot = self._env_slot[e]
        queue = self._rs_queue[slot]
        if not queue:
            if not self._rs_by_slot[slot]:
                raise RuntimeError(
                    f"no reset state was sampled under env {e}'s scene profile "
                    f"({describe_spawn_profile(self.sim.env_scene_profile(e))})"
                )
            if self.cfg.reset_states_once:
                return None
            queue.extend(self._rs_by_slot[slot])
        if self.cfg.reset_states_once:
            queue = self._unstarted(slot)
            if not queue:
                return None
            rid = queue.popleft()
            self._started.add(rid)
            return rid
        return queue.popleft()

    def _unstarted(self, slot: int) -> deque[int]:
        """``slot``'s queue with the reset states another slot already started dropped
        from its front (reset_states_once)."""
        queue = self._rs_queue[slot]
        while queue and queue[0] in self._started:
            queue.popleft()
        return queue

    def _end_episode(self, e: int, success: bool, reason: str) -> None:
        """Hold the arm for ``done_hold_ticks`` (recorded), then close the episode.

        After a solved task the gripper opens during the hold (at least long enough to open
        fully): a flip, for one, ends with the fingers closed, and eval counts a goal as reached
        only once the gripper has released.
        """
        st = self.states[e]
        st.phase = Phase.EXECUTING
        self.ctx.params[e]["_special"] = "done"
        self.ctx.params[e]["_outcome"] = (success, reason)
        hold = self._hold_ticks(self.cfg.done_hold_ticks)
        if success:  # the recorded hold after a solved task is the high-level "done" step
            self.rec.symbolic(e, "done", (), "done")
            ids = torch.tensor([e], dtype=torch.long, device=self.device)
            self.sim.command_gripper(torch.zeros(1, dtype=torch.bool, device=self.device), ids)
            self.sim.flush()
            hold = max(hold, GRIPPER_WAIT_TICKS)
        q = self.sim.joint_pos()[e : e + 1]
        self.table.install([e], [Segment(q.clone(), hold=hold, label="done")])

    def _close_episode(self, e: int) -> None:
        st = self.states[e]
        success, reason = self.ctx.params[e].pop("_outcome", (False, "unknown"))
        self.records.append(
            EpisodeRecord(
                env_id=e,
                episode_id=st.episode_id,
                reset_state_id=st.program.reset_state_id if st.program else -1,
                success=success,
                reason=reason,
                ticks=int(self.episode_ticks[e]),
                skills=len(st.program) if st.program else 0,
            )
        )
        self.rec.end_episode(e, success, reason)
        log.info(
            "env %d episode %d: %s %s (%d ticks)",
            e,
            st.episode_id,
            "SUCCESS" if success else "FAILURE",
            reason,
            int(self.episode_ticks[e]),
        )
        if int(self.ctx.held[e]) >= 0:
            self.geo.detach(torch.tensor([e], device=self.device))
            self.ctx.held[e] = -1
        self.snapshots.pop(e, None)
        self._action_start_poses.pop(e, None)
        self._begun.discard(e)
        self._wait_since.pop(e, None)
        self._program_pending.discard(e)
        self._settled.discard(e)
        if e in self._policy:
            runner, _settle, profile = self._policy.pop(e)
            runner.stop([e])
            if profile is not None:
                self.sim.apply_profile(self.cfg.profile, torch.tensor([e], device=self.device))
        st.clear()

    def _poll_programs(self) -> None:
        """Install the programs FF finished; envs whose settle ended meanwhile become READY."""
        if not self._programs:
            return
        still = []
        for fut, envs, insts in self._programs:
            if not fut.done():
                still.append((fut, envs, insts))
                continue
            try:
                progs = fut.result()
            except Exception as exc:
                log.warning("FF thread raised: %r", exc)
                progs = [None] * len(envs)
            for e, rid, prog in zip(envs, insts, progs, strict=True):
                if e not in self._program_pending:  # episode already closed (cut)
                    continue
                self._program_pending.discard(e)
                st = self.states[e]
                if prog is None or len(prog) == 0:
                    self._settled.discard(e)
                    self._end_episode(e, False, "no program")
                    continue
                st.program = Program(list(prog.skills), prog.problem_id, int(rid))
                self.rec.start_episode(e, st.episode_id, int(rid), prog.skills[0].hl_state)
                if e in self._settled:
                    self._settled.discard(e)
                    st.phase = Phase.READY
        self._programs = still

    # ----------------------------------------------------------- dispatch
    def _poll_async(self) -> None:
        """Install the segments of finished worker-thread builds."""
        if not self._async:
            return
        still: list[tuple[Future, Skill, str, list[int]]] = []
        for fut, skill, phase, envs in self._async:
            if not fut.done():
                still.append((fut, skill, phase, envs))
                continue
            try:
                req = fut.result()
            except Exception as exc:  # the build itself failed: fail those envs' attempts
                log.warning("async %s/%s build raised: %r", skill.name, phase, exc)
                for e in envs:
                    self.states[e].phase = Phase.READY
                    self._retry_or_fail(e, f"{skill.name}/{phase}: build error")
                continue
            for e in envs:
                self.states[e].phase = Phase.READY
            self._resolve([(req, skill, phase, envs)])
        self._async = still

    def _dispatch_ready(self) -> None:
        """Group READY envs by (skill, phase); begin fresh attempts; resolve requests.

        Non-plan requests are resolved at once. Plan requests from all groups are solved
        in ONE batched pool call; when fewer than ``plan_gather_min`` rows are waiting, the
        envs wait up to ``plan_gather_ticks`` ticks for more to arrive (the pool round costs
        the same for 1 or 16 rows, and transports arrive staggered).
        """
        self._poll_async()
        self._poll_plans()
        self._poll_programs()
        self._skip_noop_phases()
        groups: dict[tuple[str, int], list[int]] = defaultdict(list)
        for e in range(self.n):
            st = self.states[e]
            if st.phase is not Phase.READY or st.current is None:
                continue
            if self.episode_ticks[e] > self.cfg.max_episode_ticks:
                self._end_episode(e, False, "episode tick limit")
                continue
            if st.current.name not in self.skills:
                self._end_episode(e, False, f"unsupported skill {st.current.name}")
                continue
            groups[(st.current.name, self.phase_idx[e])].append(e)
        plan_groups: list[tuple[PhaseRequest, Skill, str, list[int]]] = []
        for (name, pidx), envs in groups.items():
            skill = self.skills[name]
            fresh = [e for e in envs if pidx == 0 and e not in self._begun]
            if fresh:
                ids = torch.tensor(fresh, dtype=torch.long, device=self.device)
                snap = self.sim.snapshot(ids)  # one state read for the whole group
                start_poses = self.ctx.block_poses() if self.cfg.disturb_replan else None
                for i, e in enumerate(fresh):
                    # sim state plus the attachment bookkeeping, so a retry of a skill that
                    # starts with a block in hand (place) restores the grasp too
                    self.snapshots[e] = (
                        _slice_state(snap, i),
                        int(self.ctx.held[e]),
                        self.geo.attachment_of(e),
                        self.rec.frame_mark(e),
                    )
                    self.ctx.params[e]["_attempt"] = self.states[e].attempts
                    if start_poses is not None and int(self.ctx.held[e]) < 0:
                        # an action starts with an empty hand (a place continues its pick's)
                        self._action_start_poses[e] = start_poses[e].clone()
                args = [self.states[e].current.args for e in fresh]  # type: ignore[union-attr]
                ok = skill.begin(self.ctx, ids, args)
                for i, e in enumerate(fresh):
                    # a skill that finds the live scene no longer fits its plan (``_replan`` set
                    # in begin) gets a re-plan; without one (budget, no FF plan) it goes ahead
                    why = self.ctx.params[e].pop("_replan", None)
                    if bool(ok[i]) and why and self._replan(e, why, disturbance=True):
                        continue
                    if bool(ok[i]):
                        self._begun.add(e)
                    else:
                        self._retry_or_fail(e, f"{name} begin: no feasible parameters")
                envs = [e for e in envs if e in self._begun]
                if not envs:
                    continue
            ids = torch.tensor(envs, dtype=torch.long, device=self.device)
            phase = skill.phases[pidx]
            if phase in skill.async_phases and self.cfg.async_workers > 0:
                for e in envs:
                    self.states[e].phase = Phase.WAITING
                fut = self._workers.submit(skill.request, self.ctx, phase, ids)
                self._async.append((fut, skill, phase, envs))
                continue
            req = skill.request(self.ctx, phase, ids)
            if req.kind == "plan" and self.cfg.plan_gather_ticks > 0:
                plan_groups.append((req, skill, phase, envs))
            else:
                self._resolve([(req, skill, phase, envs)])
        if plan_groups:
            rows = sum(len(g[3]) for g in plan_groups)
            oldest = self.ticks
            for _, _, _, envs in plan_groups:
                for e in envs:
                    oldest = min(oldest, self._wait_since.setdefault(e, self.ticks))
            if rows < self.cfg.plan_gather_min and self.ticks - oldest < self.cfg.plan_gather_ticks:
                return  # keep gathering; the envs hold their last target meanwhile
            for _, _, _, envs in plan_groups:
                for e in envs:
                    self._wait_since.pop(e, None)
            self._resolve(plan_groups)

    def _resolve(self, batch: list[tuple[PhaseRequest, Skill, str, list[int]]]) -> None:
        """Resolve one or more requests; all ``plan`` requests share one pool call."""
        dev = self.device
        q_all = self.sim.joint_pos()
        failed: dict[int, str] = {}
        segs: dict[int, Segment] = {}
        owner: dict[int, tuple[PhaseRequest, Skill]] = {}
        plan_rows: list[
            tuple[int, int, PhaseRequest, Skill, str]
        ] = []  # (env, row idx in req, ...)
        for req, skill, phase, envs in batch:
            ok = (
                req.ok
                if req.ok is not None
                else torch.ones(len(envs), dtype=torch.bool, device=dev)
            )
            live = []
            for i, e in enumerate(envs):
                owner[e] = (req, skill)
                if bool(ok[i]):
                    live.append(i)
                else:
                    failed[e] = f"{skill.name}/{phase}: request not formed"
            if not live:
                continue
            sub = torch.tensor(live, dtype=torch.long, device=dev)
            ids = torch.tensor(envs, dtype=torch.long, device=dev)
            if req.kind in ("plan", "ik_interp"):
                t0 = time.perf_counter()
                self.geo.update_worlds(
                    self.ctx.block_poses(),
                    self.ctx.table_pose(),
                    exclude=self._full_mask(req.exclude, sub, envs),
                    pad_fraction=req.pad_fraction,
                    no_pad=self._full_mask(req.no_pad, sub, envs),
                    env_ids=ids[sub],
                )
                self.timing["worlds"] += time.perf_counter() - t0
            if req.kind == "plan":
                for i in live:
                    plan_rows.append((envs[i], i, req, skill, phase))
            elif req.kind == "ik_interp":
                sub_ids = ids[sub]
                goals = req.goals[sub]  # type: ignore[index]
                t0 = time.perf_counter()
                accept, q_goal, rows, why = self._ik_line(
                    sub_ids, q_all[sub_ids], goals, self._interp_ticks(req.ticks)
                )
                self.timing["ik"] += time.perf_counter() - t0
                vel = acc = None
                if self.cfg.interp_profile == "smooth":
                    # keep the IK line's joint path (straight EE line), time it minimum-jerk
                    rows, vel, acc = self._smooth_along(q_all[sub_ids], q_goal, rows, req.ticks)
                ff = vel is not None and acc is not None and self.cfg.target_ff
                for k, i in enumerate(live):
                    e = envs[i]
                    if not bool(accept[k]):
                        failed[e] = f"{skill.name}/{phase}: {why[k]}"
                        continue
                    lead = req.gripper_lead > 0 and (
                        req.lead_closed is not None or req.lead_target is not None
                    )
                    segs[e] = Segment(
                        rows[k],
                        vel[k] if ff else None,  # type: ignore[index]
                        acc[k] if ff else None,  # type: ignore[index]
                        hold=req.hold,
                        label=req.label,
                        gripper_closed=req.closed,
                        event_row=max(0, int(rows[k].shape[0]) - req.gripper_lead) if lead else None,
                        event_closed=bool(req.lead_closed) if req.lead_closed is not None else True,
                        event_target=req.lead_target,
                    )
                self.geo.remember_q(sub_ids, q_goal)
            elif req.kind == "policy":
                runner = req.extra["runner"]
                live_envs = [envs[i] for i in live]
                sub_ids = ids[sub]
                runner.start(live_envs, {e: req.extra["env_data"][e] for e in live_envs})
                if req.gripper_target is not None:
                    self.sim.command_gripper_value(
                        torch.full((len(live_envs),), float(req.gripper_target), device=dev),
                        sub_ids,
                    )
                    self.sim.flush()
                profile = req.extra.get("profile")
                if profile is not None and profile != self.cfg.profile:
                    self.sim.apply_profile(profile, sub_ids)
                else:
                    profile = None
                for e in live_envs:
                    self._policy[e] = (runner, max(0, req.ticks), profile)
                    st = self.states[e]
                    st.phase = Phase.EXECUTING
                    if st.current is not None:
                        cur = st.current
                        self.rec.symbolic(
                            e,
                            cur.hl_name or skill.hl_name(),
                            cur.hl_args or cur.args,
                            req.label,
                            cur.hl_state,
                        )
            elif req.kind == "rows":
                for i in live:
                    e = envs[i]
                    r = req.rows[i] if req.rows is not None else None
                    if r is None or r.shape[0] == 0:
                        failed[e] = f"{skill.name}/{phase}: no rows"
                        continue
                    ff = req.rows_ff[i] if req.rows_ff is not None else None
                    use_ff = ff is not None and self.cfg.target_ff
                    segs[e] = Segment(
                        r,
                        ff[0] if use_ff else None,  # type: ignore[index]
                        ff[1] if use_ff else None,  # type: ignore[index]
                        hold=req.hold,
                        label=req.label,
                        gripper_closed=req.closed,
                        settle_tol=req.settle_tol,
                    )
            else:  # gripper / hold: keep the current arm target
                ticks = (
                    self._gripper_ticks(req.ticks)
                    if req.kind == "gripper"
                    else self._hold_ticks(req.ticks, minimum=1)
                )
                for i in live:
                    e = envs[i]
                    segs[e] = Segment(
                        q_all[e : e + 1].expand(ticks, -1).clone(),
                        hold=req.hold,
                        label=req.label,
                        gripper_closed=req.closed,
                    )
        if plan_rows:
            ids = torch.tensor([r[0] for r in plan_rows], dtype=torch.long, device=dev)
            goals = torch.stack([r[2].goals[r[1]] for r in plan_rows])  # type: ignore[index]
            self.timing["plan_rows"] += len(plan_rows)
            self.timing["plan_calls"] += 1
            if self.cfg.async_plans:
                for e, *_ in plan_rows:
                    self.states[e].phase = Phase.WAITING
                fut = self._planner.submit(self.geo.plan, ids, q_all[ids].clone(), goals)
                self._plans.append((fut, plan_rows, {e: owner[e] for e, *_ in plan_rows}))
            else:
                t0 = time.perf_counter()
                plans = self.geo.plan(ids, q_all[ids], goals)
                self.timing["plan"] += time.perf_counter() - t0
                segs_p, failed_p = self._plan_segments(plan_rows, plans)
                segs.update(segs_p)
                failed.update(failed_p)
        self._install(segs, owner)
        for e, reason in failed.items():
            self._retry_or_fail(e, reason)

    def _plan_segments(
        self, plan_rows: list[tuple[int, int, PhaseRequest, Skill, str]], plans: list[Any]
    ) -> tuple[dict[int, Segment], dict[int, str]]:
        segs: dict[int, Segment] = {}
        failed: dict[int, str] = {}
        for (e, i, req, skill, phase), p in zip(plan_rows, plans, strict=True):
            if not p.ok:
                failed[e] = f"{skill.name}/{phase}: plan {p.status}"
                continue
            if (
                self.cfg.fr3_margin is not None
                and self.cfg.fr3_time_optimal
                and p.velocity is not None
                and p.acceleration is not None
            ):
                usage = limit_usage(
                    p.velocity, p.acceleration, TICK_DT, self.cfg.fr3_margin, self.cfg.fr3_velocity_box
                )
                usage = max(usage, self._carry_j7_usage(req, p.velocity, p.acceleration))
                if 0.0 < usage < 1.0:
                    speed = min(1.0 / usage, FR3_MAX_SPEEDUP)
                    cut = int(req.cut_tail[i]) if isinstance(req.cut_tail, Tensor) else int(req.cut_tail)
                    if cut > 0:  # RL handoff: arrive at stock speed
                        p.position, p.velocity, p.acceleration = retime_faster_keep_tail(
                            p.position,
                            p.velocity,
                            p.acceleration,
                            speed,
                            tail_rows=cut + max(0, req.gripper_lead) + HANDOFF_STOCK_MARGIN_ROWS,
                            blend_rows=HANDOFF_BLEND_ROWS,
                            dt=TICK_DT,
                        )
                    else:
                        p.position, p.velocity, p.acceleration = retime_faster(
                            p.position, p.velocity, p.acceleration, speed
                        )
                    self.timing["fr3_sped_up"] += 1
            if p.velocity is not None and p.acceleration is not None:
                ratio_j7 = self._carry_j7_usage(req, p.velocity, p.acceleration)
                if ratio_j7 > 1.0:  # carried block: keep the wrist under its cap
                    p.position, p.velocity, p.acceleration = retime_slower(
                        p.position, p.velocity, p.acceleration, min(ratio_j7, FR3_MAX_RETIME)
                    )
                    self.timing["carry_j7_slowed"] += 1
            if self.cfg.fr3_margin is not None and p.velocity is not None and p.acceleration is not None:
                # torque feasibility: the FR3 kinematic limits do not bound the torque the
                # feed-forward needs (joint 5 hit its 12 Nm at 9 rad/s^2), so slow until the
                # estimated peak fits fr3_margin x tau_max (accel ~ s^2, damping ~ s)
                for _ in range(3):
                    dyn, static = self.sim.plan_torque_peak(e, p.velocity, p.acceleration)
                    tau_max = torch.tensor(FR3_TAU_MAX, device=dyn.device, dtype=dyn.dtype)
                    budget = (self.cfg.fr3_margin * tau_max - static).clamp(min=1e-3)
                    ratio_tau = float((dyn / budget).max())
                    if ratio_tau <= 1.0:
                        break
                    p.position, p.velocity, p.acceleration = retime_slower(
                        p.position, p.velocity, p.acceleration, min(ratio_tau**0.5, FR3_MAX_RETIME)
                    )
                    self.timing["fr3_torque_slowed"] += 1
            if self.cfg.fr3_margin is not None and p.velocity is not None:
                ratio = velocity_ratio(p.position, p.velocity, self.cfg.fr3_margin)
                if ratio > 1.0:
                    # a trajectory pushing into a joint end can need an unbounded slow-down;
                    # cap it (the planner's own position clip keeps it off the hard stop)
                    factor = min(ratio, FR3_MAX_RETIME)
                    p.position, p.velocity, p.acceleration = retime_slower(
                        p.position, p.velocity, p.acceleration, factor
                    )
                    self.timing["fr3_retimed"] += 1
            if self.motion_stats is not None and p.velocity is not None and p.acceleration is not None:
                self.motion_stats.plan_peaks(req.label, p.velocity, p.acceleration, TICK_DT)
            pos, vel, acc, hold = p.position, p.velocity, p.acceleration, req.hold
            cut = int(req.cut_tail[i]) if isinstance(req.cut_tail, Tensor) else int(req.cut_tail)
            if cut > 0:  # moving handoff: the next phase starts before the plan ends
                keep = max(1, int(pos.shape[0]) - cut)
                pos = pos[:keep]
                vel = vel[:keep] if vel is not None else None
                acc = acc[:keep] if acc is not None else None
                hold = 0
            # gripper ``gripper_lead`` rows before the end: an event (lead_closed / lead_target,
            # fast-motion grasp close) or a delayed ``gripper_target`` (RL moving handoff)
            lead = req.gripper_lead > 0 and (req.lead_closed is not None or req.lead_target is not None)
            grip_row = None
            if req.gripper_lead > 0 and not lead and req.gripper_target is not None:
                grip_row = max(0, int(pos.shape[0]) - req.gripper_lead)
            segs[e] = Segment(
                pos,
                vel if self.cfg.target_ff else None,
                acc if self.cfg.target_ff else None,
                hold=hold,
                label=req.label,
                gripper_closed=req.closed,
                gripper_target=req.gripper_target if grip_row is not None else None,
                settle_tol=req.settle_tol,
                gripper_row=grip_row,
                event_row=max(0, int(pos.shape[0]) - req.gripper_lead) if lead else None,
                event_closed=bool(req.lead_closed) if req.lead_closed is not None else True,
                event_target=req.lead_target,
            )
        return segs, failed

    def _poll_plans(self) -> None:
        """Install the transport plans the planner thread has finished."""
        if not self._plans:
            return
        still = []
        for fut, plan_rows, owner in self._plans:
            if not fut.done():
                still.append((fut, plan_rows, owner))
                continue
            for e, *_ in plan_rows:
                self.states[e].phase = Phase.READY
            try:
                plans = fut.result()
            except Exception as exc:
                log.warning("planner thread raised: %r", exc)
                for e, _i, _req, skill, phase in plan_rows:
                    self._retry_or_fail(e, f"{skill.name}/{phase}: plan error")
                continue
            segs, failed = self._plan_segments(plan_rows, plans)
            self._install(segs, owner)
            for e, reason in failed.items():
                self._retry_or_fail(e, reason)
        self._plans = still

    def _install(
        self, segs: dict[int, Segment], owner: dict[int, tuple[PhaseRequest, Skill]]
    ) -> None:
        if not segs:
            return
        if self.cfg.hold_scale != 1.0 or self.cfg.rows_speed != 1.0 or self.cfg.rows_ff:
            for e, seg in segs.items():
                seg.hold = self._hold_ticks(seg.hold)
                if owner[e][0].kind == "rows" and not seg.has_ff:
                    seg.targets = resample_rows(seg.targets, self.cfg.rows_speed)
                    if self.cfg.rows_ff and self.cfg.target_ff:
                        seg.velocity, seg.acceleration = finite_difference_ff(
                            seg.targets, TICK_DT, max_vel=3.0, max_acc=20.0
                        )
        dev = self.device
        install_ids = list(segs.keys())
        by_target: dict[float, list[int]] = defaultdict(list)
        closed_sel: list[int] = []
        closed_val: list[bool] = []
        for e in install_ids:
            req, _skill = owner[e]
            if segs[e].gripper_row is not None:
                continue  # the table commands the gripper when the segment reaches that row
            if req.gripper_target is not None:
                by_target[float(req.gripper_target)].append(e)
            elif segs[e].gripper_closed is not None:
                closed_sel.append(e)
                closed_val.append(bool(segs[e].gripper_closed))
        for target, envs in by_target.items():
            self.sim.command_gripper_value(
                torch.full((len(envs),), target, device=dev),
                torch.tensor(envs, dtype=torch.long, device=dev),
            )
        if closed_sel:
            self.sim.command_gripper(
                torch.tensor(closed_val, dtype=torch.bool, device=dev),
                torch.tensor(closed_sel, dtype=torch.long, device=dev),
            )
        if by_target or closed_sel:
            self.sim.flush()
        self.table.install(install_ids, [segs[e] for e in install_ids])
        for e in install_ids:
            req, skill = owner[e]
            st = self.states[e]
            st.phase = Phase.EXECUTING
            if st.current is not None:
                cur = st.current
                self.rec.symbolic(
                    e, cur.hl_name or skill.hl_name(), cur.hl_args or cur.args, req.label, cur.hl_state
                )

    def _ik_line(
        self, env_ids: Tensor, q_start: Tensor, goals: Tensor, steps: int
    ) -> tuple[Tensor, Tensor, Tensor, list[str]]:
        """Joint rows ``[B, steps, D]`` along the straight EE line from ``q_start`` to ``goals``.

        A single IK at the goal can land on another arm configuration, and interpolating to
        it swings the gripper sideways. So IK is solved at ``ik_line_waypoints`` points on
        the line, each seeded from the previous solution, and the joint path runs through
        them. Envs whose path (by FK) still leaves the line by more than ``ik_line_max_dev``
        are re-solved with a waypoint at every row; if still off, they fail.
        Returns ``(ok [B], q_goal [B, D], rows, reasons)``; ``reasons[k]`` says why env k failed.
        """
        b = env_ids.shape[0]
        start = self.geo.fk(q_start)
        # same hemisphere as the goal so nlerp takes the short way
        flip = (start[:, 3:7] * goals[:, 3:7]).sum(dim=1, keepdim=True) < 0
        start = torch.cat([start[:, :3], torch.where(flip, -start[:, 3:7], start[:, 3:7])], dim=1)
        ok, rows, why = self._ik_line_rows(
            env_ids, q_start, start, goals, max(1, self.cfg.ik_line_waypoints), steps
        )
        dev = self._line_deviation(rows, start[:, :3], goals[:, :3])
        redo = torch.nonzero(ok & (dev > self.cfg.ik_line_max_dev)).flatten()
        if redo.numel() > 0:
            ok_r, rows_r, why_r = self._ik_line_rows(
                env_ids[redo], q_start[redo], start[redo], goals[redo], steps - 1, steps
            )
            dev_r = self._line_deviation(rows_r, start[redo, :3], goals[redo, :3])
            for j, k in enumerate(redo.tolist()):
                rows[k] = rows_r[j]
                if not bool(ok_r[j]):
                    ok[k], why[k] = False, why_r[j]
                elif float(dev_r[j]) > self.cfg.ik_line_max_dev:
                    ok[k] = False
                    why[k] = f"IK path leaves the straight line by {float(dev_r[j]) * 1000:.1f} mm"
            log.info(
                "ik line: %d of %d envs re-solved densely (path off the line by up to %.1f mm)",
                redo.numel(),
                b,
                float(dev[redo].max()) * 1000,
            )
        for k in torch.nonzero(~ok).flatten().tolist():
            log.info("env %d: ik line rejected, %s", int(env_ids[k]), why[k])
        return ok, rows[:, -1], rows, why

    def _ik_line_rows(
        self, env_ids: Tensor, q_start: Tensor, start: Tensor, goals: Tensor, n: int, steps: int
    ) -> tuple[Tensor, Tensor, list[str]]:
        """IK at ``n`` waypoints from ``start`` to ``goals`` (``[B, 7]``), each seeded from the
        previous; returns ``(ok [B], rows [B, steps, D], reasons)``. A waypoint whose joints
        move more than ``ik_line_max_step`` from the previous one is re-solved up to
        ``ik_line_retries`` times, then the env fails."""
        b = env_ids.shape[0]
        ok = torch.ones(b, dtype=torch.bool, device=q_start.device)
        why = [""] * b
        knots = [q_start]
        q_prev = q_start
        for w in range(1, n + 1):
            a = w / n
            quat = start[:, 3:7] * (1 - a) + goals[:, 3:7] * a
            way = torch.cat(
                [start[:, :3] * (1 - a) + goals[:, :3] * a, quat / quat.norm(dim=1, keepdim=True)],
                dim=1,
            )
            if w == n:
                way = goals
            q_w = q_prev.clone()
            todo = ok.clone()
            for _ in range(1 + max(0, self.cfg.ik_line_retries)):
                idx = torch.nonzero(todo).flatten()
                if idx.numel() == 0:
                    break
                ok_ik, q_ik, perr, rerr = self.geo.ik(env_ids[idx], way[idx], seeds=q_prev[idx])
                solved = ok_ik | ((perr <= 0.005) & (rerr <= 0.05))
                step = (q_ik - q_prev[idx]).abs().max(dim=1).values
                good = solved & (step <= self.cfg.ik_line_max_step)
                q_w[idx[good]] = q_ik[good]
                todo[idx[good]] = False
                for j, k in enumerate(idx.tolist()):
                    if not bool(good[j]):
                        why[k] = (
                            f"IK failed at waypoint {w}/{n} ({float(perr[j]):.3f} m)"
                            if not bool(solved[j])
                            else f"IK branch switch at waypoint {w}/{n} "
                            f"({float(step[j]):.2f} rad > {self.cfg.ik_line_max_step} rad)"
                        )
            ok &= ~todo
            knots.append(q_w)
            q_prev = q_w
        path = torch.stack(knots, dim=1)  # [B, n + 1, D]
        # piecewise-linear joint path through the knots, resampled to `steps` rows
        t = torch.linspace(0.0, float(n), steps, device=q_start.device, dtype=q_start.dtype)
        lo = t.floor().long().clamp(max=n - 1)
        frac = (t - lo.to(t.dtype))[None, :, None]
        rows = path[:, lo] + (path[:, lo + 1] - path[:, lo]) * frac
        return ok, rows, why

    def _line_deviation(self, rows: Tensor, a: Tensor, b: Tensor) -> Tensor:
        """Largest distance ``[B]`` (m) of the EE along ``rows`` from the segment ``a``-``b``."""
        nb, steps, d = rows.shape
        pts = self.geo.fk(rows.reshape(-1, d))[:, :3].view(nb, steps, 3)
        ab = (b - a)[:, None, :]
        t = ((pts - a[:, None, :]) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)
        foot = a[:, None, :] + t.clamp(0.0, 1.0)[..., None] * ab
        return (pts - foot).norm(dim=-1).amax(dim=1)

    def _full_mask(self, mask: Tensor | None, sub: Tensor, envs: list[int]) -> Tensor | None:
        """Expand a ``[B, K]`` request mask to ``[N, K]`` (rows outside ``envs`` unused)."""
        if mask is None:
            return None
        full = torch.zeros(self.n, mask.shape[1], dtype=torch.bool, device=self.device)
        full[torch.tensor(envs, device=self.device)[sub]] = mask.to(self.device)[sub]
        return full
