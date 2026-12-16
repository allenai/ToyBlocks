"""Batched joint-target segment tables.

Every env owns a row-table of arm targets for the segment it is executing. All tables
live in padded buffers ``[N, capacity, dof]`` (position, and optionally velocity and
acceleration for target feed-forward) so that a tick is a single gather:
``buffer[arange(N), cursor]``. A segment may ask for ``hold`` extra ticks at its last
row (settle), after which the env's segment is reported finished.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

#: A ``settle_tol`` hold also ends after this many ticks without the error shrinking by more
#: than SETTLE_MIN_PROGRESS (rad): the joint has stopped, e.g. in its friction deadband.
SETTLE_STALL_TICKS = 6
SETTLE_MIN_PROGRESS = math.radians(0.1)


@dataclass
class Segment:
    """One env's segment: ``targets`` is ``[T, dof]``; ``velocity``/``acceleration`` optional."""

    targets: Tensor
    velocity: Tensor | None = None
    acceleration: Tensor | None = None
    hold: int = 0
    label: str = ""  # e.g. "grasp_traj"; recorded as the low-level action name
    gripper_closed: bool | None = None  # gripper command issued when the segment starts
    gripper_target: float | None = None  # explicit finger target (overrides gripper_closed)
    # End the ``hold`` early once every joint is within this many radians of the last row
    # (``hold`` becomes a cap). None: hold exactly ``hold`` ticks.
    settle_tol: float | None = None
    # Command ``gripper_target`` when the cursor reaches this row instead of when the segment
    # starts (the engine reads :attr:`SegmentTable.gripper_due`). None: at the start.
    gripper_row: int | None = None
    # gripper command issued when the cursor reaches ``event_row`` (mid-segment)
    event_row: int | None = None
    event_closed: bool = True
    event_target: float | None = None

    @property
    def has_ff(self) -> bool:
        return self.velocity is not None and self.acceleration is not None


class SegmentTable:
    """Padded per-env segment storage with a single gather per tick."""

    def __init__(self, num_envs: int, dof: int, capacity: int, device: torch.device) -> None:
        self.num_envs = num_envs
        self.dof = dof
        self.capacity = capacity
        self.device = device
        self.pos = torch.zeros(num_envs, capacity, dof, device=device)
        self.vel = torch.zeros(num_envs, capacity, dof, device=device)
        self.acc = torch.zeros(num_envs, capacity, dof, device=device)
        self.length = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.hold = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.cursor = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.active = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.ff = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.settle_tol = torch.full((num_envs,), float("inf"), device=device)
        # settle bookkeeping: best error seen on the hold rows and ticks since it last improved
        self.best_err = torch.full((num_envs,), float("inf"), device=device)
        self.stalled = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.labels: list[str] = [""] * num_envs
        # delayed gripper commands: row (-1: none) and finger target; ``gripper_due`` flags the
        # envs whose row is commanded on the current tick (set by :meth:`gather`)
        self.grip_row = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.grip_val = torch.zeros(num_envs, device=device)
        self.gripper_due = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._arange = torch.arange(num_envs, device=device)
        self.event_row = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.event_closed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.event_target = torch.full((num_envs,), float("nan"), device=device)

    def install(self, env_ids: Tensor | list[int], segments: list[Segment]) -> None:
        """Install one segment per env in ``env_ids``."""
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(segments) != int(ids.numel()):
            raise ValueError(f"{len(segments)} segments for {int(ids.numel())} envs")
        lengths: list[int] = []
        holds: list[int] = []
        ffs: list[bool] = []
        tols: list[float] = []
        grip_rows: list[int] = []
        grip_vals: list[float] = []
        for env_id, seg in zip(ids.tolist(), segments, strict=True):
            rows = int(seg.targets.shape[0])
            if rows > self.capacity or rows == 0:
                raise ValueError(f"segment of {rows} rows (capacity {self.capacity})")
            self.pos[env_id, :rows] = seg.targets.to(self.device, non_blocking=True)
            if seg.has_ff:
                self.vel[env_id, :rows] = seg.velocity.to(self.device, non_blocking=True)
                self.acc[env_id, :rows] = seg.acceleration.to(self.device, non_blocking=True)
            else:
                self.vel[env_id, :rows] = 0.0
                self.acc[env_id, :rows] = 0.0
            self.labels[env_id] = seg.label
            self.event_row[env_id] = -1 if seg.event_row is None else int(seg.event_row)
            self.event_closed[env_id] = bool(seg.event_closed)
            self.event_target[env_id] = (
                float("nan") if seg.event_target is None else float(seg.event_target)
            )
            lengths.append(rows)
            holds.append(int(seg.hold))
            ffs.append(seg.has_ff)
            tols.append(float("inf") if seg.settle_tol is None else float(seg.settle_tol))
            delayed = seg.gripper_row is not None and seg.gripper_target is not None
            grip_rows.append(int(seg.gripper_row) if delayed else -1)  # type: ignore[arg-type]
            grip_vals.append(float(seg.gripper_target) if delayed else 0.0)  # type: ignore[arg-type]
        self.length[ids] = torch.as_tensor(lengths, dtype=torch.long, device=self.device)
        self.hold[ids] = torch.as_tensor(holds, dtype=torch.long, device=self.device)
        self.ff[ids] = torch.as_tensor(ffs, dtype=torch.bool, device=self.device)
        self.settle_tol[ids] = torch.as_tensor(tols, dtype=torch.float32, device=self.device)
        self.grip_row[ids] = torch.as_tensor(grip_rows, dtype=torch.long, device=self.device)
        self.grip_val[ids] = torch.as_tensor(grip_vals, dtype=torch.float32, device=self.device)
        self.best_err[ids] = float("inf")
        self.stalled[ids] = 0
        self.cursor[ids] = 0
        self.active[ids] = True

    def needs_joint_pos(self) -> bool:
        """True when an active segment ends its hold on convergence (``settle_tol``)."""
        return bool(torch.isfinite(self.settle_tol[self.active]).any())

    def gather(self, joint_pos: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return ``(pos, vel, acc, commanded, finished)`` for this tick and advance.

        ``commanded`` is the mask of envs that had an active segment this tick (their row
        should be written to the sim); ``finished`` flags envs that consumed their last
        hold row on this tick (they are inactive afterwards). Velocity/acceleration are
        zero on hold rows so the feed-forward term vanishes while settling. With
        ``joint_pos`` (``[N, dof]`` measured), an env on its hold rows whose segment has a
        ``settle_tol`` also finishes once every joint is within that tolerance of the target, or
        once the error has stopped shrinking (a joint parked in its friction deadband would
        otherwise burn the whole ``hold`` cap).
        """
        last = (self.length - 1).clamp_(min=0)
        row = torch.minimum(self.cursor, last)
        pos = self.pos[self._arange, row]
        on_hold = (self.cursor > last).unsqueeze(-1)
        vel = torch.where(on_hold, torch.zeros_like(pos), self.vel[self._arange, row])
        acc = torch.where(on_hold, torch.zeros_like(pos), self.acc[self._arange, row])
        commanded = self.active.clone()
        self.gripper_due = self.active & (self.cursor == self.grip_row)
        end = self.length + self.hold
        finished = self.active & (self.cursor >= end - 1)
        if joint_pos is not None:
            err = (pos - joint_pos[:, : self.dof]).abs().amax(dim=-1)
            gated = torch.isfinite(self.settle_tol) & self.active & on_hold.squeeze(-1)
            improved = err < self.best_err - SETTLE_MIN_PROGRESS
            self.best_err = torch.where(gated, torch.minimum(self.best_err, err), self.best_err)
            self.stalled = torch.where(gated & ~improved, self.stalled + 1, torch.zeros_like(self.stalled))
            done = (err <= self.settle_tol) | (self.stalled >= SETTLE_STALL_TICKS)
            finished = finished | (gated & done)
        self.cursor = torch.where(self.active, self.cursor + 1, self.cursor)
        self.active = self.active & ~finished
        return pos, vel, acc, commanded, finished

    def pop_events(self) -> tuple[Tensor, Tensor, Tensor] | None:
        """``(env_ids, closed, target)`` of mid-segment gripper events due on the row about
        to be gathered (``target`` is NaN where only ``closed`` applies); each fires once."""
        due = self.active & (self.event_row >= 0) & (self.cursor == self.event_row)
        if not bool(due.any()):
            return None
        ids = self._arange[due]
        self.event_row[ids] = -1
        return ids, self.event_closed[ids], self.event_target[ids]

    def cancel(self, env_ids: Tensor | list[int]) -> None:
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.active[ids] = False
        self.cursor[ids] = 0
        self.length[ids] = 0
        self.grip_row[ids] = -1
        self.event_row[ids] = -1


def interpolate_rows(start: Tensor, end: Tensor, steps: int) -> Tensor:
    """Linear joint-space interpolation ``[B, steps, D]`` from ``start`` to ``end`` (``[B, D]``)."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    alpha = torch.linspace(0.0, 1.0, steps, device=start.device, dtype=start.dtype)
    return start[:, None, :] + (end - start)[:, None, :] * alpha[None, :, None]


def resample_rows(rows: Tensor, speed: float) -> Tensor:
    """Play ``rows`` ``[T, D]`` ``speed`` times faster: linear resample to
    ``ceil((T - 1) / speed) + 1`` rows, keeping both end rows."""
    t = int(rows.shape[0])
    if t < 2 or speed == 1.0:
        return rows
    n = max(2, math.ceil((t - 1) / speed) + 1)
    x = torch.linspace(0.0, t - 1, n, device=rows.device, dtype=rows.dtype)
    i0 = x.floor().long().clamp(max=t - 2)
    w = (x - i0.to(rows.dtype)).unsqueeze(-1)
    return rows[i0] * (1.0 - w) + rows[i0 + 1] * w


def min_jerk_rows(start: Tensor, end: Tensor, steps: int, dt: float) -> tuple[Tensor, Tensor, Tensor]:
    """Minimum-jerk joint motion ``[B, steps, D]`` from ``start`` to ``end`` (``[B, D]``) with its
    velocity and acceleration (for target feed-forward): ``s = 10t^3 - 15t^4 + 6t^5``, zero
    velocity and acceleration at both ends."""
    if steps < 2:
        raise ValueError("steps must be >= 2")
    duration = (steps - 1) * dt
    t = torch.linspace(0.0, 1.0, steps, device=start.device, dtype=start.dtype)[None, :, None]
    s = 10 * t**3 - 15 * t**4 + 6 * t**5
    ds = (30 * t**2 - 60 * t**3 + 30 * t**4) / duration
    dds = (60 * t - 180 * t**2 + 120 * t**3) / duration**2
    d = (end - start)[:, None, :]
    return start[:, None, :] + d * s, d * ds, d * dds


def finite_difference_ff(rows: Tensor, dt: float, max_vel: float, max_acc: float) -> tuple[Tensor, Tensor]:
    """Velocity and acceleration ``[T, D]`` of joint rows played one per ``dt`` (central
    differences, one-sided at the ends), clamped to ``max_vel`` / ``max_acc`` so a kink in
    IK-built rows cannot turn into a feed-forward spike. The segment's hold rows that follow
    carry no feed-forward, so the stop needs no explicit zero here."""
    if rows.shape[0] < 3:
        z = torch.zeros_like(rows)
        return z, z.clone()
    vel = torch.gradient(rows, spacing=dt, dim=0)[0]
    acc = torch.gradient(vel, spacing=dt, dim=0)[0]
    return vel.clamp(-max_vel, max_vel), acc.clamp(-max_acc, max_acc)


def limit_timed_steps(
    q0: Tensor, q1: Tensor, stock_steps: int, max_acc: float, max_vel: float, dt: float,
    min_time: float = 0.0,
) -> int:
    """Rows (both ends included) of a minimum-jerk move ``q0 -> q1`` whose peak joint
    acceleration / velocity stay within ``max_acc`` / ``max_vel`` (min-jerk peaks at
    5.77 d/T^2 and 1.875 d/T), at least ``min_time`` long, clamped to ``[3, stock_steps]``."""
    d = float((q1 - q0).abs().max())
    t = max(1.875 * d / max_vel, math.sqrt(5.774 * d / max_acc), min_time)
    return int(min(max(3, math.ceil(t / dt) + 1), max(3, stock_steps)))


def retime_slower(
    pos: Tensor, vel: Tensor | None, acc: Tensor | None, factor: float
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """The same path ``factor`` (>= 1) times slower: rows resampled, velocity / factor and
    acceleration / factor^2 scaled to match. A non-finite factor (a NaN torque or wrist estimate)
    leaves the path as it is."""
    if not math.isfinite(factor) or factor <= 1.0:
        return pos, vel, acc
    speed = 1.0 / factor
    pos2 = resample_rows(pos, speed)
    vel2 = None if vel is None else resample_rows(vel, speed) / factor
    acc2 = None if acc is None else resample_rows(acc, speed) / factor**2
    return pos2, vel2, acc2


def retime_faster(
    pos: Tensor, vel: Tensor | None, acc: Tensor | None, speed: float
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """The same path ``speed`` (>= 1) times faster: rows resampled, velocity x speed and
    acceleration x speed^2."""
    if speed <= 1.0:
        return pos, vel, acc
    pos2 = resample_rows(pos, speed)
    vel2 = None if vel is None else resample_rows(vel, speed) * speed
    acc2 = None if acc is None else resample_rows(acc, speed) * speed**2
    return pos2, vel2, acc2


def retime_faster_keep_tail(
    pos: Tensor,
    vel: Tensor | None,
    acc: Tensor | None,
    speed: float,
    tail_rows: int,
    blend_rows: int,
    dt: float,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Like :func:`retime_faster`, but the last ``tail_rows`` rows keep their original timing
    and the speed-up ramps linearly from ``speed`` down to 1 over the ``blend_rows`` rows before
    them, so the trajectory arrives at its end exactly as the unscaled plan does. Velocity is
    scaled by the local speed; acceleration is the finite difference of that velocity."""
    t = int(pos.shape[0])
    if speed <= 1.0 or t < 3:
        return pos, vel, acc
    dev, dt_ = pos.device, pos.dtype
    k = torch.arange(t - 1, device=dev, dtype=dt_)  # interval k spans rows k -> k + 1
    tail_start = float(t - 1 - tail_rows)
    ramp = ((tail_start - k) / max(1, blend_rows)).clamp(0.0, 1.0)
    s = 1.0 + (speed - 1.0) * ramp  # local speed of each interval
    tau = torch.cat([torch.zeros(1, device=dev, dtype=dt_), torch.cumsum(1.0 / s, 0)])
    n = max(2, math.ceil(float(tau[-1])) + 1)
    times = torch.linspace(0.0, float(tau[-1]), n, device=dev, dtype=dt_)
    j = (torch.searchsorted(tau, times, right=True) - 1).clamp(0, t - 2)
    w = ((times - tau[j]) / (tau[j + 1] - tau[j])).clamp(0.0, 1.0).unsqueeze(-1)
    pos2 = pos[j] * (1.0 - w) + pos[j + 1] * w
    if vel is None:
        return pos2, None, None
    vel2 = (vel[j] * (1.0 - w) + vel[j + 1] * w) * s[j].unsqueeze(-1)
    acc2 = torch.gradient(vel2, spacing=dt, dim=0)[0] if acc is not None and n > 2 else None
    if acc is not None and acc2 is None:
        acc2 = torch.zeros_like(vel2)
    return pos2, vel2, acc2
