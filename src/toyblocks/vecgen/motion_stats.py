"""Tracking statistics for scripted segments: how closely the arm follows its trajectory.

Per segment label (``grasp_traj``, ``place_delta_traj``, ...) the engine reports, every tick,
the max-joint gap between the commanded row and the joint state after the physics step, and,
on the tick a segment ends (after its hold), the same gap plus the end-effector position /
rotation error between the FK of the final row and of the reached joints. The arrival error
is what decides whether a grasp or place lands where it was planned; the per-tick error shows
how far a fast trajectory lags or overshoots in flight.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch import Tensor


def _quat_angle_deg(a: Tensor, b: Tensor) -> Tensor:
    dot = (a * b).sum(-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(dot))


class MotionStats:
    """Accumulates per-label tracking errors (CPU arrays, a few floats per env per tick)."""

    def __init__(self) -> None:
        self._tick: dict[str, list[np.ndarray]] = defaultdict(list)
        self._vel: dict[str, list[np.ndarray]] = defaultdict(list)
        self._arrive_q: dict[str, list[np.ndarray]] = defaultdict(list)
        self._arrive_pos: dict[str, list[np.ndarray]] = defaultdict(list)
        self._arrive_rot: dict[str, list[np.ndarray]] = defaultdict(list)
        self.ticks: dict[str, int] = defaultdict(int)
        # per planned (cuRobo) segment: peak |vel| / FR3 velocity, |acc| / 10, |jerk| / 5000
        self._plan_peaks: dict[str, list[np.ndarray]] = defaultdict(list)

    def plan_peaks(self, label: str, vel: Tensor, acc: Tensor, dt: float) -> None:
        """Peaks of one commanded plan ``[T, 7]`` relative to the FR3 hard limits."""
        from toyblocks.vecgen.fr3_limits import JERK_MAX, QD_MAX, QDD_MAX

        qd = torch.tensor(QD_MAX, device=vel.device, dtype=vel.dtype)
        v = float((vel[:, :7].abs() / qd).max())
        a = float(acc[:, :7].abs().max() / QDD_MAX)
        j = float((acc[1:, :7] - acc[:-1, :7]).abs().max() / dt / JERK_MAX) if acc.shape[0] > 1 else 0.0
        self._plan_peaks[label].append(np.array([v, a, j]))

    def update(
        self,
        labels: list[str],
        q_des: Tensor,
        q: Tensor,
        qd: Tensor,
        finished: Tensor,
        ee_des: Tensor | None,
        ee: Tensor | None,
    ) -> None:
        """One tick for ``B`` scripted envs: ``labels`` [B], ``q_des`` / ``q`` / ``qd`` [B, 7],
        ``finished`` [B] bool, ``ee_des`` / ``ee`` [F, 7] (pos + quat) for the finished envs."""
        err = (q_des - q).abs().amax(-1).cpu().numpy()
        vel = qd.abs().amax(-1).cpu().numpy()
        fin = finished.cpu().numpy()
        lab = np.asarray(labels)
        for name in np.unique(lab):
            m = lab == name
            self._tick[name].append(err[m])
            self._vel[name].append(vel[m])
            self.ticks[name] += int(m.sum())
        if fin.any() and ee_des is not None and ee is not None:
            pos_err = (1000.0 * (ee_des[:, :3] - ee[:, :3]).norm(dim=-1)).cpu().numpy()
            rot_err = _quat_angle_deg(ee_des[:, 3:], ee[:, 3:]).cpu().numpy()
            fl = lab[fin]
            fe = err[fin]
            for name in np.unique(fl):
                m = fl == name
                self._arrive_q[name].append(fe[m])
                self._arrive_pos[name].append(pos_err[m])
                self._arrive_rot[name].append(rot_err[m])

    @staticmethod
    def _pct(chunks: list[np.ndarray]) -> dict[str, float]:
        if not chunks:
            return {}
        a = np.concatenate(chunks)
        return {
            "n": int(a.size),
            "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)),
            "max": float(a.max()),
        }

    def summary(self, tick_dt: float) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, rows in self._plan_peaks.items():
            a = np.stack(rows)
            out[f"plan_peaks/{name}"] = {
                k: {"median": float(np.median(a[:, i])), "p95": float(np.percentile(a[:, i], 95)),
                    "max": float(a[:, i].max())}
                for i, k in enumerate(("vel_frac", "acc_frac", "jerk_frac"))
            } | {"n": int(a.shape[0])}
        for name in sorted(self.ticks, key=lambda k: -self.ticks[k]):
            out[name or "<none>"] = {
                "seconds": self.ticks[name] * tick_dt,
                "track_err_rad": self._pct(self._tick[name]),
                "joint_vel_rad_s": self._pct(self._vel[name]),
                "arrive_err_rad": self._pct(self._arrive_q[name]),
                "arrive_ee_pos_mm": self._pct(self._arrive_pos[name]),
                "arrive_ee_rot_deg": self._pct(self._arrive_rot[name]),
            }
        return out
