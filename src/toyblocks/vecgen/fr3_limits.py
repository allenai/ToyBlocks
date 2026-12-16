"""Franka Research 3 joint limits (frankarobotics.github.io/docs/robot_specifications.html).

Hard limits per joint, plus the position-dependent velocity limits FR3 enforces near the joint
ends (``Robot::getUpperJointVelocityLimits`` / ``getLowerJointVelocityLimits``)::

    qd_max(q) = min(qd_max, max(0, -qd_offset + sqrt(max(0, 2 qdd_dec (q_max - q)))))
    qd_min(q) = max(-qd_max, min(0, qd_offset - sqrt(max(0, 2 qdd_dec (q - q_min)))))
"""

from __future__ import annotations

import torch
from torch import Tensor

QD_MAX = (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)  # rad/s
QDD_MAX = 10.0  # rad/s^2, every joint
JERK_MAX = 5000.0  # rad/s^3, every joint
TAU_MAX = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)  # Nm
Q_MAX = (2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508)
Q_MIN = (-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508)
QDD_DEC = (6.0, 2.585, 3.5, 4.0, 17.0, 5.5, 17.0)
QD_OFFSET = (0.6599, 0.2517, 0.2000, 0.3533, 0.5757, 0.4878, 0.4628)
# Franka's suggested position-independent ("rectangular") velocity limits, valid inside a
# shrunk position box; far below the hard limits on joints 2/3/4/6
QD_BOX = (2.0, 1.0, 1.5, 1.25, 3.0, 1.5, 3.0)


def velocity_caps(margin: float, box: bool = False) -> tuple[float, ...]:
    """Per-joint velocity caps: ``margin`` x the hard limits, or also within ``QD_BOX``."""
    caps = tuple(margin * v for v in QD_MAX)
    return tuple(min(c, b) for c, b in zip(caps, QD_BOX, strict=True)) if box else caps


def velocity_bounds(q: Tensor) -> tuple[Tensor, Tensor]:
    """Position-dependent ``(lower, upper)`` joint velocity limits for ``q`` ``[..., 7]``."""

    def t(x: tuple[float, ...]) -> Tensor:
        return torch.tensor(x, dtype=q.dtype, device=q.device)

    qd_max, dec, off = t(QD_MAX), t(QDD_DEC), t(QD_OFFSET)
    upper = torch.minimum(
        qd_max, (-off + torch.sqrt((2 * dec * (t(Q_MAX) - q)).clamp(min=0))).clamp(min=0)
    )
    lower = torch.maximum(
        -qd_max, (off - torch.sqrt((2 * dec * (q - t(Q_MIN))).clamp(min=0))).clamp(max=0)
    )
    return lower, upper


def limit_usage(vel: Tensor, acc: Tensor, dt: float, margin: float, box: bool = False) -> float:
    """Largest of the plan's peak velocity, sqrt(acceleration) and cbrt(jerk) usage of
    ``margin`` x the FR3 hard limits (velocity also within ``QD_BOX`` with ``box``): a
    uniform speed-up by ``1 / usage`` brings the binding one to exactly its limit (velocity
    scales by s, acceleration s^2, jerk s^3)."""
    qd = torch.tensor(velocity_caps(margin, box), dtype=vel.dtype, device=vel.device)
    rv = float((vel[:, :7].abs() / qd).max())
    ra = float(acc[:, :7].abs().max()) / (margin * QDD_MAX)
    rj = (
        float((acc[1:, :7] - acc[:-1, :7]).abs().max()) / dt / (margin * JERK_MAX)
        if acc.shape[0] > 1
        else 0.0
    )
    return max(rv, ra**0.5, rj ** (1.0 / 3.0))


def velocity_ratio(pos: Tensor, vel: Tensor, margin: float) -> float:
    """How far ``vel`` ``[T, 7]`` along ``pos`` exceeds ``margin`` x the position-dependent
    limits (> 1 means the trajectory must be slowed by that factor)."""
    lower, upper = velocity_bounds(pos[:, :7])
    v = vel[:, :7]
    eps = 1e-6
    up = torch.where(v > 0, v / (margin * upper).clamp(min=eps), torch.zeros_like(v))
    lo = torch.where(v < 0, v / (margin * lower).clamp(max=-eps), torch.zeros_like(v))
    return float(torch.maximum(up, lo).max())
