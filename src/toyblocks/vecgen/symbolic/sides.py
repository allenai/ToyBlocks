"""Side relations between two blocks on the table: ``on_front`` / ``on_back`` / ``on_left`` /
``on_right`` (a beside b, faces flush), and the geometry the push + align skill plans with.

Sides are named as seen from the front camera (it sits at +x looking back at the robot), in
the robot base frame: front = +x, back = -x, right = +y, left = -y (``predicates/next_to.py``
``_CARDINAL_OFFSETS``). The axes are b's own edge axes: b's yaw residual (its edge yaw folded
into [-45, 45) deg) turns them, so "front of b" is the face of b whose normal is nearest +x.

``(on_<side> a b)`` holds when, in that frame,
- a's centre sits on the side's normal: centre distance along it is half a + half b (extents
  in b's edge frame) + :data:`SIDE_GAP`, within :data:`SIDE_ALONG_TOL`;
- the centres are offset across it by at most :data:`SIDE_ACROSS_TOL`;
- the bottom faces are level within :data:`SIDE_BOTTOM_TOL` (blocks of different sizes on the
  table have different centre heights).
a's yaw is not checked; the push + align skill turns a to b's yaw (mod 90 deg) anyway.

The push + align skill drives a to :func:`side_goal_pose`: flush beside b with a
:data:`ALIGN_GOAL_GAP` gap (the align env's column 0 sits one block side + 1 mm from the
goal) and a's yaw snapped to b's edge yaw. The push policy first brings a to a staging point
:data:`ALIGN_STAGE_DISTANCE` out from the goal along the side's normal, inside the align
policy's training range (goal 5-15 cm from the block) and clear of b.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from toyblocks.vecgen.math import quat_apply, quat_mul, quat_yaw, world_extents

SIDES: tuple[str, ...] = ("front", "back", "left", "right")
#: (axis, sign) of each side's normal in b's edge frame: axis 0 = x, 1 = y
SIDE_AXIS: dict[str, tuple[int, float]] = {
    "front": (0, 1.0),
    "back": (0, -1.0),
    "right": (1, 1.0),
    "left": (1, -1.0),
}
SIDE_PREDICATES: dict[str, str] = {s: f"on_{s}" for s in SIDES}
SIDE_OF_PREDICATE: dict[str, str] = {p: s for s, p in SIDE_PREDICATES.items()}

SIDE_GAP = 0.005  # nominal face gap (predicates/next_to.py ADJACENCY_GAP)
SIDE_ALONG_TOL = 0.01
SIDE_ACROSS_TOL = 0.01
SIDE_BOTTOM_TOL = 0.01

# push + align
ALIGN_GOAL_GAP = 0.001  # AlignEnv: distractor column 0 sits block side + 1 mm from the goal
ALIGN_STAGE_DISTANCE = 0.09  # push target: this far out from the goal along the side normal
# align alone (no push) when the block is within this distance of the goal: the align env
# samples goals 5-15 cm from the block
ALIGN_MAX_START = 0.13
# ... and at least this far out on the side's outward normal (else a straight drag crosses b)
ALIGN_MIN_OUTWARD = 0.02
# within this distance of the goal the align policy finishes alone, from any side
ALIGN_NEAR = 0.03
# xy distance from the robot base a push / align goal (and the staging point) may have:
# the push / align envs spawn blocks 0.35-0.75 m from the robot
PUSH_REACH_RANGE = (0.30, 0.78)
# the pushing gripper trails the block: the swept corridor starts this far behind it
PUSH_BACK_EXTENT = 0.06
# default extra clearance (m) around the push path that blocks in it must have; blocks
# closer are moved aside first (run.py --push-clear-margin)
PUSH_CLEAR_MARGIN = 0.02
# the target itself in the way of the push to the staging point (within its footprint radius
# + half the pushed block + this): push first to a point this far beside it
PUSH_DETOUR_MARGIN = 0.01
PUSH_DETOUR_OFFSET = 0.10


def edge_yaw(q: Tensor) -> Tensor:
    """Yaw of a box's horizontal edges, folded into [-pi/4, pi/4) (``q`` ``[.., 4]`` wxyz).

    The body axis that lies flattest in the table plane gives the edge direction; any face
    may be up."""
    eye = torch.eye(3, device=q.device, dtype=q.dtype)
    lead = q.shape[:-1]
    axes = quat_apply(q[..., None, :].expand(*lead, 3, 4), eye.expand(*lead, 3, 3))  # [.., 3, 3]
    flat = axes[..., 2].abs().argmin(dim=-1, keepdim=True)  # [.., 1]
    a = torch.gather(axes, -2, flat[..., None].expand(*lead, 1, 3)).squeeze(-2)
    yaw = torch.atan2(a[..., 1], a[..., 0])
    return torch.remainder(yaw + math.pi / 4, math.pi / 2) - math.pi / 4


def _fold_quarter(a: Tensor) -> Tensor:
    return torch.remainder(a + math.pi / 4, math.pi / 2) - math.pi / 4


def _rotate_xy(xy: Tensor, yaw: Tensor) -> Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], dim=-1)


def _frame_extents(q: Tensor, size: Tensor, yaw: Tensor) -> Tensor:
    """Extents ``[.., 3]`` of a box (body edges ``size``) along the axes of the frame yawed by
    ``yaw`` about world z."""
    return world_extents(quat_mul(quat_yaw(-yaw), q), size)


def side_normal(q_b: Tensor, side: str) -> Tensor:
    """World-frame (base-frame) unit normal ``[.., 2]`` of b's ``side`` face."""
    axis, sign = SIDE_AXIS[side]
    local = torch.zeros(q_b.shape[:-1] + (2,), device=q_b.device, dtype=q_b.dtype)
    local[..., axis] = sign
    return _rotate_xy(local, edge_yaw(q_b))


def side_satisfied(
    pose_a: Tensor,
    pose_b: Tensor,
    size_a: Tensor,
    size_b: Tensor,
    side: str,
    gap: float = SIDE_GAP,
    along_tol: float = SIDE_ALONG_TOL,
    across_tol: float = SIDE_ACROSS_TOL,
    bottom_tol: float = SIDE_BOTTOM_TOL,
) -> Tensor:
    """``(on_<side> a b)`` for poses ``[.., 7]`` (xyz, wxyz; any shared frame) and body-frame
    edge lengths ``[.., 3]``; see the module docstring."""
    axis, sign = SIDE_AXIS[side]
    yaw = edge_yaw(pose_b[..., 3:7])
    ext_a = _frame_extents(pose_a[..., 3:7], size_a, yaw)
    ext_b = _frame_extents(pose_b[..., 3:7], size_b, yaw)
    d = _rotate_xy(pose_a[..., :2] - pose_b[..., :2], -yaw)
    along = sign * d[..., axis]
    across = d[..., 1 - axis]
    sep = (ext_a[..., axis] + ext_b[..., axis]) / 2 + gap
    bottom_a = pose_a[..., 2] - ext_a[..., 2] / 2
    bottom_b = pose_b[..., 2] - ext_b[..., 2] / 2
    return (
        ((along - sep).abs() <= along_tol)
        & (across.abs() <= across_tol)
        & ((bottom_a - bottom_b).abs() <= bottom_tol)
    )


def side_goal_pose(
    pose_a: Tensor,
    pose_b: Tensor,
    size_a: Tensor,
    size_b: Tensor,
    side: str,
    gap: float = ALIGN_GOAL_GAP,
) -> Tensor:
    """Pose ``[.., 7]`` that puts a flush on b's ``side``: a keeps its face up and turns by the
    smallest yaw (|delta| <= 45 deg) that matches b's edge yaw, so the goal stays in a's
    quaternion hemisphere; its bottom face sits level with b's."""
    axis, sign = SIDE_AXIS[side]
    yaw_b = edge_yaw(pose_b[..., 3:7])
    delta = _fold_quarter(yaw_b - edge_yaw(pose_a[..., 3:7]))
    q_goal = quat_mul(quat_yaw(delta), pose_a[..., 3:7])
    ext_a = _frame_extents(q_goal, size_a, yaw_b)
    ext_b = _frame_extents(pose_b[..., 3:7], size_b, yaw_b)
    sep = (ext_a[..., axis] + ext_b[..., axis]) / 2 + gap
    local = torch.zeros(pose_b.shape[:-1] + (2,), device=pose_b.device, dtype=pose_b.dtype)
    local[..., axis] = sign * sep
    goal = pose_a.clone()
    goal[..., :2] = pose_b[..., :2] + _rotate_xy(local, yaw_b)
    goal[..., 2] = pose_b[..., 2] - ext_b[..., 2] / 2 + ext_a[..., 2] / 2
    goal[..., 3:7] = q_goal
    return goal


def staging_xy(goal: Tensor, q_b: Tensor, side: str, distance: float = ALIGN_STAGE_DISTANCE) -> Tensor:
    """Push target ``[.., 2]``: ``distance`` out from the goal along b's ``side`` normal."""
    return goal[..., :2] + distance * side_normal(q_b, side)


def needs_push(
    start_xy: Tensor, goal_xy: Tensor, normal: Tensor, max_start: float = ALIGN_MAX_START
) -> Tensor:
    """True where the align policy alone cannot take the block to its goal: it is more than
    ``max_start`` away, or (farther than :data:`ALIGN_NEAR`) not at least
    :data:`ALIGN_MIN_OUTWARD` out on the side's outward normal ``[.., 2]`` (a straight drag
    would cross b); the push then goes via the staging point."""
    rel = start_xy - goal_xy
    dist = rel.norm(dim=-1)
    outward = (rel * normal).sum(-1)
    return (dist > max_start) | ((outward < ALIGN_MIN_OUTWARD) & (dist > ALIGN_NEAR))


def detour_xy(start_xy: Tensor, stage_xy: Tensor, b_xy: Tensor, clearance: Tensor) -> tuple[Tensor, Tensor]:
    """``(needed [..], point [.., 2])``: where b's centre is within ``clearance`` of the
    straight push from the block to the staging point, the push first goes to a point
    :data:`PUSH_DETOUR_OFFSET` beside b, on the side the block starts on."""
    needed = segment_distance(b_xy, start_xy, stage_xy) < clearance
    t = stage_xy - start_xy
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    perp = torch.stack([-t[..., 1], t[..., 0]], dim=-1)
    side = torch.where(((start_xy - b_xy) * perp).sum(-1) >= 0, 1.0, -1.0)
    return needed, b_xy + (side * PUSH_DETOUR_OFFSET)[..., None] * perp


def push_path(
    start_xy: Tensor,
    goal_xy: Tensor,
    stage_xy: Tensor,
    push: Tensor,
    detour: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, ...]:
    """The swept path (points ``[.., 2]``, joined by segments) of a push + align: from
    :data:`PUSH_BACK_EXTENT` behind the block, through the detour point where ``detour``
    says one is needed, the staging point, to the goal; straight to the goal where ``push``
    is False (align only). Unused points repeat their neighbour."""
    via = torch.where(push[..., None], stage_xy, goal_xy)
    first = via
    if detour is not None:
        need = detour[0] & push
        first = torch.where(need[..., None], detour[1], via)
    u = first - start_xy
    u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return start_xy - PUSH_BACK_EXTENT * u, first, via, goal_xy


def segment_distance(p: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Distance ``[..]`` from points ``p`` to segments ``a``-``b`` (``[.., 2]``, broadcast)."""
    ab = b - a
    t = ((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)
    closest = a + t.clamp(0.0, 1.0)[..., None] * ab
    return (p - closest).norm(dim=-1)


def path_distance(p: Tensor, path: tuple[Tensor, ...]) -> Tensor:
    """Distance ``[..]`` from points ``p`` ``[.., 2]`` to the polyline ``path``."""
    out = segment_distance(p, path[0], path[1])
    for a, b in zip(path[1:-1], path[2:], strict=True):
        out = torch.minimum(out, segment_distance(p, a, b))
    return out


def push_plan(
    pose_a: Tensor, pose_b: Tensor, size_a: Tensor, size_b: Tensor, side: str
) -> dict[str, Tensor]:
    """Everything a push + align of a onto b's ``side`` goes through, from the live poses
    ``[.., 7]``: ``goal`` pose, ``stage`` xy, ``push`` flag, ``detour`` flag and xy, ``path``
    (:func:`push_path`)."""
    goal = side_goal_pose(pose_a, pose_b, size_a, size_b, side)
    normal = side_normal(pose_b[..., 3:7], side)
    stage = staging_xy(goal, pose_b[..., 3:7], side)
    push = needs_push(pose_a[..., :2], goal[..., :2], normal)
    half_a = 0.5 * world_extents(pose_a[..., 3:7], size_a)[..., :2].amax(dim=-1)
    clearance = footprint_radius(pose_b[..., 3:7], size_b) + half_a + PUSH_DETOUR_MARGIN
    need, point = detour_xy(pose_a[..., :2], stage, pose_b[..., :2], clearance)
    need = need & push
    path = push_path(pose_a[..., :2], goal[..., :2], stage, push, (need, point))
    return {"goal": goal, "stage": stage, "push": push, "detour": need, "detour_xy": point, "path": path}


def footprint_radius(q: Tensor, size: Tensor) -> Tensor:
    """Half the xy diagonal ``[..]`` of a box's world-axis footprint."""
    return 0.5 * world_extents(q, size)[..., :2].norm(dim=-1)
