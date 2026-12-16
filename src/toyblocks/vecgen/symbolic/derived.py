"""Geometric facts derived from the live scene before the symbolic planner runs.

The old pipeline discovered these only after a refinement failed (``IsValidReOrientPose``,
``IsValidRotatePose``, ``IsValidRotateStartPose`` in partial-trajectory mode) and then
re-ran FF with the fact added. Here they are computed up front for every env with the
same rules, so FF picks a clear flip side or moves an obstructor first.

Facts (domain.pddl):
- ``(cant_flip b d)``: the landing spot (block xy shifted 6 cm along ``d``) has x outside
  [0.2, 0.65] or the block / landing is not in the front camera view.
- ``(reorient_obstructs x b d)``: neighbour ``x`` within 10 cm in z sits in the flip band
  (lateral < 0.10, between 5 cm behind and 10 cm ahead of the landing spot along ``d``).
- ``(rotate_obstructs x b d)``: neighbour centre within 10 cm of ``b`` in the table plane, 13 cm
  when the neighbour sits on another block (:func:`rotate_blocked`).
- ``(cant_rotate b)``: the rotate start pose (above the block) has x outside [0.325, 0.825]
  or y outside [-0.3, 0.3], or the block is not in view.

For each ``(on_<side> a b)`` atom of the goal (push + align, :mod:`.sides`):
- ``(in_push_path x)``: ``x`` (not a or b, nor a block of a goal pair that is already aligned:
  moving it would undo that pair; a pair still to be pushed is moved aside like any other block)
  sits within its footprint radius
  + half of a's width + a margin of the path a sweeps. The align part (staging point to the
  goal flush beside b; from a itself when the align policy alone can do it) uses
  ``push_clear_margin``; the push part (from behind a, around b when b is in the way, to the
  staging point) uses ``push_path_clear_margin`` (``None``: the same margin). FF moves such
  blocks aside before pushing. A negative margin turns that part off. None while a or b is
  stacked: its path is only known once it is on the table (push_align re-plans at its start
  when the live path is blocked).
- ``(cant_push_align a b side)``: the goal or staging point is outside
  :data:`~.sides.PUSH_REACH_RANGE` from the robot, or the goal is not in the front view
  (with :func:`configure` ``push_no_detour=True``, also when the push has to go around b).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from toyblocks.tamp.blocks.camera_view import blocks_in_front_view
from toyblocks.vecgen.math import world_extents
from toyblocks.vecgen.symbolic.pddl import Fact
from toyblocks.vecgen.symbolic.sides import (
    PUSH_CLEAR_MARGIN,
    PUSH_REACH_RANGE,
    SIDE_OF_PREDICATE,
    footprint_radius,
    path_distance,
    push_plan,
    segment_distance,
    side_satisfied,
)

# IsValidReOrientPose: clearance a flip needs on the side it flips toward (in-swing and
# lateral band), how far back from the landing spot a neighbour still overlaps the landed
# block, and the world-frame flip direction in the table plane
# configure(flip_clearance=...) (m) sets both: a neighbour obstructs when it is within that much
# of the landing spot laterally or ahead of it (default 0.10)
REORIENT_INSWING_CLEARANCE = 0.10
REORIENT_LATERAL_CLEARANCE = REORIENT_INSWING_CLEARANCE
REORIENT_BACK_CLEARANCE = 0.05
REORIENT_Z_CLEARANCE = 0.10
FLIP_DIRECTION_XY = {
    "forward": (-1.0, 0.0),
    "backward": (1.0, 0.0),
    "left_flip": (0.0, -1.0),
    "right_flip": (0.0, 1.0),
}
FLIP_DIRS = ("forward", "backward", "left_flip", "right_flip")
ROTATE_DIRS = ("cw", "ccw")
FLIP_LANDING_SHIFT = 0.06
FLIP_X_RANGE = (0.2, 0.65)
ROTATE_X_RANGE = (0.325, 0.825)
ROTATE_Y_RANGE = (-0.3, 0.3)
# Neighbour clearance a rotate needs, centre to centre in the table plane. The RL rotate
# sweeps the open fingers around the block: in Isaac 6 datagen (Nov 2026) it knocked
# neighbours whose centres were 7.6-12 cm away, none of which the old |dx| < 7 cm and
# |dy| < 4 cm box caught. A neighbour sitting on another block tips more easily, so it needs
# more room; it counts as stacked when its centre is ROTATE_STACKED_DZ above the block's.
# configure(rotate_clearance=...) (m) sets the clearance; stacked neighbours keep 3 cm more.
ROTATE_CLEARANCE = 0.10
ROTATE_STACKED_CLEARANCE = ROTATE_CLEARANCE + 0.03
ROTATE_STACKED_DZ = 0.02
# as TAMP's OnTablePlacePoseGenerator: a relocated block is placed with this much
# extra rotate clearance (place lands within ~1 cm), and 3x the place candidates when ranked
PLACE_ROTATE_MARGIN = 0.02
SKILL_AWARE_SAMPLE_FACTOR = 3
# push + align: a block within this xy of the push target and this far above it is stacked
# on it (not in the push path)
PUSH_ON_TARGET_XY = 0.02
PUSH_ON_TARGET_DZ = 0.01
# configure(push_no_detour=True): a push + align whose push would have to go around its target
# (the pushed block starts on the far side) gets cant_push_align, so reset-state sampling
# (make_superset_env --require-plan-without) redraws such starts. The detour steers around the
# target alone, not around a block already pushed flush against it (line goals knock that pair).
PUSH_NO_DETOUR = False


def configure(flip_clearance: float, rotate_clearance: float, push_no_detour: bool) -> None:
    """Set the datagen-tunable feasibility rules (vecgen run.py / make_superset_env.py flags).

    ``flip_clearance`` sets :data:`REORIENT_INSWING_CLEARANCE` and the lateral band,
    ``rotate_clearance`` :data:`ROTATE_CLEARANCE` (stacked neighbours keep 3 cm more) and
    ``push_no_detour`` :data:`PUSH_NO_DETOUR`. Call it before any facts are derived; code that
    never calls it (eval) keeps the defaults above.
    """
    global REORIENT_INSWING_CLEARANCE, REORIENT_LATERAL_CLEARANCE, ROTATE_CLEARANCE
    global ROTATE_STACKED_CLEARANCE, PUSH_NO_DETOUR
    REORIENT_INSWING_CLEARANCE = REORIENT_LATERAL_CLEARANCE = float(flip_clearance)
    ROTATE_CLEARANCE = float(rotate_clearance)
    ROTATE_STACKED_CLEARANCE = ROTATE_CLEARANCE + 0.03
    PUSH_NO_DETOUR = bool(push_no_detour)


def rotate_blocked(neighbour: Tensor, block: Tensor, margin: float = 0.0) -> Tensor:
    """Whether a neighbour centre ``[..., 3]`` is too close for a rotate of the block centred at
    ``block`` ``[..., 3]`` (base frame, broadcast): within :data:`ROTATE_CLEARANCE` in the
    table plane, :data:`ROTATE_STACKED_CLEARANCE` when the neighbour is stacked, plus ``margin``."""
    dist = (neighbour[..., :2] - block[..., :2]).norm(dim=-1)
    stacked = (neighbour[..., 2] - block[..., 2]) > ROTATE_STACKED_DZ
    limit = torch.where(
        stacked,
        torch.full_like(dist, ROTATE_STACKED_CLEARANCE + margin),
        torch.full_like(dist, ROTATE_CLEARANCE + margin),
    )
    return dist < limit


def derived_facts(
    blocks: list[str],
    poses: Tensor,
    sizes: Tensor,
    goal: list[Any] | None = None,
    push_clear_margin: float = PUSH_CLEAR_MARGIN,
    push_path_clear_margin: float | None = None,
) -> list[list[Fact]]:
    """Per-env derived facts; ``poses`` ``[B, K, 7]`` (base frame), ``sizes`` ``[B, K, 3]``.

    ``blocks[j]`` is the PDDL name of block index ``j``. ``goal`` (the problem's goal
    expressions) selects the push + align facts: only the goal's side relations are pushed.
    """
    b, k, _ = poses.shape
    dev = poses.device
    xy = poses[..., :2]  # [B, K, 2]
    z = poses[..., 2]
    edge = world_extents(poses[..., 3:7], sizes)[..., 2]
    in_view = blocks_in_front_view(poses.reshape(-1, 7)[:, :3], edge.reshape(-1)).to(dev).view(b, k)
    dz_ok = (z[:, :, None] - z[:, None, :]).abs() < REORIENT_Z_CLEARANCE  # [B, X, b]
    eye = torch.eye(k, dtype=torch.bool, device=dev)
    out: list[list[Fact]] = [[] for _ in range(b)]
    # ---- flips
    for d in FLIP_DIRS:
        dx, dy = FLIP_DIRECTION_XY[d]
        dvec = torch.tensor([dx, dy], device=dev)
        landing = xy + FLIP_LANDING_SHIFT * dvec  # [B, K, 2]
        land_view = (
            blocks_in_front_view(
                torch.cat([landing, z[..., None]], dim=-1).reshape(-1, 3), edge.reshape(-1)
            )
            .to(dev)
            .view(b, k)
        )
        cant = (
            (landing[..., 0] < FLIP_X_RANGE[0])
            | (landing[..., 0] > FLIP_X_RANGE[1])
            | ~in_view
            | ~land_view
        )
        rel = (
            xy[:, :, None, :] - landing[:, None, :, :]
        )  # neighbour X relative to b's landing: [B, X, b, 2]
        along = rel[..., 0] * dx + rel[..., 1] * dy
        lateral = (rel[..., 0] * dy - rel[..., 1] * dx).abs()
        obstructs = (
            (lateral < REORIENT_LATERAL_CLEARANCE)
            & (along > -REORIENT_BACK_CLEARANCE)
            & (along < REORIENT_INSWING_CLEARANCE)
            & dz_ok
            & ~eye[None]
        )
        for e in range(b):
            for j in range(k):
                if bool(cant[e, j]):
                    out[e].append(Fact("cant_flip", (blocks[j], d)))
            for x, j in obstructs[e].nonzero().tolist():
                out[e].append(Fact("reorient_obstructs", (blocks[x], blocks[j], d)))
    # ---- rotates
    # neighbour X of block b: [B, X, b]
    rot_obs = rotate_blocked(poses[:, :, None, :3], poses[:, None, :, :3]) & ~eye[None]
    cant_rot = (
        (xy[..., 0] < ROTATE_X_RANGE[0])
        | (xy[..., 0] > ROTATE_X_RANGE[1])
        | (xy[..., 1] < ROTATE_Y_RANGE[0])
        | (xy[..., 1] > ROTATE_Y_RANGE[1])
        | ~in_view
    )
    for e in range(b):
        for j in range(k):
            if bool(cant_rot[e, j]):
                out[e].append(Fact("cant_rotate", (blocks[j],)))
        for x, j in rot_obs[e].nonzero().tolist():
            for d in ROTATE_DIRS:
                out[e].append(Fact("rotate_obstructs", (blocks[x], blocks[j], d)))
    if goal:
        for e, facts in enumerate(push_align_facts(blocks, poses, sizes, goal, push_clear_margin, push_path_clear_margin)):
            out[e].extend(facts)
    return out


def goal_side_relations(goal: list[Any], blocks: list[str]) -> list[tuple[str, str, str]]:
    """``(a, b, side)`` of every ``on_<side>`` atom in the goal over ``blocks`` (either
    polarity, inside and / or; deduplicated, in goal order)."""
    from toyblocks.vecgen.symbolic.predicates import goal_atoms

    out: list[tuple[str, str, str]] = []
    for g in goal:
        for atom in goal_atoms(g):
            side = SIDE_OF_PREDICATE.get(atom.pred)
            if side is None or len(atom.args) != 2:
                continue
            a, b = atom.args
            if a in blocks and b in blocks and a != b and (a, b, side) not in out:
                out.append((a, b, side))
    return out


def push_align_facts(
    blocks: list[str],
    poses: Tensor,
    sizes: Tensor,
    goal: list[Any],
    push_clear_margin: float = PUSH_CLEAR_MARGIN,
    push_path_clear_margin: float | None = None,
) -> list[list[Fact]]:
    """``in_push_path`` / ``cant_push_align`` facts for the goal's side relations (see the
    module docstring); ``poses`` ``[B, K, 7]``, ``sizes`` ``[B, K, 3]``."""
    b, k, _ = poses.shape
    dev = poses.device
    out: list[list[Fact]] = [[] for _ in range(b)]
    rels = goal_side_relations(goal, blocks)
    if not rels:
        return out
    # [B, K]: blocks of an aligned pair stay out of every path (moving them would undo it);
    # a pair still to be pushed can be moved aside like any other block
    aligned = torch.zeros(b, k, dtype=torch.bool, device=dev)
    for a, bb, side in rels:
        ia, ib = blocks.index(a), blocks.index(bb)
        done = side_satisfied(poses[:, ia], poses[:, ib], sizes[:, ia], sizes[:, ib], side)
        aligned[:, ia] |= done
        aligned[:, ib] |= done
    radius = footprint_radius(poses[..., 3:7], sizes)  # [B, K]
    extents = world_extents(poses[..., 3:7], sizes)  # [B, K, 3]
    # [B, K]: standing on another block (within PUSH_ON_TARGET_XY of it and PUSH_ON_TARGET_DZ above)
    near = (poses[:, :, None, :2] - poses[:, None, :, :2]).norm(dim=-1) < PUSH_ON_TARGET_XY
    above = poses[:, :, None, 2] > poses[:, None, :, 2] + PUSH_ON_TARGET_DZ
    stacked = (near & above).any(dim=2)
    in_path = torch.zeros(b, k, dtype=torch.bool, device=dev)
    for a, bb, side in rels:
        ia, ib = blocks.index(a), blocks.index(bb)
        pa, pb = poses[:, ia], poses[:, ib]
        plan = push_plan(pa, pb, sizes[:, ia], sizes[:, ib], side)
        goal_pose, stage, push = plan["goal"], plan["stage"], plan["push"]
        reach = goal_pose[:, :2].norm(dim=-1)
        stage_reach = stage.norm(dim=-1)
        lo, hi = PUSH_REACH_RANGE
        view = blocks_in_front_view(goal_pose[:, :3], extents[:, ia, 2]).to(dev)
        cant = (
            (reach < lo)
            | (reach > hi)
            | (push & ((stage_reach < lo) | (stage_reach > hi)))
            | ~view
        )
        if PUSH_NO_DETOUR:
            cant = cant | plan["detour"]
        for e in cant.nonzero().flatten().tolist():
            out[e].append(Fact("cant_push_align", (a, bb, side)))
        tail, first, via, goal_xy = (p[:, None, :] for p in plan["path"])  # [B, 1, 2] each
        reach_x = radius + 0.5 * extents[:, ia, :2].amax(dim=-1)[:, None]  # [B, K], touching
        hit = torch.zeros(b, k, dtype=torch.bool, device=dev)
        if push_clear_margin >= 0:
            # align part: the align policy never saw a distractor
            align_from = torch.where(push[:, None, None], via, pa[:, None, :2])
            hit |= segment_distance(poses[..., :2], align_from, goal_xy) < reach_x + push_clear_margin
        path_margin = push_clear_margin if push_path_clear_margin is None else push_path_clear_margin
        if path_margin >= 0:
            # push part: behind a, around b, to the staging point
            dist = path_distance(poses[..., :2], (tail, first, via))  # [B, K]
            hit |= push[:, None] & (dist < reach_x + path_margin)
        # a tower on b stays: its blocks sit next to the goal but above the pushed block
        on_b = ((poses[..., :2] - pb[:, None, :2]).norm(dim=-1) < PUSH_ON_TARGET_XY) & (
            poses[..., 2] > pb[:, None, 2] + PUSH_ON_TARGET_DZ
        )
        # a or b still stacked: it is put on the table first, so its path is not known yet
        # (push_align re-plans at its start if the live path is blocked)
        settled = ~(stacked[:, ia] | stacked[:, ib])
        others = torch.ones(k, dtype=torch.bool, device=dev)
        others[[ia, ib]] = False
        in_path |= hit & ~on_b & others[None] & ~aligned & settled[:, None]
    for e, x in in_path.nonzero().tolist():
        out[e].append(Fact("in_push_path", (blocks[x],)))
    return out


def _band_hit(points_xy: Tensor, landing_xy: Tensor, d: str) -> Tensor:
    """``reorient_obstructed`` as a broadcast tensor op: points inside the flip band of a
    flip in direction ``d`` landing at ``landing_xy``."""
    dx, dy = FLIP_DIRECTION_XY[d]
    rel = points_xy - landing_xy
    along = rel[..., 0] * dx + rel[..., 1] * dy
    lateral = (rel[..., 0] * dy - rel[..., 1] * dx).abs()
    return (
        (lateral < REORIENT_LATERAL_CLEARANCE)
        & (along > -REORIENT_BACK_CLEARANCE)
        & (along < REORIENT_INSWING_CLEARANCE)
    )


def relocation_scores(
    cand: Tensor,
    edge: Tensor,
    others: Tensor,
    other_mask: Tensor,
    own_flip: Tensor,
    own_rotate: Tensor,
    oth_flip_landing: Tensor,
    oth_flip_dir: Tensor,
    oth_flip_valid: Tensor,
    oth_rot_pos: Tensor,
    oth_rot_valid: Tensor,
) -> Tensor:
    """Score candidate place positions for a block that is being relocated (``[B, C]``).

    ``cand`` ``[B, C, 3]`` are candidate block centres (base frame), ``edge`` ``[B]`` the
    held block's edge, ``others`` ``[B, K, 3]`` the other blocks' centres with ``other_mask``
    ``[B, K]`` (False for the held block). The score counts, as in TAMP's
    OnTablePlacePoseGenerator.skill_score, the skills this block is moved for that the spot
    allows: each flip direction in ``own_flip`` ``[B, 4]`` (landing x in range, landing in
    the front view, no neighbour in the flip band within 10 cm of z) and the rotate in
    ``own_rotate`` ``[B]`` (training x/y range, :func:`rotate_blocked` clearance plus
    :data:`PLACE_ROTATE_MARGIN`). It subtracts the
    upcoming flips and rotates of OTHER blocks the spot would obstruct: flips given by their
    landing ``[B, M, 3]``, direction index ``[B, M]`` and validity ``[B, M]``, rotates by
    the block position ``[B, R, 3]`` and validity ``[B, R]``.
    """
    b, c, _ = cand.shape
    dev = cand.device
    score = torch.zeros(b, c, device=dev)
    xy = cand[..., :2]
    z = cand[..., 2]
    for di, d in enumerate(FLIP_DIRS):
        need = own_flip[:, di]
        if bool(need.any()):
            dx, dy = FLIP_DIRECTION_XY[d]
            landing = cand + FLIP_LANDING_SHIFT * torch.tensor([dx, dy, 0.0], device=dev)
            in_x = (landing[..., 0] >= FLIP_X_RANGE[0]) & (landing[..., 0] <= FLIP_X_RANGE[1])
            view = (
                blocks_in_front_view(landing.reshape(-1, 3), edge.repeat_interleave(c))
                .to(dev)
                .view(b, c)
            )
            near_z = (others[:, None, :, 2] - z[:, :, None]).abs() < REORIENT_Z_CLEARANCE
            hit = (
                _band_hit(others[:, None, :, :2], landing[:, :, None, :2], d)
                & near_z
                & other_mask[:, None, :]
            )
            score += (need[:, None] & in_x & view & ~hit.any(dim=2)).float()
        sel = oth_flip_valid & (oth_flip_dir == di)  # [B, M]
        if bool(sel.any()):
            near_z = (z[:, :, None] - oth_flip_landing[:, None, :, 2]).abs() < REORIENT_Z_CLEARANCE
            hit = _band_hit(xy[:, :, None, :], oth_flip_landing[:, None, :, :2], d) & near_z
            score -= (hit & sel[:, None, :]).sum(dim=2).float()
    if bool(own_rotate.any()):
        in_range = (
            (cand[..., 0] >= ROTATE_X_RANGE[0])
            & (cand[..., 0] <= ROTATE_X_RANGE[1])
            & (cand[..., 1] >= ROTATE_Y_RANGE[0])
            & (cand[..., 1] <= ROTATE_Y_RANGE[1])
        )
        close = rotate_blocked(
            others[:, None, :, :], cand[:, :, None, :], PLACE_ROTATE_MARGIN
        ) & other_mask[:, None, :]
        score += (own_rotate[:, None] & in_range & ~close.any(dim=2)).float()
    if bool(oth_rot_valid.any()):
        hit = rotate_blocked(
            cand[:, :, None, :], oth_rot_pos[:, None, :, :], PLACE_ROTATE_MARGIN
        ) & oth_rot_valid[:, None, :]
        score -= hit.sum(dim=2).float()
    return score
