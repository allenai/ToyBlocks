"""An action that moves a block it does not involve triggers a re-plan (Engine._disturbed_blocks)."""

from __future__ import annotations

import math
import types

import torch

from toyblocks.vecgen.engine import Engine, EngineConfig
from toyblocks.vecgen.program import SkillCall
from toyblocks.vecgen.symbolic.derived import derived_facts, rotate_blocked

BLOCKS = ["block_a", "block_b", "block_c"]
IDENT = (1.0, 0.0, 0.0, 0.0)


def _poses(rows: list[tuple[float, float, float, tuple[float, float, float, float]]]) -> torch.Tensor:
    return torch.tensor([[x, y, z, *q] for x, y, z, q in rows])


def _engine(start: torch.Tensor, now: torch.Tensor, held: int = -1) -> Engine:
    eng = Engine.__new__(Engine)
    eng.cfg = EngineConfig()
    eng.ctx = types.SimpleNamespace(
        held=torch.tensor([held]), block_names=BLOCKS, block_poses=lambda: now[None]
    )
    eng._action_start_poses = {0: start}
    return eng


ROTATE_A = SkillCall("rotate", ("block_a", "cw", "o1", "o2"), "rotate", ("robot", "block_a", "cw", "o1", "o2", "workspace_table"))


def test_knocked_neighbour_is_reported() -> None:
    start = _poses([(0.5, 0.0, 0.03, IDENT), (0.5, 0.08, 0.03, IDENT), (0.4, -0.2, 0.03, IDENT)])
    yaw = (math.cos(math.radians(45)), 0.0, 0.0, math.sin(math.radians(45)))  # 90 deg about z
    now = _poses([(0.5, 0.0, 0.03, yaw), (0.5, 0.11, 0.03, IDENT), (0.4, -0.2, 0.03, IDENT)])
    assert _engine(start, now)._disturbed_blocks(0, ROTATE_A) == ["block_b"]


def test_small_jitter_and_the_rotated_block_itself_are_ignored() -> None:
    start = _poses([(0.5, 0.0, 0.03, IDENT), (0.5, 0.08, 0.03, IDENT), (0.4, -0.2, 0.03, IDENT)])
    tilt = (math.cos(math.radians(5)), 0.0, 0.0, math.sin(math.radians(5)))  # 10 deg
    now = _poses([(0.52, 0.03, 0.03, IDENT), (0.5, 0.09, 0.03, tilt), (0.4, -0.2, 0.03, IDENT)])
    assert _engine(start, now)._disturbed_blocks(0, ROTATE_A) == []


def test_not_checked_while_a_block_is_in_hand() -> None:
    start = _poses([(0.5, 0.0, 0.03, IDENT)] * 3)
    now = _poses([(0.5, 0.0, 0.03, IDENT), (0.7, 0.0, 0.03, IDENT), (0.5, 0.0, 0.03, IDENT)])
    eng = _engine(start, now, held=0)
    assert eng._disturbed_blocks(0, ROTATE_A) == []
    assert 0 in eng._action_start_poses  # kept for the place that ends the action


def test_rotate_clearance_is_radial_and_wider_for_stacked_neighbours() -> None:
    block = torch.tensor([0.5, 0.0, 0.03])
    assert bool(rotate_blocked(torch.tensor([0.5, 0.09, 0.03]), block))  # old 4 cm y box missed it
    assert not bool(rotate_blocked(torch.tensor([0.5, 0.11, 0.03]), block))
    assert bool(rotate_blocked(torch.tensor([0.5, 0.12, 0.077]), block))  # on top of another block
    assert not bool(rotate_blocked(torch.tensor([0.5, 0.14, 0.077]), block))


def test_derived_facts_flag_a_neighbour_within_the_rotate_clearance() -> None:
    poses = _poses([(0.5, 0.0, 0.03, IDENT), (0.5, 0.09, 0.03, IDENT), (0.5, -0.3, 0.03, IDENT)])[None]
    facts = {str(f) for f in derived_facts(BLOCKS, poses, torch.full((1, 3, 3), 0.04))[0]}
    assert any("rotate_obstructs" in f and "block_b" in f and "block_a" in f for f in facts)
    assert not any("rotate_obstructs" in f and "block_c" in f for f in facts)
