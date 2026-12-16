"""Push + align: side geometry, derived push facts, the FF domain actions and the program mapping."""

import math
from pathlib import Path

import pytest
import torch

from toyblocks.vecgen.math import quat_mul, quat_yaw
from toyblocks.vecgen.symbolic.derived import derived_facts, goal_side_relations
from toyblocks.vecgen.symbolic.pddl import Fact, parse_problem, render_problem
from toyblocks.vecgen.symbolic.sides import (
    ALIGN_GOAL_GAP,
    ALIGN_STAGE_DISTANCE,
    SIDES,
    edge_yaw,
    needs_push,
    side_goal_pose,
    side_normal,
    side_satisfied,
    staging_xy,
)

ROOT = Path(__file__).resolve().parents[2]
DOMAIN = ROOT / "src/toyblocks/tamp/blocks/domain.pddl"
CUBE = torch.full((3,), 0.04)


def _pose(x: float, y: float, z: float = 0.02, yaw_deg: float = 0.0) -> torch.Tensor:
    q = quat_yaw(torch.tensor(math.radians(yaw_deg)))
    return torch.cat([torch.tensor([x, y, z]), q])


def test_edge_yaw_folds_to_quarter_turn_and_ignores_face_up():
    for deg, want in ((0, 0), (30, 30), (60, -30), (100, 10), (-135, -45)):
        assert math.degrees(float(edge_yaw(_pose(0, 0, yaw_deg=deg)[3:7]))) == pytest.approx(want, abs=1e-3)
    # a block lying on its side (body x up) yawed by 20 deg still has 20 deg edges
    on_side = quat_mul(quat_yaw(torch.tensor(math.radians(20.0))), torch.tensor([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]))
    assert math.degrees(float(edge_yaw(on_side))) == pytest.approx(20.0, abs=1e-3)


@pytest.mark.parametrize("side", SIDES)
def test_goal_pose_is_flush_on_its_side_only(side):
    b = _pose(0.5, 0.0, yaw_deg=25.0)
    a = _pose(0.35, 0.2, yaw_deg=-70.0)
    goal = side_goal_pose(a, b, CUBE, CUBE, side)
    assert bool(side_satisfied(goal, b, CUBE, CUBE, side))
    for other in SIDES:
        if other != side:
            assert not bool(side_satisfied(goal, b, CUBE, CUBE, other))
    # turned to b's edge yaw by the smallest turn (-70 -> -65 = 25 - 90), same quaternion hemisphere
    assert math.degrees(float(edge_yaw(goal[3:7]))) == pytest.approx(25.0, abs=1e-3)
    assert float((goal[3:7] * a[3:7]).sum()) > 0
    # centre distance = one block + the 1 mm align gap, along b's turned normal
    d = goal[:2] - b[:2]
    assert float(d.norm()) == pytest.approx(0.04 + ALIGN_GOAL_GAP, abs=1e-5)
    assert float((d / d.norm() * side_normal(b[3:7], side)).sum()) == pytest.approx(1.0, abs=1e-5)


def test_staging_and_needs_push():
    b = _pose(0.5, 0.0)
    goal = side_goal_pose(_pose(0.5, 0.3), b, CUBE, CUBE, "right")  # goal at y = +0.041
    stage = staging_xy(goal, b[3:7], "right")
    assert torch.allclose(stage, torch.tensor([0.5, 0.041 + ALIGN_STAGE_DISTANCE]), atol=1e-5)
    n = side_normal(b[3:7], "right")
    assert bool(needs_push(torch.tensor([0.5, 0.3]), goal[:2], n))  # 26 cm away
    assert not bool(needs_push(torch.tensor([0.5, 0.12]), goal[:2], n))  # 8 cm out on the right
    assert bool(needs_push(torch.tensor([0.5, -0.06]), goal[:2], n))  # 10 cm, but behind b


def _scene(*poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = torch.stack(poses)[None]  # [1, K, 7]
    return p, CUBE.expand(1, p.shape[1], 3).clone()


def test_derived_push_facts_mark_path_blockers_only():
    blocks = ["a", "b", "x_path", "x_far", "x_on_b"]
    poses, sizes = _scene(
        _pose(0.5, 0.35),  # a: pushed to the right of b (goal y = 0.041, staging y = 0.131)
        _pose(0.5, 0.0),  # b
        _pose(0.52, 0.24),  # in the way
        _pose(0.3, -0.25),  # far away
        _pose(0.5, 0.0, 0.06),  # stacked on b
    )
    goal = [Fact("on_right", ("a", "b"))]
    assert goal_side_relations(goal, blocks) == [("a", "b", "right")]
    facts = derived_facts(blocks, poses, sizes, goal=goal)[0]
    push = [f for f in facts if f.pred in ("in_push_path", "cant_push_align")]
    assert push == [Fact("in_push_path", ("x_path",))]
    # clearing off: no in_push_path facts
    off = derived_facts(blocks, poses, sizes, goal=goal, push_clear_margin=-1.0)[0]
    assert not [f for f in off if f.pred == "in_push_path"]
    # no side goal: no push facts at all
    none = derived_facts(blocks, poses, sizes, goal=[Fact("on", ("a", "b"))])[0]
    assert not [f for f in none if f.pred in ("in_push_path", "cant_push_align")]


def test_derived_push_facts_wait_until_a_and_b_are_on_the_table():
    blocks = ["a", "b", "x_path", "base"]
    goal = [Fact("on_right", ("a", "b"))]
    # b stacked on base: b's goal side is not known until b is on the table
    poses, sizes = _scene(_pose(0.5, 0.35), _pose(0.5, 0.0, 0.06), _pose(0.52, 0.24), _pose(0.5, 0.0))
    facts = derived_facts(blocks, poses, sizes, goal=goal)[0]
    assert not [f for f in facts if f.pred == "in_push_path"]
    # a stacked on base instead: the same
    poses, sizes = _scene(_pose(0.5, 0.35, 0.06), _pose(0.5, 0.0), _pose(0.52, 0.24), _pose(0.5, 0.35))
    facts = derived_facts(blocks, poses, sizes, goal=goal)[0]
    assert not [f for f in facts if f.pred == "in_push_path"]


def test_derived_push_facts_other_pairs_block_until_aligned():
    blocks = ["a", "b", "c", "d"]
    goal = [Fact("on_right", ("a", "b")), Fact("on_left", ("c", "d"))]
    # c (the other pair's pushed block) sits in a's path, d far away: c is moved aside first
    poses, sizes = _scene(_pose(0.5, 0.35), _pose(0.5, 0.0), _pose(0.52, 0.24), _pose(0.35, -0.25))
    facts = derived_facts(blocks, poses, sizes, goal=goal)[0]
    assert Fact("in_push_path", ("c",)) in facts
    # c already aligned on d's left (in a's path): moving it would undo that pair
    d = _pose(0.52, 0.28)
    c = side_goal_pose(_pose(0.52, 0.1), d, CUBE, CUBE, "left")
    poses, sizes = _scene(_pose(0.5, 0.45), _pose(0.5, 0.0), c, d)
    facts = derived_facts(blocks, poses, sizes, goal=goal)[0]
    assert not [f for f in facts if f.pred == "in_push_path"]


def test_derived_cant_push_align_out_of_reach():
    blocks = ["a", "b"]
    poses, sizes = _scene(_pose(0.5, 0.2), _pose(0.15, 0.0))  # b 15 cm from the robot base
    facts = derived_facts(blocks, poses, sizes, goal=[Fact("on_back", ("a", "b"))])[0]
    assert Fact("cant_push_align", ("a", "b", "back")) in facts


def test_program_maps_push_align_actions():
    from toyblocks.vecgen.program import SkillCall
    from toyblocks.vecgen.symbolic.programs import skills_for_action

    for side in SIDES:
        act = Fact(f"push_align_{side}", ("robot", "a", "b", "workspace_table"))
        assert skills_for_action(act) == [SkillCall("push_align", ("a", "b", side))]


PUSH_PROBLEM = """(define (problem push-align-test) (:domain blocks-tamp)
  (:objects block_r block_red1 block_x - block workspace_table - table robot - gripper)
  (:init (on_table block_r workspace_table) (on_table block_red1 workspace_table)
    (on_table block_x workspace_table) (clear block_r) (clear block_red1) (clear block_x)
    (ori_of block_r o1) (ori_of block_red1 o1) (ori_of block_x o1)
    (handempty robot) (gripper_at_init))
  (:goal (and (on_left block_r block_red1))))
"""


@pytest.mark.skipif(not DOMAIN.exists(), reason="domain not present")
def test_ff_clears_the_push_path_first(tmp_path):
    from toyblocks.vecgen.symbolic.ff import default_ff_binary, run_ff
    from toyblocks.vecgen.symbolic.programs import program_from_plan

    path = tmp_path / "push.pddl"
    path.write_text(PUSH_PROBLEM)
    prob = parse_problem(path)
    blocked = list(prob.init) + [Fact("in_push_path", ("block_x",))]
    res = run_ff(DOMAIN, render_problem(prob, blocked), default_ff_binary())
    assert res.ok, res.error
    names = [s.name for s in program_from_plan(res.actions, prob.name, 0, res.states).skills]
    assert names[-1] == "push_align" and len(names) >= 3  # block_x is moved first
    moved = [s for s in program_from_plan(res.actions, prob.name, 0, res.states).skills if s.name == "pick"]
    assert moved and moved[0].args[0] == "block_x"
    # unreachable side: no plan
    stuck = list(prob.init) + [Fact("cant_push_align", ("block_r", "block_red1", "left"))]
    assert not run_ff(DOMAIN, render_problem(prob, stuck), default_ff_binary()).ok


def test_push_plan_detours_around_the_target_and_skips_push_near_goal():
    from toyblocks.vecgen.symbolic.sides import PUSH_DETOUR_OFFSET, push_plan

    b = _pose(0.5, 0.0)
    # a just right of b, goal on b's left: the push to the staging point would cross b
    plan = push_plan(_pose(0.5, 0.06), b, CUBE, CUBE, "left")
    assert bool(plan["push"]) and bool(plan["detour"])
    assert float((plan["detour_xy"] - b[:2]).norm()) == pytest.approx(PUSH_DETOUR_OFFSET, abs=1e-5)
    # a far out on the left already: plain push, no detour
    plan = push_plan(_pose(0.5, -0.3), b, CUBE, CUBE, "left")
    assert bool(plan["push"]) and not bool(plan["detour"])
    # a 2 cm from the goal (even from the wrong angle): align alone
    goal = side_goal_pose(_pose(0.5, -0.3), b, CUBE, CUBE, "left")
    near = goal.clone()
    near[0] += 0.02
    assert not bool(push_plan(near, b, CUBE, CUBE, "left")["push"])
