"""The oracle plans and relocates with vecgen datagen's radial rotate clearance.

``refresh_rotate_obstructs`` swaps a recording's old-box ``rotate_obstructs`` facts for
ones from :func:`toyblocks.vecgen.symbolic.derived.rotate_blocked`, so FF clears the room
the RL rotate needs; the table-spot picker keeps a relocation clear of upcoming rotates.
The real ``RecoveringOracleHLPolicy`` plans with the vendored FF binary on a stand-in world.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from toyblocks.eval.oracle.problem_reconstruction import refresh_rotate_obstructs

ROOT = Path(__file__).resolve().parents[2]
DOMAIN = ROOT / "src/toyblocks/tamp/blocks/domain.pddl"
Z = 0.0225  # a table block's centre

BASE_STATE = (
    "(handempty robot)\n(on_table block_a workspace_table)\n(on_table block_b workspace_table)\n"
    "(rotate_obstructs block_c block_a cw)"
)


def test_refresh_replaces_old_box_facts_with_the_radial_rule() -> None:
    # block_b is 8 cm beside block_a in y: outside the old |dy| < 4 cm box, inside 10 cm.
    positions = {"block_a": (0.5, 0.0, Z), "block_b": (0.5, 0.08, Z), "block_c": (0.5, 0.3, Z)}
    state, changed = refresh_rotate_obstructs(BASE_STATE, positions)
    lits = set(state.split("\n"))
    assert changed
    assert {
        "(rotate_obstructs block_a block_b cw)",
        "(rotate_obstructs block_a block_b ccw)",
        "(rotate_obstructs block_b block_a cw)",
        "(rotate_obstructs block_b block_a ccw)",
    } <= lits
    assert not any("block_c" in lit and "rotate_obstructs" in lit for lit in lits)  # 30 cm away
    assert {"(handempty robot)", "(on_table block_a workspace_table)"} <= lits
    assert state.split("\n") == sorted(state.split("\n"))


def test_a_stacked_neighbour_needs_more_room_than_a_table_one() -> None:
    # block_b sits 11 cm away but one block up: within the 13 cm stacked clearance of a
    # rotate of block_a, while block_a (below it) is outside block_b's 10 cm clearance.
    positions = {"block_a": (0.5, 0.0, Z), "block_b": (0.5, 0.11, Z + 0.045)}
    state, _ = refresh_rotate_obstructs("(handempty robot)", positions)
    assert "(rotate_obstructs block_b block_a cw)" in state
    assert "(rotate_obstructs block_a block_b cw)" not in state


def test_unchanged_facts_report_no_change() -> None:
    positions = {"block_a": (0.5, 0.0, Z), "block_b": (0.5, 0.3, Z)}
    state, changed = refresh_rotate_obstructs("(handempty robot)", positions)
    assert not changed and state == "(handempty robot)"


# --------------------------------------------------------------------------
# relocation spots on a stand-in world
# --------------------------------------------------------------------------


class _World:
    def holds(self, pred: str, args: tuple[str, ...]) -> bool:
        return pred in ("on_table", "clear") or (pred == "ori_of" and args[1] == "o1")

    def z(self, name: str) -> float:
        return Z


class _Sim:
    """Sim adapter surface with per-block positions and the cube-scale profile."""

    def __init__(self, positions: dict[str, tuple[float, float, float]]) -> None:
        self.base_env, self.env_index = _World(), 0
        self.positions = positions
        self.robots: dict[str, Any] = {}
        self.env_profile = types.SimpleNamespace(get_cube_scale=lambda env_idx=0: 1.0)
        self.scene = types.SimpleNamespace(
            sensors={}, rigid_objects=dict.fromkeys(positions), env_origins=torch.zeros(1, 3)
        )

    def get_pose(self, name: str, env_idx: int | None = 0, local: bool = True) -> torch.Tensor:
        return torch.tensor([*self.positions[name], 1.0, 0.0, 0.0, 0.0])

    def get_velocity(self, name: str, env_idx: int | None = 0, local: bool = False) -> torch.Tensor:
        return torch.zeros(6)


@pytest.fixture
def oracle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """Rotate block_a with block_b 8 cm away: FF relocates one of them first."""
    from toyblocks.eval.oracle import recovering
    from toyblocks.tamp.blocks import pddl_goal_tensor_conversions as g
    from toyblocks.vecgen.symbolic.ff import default_ff_binary

    try:
        default_ff_binary()
    except FileNotFoundError:
        pytest.skip("needs the FF binary (make -C src/toyblocks/vecgen/symbolic/ff_planner)")
    monkeypatch.setattr(g, "batched_goal_conjunct", lambda env, p, a: torch.tensor([env.holds(p, a)]))
    positions = POSITIONS
    state, _ = refresh_rotate_obstructs(
        "(on_table block_a workspace_table) (clear block_a) (on_table block_b workspace_table) "
        "(clear block_b) (ori_of block_a o1) (ori_of block_b o1)",
        positions,
    )
    problem = tmp_path / "problem.pddl"
    problem.write_text(
        "(define (problem t) (:domain blocks-tamp)\n"
        "  (:objects block_a block_b - block workspace_table - table robot - gripper)\n"
        f"  (:init (gripper_at_init) (handempty robot)\n{state})\n"
        "  (:goal (and (ori_of block_a o2))))\n"
    )
    sim = _Sim(positions)
    return recovering.make_oracle(
        domain_file=str(DOMAIN), problem_file=str(problem), simulator=sim, scene=sim.scene
    )


POSITIONS = {"block_a": (0.5, 0.0, Z), "block_b": (0.5, 0.08, Z)}


def _moved_and_other(oracle: Any) -> tuple[str, str]:
    """The block step 0 relocates and the other one (FF may move either to clear the rotate)."""
    moved = oracle.get_plan_summary()[0]["args"][1]
    return moved, ({"block_a", "block_b"} - {moved}).pop()


def test_ff_clears_the_rotate_before_rotating(oracle: Any) -> None:
    steps = oracle.get_plan_summary()
    assert steps[-1]["action"] == "rotate" and steps[-1]["args"][1] == "block_a"
    assert steps[0]["action"].startswith("pnp_table")  # a relocation first


def test_a_spot_inside_the_rotate_clearance_is_rejected(oracle: Any) -> None:
    _, other = _moved_and_other(oracle)
    ox, oy, _ = POSITIONS[other]
    # 11 cm from the block left in place: inside 10 cm + the 2 cm placement margin, whether
    # that block is the one rotated later or the moved block is.
    assert not oracle._rotate_clear(np.array([ox, oy + 0.11]), 0)
    assert not oracle._rotate_clear(np.array([ox, oy - 0.11]), 0)
    assert oracle._rotate_clear(np.array([0.4, -0.25]), 0)


def test_sampled_spots_keep_clear_of_upcoming_rotates(oracle: Any) -> None:
    import random

    from toyblocks.eval.oracle import hl_policy

    _, other = _moved_and_other(oracle)
    oracle.rotate_clearance = True
    for seed in range(20):
        oracle._env_states[0].cached_table_pixel = None
        random.seed(seed)
        px = oracle._sample_table_placement(0)
        # the sampler projects table-top points; read the pixel back on that plane
        pt = hl_policy._pixel_to_plane(
            px, hl_policy._TABLE_TOP_Z, oracle._cam_pos, oracle._cam_R_cw, oracle._intrinsics
        )
        gap = float(np.linalg.norm(pt[:2] - np.array(POSITIONS[other][:2])))
        assert gap > 0.12 - 0.005, (seed, gap)  # 10 cm + 2 cm margin, less pixel rounding


def test_a_demo_spot_inside_the_clearance_is_resampled(oracle: Any) -> None:
    _, other = _moved_and_other(oracle)
    ox, oy, _ = POSITIONS[other]
    oracle.rotate_clearance = True
    near = oracle._table_pixel(np.array([ox, oy + 0.11]))
    far = oracle._table_pixel(np.array([0.4, -0.25]))
    oracle.demo_place_on_table_px = near
    assert oracle._sample_table_placement(0) != near
    oracle._env_states[0].cached_table_pixel = None
    oracle.demo_place_on_table_px = far
    assert oracle._sample_table_placement(0) == far
    oracle._env_states[0].cached_table_pixel = None
    oracle.rotate_clearance = False
    oracle.demo_place_on_table_px = near
    assert oracle._sample_table_placement(0) == near


def test_a_demo_spot_taken_by_a_block_is_resampled(oracle: Any) -> None:
    # The demo pixel is the episode's first table placement, reused for every later one:
    # once a block sits there, the next "place on table" must not be sent onto it.
    moved, other = _moved_and_other(oracle)
    ox, oy, _ = POSITIONS[other]
    oracle.rotate_clearance = False  # isolate the occupancy check from the rotate one
    for dy in (0.0, 0.04):
        taken = oracle._table_pixel(np.array([ox, oy + dy]))
        oracle._env_states[0].cached_table_pixel = None
        oracle.demo_place_on_table_px = taken
        assert oracle._sample_table_placement(0) != taken, dy
    # the held block itself does not occupy the spot
    mx, my, _ = POSITIONS[moved]
    under_held = oracle._table_pixel(np.array([mx, my - 0.04]))
    oracle._env_states[0].cached_table_pixel = None
    oracle.demo_place_on_table_px = under_held
    assert oracle._sample_table_placement(0) == under_held


def test_an_off_image_demo_spot_is_resampled(oracle: Any) -> None:
    oracle.rotate_clearance = False
    _, _, cx, cy = oracle._intrinsics
    off = (int(cx), int(2 * cy) + 30)  # below the bottom edge of the front image
    oracle._env_states[0].cached_table_pixel = None
    oracle.demo_place_on_table_px = off
    assert oracle._sample_table_placement(0) != off
