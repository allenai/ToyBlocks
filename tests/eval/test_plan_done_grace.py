"""A completed oracle plan ends the episode once the env reports success, or after the
grace window, so a final flip / rotate that completes with the block still in the gripper
gets the chance to settle and score."""

from __future__ import annotations

import pytest

# run_eval imports Isaac Lab at module scope; the CPU lane has no Isaac Lab
pytest.importorskip("isaaclab")

from toyblocks.eval.run_eval import _plan_done_end_ids  # noqa: E402


def test_success_ends_at_once() -> None:
    wait = [0, 0, 0]
    assert _plan_done_end_ids([0, 2], [True, False, True], wait, 5) == {0, 2}
    assert wait == [0, 0, 0]


def test_waits_then_ends_after_grace() -> None:
    wait = [0]
    for step in range(5):
        assert _plan_done_end_ids([0], [False], wait, 5) == set(), step
    assert wait == [5]
    assert _plan_done_end_ids([0], [False], wait, 5) == {0}


def test_success_during_grace_ends() -> None:
    wait = [0, 0]
    assert _plan_done_end_ids([0, 1], [False, False], wait, 75) == set()
    assert _plan_done_end_ids([0, 1], [True, False], wait, 75) == {0}
    assert wait == [1, 2]


def test_envs_without_done_plan_are_untouched() -> None:
    wait = [0, 0]
    assert _plan_done_end_ids([], [True, True], wait, 75) == set()
    assert wait == [0, 0]
