"""Goal labels of vecgen's push_align_<side> action: push / align verb per frame, pinned side, both pixels."""

import json

import numpy as np
import pandas as pd

from toyblocks.data_annotation.annotate_target_xy import compute_action_goals
from toyblocks.data_annotation.annotation_utils import build_action_goal_str

ARGS = ["robot", "block_a", "block_b", "workspace_table"]
# phase sequences recorded by the skill (dec09 push + align dataset)
FULL = [
    "push_align_approach_traj", "push_align_close_traj", "detour_traj", "push_traj", "push_lift_traj",
    "align_approach_traj", "align_traj", "push_align_retract_traj",
]
NO_PUSH = ["push_align_approach_traj", "push_align_close_traj", "align_traj", "push_align_retract_traj"]


def _goals(hl: str, lls: list[str]) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    n = len(lls)
    df = pd.DataFrame({
        "action.high_level_action": [hl] * n,
        "action.high_level_args": [json.dumps(ARGS)] * n,
        "action.low_level_action": lls,
    })
    pixels = {
        "block_a": np.tile(np.array([[100.0, 50.0]], dtype=np.float32), (n, 1)),
        "block_b": np.tile(np.array([[200.0, 60.0]], dtype=np.float32), (n, 1)),
    }
    actions, secondary, xy, xy2, _g, _g2 = compute_action_goals(df, pixels)
    return actions, secondary, xy, xy2


def test_push_align_labels_follow_the_rl_phase_they_lead_into():
    actions, secondary, xy, xy2 = _goals("push_align_left", FULL)
    assert actions == ["push left"] * 4 + ["align left"] * 4
    assert secondary[1] == "gripper_close" and secondary[0] == secondary[3] == "move_robot"
    # goal.position = pushed block, goal.position_target = the block it ends up beside
    assert np.allclose(xy, [100.0, 50.0]) and np.allclose(xy2, [200.0, 60.0])


def test_skipped_push_labels_the_approach_as_align():
    actions, _s, _xy, _xy2 = _goals("push_align_front", NO_PUSH)
    assert actions == ["align front"] * 4


def test_retry_within_one_action_labels_each_attempt():
    actions, _s, _xy, _xy2 = _goals("push_align_back", FULL + ["push_align_approach_traj"] + FULL[2:])
    assert actions == ["push back"] * 4 + ["align back"] * 4 + ["push back"] * 3 + ["align back"] * 4


def test_live_label_without_look_ahead_and_arg_count_guard():
    assert build_action_goal_str("push_align_right", "push_traj", ARGS)[:1] == ("push right",)
    assert build_action_goal_str("push_align_right", "align_approach_traj", ARGS)[0] == "align right"
    # args of another action (desynced columns): unlabelled
    assert build_action_goal_str("push_align_right", "push_traj", ["robot", "block_a", "o5"])[0] == ""
