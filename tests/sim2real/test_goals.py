"""Goal points, prompts and target crops on the client (``client.goals``)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rcs")

from toyblocks.serving.sim2real.client import goals as gu  # noqa: E402
from toyblocks.serving.sim2real.config.client import InferenceConfig  # noqa: E402
from toyblocks.serving.target_heatmap import build_target_heatmap  # noqa: E402

ZED = (1280.0, 720.0)


def test_rescaling_to_policy_space_and_back_round_trips() -> None:
    u, v = gu.rescale_point_to_policy_space(640.0, 360.0, *ZED)
    assert (u, v) == (320.0, 180.0)
    assert gu.rescale_point_from_policy_space(u, v, *ZED) == (640.0, 360.0)


def test_policy_space_uv() -> None:
    assert gu.policy_space_uv(None, ZED) is None
    assert gu.policy_space_uv(("front_rgb", 128.0, 72.0), ZED) == (64.0, 36.0)
    # Without a frame size the point is taken as already in policy space.
    assert gu.policy_space_uv(("front_rgb", 128.0, 72.0), None) == (128.0, 72.0)


def test_src_frame_size_comes_from_the_point_camera() -> None:
    frames = {"front_rgb": np.zeros((720, 1280, 3), np.uint8)}
    assert gu.src_frame_size_for_point(("front_rgb", 1.0, 2.0), frames) == ZED
    assert gu.src_frame_size_for_point(("gripper_rgb", 1.0, 2.0), frames) is None
    assert gu.src_frame_size_for_point(None, frames) is None


def test_language_goal_formats() -> None:
    assert gu.format_language_goal(" pick ", "action_only", u=1, v=2) == "pick"
    assert gu.format_language_goal("pick", "action_goal", u=320.4, v=179.6) == "pick 320,180"
    assert gu.format_language_goal("pick", "action_goal") == "pick"
    with pytest.raises(ValueError, match="point_goal_format"):
        gu.format_language_goal("pick", "pixel")


def test_instruction_from_goal_appends_the_policy_space_point() -> None:
    point = ("front_rgb", 640.0, 360.0)
    goal_cfg = InferenceConfig(point_goal_format="action_goal")
    assert gu.instruction_from_goal(goal_cfg, "pick", point, src_frame_size=ZED) == "pick 320,180"
    only_cfg = InferenceConfig(point_goal_format="action_only")
    assert gu.instruction_from_goal(only_cfg, "pick", point, src_frame_size=ZED) == "pick"
    assert gu.instruction_from_goal(goal_cfg, "pick", None) == "pick"


def test_goal_actions() -> None:
    assert gu.is_valid_goal_action(" Pick ")
    assert not gu.is_valid_goal_action("jump")
    assert gu.action_requires_point("pick")
    assert not gu.action_requires_point("done")
    buttons = gu.goal_action_buttons()
    assert {b["action"] for b in buttons} == gu.ALLOWED_GOAL_ACTIONS
    assert buttons[0] == {"action": "pick", "requires_point": True}


def test_client_preview_and_server_heatmap_agree() -> None:
    """The client sends the policy-space point; the server's heatmap must match the GUI preview."""
    point = ("front_rgb", 900.0, 200.0)
    spec = gu.target_heatmap_spec_from_point(point, ZED)
    np.testing.assert_allclose(spec, (450.0, 100.0))
    preview = gu.target_heatmap_from_point(point, ZED)
    server = build_target_heatmap(np.asarray(spec).reshape(2), img_size=gu.POLICY_IMG_SIZE)
    np.testing.assert_array_equal(preview, server)


def test_no_point_no_heatmap() -> None:
    assert gu.target_heatmap_spec_from_point(None, ZED) is None
    assert gu.target_heatmap_from_point(None, ZED) is None


# --- target front crop ---------------------------------------------------------


def _gradient(height: int, width: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    return np.stack([xx % 256, yy % 256, (xx + yy) % 256], axis=-1).astype(np.uint8)


@pytest.mark.parametrize(
    ("cx", "cy", "bottom_pct"), [(320, 180, 50), (5, 5, 25), (635, 355, 0), (100, 300, 99)]
)
def test_crop_matches_the_sim_eval_crop(cx: float, cy: float, bottom_pct: int) -> None:
    """``goals.crop_centered`` and ``maniflow_serving_utils.crop_centered_on_target``
    are both ports of hvla's training crop; they must stay identical."""
    pytest.importorskip("torch")
    from toyblocks.serving.maniflow_serving_utils import crop_centered_on_target

    img = _gradient(360, 640)
    np.testing.assert_array_equal(
        gu.crop_centered(img, cx, cy, size=224, bottom_pct=bottom_pct),
        crop_centered_on_target(img, cx, cy, size=224, bottom_pct=bottom_pct),
    )


def test_crop_places_the_target_by_bottom_share() -> None:
    img = np.zeros((360, 640), np.uint8)
    img[180, 320] = 255
    crop = gu.crop_centered(img, 320, 180, size=100, bottom_pct=25)
    # 75% of the crop above the target, centered horizontally.
    assert np.argwhere(crop == 255).tolist() == [[75, 50]]


def test_target_front_crop_rescales_the_zed_frame_to_policy_space() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[300:420, 580:700] = 255  # a block around (640, 360) in ZED pixels
    crop = gu.target_front_crop_from_point(
        frame, ("front_rgb", 640.0, 360.0), bottom_pct=50, size=224
    )
    assert crop.shape == (224, 224, 3)
    # In 640x360 the 120 px block is 60 px wide and lands in the crop's center.
    ys, xs = np.nonzero(crop[..., 0])
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (82, 141, 82, 141)


def test_target_front_crop_without_frame_or_point_is_black() -> None:
    assert not gu.target_front_crop_from_point(None, ("front_rgb", 1, 1), bottom_pct=50).any()
    frame = np.full((360, 640, 3), 255, np.uint8)
    assert not gu.target_front_crop_from_point(frame, None, bottom_pct=50).any()
