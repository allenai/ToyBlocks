"""The shared ManiFlow target heatmap (``toyblocks.serving.target_heatmap``)."""

from __future__ import annotations

import numpy as np
import pytest

from toyblocks.serving.target_heatmap import (
    DEFAULT_TARGET_SIGMA,
    POLICY_GOAL_HEIGHT,
    POLICY_GOAL_WIDTH,
    build_target_heatmap,
)

IMG_SIZE = 224


def _peak(heatmap: np.ndarray) -> tuple[int, int]:
    y, x = np.unravel_index(int(np.argmax(heatmap[0])), heatmap[0].shape)
    return int(x), int(y)


def test_shape_dtype_and_identical_channels() -> None:
    heatmap = build_target_heatmap((320.0, 180.0), img_size=IMG_SIZE)
    assert heatmap.shape == (3, IMG_SIZE, IMG_SIZE)
    assert heatmap.dtype == np.float32
    np.testing.assert_array_equal(heatmap[0], heatmap[1])
    np.testing.assert_array_equal(heatmap[0], heatmap[2])


@pytest.mark.parametrize(
    ("target_xy", "expected_px"),
    [
        ((0.0, 0.0), (0, 0)),
        ((320.0, 180.0), (112, 112)),
        ((640.0 * 100 / IMG_SIZE, 360.0 * 50 / IMG_SIZE), (100, 50)),
    ],
)
def test_peak_is_the_target_scaled_from_policy_goal_space(
    target_xy: tuple[float, float], expected_px: tuple[int, int]
) -> None:
    heatmap = build_target_heatmap(target_xy, img_size=IMG_SIZE)
    assert _peak(heatmap) == expected_px
    assert heatmap[0][expected_px[1], expected_px[0]] == pytest.approx(1.0)


def test_policy_goal_space_is_640x360() -> None:
    # Training gives goal points in this camera space; the client and both servers rely on it.
    assert (POLICY_GOAL_WIDTH, POLICY_GOAL_HEIGHT) == (640, 360)


def test_sigma_is_in_14_patch_units_of_the_image() -> None:
    heatmap = build_target_heatmap((320.0, 180.0), img_size=IMG_SIZE, target_sigma=0.8)
    sigma_px = 0.8 * IMG_SIZE / 14.0  # 12.8 px
    # One sigma away the Gaussian is exp(-1/2); 12.8 px is not a whole pixel, so
    # compare against the exact value at a whole-pixel offset.
    offset = 13
    assert heatmap[0][112, 112 + offset] == pytest.approx(
        np.exp(-(offset**2) / (2 * sigma_px**2)), rel=1e-5
    )


def test_default_sigma_matches_training() -> None:
    assert DEFAULT_TARGET_SIGMA == 0.8
    np.testing.assert_array_equal(
        build_target_heatmap((100.0, 200.0), img_size=IMG_SIZE),
        build_target_heatmap((100.0, 200.0), img_size=IMG_SIZE, target_sigma=0.8),
    )


def test_custom_camera_space() -> None:
    heatmap = build_target_heatmap(
        (50.0, 25.0), img_size=IMG_SIZE, orig_cam_w=100.0, orig_cam_h=50.0
    )
    assert _peak(heatmap) == (112, 112)


@pytest.mark.parametrize("target_xy", [(np.nan, 10.0), (10.0, np.nan), (np.nan, np.nan)])
def test_nan_target_gives_an_empty_heatmap(target_xy: tuple[float, float]) -> None:
    heatmap = build_target_heatmap(target_xy, img_size=IMG_SIZE)
    assert heatmap.shape == (3, IMG_SIZE, IMG_SIZE)
    assert not heatmap.any()


def test_img_size_follows_the_encoder() -> None:
    heatmap = build_target_heatmap((320.0, 180.0), img_size=112)
    assert heatmap.shape == (3, 112, 112)
    assert _peak(heatmap) == (56, 56)


def test_sim_eval_server_builds_the_same_heatmap() -> None:
    from toyblocks.serving.maniflow_serving_utils import MANIFLOW_IMAGE_SIZE, _build_heatmap

    xy = np.array([400.0, 90.0])
    np.testing.assert_array_equal(
        _build_heatmap(xy, 640.0, 360.0, 0.8),
        build_target_heatmap(xy, img_size=MANIFLOW_IMAGE_SIZE, target_sigma=0.8),
    )
