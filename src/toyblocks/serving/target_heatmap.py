"""The ManiFlow target heatmap: one Gaussian around the goal point.

Shared by the sim eval server (``maniflow_serving_utils``), the sim2real robot
client (``sim2real.client.goals``) and the sim2real policy server
(``sim2real.servers.maniflow``), so all three feed the policy the same
heatmap. numpy only: the sim2real server imports it without rcs.
"""

from __future__ import annotations

import numpy as np

# The camera space goal points are given in during training: 640x360 pixels.
POLICY_GOAL_WIDTH = 640
POLICY_GOAL_HEIGHT = 360

# Gaussian sigma in 14-patch units on the model's input grid
# (sigma_px = sigma * img_size / 14). Matches training checkpoints (e.g. sigma0.8).
DEFAULT_TARGET_SIGMA = 0.8

_HEATMAP_GRIDS: dict[int, np.ndarray] = {}


def _heatmap_grid(img_size: int) -> np.ndarray:
    """``np.mgrid[0:img_size, 0:img_size]`` as float32, built once per size (read-only)."""
    if img_size not in _HEATMAP_GRIDS:
        grid = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
        grid.setflags(write=False)
        _HEATMAP_GRIDS[img_size] = grid
    return _HEATMAP_GRIDS[img_size]


def build_target_heatmap(
    target_xy: np.ndarray | tuple[float, float],
    *,
    img_size: int,
    target_sigma: float = DEFAULT_TARGET_SIGMA,
    orig_cam_w: float = POLICY_GOAL_WIDTH,
    orig_cam_h: float = POLICY_GOAL_HEIGHT,
) -> np.ndarray:
    """Build a float32 (3, img_size, img_size) Gaussian heatmap around ``target_xy``.

    ``target_xy`` is in pixels of an ``orig_cam_w`` x ``orig_cam_h`` camera. A NaN
    coordinate (no target) gives an all-zero heatmap.
    """
    heatmap = np.zeros((img_size, img_size), dtype=np.float32)
    x, y = float(target_xy[0]), float(target_xy[1])
    if not (np.isnan(x) or np.isnan(y)):
        x = x * img_size / orig_cam_w
        y = y * img_size / orig_cam_h
        sigma_px = target_sigma * (img_size / 14.0)
        yy, xx = _heatmap_grid(img_size)
        heatmap = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma_px**2)).astype(np.float32)
    return np.stack([heatmap, heatmap, heatmap], axis=0)
