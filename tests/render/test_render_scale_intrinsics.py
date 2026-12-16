"""--render_scale: the source's recorded intrinsics are rescaled to the size the camera renders at.

Without it, _override_cameras and --camera_base data apply a 640-px K to a 1920-px camera and
widen its view (gripper 88 -> 142 deg at 3x). Loaded from source: render.py launches Isaac at
import time.
"""

import ast
from pathlib import Path
from typing import Any

import numpy as np

RENDER = Path(__file__).resolve().parents[2] / "scripts" / "render" / "render.py"


def _rescale():
    tree = ast.parse(RENDER.read_text())
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name == "_rescale_recorded_K")
             or (isinstance(n, ast.ImportFrom) and n.module == "typing")]
    ns: dict[str, Any] = {"np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "render.py", "exec"), ns)
    return ns["_rescale_recorded_K"]


def _K(fx: float, cx: float, cy: float, t: int = 2) -> np.ndarray:
    return np.tile(np.array([fx, 0, cx, 0, fx, cy, 0, 0, 1], np.float32), (t, 1))


def test_recorded_K_follows_the_render_size() -> None:
    rescale = _rescale()
    eps = [{"cam_K": {"camera:gripper_camera": _K(333.3, 320, 180),
                      "camera:front_camera": _K(1179.2, 960, 540),       # already at 1920
                      "camera:left_camera": _K(400, 320, 180)}},          # not rendered
           {"cam_K": {"camera:gripper_camera": _K(666.6, 640, 360)}},     # source at 2x
           {"cam_K": {}}]
    done = rescale(eps, {"camera:gripper_camera": 1920, "camera:front_camera": 1920})
    assert done == ["camera:gripper_camera"]
    g = eps[0]["cam_K"]["camera:gripper_camera"]
    np.testing.assert_allclose(g[0], [999.9, 0, 960, 0, 999.9, 540, 0, 0, 1], rtol=1e-5)
    assert g.shape == (2, 9)
    np.testing.assert_allclose(eps[1]["cam_K"]["camera:gripper_camera"][0],
                               [999.9, 0, 960, 0, 999.9, 540, 0, 0, 1], rtol=1e-5)
    np.testing.assert_array_equal(eps[0]["cam_K"]["camera:front_camera"], _K(1179.2, 960, 540))
    np.testing.assert_array_equal(eps[0]["cam_K"]["camera:left_camera"], _K(400, 320, 180))
    fov = np.degrees(2 * np.arctan(960 / g[0, 0]))
    assert abs(fov - np.degrees(2 * np.arctan(320 / 333.3))) < 1e-3   # 87.7 deg, unchanged


def test_without_render_scale_only_a_real_size_change_is_rescaled() -> None:
    rescale = _rescale()
    calibrated = _K(330.0, 315, 178)               # a real calibration: cx a little off-centre
    scaled_source = _K(999.9, 960, 540)            # a --render_scale 3 output, now the source
    eps = [{"cam_K": {"camera:front_camera": calibrated.copy(),
                      "camera:gripper_camera": scaled_source.copy()}}]
    done = rescale(eps, {"camera:front_camera": 640, "camera:gripper_camera": 640}, min_change=0.2)
    assert done == ["camera:gripper_camera"]
    np.testing.assert_array_equal(eps[0]["cam_K"]["camera:front_camera"], calibrated)
    np.testing.assert_allclose(eps[0]["cam_K"]["camera:gripper_camera"][0],
                               [333.3, 0, 320, 0, 333.3, 180, 0, 0, 1], rtol=1e-5)
