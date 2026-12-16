"""Per-frame pose for link-mounted cameras (the gripper camera).

A camera-less source (vecgen records parquet only) has no observation.camera_pose for the gripper
camera, so the patch pass rebuilds it from the recorded mount link pose and the camera's fixed
cfg.offset. render.py launches Isaac at import, so the helpers are exec'd out of its AST. The
camera-convention converter is Isaac Lab 3's own (xyzw): the reference poses below are built the
way Isaac Lab 3 places the camera, so the xyzw cfg -> wxyz dataset boundary is what is checked.
"""

from __future__ import annotations

import ast
import typing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch

from toyblocks.domain_randomization.camera import _quat_mul

lab_math = pytest.importorskip("isaaclab.utils.math")

RENDER = Path(__file__).resolve().parents[2] / "scripts" / "render" / "render.py"
WANT = ("_quat_rotate_wxyz", "_cam_conv_wxyz", "_compose_link_cam_pose", "_link_cam_mounts",
        "_link_cam_base_rows", "_patched_cam_pose")
PRIM = "{ENV_REGEX_NS}/Robot/panda/robotiq_arg2f_base_link/GripperCamera"
OFF_POS = (0.03915, 0.0, 0.077545)
OFF_ROT_XYZW = (0.701560, -0.088392, -0.088392, 0.701560)   # franka gripper cfg, read as xyzw
# render.py's annotations are evaluated when its defs are exec'd
TYPING = {n: getattr(typing, n) for n in ("Any", "Callable", "Dict", "List", "Optional", "Tuple")}


def _load() -> dict[str, Any]:
    tree = ast.parse(RENDER.read_text(encoding="utf-8"))
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in WANT]
    assert {d.name for d in defs} == set(WANT), f"missing: {set(WANT) - {d.name for d in defs}}"
    ns: dict[str, Any] = {"np": np, "torch": torch, "_quat_mul": _quat_mul, **TYPING}
    exec(compile(ast.Module(body=defs, type_ignores=[]), "render.py", "exec"), ns)
    return ns


R = _load()


def _gripper_cam(prim: str = PRIM, rot: tuple[float, ...] = OFF_ROT_XYZW) -> SimpleNamespace:
    return SimpleNamespace(cfg=SimpleNamespace(
        prim_path=prim, offset=SimpleNamespace(pos=OFF_POS, rot=rot, convention="ros")))


def _link_rows(t: int, seed: int = 0) -> np.ndarray:
    """(T,7) base-frame link poses, xyz + wxyz, as the recorder writes robot.poses.<link>."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(t, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return np.concatenate([rng.uniform(-0.5, 0.5, size=(t, 3)), q], axis=1).astype(np.float32)


def _same_rotation(a: np.ndarray, b: np.ndarray, atol: float = 1e-5) -> bool:
    """q and -q are one rotation."""
    s = np.sign((a * b).sum(-1, keepdims=True))
    return bool(np.allclose(a * s, b, atol=atol))


def test_mount_link_is_the_camera_prims_parent() -> None:
    mounts = R["_link_cam_mounts"]({"camera:gripper_camera": _gripper_cam()})
    assert list(mounts) == ["gripper_camera"]
    link, pos, _rot = mounts["gripper_camera"]
    assert link == "robotiq_arg2f_base_link"
    np.testing.assert_allclose(pos, OFF_POS)


def test_mount_rotation_reads_the_isaac6_cfg_as_xyzw() -> None:
    """Isaac Lab 3 converts cfg.offset.rot as xyzw; the mount must be that rotation, in wxyz."""
    _link, _pos, rot = R["_link_cam_mounts"]({"camera:gripper_camera": _gripper_cam()})[
        "gripper_camera"]
    ref = lab_math.convert_camera_frame_orientation_convention(
        torch.tensor([OFF_ROT_XYZW]), origin="ros", target="world")[0].numpy()
    assert _same_rotation(rot.reshape(1, 4), ref[[3, 0, 1, 2]].reshape(1, 4))


def test_sensors_without_a_mount_link_or_offset_are_skipped() -> None:
    cams = {"camera:a": _gripper_cam(prim="/Cam"),
            "camera:b": SimpleNamespace(cfg=SimpleNamespace(prim_path=PRIM, offset=None))}
    assert R["_link_cam_mounts"](cams) == {}


def test_base_rows_match_how_isaac_lab_places_the_camera() -> None:
    """camera = link (x) offset, with the offset spawned in opengl and read back in world."""
    rows = _link_rows(6)
    _link, pos, rot = R["_link_cam_mounts"]({"camera:gripper_camera": _gripper_cam()})[
        "gripper_camera"]
    got = R["_link_cam_base_rows"](rows, pos, rot)

    t = len(rows)
    link_q_xyzw = torch.as_tensor(rows[:, [4, 5, 6, 3]], dtype=torch.float32)
    q_gl = lab_math.convert_camera_frame_orientation_convention(
        torch.tensor([OFF_ROT_XYZW]), origin="ros", target="opengl").expand(t, 4)
    p_ref, q_ref_gl = lab_math.combine_frame_transforms(
        torch.as_tensor(rows[:, :3]), link_q_xyzw,
        torch.tensor([OFF_POS], dtype=torch.float32).expand(t, 3), q_gl)
    q_ref = lab_math.convert_camera_frame_orientation_convention(
        q_ref_gl, origin="opengl", target="world").numpy()[:, [3, 0, 1, 2]]
    assert got.shape == (t, 7) and got.dtype == np.float32
    np.testing.assert_allclose(got[:, :3], p_ref.numpy(), atol=1e-5)
    assert _same_rotation(got[:, 3:], q_ref)


def test_patched_pose_is_per_frame_without_a_delta() -> None:
    rows = _link_rows(5, seed=1)
    _link, pos, rot = R["_link_cam_mounts"]({"camera:gripper_camera": _gripper_cam()})[
        "gripper_camera"]
    base = R["_link_cam_base_rows"](rows, pos, rot)
    col = R["_patched_cam_pose"](None, "observation.camera_pose.camera:gripper_camera", 0, {},
                                 pa.list_(pa.float32()), n_rows=len(rows), base_rows=base)
    out = np.asarray(col.to_pylist(), dtype=np.float32)
    np.testing.assert_allclose(out, base)
    assert np.abs(out[1:, :3] - out[:1, :3]).max() > 1e-3, "a link camera moves with the link"


def test_patched_pose_composes_the_episode_delta_onto_every_frame() -> None:
    rows = _link_rows(4, seed=2)
    _link, pos, rot = R["_link_cam_mounts"]({"camera:gripper_camera": _gripper_cam()})[
        "gripper_camera"]
    base = R["_link_cam_base_rows"](rows, pos, rot)
    spec = {"conv": "ros", "q_base": [OFF_ROT_XYZW[3], *OFF_ROT_XYZW[:3]],
            "per_ep": {7: {"dpos": [0.01, -0.02, 0.005], "dq": [0.9998477, 0.0, 0.0174524, 0.0]}}}
    delta = {"camera:gripper_camera": spec}
    col = R["_patched_cam_pose"](None, "observation.camera_pose.camera:gripper_camera", 7, delta,
                                 pa.list_(pa.float32()), n_rows=len(rows), base_rows=base)
    want = R["_compose_link_cam_pose"](base, spec["per_ep"][7]["dpos"], spec["per_ep"][7]["dq"],
                                       spec["q_base"], "ros")
    np.testing.assert_allclose(np.asarray(col.to_pylist(), dtype=np.float32), want, atol=1e-6)
    other = R["_patched_cam_pose"](None, "observation.camera_pose.camera:gripper_camera", 8, delta,
                                   pa.list_(pa.float32()), n_rows=len(rows), base_rows=base)
    np.testing.assert_allclose(np.asarray(other.to_pylist(), dtype=np.float32), base)
