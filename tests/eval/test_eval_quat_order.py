"""Eval reads/writes sim quaternions as Isaac Lab 3 xyzw and compares them to wxyz datasets.

Fake envs hand out xyzw root quaternions (``.torch`` like ProxyArray); each test checks
that the code under test converts at the sim boundary, using a quaternion whose xyzw and
wxyz readings differ.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

pytest.importorskip("isaaclab", reason="ll_oracle needs Isaac Lab and cuRobo")

from toyblocks.eval import ll_oracle
from toyblocks.eval import scene_verification as sv
from toyblocks.eval.resets import reset_from_dataset
from toyblocks.tamp.blocks.pddl_goal_tensor_conversions import ORI_QUATERNIONS
from toyblocks.utils.episode_queue import EpisodeQueueClient
from toyblocks.utils.tf import local_pose_to_world
from toyblocks.vecgen.math import wxyz_to_xyzw, xyzw_to_wxyz

# a block on its side, yawed 30 deg: no symmetry hides a swapped w
_S, _C = np.sin(np.radians(15.0)), np.cos(np.radians(15.0))
_YAW30 = np.array([_C, 0.0, 0.0, _S])


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


BLOCK_WXYZ: list[float] = _quat_mul_wxyz(_YAW30, np.array(ORI_QUATERNIONS["o5"], dtype=float)).tolist()
BLOCK_XYZW: list[float] = wxyz_to_xyzw(torch.tensor(BLOCK_WXYZ)).tolist()


def _rigid(pos: list[float], quat_xyzw: list[float]) -> SimpleNamespace:
    data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=torch.tensor([pos])),
        root_quat_w=SimpleNamespace(torch=torch.tensor([quat_xyzw])),
    )
    return SimpleNamespace(data=data)


@pytest.mark.parametrize("face", sorted(ORI_QUATERNIONS))
def test_oracle_face_reads_sim_xyzw(face: str, monkeypatch: pytest.MonkeyPatch) -> None:
    q_xyzw = wxyz_to_xyzw(torch.tensor(ORI_QUATERNIONS[face], dtype=torch.float32))
    pose = torch.cat([torch.zeros(3), q_xyzw]).unsqueeze(0)
    monkeypatch.setattr(ll_oracle, "resolve_root_pose_w", lambda env, name: pose)
    oracle = ll_oracle.LLOracle.__new__(ll_oracle.LLOracle)
    oracle._base_env = SimpleNamespace()
    got = oracle._face(0, "block_a")
    expected_wxyz = torch.tensor([ORI_QUATERNIONS[face]])
    got_wxyz = torch.tensor([ORI_QUATERNIONS[got]])
    # faces four yaws apart share a side; the found face must put the same side up
    up = torch.tensor([0.0, 0.0, 1.0])
    assert torch.allclose(_rotate_inv(got_wxyz, up), _rotate_inv(expected_wxyz, up), atol=1e-3)


def _rotate_inv(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The block-frame axis that ``q`` maps onto world ``v``."""
    w, x, y, z = q_wxyz[0].tolist()
    r = torch.tensor([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return r.T @ v


def _queue_client(block_quat_xyzw: list[float]) -> EpisodeQueueClient:
    base_env = SimpleNamespace(
        device="cpu",
        scene=SimpleNamespace(
            env_origins=torch.zeros(1, 3),
            rigid_objects={"block_a": _rigid([0.4, 0.1, 0.02], block_quat_xyzw)},
        ),
    )
    client = EpisodeQueueClient.__new__(EpisodeQueueClient)
    client._base_env = base_env
    client._verify_tolerance = 1e-3
    return client


_SETUP: dict[str, Any] = {
    "episode_id": "ep0",
    "objects": {"block_a": {"position": [0.4, 0.1, 0.02], "quaternion": BLOCK_WXYZ}},
}


def test_queue_verify_quiet_for_placed_block(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="toyblocks.utils.episode_queue"):
        _queue_client(BLOCK_XYZW)._verify_one(0, _SETUP)
    assert "diverged" not in caplog.text


def test_queue_verify_flags_misplaced_block(caplog: pytest.LogCaptureFixture) -> None:
    # a sim quaternion left in wxyz is a different rotation
    with caplog.at_level(logging.WARNING, logger="toyblocks.utils.episode_queue"):
        _queue_client(BLOCK_WXYZ)._verify_one(0, _SETUP)
    assert "diverged" in caplog.text


def test_scene_state_reads_sim_xyzw_as_wxyz() -> None:
    cam_wxyz = _quat_mul_wxyz(_YAW30, np.array([0.5, -0.5, 0.5, -0.5])).tolist()
    camera = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/World/envs/env_0/front", width=8, height=6),
        data=SimpleNamespace(
            intrinsic_matrices=torch.eye(3).unsqueeze(0),
            pos_w=torch.tensor([[1.0, 0.0, 0.5]]),
            quat_w_world=SimpleNamespace(torch=wxyz_to_xyzw(torch.tensor([cam_wxyz]))),
        ),
    )
    base_env = SimpleNamespace(
        cfg=None,
        scene=SimpleNamespace(
            env_origins=torch.zeros(1, 3),
            rigid_objects={
                "workspace_table": _rigid([0.5, 0.0, -0.4], BLOCK_XYZW),
                "block_a": _rigid([0.4, 0.1, 0.02], BLOCK_XYZW),
            },
        ),
        cameras={"front": camera},
    )
    state = sv.read_sim_scene_state(base_env, 0)
    assert np.allclose(state.table_local_quat, BLOCK_WXYZ, atol=1e-6)
    assert np.allclose(state.blocks["block_a"]["quaternion"], BLOCK_WXYZ, atol=1e-6)
    assert np.allclose(state.cameras["front"]["quat_w_world"], cam_wxyz, atol=1e-6)

    spec = sv.DatasetSceneSpec(
        dataset_path="ds", episode_index=0,
        blocks={"block_a": {"position": [0.4, 0.1, 0.02], "quaternion": BLOCK_WXYZ}},
    )
    report = sv.SceneMismatchReport(dataset_path="ds", episode_index=0)
    sv._compare_block_poses(spec, state, report, block_pos_tol=1e-4, block_quat_tol=1e-4)
    assert report.diffs and all(d.passed for d in report.diffs)


def test_reset_from_dataset_writes_sim_xyzw(tmp_path: Path) -> None:
    pose_local = [0.4, 0.1, 0.02, *BLOCK_WXYZ]
    chunk = tmp_path / "data" / "chunk-000"
    chunk.mkdir(parents=True)
    pq.write_table(pa.table({
        "observation.state.joint_position": [[0.0] * 7],
        "observation.state.gripper_position": [[0.0]],
        "observation.state.object_pose.block_a": [pose_local],
    }), chunk / "file-000.parquet")

    base_yaw_wxyz = np.array([np.cos(np.radians(45.0)), 0.0, 0.0, np.sin(np.radians(45.0))])
    base_root_xyzw = [0.1, -0.2, 0.0, *wxyz_to_xyzw(torch.tensor(base_yaw_wxyz)).tolist()]
    robot = SimpleNamespace(
        data=SimpleNamespace(
            default_joint_pos=SimpleNamespace(torch=torch.zeros(1, 8)),
            joint_pos=SimpleNamespace(torch=torch.zeros(1, 8)),
            root_pose_w=SimpleNamespace(torch=torch.tensor([base_root_xyzw])),
        ),
        write_joint_state_to_sim=lambda *a, **k: None,
        set_joint_position_target=lambda *a, **k: None,
    )
    written: dict[str, torch.Tensor] = {}
    block = SimpleNamespace(
        write_root_pose_to_sim=lambda pose, env_ids: written.__setitem__("pose", pose.clone()),
        write_root_velocity_to_sim=lambda *a, **k: None,
    )
    base_env = SimpleNamespace(
        robot=SimpleNamespace(articulation=robot),
        scene=SimpleNamespace(
            rigid_objects={"block_a": block},
            write_data_to_sim=lambda: None,
            update=lambda dt: None,
        ),
        sim=SimpleNamespace(step=lambda: None),
        physics_dt=0.01,
        refresh_cameras=lambda *a: None,
    )
    reset_from_dataset(str(tmp_path), base_env, torch.device("cpu"))

    expected_world = local_pose_to_world(
        np.array(pose_local), np.array(base_root_xyzw[:3]), base_yaw_wxyz,
    )
    got = written["pose"][0]
    assert torch.allclose(got[:3], torch.tensor(expected_world[:3]), atol=1e-5)
    assert torch.allclose(xyzw_to_wxyz(got[3:7]), torch.tensor(expected_world[3:7]), atol=1e-5)
