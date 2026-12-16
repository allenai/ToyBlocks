"""Unset --control_mode follows the replayed dataset or the served checkpoint's gripper action."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from toyblocks.eval.pd_mode_controller import resolve_control_mode

POSITION, BINARY = "arm_joint_gripper_position", "arm_joint_gripper_binary"


def _dataset(root: Path, gripper_raw: bool) -> str:
    features = {"action.joint_position": {}, "action.gripper_position": {}}
    if gripper_raw:
        features["action.gripper_raw"] = {}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"features": features}))
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"")
    return str(root)


def _args(**kw: object) -> SimpleNamespace:
    base = {"control_mode": None, "replay": False, "dataset_path": None, "obs_transform": None}
    return SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize(("gripper_raw", "want"), [(True, POSITION), (False, BINARY)])
def test_replay_follows_the_dataset(tmp_path: Path, gripper_raw: bool, want: str) -> None:
    args = _args(replay=True, dataset_path=_dataset(tmp_path, gripper_raw))
    resolve_control_mode(args, None)
    assert args.control_mode == want


def test_position_replay_of_a_dataset_without_gripper_raw_is_refused(tmp_path: Path) -> None:
    args = _args(replay=True, control_mode=POSITION, dataset_path=_dataset(tmp_path, False))
    with pytest.raises(ValueError, match="gripper_raw"):
        resolve_control_mode(args, None)


@pytest.mark.parametrize(
    ("meta", "transform", "want"),
    [
        ({"gripper_action": "raw"}, "maniflow_blocks_table", POSITION),
        ({"gripper_action": "binary"}, "maniflow_blocks_table", BINARY),
        ({}, "pi05_blocks_table", BINARY),
        ({}, "droid_blocks_table", BINARY),
        ({}, "droid", None),
    ],
)
def test_served_policy_follows_its_gripper_action(meta: dict, transform: str, want: str | None) -> None:
    args = _args(obs_transform=transform)
    resolve_control_mode(args, meta)
    assert args.control_mode == want


@pytest.mark.parametrize("dataset", [False, True])
def test_runs_without_a_policy_keep_the_env_default(tmp_path: Path, dataset: bool) -> None:
    args = _args(dataset_path=_dataset(tmp_path, True) if dataset else None)
    resolve_control_mode(args, None)
    assert args.control_mode is None


@pytest.mark.parametrize(("flags", "want"), [((True, True), POSITION), ((True, False), BINARY)])
def test_a_directory_of_datasets_needs_gripper_raw_in_all(tmp_path: Path, flags: tuple, want: str) -> None:
    for i, raw in enumerate(flags):
        _dataset(tmp_path / f"problem_{i}", raw)
    args = _args(replay=True, dataset_path=str(tmp_path))
    resolve_control_mode(args, None)
    assert args.control_mode == want


def test_position_replay_of_a_directory_missing_gripper_raw_is_refused(tmp_path: Path) -> None:
    _dataset(tmp_path / "new", True)
    _dataset(tmp_path / "old", False)
    args = _args(replay=True, control_mode=POSITION, dataset_path=str(tmp_path))
    with pytest.raises(ValueError, match="gripper_raw"):
        resolve_control_mode(args, None)


def test_an_explicit_mode_is_kept() -> None:
    args = _args(control_mode="arm_relative_joint_target_gripper_binary", obs_transform="maniflow")
    resolve_control_mode(args, {"gripper_action": "raw"})
    assert args.control_mode == "arm_relative_joint_target_gripper_binary"
