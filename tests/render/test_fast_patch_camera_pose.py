"""fast_patch's camera-pose gate and the camera arguments it forwards to the patch render.

The gate compares each patched episode's observation.camera_pose.* with the row already in the
dataset. It used to ask pandas for the PATCH's camera columns in the DATASET's parquet; a camera
only the patch rendered (left_camera, when the patch dropped --skip_cameras) is then resolved as a
nested field path and raises ArrowInvalid, so every patch was refused unless the check was turned
off. The column names are LeRobot's dotted ones, exactly as the recorder writes them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/render"))
import fast_patch  # noqa: E402

FRONT = "observation.camera_pose.camera:front_camera"
GRIPPER = "observation.camera_pose.camera:gripper_camera"
LEFT = "observation.camera_pose.camera:left_camera"
PROBLEM, SPLIT = "problem_a", "blocks_success"
POSE = [0.5, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0]


def _parquet(split_dir: Path, episodes: dict[int, dict[str, list[float]]], frames: int = 3) -> Path:
    """One data file: `frames` rows per episode, each camera's pose constant over the episode."""
    rows: dict[str, list] = {"episode_index": [], "frame_index": []}
    for ep, poses in episodes.items():
        for t in range(frames):
            rows["episode_index"].append(ep)
            rows["frame_index"].append(t)
            for col, pose in poses.items():
                rows.setdefault(col, []).append(pose)
    f = split_dir / "data" / "chunk-000" / "file-000.parquet"
    f.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                k: (
                    pa.array(v, type=pa.list_(pa.float32()))
                    if "camera_pose" in k
                    else pa.array(v, type=pa.int64())
                )
                for k, v in rows.items()
            }
        ),
        f,
    )
    return f


def _target(root: Path, poses: dict[str, list[float]], n_eps: int = 3) -> Path:
    return _parquet(root / PROBLEM / SPLIT, {ep: poses for ep in range(n_eps)})


def _patch(root: Path, src_episode: int, poses: dict[str, list[float]]) -> None:
    """A patch render: its episode 0 is the dataset's `src_episode`."""
    split_dir = root / PROBLEM / SPLIT
    _parquet(split_dir, {0: poses})
    meta = split_dir / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "render_params.json").write_text(
        json.dumps(
            {"episodes": [{"episode_index": 0, "split": SPLIT, "src_episode_index": src_episode}]}
        )
    )


# ---------------------------------------------------------------- read_parquet_columns


def test_dotted_column_names_are_read_by_their_exact_name(tmp_path: Path) -> None:
    f = _target(tmp_path, {FRONT: POSE, GRIPPER: POSE})
    df = fast_patch.read_parquet_columns(str(f), ["episode_index", FRONT, GRIPPER])
    assert list(df.columns) == ["episode_index", FRONT, GRIPPER]
    assert len(df) == 9
    assert [round(float(x), 6) for x in df[FRONT].iloc[0]] == POSE


def test_a_column_the_file_lacks_is_left_out_not_an_arrow_error(tmp_path: Path) -> None:
    """The regression: pandas raised ArrowInvalid (FieldRef.Nested ... camera:left_camera)."""
    f = _target(tmp_path, {FRONT: POSE})
    df = fast_patch.read_parquet_columns(str(f), ["episode_index", FRONT, LEFT])
    assert list(df.columns) == ["episode_index", FRONT]


# ---------------------------------------------------------------- camera_pose_matches


def test_a_matching_patch_passes(tmp_path: Path) -> None:
    ds, patch = tmp_path / "ds", tmp_path / "patch"
    _target(ds, {FRONT: POSE, GRIPPER: POSE})
    _patch(patch, 1, {FRONT: POSE, GRIPPER: POSE})
    assert fast_patch.camera_pose_matches(str(ds), str(patch)) == []


def test_a_camera_only_the_patch_rendered_is_not_compared(tmp_path: Path) -> None:
    """A patch run without the dataset's --skip_cameras: left_camera exists only in the patch."""
    ds, patch = tmp_path / "ds", tmp_path / "patch"
    _target(ds, {FRONT: POSE, GRIPPER: POSE})
    _patch(patch, 1, {FRONT: POSE, GRIPPER: POSE, LEFT: [9.0] * 7})
    assert fast_patch.camera_pose_matches(str(ds), str(patch)) == []


def test_a_wrong_camera_pose_is_caught(tmp_path: Path) -> None:
    ds, patch = tmp_path / "ds", tmp_path / "patch"
    _target(ds, {FRONT: POSE, GRIPPER: POSE})
    moved = list(POSE)
    moved[0] += 0.02
    _patch(patch, 2, {FRONT: moved, GRIPPER: POSE})
    bad = fast_patch.camera_pose_matches(str(ds), str(patch))
    assert len(bad) == 1 and f"ep2: {FRONT} differs by 0.02" in bad[0], bad


def test_a_dataset_camera_the_patch_did_not_render_is_caught(tmp_path: Path) -> None:
    ds, patch = tmp_path / "ds", tmp_path / "patch"
    _target(ds, {FRONT: POSE, GRIPPER: POSE})
    _patch(patch, 0, {FRONT: POSE})
    bad = fast_patch.camera_pose_matches(str(ds), str(patch))
    assert len(bad) == 1 and "patch has no" in bad[0] and GRIPPER in bad[0], bad


# ---------------------------------------------------------------- patch_camera_args


def test_skip_cameras_and_camera_base_are_forwarded() -> None:
    kw = fast_patch.patch_camera_args({"skip_cameras": ["left_camera"], "camera_base": "scene"})
    assert kw == {"skip_cameras": ("left_camera",), "camera_base": "scene"}


def test_older_render_params_keep_the_render_defaults() -> None:
    assert fast_patch.patch_camera_args({}) == {"skip_cameras": (), "camera_base": None}


def test_forwarded_arguments_reach_the_render_argv() -> None:
    cmd = fast_patch.completion.render_command(
        {"fragment_id": "f", "problems": [PROBLEM], "episode_offset": 0, "max_episodes": 0},
        python="python",
        script="render.py",
        src="/src",
        envs_dir=None,
        out_root="/out",
        flags="/f.yaml",
        n=1,
        num_envs=8,
        assets_paths=[],
        episodes_file="/p.tsv",
        **fast_patch.patch_camera_args({"skip_cameras": ["left_camera"], "camera_base": "scene"}),
    )
    assert cmd[cmd.index("--skip_cameras") + 1] == "left_camera"
    assert cmd[cmd.index("--camera_base") + 1] == "scene"
