"""The patch pass on a two-split problem: camera deltas by render uid, link-camera poses, provenance.

* cam_delta is keyed by render UID, the patched parquet by post-reorder RANK. With blocks_success
  AND blocks_failure present a split's uids are a sparse subset, so a rank lookup composed ANOTHER
  episode's delta into observation.camera_pose.
* A source with no gripper-camera pose but the mount link's poses gains a per-frame column.
* The source's meta/extra and provenance (file checksums, recording sources, git under 'source')
  are carried into the output; the provenance's 'git' stays the render's commit.

render.py launches Isaac at import, so the helpers are exec'd out of its AST onto synthetic
parquet; the camera-convention converter is Isaac Lab 3's own.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import typing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from toyblocks.domain_randomization.camera import _quat_mul

pytest.importorskip("isaaclab.utils.math")

RENDER = Path(__file__).resolve().parents[2] / "scripts" / "render" / "render.py"
FUNCS = ("_quat_rotate_wxyz", "_cam_conv_wxyz", "_compose_link_cam_pose", "_src_episode_index",
         "_read_src_rows", "passthrough_owned_columns", "_src_task_strings", "_src_task_schema",
         "_uid_at_rank", "_patch_data_from_source", "_carry_source_provenance",
         "_passthrough_task_table", "_link_cam_mounts", "_link_cam_base_rows", "_patched_cam_pose")
CONSTS = ("PASSTHROUGH_OWNED_BASE", "PASSTHROUGH_OWNED_TASK_LETTERS")
# render.py's annotations are evaluated when its defs are exec'd
TYPING = {n: getattr(typing, n) for n in ("Any", "Callable", "Dict", "List", "Optional", "Tuple")}
FRONT = "observation.camera_pose.camera:front_camera"
GRIP = "observation.camera_pose.camera:gripper_camera"
LINK = "robotiq_arg2f_base_link"
F32 = pa.list_(pa.float32())
OFF_ROT_XYZW = (0.701560, -0.088392, -0.088392, 0.701560)
FRONT_ROT_XYZW = (-0.317428, 0.844820, -0.403198, 0.151496)
SPLIT_LENGTHS = {"blocks_success": [3, 4, 2], "blocks_failure": [2, 3]}
# render order interleaves the splits: uid 0 = success 0, 1 = failure 0, 2 = success 1, ...
UID_OF_OUT = {"blocks_success": {0: 0, 1: 2, 2: 4}, "blocks_failure": {0: 1, 1: 3}}
SRC_GIT = {"repo_root": "/root/toyblocks", "git_commit": "4ff798ea"}
RENDER_GIT = {"repo_root": "/root/toyblocks", "git_commit": "be30ac18"}


def _load() -> dict[str, Any]:
    tree = ast.parse(RENDER.read_text(encoding="utf-8"))
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in FUNCS)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in CONSTS
                                                  for t in n.targets))]
    got = {n.name for n in keep if isinstance(n, ast.FunctionDef)}
    assert got == set(FUNCS), f"missing: {set(FUNCS) - got}"
    ns: dict[str, Any] = {"np": np, "torch": torch, "os": os, "sys": sys, "Path": Path,
                          "_quat_mul": _quat_mul, **TYPING}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "render.py", "exec"), ns)
    return ns


R = _load()


def _pose(rng: np.random.Generator, n: int) -> list[list[float]]:
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return np.concatenate([rng.uniform(-0.5, 0.5, (n, 3)), q], axis=1).astype(np.float32).tolist()


def _write_split(root: Path, lengths: list[int], cols: dict[str, list[Any]]) -> None:
    ep = np.concatenate([np.full(n, e) for e, n in enumerate(lengths)]).astype(np.int64)
    table = {"episode_index": pa.array(ep), "index": pa.array(np.arange(len(ep), dtype=np.int64)),
             "task_index": pa.array(np.zeros(len(ep), dtype=np.int64))}
    table.update({k: pa.array(v, type=F32) for k, v in cols.items()})
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(table), root / "data" / "chunk-000" / "file-000.parquet")
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_tasks": 1}))
    pq.write_table(pa.table({"task_index": pa.array([0], type=pa.int64()),
                             "__index_level_0__": ["stack ['block_a', 'block_b']"]}),
                   root / "meta" / "tasks.parquet")


def _src_provenance(split: str) -> dict[str, Any]:
    return {"git": SRC_GIT, "recording_provenance_sources": {"instance_json_ids": [0, 1]},
            "files": [{"dest": "meta/extra/domain.pddl", "source": f"/{split}/domain.pddl",
                       "sha256": split}]}


def _problem(tmp: Path, with_link: bool, render_provenance: bool = True) -> dict[str, Any]:
    """Source + rendered output for one problem with both splits."""
    rng = np.random.default_rng(0)
    sources = []
    for split, lengths in SPLIT_LENGTHS.items():
        n = sum(lengths)
        src = tmp / "src" / split
        cols = {FRONT: _pose(rng, n)}
        if with_link:
            cols[f"robot.poses.{LINK}"] = _pose(rng, n)
        _write_split(src, lengths, cols)
        (src / "meta" / "extra").mkdir()
        (src / "meta" / "extra" / "domain.pddl").write_text(f"(define (domain {split}))")
        (src / "meta" / "provenance.json").write_text(json.dumps(_src_provenance(split)))
        sources.append((str(src), split == "blocks_success"))
        # the recorder's own output: its front pose is wrong and it has no gripper pose
        _write_split(tmp / "out" / split, lengths, {FRONT: [[0.0] * 7] * n})
        if render_provenance:
            (tmp / "out" / split / "meta" / "provenance.json").write_text(json.dumps(
                {"git": RENDER_GIT, "recording_provenance_sources": {}, "files": []}))
    return {"sources": sources, "out_dir": str(tmp / "out")}


def _records() -> list[dict[str, Any]]:
    return [{"split": s, "episode_index": r, "src_episode_index": r}
            for s, lengths in SPLIT_LENGTHS.items() for r in range(len(lengths))]


def _delta(dx: float) -> dict[str, list[float]]:
    return {"dpos": [dx, 0.0, 0.0], "dq": [1.0, 0.0, 0.0, 0.0]}


def _wxyz(xyzw: tuple[float, ...]) -> list[float]:
    return [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]


CAM_DELTA = {
    "camera:front_camera": {"conv": "ros", "q_base": _wxyz(FRONT_ROT_XYZW),
                            "per_ep": {1: _delta(0.01), 2: _delta(0.02), 4: _delta(0.04)}},
    "camera:gripper_camera": {"conv": "ros", "q_base": _wxyz(OFF_ROT_XYZW),
                              "per_ep": {2: _delta(0.03)}},
}


def _mounts() -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
    cam = SimpleNamespace(cfg=SimpleNamespace(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/panda/{LINK}/GripperCamera",
        offset=SimpleNamespace(pos=(0.03915, 0.0, 0.077545), rot=OFF_ROT_XYZW, convention="ros")))
    return R["_link_cam_mounts"]({"camera:gripper_camera": cam})


def _episode(root: Path, split: str, rank: int, col: str) -> np.ndarray:
    t = pq.read_table(root / split / "data" / "chunk-000" / "file-000.parquet")
    ep = np.asarray(t.column("episode_index").to_pylist())
    return np.asarray(t.column(col).to_pylist(), dtype=np.float32)[ep == rank]


def _composed(rows: np.ndarray, cam: str, uid: int) -> np.ndarray:
    spec = CAM_DELTA[cam]
    d = spec["per_ep"].get(uid)
    if d is None:
        return rows
    return R["_compose_link_cam_pose"](rows, d["dpos"], d["dq"], spec["q_base"], spec["conv"])


@pytest.fixture
def patched(tmp_path: Path) -> tuple[Path, Path]:
    job = _problem(tmp_path, with_link=True)
    R["_patch_data_from_source"](job["out_dir"], job, _records(), cam_delta=CAM_DELTA,
                                 verbose=False, uid_of_out=UID_OF_OUT, link_mounts=_mounts())
    return tmp_path / "src", tmp_path / "out"


def test_uid_at_rank_inverts_the_reorder() -> None:
    """finalize() sorts a split by uid and renumbers it; sorted(uids)[rank] undoes that."""
    for split, uid_of_out in UID_OF_OUT.items():
        order = sorted(uid_of_out, key=lambda o: uid_of_out[o])
        rank_of_old = {o: r for r, o in enumerate(order)}
        rank_to_uid = sorted(uid_of_out.values())
        for old, uid in uid_of_out.items():
            assert R["_uid_at_rank"](rank_to_uid, rank_of_old[old]) == uid, (split, old)
    assert R["_uid_at_rank"]([], 5) == 5, "no map -> identity"


@pytest.mark.parametrize("split", sorted(SPLIT_LENGTHS))
def test_front_pose_takes_its_own_episodes_delta(patched: tuple[Path, Path], split: str) -> None:
    src, out = patched
    for rank, uid in enumerate(sorted(UID_OF_OUT[split].values())):
        want = _composed(_episode(src, split, rank, FRONT), "camera:front_camera", uid)
        np.testing.assert_allclose(_episode(out, split, rank, FRONT), want, atol=1e-6)
        if CAM_DELTA["camera:front_camera"]["per_ep"].get(rank) != \
                CAM_DELTA["camera:front_camera"]["per_ep"].get(uid):
            stale = _composed(_episode(src, split, rank, FRONT), "camera:front_camera", rank)
            assert not np.allclose(_episode(out, split, rank, FRONT), stale, atol=1e-6), \
                "the rank-keyed lookup would have written another episode's camera"


@pytest.mark.parametrize("split", sorted(SPLIT_LENGTHS))
def test_gripper_pose_is_rebuilt_per_frame_from_the_link(patched: tuple[Path, Path],
                                                         split: str) -> None:
    src, out = patched
    _link, pos, rot = _mounts()["gripper_camera"]
    for rank, uid in enumerate(sorted(UID_OF_OUT[split].values())):
        base = R["_link_cam_base_rows"](_episode(src, split, rank, f"robot.poses.{LINK}"),
                                        pos, rot)
        want = _composed(base, "camera:gripper_camera", uid)
        got = _episode(out, split, rank, GRIP)
        np.testing.assert_allclose(got, want, atol=1e-6)
        assert np.abs(got[1:, :3] - got[:1, :3]).max() > 1e-4


def test_no_gripper_pose_without_the_link_poses(tmp_path: Path) -> None:
    job = _problem(tmp_path, with_link=False)
    R["_patch_data_from_source"](job["out_dir"], job, _records(), cam_delta=CAM_DELTA,
                                 verbose=False, uid_of_out=UID_OF_OUT, link_mounts=_mounts())
    names = pq.ParquetFile(tmp_path / "out" / "blocks_success" / "data" / "chunk-000" /
                           "file-000.parquet").schema_arrow.names
    assert GRIP not in names and FRONT in names


@pytest.mark.parametrize("split", sorted(SPLIT_LENGTHS))
def test_task_definition_and_checksums_are_carried(patched: tuple[Path, Path],
                                                   split: str) -> None:
    src, out = patched
    rel = "extra/domain.pddl"
    assert (out / split / "meta" / rel).read_text() == (src / split / "meta" / rel).read_text()
    prov = json.loads((out / split / "meta" / "provenance.json").read_text())
    want = _src_provenance(split)
    assert prov["files"] == want["files"]
    assert prov["recording_provenance_sources"] == want["recording_provenance_sources"]
    assert prov["git"] == RENDER_GIT, "merge stamps this commit on the merged dataset"
    assert prov["source"] == {"dataset": str(src / split), "git": SRC_GIT}


def test_provenance_without_a_render_git_does_not_claim_the_sources(tmp_path: Path) -> None:
    job = _problem(tmp_path, with_link=False, render_provenance=False)
    R["_patch_data_from_source"](job["out_dir"], job, _records(), cam_delta=CAM_DELTA,
                                 verbose=False, uid_of_out=UID_OF_OUT, link_mounts=_mounts())
    prov = json.loads((tmp_path / "out" / "blocks_success" / "meta" / "provenance.json")
                      .read_text())
    assert prov["git"] == {} and prov["source"]["git"] == SRC_GIT


def test_provenance_carry_is_idempotent(patched: tuple[Path, Path]) -> None:
    src, out = patched
    meta = out / "blocks_success" / "meta"
    first = (meta / "provenance.json").read_text()
    R["_carry_source_provenance"](str(src / "blocks_success"), str(meta))
    assert (meta / "provenance.json").read_text() == first
