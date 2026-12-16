"""reorder_split_episodes: a sorted-wave render is put back into source episode order.

Builds a split shaped like the recorder's output (data/, meta/episodes/, one video file per episode
per feature), renumbers it, and checks every place an episode index lives: data rows and their
global index, the episode table's frame ranges and data/video pointers, and the video file names.
"""

from __future__ import annotations

import ast
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

RENDER = Path(__file__).resolve().parents[2] / "scripts" / "render" / "render.py"
FEATS = ("observation.images.camera:front_camera", "observation.depth.camera:front_camera")


def _load() -> Any:
    tree = ast.parse(RENDER.read_text())
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name == "reorder_split_episodes")
        or (isinstance(n, ast.ImportFrom) and n.module == "typing")
    ]
    ns: dict[str, Any] = {"np": np, "shutil": shutil, "Path": Path}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "render.py", "exec"), ns)
    return ns["reorder_split_episodes"]


reorder_split_episodes = _load()


def _make_split(root: Path, lengths: list[int], rows_per_file: int) -> None:
    """Episode e has `lengths[e]` frames whose payload column is 1000 * e + frame."""
    ep = np.concatenate([np.full(n, e) for e, n in enumerate(lengths)])
    fr = np.concatenate([np.arange(n) for n in lengths])
    data = pa.table(
        {
            "payload": (1000 * ep + fr).astype(np.int64),
            "frame_index": fr.astype(np.int64),
            "episode_index": ep.astype(np.int64),
            "index": np.arange(len(ep), dtype=np.int64),
        }
    )
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    file_of, cur, f = [], 0, 0
    for n in lengths:  # whole episodes per file, as the recorder writes them
        if cur and cur + n > rows_per_file:
            f, cur = f + 1, 0
        file_of.append(f)
        cur += n
    for j in range(f + 1):
        sel = [e for e in range(len(lengths)) if file_of[e] == j]
        lo, hi = int(starts[sel[0]]), int(starts[sel[-1]] + lengths[sel[-1]])
        dst = root / "data" / "chunk-000" / f"file-{j:03d}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(data.slice(lo, hi - lo), dst)
    cols: dict[str, Any] = {
        "episode_index": np.arange(len(lengths), dtype=np.int64),
        "length": np.asarray(lengths, dtype=np.int64),
        "data/chunk_index": np.zeros(len(lengths), dtype=np.int64),
        "data/file_index": np.asarray(file_of, dtype=np.int64),
        "dataset_from_index": starts.astype(np.int64),
        "dataset_to_index": (starts + np.asarray(lengths)).astype(np.int64),
        "stats/payload/max": [[1000.0 * e + n - 1] for e, n in enumerate(lengths)],
    }
    for k in FEATS:
        cols[f"videos/{k}/chunk_index"] = np.zeros(len(lengths), dtype=np.int64)
        cols[f"videos/{k}/file_index"] = np.arange(len(lengths), dtype=np.int64)
        cols[f"videos/{k}/from_timestamp"] = np.zeros(len(lengths))
        for e in range(len(lengths)):
            v = root / "videos" / k / "chunk-000" / f"file-{e:03d}.mp4"
            v.parent.mkdir(parents=True, exist_ok=True)
            v.write_text(f"{k}:{e}")
    m = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    m.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), m)


def test_reorder_moves_every_index(tmp_path: Path) -> None:
    lengths = [5, 9, 3, 7, 4, 8]
    _make_split(tmp_path, lengths, rows_per_file=14)
    new_of_old = {0: 3, 1: 0, 2: 5, 3: 1, 4: 2, 5: 4}
    reorder_split_episodes(tmp_path, new_of_old)
    old_of_new = {v: k for k, v in new_of_old.items()}

    data = pa.concat_tables(
        [pq.read_table(f) for f in sorted((tmp_path / "data").glob("*/*.parquet"))]
    )
    assert data.column("index").to_pylist() == list(range(sum(lengths)))
    ep, payload = data.column("episode_index").to_numpy(), data.column("payload").to_numpy()
    assert np.all(np.diff(ep) >= 0)
    for e_new in range(len(lengths)):
        rows = payload[ep == e_new]
        o = old_of_new[e_new]
        assert rows.tolist() == [1000 * o + f for f in range(lengths[o])]

    meta = pq.read_table(
        tmp_path / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ).to_pandas()
    assert meta["episode_index"].tolist() == list(range(len(lengths)))
    assert meta["length"].tolist() == [lengths[old_of_new[e]] for e in range(len(lengths))]
    for _, r in meta.iterrows():
        f = (
            tmp_path
            / "data"
            / f"chunk-{r['data/chunk_index']:03d}"
            / f"file-{r['data/file_index']:03d}.parquet"
        )
        idx = pq.read_table(f, columns=["index", "episode_index"]).to_pandas()
        mine = idx[idx.episode_index == r["episode_index"]]["index"]
        assert (mine.min(), mine.max() + 1) == (r["dataset_from_index"], r["dataset_to_index"])
        assert (
            r["stats/payload/max"][0] == 1000.0 * old_of_new[r["episode_index"]] + r["length"] - 1
        )
        for k in FEATS:
            assert r[f"videos/{k}/file_index"] == r["episode_index"]
            v = tmp_path / "videos" / k / "chunk-000" / f"file-{r['episode_index']:03d}.mp4"
            assert v.read_text() == f"{k}:{old_of_new[r['episode_index']]}"
    assert not list(tmp_path.rglob("*.reorder*"))


def test_a_video_hole_moves_with_its_episode(tmp_path: Path) -> None:
    """replay_job renumbers _video_defects.jsonl with the same map, so the missing file must land
    on the episode's new index and must not be filled by (or overwrite) a neighbour's video."""
    lengths = [4, 6, 5, 3]
    _make_split(tmp_path, lengths, rows_per_file=100)
    hole_feat, hole_old = FEATS[0], 1
    (tmp_path / "videos" / hole_feat / "chunk-000" / f"file-{hole_old:03d}.mp4").unlink()
    new_of_old = {0: 2, 1: 0, 2: 3, 3: 1}
    reorder_split_episodes(tmp_path, new_of_old)
    for k in FEATS:
        for old, new in new_of_old.items():
            v = tmp_path / "videos" / k / "chunk-000" / f"file-{new:03d}.mp4"
            if (k, old) == (hole_feat, hole_old):
                assert not v.exists()
            else:
                assert v.read_text() == f"{k}:{old}"
    assert not list(tmp_path.rglob("*.reorder*"))


def test_no_videos_dir_when_every_video_failed(tmp_path: Path) -> None:
    """A disk-full node can leave a split with data but no videos/ at all; the reorder must still
    renumber the data and let the defect bookkeeping mark the problem incomplete, not crash."""
    lengths = [4, 6, 5]
    _make_split(tmp_path, lengths, rows_per_file=100)
    shutil.rmtree(tmp_path / "videos")
    new_of_old = {0: 2, 1: 0, 2: 1}
    reorder_split_episodes(tmp_path, new_of_old)
    meta = pq.read_table(tmp_path / "meta/episodes/chunk-000/file-000.parquet").to_pandas()
    old_of_new = {v: k for k, v in new_of_old.items()}
    assert meta["length"].tolist() == [lengths[old_of_new[e]] for e in range(len(lengths))]
    assert not (tmp_path / "videos").exists()


def test_rejects_non_permutation(tmp_path: Path) -> None:
    _make_split(tmp_path, [3, 4], rows_per_file=10)
    with pytest.raises(ValueError, match="permutation"):
        reorder_split_episodes(tmp_path, {0: 1, 1: 1})
