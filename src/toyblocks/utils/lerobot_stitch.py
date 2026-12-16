"""Stitch LeRobot dataset shards into one renumbered dataset.

Each shard is a ``LeRobotDataset`` produced by ``IsaacDataRecorderLeRobot``.
Supports LeRobot v3 (parquet chunk files) and the legacy jsonl layout.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# JSONL helpers (legacy layout)
# ---------------------------------------------------------------------------


def _iter_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj))
        f.write("\n")


# ---------------------------------------------------------------------------
# Stats aggregation
# ---------------------------------------------------------------------------


def _stats_to_numpy(stats: dict) -> dict:
    """Convert a per-episode stats dict (with list values) to numpy arrays."""
    out: dict = {}
    for fkey, fstats in stats.items():
        out[fkey] = {}
        for k, v in fstats.items():
            out[fkey][k] = np.asarray(v)
    return out


def _stats_to_lists(stats: dict) -> dict:
    """Convert a stats dict with numpy arrays to JSON-serializable lists."""
    out: dict = {}
    for fkey, fstats in stats.items():
        out[fkey] = {k: v.tolist() for k, v in fstats.items()}
    return out


def _aggregate_stats(per_episode_stats: list[dict]) -> dict:
    """Combine per-episode stats into dataset-level stats."""
    if not per_episode_stats:
        return {}
    try:
        try:
            from lerobot.datasets.compute_stats import aggregate_stats
        except ModuleNotFoundError:
            from lerobot.common.datasets.compute_stats import aggregate_stats  # type: ignore
        return aggregate_stats(per_episode_stats)
    except Exception:
        return _aggregate_stats_fallback(per_episode_stats)


def _aggregate_stats_fallback(stats_list: list[dict]) -> dict:
    keys = {k for s in stats_list for k in s}
    agg: dict = {}
    for key in keys:
        items = [s[key] for s in stats_list if key in s]
        means = np.stack([np.asarray(s["mean"]) for s in items])
        vars_ = np.stack([np.asarray(s["std"]) ** 2 for s in items])
        counts = np.stack([np.asarray(s["count"]) for s in items])
        total_count = counts.sum(axis=0)
        c = counts.copy()
        while c.ndim < means.ndim:
            c = np.expand_dims(c, axis=-1)
        total_mean = (means * c).sum(axis=0) / total_count
        delta = means - total_mean
        total_var = (vars_ + delta**2) * c
        total_var = total_var.sum(axis=0) / total_count
        agg[key] = {
            "min": np.min(np.stack([np.asarray(s["min"]) for s in items]), axis=0),
            "max": np.max(np.stack([np.asarray(s["max"]) for s in items]), axis=0),
            "mean": total_mean,
            "std": np.sqrt(total_var),
            "count": total_count,
        }
    return agg


def _episode_row_stats(row: dict) -> dict:
    """Reconstruct a nested stats dict from v3 episode-metadata columns."""
    stats: dict = {}
    prefix = "stats/"
    for key, value in row.items():
        if not key.startswith(prefix):
            continue
        rest = key[len(prefix) :]
        feat, stat = rest.rsplit("/", 1)
        stats.setdefault(feat, {})[stat] = value
    return stats


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def _shard_format(shard: Path) -> str:
    """Return ``"v3"`` or ``"legacy"`` based on on-disk metadata layout."""
    if (shard / "meta" / "episodes").is_dir():
        return "v3"
    if (shard / "meta" / "episodes.jsonl").exists():
        return "legacy"
    # Empty shard or v3 with no episodes yet: prefer v3 when tasks.parquet exists.
    if (shard / "meta" / "tasks.parquet").exists():
        return "v3"
    return "legacy"


def _load_shard_tasks(shard: Path) -> list[tuple[str, int]]:
    """Return ``[(task, task_index), ...]`` from a shard."""
    tasks_parquet = shard / "meta" / "tasks.parquet"
    if tasks_parquet.exists():
        import pandas as pd

        df = pd.read_parquet(tasks_parquet)
        out: list[tuple[str, int]] = []
        for task, row in df.iterrows():
            out.append((str(task), int(row["task_index"])))
        out.sort(key=lambda x: x[1])
        return out

    return [
        (entry["task"], int(entry["task_index"]))
        for entry in _iter_jsonl(shard / "meta" / "tasks.jsonl")
    ]


def _iter_shard_episodes_v3(shard: Path) -> list[dict]:
    """Load episode metadata rows from ``meta/episodes/**/*.parquet``."""
    import pyarrow.parquet as pq

    episodes_dir = shard / "meta" / "episodes"
    if not episodes_dir.exists():
        return []

    rows: list[dict] = []
    for path in sorted(episodes_dir.glob("chunk-*/*.parquet")):
        table = pq.read_table(str(path))
        rows.extend(table.to_pylist())
    rows.sort(key=lambda r: int(r["episode_index"]))
    return rows


# ---------------------------------------------------------------------------
# Parquet rewrite (renumber episode_index, index, task_index)
# ---------------------------------------------------------------------------


def _rewrite_table(
    table,
    new_episode_index: int,
    start_global_frame: int,
    task_index_remap: dict[int, int],
):
    """Rewrite index columns in a pyarrow table. Returns ``(table, n_rows)``."""
    import pyarrow as pa

    n = table.num_rows
    cols = table.column_names

    if "episode_index" in cols:
        new_ep = pa.array(np.full(n, new_episode_index, dtype=np.int64))
        table = table.set_column(cols.index("episode_index"), "episode_index", new_ep)

    if "index" in cols:
        new_idx = pa.array(np.arange(start_global_frame, start_global_frame + n, dtype=np.int64))
        table = table.set_column(cols.index("index"), "index", new_idx)

    if "task_index" in cols and task_index_remap:
        old = table.column("task_index").to_numpy(zero_copy_only=False)
        new = np.array([task_index_remap.get(int(t), int(t)) for t in old], dtype=np.int64)
        table = table.set_column(cols.index("task_index"), "task_index", pa.array(new))

    return table, n


def _rewrite_parquet(
    src: Path,
    dst: Path,
    new_episode_index: int,
    start_global_frame: int,
    task_index_remap: dict[int, int],
) -> int:
    """Rewrite a per-episode parquet (legacy layout). Returns row count."""
    import pyarrow.parquet as pq

    table, n = _rewrite_table(
        pq.read_table(str(src)),
        new_episode_index,
        start_global_frame,
        task_index_remap,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(dst))
    return n


def _load_episode_data_table(shard: Path, ep_row: dict):
    """Load frame rows for one episode from a v3 data parquet file."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    data_chunk = int(ep_row["data/chunk_index"])
    data_file = int(ep_row["data/file_index"])
    src_ep = int(ep_row["episode_index"])
    path = shard / "data" / f"chunk-{data_chunk:03d}" / f"file-{data_file:03d}.parquet"
    if not path.exists():
        return None

    table = pq.read_table(str(path))
    if "episode_index" not in table.column_names:
        return None

    mask = pc.equal(table.column("episode_index"), src_ep)
    filtered = table.filter(mask)
    if filtered.num_rows > 0:
        return filtered

    # Fallback: slice by global frame indices recorded in episode metadata.
    from_idx = int(ep_row.get("dataset_from_index", 0))
    to_idx = int(ep_row.get("dataset_to_index", from_idx))
    if to_idx <= from_idx:
        return None
    return table.slice(from_idx, to_idx - from_idx)


def _renumber_episode_metadata(
    row: dict,
    ep_g: int,
    from_idx: int,
    to_idx: int,
    data_chunk: int,
    data_file: int,
    meta_chunk: int,
    meta_file: int,
) -> dict:
    """Update episode metadata row indices for the merged dataset."""
    out = dict(row)
    out["episode_index"] = ep_g
    out["dataset_from_index"] = from_idx
    out["dataset_to_index"] = to_idx
    out["data/chunk_index"] = data_chunk
    out["data/file_index"] = data_file
    out["meta/episodes/chunk_index"] = meta_chunk
    out["meta/episodes/file_index"] = meta_file

    for key in list(out.keys()):
        if key.startswith("stats/episode_index/"):
            out[key] = ep_g
        elif key.startswith("stats/index/"):
            stat = key.rsplit("/", 1)[-1]
            if stat in ("min", "q01", "q10"):
                out[key] = from_idx
            elif stat in ("max", "q90", "q99"):
                out[key] = to_idx - 1
            elif stat in ("mean", "q50"):
                out[key] = (from_idx + to_idx - 1) / 2.0

    return out


# ---------------------------------------------------------------------------
# V3 stitch
# ---------------------------------------------------------------------------


def _stitch_v3_shards(
    shard_dirs: list[Path],
    merged_root: Path,
    mode: str,
    verbose: bool,
) -> tuple[int, int, int, dict | None, list[dict]]:
    """Stitch LeRobot v3 parquet shards. Returns stitch counters + template info."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    move_or_copy = shutil.move if mode == "inplace" else shutil.copy2

    global_task_to_index: dict[str, int] = {}
    per_shard_task_remap: dict[int, dict[int, int]] = {}
    for shard_idx, shard in enumerate(shard_dirs):
        remap: dict[int, int] = {}
        for task, old_idx in _load_shard_tasks(shard):
            if task not in global_task_to_index:
                global_task_to_index[task] = len(global_task_to_index)
            remap[old_idx] = global_task_to_index[task]
        per_shard_task_remap[shard_idx] = remap

    template_info: dict | None = None
    video_keys: list[str] = []
    total_episodes_global = 0
    total_frames_global = 0
    total_videos_global = 0
    all_episode_stats: list[dict] = []
    merged_episode_rows: list[dict] = []
    merged_data_tables: list[pa.Table] = []

    data_chunk = 0
    data_file = 0
    meta_chunk = 0
    meta_file = 0

    for shard_idx, shard in enumerate(shard_dirs):
        info_path = shard / "meta" / "info.json"
        info: dict = {}
        if info_path.exists():
            try:
                info = json.loads(info_path.read_text())
            except Exception:
                info = {}
        if template_info is None and info:
            template_info = info
        if not video_keys and info:
            video_keys = [
                k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"
            ]

        episodes_in_shard = _iter_shard_episodes_v3(shard)
        if verbose:
            print(
                f"[stitch] shard {shard_idx:03d} ({shard.name}): {len(episodes_in_shard)} episodes"
            )

        for ep_row in episodes_in_shard:
            src_ep = int(ep_row["episode_index"])
            ep_g = total_episodes_global
            tgt_chunk = ep_g // 1000
            src_chunk = src_ep // 1000

            ep_table = _load_episode_data_table(shard, ep_row)
            if ep_table is None or ep_table.num_rows == 0:
                if verbose:
                    print(f"[stitch]   skip missing data for episode {src_ep} in {shard.name}")
                continue

            ep_table, ep_len = _rewrite_table(
                ep_table,
                new_episode_index=ep_g,
                start_global_frame=total_frames_global,
                task_index_remap=per_shard_task_remap[shard_idx],
            )
            merged_data_tables.append(ep_table)

            for fkey in video_keys:
                src_mp4 = (
                    shard / "videos" / f"chunk-{src_chunk:03d}" / fkey / f"episode_{src_ep:06d}.mp4"
                )
                if not src_mp4.exists():
                    continue
                tgt_mp4 = (
                    merged_root
                    / "videos"
                    / f"chunk-{tgt_chunk:03d}"
                    / fkey
                    / f"episode_{ep_g:06d}.mp4"
                )
                tgt_mp4.parent.mkdir(parents=True, exist_ok=True)
                move_or_copy(str(src_mp4), str(tgt_mp4))
                total_videos_global += 1

            from_idx = total_frames_global
            to_idx = total_frames_global + ep_len
            merged_episode_rows.append(
                _renumber_episode_metadata(
                    ep_row,
                    ep_g=ep_g,
                    from_idx=from_idx,
                    to_idx=to_idx,
                    data_chunk=data_chunk,
                    data_file=data_file,
                    meta_chunk=meta_chunk,
                    meta_file=meta_file,
                )
            )
            all_episode_stats.append(_stats_to_numpy(_episode_row_stats(ep_row)))

            total_episodes_global += 1
            total_frames_global += ep_len

    if merged_data_tables:
        merged_data = pa.concat_tables(merged_data_tables)
        data_path = (
            merged_root / "data" / f"chunk-{data_chunk:03d}" / f"file-{data_file:03d}.parquet"
        )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(merged_data, str(data_path))

    if merged_episode_rows:
        ep_df = pd.DataFrame(merged_episode_rows)
        ep_path = (
            merged_root
            / "meta"
            / "episodes"
            / f"chunk-{meta_chunk:03d}"
            / f"file-{meta_file:03d}.parquet"
        )
        ep_path.parent.mkdir(parents=True, exist_ok=True)
        ep_df.to_parquet(ep_path, index=False)

    if global_task_to_index:
        tasks_df = pd.DataFrame(
            {
                "task_index": [
                    global_task_to_index[t]
                    for t in sorted(global_task_to_index, key=global_task_to_index.get)
                ]
            },
            index=sorted(global_task_to_index, key=global_task_to_index.get),
        )
        tasks_path = merged_root / "meta" / "tasks.parquet"
        tasks_path.parent.mkdir(parents=True, exist_ok=True)
        tasks_df.to_parquet(tasks_path)

    return (
        total_episodes_global,
        total_frames_global,
        total_videos_global,
        template_info,
        all_episode_stats,
    )


# ---------------------------------------------------------------------------
# Legacy stitch (jsonl + per-episode parquets)
# ---------------------------------------------------------------------------


def _stitch_legacy_shards(
    shard_dirs: list[Path],
    merged_root: Path,
    mode: str,
    verbose: bool,
) -> tuple[int, int, int, dict | None, list[dict]]:
    move_or_copy = shutil.move if mode == "inplace" else shutil.copy2

    global_task_to_index: dict[str, int] = {}
    per_shard_task_remap: dict[int, dict[int, int]] = {}
    for shard_idx, shard in enumerate(shard_dirs):
        remap: dict[int, int] = {}
        for entry in _iter_jsonl(shard / "meta" / "tasks.jsonl"):
            task = entry["task"]
            old_idx = int(entry["task_index"])
            if task not in global_task_to_index:
                global_task_to_index[task] = len(global_task_to_index)
                _append_jsonl(
                    merged_root / "meta" / "tasks.jsonl",
                    {"task_index": global_task_to_index[task], "task": task},
                )
            remap[old_idx] = global_task_to_index[task]
        per_shard_task_remap[shard_idx] = remap

    template_info: dict | None = None
    total_episodes_global = 0
    total_frames_global = 0
    total_videos_global = 0
    all_episode_stats: list[dict] = []
    video_keys: list[str] = []

    for shard_idx, shard in enumerate(shard_dirs):
        info_path = shard / "meta" / "info.json"
        info: dict = {}
        if info_path.exists():
            try:
                info = json.loads(info_path.read_text())
            except Exception:
                info = {}
        if template_info is None and info:
            template_info = info
        if not video_keys and info:
            video_keys = [
                k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"
            ]

        episodes_in_shard = list(_iter_jsonl(shard / "meta" / "episodes.jsonl"))
        episode_stats_in_shard = {
            int(e["episode_index"]): e for e in _iter_jsonl(shard / "meta" / "episodes_stats.jsonl")
        }
        episodes_in_shard.sort(key=lambda e: int(e["episode_index"]))

        if verbose:
            print(
                f"[stitch] shard {shard_idx:03d} ({shard.name}): {len(episodes_in_shard)} episodes"
            )

        for ep in episodes_in_shard:
            src_ep = int(ep["episode_index"])
            ep_g = total_episodes_global
            tgt_chunk = ep_g // 1000
            src_chunk = src_ep // 1000

            src_parquet = (
                shard / "data" / f"chunk-{src_chunk:03d}" / f"episode_{src_ep:06d}.parquet"
            )
            tgt_parquet = (
                merged_root / "data" / f"chunk-{tgt_chunk:03d}" / f"episode_{ep_g:06d}.parquet"
            )
            if not src_parquet.exists():
                if verbose:
                    print(f"[stitch]   skip missing parquet {src_parquet}")
                continue

            ep_len = _rewrite_parquet(
                src_parquet,
                tgt_parquet,
                new_episode_index=ep_g,
                start_global_frame=total_frames_global,
                task_index_remap=per_shard_task_remap[shard_idx],
            )

            if mode == "inplace":
                src_parquet.unlink(missing_ok=True)

            for fkey in video_keys:
                src_mp4 = (
                    shard / "videos" / f"chunk-{src_chunk:03d}" / fkey / f"episode_{src_ep:06d}.mp4"
                )
                if not src_mp4.exists():
                    continue
                tgt_mp4 = (
                    merged_root
                    / "videos"
                    / f"chunk-{tgt_chunk:03d}"
                    / fkey
                    / f"episode_{ep_g:06d}.mp4"
                )
                tgt_mp4.parent.mkdir(parents=True, exist_ok=True)
                move_or_copy(str(src_mp4), str(tgt_mp4))
                total_videos_global += 1

            _append_jsonl(
                merged_root / "meta" / "episodes.jsonl",
                {
                    "episode_index": ep_g,
                    "tasks": list(ep.get("tasks", [])),
                    "length": int(ep.get("length", ep_len)),
                },
            )

            stats_entry = episode_stats_in_shard.get(src_ep)
            if stats_entry is not None:
                _append_jsonl(
                    merged_root / "meta" / "episodes_stats.jsonl",
                    {
                        "episode_index": ep_g,
                        "stats": stats_entry.get("stats", {}),
                    },
                )
                all_episode_stats.append(_stats_to_numpy(stats_entry.get("stats", {})))

            total_episodes_global += 1
            total_frames_global += ep_len

    return (
        total_episodes_global,
        total_frames_global,
        total_videos_global,
        template_info,
        all_episode_stats,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def stitch_lerobot_shards(
    run_dir: str | os.PathLike,
    shard_pattern: str = "*__shard_*",
    merged_name: str | None = None,
    mode: str = "inplace",
    verbose: bool = True,
) -> Path | None:
    """Merge sibling LeRobot shards under ``run_dir`` into one dataset."""
    if mode == "none":
        return None
    if mode not in ("inplace", "copy"):
        raise ValueError(f"mode must be 'inplace', 'copy', or 'none' (got {mode!r})")

    run_dir = Path(run_dir).resolve()
    shard_dirs = sorted(
        d for d in run_dir.glob(shard_pattern) if d.is_dir() and "__shard_" in d.name
    )
    if not shard_dirs:
        if verbose:
            print(f"[stitch] no shards matching {shard_pattern!r} under {run_dir}")
        return None

    if merged_name is None:
        merged_name = shard_dirs[0].name.split("__shard_", 1)[0]
    merged_root = run_dir / merged_name
    if merged_root in shard_dirs:
        shard_dirs.remove(merged_root)
    if merged_root.exists():
        if verbose:
            print(f"[stitch] removing existing merged dir {merged_root}")
        shutil.rmtree(merged_root)
    merged_root.mkdir(parents=True)

    use_v3 = _shard_format(shard_dirs[0]) == "v3"
    if use_v3:
        (
            total_episodes_global,
            total_frames_global,
            total_videos_global,
            template_info,
            all_episode_stats,
        ) = _stitch_v3_shards(shard_dirs, merged_root, mode, verbose)
    else:
        (
            total_episodes_global,
            total_frames_global,
            total_videos_global,
            template_info,
            all_episode_stats,
        ) = _stitch_legacy_shards(shard_dirs, merged_root, mode, verbose)

    merged_meta = merged_root / "meta"
    merged_meta.mkdir(parents=True, exist_ok=True)

    if all_episode_stats:
        agg = _aggregate_stats(all_episode_stats)
        (merged_meta / "stats.json").write_text(json.dumps(_stats_to_lists(agg), indent=2))

    if template_info is not None:
        merged_info = dict(template_info)
        merged_info["total_episodes"] = total_episodes_global
        merged_info["total_frames"] = total_frames_global
        merged_info["total_videos"] = total_videos_global
        tasks_parquet = merged_meta / "tasks.parquet"
        tasks_jsonl = merged_meta / "tasks.jsonl"
        if tasks_parquet.exists():
            import pandas as pd

            merged_info["total_tasks"] = len(pd.read_parquet(tasks_parquet))
        elif tasks_jsonl.exists():
            merged_info["total_tasks"] = sum(1 for _ in _iter_jsonl(tasks_jsonl))
        else:
            merged_info["total_tasks"] = 0
        chunks_size = int(merged_info.get("chunks_size", 1000))
        merged_info["total_chunks"] = (
            (total_episodes_global - 1) // chunks_size + 1 if total_episodes_global > 0 else 0
        )
        merged_info["splits"] = {"train": f"0:{total_episodes_global}"}
        (merged_meta / "info.json").write_text(json.dumps(merged_info, indent=2))

    if mode == "inplace":
        for shard in shard_dirs:
            shutil.rmtree(shard, ignore_errors=True)
        staging = run_dir / "_staging"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    if verbose:
        print(
            f"[stitch] merged -> {merged_root}: "
            f"{total_episodes_global} episodes, "
            f"{total_frames_global} frames, "
            f"{total_videos_global} videos"
        )

    return merged_root
