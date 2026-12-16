#!/usr/bin/env python3
"""Copy the episodes of a select_atomic_episodes.py selection out of a merged LeRobot v3 dataset.

The source must hold one video file per episode and camera (what merge_datasets.py
writes), so videos are copied as-is, never re-encoded. Data rows keep every
parquet column (declared in info.json or not) and their task_index (tasks.parquet
is copied unchanged); episode_index, index and the meta/episodes file pointers
are renumbered 0..N-1 in source order. meta/extra, provenance.json and
recording_config.json are copied, stats.json is recomputed from the kept frames
(merge_datasets.py --recompute-stats), and the selection is written to
<output_dir>/episode_selection.json with ``skills`` holding the new indices.
<output_dir>/smoke_indices.json picks --smoke_per_skill (default 10) episodes per
skill, plus their range ``spec``, as in the oct23 balanced125 datasets.

Usage:
    python scripts/datagen/subset_atomic_episodes.py \
        --dataset_dir data/datasets/merged/train/<exp> --selection .../<exp>/balanced125_selection.json \
        --output_dir data/datasets/merged/train/<exp>_balanced125
"""

import argparse
import json
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

#: Episodes per output data parquet file.
EPISODES_PER_DATA_FILE = 200


def video_keys(info: dict) -> list[str]:
    return [k for k, f in info["features"].items() if f.get("dtype") == "video"]


def index_spec(indices: list[int]) -> str:
    """Sorted indices as a range spec, e.g. [1, 2, 35, 37, 38] -> '1-2,35,37-38'."""
    parts: list[str] = []
    for i in indices:
        if parts and int(parts[-1].split("-")[-1]) == i - 1:
            parts[-1] = f"{parts[-1].split('-')[0]}-{i}"
        else:
            parts.append(str(i))
    return ",".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy selected episodes of a merged LeRobot v3 dataset")
    parser.add_argument("--dataset_dir", type=Path, required=True, help="Merged source dataset")
    parser.add_argument("--selection", type=Path, required=True, help="select_atomic_episodes.py output JSON")
    parser.add_argument("--output_dir", type=Path, required=True, help="New dataset (must not exist)")
    parser.add_argument("--num_workers", type=int, default=16, help="Parallel video copies (default: 16)")
    parser.add_argument("--smoke_per_skill", type=int, default=10,
                        help="Episodes per skill in smoke_indices.json (default: 10)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the smoke_indices.json picks")
    args = parser.parse_args()

    src, out = args.dataset_dir, args.output_dir
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    selection = json.loads(args.selection.read_text())
    keep: list[int] = sorted(e["source_episode_index"] for e in selection["episodes"])
    new_of = {old: new for new, old in enumerate(keep)}
    info = json.loads((src / "meta" / "info.json").read_text())
    chunks_size = info["chunks_size"]
    vkeys = video_keys(info)

    episodes = pd.concat(
        [pd.read_parquet(f) for f in sorted((src / "meta" / "episodes").glob("*/*.parquet"))], ignore_index=True
    ).set_index("episode_index", drop=False).loc[keep].reset_index(drop=True)
    for key in vkeys:
        refs = episodes[[f"videos/{key}/chunk_index", f"videos/{key}/file_index"]]
        if refs.duplicated().any() or (episodes[f"videos/{key}/from_timestamp"] != 0).any():
            raise ValueError(f"{key}: episodes share video files; only one-video-per-episode sources are supported")

    # Data: filter each source file, renumber, and regroup into EPISODES_PER_DATA_FILE-episode files.
    num_files = 0
    file_of_new: dict[int, int] = {}
    frame_cursor = 0
    pending: list[pa.Table] = []
    pending_eps = 0
    keep_arr = pa.array(keep, type=pa.int64())

    def flush() -> None:
        nonlocal pending, pending_eps, num_files
        if not pending:
            return
        file_index = num_files
        table = pa.concat_tables(pending, promote_options="default")
        path = out / "data" / f"chunk-{file_index // chunks_size:03d}" / f"file-{file_index % chunks_size:03d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        num_files += 1
        pending, pending_eps = [], 0

    # An episode can span two data files: carry a file's last episode over to the next file.
    rows_of_new: dict[int, int] = {}
    carry: pa.Table | None = None
    files = sorted((src / "data").glob("*/*.parquet"))
    for i, f in enumerate(files):
        file_eps = pc.cast(pq.read_table(f, columns=["episode_index"])["episode_index"], pa.int64())
        if carry is None and not pc.any(pc.is_in(file_eps, value_set=keep_arr)).as_py():
            continue
        table = pq.read_table(f)
        table = table.filter(pc.is_in(pc.cast(table["episode_index"], pa.int64()), value_set=keep_arr))
        if carry is not None:
            table = pa.concat_tables([carry, table], promote_options="default")
            carry = None
        olds = sorted(set(table["episode_index"].to_pylist()))
        if olds and olds[-1] == pc.max(file_eps).as_py() and i < len(files) - 1:
            carry = table.filter(pc.equal(table["episode_index"], olds[-1]))
            olds = olds[:-1]
        for old in olds:
            ep = table.filter(pc.equal(table["episode_index"], old))
            new = new_of[old]
            n = ep.num_rows
            ep = ep.set_column(
                ep.schema.get_field_index("episode_index"), "episode_index",
                pa.array([new] * n, type=ep.schema.field("episode_index").type),
            )
            ep = ep.set_column(
                ep.schema.get_field_index("index"), "index",
                pa.array(range(frame_cursor, frame_cursor + n), type=ep.schema.field("index").type),
            )
            frame_cursor += n
            rows_of_new[new] = n
            file_of_new[new] = num_files
            pending.append(ep)
            pending_eps += 1
            if pending_eps == EPISODES_PER_DATA_FILE:
                flush()
    flush()
    if len(file_of_new) != len(keep):
        raise RuntimeError(f"found data for {len(file_of_new)} of {len(keep)} selected episodes")

    # meta/episodes: new indices, frame ranges and file pointers.
    episodes["episode_index"] = [new_of[int(o)] for o in episodes["episode_index"]]
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)
    short = {i: (rows_of_new[i], n) for i, n in zip(episodes["episode_index"], episodes["length"]) if rows_of_new[i] != n}
    if short:
        raise RuntimeError(f"frames found != meta length for new episodes (found, length): {short}")
    ends = episodes["length"].cumsum()
    episodes["dataset_from_index"] = ends - episodes["length"]
    episodes["dataset_to_index"] = ends
    episodes["data/chunk_index"] = [file_of_new[i] // chunks_size for i in episodes["episode_index"]]
    episodes["data/file_index"] = [file_of_new[i] % chunks_size for i in episodes["episode_index"]]
    episodes["meta/episodes/chunk_index"] = 0
    episodes["meta/episodes/file_index"] = 0

    # Videos: one file per episode and camera, renumbered to the new episode index.
    copies: list[tuple[Path, Path]] = []
    for key in vkeys:
        old_chunk = episodes[f"videos/{key}/chunk_index"].astype(int).tolist()
        old_file = episodes[f"videos/{key}/file_index"].astype(int).tolist()
        for new, oc, of in zip(episodes["episode_index"], old_chunk, old_file):
            copies.append((
                src / info["video_path"].format(video_key=key, chunk_index=oc, file_index=of),
                out / info["video_path"].format(video_key=key, chunk_index=new // chunks_size, file_index=new % chunks_size),
            ))
        episodes[f"videos/{key}/chunk_index"] = episodes["episode_index"] // chunks_size
        episodes[f"videos/{key}/file_index"] = episodes["episode_index"] % chunks_size
    for dst in {d.parent for _, d in copies}:
        dst.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.num_workers) as pool:
        list(pool.map(lambda sd: shutil.copy2(*sd), copies))

    meta = out / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    episodes.to_parquet(meta / "episodes" / "chunk-000" / "file-000.parquet", index=False)
    shutil.copy2(src / "meta" / "tasks.parquet", meta / "tasks.parquet")
    for name in ("provenance.json", "recording_config.json"):
        if (src / "meta" / name).exists():
            shutil.copy2(src / "meta" / name, meta / name)
    if (src / "meta" / "extra").exists():
        shutil.copytree(src / "meta" / "extra", meta / "extra")
    info["total_episodes"] = len(keep)
    info["total_frames"] = int(ends.iloc[-1])
    info["splits"] = {"train": f"0:{len(keep)}"}
    (meta / "info.json").write_text(json.dumps(info, indent=4))

    skill_of = {e["source_episode_index"]: e["skill"] for e in selection["episodes"]}
    new_skills: dict[str, list[int]] = {}
    for old in keep:
        new_skills.setdefault(skill_of[old], []).append(new_of[old])
    (out / "episode_selection.json").write_text(json.dumps({
        "source_dataset": str(src.resolve()),
        "selection_file": str(args.selection.resolve()),
        "skills": new_skills,
        "episodes": [
            {"episode_index": new_of[old], "source_episode_index": old, "skill": skill_of[old]} for old in keep
        ],
        "filters": selection.get("filters", {}),
    }, indent=2))

    rng = random.Random(args.seed)
    smoke = {s: sorted(rng.sample(eps, min(args.smoke_per_skill, len(eps)))) for s, eps in sorted(new_skills.items())}
    (out / "smoke_indices.json").write_text(json.dumps({
        "dataset": str(out.resolve()),
        "episodes_per_skill": args.smoke_per_skill,
        "skills": smoke,
        "spec": index_spec(sorted(i for eps in smoke.values() for i in eps)),
    }, indent=1))

    merge_script = Path(__file__).resolve().parent / "merge_datasets.py"
    subprocess.run([sys.executable, str(merge_script), "--recompute-stats", str(out)], check=True)
    print(f"Wrote {len(keep)} episodes, {info['total_frames']} frames, {len(copies)} videos to {out}")


if __name__ == "__main__":
    main()
