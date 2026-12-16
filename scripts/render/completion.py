"""Completion helpers for a rendered dataset: find missing problems / videos, re-render only the
holes, and apply the patch.

Used by fast_patch.py and make_partial_dataset.py; importable without Isaac.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Sequence
from typing import Any

SPLITS = ("blocks_success", "blocks_failure")


# --------------------------------------------------------------------------------------------
# completion oracle (ground truth == the files on disk, never exit codes, never isdir)
# --------------------------------------------------------------------------------------------
def problem_complete(out_root: str, problem: str) -> bool:
    """True iff this problem finalized in the output: some split's meta/render_params.json says
    completed=true (mirrors render.py's own _job_completed)."""
    for split in SPLITS:
        rp = os.path.join(out_root, problem, split, "meta", "render_params.json")
        if not os.path.exists(rp):
            continue
        try:
            with open(rp) as fh:
                if json.load(fh).get("completed") is True:
                    return True
        except (OSError, ValueError):
            return False  # partial/corrupt write -> not complete
    return False


# --------------------------------------------------------------------------------------------
# render command construction (identical across fragments -> level-2 byte-identity)
# --------------------------------------------------------------------------------------------
def render_command(
    item: dict[str, Any],
    *,
    python: str,
    script: str,
    src: str,
    envs_dir: str | None,
    out_root: str,
    flags: str,
    n: int,
    num_envs: int,
    assets_paths: Sequence[str],
    env_spacing: float | None = 60,
    rtx_warmup_frames: int = 16,
    depth_codec: str = "hevc",
    depth_format: str = "12bit",
    extra_depth: str | None = None,
    extra_rgb: str | None = None,
    depth_gop: int = 1,
    extra_rgb_gop: int = 0,
    rgb_gop: int | None = None,
    render_scale: float | None = None,
    skip_depth: bool = False,
    episodes_file: str | None = None,
    skip_cameras: Sequence[str] = (),
    skip_failures: bool = False,
    split_groups: bool = False,
    dr_seeding: str | None = None,
    camera_base: str | None = None,
    extra: Sequence[str] = (),
) -> list[str]:
    """Exact argv for one item.

    Every non-slice argument MUST be identical across items or the output stops being
    byte-comparable to a single-machine run (level-2 invariance also requires identical --num_envs,
    --flags, -N, --skip_initial_step, --rtx_warmup_frames, --depth_codec and --env_spacing).
    --resume makes a retry skip problems this item already finalized.

    Every item shares ONE --output: the partition is problem-aligned, so two items never write the
    same <problem>/ subtree and they cannot collide.
    """
    cmd = [
        python,
        "-u",
        script,
        src,
        "--output",
        out_root,
        "--flags",
        flags,
        "-N",
        str(n),
        "--num_envs",
        str(num_envs),
        "--skip_initial_step",
        "--rtx_warmup_frames",
        str(rtx_warmup_frames),
        "--depth_codec",
        depth_codec,
        "--depth_format",
        depth_format,
        "--resume",
    ]
    cmd += ["--depth_gop", str(depth_gop)]
    # Emit the seeding mode EXPLICITLY rather than inheriting render.py's default. A patch pass
    # must draw what the dataset was rendered with, and the default has changed over time (these
    # datasets record stream, indexed and hash); inheriting it silently redraws every patched
    # episode -- which for a camera-randomizing run means the new video no longer matches the
    # camera pose already in the parquet.
    if dr_seeding:
        cmd += ["--dr_seeding", str(dr_seeding)]
    # Same reason as dr_seeding: re-rendering INTO an existing dataset must use the base that
    # dataset was rendered with, and the default changed the day --camera_base landed.
    if camera_base:
        cmd += ["--camera_base", str(camera_base)]
    # Episode selection is EITHER the fragment slice OR the patch list -- never both.
    # render.py documents "--episode_offset ... Overrides --episodes_file", so emitting the slice
    # alongside a patch list silently discards the list: the filter loads (it even logs "rendering
    # only N episode(s)") and is then replaced by the offset slice, which for a whole-problem item
    # is EVERY episode. That turned a 35-episode patch into a full re-render of 15 problems before
    # it was caught.
    if episodes_file:
        # Targeted PATCH mode: render only the listed (problem, split, episode) rows. render.py
        # keeps the non-rendered prefix so per-episode DR sampling and wave grouping still match a
        # full run, and stamps src_episode_index so the patch can be mapped back.
        cmd += ["--episodes_file", episodes_file]
    else:
        cmd += [
            "--episode_offset",
            str(item["episode_offset"]),
            "--max_episodes",
            str(item["max_episodes"]),
        ]
    if extra_rgb:
        cmd += ["--extra_rgb", extra_rgb]
    if extra_depth:
        cmd += ["--extra_depth", extra_depth]
    # Emitted only when set, so a run that never asked for them keeps its exact argv (and
    # render.py's own defaults: 0 = encoder-chosen sidecar GOP, main RGB GOP 2).
    if extra_rgb_gop:
        cmd += ["--extra_rgb_GOP", str(int(extra_rgb_gop))]
    if rgb_gop is not None:
        cmd += ["--rgb_GOP", str(int(rgb_gop))]
    if render_scale is not None:
        cmd += ["--render_scale", str(float(render_scale))]
    if skip_depth:
        cmd += ["--skip_depth"]
    # Optional: envs may live under a separate root. When omitted, render.py falls back to
    # <src>/envs/<problem>/env.py.
    if envs_dir:
        cmd += ["--envs_dir", envs_dir]
    if env_spacing is not None:
        cmd += ["--env_spacing", str(env_spacing)]
    if skip_cameras:
        cmd += ["--skip_cameras"] + list(skip_cameras)
    if skip_failures:
        # MUST mirror the planner: --episode_offset indexes the enumeration, so the worker has to
        # filter splits exactly as build_plan did or every item renders the wrong episodes.
        cmd += ["--skip_failure_episodes"]
    if split_groups:
        # Same lockstep as skip_failures: the offsets index the member-expanded enumeration.
        # completion cannot patch holes in member problems, so a video defect must fail the
        # problem instead of finalizing it with holes
        cmd += ["--split_groups", "--fail_on_video_defects"]
    cmd += list(extra)
    if assets_paths:
        cmd += ["--assets_paths"] + list(assets_paths)  # last by convention
    return cmd


def expected_video_features(info: dict[str, Any], vroot: str) -> list[str]:
    """The video features a split is SUPPOSED to have.

    Taken from the split's own meta/info.json, because a feature directory that was never created
    cannot be discovered by listing the ones that were. Falls back to what is on disk when
    info.json declares no features, so a hand-made or pre-features dataset still scans.
    """
    feats = info.get("features") or {}
    declared = sorted(
        k for k, v in feats.items() if isinstance(v, dict) and v.get("dtype") == "video"
    )
    if declared:
        return declared
    try:
        return sorted(f for f in os.listdir(vroot) if os.path.isdir(os.path.join(vroot, f)))
    except OSError:
        return []


def scan_missing_problems(out_root: str, items: Sequence[dict[str, Any]]) -> list[str]:
    """Planned problems that produced NOTHING -- no split, no info.json, no episodes.

    scan_missing_videos deliberately stays silent about these: with no info.json there is no
    episode count, so there are no episode-level holes to enumerate and nothing a patch pass could
    render. That silence is safe only if somebody else is asking the question, which is what this
    is for -- allrand shipped 49 of the 50 problems its plan named, and every episode-level check
    on the 49 that did land came back clean.
    """
    absent: list[str] = []
    for it in items:
        for prob in it["problems"]:
            for split in SPLITS:
                try:
                    with open(os.path.join(out_root, prob, split, "meta", "info.json")) as fh:
                        if int(json.load(fh).get("total_episodes") or 0) > 0:
                            break
                except (OSError, ValueError):
                    continue
            else:
                # Zero episodes is LEGITIMATE when every source parquet was unreadable: the worker
                # finalizes the problem with completed=true and an empty_reason instead of
                # rendering it. Without this the merge is blocked forever on problems that can
                # never produce an episode. The check stays strict otherwise -- it still requires a
                # worker to have positively finished the problem, so the case this was written for
                # (a planned problem no worker ever rendered) is still caught.
                if not problem_complete(out_root, prob):
                    absent.append(prob)
    return sorted(set(absent))


def scan_missing_videos(out_root: str, items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every (problem, split, episode) whose video is absent ON DISK.

    This is the authoritative completeness check, and deliberately not the same thing as the
    video_defects recorded in render_params.json: those are what the ENCODER knew it failed to
    publish, so they are blind to anything lost before the defect bookkeeping existed, or to a
    file removed afterwards.
    Here we simply compare each video feature's file count against the split's declared
    total_episodes and, when short, work out exactly which indices are missing.

    A merge is only meaningful on a whole dataset, so this runs before it and gates it.
    """
    rows: list[dict[str, Any]] = []
    for it in items:
        for prob in it["problems"]:
            for split in SPLITS:
                meta = os.path.join(out_root, prob, split, "meta", "info.json")
                try:
                    with open(meta) as fh:
                        info = json.load(fh)
                    total = int(info.get("total_episodes") or 0)
                except (OSError, ValueError):
                    continue
                if total <= 0:
                    continue
                vroot = os.path.join(out_root, prob, split, "videos")
                if not os.path.isdir(vroot):
                    rows += [{"problem": prob, "split": split, "episode": e} for e in range(total)]
                    continue
                missing: set[int] = set()
                for feat in expected_video_features(info, vroot):
                    have: set[int] = set()
                    fdir = os.path.join(vroot, feat)
                    if not os.path.isdir(fdir):
                        # A feature whose directory never appeared is missing for EVERY episode.
                        # Unioning over os.listdir() alone could not see this: one allrand split
                        # holds 3 of the 9 features its own info.json declares, and a scan that
                        # only looks at what is there calls the other 6 complete.
                        missing |= set(range(total))
                        continue
                    for chunk in os.listdir(fdir):
                        cdir = os.path.join(fdir, chunk)
                        if not os.path.isdir(cdir):
                            continue
                        cm = re.match(r"chunk-(\d+)$", chunk)
                        base = int(cm.group(1)) * 1000 if cm else 0
                        for fn in os.listdir(cdir):
                            m = re.match(r"file-(\d+)\.mp4$", fn)
                            if m:
                                # chunk-NNN/file-MMM is episode NNN*1000+MMM
                                have.add(base + int(m.group(1)))
                    missing |= set(range(total)) - have
                rows += [{"problem": prob, "split": split, "episode": e} for e in sorted(missing)]
    # one render fixes every missing feature of an episode
    seen: set[tuple[str, str, int]] = set()
    uniq: list[dict[str, Any]] = []
    for r in rows:
        k = (r["problem"], r["split"], r["episode"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def video_path(root: str, problem: str, split: str, feature: str, episode: int) -> str:
    """The one canonical place an episode's video lives: chunk-{ep//1000}/file-{ep%1000}.mp4."""
    return os.path.join(
        root,
        problem,
        split,
        "videos",
        feature,
        f"chunk-{episode // 1000:03d}",
        f"file-{episode % 1000:03d}.mp4",
    )


def has_moov(path: str) -> bool:
    """True if this mp4 carries a 'moov' atom, i.e. the encoder finished writing it.

    A file killed mid-flush is the right size and completely undecodable ("moov atom not found"),
    so size alone cannot tell a good patch from a truncated one -- and a truncated patch copied
    over a merely-missing video turns a hole into corruption.
    """
    try:
        with open(path, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            off = 0
            while off < size:
                fh.seek(off)
                hdr = fh.read(8)
                if len(hdr) < 8:
                    return False
                box = int.from_bytes(hdr[:4], "big")
                kind = hdr[4:8]
                if kind == b"moov":
                    return True
                if box == 1:  # 64-bit extended size follows
                    ext = fh.read(8)
                    if len(ext) < 8:
                        return False
                    box = int.from_bytes(ext, "big")
                elif box == 0:  # this box runs to EOF
                    return False
                if box < 8:
                    return False
                off += box
    except OSError:
        return False
    return False


def merge_patched_render_params(
    out_root: str, problem: str, split: str, patched: dict[int, dict[str, Any]]
) -> None:
    """Fold the patch's episode records into the target's render_params and clear those defects.

    The recorded DR params must describe the pixels actually on disk, so a patched episode replaces
    its original record. Dropping the matching video_defects rows and recomputing `status` is what
    lets the file say "complete" truthfully -- the whole point of marking success only once the
    videos are really there.
    """
    path = os.path.join(out_root, problem, split, "meta", "render_params.json")
    try:
        with open(path) as fh:
            rp = json.load(fh)
    except (OSError, ValueError):
        return
    eps = rp.get("episodes") or []
    for i, ep in enumerate(eps):
        idx = ep.get("episode_index")
        if idx is not None and int(idx) in patched:
            eps[i] = patched[int(idx)]
    rp["episodes"] = eps
    rp["video_defects"] = [
        d for d in (rp.get("video_defects") or []) if int(d.get("episode", -1)) not in patched
    ]
    rp["status"] = (
        "complete"
        if rp.get("completed") and not rp["video_defects"]
        else "incomplete_videos"
        if rp.get("completed")
        else "failed"
    )
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump(rp, fh, indent=1)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


#: Per-frame camera label columns a patch rewrites along with the videos (one per declared camera).
CAMERA_LABEL_PREFIXES = ("observation.camera_intrinsics.camera:", "observation.camera_pose.camera:")

#: {episode_index: {column: {frame_index: value}}}
CameraLabels = dict[int, dict[str, dict[int, Any]]]


def _split_parquets(split_dir: str) -> list[str]:
    import glob as _glob

    return sorted(_glob.glob(os.path.join(split_dir, "data", "*", "*.parquet")))


def camera_label_columns(target_files: Sequence[str], features: dict[str, Any]) -> list[str]:
    """The dataset's camera intrinsics / pose columns: in its parquet and, when info.json declares
    features, declared there too (so a camera the dataset never had is never added)."""
    import pyarrow.parquet as pq

    if not target_files:
        return []
    cols = [c for c in pq.read_schema(target_files[0]).names if c.startswith(CAMERA_LABEL_PREFIXES)]
    if features:
        cols = [c for c in cols if c in features]
    return sorted(cols)


def read_camera_labels(patch_files: Sequence[str], columns: Sequence[str]) -> CameraLabels:
    """Every patch episode's values of `columns`, keyed by episode and frame index.

    Selected from each file's own schema: pyarrow resolves a dotted LeRobot name the file lacks as
    a nested field path and raises, so a column the patch did not record is simply absent here.
    """
    import pyarrow.parquet as pq

    labels: CameraLabels = {}
    for f in patch_files:
        names = set(pq.read_schema(f).names)
        have = [c for c in columns if c in names]
        t = pq.read_table(f, columns=["episode_index", "frame_index"] + have)
        eps = t.column("episode_index").to_pylist()
        frames = t.column("frame_index").to_pylist()
        for c in have:
            for e, fr, v in zip(eps, frames, t.column(c).to_pylist()):
                labels.setdefault(int(e), {}).setdefault(c, {})[int(fr)] = v
    return labels


def episode_frames(target_files: Sequence[str]) -> dict[int, set]:
    """{episode_index: {frame_index, ...}} of a dataset split."""
    import pyarrow.parquet as pq

    out: dict[int, set] = {}
    for f in target_files:
        t = pq.read_table(f, columns=["episode_index", "frame_index"])
        for e, fr in zip(
            t.column("episode_index").to_pylist(), t.column("frame_index").to_pylist()
        ):
            out.setdefault(int(e), set()).add(int(fr))
    return out


def write_camera_labels(target_files: Sequence[str], updates: CameraLabels) -> int:
    """Overwrite the given episodes' camera label values in the dataset parquet; returns rows changed.

    Only files holding an updated episode are rewritten, row group by row group in the original
    layout and compression, with every other column and every other episode's rows carried over
    as read. Each file lands like a patched video: written to a temp file beside it, checked for
    the original row count, then os.replace -- a failure leaves the original file.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    changed = 0
    for path in target_files:
        eps_in_file = set(
            pq.read_table(path, columns=["episode_index"]).column("episode_index").to_pylist()
        )
        if not eps_in_file & set(updates):
            continue
        tmp = path + ".patchtmp"
        n_file = 0
        try:
            with pq.ParquetFile(path) as pf:
                n_rows = pf.metadata.num_rows
                comp = (
                    pf.metadata.row_group(0).column(0).compression
                    if pf.metadata.num_row_groups
                    else "snappy"
                )
                with pq.ParquetWriter(tmp, pf.schema_arrow, compression=comp) as w:
                    for g in range(pf.metadata.num_row_groups):
                        t = pf.read_row_group(g)
                        eps = [int(e) for e in t.column("episode_index").to_pylist()]
                        if set(eps) & set(updates):
                            frames = [int(fr) for fr in t.column("frame_index").to_pylist()]
                            cols = sorted({c for e in set(eps) & set(updates) for c in updates[e]})
                            for c in cols:
                                i = t.schema.get_field_index(c)
                                if i < 0:
                                    continue
                                vals = t.column(i).to_pylist()
                                for r, (e, fr) in enumerate(zip(eps, frames)):
                                    new = updates.get(e, {}).get(c)
                                    if new is not None:
                                        vals[r] = new[fr]
                                field = t.schema.field(i)
                                t = t.set_column(i, field, pa.array(vals, type=field.type))
                            n_file += sum(1 for e in eps if e in updates)
                        w.write_table(t)
            if pq.read_metadata(tmp).num_rows != n_rows:
                raise OSError(f"rewritten {path} lost rows")
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        changed += n_file
    return changed


def apply_video_patch(out_root: str, patch_root: str) -> dict[str, Any]:
    """Copy freshly rendered videos out of a patch render and over the holes in the dataset.

    A patch CANNOT be rendered into the dataset it repairs. The recorder numbers episodes by save
    order into a fresh dataset -- there is no "write this one at index 250" -- so a patch aimed at
    the real output would write episode 250's pixels to file-000 and destroy a good episode. It
    therefore renders into its own directory, and the intermediate's render_params carries
    src_episode_index for the remap back.

    Every file is checked for a moov before it is copied and again at the destination, and it lands
    via a temp file + os.replace, so a failure here can only leave the original hole -- never a
    half-written video where a whole one used to be.

    The patched episode's camera labels (observation.camera_intrinsics.camera:* and
    observation.camera_pose.camera:*, for the cameras the dataset declares) are written into its
    parquet rows from the patch, the same way, because the patch may frame the episode differently:
    the render applies one FOV per wave, so a hole re-rendered in a different wave gets a different
    one. An episode whose labels cannot be taken from the patch (a declared camera column missing,
    or different frames) keeps its hole.
    """
    import glob as _glob
    import shutil

    out: dict[str, Any] = {
        "episodes": 0,
        "videos": 0,
        "label_rows": 0,
        "problems": 0,
        "skipped": [],
    }
    for pdir in sorted(_glob.glob(os.path.join(patch_root, "problem_*"))):
        problem = os.path.basename(pdir)
        touched = False
        for split in SPLITS:
            sdir = os.path.join(pdir, split)
            rp_path = os.path.join(sdir, "meta", "render_params.json")
            if not os.path.isdir(sdir) or not os.path.exists(rp_path):
                continue
            try:
                with open(rp_path) as fh:
                    rp = json.load(fh)
            except (OSError, ValueError) as e:
                out["skipped"].append(f"{problem}/{split}: unreadable render_params ({e})")
                continue
            feats = [
                os.path.basename(d)
                for d in _glob.glob(os.path.join(sdir, "videos", "observation.*"))
            ]
            # Only the video features the dataset declares: a patch rendered without the dataset's
            # --skip_cameras (render_params from before it was recorded) also produces the skipped
            # cameras, and copying those would add streams info.json does not list.
            try:
                with open(os.path.join(out_root, problem, split, "meta", "info.json")) as fh:
                    tfeats = json.load(fh).get("features") or {}
            except (OSError, ValueError):
                tfeats = {}
            declared = {
                k for k, v in tfeats.items() if isinstance(v, dict) and v.get("dtype") == "video"
            }
            if declared:
                for feat in sorted(set(feats) - declared):
                    out["skipped"].append(
                        f"{problem}/{split}/{feat}: not a video feature of the "
                        f"dataset's info.json; not copied"
                    )
                feats = [f for f in feats if f in declared]
            tfiles = _split_parquets(os.path.join(out_root, problem, split))
            try:
                lcols = camera_label_columns(tfiles, tfeats)
                plabels = read_camera_labels(_split_parquets(sdir), lcols) if lcols else {}
                tframes = episode_frames(tfiles) if lcols else {}
            except Exception as e:  # noqa: BLE001
                out["skipped"].append(
                    f"{problem}/{split}: camera labels unreadable "
                    f"({type(e).__name__}: {e}); kept the holes"
                )
                continue
            pending: CameraLabels = {}
            patched: dict[int, dict[str, Any]] = {}
            for ep in rp.get("episodes", []):
                if ep.get("split", split) != split:
                    continue
                src_ep = ep.get("src_episode_index")
                if src_ep is None:
                    out["skipped"].append(f"{problem}/{split}: episode without src_episode_index")
                    continue
                out_ep, src_ep = int(ep["episode_index"]), int(src_ep)
                labels = plabels.get(out_ep, {})
                if lcols:
                    lacking = [c for c in lcols if c not in labels]
                    if lacking:
                        out["skipped"].append(
                            f"{problem}/{split}: patch episode for src episode "
                            f"{src_ep} has no {lacking}; kept the hole"
                        )
                        continue
                    if any(set(labels[c]) != tframes.get(src_ep, set()) for c in lcols):
                        out["skipped"].append(
                            f"{problem}/{split}: patch frames for src episode "
                            f"{src_ep} differ from the dataset's; kept the hole"
                        )
                        continue
                copied = 0
                for feat in feats:
                    src = video_path(patch_root, problem, split, feat, out_ep)
                    if not os.path.exists(src):
                        out["skipped"].append(
                            f"{problem}/{split}/{feat}: no patch video for src episode {src_ep}"
                        )
                        continue
                    if not has_moov(src):
                        out["skipped"].append(
                            f"{problem}/{split}/{feat}: patch video for src "
                            f"episode {src_ep} has no moov (truncated); "
                            f"kept the hole"
                        )
                        continue
                    dst = video_path(out_root, problem, split, feat, src_ep)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    tmp = dst + ".patchtmp"
                    try:
                        shutil.copyfile(src, tmp)
                        if os.path.getsize(tmp) != os.path.getsize(src) or not has_moov(tmp):
                            os.unlink(tmp)
                            out["skipped"].append(
                                f"{problem}/{split}/{feat}: copy of src episode "
                                f"{src_ep} did not verify; kept the hole"
                            )
                            continue
                        os.replace(tmp, dst)
                    except OSError as e:
                        out["skipped"].append(f"{problem}/{split}/{feat}: {type(e).__name__}: {e}")
                        with contextlib.suppress(OSError):
                            os.unlink(tmp)
                        continue
                    copied += 1
                if copied:
                    out["videos"] += copied
                    out["episodes"] += 1
                    touched = True
                    rec = dict(ep)
                    rec["episode_index"] = src_ep  # renumber into the target's space
                    rec["patched"] = True
                    patched[src_ep] = rec
                    if labels:
                        pending[src_ep] = labels
            if pending:
                try:
                    out["label_rows"] += write_camera_labels(tfiles, pending)
                except Exception as e:  # noqa: BLE001
                    out["skipped"].append(
                        f"{problem}/{split}: camera labels NOT written for src "
                        f"episode(s) {sorted(pending)} ({type(e).__name__}: "
                        f"{e}); their new videos disagree with the parquet"
                    )
            if patched:
                merge_patched_render_params(out_root, problem, split, patched)
        if touched:
            out["problems"] += 1
    return out


def write_patch_tsv(path: str, rows: Sequence[dict[str, Any]]) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("problem\tsplit\tepisode\n")
        for r in rows:
            fh.write(f"{r['problem']}\t{r['split']}\t{r['episode']}\n")
    return len(rows)
