"""    python scripts/render/test_corrupt_source_skip.py

A problem whose every source parquet is corrupt has nothing to render. render.py used to treat
that as an episode-enumeration bug and raise SystemExit, which killed the whole fragment.

load_episodes now records what it skipped, so "dead source" and "broken enumeration" stay
distinguishable: the first skips the problem, the second must still fail loudly.

Section 6 covers the other half: skipping is not enough. A skipped problem that wrote no
render_params.completed=true marker looks like one that never ran, so the merge gate keeps flagging
it. The skip therefore has to finalize the problem as completed-with-zero-episodes.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toyblocks.domain_randomization import episodes as dr
from toyblocks.domain_randomization.episodes import load_episodes

fails = []


def check(n, got, want):
    if got == want:
        print(f"  PASS  {n}")
    else:
        print(f"  FAIL  {n}\n        got : {got}\n        want: {want}")
        fails.append(n)


def mkds(root: Path, files: dict) -> Path:
    """files: name -> bytes ('GOOD' writes a real parquet)."""
    d = root / "ds"
    (d / "data" / "chunk-000").mkdir(parents=True)
    (d / "meta").mkdir(exist_ok=True)
    (d / "meta" / "info.json").write_text(json.dumps({"total_episodes": len(files)}))
    for nm, content in files.items():
        p = d / "data" / "chunk-000" / nm
        if content == "GOOD":
            import numpy as np
            import pandas as pd
            n = 3
            pd.DataFrame({
                "episode_index": [0] * n, "frame_index": list(range(n)),
                "observation.state.joint_position": [np.zeros(7, np.float32)] * n,
                "observation.state.gripper_position": [np.float32(0)] * n,
            }).to_parquet(p)
        else:
            p.write_bytes(content)
    return d


print("1. every parquet corrupt -> 0 episodes AND the skip is recorded")
with tempfile.TemporaryDirectory() as td:
    d = mkds(Path(td), {"file-000.parquet": b"not a parquet at all"})
    eps = load_episodes(d, True, None)
    check("no episodes", len(eps), 0)
    check("skip recorded (this is what stops the FATAL)", len(dr.LAST_SKIPPED_PARQUET), 1)

print("2. NO parquet at all -> 0 episodes and NO skip (enumeration bug must still fail loudly)")
with tempfile.TemporaryDirectory() as td:
    d = mkds(Path(td), {})
    eps = load_episodes(d, True, None)
    check("no episodes", len(eps), 0)
    check("nothing recorded", len(dr.LAST_SKIPPED_PARQUET), 0)

print("3. the record RESETS between calls (stale state would skip a healthy problem)")
with tempfile.TemporaryDirectory() as td:
    bad = mkds(Path(td) / "a", {"file-000.parquet": b"junk"})
    load_episodes(bad, True, None)
    check("dirty after the bad load", len(dr.LAST_SKIPPED_PARQUET), 1)
    good = mkds(Path(td) / "b", {"file-000.parquet": "GOOD"})
    eps = load_episodes(good, True, None)
    check("good load returns episodes", len(eps), 1)
    check("record cleared", len(dr.LAST_SKIPPED_PARQUET), 0)

print("4. partial corruption still yields the readable episodes")
with tempfile.TemporaryDirectory() as td:
    d = mkds(Path(td), {"file-000.parquet": "GOOD", "file-001.parquet": b"junk"})
    eps = load_episodes(d, True, None)
    check("kept the readable one", len(eps), 1)
    check("and recorded the bad one", len(dr.LAST_SKIPPED_PARQUET), 1)

print("5. render.py's decision order: corrupt-skip is checked BEFORE the FATAL")
src = (Path(__file__).resolve().parent / "render.py").read_text()
i_guard = src.index("if not episodes or not any(e.get(\"_render\") for e in episodes):")
# Window must reach past the skip branch to the FATAL below it. Sized from the guard to the end of
# the enclosing check rather than a fixed byte count, which went stale the moment the skip branch
# grew a finalize call.
blk = src[i_guard:i_guard + 4000]
check("skip branch precedes _FRAGMENT_PRUNED",
      blk.index("if _skipped_parquet:") < blk.index("if _FRAGMENT_PRUNED:"), True)
check("_dr_episodes imported", "_dr_episodes" in src, True)
check("skips are accumulated per problem", "_skipped_parquet.extend" in src, True)

print("6. a skipped problem must finalize, or the merge gate flags it as never run")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import completion  # noqa: E402
from toyblocks.domain_randomization.render_params import write_render_params  # noqa: E402

_SOURCES = [("/src/p/blocks_success", True), ("/src/p/blocks_failure", False)]
_REASON = "every source parquet unreadable (2 file(s), e.g. file-000.parquet)"
_FEAT = "observation.images.camera:front_camera"


def _mark_empty(root: Path, prob: str) -> Path:
    """What render.py's skip branch writes for a problem with no readable source."""
    out = root / prob
    write_render_params(str(out), {"out_dir": str(out), "sources": _SOURCES}, {}, 0, False, {}, [],
                        {}, completed=True, total_episodes=0, verbose=False, empty_reason=_REASON)
    return out


def _mk_rendered(root: Path, prob: str, n: int = 3) -> None:
    split = root / prob / "blocks_success"
    (split / "meta").mkdir(parents=True)
    (split / "meta" / "info.json").write_text(json.dumps(
        {"total_episodes": n, "features": {_FEAT: {"dtype": "video"}}}))
    (split / "meta" / "render_params.json").write_text(json.dumps(
        {"completed": True, "episodes_recorded": n}))
    for e in range(n):
        v = split / "videos" / _FEAT / f"chunk-{e // 1000:03d}"
        v.mkdir(parents=True, exist_ok=True)
        (v / f"file-{e % 1000:03d}.mp4").write_text("x")


with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    out = _mark_empty(root, "problem_corrupt")
    check("marker written into BOTH split meta dirs",
          sorted(q.relative_to(out).as_posix() for q in out.rglob("render_params.json")),
          ["blocks_failure/meta/render_params.json", "blocks_success/meta/render_params.json"])
    rp = json.loads((out / "blocks_success" / "meta" / "render_params.json").read_text())
    check("completed=true", rp.get("completed"), True)
    check("with zero episodes", rp.get("episodes_recorded"), 0)
    check("and why it is empty, on disk", "unreadable" in (rp.get("empty_reason") or ""), True)

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    _mk_rendered(root, "problem_ok")
    _mark_empty(root, "problem_corrupt")
    it = [{"problems": ["problem_ok", "problem_corrupt"]}]
    check("merge gate accepts an empty-but-finished problem",
          completion.scan_missing_problems(str(root), it), [])
    check("and finds no missing videos", completion.scan_missing_videos(str(root), it), [])
    # the case scan_missing_problems was written for must still fire
    check("a problem no worker ever ran is STILL flagged",
          completion.scan_missing_problems(str(root), [{"problems": ["problem_ok", "problem_never_ran"]}]),
          ["problem_never_ran"])

print()
print("ALL PASS" if not fails else f"{len(fails)} FAILURE(S): {fails}")
sys.exit(1 if fails else 0)
