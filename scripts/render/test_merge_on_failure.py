"""    python scripts/render/test_merge_on_failure.py

make_partial_dataset merges a run's WHOLE problems and never selects a finished problem with
holes.

The merge script is stubbed (it records what it was given); the selection runs for real against
the on-disk shapes render.py writes.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_partial_dataset as mpd  # noqa: E402
from make_partial_dataset import completed_problems, drop_holed  # noqa: E402

FEAT = "observation.images.camera:front_camera"
MOOV = b"\x00\x00\x00\x08moov"                          # a box walk that reaches a moov
NO_MOOV = b"\x00\x00\x00\x10mdat" + b"\x00" * 8          # killed mid-flush: mdat only
_failures = []


def _check(name, got, want):
    if got == want:
        print(f"  PASS  {name}")
        return
    print(f"  FAIL  {name}\n        got : {got}\n        want: {want}")
    _failures.append(name)


def _problem(root: Path, name: str, eps: int, *, completed=True, videos=None, defects=(),
             status=None, body=b"x", split="blocks_success"):
    bs = root / name / split
    (bs / "meta").mkdir(parents=True)
    (bs / "data").mkdir()
    rp = {"completed": completed, "episodes_recorded": eps, "video_defects": list(defects),
          "status": status or ("complete" if completed and not defects else "failed")}
    (bs / "meta" / "render_params.json").write_text(json.dumps(rp))
    (bs / "meta" / "info.json").write_text(json.dumps(
        {"total_episodes": eps, "features": {FEAT: {"dtype": "video"}}}))
    chunk = bs / "videos" / FEAT / "chunk-000"
    chunk.mkdir(parents=True)
    for e in (range(eps) if videos is None else videos):
        (chunk / f"file-{e:03d}.mp4").write_bytes(body)


def main():
    print("A: only whole problems are selected")
    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        _problem(r, "problem_whole", 3)
        _problem(r, "problem_defects", 3, videos=[0, 1],
                 defects=[{"episode": 2, "feature": FEAT, "why": "no moov"}],
                 status="incomplete_videos")
        _problem(r, "problem_status_only", 3, status="incomplete_videos")
        _problem(r, "problem_disk_hole", 3, videos=[0, 2])         # render_params says complete
        _problem(r, "problem_rendering", 2, completed=False)
        whole, holed = drop_holed(r, completed_problems(r))
        _check("whole problem kept", [n for n, _, _ in whole], ["problem_whole"])
        _check("recorded defects, incomplete_videos status and on-disk holes all excluded", holed,
               ["problem_defects", "problem_disk_hole", "problem_status_only"])

    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        # whole on disk, but its render_params still carries a row the patch did not clear
        _problem(r, "problem_stale_rows", 2, body=MOOV, status="incomplete_videos",
                 defects=[{"episode": 7, "feature": FEAT, "why": "no moov"}])
        _problem(r, "problem_stale_rows_truncated", 2, body=NO_MOOV, status="incomplete_videos",
                 defects=[{"episode": 1, "feature": FEAT, "why": "no moov"}])
        _problem(r, "problem_failure_hole", 2, body=MOOV)
        _problem(r, "problem_failure_hole", 2, videos=[0], split="blocks_failure")
        whole, holed = drop_holed(r, completed_problems(r))
        _check("only blocks_success is judged; stale rows over whole files are kept",
               [n for n, _, _ in whole], ["problem_failure_hole", "problem_stale_rows"])
        _check("a flagged problem with a moov-less file is still excluded", holed,
               ["problem_stale_rows_truncated"])

    print("A2: staging holds exactly the selection, fully linked")
    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        src, out = r / "out", r / "merged" / "ds_PARTIAL"
        src.mkdir()
        _problem(src, "problem_a", 2)
        _problem(src, "problem_b", 2)
        _problem(src, "problem_holed", 2, videos=[0])
        staging = Path(str(out) + "_staging")
        (staging / "problem_unselected" / "blocks_success" / "meta").mkdir(parents=True)
        (staging / "problem_unselected" / "blocks_success" / "meta" / "info.json").write_text("{}")
        (staging / "problem_holed" / "blocks_success" / "meta").mkdir(parents=True)  # pre-fix run
        stale = staging / "problem_b" / "blocks_success" / "meta"
        stale.mkdir(parents=True)                            # a copy, not a link: stale snapshot
        (stale / "render_params.json").write_text("{}")
        (staging / ".problem_a.partial" / "blocks_success").mkdir(parents=True)  # killed cp -al
        merge_stub = r / "merge_stub.py"
        merge_stub.write_text("import json, os, sys\n"
                              "a = sys.argv[1:]\n"
                              "d = a[a.index('--input_dirs') + 1]\n"
                              "json.dump(sorted(os.listdir(d)), open(os.environ['STAGED_LOG'], 'w'))\n")
        os.environ["STAGED_LOG"] = str(r / "staged.json")
        real_merge, real_argv = mpd.MERGE, sys.argv
        mpd.MERGE = merge_stub
        try:
            sys.argv = ["make_partial_dataset.py", "--src", str(src), "--output", str(out),
                        "--all_completed", "--python", sys.executable]
            rc = mpd.main()
        finally:
            mpd.MERGE, sys.argv = real_merge, real_argv
        _check("merge ran", rc, 0)
        _check("the merge saw exactly the whole problems",
               json.loads((r / "staged.json").read_text()), ["problem_a", "problem_b"])
        _check("each staged problem is a link of the live one",
               all(os.path.samefile(staging / p / "blocks_success" / "meta" / "render_params.json",
                                    src / p / "blocks_success" / "meta" / "render_params.json")
                   for p in ("problem_a", "problem_b")), True)
        _check("source files untouched", sorted(os.listdir(src)),
               ["problem_a", "problem_b", "problem_holed"])

        (staging / "notes.txt").write_text("mine")
        try:
            sys.argv = ["make_partial_dataset.py", "--src", str(src), "--output", str(out),
                        "--all_completed", "--python", sys.executable]
            mpd.MERGE = merge_stub
            mpd.main()
            refused = False
        except SystemExit:
            refused = True
        finally:
            mpd.MERGE, sys.argv = real_merge, real_argv
        _check("a staging dir holding foreign files is never cleared", refused, True)
        _check("  and the foreign file survives", (staging / "notes.txt").exists(), True)
        try:
            sys.argv = ["make_partial_dataset.py", "--src", str(src), "--output", str(out),
                        "--all_completed", "--staging", str(src / "problem_a")]
            mpd.main()
            refused = False
        except SystemExit:
            refused = True
        finally:
            sys.argv = real_argv
        _check("--staging inside --src is refused", refused, True)

    print()
    if _failures:
        print(f"{len(_failures)} FAILURE(S): {_failures}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
