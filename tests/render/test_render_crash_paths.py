"""Crash paths that used to cost hours or ship broken output.

- A corrupt source meta/tasks.parquet was byte-copied into the output by passthrough and the
  problem marked complete (found by a local end-to-end run): it is now refused before rendering,
  only for sources the job renders from.
- An uncaught error (or a "[render] FATAL" SystemExit) in render.py ended in Isaac's teardown,
  which hangs until the stall watchdog (up to an hour); it now exits at once and stops
  its child processes.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
RENDER = ROOT / "scripts" / "render" / "render.py"
# read from source: importing the encoder needs PyAV and LeRobot, which the CPU lane lacks
ENCODER = ROOT / "src" / "toyblocks" / "vecgen" / "recording" / "_video_encoder.py"
EPISODE_NOT_SAVED: str = next(
    ast.literal_eval(n.value)
    for n in ast.parse(ENCODER.read_text()).body
    if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "EPISODE_NOT_SAVED" for t in n.targets)
)


def _source(name: str) -> str:
    tree = ast.parse(RENDER.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(RENDER.read_text(), node)


def _load(name: str) -> Any:
    ns: dict[str, Any] = {"os": os, "sys": sys, "Dict": dict, "List": list, "Any": Any}
    exec(_source(name), ns)
    return ns[name]


check_source_task_tables = _load("check_source_task_tables")


def _ds(root: Path, corrupt: bool) -> Path:
    meta = root / "blocks_success" / "meta"
    meta.mkdir(parents=True)
    pq.write_table(pa.table({"task_index": [0, 1], "task": ["stack a on b", "flip c"]}),
                   meta / "tasks.parquet")
    if corrupt:
        p = meta / "tasks.parquet"
        p.write_bytes(p.read_bytes()[:-64])
    return root / "blocks_success"


def test_readable_task_table_passes(tmp_path: Path) -> None:
    check_source_task_tables([str(_ds(tmp_path, corrupt=False))])


def test_corrupt_task_table_is_refused(tmp_path: Path) -> None:
    src = _ds(tmp_path, corrupt=True)
    with pytest.raises(ValueError, match="unreadable"):
        check_source_task_tables([str(src)])


def test_missing_task_table_is_not_an_error(tmp_path: Path) -> None:
    check_source_task_tables([str(tmp_path / "nowhere")])


def test_only_rendered_sources_are_checked() -> None:
    """A corrupt table in a split the job renders nothing from never reaches the output (passthrough
    copies only into splits that were written), so it must not fail the problem."""
    src = _source("replay_job")
    loop_end = src.index("episodes.extend(eps)")
    assert "_rendered_sources.append(ds_path)" in src[:loop_end]
    assert "check_source_task_tables(_rendered_sources)" in src[loop_end:]
    assert src.count("check_source_task_tables(") == 1


def test_uncaught_error_exits_at_once_and_stops_children(tmp_path: Path) -> None:
    script = tmp_path / "crash.py"
    marker = tmp_path / "child_alive"
    script.write_text(textwrap.dedent(f"""
        import multiprocessing, os, sys, time
        {textwrap.indent(_source("_exit_fast_on_crash"), "        ").strip()}

        def child(path):
            while True:
                open(path, "w").write(str(time.time()))
                time.sleep(0.1)

        if __name__ == "__main__":
            multiprocessing.Process(target=child, args=({str(marker)!r},)).start()
            time.sleep(0.5)
            try:
                raise RuntimeError("boom")
            except Exception:
                _exit_fast_on_crash()
            time.sleep(60)          # never reached: a hung teardown stands in here
    """))
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30)
    assert p.returncode == 1 and "RuntimeError: boom" in p.stderr
    assert time.monotonic() - t0 < 10
    last = marker.stat().st_mtime
    time.sleep(0.5)
    assert marker.stat().st_mtime == last, "the child process kept running"


def _main_block() -> str:
    """The module's last `if __name__ == "__main__":` (the first starts the encoder forkserver)."""
    text = RENDER.read_text()
    node = [n for n in ast.parse(text).body if isinstance(n, ast.If)
            and "__main__" in ast.get_source_segment(text, n.test)][-1]
    return ast.get_source_segment(text, node)


@pytest.mark.parametrize("raise_, rc, fast", [
    ('raise SystemExit("[render] FATAL: fragment selected p but none matched")', 1, True),
    ("raise SystemExit(3)", 3, True),
    ("raise SystemExit(0)", 0, False),
    ("return None", 0, False),
])
def test_main_exits_fast_on_any_failure(tmp_path: Path, raise_: str, rc: int, fast: bool) -> None:
    """main()'s refusals raise SystemExit after Isaac is up; only a clean exit may take teardown."""
    script = tmp_path / "main.py"
    script.write_text(textwrap.dedent(f"""
        import multiprocessing, os, sys, time
        {textwrap.indent(_source("_exit_fast_on_crash"), "        ").strip()}

        def child():
            time.sleep(60)

        def main():
            multiprocessing.Process(target=child, daemon=True).start()
            {raise_}

        @__import__("atexit").register
        def teardown():                     # stands in for Isaac's hang-prone shutdown
            print("TEARDOWN", flush=True)

        {textwrap.indent(_main_block(), "        ").strip()}
    """))
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30)
    assert p.returncode == rc
    assert ("TEARDOWN" not in p.stdout) == fast
    assert time.monotonic() - t0 < 10
    if "FATAL" in raise_:
        assert "[render] FATAL: fragment selected" in p.stderr


def test_an_episode_whose_rows_were_not_saved_fails_the_problem() -> None:
    """A lost episode renumbers the rest of its split, so a video patch cannot repair it: render
    marks the problem incomplete even without --fail_on_video_defects (keyed on the encoder's own
    reason string)."""
    src = _source("replay_job")
    # checked right after the recorder finalizes, before anything reads the output back (the
    # reorder of sorted waves, passthrough): a write error can leave its data file unreadable
    fin, gate, reorder = (src.index("recorder.finalize()"), src.index("startswith(EPISODE_NOT_SAVED)"),
                          src.index("reorder_split_episodes("))
    assert fin < gate < reorder
    assert "completed=False" in src[gate:reorder] and "return" in src[gate:reorder]
    # an encoder killed before finalizing never closed its parquet, and defect rows that never
    # reached the sidecar may be lost episodes: same path, never read back
    assert "_writer_force_terminated" in src[fin:reorder]
    assert "recorder.video_defects()" in src[fin:reorder]


def test_a_torn_defect_line_does_not_hide_a_lost_episode(tmp_path: Path) -> None:
    read = _load("_read_video_defects")
    read.__globals__.update(json=json, EPISODE_NOT_SAVED=EPISODE_NOT_SAVED)
    ok = json.dumps({"episode": 0, "feature": "f", "why": "publish failed: x"})
    lost = json.dumps({"episode": 1, "feature": "f", "why": f"{EPISODE_NOT_SAVED} (OSError)"})
    (tmp_path / "_video_defects.jsonl").write_text(ok + "\n" + '{"episode": 1, "feat' + lost + "\n" + ok + "\n")
    rows = read(str(tmp_path))
    assert len(rows) == 3 and rows[1]["why"].startswith(EPISODE_NOT_SAVED)
    assert "import EPISODE_NOT_SAVED" in RENDER.read_text()


def _split(root: Path, n_videos: int, total_episodes: int) -> None:
    pq.write_table(pa.table({"episode_index": list(range(n_videos))}),
                   _mk(root / "blocks_success/data/chunk-000/file-000.parquet"))
    _mk(root / "blocks_success/meta/info.json").write_text(json.dumps({"total_episodes": total_episodes}))
    for e in range(n_videos):
        _mk(root / f"blocks_success/videos/cam/chunk-000/file-{e:03d}.mp4").write_bytes(b"x")


def _mk(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def test_fewer_saved_episodes_than_recorded_is_fatal(tmp_path: Path) -> None:
    """Without the encoder's own record of the loss (its sidecar append can fail too), a lost
    episode looked like one missing video at the END of the split, patchable, while every episode
    after the lost one described the wrong rows."""
    verify = _load("_verify_problem_outputs")
    verify.__globals__.update(json=json, re=re, Path=Path, List=list)
    records = [{"split": "blocks_success"}] * 3
    _split(tmp_path / "short", n_videos=2, total_episodes=2)
    fatal, _holes = verify(str(tmp_path / "short"), {}, records)
    assert fatal == ["blocks_success: 2 of 3 recorded episode(s) saved"]
    _split(tmp_path / "whole", n_videos=3, total_episodes=3)
    assert verify(str(tmp_path / "whole"), {}, records) == ([], [])
