"""--label-done-hold: a recording's final hold becomes the high-level "done" step.

The rule mirrors the relabel the nov02 *_done_N1 datasets were made with (meta/done_label.json):
the trailing frames holding one action.joint_target before the final frame (at most 26) plus the
final frame. Tails are joined across data files; natively recorded "done" steps are kept; a run
that is interrupted part-way is completed exactly by the next one; a data file that cannot be read
leaves the dataset untouched.
"""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from toyblocks.data_annotation import annotate_target_xy as at


def _episode(ep: int, n: int, hold: int, hl: str = "pnp_table") -> dict:
    jt = [np.full(8, float(i), np.float32) for i in range(n)]
    for i in range(n - 1 - hold, n - 1):          # constant target over the hold
        jt[i] = np.full(8, -1.0, np.float32)
    jt[-1] = np.full(8, 99.0, np.float32)         # the final frame differs, as recorded
    return {"episode_index": [ep] * n, "frame_index": list(range(n)),
            "action.joint_target": [list(map(float, v)) for v in jt],
            "action.high_level_action": [hl] * n, "action.high_level_args": ['["robot","b1","b2"]'] * n,
            "action.low_level_action": ["place_traj"] * n, "action.low_level_args": ["{}"] * n,
            "observation.state.object_pose.b1": [[0.5, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]] * n}


def _write(path: Path, parts: list[dict]) -> Path:
    cols = {k: sum((p[k] for p in parts), []) for k in parts[0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path)
    return path


def _slice(d: dict, a: int, b: int) -> dict:
    return {k: v[a:b] for k, v in d.items()}


def _dataset(root: Path, native_done: bool = False) -> list[Path]:
    """ep0 (hold 30 -> 27 labelled) straddles file-000/file-001; ep1 (hold 9 -> 10) and ep2
    (optionally recorded with its own 5-frame 'done' step) sit in file-001."""
    ep0, ep1, ep2 = _episode(0, 80, 30), _episode(1, 50, 9), _episode(2, 40, 30)
    if native_done:
        ep2["action.high_level_action"][-5:] = ["done"] * 5
    f0 = _write(root / "data/chunk-000/file-000.parquet", [_slice(ep0, 0, 65)])
    f1 = _write(root / "data/chunk-000/file-001.parquet", [_slice(ep0, 65, 80), ep1, ep2])
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta/info.json").write_text(json.dumps({"features": {}}))
    return [f0, f1]


def _done_frames(root: Path) -> dict[int, list[int]]:
    df = pa.concat_tables([pq.read_table(p, columns=["episode_index", "frame_index",
                                                     "action.high_level_action"])
                           for p in sorted(root.glob("data/chunk-*/file-*.parquet"))]).to_pandas()
    d = df[df["action.high_level_action"] == "done"]
    return {int(e): sorted(g["frame_index"].astype(int)) for e, g in d.groupby("episode_index")}


EXPECTED = {0: list(range(53, 80)), 1: list(range(40, 50)), 2: list(range(13, 40))}


@pytest.fixture(autouse=True)
def _nominal_camera(monkeypatch):
    monkeypatch.setattr(at, "_allow_nominal_camera", True)


def test_starts_join_split_episodes(tmp_path: Path) -> None:
    f0, f1 = _dataset(tmp_path, native_done=True)
    per_file, summary, natives = at.done_hold_starts([f0, f1])
    assert per_file[f0] == {0: 53} and per_file[f1] == {0: 53, 1: 40}
    assert natives == [2] and summary["episodes_already_done"] == 1
    assert summary["frames_labelled"] == 27 + 10
    assert summary["frames_per_episode_hist"] == {"10": 1, "27": 1}
    # with an explicit (empty) native set, earlier "done" frames are re-derived
    per_file, _, natives = at.done_hold_starts([f0, f1], native=set())
    assert natives == [] and per_file[f1][2] == 13


def test_full_run_and_columns(tmp_path: Path) -> None:
    _dataset(tmp_path)
    assert at.process_trajectory(tmp_path, 1, label_done=True)
    assert _done_frames(tmp_path) == EXPECTED
    t = pa.concat_tables([pq.read_table(p) for p in sorted(tmp_path.glob("data/*/*.parquet"))])
    done = t.to_pandas().query("`action.high_level_action` == 'done'")
    assert (done["action.low_level_action"] == "done").all()
    assert (done["action.high_level_args"] == "").all()
    assert (done["action.low_level_args"] == '{"ll_action_name": "done"}').all()
    assert (done["goal.action"] == "done").all()
    rec = json.loads((tmp_path / "meta/done_label.json").read_text())
    assert rec["status"] == "complete" and rec["frames_labelled"] == 27 + 10 + 27
    assert not list(tmp_path.rglob(".*.tmp"))


@pytest.mark.parametrize("written_first", [0, 1])
def test_interrupted_run_is_completed_by_the_rerun(tmp_path: Path, monkeypatch, written_first) -> None:
    """A preemption/OOM mid pass 2 (one file rewritten, the other not) must not leave the split
    episode half-labelled: the rerun sees the in-progress record and re-derives."""
    files = _dataset(tmp_path)
    real = at._process_single_parquet

    def dies_after_one(pf, done_from=None):
        if pf == files[1 - written_first]:          # this file is "not yet written"
            other = files[written_first]
            per_file, _, _ = at.done_hold_starts(files, native=set())
            real(other, per_file.get(other))
            raise SystemExit("preempted")           # escapes process_trajectory like a kill
        return None

    monkeypatch.setattr(at, "_process_single_parquet", dies_after_one)
    with pytest.raises(SystemExit):
        at.process_trajectory(tmp_path, 1, label_done=True)
    assert json.loads((tmp_path / "meta/done_label.json").read_text())["status"] == "in_progress"
    monkeypatch.setattr(at, "_process_single_parquet", real)
    assert at.process_trajectory(tmp_path, 1, label_done=True)
    assert _done_frames(tmp_path) == EXPECTED


def test_native_done_survives_reruns(tmp_path: Path) -> None:
    _dataset(tmp_path, native_done=True)
    for _ in range(2):
        assert at.process_trajectory(tmp_path, 1, label_done=True)
        assert _done_frames(tmp_path) == {0: EXPECTED[0], 1: EXPECTED[1], 2: list(range(35, 40))}
    rec = json.loads((tmp_path / "meta/done_label.json").read_text())
    assert rec["native_episodes"] == [2]


def test_rerun_is_idempotent(tmp_path: Path) -> None:
    _dataset(tmp_path)
    assert at.process_trajectory(tmp_path, 1, label_done=True)
    first = _done_frames(tmp_path)
    assert at.process_trajectory(tmp_path, 1, label_done=True)
    assert _done_frames(tmp_path) == first == EXPECTED
    assert at._done_labelled(tmp_path)


@pytest.mark.parametrize("bad", [0, 1])
def test_unreadable_file_leaves_the_dataset_untouched(tmp_path: Path, bad: int) -> None:
    """Without one file, ep0's done step would be cut from its other half and that file's native
    episodes forgotten; once the file reads again (a transient error) the rerun is exact."""
    files = _dataset(tmp_path, native_done=True)
    before = [f.read_bytes() for f in files] + [(tmp_path / "meta/info.json").read_bytes()]
    files[bad].write_bytes(before[bad][:-64])
    assert not at.process_trajectory(tmp_path, 1, label_done=True)
    assert files[1 - bad].read_bytes() == before[1 - bad]
    assert (tmp_path / "meta/info.json").read_bytes() == before[2]
    assert not (tmp_path / "meta/done_label.json").exists() and not at._done_labelled(tmp_path)
    files[bad].write_bytes(before[bad])
    assert at.process_trajectory(tmp_path, 1, label_done=True)
    assert _done_frames(tmp_path) == {0: EXPECTED[0], 1: EXPECTED[1], 2: list(range(35, 40))}


def test_a_file_that_fails_to_write_leaves_the_relabel_pending(tmp_path: Path, monkeypatch) -> None:
    """Pass 2 skipping a file would leave ep0's done step half-applied: the run fails loudly, the
    record stays in progress, and the rerun finishes it exactly."""
    files = _dataset(tmp_path, native_done=True)
    real = at._process_single_parquet

    def enospc_on_file0(pf, done_from=None):
        if pf == files[0]:
            raise OSError(28, "No space left on device")
        return real(pf, done_from)

    monkeypatch.setattr(at, "_process_single_parquet", enospc_on_file0)
    assert not at.process_trajectory(tmp_path, 1, label_done=True)
    assert not at._done_labelled(tmp_path)
    monkeypatch.setattr(at, "_process_single_parquet", real)
    assert at.process_trajectory(tmp_path, 1, label_done=True)
    assert _done_frames(tmp_path) == {0: EXPECTED[0], 1: EXPECTED[1], 2: list(range(35, 40))}
    assert at._done_labelled(tmp_path)


def test_record_from_before_native_episodes_with_skipped_files_is_refused(tmp_path: Path) -> None:
    _dataset(tmp_path)
    rec = tmp_path / "meta/done_label.json"
    rec.write_text(json.dumps({"files_skipped": 1, "episodes_labelled": 2}))
    assert not at._done_labelled(tmp_path)              # --skip-existing does not skip it either
    before = [p.read_bytes() for p in sorted(tmp_path.glob("data/*/*.parquet"))]
    assert not at.process_trajectory(tmp_path, 1, label_done=True)
    assert [p.read_bytes() for p in sorted(tmp_path.glob("data/*/*.parquet"))] == before


def test_record_from_before_native_episodes_counts_as_finished(tmp_path: Path) -> None:
    """Such a record was only written after a finished run: every "done" frame then present stays."""
    _dataset(tmp_path, native_done=True)
    assert at.process_trajectory(tmp_path, 1, label_done=True)
    first = _done_frames(tmp_path)
    rec = tmp_path / "meta/done_label.json"
    legacy = {k: v for k, v in json.loads(rec.read_text()).items()
              if k not in ("status", "native_episodes")}
    rec.write_text(json.dumps(legacy))
    assert at._done_labelled(tmp_path)
    assert at.process_trajectory(tmp_path, 1, label_done=True)
    assert _done_frames(tmp_path) == first
    assert json.loads(rec.read_text())["status"] == "complete"


def test_no_joint_target_is_a_noop(tmp_path: Path) -> None:
    ep = _episode(0, 30, hold=10)
    del ep["action.joint_target"]
    f = _write(tmp_path / "file-000.parquet", [ep])
    per_file, summary, _ = at.done_hold_starts([f])
    assert per_file[f] == {} and summary["episodes_labelled"] == 0
