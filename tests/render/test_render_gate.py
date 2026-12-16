"""The render completion gate and the merge inputs, on fake trees (CPU-only).

The gate decides whether the render stage may be marked complete; once it is, merge reads only
render/out/job_*, so a problem missing from any pass would silently leave the dataset. The last
section drives main() itself over a fake experiment, with the stage scripts and the local slot
pool replaced.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "scripts/datagen/run_datagen_pipeline.py"
CAMTEST = ROOT / "tests/fixtures/render_flags/render_flags_camtest.yaml"
PLAIN = ROOT / "src/toyblocks/domain_randomization/flags/render_flags_plain.yaml"


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_rdp_gate", PIPELINE)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules["_rdp_gate"] = m
    spec.loader.exec_module(m)
    return m


def _info(d: Path, split: str = "blocks_success") -> None:
    meta = d / split / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text("{}")


def _params(d: Path, payload: dict[str, Any], split: str = "blocks_success") -> None:
    meta = d / split / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "render_params.json").write_text(json.dumps(payload))


def _shipped(out: Path, problem: str) -> None:
    _params(out / problem, {"completed": True, "episodes_recorded": 4})
    _info(out / problem)


def _unrenderable(out: Path, problem: str) -> None:
    _params(out / problem, {"completed": True, "episodes_recorded": 0, "empty_reason": "bad_size"})


@pytest.fixture()
def tree(mod: ModuleType, tmp_path: Path) -> dict[str, Any]:
    """execution/ with 3 mergeable problems, one crashed stub and one failure-only problem;
    two passes (job_a, job_b) rendered for execution job job_0001."""
    execution = tmp_path / "execution"
    for p in ("problem_a", "problem_b", "problem_e"):
        _info(execution / p)
    (execution / "problem_c").mkdir()                      # crashed: mkdir'd before the job
    _info(execution / "problem_d", split="blocks_failure")  # failure-only
    render_dir = tmp_path / "render"
    out_a = render_dir / "out" / "job_a"
    out_b = render_dir / "out" / "job_b"
    for p in ("problem_a", "problem_b"):
        _shipped(out_a, p)
    _shipped(out_b, "problem_a")                    # problem_b never landed in pass b
    _unrenderable(out_a, "problem_e")
    _shipped(out_b, "problem_e")                    # worst across passes: unrenderable
    _params(out_a / "problem_d", {"completed": True, "episodes_recorded": 1},
            split="blocks_failure")
    _params(out_b / "problem_d", {"completed": True, "episodes_recorded": 1},
            split="blocks_failure")
    slugs = {"job_0001": ["problem_a", "problem_b", "problem_c", "problem_d", "problem_e"]}
    return {"execution": execution, "slugs": slugs, "render_dir": render_dir,
            "out_dirs": [out_a, out_b]}


def _local_report(mod: ModuleType, tree: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """(shipped, unrenderable, absent) over the problems a render owes, worst state across passes."""
    owed = mod.render_owed_problems(tree["execution"], tree["slugs"]["job_0001"])
    state = {p: mod.worst_render_state(mod.local_render_state(o, p) for o in tree["out_dirs"])
             for p in owed}
    return ([p for p in owed if state[p] == mod.RENDER_SHIPPED],
            [p for p in owed if state[p] == mod.RENDER_UNRENDERABLE],
            [p for p in owed if state[p] == mod.RENDER_ABSENT])


def test_the_gate_refuses_a_missing_problem_by_default(mod, tree):
    shipped, unrenderable, absent = _local_report(mod, tree)
    expected = set(mod.merge_shipped_problems(tree["execution"]))
    assert expected == {"problem_a", "problem_b", "problem_e"}
    gate = dict(expected=expected, execution_dir=str(tree["execution"]))
    assert mod.render_gate(shipped, unrenderable, absent, allow_missing=False, **gate) is False
    assert mod.render_gate(shipped, unrenderable, absent, allow_missing=True, **gate) is True


def test_unrenderable_alone_does_not_fail_the_gate(mod, tree):
    assert mod.render_gate(["problem_a"], ["problem_e"], [], {"problem_a", "problem_e"},
                           allow_missing=False, execution_dir="x") is True


def test_nothing_shipped_fails_even_when_missing_problems_are_allowed(mod):
    assert mod.render_gate([], [], ["problem_a"], {"problem_a"}, allow_missing=True,
                           execution_dir="x") is False
    assert mod.render_gate([], [], [], set(), allow_missing=True, execution_dir="x") is False


def test_absent_but_never_mergeable_is_ignored(mod):
    assert mod.render_gate(["problem_a"], [], ["problem_c"], {"problem_a"}, allow_missing=False,
                           execution_dir="x") is True


def test_merge_reads_every_pass_and_refuses_an_owed_one_that_is_missing(mod, tree):
    render_dir = tree["render_dir"]
    inputs, missing, stale = mod.render_merge_inputs([render_dir], {"job_a", "job_b"})
    assert [Path(d).name for d in inputs] == ["job_a", "job_b"]
    assert missing == set() and stale == []
    _inputs, missing, _stale = mod.render_merge_inputs([render_dir], {"job_a", "job_c"})
    assert missing == {"job_c"}


def test_merge_flags_job_dirs_no_owed_pass_produced(mod, tree):
    render_dir = tree["render_dir"]
    (render_dir / "out" / "job_old").mkdir(parents=True)
    _inputs, _missing, stale = mod.render_merge_inputs([render_dir], {"job_a", "job_b"})
    assert stale == ["job_old"]
    _inputs, _missing, stale = mod.render_merge_inputs([render_dir], set())
    assert stale == [], "a merge-only run owes nothing, so nothing is stale"


def test_the_gate_counts_a_problem_no_report_listed(mod):
    """A bookkeeping hole (a staging error swallowed after the problem was marked seen) must not
    let an executed problem leave the dataset unnoticed."""
    assert mod.render_gate(["problem_a"], [], [], {"problem_a", "problem_b"}, allow_missing=False,
                           execution_dir="x") is False


# ------------------------------------------------------------------------- main() end to end
class _Experiment:
    """main() over a fake experiment tree with every external effect replaced.

    ``run`` fakes the stage scripts, and nothing reaches a GPU.
    """

    PROBLEMS = ("problem_a", "problem_b")

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        spec = importlib.util.spec_from_file_location("_rdp_gate_main", PIPELINE)
        assert spec is not None and spec.loader is not None
        self.mod = importlib.util.module_from_spec(spec)
        sys.modules["_rdp_gate_main"] = self.mod
        spec.loader.exec_module(self.mod)
        self.monkeypatch = monkeypatch
        self.root = tmp_path / "root"
        self.base = self.root / "datasets" / "unmerged" / "x"
        self.execution = self.base / "execution"
        self.render = self.base / "render"
        self.calls: list[list[str]] = []
        self.local_stages: list[tuple[str, Any, list[str | None]]] = []
        self.failing: set[str] = set()
        mod = self.mod
        monkeypatch.chdir(ROOT)
        monkeypatch.setattr(mod, "run", self._run)

    # ---- the fake tree
    def mark(self, *stages: str) -> None:
        for stage in stages:
            self.mod.mark_stage_complete(str(self.base), stage)

    def executed(self, *problems: str) -> None:
        for p in problems or self.PROBLEMS:
            meta = self.execution / p / "blocks_success" / "meta"
            meta.mkdir(parents=True, exist_ok=True)
            (meta / "info.json").write_text("{}")
            (self.execution / p / ".execution_complete").write_text("")

    def rendered(self, out: Path, *problems: str) -> None:
        for p in problems or self.PROBLEMS:
            meta = out / p / "blocks_success" / "meta"
            meta.mkdir(parents=True, exist_ok=True)
            (meta / "render_params.json").write_text('{"completed": true, "episodes_recorded": 4}')
            (meta / "info.json").write_text("{}")

    # ---- the fakes
    def _run(self, cmd: list[str], *, check: bool = True, **_kw: Any) -> subprocess.CompletedProcess:
        self.calls.append(list(cmd))
        if "scripts/datagen/merge_datasets.py" in cmd:
            Path(cmd[cmd.index("--output_dir") + 1]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def local_stage(self, name: str, jobs: Any, slots: list[str | None], _log_dir: Path,
                    on_done: Callable[[str, bool], None] | None = None) -> list[str]:
        """run_local_stage without processes: each item writes what its real command would,
        except the ``failing`` ones, which write nothing and are returned."""
        self.local_stages.append((name, jobs, list(slots)))
        failed: list[str] = []
        for item, cmd in jobs:
            slug = item.removeprefix(self.mod.RENDER_ITEM_PREFIX)
            joined = " ".join(cmd)
            if item in self.failing:
                failed.append(item)
            else:
                if "scripts/vecgen/run.py" in joined:
                    self.executed(slug)
                if "run_local_render.py" in joined:
                    self.rendered(self.render / "out" / "job_plain", slug)
            if on_done is not None:
                on_done(item, item not in self.failing)
        return failed

    def main(self, *argv: str, merge: bool = False) -> int:
        self.monkeypatch.setattr(sys, "argv", [
            "run_datagen_pipeline.py", "--experiment-id", "x", "--output-root", str(self.root),
            "--vecgen-problems-per-env", "1", "--render-pass", str(PLAIN), "--skip-annotate",
            *([] if merge else ["--skip-merge"]), *argv,
        ])
        return self.mod.main()

    def merged(self) -> bool:
        return any("scripts/datagen/merge_datasets.py" in c for c in self.calls)


@pytest.fixture()
def exp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Experiment:
    return _Experiment(tmp_path, monkeypatch)


def test_the_merge_refuses_job_dirs_this_render_did_not_produce(exp):
    """An old render/out/job_NNNN (or a dropped pass) would ship next to what the gate checked,
    on this run and on the --resume after it alike."""
    _local_tree(exp)
    exp.mark("exec")
    exp.executed()
    exp.rendered(exp.render / "out" / "job_0001")
    merged = exp.root / "merged"
    argv = ("--resume", "--local-gpus", "0", "--merge-output-dir", str(merged))
    assert exp.main(*argv, merge=True) == 1
    assert exp.main(*argv, merge=True) == 1
    assert not exp.merged()
    shutil.rmtree(exp.render / "out" / "job_0001")
    assert exp.main(*argv, merge=True) == 0
    assert exp.merged()


# ------------------------------------------------------------------ main(): slots and schedule
def _local_tree(exp: _Experiment) -> None:
    exp.mark("task_gen", "env")
    tasks = exp.base / "tasks"
    tasks.mkdir(parents=True)
    for p in exp.PROBLEMS:
        (tasks / f"{p}.pddl").write_text("(define)")
        (exp.base / "envs" / p).mkdir(parents=True)
    exp.monkeypatch.setattr(exp.mod, "run_local_stage", exp.local_stage)


def test_coupled_mode_chains_each_render_and_never_arms_the_scheduler(exp):
    """Arming too would put a second render.py on the same output dir, and its --resume
    rmtree()s the one that has not finalized."""
    _local_tree(exp)
    assert exp.main("--resume", "--local-gpus", "0") == 0
    (name, jobs, _slots), = [s for s in exp.local_stages if s[0] == "Execution"]
    assert isinstance(jobs, list), "the scheduler's feed was armed"
    assert all("run_local_render.py" in " ".join(cmd) for _slug, cmd in jobs)
    assert [s[0] for s in exp.local_stages] == ["Execution"], "every render already ran in-chain"
    assert exp.mod.stage_marker(str(exp.base), "render").exists()


def test_pipelined_mode_queues_renders_as_their_own_items(exp):
    _local_tree(exp)
    assert exp.main("--resume", "--local-gpus", "0",
                    "--render-schedule", "pipelined") == 0
    (name, jobs, _slots), = [s for s in exp.local_stages if s[0] == "Execution"]
    assert isinstance(jobs, exp.mod.JobFeed)
    assert exp.mod.stage_marker(str(exp.base), "render").exists()


def test_worker_count_multiplies_the_slots_per_gpu(exp):
    _local_tree(exp)
    assert exp.main("--resume", "--local-gpus", "0", "1",
                    "--local-gpu-workers", "2") == 0
    assert {tuple(slots) for _n, _j, slots in exp.local_stages} == {("0", "0", "1", "1")}
    assert exp.mod.build_parser().get_default("local_gpu_workers") == 1, "default must be a no-op"


# ------------------------------------------------------- main(): failed problems and --resume
def _handed(exp: _Experiment, stage: str) -> list[str]:
    return [item for name, jobs, _slots in exp.local_stages if name == stage for item, _ in jobs]


def test_run_local_stage_returns_the_failed_jobs(mod, tmp_path):
    """What the fake above mirrors: the env and exec stages stay open when it is non-empty."""
    jobs = [("ok", ["true"]), ("bad", ["false"])]
    assert mod.run_local_stage("T", jobs, [None], tmp_path) == ["bad"]
    assert mod.run_local_stage("T", [], [None], tmp_path) == []


def test_a_failed_execution_stays_open_and_resume_redoes_only_it(exp):
    """Marked complete regardless, a stage whose jobs all failed was skipped by --resume and the
    merge found no datasets; reopened, its rerun would have deleted the whole execution/ dir."""
    _local_tree(exp)
    exp.failing = {"problem_b"}
    assert exp.main("--resume", "--local-gpus", "0") == 0
    assert not exp.mod.stage_marker(str(exp.base), "exec").exists()
    out = exp.render / "out" / "job_plain"
    kept = [exp.execution / "problem_a" / "kept", out / "problem_a" / "kept"]
    stale = [exp.execution / "problem_b" / "partial", exp.render / "src" / "problem_b" / "stale",
             out / "problem_b" / "stale"]
    for f in kept + stale:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")

    exp.failing, exp.local_stages = set(), []
    assert exp.main("--resume", "--local-gpus", "0") == 0
    assert _handed(exp, "Execution") == ["problem_b"], "a finished problem is not redone"
    assert all(f.exists() for f in kept), "nor deleted, nor re-rendered"
    assert not any(f.exists() for f in stale), "an unfinished problem restarts from scratch"
    assert exp.mod.stage_marker(str(exp.base), "exec").exists()


def test_a_failed_env_stays_open_and_resume_keeps_finished_packages(exp):
    _local_tree(exp)
    exp.mod.stage_marker(str(exp.base), "env").unlink()
    (exp.base / "envs" / "problem_a" / "reset_states.pkl").write_text("")
    (exp.base / "envs" / "problem_b" / "partial").write_text("")
    exp.executed("problem_a")
    exp.failing = {"problem_b"}
    exp.main("--resume", "--local-gpus", "0")
    assert _handed(exp, "Env") == ["problem_b"]
    assert not exp.mod.stage_marker(str(exp.base), "env").exists()
    assert (exp.base / "envs" / "problem_a" / "reset_states.pkl").exists()
    assert not (exp.base / "envs" / "problem_b" / "partial").exists()
    assert (exp.execution / "problem_a" / ".execution_complete").exists()


def test_a_task_gen_rerun_still_deletes_every_problem(exp):
    """Regenerated tasks get new names: problems finished for the old ones must not survive."""
    _local_tree(exp)
    exp.mod.stage_marker(str(exp.base), "task_gen").unlink()
    (exp.base / "envs" / "problem_a" / "reset_states.pkl").write_text("")
    exp.executed("problem_a")
    exp.main("--resume", "--local-gpus", "0")  # fails at the render gate: no tasks are left
    assert not (exp.base / "envs" / "problem_a").exists()
    assert not (exp.execution / "problem_a").exists()
