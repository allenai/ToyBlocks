"""CPU tests for the ``scripts/eval/verify_dataset_loading.py`` command line.

The script launches Isaac Sim at import, so its ``Args`` defaults are read by AST,
and ``add_env_cfg_args`` runs with Isaac Lab stood in.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import tyro

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/eval/verify_dataset_loading.py"
BASE_ARGS = ROOT / "src/toyblocks/cli/base_args.py"


def _args_defaults() -> dict[str, Any]:
    """Literal defaults of the script's ``Args`` fields."""
    tree = ast.parse(SCRIPT.read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Args")
    out: dict[str, Any] = {}
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
            # a non-literal default (e.g. a module constant) is skipped
            with contextlib.suppress(ValueError):
                out[stmt.target.id] = ast.literal_eval(stmt.value)
    return out


def test_defaults_pass_the_obs_mode_checks_in_run() -> None:
    # the same two guards run() applies before building the env
    defaults = _args_defaults()
    assert "rgb" in defaults["obs_mode"] or defaults["skip_image_compare"]
    assert not defaults["verify_policy_input"] or "depth" in defaults["obs_mode"]


@pytest.fixture
def parse_env_cfg_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stand in for Isaac Lab's ``parse_env_cfg`` and record the task ids it gets."""
    calls: list[str] = []

    def _parse_env_cfg(task: str, *args: Any, **kwargs: Any) -> types.SimpleNamespace:
        calls.append(task)
        return types.SimpleNamespace()

    utils = types.ModuleType("isaaclab_tasks.utils")
    utils.parse_env_cfg = _parse_env_cfg  # type: ignore[attr-defined]
    env_cfg = types.ModuleType("toyblocks.tasks.base_env_cfg")
    env_cfg.BaseEnvCfg = object  # type: ignore[attr-defined]
    for name, mod in (
        ("isaaclab_tasks", types.ModuleType("isaaclab_tasks")),
        ("isaaclab_tasks.utils", utils),
        ("toyblocks.tasks.base_env_cfg", env_cfg),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def _args_cls(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> type:
    """An ``Args`` like the script's (no default task), decorated under ``argv``."""
    spec = importlib.util.spec_from_file_location("_base_args_under_test", BASE_ARGS)
    assert spec is not None and spec.loader is not None
    base_args = importlib.util.module_from_spec(spec)
    # registered so tyro can read the field docstrings for --help
    monkeypatch.setitem(sys.modules, spec.name, base_args)
    spec.loader.exec_module(base_args)
    monkeypatch.setattr(sys, "argv", ["verify_dataset_loading.py", *argv])

    @base_args.add_env_cfg_args
    @dataclasses.dataclass
    class Args(base_args.BaseArgs):
        task: str = ""

    return Args


def test_help_without_task_prints_help(
    parse_env_cfg_calls: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args_cls = _args_cls(["--help"], monkeypatch)
    with pytest.raises(SystemExit) as exc:
        tyro.cli(args_cls)
    assert exc.value.code == 0
    assert "--task" in capsys.readouterr().out
    assert parse_env_cfg_calls == []


def test_no_task_leaves_env_cfg_unset(
    parse_env_cfg_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    args = tyro.cli(_args_cls([], monkeypatch), args=[])
    assert args.env_cfg is None
    assert parse_env_cfg_calls == []


def test_task_still_builds_env_cfg(
    parse_env_cfg_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = ["--task", "my_dataset-v0"]
    args = tyro.cli(_args_cls(argv, monkeypatch), args=argv)
    assert isinstance(args.env_cfg, types.SimpleNamespace)
    assert parse_env_cfg_calls == ["my_dataset-v0"]
