"""scripts/render/run_local_render.py: the hang guard every local render runs under.

CPU-only, with tiny ``python -c`` children standing in for render.py. The case that matters most
is a child that is alive but silent: the timeouts must fire while it is still running, not only
once its stdout reaches EOF.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
WRAPPER = ROOT / "scripts/render/run_local_render.py"


@pytest.fixture()
def wrapper(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_run_local_render", WRAPPER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "GRACE_SECONDS", 1)
    monkeypatch.setattr(mod, "POLL_SECONDS", 0.2)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)  # _killpg's pauses
    return mod


def _child(code: str) -> list[str]:
    return ["--", sys.executable, "-u", "-c", code]


def test_marker_then_teardown_hang_is_success(wrapper: ModuleType) -> None:
    t0 = time.monotonic()
    rc = wrapper.main(_child("import time; print('[render] all jobs done'); time.sleep(600)"))
    assert rc == 0
    assert time.monotonic() - t0 < 20


def test_a_silent_live_child_trips_the_stall_timeout(wrapper: ModuleType) -> None:
    """The unfixed wrapper only checked timeouts after EOF, so this hung forever."""
    t0 = time.monotonic()
    rc = wrapper.main(["--stall-timeout", "2",
                       *_child("import time; print('starting'); time.sleep(600)")])
    assert rc == 3
    assert time.monotonic() - t0 < 15


def test_exit_without_marker_keeps_the_childs_code(wrapper: ModuleType) -> None:
    assert wrapper.main(_child("import sys; print('boom'); sys.exit(1)")) == 1


def test_clean_exit_without_marker_is_not_success(wrapper: ModuleType) -> None:
    assert wrapper.main(_child("print('nothing rendered')")) == 5


def test_hard_timeout_kills_a_chatty_child(wrapper: ModuleType) -> None:
    t0 = time.monotonic()
    rc = wrapper.main(["--hard-timeout", "2", *_child(
        "import time\nwhile True:\n    print('tick', flush=True); time.sleep(0.1)")])
    assert rc == 4
    assert time.monotonic() - t0 < 15


def test_marker_printed_right_before_exit_is_seen(wrapper: ModuleType) -> None:
    assert wrapper.main(_child("print('[render] all jobs done')")) == 0


def test_no_command_is_a_usage_error(wrapper: ModuleType) -> None:
    assert wrapper.main([]) == 2
