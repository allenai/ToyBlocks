"""Where the FFStereo depth server finds its checkout, and how the client launches it."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("rcs")
pytest.importorskip("vlagents")

from toyblocks.serving.sim2real.servers import ffstereo as fs  # noqa: E402


def test_root_from_the_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FFSTEREO_ROOT", "/from/env")
    assert fs.ffstereo_root("/from/config") == Path("/from/config")


def test_root_falls_back_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FFSTEREO_ROOT", "/from/env")
    assert fs.ffstereo_root("") == Path("/from/env")
    assert fs.ffstereo_root(None) == Path("/from/env")


def test_missing_root_says_where_to_set_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FFSTEREO_ROOT", raising=False)
    with pytest.raises(ValueError, match="ffstereo_root in config/client.json"):
        fs.ffstereo_root("")


def test_weights_default_to_the_checkout() -> None:
    agent = fs.FFStereoAgent(root="/ffs", warmup=False)
    assert agent.root == Path("/ffs")
    assert agent.default_checkpoint_path == str(Path("/ffs") / fs.WEIGHTS_IN_ROOT)
    assert (
        fs.FFStereoAgent(root="/ffs", default_checkpoint_path="/w.pth").default_checkpoint_path
        == "/w.pth"
    )


class _Popen:
    def __init__(self, cmd: list[str]) -> None:
        self.cmd = cmd
        self.pid = 1


def _launch(monkeypatch: pytest.MonkeyPatch, **cfg: Any) -> Any:
    monkeypatch.setattr(fs, "_port_open", lambda host, port: False)
    monkeypatch.setattr(fs.subprocess, "Popen", _Popen)
    defaults = {"ffstereo_host": "localhost", "ffstereo_port": 8081, "max_depth_m": 2.5}
    return fs.launch_ffstereo_server(types.SimpleNamespace(**{**defaults, **cfg}), parent_pid=7)


def test_launcher_passes_the_root(monkeypatch: pytest.MonkeyPatch) -> None:
    cmd = _launch(monkeypatch, ffstereo_root="/ffs").cmd
    assert cmd[cmd.index("--root") + 1] == "/ffs"
    assert cmd[cmd.index("--parent-pid") + 1] == "7"
    assert cmd[cmd.index("--z-far-m") + 1] == "2.5"


def test_launcher_fails_before_starting_without_a_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FFSTEREO_ROOT", raising=False)
    with pytest.raises(ValueError, match="ffstereo_root"):
        _launch(monkeypatch, ffstereo_root="")


def test_launcher_leaves_a_remote_server_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _launch(monkeypatch, ffstereo_host="10.0.0.5", ffstereo_root="") is None
