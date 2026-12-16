"""Which dataset ``episode_replay`` replays."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("rcs")

from toyblocks.serving.sim2real.tools import episode_replay  # noqa: E402


def test_dataset_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPLAY_DATASET", "/data/blocks_success")
    assert episode_replay._dataset_root_from_env() == Path("/data/blocks_success")


def test_missing_dataset_stops_with_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REPLAY_DATASET", raising=False)
    with pytest.raises(SystemExit, match="REPLAY_DATASET"):
        episode_replay._dataset_root_from_env()
    assert episode_replay.ReplayConfig().dataset_root is None
