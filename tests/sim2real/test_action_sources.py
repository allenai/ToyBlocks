"""Chunk playback and crossfading (``ChunkActionSource`` / ``CrossfadeActionSource``)."""

from __future__ import annotations

import types
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import numpy as np
import pytest

pytest.importorskip("rcs")
pytest.importorskip("vlagents")

from tests.sim2real.fakes import FakeRemoteAgent, make_chunk  # noqa: E402
from toyblocks.serving.sim2real.client.action_sources import (  # noqa: E402
    ChunkActionSource,
    CrossfadeActionSource,
)
from toyblocks.serving.sim2real.client.controller import ModelInference  # noqa: E402
from toyblocks.serving.sim2real.config.client import InferenceConfig  # noqa: E402


def _joint(act: dict[str, Any]) -> float:
    return float(np.asarray(act["right"].action)[0])


class _SyncExecutor:
    """Runs a submitted query at once, so crossfade timing is deterministic."""

    def submit(self, fn: Callable[[], Any]) -> Future:
        future: Future = Future()
        future.set_result(fn())
        return future

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        pass


# --- ChunkActionSource ---------------------------------------------------------


def test_chunk_source_plays_n_action_steps_then_requeries() -> None:
    agent = FakeRemoteAgent(lambda q, obs: make_chunk(q, 10))
    refills: list[int] = []
    source = ChunkActionSource(
        agent, lambda obs: obs, n_action_steps=4, on_refill=lambda: refills.append(1)
    )

    joints = [_joint(source.act({"step": t})) for t in range(9)]

    # Only the first 4 of each 10-step chunk play; each query sees the obs of its step.
    assert joints == [0, 1, 2, 3, 100, 101, 102, 103, 200]
    assert [obs["step"] for obs in agent.observations] == [0, 4, 8]
    assert len(refills) == 3


def test_chunk_source_reports_chunk_boundaries() -> None:
    source = ChunkActionSource(
        FakeRemoteAgent(lambda q, obs: make_chunk(q, 3)), lambda obs: obs, n_action_steps=3
    )
    finished = []
    for _ in range(6):
        source.act({})
        finished.append(source.just_finished_chunk)
    assert finished == [False, False, True, False, False, True]


def test_chunk_source_without_n_action_steps_queries_every_step() -> None:
    agent = FakeRemoteAgent(lambda q, obs: make_chunk(q, 10))
    source = ChunkActionSource(agent, lambda obs: obs, n_action_steps=None)
    assert [_joint(source.act({})) for _ in range(3)] == [0, 100, 200]


def test_chunk_source_reset_drops_the_buffer() -> None:
    agent = FakeRemoteAgent(lambda q, obs: make_chunk(q, 10))
    source = ChunkActionSource(agent, lambda obs: obs, n_action_steps=5)
    source.act({})
    source.reset()
    assert _joint(source.act({})) == 100


def test_chunk_source_rejects_an_empty_chunk() -> None:
    source = ChunkActionSource(
        FakeRemoteAgent(lambda q, obs: []), lambda obs: obs, n_action_steps=5
    )
    with pytest.raises(ValueError, match="empty action chunk"):
        source.act({})


def test_inference_timer_strips_model_ms() -> None:
    def chunk(q: int, obs: Any) -> list[dict[str, Any]]:
        steps = make_chunk(q, 2)
        steps[0]["right"].info["model_ms"] = 12.0
        return steps

    first = ChunkActionSource(FakeRemoteAgent(chunk), lambda obs: obs, n_action_steps=2).act({})
    assert "model_ms" not in first["right"].info


# --- CrossfadeActionSource -----------------------------------------------------


def _crossfade(
    agent: FakeRemoteAgent, *, chunk_size: int = 10, stride: int = 4, fade: int = 2
) -> CrossfadeActionSource:
    source = CrossfadeActionSource(
        agent,
        lambda obs, snapshot=None: {"obs": obs, "snapshot": snapshot},
        chunk_size=chunk_size,
        stride=stride,
        fade=fade,
        snapshot_fn=lambda: "snap",
    )
    source._executor.shutdown(wait=False)
    source._executor = _SyncExecutor()  # type: ignore[assignment]
    return source


def test_crossfade_blends_into_each_new_chunk() -> None:
    agent = FakeRemoteAgent(lambda q, obs: make_chunk(obs["obs"]["t"], 10))
    source = _crossfade(agent)
    out = [source.act({"t": t}) for t in range(11)]
    joints = [_joint(a) for a in out]

    # Chunk k is queried at step k and targets 100*k + i at its step i.
    # A chunk queried at step 4 arrives for step 5, so it starts at its own index 1,
    # fading in over fade=2 steps with weights 1/3 and 2/3.
    expected = [
        0,
        1,
        2,
        3,
        4,
        (2 / 3) * 5 + (1 / 3) * 401,
        (1 / 3) * 6 + (2 / 3) * 402,
        403,
        404,
        (2 / 3) * 405 + (1 / 3) * 801,
        (1 / 3) * 406 + (2 / 3) * 802,
    ]
    np.testing.assert_allclose(joints, expected, rtol=1e-6)
    # A new chunk every stride=4 steps, each built from that step's obs and a snapshot.
    assert [o["obs"]["t"] for o in agent.observations] == [0, 4, 8]
    assert all(o["snapshot"] == "snap" for o in agent.observations)


def test_crossfade_gripper_follows_the_heavier_chunk() -> None:
    agent = FakeRemoteAgent(lambda q, obs: make_chunk(obs["obs"]["t"], 10))
    source = _crossfade(agent, fade=3)
    grippers = [source.act({"t": t})["right"].gripper for t in range(9)]
    # Fade weights 1/4, 2/4, 3/4 from step 5: the new chunk (gripper 4) leads from 1/2 on.
    assert grippers == [0, 0, 0, 0, 0, 0, 4, 4, 4]


def test_crossfade_reset_starts_over() -> None:
    agent = FakeRemoteAgent(lambda q, obs: make_chunk(obs["obs"]["t"], 10))
    source = _crossfade(agent)
    for t in range(6):
        source.act({"t": 100 + t})
    source.reset()
    # Back at step 0: query again and play the new chunk from its start, no fade.
    assert [_joint(source.act({"t": t})) for t in range(3)] == [0, 1, 2]
    assert agent.observations[-1]["obs"]["t"] == 0


def test_crossfade_fails_loudly_when_no_chunk_covers_a_step() -> None:
    # A 3-step chunk with stride 4 leaves step 3 uncovered. The config check
    # (stride + fade < n_action_steps) keeps this from happening on the robot.
    agent = FakeRemoteAgent(lambda q, obs: make_chunk(obs["obs"]["t"], 3))
    source = _crossfade(agent, chunk_size=3, stride=4, fade=1)
    with pytest.raises(RuntimeError, match="no chunk covers step 3"):
        for t in range(4):
            source.act({"t": t})


# --- picking the source from the config ----------------------------------------


def _controller() -> Any:
    return types.SimpleNamespace(
        remote_agent=FakeRemoteAgent(lambda q, obs: make_chunk(q, 50)),
        obs_rcs2agents=lambda obs, snapshot=None: obs,
        _snapshot_for_build=lambda: None,
        _maybe_reset_configured_origin=lambda: None,
    )


def _build(cfg: InferenceConfig) -> Any:
    return ModelInference._build_action_source(_controller(), cfg)


def test_temporal_agg_off_plays_plain_chunks() -> None:
    assert isinstance(
        _build(InferenceConfig(temporal_agg=False, n_action_steps=50)), ChunkActionSource
    )


def test_temporal_agg_on_crossfades() -> None:
    cfg = InferenceConfig(
        temporal_agg=True,
        n_action_steps=50,
        n_steps_per_prediction=12,
        temporal_agg_crossfade_steps=6,
    )
    source = _build(cfg)
    try:
        assert isinstance(source, CrossfadeActionSource)
    finally:
        source.close()


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"n_action_steps": None}, "n_action_steps > 0"),
        ({"stop_after_action_chunk": True}, "stop_after_action_chunk"),
        ({"n_steps_per_prediction": 51}, r"\[1, 50\]"),
        ({"temporal_agg_crossfade_steps": None}, "crossfade"),
        ({"temporal_agg_crossfade_steps": 0}, "crossfade"),
        ({"n_steps_per_prediction": 44, "temporal_agg_crossfade_steps": 6}, "44 \\+ 6 vs 50"),
    ],
)
def test_temporal_agg_rejects_unusable_settings(overrides: dict[str, Any], match: str) -> None:
    settings: dict[str, Any] = {
        "temporal_agg": True,
        "n_action_steps": 50,
        "n_steps_per_prediction": 12,
        "temporal_agg_crossfade_steps": 6,
    }
    settings.update(overrides)
    with pytest.raises(ValueError, match=match):
        _build(InferenceConfig(**settings))
