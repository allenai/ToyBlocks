"""Queue server cube-scale slots under --limit.

The eval task bakes one spawn slot per distinct cube_scale over every selected episode, so the
queue must derive the same slot ordering even when --limit serves only a prefix of them.
"""

from __future__ import annotations

import pytest

from scripts.serve_episode_queue import QueueHandler, QueueServer

SCALES = [0.0388, 0.041, 0.0443, 0.0409]
CODEGEN_SLOTS = sorted(SCALES)


def _selected() -> list[dict]:
    return [
        {
            "episode_index": i,
            "episode_id": f"ep_{i:06d}",
            "cube_scale": s,
            "expert_episode_length": 100 + i,
        }
        for i, s in enumerate(SCALES)
    ]


def _server(setups: list[dict], slot_setups: list[dict] | None = None) -> QueueServer:
    return QueueServer(
        ("127.0.0.1", 0), QueueHandler, setups, expert_seconds_max=1.0, slot_setups=slot_setups
    )


def test_limited_queue_keeps_codegen_slot_ordering() -> None:
    selected = _selected()
    server = _server(selected[:2], slot_setups=selected)
    try:
        assert server.slot_values == CODEGEN_SLOTS
        status = server.size_status()
        assert status["total"] == 2
        assert status["slot_counts"] == [1, 0, 1, 0]
        assert status["slot_expert_frames"] == [100, 0, 101, 0]
        first = server.get_next(CODEGEN_SLOTS.index(0.0388), CODEGEN_SLOTS)
        second = server.get_next(CODEGEN_SLOTS.index(0.041), CODEGEN_SLOTS)
        assert (first["episode_index"], second["episode_index"]) == (0, 1)
        assert server.get_next(CODEGEN_SLOTS.index(0.0443), CODEGEN_SLOTS) is None
    finally:
        server.server_close()


def test_different_episode_set_still_rejected() -> None:
    server = _server(_selected()[:2])
    try:
        with pytest.raises(ValueError, match="slot ordering differs"):
            server.get_next(0, CODEGEN_SLOTS)
    finally:
        server.server_close()


def test_partial_cube_scale_in_selection_rejected() -> None:
    selected = _selected()
    selected[3]["cube_scale"] = None
    with pytest.raises(ValueError, match="record no cube_scale"):
        _server(selected[:2], slot_setups=selected)
