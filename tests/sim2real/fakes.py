"""Fakes for the sim2real tests: a scripted vlagents remote agent and its chunks."""

from __future__ import annotations

from typing import Any

import numpy as np


class FakeRemoteAgent:
    """Stands in for ``vlagents.client.RemoteAgent``: hands out scripted chunks.

    ``chunk_fn(call_index, obs)`` returns the chunk (a list of ``{robot: SingleAct}``)
    for each query; every received obs is kept in ``observations``.
    """

    on_same_machine = False

    def __init__(self, chunk_fn: Any) -> None:
        self._chunk_fn = chunk_fn
        self.observations: list[Any] = []

    def ensure_connected(self) -> None:
        pass

    def is_initialized(self) -> bool:
        return True

    def act(self, obs: Any) -> Any:
        from vlagents.policies.interface import Act

        self.observations.append(obs)
        return Act(acts=self._chunk_fn(len(self.observations) - 1, obs))


def make_chunk(query: int, length: int, robot: str = "right") -> list[dict[str, Any]]:
    """Chunk whose step ``i`` targets ``100 * query + i`` on every joint.

    The gripper is the query index, so a blend's gripper shows which chunk led.
    """
    from vlagents.policies.interface import SingleAct

    return [
        {
            robot: SingleAct(
                action=np.full(7, 100.0 * query + i, dtype=np.float32),
                gripper=float(query),
                done=False,
                info={"play_mode": 1.0},
            )
        }
        for i in range(length)
    ]
