"""How the client turns policy chunks into one action per step: plain chunks or crossfading."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from time import perf_counter
from typing import Any

import numpy as np
from vlagents.client import RemoteAgent
from vlagents.policies.interface import Obs, SingleAct

from toyblocks.serving.sim2real.servers.rpc import remote_agent_act

logger = logging.getLogger(__name__)


class _InferenceTimer:
    """Logs each policy query's time split and the running average over all queries.

    total = build_obs (client obs) + comm (round trip minus server time) + model
    (server ``ManiFlowPolicy.act``, sent back as step 0's ``info["model_ms"]``).
    """

    def __init__(self) -> None:
        self.n = 0
        self.sums: dict[str, float] = {"total": 0.0, "build_obs": 0.0, "comm": 0.0, "model": 0.0}

    def query(
        self, remote_agent: RemoteAgent, build_obs: Callable[[], Obs]
    ) -> list[dict[str, SingleAct]]:
        t0 = perf_counter()
        vla_obs = build_obs()
        t1 = perf_counter()
        acts = remote_agent_act(remote_agent, vla_obs).acts
        t2 = perf_counter()
        model = sum(float(a.info.pop("model_ms", 0.0)) for a in acts[0].values()) if acts else 0.0
        t = {"total": (t2 - t0) * 1e3, "build_obs": (t1 - t0) * 1e3, "model": model}
        t["comm"] = t["total"] - t["build_obs"] - model
        self.n += 1
        for key in self.sums:
            self.sums[key] += t[key]
        avg = {key: value / self.n for key, value in self.sums.items()}
        fmt = (
            "total {total:.1f} ms = build_obs {build_obs:.1f} + comm {comm:.1f} + model {model:.1f}"
        )
        logger.info("inference #%d: %s | avg: %s", self.n, fmt.format(**t), fmt.format(**avg))
        return acts


_INFERENCE_TIMER = _InferenceTimer()


class ChunkActionSource:
    """Execute the policy's chunk in order; re-query the server when empty."""

    def __init__(
        self,
        remote_agent: RemoteAgent,
        build_obs: Callable[[dict], Obs],
        n_action_steps: int | None,
        on_refill: Callable[[], None] | None = None,
    ) -> None:
        self._remote_agent = remote_agent
        self._build_obs = build_obs
        self._n_action_steps = n_action_steps
        self._on_refill = on_refill or (lambda: None)
        self._buffer: list[dict[str, SingleAct]] = []

    def act(self, obs: dict) -> dict[str, SingleAct]:
        if self._n_action_steps is None:
            chunk = _INFERENCE_TIMER.query(self._remote_agent, lambda: self._build_obs(obs))
            if not chunk:
                raise ValueError("Received empty action chunk from policy")
            return chunk[0]
        if len(self._buffer) == 0:
            chunk = _INFERENCE_TIMER.query(self._remote_agent, lambda: self._build_obs(obs))[
                : self._n_action_steps
            ]
            if not chunk:
                raise ValueError("Received empty action chunk from policy")
            self._buffer.extend(chunk)
            self._on_refill()
        return self._buffer.pop(0)

    def reset(self) -> None:
        self._buffer = []

    def close(self) -> None:
        """No async resources; provided for interface symmetry with other sources."""

    @property
    def just_finished_chunk(self) -> bool:
        """True after the last chunk step has been popped (chunk boundary)."""
        return len(self._buffer) == 0


class CrossfadeActionSource:
    """Async chunk execution that crossfades into each new chunk.

    A new chunk is requested every ``stride`` executed steps on a worker thread,
    so the robot never waits. Actions are indexed by the step the chunk was
    requested at, so steps that elapsed during inference are skipped. When a
    chunk arrives, the joint target moves linearly from the current chunk to
    the new one over ``fade`` steps. Gripper, ``done`` and ``info`` come from
    whichever chunk has the larger weight.
    """

    def __init__(
        self,
        remote_agent: RemoteAgent,
        build_obs: Callable[..., Obs],
        chunk_size: int,
        stride: int,
        fade: int,
        snapshot_fn: Callable[[], Any],
    ) -> None:
        self._remote_agent = remote_agent
        self._build_obs = build_obs
        self._snapshot_fn = snapshot_fn
        self._H = int(chunk_size)
        self._stride = int(stride)
        self._fade = int(fade)
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="crossfade-inf"
        )
        self._pending: Future[list[dict[str, SingleAct]]] | None = None
        self._pending_t: int | None = None
        self._last_launch_t: int | None = None
        self._t = 0
        # (query step, chunk) being executed, and the one being faded out.
        self._active: tuple[int, list[dict[str, SingleAct]]] | None = None
        self._outgoing: tuple[int, list[dict[str, SingleAct]]] | None = None
        self._fade_start = 0

    def act(self, obs: dict) -> dict[str, SingleAct]:
        if self._pending is not None and self._pending.done():
            self._collect_pending()
        if self._pending is None and (
            self._last_launch_t is None or self._t - self._last_launch_t >= self._stride
        ):
            self._launch(obs)
        # Cold start, or the active chunk ran out before the next arrived: wait for it.
        while self._active is None or self._t - self._active[0] >= len(self._active[1]):
            if self._pending is None:
                raise RuntimeError(f"crossfade: no chunk covers step {self._t}")
            self._collect_pending()  # blocks
        out = self._blend()
        self._t += 1
        return out

    def reset(self) -> None:
        self._t = 0
        if self._pending is not None:
            self._pending.cancel()
        self._pending = None
        self._pending_t = None
        self._last_launch_t = None
        self._active = None
        self._outgoing = None

    def close(self) -> None:
        if self._executor is None:
            return
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._executor = None
        self._pending = None
        self._pending_t = None

    @property
    def just_finished_chunk(self) -> bool:
        return False

    def _launch(self, obs: dict) -> None:
        assert self._executor is not None, "close() was called; source is unusable"
        snap = self._snapshot_fn()  # atomic capture on main thread
        build_obs = self._build_obs
        remote_agent = self._remote_agent
        H = self._H
        self._pending_t = self._last_launch_t = self._t
        self._pending = self._executor.submit(
            lambda: _INFERENCE_TIMER.query(remote_agent, lambda: build_obs(obs, snapshot=snap))[:H]
        )

    def _collect_pending(self) -> None:
        assert self._pending is not None and self._pending_t is not None
        query_t = self._pending_t
        try:
            chunk = self._pending.result()  # blocks unless done
        finally:
            self._pending = None
            self._pending_t = None
        if not chunk:
            raise ValueError("Received empty action chunk from policy")
        old = self._active
        # Fade out the current chunk only if it still covers this step.
        self._outgoing = old if old is not None and self._t - old[0] < len(old[1]) else None
        self._fade_start = self._t
        self._active = (query_t, chunk)

    def _blend(self) -> dict[str, SingleAct]:
        assert self._active is not None
        new = self._active[1][self._t - self._active[0]]
        if self._outgoing is None:
            return new
        w = (self._t - self._fade_start + 1) / (self._fade + 1)
        q_old, old_chunk = self._outgoing
        if w >= 1.0 or self._t - q_old >= len(old_chunk):
            self._outgoing = None
            return new
        old = old_chunk[self._t - q_old]
        out: dict[str, SingleAct] = {}
        for robot, new_act in new.items():
            old_act = old[robot]
            lead = new_act if w >= 0.5 else old_act
            out[robot] = SingleAct(
                action=(
                    (1.0 - w) * np.asarray(old_act.action, dtype=np.float32)
                    + w * np.asarray(new_act.action, dtype=np.float32)
                ),
                gripper=lead.gripper,
                done=lead.done,
                info=dict(lead.info),
            )
        return out
