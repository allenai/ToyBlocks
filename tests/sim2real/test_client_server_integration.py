"""Client and server over real vlagents RPC, with the model faked.

Starts ``tests/sim2real/fake_maniflow_server.py`` (the real ``ManiFlowPolicy``
around an echoing fake model) in a subprocess and talks to it the way the robot
client does. Needs rcs and vlagents; no robot, camera or GPU.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rcs")
pytest.importorskip("vlagents")

from vlagents.client import RemoteAgent  # noqa: E402

from tests.sim2real.fake_maniflow_server import CHECKPOINT, CHUNK  # noqa: E402
from toyblocks.serving.sim2real.client.dry_run import DryRunInference  # noqa: E402
from toyblocks.serving.sim2real.client.observations import build_vlagent_obs  # noqa: E402
from toyblocks.serving.sim2real.config.client import InferenceConfig  # noqa: E402
from toyblocks.serving.sim2real.servers.rpc import (  # noqa: E402
    enable_rpyc_tcp_nodelay,
    remote_agent_act,
    remote_checkpoint_path,
)

REPO = Path(__file__).resolve().parents[2]
JOINTS = np.linspace(-0.5, 0.5, 7).astype(np.float32)


def _start(port: int, gripper_action: str) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "tests.sim2real.fake_maniflow_server", str(port), gripper_action],
        cwd=REPO,
    )
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"fake server exited with {proc.returncode}")
        try:
            agent = RemoteAgent("localhost", port, "maniflow", False, True)
            agent.ensure_connected()
            agent.close()
            return proc
        except Exception:
            time.sleep(0.2)
    proc.kill()
    raise TimeoutError("fake server did not come up")


@pytest.fixture(params=["binary", "raw"])
def server(request: pytest.FixtureRequest, free_port: int) -> Iterator[tuple[int, str]]:
    proc = _start(free_port, request.param)
    try:
        yield free_port, request.param
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _agent(port: int, jpeg: bool) -> RemoteAgent:
    enable_rpyc_tcp_nodelay()
    return RemoteAgent("localhost", port, "maniflow", False, jpeg)


def _obs(measured: bool, gripper: float, heatmap: bool) -> object:
    return build_vlagent_obs(
        cameras={"front_rgb": np.full((360, 640, 3), 127, np.uint8)},
        joints=JOINTS,
        gripper=gripper,
        instruction="pick 320,180",
        info={"play_mode": 1.0, "measured_gripper": measured},
        target_heatmap=np.array([320.0, 180.0]) if heatmap else None,
    )


@pytest.mark.parametrize("jpeg", [True, False])
def test_round_trip(server: tuple[int, str], jpeg: bool) -> None:
    port, mode = server
    measured = mode == "raw"
    agent = _agent(port, jpeg)
    try:
        act = remote_agent_act(agent, _obs(measured, gripper=38.8 / 85.0, heatmap=True))
    finally:
        agent.close()

    assert len(act.acts) == CHUNK
    steps = [a["right"] for a in act.acts]
    np.testing.assert_allclose(steps[2].action, JOINTS + 0.02, atol=1e-6)
    # A heatmap reached the model (it answered "close"), and came back as an rcs width.
    assert steps[0].gripper == (0.0 if mode == "binary" else 1.0)
    # The model's view of the gripper: ManiFlow 1 - width, or the raw finger angle.
    seen = steps[0].info["play_mode"]
    assert seen == pytest.approx(1 - 38.8 / 85.0 if mode == "binary" else 0.492, abs=1e-5)


def test_without_a_target_the_model_gets_no_heatmap(server: tuple[int, str]) -> None:
    port, mode = server
    if mode != "binary":
        pytest.skip("the echo model's open (+1) is a closing finger angle for a raw checkpoint")
    agent = _agent(port, jpeg=True)
    try:
        act = remote_agent_act(agent, _obs(False, gripper=1.0, heatmap=False))
    finally:
        agent.close()
    assert act.acts[0]["right"].gripper == 1.0


def test_mismatched_gripper_mode_stops_the_client(server: tuple[int, str]) -> None:
    port, mode = server
    agent = _agent(port, jpeg=True)
    try:
        with pytest.raises(Exception, match="measured_gripper"):
            remote_agent_act(agent, _obs(mode != "raw", gripper=1.0, heatmap=False))
    finally:
        agent.close()


def test_client_reads_the_loaded_checkpoint(server: tuple[int, str]) -> None:
    port, _ = server
    agent = _agent(port, jpeg=True)
    try:
        agent.ensure_connected()
        assert remote_checkpoint_path(agent) == CHECKPOINT
    finally:
        agent.close()


def test_dry_run_client_talks_to_the_server(
    server: tuple[int, str], caplog: pytest.LogCaptureFixture
) -> None:
    port, mode = server
    caplog.set_level("INFO", logger="toyblocks.serving.sim2real.client.dry_run")
    cfg = InferenceConfig(
        vlagents_host="localhost",
        vlagents_port=port,
        on_same_machine=False,
        jpeg_encoding=True,
        dry_run=True,
        policy_checkpoint="",
        measured_gripper=mode == "raw",
    )
    client = DryRunInference(cfg)
    try:
        client._ping_server()  # logs instead of raising, so check the log
    finally:
        client.close()
    assert f"dry-run server ping ok ({CHUNK} action step(s) returned)" in caplog.text
