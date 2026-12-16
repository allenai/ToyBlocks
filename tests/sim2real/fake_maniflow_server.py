"""A real sim2real vlagents server whose ManiFlow model is a fake, for integration tests.

Runs ``servers.maniflow.ManiFlowPolicy`` with everything but the model: obs
translation, gripper mapping, heatmap, action conversion and the
``checkpoint_path`` RPC. The fake model echoes what it was given, so the client
can check what reached it:

* joint targets: step ``k`` is the observed joints + ``0.01 * k``
* gripper: ManiFlow close (-1) when a target heatmap arrived, else open (+1)
* play mode channel: the gripper state the model saw

    python -m tests.sim2real.fake_maniflow_server PORT GRIPPER_ACTION
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from vlagents import register_agent
from vlagents.__main__ import start_server

from toyblocks.serving.sim2real.servers.maniflow import AGENT_NAME, ManiFlowPolicy

CHECKPOINT = "/fake/steps_1_model.safetensors"
CHUNK = 5


class _EchoAdapter:
    def infer(self, obs_dict: dict[str, Any]) -> dict[str, Any]:
        state = np.asarray(obs_dict["agent_pos"], dtype=np.float32)
        gripper = -1.0 if "target_heatmap" in obs_dict else 1.0
        steps = [np.concatenate([state[:7] + 0.01 * k, [gripper, state[7]]]) for k in range(CHUNK)]
        return {"actions": np.asarray(steps, dtype=np.float32)[:, None, :]}


class FakeManiFlowPolicy(ManiFlowPolicy):
    gripper_mode = "binary"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            default_checkpoint_path=CHECKPOINT, device="cpu", joint_only_state=True, **kwargs
        )

    def initialize(self) -> None:
        self.adapter = _EchoAdapter()  # type: ignore[assignment]
        self.use_heatmap = True
        self.target_sigma = 0.8
        self.gripper_action = self.gripper_mode
        self.raw_gripper_closed_rad = 0.7


if __name__ == "__main__":
    FakeManiFlowPolicy.gripper_mode = sys.argv[2]
    register_agent(AGENT_NAME, FakeManiFlowPolicy)
    start_server(AGENT_NAME, kwargs="{}", port=int(sys.argv[1]), host="localhost")
