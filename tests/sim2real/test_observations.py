"""What the client sends to the server and how it turns actions into rcs commands."""

from __future__ import annotations

import types

import numpy as np
import pytest

pytest.importorskip("rcs")
pytest.importorskip("vlagents")

from vlagents.policies.interface import SingleAct  # noqa: E402

from toyblocks.serving.sim2real.client.controller import ModelInference  # noqa: E402
from toyblocks.serving.sim2real.client.observations import (  # noqa: E402
    build_dry_run_obs,
    build_vlagent_obs,
    normalize_robot_keys,
    unpack_single_act,
)
from toyblocks.serving.sim2real.config.client import InferenceConfig  # noqa: E402


def test_build_vlagent_obs_packs_cameras_state_and_info() -> None:
    cameras = {"front_rgb": np.zeros((360, 640, 3), np.uint8)}
    depth = np.ones((360, 640), np.uint16)
    obs = build_vlagent_obs(
        cameras=cameras,
        joints=np.arange(7),
        gripper=0.5,
        instruction="pick",
        info={"play_mode": 1.0, "measured_gripper": True},
        target_heatmap=np.array([320.0, 180.0]),
        depths={"front": depth},
        intrinsics={"front": np.eye(3)},
    )
    assert obs.language_instruction == "pick"
    single = obs.obs["right"]
    assert single.gripper == 0.5
    np.testing.assert_array_equal(single.joints, np.arange(7))
    assert set(single.cameras) == {"front_rgb"}
    # The goal goes as two numbers, not as a heatmap image.
    np.testing.assert_array_equal(single.info["target_heatmap_spec"], [320.0, 180.0])
    assert "target_heatmap" not in single.info
    assert single.info["measured_gripper"] is True
    np.testing.assert_array_equal(single.info["depths"]["front"], depth)
    assert "front" in single.info["camera_intrinsics"]


def test_build_vlagent_obs_leaves_out_what_is_not_given() -> None:
    obs = build_vlagent_obs(
        cameras={}, joints=np.zeros(7), gripper=1.0, instruction="pick", robot_key="left"
    )
    info = obs.obs["left"].info
    assert not {"target_heatmap_spec", "depths", "camera_intrinsics"} & set(info)


@pytest.mark.parametrize("measured", [True, False])
def test_dry_run_obs_tells_the_server_the_gripper_mode(measured: bool) -> None:
    obs = build_dry_run_obs(InferenceConfig(measured_gripper=measured, instruction="pick"))
    single = next(iter(obs.obs.values()))
    assert single.info["measured_gripper"] is measured
    assert len(single.joints) == 7
    assert single.cameras  # mock frames for every GUI camera


def test_unpack_single_act() -> None:
    joints, gripper = unpack_single_act(SingleAct(action=[0.1] * 7, gripper=1, done=False, info={}))
    assert joints.dtype == np.float32 and joints.shape == (7,)
    assert gripper == 1.0 and isinstance(gripper, float)


def test_action_agents2rcs_builds_one_command_per_robot() -> None:
    controller = types.SimpleNamespace(_cfg=types.SimpleNamespace(robot_keys=["right"]))
    act = {
        "right": SingleAct(action=np.arange(7), gripper=0.0, done=False, info={"play_mode": 1.0})
    }
    rcs_action = ModelInference.action_agents2rcs(controller, act)
    assert set(rcs_action) == {"right"}
    np.testing.assert_array_equal(rcs_action["right"]["joints"], np.arange(7, dtype=np.float32))
    np.testing.assert_array_equal(rcs_action["right"]["gripper"], [0.0])


def test_normalize_robot_keys() -> None:
    cfg = normalize_robot_keys(InferenceConfig(robot_keys=["left", "right"]), {"right"})
    assert cfg.robot_keys == ["right"]
    cfg = normalize_robot_keys(InferenceConfig(robot_keys=["left"]), {"right"})
    assert cfg.robot_keys == ["right"]
