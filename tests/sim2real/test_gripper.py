"""Gripper observations on the client and their mapping on the server.

Binary checkpoints get the rcs ``tam``-branch scaling 1 - (1 - width) * 0.856;
raw-gripper checkpoints get the measured opening, mapped onto sim finger angles.
"""

from __future__ import annotations

import types
from typing import Any

import numpy as np
import pytest

pytest.importorskip("rcs")
pytest.importorskip("vlagents")

import gymnasium as gym  # noqa: E402
from rcs.envs.base import GripperWrapper  # noqa: E402

from toyblocks.serving.sim2real.robot import env as env_setup  # noqa: E402
from toyblocks.serving.sim2real.servers.maniflow import (  # noqa: E402
    RAW_GRIPPER_ANGLE_RAD,
    RAW_GRIPPER_OPENING_MM,
    ROBOTIQ_2F85_MAX_OPENING_MM,
    raw_gripper_state_rad,
)


class FakeRobotiq:
    """What rcs's Robotiq gripper reports: the measured opening over the 85 mm stroke."""

    def __init__(self, opening_mm: float) -> None:
        self.opening_mm = opening_mm

    def get_normalized_width(self) -> float:
        return self.opening_mm / 85.0

    def get_config(self) -> Any:
        return types.SimpleNamespace(gripper_type=types.SimpleNamespace(id="Robotiq2F85"))


class _Env(gym.Env):
    observation_space = gym.spaces.Dict({})
    action_space = gym.spaces.Dict({})


def _width(wrapper: GripperWrapper) -> float:
    observation, _ = wrapper.observation({}, {})
    return float(observation[wrapper.gripper_key][0])


@pytest.mark.parametrize(
    ("opening_mm", "expected"), [(85.0, 1.0), (0.0, 0.144), (42.5, 1 - 0.5 * 0.856)]
)
def test_binary_width_is_scaled_like_the_tam_branch(opening_mm: float, expected: float) -> None:
    wrapper = GripperWrapper(_Env(), FakeRobotiq(opening_mm), binary=True)
    env_setup.scale_binary_gripper_width(wrapper)
    assert _width(wrapper) == pytest.approx(expected)


def test_measured_width_is_rcs_own_reading() -> None:
    wrapper = GripperWrapper(_Env(), FakeRobotiq(30.0), binary=False)
    assert _width(wrapper) == pytest.approx(30.0 / 85.0)


def test_scaling_reaches_every_robot() -> None:
    wrappers = {
        name: GripperWrapper(_Env(), FakeRobotiq(0.0), binary=True) for name in ("left", "right")
    }
    env = types.SimpleNamespace(get_wrapper_attr=lambda name: wrappers)
    env_setup.scale_binary_gripper_width(env)
    assert [_width(w) for w in wrappers.values()] == pytest.approx([0.144, 0.144])


def test_scaling_needs_a_gripper_wrapper() -> None:
    with pytest.raises(ValueError, match="GripperWrapper"):
        env_setup.scale_binary_gripper_width(_Env())


# --- server: measured opening -> sim finger angle ------------------------------


def test_raw_gripper_anchors() -> None:
    for opening_mm, angle in zip(RAW_GRIPPER_OPENING_MM, RAW_GRIPPER_ANGLE_RAD):
        assert raw_gripper_state_rad(opening_mm / ROBOTIQ_2F85_MAX_OPENING_MM) == pytest.approx(
            angle
        )


def test_raw_gripper_angle_closes_as_the_opening_shrinks() -> None:
    angles = [raw_gripper_state_rad(w) for w in np.linspace(0.0, 1.0, 50)]
    assert all(a >= b for a, b in zip(angles, angles[1:]))
    assert raw_gripper_state_rad(1.0) == 0.0  # fully open
    assert raw_gripper_state_rad(0.0) == pytest.approx(0.71)  # clamps at the sim's closed angle


def test_server_stroke_matches_the_robotiq_driver() -> None:
    robotiq2f = pytest.importorskip("robotiq2f")
    assert ROBOTIQ_2F85_MAX_OPENING_MM == robotiq2f.Robotiq2F85.MAX_OPENING
