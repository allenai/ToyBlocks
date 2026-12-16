"""The hardware env config the client builds (``robot.env``), robot not connected.

``DROIDEnv.create_env`` is the call that connects to the FR3; it is replaced by
a fake whose robot hands back the real rcs ``FrankaConfig``, so rcs itself
checks every config field the client sets.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("rcs")
pytest.importorskip("rcs_fr3")
mujoco = pytest.importorskip("mujoco")

import rcs  # noqa: E402
from rcs_fr3.configs import DROIDEnv  # noqa: E402

from toyblocks.serving.sim2real.config.client import InferenceConfig  # noqa: E402
from toyblocks.serving.sim2real.config.hardware import (  # noqa: E402
    HOME_POSE,
    ROBOT_INSTANCE,
)
from toyblocks.serving.sim2real.robot import env as env_setup  # noqa: E402

FR3 = rcs.common.RobotType.FR3


def _mjcf_travel() -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(rcs.ROBOTS[FR3].mjcf_model_path)
    return np.asarray(model.jnt_range[:7]).T


# --- override_joint_limits -----------------------------------------------------


class _RobotCfg:
    def __init__(self) -> None:
        self.robot_type = FR3
        self.dof = 7
        self.joint_limits = np.array(rcs.ROBOTS[FR3].joint_limits, dtype=np.float64)


@pytest.mark.parametrize(
    ("side", "low_changed", "high_changed"),
    [("low", True, False), ("high", False, True), ("both", True, True)],
)
def test_override_takes_the_mjcf_travel_less_the_margin(
    side: str, low_changed: bool, high_changed: bool
) -> None:
    cfg = _RobotCfg()
    before = cfg.joint_limits.copy()
    env_setup.override_joint_limits(cfg, {3: side}, margin=0.05)
    travel = _mjcf_travel()
    assert cfg.joint_limits[0][3] == pytest.approx(
        travel[0][3] + 0.05 if low_changed else before[0][3]
    )
    assert cfg.joint_limits[1][3] == pytest.approx(
        travel[1][3] - 0.05 if high_changed else before[1][3]
    )
    others = [j for j in range(7) if j != 3]
    np.testing.assert_array_equal(cfg.joint_limits[:, others], before[:, others])


def test_override_rejects_an_unknown_side() -> None:
    with pytest.raises(ValueError, match="low/high/both"):
        env_setup.override_joint_limits(_RobotCfg(), {3: "middle"})


# --- the hardware branch of get_env --------------------------------------------


class _FakeRobot:
    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.applied: Any = None

    def get_config(self) -> Any:
        return self.cfg

    def set_config(self, cfg: Any) -> None:
        self.applied = cfg


@pytest.fixture
def hardware(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    if ROBOT_INSTANCE != rcs.common.RobotPlatform.HARDWARE:
        pytest.skip("config/hardware.py is set to simulation")
    seen: dict[str, Any] = {}

    class _FakeEnv:
        def __init__(self, hw_cfg: Any) -> None:
            seen["robot"] = _FakeRobot(hw_cfg.robot_cfgs["right"])

        def get_wrapper_attr(self, name: str) -> Any:
            assert name == "robot", name
            return {"right": seen["robot"]}

    def create_env(self: Any, hw_cfg: Any) -> _FakeEnv:
        seen["hw_cfg"] = hw_cfg
        return _FakeEnv(hw_cfg)

    monkeypatch.setattr(DROIDEnv, "create_env", create_env)
    monkeypatch.setattr(env_setup, "build_hardware_camera_cfgs", lambda: {})  # needs the ZED SDK
    monkeypatch.setattr(env_setup, "StorageWrapper", lambda env, *a, **k: env)
    monkeypatch.setattr(
        env_setup, "scale_binary_gripper_width", lambda env: seen.setdefault("scaled", True)
    )
    return seen


@pytest.mark.parametrize("measured", [False, True])
def test_gripper_mode(hardware: dict[str, Any], measured: bool) -> None:
    env_setup.get_env(InferenceConfig(measured_gripper=measured))
    hw_cfg = hardware["hw_cfg"]
    # Binary: blocking grasp()/open() with the tam-branch width scaling.
    # Measured: async width commands, rcs's own measured opening.
    assert hw_cfg.wrapper_cfg.binary_gripper is not measured
    assert hw_cfg.gripper_cfgs["right"].async_control is measured
    assert hardware.get("scaled", False) is not measured


def test_pd_gains_are_the_shared_constants(hardware: dict[str, Any]) -> None:
    env_setup.get_env(InferenceConfig())
    applied = hardware["robot"].applied
    np.testing.assert_array_equal(applied.kp, env_setup.PD_KP)
    np.testing.assert_array_equal(applied.kd, env_setup.PD_KD)
    np.testing.assert_array_equal(applied.torque_limit, env_setup.PD_TORQUE_LIMIT)


def test_joint_limits_stay_inside_the_hard_stops(hardware: dict[str, Any]) -> None:
    env_setup.get_env(InferenceConfig())
    limits = np.asarray(hardware["hw_cfg"].robot_cfgs["right"].joint_limits)
    travel = _mjcf_travel()
    assert np.all(limits[0] >= travel[0] - 1e-9)
    assert np.all(limits[1] <= travel[1] + 1e-9)
    assert limits[0][3] == pytest.approx(travel[0][3] + env_setup.JOINT_LIMIT_MARGIN)


def test_home_pose_rate_and_step_limit(hardware: dict[str, Any]) -> None:
    cfg = InferenceConfig(fps=25, max_rel_mov_joints=0.1)
    env_setup.get_env(cfg)
    hw_cfg = hardware["hw_cfg"]
    robot_cfg = hw_cfg.robot_cfgs["right"]
    np.testing.assert_allclose(robot_cfg.q_home, HOME_POSE)
    assert hw_cfg.frequency == 25
    assert robot_cfg.policy_rate == 25
    assert hw_cfg.max_relative_movement == pytest.approx(0.1)
    assert hw_cfg.wrapper_cfg.home_on_reset is False
