"""RCS environment setup for vlagent sim-to-real inference."""

from __future__ import annotations

from typing import Any

import numpy as np
import rcs
from rcs._core.common import Pose, RobotPlatform
from rcs._core.sim import SimConfig
from rcs.envs.base import ControlMode
from rcs.envs.storage_wrapper import StorageWrapper

from toyblocks.serving.sim2real.config.client import InferenceConfig
from toyblocks.serving.sim2real.config.hardware import (
    CONTROL_MODE,
    HOME_POSE,
    INCLUDE_DEPTH,
    RELATIVETO,
    ROBOT2IP,
    ROBOT_INSTANCE,
    ROBOTIQ_SERIAL,
)
from toyblocks.serving.sim2real.robot.cameras import build_hardware_camera_cfgs

# Joint 4's lower bound is the ONLY limit we override; every other joint keeps the
# rcs default. Up to rcs 0.7.2 ``rcs.ROBOTS[FR3].joint_limits`` stopped joint 4 at
# -2.7478, short of the FR3 MJCF travel, and sim trajectories reach -2.894. Since
# rcs 0.7.3 the default is the MJCF travel itself (-3.0770), so the override now
# only keeps joint 4 JOINT_LIMIT_MARGIN clear of the hard stop (-3.0270).
JOINT4_MJCF_LIMITS: dict[int, str] = {3: "low"}
JOINT_LIMIT_MARGIN = 0.05  # rad, kept clear of the MJCF hard stops

# --- joint PD gains: ONE source of truth for hardware and sim -----------------
# Both branches of get_env() read these, so a sim run and a hardware run are
# driven by the same controller and any sim-vs-real difference is dynamics, not
# mismatched gains. System identification depends on this (see
# sysid/SYSID.md, "Gains are fixed, never fit") -- if the
# branches drift apart again, the fit silently absorbs the gain error into
# armature/friction. Sim names the damping term ``kv``; it is the same quantity
# as the hardware's ``kd``.
#
# Previous profiles, kept for reference:
#   stiff      kp [600,600,600,600,250,150, 50]  kd [50,50,50,50,30,25,15]
#   softer     kp [ 40, 40, 40, 40, 40, 40, 40]  kd [13,13,13,13,13,13,13]
#   flip_soft  kp [200,200,200,200, 50, 50, 30]  kd [40,40,40,40,10,10, 8]
#   soft       kp [100,100,100,100, 75,150, 50]  kd [20,20,20,20,7.5,15, 5]
PD_PROFILE = "kp300"
PD_KP = np.array([300.0, 300.0, 300.0, 300.0, 150.0, 100.0, 50.0])
PD_KD = np.array([35.0, 35.0, 35.0, 35.0, 20.0, 15.0, 10.0])
PD_TORQUE_LIMIT = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])


def override_joint_limits(
    robot_cfg,
    overrides: dict[int, str] = JOINT4_MJCF_LIMITS,
    margin: float = JOINT_LIMIT_MARGIN,
) -> None:
    """Replace configured joint bounds with the arm's MJCF travel, less ``margin``.

    ``overrides`` maps a joint index to the side to take from the model: "low",
    "high" or "both". Bounds are derived from the kinematic model, so no override
    can reach past the hard stops whatever is asked for.
    """
    import mujoco

    mjcf = rcs.ROBOTS[robot_cfg.robot_type].mjcf_model_path
    travel = np.array(mujoco.MjModel.from_xml_path(mjcf).jnt_range[: int(robot_cfg.dof)]).T
    limits = np.array(robot_cfg.joint_limits, dtype=np.float64)
    for j, side in overrides.items():
        if side not in ("low", "high", "both"):
            raise ValueError(f"joint {j + 1}: side must be low/high/both, got {side!r}")
        if side in ("low", "both"):
            limits[0][j] = travel[0][j] + margin
        if side in ("high", "both"):
            limits[1][j] = travel[1][j] - margin
    robot_cfg.joint_limits = limits


def _gripper_wrappers(env: Any) -> list[Any]:
    """Each robot's rcs ``GripperWrapper`` in ``env``."""
    from rcs.envs.base import GripperWrapper

    try:
        envs = env.get_wrapper_attr("envs")
    except AttributeError:
        envs = {"": env}
    wrappers: list[Any] = []
    for robot_env in envs.values():
        wrapper = robot_env
        while wrapper is not None and not isinstance(wrapper, GripperWrapper):
            wrapper = getattr(wrapper, "env", None)
        if wrapper is None:
            raise ValueError("the env has no GripperWrapper")
        wrappers.append(wrapper)
    return wrappers


# Binary-gripper checkpoints ran on rcs's ``tam`` branch, whose GripperWrapper
# reported the width as 1 - (1 - width) * 0.856 (a fully closed Robotiq reads
# 0.144). Released rcs reports the plain width, so the client applies the same
# scaling to keep what those checkpoints see unchanged.
BINARY_GRIPPER_WIDTH_SCALE = 0.856


def scale_binary_gripper_width(env: Any) -> None:
    """Make each robot's ``GripperWrapper`` report ``1 - (1 - width) * BINARY_GRIPPER_WIDTH_SCALE``."""
    for wrapper in _gripper_wrappers(env):
        _scale_width(wrapper)


def _scale_width(wrapper: Any) -> None:
    unscaled = wrapper.observation

    def observation(
        observation: dict[str, Any], info: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        observation, info = unscaled(observation, info)
        width = float(observation[wrapper.gripper_key][0])
        observation[wrapper.gripper_key] = [1.0 - (1.0 - width) * BINARY_GRIPPER_WIDTH_SCALE]
        return observation, info

    wrapper.observation = observation


def get_env(cfg: InferenceConfig) -> StorageWrapper:
    if ROBOT_INSTANCE == RobotPlatform.HARDWARE:
        from rcs_fr3.configs import DROIDEnv

        env_creator = DROIDEnv()
        env_creator.robot_ip = ROBOT2IP["right"]
        env_creator.gripper_serial_number = ROBOTIQ_SERIAL["right"]
        hw_cfg = env_creator.config()
        hw_cfg.robot_cfgs["right"].q_home = HOME_POSE
        hw_cfg.robot_cfgs["right"].tcp_offset = Pose()
        override_joint_limits(hw_cfg.robot_cfgs["right"])
        camera_cfgs = build_hardware_camera_cfgs()
        hw_cfg.camera_cfgs = camera_cfgs or None
        hw_cfg.control_mode = CONTROL_MODE
        # measured_gripper: commands return at once so the arm keeps moving
        # while the fingers close, as in the sim data.
        hw_cfg.gripper_cfgs["right"].async_control = cfg.measured_gripper
        hw_cfg.wrapper_cfg.include_depth = INCLUDE_DEPTH
        hw_cfg.wrapper_cfg.binary_gripper = not cfg.measured_gripper
        hw_cfg.wrapper_cfg.home_on_reset = False
        hw_cfg.max_relative_movement = (
            cfg.max_rel_mov_joints if CONTROL_MODE == ControlMode.JOINTS else cfg.max_rel_mov_cart
        )
        hw_cfg.relative_to = RELATIVETO
        hw_cfg.robot_to_shared_base_frame = {
            "right": rcs.common.Pose(
                translation=np.array([0, 0, 0]), rpy_vector=np.array([0, 0, 0])
            ),
        }
        hw_cfg.robot_cfgs["right"].ignore_realtime = True
        hw_cfg.robot_cfgs["right"].speed_factor = 0.4
        hw_cfg.robot_cfgs["right"].policy_rate = cfg.fps
        hw_cfg.robot_cfgs["right"].allow_high_collision = True
        hw_cfg.frequency = cfg.fps
        env_rel = env_creator.create_env(hw_cfg)
        if not cfg.measured_gripper:
            scale_binary_gripper_width(env_rel)
        robot = env_rel.get_wrapper_attr("robot")["right"]
        rcfg = robot.get_config()
        # Gains come from the module-level PD_* constants (shared with the sim
        # branch below) -- edit them there, not here.
        rcfg.kp = PD_KP.copy()
        rcfg.kd = PD_KD.copy()
        rcfg.torque_limit = PD_TORQUE_LIMIT.copy()
        robot.set_config(rcfg)
        stiffness = {
            "profile": PD_PROFILE,
            "kp": np.asarray(rcfg.kp).tolist(),
            "kd": np.asarray(rcfg.kd).tolist(),
            "torque_limit": np.asarray(rcfg.torque_limit).tolist(),
        }
    else:
        # duobench is only needed for the sim env; the hardware client runs without it.
        from duobench.tasks.flipping import FlippingEnvConfig

        scene = FlippingEnvConfig()
        sim_cfg_data = scene.config()
        # Same PD gains as the hardware branch (sim calls the damping term kv).
        sim_cfg_data.robot_cfgs["right"].kp = PD_KP.copy()
        sim_cfg_data.robot_cfgs["right"].kv = PD_KD.copy()
        sim_cfg_data.robot_cfgs["right"].q_home = HOME_POSE
        sim_cfg_data.sim_cfg = SimConfig(
            async_control=True,
            realtime=True,
            frequency=cfg.fps,
            max_convergence_steps=500,
        )
        sim_cfg_data.wrapper_cfg.include_depth = INCLUDE_DEPTH
        sim_cfg_data.control_mode = ControlMode.JOINTS
        sim_cfg_data.relative_to = RELATIVETO
        # The sim gripper's width is already a joint reading.
        sim_cfg_data.wrapper_cfg.binary_gripper = not cfg.measured_gripper
        sim_cfg_data.headless = True
        sim_cfg_data.max_relative_movement = (
            cfg.max_rel_mov_joints if CONTROL_MODE == ControlMode.JOINTS else cfg.max_rel_mov_cart
        )
        env_rel = scene.create_env(sim_cfg_data)
        stiffness = {
            "profile": PD_PROFILE,
            "kp": np.asarray(sim_cfg_data.robot_cfgs["right"].kp).tolist(),
            "kv": np.asarray(sim_cfg_data.robot_cfgs["right"].kv).tolist(),
        }

    env = StorageWrapper(
        env_rel,
        cfg.record_path,
        cfg.instruction,
        batch_size=32,
        max_rows_per_group=2,
        max_rows_per_file=10,
        allow_wrapper_instruction=False,
    )
    # The PD profile and gains in force (PD_PROFILE / PD_*). Read back by
    # eval_log.stiffness_profile for the eval log's run header.
    env.stiffness_profile = stiffness
    return env
