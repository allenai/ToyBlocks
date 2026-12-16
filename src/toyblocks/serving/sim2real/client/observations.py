"""Build the vlagents observations the client sends and unpack the actions it gets back."""

from __future__ import annotations

import copy
from typing import Any

import gymnasium as gym
import numpy as np
from vlagents.policies.interface import Obs, SingleAct, SingleObs

from toyblocks.serving.sim2real.config.client import InferenceConfig
from toyblocks.serving.sim2real.config.hardware import HOME_POSE, INCLUDE_RIGHT
from toyblocks.serving.sim2real.robot.cameras import (
    INTERACTIVE_GUI_CAMERAS,
    mock_camera_frame,
)


def _find_wrapper(env: gym.Env | gym.Wrapper | None, wrapper_type: type) -> gym.Wrapper | None:
    cur: gym.Env | gym.Wrapper | None = env
    while cur is not None:
        if isinstance(cur, wrapper_type):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _sync_camera_frames(env: gym.Env, obs: dict[str, Any]) -> None:
    from rcs.envs.base import CameraSetWrapper

    wrapper = _find_wrapper(env, CameraSetWrapper)
    if wrapper is None:
        return
    updated_obs, _ = wrapper.observation(obs, {})
    camera_key = wrapper.camera_key
    if camera_key in updated_obs:
        obs[camera_key] = updated_obs[camera_key]


def _sync_robot_state(robot_env: gym.Env, robot_obs: dict[str, Any]) -> None:
    from rcs.envs.base import GripperWrapper, RobotWrapper

    try:
        from rcs_fr3.envs import FR3HW
    except ImportError:
        FR3HW = None  # type: ignore[misc, assignment]

    if FR3HW is not None:
        fr3 = _find_wrapper(robot_env, FR3HW)
        if fr3 is not None:
            fresh = fr3.get_obs(dict(fr3.get_wrapper_attr("get_robot_obs")()))
            robot_obs.update(fresh)
            gripper = _find_wrapper(robot_env, GripperWrapper)
            if gripper is not None:
                updated, _ = gripper.observation(robot_obs, {})
                robot_obs.update(updated)
            return

    robot = _find_wrapper(robot_env, RobotWrapper)
    if robot is not None:
        robot_obs.update(robot.get_robot_obs())
    gripper = _find_wrapper(robot_env, GripperWrapper)
    if gripper is not None:
        updated, _ = gripper.observation(robot_obs, {})
        robot_obs.update(updated)


def refresh_policy_obs(env: gym.Env, obs: dict[str, Any], robot_keys: list[str]) -> dict[str, Any]:
    """Refresh camera and robot readings in a cached env observation."""
    _sync_camera_frames(env, obs)
    try:
        envs = env.get_wrapper_attr("envs")
    except Exception:
        envs = None
    if isinstance(envs, dict):
        for robot_key in robot_keys:
            if robot_key not in obs or robot_key not in envs:
                continue
            _sync_robot_state(envs[robot_key], obs[robot_key])
    return obs


def normalize_robot_keys(cfg: InferenceConfig, available_robots: set[str]) -> InferenceConfig:
    cfg.robot_keys = [robot for robot in cfg.robot_keys if robot in available_robots]
    if not cfg.robot_keys and "right" in available_robots:
        cfg.robot_keys = ["right"]
    return cfg


def build_vlagent_obs(
    cameras: dict[str, np.ndarray],
    joints: np.ndarray,
    gripper: float,
    instruction: str,
    robot_key: str = "right",
    info: dict | None = None,
    target_heatmap: np.ndarray | None = None,
    depths: dict[str, np.ndarray] | None = None,
    intrinsics: dict[str, np.ndarray] | None = None,
) -> Obs:
    obs_info = dict(info) if info else {}
    if target_heatmap is not None:
        # Policy-space (u, v); servers/maniflow.py expands it to the heatmap.
        obs_info["target_heatmap_spec"] = np.asarray(target_heatmap, dtype=np.float64)
    if depths:
        obs_info["depths"] = {name: np.asarray(depth) for name, depth in depths.items()}
    if intrinsics:
        obs_info["camera_intrinsics"] = {
            name: np.asarray(K, dtype=np.float32) for name, K in intrinsics.items()
        }
    single_obs = SingleObs(
        cameras=copy.deepcopy(cameras),
        joints=np.asarray(joints, dtype=np.float32),
        gripper=float(gripper),
        info=obs_info,
    )
    return Obs(obs={robot_key: single_obs}, language_instruction=instruction)


def build_dry_run_obs(
    cfg: InferenceConfig,
    cameras: dict[str, np.ndarray] | None = None,
    *,
    target_heatmap: np.ndarray | None = None,
) -> Obs:
    robot_key = cfg.robot_keys[0]
    if cameras is None:
        cameras = {cam: mock_camera_frame(cam) for cam in INTERACTIVE_GUI_CAMERAS}
        if INCLUDE_RIGHT:
            cameras.update(
                {
                    f"{cam}_right": mock_camera_frame(f"{cam}_right")
                    for cam in INTERACTIVE_GUI_CAMERAS
                }
            )
    return build_vlagent_obs(
        cameras=cameras,
        joints=np.asarray(HOME_POSE[:7], dtype=np.float32),
        gripper=1.0,
        instruction=cfg.instruction,
        robot_key=robot_key,
        info={
            "velo": np.zeros(7, dtype=np.float32),
            "ee_xyz": np.zeros(3, dtype=np.float32),
            "play_mode": 1.0,
            "measured_gripper": cfg.measured_gripper,
        },
        target_heatmap=target_heatmap,
    )


def unpack_single_act(single_act: SingleAct) -> tuple[np.ndarray, float]:
    """Split one agent ``SingleAct`` into ``(joint targets, gripper)``."""
    return np.asarray(single_act.action, dtype=np.float32), float(single_act.gripper)
