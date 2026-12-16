"""Eval observation layout on Isaac Lab 3.

The eval loop and the policy obs transforms (``toyblocks.serving.obs_transforms``) read the
Isaac Lab 2 ``BaseEnv`` observation dict::

    {"agent": {"joint_pos": (N, J), "joint_vel": (N, J), "ee_pos": (N, 3), ...},
     "images": {cam: {"rgb": (N, H, W, 3), "depth": (N, H, W, 1), "intrinsics": (N, 3, 3)}}}

with ``joint_pos[:, :7]`` the arm and ``joint_pos[:, 7]`` the gripper (``finger_joint``). The
Isaac Lab 3 ``BaseEnv`` emits ``agent.joint_pos_arm`` / ``joint_pos_gripper`` / ``joint_vel_*``
instead and only ``rgb`` per camera. :class:`Lab2ObsLayout` adds the Isaac Lab 2 keys (arm then
gripper, so the gripper stays at index 7), the end-effector position in the env frame (the
robot config's ``ee_body_name``, what the recorder writes as ``observation.state.ee_position``)
and per-camera metric depth (``distance_to_image_plane``) + intrinsics, and turns any remaining
``ProxyArray`` leaves into tensors.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import torch


def _tensor(x: Any) -> Any:
    return getattr(x, "torch", x)


def _to_tensors(tree: Any) -> Any:
    if isinstance(tree, dict):
        return {k: _to_tensors(v) for k, v in tree.items()}
    return _tensor(tree)


class Lab2ObsLayout(gym.ObservationWrapper):
    """Isaac Lab 2 eval observation keys on an Isaac Lab 3 ``BaseEnv``."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        base = env.unwrapped
        self.base_env = base
        art = base.robot.articulation
        self._arm_ids = list(base.kinematics.joint_ids)
        self._gripper_ids = list(base._gripper_single_joint_ids)
        ee_name = base._robot_cfg.ee_body_name
        ids, _ = art.find_bodies([ee_name])
        self._ee_body = int(ids[0])

    def observation(self, obs: Any) -> Any:
        if not isinstance(obs, dict):
            return obs
        obs = _to_tensors(obs)
        base = self.base_env
        art = base.robot.articulation
        q = art.data.joint_pos.torch
        qd = art.data.joint_vel.torch
        agent = dict(obs.get("agent", {}))
        agent["joint_pos"] = torch.cat([q[:, self._arm_ids], q[:, self._gripper_ids]], dim=-1)
        agent["joint_vel"] = torch.cat([qd[:, self._arm_ids], qd[:, self._gripper_ids]], dim=-1)
        agent["ee_pos"] = (
            art.data.body_link_pose_w.torch[:, self._ee_body, :3] - base.scene.env_origins
        )
        obs["agent"] = agent
        images = obs.get("images")
        if isinstance(images, dict):
            for cam_name, entry in images.items():
                cam = base.cameras.get(cam_name)
                if cam is None:
                    continue
                out = cam.data.output
                if "distance_to_image_plane" in out.keys():
                    entry["depth"] = _tensor(out["distance_to_image_plane"])
                entry["intrinsics"] = _tensor(cam.data.intrinsic_matrices)
        return obs


def controller_joint_ids(term: Any) -> list[int]:
    """An action term's ``_joint_ids`` as ints: Isaac Lab 3 keeps them as a warp array, which
    torch cannot index with."""
    ids = term._joint_ids
    if isinstance(ids, slice):
        return list(range(ids.stop))[ids]
    if hasattr(ids, "numpy") and not isinstance(ids, torch.Tensor):  # wp.array
        import warp as wp

        ids = wp.to_torch(ids)
    if isinstance(ids, torch.Tensor):
        return [int(i) for i in ids.reshape(-1).tolist()]
    return [int(i) for i in ids]
