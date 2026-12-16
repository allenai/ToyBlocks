"""The simulator surface the stage-1 predicate samplers use, over an Isaac Lab scene.

The samplers in :mod:`toyblocks.vecgen.sampling.predicates` were written against
``tmp3``'s ``IsaacLabSimulatorVectorized``; this class keeps the same call names and
semantics (``get_pose`` / ``set_rigid_object_pose`` with ``local``, ``get_size`` per env
through :meth:`get_rigid_object`, ``obj_prim_scene_mapping`` as the set of block names)
so the samplers port line for line and sample the same distributions.

Frames: the local env frame is the robot base frame (robot root pose, as TAMP's
``env_base_poses``); with the base at the env origin and identity rotation this is world
minus ``scene.env_origins``. Poses in and out of this class are wxyz (the samplers' and
vecgen's convention); Isaac Lab 3 xyzw is converted at the read / write calls.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from toyblocks.vecgen.math import pose_from_sim, pose_to_sim, quat_apply, quat_inverse, quat_mul


class SceneObject:
    """Per-env object size (``get_size(env)``) for the samplers.

    Sizes are each env's real extent from ``obs_utils.get_bounding_box`` (the source
    ``BaseEnv.get_state_dict`` records and ``set_state_dict`` asserts against), so they
    follow the per-slot size prototypes of the Isaac Lab 3 codegen. tmp3's
    ``IsaacObjectWrapper.get_size`` measured the env-0 prim's local USD box instead, which
    for multi-asset letter blocks was not the block's extent (~0.35 x 0.31 x 0.038 m).
    """

    def __init__(self, asset: Any, name: str) -> None:
        from toyblocks.utils import obs_utils

        self.object = asset
        self.name = name
        bbox = obs_utils.get_bounding_box(asset)  # [N, 2, 3]
        self._sizes: Tensor = (bbox[:, 1] - bbox[:, 0]).float()

    def get_size(self, env_idx: int | None = None) -> tuple[float, float, float]:
        size = self._sizes[0 if env_idx is None else env_idx]
        return (float(size[0]), float(size[1]), float(size[2]))


class SceneSim:
    """Batched pose reads/writes and per-env sizes for the scene's rigid objects.

    ``block_names`` plays the role of tmp3's ``obj_prim_scene_mapping`` keys: the objects
    an on-table placement must keep clear of (every block, not the table).
    """

    def __init__(self, env: Any, block_names: list[str]) -> None:
        self.base_env = env.unwrapped
        self.scene = self.base_env.scene
        self.device = torch.device(self.base_env.device)
        self.num_envs = int(self.scene.num_envs)
        self.obj_prim_scene_mapping: dict[str, str] = {
            n: self.scene[n].cfg.prim_path for n in block_names
        }
        self._objects: dict[str, SceneObject] = {}
        self._base_pose: Tensor = pose_from_sim(self.scene["robot"].data.root_link_pose_w.torch)

    def root_poses(self, name: str) -> Tensor:
        """World root poses of every env ``[N, 7]`` (xyz, wxyz)."""
        return pose_from_sim(self.scene[name].data.root_link_pose_w.torch)

    def write_root_poses(self, name: str, poses: Tensor) -> None:
        """Write world root poses ``[N, 7]`` (xyz, wxyz) for every env."""
        self.scene[name].write_root_pose_to_sim_index(root_pose=pose_to_sim(poses))

    def get_rigid_object(self, name: str) -> SceneObject:
        if name not in self._objects:
            self._objects[name] = SceneObject(self.scene[name], name)
        return self._objects[name]

    def _to_local(self, pose: Tensor, env_idx: int) -> Tensor:
        base = self._base_pose[env_idx]
        inv = quat_inverse(base[3:])
        return torch.cat([quat_apply(inv, pose[:3] - base[:3]), quat_mul(inv, pose[3:])])

    def _to_world(self, pose: Tensor, env_idx: int) -> Tensor:
        base = self._base_pose[env_idx]
        return torch.cat([quat_apply(base[3:], pose[:3]) + base[:3], quat_mul(base[3:], pose[3:])])

    def get_pose(self, name: str, env_idx: int | None = 0, local: bool = True) -> Tensor:
        """``[num_envs, 7]`` when ``env_idx`` is None (local = minus env origins), else ``[7]``."""
        root = pose_from_sim(self.scene[name].data.root_link_pose_w.torch)
        if env_idx is None:
            poses = root
            if local:
                poses[:, :3] -= self.scene.env_origins
            return poses
        pose = root[env_idx, :7]
        return self._to_local(pose, env_idx) if local else pose.clone()

    def set_rigid_object_pose(
        self, name: str, pose: Tensor, env_idx: int | None = None, local: bool = False
    ) -> None:
        """Write one env's root pose (and zero its velocity)."""
        env_idx = 0 if env_idx is None else env_idx
        pose = torch.as_tensor(pose, device=self.device, dtype=torch.float32)
        if local:
            pose = self._to_world(pose, env_idx)
        asset = self.scene[name]
        ids = torch.tensor([env_idx], device=asset.device)
        asset.write_root_pose_to_sim_index(
            root_pose=pose_to_sim(pose.to(asset.device)).unsqueeze(0), env_ids=ids
        )
        asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(1, 6, device=asset.device), env_ids=ids
        )
