"""Reset robot and objects to a recorded TAMP dataset frame-0 state."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from toyblocks.utils.tamp_dataset import robot_base_pose_np
from toyblocks.utils.tf import local_pose_to_world
from toyblocks.vecgen.math import wxyz_to_xyzw


def reset_from_dataset(dataset_path: str, base_env, device: torch.device) -> None:
    """Reset the robot and objects to the recorded frame-0 state."""
    import pyarrow.parquet as pq
    import pyarrow as pa

    root = Path(dataset_path)
    data_dir = root / "data"
    parquet_files = sorted(data_dir.glob("chunk-*/file-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files under {data_dir}")
    table = pa.concat_tables([pq.read_table(str(p)) for p in parquet_files])
    df = table.to_pandas()
    row = df.iloc[0]

    env_ids = torch.tensor([0], device=device, dtype=torch.int64)
    robot = base_env.robot.articulation

    joint_pos = torch.tensor(
        np.array(row["observation.state.joint_position"], dtype=np.float32),
        device=device, dtype=torch.float32,
    ).unsqueeze(0)
    gripper_pos = float(np.array(row["observation.state.gripper_position"]).flat[0])

    full_joint_pos = robot.data.default_joint_pos.torch.clone()
    full_joint_pos[:, :7] = joint_pos
    num_joints = robot.data.joint_pos.torch.shape[1]
    if num_joints > 7:
        full_joint_pos[:, 7] = gripper_pos

    joint_vel = torch.zeros_like(full_joint_pos)
    robot.write_joint_state_to_sim(full_joint_pos, joint_vel, env_ids=env_ids)
    robot.set_joint_position_target(full_joint_pos, env_ids=env_ids)

    base_pos, base_quat = robot_base_pose_np(robot, env_idx=0)
    for obj_name, obj in base_env.scene.rigid_objects.items():
        col = f"observation.state.object_pose.{obj_name}"
        if col not in df.columns:
            continue
        pose_local = np.asarray(row[col], dtype=np.float32)
        pose_world = local_pose_to_world(pose_local, base_pos, base_quat)
        pos = torch.tensor(pose_world[:3], device=device, dtype=torch.float32).unsqueeze(0)
        # dataset and local_pose_to_world are wxyz; the sim takes xyzw
        quat = wxyz_to_xyzw(torch.tensor(pose_world[3:7], device=device, dtype=torch.float32)).unsqueeze(0)
        root_pose = torch.cat([pos, quat], dim=-1)
        obj.write_root_pose_to_sim(root_pose, env_ids=env_ids)
        obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=device), env_ids=env_ids)

    base_env.scene.write_data_to_sim()
    base_env.sim.step()
    base_env.scene.update(base_env.physics_dt)

    for _ in range(10):
        base_env.sim.step()
        base_env.scene.update(base_env.physics_dt)
    base_env.refresh_cameras(None, 1)
    base_env.scene.update(base_env.physics_dt)
    print(f"[INFO]: Reset to frame-0 state from {dataset_path}")
