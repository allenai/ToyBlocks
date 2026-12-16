"""Thin batched interface over an Isaac Lab autogen env for the vecgen engine.

Everything here is tensor-batched over envs. One *tick* is 4 physics steps at 100 Hz
(0.04 s), the same cadence the TAMP orchestrator uses, so stiffness profiles and the
recorder's ``fps=25`` carry over. In Isaac Lab 3 ``sim.step()`` advances ONE physics step
(Isaac Lab 2 pumped a whole 0.04 s render interval), so :meth:`VecSim.step` loops like
``BaseEnv.step`` does.

Frames: the robot base sits at the env origin with identity rotation, so "base frame"
is world minus ``scene.env_origins``. Isaac Lab 3 / Newton quaternions are xyzw; every
read here returns wxyz and every write takes wxyz (``vecgen.math.pose_from_sim`` /
``pose_to_sim``), so the rest of vecgen and cuRobo stay wxyz.

``launch_app()`` must have been called before this module is imported (it imports
isaaclab lazily inside ``make_env`` to keep that order explicit).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from toyblocks.vecgen.math import pose_from_sim

GRIPPER_OPEN = 0.0
GRIPPER_CLOSE = 0.72  # fr3_softer binary gripper close_command_expr (finger_joint)
# Newton (MJWarp) Robotiq with the fr3_softer gripper actuator (kp 100, effort 1.0, vel 1.0):
# measured 22 ticks to close to 0.72 in free space, 22-26 to open, 24 to the 0.863 limit.
# (PhysX closed in ~6 ticks: GripperActionMarker(wait_steps=24) // 4.)
GRIPPER_WAIT_TICKS = 26
PHYSICS_STEPS_PER_TICK = 4
TICK_DT = 0.04
ARM_JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]
GRIPPER_JOINT_NAME = "finger_joint"
# Robotiq mimic followers of finger_joint (fr3_model_full_robotiq_2f85_newton.usda authors their
# drive maxForce as 1 because MuJoCo rejects an empty force range at model build); vecgen sets
# their effort limit to 0 at runtime so they only follow through the mimic constraints.
MIMIC_FOLLOWER_JOINTS = [
    "left_inner_finger_joint",
    "left_inner_knuckle_joint",
    "right_outer_knuckle_joint",
    "right_inner_finger_joint",
    "right_inner_knuckle_joint",
]
# Robotiq joint dynamics on Newton, from the MuJoCo backend MJCF (where every scripted
# skill worked): MuJoCo joint ``armature`` and passive ``damping`` (= Isaac Lab's joint viscous
# friction coefficient on Newton) for the driven finger_joint and its mimic followers, and the
# mimic equality ``solimp`` (solref 0.005 is already what BaseEnv sets).
GRIPPER_DRIVE_ARMATURE = 0.005
GRIPPER_DRIVE_DAMPING = 0.1
GRIPPER_FOLLOWER_ARMATURE = 0.001
GRIPPER_FOLLOWER_DAMPING = 0.01  # BaseEnv sets 0.2 on Newton
GRIPPER_MIMIC_SOLIMP = (0.95, 0.99, 0.001)
# the MuJoCo backend pad and block contacts: stiff (timeconst 4 ms) and hard (dmin 0.95)
GRASP_CONTACT_SOLREF = (0.004, 1.0)
GRASP_CONTACT_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
GRASP_CONTACT_BODIES = r"/((left|right)_inner_finger$|block_[^/]+(/|$))"
# block contacts with torsional friction (MuJoCo condim 4; Newton's default coefficient 0.005)
BLOCK_CONTACT_CONDIM = 4
# MJWarp solver settings of the MuJoCo backend: the default pyramidal cone / impratio 1 lets
# the grasped block slip
NEWTON_SOLVER_OVERRIDES: dict[str, Any] = {"cone": "elliptic", "impratio": 10.0}
EE_BODY_NAME = "robotiq_arg2f_base_link"


#: Cameras vecgen spawns (and so records) with ``cameras=True``; the scene's left camera is not
#: needed in the videos. Names are BaseEnvCfg.camera_cfgs keys, which are only filled in (scene
#: preset + robot cameras) when the env is built, hence a fixed list.
VIDEO_CAMERAS: tuple[str, ...] = ("front_camera", "gripper_camera")

#: ``TOYBLOCKS_PHYSICS=physx``: build vecgen and eval envs on Isaac Lab 3's PhysX backend instead
#: of Newton (A/B of the Newton grasp physics), with Isaac Lab 2's PhysX settings and robot asset
#: (the Newton usda is authored for MuJoCo); the MJWarp solver / condim overrides and the Newton
#: gripper tweaks are skipped. See :func:`configure_physics`.
PHYSICS_BACKEND: str = os.environ.get("TOYBLOCKS_PHYSICS", "newton")


def configure_physics(env_cfg: Any) -> bool:
    """Set the physics of ``env_cfg`` (built but not yet made) for :data:`PHYSICS_BACKEND`.

    Newton: the MJWarp solver settings ``NEWTON_SOLVER_OVERRIDES`` and block contact condim
    ``BLOCK_CONTACT_CONDIM`` vecgen datagen builds with. PhysX: Isaac Lab 2's PhysX settings and
    robot USD, with Isaac RTX cameras (the Newton rasterizer cannot load that USD). Must run before
    ``gym.make`` (condim and the robot asset are authored when the scene is built). Returns whether
    the backend is PhysX.
    """
    # TOYBLOCKS_CAMERA_RENDERER=isaac_rtx renders the cameras with Isaac RTX on any physics
    # backend (default: each camera's own renderer, the Newton Warp rasterizer on Newton).
    camera_renderer: str | None = os.environ.get("TOYBLOCKS_CAMERA_RENDERER") or None
    if camera_renderer is not None:
        env_cfg.camera_renderer = camera_renderer
    if PHYSICS_BACKEND == "physx":
        import toyblocks.robots.configs.fr3_softer as fr3_softer
        from toyblocks import FRANKA_ROBOTIQ_NEW_USD_FILEPATH
        from isaaclab_physx.physics import PhysxCfg

        fr3_softer.FRANKA_DROID_ARTICULATION_CFG.spawn.usd_path = FRANKA_ROBOTIQ_NEW_USD_FILEPATH.as_posix()
        env_cfg.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=2**22)
        env_cfg.camera_renderer = "isaac_rtx"
        print("[physics] TOYBLOCKS_PHYSICS=physx: PhysX backend, Lab-2 robot USD, RTX cameras", flush=True)
        return True
    if PHYSICS_BACKEND != "newton":
        raise ValueError(f"TOYBLOCKS_PHYSICS must be newton or physx, got {PHYSICS_BACKEND!r}")
    _author_block_condim(BLOCK_CONTACT_CONDIM)
    solver_cfg = env_cfg.sim.physics.solver_cfg
    for key, value in NEWTON_SOLVER_OVERRIDES.items():
        setattr(solver_cfg, key, value)
    return False


def make_env(
    env_path: str | Path,
    num_envs: int,
    device: str,
    cameras: bool = False,
    spawn_cameras: tuple[str, ...] | None = None,
    visual_markers: bool = False,
) -> Any:
    """Build the autogen env exactly as ``scripts/execute_plans.py`` does (``spawn_cameras``
    limits which of the env's cameras are spawned when ``cameras`` is set, default: the
    package's :data:`VIDEO_CAMERAS`; ``visual_markers``: the debug goal / frame markers), with
    the MJWarp solver set to ``NEWTON_SOLVER_OVERRIDES`` and the blocks' contacts to
    ``BLOCK_CONTACT_CONDIM`` (on Newton; see :func:`configure_physics`)."""
    import gymnasium as gym
    from isaaclab_tasks.utils import parse_env_cfg

    from toyblocks.utils.eval_helpers import check_codegen_version

    env_path = Path(env_path)
    if (env_path / "profiles.json").exists():
        check_codegen_version(env_path / "profiles.json", str(env_path))
    spec = importlib.util.spec_from_file_location(env_path.name, env_path / "__init__.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load env package at {env_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[env_path.name] = module  # the entry point is "<pkg>.env:<pkg>_Env"
    spec.loader.exec_module(module)  # registers <pkg>-v0
    task_id = f"{os.path.basename(env_path)}-v0"
    env_cfg = parse_env_cfg(task_id, device=device, num_envs=num_envs, use_fabric=True)
    env_cfg.always_spawn_cameras = cameras
    configure_physics(env_cfg)
    if cameras and spawn_cameras is None:
        spawn_cameras = VIDEO_CAMERAS
    env_cfg.spawn_only_cameras = spawn_cameras
    env_cfg.enable_visual_markers = visual_markers
    return gym.make(task_id, cfg=env_cfg)


def _author_block_condim(condim: int) -> None:
    """Wrap ``rigid_objects.create_cuboid`` / ``create_toy_block`` (the env package's
    ``_setup_scene_objects`` calls them at gym.make) so every block spawn also carries a
    ``MujocoCollisionCfg(condim=...)`` fragment. MJWarp sizes contacts from the largest condim
    when the solver is built, so this cannot be set at runtime."""
    from isaaclab.sim.schemas import UsdPhysicsCollisionCfg
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg

    from toyblocks.utils import rigid_objects

    for fn_name in ("create_cuboid", "create_toy_block"):
        fn = getattr(rigid_objects, fn_name)
        if getattr(fn, "_vecgen_condim", None) is not None:
            fn = fn.__wrapped__

        def wrapped(*args: Any, _fn: Any = fn, **kwargs: Any) -> Any:
            cfg = _fn(*args, **kwargs)
            for spawn in getattr(cfg.spawn, "assets_cfg", [cfg.spawn]):
                # a fragment list cannot mix in the legacy CollisionPropertiesCfg the helpers
                # set: keep its collision_enabled (the rest are PhysX-only)
                enabled = getattr(spawn.collision_props, "collision_enabled", None)
                spawn.collision_props = [
                    UsdPhysicsCollisionCfg(collision_enabled=enabled),
                    MujocoCollisionCfg(condim=condim),
                ]
            return cfg

        wrapped.__wrapped__ = fn  # type: ignore[attr-defined]
        wrapped._vecgen_condim = condim  # type: ignore[attr-defined]
        setattr(rigid_objects, fn_name, wrapped)


@dataclass
class ProfileTensors:
    stiffness: Tensor
    damping: Tensor
    effort: Tensor
    velocity_limit: Tensor


#: tanh scale (rad) of the friction-compensation push; see VecSim.friction_comp_offset.
FRICTION_COMP_ERR_SCALE: float = 0.003
#: |joint velocity| (rad/s) above which dynamic rather than static friction applies.
FRICTION_COMP_MOVING_VEL: float = 0.01


class VecSim:
    """Batched reads, writes, stepping and snapshots on an autogen env."""

    def __init__(self, env: Any, device: torch.device, base_env_step: bool = False) -> None:
        """``base_env_step``: tick through ``BaseEnv.step_physics`` (see :meth:`step`) instead
        of vecgen's own physics loop."""
        self.env = env
        self.base_env = env.unwrapped
        self.scene = self.base_env.scene
        self.sim = self.base_env.sim
        self.device = device
        self.art = self.scene["robot"]
        self.num_envs = int(self.scene.num_envs)
        self.arm_ids, _ = self.art.find_joints(ARM_JOINT_NAMES)
        self.arm_ids = list(self.arm_ids)
        gripper_ids, _ = self.art.find_joints([GRIPPER_JOINT_NAME])
        self.gripper_id = int(gripper_ids[0])
        # arm joint velocity limits written instead of the stiffness profile's ([7], rad/s)
        self.velocity_limit_override: Tensor | None = None
        ee_ids, _ = self.art.find_bodies([EE_BODY_NAME])
        self.ee_body_id = int(ee_ids[0])
        self.env_origins: Tensor = self.scene.env_origins
        self.object_names: list[str] = list(self.scene.rigid_objects.keys())
        self.block_names: list[str] = [n for n in self.object_names if n.startswith("block")]
        self._arm_idx = torch.as_tensor(self.arm_ids, dtype=torch.long, device=device)
        self._all = torch.arange(self.num_envs, device=device)
        self._gripper_target = torch.full((self.num_envs, 1), GRIPPER_OPEN, device=device)
        self._run_profile: str | None = None  # re-applied after resets (see reset_to_instances)
        # the robot config's PD gains per actuator group (Isaac Lab keeps the cfg-resolved values
        # as _construction_*); reset states carry the gains of the package build, so these are
        # written back after every reset
        self._cfg_gains: list[tuple[list[int], Tensor, Tensor]] = []
        for act in self.art.actuators.values():
            kp = getattr(act, "_construction_stiffness", None)
            kd = getattr(act, "_construction_damping", None)
            if kp is None or kd is None:
                continue
            ji = act.joint_indices
            ids = (
                list(range(self.art.num_joints))[ji]
                if isinstance(ji, slice)
                else [int(i) for i in torch.as_tensor(ji).reshape(-1).tolist()]
            )
            self._cfg_gains.append(
                (
                    ids,
                    torch.as_tensor(kp, device=device).clone(),
                    torch.as_tensor(kd, device=device).clone(),
                )
            )
        self.write_config_gains(self._all)
        follower_ids, _ = self.art.find_joints(MIMIC_FOLLOWER_JOINTS)
        self.follower_ids = [int(i) for i in follower_ids]
        self.art.write_joint_effort_limit_to_sim_index(
            limits=torch.zeros(self.num_envs, len(self.follower_ids), device=device),
            joint_ids=self.follower_ids,
        )
        if getattr(self.base_env, "_is_newton", False):
            self._tune_newton_gripper()
            self._stiffen_grasp_contacts()
        # collider edge lengths [N, K, 3] (block_names order), set by measure_block_dims
        self.block_dims: Tensor | None = None
        self._step_controllers: dict[str, Any] | None = None
        self._step_cols: Tensor | None = None  # target_command columns of the step action
        if base_env_step:
            self._step_controllers = self._make_step_controllers()
            self._step_cols = torch.as_tensor(
                self._step_controllers["joints"]._joint_ids, dtype=torch.long, device=device
            )

    # ----------------------------------------------------------------- reads
    def joint_pos(self) -> Tensor:
        """Arm joint positions ``[N, 7]``."""
        return self.art.data.joint_pos.torch[:, self.arm_ids]

    def joint_vel(self) -> Tensor:
        return self.art.data.joint_vel.torch[:, self.arm_ids]

    def gripper_pos(self) -> Tensor:
        """``[N]`` finger joint position (0 open .. ~0.72 closed)."""
        return self.art.data.joint_pos.torch[:, self.gripper_id]

    def ee_pose(self) -> Tensor:
        """End-effector link pose in the base frame ``[N, 7]`` (xyz, wxyz)."""
        pose = pose_from_sim(self.art.data.body_link_pose_w.torch[:, self.ee_body_id])
        pose[:, :3] -= self.env_origins
        return pose

    def object_pose(self, name: str) -> Tensor:
        """Rigid object root pose in the base frame ``[N, 7]`` (xyz, wxyz)."""
        pose = pose_from_sim(self.scene.rigid_objects[name].data.root_link_pose_w.torch)
        pose[:, :3] -= self.env_origins
        return pose

    def object_poses(self, names: list[str] | None = None) -> Tensor:
        """Stack of object poses ``[N, K, 7]`` in the base frame."""
        names = self.block_names if names is None else names
        return torch.stack([self.object_pose(n) for n in names], dim=1)

    def object_velocity(self, name: str) -> Tensor:
        return self.scene.rigid_objects[name].data.root_vel_w.torch

    def _tune_newton_gripper(self) -> None:
        """Robotiq joint armature / passive damping (replacing BaseEnv's follower viscous
        friction of 0.2) and mimic equality ``solimp`` on Newton (``GRIPPER_*``)."""
        n, dev = self.num_envs, self.device
        drive, fol = [self.gripper_id], self.follower_ids
        art = self.art
        art.write_joint_armature_to_sim_index(
            armature=torch.full((n, 1), GRIPPER_DRIVE_ARMATURE, device=dev), joint_ids=drive
        )
        art.write_joint_armature_to_sim_index(
            armature=torch.full((n, len(fol)), GRIPPER_FOLLOWER_ARMATURE, device=dev),
            joint_ids=fol,
        )
        art.write_joint_viscous_friction_coefficient_to_sim_index(
            joint_viscous_friction_coeff=torch.full((n, 1), GRIPPER_DRIVE_DAMPING, device=dev),
            joint_ids=drive,
        )
        art.write_joint_viscous_friction_coefficient_to_sim_index(
            joint_viscous_friction_coeff=torch.full(
                (n, len(fol)), GRIPPER_FOLLOWER_DAMPING, device=dev
            ),
            joint_ids=fol,
        )
        self._stiffen_mimics()

    def _stiffen_mimics(self) -> None:
        import warp as wp

        solver = self.sim.physics_manager._solver
        is_mimic = wp.to_torch(solver.mjc_eq_to_newton_mimic) >= 0
        eq_solimp = wp.to_torch(solver.mjw_model.eq_solimp)
        eq_solimp[..., :3][is_mimic] = torch.tensor(
            GRIPPER_MIMIC_SOLIMP, device=eq_solimp.device, dtype=eq_solimp.dtype
        )

    def _stiffen_grasp_contacts(self) -> None:
        """Raw MuJoCo ``GRASP_CONTACT_SOLREF`` / ``SOLIMP`` on the pad and block shapes (Newton's
        soft defaults let the stiff mimic fingers sink into the block and twist it in the grasp).
        Written to the Newton model's per-shape ``mujoco`` attributes (solref_mode RAW), which
        the solver re-reads on every SHAPE_PROPERTIES change (e.g. the reset's material DR), so
        they persist."""
        import re

        import warp as wp
        from newton import ModelFlags
        from newton._src.solvers.mujoco.constants import SOLREF_MODE_RAW

        mgr = self.sim.physics_manager
        model = mgr.get_model()
        pat = re.compile(GRASP_CONTACT_BODIES)
        bodies = [i for i, label in enumerate(model.body_label) if pat.search(label)]
        shape_body = wp.to_torch(model.shape_body)
        shapes = torch.nonzero(
            torch.isin(shape_body, torch.tensor(bodies, device=shape_body.device))
        ).reshape(-1)
        attrs = model.mujoco
        wp.to_torch(attrs.solref)[shapes] = torch.tensor(GRASP_CONTACT_SOLREF, device=shapes.device)
        wp.to_torch(attrs.solref_mode)[shapes] = SOLREF_MODE_RAW
        wp.to_torch(attrs.geom_solimp)[shapes] = torch.tensor(
            GRASP_CONTACT_SOLIMP, device=shapes.device
        )
        mgr.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    def collider_bounds(self, name: str) -> tuple[Tensor, Tensor]:
        """Axis-aligned bounds ``(lo, hi)`` ``[N, 3]`` of rigid object ``name``'s collision
        geometry in its body frame, read from the spawned stage.

        Only prims with ``PhysicsCollisionAPI`` count (visual-only parts, e.g. a letter
        block's decals, do not); the body prim's own scale is applied, its pose is not.
        """
        import omni.usd
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            includedPurposes=[
                UsdGeom.Tokens.default_,
                UsdGeom.Tokens.render,
                UsdGeom.Tokens.proxy,
                UsdGeom.Tokens.guide,
            ],
        )
        lo = torch.zeros(self.num_envs, 3)
        hi = torch.zeros(self.num_envs, 3)
        pattern = self.scene.rigid_objects[name].cfg.prim_path
        for e in range(self.num_envs):
            path = pattern.replace("env_.*", f"env_{e}").replace("[^/]+", str(e))
            root = stage.GetPrimAtPath(path)
            if not root.IsValid():
                raise RuntimeError(f"prim {path} not found")
            rng = Gf.Range3d()
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Gprim):
                    rng.UnionWith(cache.ComputeRelativeBound(prim, root).ComputeAlignedRange())
            if rng.IsEmpty():
                raise RuntimeError(f"{path} has no collision geometry")
            scale = Gf.Transform(UsdGeom.Xformable(root).GetLocalTransformation()).GetScale()
            mn, mx = rng.GetMin(), rng.GetMax()
            for a in range(3):
                lo[e, a] = mn[a] * scale[a]
                hi[e, a] = mx[a] * scale[a]
        return lo.to(self.device), hi.to(self.device)

    def measure_block_dims(self) -> tuple[Tensor, Tensor]:
        """Collider edge lengths ``[N, K, 3]`` (body frame, ``block_names`` order) and the
        collider centre's offset from the body origin ``[N, K, 3]``. Planning uses these
        instead of the package's nominal sizes: the toy-block spawn scales the
        decal-inclusive bounding box to the nominal size, so a letter block's collider is
        smaller than it."""
        dims, centre = [], []
        for name in self.block_names:
            lo, hi = self.collider_bounds(name)
            dims.append(hi - lo)
            centre.append(0.5 * (hi + lo))
        self.block_dims = torch.stack(dims, dim=1)
        return self.block_dims, torch.stack(centre, dim=1)

    def measure_table_top(self, name: str = "workspace_table") -> Tensor:
        """Height ``[N]`` of the table collider's top face above the table body origin."""
        _lo, hi = self.collider_bounds(name)
        return hi[:, 2]

    # ---------------------------------------------------------------- writes
    def write_config_gains(self, env_ids: Tensor) -> None:
        """Write the robot config's actuator stiffness / damping for ``env_ids``."""
        for joint_ids, kp, kd in self._cfg_gains:
            self.art.write_joint_stiffness_to_sim_index(
                stiffness=kp[env_ids], joint_ids=joint_ids, env_ids=env_ids
            )
            self.art.write_joint_damping_to_sim_index(
                damping=kd[env_ids], joint_ids=joint_ids, env_ids=env_ids
            )

    def apply_profile(self, name: str, env_ids: Tensor | None = None) -> None:
        """Write a named stiffness profile's gains and snap targets to the current state."""
        from toyblocks.utils.stiffness_profiles import get_profile_tensors

        ids = self._all if env_ids is None else env_ids
        if env_ids is None:
            self._run_profile = name
        if ids.numel() == 0:
            return
        q = self.art.data.joint_pos.torch[ids][:, self.arm_ids]
        cmd = self.art.actuators.target_command
        cmd.set_position_index(value=q, joint_ids=self.arm_ids, env_ids=ids)
        cmd.set_velocity_index(value=torch.zeros_like(q), joint_ids=self.arm_ids, env_ids=ids)
        kp, kd, effort, vlim = get_profile_tensors(name, self.device, batch_size=int(ids.numel()))
        if self.velocity_limit_override is not None:  # e.g. the FR3 joint velocity limits
            vlim = self.velocity_limit_override.to(vlim).expand_as(vlim)
        art = self.art
        art.write_joint_velocity_limit_to_sim_index(
            limits=vlim, joint_ids=self.arm_ids, env_ids=ids
        )
        art.write_joint_stiffness_to_sim_index(stiffness=kp, joint_ids=self.arm_ids, env_ids=ids)
        art.write_joint_damping_to_sim_index(damping=kd, joint_ids=self.arm_ids, env_ids=ids)
        art.write_joint_effort_limit_to_sim_index(
            limits=effort, joint_ids=self.arm_ids, env_ids=ids
        )
        art.write_data_to_sim()

    def command_arm(
        self,
        q_des: Tensor,
        env_ids: Tensor,
        qd: Tensor | None = None,
        qdd: Tensor | None = None,
        target_ff: bool = True,
        friction_comp: bool = False,
    ) -> None:
        """Command arm joint targets for ``env_ids`` with optional target feed-forward.

        ``q_cmd = q_des + (M qdd + kd qd) / kp``: the law of
        ``IsaacRobotVectorized.set_arm_ff_target`` without its Coriolis term, which Isaac Lab 3
        assets do not expose (gravity is compensated by MuJoCo ``gravcomp`` on the arm).
        ``friction_comp`` adds :meth:`friction_comp_offset` so the arm reaches ``q_des``
        despite joint friction. Does not write to sim; call :meth:`flush` once per tick after
        all commands.
        """
        q_cmd = q_des
        if friction_comp:
            q_cmd = q_cmd + self.friction_comp_offset(q_des, env_ids, qd)
        if target_ff and qd is not None and qdd is not None:
            mass = self.art.data.mass_matrix.torch  # [N, J, J] (fixed base: joints only)
            m_arm = mass.index_select(1, self._arm_idx).index_select(2, self._arm_idx)[env_ids]
            kp = self.art.data.joint_stiffness.torch[env_ids][:, self.arm_ids]
            kd = self.art.data.joint_damping.torch[env_ids][:, self.arm_ids]
            tau_ff = torch.bmm(m_arm, qdd.unsqueeze(-1)).squeeze(-1) + kd * qd
            q_cmd = q_cmd + tau_ff / kp.clamp_min(1e-6)
        self.art.actuators.target_command.set_position_index(
            value=q_cmd, joint_ids=self.arm_ids, env_ids=env_ids
        )

    def plan_torque_peak(self, env_id: int, vel: Tensor, acc: Tensor) -> tuple[Tensor, Tensor]:
        """``(dynamic, static)`` per-joint peak torques ``[7]`` the target feed-forward and the
        friction compensation will command along a planned segment (``[T, 7]`` velocity /
        acceleration): dynamic = max_t |M(q0) qdd + viscous qd| with the mass matrix at the
        env's current pose (the plan's start; Coriolis neglected), static = the joint's Coulomb
        friction. The ``kd qd`` term of the feed-forward only cancels the drive's damping on a
        zero velocity target, so it adds no net joint torque; gravity is disabled on the arm."""
        data = self.art.data
        arm = self.arm_ids
        mass = data.mass_matrix.torch  # [N, J, J] (fixed base: joints only)
        m = mass.index_select(1, self._arm_idx).index_select(2, self._arm_idx)[env_id].to(acc)
        visc = getattr(data, "joint_viscous_friction_coeff", None)
        damp = visc.torch[env_id][arm].to(acc) if visc is not None else 0.0
        tau = acc[:, :7] @ m.T + damp * vel[:, :7]
        return tau.abs().max(dim=0).values, data.joint_friction_coeff.torch[env_id][arm].to(acc)

    def friction_comp_offset(self, q_des: Tensor, env_ids: Tensor, qd: Tensor | None = None) -> Tensor:
        """Target offset that cancels the arm's joint friction: ``tau_f / kp`` per joint.

        With the identified joint friction on the arm (Coulomb ~1.5-1.8 Nm, robot configs'
        ``friction``), a PD joint at rest stalls anywhere inside ``friction / kp`` of its
        target -- ~0.03 rad on the kp=50 wrist at the medium profile, so grasps and places
        landed 4-6 mm / ~1 deg off the commanded pose. This pushes with the friction torque
        toward the target: ``tau_f = f_c * tanh(err / FRICTION_COMP_ERR_SCALE)`` where
        ``err = q_des - q`` and ``f_c`` is the static coefficient at rest, the dynamic one
        while the joint moves; plus viscous ``b * qd`` along the planned velocity. ``tanh``
        fades the push out near the target, leaving a residual band of about
        ``f_c / (kp + f_c / FRICTION_COMP_ERR_SCALE)`` instead of ``f_c / kp``.
        """
        data = self.art.data
        arm = self.arm_ids
        q = data.joint_pos.torch[env_ids][:, arm]
        kp = data.joint_stiffness.torch[env_ids][:, arm].clamp_min(1e-6)
        # Newton stores joint friction as an absolute torque (MuJoCo frictionloss, N m) and
        # has no separate dynamic coefficient; read whatever the backend exposes
        f_static = data.joint_friction_coeff.torch[env_ids][:, arm]
        f_dyn = getattr(data, "joint_dynamic_friction_coeff", None)
        f_dyn = f_static if f_dyn is None else f_dyn.torch[env_ids][:, arm]
        moving = data.joint_vel.torch[env_ids][:, arm].abs() > FRICTION_COMP_MOVING_VEL
        f_c = torch.where(moving, f_dyn, f_static)
        tau = f_c * torch.tanh((q_des - q) / FRICTION_COMP_ERR_SCALE)
        visc = getattr(data, "joint_viscous_friction_coeff", None)
        if qd is not None and visc is not None:
            tau = tau + visc.torch[env_ids][:, arm] * qd
        return tau / kp

    def set_arm_joint_friction(self, scale: float) -> None:
        """Scale the arm's static / dynamic / viscous joint friction in sim (A/B: 0 = off)."""
        data = self.art.data
        arm = self.arm_ids
        static = data.joint_friction_coeff.torch[:, arm] * scale
        dynamic = getattr(data, "joint_dynamic_friction_coeff", None)
        self.art.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=static,
            joint_dynamic_friction_coeff=None if dynamic is None else dynamic.torch[:, arm] * scale,
            joint_ids=arm,
        )
        visc = getattr(data, "joint_viscous_friction_coeff", None)
        if visc is not None:
            self.art.write_joint_viscous_friction_coefficient_to_sim_index(
                joint_viscous_friction_coeff=visc.torch[:, arm] * scale, joint_ids=arm
            )

    def set_arm_armature(self, scale: float) -> None:
        """Scale the arm's joint armature in sim (0 = none, as the pre-sysid robot of the Sep data)."""
        armature = getattr(self.art.data, "joint_armature", None)
        if armature is not None:
            self.art.write_joint_armature_to_sim_index(
                armature=armature.torch[:, self.arm_ids] * scale, joint_ids=self.arm_ids
            )

    def arm_dynamics_summary(self) -> str:
        """Env-0 arm stiffness / damping / friction / armature as written to sim (for the run log)."""
        data = self.art.data
        parts = []
        for name in ("joint_stiffness", "joint_damping", "joint_friction_coeff", "joint_dynamic_friction_coeff",
                     "joint_viscous_friction_coeff", "joint_armature"):
            values = getattr(data, name, None)
            if values is not None:
                row = values.torch[0, self.arm_ids]
                parts.append(f"{name.removeprefix('joint_')}={[round(float(v), 3) for v in row]}")
        return " ".join(parts)

    def command_gripper(self, closed: Tensor, env_ids: Tensor) -> None:
        """``closed`` is a bool ``[B]``; sets the finger joint target (no write yet)."""
        target = torch.where(closed, GRIPPER_CLOSE, GRIPPER_OPEN).to(self.device).unsqueeze(-1)
        self._gripper_target[env_ids] = target
        self.art.actuators.target_command.set_position_index(
            value=target, joint_ids=[self.gripper_id], env_ids=env_ids
        )

    def command_gripper_value(self, target: Tensor, env_ids: Tensor) -> None:
        """Explicit finger joint targets ``[B]`` (e.g. 0.9 for the flip's full close)."""
        t = target.to(self.device).reshape(-1, 1)
        self._gripper_target[env_ids] = t
        self.art.actuators.target_command.set_position_index(
            value=t, joint_ids=[self.gripper_id], env_ids=env_ids
        )

    def flush(self) -> None:
        self.art.write_data_to_sim()

    # -------------------------------------------------------------- stepping
    def _make_step_controllers(self) -> dict[str, Any]:
        """One absolute joint-position controller over the arm and gripper joints (one target
        write per tick), used only by :meth:`step` with ``base_env_step``. It is vecgen's own
        instance: switching the robot's control mode would rebuild its controllers and reset an
        RL skill's virtual target, so the robot's mode is left alone."""
        from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg

        if int(self.base_env.cfg.decimation) != PHYSICS_STEPS_PER_TICK:
            raise ValueError(
                f"base_env_step needs decimation {PHYSICS_STEPS_PER_TICK}, "
                f"the env has {self.base_env.cfg.decimation}"
            )
        cfg = JointPositionActionCfg(
            asset_name="robot",
            joint_names=[*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME],
            use_default_offset=False,
        )
        return {"joints": cfg.class_type(cfg=cfg, env=self.base_env)}

    def step(self) -> None:
        """One tick: 4 physics steps with the current targets.

        Default: vecgen's own copy of the ``BaseEnv.step`` physics loop, without its controller
        / ctrl-delay path since vecgen writes joint targets itself. With ``base_env_step`` the
        current arm and gripper targets go in as the action of ``BaseEnv.step_physics``, so the
        env's controller path, ctrl delay and actuation offset / RFI apply as in eval; goals,
        observations and rewards are still not computed per tick."""
        if self._step_controllers is not None and self._step_cols is not None:
            pos = self.art.actuators.target_command.position.torch
            action = pos.index_select(1, self._step_cols)
            robot = self.base_env.robot
            active = robot.controller
            robot.controller = self._step_controllers
            try:
                self.base_env.step_physics(action)
            finally:
                robot.controller = active
            return
        dt = self.sim.get_physics_dt()
        for _ in range(PHYSICS_STEPS_PER_TICK):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=dt)
        if self.sim.is_rendering:
            self.sim.render()

    def forward(self) -> None:
        """Refresh derived buffers (link poses) after a teleport without stepping."""
        self.sim.forward()
        self.scene.update(0.0)

    # ------------------------------------------------------------ resets etc.
    def reset_to_instances(self, env_ids: Tensor, instance_ids: Tensor) -> None:
        """Load reset states ``instance_ids`` into ``env_ids``; the env raises if a state was
        sampled under a different scene profile than the env was spawned with.

        Isaac Lab 3 ``set_state_dict`` also restores the PD gains recorded in the reset state
        (those of the robot config at package build time), so the current robot config's
        gains are written back for every actuator group and the run profile on top."""
        self.base_env._reset_idx(env_ids=env_ids, instance_ids=instance_ids)
        self._gripper_target[env_ids] = GRIPPER_OPEN
        self.write_config_gains(env_ids)
        if self._run_profile is not None:
            self.apply_profile(self._run_profile, env_ids)

    def snapshot(self, env_ids: Tensor) -> dict[str, Any]:
        """Batched state of ``env_ids`` (articulation + rigid objects), base-relative."""
        return self.base_env.get_state_dict(env_ids=env_ids, is_relative=True)

    def restore(self, state: dict[str, Any], env_ids: Tensor) -> None:
        """Write a :meth:`snapshot` back. Targets snap to the restored joint positions.

        ``set_state_dict`` also sets the arm's velocity targets to the snapshot's joint
        velocities; :meth:`command_arm` only writes positions, so a nonzero velocity target
        would stay and hold the arm off every later target (the PD damping term balancing
        the position error). They are zeroed here, as in :meth:`apply_profile`."""
        self.base_env.set_state_dict(state, env_ids=env_ids, is_relative=True)
        cmd = self.art.actuators.target_command
        cmd.set_position_index(
            value=self._gripper_target[env_ids], joint_ids=[self.gripper_id], env_ids=env_ids
        )
        cmd.set_velocity_index(
            value=torch.zeros(int(env_ids.numel()), len(self.arm_ids), device=self.device),
            joint_ids=self.arm_ids,
            env_ids=env_ids,
        )
        self.art.write_data_to_sim()

    def num_reset_states(self) -> int:
        return int(self.base_env.num_reset_states)

    def _require_scene_profiles(self) -> None:
        if not hasattr(self.base_env, "env_scene_profile"):
            raise RuntimeError(
                f"env package {type(self.base_env).__name__} was generated before codegen v4 "
                "and records no per-env scene profile; regenerate it (generate_task_from_pddl.py "
                "or make_superset_env.py) so envs and reset states can be matched by value"
            )

    def env_slots(self) -> list[int]:
        """Spawn slot (scene profile) of every env, as the env package recorded it."""
        self._require_scene_profiles()
        return [int(slot) for slot in self.base_env.env_slots]

    def env_scene_profile(self, e: int) -> dict[str, Any]:
        """Block sizes, friction and table height env ``e`` was spawned with."""
        self._require_scene_profiles()
        return self.base_env.env_scene_profile(e)

    def reset_states_by_slot(self) -> dict[int, list[int]]:
        """Reset states each spawned slot may run, matched by profile value: a state's
        block poses are only valid at the block sizes / friction it was sampled under.
        Packages whose reset states record no profile keep the legacy ``id % K`` map."""
        slots = sorted(set(self.env_slots()))
        ok = self.base_env._reset_state_slot_compat()
        if ok is None:
            n_prof = int(self.base_env.MAX_NON_SIM_STATE_RANDOMIZATIONS)
            return {
                s: [i for i in range(self.num_reset_states()) if i % n_prof == s] for s in slots
            }
        return {s: ok[:, s].nonzero().flatten().tolist() for s in slots}

    def block_sizes(self) -> Tensor:
        """Nominal block dims ``[N, K, 3]`` (``block_names`` order) each env was spawned with."""
        out = torch.zeros(self.num_envs, len(self.block_names), 3)
        for e in range(self.num_envs):
            sizes = self.env_scene_profile(e)["block_sizes"]
            for j, name in enumerate(self.block_names):
                out[e, j] = torch.tensor(sizes[name], dtype=torch.float32)
        return out
