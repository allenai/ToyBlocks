import warnings
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets.rigid_object.rigid_object import RigidObject
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.markers.visualization_markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sensors.contact_sensor import ContactSensorCfg
from isaaclab.utils import math

from toyblocks.tasks.distractor_env import DistractorEnv
from toyblocks.tasks.reward_kernels import (
    progress_kernel,
    progress_rate_kernel,
    tilted_softstep_kernel,
)
from toyblocks.utils import randomization_utils, rigid_objects

from .flip_env_cfg import FlipEnvCfg


class FlipEnv(DistractorEnv):
    """Flip task: the gripper starts above a block, holds itself closed for the whole
    episode, and has to tip the block 90 deg onto an adjacent face so it matches a goal
    pose sampled a short distance away on the table.

    The goal orientation is one of 4 discrete +-90 deg rotations about the block's own
    (yawed) horizontal axes -- i.e. the block tips over one of its 4 upright side faces.
    Which face ends up on top depends on the cube symmetry the block spawned in, so the
    task is only ever "roll it once in this direction", never a compound rotation.
    """

    cfg: FlipEnvCfg

    block: RigidObject
    goal: RigidObject

    # intermediate values
    object_pos: torch.Tensor
    object_quat: torch.Tensor
    object_to_tcp: torch.Tensor
    pos_error: torch.Tensor
    axis_angle_error: torch.Tensor

    reach_target: torch.Tensor  # (num_envs, 3), env-local
    _reach_dist: torch.Tensor
    reach_rate: torch.Tensor  # (num_envs,), error shrink rate in m/s, positive = progress
    pos_rate: torch.Tensor  # (num_envs,), m/s
    ori_rate: torch.Tensor  # (num_envs,), rad/s
    reach_gain: torch.Tensor  # (num_envs,), reach_rate counted only beyond the episode's best
    ori_gain: torch.Tensor
    reach_retreat: torch.Tensor  # (num_envs,), rate away from the goal, >= 0
    ori_retreat: torch.Tensor
    reach_at_mark: torch.Tensor  # (num_envs,) bool, at the episode's best distance so far
    ori_at_mark: torch.Tensor
    ori_fine_progress: (
        torch.Tensor
    )  # (num_envs,), shrink of the smoothly clamped near-goal ori error
    pos_progress: torch.Tensor  # (num_envs,), m, shrink of the distance to the goal
    ori_inner_progress: (
        torch.Tensor
    )  # (num_envs,), rad, shrink of the ori error clamped to the threshold
    pos_inner_progress: torch.Tensor  # (num_envs,), m, same for pos, once oriented
    # Offset from the block's origin to the top-face edge it must tip over, expressed in the
    # BLOCK's own frame so it stays on the same physical spot as the block turns. Chosen at
    # reset from the flip direction; rotated out with the live block quat every step.
    reach_offset_local: torch.Tensor  # (num_envs, 3)
    ee_force: torch.Tensor  # (num_envs,), gripper-block contact force, logged only

    # evaluation / visualization
    reached_pose: torch.Tensor
    reached_orientation: torch.Tensor
    block_arrow: VisualizationMarkers
    goal_arrow: VisualizationMarkers
    ee_footprint_visuals: VisualizationMarkers
    reach_target_visuals: VisualizationMarkers

    # The 4 flips, as XYZ euler triples in the block's own yawed horizontal frame.
    discrete_orientation_options: torch.Tensor

    def _init_cfg(self, cfg: FlipEnvCfg):
        super()._init_cfg(cfg)
        self.thresh_cfg = self.cfg.thresholds
        self.term_cfg = self.cfg.termination
        self.rew_cfg = self.cfg.reward

    def _setup_scene_objects(self):
        if self.cfg.enable_distractors:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support distractors: the block sweeps "
                "through the space beside it as it tips, so a layout would need its own "
                "clearance rules for that swept volume rather than the align-style ones."
            )

        scene_cfg = self.cfg.scene
        scene_cfg.block = rigid_objects.create_toy_block(
            prim_path="/World/envs/env_[^/]+/Block",
            sizes=self.block_profile_sizes,
            init_pos=(0.5, 0.0, self.dr_cfg.block_size[2] / 2),
        )
        scene_cfg.goal = rigid_objects.create_toy_block(
            prim_path="/World/envs/env_[^/]+/Goal",
            sizes=self.block_profile_sizes,
            init_pos=(0.5, 0.05, self.dr_cfg.block_size[2] / 2),
            # roll +90 deg, i.e. flip option 0 -- matches the deterministic goal used when
            # init_randomization.randomize_goal_pose is off.
            init_quat=(2**-0.5, 0.0, 0.0, 2**-0.5),
            kinematic=True,
            collision=False,
            visible=True,
        )
        # NOTE: newton treats no collision as massless w/o setting a value, causes issues
        for goal_spawn in getattr(scene_cfg.goal.spawn, "assets_cfg", [scene_cfg.goal.spawn]):
            goal_spawn.mass_props = {"/Alphabet_Block": [sim_utils.MassCfg(mass=1.0)]}
            goal_spawn.mass_props_create_if_missing = True
        if self.block_profile_ids_per_env is not None:
            scene_cfg.block.spawn.asset_indices = self.block_profile_ids_per_env
            scene_cfg.goal.spawn.asset_indices = self.block_profile_ids_per_env

        # Contact sensors: each finger vs the table surface.
        env_ns = "/World/envs/env_[^/]+"
        table_filter = [f"{env_ns}/workspace_table"]
        for finger in ["left_inner_finger", "right_inner_finger"]:
            setattr(
                scene_cfg,
                f"contact:finger_{finger}",
                ContactSensorCfg(
                    prim_path=f"{env_ns}/Robot/panda/{finger}",
                    filter_prim_paths_expr=table_filter,
                    track_air_time=False,
                    history_length=self.cfg.decimation,
                ),
            )
        # NOTE: unfiltered, so net_forces_w is every contact (cube, table, ...) on each gripper link
        gripper_links = (
            "robotiq_arg2f_base_link|(left|right)_(outer|inner)_(knuckle|finger)(_link)?"
        )
        setattr(
            scene_cfg,
            "contact:gripper",
            ContactSensorCfg(
                prim_path=f"{env_ns}/Robot/panda/({gripper_links})",
                track_air_time=False,
                history_length=self.cfg.decimation,
            ),
        )
        # Pairwise gripper-link vs block force. A filtered sensor must match one prim per env, so
        # one sensor per link (same pattern as BaseEnv's contact_filter sensors).
        self._gripper_link_names = ["robotiq_arg2f_base_link"] + [
            f"{side}_{part}"
            for side in ("left", "right")
            for part in (
                "outer_knuckle",
                "inner_knuckle",
                "outer_finger",
                "inner_finger",
                "inner_finger_link",
            )
        ]
        for link in self._gripper_link_names:
            setattr(
                scene_cfg,
                f"contact:gripper_block_{link}",
                ContactSensorCfg(
                    prim_path=f"{env_ns}/Robot/panda/{link}",
                    # the block's rigid body prim (newton matches filters against body paths)
                    filter_prim_paths_expr=[f"{env_ns}/Block/Alphabet_Block"],
                    track_air_time=False,
                    history_length=self.cfg.decimation,
                ),
            )

        super()._setup_scene_objects()

    def _setup_scene(self):
        super()._setup_scene()
        self.block: RigidObject = self.scene["block"]
        self.goal: RigidObject = self.scene["goal"]

        self.block_arrow = VisualizationMarkers(
            cfg=GREEN_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/BlockArrow")
        )
        self.goal_arrow = VisualizationMarkers(
            cfg=BLUE_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/GoalArrow")
        )
        self.block_arrow.set_visibility(True)
        self.goal_arrow.set_visibility(True)

        # NOTE: hacky alternative to explicit collision checking at init
        ee_footprint_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/EeFootprintVisuals",
            markers={
                f"ee_footprint_corner_{i}": sim_utils.SphereCfg(
                    radius=0.0025,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0)),
                )
                for i in range(4)
            },
        )
        self.ee_footprint_visuals = VisualizationMarkers(cfg=ee_footprint_cfg)
        self.ee_footprint_visuals.set_visibility(True)

        # Center of the current reach set (top-face edge to press, then block center once flipped).
        reach_target_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/ReachTargetVisuals",
            markers={
                "reach_target": sim_utils.SphereCfg(
                    radius=0.005,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 1.0)),
                )
            },
        )
        self.reach_target_visuals = VisualizationMarkers(cfg=reach_target_cfg)
        self.reach_target_visuals.set_visibility(True)

    def _after_scene_setup(self):
        super()._after_scene_setup()
        self._finger_contact_sensors = [
            self.scene.sensors["contact:finger_left_inner_finger"],
            self.scene.sensors["contact:finger_right_inner_finger"],
        ]
        self._gripper_contact_sensor = self.scene.sensors["contact:gripper"]
        self._gripper_block_contact_sensors = [
            self.scene.sensors[f"contact:gripper_block_{link}"] for link in self._gripper_link_names
        ]

        # The 4 flips, as XYZ euler triples applied in the block's own yawed horizontal
        # frame (see _reset_initialization): roll right/left, pitch forward/backward.
        self.discrete_orientation_options = torch.tensor(
            [
                (1.5708, 0.0, 0.0),  # roll +90 deg: -Y face to the bottom, +Y face to the top
                (-1.5708, 0.0, 0.0),  # roll -90 deg: +Y face to the bottom, -Y face to the top
                (0.0, 1.5708, 0.0),  # pitch +90 deg: +X face to the bottom, -X face to the top
                (0.0, -1.5708, 0.0),  # pitch -90 deg: -X face to the bottom, +X face to the top
            ],
            device=self.device,
        )
        self.reach_offset_local = torch.zeros(self.num_envs, 3, device=self.device)
        # env-local block center at spawn and after a clean roll over the tipping edge (table frame at reset)
        self.flip_start_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.flip_land_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._up_axis = (
            torch.tensor([0.0, 0.0, 1.0], device=self.device).unsqueeze(0).expand(self.num_envs, -1)
        )

        # errors at the start of the step; nan after a reset so the first step's rate is 0
        self._last_reach_dist = torch.full((self.num_envs,), float("nan"), device=self.device)
        self._last_pos_err = self._last_reach_dist.clone()
        self._last_ori_err = self._last_reach_dist.clone()
        self._last_ori_fine = self._last_reach_dist.clone()
        self._last_ori_inner = self._last_reach_dist.clone()
        self._last_pos_inner = self._last_reach_dist.clone()
        # best distance so far this episode; nan until the first post-reset compute
        self._reach_mark = self._last_reach_dist.clone()
        self._ori_mark = self._last_reach_dist.clone()
        self._in_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._oriented_once = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # tcp_pos at the start of the step; nan after a reset so the first step's rate is 0
        self.last_tcp_pos = torch.full((self.num_envs, 3), float("nan"), device=self.device)
        self.last_last_tcp_pos = self.last_tcp_pos.clone()
        self.tcp_rate_max = torch.zeros(self.num_envs, device=self.device)
        # gripper-block force, logged only
        self.ee_excess_force_cumulative = torch.zeros(self.num_envs, device=self.device)
        self.ee_force_max = torch.zeros(self.num_envs, device=self.device)

        # Hold the gripper closed to `gripper_close_fraction` of its travel
        self._finger_joint_ids, _ = self.robot.articulation.find_joints(["finger_joint"])
        finger_upper = self.robot.articulation.data.joint_pos_limits.torch[
            0, self._finger_joint_ids, 1
        ]
        self.robot.articulation.data.default_joint_pos.torch[:, self._finger_joint_ids] = (
            self.robot_cfg.gripper_close_fraction * finger_upper
        ).unsqueeze(0)

        # NOTE: avoid gripper joints since policy doesn't control those
        self._tracking_joint_ids = [
            i
            for i, n in enumerate(self.robot.articulation.joint_names)
            if not any(k in n for k in ("finger", "knuckle"))
        ]

    def _update_visualization_markers(self):
        super()._update_visualization_markers()
        self.block_arrow.visualize(
            self.block.data.root_pos_w.torch, self.block.data.root_quat_w.torch
        )
        self.goal_arrow.visualize(self.goal.data.root_pos_w.torch, self.goal.data.root_quat_w.torch)
        self.reach_target_visuals.visualize(
            translations=(self.reach_target + self.scene.env_origins).repeat_interleave(2, dim=0)
        )

        half_l = self.init_cfg.ee_footprint_half_length
        half_w = self.init_cfg.ee_footprint_half_width
        footprint_corners_local = torch.tensor(
            [
                [half_w, half_l, 0.0],
                [half_w, -half_l, 0.0],
                [-half_w, -half_l, 0.0],
                [-half_w, half_l, 0.0],
            ],
            device=self.device,
        )
        footprint_corners_local = (
            footprint_corners_local.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3)
        )
        tcp_quat_exp = self.tcp_quat.unsqueeze(1).expand(-1, 4, -1).reshape(-1, 4)
        rotated_corners = math.quat_apply(tcp_quat_exp, footprint_corners_local)
        tcp_pos_w = (self.tcp_pos + self.scene.env_origins).unsqueeze(1).expand(-1, 4, -1)
        footprint_translations = (tcp_pos_w.reshape(-1, 3) + rotated_corners).reshape(
            self.num_envs * 4, 3
        )
        footprint_translations[:, 2] += 0.05
        footprint_indices = list(range(4)) * self.num_envs
        self.ee_footprint_visuals.visualize(
            translations=footprint_translations, marker_indices=footprint_indices
        )

    @property
    def visualization_markers(self) -> dict:
        return {
            **super().visualization_markers,
            "block_arrow": self.block_arrow,
            "goal_arrow": self.goal_arrow,
            "ee_footprint": self.ee_footprint_visuals,
            "reach_target": self.reach_target_visuals,
        }

    def _compute_goals(self):
        self.goal_pos = self.goal.data.root_pos_w.torch.clone() - self.scene.env_origins
        self.goal_quat = self.goal.data.root_quat_w.torch
        # force_matrix_w_history is (N, history, bodies, filters, 3); the mean over the decimation
        # substeps is the impulse over the control step, not the last 10 ms sample
        left_force = (
            self._finger_contact_sensors[0]
            .data.force_matrix_w_history.torch.mean(dim=1)[:, 0, 0, :]
            .norm(dim=-1)
        )  # (num_envs,)
        right_force = (
            self._finger_contact_sensors[1]
            .data.force_matrix_w_history.torch.mean(dim=1)[:, 0, 0, :]
            .norm(dim=-1)
        )  # (num_envs,)
        self.table_penetration = (
            left_force + right_force
        )  # (num_envs,), >0 when fingers touch table
        # gripper-block force only (summed over links); table and self contacts are excluded
        self.ee_force = sum(
            sensor.data.force_matrix_w_history.torch.mean(dim=1)[:, 0, 0, :].norm(dim=-1)
            for sensor in self._gripper_block_contact_sensors
        )

    def _compute_intermediate_values(self):
        super()._compute_intermediate_values()
        self.object_pos = self.block.data.root_pos_w.torch - self.scene.env_origins
        self.object_quat = self.block.data.root_quat_w.torch
        self.object_to_tcp = self.tcp_pos - self.object_pos

        self.pos_error, self.axis_angle_error = math.compute_pose_error(
            self.object_pos, self.object_quat, self.goal_pos, self.goal_quat
        )
        self.reached_orientation = (
            self.axis_angle_error.norm(dim=-1) < self.cfg.orientation_threshold
        )
        self.reached_pose = (
            self.pos_error.norm(dim=-1) < self.cfg.distance_threshold
        ) & self.reached_orientation

        # Reach, in two phases. Still to flip: a sphere of reach_point_radius around the midpoint
        # of the top-face edge the block has to tip over (pinned in the block frame at reset).
        # Oriented once: the rotate set, the cylinder around the block over the reach_z_frac band
        # of its height, radius sqrt(2) * half side + tip width, minus the block's own footprint.
        half = self.block_sizes[:, 0] / 2
        edge_point = self.object_pos + math.quat_apply(self.object_quat, self.reach_offset_local)
        d_point = ((self.ee_tip_pos - edge_point).norm(dim=-1) - self.cfg.reach_point_radius).clamp(
            min=0.0
        )
        table_quat_inv = math.quat_inv(self.table_quat)
        rel = math.quat_apply(table_quat_inv, self.ee_tip_pos - self.object_pos)
        axes = math.quat_apply(
            math.quat_mul(table_quat_inv, self.object_quat).repeat_interleave(3, dim=0),
            torch.eye(3, device=self.device).repeat(self.num_envs, 1),
        ).view(self.num_envs, 3, 3)[:, :, :2]
        d_out = (rel[:, :2].norm(dim=-1) - (2**0.5 * half + self.robot_cfg.ee_tip_width)).clamp(
            min=0.0
        )
        d_in = (half - (axes @ rel[:, :2].unsqueeze(-1)).squeeze(-1).abs().amax(dim=1)).clamp(
            min=0.0
        )
        d_xy = d_out + d_in
        z_lo, z_hi = ((f - 0.5) * 2 * half for f in self.cfg.reach_z_frac)
        d_z = (z_lo - rel[:, 2]).clamp(min=0.0) + (rel[:, 2] - z_hi).clamp(min=0.0)
        d_set = torch.sqrt(d_xy.square() + d_z.square())
        self.fingertip_pos = self.ee_tip_pos
        # this step's progress under the definition in force at its start; the latch flips after
        d_old = torch.where(self._oriented_once, d_set, d_point)

        # per-second shrink rate of each task error; positive = moving towards the goal
        self.reach_rate = torch.nan_to_num((self._last_reach_dist - d_old) / self.step_dt, nan=0.0)
        self.ori_rate = torch.nan_to_num(
            (self._last_ori_err - self.axis_angle_error.norm(dim=-1)) / self.step_dt, nan=0.0
        )

        # progress beyond the episode's best so far, and retreat
        self.reach_gain, self._reach_mark, self.reach_at_mark = self._progress(
            d_old, self._reach_mark, self.rew_cfg.reach_mark_tol
        )
        self.ori_gain, self._ori_mark, self.ori_at_mark = self._progress(
            self.axis_angle_error.norm(dim=-1), self._ori_mark, self.rew_cfg.ori_mark_tol
        )
        self.reach_retreat = (-self.reach_rate).clamp(min=0.0)
        self.ori_retreat = (-self.ori_rate).clamp(min=0.0)

        # switch the reach target once oriented: the mark restarts at the new distance
        switched = self.reached_orientation & ~self._oriented_once
        self._oriented_once |= self.reached_orientation
        self._reach_dist = torch.where(self._oriented_once, d_set, d_point)
        self._reach_mark = torch.where(switched, self._reach_dist, self._reach_mark)
        self.reach_target = torch.where(
            self._oriented_once.unsqueeze(-1), self.object_pos, edge_point
        )

        # near-goal ori error with a smooth clamp: slope 1 - smoothstep(err / ori_core), so the
        # linear refinement term ramps in from 0 at the core edge to full pay at the goal
        s = (self.axis_angle_error.norm(dim=-1) / self.rew_cfg.ori_core).clamp(max=1.0)
        self._ori_fine = self.rew_cfg.ori_core * (s - s**3 + s**4 / 2)
        self.ori_fine_progress = torch.nan_to_num(self._last_ori_fine - self._ori_fine, nan=0.0)
        # inside the success thresholds the clamped errors pay again, at the inner weights
        self._ori_inner = self.axis_angle_error.norm(dim=-1).clamp(
            max=self.cfg.orientation_threshold
        )
        self.ori_inner_progress = torch.nan_to_num(self._last_ori_inner - self._ori_inner, nan=0.0)

        # pos: until oriented, drift outside pos_flip_free_radius of the spawn -> landing segment;
        # then the distance to the goal. Progress uses the definition in force at the step's start
        self._oriented_at_start = self._oriented_once & ~switched
        goal_dist = self.pos_error.norm(dim=-1)
        seg = self.flip_land_pos - self.flip_start_pos
        rel = self.object_pos - self.flip_start_pos
        t = ((rel * seg).sum(-1) / seg.square().sum(-1).clamp(min=1e-9)).clamp(0.0, 1.0)
        d_flip = (
            (rel - t.unsqueeze(-1) * seg).norm(dim=-1) - self.rew_cfg.pos_flip_free_radius
        ).clamp(min=0.0)
        d_pos_old = torch.where(self._oriented_at_start, goal_dist, d_flip)
        self.pos_progress = torch.nan_to_num(self._last_pos_err - d_pos_old, nan=0.0)
        self.pos_rate = self.pos_progress / self.step_dt
        self._pos_dist = torch.where(self._oriented_once, goal_dist, d_flip)
        self._pos_inner = goal_dist.clamp(max=self.cfg.distance_threshold)
        self.pos_inner_progress = torch.where(
            self._oriented_at_start,
            torch.nan_to_num(self._last_pos_inner - self._pos_inner, nan=0.0),
            0.0,
        )

        # per-step regularization values
        ids = self._tracking_joint_ids
        data = self.robot.articulation.data
        self.torque_mag = self.robot.articulation.actuators.applied_effort.torch.norm(dim=-1)
        self.act_mag = self.actions.norm(dim=-1)
        self.act_rate = (self.actions - self.prev_actions).norm(dim=-1)
        target = self.robot.articulation.actuators.target_command.position.torch
        self.joint_tracking_err = (target[:, ids] - data.joint_pos.torch[:, ids]).norm(dim=-1)
        self.tcp_rate = torch.nan_to_num((self.tcp_pos - self.last_tcp_pos).norm(dim=-1), nan=0.0)
        self.tcp_smoothness = torch.nan_to_num(
            (self.tcp_pos - 2 * self.last_tcp_pos + self.last_last_tcp_pos).norm(dim=-1), nan=0.0
        )
        self.joint_vel_ratio = (
            data.joint_vel.torch[:, ids].abs() / data.joint_vel_limits.torch[:, ids]
        ).amax(dim=-1)
        joint_acc_limits = torch.as_tensor(self.thresh_cfg.joint_acc_limits, device=self.device)
        self.joint_acc_ratio = (data.joint_acc.torch[:, ids].abs() / joint_acc_limits).amax(dim=-1)

        if self.cfg.enable_distractors and self.cfg.use_geodesic_map:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support distractors, see _setup_scene_objects."
            )

    def _progress(
        self, dist: torch.Tensor, mark: torch.Tensor, tol: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gain = torch.nan_to_num(((mark - dist) / self.step_dt).clamp(min=0.0), nan=0.0)
        mark = torch.fmin(mark, dist)
        return gain, mark, dist <= mark + tol

    def _get_obs_extra(self) -> dict:
        obs = super()._get_obs_extra()
        tcp_quat_inv = math.quat_inv(self.tcp_quat)  # (N, 4)
        obs.update(
            object_pos=math.quat_apply(tcp_quat_inv, self.object_pos - self.tcp_pos),
            object_quat=math.quat_mul(tcp_quat_inv, self.object_quat),
            block_sizes=self.block_sizes,
            # how far behind the episode's best distance the tip / block sit, so the marks are observable
            reach_deficit=(self._reach_dist - self._reach_mark).unsqueeze(-1),
            ori_deficit=(self.axis_angle_error.norm(dim=-1) - self._ori_mark).unsqueeze(-1),
        )
        return obs

    def _get_obs_goal(self) -> dict:
        tcp_quat_inv = math.quat_inv(self.tcp_quat)  # (N, 4)
        # q and -q are the same pose, but the policy only ever saw goals in the block's
        # hemisphere (reset builds them that way); goals set from outside (e.g. vecgen) may not be.
        same_side: torch.Tensor = (self.goal_quat * self.object_quat).sum(-1, keepdim=True) >= 0
        goal_quat: torch.Tensor = torch.where(same_side, self.goal_quat, -self.goal_quat)
        return dict(
            goal_pos=math.quat_apply(tcp_quat_inv, self.goal_pos - self.tcp_pos),
            goal_quat=math.quat_mul(tcp_quat_inv, goal_quat),
        )

    def _get_reward_terms(self) -> dict[str, torch.Tensor]:
        reward_terms = super()._get_reward_terms()
        if self.cfg.enable_distractors:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support distractors, see _setup_scene_objects."
            )
        beta = self.rew_cfg.reg_tilt_beta

        # NOTE: these assume delta actions (so e.g. mag is vel, rate is acc, smoothness is jerk)
        reward_torque = tilted_softstep_kernel(self.torque_mag, *self.thresh_cfg.torque[:2], beta)
        reward_act_mag = tilted_softstep_kernel(self.act_mag, *self.thresh_cfg.act_mag[:2], beta)
        reward_act_rate = tilted_softstep_kernel(self.act_rate, *self.thresh_cfg.act_rate[:2], beta)
        reward_act_smoothness = torch.exp(
            -(
                (self.actions - 2 * self.prev_actions + self.prev_prev_actions).norm(dim=-1) / 3.0
            ).square()
        )
        reward_joint_tracking = tilted_softstep_kernel(
            self.joint_tracking_err, *self.thresh_cfg.joint_tracking[:2], beta
        )
        reward_tcp_rate = tilted_softstep_kernel(self.tcp_rate, *self.thresh_cfg.tcp_rate[:2], beta)
        reward_max_tcp_rate = tilted_softstep_kernel(
            self.tcp_rate_max, *self.thresh_cfg.tcp_rate[:2], beta
        )
        reward_tcp_smoothness = tilted_softstep_kernel(
            self.tcp_smoothness, *self.thresh_cfg.tcp_smoothness[:2], beta
        )
        reward_dof_vel = tilted_softstep_kernel(
            self.joint_vel_ratio, *self.thresh_cfg.joint_vel_ratio[:2], beta
        )
        reward_dof_acc = tilted_softstep_kernel(
            self.joint_acc_ratio, *self.thresh_cfg.joint_acc_ratio[:2], beta
        )

        reward_reach_rate = progress_rate_kernel(
            self.reach_gain,
            self.reach_retreat,
            self.reach_at_mark,
            self.rew_cfg.reach_rate_target,
            self.rew_cfg.rate_floor,
            self.rew_cfg.reach_rate_band,
            self.rew_cfg.reach_rate_fall,
            self.rew_cfg.rate_regress_scale,
        )
        reward_ori_rate = progress_rate_kernel(
            self.ori_gain,
            self.ori_retreat,
            self.ori_at_mark,
            self.rew_cfg.ori_rate_target,
            self.rew_cfg.rate_floor,
            self.rew_cfg.ori_rate_band,
            self.rew_cfg.ori_rate_fall,
            self.rew_cfg.rate_regress_scale,
        )
        reward_ori_fine = progress_kernel(
            self.ori_fine_progress,
            self.step_dt,
            self.rew_cfg.ori_rate_target,
            self.rew_cfg.ori_rate_fall,
            self.rew_cfg.rate_regress_scale,
        )
        reward_pos_rate = progress_kernel(
            self.pos_progress,
            self.step_dt,
            self.rew_cfg.pos_rate_target,
            self.rew_cfg.pos_rate_fall,
            self.rew_cfg.rate_regress_scale,
        )
        reward_ori_inner = progress_kernel(
            self.ori_inner_progress,
            self.step_dt,
            self.rew_cfg.ori_rate_target,
            self.rew_cfg.ori_rate_fall,
            self.rew_cfg.rate_regress_scale,
        )
        reward_pos_inner = progress_kernel(
            self.pos_inner_progress,
            self.step_dt,
            self.rew_cfg.pos_rate_target,
            self.rew_cfg.pos_rate_fall,
            self.rew_cfg.rate_regress_scale,
        )

        reward_terms.update(
            {
                "reward_reach_rate": reward_reach_rate,
                "reward_ori_rate": reward_ori_rate,
                "reward_ori_fine": reward_ori_fine,
                "reward_pos_rate": reward_pos_rate,
                "reward_ori_inner": reward_ori_inner,
                "reward_pos_inner": reward_pos_inner,
                #
                "reward_torque": reward_torque,
                "reward_act_mag": reward_act_mag,
                "reward_act_rate": reward_act_rate,
                "reward_act_smoothness": reward_act_smoothness,
                "reward_joint_tracking": reward_joint_tracking,
                "reward_tcp_rate": reward_tcp_rate,
                "reward_max_tcp_rate": reward_max_tcp_rate,
                "reward_tcp_smoothness": reward_tcp_smoothness,
                "reward_dof_vel": reward_dof_vel,
                "reward_dof_acc": reward_dof_acc,
                #
                "reached_pose": self.reached_pose.float(),
            }
        )
        return reward_terms

    def _get_rewards(self) -> torch.Tensor:
        # accumulated here, not in _get_reward_terms, since evaluate() also calls that every step
        self.tcp_rate_max = torch.maximum(self.tcp_rate_max, self.tcp_rate)
        self.ee_excess_force_cumulative += (self.ee_force - self.thresh_cfg.ee_force[1]).clamp(
            min=0.0
        )
        self.ee_force_max = torch.maximum(self.ee_force_max, self.ee_force)
        entered = self.reached_pose & ~self._in_success
        left = ~self.reached_pose & self._in_success
        self._in_success[:] = self.reached_pose
        reward_terms = self._get_reward_terms()

        # the inner terms are zero outside the success thresholds, so they are left out of the
        # normalizer: they add to the pay of the last stretch rather than dilute the rest
        ori_rate_weight = torch.where(
            self._oriented_at_start,
            self.rew_cfg.ori_rate_weight_oriented,
            self.rew_cfg.ori_rate_weight,
        )
        pos_rate_weight = torch.where(
            self._oriented_at_start,
            self.rew_cfg.pos_rate_weight_oriented,
            self.rew_cfg.pos_rate_weight,
        )
        task_reward = (
            self.rew_cfg.reach_rate_weight * reward_terms["reward_reach_rate"]
            + ori_rate_weight * reward_terms["reward_ori_rate"]
            + self.rew_cfg.ori_fine_weight * reward_terms["reward_ori_fine"]
            + pos_rate_weight * reward_terms["reward_pos_rate"]
            + self.rew_cfg.ori_inner_weight * reward_terms["reward_ori_inner"]
            + self.rew_cfg.pos_inner_weight * reward_terms["reward_pos_inner"]
        ) / (
            self.rew_cfg.reach_rate_weight
            + self.rew_cfg.ori_rate_weight
            + self.rew_cfg.ori_fine_weight
            + self.rew_cfg.pos_rate_weight
        )
        regularization_reward = (
            self.rew_cfg.torque_weight * reward_terms["reward_torque"]
            + self.rew_cfg.act_mag_weight * reward_terms["reward_act_mag"]
            + self.rew_cfg.act_rate_weight * reward_terms["reward_act_rate"]
            + self.rew_cfg.joint_tracking_weight * reward_terms["reward_joint_tracking"]
            + self.rew_cfg.tcp_rate_weight * reward_terms["reward_tcp_rate"]
            + self.rew_cfg.max_tcp_rate_weight * reward_terms["reward_max_tcp_rate"]
            + self.rew_cfg.tcp_smoothness_weight * reward_terms["reward_tcp_smoothness"]
            + self.rew_cfg.dof_vel_weight * reward_terms["reward_dof_vel"]
            + self.rew_cfg.dof_acc_weight * reward_terms["reward_dof_acc"]
        ) / (
            self.rew_cfg.torque_weight
            + self.rew_cfg.act_mag_weight
            + self.rew_cfg.act_rate_weight
            + self.rew_cfg.joint_tracking_weight
            + self.rew_cfg.tcp_rate_weight
            + self.rew_cfg.max_tcp_rate_weight
            + self.rew_cfg.tcp_smoothness_weight
            + self.rew_cfg.dof_vel_weight
            + self.rew_cfg.dof_acc_weight
        )

        if self.cfg.enable_distractors:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support distractors, see _setup_scene_objects."
            )
        reward = (
            self.rew_cfg.task_coef * task_reward + self.rew_cfg.reg_coef * regularization_reward
        ) / (self.rew_cfg.task_coef + self.rew_cfg.reg_coef)
        # success paid once on every entry, charged success_exit_scale times more on every exit,
        # plus success_hold every step spent inside success_inner_frac of both thresholds
        in_inner = (
            self.axis_angle_error.norm(dim=-1)
            < self.rew_cfg.success_inner_frac * self.cfg.orientation_threshold
        ) & (
            self.pos_error.norm(dim=-1)
            < self.rew_cfg.success_inner_frac * self.cfg.distance_threshold
        )
        success_reward = (
            entered.float()
            - self.rew_cfg.success_exit_scale * left.float()
            + self.rew_cfg.success_hold * in_inner.float()
        )
        return (
            (self.rew_cfg.task_coef + self.rew_cfg.reg_coef) * reward.clamp(-1.0, 1.0)
            + self.rew_cfg.success_coef * success_reward
        ) / (self.rew_cfg.task_coef + self.rew_cfg.reg_coef + self.rew_cfg.success_coef)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        super()._pre_physics_step(actions)
        self._last_reach_dist[:] = self._reach_dist
        self._last_pos_err[:] = self._pos_dist
        self._last_ori_err[:] = self.axis_angle_error.norm(dim=-1)
        self._last_ori_fine[:] = self._ori_fine
        self._last_ori_inner[:] = self._ori_inner
        self._last_pos_inner[:] = self._pos_inner
        self.last_last_tcp_pos[:] = self.last_tcp_pos
        self.last_tcp_pos[:] = self.tcp_pos

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated, time_out = super()._get_dones()
        if self.term_cfg.act_mag:
            terminated |= self.act_mag >= self.thresh_cfg.act_mag[2]
        if self.term_cfg.act_rate:
            terminated |= self.act_rate >= self.thresh_cfg.act_rate[2]
        if self.term_cfg.torque:
            terminated |= self.torque_mag >= self.thresh_cfg.torque[2]
        if self.term_cfg.joint_tracking:
            terminated |= self.joint_tracking_err >= self.thresh_cfg.joint_tracking[2]
        if self.term_cfg.tcp_rate:
            terminated |= self.tcp_rate >= self.thresh_cfg.tcp_rate[2]
        if self.term_cfg.tcp_smoothness:
            terminated |= self.tcp_smoothness >= self.thresh_cfg.tcp_smoothness[2]
        if self.term_cfg.joint_vel_ratio:
            terminated |= self.joint_vel_ratio >= self.thresh_cfg.joint_vel_ratio[2]
        if self.term_cfg.joint_acc_ratio:
            terminated |= self.joint_acc_ratio >= self.thresh_cfg.joint_acc_ratio[2]
        if self.term_cfg.ee_force:
            terminated |= self.ee_force >= self.thresh_cfg.ee_force[2]
        return terminated, time_out

    def evaluate(self) -> dict:
        result = super().evaluate()
        result["success"] = self.reached_pose & ~self.distractors_moved
        stats: dict = result.setdefault("stats", {})
        stats["ee_force_magnitude"] = self.ee_force
        stats["ee_force_total_magnitude"] = (
            self._gripper_contact_sensor.data.net_forces_w_history.torch.mean(dim=1)
            .norm(dim=-1)
            .sum(dim=-1)
        )
        stats["ee_excess_force_cumulative"] = self.ee_excess_force_cumulative
        stats["ee_force_max"] = self.ee_force_max
        stats["reach_error"] = self._reach_dist
        stats["ori_error"] = self.axis_angle_error.norm(dim=-1)
        stats["pos_error"] = self.pos_error[:, :2].norm(dim=-1)
        stats["reach_rate"] = self.reach_rate
        stats["ori_rate"] = self.ori_rate
        stats["pos_rate"] = self.pos_rate
        stats["reach_gain"] = self.reach_gain
        stats["ori_gain"] = self.ori_gain
        stats["reach_at_mark"] = self.reach_at_mark.float()
        stats["ori_at_mark"] = self.ori_at_mark.float()
        stats.update(self._get_reward_terms())
        stats["tcp_rate"] = self.tcp_rate
        stats["tcp_rate_max"] = self.tcp_rate_max
        stats["joint_vel_ratio_max"] = self.joint_vel_ratio
        stats["joint_acc_ratio_max"] = self.joint_acc_ratio
        stats["reached_orientation"] = self.reached_orientation.float()
        stats["reached_pose"] = self.reached_pose
        stats["table_collision"] = (self.table_penetration > 0).float()
        stats["action_magnitude"] = self.actions.norm(dim=-1)
        if self.robot.articulation.actuators.applied_effort is not None:
            stats["torque_magnitude"] = self.robot.articulation.actuators.applied_effort.torch.norm(
                dim=-1
            )
        stats["action_rate"] = (self.actions - self.prev_actions).norm(dim=-1)
        stats["action_smoothness"] = (
            self.actions - 2 * self.prev_actions + self.prev_prev_actions
        ).norm(dim=-1)
        stats["joint_tracking_error"] = (
            self.robot.articulation.actuators.target_command.position.torch[
                :, self._tracking_joint_ids
            ]
            - self.robot.articulation.data.joint_pos.torch[:, self._tracking_joint_ids]
        ).norm(dim=-1)
        return result

    def _reset_initialization(self, env_ids: Sequence[int]):
        super()._reset_initialization(env_ids)
        with torch.device(self.device):
            b = len(env_ids)
            env_ids_t = torch.as_tensor(env_ids, dtype=torch.long)

            table = self.scene.rigid_objects["workspace_table"]
            table_ref_xy = torch.tensor(table.cfg.init_state.pos[:2], dtype=torch.float32)
            table_quat = self.table_quat[env_ids]
            table_top_pos = self.table_top_pos[env_ids]

            # 1) block: a cube symmetry (which face is up) under a yaw, kept factored because
            #    the goal flip below is applied between the two; table-local xy, first candidate
            #    inside the robot's radial reach wins, only envs with no valid candidate are redrawn
            if self.init_cfg.randomize_block_pose:
                block_sym_quat = randomization_utils.random_cube_orientation_symmetry(
                    b, self.device
                )
                rand_yaw_quat = randomization_utils.random_quaterion(
                    b, (0.0, 0.0), (0.0, 0.0), self.init_cfg.block_spawn_yaw_range, self.device
                )
                block_quat_local = math.quat_mul(rand_yaw_quat, block_sym_quat)
                block_local = torch.zeros(b, 3)
                block_local[:, 2] = self.block_sizes[env_ids, 2] / 2 + 5e-4
                k = self.init_cfg.block_candidate_poses
                r_lo, r_hi = self.init_cfg.block_spawn_robot_dist_range
                pending = torch.arange(b)
                for _ in range(self.init_cfg.block_reject_max_iters):
                    if pending.numel() == 0:
                        break
                    p = pending.numel()
                    xy = torch.stack(
                        [
                            torch.empty(p, k).uniform_(*self.init_cfg.block_spawn_x_range),
                            torch.empty(p, k).uniform_(*self.init_cfg.block_spawn_y_range),
                        ],
                        dim=-1,
                    )
                    r = (xy + table_ref_xy).norm(dim=-1)
                    valid = (r >= r_lo) & (r <= r_hi)
                    block_local[pending, :2] = xy[torch.arange(p), valid.int().argmax(dim=1)]
                    pending = pending[~valid.any(dim=1)]
                if pending.numel() > 0:
                    warnings.warn(
                        f"{pending.numel()} envs: block spawn outside radius {r_lo}..{r_hi} after "
                        f"{self.init_cfg.block_reject_max_iters} resamples",
                        stacklevel=2,
                    )
            else:
                default_pose = self.block.data.default_root_pose.torch[env_ids]
                block_quat_local = default_pose[:, 3:7].clone()
                block_local = default_pose[:, :3].clone()
                block_local[:, :2] -= table_ref_xy
                rand_yaw_quat = (
                    torch.tensor([0.0, 0.0, 0.0, 1.0]).unsqueeze(0).expand(b, -1).clone()
                )
                block_sym_quat = block_quat_local

            # 2) goal orientation: one of the 4 discrete +-90 deg tips, sandwiched between the
            #    yaw and the symmetry (rand_yaw * flip * sym) so the flip axis is the block's OWN
            #    yawed horizontal axis; xy jittered in a disk around the block and clamped
            if self.init_cfg.randomize_goal_pose:
                option_inds = torch.randint(0, len(self.discrete_orientation_options), (b,))
            else:
                option_inds = torch.zeros(b, dtype=torch.long)
            euler_angles = self.discrete_orientation_options[option_inds]
            flip_quat = math.quat_from_euler_xyz(
                euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2]
            )
            goal_quat_local = math.quat_mul(rand_yaw_quat, math.quat_mul(flip_quat, block_sym_quat))
            # a 90 deg roll about the bottom edge moves the center one side along the goal's up direction
            tip_dir = math.quat_apply(
                math.quat_mul(goal_quat_local, math.quat_inv(block_quat_local)),
                torch.tensor([[0.0, 0.0, 1.0]]).expand(b, -1),
            )
            land_local = block_local + self.block_sizes[env_ids, 0:1] * tip_dir
            land_local[:, 2] = block_local[:, 2]
            self.flip_start_pos[env_ids] = table_top_pos + math.quat_apply(table_quat, block_local)
            self.flip_land_pos[env_ids] = table_top_pos + math.quat_apply(table_quat, land_local)
            goal_local = block_local.clone()
            if self.init_cfg.randomize_goal_pose:
                lo = self.init_cfg.goal_xy_offset_min_radius
                hi = max(self.init_cfg.goal_xy_offset_max_radius, lo)
                radius = lo + torch.rand(b) * (hi - lo)
                theta = torch.empty(b).uniform_(0.0, 2 * torch.pi)
                goal_local[:, 0] = (goal_local[:, 0] + radius * torch.cos(theta)).clamp(
                    *self.init_cfg.goal_spawn_x_range
                )
                goal_local[:, 1] = (goal_local[:, 1] + radius * torch.sin(theta)).clamp(
                    *self.init_cfg.goal_spawn_y_range
                )

            if self.cfg.enable_distractors:
                raise NotImplementedError(
                    f"{self.__class__.__name__} does not support distractors, "
                    "see _setup_scene_objects."
                )

            # 3) block and goal to world, written to sim. The goal keeps the block's resting
            #    height: tipping an isotropic cube onto an adjacent face leaves its center height
            block_pose = torch.zeros(b, 7)
            block_pose[:, :3] = table_top_pos + math.quat_apply(table_quat, block_local)
            block_pose[:, 3:] = math.quat_mul(table_quat, block_quat_local)
            block_pose[:, :3] += self.scene.env_origins[env_ids]
            self.block.write_root_pose_to_sim_index(root_pose=block_pose, env_ids=env_ids)
            self.block.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(b, 6), env_ids=env_ids
            )

            goal_pose = torch.zeros(b, 7)
            goal_pose[:, :3] = table_top_pos + math.quat_apply(table_quat, goal_local)
            goal_pose[:, 3:] = math.quat_mul(table_quat, goal_quat_local)
            goal_pose[:, :3] += self.scene.env_origins[env_ids]
            self.goal.write_root_pose_to_sim_index(root_pose=goal_pose, env_ids=env_ids)

            # 4) ee above the block: lowest gripper point clears the top face
            z_min = (
                block_local[:, 2]
                + self.block_sizes[env_ids, 0] / 2
                + self.init_cfg.ee_tip_below_tcp
                + 1e-3
            )
            self._sample_init_joint_pos(
                env_ids=env_ids_t, anchor_pos_local=block_local, z_min=z_min
            )

    def _reset_episode_buffers(self, env_ids: Sequence[int]):
        super()._reset_episode_buffers(env_ids)
        self._last_reach_dist[env_ids] = float("nan")
        self._last_pos_err[env_ids] = float("nan")
        self._last_ori_err[env_ids] = float("nan")
        self._reach_mark[env_ids] = float("nan")
        self._ori_mark[env_ids] = float("nan")
        self._last_ori_fine[env_ids] = float("nan")
        self._last_ori_inner[env_ids] = float("nan")
        self._last_pos_inner[env_ids] = float("nan")
        self._in_success[env_ids] = False
        self._oriented_once[env_ids] = False
        self.last_tcp_pos[env_ids] = float("nan")
        self.last_last_tcp_pos[env_ids] = float("nan")
        self.tcp_rate_max[env_ids] = 0.0
        self.ee_excess_force_cumulative[env_ids] = 0.0
        self.ee_force_max[env_ids] = 0.0
        # Midpoint of the top-face edge the block tips over: half a side up plus half a side
        # along where the block->goal rotation carries the top face, held in the block's own
        # frame so it stays pinned to that spot as the block turns. Read off the live world
        # quats rather than the table-local factors the sampler had -- conjugating the whole
        # expression by table_quat cancels, so the two agree exactly.
        block_quat = self.block.data.root_quat_w.torch[env_ids]
        goal_quat = self.goal.data.root_quat_w.torch[env_ids]
        flip_delta_quat = math.quat_mul(goal_quat, math.quat_inv(block_quat))
        table_up = math.quat_apply(self.table_quat[env_ids], self._up_axis[env_ids])
        half_side = (self.block_sizes[env_ids, 0] / 2).unsqueeze(-1)
        offset_world = half_side * (table_up + math.quat_apply(flip_delta_quat, table_up))
        self.reach_offset_local[env_ids] = math.quat_apply(math.quat_inv(block_quat), offset_world)

    def _sample_distractor_layout(
        self, env_ids: Sequence[int], ref_poses: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support distractors: the block sweeps "
            "through the space beside it as it tips, so a layout would need its own "
            "clearance rules for that swept volume rather than the align-style ones."
        )