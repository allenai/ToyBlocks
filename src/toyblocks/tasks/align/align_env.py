import warnings
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets.rigid_object.rigid_object import RigidObject
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.markers.visualization_markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import math

from toyblocks.tasks.distractor_env import DistractorEnv
from toyblocks.tasks.reward_kernels import (
    progress_kernel,
    progress_rate_kernel,
    tilted_softstep_kernel,
)
from toyblocks.utils import randomization_utils, rigid_objects

from .align_env_cfg import AlignEnvCfg


def _rot6d(quat: torch.Tensor) -> torch.Tensor:
    """(..., 4) xyzw -> (..., 6), the first two columns of the rotation matrix: unlike the
    quaternion (q and -q are the same rotation) unique and continuous in the rotation."""
    return math.matrix_from_quat(quat)[..., :2].transpose(-1, -2).flatten(-2)


class AlignEnv(DistractorEnv):
    """Align task: the gripper starts above a block, holds itself closed for the whole episode,
    and has to drag the block onto a goal pose a short distance away (a yawed copy of the block),
    optionally through a field of distractor blocks that must not be disturbed.

    Position and orientation are treated alike for the whole episode: each has a rate term paid
    beyond the episode's best so far, a refinement term inside a core around the goal, and an
    inner term inside the success threshold. With distractors the position terms use the
    geodesic distance to the goal, so routing around a distractor counts as progress.
    """

    cfg: AlignEnvCfg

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
    _pos_dist: torch.Tensor  # (num_envs,), m, goal distance; geodesic with distractors
    reach_rate: torch.Tensor  # (num_envs,), error shrink rate in m/s, positive = progress
    pos_rate: torch.Tensor  # (num_envs,), m/s
    ori_rate: torch.Tensor  # (num_envs,), rad/s
    reach_gain: torch.Tensor  # (num_envs,), rate counted only beyond the episode's best
    pos_gain: torch.Tensor
    ori_gain: torch.Tensor
    reach_retreat: torch.Tensor  # (num_envs,), rate away from the goal, >= 0
    pos_retreat: torch.Tensor
    ori_retreat: torch.Tensor
    reach_at_mark: torch.Tensor  # (num_envs,) bool, at the episode's best distance so far
    pos_at_mark: torch.Tensor
    ori_at_mark: torch.Tensor
    ori_fine_progress: torch.Tensor  # (num_envs,), shrink of the smoothly clamped near-goal error
    pos_fine_progress: torch.Tensor
    ori_inner_progress: torch.Tensor  # (num_envs,), shrink of the error clamped to the threshold
    pos_inner_progress: torch.Tensor
    geodesic_dist_to_goal: torch.Tensor  # (num_envs,), m, only with distractors

    # evaluation / visualization
    reached_pose: torch.Tensor
    reached_orientation: torch.Tensor
    block_arrow: VisualizationMarkers
    goal_arrow: VisualizationMarkers
    ee_footprint_visuals: VisualizationMarkers
    reach_target_visuals: VisualizationMarkers

    def _init_cfg(self, cfg: AlignEnvCfg):
        super()._init_cfg(cfg)
        self.thresh_cfg = self.cfg.thresholds
        self.term_cfg = self.cfg.termination
        self.rew_cfg = self.cfg.reward

    def _setup_scene_objects(self):
        if self.cfg.enable_distractors:
            assert self.cfg.use_geodesic_map, (
                f"{self.__class__.__name__} needs use_geodesic_map for the pos terms with distractors"
            )
            assert self.cfg.min_num_distractors >= 2, (
                f"{self.__class__.__name__} always places column 0 plus one more distractor, got "
                f"{self.cfg.min_num_distractors=}"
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
            # yaw +90 deg (xyzw), the deterministic goal used when randomize_goal_pose is off
            init_quat=(0.0, 0.0, 2**-0.5, 2**-0.5),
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

        # Center of the reach set (the block).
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
        # errors at the start of the step; nan after a reset so the first step's rate is 0
        self._last_reach_dist = torch.full((self.num_envs,), float("nan"), device=self.device)
        self._last_pos_dist = self._last_reach_dist.clone()
        self._last_ori_err = self._last_reach_dist.clone()
        self._last_ori_fine = self._last_reach_dist.clone()
        self._last_pos_fine = self._last_reach_dist.clone()
        self._last_ori_inner = self._last_reach_dist.clone()
        self._last_pos_inner = self._last_reach_dist.clone()
        # best distance so far this episode; nan until the first post-reset compute
        self._reach_mark = self._last_reach_dist.clone()
        self._pos_mark = self._last_reach_dist.clone()
        self._ori_mark = self._last_reach_dist.clone()
        self._in_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # tcp_pos at the start of the step; nan after a reset so the first step's rate is 0
        self.last_tcp_pos = torch.full((self.num_envs, 3), float("nan"), device=self.device)
        self.last_last_tcp_pos = self.last_tcp_pos.clone()
        self.tcp_rate_max = torch.zeros(self.num_envs, device=self.device)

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

    def _compute_intermediate_values(self):
        super()._compute_intermediate_values()
        self.object_pos = self.block.data.root_pos_w.torch - self.scene.env_origins
        self.object_quat = self.block.data.root_quat_w.torch
        self.object_to_tcp = self.tcp_pos - self.object_pos

        self.pos_error, self.axis_angle_error = math.compute_pose_error(
            self.object_pos, self.object_quat, self.goal_pos, self.goal_quat
        )
        pos_err = self.pos_error.norm(dim=-1)
        ori_err = self.axis_angle_error.norm(dim=-1)
        self.reached_orientation = ori_err < self.cfg.orientation_threshold
        self.reached_pose = (pos_err < self.cfg.distance_threshold) & self.reached_orientation

        # Reach set, in the table frame: the cylinder around the block over the reach_z_frac band of
        # its height, radius sqrt(2) * half side + tip width, minus the block's own footprint (the
        # yawed square, from the block axes projected onto the table). _reach_dist is the distance.
        half = self.block_sizes[:, 0] / 2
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
        self.reach_target = self.object_pos
        self.fingertip_pos = self.ee_tip_pos
        self._reach_dist = torch.sqrt(d_xy.square() + d_z.square())
        # goal distance routed around the distractors when they are on, straight-line otherwise
        if self.cfg.enable_distractors and self.cfg.use_geodesic_map:
            self.geodesic_dist_to_goal = self._sample_geodesic_field(self.object_pos)
            self._pos_dist = self.geodesic_dist_to_goal
        else:
            self._pos_dist = pos_err

        # per-second shrink rate of each task error; positive = moving towards the goal
        self.reach_rate = torch.nan_to_num(
            (self._last_reach_dist - self._reach_dist) / self.step_dt, nan=0.0
        )
        self.pos_rate = torch.nan_to_num(
            (self._last_pos_dist - self._pos_dist) / self.step_dt, nan=0.0
        )
        self.ori_rate = torch.nan_to_num((self._last_ori_err - ori_err) / self.step_dt, nan=0.0)

        # progress beyond the episode's best so far, and retreat
        self.reach_gain, self._reach_mark, self.reach_at_mark = self._progress(
            self._reach_dist, self._reach_mark, self.rew_cfg.reach_mark_tol
        )
        self.pos_gain, self._pos_mark, self.pos_at_mark = self._progress(
            self._pos_dist, self._pos_mark, self.rew_cfg.pos_mark_tol
        )
        self.ori_gain, self._ori_mark, self.ori_at_mark = self._progress(
            ori_err, self._ori_mark, self.rew_cfg.ori_mark_tol
        )
        self.reach_retreat = (-self.reach_rate).clamp(min=0.0)
        self.pos_retreat = (-self.pos_rate).clamp(min=0.0)
        self.ori_retreat = (-self.ori_rate).clamp(min=0.0)

        # near-goal errors with a smooth clamp: slope 1 - smoothstep(err / core), so the linear
        # refinement terms ramp in from 0 at the core edge to full pay at the goal
        s = (ori_err / self.rew_cfg.ori_core).clamp(max=1.0)
        self._ori_fine = self.rew_cfg.ori_core * (s - s**3 + s**4 / 2)
        s = (self._pos_dist / self.rew_cfg.pos_core).clamp(max=1.0)
        self._pos_fine = self.rew_cfg.pos_core * (s - s**3 + s**4 / 2)
        self.ori_fine_progress = torch.nan_to_num(self._last_ori_fine - self._ori_fine, nan=0.0)
        self.pos_fine_progress = torch.nan_to_num(self._last_pos_fine - self._pos_fine, nan=0.0)
        # inside the success thresholds the clamped errors pay again, at the inner weights
        self._ori_inner = ori_err.clamp(max=self.cfg.orientation_threshold)
        self._pos_inner = pos_err.clamp(max=self.cfg.distance_threshold)
        self.ori_inner_progress = torch.nan_to_num(self._last_ori_inner - self._ori_inner, nan=0.0)
        self.pos_inner_progress = torch.nan_to_num(self._last_pos_inner - self._pos_inner, nan=0.0)

        # per-step regularization values, as in RotateEnv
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
            object_rot6d=_rot6d(math.quat_mul(tcp_quat_inv, self.object_quat)),
            block_sizes=self.block_sizes,
            # how far behind the episode's best distance the tip / block sit, so the marks are observable
            reach_deficit=(self._reach_dist - self._reach_mark).unsqueeze(-1),
            pos_deficit=(self._pos_dist - self._pos_mark).unsqueeze(-1),
            ori_deficit=(self.axis_angle_error.norm(dim=-1) - self._ori_mark).unsqueeze(-1),
        )
        if self.cfg.enable_distractors:
            # DistractorEnv zeroes the quats of inactive slots, which have no rotation matrix
            distractors_quat: torch.Tensor = obs.pop("distractors_quat").unflatten(-1, (-1, 4))
            active: torch.Tensor = distractors_quat.any(dim=-1, keepdim=True)
            distractors_quat = torch.where(
                active, distractors_quat, distractors_quat.new_tensor([0.0, 0.0, 0.0, 1.0])
            )
            obs["distractors_rot6d"] = (_rot6d(distractors_quat) * active).flatten(1)
        return obs

    def _get_obs_goal(self) -> dict:
        tcp_quat_inv = math.quat_inv(self.tcp_quat)  # (N, 4)
        return dict(
            goal_pos=math.quat_apply(tcp_quat_inv, self.goal_pos - self.tcp_pos),
            goal_rot6d=_rot6d(math.quat_mul(tcp_quat_inv, self.goal_quat)),
            # the turn left from the block to the goal orientation, as seen from the tcp
            axis_angle_error=math.quat_apply(tcp_quat_inv, self.axis_angle_error),
        )

    def _get_reward_terms(self) -> dict[str, torch.Tensor]:
        reward_terms = super()._get_reward_terms()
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
        reward_pos_rate = progress_rate_kernel(
            self.pos_gain,
            self.pos_retreat,
            self.pos_at_mark,
            self.rew_cfg.pos_rate_target,
            self.rew_cfg.rate_floor,
            self.rew_cfg.pos_rate_band,
            self.rew_cfg.pos_rate_fall,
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
        reward_pos_fine = progress_kernel(
            self.pos_fine_progress,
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
                "reward_pos_rate": reward_pos_rate,
                "reward_ori_rate": reward_ori_rate,
                "reward_ori_fine": reward_ori_fine,
                "reward_pos_fine": reward_pos_fine,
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
        safe = ~self.distractors_moved
        success = self.reached_pose & safe
        entered = success & ~self._in_success
        left = ~success & self._in_success
        self._in_success[:] = success
        reward_terms = self._get_reward_terms()

        # the inner terms are zero outside the success thresholds, so they are left out of the
        # normalizer: they add to the pay of the last stretch rather than dilute the rest
        task_reward = (
            self.rew_cfg.reach_rate_weight * reward_terms["reward_reach_rate"]
            + self.rew_cfg.ori_rate_weight * reward_terms["reward_ori_rate"]
            + self.rew_cfg.pos_rate_weight * reward_terms["reward_pos_rate"]
            + self.rew_cfg.ori_fine_weight * reward_terms["reward_ori_fine"]
            + self.rew_cfg.pos_fine_weight * reward_terms["reward_pos_fine"]
            + self.rew_cfg.ori_inner_weight * reward_terms["reward_ori_inner"]
            + self.rew_cfg.pos_inner_weight * reward_terms["reward_pos_inner"]
        ) / (
            self.rew_cfg.reach_rate_weight
            + self.rew_cfg.ori_rate_weight
            + self.rew_cfg.pos_rate_weight
            + self.rew_cfg.ori_fine_weight
            + self.rew_cfg.pos_fine_weight
        )
        # a disturbed distractor forfeits the task pay for the rest of the episode, not the penalties
        task_reward = torch.where(safe, task_reward, task_reward.clamp(max=0.0))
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
        # 1 while every active distractor sits where it spawned, falling off with the worst one
        distractor_reward = (
            self.rew_cfg.distractor_pos_weight * reward_terms["reward_distractor_pos"]
            + self.rew_cfg.distractor_ori_weight * reward_terms["reward_distractor_ori"]
        ) / (self.rew_cfg.distractor_pos_weight + self.rew_cfg.distractor_ori_weight)

        distractor_coef = self.rew_cfg.distractor_coef if self.cfg.enable_distractors else 0.0
        dense_coef = self.rew_cfg.task_coef + self.rew_cfg.reg_coef + distractor_coef
        reward = (
            self.rew_cfg.task_coef * task_reward
            + self.rew_cfg.reg_coef * regularization_reward
            + distractor_coef * distractor_reward
        ) / dense_coef
        # success paid once on every entry, charged success_exit_scale times more on every exit,
        # plus success_hold every step spent inside success_inner_frac of both thresholds
        in_inner = (
            (
                self.axis_angle_error.norm(dim=-1)
                < self.rew_cfg.success_inner_frac * self.cfg.orientation_threshold
            )
            & (
                self.pos_error.norm(dim=-1)
                < self.rew_cfg.success_inner_frac * self.cfg.distance_threshold
            )
            & safe
        )
        success_reward = (
            entered.float()
            - self.rew_cfg.success_exit_scale * left.float()
            + self.rew_cfg.success_hold * in_inner.float()
        )
        return (
            dense_coef * reward.clamp(-1.0, 1.0) + self.rew_cfg.success_coef * success_reward
        ) / (dense_coef + self.rew_cfg.success_coef)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        super()._pre_physics_step(actions)
        self._last_reach_dist[:] = self._reach_dist
        self._last_pos_dist[:] = self._pos_dist
        self._last_ori_err[:] = self.axis_angle_error.norm(dim=-1)
        self._last_ori_fine[:] = self._ori_fine
        self._last_pos_fine[:] = self._pos_fine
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
        return terminated, time_out

    def evaluate(self) -> dict:
        result = super().evaluate()
        result["success"] = self.reached_pose & ~self.distractors_moved
        stats: dict = result.setdefault("stats", {})
        stats["reach_error"] = self._reach_dist
        stats["ori_error"] = self.axis_angle_error.norm(dim=-1)
        stats["pos_error"] = self.pos_error[:, :2].norm(dim=-1)
        stats["pos_dist"] = self._pos_dist
        stats["reach_rate"] = self.reach_rate
        stats["ori_rate"] = self.ori_rate
        stats["pos_rate"] = self.pos_rate
        stats["reach_gain"] = self.reach_gain
        stats["ori_gain"] = self.ori_gain
        stats["pos_gain"] = self.pos_gain
        stats["reach_at_mark"] = self.reach_at_mark.float()
        stats["ori_at_mark"] = self.ori_at_mark.float()
        stats["pos_at_mark"] = self.pos_at_mark.float()
        stats.update(self._get_reward_terms())
        stats["tcp_rate"] = self.tcp_rate
        stats["tcp_rate_max"] = self.tcp_rate_max
        stats["joint_vel_ratio_max"] = self.joint_vel_ratio
        stats["joint_acc_ratio_max"] = self.joint_acc_ratio
        stats["reached_orientation"] = self.reached_orientation.float()
        stats["reached_pose"] = self.reached_pose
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

            # 1) block: cube symmetry under a yaw; table-local xy, first candidate inside the
            #    robot's radial reach wins, only envs with no valid candidate are redrawn
            if self.init_cfg.randomize_block_pose:
                block_yaw_quat = randomization_utils.random_quaterion(
                    b, (0.0, 0.0), (0.0, 0.0), self.init_cfg.block_spawn_yaw_range, self.device
                )
                block_quat_local = math.quat_mul(
                    block_yaw_quat,
                    randomization_utils.random_cube_orientation_symmetry(b, self.device),
                )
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
                block_yaw_quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(b, -1)

            # 2) goal: a yaw delta about the table normal; xy offset of at least two block
            #    clearances (so distractor column 0 always fits beside it), clamped to the goal
            #    bounds and redrawn while the clamp pulled it closer than that
            min_clearance = (2.0**0.5) * self.block_sizes[env_ids, 0]
            zeros = torch.zeros(b)
            if self.init_cfg.randomize_goal_pose:
                goal_yaw = torch.empty(b).uniform_(*self.init_cfg.goal_yaw_range)
            else:
                goal_yaw = torch.full((b,), torch.pi / 2)
            goal_yaw_quat = math.quat_from_euler_xyz(zeros, zeros, goal_yaw)
            goal_quat_local = math.quat_mul(goal_yaw_quat, block_quat_local)
            goal_local = block_local.clone()
            if self.init_cfg.randomize_goal_pose:
                lo = torch.clamp(
                    2.0 * min_clearance + 1e-3, min=self.init_cfg.goal_xy_offset_min_radius
                )
                hi = torch.clamp(lo, min=self.init_cfg.goal_xy_offset_max_radius)
                pending = torch.arange(b)
                for _ in range(self.init_cfg.goal_reject_max_iters):
                    if pending.numel() == 0:
                        break
                    p = pending.numel()
                    radius = lo[pending] + torch.rand(p) * (hi[pending] - lo[pending])
                    theta = torch.empty(p).uniform_(0.0, 2 * torch.pi)
                    cand = block_local[pending].clone()
                    cand[:, 0] = (cand[:, 0] + radius * torch.cos(theta)).clamp(
                        *self.init_cfg.goal_spawn_x_range
                    )
                    cand[:, 1] = (cand[:, 1] + radius * torch.sin(theta)).clamp(
                        *self.init_cfg.goal_spawn_y_range
                    )
                    goal_local[pending] = cand
                    clear = (cand[:, :2] - block_local[pending, :2]).norm(dim=-1) >= lo[pending]
                    pending = pending[~clear]
            else:
                goal_local[:, 1] += 0.05

            # 3) distractors: column 0 sits beside the goal, turned by the goal's yaw (planar,
            #    for the offset) under its own cube symmetry (for its orientation)
            if self.cfg.enable_distractors:
                col0_yaw_local = math.quat_mul(block_yaw_quat, goal_yaw_quat)
                col0_quat_local = math.quat_mul(
                    col0_yaw_local,
                    randomization_utils.random_cube_orientation_symmetry(b, self.device),
                )
                self._place_distractors(
                    env_ids_t,
                    ref_poses={
                        "block_local": block_local,
                        "goal_local": goal_local,
                        "table_quat": table_quat,
                        "table_top_pos": table_top_pos,
                        "col0_quat_local": col0_quat_local,
                        "col0_yaw_local": col0_yaw_local,
                    },
                )

            # 4) block and goal to world, written to sim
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

            if self.cfg.enable_distractors and self.cfg.use_geodesic_map:
                self._compute_geodesic_field(env_ids_t, goal_pose[:, :3], table_quat, table_top_pos)

            # 5) ee above the block: lowest gripper point clears the top face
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
        self._last_pos_dist[env_ids] = float("nan")
        self._last_ori_err[env_ids] = float("nan")
        self._reach_mark[env_ids] = float("nan")
        self._pos_mark[env_ids] = float("nan")
        self._ori_mark[env_ids] = float("nan")
        self._last_ori_fine[env_ids] = float("nan")
        self._last_pos_fine[env_ids] = float("nan")
        self._last_ori_inner[env_ids] = float("nan")
        self._last_pos_inner[env_ids] = float("nan")
        self._in_success[env_ids] = False
        self.last_tcp_pos[env_ids] = float("nan")
        self.last_last_tcp_pos[env_ids] = float("nan")
        self.tcp_rate_max[env_ids] = 0.0

    def _sample_distractor_layout(
        self, env_ids: Sequence[int], ref_poses: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Column 0 (always active) sits one block side from the goal along a random cardinal
        direction of the goal's yaw. Every further slot either stacks on a random existing column
        (one level up, that column's yaw plus a wobble) or starts a new column reject-sampled
        clear of the goal, the block and every column so far. With distractor_barrier_prob an env
        instead grows one connected clump out from the block-goal midpoint, spaced so the block
        cannot pass between two members; the first clump block that cannot be placed drops that
        env back to the scattered layout for good. Everything is planned in the table frame and
        rotated into world once at the end; the ee is sampled clear of the result afterwards."""
        with torch.device(self.device):
            b = len(env_ids)
            d = self.cfg.num_distractors
            num_additional = d - 1
            arange_b = torch.arange(b)

            block_local = ref_poses["block_local"]
            goal_local = ref_poses["goal_local"]
            table_quat = ref_poses["table_quat"]
            table_top_pos = ref_poses["table_top_pos"]
            col0_quat_local = ref_poses["col0_quat_local"]
            col0_yaw_local = ref_poses["col0_yaw_local"]

            side = self.block_sizes[env_ids, 0]
            h = self.block_sizes[env_ids, 2] + 1e-3
            base_z = self.block_sizes[env_ids, 2] / 2 + 1e-3
            # worst-case (any relative yaw) non-overlap distance, the same floor the goal used
            min_clearance = (2.0**0.5) * side

            # column 0: the goal is >= 2 * min_clearance from the block, so every cardinal is clear
            cardinal = torch.tensor([0.0, torch.pi / 2, torch.pi, 3 * torch.pi / 2])
            angles = cardinal[torch.randint(0, 4, (b,))]
            col0_offset = torch.zeros(b, 3)
            col0_offset[:, 0] = torch.cos(angles) * (side + 1e-3)
            col0_offset[:, 1] = torch.sin(angles) * (side + 1e-3)
            col0_local = torch.zeros(b, 3)
            col0_local[:, :2] = (
                goal_local[:, :2] + math.quat_apply(col0_yaw_local, col0_offset)[:, :2]
            )
            col0_local[:, 2] = base_z

            # column table: level-0 pose and height of each column, column 0 first
            col_pos_local = torch.zeros(b, d, 3)
            col_quat_local = torch.zeros(b, d, 4)
            col_count = torch.zeros(b, d, dtype=torch.long)
            col_pos_local[:, 0] = col0_local
            col_quat_local[:, 0] = col0_quat_local
            col_count[:, 0] = 1
            n_cols = torch.ones(b, dtype=torch.long)

            num_active_additional = self._sample_num_active_distractors(b) - 1
            additional_active = (
                torch.arange(num_additional)[None, :] < num_active_additional[:, None]
            )

            def clear_of(trial_xy: torch.Tensor, pend: torch.Tensor) -> torch.Tensor:
                sub_clearance = min_clearance[pend]
                d_goal = (trial_xy - goal_local[pend][:, :2]).norm(dim=-1)
                d_block = (trial_xy - block_local[pend][:, :2]).norm(dim=-1)
                d_cols = (trial_xy[:, None, :] - col_pos_local[pend][:, :, :2]).norm(dim=-1)
                col_mask = torch.arange(d)[None, :] < n_cols[pend][:, None]
                clear_cols = ((d_cols >= sub_clearance.unsqueeze(-1)) | ~col_mask).all(dim=-1)
                return (d_goal >= sub_clearance) & (d_block >= sub_clearance) & clear_cols

            block_radius = side / 2
            goal_block_dist = (goal_local[:, :2] - block_local[:, :2]).norm(dim=-1)
            barrier_alive = (torch.rand(b) < self.cfg.distractor_barrier_prob) & (
                goal_block_dist >= 2.0 * min_clearance
            )
            barrier_count = torch.zeros(b, dtype=torch.long)
            barrier_mid = (block_local[:, :2] + goal_local[:, :2]) / 2

            add_pos = torch.zeros(b, num_additional, 3)
            add_quat = torch.zeros(b, num_additional, 4)
            for m in range(num_additional):
                active_m = additional_active[:, m]

                # a) barrier: the first block jitters inside a block radius of the midpoint, later
                #    ones hang off a random clump column at min_clearance..+block_radius, a gap
                #    too narrow for the block at any yaw; while alive, columns 1.. are the clump
                want_barrier = active_m & barrier_alive
                barrier_xy = torch.zeros(b, 2)
                barrier_ok = torch.zeros(b, dtype=torch.bool)
                pending = want_barrier.nonzero(as_tuple=True)[0]
                for _ in range(self.cfg.distractor_barrier_reject_max_iters):
                    if pending.numel() == 0:
                        break
                    p = pending.numel()
                    sub_count = barrier_count[pending]
                    noise_theta = torch.empty(p).uniform_(0.0, 2 * torch.pi)
                    noise_r = block_radius[pending] * torch.rand(p).sqrt()
                    first_xy = barrier_mid[pending] + torch.stack(
                        [noise_r * torch.cos(noise_theta), noise_r * torch.sin(noise_theta)],
                        dim=-1,
                    )
                    parent_col = (1 + (torch.rand(p) * sub_count).long()).clamp(1, d - 1)
                    parent_xy = col_pos_local[pending, parent_col][:, :2]
                    grow_theta = torch.empty(p).uniform_(0.0, 2 * torch.pi)
                    grow_r = min_clearance[pending] + block_radius[pending] * torch.rand(p)
                    grow_xy = parent_xy + torch.stack(
                        [grow_r * torch.cos(grow_theta), grow_r * torch.sin(grow_theta)], dim=-1
                    )
                    trial_xy = torch.where((sub_count == 0).unsqueeze(-1), first_xy, grow_xy)
                    trial_xy[:, 0] = trial_xy[:, 0].clamp(*self.init_cfg.distractor_spawn_x_range)
                    trial_xy[:, 1] = trial_xy[:, 1].clamp(*self.init_cfg.distractor_spawn_y_range)
                    clear = clear_of(trial_xy, pending)
                    barrier_xy[pending] = trial_xy
                    barrier_ok[pending] = clear
                    pending = pending[~clear]
                placed_barrier = want_barrier & barrier_ok
                barrier_alive = barrier_alive & (~want_barrier | barrier_ok)
                barrier_count = barrier_count + placed_barrier.long()

                # b) stack on a random column (if below max_stack_height), else start a new one
                need_normal = active_m & ~placed_barrier
                rand_col = (torch.rand(b) * n_cols).long().clamp(max=d - 1)
                cur_count = col_count[arange_b, rand_col]
                stack = (
                    need_normal
                    & (torch.rand(b) < self.cfg.distractor_stack_prob)
                    & (cur_count < self.cfg.max_stack_height)
                )
                stack_pos = col_pos_local[arange_b, rand_col].clone()
                stack_pos[:, 2] += cur_count.float() * h
                stack_noise = randomization_utils.random_quaterion(
                    b,
                    (0.0, 0.0),
                    (0.0, 0.0),
                    self.init_cfg.distractor_stack_spawn_yaw_range,
                    self.device,
                )
                stack_quat = math.quat_mul(stack_noise, col_quat_local[arange_b, rand_col])

                new_col = n_cols.clamp(max=d - 1)
                need_new = need_normal & ~stack
                new_xy = torch.zeros(b, 2)
                pending = need_new.nonzero(as_tuple=True)[0]
                for _ in range(self.init_cfg.distractor_reject_max_iters):
                    if pending.numel() == 0:
                        break
                    p = pending.numel()
                    trial_xy = torch.stack(
                        [
                            torch.empty(p).uniform_(*self.init_cfg.distractor_spawn_x_range),
                            torch.empty(p).uniform_(*self.init_cfg.distractor_spawn_y_range),
                        ],
                        dim=-1,
                    )
                    new_xy[pending] = trial_xy
                    pending = pending[~clear_of(trial_xy, pending)]
                new_pos = torch.zeros(b, 3)
                new_pos[:, :2] = torch.where(placed_barrier.unsqueeze(-1), barrier_xy, new_xy)
                new_pos[:, 2] = base_z
                new_quat = math.quat_mul(
                    randomization_utils.random_quaterion(
                        b,
                        (0.0, 0.0),
                        (0.0, 0.0),
                        self.init_cfg.distractor_spawn_yaw_range,
                        self.device,
                    ),
                    randomization_utils.random_cube_orientation_symmetry(b, self.device),
                )

                add_pos[:, m] = torch.where(stack.unsqueeze(-1), stack_pos, new_pos)
                add_quat[:, m] = torch.where(stack.unsqueeze(-1), stack_quat, new_quat)

                col_count[arange_b, rand_col] += stack.long()
                made_new = active_m & ~stack
                col_pos_local[arange_b, new_col] = torch.where(
                    made_new.unsqueeze(-1), new_pos, col_pos_local[arange_b, new_col]
                )
                col_quat_local[arange_b, new_col] = torch.where(
                    made_new.unsqueeze(-1), new_quat, col_quat_local[arange_b, new_col]
                )
                col_count[arange_b, new_col] = torch.where(
                    made_new, torch.ones_like(cur_count), col_count[arange_b, new_col]
                )
                n_cols = n_cols + made_new.long()

            # random physical<->logical permutation for slots 1+ (slot 0 stays fixed, always active)
            perm = torch.stack([torch.randperm(num_additional) for _ in range(b)])
            active_mask = torch.cat(
                [torch.ones(b, 1, dtype=torch.bool), torch.gather(additional_active, 1, perm)],
                dim=1,
            )
            pos_local = torch.zeros(b, d, 3)
            quat_local = torch.zeros(b, d, 4)
            pos_local[:, 0] = col0_local
            quat_local[:, 0] = col0_quat_local
            for j in range(num_additional):
                pos_local[:, j + 1] = add_pos[arange_b, perm[:, j]]
                quat_local[:, j + 1] = add_quat[arange_b, perm[:, j]]

            table_quat_exp = table_quat[:, None, :].expand(-1, d, -1).reshape(-1, 4)
            pos = (
                table_top_pos[:, None, :]
                + math.quat_apply(table_quat_exp, pos_local.reshape(-1, 3)).reshape(b, d, 3)
                + self.scene.env_origins[env_ids].unsqueeze(1)
            )
            quat = math.quat_mul(table_quat_exp, quat_local.reshape(-1, 4)).reshape(b, d, 4)
        return pos, quat, active_mask
