"""DistractorEnv: spawns distractor blocks alongside the main task object and
tracks their disturbance in observations, reward terms, and success gating.

Distractor *placement* (where candidates go, how many are requested active each
episode) is task-specific and left to ``_sample_distractor_layout``, which a
concrete task env must override and then invoke via ``_place_distractors`` from
its own ``_reset_initialization`` — not auto-chained through ``super()``, since
layout depends on reference poses (block/goal/EE/...) the task hasn't sampled
yet at the point ``BaseEnv``'s reset runs. Everything else here (spawning the
prims, per-slot pose error against each distractor's own spawn pose, the
distance-sorted observation, the disturbance reward terms, and merging
``distractors_moved`` into ``evaluate``) applies uniformly regardless of task.

Computes ``self.ee_frame``/``self.tcp_pos``/``self.tcp_quat`` itself, assuming
the scene has a FrameTransformer registered under ``"frame_transformer:ee"``
(true for every robot config in this repo) — no subclass-provided dependency.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch
import torch.nn.functional as F
from isaaclab.assets.rigid_object.rigid_object import RigidObject
from isaaclab.markers.visualization_markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sensors.frame_transformer.frame_transformer import FrameTransformer
from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import math

from toyblocks.utils import obs_utils, randomization_utils, rigid_objects

from .base_env import BaseEnv
from .blocks_task_interactive_scene import BlocksTaskInteractiveScene
from .distractor_env_cfg import DistractorEnvCfg

GRAVEYARD_SPACING = 4.0


class DistractorEnv(BaseEnv):
    cfg: DistractorEnvCfg

    distractors: list[RigidObject]

    tcp_pos: torch.Tensor  # (num_envs, 3), env-local
    tcp_quat: torch.Tensor  # (num_envs, 4)

    distractors_init_pos: torch.Tensor  # (num_envs, num_distractors, 3)
    distractors_init_quat: torch.Tensor  # (num_envs, num_distractors, 4)
    active_distractor_mask: torch.Tensor  # (num_envs, num_distractors) bool

    distractors_pos_w: torch.Tensor  # (num_envs, num_distractors, 3)
    distractors_quat_w: torch.Tensor  # (num_envs, num_distractors, 4)
    distractors_pos_delta: torch.Tensor  # (num_envs, num_distractors, 3)
    distractors_rot_delta: torch.Tensor  # (num_envs, num_distractors, 3), axis-angle
    distractors_pos_error: torch.Tensor  # (num_envs, num_distractors)
    distractors_rot_error: torch.Tensor  # (num_envs, num_distractors)
    distractors_moved: torch.Tensor  # (num_envs,) bool

    geodesic_grid_visuals: VisualizationMarkers

    geodesic_cell_pos: torch.Tensor  # (num_envs, n, n, 3), world
    geodesic_dist_field: torch.Tensor  # (num_envs, n, n), meters
    geodesic_blocked: torch.Tensor  # (num_envs, n, n) bool

    @property
    def ee_frame(self) -> FrameTransformer:
        return self.scene.sensors["frame_transformer:ee"]

    def _setup_scene_config(self):
        self.cfg.scene.class_type = BlocksTaskInteractiveScene
        return super()._setup_scene_config()

    def _setup_domain_randomization_values(self):
        """Resolve domain randomization values that must be known before scene objects are spawned
        (e.g. block size, which determines which USD asset variant gets spawned). Called from
        :meth:`_setup_scene_config` before :meth:`_setup_scene_objects`.
        """
        num_envs = self.cfg.scene.num_envs
        device = self.cfg.sim.device
        if self.dr_cfg.randomize_block_size:
            from toyblocks.utils.rigid_objects.spawn_indexed import bucket_isotropic_cube_sizes

            sides = torch.empty(num_envs).uniform_(*self.dr_cfg.block_size_range).tolist()
            self.block_profile_ids_per_env, self.block_profile_sizes = bucket_isotropic_cube_sizes(
                sides, self.dr_cfg.block_size_num_buckets, self.dr_cfg.block_size_range
            )
            quantized_sides = torch.tensor(
                [self.block_profile_sizes[i][0] for i in self.block_profile_ids_per_env],
                device=device,
                dtype=torch.float32,
            )
            self.block_sizes = quantized_sides.unsqueeze(1).expand(-1, 3).clone()
        else:
            self.block_sizes = (
                torch.tensor(self.dr_cfg.block_size, device=device, dtype=torch.float32)
                .unsqueeze(0)
                .expand(num_envs, -1)
                .clone()
            )
            self.block_profile_sizes = self.dr_cfg.block_size
            self.block_profile_ids_per_env = None

    def _setup_scene_objects(self):
        if not self.cfg.enable_distractors:
            return
        # NOTE: spawn below floor (no collisions), see _place_distractors for more explanation
        graveyard_z = -1.05 - GRAVEYARD_SPACING
        for i in range(self.cfg.num_distractors):
            distractor_cfg = rigid_objects.create_cuboid(
                prim_path=f"/World/envs/env_[^/]+/Distractor_{i}",
                sizes=self.block_profile_sizes,
                diffuse_color=(1.0, 0.0, 0.0),
                init_pos=(0.0, i * GRAVEYARD_SPACING, graveyard_z),
            )
            # create_cuboid leaves the material to the backend default (newton 1.0, physx 0.5)
            for spawn in getattr(distractor_cfg.spawn, "assets_cfg", [distractor_cfg.spawn]):
                spawn.physics_material = UsdPhysicsRigidBodyMaterialCfg(
                    static_friction=0.5, dynamic_friction=0.5
                )
            if self.block_profile_ids_per_env is not None:
                distractor_cfg.spawn.asset_indices = self.block_profile_ids_per_env
            setattr(self.cfg.scene, f"distractor_{i}", distractor_cfg)

    def _setup_scene(self):
        super()._setup_scene()
        if not self.cfg.enable_distractors:
            self.distractors = []
            return
        self.distractors = [self.scene[f"distractor_{i}"] for i in range(self.cfg.num_distractors)]

        # NOTE: grid on table for approx geodesic rew
        if self.cfg.use_geodesic_map:
            geodesic_bucket_colors = [
                (0.0, 1.0, 0.0),
                (0.3, 1.0, 0.0),
                (0.6, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (1.0, 0.7, 0.0),
                (1.0, 0.4, 0.0),
                (1.0, 0.1, 0.0),
                (1.0, 0.0, 0.0),
            ]
            geodesic_grid_cfg = VisualizationMarkersCfg(
                prim_path="/Visuals/GeodesicGridVisuals",
                markers={
                    **{
                        f"geodesic_bucket_{i}": sim_utils.SphereCfg(
                            radius=0.003,
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                        )
                        for i, color in enumerate(geodesic_bucket_colors)
                    },
                    "geodesic_blocked": sim_utils.SphereCfg(
                        radius=0.003,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.15, 0.15, 0.15)
                        ),
                    ),
                },
            )
            self.geodesic_grid_visuals = VisualizationMarkers(cfg=geodesic_grid_cfg)
            self.geodesic_grid_visuals.set_visibility(True)

    def _after_scene_setup(self):
        super()._after_scene_setup()
        if not self.cfg.enable_distractors:
            return
        n, d = self.num_envs, self.cfg.num_distractors
        self.distractors_init_pos = torch.zeros(n, d, 3, device=self.device)
        self.distractors_init_quat = torch.zeros(n, d, 4, device=self.device)
        self.active_distractor_mask = torch.zeros(n, d, dtype=torch.bool, device=self.device)

        if self.cfg.use_geodesic_map:
            assert self.cfg.geodesic_grid_margin is not None, (
                "geodesic_grid_margin must be set on the cfg when use_geodesic_map is enabled"
            )
            gn = self.cfg.geodesic_grid_n
            self.geodesic_cell_pos = torch.zeros(self.num_envs, gn, gn, 3, device=self.device)
            self.geodesic_dist_field = torch.zeros(self.num_envs, gn, gn, device=self.device)
            self.geodesic_blocked = torch.zeros(
                self.num_envs, gn, gn, dtype=torch.bool, device=self.device
            )

    def _update_visualization_markers(self):
        if not (self.cfg.enable_distractors and self.cfg.use_geodesic_map):
            return
        n = self.cfg.geodesic_grid_n
        # NOTE: too many to vis lol
        if n > 32:
            return
        finite = self.geodesic_dist_field < 1e5
        max_val = (
            torch.where(
                finite, self.geodesic_dist_field, torch.zeros_like(self.geodesic_dist_field)
            )
            .amax(dim=(1, 2), keepdim=True)
            .clamp(min=1e-6)
        )
        norm = (self.geodesic_dist_field / max_val).clamp(0.0, 1.0)
        num_buckets = 8
        bucket = (norm * (num_buckets - 1)).long().clamp(0, num_buckets - 1)
        marker_idx = torch.where(
            self.geodesic_blocked, torch.full_like(bucket, num_buckets), bucket
        )
        self.geodesic_grid_visuals.visualize(
            translations=self.geodesic_cell_pos.reshape(self.num_envs * n * n, 3),
            marker_indices=marker_idx.reshape(-1).cpu().tolist(),
        )

    @property
    def visualization_markers(self) -> dict:
        markers = super().visualization_markers
        if self.cfg.enable_distractors and self.cfg.use_geodesic_map:
            markers = {**markers, "geodesic_grid": self.geodesic_grid_visuals}
        return markers

    def _compute_intermediate_values(self):
        super()._compute_intermediate_values()
        self.tcp_pos = self.ee_frame.data.target_pos_w.torch[:, 0] - self.scene.env_origins
        self.tcp_quat = self.ee_frame.data.target_quat_w.torch[:, 0]

        if not self.cfg.enable_distractors:
            self.distractors_moved = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            return

        distractors_pos, distractors_quat = obs_utils.distractors_pos_and_quat(self.distractors)
        self.distractors_pos_w = distractors_pos.reshape(self.num_envs, -1, 3)
        self.distractors_quat_w = distractors_quat.reshape(self.num_envs, -1, 4)

        pos_err, rot_err = math.compute_pose_error(
            self.distractors_init_pos.reshape(-1, 3),
            self.distractors_init_quat.reshape(-1, 4),
            distractors_pos,
            distractors_quat,
        )
        self.distractors_pos_delta = pos_err.reshape(self.num_envs, -1, 3)
        self.distractors_rot_delta = rot_err.reshape(self.num_envs, -1, 3)
        self.distractors_pos_error = self.distractors_pos_delta.norm(dim=-1)
        self.distractors_rot_error = self.distractors_rot_delta.norm(dim=-1)

        self.distractors_moved = (
            (self.distractors_pos_error > self.cfg.distractor_distance_threshold)
            & self.active_distractor_mask
        ).any(dim=-1) | (
            (self.distractors_rot_error > self.cfg.distractor_orientation_threshold)
            & self.active_distractor_mask
        ).any(dim=-1)

    def _get_obs_extra(self) -> dict:
        obs = super()._get_obs_extra()
        if not self.cfg.enable_distractors:
            return obs

        n, d = self.num_envs, self.distractors_pos_w.shape[1]
        pos_local = self.distractors_pos_w - self.scene.env_origins.unsqueeze(1)  # (N, D, 3)
        # Sort key only — distance to EE. Frame-independent, so this can be computed
        # before rotating everything below into the ee's frame.
        dist_to_ee = (pos_local - self.tcp_pos.unsqueeze(1)).norm(dim=-1)  # (N, D)
        order = torch.argsort(dist_to_ee, dim=-1)  # (N, D), closest -> farthest

        # Everything below is expressed relative to the ee: positions are rotated
        # into the ee's own frame (not just offset from it), orientations/deltas
        # are composed with the ee's inverse orientation — invariant to the ee's
        # own yaw, rather than absolute/world-frame.
        tcp_quat_inv = math.quat_inv(self.tcp_quat)  # (N, 4)
        tcp_quat_inv_exp = tcp_quat_inv.unsqueeze(1).expand(-1, d, -1).reshape(-1, 4)

        pos_rel_ee = math.quat_apply(
            tcp_quat_inv_exp, (pos_local - self.tcp_pos.unsqueeze(1)).reshape(-1, 3)
        ).reshape(n, d, 3)
        quat_rel_ee = math.quat_mul(
            tcp_quat_inv_exp, self.distractors_quat_w.reshape(-1, 4)
        ).reshape(n, d, 4)
        pos_delta_rel_ee = math.quat_apply(
            tcp_quat_inv_exp, self.distractors_pos_delta.reshape(-1, 3)
        ).reshape(n, d, 3)
        rot_delta_rel_ee = math.quat_apply(
            tcp_quat_inv_exp, self.distractors_rot_delta.reshape(-1, 3)
        ).reshape(n, d, 3)

        pos_sorted = torch.gather(pos_rel_ee, 1, order.unsqueeze(-1).expand(-1, -1, 3))
        quat_sorted = torch.gather(quat_rel_ee, 1, order.unsqueeze(-1).expand(-1, -1, 4))
        pos_delta_sorted = torch.gather(pos_delta_rel_ee, 1, order.unsqueeze(-1).expand(-1, -1, 3))
        rot_delta_sorted = torch.gather(rot_delta_rel_ee, 1, order.unsqueeze(-1).expand(-1, -1, 3))
        mask_sorted = torch.gather(self.active_distractor_mask, 1, order).unsqueeze(-1)

        if self.cfg.num_distractors_in_obs is not None:
            k = self.cfg.num_distractors_in_obs
            pos_sorted = pos_sorted[:, :k]
            quat_sorted = quat_sorted[:, :k]
            pos_delta_sorted = pos_delta_sorted[:, :k]
            rot_delta_sorted = rot_delta_sorted[:, :k]
            mask_sorted = mask_sorted[:, :k]

        obs["distractors_pos"] = (pos_sorted * mask_sorted).reshape(n, -1)
        obs["distractors_quat"] = (quat_sorted * mask_sorted).reshape(n, -1)
        obs["distractors_pos_delta"] = (pos_delta_sorted * mask_sorted).reshape(n, -1)
        obs["distractors_rot_delta"] = (rot_delta_sorted * mask_sorted).reshape(n, -1)
        return obs

    def _get_reward_terms(self) -> dict[str, torch.Tensor]:
        """Worst-active-distractor disturbance reward terms: reflects whichever
        active distractor is currently MOST disturbed (max error, then one
        exp(-error^2)), so the reward drops if any single active distractor
        gets disturbed, not just on average.

        BaseEnv has no ``_get_reward_terms``, so this does not call ``super()``.
        A task subclass overrides ``_get_reward_terms`` and calls
        ``super()._get_reward_terms()`` to merge this dict with its own (the
        same pattern AlignEnv already uses to build its own terms dict).
        """
        n = self.num_envs
        if not self.cfg.enable_distractors:
            z = torch.zeros(n, device=self.device)
            return {"reward_distractor_pos": z, "reward_distractor_ori": z}

        active = self.active_distractor_mask.float()

        def worst_active(x: torch.Tensor) -> torch.Tensor:
            return torch.amax(x * active, dim=-1)

        reward_distractor_pos = torch.exp(
            -(worst_active(self.distractors_pos_error) / 0.03).square()
        )
        reward_distractor_ori = torch.exp(
            -(worst_active(self.distractors_rot_error) / 0.2).square()
        )
        return dict(
            reward_distractor_pos=reward_distractor_pos,
            reward_distractor_ori=reward_distractor_ori,
        )

    def evaluate(self) -> dict:
        result = super().evaluate()
        if self.cfg.enable_distractors:
            result.setdefault("stats", {})["distractors_moved"] = self.distractors_moved
        return result

    def _place_distractors(self, env_ids, ref_poses: dict) -> None:
        """Shared placement bookkeeping: takes candidate positions/quats/active mask
        from ``_sample_distractor_layout`` (task-specific), assigns them to physical
        slots, drops inactive slots in the graveyard, writes poses to sim, and
        records each slot's spawn pose for the disturbance calc.

        Call this explicitly from the task's own ``_reset_initialization``, after
        it has sampled whatever reference poses ``ref_poses`` needs to carry
        (block/goal/EE/...) — this is not invoked automatically via ``super()``.
        """
        if not self.cfg.enable_distractors:
            return
        b = len(env_ids)
        candidate_pos, candidate_quat, active_mask = self._sample_distractor_layout(
            env_ids, ref_poses
        )
        self.active_distractor_mask[env_ids] = active_mask

        # NOTE: prev, blocks at rest on ground. but contact sim is slow. instead, drop them in free fall, fast to sim
        env_ids_f = env_ids.to(dtype=candidate_pos.dtype)
        graveyard_pos = torch.zeros(b, 3, device=self.device, dtype=candidate_pos.dtype)
        graveyard_pos[:, 0] = env_ids_f * GRAVEYARD_SPACING
        graveyard_pos[:, 2] = -1.05 - GRAVEYARD_SPACING

        for i, distractor in enumerate(self.distractors):
            is_active = active_mask[:, i]
            graveyard_pos[:, 1] = i * GRAVEYARD_SPACING
            pos = torch.where(is_active[:, None], candidate_pos[:, i], graveyard_pos)
            quat = candidate_quat[:, i]
            distractor.write_root_pose_to_sim_index(
                root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids
            )
            distractor.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(b, 6, device=self.device), env_ids=env_ids
            )

        self.distractors_init_pos[env_ids] = candidate_pos
        self.distractors_init_quat[env_ids] = candidate_quat

    def _reset_episode_buffers(self, env_ids: Sequence[int]):
        super()._reset_episode_buffers(env_ids)
        if not self.cfg.enable_distractors:
            return

        pos, quat = obs_utils.distractors_pos_and_quat(self.distractors)
        pos = pos.reshape(self.num_envs, -1, 3)[env_ids]
        quat = quat.reshape(self.num_envs, -1, 4)[env_ids]
        self.distractors_init_pos[env_ids] = pos
        self.distractors_init_quat[env_ids] = quat
        # inactive below floor
        self.active_distractor_mask[env_ids] = pos[..., 2] > -1.0

    def _sample_num_active_distractors(self, b: int) -> torch.Tensor:
        """Sample how many distractors are active this reset, from
        ``[cfg.min_num_distractors, cfg.num_distractors]`` inclusive, biased via
        ``cfg.prob_buckets`` toward harder (more-distractor) configs instead of
        sampling uniformly -- so difficult layouts aren't undersampled relative to
        easy ones. A task's own ``_sample_distractor_layout`` may need to further
        adjust this (e.g. AlignEnv subtracts 1 for its always-active column 0)."""
        n_values = self.cfg.num_distractors - self.cfg.min_num_distractors + 1
        probs = randomization_utils.bucketed_probs(n_values, self.cfg.prob_buckets, self.device)
        idx = torch.multinomial(probs, b, replacement=True)
        return idx + self.cfg.min_num_distractors

    def _geodesic_grid_ranges(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Grid extent for the geodesic field: the distractor spawn region padded
        by geodesic_grid_margin on all sides. A task subclass sets this margin to
        cover wherever its own goal/target can actually land beyond the distractor
        spawn region (e.g. AlignEnv's goal is offset up to goal_xy_offset_max_radius
        from the block, which itself can spawn across the full spawn region) --
        the field needs to cover wherever the goal and block can actually be, not
        just wherever distractors can spawn."""
        margin = self.cfg.geodesic_grid_margin
        x_lo, x_hi = self.init_cfg.distractor_spawn_x_range
        y_lo, y_hi = self.init_cfg.distractor_spawn_y_range
        return (x_lo - margin, x_hi + margin), (y_lo - margin, y_hi + margin)

    def _compute_geodesic_field(
        self,
        env_ids: Sequence[int],
        goal_pos: torch.Tensor,
        table_quat: torch.Tensor,
        table_top_pos: torch.Tensor,
    ) -> None:
        """Obstacle-routed distance-to-goal field, read back by _sample_geodesic_field.

        Builds an n x n grid over the distractor spawn region (table-local,
        rotated onto the table's actual plane the same way block/goal/distractor
        offsets are elsewhere in this file), marks cells blocked by an active
        distractor (inflated by the block's own half-size, same touching-distance
        convention used throughout), then runs a fixed-iteration wavefront
        relaxation seeded at the goal to get each cell's obstacle-routed
        (geodesic) distance to the goal. Recomputed once per reset; see
        _update_visualization_markers for how the result gets drawn.
        """
        b = len(env_ids)
        device = self.device
        n = self.cfg.geodesic_grid_n
        x_range, y_range = self._geodesic_grid_ranges()

        xs = torch.linspace(*x_range, n, device=device)
        ys = torch.linspace(*y_range, n, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (n, n) each
        # x/y spans differ (0.5m vs 0.6m) but share n, so cells aren't square —
        # each direction's step must use its own cell size, not one shared value.
        cell_size_x = (x_range[1] - x_range[0]) / (n - 1)
        cell_size_y = (y_range[1] - y_range[0]) / (n - 1)

        local3 = torch.zeros(n, n, 3, device=device)
        local3[..., 0] = grid_x
        local3[..., 1] = grid_y
        local3_flat = local3.reshape(1, n * n, 3).expand(b, -1, -1).reshape(-1, 3)
        table_quat_exp = table_quat.unsqueeze(1).expand(-1, n * n, -1).reshape(-1, 4)
        rotated = math.quat_apply(table_quat_exp, local3_flat).reshape(b, n * n, 3)
        cell_pos = (
            table_top_pos.unsqueeze(1) + rotated + self.scene.env_origins[env_ids].unsqueeze(1)
        )  # (b, n*n, 3), world
        cell_xy = cell_pos[..., :2]

        distractor_xy = self.distractors_init_pos[env_ids][..., :2]  # (b, D, 2), world
        active = self.active_distractor_mask[env_ids]  # (b, D)
        # Distractor clearance: 1.25x block_size.
        clearance = (self.block_sizes[env_ids, 0] * 1.25).reshape(b, 1, 1)
        dist_to_distractor = (cell_xy.unsqueeze(2) - distractor_xy.unsqueeze(1)).norm(dim=-1)
        blocked_flat = ((dist_to_distractor < clearance) & active.unsqueeze(1)).any(dim=-1)
        blocked = blocked_flat.reshape(b, n, n)

        goal_dist = (cell_xy - goal_pos[:, None, :2]).norm(dim=-1)  # (b, n*n)
        goal_dist_2d = goal_dist.reshape(b, n, n)
        # Goal clearance: 1x block_size -- separate from the distractor
        # clearance above.
        goal_clearance = (self.block_sizes[env_ids, 0]).reshape(b, 1, 1)
        near_goal = goal_dist_2d < goal_clearance

        # Hole-punch: force the goal's own disk unblocked *before* relaxing,
        # regardless of nearby distractor clearance. Otherwise, whenever a
        # distractor sits close enough that its clearance ring fully surrounds
        # the goal (easy with 2x-radius clearance), pinning only the single
        # nearest cell to 0 traps the wavefront on that one cell forever -- the
        # loop's own blocked-reclamp undoes any progress its neighbors make
        # every iteration, and the entire rest of the grid never gets a finite
        # value. Punching the hole first gives the relaxation an actual seeded
        # region to expand from.
        blocked = blocked & ~near_goal

        large = 1e6
        dist = torch.full((b, n, n), large, device=device)
        dist = torch.where(blocked, torch.full_like(dist, large), dist)
        dist = torch.where(near_goal, goal_dist_2d, dist)

        for _ in range(2 * n):
            padded = F.pad(dist, (1, 1, 1, 1), value=large)
            row_candidate = torch.minimum(padded[:, :-2, 1:-1], padded[:, 2:, 1:-1]) + cell_size_y
            col_candidate = torch.minimum(padded[:, 1:-1, :-2], padded[:, 1:-1, 2:]) + cell_size_x
            dist = torch.minimum(dist, torch.minimum(row_candidate, col_candidate))
            dist = torch.where(blocked, torch.full_like(dist, large), dist)
        # blocked cells take their nearest free cell's value plus the way back out (breadth-first
        # on depth, not on value, so the goal side cannot leak through a thin wall): the bilinear
        # sample in _sample_geodesic_field never blends the placeholder, and pushing into an
        # obstacle reads as retreat. Reached free cells are untouched; the odd pixel pocket the
        # wavefront could not enter (where two clearance disks meet) is filled the same way.
        blocked = blocked | (dist >= large)
        fill_iters = 2 * int((clearance.max() / min(cell_size_x, cell_size_y)).ceil().item()) + 1
        depth = torch.where(blocked, torch.full_like(dist, large), torch.zeros_like(dist))
        neighbours = (
            (slice(None, -2), slice(1, -1), cell_size_y),
            (slice(2, None), slice(1, -1), cell_size_y),
            (slice(1, -1), slice(None, -2), cell_size_x),
            (slice(1, -1), slice(2, None), cell_size_x),
        )
        for _ in range(fill_iters):
            padded_depth = F.pad(depth, (1, 1, 1, 1), value=large)
            padded_dist = F.pad(dist, (1, 1, 1, 1), value=large)
            for rows, cols, step in neighbours:
                cand_depth = padded_depth[:, rows, cols] + step
                update = blocked & (cand_depth < depth)
                depth = torch.where(update, cand_depth, depth)
                dist = torch.where(update, padded_dist[:, rows, cols] + step, dist)

        self.geodesic_cell_pos[env_ids] = cell_pos.reshape(b, n, n, 3)
        self.geodesic_dist_field[env_ids] = dist
        self.geodesic_blocked[env_ids] = blocked

    def _sample_geodesic_field(self, pos_local: torch.Tensor) -> torch.Tensor:
        """Bilinearly sample self.geodesic_dist_field at an env-local xyz position,
        inverting the same table-local <-> world transform _compute_geodesic_field
        used to build the grid; blocked cells are filled there so no placeholder is
        blended in. Result is in meters — accumulated as cell_size-per-relaxation-step
        there — same scale as pos_error.norm(), so it can drop into the same
        distance-based reward formulas. Only valid when enable_distractors and
        use_geodesic_map (the field only exists then)."""
        local_offset = math.quat_apply(
            math.quat_inv(self.table_quat), pos_local - self.table_top_pos
        )
        local_x = local_offset[:, 0]
        local_y = local_offset[:, 1]

        (x_lo, x_hi), (y_lo, y_hi) = self._geodesic_grid_ranges()
        norm_x = (2 * (local_x - x_lo) / (x_hi - x_lo) - 1).clamp(-1.0, 1.0)
        norm_y = (2 * (local_y - y_lo) / (y_hi - y_lo) - 1).clamp(-1.0, 1.0)

        sample_grid = torch.stack([norm_x, norm_y], dim=-1).reshape(self.num_envs, 1, 1, 2)
        field = self.geodesic_dist_field.unsqueeze(1)
        sampled = F.grid_sample(
            field, sample_grid, mode="bilinear", align_corners=True, padding_mode="border"
        )
        return sampled.reshape(self.num_envs)

    def _sample_distractor_layout(self, env_ids, ref_poses: dict):
        """Task-specific hook. Must return ``(candidate_pos, candidate_quat, active_mask)``
        shaped ``(len(env_ids), num_distractors, 3/4/bool)``, in physical slot order
        (index i corresponds to ``self.distractors[i]``)."""
        raise NotImplementedError

    def _sample_ee_pose(
        self,
        *,
        env_ids: torch.Tensor,
        num_per_env: int,
        anchor_pos_local: torch.Tensor,
        z_min: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k = len(env_ids), num_per_env
        n = b * k
        with torch.device(self.device):
            offset = torch.zeros(n, 3)
            offset[:, 0] = torch.empty(n).uniform_(
                -self.init_cfg.ee_x_noise, self.init_cfg.ee_x_noise
            )
            offset[:, 1] = torch.empty(n).uniform_(
                -self.init_cfg.ee_y_noise, self.init_cfg.ee_y_noise
            )
            pos = anchor_pos_local.repeat_interleave(k, dim=0) + offset
            pos[:, 2] = z_min.repeat_interleave(k) + torch.empty(n).uniform_(
                0.0, self.init_cfg.ee_z_noise
            )
            yaw_quat = randomization_utils.random_quaterion(
                n,
                (0.0, 0.0),
                (0.0, 0.0),
                (-self.init_cfg.ee_yaw_noise, self.init_cfg.ee_yaw_noise),
                self.device,
            )
            tilt = torch.empty(n).uniform_(0.0, self.init_cfg.ee_tilt_noise)
            tilt_dir = torch.empty(n).uniform_(0.0, 2 * torch.pi)
            tilt_axis = torch.stack(
                [torch.cos(tilt_dir), torch.sin(tilt_dir), torch.zeros(n)], dim=-1
            )
            down_quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(n, -1)
            quat = math.quat_mul(
                math.quat_from_angle_axis(tilt, tilt_axis), math.quat_mul(yaw_quat, down_quat)
            )
        return pos.view(b, k, 3), quat.view(b, k, 4)

    def _sample_ee_pose_clear_distractors(
        self,
        *,
        env_ids: torch.Tensor,
        num_per_env: int,
        anchor_pos_local: torch.Tensor,
        z_min: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.init_cfg.ee_col_candidates
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        b = len(env_ids)
        d = self.distractors_init_pos.shape[1]
        with torch.device(self.device):
            x_axis = torch.tensor([1.0, 0.0, 0.0])
            ee_half = torch.tensor(
                [self.init_cfg.ee_footprint_half_width, self.init_cfg.ee_footprint_half_length]
            )
            # distractor spawn poses into the table frame; inactive slots get an empty z interval
            table_quat_inv = math.quat_inv(self.table_quat[env_ids])
            table_quat_inv = table_quat_inv.unsqueeze(1).expand(-1, d, -1).reshape(-1, 4)
            d_pos = self.distractors_init_pos[env_ids] - (
                self.scene.env_origins[env_ids] + self.table_top_pos[env_ids]
            ).unsqueeze(1)
            d_pos = math.quat_apply(table_quat_inv, d_pos.reshape(-1, 3)).view(b, d, 3)
            d_quat = math.quat_mul(
                table_quat_inv, self.distractors_init_quat[env_ids].reshape(-1, 4)
            )
            d_bx = math.quat_apply(d_quat, x_axis.expand(b * d, -1)).view(b, d, 3)[..., :2]
            d_bx = d_bx / d_bx.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_half = (self.block_sizes[env_ids, 0] / 2).unsqueeze(-1).expand(-1, d)
            active = self.active_distractor_mask[env_ids]
            d_z_lo = torch.where(active, d_pos[..., 2] - d_half, torch.inf)
            d_z_hi = torch.where(active, d_pos[..., 2] + d_half, -torch.inf)
            d_geom = torch.cat(
                [d_pos[..., :2], d_bx, torch.stack([d_half, d_z_lo, d_z_hi], dim=-1)], dim=-1
            )

            pos = torch.empty(b, num_per_env + 1, 3)
            quat = torch.empty(b, num_per_env + 1, 4)
            # unchecked draw as the fallback for slots still empty after the loop; column
            # num_per_env is a dummy that absorbs rejected candidates
            pos[:, :num_per_env], quat[:, :num_per_env] = self._sample_ee_pose(
                env_ids=env_ids,
                num_per_env=num_per_env,
                anchor_pos_local=anchor_pos_local,
                z_min=z_min,
            )
            filled = torch.zeros(b, dtype=torch.long)
            pending = torch.arange(b)
            for _ in range(self.init_cfg.ee_col_reject_max_iters):
                if pending.numel() == 0:
                    break
                p = pending.numel()
                cand_pos, cand_quat = self._sample_ee_pose(
                    env_ids=env_ids[pending],
                    num_per_env=c,
                    anchor_pos_local=anchor_pos_local[pending],
                    z_min=z_min[pending],
                )
                g = d_geom[pending]
                d_xy, d_bx, d_half, d_z_lo, d_z_hi = (
                    g[..., :2],
                    g[..., 2:4],
                    g[..., 4],
                    g[..., 5],
                    g[..., 6],
                )
                d_axes = torch.stack([d_bx, torch.stack([-d_bx[..., 1], d_bx[..., 0]], -1)], -2)
                ax_x = math.quat_apply(cand_quat.reshape(-1, 4), x_axis.expand(p * c, -1))
                ax_x = ax_x.view(p, c, 3)[..., :2]
                ax_x = ax_x / ax_x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                ee_axes = torch.stack([ax_x, torch.stack([-ax_x[..., 1], ax_x[..., 0]], -1)], -2)

                # SAT over the 4 box axes: m[a, b] = |ee axis a . distractor axis b|
                delta = d_xy[:, None] - cand_pos[..., None, :2]  # (p, c, d, 2)
                m = torch.einsum("pcak,pdbk->pcdab", ee_axes, d_axes).abs()
                center_ee = torch.einsum("pcdk,pcak->pcda", delta, ee_axes).abs()
                center_d = torch.einsum("pcdk,pdak->pcda", delta, d_axes).abs()
                sep_ee = center_ee > ee_half + d_half[:, None, :, None] * m.sum(-1)
                sep_d = center_d > (ee_half[:, None] * m).sum(-2) + d_half[:, None, :, None]
                separated = sep_ee.any(-1) | sep_d.any(-1)
                # footprint prism runs 5 cm from the ee point back toward the table, as before
                ee_z = cand_pos[..., None, 2]
                z_overlap = (ee_z - 0.05 <= d_z_hi[:, None]) & (d_z_lo[:, None] <= ee_z)
                clear = ~(z_overlap & ~separated).any(dim=-1)

                f = filled[pending]
                dst = f[:, None] + torch.cumsum(clear.int(), dim=1) - 1
                dst = torch.where(clear & (dst < num_per_env), dst, num_per_env)
                rows = pending[:, None].expand(-1, c)
                pos[rows, dst] = cand_pos
                quat[rows, dst] = cand_quat
                f = (f + clear.sum(dim=1)).clamp(max=num_per_env)
                filled[pending] = f
                pending = pending[f < num_per_env]
            if pending.numel() > 0:
                warnings.warn(
                    f"{pending.numel()} envs: < {num_per_env} distractor-clear ee poses after "
                    f"{self.init_cfg.ee_col_reject_max_iters} resamples",
                    stacklevel=2,
                )
        return pos[:, :num_per_env], quat[:, :num_per_env]

    def _sample_init_joint_pos(
        self, *, env_ids: torch.Tensor, anchor_pos_local: torch.Tensor, z_min: torch.Tensor
    ):
        k = self.init_cfg.ee_ik_candidates
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        b = len(env_ids)
        sampler = (
            self._sample_ee_pose_clear_distractors
            if self.cfg.enable_distractors
            else self._sample_ee_pose
        )
        with torch.device(self.device):
            pending = torch.arange(b)
            for _ in range(self.init_cfg.ee_ik_reject_max_iters):
                if pending.numel() == 0:
                    break
                p = pending.numel()
                ids = env_ids[pending]
                pos_local, quat_local = sampler(
                    env_ids=ids,
                    num_per_env=k,
                    anchor_pos_local=anchor_pos_local[pending],
                    z_min=z_min[pending],
                )
                table_quat = self.table_quat[ids].unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
                pos_w = (self.table_top_pos[ids] + self.scene.env_origins[ids]).unsqueeze(
                    1
                ) + math.quat_apply(table_quat, pos_local.reshape(-1, 3)).view(p, k, 3)
                quat_w = math.quat_mul(table_quat, quat_local.reshape(-1, 4))
                q, converged, err = self.kinematics.solve(
                    ids.repeat_interleave(k), pos_w.reshape(-1, 3), quat_w
                )
                # per env: the first converged candidate, else the lowest-error one
                err = err.view(p, k).masked_fill(converged.view(p, k), -1.0)
                best = err.argmin(dim=1)
                self.kinematics.write_joint_pos(ids, q.view(p, k, -1)[torch.arange(p), best])
                pending = pending[~converged.view(p, k).any(dim=1)]
            if pending.numel() > 0:
                warnings.warn(
                    f"{pending.numel()} envs: ee spawn IK did not converge after "
                    f"{self.init_cfg.ee_ik_reject_max_iters} resamples",
                    stacklevel=2,
                )