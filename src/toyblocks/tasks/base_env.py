"""
BaseEnv class that modifies the DirectRLEnv class with some useful utilities for ToyBlocks.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import isaaclab.sim as sim_utils
import tensordict
import torch
import warp as wp
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import DirectRLEnv
from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn
from isaaclab.envs.mdp.actions.joint_actions import JointAction, JointPositionAction
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.sensors.camera.camera import Camera
from isaaclab.sensors.frame_transformer.frame_transformer import FrameTransformer
from isaaclab.sim.spawners.from_files import GroundPlaneCfg
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_inv, quat_mul
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from newton import ModelFlags

from toyblocks.robots import REGISTERED_ROBOTS
from toyblocks.robots.kinematics import Kinematics, KinematicsCfg
from toyblocks.scenes import SCENE_PRESETS
from toyblocks.utils import common_utils, gym_utils, isaac_utils

from .base_env_cfg import BaseEnvCfg


class BaseEnv(DirectRLEnv):
    cfg: BaseEnvCfg

    cameras: dict[str, Camera] = dict()
    """dictionary of cameras available in the environment."""

    frame_transformers: dict[str, FrameTransformer] = dict()
    """dictionary of frame transformations available in the environment."""

    # TODO: removed vis stuff since it relied on attrs not available in BaseEnv. maybe make a more consistent API for this

    @property
    def visualization_markers(self) -> dict:
        return {}

    def _setup_visualization_markers(self):
        pass

    def _init_cfg(self, cfg: BaseEnvCfg):
        self.cfg = cfg
        self.dr_cfg = self.cfg.domain_randomization
        self.init_cfg = self.cfg.init_randomization
        self.obs_cfg = self.cfg.obs
        self.robot_cfg = self.cfg.robot

    def request_episode_end(self, env_ids: Sequence[int]) -> None:
        """Externally request that the given sub-envs end their episode on the next
        :meth:`step` call (eval harness: oracle plan complete, per-episode timeout).

        The request is treated as a *truncation* (like a timeout), so it survives
        ``cfg.ignore_terminations`` and the episode finalizes through the normal path.
        """
        ids = torch.as_tensor(list(env_ids), device=self.device, dtype=torch.long)
        self._episode_end_requests[ids] = True

    def __init__(self, cfg: BaseEnvCfg, config_setup_only=False, **kwargs):
        self._init_cfg(cfg)
        if cfg.scene_preset_id is not None:
            cfg.camera_cfgs = SCENE_PRESETS[cfg.scene_preset_id].camera_cfgs
            self._scene_preset_cfg = SCENE_PRESETS[cfg.scene_preset_id]
        if self.robot_cfg.robot_id is not None:
            self._robot_class = REGISTERED_ROBOTS[self.robot_cfg.robot_id].robot_class
            self._robot_cfg = REGISTERED_ROBOTS[self.robot_cfg.robot_id].cfg_dataclass()
            self._robot_cfg.articulation = self._robot_cfg.articulation.replace(
                prim_path="{ENV_REGEX_NS}/Robot"
            )
            articulation_props = self._robot_cfg.articulation.spawn.articulation_props
            if articulation_props is None:
                self._robot_cfg.articulation.spawn.articulation_props = [
                    PhysxArticulationCfg(enabled_self_collisions=cfg.robot_self_collisions),
                    NewtonArticulationCfg(self_collision_enabled=cfg.robot_self_collisions),
                ]
            else:
                articulation_props[0].enabled_self_collisions = cfg.robot_self_collisions
                articulation_props[1].self_collision_enabled = cfg.robot_self_collisions
            for controller in self._robot_cfg.controllers.values():
                for _k, v in controller.items():
                    v.asset_name = "robot"
            if cfg.replay_gripper_close_target is not None:
                from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg

                close_target = float(cfg.replay_gripper_close_target)
                for controller in self._robot_cfg.controllers.values():
                    gripper_cfg = controller.get("gripper")
                    if isinstance(gripper_cfg, BinaryJointPositionActionCfg):
                        gripper_cfg.close_command_expr = {"finger_joint": close_target}
        else:
            raise NotImplementedError(
                "Currently not supported to make an environment without a robot."
            )
        if not isinstance(cfg.frame_transformers, dict):
            cfg.frame_transformers = self._robot_cfg.frame_transformers
        cfg.camera_cfgs.update(self._robot_cfg.cameras)
        # TODO: debatable whether we should stuff robot config into the main env config.
        # TODO: we should. in fact, everything should be entered at runtime from config
        isaac_utils.replace_env_regex_ns(cfg)
        isaac_utils.replace_env_regex_ns(self._robot_cfg)
        isaac_utils.replace_env_regex_ns(self._scene_preset_cfg)

        ### process observation mode ###
        obs_parts = set(cfg.obs_mode.split("+"))
        self._include_state_in_obs = "state" in obs_parts
        self._include_rgb_in_obs = "rgb" in obs_parts

        if config_setup_only:
            # Pseudo-env for TAMP RL inference: skip Isaac sim setup. Mark closed so
            # DirectRLEnv.__del__ -> close() does not touch uninitialized attributes.
            self._is_closed = True
            return

        super().__init__(cfg, **kwargs)
        self._is_newton = "newton" in self.scene.physics_backend
        ### Setup controllers based on manager style action configs ###
        self.robot.control_mode = (
            self.robot_cfg.control_mode
        )  # set the initial default control mode

        ### Automatically determine observation space ###
        self.update_action_space()
        ### setup various buffers ###
        self.actions = torch.zeros(size=self.action_space.shape, device=self.device)
        """buffer for raw actions sent to env.step calls"""
        self.prev_actions = torch.zeros(size=self.action_space.shape, device=self.device)
        """buffer for the previous step's (t-1) raw actions, useful for action smoothness penalties"""
        self.prev_prev_actions = torch.zeros(size=self.action_space.shape, device=self.device)
        """buffer for the actions from two steps ago (t-2), useful for action smoothness penalties"""
        self.joint_pos = self.robot.data.joint_pos.torch
        self.joint_vel = self.robot.data.joint_vel.torch

        # per-env ctrl delay of commanded joint targets, newest first; the sim gets the entry at the env's delay
        self._ctrl_delay_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._ctrl_target_hist = (
            self.robot.articulation.actuators.target_command.position.torch.unsqueeze(1).repeat(
                1, self.dr_cfg.ctrl_delay_step_range[1] + 1, 1
            )
        )
        # last passed joint target from policy (robot.data.joint_pos_target is the true executed)
        self.joint_target_actions = self._ctrl_target_hist[:, 0]

        # these buffers are for running RL in datagen, not used for RL training
        self.table_friction = torch.zeros(self.num_envs, 2, device=self.device)
        self.block_friction = torch.zeros(self.num_envs, 2, device=self.device)

        # torque rfi and actuation offset
        effort_limits = self.robot.data.joint_effort_limits.torch
        self._dr_effort_limits = torch.zeros_like(effort_limits)
        self._dr_effort_limits[:, self.robot.actuated_indices] = effort_limits[
            :, self.robot.actuated_indices
        ]
        self._actuation_offset = torch.zeros_like(effort_limits)
        self._rfi_lim_scale = torch.ones_like(effort_limits)

        # The robotiq driver joint: the single actuated gripper joint the other 5 mimic,
        # and the only gripper value the real (rcs) pipeline reads.
        self._gripper_single_joint_ids: list[int]
        self._gripper_single_joint_ids, _ = self.robot.articulation.find_joints(["finger_joint"])
        # per-env external episode-end requests; see request_episode_end
        self._episode_end_requests = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        # The 5 passive robotiq joints that mimic finger_joint (USD mimic coupling)
        self._gripper_mimic_joint_ids: list[int]
        self._gripper_mimic_joint_ids, _ = self.robot.articulation.find_joints(
            [".*_inner_finger_joint", ".*_inner_knuckle_joint", "right_outer_knuckle_joint"]
        )
        if self.cfg.record_metrics:
            self._returns = torch.zeros(
                size=(self.num_envs,), device=self.device, dtype=torch.float32
            )
            self._success_once = torch.zeros(
                size=(self.num_envs,), device=self.device, dtype=torch.bool
            )
            # consecutive successful steps (eval's oracle success backstop)
            self._success_streak = torch.zeros(
                size=(self.num_envs,), device=self.device, dtype=torch.long
            )
            self._fail_once = torch.zeros(
                size=(self.num_envs,), device=self.device, dtype=torch.bool
            )
            self._first_success_step = torch.full(
                (self.num_envs,),
                -1,
                device=self.device,
                dtype=torch.long,
            )

        self.table_quat = torch.zeros(size=(self.num_envs, 4), device=self.device)
        """buffer for the table's world orientation, refreshed by _refresh_table_frame"""
        self.table_top_pos = torch.zeros(size=(self.num_envs, 3), device=self.device)
        """buffer for the env-local position of the table's top surface, written alongside table_quat"""

        self._after_scene_setup()
        self._setup_visualization_markers()

        ### Automatically determine observation space ###
        obs, _ = self.reset()
        self.update_observation_space(obs)

    def set_robot_control_mode(self, control_mode: str):
        # No-op when already in this mode
        if self.robot.control_mode == control_mode:
            return
        self.robot.control_mode = control_mode
        self.update_action_space()
        # NOTE: If someone modifies action space with wrappers, we can't easily track it here, someone needs to manually update action space
        # for each action wrapper

    def _configure_gym_env_spaces(self):
        self.state_space = None

    def update_action_space(self):
        lows, highs = [], []
        for controller in self.robot.controller.values():
            if isinstance(controller, JointPositionAction):
                # absolute joint targets: bounded by the joint limits
                limits = self.robot.articulation.data.soft_joint_pos_limits.torch[
                    0, controller._joint_ids
                ]
                low, high = limits[:, 0], limits[:, 1]
            elif isinstance(controller, JointAction) and controller.cfg.clip is not None:
                low, high = controller._clip[0, :, 0], controller._clip[0, :, 1]
            else:
                low = -torch.ones(controller.action_dim, device=self.device)
                high = torch.ones(controller.action_dim, device=self.device)
            lows.append(low)
            highs.append(high)
        self.single_action_space = gym.spaces.Box(
            low=torch.cat(lows).cpu().numpy().astype("float32"),
            high=torch.cat(highs).cpu().numpy().astype("float32"),
        )
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, n=self.num_envs)
        self.cfg.single_action_space = self.single_action_space
        self.cfg.action_space = self.action_space

    def update_observation_space(self, obs):
        self._init_raw_obs = common_utils.to_numpy(obs)
        self.single_observation_space = gym_utils.convert_observation_to_space(
            self._init_raw_obs, unbatched=True
        )
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, n=self.num_envs
        )
        self.cfg.single_observation_space = self.single_observation_space
        self.cfg.observation_space = self.observation_space

    def _init_sim(self, render_mode=None, **kwargs):
        self._setup_scene_config()
        return super()._init_sim(render_mode, **kwargs)

    def _setup_scene_config(self):
        """Declare the robot, scene preset assets, ground, and sensors on ``self.cfg.scene``, then the
        task objects via :meth:`_setup_scene_objects`. Isaac Lab 3.0 builds and clones everything
        declared here in ``DirectRLEnv.__init__``, before :meth:`_setup_scene` runs.
        """
        scene_cfg = self.cfg.scene
        scene_cfg.robot = self._robot_cfg.articulation
        if self.cfg.scene_preset_id is not None:
            for k, asset_cfg in self._scene_preset_cfg.asset_cfgs.items():
                setattr(scene_cfg, k, asset_cfg)
        scene_cfg.ground = AssetBaseCfg(
            prim_path="/World/ground",
            spawn=GroundPlaneCfg(),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
        )
        self._setup_scene_lights()

        if self._include_rgb_in_obs or self.cfg.always_spawn_cameras:
            only = self.cfg.spawn_only_cameras
            spawned = {
                k: v for k, v in self.cfg.camera_cfgs.items() if only is None or k in only
            }
            if self.cfg.camera_renderer == "isaac_rtx":
                from isaaclab_physx.renderers import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg

                carb = {}
                if self.cfg.rtx_texture_lod_bias is not None:
                    carb["/rtx/textures/lodBias"] = self.cfg.rtx_texture_lod_bias
                rtx_global = IsaacRtxRendererGlobalSettingsCfg(carb_settings=carb or None)
                spawned = {
                    k: v.replace(renderer_cfg=IsaacRtxRendererCfg(global_settings=rtx_global))
                    for k, v in spawned.items()
                }
            elif self.cfg.camera_renderer is not None:
                raise ValueError(f"camera_renderer must be None or 'isaac_rtx', got {self.cfg.camera_renderer!r}")
            for k, v in spawned.items():
                setattr(scene_cfg, f"camera:{k}", v)
            if self.cfg.camera_renderer == "isaac_rtx" and IsaacRtxRendererCfg().enable_scene_partitioning:
                # Per-env RTX scene partitions already keep each camera on its own env, so the envs
                # need no far-clip spacing; RTX renders cloned envs worse the further they are
                # from env_0 (washed-out glyph decals), so stack them (default 0 m).
                scene_cfg.env_spacing = self.cfg.rtx_env_spacing
            else:
                # NOTE: widen env spacing to fit cam far
                # TODO: some cfg thing to set far and compare to env spacing, maybe make it an assert or smth
                far_clip = max(v.spawn.clipping_range[1] for v in spawned.values())
                scene_cfg.env_spacing = max(scene_cfg.env_spacing, far_clip)
        for k, v in self.cfg.frame_transformers.items():
            setattr(scene_cfg, f"frame_transformer:{k}", v)
        for name, sensor_cfg in self._robot_cfg.contact_sensors.items():
            setattr(scene_cfg, f"contact:{name}", sensor_cfg)

        # task envs can set up their own dr and objs
        self._setup_domain_randomization_values()
        self._setup_scene_objects()

    def _setup_domain_randomization_values(self):
        raise NotImplementedError("""_setup_domain_randomization_values needs to be implemented.
        This should sample any values needed for DR, including those used for _setup_scene_objects (e.g. size).
        """)

    def _setup_scene_objects(self):
        raise NotImplementedError("""_setup_scene_objects needs to be implemented.
        This should add any objects to the scene config (self.cfg.scene) that aren't robots.
        All of these will be cloned to all parallel environments by IsaacLab.
        """)

    def _setup_scene_lights(self):
        """
        This should add lights to the scene config.
        """
        self.cfg.scene.light = AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(1.0, 1.0, 1.0)),
        )

    def _after_scene_setup(self):
        """
        This hook is called after the scene is setup. This means data for objects can be accessed.
        """
        self._resolve_robot_material_shape_ids()
        self.kinematics = Kinematics(
            self,
            KinematicsCfg(
                articulation_cfg=SceneEntityCfg(
                    name="robot", joint_names=["panda_joint.*"], body_names="panda_link7"
                ),
                tcp_offset=(0.0, 0.0, 0.2418),
                # TODO: centralize config will pick up straggler cases like these
                max_candidates_per_env=self.init_cfg.ee_ik_candidates,
            ),
        )
        self._ee_tip_offset = torch.tensor(self.robot_cfg.ee_tip_offset, device=self.device)

        # NOTE: need to cache nominal values for mass, inertia, com so that we can apply rand wrt nominal
        assets = {**self.scene.rigid_objects, **self.scene.articulations}
        self._nominal_mass = {name: a.data.body_mass.torch.clone() for name, a in assets.items()}
        self._nominal_inertia = {
            name: a.data.body_inertia.torch.clone() for name, a in assets.items()
        }
        self._nominal_com = {
            name: a.data.body_com_pose_b.torch[:, 0, :3].clone()
            for name, a in self.scene.rigid_objects.items()
        }

        # NOTE: weird ish mimic behavior in newton, best fix i could find. could also apply to usda but controller edits seem better suited for code
        if self._is_newton:
            self.robot.articulation.write_joint_viscous_friction_coefficient_to_sim_index(
                joint_viscous_friction_coeff=0.2, joint_ids=self._gripper_mimic_joint_ids
            )
            solver = self.sim.physics_manager._solver
            is_mimic = wp.to_torch(solver.mjc_eq_to_newton_mimic) >= 0
            eq_solref = wp.to_torch(solver.mjw_model.eq_solref)
            eq_solref[..., 0][is_mimic] = 0.005

    def _setup_scene(self):
        # NOTE: previously, scene, objects, robots, etc were added here, but IsaacLab 3.0 prefers everything be put in the scene config, then extra stuff needed is done here.

        self.robot = self._robot_class(cfg=self._robot_cfg, env=self)

        # cache friction and restitution randomization obj names and ranges
        self._cache_material_randomization_objects()
        # cache density and com randomization obj names and ranges
        self._cache_mass_randomization_objects()

        if self._include_rgb_in_obs or self.cfg.always_spawn_cameras:
            only = self.cfg.spawn_only_cameras
            for k in self.cfg.camera_cfgs:
                if only is not None and k not in only:
                    continue
                self.cameras[k] = self.scene.sensors[f"camera:{k}"]

        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

    ### TODO: rewrite the friction body search/cache ###

    def _cache_material_randomization_objects(self):
        self._material_randomization_objects = dict()

        def friction_key(name: str) -> str | None:
            # "a+b" keys: any member tag may match; the key selects the ranges and groups the draws
            for key in self.dr_cfg.static_friction_ranges:
                if any(tag in name for tag in key.split("+")):
                    return key
            return None

        for object_name, asset in self.scene.rigid_objects.items():
            key = friction_key(object_name)
            friction_ranges = (
                None
                if key is None
                else (
                    self.dr_cfg.static_friction_ranges[key],
                    self.dr_cfg.dynamic_friction_ranges[key],
                )
            )
            group = key if key is not None and "+" in key else None
            restitution_range = None

            for tag, range_ in self.dr_cfg.restitution_ranges.items():
                if tag in object_name:
                    restitution_range = range_
                    break

            if friction_ranges is None and restitution_range is None:
                continue

            # shape_ids None -> every shape of the asset; group -> shared draw across "a+b" members
            self._material_randomization_objects[object_name] = (
                asset,
                friction_ranges,
                restitution_range,
                None,
                group,
            )
            if (self.dr_cfg.randomize_friction and friction_ranges is not None) or (
                self.dr_cfg.randomize_restitution and restitution_range is not None
            ):
                warnings.warn(
                    f"Material randomization for '{object_name}': "
                    f"friction={friction_ranges if self.dr_cfg.randomize_friction else None}, "
                    f"restitution={restitution_range if self.dr_cfg.randomize_restitution else None}",
                    stacklevel=2,
                )

        # "robot::<name>" tags target only the robot links whose body name matches <name>
        # (re.search, so "inner_finger$" excludes "inner_finger_link"). The shape ids need the
        # physx view, so they are resolved in _after_scene_setup.
        robot_tags: dict[str, str] = {}  # robot sub-tag -> the (possibly "a+b") key it came from
        for key in (*self.dr_cfg.static_friction_ranges, *self.dr_cfg.restitution_ranges):
            for tag in key.split("+"):
                if tag.startswith("robot::"):
                    robot_tags.setdefault(tag, key)
        for tag in sorted(robot_tags):
            key = robot_tags[tag]
            self._material_randomization_objects[tag] = (
                self.robot.articulation,
                (self.dr_cfg.static_friction_ranges[key], self.dr_cfg.dynamic_friction_ranges[key])
                if key in self.dr_cfg.static_friction_ranges
                else None,
                self.dr_cfg.restitution_ranges.get(key),
                tag.split("::", 1)[1],
                key if "+" in key else None,
            )

    def _cache_mass_randomization_objects(self):
        self._mass_randomization_objects = dict()
        for object_name, asset in self.scene.rigid_objects.items():
            density_key = next(
                (
                    k
                    for k in self.dr_cfg.density_ranges
                    if any(t in object_name for t in k.split("+"))
                ),
                None,
            )
            com_key = next((k for k in self.dr_cfg.com_offset_ranges if k in object_name), None)
            if density_key is None and com_key is None:
                continue
            # group -> shared density draw across "a+b" members
            self._mass_randomization_objects[object_name] = (
                asset,
                None if density_key is None else self.dr_cfg.density_ranges[density_key],
                None if com_key is None else self.dr_cfg.com_offset_ranges[com_key],
                density_key if density_key is not None and "+" in density_key else None,
            )

    def _resolve_robot_material_shape_ids(self):
        """Replace the body-name substring stored for each ``robot::<name>`` material entry with
        the view's shape ids of the matching links. PhysX lays shapes out link by link in
        link_paths order (Isaac Lab's randomize_rigid_body_material); the Newton view orders
        them by model shape id, so each link's own list is taken from ``body_shapes``."""
        robot = self.robot.articulation
        num_shapes_per_body = None
        for tag, (asset, friction_ranges, restitution_range, body_substr, group) in list(
            self._material_randomization_objects.items()
        ):
            if not isinstance(body_substr, str):
                continue
            if num_shapes_per_body is None and not self._is_newton:
                num_shapes_per_body = [
                    robot._physics_sim_view.create_rigid_body_view(link_path).max_shapes
                    for link_path in robot.root_view.link_paths[0]
                ]
                assert sum(num_shapes_per_body) == robot.root_view.max_shapes, (
                    num_shapes_per_body,
                    robot.root_view.max_shapes,
                )
            body_ids = [
                i for i, name in enumerate(robot.body_names) if re.search(body_substr, name)
            ]
            assert body_ids, f"'{tag}': no robot body name contains '{body_substr}'"
            shape_ids = []
            if self._is_newton:
                for body_id in robot.map_body_ids_to_backend(body_ids):
                    shape_ids.extend(robot.root_view.body_shapes[int(body_id)])
            else:
                for body_id in body_ids:
                    start = sum(num_shapes_per_body[:body_id])
                    shape_ids.extend(range(start, start + num_shapes_per_body[body_id]))
            assert shape_ids, f"'{tag}': matched bodies have no collision shapes"
            self._material_randomization_objects[tag] = (
                asset,
                friction_ranges,
                restitution_range,
                torch.tensor(
                    shape_ids, dtype=torch.long, device=self.device if self._is_newton else "cpu"
                ),
                group,
            )
            warnings.warn(
                f"Material randomization for '{tag}': bodies="
                f"{[robot.body_names[i] for i in body_ids]}, shapes={shape_ids}, "
                f"friction={friction_ranges}, restitution={restitution_range}",
                stacklevel=2,
            )

    ### ------------------------------------------------------------- ###

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_prev_actions = self.prev_actions.clone()
        self.prev_actions = self.actions.clone()
        self.actions = actions.clone()
        # NOTE: process once per env step so controllers compute a single joint target from
        #       the observed state, then hold it across all sim substeps
        current_dim = 0
        for v in self.robot.controller.values():
            v.process_actions(self.actions[:, current_dim : current_dim + v.action_dim])
            current_dim += v.action_dim
        # queue this step's commanded target; _apply_action applies the ctrl-delayed one
        for v in self.robot.controller.values():
            v.apply_actions()
        self._ctrl_target_hist[:, 1:] = self._ctrl_target_hist[:, :-1].clone()
        self._ctrl_target_hist[:, 0] = (
            self.robot.articulation.actuators.target_command.position.torch
        )

    def _before_sim_step(self, substep: int) -> None:
        """
        This hook is called before actions are applied and a sim sub step is taken
        """
        pass

    def _after_sim_step(self, substep: int) -> None:
        """
        This hook is called after a sim sub step is taken
        """
        pass

    def _after_control_step(self) -> None:
        """
        This hook is called after actions are applied, all sim sub steps are taken, and _compute_intermediate_values is called
        """
        pass

    def _before_auto_reset(self, reset_env_ids: Sequence[int]) -> None:
        """
        This hook is called before an environment is auto reset internally by BaseEnv. Useful to use
        if you need to record any sim data before we auto-reset
        """
        pass

    def _after_reset_idx(self, reset_env_ids: Sequence[int]) -> None:
        """
        This hook is called after any call to self._reset_idx and intermediate values are recomputed in BaseEnv.
        """
        pass

    def _compute_goals(self):
        """
        This function can be overriden to compute any intermediate goal related data to save to self for use
        by _compute_intermediate_values and other functions like self.evaluate and self._get_rewards

        Differrent to standard Isaac Lab, instead of a single _compute_intermediate_values function, we have a separate compute_goals
        function that is called before _compute_intermediate_values. This way other code can re-use an environment's functions without having to actually
        create the environment (e.g. _get_observations). Now a user just needs to remake the _compute_goals function themselves, and make sure
        any scene assets referenced by _compute_intermediate_values are referenced in some way.

        NOTE: In reality this is also just a work around the fact we cannot create two isaac environment instances in the same process. If we could,
        then we would simply set the other instance's sim state and re-use functionalities.
        """

    def _compute_intermediate_values(self):
        """
        This function can be overriden to compute any intermediate values needed for other functions such as observations or rewards.

        It is called before self.evaluate, self._get_observations, and self._get_rewards are called. Called after all physics steps are taken.

        This function is also called whenever the environment state is set via self.set_state or self.set_state_dict.
        """
        pass

    def _compute_goals_and_intermediate_values(self):
        # ee tip (env-local) from the ik body pose, ahead of every task hook
        data = self.robot.articulation.data
        body_id = self.kinematics.body_id
        self.ee_tip_quat = data.body_quat_w.torch[:, body_id]
        self.ee_tip_pos = (
            data.body_pos_w.torch[:, body_id]
            + quat_apply(self.ee_tip_quat, self._ee_tip_offset.expand(self.num_envs, -1))
            - self.scene.env_origins
        )
        from toyblocks.tamp.blocks.pddl_goal_tensor_conversions import goal_eval_scope

        # Goal literals shared across envs' goals are evaluated once on the stepped state.
        with goal_eval_scope(self):
            self._compute_goals()
            self._compute_intermediate_values()

    def _apply_action(self) -> None:
        self.robot.articulation.set_joint_position_target_index(
            target=self._ctrl_target_hist[self.scene._ALL_INDICES, self._ctrl_delay_steps]
        )
        # feed-forward torque added on top of the implicit PD drive; rfi redrawn every physics step
        # (RFI paper / HumanoidVerse _compute_torques)
        effort = self._actuation_offset
        if self.dr_cfg.randomize_torque_rfi:
            effort = effort + (torch.rand_like(effort) * 2.0 - 1.0) * (
                self.dr_cfg.rfi_lim * self._rfi_lim_scale * self._dr_effort_limits
            )
        self.robot.articulation.set_joint_effort_target_index(target=effort)

    def refresh_cameras(self, env_ids: Sequence[int] | None, rtx_frames: int) -> None:
        """Render ``rtx_frames`` RTX frames and make the next camera read of ``env_ids`` capture
        the current scene.

        ``sim.render()`` alone only marks a new frame, and a camera read during reset (e.g. of
        its intrinsics) would otherwise keep serving the pre-reset image.
        """
        if self.has_rtx_sensors and rtx_frames > 0:
            from isaaclab_physx.renderers.isaac_rtx_renderer_utils import (
                ensure_isaac_rtx_render_update,
            )

            for _ in range(rtx_frames):
                self.sim.render()
                ensure_isaac_rtx_render_update(force=True)
        for camera in self.cameras.values():
            camera.reset(env_ids)

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[VecEnvObs, dict]:
        """Resets all the environments and returns observations.

        This function calls the :meth:`_reset_idx` function to reset all the environments.
        However, certain operations, such as procedural terrain generation, that happened during initialization
        are not repeated.

        Args:
            seed: The seed to use for randomization. Defaults to None, in which case the seed is not set.
            options: Additional information to specify how the environment is reset. Defaults to None.

                ``reset_to_states`` may contain ``states``, ``sample_dr``,
                ``is_relative``, and ``replicate_control_history``. The latter three
                default to ``False``, ``True``, and ``True``, respectively.

                Note:
                    This argument is used for compatibility with Gymnasium environment definition.

        Returns:
            A tuple containing the observations and extras.
        """
        # NOTE: changes to original reset are to include computing intermediate values and evaluate/update extras before returning
        # set the seed
        if seed is not None:
            self.seed(seed)

        # reset state of scene
        indices = None
        if options is not None and "env_ids" in options:
            indices = options["env_ids"]
        if indices is None:
            indices = self.scene._ALL_INDICES
        self._reset_idx(indices, options)

        # update articulation kinematics
        self.scene.write_data_to_sim()
        self.sim.forward()

        # if sensors are added to the scene, make sure we render to reflect changes in reset
        self.refresh_cameras(indices, self.cfg.num_rerenders_on_reset)

        if self.cfg.wait_for_textures and self.has_rtx_sensors:
            if hasattr(self.sim.physics_manager, "assets_loading"):
                while self.sim.physics_manager.assets_loading():
                    self.sim.render()

        # return observations
        self._compute_goals_and_intermediate_values()
        self.extras.update(self.evaluate())
        self._after_reset_idx(indices)
        return self._get_observations(), self.extras

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Execute one time-step of the environment's dynamics.

        The environment steps forward at a fixed time-step, while the physics simulation is decimated at a
        lower time-step. This is to ensure that the simulation is stable. These two time-steps can be configured
        independently using the :attr:`DirectRLEnvCfg.decimation` (number of simulation steps per environment step)
        and the :attr:`DirectRLEnvCfg.sim.physics_dt` (physics time-step). Based on these parameters, the environment
        time-step is computed as the product of the two.

        This function performs the following steps:

        1. Pre-process the actions before stepping through the physics.
        2. Apply the actions to the simulator and step through the physics in a decimated manner.
        3. Compute the reward and done signals.
        4. Reset environments that have terminated or reached the maximum episode length.
        5. Apply interval events if they are enabled.
        6. Compute observations.

        Args:
            action: The actions to apply on the environment. Shape is (num_envs, action_dim). Can also be None which means to not perform any additional control and to simply step forward physics.

        Returns:
            A tuple containing the observations, rewards, resets (terminated and truncated) and extras.
        """
        self.step_physics(action)
        self._compute_goals_and_intermediate_values()
        self._after_control_step()

        # post-step:
        # -- update env counters (used for curriculum generation)
        self.episode_length_buf += 1  # step in current episode (per env)
        self.common_step_counter += 1  # total step (common for all envs)

        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones()
        if self.cfg.ignore_terminations:
            self.reset_terminated[:] = False
        if self._episode_end_requests.any():  # requested ends count as truncations
            self.reset_time_outs |= self._episode_end_requests
            self._episode_end_requests[:] = False
        self.reset_buf = self.reset_terminated | self.reset_time_outs
        self.reward_buf = self._get_rewards()
        self._returns += self.reward_buf

        # update observations
        self.obs_buf = self._get_observations()
        self.extras = self.evaluate()
        if "success" in self.extras:
            newly_succeeded = self.extras["success"] & ~self._success_once
            self._first_success_step[newly_succeeded] = self.episode_length_buf[newly_succeeded]
            self._success_once = self._success_once | self.extras["success"]
            success = self.extras["success"].bool()
            self._success_streak[success] += 1
            self._success_streak[~success] = 0
        if "fail" in self.extras:
            self._fail_once = self._fail_once | self.extras["fail"]

        # -- reset envs that terminated/timed-out and log the episode information
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0 and self.cfg.auto_reset:
            # modification: support proper vector env api
            self.final_obs_buf = common_utils.torch_clone_dict(self.obs_buf)
            self.extras = dict(
                _final_info=self.reset_buf,
                final_observation=self.final_obs_buf,
                final_info=self.extras,
            )

            if self.cfg.record_metrics:
                episode_info = dict()
                if "success" in self.extras["final_info"]:
                    episode_info["success_once"] = self._success_once.clone()
                    episode_info["success_at_end"] = self.extras["final_info"]["success"].clone()
                    episode_info["first_success_step"] = self._first_success_step.clone().float()
                    episode_info["first_success_step"][~self._success_once] = float("nan")
                if "fail" in self.extras["final_info"]:
                    episode_info["fail_once"] = self._fail_once.clone()
                    episode_info["fail_at_end"] = self.extras["final_info"]["fail"].clone()
                episode_info["return"] = self._returns.clone()
                episode_info["episode_len"] = self.episode_length_buf.clone()
                episode_info["reward"] = episode_info["return"] / episode_info["episode_len"]
                self.extras["final_info"]["episode"] = episode_info
            self._before_auto_reset(reset_env_ids)
            self._reset_idx(reset_env_ids)
            # Commit buffered writes + rerender RTX sensors *before* sampling
            # _get_observations. The previous order rendered after, so the
            # policy / recorded video saw stale RGB from the previous episode.
            self.scene.write_data_to_sim()
            self.sim.forward()
            self.refresh_cameras(reset_env_ids, self.cfg.num_rerenders_on_reset)
            self._compute_goals_and_intermediate_values()
            self.extras.update(self.evaluate())
            self._after_reset_idx(reset_env_ids)
            self.obs_buf = self._get_observations()

        # post-step: step interval event
        if self.cfg.events:
            if "interval" in self.event_manager.available_modes:
                self.event_manager.apply(mode="interval", dt=self.step_dt)

        # add observation noise
        # note: we apply no noise to the state space (since it is used for critic networks)
        if self.cfg.observation_noise_model:
            self.obs_buf["policy"] = self._observation_noise_model(self.obs_buf["policy"])

        # return observations, rewards, resets and extras
        return (
            self.obs_buf,
            self.reward_buf,
            self.reset_terminated,
            self.reset_time_outs,
            self.extras,
        )

    def step_physics(self, action: torch.Tensor | None) -> None:
        """Steps 1-2 of :meth:`step`: process ``action`` through the robot's controllers and run
        the ``decimation`` physics substeps (ctrl delay, actuation offset / RFI, in-loop
        rendering). It computes no goals, dones, rewards, observations or resets, and does not
        advance the episode counters: callers that track the task themselves (vecgen) step the
        physics without that per-step cost.

        Args:
            action: As for :meth:`step`; None steps physics with the current joint targets.
        """
        if action is not None:
            action = action.detach().to(self.device)
            # add action noise
            if self.cfg.action_noise_model:
                action = self._action_noise_model(action)

            # process actions
            self._pre_physics_step(action)
        # check if we need to do rendering within the physics loop
        # note: checked here once to avoid multiple checks within the loop
        is_rendering = self.sim.is_rendering

        # perform physics stepping, one physics step per sim.step (sim.use_newton_actuators=False)
        assert not self._physics_handles_decimation, "decimation must run here for per-step rfi"
        for substep in range(self.cfg.decimation):
            self._before_sim_step(substep)
            self._sim_step_counter += 1
            # set actions into buffers: the (ctrl-delayed) position target and the actuation
            # offset are fixed for the step and the target buffers persist across substeps
            # (actuator compute writes its own output buffers), so they are written once;
            # only the RFI effort noise is redrawn every substep
            if action is not None and (substep == 0 or self.dr_cfg.randomize_torque_rfi):
                self._apply_action()
            # set actions into simulator
            self.scene.write_data_to_sim()
            # simulate
            self.sim.step(render=False)
            # render between steps only if the GUI or an RTX sensor needs it
            # note: we assume the render interval to be the shortest accepted rendering interval.
            #    If a camera needs rendering at a faster frequency, this will lead to unexpected behavior.
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            # update buffers at sim dt
            self.scene.update(dt=self.physics_dt)
            self._after_sim_step(substep)

    ### some additional functions pulled from IsaacLabSimulator ###
    # TODO: these functions are not batched. They should be, but predicates assume not batched at the moment
    def get_pose(self, obj_name: str, is_relative: bool = False) -> torch.Tensor:
        try:
            obj = self.scene[obj_name]
        except KeyError as exc:
            raise ValueError(f"Object '{obj_name}' not found in the simulator.") from exc

        # isaac6: XFormPrim is in the deprecated isaacsim.core.prims extension (enabled in
        # launch_app); import lazily so base_env import doesn't require the extension.
        from isaacsim.core.prims.impl.xform_prim import XFormPrim

        if not isinstance(obj, XFormPrim):
            # Newton root_pose_w is a ProxyArray; .torch yields a real (num_envs, 7) tensor.
            pose = obj.data.root_pose_w.torch.clone()
            if is_relative:
                pose[:, :3] -= self.scene.env_origins
            return pose
        else:
            # NOTE: Is there a better way to access pose data without having to add a new get_pose function...?
            # why do some assets only have pose data stored like this? this makes it not possible for an object oriented way to access some data
            pos = obj.get_local_poses()[0]
            if not is_relative:
                pos += self.scene.env_origins
            quat = obj.get_local_poses()[1]
            pose = torch.cat([pos, quat], dim=-1)
            return pose

    def get_state_dict(
        self, env_ids: Sequence[int] | None = None, is_relative: bool = False
    ) -> dict:
        if env_ids is None:
            env_ids = self.scene._ALL_INDICES

        state = dict()
        # articulations
        state["articulation"] = dict()
        for asset_name, articulation in self.scene.articulations.items():
            asset_state = dict()
            asset_state["root_pose"] = articulation.data.root_pose_w.torch[env_ids].clone()
            if is_relative:
                asset_state["root_pose"][:, :3] -= self.scene.env_origins[env_ids]
            asset_state["root_velocity"] = articulation.data.root_vel_w.torch[env_ids].clone()
            asset_state["joint_position"] = articulation.data.joint_pos.torch[env_ids].clone()
            asset_state["joint_velocity"] = articulation.data.joint_vel.torch[env_ids].clone()
            asset_state["joint_position_target"] = (
                articulation.actuators.target_command.position.torch[env_ids].clone()
            )
            if articulation is self.robot.articulation:
                asset_state["joint_position_target_history"] = self._ctrl_target_hist[
                    env_ids
                ].clone()
            state["articulation"][asset_name] = asset_state

        # rigid objects
        state["rigid_object"] = dict()
        for asset_name, rigid_object in self.scene.rigid_objects.items():
            asset_state = dict()
            asset_state["root_pose"] = rigid_object.data.root_pose_w.torch[env_ids].clone()
            if is_relative:
                asset_state["root_pose"][:, :3] -= self.scene.env_origins[env_ids]
            asset_state["root_velocity"] = rigid_object.data.root_vel_w.torch[env_ids].clone()
            state["rigid_object"][asset_name] = asset_state

        state["setup_dr_values"] = {
            "size": self._get_dr_size(env_ids),
        }
        state["episodic_dr_values"] = {
            "rigid_body_material": self._get_dr_rigid_body_material(env_ids),
            "rigid_body_mass": self._get_dr_rigid_body_mass(env_ids),
            "rigid_body_com": self._get_dr_rigid_body_com(env_ids),
            "link_mass": self._get_dr_link_mass(env_ids),
            "pd_gains": self._get_dr_pd_gains(env_ids),
            "ctrl_delay": self._get_dr_ctrl_delay(env_ids),
            "actuation_offset": self._get_dr_actuation_offset(env_ids),
            "rfi_lim_scale": self._get_dr_rfi_lim_scale(env_ids),
        }

        # Virtual-target controllers (use_target=True) maintain an internal joint
        # target (``controller._target``) that is not captured by the articulation
        # joint state, so snapshot it explicitly for exact restore (see set_state_dict).
        state["controller_target"] = {
            name: controller._target[env_ids].clone()
            for name, controller in self.robot.controller.items()
            if getattr(controller.cfg, "use_target", False)
        }

        return state

    def set_state_dict(
        self,
        state_dict: dict[str, Any],
        env_ids: Sequence[int] | None = None,
        is_relative: bool = False,
        update_sim: bool = True,
        replicate_control_history: bool = True,
    ) -> None:
        if env_ids is None:
            env_ids = self.scene._ALL_INDICES

        # NOTE: setup cannot be altered, but should be asserted to prevent mismatch issues
        setup_dr_values = state_dict["setup_dr_values"]
        self._assert_dr_size(env_ids, setup_dr_values["size"])

        # articulations
        for asset_name, articulation in self.scene.articulations.items():
            asset_state = state_dict["articulation"][asset_name]
            # root state
            root_pose = asset_state["root_pose"].clone()
            if is_relative:
                root_pose[:, :3] += self.scene.env_origins[env_ids]
            root_velocity = asset_state["root_velocity"].clone()
            articulation.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
            articulation.write_root_velocity_to_sim_index(
                root_velocity=root_velocity, env_ids=env_ids
            )
            # joint state
            joint_position = asset_state["joint_position"].clone()
            joint_velocity = asset_state["joint_velocity"].clone()
            if articulation is self.robot.articulation:
                gripper_joint_ids = {
                    joint_id
                    for joint_id, joint_name in enumerate(articulation.joint_names)
                    if "finger" in joint_name.lower() or "knuckle" in joint_name.lower()
                }
                gripper_controller = self.robot.controller.get("gripper")
                if gripper_controller is not None:
                    # isaac6 binary (gripper) actions materialize ``_joint_ids`` as a raw warp
                    # array (``joint_ids.warp``), which does not support python iteration; convert
                    # to torch to recover the joint-id ints.
                    gripper_joint_ids.update(
                        int(joint_id) for joint_id in wp.to_torch(gripper_controller._joint_ids)
                    )
                if gripper_joint_ids:
                    joint_velocity[:, sorted(gripper_joint_ids)] = 0.0
            articulation.write_joint_state_to_sim_index(
                position=joint_position, velocity=joint_velocity, env_ids=env_ids
            )
            joint_position_target = asset_state.get("joint_position_target", joint_position).clone()
            if articulation is self.robot.articulation and not replicate_control_history:
                joint_position_target = joint_position
            articulation.set_joint_position_target_index(
                target=joint_position_target, env_ids=env_ids
            )
            articulation.set_joint_velocity_target_index(target=joint_velocity, env_ids=env_ids)
            if articulation is self.robot.articulation:
                # replicate_control_history is useful for exact replay, but bad for e.g. state reset training methods
                if replicate_control_history:
                    history = asset_state["joint_position_target_history"].to(self.device)
                    if history.shape[1:] != self._ctrl_target_hist.shape[1:]:
                        raise ValueError(
                            "joint_position_target_history shape mismatch: state dict "
                            f"{tuple(history.shape[1:])} vs env {tuple(self._ctrl_target_hist.shape[1:])}"
                        )
                    self._ctrl_target_hist[env_ids] = history
                else:
                    self._reset_ctrl_target_hist(env_ids)

        # Restore virtual-target controller state (counterpart to get_state_dict). When the
        # stored target is missing (legacy state dicts), fall back to the restored joint
        # positions so the controller resumes from the current robot pose rather than a stale
        # target from a previous episode.
        controller_target = state_dict.get("controller_target", {})
        robot_joint_position = None
        for asset_name, articulation in self.scene.articulations.items():
            if articulation is self.robot.articulation:
                robot_joint_position = state_dict["articulation"][asset_name]["joint_position"]
                break
        for name, controller in self.robot.controller.items():
            if not getattr(controller.cfg, "use_target", False):
                continue
            stored = controller_target.get(name)
            if stored is None and robot_joint_position is not None:
                stored = robot_joint_position[:, controller._joint_ids]
            if stored is not None:
                controller._target[env_ids] = stored.to(self.device).clone()

        # rigid objects
        for asset_name, rigid_object in self.scene.rigid_objects.items():
            asset_state = state_dict["rigid_object"][asset_name]
            root_pose = asset_state["root_pose"].clone()
            if is_relative:
                root_pose[:, :3] += self.scene.env_origins[env_ids]
            root_velocity = asset_state["root_velocity"].clone()
            rigid_object.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
            rigid_object.write_root_velocity_to_sim_index(
                root_velocity=root_velocity, env_ids=env_ids
            )

        episodic_dr_values = state_dict["episodic_dr_values"]
        self._set_dr_rigid_body_material(env_ids, episodic_dr_values["rigid_body_material"])
        self._set_dr_rigid_body_mass(env_ids, episodic_dr_values["rigid_body_mass"])
        self._set_dr_rigid_body_com(env_ids, episodic_dr_values["rigid_body_com"])
        self._set_dr_link_mass(env_ids, episodic_dr_values["link_mass"])
        self._set_dr_pd_gains(env_ids, episodic_dr_values["pd_gains"])

        self._set_dr_ctrl_delay(env_ids, episodic_dr_values["ctrl_delay"])
        self._set_dr_actuation_offset(env_ids, episodic_dr_values["actuation_offset"])
        self._set_dr_rfi_lim_scale(env_ids, episodic_dr_values["rfi_lim_scale"])

        # Keep this as a lightweight simulator-state setter. For a full reset,
        # including episode bookkeeping and optional domain randomization, use
        # reset(options={"reset_to_states": ...}).

        if update_sim:
            # update articulation kinematics
            self.scene.write_data_to_sim()
            self.sim.forward()

            # # TODO: see if updating these (and maybe computing intermediate values) is important for datagen (and cannot be updated to use e.g. reset)
            # # NOTE: ; used in reset(), but it's assumed we would reset() or step() before generating obs
            # # if sensors are added to the scene, make sure we render to reflect changes in reset
            # if self.sim.has_rtx_sensors() and self.cfg.num_rerenders_on_reset > 0:
            #     for _ in range(self.cfg.num_rerenders_on_reset):
            #         self.sim.render()
            # if self.cfg.wait_for_textures and self.sim.has_rtx_sensors():
            #     while SimulationManager.assets_loading():
            #         self.sim.render()
            # # NOTE: not used in reset(), not sure if needed
            # # update all sensor data
            # for sensor in self.scene.sensors.values():
            #     sensor._update_buffers_impl(env_ids)
            # # include compute intermediate goals?

    def _get_obs_robot(self) -> dict:
        return {
            "joint_pos_arm": self.joint_pos[:, self.kinematics.joint_ids],
            "joint_pos_gripper": self.joint_pos[:, self._gripper_single_joint_ids],
            #
            "joint_target_action_arm": self.joint_target_actions[:, self.kinematics.joint_ids],
            "joint_target_action_gripper": self.joint_target_actions[
                :, self._gripper_single_joint_ids
            ],
            #
            "joint_vel_arm": self.joint_vel[:, self.kinematics.joint_ids],
            "joint_vel_gripper": self.joint_vel[:, self._gripper_single_joint_ids],
        }

    def _get_obs_extra(self) -> dict:
        """Retrieve extra observations from the environment. Usually this is ground truth data like object poses."""
        return dict()

    def _get_obs_goal(self) -> dict:
        """Retrieve goal related observations from the environment."""
        return dict()

    def _get_obs_privileged(self) -> dict:
        """Retrieve task parameters that policies may select as privileged observations."""
        return dict()

    def _get_observations(self) -> dict:
        observations = {
            "agent": self._get_obs_robot(),
            "state": self._get_obs_extra(),
            "goal": self._get_obs_goal(),
            "privileged": self._get_obs_privileged(),
        }

        # auto make noisy obs from obs noise cfg
        keyflat_obs = tensordict.TensorDict(observations).flatten_keys(".").to_dict()
        for okey, okey_noisy_cfg in self.obs_cfg.noise_scales.items():
            assert okey in keyflat_obs, (
                f"key {okey} in cfg.obs.noise_scales, but not in (keyflat) obs"
            )
            og_obs = keyflat_obs[okey]
            if okey_noisy_cfg.applicator == "add":
                noisy_obs = og_obs + torch.empty_like(og_obs).uniform_(*okey_noisy_cfg.range)
            elif okey_noisy_cfg.applicator == "mul":
                noisy_obs = og_obs * torch.empty_like(og_obs).uniform_(*okey_noisy_cfg.range)
            else:
                raise NotImplementedError(f"{okey_noisy_cfg.applicator=} not supported")
            keyflat_obs[okey + "_noisy"] = noisy_obs
        observations = tensordict.TensorDict(keyflat_obs).unflatten_keys(".").to_dict()

        if self._include_rgb_in_obs:
            observations["images"] = dict()
            for k, v in self.cameras.items():
                rgb = v.data.output["rgb"]
                observations["images"][k] = {"rgb": getattr(rgb, "torch", rgb)}  # ProxyArray -> tensor
        return observations

    def _get_rewards(self) -> torch.Tensor:
        return self.reset_terminated.float()

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length
        return torch.zeros_like(time_out), time_out

    def evaluate(self) -> dict:
        """
        Evaluate the current state of the environment. Should return a dictionary of various metrics. For compatability with data generation / planning code
        this should not use any objects in the scene and should rely on values generated by ``self._compute_goals`` and ``self._compute_intermediate_values`` functions.

        There are two reserved keys, "success" and "fail". Success indicates the state is a successful one, and fail indicates the
        state is a failure and generally irrecoverable.

        Subclasses should call ``super().evaluate()`` and merge their own
        stats into the returned dict.
        """
        result: dict = {}
        return result

    ### Reset functions ###
    def _prepare_episode_reset(self, env_ids: Sequence[int]):
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.prev_prev_actions[env_ids] = 0.0
        if self.cfg.record_metrics:
            self._returns[env_ids] = 0.0
            self._success_once[env_ids] = False
            self._success_streak[env_ids] = 0
            self._fail_once[env_ids] = False
            self._first_success_step[env_ids] = -1

    def _refresh_table_frame(self, env_ids: Sequence[int]):
        from toyblocks.utils import obs_utils

        table = self.scene.rigid_objects["workspace_table"]
        table_pos = table.data.root_pos_w.torch[env_ids] - self.scene.env_origins[env_ids]
        table_top_offset = torch.zeros(len(env_ids), 3, device=self.device)
        table_top_offset[:, 2] = obs_utils.get_bounding_box(table)[env_ids, 1, 2]
        table_quat = table.data.root_quat_w.torch[env_ids]
        # TODO: fix the usd so this patch is not necessary. The sim2real table.usda is
        # authored long-side along X and placed with a -90 deg yaw in scene.json, so its frame
        # is yawed relative to the droid_with_box_table one. Undo that yaw so table_quat means
        # the same thing (identity + tilt) across presets.
        if self.cfg.scene_preset_id == "sim2real":
            table_init_rot = torch.tensor(
                table.cfg.init_state.rot, device=self.device, dtype=torch.float32
            )
            table_quat = quat_mul(
                table_quat, quat_inv(table_init_rot).unsqueeze(0).expand(len(env_ids), -1)
            )
        self.table_quat[env_ids] = table_quat
        self.table_top_pos[env_ids] = table_pos + quat_apply(
            self.table_quat[env_ids], table_top_offset
        )

    def _reset_episode_buffers(self, env_ids: Sequence[int]):
        pass

    def _reset_ctrl_target_hist(self, env_ids: Sequence[int]):
        # after the controller resets, so every queued target is the one the robot already holds
        self._ctrl_target_hist[env_ids] = (
            self.robot.articulation.actuators.target_command.position.torch[env_ids].unsqueeze(1)
        )

    def _apply_moving_start(self, env_ids: Sequence[int]) -> None:
        """Start a ``moving_start_prob`` share of ``env_ids`` with the arm in motion.

        Runs after the controllers reset and the episodic gain randomization, so the PD gains
        are this episode's. Each chosen env gets arm joint velocities ``qd`` and a PD target
        leading the joint positions by ``(M qdd + kd qd) / kp``: the torque that holds the
        sampled acceleration ``qdd`` against the damping, i.e. vecgen's plan feed-forward. The
        arm controller's virtual target takes the same value, so the policy's relative actions
        continue from it. ``M`` is evaluated at the reset joint positions (Newton refreshes the
        stale kinematics before ``eval_mass_matrix``).
        """
        cfg = self.init_cfg
        if cfg.moving_start_prob <= 0.0 or len(env_ids) == 0:
            return
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        ids = ids[torch.rand(len(ids), device=self.device) < cfg.moving_start_prob]
        if ids.numel() == 0:
            return
        art = self.robot.articulation
        arm = torch.as_tensor(self.kinematics.joint_ids, dtype=torch.long, device=self.device)
        b, n = int(ids.numel()), int(arm.numel())
        qd = torch.empty(b, n, device=self.device).uniform_(
            -cfg.moving_start_joint_vel, cfg.moving_start_joint_vel
        )
        qdd = torch.empty(b, n, device=self.device).uniform_(
            -cfg.moving_start_joint_acc, cfg.moving_start_joint_acc
        )
        joint_pos = art.data.joint_pos.torch[ids].clone()
        joint_vel = art.data.joint_vel.torch[ids].clone()
        joint_vel[:, arm] = qd
        art.write_joint_state_to_sim_index(position=joint_pos, velocity=joint_vel, env_ids=ids)
        mass = art.data.mass_matrix.torch[ids].index_select(1, arm).index_select(2, arm)
        kp = art.data.joint_stiffness.torch[ids][:, arm].clamp_min(1e-6)
        kd = art.data.joint_damping.torch[ids][:, arm]
        lead = (torch.bmm(mass, qdd.unsqueeze(-1)).squeeze(-1) + kd * qd) / kp
        limits = art.data.soft_joint_pos_limits.torch[ids][:, arm]
        target = torch.clamp(joint_pos[:, arm] + lead, min=limits[..., 0], max=limits[..., 1])
        arm_ctrl = self.robot.controller.get("arm")
        if arm_ctrl is not None and hasattr(arm_ctrl, "_target"):
            arm_ctrl._target[ids] = target
        art.actuators.target_command.set_position_index(value=target, joint_ids=arm, env_ids=ids)

    def _reset_initialization(self, env_ids: Sequence[int]):
        b = len(env_ids)

        # reset robot state
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel.torch[env_ids].clone()
        default_root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        default_root_pose[:, :3] += self.scene.env_origins[env_ids]

        arm_joint_ids = self.kinematics.joint_ids
        n_arm_joints = self.kinematics.n_joints
        if self.init_cfg.robot_init_qpos_noise > 0:
            joint_pos[:, arm_joint_ids] += torch.empty(
                b, n_arm_joints, device=self.device
            ).uniform_(
                -self.init_cfg.robot_init_qpos_noise,
                self.init_cfg.robot_init_qpos_noise,
            )
        if self.init_cfg.randomize_init_joint_vel > 0:
            joint_vel[:, arm_joint_ids] += torch.empty(
                b, n_arm_joints, device=self.device
            ).uniform_(
                -self.init_cfg.randomize_init_joint_vel,
                self.init_cfg.randomize_init_joint_vel,
            )

        # Start the passive robotiq joints at finger_joint's angle so the mimic coupling doesn't
        # snap on the first step (kicks panda_joint7, dips finger_joint). Targets keep the default
        # (unactuated joints; leaves the joint_target_action obs unchanged).
        joint_pos_target = joint_pos.clone()
        joint_pos[:, self._gripper_mimic_joint_ids] = joint_pos[:, self._gripper_single_joint_ids]

        self.joint_pos[env_ids] = joint_pos
        self.joint_vel[env_ids] = joint_vel

        self.robot.articulation.write_root_pose_to_sim_index(
            root_pose=default_root_pose, env_ids=env_ids
        )
        self.robot.articulation.write_root_velocity_to_sim_index(
            root_velocity=self.robot.data.default_root_vel.torch[env_ids], env_ids=env_ids
        )
        self.robot.articulation.write_joint_state_to_sim_index(
            position=joint_pos, velocity=joint_vel, env_ids=env_ids
        )
        self.robot.articulation.set_joint_position_target_index(
            target=joint_pos_target, env_ids=env_ids
        )
        self.robot.articulation.set_joint_velocity_target_index(target=joint_vel, env_ids=env_ids)

        # table height + tilt (pitch/roll, no yaw) randomization, if enabled
        table_dz = torch.zeros(b, device=self.device)
        # NOTE: looks like sim2real scene preset rotates table by default
        table_quat = (
            torch.tensor(
                self.scene.rigid_objects["workspace_table"].cfg.init_state.rot,
                device=self.device,
                dtype=torch.float32,
            )
            .unsqueeze(0)
            .expand(b, -1)
            .clone()
        )
        if self.init_cfg.randomize_table_height or self.init_cfg.randomize_table_orientation:
            table_default_local = (
                torch.tensor(
                    self.scene.rigid_objects["workspace_table"].cfg.init_state.pos,
                    device=self.device,
                    dtype=torch.float32,
                )
                .unsqueeze(0)
                .expand(b, -1)
                .clone()
            )
            table_pos_w = self.scene.env_origins[env_ids] + table_default_local
            if self.init_cfg.randomize_table_height:
                table_dz = torch.empty(b, device=self.device).uniform_(
                    -self.init_cfg.table_height_range,
                    self.init_cfg.table_height_range,
                )
                table_pos_w[:, 2] += table_dz
            if self.init_cfg.randomize_table_orientation:
                table_roll = torch.empty(b, device=self.device).uniform_(
                    -self.init_cfg.table_roll_range,
                    self.init_cfg.table_roll_range,
                )
                table_pitch = torch.empty(b, device=self.device).uniform_(
                    -self.init_cfg.table_pitch_range,
                    self.init_cfg.table_pitch_range,
                )
                table_yaw = torch.zeros(b, device=self.device)
                table_quat = quat_mul(
                    quat_from_euler_xyz(table_roll, table_pitch, table_yaw), table_quat
                )
            table_pose_w = torch.cat([table_pos_w, table_quat], dim=-1)
            self.scene.rigid_objects["workspace_table"].write_root_pose_to_sim_index(
                root_pose=table_pose_w, env_ids=env_ids
            )
        self._refresh_table_frame(env_ids)

    def _episodic_domain_randomization(self, env_ids: Sequence[int]):
        self._set_dr_rigid_body_material(env_ids)
        self._set_dr_rigid_body_mass(env_ids)
        self._set_dr_rigid_body_com(env_ids)
        self._set_dr_link_mass(env_ids)
        self._set_dr_pd_gains(env_ids)
        self._set_dr_ctrl_delay(env_ids)
        self._set_dr_actuation_offset(env_ids)
        self._set_dr_rfi_lim_scale(env_ids)

    ### SETUP DR get/assert ###

    def _get_dr_size(self, env_ids: Sequence[int]) -> dict[str, torch.Tensor]:
        from toyblocks.utils import obs_utils

        sizes: dict[str, torch.Tensor] = dict()
        for asset_name, asset in self.scene.rigid_objects.items():
            bbox = obs_utils.get_bounding_box(asset)
            sizes[asset_name] = (bbox[:, 1] - bbox[:, 0])[env_ids]
        return sizes

    def _assert_dr_size(self, env_ids: Sequence[int], values: dict[str, torch.Tensor]) -> None:
        self._assert_dr_values("size", env_ids, self._get_dr_size(env_ids), values, atol=1e-5)

    def _assert_dr_values(
        self,
        value_name: str,
        env_ids: Sequence[int],
        expected: dict[str, torch.Tensor],
        values: dict[str, torch.Tensor],
        atol: float,
    ) -> None:
        missing = sorted(set(expected) - set(values))
        extra = sorted(set(values) - set(expected))
        if missing or extra:
            raise ValueError(
                f"setup DR '{value_name}' asset mismatch: absent from the state dict {missing}, "
                f"absent from the scene {extra}"
            )
        env_id_list = [int(i) for i in env_ids]
        for asset_name, expected_value in expected.items():
            value = values[asset_name]
            if value.shape != expected_value.shape:
                raise ValueError(
                    f"setup DR '{value_name}' shape mismatch for '{asset_name}': state dict "
                    f"{tuple(value.shape)} vs scene {tuple(expected_value.shape)}"
                )
            diff = (value - expected_value).abs()
            bad_rows = (diff.reshape(diff.shape[0], -1).amax(dim=1) > atol).nonzero().flatten()[:8]
            if bad_rows.numel() == 0:
                continue
            raise ValueError(
                f"setup DR '{value_name}' mismatch for '{asset_name}' in envs "
                f"{[env_id_list[i] for i in bad_rows.tolist()]} (first {bad_rows.numel()} shown): "
                f"state dict {value[bad_rows].tolist()} vs scene {expected_value[bad_rows].tolist()}"
            )

    ### EPISODIC DR get/set ###

    def _get_dr_rigid_body_material(
        self, env_ids: Sequence[int]
    ) -> dict[str, dict[str, torch.Tensor]]:
        # physx material views live on cpu
        env_ids = env_ids if self._is_newton else env_ids.cpu()
        materials: dict[str, dict[str, torch.Tensor]] = dict()
        for asset_name, (asset, _, _, shape_ids, _) in self._material_randomization_objects.items():
            # one shape stands in for all targeted shapes, which is what the setter broadcasts back
            rep_shape = 0 if shape_ids is None else int(shape_ids[0])
            if self._is_newton:
                model = self.sim.physics_manager.get_model()
                mu = wp.to_torch(asset.root_view.get_attribute("shape_material_mu", model))[:, 0]
                restitution = wp.to_torch(
                    asset.root_view.get_attribute("shape_material_restitution", model)
                )[:, 0]
                # newton has one friction coefficient, set from the static draw
                materials[asset_name] = {
                    "static_friction": mu[env_ids, rep_shape],
                    "restitution": restitution[env_ids, rep_shape],
                }
                continue
            props = wp.to_torch(asset.root_view.get_material_properties())[env_ids, rep_shape].to(
                self.device
            )
            materials[asset_name] = {
                "static_friction": props[:, 0],
                "dynamic_friction": props[:, 1],
                "restitution": props[:, 2],
            }
        return materials

    def _set_dr_rigid_body_material(
        self,
        env_ids: Sequence[int],
        values: dict[str, dict[str, torch.Tensor]] | None = None,
    ) -> None:
        # physx material views live on cpu
        env_ids = env_ids if self._is_newton else env_ids.cpu()
        draws: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # one draw per "a+b" group
        for asset_name, (
            asset,
            friction_ranges,
            restitution_range,
            shape_ids,
            group,
        ) in self._material_randomization_objects.items():
            asset_values = None if values is None else values.get(asset_name)
            randomize_friction = self.dr_cfg.randomize_friction and friction_ranges is not None
            randomize_restitution = (
                self.dr_cfg.randomize_restitution and restitution_range is not None
            )
            if values is None:
                if not (randomize_friction or randomize_restitution):
                    continue
            elif asset_values is None:
                continue

            if self._is_newton:
                model = self.sim.physics_manager.get_model()
                mu = wp.to_torch(asset.root_view.get_attribute("shape_material_mu", model))
                restitution = wp.to_torch(
                    asset.root_view.get_attribute("shape_material_restitution", model)
                )
                # same (static, dynamic, restitution) layout as physx; dynamic is unused
                materials = torch.stack((mu[:, 0], mu[:, 0], restitution[:, 0]), dim=-1)
            else:
                materials = wp.to_torch(asset.root_view.get_material_properties()).clone()
            rep_shape = 0 if shape_ids is None else int(shape_ids[0])
            samples = materials[env_ids, rep_shape].clone()
            if asset_values is None:
                if randomize_friction and group in draws:
                    samples[:, 0], samples[:, 1] = draws[group]
                elif randomize_friction:
                    static_range, dynamic_mult_range = friction_ranges
                    samples[:, 0].uniform_(*static_range)
                    if not self._is_newton:
                        samples[:, 1] = samples[:, 0] * torch.empty_like(samples[:, 0]).uniform_(
                            *dynamic_mult_range
                        )
                    if group is not None:
                        draws[group] = (samples[:, 0].clone(), samples[:, 1].clone())
                if randomize_restitution:
                    samples[:, 2].uniform_(*restitution_range)
            else:
                # already clamped when sampled, so applied values are written verbatim
                for col, key in enumerate(("static_friction", "dynamic_friction", "restitution")):
                    if key in asset_values:
                        samples[:, col] = asset_values[key].to(samples.device)

            if shape_ids is None:
                materials[env_ids] = samples.unsqueeze(1).expand(-1, materials.shape[1], -1)
            else:
                materials[env_ids.unsqueeze(1), shape_ids.unsqueeze(0)] = samples.unsqueeze(
                    1
                ).expand(-1, len(shape_ids), -1)
            if self._is_newton:
                mu[:, 0] = materials[..., 0]
                restitution[:, 0] = materials[..., 2]
                asset.root_view.set_attribute("shape_material_mu", model, wp.from_torch(mu))
                asset.root_view.set_attribute(
                    "shape_material_restitution", model, wp.from_torch(restitution)
                )
                self.sim.physics_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
                continue
            asset.root_view.set_material_properties(
                wp.from_torch(materials), wp.from_torch(env_ids.to(torch.int32))
            )

    def _get_dr_rigid_body_mass(self, env_ids: Sequence[int]) -> dict[str, dict[str, torch.Tensor]]:
        masses: dict[str, dict[str, torch.Tensor]] = dict()
        for asset_name, (asset, density_range, _, _) in self._mass_randomization_objects.items():
            if density_range is None:
                continue
            masses[asset_name] = {
                "mass": asset.data.body_mass.torch[env_ids].clone(),
                "inertia": asset.data.body_inertia.torch[env_ids].clone(),
            }
        return masses

    def _set_dr_rigid_body_mass(
        self,
        env_ids: Sequence[int],
        values: dict[str, dict[str, torch.Tensor]] | None = None,
    ) -> None:
        draws: dict[str, torch.Tensor] = {}  # one draw per "a+b" group
        for asset_name, (
            asset,
            density_range,
            _,
            group,
        ) in self._mass_randomization_objects.items():
            if density_range is None:
                continue
            if values is None:
                if not self.dr_cfg.randomize_density:
                    continue
                if group not in draws:
                    draws[group] = torch.empty(len(env_ids), device=self.device).uniform_(
                        *density_range
                    )
                volume = self._get_dr_size(env_ids)[asset_name].prod(dim=-1)
                masses = (draws[group] * volume).unsqueeze(-1)
                # uniform density: inertia scales with mass
                inertias = self._nominal_inertia[asset_name][env_ids] * (
                    masses / self._nominal_mass[asset_name][env_ids]
                ).unsqueeze(-1)
            elif asset_name in values:
                masses, inertias = values[asset_name]["mass"], values[asset_name]["inertia"]
            else:
                continue
            asset.set_masses_index(masses=masses, env_ids=env_ids)
            asset.set_inertias_index(inertias=inertias, env_ids=env_ids)

    def _get_dr_rigid_body_com(self, env_ids: Sequence[int]) -> dict[str, torch.Tensor]:
        coms: dict[str, torch.Tensor] = dict()
        for asset_name, (asset, _, com_range, _) in self._mass_randomization_objects.items():
            if com_range is None:
                continue
            coms[asset_name] = asset.data.body_com_pose_b.torch[env_ids, 0, :3].clone()
        return coms

    def _set_dr_rigid_body_com(
        self, env_ids: Sequence[int], values: dict[str, torch.Tensor] | None = None
    ) -> None:
        for asset_name, (asset, _, com_range, _) in self._mass_randomization_objects.items():
            if com_range is None:
                continue
            # PhysX takes the full COM pose (pos + quat); Newton also accepts it
            coms = asset.data.body_com_pose_b.torch[env_ids].clone()
            if values is None:
                if not self.dr_cfg.randomize_com:
                    continue
                coms[:, 0, :3] = self._nominal_com[asset_name][env_ids] + torch.empty(
                    len(env_ids), 3, device=self.device
                ).uniform_(-com_range, com_range)
            elif asset_name in values:
                coms[:, 0, :3] = values[asset_name]
            else:
                continue
            asset.set_coms_index(coms=coms, env_ids=env_ids)

    def _get_dr_link_mass(self, env_ids: Sequence[int]) -> dict[str, torch.Tensor]:
        robot = self.robot.articulation
        return {
            "mass": robot.data.body_mass.torch[env_ids].clone(),
            "inertia": robot.data.body_inertia.torch[env_ids].clone(),
        }

    def _set_dr_link_mass(
        self, env_ids: Sequence[int], values: dict[str, torch.Tensor] | None = None
    ) -> None:
        robot = self.robot.articulation
        if values is None:
            if not self.dr_cfg.randomize_link_mass:
                return
            # per-link mass scale of the nominal mass, inertia scales with it
            mass_scales = torch.empty_like(self._nominal_mass["robot"][env_ids]).uniform_(
                *self.dr_cfg.link_mass_range
            )
            masses = self._nominal_mass["robot"][env_ids] * mass_scales
            inertias = self._nominal_inertia["robot"][env_ids] * mass_scales.unsqueeze(-1)
        else:
            masses, inertias = values["mass"], values["inertia"]
        robot.set_masses_index(masses=masses, env_ids=env_ids)
        robot.set_inertias_index(inertias=inertias, env_ids=env_ids)

    def _get_dr_pd_gains(self, env_ids: Sequence[int]) -> torch.Tensor:
        robot = self.robot.articulation
        return torch.stack(
            [robot.data.joint_stiffness.torch[env_ids], robot.data.joint_damping.torch[env_ids]],
            dim=1,
        )

    def _set_dr_pd_gains(self, env_ids: Sequence[int], values: torch.Tensor | None = None) -> None:
        robot = self.robot.articulation
        if values is None:
            if not self.dr_cfg.randomize_pd_gains:
                return
            lo, hi = self.dr_cfg.pd_gain_scale_range
            n = len(env_ids)
            # scale the default gains, not the current ones, so repeated resets do not compound
            stiffness = robot.data.default_joint_stiffness.torch[env_ids] * torch.empty(
                n, robot.num_joints, device=self.device
            ).uniform_(lo, hi)
            damping = robot.data.default_joint_damping.torch[env_ids] * torch.empty(
                n, robot.num_joints, device=self.device
            ).uniform_(lo, hi)
        else:
            stiffness = values[:, 0]
            damping = values[:, 1]
        robot.write_joint_stiffness_to_sim_index(stiffness=stiffness, env_ids=env_ids)
        robot.write_joint_damping_to_sim_index(damping=damping, env_ids=env_ids)

    def _get_dr_ctrl_delay(self, env_ids: Sequence[int]) -> torch.Tensor:
        return self._ctrl_delay_steps[env_ids].clone()

    def _set_dr_ctrl_delay(
        self, env_ids: Sequence[int], values: torch.Tensor | None = None
    ) -> None:
        hist_len = self._ctrl_target_hist.shape[1]
        if values is None:
            lo, hi = (
                self.dr_cfg.ctrl_delay_step_range if self.dr_cfg.randomize_ctrl_delay else (0, 0)
            )
            self._ctrl_delay_steps[env_ids] = torch.randint(
                lo, hi + 1, (len(env_ids),), device=self.device
            )
        else:
            steps = values.to(self.device)
            if (steps >= hist_len).any():
                raise ValueError(
                    f"ctrl delay steps {steps.tolist()} exceed the env's ctrl_delay_step_range "
                    f"max {hist_len - 1}"
                )
            self._ctrl_delay_steps[env_ids] = steps

    def _get_dr_actuation_offset(self, env_ids: Sequence[int]) -> torch.Tensor:
        return self._actuation_offset[env_ids].clone()

    def _set_dr_actuation_offset(
        self, env_ids: Sequence[int], values: torch.Tensor | None = None
    ) -> None:
        if values is None:
            lo, hi = (
                self.dr_cfg.actuation_offset_range
                if self.dr_cfg.randomize_actuation_offset
                else (0.0, 0.0)
            )
            limits = self._dr_effort_limits[env_ids]
            values = torch.empty_like(limits).uniform_(lo, hi) * limits
        self._actuation_offset[env_ids] = values.to(self.device)

    def _get_dr_rfi_lim_scale(self, env_ids: Sequence[int]) -> torch.Tensor:
        return self._rfi_lim_scale[env_ids].clone()

    def _set_dr_rfi_lim_scale(
        self, env_ids: Sequence[int], values: torch.Tensor | None = None
    ) -> None:
        if values is None:
            lo, hi = self.dr_cfg.rfi_lim_range if self.dr_cfg.randomize_rfi_lim else (1.0, 1.0)
            values = torch.empty_like(self._rfi_lim_scale[env_ids]).uniform_(lo, hi)
        self._rfi_lim_scale[env_ids] = values.to(self.device)

    def _reset_idx(
        self,
        env_ids: Sequence[int],
        options: dict[str, Any] | None = None,
    ):
        super()._reset_idx(env_ids)
        self._prepare_episode_reset(env_ids)

        reset_to_states_cfg = None if options is None else options.get("reset_to_states", None)
        if reset_to_states_cfg is not None:
            replicate_control_history = reset_to_states_cfg.get("replicate_control_history", True)
            self.set_state_dict(
                reset_to_states_cfg["states"],
                env_ids=env_ids,
                is_relative=reset_to_states_cfg.get("is_relative", True),
                update_sim=False,  # NOTE: update later whenever we reset
                replicate_control_history=replicate_control_history,
            )
            self._refresh_table_frame(env_ids)
            for v in self.robot.controller.values():
                v.reset(env_ids)
            if reset_to_states_cfg.get("sample_dr", False):
                self._episodic_domain_randomization(env_ids)
        else:
            self._reset_initialization(env_ids)
            for v in self.robot.controller.values():
                v.reset(env_ids)
            self._episodic_domain_randomization(env_ids)
            self._apply_moving_start(env_ids)
            self._reset_ctrl_target_hist(env_ids)

        self._reset_episode_buffers(env_ids)

    ### Actuator parameter control ###

    def set_actuator_gains(
        self,
        stiffness: torch.Tensor | None = None,
        damping: torch.Tensor | None = None,
        effort_limits: torch.Tensor | None = None,
        settle_steps: int = 0,
        settle_env_mask: torch.Tensor | None = None,
        settle_joint_ids: Sequence[int] | None = None,
        settle_zero_velocity: bool = True,
    ):
        """Change actuator physics parameters at runtime.

        Writes new gains to the live simulation.  If *settle_steps* > 0, runs
        that many raw sim substeps while holding the current joint position so
        the physics can stabilize under the new gains before the next
        ``env.step()`` call.

        Args:
            stiffness: Joint stiffness tensor, shape ``(num_envs, num_joints)``.
            damping: Joint damping tensor, same shape.
            effort_limits: Joint effort-limit tensor, same shape.
            settle_steps: Number of raw sim substeps to run (holding position)
                after writing the new gains.  0 means no settle period.
            settle_env_mask: Optional boolean tensor of shape ``(num_envs,)``.
                When provided, only the masked environments have their
                position/velocity targets frozen during settle steps;
                other environments keep their existing targets undisturbed.
                When ``None``, all environments are frozen (legacy behavior).
            settle_joint_ids: Joints to freeze while settling; the others keep their active
                targets. ``None`` freezes all joints.
            settle_zero_velocity: Also zero the frozen joints' velocities in the sim. ``False``
                only retargets them to their current position with a zero velocity target,
                leaving residual motion for the new gains to damp out.
        """
        robot = self.robot.articulation
        if stiffness is not None:
            robot.write_joint_stiffness_to_sim_index(stiffness=stiffness)
        if damping is not None:
            robot.write_joint_damping_to_sim_index(damping=damping)
        if effort_limits is not None:
            robot.write_joint_effort_limit_to_sim_index(limits=effort_limits)

        if settle_steps > 0:
            env_ids = None
            if settle_env_mask is not None:
                env_ids = settle_env_mask.nonzero(as_tuple=False).flatten()
                if env_ids.numel() == 0:
                    return
            joint_ids = list(settle_joint_ids) if settle_joint_ids is not None else None
            rows = env_ids if env_ids is not None else slice(None)
            cols = joint_ids if joint_ids is not None else slice(None)
            cur_pos = robot.data.joint_pos.torch[rows][:, cols].clone()
            robot.set_joint_position_target_index(target=cur_pos, joint_ids=joint_ids, env_ids=env_ids)
            robot.set_joint_velocity_target_index(
                target=torch.zeros_like(cur_pos), joint_ids=joint_ids, env_ids=env_ids
            )
            if settle_zero_velocity:
                robot.write_joint_velocity_to_sim_index(
                    velocity=torch.zeros_like(cur_pos), joint_ids=joint_ids, env_ids=env_ids
                )
            robot.write_data_to_sim()
            for _ in range(settle_steps):
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(self.physics_dt)