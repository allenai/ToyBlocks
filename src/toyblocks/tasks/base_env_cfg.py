from dataclasses import MISSING, field
from typing import Literal

import gymnasium as gym
import numpy as np
from isaaclab.envs.common import ViewerCfg
from isaaclab.envs.direct_rl_env_cfg import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg
from isaaclab.sensors.sensor_base_cfg import SensorBaseCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonShapeCfg


@configclass
class BaseEnvInitRandomization:
    ### ROBOT ###
    robot_init_qpos_noise: float = 0.2
    # NOTE: for now, we remove to avoid vel obs in real. maybe add again later
    randomize_init_joint_vel: float = 0.0

    # Moving starts: with this probability an episode starts with the arm already moving, as
    # when vecgen hands a motion plan over to the policy before the plan ends. Arm joint
    # velocities are drawn uniformly from +-moving_start_joint_vel (rad/s) and accelerations
    # from +-moving_start_joint_acc (rad/s^2). The acceleration is realized by leading the PD
    # target by (M qdd + kd qd) / kp, the same target feed-forward vecgen commands along a plan.
    moving_start_prob: float = 0.0
    moving_start_joint_vel: float = 0.0
    moving_start_joint_acc: float = 0.0

    # Number of end-effector IK candidates sampled per env for init 
    # TODO: is this enough?
    ee_ik_candidates: int = 8

    ### ACTORS ###
    randomize_table_height: bool = True
    table_height_range: float = 0.15

    randomize_table_orientation: bool = True
    table_pitch_range: float = np.deg2rad(5.0)
    table_roll_range: float = np.deg2rad(5.0)


@configclass
class DomainRandomization:
    ### ROBOT ###
    randomize_pd_gains: bool = True
    pd_gain_scale_range: tuple[float, float] = (0.5, 1.5)

    randomize_ctrl_delay: bool = False
    ctrl_delay_step_range: tuple[float, float] = (0, 1)

    randomize_link_mass: bool = True
    link_mass_range: tuple[float, float] = (0.8, 1.2)

    randomize_torque_rfi: bool = True
    rfi_lim: float = 0.025
    randomize_rfi_lim: bool = True
    rfi_lim_range: tuple[float, float] = (0.8, 1.2)

    randomize_actuation_offset: bool = True
    actuation_offset_range: tuple[float, float] = (-0.05, 0.05)

    ### ACTORS ###
    randomize_friction: bool = True
    static_friction_ranges: dict[str, tuple[float, float]] = {
        "table+block": (0.38, 0.70),
        "robot::inner_finger$": (0.55, 0.6),
    }
    dynamic_friction_ranges: dict[str, tuple[float, float]] = {
        "table+block": (0.75, 1.0),
        "robot::inner_finger$": (0.75, 1.0),
    }

    randomize_restitution: bool = False
    restitution_ranges: dict[str, tuple[float, float]] = {
        "table": (0.0, 0.0),
        "block": (0.0, 0.0),
    }

    randomize_density: bool = True
    density_ranges: dict[str, tuple[float, float]] = {}

    randomize_com: bool = True
    com_offset_ranges: dict[str, float] = {}

    # NOTE: now this is the only setup DR, rest is episodic
    randomize_block_size: bool = True
    block_size: tuple[float, float, float] = (0.04, 0.04, 0.04)
    block_size_range: tuple[float, float] = (0.03, 0.05)
    block_size_num_buckets: int = 64


# TODO: config overhaul, with this in obs config
@configclass
class ObsConfig:
    @configclass
    class ObsKeyNoiseCfg:
        range: tuple[float, float] = MISSING
        applicator: Literal["add", "mul"] = MISSING

    noise_scales: dict[str, ObsKeyNoiseCfg] = {
        "agent.joint_pos_arm": ObsKeyNoiseCfg(range=(-0.01, 0.01), applicator="add"),
        "agent.joint_pos_gripper": ObsKeyNoiseCfg(range=(-0.01, 0.01), applicator="add"),
        "agent.joint_vel_arm": ObsKeyNoiseCfg(range=(0.5, 1.5), applicator="mul"),
        "agent.joint_vel_gripper": ObsKeyNoiseCfg(range=(0.5, 1.5), applicator="mul"),
    }


# TODO: config overhaul, with this read live into the env
# TODO: maybe this comes from the file with the robot stuff directly. FR3RobotConfig, etc, need to decide when doing config overhaul
@configclass
class RobotConfig:
    robot_id: str | tuple[str] | None = "fr3_robotiq_gripper_softer"
    """The id(s) of the robot(s) to use. Must be one of the pre-defined robot configurations in `toyblocks.robots`. If none, `robot_cfg` should be provided instead.
    The robot_id provided may also add any number of mounted cameras to the environment (e.g. wrist cameras)."""
    control_mode: str | None = "arm_relative_joint_target_gripper_binary"
    """The control mode to use. Must be one of the pre-defined control modes for the given robot. If none, `control_cfgs` should be provided instead."""

    # TODO: more hardcoded robot stuff here
    gripper_close_fraction: float = 0.8
    ee_tip_width: float = 0.022
    # pad end plane of the robotiq 2f-85 closed to 0.8 travel, in the ik body (panda_link7) frame; the TCP sits at 0.2418
    ee_tip_offset: tuple[float, float, float] = (0.0, 0.0, 0.2806)


@configclass
class BaseEnvCfg(DirectRLEnvCfg):
    init_randomization: BaseEnvInitRandomization = BaseEnvInitRandomization()
    domain_randomization: DomainRandomization = DomainRandomization()
    obs: ObsConfig = ObsConfig()
    robot: RobotConfig = RobotConfig()

    # env
    decimation = 4
    episode_length_s = 1.0
    """Duration of each episode in seconds. Equals to (episode_length_s / sim.dt / decimation) in discrete steps."""

    auto_reset: bool = True
    """Whether to automatically reset the environment when the episode is done. If False, the environment will need to be reset manually."""
    ignore_terminations: bool = True
    """Whether termination condition (success/fail) should be ignored when determining if the episode is done."""

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=decimation,
        # newton will (if possible) make all decimation graphable. minimal perf benefit, and messes up rfi dr, so disable it
        use_newton_actuators=False,
        # physics=PhysxCfg(
        #     gpu_max_rigid_patch_count=2**22,
        #     friction_correlation_distance=0.0005,
        #     max_position_iteration_count=192,
        #     max_velocity_iteration_count=1,
        #     friction_offset_threshold=0.01,
        #     bounce_threshold_velocity=0.02,
        # ),
        # implicitfast + 4 substeps: euler at 10 ms explodes, 1 substep leaves the Robotiq mimics unconverged (isaaclab_3_test)
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                integrator="implicitfast", use_mujoco_contacts=False, njmax=1024, # cone="elliptic", impratio=10.0
            ),
            num_substeps=4,
            # MuJoCo solref = (2 / kd, kd / (2 * sqrt(ke))) = (0.01 s, 1.0); the default ke=2500, kd=100 is (0.02 s, 1.0)
            default_shape_cfg=NewtonShapeCfg(ke=1.0e4, kd=200)
        ),
    )

    robot_self_collisions: bool = True
    """Whether to enable collisions between the robot's own links."""

    obs_mode: str = "state"
    """Whether to include RGB camera observations.

    Robot, task, goal, and privileged state dictionaries are always returned.
    Existing values ``"state"``, ``"rgb"``, and ``"rgb+state"`` remain accepted;
    only the presence of ``"rgb"`` changes the raw observation dictionary.
    """
    always_spawn_cameras: bool = False
    """Cameras are spawned only when obs_mode contains any image based modality like "rgb". If this is set to True,
    cameras are spawned regardless of obs_mode."""

    spawn_only_cameras: tuple[str, ...] | None = None
    """If set, spawn only these keys of :attr:`camera_cfgs` and skip the rest.

    Rendering is usually the largest per-step cost, and it scales with the total
    pixels across every spawned camera and env. Runs that only need one view
    (e.g. a preview video) can drop the others instead of paying to render them.
    ``None`` spawns every configured camera."""

    camera_renderer: str | None = None
    """Renderer for every spawned camera: ``None`` keeps each camera config's own
    ``renderer_cfg`` (the Newton Warp rasterizer); ``"isaac_rtx"`` renders them with Isaac
    RTX (Kit / Replicator) instead, matching the RTX look the rendered datasets were made
    with (eval)."""

    rtx_env_spacing: float = 0.0
    """Env spacing [m] with ``camera_renderer="isaac_rtx"`` and per-env RTX scene partitioning
    (Isaac Lab's default), in place of widening the spacing to the cameras' far clip. Each
    camera only sees its own env's partition, Newton simulates each env in its own world, and
    RTX renders cloned envs worse the further they are from env_0 (washed-out glyph decals at
    2 m with 64 envs, broken at 100 m)."""

    rtx_texture_lod_bias: float | None = -16.0
    """``/rtx/textures/lodBias`` for the Isaac RTX cameras (``None`` keeps the renderer default).
    RTX picks too coarse a texture mip level in cloned envs, and the glyph decals' 0.5 alpha
    cutout of a blurred mip draws dark halos or drops strokes; a large negative bias samples the
    full-resolution texture."""

    num_rerenders_on_reset: int = 1
    """avoid stale images when using rtx sensors"""

    scene_preset_id: str | None = "sim2real"
    """The scene preset to use which pre-fills the environment with static assets and cameras (not mounted).
    These are based on typically used reproducible real-world robot workstations/setups.
    Must be one of the pre-defined scene presets in `toyblocks.scenes`.
    If none, user must add objects like the ground plane/table etc., and must add cameras to `camera_cfgs` themselves"""

    # events
    # add isaac lab event configs to perform randomizations

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1, env_spacing=10.0, replicate_physics=True
    )
    viewer: ViewerCfg = ViewerCfg(
        eye=(1.8, 1.2, 1.2),
        lookat=(0.5, -0.2, 0.0),
        origin_type="env",
        env_index=0,
        asset_name="robot",
    )

    # metrics
    record_metrics: bool = True
    """Whether to record standard metrics to infos object. Metrics include return, episode length, reward, success (at end and once), fail (at end and once)

    success/fail at end refer to success/fail at the end of an episode. once refers to success/fail occuring at least once during an episode.s
    """

    # robot_cfg: ArticulationCfg = MISSING
    # """The robot configuration to use. Filled depending on the robot_id property, but can be customized here as well to override robot_id"""
    # control_cfgs: dict[str, JointActionCfg] = MISSING
    # """The control configurations to use. Filled depending on the control_mode property, but can be customized here as well to override control_mode"""
    camera_cfgs: dict[str, SensorBaseCfg] = MISSING
    """The camera configurations to use. Filled depending on the scene_preset_id property, but can be customized here as well to override scene_preset_id"""

    env_slots: tuple[int, ...] = ()
    """Spawn slot (cube scale / randomization profile) of each env, one entry per
    env, for generated block tasks. Empty (default) means round-robin
    ``i % MAX_NON_SIM_STATE_RANDOMIZATIONS``. Queue-driven eval fills it so each
    slot gets envs in proportion to its queued workload."""

    replay_gripper_close_target: float | None = None
    """Override the ``BinaryJointPositionAction`` close target for ``finger_joint``
    (radians); None keeps the robot config's (0.72 for fr3_softer)."""

    frame_transformers: dict[str, FrameTransformerCfg] = MISSING
    """The frame transformations to use. Filled depending on the robot_id property as each robot has pre-defined frame transforms
    (such as end-effector frames). Can otherwise be customized here to override the pre-defined frame transforms."""

    enable_visual_markers: bool = False
    """Whether to enable visual markers for the environment. Used primarily for debugging and visualization."""

    # placeholders, auto-filled upon environment creation
    observation_space: gym.spaces.Box = field(init=False)
    single_observation_space: gym.spaces.Box = field(init=False)
    action_space: gym.spaces.Box = field(init=False)
    single_action_space: gym.spaces.Box = field(init=False)