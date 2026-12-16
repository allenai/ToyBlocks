import math

from isaaclab.utils import configclass

from toyblocks.tasks.base_env_cfg import DomainRandomization, RobotConfig
from toyblocks.tasks.distractor_env_cfg import DistractorEnvCfg, DistractorInitRandomization


@configclass
class FlipInitRandomization(DistractorInitRandomization):
    randomize_block_pose: bool = True
    block_spawn_x_range: tuple[float, float] = (-0.24, 0.24)
    block_spawn_y_range: tuple[float, float] = (-0.3, 0.3)
    block_spawn_yaw_range: tuple[float, float] = (-math.pi, math.pi)
    block_spawn_robot_dist_range: tuple[float, float] = (0.35, 0.75)
    block_candidate_poses: int = 8
    block_reject_max_iters: int = 64

    randomize_goal_pose: bool = True
    goal_xy_offset_min_radius: float = 0.0
    goal_xy_offset_max_radius: float = 0.08
    goal_spawn_x_range: tuple[float, float] = (-0.24, 0.24)
    goal_spawn_y_range: tuple[float, float] = (-0.3, 0.3)


@configclass
class FlipThresholdsCfg:
    # NOTE: regularization thresholds as (fine below, clearly bad, awful)
    #   0,1 used for reward, 2 used for termination condition
    act_mag: tuple[float, float, float] = (0.7, 1.4, 2.1)
    act_rate: tuple[float, float, float] = (0.9, 1.8, 2.7)
    torque: tuple[float, float, float] = (12.0, 20.0, 28.0)
    joint_tracking: tuple[float, float, float] = (0.1, 0.2, 0.3)
    tcp_rate: tuple[float, float, float] = (0.006, 0.012, 0.018)
    tcp_smoothness: tuple[float, float, float] = (0.004, 0.008, 0.012)
    joint_vel_ratio: tuple[float, float, float] = (0.2, 0.4, 0.6)
    joint_acc_ratio: tuple[float, float, float] = (0.8, 1.6, 2.4)
    # gripper-block force; [1] is the excess summed for the ee_excess_force stat
    ee_force: tuple[float, float, float] = (0.1, 5.0, 10.0)

    # NOTE: hand-set joint acc limts
    joint_acc_limits: tuple[float, ...] = (15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0)


@configclass
class FlipTerminationCfg:
    act_mag: bool = False
    act_rate: bool = False
    torque: bool = False
    joint_tracking: bool = False
    tcp_rate: bool = False
    tcp_smoothness: bool = False
    joint_vel_ratio: bool = False
    joint_acc_ratio: bool = False
    ee_force: bool = False


@configclass
class FlipRewardCfg:
    # ((task_coef + reg_coef) * clamp(dense) + success_coef * success) / sum
    task_coef: float = 2.0
    reg_coef: float = 1.5
    success_coef: float = 4.0

    # success: +1 on entry, -exit_scale on exit, +hold per step inside inner_frac of both thresholds
    success_exit_scale: float = 1.2
    success_hold: float = 0.1
    success_inner_frac: float = 0.5

    # progress_rate_kernel (reach, ori): pay beyond the episode's best; band = (below, above) target
    rate_floor: float = 0.1
    rate_regress_scale: float = 1.0
    reach_rate_weight: float = 1.0
    reach_rate_target: float = 0.06  # m/s
    reach_rate_band: tuple[float, float] = (0.02, 0.005)
    reach_rate_fall: float = 0.015
    reach_mark_tol: float = 0.005
    ori_rate_target: float = 3.0  # rad/s; full pay 1-6, zero by 8 (scripted flip falls at 3-8)
    ori_rate_band: tuple[float, float] = (2.0, 3.0)
    ori_rate_fall: float = 2.0
    ori_mark_tol: float = 0.02

    # term weights before / after the orientation is first reached; the task normalizer uses the
    # before weights and the rate / fine weights, the inner weights add on top
    ori_rate_weight: float = 2.0
    ori_rate_weight_oriented: float = 0.2
    pos_rate_weight: float = 0.25
    pos_rate_weight_oriented: float = 3.0

    # progress_kernel (ori_fine, pos_rate, ori_inner, pos_inner); ori terms reuse ori_rate_target/fall
    ori_fine_weight: float = 1.0
    ori_core: float = 0.3
    pos_flip_free_radius: float = 0.02
    pos_rate_target: float = 0.06  # m/s
    pos_rate_fall: float = 0.03
    ori_inner_weight: float = 2.0
    pos_inner_weight: float = 0.5

    # regularization term weights, normalized by their sum
    torque_weight: float = 1.0
    act_mag_weight: float = 1.0
    act_rate_weight: float = 1.0
    joint_tracking_weight: float = 1.0
    tcp_rate_weight: float = 1.5
    max_tcp_rate_weight: float = 1.5
    tcp_smoothness_weight: float = 1.0
    dof_vel_weight: float = 1.0
    dof_acc_weight: float = 1.0

    # regularization kernels
    reg_tilt_beta: float = 0.2


@configclass
class FlipEnvCfg(DistractorEnvCfg):
    init_randomization: FlipInitRandomization = FlipInitRandomization()
    domain_randomization: DomainRandomization = DomainRandomization(
        density_ranges={"block": (300.0, 700.0)}, com_offset_ranges={"block": 0.01}
    )
    robot: RobotConfig = RobotConfig(control_mode="arm_relative_joint_target_no_gripper")
    thresholds: FlipThresholdsCfg = FlipThresholdsCfg()
    termination: FlipTerminationCfg = FlipTerminationCfg()
    reward: FlipRewardCfg = FlipRewardCfg()

    episode_length_s: float = 6  # episode horizon = 150
    distance_threshold: float = 0.03
    orientation_threshold: float = 0.1
    # reach set: sphere around the top-face edge midpoint before the flip, rotate's band after
    reach_point_radius: float = 0.01
    reach_z_frac: tuple[float, float] = (0.5, 1.0)


@configclass
class FlipMovingInitRandomization(FlipInitRandomization):
    """Far and moving starts, so vecgen can hand an approach plan over to the policy while the
    arm is still moving (``run.py --rl-handoff-ticks``): the end-effector starts up to 12 cm
    above the near start, 80% of episodes start with arm joint velocities in +-0.6 rad/s and
    accelerations in +-2 rad/s^2 (see ``BaseEnv._apply_moving_start``)."""

    ee_x_noise: float = 0.06
    ee_y_noise: float = 0.06
    ee_z_noise: float = 0.12
    moving_start_prob: float = 0.8
    moving_start_joint_vel: float = 0.6
    moving_start_joint_acc: float = 2.0


@configclass
class FlipMovingEnvCfg(FlipEnvCfg):
    init_randomization: FlipMovingInitRandomization = FlipMovingInitRandomization()
    episode_length_s: float = 8.0  # episode horizon = 200: room for the longer approach
