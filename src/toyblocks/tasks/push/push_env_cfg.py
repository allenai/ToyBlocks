import math

import numpy as np
from isaaclab.utils import configclass

from toyblocks.tasks.base_env_cfg import DomainRandomization, RobotConfig
from toyblocks.tasks.distractor_env_cfg import DistractorEnvCfg, DistractorInitRandomization


@configclass
class PushInitRandomization(DistractorInitRandomization):
    randomize_block_pose: bool = True
    block_spawn_x_range: tuple[float, float] = (-0.24, 0.24)
    block_spawn_y_range: tuple[float, float] = (-0.3, 0.3)
    block_spawn_yaw_range: tuple[float, float] = (-math.pi, math.pi)
    block_spawn_robot_dist_range: tuple[float, float] = (0.35, 0.75)
    block_candidate_poses: int = 8
    block_reject_max_iters: int = 64

    # goal keeps the block's spawn orientation; push only translates
    randomize_goal_pose: bool = True
    goal_xy_offset_min_radius: float = 0.15
    goal_xy_offset_max_radius: float = 0.40
    goal_spawn_x_range: tuple[float, float] = (-0.24, 0.24)
    goal_spawn_y_range: tuple[float, float] = (-0.3, 0.3)
    goal_reject_max_iters: int = 64


@configclass
class PushThresholdsCfg:
    # NOTE: regularization thresholds as (fine below, clearly bad, awful)
    #   0,1 used for reward, 2 used for termination condition
    act_mag: tuple[float, float, float] = (0.7, 1.4, 2.1)
    act_rate: tuple[float, float, float] = (0.9, 1.8, 2.7)
    # 1.75x the (12, 20, 28) tuned on the kp=100 arm: fr3_softer's kp=300 arm peaks at ~1.6-1.8x
    # the torque, so these track the arm gains
    torque: tuple[float, float, float] = (21.0, 35.0, 49.0)
    joint_tracking: tuple[float, float, float] = (0.1, 0.2, 0.3)
    tcp_rate: tuple[float, float, float] = (0.006, 0.012, 0.018)
    tcp_smoothness: tuple[float, float, float] = (0.004, 0.008, 0.012)
    joint_vel_ratio: tuple[float, float, float] = (0.2, 0.4, 0.6)
    joint_acc_ratio: tuple[float, float, float] = (0.8, 1.6, 2.4)

    # NOTE: hand-set joint acc limts
    joint_acc_limits: tuple[float, ...] = (15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0)


@configclass
class PushTerminationCfg:
    act_mag: bool = False
    act_rate: bool = False
    torque: bool = False
    joint_tracking: bool = False
    tcp_rate: bool = False
    tcp_smoothness: bool = False
    joint_vel_ratio: bool = False
    joint_acc_ratio: bool = False


@configclass
class PushRewardCfg:
    # ((task_coef + reg_coef + distractor_coef) * clamp(dense) + success_coef * success) / sum
    task_coef: float = 2.0
    reg_coef: float = 1.5
    distractor_coef: float = 0.5
    success_coef: float = 4.0

    # success: +1 on entry, -exit_scale on exit, +hold per step inside inner_frac of both thresholds
    success_exit_scale: float = 1.2
    success_hold: float = 0.03
    success_inner_frac: float = 0.5

    # progress_rate_kernel (reach, pos): pay beyond the episode's best; band = (below, above) target
    # task normalizer = sum of the rate and fine weights; the inner weight adds on top
    rate_floor: float = 0.1
    rate_regress_scale: float = 1.2
    reach_rate_weight: float = 1.0
    reach_rate_target: float = 0.06  # m/s
    reach_rate_band: tuple[float, float] = (0.02, 0.005)
    reach_rate_fall: float = 0.015
    reach_mark_tol: float = 0.005
    pos_rate_weight: float = 1.0
    pos_rate_target: float = 0.15  # m/s
    pos_rate_band: tuple[float, float] = (0.04, 0.02)
    pos_rate_fall: float = 0.04
    pos_mark_tol: float = 0.005

    # progress_kernel (pos_fine, pos_inner); reuse pos_rate_target / fall
    pos_fine_weight: float = 1.0
    pos_core: float = 0.05
    pos_inner_weight: float = 2.0

    # distractor term weights, normalized by their sum
    distractor_pos_weight: float = 1.0
    distractor_ori_weight: float = 1.0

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
class PushEnvCfg(DistractorEnvCfg):
    init_randomization: PushInitRandomization = PushInitRandomization()
    domain_randomization: DomainRandomization = DomainRandomization(
        density_ranges={"block": (300.0, 700.0)}, com_offset_ranges={"block": 0.01}
    )
    robot: RobotConfig = RobotConfig(control_mode="arm_relative_joint_target_no_gripper")
    thresholds: PushThresholdsCfg = PushThresholdsCfg()
    termination: PushTerminationCfg = PushTerminationCfg()
    reward: PushRewardCfg = PushRewardCfg()

    episode_length_s: float = 6.0  # episode horizon = 150
    distance_threshold: float = 0.03
    orientation_threshold: float = 1.5
    reach_z_frac: tuple[float, float] = (0.5, 1.0)

    # distractors: column 0 is a tower of 1..max_stack_height, the rest free-standing singles
    min_num_distractors: int = 0
    max_stack_height: int = 5
    distractor_distance_threshold: float = 0.03
    distractor_orientation_threshold: float = 0.5
    distractor_barrier_prob: float = 0.0
    distractor_barrier_reject_max_iters: int = 16
    # per-column chance of landing on the block-goal segment, where along it, and the lateral spread
    distractor_path_bias_prob: float = 0.2
    distractor_path_t_range: tuple[float, float] = (0.2, 0.8)
    distractor_path_perp_std: float = 0.04
    use_geodesic_map: bool = True
    geodesic_grid_margin: float = 0.15


@configclass
class PushDistractorsEnvCfg(PushEnvCfg):
    enable_distractors: bool = True
    init_randomization: PushInitRandomization = PushInitRandomization(
        table_pitch_range=np.deg2rad(2.0), table_roll_range=np.deg2rad(2.0)
    )
