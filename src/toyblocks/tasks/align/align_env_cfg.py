import math

import numpy as np
from isaaclab.utils import configclass

from toyblocks.tasks.base_env_cfg import DomainRandomization, RobotConfig
from toyblocks.tasks.distractor_env_cfg import DistractorEnvCfg, DistractorInitRandomization


@configclass
class AlignInitRandomization(DistractorInitRandomization):
    randomize_block_pose: bool = True
    block_spawn_x_range: tuple[float, float] = (-0.24, 0.24)
    block_spawn_y_range: tuple[float, float] = (-0.3, 0.3)
    block_spawn_yaw_range: tuple[float, float] = (-math.pi, math.pi)
    block_spawn_robot_dist_range: tuple[float, float] = (0.35, 0.75)
    block_candidate_poses: int = 8
    block_reject_max_iters: int = 64

    randomize_goal_pose: bool = True
    goal_yaw_range: tuple[float, float] = (-1.57, 1.57)
    goal_xy_offset_min_radius: float = 0.05
    goal_xy_offset_max_radius: float = 0.15
    goal_spawn_x_range: tuple[float, float] = (-0.24, 0.24)
    goal_spawn_y_range: tuple[float, float] = (-0.3, 0.3)
    goal_reject_max_iters: int = 64


@configclass
class AlignThresholdsCfg:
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
class AlignTerminationCfg:
    act_mag: bool = False
    act_rate: bool = False
    torque: bool = False
    joint_tracking: bool = False
    tcp_rate: bool = False
    tcp_smoothness: bool = False
    joint_vel_ratio: bool = False
    joint_acc_ratio: bool = False


@configclass
class AlignRewardCfg:
    # ((task_coef + reg_coef + distractor_coef) * clamp(dense) + success_coef * success) / sum
    task_coef: float = 2.0
    reg_coef: float = 1.5
    distractor_coef: float = 0.5
    success_coef: float = 4.0

    # success: +1 on entry, -exit_scale on exit, +hold per step inside inner_frac of both thresholds
    success_exit_scale: float = 1.2
    success_hold: float = 0.03
    success_inner_frac: float = 0.5

    # progress_rate_kernel (reach, ori, pos): pay beyond the episode's best; band = (below, above) target
    rate_floor: float = 0.1
    rate_regress_scale: float = 1.2
    reach_rate_weight: float = 1.0
    reach_rate_target: float = 0.06  # m/s
    reach_rate_band: tuple[float, float] = (0.02, 0.005)
    reach_rate_fall: float = 0.015
    reach_mark_tol: float = 0.005
    ori_rate_target: float = 3.0  # rad/s
    ori_rate_band: tuple[float, float] = (0.3, 0.1)
    ori_rate_fall: float = 0.25
    ori_mark_tol: float = 0.02
    ori_rate_weight: float = 1.0
    pos_rate_target: float = 0.15  # m/s
    pos_rate_band: tuple[float, float] = (0.04, 0.02)
    pos_rate_fall: float = 0.04
    pos_mark_tol: float = 0.005
    pos_rate_weight: float = 1.0

    # progress_kernel (ori_fine, pos_fine, ori_inner, pos_inner); reuse the rate targets / falls above
    # task normalizer = sum of the rate and fine weights; the inner weights add on top
    ori_fine_weight: float = 1.0
    pos_fine_weight: float = 1.0
    ori_core: float = 0.3
    pos_core: float = 0.05
    ori_inner_weight: float = 2.0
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
class AlignEnvCfg(DistractorEnvCfg):
    init_randomization: AlignInitRandomization = AlignInitRandomization()
    domain_randomization: DomainRandomization = DomainRandomization(
        density_ranges={"block": (300.0, 700.0)}, com_offset_ranges={"block": 0.01}
    )
    robot: RobotConfig = RobotConfig(control_mode="arm_relative_joint_target_no_gripper")
    thresholds: AlignThresholdsCfg = AlignThresholdsCfg()
    termination: AlignTerminationCfg = AlignTerminationCfg()
    reward: AlignRewardCfg = AlignRewardCfg()

    episode_length_s: float = 6.0  # episode horizon = 150
    distance_threshold: float = 0.01
    orientation_threshold: float = 0.2
    reach_z_frac: tuple[float, float] = (0.5, 1.0)

    # distractors: column 0 beside the goal is always active, the rest scatter or stack
    min_num_distractors: int = 2
    distractor_stack_prob: float = 0.5
    max_stack_height: int = 4
    distractor_barrier_prob: float = 0.0
    distractor_barrier_reject_max_iters: int = 16
    use_geodesic_map: bool = True
    geodesic_grid_margin: float = 0.25


@configclass
class AlignDistractorsEnvCfg(AlignEnvCfg):
    enable_distractors: bool = True
    init_randomization: AlignInitRandomization = AlignInitRandomization(
        table_pitch_range=np.deg2rad(2.0), table_roll_range=np.deg2rad(2.0)
    )
