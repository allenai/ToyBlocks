import math

from isaaclab.utils import configclass

from toyblocks.tasks.base_env_cfg import BaseEnvCfg, BaseEnvInitRandomization


@configclass
class DistractorInitRandomization(BaseEnvInitRandomization):
    # _sample_ee_pose
    ee_x_noise: float = 0.04
    ee_y_noise: float = 0.04
    ee_z_noise: float = 0.02
    ee_tip_below_tcp: float = 0.0388
    ee_yaw_noise: float = math.pi
    ee_tilt_noise: float = math.pi / 9

    # _sample_ee_pose_clear_distractors
    ee_footprint_half_length: float = 0.08
    ee_footprint_half_width: float = 0.021
    ee_col_candidates: int = 8
    ee_col_reject_max_iters: int = 64

    # _sample_init_joint_pos
    ee_ik_candidates: int = 8
    ee_ik_reject_max_iters: int = 64

    # generic spawn-region bounds available to task-specific layout hooks
    distractor_spawn_x_range: tuple[float, float] = (-0.26, 0.26)
    distractor_spawn_y_range: tuple[float, float] = (-0.3, 0.3)
    distractor_spawn_yaw_range: tuple[float, float] = (-math.pi, math.pi)
    distractor_stack_spawn_yaw_range: tuple[float, float] = (-math.pi / 6, math.pi / 6)
    distractor_reject_max_iters: int = 64


@configclass
class DistractorEnvCfg(BaseEnvCfg):
    init_randomization: DistractorInitRandomization = DistractorInitRandomization()

    enable_distractors: bool = False

    num_distractors: int = 9
    min_num_distractors: int = 1
    num_distractors_in_obs: int | None = 5
    prob_buckets: list[float] = [0.1, 0.1, 0.3, 0.5]

    # disturbance -> success gating
    distractor_distance_threshold: float = 0.03
    distractor_orientation_threshold: float = 0.5

    # optional approx geodesic distance-to-goal field
    use_geodesic_map: bool = False
    geodesic_grid_n: int = 128
    geodesic_grid_margin: float | None = None