import os

from isaaclab.utils import configclass

from toyblocks.tasks.base_env_cfg import (
    BaseEnvCfg,
    BaseEnvInitRandomization,
    DomainRandomization,
)


@configclass
class TemplateEnvCfg(BaseEnvCfg):
    episode_length_s = 99999
    scene_preset_id = "sim2real"
    # scene_preset_id = "droid_with_box_table"

    reset_states_path: str = os.path.join(os.path.dirname(__file__), "reset_states.pkl")
    robot_id: str = "fr3_robotiq_gripper_softer"

    # TODO: datagen implements its own DR, so turn off all base env DR, and let datagen selectively turn on the DR in base env that it wants.
    # in the future and ideally base_env is the source of truth for all things sim and DR related. 
    init_randomization: BaseEnvInitRandomization = BaseEnvInitRandomization(
        robot_init_qpos_noise=0.0,
        randomize_init_joint_vel=0.0,
        randomize_table_height=False,
        randomize_table_orientation=False,
    )
    domain_randomization: DomainRandomization = DomainRandomization(
        randomize_pd_gains=False,
        randomize_ctrl_delay=False,
        randomize_link_mass=False,
        randomize_torque_rfi=False,
        randomize_rfi_lim=False,
        randomize_actuation_offset=False,
        randomize_friction=False,
        randomize_restitution=False,
        randomize_density=False,
        randomize_com=False,
        randomize_block_size=False,
    )
