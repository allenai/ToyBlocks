import math
from copy import deepcopy

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_pd_cfg import ImplicitActuatorCfg
from isaaclab.assets.articulation.articulation_cfg import ArticulationCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    JointPositionActionCfg,
)
from isaaclab.markers.visualization_markers import VisualizationMarkersCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg, OffsetCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_assets.robots.franka import (
    FRANKA_ROBOTIQ_GRIPPER_CFG as ISAAC_FRANKA_ROBOTIQ_GRIPPER_CFG,
)
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg

from toyblocks import FRANKA_ROBOTIQ_NEWTON_USD_FILEPATH, FRANKA_ROBOTIQ_URDF_FILEPATH
from toyblocks.robots.actions.normalized_joint_position import NormalizedJointPositionActionCfg
from toyblocks.robots.actions.relative_joint_position import RelativeJointPositionActionCfg
from toyblocks.robots.base_robot import BaseRobot, BaseRobotCfg
from toyblocks.robots.registration import register_robot

# USD prim structure: {ENV_REGEX_NS}/Robot/Geometry/panda_link0 ... panda_link7
# Gripper links under: {ENV_REGEX_NS}/Robot/Geometry/panda_gripper_left_driver, etc.
FRANKA_DROID_ARTICULATION_CFG: ArticulationCfg = deepcopy(ISAAC_FRANKA_ROBOTIQ_GRIPPER_CFG)
FRANKA_DROID_ARTICULATION_CFG.spawn.usd_path = FRANKA_ROBOTIQ_NEWTON_USD_FILEPATH.as_posix()
# Pre-assembled USD already includes Robotiq; no Isaac Nucleus "Gripper" variant set.
FRANKA_DROID_ARTICULATION_CFG.spawn.variants = None
FRANKA_DROID_ARTICULATION_CFG.spawn.disable_gravity = True
FRANKA_DROID_ARTICULATION_CFG.spawn.activate_contact_sensors = True
FRANKA_DROID_ARTICULATION_CFG.spawn.articulation_props[0].solver_position_iteration_count = 36
FRANKA_DROID_ARTICULATION_CFG.spawn.articulation_props[0].solver_velocity_iteration_count = 0
# Newton ignores the PhysX disable_gravity; MuJoCo gravity compensation instead (isaaclab_3_test: arm sagged 13 cm)
FRANKA_DROID_ARTICULATION_CFG.spawn.rigid_props = [
    FRANKA_DROID_ARTICULATION_CFG.spawn.rigid_props,
    MujocoRigidBodyCfg(gravcomp=1.0),
]
# unbound colliders default to mu 1.0 on newton and 0.5 on physx; the pad DR still overwrites the pads
FRANKA_DROID_ARTICULATION_CFG.spawn.physics_material = UsdPhysicsRigidBodyMaterialCfg(
    static_friction=0.5, dynamic_friction=0.5
)
FRANKA_DROID_ARTICULATION_CFG.init_state.pos = (0.0, 0.0, 0.0)
FRANKA_DROID_ARTICULATION_CFG.init_state.joint_pos = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4,
    "panda_joint3": 0.0,
    "panda_joint4": -math.pi * 3 / 4,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2,
    "panda_joint7": 0.0,
    "finger_joint": 0.0,
    ".*_inner_finger_joint": 0.0,
    ".*_inner_knuckle_joint": 0.0,
    ".*_outer_.*_joint": 0.0,
}
FRANKA_DROID_ARTICULATION_CFG.actuators = {
    # one group with per-joint gains: each ImplicitActuator group costs a dozen kernels per substep
    "panda_arm": ImplicitActuatorCfg(
        joint_names_expr=["panda_joint[1-7]"],
        joint_effort_limit={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0},
        joint_velocity_limit={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
        stiffness={
            "panda_joint[1-4]": 300.0,
            "panda_joint5": 150.0,
            "panda_joint6": 100.0,
            # Newton builds the MuJoCo position actuator from this build-time value: without it
            # the wrist gets only a damping actuator and never tracks its target
            "panda_joint7": 50.0,
        },
        damping={
            "panda_joint[1-4]": 35.0,
            "panda_joint5": 20.0,
            "panda_joint6": 15.0,
            "panda_joint7": 10.0,
        },
    ),
    "gripper": ImplicitActuatorCfg(
        joint_names_expr=["finger_joint"],
        stiffness=100.0,
        damping=20.0,
        joint_effort_limit=1.0,
        joint_velocity_limit=1.0,
    ),
}

### Transformation frame definitions ###
FRAME_MARKER_CFG = VisualizationMarkersCfg(
    markers={
        "frame": sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd",
            scale=(0.05, 0.05, 0.05),
        ),
    }
)
EE_FRAME_TRANSFORMER_CFG = FrameTransformerCfg(
    prim_path="{ENV_REGEX_NS}/Robot/panda/base_link",
    debug_vis=False,
    target_frames=[
        FrameTransformerCfg.FrameCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda/panda_link7",
            name="end_effector",
            offset=OffsetCfg(
                pos=[0.0, 0.0, 0.2418],
            ),
        ),
    ],
    visualizer_cfg=FRAME_MARKER_CFG.replace(prim_path="/Visuals/franka_droid_ee_frame"),
)

### Controller definitions ###

ARM_RELATIVE_JOINT_TARGET_ACTION = RelativeJointPositionActionCfg(
    joint_names=["panda_joint.*"],
    scale=0.2,
    clip={".*": (-1.0, 1.0)},
    use_target=True,
)
ROBOTIQ_GRIPPER_BINARY_ACTION = BinaryJointPositionActionCfg(
    joint_names=["finger_joint"],
    open_command_expr={"finger_joint": 0.0},
    # TODO: was 0.5 in an earlier robot config; not sure why. I think it should be 0.72
    close_command_expr={"finger_joint": 0.72},
)

ArmRelativeJointTarget_GripperBinary = dict(
    arm=ARM_RELATIVE_JOINT_TARGET_ACTION,
    gripper=ROBOTIQ_GRIPPER_BINARY_ACTION,
)
ArmRelativeJointTarget_NoGripper = dict(
    arm=ARM_RELATIVE_JOINT_TARGET_ACTION,
)

ARM_RELATIVE_JOINT_ACTION = RelativeJointPositionActionCfg(
    joint_names=["panda_joint.*"],
    scale=0.2,
    clip={".*": (-1.0, 1.0)},
    use_target=False,
)
ArmRelativeJoint_GripperBinary = dict(
    arm=ARM_RELATIVE_JOINT_ACTION,
    gripper=ROBOTIQ_GRIPPER_BINARY_ACTION,
)
ArmRelativeJoint_NoGripper = dict(
    arm=ARM_RELATIVE_JOINT_ACTION,
)

ARM_JOINT_ACTION = JointPositionActionCfg(
    joint_names=["panda_joint.*"],
    use_default_offset=False,
)
ArmJoint_GripperBinary = dict(
    arm=ARM_JOINT_ACTION,
    gripper=ROBOTIQ_GRIPPER_BINARY_ACTION,
)
# The gripper action is the finger_joint target itself (rad): datagen closes to several
# openings (pick 0.72, the RL skills' hold opening, the flip's full close), which a binary
# open / close command cannot reproduce. Matches checkpoints trained on action.gripper_raw.
ROBOTIQ_GRIPPER_POSITION_ACTION = JointPositionActionCfg(
    joint_names=["finger_joint"],
    use_default_offset=False,
)
ArmJoint_GripperPosition = dict(
    arm=ARM_JOINT_ACTION,
    gripper=ROBOTIQ_GRIPPER_POSITION_ACTION,
)
ARM_NORMALIZED_JOINT_ACTION = NormalizedJointPositionActionCfg(
    joint_names=["panda_joint.*"],
)
ArmJoint_NoGripper = dict(
    arm=ARM_NORMALIZED_JOINT_ACTION,
)

ARM_RAW_RELATIVE_JOINT_ACTION = RelativeJointPositionActionCfg(
    joint_names=["panda_joint.*"],
    scale=1.0,
    use_target=True,
    use_zero_offset=True,
)
ArmRawRelativeJoint_GripperBinary = dict(
    arm=ARM_RAW_RELATIVE_JOINT_ACTION,
    gripper=ROBOTIQ_GRIPPER_BINARY_ACTION,
)

K_wrist = [
    740.23132324,
    0.0,
    602.53009033,
    0.0,
    740.23132324,
    357.18844604,
    0.0,
    0.0,
    1.0,
]


@configclass
class FR3RobotiqGripperSofterCfg(BaseRobotCfg):
    articulation: ArticulationCfg = FRANKA_DROID_ARTICULATION_CFG
    ee_body_name: str = "robotiq_arg2f_base_link"
    frame_transformers = {
        "ee": EE_FRAME_TRANSFORMER_CFG,
    }
    controllers = {
        "arm_relative_joint_target_gripper_binary": ArmRelativeJointTarget_GripperBinary,
        "arm_relative_joint_target_no_gripper": ArmRelativeJointTarget_NoGripper,
        "arm_relative_joint_gripper_binary": ArmRelativeJoint_GripperBinary,
        "arm_relative_joint_no_gripper": ArmRelativeJoint_NoGripper,
        "arm_joint_gripper_binary": ArmJoint_GripperBinary,
        "arm_joint_gripper_position": ArmJoint_GripperPosition,
        "arm_joint_no_gripper": ArmJoint_NoGripper,
        "arm_raw_relative_joint_gripper_binary": ArmRawRelativeJoint_GripperBinary,
    }
    cameras = {
        "gripper_camera": TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda/robotiq_arg2f_base_link/GripperCamera",
            update_period=0.0,  # every render; 0.04 skipped every other frame (float32 clock)
            # Arm-mounted camera: its world pose changes every frame, so the live
            # pose must be fetched. Without this the recorder logs a single static
            # (init) pose for all frames, making observation.camera_pose wrong.
            renderer_cfg=NewtonWarpRendererCfg(),
            update_latest_camera_pose=True,
            height=360,
            width=640,
            data_types=[
                "rgb",
                "distance_to_image_plane",
                "instance_segmentation",
                "semantic_segmentation",
            ],
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=K_wrist,
                width=1280,
                height=720,
                focus_distance=400.0,
                clipping_range=(0.05, 1.0e2),
            ),
            offset=TiledCameraCfg.OffsetCfg(
                pos=(0.031, 0.074, 0.022),
                rot=(0.005634, -0.169037, 0.985593, -0.000966),
                convention="ros",
            ),
        ),
    }
    contact_sensors = {}


@register_robot()
class FR3RobotiqGripperSofter(BaseRobot):
    cfg: FR3RobotiqGripperSofterCfg
    id = "fr3_robotiq_gripper_softer"
    urdf_path = FRANKA_ROBOTIQ_URDF_FILEPATH.as_posix()

    def open_gripper(self):
        raise NotImplementedError("Open gripper not implemented for FrankaDroid")

    def close_gripper(self):
        raise NotImplementedError("Close gripper not implemented for FrankaDroid")