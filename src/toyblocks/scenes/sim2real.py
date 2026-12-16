import json

import isaaclab.sim as sim_utils
from isaaclab.assets.asset_base_cfg import AssetBaseCfg
from isaaclab.assets.rigid_object import RigidObjectCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from toyblocks import SIM2REAL_SCENE_ASSETS_DIR, SIM2REAL_SCENE_FILEPATH
from toyblocks.scenes.base import BaseSceneConfig

# robot_mount.usd binds a PhysicsMaterial with zero friction to its collider, leads to warning from mj
PHYSICS_MATERIAL_OVERRIDES = {
    "robot_mount": UsdPhysicsRigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.5),
}


def _load_asset_cfgs_from_json() -> dict:
    with open(SIM2REAL_SCENE_FILEPATH, "r") as f:
        scene = json.load(f)

    cfgs = {}
    for name, obj in scene["objects"].items():
        if not obj.get("enabled", True):
            continue
        path = obj["path"]
        if path.startswith("http"):
            continue  # skip remote assets (e.g. FlatGrid)

        usd_path = SIM2REAL_SCENE_ASSETS_DIR / path
        t = obj["transform"]["translate"]
        o = obj["transform"]["orient"]

        pos = (t["x"], t["y"], t["z"])
        rot = (o["x"], o["y"], o["z"], o["w"])

        spawn = UsdFileCfg(
            usd_path=usd_path.resolve().as_posix(),
            physics_material=PHYSICS_MATERIAL_OVERRIDES.get(name),
        )
        if obj.get("rigidbody", False):
            cfgs[name] = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/" + name,
                init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
                spawn=spawn,
            )
        else:
            cfgs[name] = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/" + name,
                init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
                spawn=spawn,
            )
    return cfgs


K_front = [
    786.14367676,
    0.0,
    723.64068604,
    0.0,
    786.14367676,
    406.79891968,
    0.0,
    0.0,
    1.0,
]


@configclass
class Sim2RealSceneConfig(BaseSceneConfig):
    env_spacing: float | None = 5.0
    asset_cfgs = _load_asset_cfgs_from_json()
    camera_cfgs = dict(
        front_camera=TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/FrontCamera",
            update_period=0.0,  # every render; 0.04 skipped every other frame (float32 clock)
            renderer_cfg=NewtonWarpRendererCfg(),
            # Record the live camera pose each frame. Default (False) returns the
            # init-time pose, which can mismatch the actual render transform and
            # left datasets with a wrong observation.camera_pose (breaking the
            # goal.position projection). See droid_franka.py for the same setting.
            update_latest_camera_pose=True,
            height=360,
            width=640,
            data_types=[
                "rgb",
                "distance_to_image_plane",
                "instance_segmentation",
                "semantic_segmentation",
            ],
            colorize_instance_id_segmentation=True,
            colorize_instance_segmentation=True,
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=K_front,
                width=1280,
                height=720,
                focus_distance=400.0,
                clipping_range=(0.05, 1.0e2),
            ),
            offset=TiledCameraCfg.OffsetCfg(
                pos=(
                    0.944958,
                    0.000714,
                    0.48414,
                ),  # Base: Rx(-125°) then Rz(90°) → q = Rz(90) * Rx(-125) (xyzw, ROS).
                rot=(0.6272114, 0.6272114, -0.3265056, -0.3265056),
                convention="ros",
            ),
        ),
        left_camera=TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/LeftCamera",
            update_period=0.1,
            # Record the live camera pose each frame (see front_camera note).
            update_latest_camera_pose=True,
            height=480,
            width=640,
            data_types=[
                "rgb",
                "distance_to_image_plane",
                "instance_segmentation",
                "semantic_segmentation",
            ],
            colorize_instance_id_segmentation=True,
            colorize_instance_segmentation=True,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=2.12,
                focus_distance=0.6,
                horizontal_aperture=5.139,
                clipping_range=(0.1, 3.0),
            ),
            offset=TiledCameraCfg.OffsetCfg(
                pos=(0.15, 0.40, 0.45),
                rot=(-0.317428, 0.844820, -0.403198, 0.151496),
                convention="ros",
            ),
        ),
    )