import functools
from collections.abc import Callable, Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets.rigid_object import RigidObjectCfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from toyblocks import OBJECT_ASSET_DIR
from toyblocks.utils.rigid_objects.spawn_indexed import IndexedMultiAssetSpawnerCfg
from isaaclab_newton.sim.schemas import MujocoCollisionCfg
from isaaclab.sim.schemas.schemas_cfg import UsdPhysicsCollisionCfg


@functools.cache
def _size_reference_usd_path(usd_path: str) -> str:
    """The USD whose extent a requested block size is measured against.

    ``train_blocks_large_no_transparency`` is ``train_blocks_large`` without the decal shell
    that makes up ``train_blocks_large``'s extent, around the same 4.2 cm collider. Sizing it
    by ``train_blocks_large``'s extent gives it the same collider (and mass) at the same
    requested size, so physics matches data generated with ``train_blocks_large``.
    """
    return usd_path.replace("/train_blocks_large_no_transparency/", "/train_blocks_large/")


def _usd_base_side_lengths(usd_path: str) -> tuple[float, float, float]:
    """Read the actual (x, y, z) bounding-box extent of a toy-block USD's default prim.

    Toy-block USDs are not perfect unit cubes (their base extents differ slightly per axis and from
    any hardcoded normalizer), so scaling by a wrong reference makes the spawned block a different
    size than requested. Reading the true per-axis extent lets ``size / base_side_length`` produce a
    block whose extent matches ``size`` exactly, so the spawn height (``block_half + table_top``)
    seats it on the table instead of clipping in. Cached per path (cheap, read once).
    """
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    prim = stage.GetDefaultPrim()
    if not prim or not prim.IsValid():
        prim = stage.GetPseudoRoot()
    # match obs_utils.get_bounding_box (default purpose) so block_sizes stays consistent with what
    # the observation/bounding-box code measures for the same asset.
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), includedPurposes=[UsdGeom.Tokens.default_]
    )
    rng = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
    mn, mx = rng.GetMin(), rng.GetMax()
    return (float(mx[0] - mn[0]), float(mx[1] - mn[1]), float(mx[2] - mn[2]))


def create_cuboid(
    prim_path: str,
    sizes: tuple[float, float, float] | Sequence[tuple[float, float, float]],
    diffuse_color: tuple[float, float, float],
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    init_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    kinematic: bool = False,
    collision: bool = True,
    metallic: float = 0.0,
) -> RigidObjectCfg:
    """
    Create a cuboid. If sizes is provided as a list, then this function will use the Isaac MultiAssetSpawner instead,
    with one prototype per entry. Which prototype each parallel environment gets is set by the scene's clone strategy.

    Args:
        prim_path: The prim path
        sizes: The size of the cuboid (or one per prototype). These are the width, length, height values (not half-sizes)
        diffuse_color: The diffuse color of the cuboid
        init_pos: The initial position of the cuboid
        init_quat: The initial quaternion of the cuboid in format (x, y, z, w)
        kinematic: Whether the cuboid is kinematic (doesn't move due to external forces)
        collision: Whether to enable collisions. Useful to turn kinematic = True and collision = False for visual markers/objects
        metallic: Metallic property for the visual material (0.0 = dielectric, 1.0 = metal).
    """
    # a single size is itself a sequence of floats, so a sequence of sizes is one whose entries are sequences
    multi_size = isinstance(sizes[0], Sequence)
    first_size = sizes[0] if multi_size else sizes

    base_cfg = sim_utils.CuboidCfg(
        size=first_size,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=diffuse_color, metallic=metallic),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=36,
            solver_velocity_iteration_count=0,
            max_depenetration_velocity=5.0,
            kinematic_enabled=kinematic,
        ),
        collision_props=[
            UsdPhysicsCollisionCfg(collision_enabled=collision),
            MujocoCollisionCfg(condim=4),
        ],
    )

    multi_asset_spawn = multi_size
    if multi_asset_spawn:
        assets_cfg = []
        for size in sizes:
            asset_cfg: sim_utils.CuboidCfg = base_cfg.copy()  # type: ignore
            asset_cfg.size = size
            assets_cfg.append(asset_cfg)
        spawn = IndexedMultiAssetSpawnerCfg(assets_cfg=assets_cfg, random_choice=False)

        cfg = RigidObjectCfg(
            prim_path=prim_path,
            spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=init_pos, rot=init_quat),
        )
    else:
        cfg = RigidObjectCfg(
            prim_path=prim_path,
            spawn=base_cfg,
            init_state=RigidObjectCfg.InitialStateCfg(pos=init_pos, rot=init_quat),
        )

    return cfg


#: collider extent per unit of visual extent (x, y, z): the train_blocks proportions
TOY_BLOCK_COLLIDER_FRACTION: tuple[float, float, float] = (30.0 / 30.812, 31.0 / 31.021, 30.0 / 30.812)


def _fit_box_colliders(block: Usd.Prim, fraction: tuple[float, float, float]) -> None:
    """Rescale each axis-aligned collider under ``block`` to ``fraction`` of its visual extent."""
    time = Usd.TimeCode.Default()
    bbox_cache = UsdGeom.BBoxCache(time, includedPurposes=[UsdGeom.Tokens.default_])
    visual = bbox_cache.ComputeUntransformedBound(block).ComputeAlignedRange().GetSize()
    world_to_block = UsdGeom.Xformable(block).ComputeLocalToWorldTransform(time).GetInverse()
    for collider in Usd.PrimRange(block):
        if not collider.HasAPI(UsdPhysics.CollisionAPI):
            continue
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(collider), time)
        collider_to_block = UsdGeom.Xformable(collider).ComputeLocalToWorldTransform(time) * world_to_block
        local_box = Gf.Range3d(Gf.Vec3d(extent[0]), Gf.Vec3d(extent[1]))
        size = Gf.BBox3d(local_box, collider_to_block).ComputeAlignedRange().GetSize()
        factor = [fraction[i] * visual[i] / size[i] for i in range(3)]
        if all(abs(f - 1.0) < 1e-6 for f in factor):
            continue
        xformable = UsdGeom.Xformable(collider)
        scale_op = next(
            (op for op in xformable.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale),
            None,
        )
        if scale_op is None:
            scale_op = xformable.AddScaleOp()
            scale = Gf.Vec3d(1.0, 1.0, 1.0)
        else:
            scale = scale_op.Get()
        scale_op.Set(type(scale)(*(scale[i] * factor[i] for i in range(3))))


@clone
def spawn_toy_block(
    prim_path: str,
    cfg: "ToyBlockUsdFileCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    block = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    _fit_box_colliders(block, cfg.collider_fraction)
    return block


@configclass
class ToyBlockUsdFileCfg(UsdFileCfg):
    """Toy-block USD whose colliders are fitted to ``collider_fraction`` of the visual extent."""

    func: Callable | str = spawn_toy_block
    collider_fraction: tuple[float, float, float] = TOY_BLOCK_COLLIDER_FRACTION


def create_toy_block(
    prim_path: str,
    sizes: tuple[float, float, float] | Sequence[tuple[float, float, float]],
    block_ids: str | Sequence[str] = "R",
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    init_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    kinematic: bool = False,
    collision: bool = True,
    visible: bool = True,
    usd_path: str | None = None,
) -> RigidObjectCfg:
    """
    Create a toy block

    If any of the following arguments (sizes, block_ids) are provided as lists, then this function will use the Isaac MultiAssetSpawner instead,
    with one prototype per entry (lists given for both must have equal length). Which prototype each parallel
    environment gets is set by the scene's clone strategy.

    Args:
        prim_path: The prim path
        sizes: The size of the block (or one per prototype). These are the width, length, height values (not half-sizes).
        block_ids: The id of the block (or one per prototype). This is used to construct the asset path
        init_pos: The initial position of the block
        init_quat: The initial quaternion of the block in format (x, y, z, w)
        kinematic: Whether the block is kinematic (doesn't move due to external forces)
        collision: Whether to enable collisions. Useful to turn kinematic = True and collision = False for visual markers/objects
        visible: Whether the spawned prims are rendered. Pass False for goal/target blocks that
            should drive rewards without appearing in the cameras
        usd_path: asset for every prototype, in place of ``train_blocks/usd/<block_id>.usd``
    """

    def asset_usd_path(block_id: str) -> str:
        return usd_path or str(OBJECT_ASSET_DIR / f"train_blocks/usd/{block_id}.usd")

    multi_size = isinstance(sizes[0], Sequence)
    multi_id = not isinstance(block_ids, str)

    if multi_size and multi_id:
        assert len(sizes) == len(block_ids)

    first_size = sizes[0] if multi_size else sizes
    first_block_id = block_ids[0] if multi_id else block_ids
    resolved_usd_path = asset_usd_path(first_block_id)

    # actual per-axis base extent read from the asset USD
    base_side_lengths = _usd_base_side_lengths(_size_reference_usd_path(resolved_usd_path))
    resolved_scale = (
        first_size[0] / base_side_lengths[0],
        first_size[1] / base_side_lengths[1],
        first_size[2] / base_side_lengths[2],
    )
    base_cfg = ToyBlockUsdFileCfg(
        usd_path=resolved_usd_path,
        scale=resolved_scale,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=36,
            solver_velocity_iteration_count=0,
            max_depenetration_velocity=5.0,
            kinematic_enabled=kinematic,
        ),
        collision_props=[
            UsdPhysicsCollisionCfg(collision_enabled=collision),
            MujocoCollisionCfg(condim=4),
        ],
        visible=visible,
    )

    multi_asset_spawn = multi_size or multi_id
    if multi_asset_spawn:
        # broadcast the single one of sizes / block_ids to the other's length
        if not multi_size:
            sizes = [sizes] * len(block_ids)
        if not multi_id:
            block_ids = [block_ids] * len(sizes)
        assert len(sizes) == len(block_ids)
        assets_cfg = []
        for size, block_id in zip(sizes, block_ids):
            asset_cfg: UsdFileCfg = base_cfg.copy()
            asset_cfg.usd_path = asset_usd_path(block_id)
            asset_base = _usd_base_side_lengths(asset_cfg.usd_path)
            asset_cfg.scale = (
                size[0] / asset_base[0],
                size[1] / asset_base[1],
                size[2] / asset_base[2],
            )
            assets_cfg.append(asset_cfg)
        spawn = IndexedMultiAssetSpawnerCfg(assets_cfg=assets_cfg, random_choice=False)

        cfg = RigidObjectCfg(
            prim_path=prim_path,
            spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=init_pos, rot=init_quat),
        )
    else:
        cfg = RigidObjectCfg(
            prim_path=prim_path,
            spawn=base_cfg,
            init_state=RigidObjectCfg.InitialStateCfg(pos=init_pos, rot=init_quat),
        )
    return cfg