"""
Utilities for sampling/randomizing data
"""

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.assets.rigid_object.rigid_object import RigidObject
from isaaclab.utils import math

if TYPE_CHECKING:
    from toyblocks.tasks.base_env import BaseEnv

# Temporary registry key used by ``set_rigid_body_friction`` to drive base_env's
# material-write path for an arbitrary asset without colliding with real DR entries.
_EXPLICIT_FRICTION_KEY = "__explicit_friction_override__"

# TODO: the correct way to do this is use the base env dr functionality directly.
# however base env requires adhering to its interface (registering rigid objects in a registry 
# and skipping DR on any objects not in the registry), so this may break datagen which 
# unconditionally randomizes frictions on whatever rigid objects it needs. 
# consider doing the full refactor at a later date. 
def set_rigid_body_friction(
    base_env: "BaseEnv",
    asset: RigidObject,
    static_friction: float | torch.Tensor,
    dynamic_friction: float | torch.Tensor,
    restitution: float | torch.Tensor,
    env_ids: torch.Tensor,
) -> None:
    """Write friction + restitution to every collision shape of *asset* for *env_ids*.

    Args:
        base_env: The environment owning the sim; supplies the Newton/PhysX material writer.
        asset: The rigid object whose shapes get the new friction/restitution.
        static_friction: Per-env static friction (``float`` broadcast to all envs, or a
            tensor of shape ``(len(env_ids),)``).
        dynamic_friction: Per-env dynamic friction (unused by the Newton backend, which has a
            single friction coefficient).
        restitution: Per-env restitution.
        env_ids: Environment indices to write.
    """
    n = int(len(env_ids))

    def _as_env_col(value: float | torch.Tensor) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            col = value.detach().reshape(-1).to(torch.float32)
            if col.numel() == 1:
                return col.expand(n).clone()
            return col
        return torch.full((n,), float(value), dtype=torch.float32)

    values = {
        _EXPLICIT_FRICTION_KEY: {
            "static_friction": _as_env_col(static_friction),
            "dynamic_friction": _as_env_col(dynamic_friction),
            "restitution": _as_env_col(restitution),
        }
    }

    registry = base_env._material_randomization_objects
    added = _EXPLICIT_FRICTION_KEY not in registry
    if added:
        # (asset, friction_ranges=None, restitution_range=None, shape_ids=None, group=None):
        # None ranges keep the randomization branch off; shape_ids None -> all shapes; the
        # explicit-values path writes the provided columns verbatim.
        registry[_EXPLICIT_FRICTION_KEY] = (asset, None, None, None, None)
    try:
        base_env._set_dr_rigid_body_material(env_ids, values=values)
    finally:
        if added:
            registry.pop(_EXPLICIT_FRICTION_KEY, None)


def random_quaterion(
    n: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    device: torch.device,
):
    """Uniformly samples a random quaternion. This is done by sampling a random euler angle within given X, Y, Z ranges (roll, pitch, yaw) and then converting to a quaternion.

    Args:
        n: Number of quaternions to sample
        x_range: Range for x component
        y_range: Range for y component
        z_range: Range for z component
        device: Device to sample on

    Returns:
        Tensor of shape (n, 4) containing the sampled quaternions
    """
    return math.quat_from_euler_xyz(
        torch.rand(n) * (x_range[1] - x_range[0]) + x_range[0],
        torch.rand(n) * (y_range[1] - y_range[0]) + y_range[0],
        torch.rand(n) * (z_range[1] - z_range[0]) + z_range[0],
    )


ORI_QUATERNIONS = np.array(
    [
        [0.0, 0.0, 0.0, 1.0],
        [0, 0, -0.7071, 0.7071],
        [0.0, 0.0, -1.0, 0.0],
        [0, 0, 0.7071, 0.7071],
        [0, -0.7071, 0, 0.7071],
        [-0.5, -0.5, -0.5, 0.5],
        [0.7071, 0, 0.7071, 0],
        [0.5, -0.5, 0.5, 0.5],
        [0.0, 1.0, 0.0, 0.0],
        [0.7071, 0.7071, 0, 0],
        [-1.0, 0.0, 0.0, 0.0],
        [-0.7071, 0.7071, 0.0, 0.0],
        [0.0, 0.7071, 0.0, 0.7071],
        [0.5, 0.5, -0.5, 0.5],
        [-0.7071, 0, 0.7071, 0],
        [-0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, -0.5, 0.5],
        [0, 0.7071, 0.7071, 0],
        [0.5, 0.5, 0.5, 0.5],
        [0.7071, 0, 0, 0.7071],
        [-0.5, 0.5, -0.5, 0.5],
        [0, 0.7071, -0.7071, 0],
        [-0.5, -0.5, 0.5, 0.5],
        [-0.7071, 0, 0, 0.7071],
    ]
)


def bucketed_probs(n_values: int, prob_buckets: list, device: torch.device) -> torch.Tensor:
    """Split ``prob_buckets`` (must sum to ~1) into ``len(prob_buckets)`` equal-width
    continuous buckets spanning ``[0, n_values)``, then return each integer value's
    probability as the integral of its bucket's constant density over the value's own
    unit interval ``[v, v+1)``.

    When ``n_values`` isn't a multiple of ``len(prob_buckets)``, a value whose unit
    interval straddles a bucket boundary gets a proportional split of both buckets'
    densities, rather than being forced entirely into one bucket or the other -- this
    keeps a value's probability from depending on which bucket happens to end up with
    more/fewer integer values.

    Returns:
        Tensor of shape (n_values,) summing to 1.
    """
    k = len(prob_buckets)
    w = n_values / k
    density = torch.tensor(prob_buckets, device=device, dtype=torch.float32) / w  # (k,)
    v = torch.arange(n_values, device=device, dtype=torch.float32)
    bucket_lo = torch.arange(k, device=device, dtype=torch.float32) * w
    bucket_hi = bucket_lo + w
    overlap = (
        torch.minimum(v[:, None] + 1, bucket_hi[None, :])
        - torch.maximum(v[:, None], bucket_lo[None, :])
    ).clamp(min=0.0)  # (n_values, k)
    return (overlap * density[None, :]).sum(dim=-1)


def random_cube_orientation_symmetry(n: int, device: torch.device):
    global ORI_QUATERNIONS
    # NOTE: this is copied from tamp codebase, not the best place to put this code...
    if isinstance(ORI_QUATERNIONS, np.ndarray):
        # NOTE: sim ops on float32, np does float64, requires dtype promotion --> slow
        ORI_QUATERNIONS = torch.tensor(ORI_QUATERNIONS, device=device, dtype=torch.float32)
    return ORI_QUATERNIONS[torch.randint(0, ORI_QUATERNIONS.shape[0], (n,))]


def closest_block_size_slot(
    side_length: float,
    sizes_list: list,
) -> int:
    """Return the index of the closest isotropic block size entry."""
    best_idx = 0
    best_err = float("inf")
    for idx, size in enumerate(sizes_list):
        side = float(np.asarray(size, dtype=np.float32).reshape(-1)[0])
        err = abs(side - side_length)
        if err < best_err:
            best_err = err
            best_idx = idx
    return best_idx


def apply_rigid_object_uniform_scale(
    asset: RigidObject,
    env_idx: int,
    factor: float,
) -> None:
    """Multiply a rigid object's USD ``xformOp:scale`` by *factor*."""
    if abs(factor - 1.0) < 1e-4:
        return

    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom

    prim_path = asset.root_physx_view.prim_paths[env_idx]
    stage = sim_utils.get_current_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return

    xformable = UsdGeom.Xformable(prim)
    scale_attr = prim.GetAttribute("xformOp:scale")
    if scale_attr.IsValid():
        cur = scale_attr.Get()
        new_scale = Gf.Vec3d(
            cur[0] * factor,
            cur[1] * factor,
            cur[2] * factor,
        )
        scale_attr.Set(new_scale)
    else:
        xformable.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(factor, factor, factor))