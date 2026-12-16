"""Write fr3_model_full_robotiq_2f85_newton.usda: an override layer over the downloaded FR3 + Robotiq USD that
Newton can import, without editing the asset.

1. Newton's USD importer rejects "reversed" joints (physics:body0 is the child link); PhysX accepts them. For each
   reversed joint (found by walking the joint tree from base_link), the layer swaps body0/body1 and their local
   frames. Revolute joints also get both frames rotated 180 deg about x (their axis is z), which keeps the joint
   angle's sign. Limits, drives and mimic gearing stay as authored.
2. The Robotiq linkage is a tree here (no loop joints), so links pinned together on the real gripper are not joint
   neighbors and collide with self-collision on. The layer filters those pairs with physics:filteredPairs.
3. The mimic follower joints have zero-gain drives with maxForce 0, which MuJoCo rejects as an empty actuator force
   range. The layer sets their maxForce to 1; with zero gains the drives still apply no force.

usage (from toyblocks root): .venv/bin/python src/toyblocks/robots/usd/make_fr3_newton_usd.py
"""

import itertools
import os
from collections import deque
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdPhysics

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[3] / "assets" / "robots" / "franka_droid" / "usd" / "fr3_model_full_robotiq_2f85.usd"
DST = HERE / "fr3_model_full_robotiq_2f85_newton.usda"
ROBOT = "/World/panda"
ROOT_BODY = f"{ROBOT}/base_link"
RX_PI = Gf.Quatf(0.0, 1.0, 0.0, 0.0)  # (real, i, j, k): 180 deg about x

# links of one Robotiq finger's linkage (all pairs filtered), plus pairs found touching at rest on Newton
FINGER_LINKS = ("outer_knuckle", "outer_finger", "inner_finger_link", "inner_knuckle", "inner_finger")
EXTRA_FILTERED_PAIRS = [
    ("left_outer_finger", "robotiq_arg2f_base_link"),
    ("right_outer_finger", "robotiq_arg2f_base_link"),
    ("panda_link0", "panda_link1"),
]
# mimic followers of finger_joint
FOLLOWER_JOINTS = (
    "left_inner_finger_link/left_inner_finger_joint",
    "left_inner_knuckle/left_inner_knuckle_joint",
    "right_outer_knuckle/right_outer_knuckle_joint",
    "right_inner_finger_link/right_inner_finger_joint",
    "right_inner_knuckle/right_inner_knuckle_joint",
)


def main() -> None:
    src = Usd.Stage.Open(str(SRC))
    joints = []
    for p in src.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if len(b0) == 1 and len(b1) == 1:
            joints.append((p.GetPath(), str(b0[0]), str(b1[0]), p.GetTypeName()))
    # BFS from the root body: a joint is reversed when its body0 is farther from the root than its body1
    depth = {ROOT_BODY: 0}
    queue = deque([ROOT_BODY])
    while queue:
        b = queue.popleft()
        for _, b0, b1, _ in joints:
            for x, y in ((b0, b1), (b1, b0)):
                if x == b and y not in depth:
                    depth[y] = depth[b] + 1
                    queue.append(y)
    reversed_joints = [j for j in joints if depth[j[1]] > depth[j[2]]]
    joint_neighbors = {frozenset((b0, b1)) for _, b0, b1, _ in joints}

    if DST.exists():
        DST.unlink()
    layer = Sdf.Layer.CreateNew(str(DST))
    layer.subLayerPaths.append(os.path.relpath(SRC, DST.parent))
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetEditTarget(Usd.EditTarget(layer))

    for path, b0, b1, type_name in reversed_joints:
        p = stage.GetPrimAtPath(path)
        j = UsdPhysics.Joint(p)
        pos0, pos1 = j.GetLocalPos0Attr().Get(), j.GetLocalPos1Attr().Get()
        rot0, rot1 = j.GetLocalRot0Attr().Get(), j.GetLocalRot1Attr().Get()
        flip = type_name == "PhysicsRevoluteJoint"
        assert not flip or p.GetAttribute("physics:axis").Get() == "Z", path
        j.GetBody0Rel().SetTargets([Sdf.Path(b1)])
        j.GetBody1Rel().SetTargets([Sdf.Path(b0)])
        j.GetLocalPos0Attr().Set(pos1)
        j.GetLocalPos1Attr().Set(pos0)
        j.GetLocalRot0Attr().Set(rot1 * RX_PI if flip else rot1)
        j.GetLocalRot1Attr().Set(rot0 * RX_PI if flip else rot0)
        print(f"fixed {path} ({type_name}): body0 {b0.split('/')[-1]} -> {b1.split('/')[-1]}")

    pairs = [
        (f"{side}_{a}", f"{side}_{b}") for side in ("left", "right") for a, b in itertools.combinations(FINGER_LINKS, 2)
    ] + EXTRA_FILTERED_PAIRS
    num_filtered = 0
    for a, b in pairs:
        pa, pb = f"{ROBOT}/{a}", f"{ROBOT}/{b}"
        assert stage.GetPrimAtPath(pa).IsValid() and stage.GetPrimAtPath(pb).IsValid(), (a, b)
        if frozenset((pa, pb)) in joint_neighbors:
            continue
        UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(pa)).CreateFilteredPairsRel().AddTarget(Sdf.Path(pb))
        num_filtered += 1
        print(f"filtered {a} <-> {b}")

    for joint in FOLLOWER_JOINTS:
        drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"{ROBOT}/{joint}"), "angular")
        assert drive and drive.GetStiffnessAttr().Get() == 0.0 and drive.GetDampingAttr().Get() == 0.0, joint
        drive.GetMaxForceAttr().Set(1.0)
        print(f"maxForce 1 on {joint}")

    layer.Save()
    print(
        f"wrote {DST} ({len(reversed_joints)} joints fixed, {num_filtered} pairs filtered, "
        f"{len(FOLLOWER_JOINTS)} follower maxForces set)"
    )


if __name__ == "__main__":
    main()