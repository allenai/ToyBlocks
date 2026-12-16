"""The recorder's gripper columns read the Robotiq drive joint by name, whatever the backend's
articulation order (``finger_joint`` is index 7 on PhysX, 9 on Newton)."""

from __future__ import annotations

import sys
import types

import pytest


def _install_sim_stubs() -> None:
    """Stub the Isaac Lab imports the recorder module makes, so it loads headless."""
    specs = {
        "isaaclab": (),
        "isaaclab.scene": (),
        "isaaclab.scene.interactive_scene": ("InteractiveScene",),
        "isaaclab.assets": ("Articulation", "RigidObject"),
        "isaaclab.sensors": ("ContactSensor",),
        "isaaclab.sensors.camera": ("Camera",),
    }
    for name, attrs in specs.items():
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        for attr in attrs:
            setattr(module, attr, type(attr, (), {}))
        sys.modules[name] = module


_install_sim_stubs()

from toyblocks.vecgen.recording.lerobot_recorder import gripper_joint_index  # noqa: E402

ARM = [f"panda_joint{i}" for i in range(1, 8)]
#: Isaac Lab 3 / Newton order: the left mimic followers come before the drive joint.
NEWTON = ARM + [
    "left_inner_finger_joint",
    "left_inner_knuckle_joint",
    "finger_joint",
    "right_inner_finger_joint",
    "right_inner_knuckle_joint",
    "right_outer_knuckle_joint",
]
#: Isaac Lab 2 / PhysX order: the drive joint directly follows the arm.
PHYSX = ARM + [
    "finger_joint",
    "left_inner_knuckle_joint",
    "right_inner_knuckle_joint",
    "right_outer_knuckle_joint",
    "left_inner_finger_joint",
    "right_inner_finger_joint",
]


@pytest.mark.parametrize(("names", "expected"), [(NEWTON, 9), (PHYSX, 7)])
def test_robotiq_drive_joint_is_found_by_name(names: list[str], expected: int) -> None:
    assert gripper_joint_index(names) == expected


def test_non_robotiq_gripper_falls_back_to_the_joint_after_the_arm() -> None:
    assert gripper_joint_index(ARM + ["panda_finger_joint1", "panda_finger_joint2"]) == 7


def test_arm_without_gripper_has_no_gripper_scalar() -> None:
    assert gripper_joint_index(ARM) is None
