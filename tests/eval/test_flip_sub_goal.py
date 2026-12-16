"""A flip sub-goal completes as the oracle's flip step does (turned, block at rest, hand lifted
clear), not on gripper-open: datagen flips end with the fingers closed. A rotate still needs the
gripper open."""

from __future__ import annotations

import types

import pytest
import torch

# run_eval imports Isaac Lab at module scope; the CPU lane has no Isaac Lab
pytest.importorskip("isaaclab")

from toyblocks.eval import run_eval  # noqa: E402
from toyblocks.eval.oracle.sim_adapter import _EE_TCP_SENSOR  # noqa: E402
from toyblocks.tamp.blocks import pddl_goal_tensor_conversions as g  # noqa: E402

BLOCK_Z = 0.0225


class _TcpData:
    """The ``ee`` frame transformer's data: the TCP at the world's current height."""

    def __init__(self, world: _World) -> None:
        self._w = world

    @property
    def target_pos_w(self) -> torch.Tensor:
        return torch.tensor([[[0.5, 0.0, self._w.tcp_z]]])


class _World:
    def __init__(self) -> None:
        self.turned = False
        self.at_rest = True
        self.gripper_open = False
        self.tcp_z = BLOCK_Z + 0.20


@pytest.fixture
def monitor(monkeypatch: pytest.MonkeyPatch) -> tuple[run_eval._CollisionMonitor, _World]:
    w = _World()
    tcp = types.SimpleNamespace(data=_TcpData(w))
    env = types.SimpleNamespace(
        device="cpu",
        scene=types.SimpleNamespace(rigid_objects={"block_a": None}, sensors={_EE_TCP_SENSOR: tcp}),
    )
    monkeypatch.setattr(g, "goal_ori_of", lambda e, a: torch.tensor([w.turned]))
    monkeypatch.setattr(g, "resolve_root_pose_w", lambda e, n: torch.tensor([[0.5, 0.0, BLOCK_Z, 1.0, 0.0, 0.0, 0.0]]))
    monkeypatch.setattr(g, "goal_settle_terms", lambda e, n: types.SimpleNamespace(settled=torch.tensor([w.at_rest])))
    monkeypatch.setattr(
        g, "scene_settled_and_gripper_open", lambda e, n: torch.tensor([w.at_rest and w.gripper_open])
    )
    mon = run_eval._CollisionMonitor(env, 1, None)
    return mon, w


def _start(mon: run_eval._CollisionMonitor, verb: str) -> None:
    mon._cmd[0] = (verb, "block_a", None, "forward" if verb == "flip" else "cw", None)
    mon._ori_goal[0] = "o2"
    mon._tcp_low[0] = None


def test_a_flip_completes_with_the_fingers_closed_once_the_hand_lifts(monitor) -> None:
    mon, w = monitor
    _start(mon, "flip")
    assert not mon._sub_goal_reached(0)  # approaching
    w.tcp_z = BLOCK_Z + 0.01
    assert not mon._sub_goal_reached(0)  # turning the block
    w.turned = True
    assert not mon._sub_goal_reached(0)  # turned, the hand still on it
    w.tcp_z += mon._FLIP_HAND_LIFT + 0.01
    assert mon._sub_goal_reached(0)  # fingers still closed


def test_a_flip_needs_the_block_at_rest(monitor) -> None:
    mon, w = monitor
    _start(mon, "flip")
    w.tcp_z = BLOCK_Z + 0.01
    mon._sub_goal_reached(0)
    w.turned, w.at_rest, w.tcp_z = True, False, BLOCK_Z + 0.06
    assert not mon._sub_goal_reached(0)
    w.at_rest = True
    assert mon._sub_goal_reached(0)


def test_a_rotate_still_needs_the_gripper_open(monitor) -> None:
    mon, w = monitor
    _start(mon, "rotate")
    w.turned, w.tcp_z = True, BLOCK_Z + 0.10
    assert not mon._sub_goal_reached(0)
    w.gripper_open = True
    assert mon._sub_goal_reached(0)
