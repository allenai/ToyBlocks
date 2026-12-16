"""The ManiFlow vlagents server (``servers.maniflow``) with a fake model.

``ManiFlowPolicy.initialize`` loads the checkpoint through hvla; these tests skip
it and set what it would have read, then drive ``act`` with real vlagents
observations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("vlagents")

from vlagents.policies.interface import Obs, SingleObs  # noqa: E402

from toyblocks.serving.sim2real.servers import maniflow as vs  # noqa: E402
from toyblocks.serving.target_heatmap import build_target_heatmap  # noqa: E402

JOINTS = np.arange(7, dtype=np.float32) / 10


class FakeAdapter:
    """Records the obs dict ``act`` builds and returns a fixed (T, 1, 9) chunk."""

    def __init__(self, actions: np.ndarray) -> None:
        self.actions = actions
        self.obs_dicts: list[dict[str, Any]] = []

    def infer(self, obs_dict: dict[str, Any]) -> dict[str, Any]:
        self.obs_dicts.append(obs_dict)
        return {"actions": self.actions[:, None, :]}


def _chunk(grippers: list[float], play_modes: list[float] | None = None) -> np.ndarray:
    steps = len(grippers)
    joints = np.arange(steps, dtype=np.float32)[:, None] + JOINTS[None, :]
    play = np.asarray(play_modes if play_modes is not None else [1.0] * steps, np.float32)[:, None]
    return np.concatenate([joints, np.asarray(grippers, np.float32)[:, None], play], axis=1)


def _policy(
    *,
    gripper_action: str = "binary",
    actions: np.ndarray | None = None,
    joint_only_state: bool = True,
    use_heatmap: bool = False,
    use_language: bool = False,
) -> vs.ManiFlowPolicy:
    policy = vs.ManiFlowPolicy(
        default_checkpoint_path="/ckpt/steps_1_model.safetensors",
        device="cpu",
        joint_only_state=joint_only_state,
    )
    policy.gripper_action = gripper_action
    policy.raw_gripper_closed_rad = 0.7
    policy.use_heatmap = use_heatmap
    policy.use_language = use_language
    policy.target_sigma = 0.8
    policy.depth_img_size = 224
    policy.adapter = FakeAdapter(actions if actions is not None else _chunk([-1.0, 1.0]))  # type: ignore[assignment]
    return policy


def _obs(gripper: float = 1.0, language: str | None = "pick 320,180", **info: Any) -> Obs:
    info.setdefault("play_mode", 1.0)
    info.setdefault("measured_gripper", False)
    single = SingleObs(
        cameras={"front_rgb": np.zeros((224, 224, 3), np.uint8)},
        joints=JOINTS,
        gripper=gripper,
        info=info,
    )
    return Obs(obs={"right": single}, language_instruction=language)


def _obs_dict(policy: vs.ManiFlowPolicy) -> dict[str, Any]:
    return policy.adapter.obs_dicts[-1]  # type: ignore[attr-defined]


# --- state vector --------------------------------------------------------------


def test_joint_only_state_is_joints_gripper_play_mode() -> None:
    policy = _policy()
    policy.act(_obs(gripper=0.25))
    state = _obs_dict(policy)["agent_pos"]
    # rcs width 0.25 (0 closed) becomes ManiFlow's 1 - width (1 closed).
    np.testing.assert_allclose(state, [*JOINTS, 0.75, 1.0])


def test_full_state_adds_velocity_and_ee_position() -> None:
    policy = _policy(joint_only_state=False)
    velo, ee = np.full(7, 0.5, np.float32), np.array([0.1, 0.2, 0.3], np.float32)
    policy.act(_obs(gripper=1.0, velo=velo, ee_xyz=ee))
    np.testing.assert_allclose(_obs_dict(policy)["agent_pos"], [*JOINTS, *velo, *ee, 0.0, 1.0])


def test_raw_gripper_state_is_the_sim_finger_angle() -> None:
    policy = _policy(gripper_action="raw")
    policy.act(_obs(gripper=38.8 / 85.0, measured_gripper=True))
    assert _obs_dict(policy)["agent_pos"][7] == pytest.approx(0.492)


def test_cameras_and_language_reach_the_model() -> None:
    policy = _policy(use_language=True)
    policy.act(_obs())
    obs_dict = _obs_dict(policy)
    assert obs_dict["front_rgb"].shape == (224, 224, 3)
    assert obs_dict["task_name"] == ["pick 320,180"]


def test_language_is_dropped_for_a_checkpoint_without_it() -> None:
    policy = _policy(use_language=False)
    policy.act(_obs())
    assert "task_name" not in _obs_dict(policy)


# --- target heatmap ------------------------------------------------------------


def test_heatmap_is_built_from_the_point_the_client_sends() -> None:
    policy = _policy(use_heatmap=True)
    policy.act(_obs(target_heatmap_spec=np.array([450.0, 100.0])))
    heatmap = _obs_dict(policy)["target_heatmap"]
    assert heatmap.shape == (1, 1, 3, 224, 224)
    assert heatmap.dtype == np.float32
    np.testing.assert_array_equal(
        heatmap[0, 0], build_target_heatmap((450.0, 100.0), img_size=224, target_sigma=0.8)
    )


def test_full_heatmap_from_an_older_client_is_passed_through() -> None:
    policy = _policy(use_heatmap=True)
    full = build_target_heatmap((100.0, 100.0), img_size=224)[None, None]
    policy.act(_obs(target_heatmap=full))
    np.testing.assert_array_equal(_obs_dict(policy)["target_heatmap"], full)


def test_heatmap_is_dropped_for_a_checkpoint_without_it() -> None:
    policy = _policy(use_heatmap=False)
    policy.act(_obs(target_heatmap_spec=np.array([450.0, 100.0])))
    assert "target_heatmap" not in _obs_dict(policy)


def test_depth_checkpoint_without_depth_fails() -> None:
    policy = _policy()
    policy.use_depth = True
    with pytest.raises(ValueError, match="consumes depth"):
        policy.act(_obs())


# --- returned actions ----------------------------------------------------------


def test_binary_gripper_action_becomes_an_rcs_width() -> None:
    policy = _policy(actions=_chunk([-1.0, 1.0, 0.0], play_modes=[1.0, 0.0, -1.0]))
    act = policy.act(_obs())
    assert len(act.acts) == 3
    steps = [a["right"] for a in act.acts]
    # ManiFlow's -1 close / +1 open -> rcs 0 closed / 1 open; joints pass through.
    assert [s.gripper for s in steps] == [0.0, 1.0, 0.5]
    np.testing.assert_allclose(steps[1].action, JOINTS + 1)
    assert [s.info["play_mode"] for s in steps] == [1.0, 0.0, -1.0]
    assert all(not s.done for s in steps)


def test_raw_gripper_action_closes_past_half_the_closed_angle() -> None:
    policy = _policy(gripper_action="raw", actions=_chunk([0.0, 0.34, 0.36, 0.7]))
    act = policy.act(_obs(measured_gripper=True))
    assert [a["right"].gripper for a in act.acts] == [1.0, 1.0, 0.0, 0.0]


def test_model_time_is_reported_on_the_first_step_only() -> None:
    act = _policy(actions=_chunk([1.0, 1.0, 1.0])).act(_obs())
    assert "model_ms" in act.acts[0]["right"].info
    assert all("model_ms" not in a["right"].info for a in act.acts[1:])


# --- client / checkpoint gripper mode ------------------------------------------


@pytest.mark.parametrize(("gripper_action", "measured"), [("raw", True), ("binary", False)])
def test_matching_gripper_mode_is_accepted(gripper_action: str, measured: bool) -> None:
    _policy(gripper_action=gripper_action).act(_obs(measured_gripper=measured))


@pytest.mark.parametrize(("gripper_action", "measured"), [("raw", False), ("binary", True)])
def test_mismatched_gripper_mode_is_refused(gripper_action: str, measured: bool) -> None:
    with pytest.raises(ValueError, match=f"measured_gripper={str(not measured).lower()}"):
        _policy(gripper_action=gripper_action).act(_obs(measured_gripper=measured))


def test_client_without_the_flag_is_only_warned_once(caplog: pytest.LogCaptureFixture) -> None:
    policy = _policy()
    obs = _obs()
    del obs.obs["right"].info["measured_gripper"]
    policy.act(obs)
    policy.act(obs)
    assert sum("did not send measured_gripper" in r.message for r in caplog.records) == 1


# --- checkpoint resolution and RPC ---------------------------------------------


def test_resolve_checkpoint_picks_the_latest_step(tmp_path: Path) -> None:
    for step in (500, 70000, 9000):
        (tmp_path / f"steps_{step}_model.safetensors").write_bytes(b"")
    assert vs.resolve_checkpoint(str(tmp_path)) == str(tmp_path / "steps_70000_model.safetensors")


def test_resolve_checkpoint_looks_in_checkpoints_subdir(tmp_path: Path) -> None:
    sub = tmp_path / vs.CHECKPOINT_SUBDIR
    sub.mkdir()
    (sub / "steps_10_model.safetensors").write_bytes(b"")
    assert vs.resolve_checkpoint(str(tmp_path)) == str(sub / "steps_10_model.safetensors")


def test_resolve_checkpoint_keeps_a_file_path() -> None:
    assert (
        vs.resolve_checkpoint("/ckpt/steps_1_model.safetensors")
        == "/ckpt/steps_1_model.safetensors"
    )


def test_resolve_checkpoint_on_an_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        vs.resolve_checkpoint(str(tmp_path))


def test_checkpoint_path_rpc_reports_the_loaded_file() -> None:
    from vlagents.server import AgentService

    service = AgentService.__new__(AgentService)
    service.agent = _policy()
    assert service.exposed_checkpoint_path() == "/ckpt/steps_1_model.safetensors"
