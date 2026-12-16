"""The client's JSON config and its sync with the checkpoint's training config."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

pytest.importorskip("rcs")

from toyblocks.serving.sim2real.config import client as ic  # noqa: E402
from toyblocks.serving.sim2real.config.client import (  # noqa: E402
    CONFIG_PATH,
    InferenceConfig,
    find_checkpoint_config,
    parse_target_front_crop,
    sync_frame_conditioning,
    sync_point_goal_format,
)

FIELDS = {f.name for f in dataclasses.fields(InferenceConfig)}


# --- the committed config/client.json -------------------------------------


def _committed() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def test_committed_json_only_has_known_keys() -> None:
    # InferenceConfig(**json) rejects unknown keys, so a renamed or removed field
    # in one place but not the other would stop the client at startup.
    assert set(_committed()) - FIELDS == set()


def test_committed_json_loads() -> None:
    cfg = ic.load_inference_config()
    assert isinstance(cfg.molmo_input_size, tuple)
    assert cfg.use_target_front_crop == -1 or 0 <= cfg.use_target_front_crop < 100


def test_committed_json_keeps_temporal_agg_off_with_usable_crossfade_values() -> None:
    # Decision in the cleanup plan: off by default, switchable from the JSON.
    data = _committed()
    assert data["temporal_agg"] is False
    stride, fade, horizon = (
        data["n_steps_per_prediction"],
        data["temporal_agg_crossfade_steps"],
        data["n_action_steps"],
    )
    assert stride >= 1 and fade >= 1 and stride + fade < horizon


def test_joint_step_limit_default_matches_the_committed_json() -> None:
    # The experiments ran with the JSON's value; a fresh config must not differ.
    assert InferenceConfig().max_rel_mov_joints == _committed()["max_rel_mov_joints"] == 0.3


def test_missing_json_is_written_with_the_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "client.json"
    monkeypatch.setattr(ic, "CONFIG_PATH", path)
    cfg = ic.load_inference_config()
    assert cfg == InferenceConfig()
    # JSON stores tuples (molmo_input_size) as lists.
    assert json.loads(path.read_text()) == json.loads(
        json.dumps(dataclasses.asdict(InferenceConfig()))
    )


def test_unknown_json_key_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "client.json"
    path.write_text(json.dumps({"tam": True}))
    monkeypatch.setattr(ic, "CONFIG_PATH", path)
    with pytest.raises(TypeError, match="tam"):
        ic.load_inference_config()


# --- parse_target_front_crop ---------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"), [(None, -1), ("", -1), (-1, -1), (0, 0), ("25", 25), (99.0, 99)]
)
def test_target_front_crop_values(value: object, expected: int) -> None:
    assert parse_target_front_crop(value) == expected


@pytest.mark.parametrize("value", [100, -2, 150])
def test_target_front_crop_out_of_range(value: int) -> None:
    with pytest.raises(ValueError, match="use_target_front_crop"):
        parse_target_front_crop(value)


# --- finding the checkpoint's training config ----------------------------------


def test_find_checkpoint_config_from_file_dir_or_weights(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("framework: {}\n")
    weights = tmp_path / "steps_70000_model.safetensors"
    weights.write_bytes(b"")
    assert find_checkpoint_config(config) == config
    assert find_checkpoint_config(tmp_path) == config
    assert find_checkpoint_config(weights) == config  # what the server reports


def test_find_checkpoint_config_falls_back_to_a_train_yaml(tmp_path: Path) -> None:
    train = tmp_path / "train_maniflow.yaml"
    train.write_text("framework: {}\n")
    assert find_checkpoint_config(tmp_path) == train


@pytest.mark.parametrize("path", [None, "", "/does/not/exist/steps_1_model.safetensors"])
def test_find_checkpoint_config_without_a_config(path: str | None) -> None:
    assert find_checkpoint_config(path) is None


# --- syncing with the checkpoint -----------------------------------------------


def _checkpoint(tmp_path: Path, framework: dict) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"framework": framework}))
    return path


def test_point_goal_format_follows_the_checkpoint(tmp_path: Path) -> None:
    cfg = InferenceConfig(
        point_goal_format="action_goal",
        model_config_path=str(_checkpoint(tmp_path, {"language_mode": "action_only"})),
    )
    assert sync_point_goal_format(cfg) == "action_only"
    assert cfg.point_goal_format == "action_only"


def test_explicit_point_goal_format_is_kept(tmp_path: Path) -> None:
    cfg = InferenceConfig(
        point_goal_format="action_goal",
        model_config_path=str(_checkpoint(tmp_path, {"language_mode": "action_only"})),
    )
    sync_point_goal_format(cfg, explicit=True)
    assert cfg.point_goal_format == "action_goal"


@pytest.mark.parametrize("framework", [{}, {"language_mode": "something_else"}])
def test_unknown_language_mode_keeps_the_point_goal_format(tmp_path: Path, framework: dict) -> None:
    cfg = InferenceConfig(
        point_goal_format="action_goal", model_config_path=str(_checkpoint(tmp_path, framework))
    )
    assert sync_point_goal_format(cfg) is None
    assert cfg.point_goal_format == "action_goal"


def test_frame_conditioning_follows_the_checkpoint(tmp_path: Path) -> None:
    framework = {"use_previous_front_frame": True, "use_target_front_crop": 25}
    cfg = InferenceConfig(
        include_prev_frame=False,
        use_target_front_crop=-1,
        model_config_path=str(_checkpoint(tmp_path, framework)),
    )
    sync_frame_conditioning(cfg)
    assert cfg.include_prev_frame is True
    assert cfg.use_target_front_crop == 25


def test_explicit_frame_conditioning_is_kept(tmp_path: Path) -> None:
    framework = {"use_previous_front_frame": True, "use_target_front_crop": 25}
    cfg = InferenceConfig(
        include_prev_frame=False,
        use_target_front_crop=-1,
        model_config_path=str(_checkpoint(tmp_path, framework)),
    )
    sync_frame_conditioning(cfg, explicit_prev_frame=True, explicit_target_crop=True)
    assert cfg.include_prev_frame is False
    assert cfg.use_target_front_crop == -1


def test_depth_checkpoint_turns_on_ffstereo(tmp_path: Path) -> None:
    framework = {
        "use_ptmap": True,
        "shape_meta": {"obs": {"front_depth": {"shape": [1, 224, 224]}}},
    }
    cfg = InferenceConfig(
        use_ffstereo=False,
        include_depth=False,
        model_config_path=str(_checkpoint(tmp_path, framework)),
    )
    sync_frame_conditioning(cfg)
    assert cfg.use_ffstereo is True


def test_depth_is_left_alone_when_not_syncing_depth(tmp_path: Path) -> None:
    framework = {
        "use_ptmap": True,
        "shape_meta": {"obs": {"front_depth": {"shape": [1, 224, 224]}}},
    }
    cfg = InferenceConfig(
        use_ffstereo=False,
        include_depth=False,
        model_config_path=str(_checkpoint(tmp_path, framework)),
    )
    sync_frame_conditioning(cfg, sync_depth=False)
    assert cfg.use_ffstereo is False


def test_yaml_checkpoint_config(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    path = tmp_path / "config.yaml"
    path.write_text("framework:\n  language_mode: action_only\n")
    cfg = InferenceConfig(point_goal_format="action_goal", model_config_path=str(path))
    assert sync_point_goal_format(cfg) == "action_only"
