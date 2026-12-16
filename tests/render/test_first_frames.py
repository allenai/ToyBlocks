"""render.py --first_frame_only: frame-0 images + DR records per episode, no dataset."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "render"))
import first_frames as ff  # noqa: E402


def _sim(rgb):
    cam = SimpleNamespace(data=SimpleNamespace(output={"rgb": rgb}))
    depth = SimpleNamespace(data=SimpleNamespace(output={"depth": torch.zeros(4, 6, 8, 1)}))
    return SimpleNamespace(scene=SimpleNamespace(sensors={
        "camera:front_camera": cam, "camera:depth_only": depth, "contact_sensor": object()}))


def test_null_recorder_accepts_the_recorder_call_and_does_nothing():
    r = ff.NullRecorder("scene", data_dir="/out/p", num_envs=8, fps=25)
    assert r.data_dir == "/out/p"
    assert r.save_episode(3) is None and r.record_step_batched([0, 1]) is None


def test_save_wave_writes_each_active_envs_frame_and_record(tmp_path):
    rgb = torch.rand(4, 6, 8, 4)
    wave = [{"success": True, "src_episode_index": 10 + i} for i in range(4)]
    recs = [{"env_slot": 1, "wave": 0, "episode_index": 5, "split": "blocks_success",
             "src_episode_index": 11, "block_faces": {"block_a": {"letter": "A"}},
             "v": np.float32(1.5)},
            {"env_slot": 3, "wave": 0, "episode_index": 6, "split": "blocks_success",
             "src_episode_index": 11, "iter": 2}]
    assert ff.save_wave(_sim(rgb), str(tmp_path), wave, [1, 3], recs) == 2
    d = tmp_path / "first_frames"
    assert sorted(p.name for p in d.glob("*.png")) == [
        "blocks_success_src00011_front_camera.png", "blocks_success_src00011_it02_front_camera.png"]
    lines = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines()]
    assert [x["images"]["front_camera"] for x in lines] == [
        "blocks_success_src00011_front_camera.png", "blocks_success_src00011_it02_front_camera.png"]
    assert lines[0]["block_faces"] == {"block_a": {"letter": "A"}} and lines[0]["v"] == 1.5
    assert all("episode_index" not in x for x in lines)          # render order, not dataset index
    want = (rgb[1, ..., :3] * 255).clamp(0, 255).numpy().astype(np.uint8)
    np.testing.assert_array_equal(np.asarray(Image.open(d / lines[0]["images"]["front_camera"])), want)
    ff.reset(str(tmp_path))
    assert not d.exists() and tmp_path.exists()


def test_save_wave_records_frame0_geometry_for_locating_blocks(tmp_path):
    n = 3
    cam = SimpleNamespace(data=SimpleNamespace(
        output={"rgb": torch.zeros(n, 4, 4, 3, dtype=torch.uint8)},
        pos_w=torch.arange(n * 3, dtype=torch.float32).reshape(n, 3),
        quat_w_ros=torch.tensor([[0.0, 0, 0.6, 0.8]] * n),                      # isaac 6: xyzw
        intrinsic_matrices=torch.eye(3).repeat(n, 1, 1) * 2))
    # isaac 6 asset data: ProxyArrays (.torch), quaternions xyzw
    block = SimpleNamespace(data=SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=torch.tensor([[0.0, 0, 0], [1, 2, 3], [4, 5, 6]])),
        root_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0]]))))
    sim = SimpleNamespace(scene=SimpleNamespace(sensors={"camera:front_camera": cam},
                                                rigid_objects={"block_a": block, "block_z": block}))
    wave = [{"success": True, "src_episode_index": i, "objects": {"block_a": None}} for i in range(n)]
    recs = [{"env_slot": 1, "wave": 0, "split": "blocks_success", "src_episode_index": 1}]
    ff.save_wave(sim, str(tmp_path), wave, [1], recs)
    line = json.loads((tmp_path / "first_frames" / "records.jsonl").read_text())
    f0 = line["frame0"]
    assert f0["cameras"]["front_camera"]["pos_w"] == [3.0, 4.0, 5.0]           # env 1's row
    assert f0["cameras"]["front_camera"]["quat_w_ros"] == pytest.approx([0.8, 0.0, 0.0, 0.6])  # wxyz
    assert f0["cameras"]["front_camera"]["K"] == [2.0, 0, 0, 0, 2.0, 0, 0, 0, 2.0]
    assert f0["objects_w"] == {"block_a": [1.0, 2.0, 3.0]}                     # only its own
    assert f0["objects_quat_w"] == {"block_a": [0.0, 0.0, 0.0, 1.0]}           # wxyz
