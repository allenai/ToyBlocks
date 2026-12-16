"""render.py --first_frame_only: each episode's frame-0 camera images instead of a dataset.

The run is a normal render up to the first frame of every wave: same scene, scene swaps, DR
interpreter draws, letter/face/colour randomization and RTX warm-up. After that first render each
active env's camera images are written as PNGs, with the episode's DR record, and the wave stops.
Later waves therefore follow a shorter render history than a full run, so RTX noise can differ.
No recorder, videos or parquet are written, so the output is not a dataset.

    <output>/<problem>/first_frames/<split>_src<NNNNN>[_it<II>]_<camera>.png  (_it: -N copy)
    <output>/<problem>/first_frames/records.jsonl   one line per episode: images + DR record

Each record also carries ``frame0``: every camera's world pose (``pos_w``, OpenCV-convention
``quat_w_ros`` as w,x,y,z) and intrinsics ``K``, plus the world position and orientation (w,x,y,z)
of each of the episode's objects, so a block, and which of its faces a camera sees, can be located
in the image with a plain pinhole projection.
"""

import contextlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np


class NullRecorder:
    """Stands in for IsaacDataRecorderLeRobot: every call is a no-op, nothing is written."""

    def __init__(self, *args: Any, data_dir: str, **kwargs: Any) -> None:
        self.data_dir = data_dir

    def __getattr__(self, name: str):
        return lambda *a, **k: None


def _rgb_uint8(rgb) -> np.ndarray:
    """(N, H, W, 3|4) camera output -> uint8 RGB on the host, as the recorder converts it."""
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    if rgb.is_floating_point():
        rgb = rgb * 255 if float(rgb.amax()) <= 1.0 else rgb
        rgb = rgb.clamp(0, 255)
    return rgb.to("cpu").numpy().astype(np.uint8)


def _json_default(o: Any):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def reset(out_dir: str) -> None:
    """Start a problem's previews from scratch, so a re-run replaces them instead of appending."""
    shutil.rmtree(Path(out_dir) / "first_frames", ignore_errors=True)


def save_wave(sim, out_dir: str, wave: list[dict[str, Any]], active: list[int],
              records: list[dict[str, Any]]) -> int:
    """Write this wave's frame-0 images for the active envs. Returns the episodes written.

    ``records`` are this wave's render_params episode records; each carries its ``env_slot``.
    """
    from PIL import Image  # lazily: render.py imports this module on every run

    d = Path(out_dir) / "first_frames"
    d.mkdir(parents=True, exist_ok=True)
    by_slot = {int(r["env_slot"]): r for r in records if "env_slot" in r}
    cams, geom = {}, {}
    for key, sensor in sim.scene.sensors.items():
        out = getattr(getattr(sensor, "data", None), "output", None)
        if key.startswith("camera:") and out is not None and "rgb" in out:
            name = key.split(":", 1)[1]
            cams[name] = _rgb_uint8(out["rgb"][active])
            with contextlib.suppress(Exception):    # geometry is a convenience; the image is not
                geom[name] = {k: getattr(sensor.data, a)[active].cpu().numpy()
                              for k, a in (("pos_w", "pos_w"), ("quat_w_ros", "quat_w_ros"),
                                           ("K", "intrinsic_matrices"))}
                geom[name]["quat_w_ros"] = geom[name]["quat_w_ros"][:, [3, 0, 1, 2]]  # sim xyzw -> wxyz
    rigid = getattr(sim.scene, "rigid_objects", None) or {}
    n = 0
    with open(d / "records.jsonl", "a") as fh:
        for row, i in enumerate(active):
            # episode_index is the render-order output index, renumbered only at finalize, which
            # a preview never reaches; src_episode_index names the episode.
            rec = {k: v for k, v in by_slot.get(int(i), {}).items() if k != "episode_index"}
            split = rec.get("split", "blocks_success" if wave[i].get("success") else "blocks_failure")
            src = int(rec.get("src_episode_index", wave[i].get("src_episode_index", -1)))
            it = f"_it{int(rec['iter']):02d}" if "iter" in rec else ""     # -N renders of one src
            images = {}
            for cam, arr in cams.items():
                name = f"{split}_src{src:05d}{it}_{cam}.png"
                Image.fromarray(arr[row]).save(d / name)
                images[cam] = name
            frame0 = {"cameras": {c: {k: v[row].reshape(-1).tolist() for k, v in g.items()}
                                  for c, g in geom.items()}, "objects_w": {}, "objects_quat_w": {}}
            for obj in (wave[i].get("objects") or {}):
                if obj in rigid:
                    with contextlib.suppress(Exception):
                        q = rigid[obj].data.root_quat_w.torch[i].cpu().tolist()   # sim xyzw
                        frame0["objects_quat_w"][obj] = [q[3], q[0], q[1], q[2]]
                        frame0["objects_w"][obj] = rigid[obj].data.root_pos_w.torch[i].cpu().tolist()
            fh.write(json.dumps({"problem": Path(out_dir).name, "images": images, **rec,
                                 "frame0": frame0}, default=_json_default) + "\n")
            n += 1
    return n
