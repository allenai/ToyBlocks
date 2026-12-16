"""Debug videos for the vecgen engine: one mp4 per episode of a few watched envs.

Implements the :class:`~toyblocks.vecgen.engine.Recorder` hooks. Each tick it reads the
watched envs' camera images (the env's own ``front_camera`` / ``gripper_camera``, spawned
with ``make_env(cameras=...)``), tiles them side by side with the current skill / low-level
label written on top, and on ``end_episode`` writes
``ep{episode:04d}_env{env:03d}_{SUCCESS|FAILURE}[_{reason}].mp4`` at 25 fps (one frame per
0.04 s tick).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from torch import Tensor

from toyblocks.vecgen.engine import Recorder

FPS = 25


class VideoRecorder(Recorder):
    def __init__(
        self,
        sim: Any,
        out_dir: str | Path,
        watch_envs: list[int],
        cameras: tuple[str, ...] = ("front_camera", "gripper_camera"),
        only_failures: bool = False,
        scale: float = 0.5,
    ) -> None:
        self.sim = sim
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.watch = set(watch_envs)
        self.cameras = [c for c in cameras if c in sim.base_env.cameras]
        if not self.cameras:
            raise ValueError(f"none of {cameras} spawned; available: {list(sim.base_env.cameras)}")
        self.only_failures = only_failures
        self.scale = scale  # frames are buffered in memory until the episode ends
        self._frames: dict[int, list[np.ndarray]] = {}
        self._episode: dict[int, int] = {}
        self._label: dict[int, str] = {}
        self.written: list[Path] = []

    def start_episode(
        self, env_id: int, episode_id: int, reset_state_id: int, hl_state: tuple[str, ...] = ()
    ) -> None:
        if env_id in self.watch:
            self._frames[env_id] = []
            self._episode[env_id] = episode_id
            self._label[env_id] = f"ep {episode_id} (reset state {reset_state_id})"

    def symbolic(
        self, env_id: int, hl: str, hl_args: tuple[str, ...], ll: str, hl_state: tuple[str, ...] = ()
    ) -> None:
        if env_id in self.watch:
            self._label[env_id] = f"{hl}({', '.join(hl_args)})  {ll}"

    def _images(self, env_ids: list[int]) -> dict[int, np.ndarray]:
        tiles: dict[int, list[np.ndarray]] = {e: [] for e in env_ids}
        for name in self.cameras:
            rgb = self.sim.base_env.cameras[name].data.output["rgb"]
            rgb = getattr(rgb, "torch", rgb)
            batch = rgb[env_ids, ..., :3].detach().cpu().numpy()
            if batch.dtype != np.uint8:
                batch = (np.clip(batch, 0.0, 1.0) * 255).astype(np.uint8)
            for i, e in enumerate(env_ids):
                tiles[e].append(batch[i])
        out: dict[int, np.ndarray] = {}
        for e, imgs in tiles.items():
            h = max(im.shape[0] for im in imgs)
            padded = [np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0))) for im in imgs]
            out[e] = np.concatenate(padded, axis=1)
        return out

    def step(self, env_ids: Tensor) -> None:
        envs = [e for e in env_ids.tolist() if e in self._frames]
        if not envs:
            return
        import cv2

        for e, img in self._images(envs).items():
            if self.scale != 1.0:
                img = cv2.resize(
                    img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA
                )
            img = np.ascontiguousarray(img)
            cv2.putText(
                img,
                self._label.get(e, ""),
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
            self._frames[e].append(img)

    def frame_mark(self, env_id: int) -> int:
        return len(self._frames.get(env_id, ()))

    def drop_since(self, env_id: int, mark: int) -> None:
        if env_id in self._frames:
            del self._frames[env_id][mark:]

    def end_episode(self, env_id: int, success: bool, error: str) -> None:
        frames = self._frames.pop(env_id, None)
        if not frames or (self.only_failures and success):
            return
        import imageio.v2 as imageio

        tag = "SUCCESS" if success else "FAILURE"
        reason = re.sub(r"[^A-Za-z0-9]+", "_", error).strip("_")[:60]
        name = f"ep{self._episode[env_id]:04d}_env{env_id:03d}_{tag}" + (
            f"_{reason}" if reason else ""
        )
        path = self.out_dir / f"{name}.mp4"
        # imageio's default preexec_fn makes CPython tear down other threads' thread-local state in
        # the forked child; CUDA objects there abort the child before ffmpeg starts (broken pipe).
        os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")
        imageio.mimwrite(path, frames, fps=FPS, macro_block_size=8)
        self.written.append(path)

    def finalize(self) -> None:
        self._frames.clear()
