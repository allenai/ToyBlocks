"""RecordEpisode wrapper for vectorized Isaac Lab environments.

Adapted from ManiSkill's RecordEpisode to work with Isaac Lab's GPU-vectorized
environments that perform automatic partial resets inside ``step()``.
"""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from tensordict import TensorDict

from toyblocks.tasks.base_env import BaseEnv
from toyblocks.utils.common_utils import to_numpy
from toyblocks.utils.dataset_recording_utils import IsaacDataRecorderBase
from toyblocks.utils.lerobot_recorder import IsaacDataRecorderLeRobot
from toyblocks.utils.visualization_utils import images_to_video, put_info_on_image, tile_images

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _index_dict_array(data, index):
    """Index into a (possibly nested-dict-of) array along the first axis."""
    if isinstance(data, dict):
        return {k: _index_dict_array(v, index) for k, v in data.items()}
    return data[index]


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------


class RecordEpisode(gym.Wrapper):
    """Record trajectories and/or videos for vectorized Isaac Lab environments.

    This wrapper handles the fact that Isaac Lab environments perform automatic
    partial resets inside ``step()`` rather than through explicit ``reset()``
    calls.  Done environments are detected each step via the ``_final_info``
    mask in the info dict, and their trajectory buffers are flushed to disk
    immediately.

    Trajectory data is stored as an HDF5 file paired with a JSON metadata
    sidecar.  Each trajectory group ``traj_{id}`` contains:

    - ``obs``:  observations with shape ``[T+1, ...]`` (includes initial obs)
    - ``actions``:  shape ``[T, action_dim]``
    - ``rewards``:  shape ``[T]``
    - ``terminated`` / ``truncated``:  boolean, shape ``[T]``
    - ``success`` / ``fail`` (optional):  boolean, shape ``[T]``

    Args:
        env: Gymnasium-wrapped Isaac Lab environment (may already be wrapped
            by e.g. :class:`FlattenObservationWrapper`).
        output_dir: Directory for output files.
        save_trajectory: Save trajectory data to HDF5.
        trajectory_name: Base filename (no extension). Defaults to a
            timestamp.
        save_rendering_video: Save videos. Frames come from, in priority order,
            the Isaac ``obs["images"][cam]["rgb"]`` layout, the channel-concatenated
            ``rgb`` obs key built by ``MakeObsWrapper`` (split into cameras
            ``rgb0``, ``rgb1``, ...), and only as a last fallback a direct read of
            the camera sensors on the base env (extra render cost) or ``env.render()``.
        info_on_video: Overlay per-environment action, reward, termination,
            truncation, and scalar info values on rendered video frames.
        save_on_reset: Flush remaining incomplete trajectories / videos when
            :meth:`reset` is called.
        save_video_trigger: ``f(elapsed_steps) -> bool`` controlling when
            frames are captured.  ``None`` means always capture.
        max_steps_per_video: Flush the video buffer every *N* steps.
            **Required** when ``num_envs > 1`` because partial resets make
            per-episode video cuts ambiguous.
        clean_on_close: Prune empty trajectories on :meth:`close`.
        record_reward: Include per-step rewards in trajectory data.
        video_fps: Frames per second for output MP4 files.
        data_recorder: Trajectory backend implementing :class:`IsaacDataRecorderBase`.
            Use ``None`` when ``save_trajectory`` is False. When ``save_trajectory``
            is True, pass a concrete recorder (e.g. :class:`~toyblocks.utils.dataset_recording_utils.IsaacDataRecorderHDF5`
            or :class:`~toyblocks.utils.dataset_recording_utils.IsaacDataRecorderLeRobot`).
            The active recorder may be read or replaced via the :attr:`data_recorder`
            property.
        source_type: Short label (e.g. ``"rl"``, ``"human"``).
        source_desc: Longer description of data provenance.
        video_env_ids: Subset of environment indices to composite into each
            video frame when the render batch is ``(num_envs, H, W, C)``.
            A single id returns that env's image; multiple ids are tiled
            (same layout as the full-env grid, with ``nrows`` from the subset
            size). ``None`` keeps the tiled grid of *all* envs.
        video_camera: Camera name used for the video (``rgb0``, ``rgb1``, ... for
            the ``rgb`` obs source). ``None`` concatenates all cameras side by side.
        rendering_video_subdir: Subdirectory of ``output_dir`` for MP4s
            (``save_rendering_video=True``).
        on_rendering_video_saved: Optional ``f(video_id, mp4_path)`` called
            synchronously after each rendering video is flushed.
        should_save_episode: Optional ``f(env_idx) -> bool`` checked at trajectory
            flush time. ``False`` skips the disk write. Used by queue eval to discard
            "phantom" episodes (queue exhausted before this env got a setup).
    """

    def __init__(
        self,
        env,
        output_dir: str,
        save_trajectory: bool = True,
        trajectory_name: str | None = None,
        save_rendering_video: bool = True,
        info_on_video: bool = False,
        save_on_reset: bool = True,
        save_video_trigger: Callable[[int], bool] | None = None,
        max_steps_per_video: int | None = None,
        clean_on_close: bool = True,
        record_reward: bool = True,
        video_fps: int = 30,
        data_recorder: IsaacDataRecorderBase | None = None,
        source_type: str | None = None,
        source_desc: str | None = None,
        video_env_ids: tuple[int, ...] | None = None,
        video_camera: str | None = None,
        rendering_video_subdir: str = "env_rendering_videos",
        on_rendering_video_saved: Callable[[int, Path], None] | None = None,
        should_save_episode: Callable[[int], bool] | None = None,
    ) -> None:
        super().__init__(env)

        self.output_dir = Path(output_dir)
        if save_trajectory or save_rendering_video:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.video_fps = video_fps
        self._elapsed_steps = 0
        self._video_id = -1
        self._video_steps = 0
        self._closed = False

        self.save_video_trigger = save_video_trigger
        self.max_steps_per_video = max_steps_per_video
        self.save_on_reset = save_on_reset
        self._save_rendering_video = save_rendering_video
        self._video_camera = video_camera
        self._rendering_video_subdir = rendering_video_subdir
        # continue numbering after any rendering videos already on disk (resumed run)
        rendering_dir = self.output_dir / self._rendering_video_subdir
        if rendering_dir.is_dir():
            existing = [
                int(m.group(1))
                for p in rendering_dir.glob("*.mp4")
                if (m := re.match(r"(\d+)", p.stem))
            ]
            self._video_id = max(existing, default=-1)
        self.save_trajectory = save_trajectory
        self.clean_on_close = clean_on_close
        self.record_reward = record_reward
        self.info_on_video = info_on_video

        self._on_rendering_video_saved = on_rendering_video_saved
        self.should_save_episode: Callable[[int], bool] | None = should_save_episode

        if self.num_envs > 1 and save_rendering_video:
            assert max_steps_per_video is not None, (
                "For vectorized environments with num_envs > 1, "
                "max_steps_per_video must be specified to periodically flush "
                "videos, since partial resets make per-episode video saving "
                "ambiguous."
            )

        self._data_recorder = data_recorder

        if save_trajectory:
            assert self._data_recorder

        self.render_images: list[np.ndarray] = []
        self.video_nrows = int(np.sqrt(self.num_envs))
        if video_env_ids is not None:
            seen: set[int] = set()
            deduped: list[int] = []
            for e in video_env_ids:
                if e < 0 or e >= self.num_envs:
                    raise ValueError(
                        f"video_env_ids contains {e}, which is out of range for "
                        f"num_envs={self.num_envs}."
                    )
                if e not in seen:
                    seen.add(e)
                    deduped.append(e)
            self._video_env_ids: tuple[int, ...] | None = tuple(deduped) if deduped else None
        else:
            self._video_env_ids = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def data_recorder(self) -> IsaacDataRecorderBase | None:
        return self._data_recorder

    @data_recorder.setter
    def data_recorder(self, recorder: IsaacDataRecorderBase | None):
        self._data_recorder = recorder

    @property
    def num_envs(self) -> int:
        return self.base_env.num_envs

    @property
    def base_env(self) -> BaseEnv:
        return self.env.unwrapped

    @property
    def save_rendering_video(self) -> bool:
        if not self._save_rendering_video:
            return False
        if self.save_video_trigger is not None:
            return self.save_video_trigger(self._elapsed_steps)
        return True

    def set_video_env_ids(self, env_ids: tuple[int, ...]) -> None:
        """Switch which sub-envs are composited into the video frames."""
        deduped: list[int] = []
        seen: set[int] = set()
        for env_idx in env_ids:
            if env_idx < 0 or env_idx >= self.num_envs:
                raise ValueError(
                    f"video_env_ids contains {env_idx}, which is out of range for "
                    f"num_envs={self.num_envs}."
                )
            if env_idx not in seen:
                seen.add(env_idx)
                deduped.append(env_idx)
        self._video_env_ids = tuple(deduped)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_env_info(self) -> dict | None:
        base = self.env.unwrapped
        if base.spec is None:
            return None
        return dict(
            env_id=base.spec.id,
            env_kwargs=getattr(base.spec, "kwargs", {}),
            max_episode_steps=getattr(base, "max_episode_length", None),
        )

    def _clear_env_buffer(self, env_idx: int):
        if self._data_recorder is not None:
            self._data_recorder.clear_env_buffer(env_idx)

    def _rendering_video_dir(self) -> Path:
        d = self.output_dir / self._rendering_video_subdir
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _obs_camera_rgbs(self, obs: Any) -> dict[str, torch.Tensor] | None:
        """Per-camera ``(num_envs, H, W, C)`` rgb frames from the observation, or ``None``.

        Prefers the Isaac ``obs["images"][cam]["rgb"]`` layout; otherwise splits a
        channel-concatenated ``rgb`` key (as built by ``MakeObsWrapper``, at the top level
        or under ``obs["policy"]``) into 3-channel cameras named ``rgb0``, ``rgb1``, ...
        """
        if not isinstance(obs, (dict, TensorDict)):
            return None
        images = obs.get("images")
        if images is not None:
            return {name: cam_data["rgb"] for name, cam_data in images.items() if "rgb" in cam_data}
        rgb = obs.get("rgb")
        if rgb is None:
            policy_obs = obs.get("policy")
            if isinstance(policy_obs, (dict, TensorDict)):
                rgb = policy_obs.get("rgb")
        if rgb is None:
            return None
        if rgb.ndim == 5:  # frame stack (num_envs, stack, H, W, C): newest frame
            rgb = rgb[:, -1]
        return {f"rgb{i}": chunk for i, chunk in enumerate(torch.split(rgb, 3, dim=-1))}

    def _should_save_env_episode(self, env_idx: int) -> bool:
        """Whether the next flush for ``env_idx`` should hit disk (default ``True``)."""
        if self.should_save_episode is None:
            return True
        return bool(self.should_save_episode(env_idx))

    def capture_image(self, obs: Any, infos: dict[str, Any] | None = None) -> np.ndarray | None:
        """Return an RGB uint8 image of the current env state, or *None*.

        Camera frames are taken from ``obs`` (see :meth:`_obs_camera_rgbs`) and only read
        from the camera sensors when the observation carries no images. Uses
        ``video_camera`` when set, otherwise concatenates all cameras side by side, then
        falls back to ``env.render()``. Batched images are tiled below according to
        ``video_env_ids``.

        Override this method for custom rendering logic.
        """
        rgbs = self._obs_camera_rgbs(obs)
        if rgbs is None and hasattr(self.base_env, "cameras"):
            rgbs = {
                name: rgb
                for name, cam in self.base_env.cameras.items()
                if (rgb := cam.data.output.get("rgb")) is not None
            }

        img = None
        if rgbs:
            if self._video_camera is not None:
                img = rgbs.get(self._video_camera)
            elif len(rgbs) == 1:
                img = next(iter(rgbs.values()))
            else:
                img = torch.cat([rgb[..., :3] for rgb in rgbs.values()], dim=-2)

        if img is None:
            img = self.env.render()

        if img is None:
            return None

        if not isinstance(img, torch.Tensor) and hasattr(img, "torch"):
            img = img.torch  # Isaac6/Newton warp ProxyArray -> zero-copy torch.Tensor view
        img = to_numpy(img) if isinstance(img, torch.Tensor) else np.asarray(img)
        if img.shape[-1] == 4:
            img = img[..., :3]
        if np.issubdtype(img.dtype, np.floating):
            img = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)

        if infos is not None:
            img = np.array(img, copy=True)
            if img.ndim == 3:
                img = put_info_on_image(img, self._video_info_for_env(infos, 0))
            elif img.ndim == 4:
                for env_idx in range(img.shape[0]):
                    img[env_idx] = put_info_on_image(
                        img[env_idx], self._video_info_for_env(infos, env_idx)
                    )

        if img.ndim == 3:
            return img
        if img.ndim == 4:
            if img.shape[0] == 1:
                return img[0]
            if self._video_env_ids is not None:
                idx = list(self._video_env_ids)
                sub = img[idx]
                if sub.shape[0] == 1:
                    return sub[0]
                nrows = int(np.ceil(np.sqrt(len(idx))))
                return tile_images(list(sub), nrows=nrows)
            return tile_images(list(img), nrows=self.video_nrows)
        return None

    def _video_info_for_env(self, infos: dict[str, Any], env_idx: int) -> dict[str, Any]:
        """Select compact scalar or short-vector values for one video tile."""
        infos = TensorDict(infos, batch_size=[]).flatten_keys(".")
        item: dict[str, Any] = {"env": env_idx}
        for key, value in infos.items():
            if key.startswith("_") or isinstance(value, dict) or value is None:
                continue
            if isinstance(value, torch.Tensor):
                value = to_numpy(value)
            array = np.asarray(value)
            if array.ndim > 0 and array.shape[0] == self.num_envs:
                array = array[env_idx]
            if array.size <= 8:
                item[key] = array.item() if array.ndim == 0 else array
        return item

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(self, *args, **kwargs):
        if self.save_on_reset:
            if self._save_rendering_video and self.num_envs == 1:
                self.flush_video()
            if self.save_trajectory:
                self.flush_trajectory(ignore_empty=True)

        obs, info = super().reset(*args, **kwargs)

        if self._data_recorder is not None:
            if isinstance(self._data_recorder, IsaacDataRecorderLeRobot):
                # LeRobot recorder pulls state from the scene directly each
                # step; the initial reset observation is implicit.
                for i in range(self.num_envs):
                    self._data_recorder.clear_env_buffer(i)
            else:
                obs_np = to_numpy(obs)
                for i in range(self.num_envs):
                    self._data_recorder.clear_env_buffer(i)
                    self._data_recorder.append_obs(i, _index_dict_array(obs_np, i))

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        # ---- trajectory recording ----
        if self._data_recorder is not None:
            action_np = to_numpy(action)
            terminated_np = to_numpy(terminated)
            truncated_np = to_numpy(truncated)

            has_success = "success" in info
            success_np = to_numpy(info["success"]) if has_success else None

            done_mask = (
                to_numpy(info["_final_info"])
                if "_final_info" in info
                else (terminated_np | truncated_np)
            )

            if isinstance(self._data_recorder, IsaacDataRecorderLeRobot):
                # Fast batched path: one GPU prefetch + async frame build for
                # all envs, then route per-env messages to the shard queues.
                if has_success:
                    self._data_recorder.set_success_flags_batched(success_np)
                if not isinstance(action_np, dict):
                    self._data_recorder.set_pending_actions_batched(action_np)
                self._data_recorder.record_step_batched(list(range(self.num_envs)))
                done_idxs = np.flatnonzero(done_mask).tolist()
                for i in done_idxs:
                    self._flush_env_trajectory(
                        i,
                        save=self._should_save_env_episode(i),
                    )
            else:
                # Per-env path (HDF5 recorder and any other subclass that
                # accepts external obs/action pairs).
                obs_np = to_numpy(obs)
                reward_np = to_numpy(reward)
                has_final_obs = "final_observation" in info
                has_fail = "fail" in info
                fail_np = to_numpy(info["fail"]) if has_fail else None

                for i in range(self.num_envs):
                    action_i = (
                        _index_dict_array(action_np, i)
                        if isinstance(action_np, dict)
                        else action_np[i]
                    )
                    self._data_recorder.append_step(
                        i,
                        action=action_i,
                        reward=reward_np[i],
                        terminated=terminated_np[i],
                        truncated=truncated_np[i],
                        success=success_np[i] if has_success else None,
                        fail=fail_np[i] if has_fail else None,
                    )

                    if done_mask[i]:
                        if has_final_obs:
                            final_obs_np = to_numpy(info["final_observation"])
                            self._data_recorder.append_obs(i, _index_dict_array(final_obs_np, i))
                        else:
                            self._data_recorder.append_obs(i, _index_dict_array(obs_np, i))
                        self._flush_env_trajectory(
                            i,
                            save=self._should_save_env_episode(i),
                        )
                        if has_final_obs:
                            self._data_recorder.append_obs(i, _index_dict_array(obs_np, i))
                    else:
                        self._data_recorder.append_obs(i, _index_dict_array(obs_np, i))

        # ---- video recording ----
        if self.save_rendering_video:
            self._video_steps += 1
            video_info = None
            if self.info_on_video:
                video_info = dict(info)
                video_info.update(
                    action=action,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                )
            frame = self.capture_image(obs, video_info)
            if frame is not None:
                self.render_images.append(frame)
            if (
                self.max_steps_per_video is not None
                and self._video_steps >= self.max_steps_per_video
            ):
                self.flush_video()

        self._elapsed_steps += 1
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Flushing
    # ------------------------------------------------------------------

    def _flush_env_trajectory(self, env_idx: int, save: bool = True):
        """Flush one environment's buffer to the data recorder."""
        if not self.save_trajectory or self._data_recorder is None:
            return
        self._data_recorder.flush_env(env_idx, save=save)

    def flush_trajectory(
        self,
        ignore_empty: bool = True,
        env_idxs: np.ndarray | None = None,
        save: bool = True,
    ):
        """Flush trajectory buffers for the given (or all) environments."""
        if not self.save_trajectory or self._data_recorder is None:
            return
        self._data_recorder.flush(ignore_empty=ignore_empty, env_idxs=env_idxs, save=save)

    def flush_video(
        self,
        name: str | None = None,
        suffix: str = "",
        save: bool = True,
    ):
        """Flush buffered frames to an MP4 file."""
        if len(self.render_images) <= 1:
            self.render_images.clear()
            self._video_steps = 0
            return
        if save:
            self._video_id += 1
            video_name = name or str(self._video_id)
            if suffix:
                video_name = f"{video_name}_{suffix}"
            out_dir = self._rendering_video_dir()
            images_to_video(
                self.render_images,
                str(out_dir),
                video_name=video_name,
                fps=self.video_fps,
                verbose=False,
            )
            if self._on_rendering_video_saved is not None:
                self._on_rendering_video_saved(self._video_id, out_dir / f"{video_name}.mp4")
        self.render_images.clear()
        self._video_steps = 0

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self):
        if self._closed:
            return
        self._closed = True

        if self.save_trajectory and self._data_recorder is not None:
            if self.save_on_reset:
                self.flush_trajectory(ignore_empty=True)
            self._data_recorder.close(clean=self.clean_on_close)

        if self._save_rendering_video and self.save_on_reset:
            self.flush_video()

        return super().close()