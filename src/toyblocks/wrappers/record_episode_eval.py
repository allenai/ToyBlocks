"""Eval-side episode recording wrapper (LeRobot recorder, skip-step). RL training uses :mod:`toyblocks.wrappers.record_episode`."""
"""RecordEpisode wrapper for vectorized Isaac Lab environments.

Adapted from ManiSkill's RecordEpisode to work with Isaac Lab's GPU-vectorized
environments that perform automatic partial resets inside ``step()``.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np
import torch

from toyblocks.tasks.base_env import BaseEnv
from toyblocks.utils.common_utils import to_numpy
from toyblocks.utils.dataset_recording_utils import IsaacDataRecorderBase
from toyblocks.vecgen.recording.lerobot_recorder import IsaacDataRecorderLeRobot
from toyblocks.utils.visualization_utils import images_to_video, tile_images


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
        save_rendering_video: Save rendered videos (from ``env.render()`` or
            the first camera sensor on the base env).
        info_on_video: *Reserved* – overlay info text on video frames (not
            yet implemented).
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
            or :class:`~toyblocks.vecgen.recording.lerobot_recorder.IsaacDataRecorderLeRobot`).
            The active recorder may be read or replaced via the :attr:`data_recorder`
            property.
        source_type: Short label (e.g. ``"rl"``, ``"human"``).
        source_desc: Longer description of data provenance.
        video_env_ids: Subset of environment indices to composite into each
            video frame when the render batch is ``(num_envs, H, W, C)``.
            A single id returns that env's image; multiple ids are tiled
            (same layout as the full-env grid, with ``nrows`` from the subset
            size). ``None`` keeps the tiled grid of *all* envs.
        rendering_video_subdir: Subdirectory of ``output_dir`` for render-based MP4s
            (``save_rendering_video=True``).
        should_save_episode: Optional ``f(env_idx) -> bool`` checked at flush
            time. ``False`` skips the disk write and per-env counter bump
            (saved files remain sequential). Used by queue eval to discard
            "phantom" episodes (queue exhausted before this env got a setup).
        should_save_in_flight_episode: Same, but consulted for an episode still
            running when the rollout ends (the ``close`` / ``_partial`` flushes).
            Queue eval keys this off ``current_setups`` rather than
            ``previous_setups``, since the in-flight episode is the current one.
    """

    def __init__(
        self,
        env,
        output_dir: str,
        save_trajectory: bool = True,
        trajectory_name: Optional[str] = None,
        save_rendering_video: bool = True,
        info_on_video: bool = False,
        save_on_reset: bool = True,
        save_video_trigger: Optional[Callable[[int], bool]] = None,
        max_steps_per_video: Optional[int] = None,
        clean_on_close: bool = True,
        record_reward: bool = True,
        video_fps: int = 30,
        data_recorder: Optional[IsaacDataRecorderBase] = None,
        source_type: Optional[str] = None,
        source_desc: Optional[str] = None,
        video_env_ids: Optional[tuple[int, ...]] = None,
        rendering_video_subdir: str = "env_rendering_videos",
        should_save_episode: Optional[Callable[[int], bool]] = None,
        should_save_in_flight_episode: Optional[Callable[[int], bool]] = None,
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
        self._rendering_video_subdir = rendering_video_subdir
        self.save_trajectory = save_trajectory
        self.clean_on_close = clean_on_close
        self.record_reward = record_reward
        self.info_on_video = info_on_video

        self._last_obs: Optional[Any] = None
        self.should_save_episode: Optional[Callable[[int], bool]] = should_save_episode
        self.should_save_in_flight_episode: Optional[Callable[[int], bool]] = (
            should_save_in_flight_episode
        )

        if self.num_envs > 1 and save_rendering_video:
            assert max_steps_per_video is not None, (
                "For vectorized environments with num_envs > 1, "
                "max_steps_per_video must be specified to periodically flush "
                "videos, since partial resets make per-episode video saving "
                "ambiguous."
            )

        self._data_recorder = data_recorder
        # One-shot: consumed by the next step().
        self._skip_recording_env_ids: set[int] = set()

        if save_trajectory:
            assert (self._data_recorder)
            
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
            self._video_env_ids: Optional[tuple[int, ...]] = (
                tuple(deduped) if deduped else None
            )
        else:
            self._video_env_ids = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def data_recorder(self) -> Optional[IsaacDataRecorderBase]:
        return self._data_recorder

    @data_recorder.setter
    def data_recorder(self, recorder: Optional[IsaacDataRecorderBase]):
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

    def skip_recording_next_step(self, env_ids: Iterable[int]) -> None:
        """Leave ``env_ids`` out of the trajectory recording of the next :meth:`step` only.

        The step still happens for them, it just produces no row; the next
        recorded step's action then lands on their last recorded observation.
        Envs that finish their episode in that step are recorded anyway, so the
        next episode's reset frame is still captured.
        """
        self._skip_recording_env_ids.update(int(i) for i in env_ids)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_env_info(self) -> Optional[dict]:
        base = self.env.unwrapped
        if base.spec is None:
            return None
        return dict(
            env_id=base.spec.id,
            env_kwargs=getattr(base.spec, "kwargs", {}),
            max_episode_steps=getattr(base, "max_episode_length", None),
        )

    def _clear_env_buffer(self, env_idx: int):
        if self._data_recorder is None:
            return
        if isinstance(self._data_recorder, IsaacDataRecorderLeRobot):
            self._data_recorder.discard_episode(env_idx)
        else:
            self._data_recorder.clear_env_buffer(env_idx)

    def _rendering_video_dir(self) -> Path:
        d = self.output_dir / self._rendering_video_subdir
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def data_recorder(self) -> Optional[IsaacDataRecorderBase]:
        """The recorder episodes are flushed to, if any."""
        return self._data_recorder

    def _should_save_env_episode(self, env_idx: int) -> bool:
        """Whether the next flush for ``env_idx`` should hit disk (default ``True``)."""
        if self.should_save_episode is None:
            return True
        return bool(self.should_save_episode(env_idx))

    def _should_save_in_flight_episode(self, env_idx: int) -> bool:
        """Whether ``env_idx``'s still-running episode should hit disk."""
        if self.should_save_in_flight_episode is None:
            return True
        return bool(self.should_save_in_flight_episode(env_idx))

    def capture_image(self) -> Optional[np.ndarray]:
        """Return an RGB uint8 image of the current env state, or *None*.

        Tries ``env.render()`` first, then falls back to reading the first
        camera sensor on the base environment (useful in headless mode with
        ``always_spawn_cameras=True``).

        Override this method for custom rendering logic.
        """
        img = self.env.render()

        if img is None and hasattr(self.base_env, "cameras"):
            for cam in self.base_env.cameras.values():
                rgb = cam.data.output.get("rgb")
                if rgb is not None:
                    img = rgb
                    break

        if img is None:
            return None

        if not isinstance(img, torch.Tensor) and hasattr(img, "torch"):
            img = img.torch  # Isaac6/Newton warp ProxyArray -> zero-copy torch.Tensor view
        if isinstance(img, torch.Tensor):
            img = to_numpy(img)
        else:
            img = np.asarray(img)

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
        self._last_obs = obs

        if self._data_recorder is not None:
            if isinstance(self._data_recorder, IsaacDataRecorderLeRobot):
                # LeRobot recorder pulls state from the scene directly; the
                # reset state is held as each env's first row.
                for i in range(self.num_envs):
                    self._data_recorder.discard_episode(i)
                self._data_recorder.capture_reset_frames(range(self.num_envs))
            else:
                obs_np = to_numpy(obs)
                for i in range(self.num_envs):
                    self._data_recorder.clear_env_buffer(i)
                    self._data_recorder.append_obs(
                        i, _index_dict_array(obs_np, i)
                    )

        return obs, info

    def step(self, action):
        # Capture the first frame (s_0) on the first recording step so that
        # repeated reset() calls without steps don't produce empty videos.
        if self.save_rendering_video and self._video_steps == 0:
            frame = self.capture_image()
            if frame is not None:
                self.render_images.append(frame)

        obs, reward, terminated, truncated, info = super().step(action)
        skip_recording = self._skip_recording_env_ids
        self._skip_recording_env_ids = set()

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
                # Only envs that auto-reset inside this step expose the next
                # episode's s_0 on the same transition (_final_info in info).
                done_idxs = np.flatnonzero(done_mask).tolist()
                reset_env_ids = done_idxs if "_final_info" in info else []
                # An env with no episode to run (queue drained) is not recorded at all, rather
                # than encoded and discarded: its episode would never be saved.
                self._data_recorder.record_step_batched(
                    [
                        i for i in range(self.num_envs)
                        if (i not in skip_recording or done_mask[i])
                        and self._should_save_in_flight_episode(i)
                    ],
                    reset_env_ids=reset_env_ids,
                )
                for i in done_idxs:
                    self._flush_env_trajectory(
                        i, save=self._should_save_env_episode(i),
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
                    if i in skip_recording and not done_mask[i]:
                        continue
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
                            self._data_recorder.append_obs(
                                i, _index_dict_array(final_obs_np, i)
                            )
                        else:
                            self._data_recorder.append_obs(
                                i, _index_dict_array(obs_np, i)
                            )
                        self._flush_env_trajectory(
                            i, save=self._should_save_env_episode(i),
                        )
                        if has_final_obs:
                            self._data_recorder.append_obs(
                                i, _index_dict_array(obs_np, i)
                            )
                    else:
                        self._data_recorder.append_obs(
                            i, _index_dict_array(obs_np, i)
                        )

        # ---- video recording ----
        if self.save_rendering_video:
            self._video_steps += 1
            frame = self.capture_image()
            if frame is not None:
                self.render_images.append(frame)
            if (
                self.max_steps_per_video is not None
                and self._video_steps >= self.max_steps_per_video
            ):
                self.flush_video()

        self._last_obs = obs
        self._elapsed_steps += 1
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Flushing
    # ------------------------------------------------------------------

    def _flush_env_trajectory(self, env_idx: int, save: bool = True):
        """Flush one environment's buffer to the data recorder."""
        if not self.save_trajectory or self._data_recorder is None:
            return
        if isinstance(self._data_recorder, IsaacDataRecorderLeRobot):
            # An env that was never recorded (no episode to run) has nothing to save.
            if save and self._data_recorder.active_episodes[env_idx]:
                self._data_recorder.save_episode(env_idx)
            else:
                self._data_recorder.discard_episode(env_idx)
            return
        self._data_recorder.flush_env(env_idx, save=save)

    def flush_trajectory(
        self,
        ignore_empty: bool = True,
        env_idxs: Optional[np.ndarray] = None,
        save: bool = True,
    ):
        """Flush trajectory buffers for the given (or all) environments."""
        if not self.save_trajectory or self._data_recorder is None:
            return
        if isinstance(self._data_recorder, IsaacDataRecorderLeRobot):
            rec = self._data_recorder
            for env_idx in range(self.num_envs) if env_idxs is None else env_idxs.tolist():
                if not rec.active_episodes[env_idx]:
                    continue
                if save:
                    rec.save_episode(env_idx)
                else:
                    rec.discard_episode(env_idx)
            return
        self._data_recorder.flush(ignore_empty=ignore_empty, env_idxs=env_idxs, save=save)

    def flush_video(
        self,
        name: Optional[str] = None,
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
            images_to_video(
                self.render_images,
                str(self._rendering_video_dir()),
                video_name=video_name,
                fps=self.video_fps,
                verbose=False,
            )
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
                # Per env so the in-flight filter applies: a rollout that ends
                # because the episode queue drained leaves phantom episodes
                # buffered, and a single flush would save them as real ones.
                for env_idx in range(self.num_envs):
                    save = self._should_save_in_flight_episode(env_idx)
                    # A filtered-out episode is flushed even when it looks empty:
                    # the recorder saves anything still marked active when it
                    # closes, so it has to be explicitly discarded here.
                    self.flush_trajectory(
                        ignore_empty=save,
                        env_idxs=np.array([env_idx]),
                        save=save,
                    )
            if isinstance(self._data_recorder, IsaacDataRecorderLeRobot):
                self._data_recorder.finalize()
            else:
                self._data_recorder.close(clean=self.clean_on_close)

        if self._save_rendering_video and self.save_on_reset:
            self.flush_video()

        return super().close()
