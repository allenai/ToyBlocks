"""Sharded LeRobot dataset recorder for vectorized Isaac Lab environments.

Architecture
------------
- Each ``IsaacDataRecorderLeRobot`` owns ``K = num_shards`` writer subprocesses.
  Env ``i`` is statically assigned to shard ``i // shard_size``.
- Per simulation step, ``record_step_batched(env_indices)`` performs a single
  batched GPU->CPU transfer for all envs, builds frames on a background thread
  (overlapping with the next sim step), and routes per-env messages to the
  correct shard queue.
- Each shard writer owns its own ``LeRobotDataset`` rooted at
  ``<data_dir>/<dataset_name>__shard_{k:03d}/`` and encodes MP4s with PyAV.
  MP4s are staged outside the shard root and only moved into the LeRobot
  ``videos/<feature>/chunk-NNN/episode_NNNNNN.mp4`` layout during ``finalize``,
  because LeRobot's ``save_episode`` asserts ``len(*.mp4) == 0`` when
  ``meta.video_keys`` is empty.
- After all shards finalize, the recorder optionally invokes
  ``stitch_lerobot_shards`` to merge them into one renumbered dataset.

State/action alignment
----------------------
Each row holds an observed state and the action taken *in* that state::

    row t:  observation.* = s_t,  action.* = a_{t+1}  (drives s_t -> s_{t+1})
    row N:  observation.* = s_N,  action.* = 0, action.is_valid = False

The final row is the terminal state the episode reached and carries no action;
``action.is_valid`` is the mask to train on, since a zero in
``action.joint_position`` is itself a reachable joint target.

This needs care because ``RecordEpisode`` records *after* ``env.step``, so a
single sample yields s_k alongside the command that produced it — both the
latched ``joint_pos_target`` and the policy action staged via
``set_pending_actions_batched`` describe the transition s_{k-1} -> s_k. Writing
them beside s_k gives ``(observation after action_t, action_t)``, off by one.
Dispatch is therefore deferred one record call: the observation from call k is
held, the action block from call k+1 is moved onto it, and the pair is sent to
the shard writer together.
"""

from __future__ import annotations

import contextlib
import json
import math
import multiprocessing as mp
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from isaaclab.scene.interactive_scene import InteractiveScene

from toyblocks.utils.dataset_recording_utils import IsaacDataRecorderBase
from toyblocks.utils.tf import world_pose_to_local

_IMAGE_KEY_PREFIXES = (
    "observation.images.",
    "observation.depth.",
)
_TABLE_OBJECT_NAMES = frozenset(("workspace_table", "table"))


def _import_lerobot_dataset():
    """Resolve ``LeRobotDataset`` across lerobot versions.

    Returns ``(LeRobotDataset, takes_task_kwarg)``:

    - ``lerobot >= 0.3``: ``lerobot.datasets.lerobot_dataset`` /
      ``add_frame(frame, task=...)``.
    - ``lerobot ~ 0.1`` (e.g. toyblocks's prebuilt venv):
      ``lerobot.common.datasets.lerobot_dataset`` / ``add_frame(frame)`` with
      ``frame["task"]`` set.
    """
    import inspect

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
    except ModuleNotFoundError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
    takes_task_kwarg = "task" in inspect.signature(LeRobotDataset.add_frame).parameters
    return LeRobotDataset, takes_task_kwarg


# ---------------------------------------------------------------------------
# Shard writer subprocess
# ---------------------------------------------------------------------------


class _ShardWriterProcess(mp.Process):
    """One shard's writer process: owns a ``LeRobotDataset`` and encodes MP4s.

    Queue protocol:
        ("start_episode", env_idx, cam_configs)
            Open PyAV containers (one per camera) for ``env_idx`` in staging.
        ("frame", env_idx, image_dict, tabular_frame)
            Encode each image into the open containers; buffer ``tabular_frame``.
        ("end_episode", env_idx, success, error_log)
            Flush videos, write buffered frames as a single LeRobot episode,
            move encoded MP4s to the per-episode "done" staging dir.
        ("discard_episode", env_idx)
            Drop the in-flight frames + staged MP4s for ``env_idx``.
        ("finalize",)
            Move every staged MP4 into ``<root>/videos/<feature>/chunk-NNN/...``,
            patch ``meta/info.json`` with the video feature schema, exit.
        None
            Shutdown sentinel (no finalize).
    """

    _PIX_FMT = "yuv420p"
    _CRF = "30"
    _GOP = "2"
    _PRESET = "12"

    def __init__(
        self,
        cmd_queue: mp.Queue,
        shard_root: Path,
        staging_root: Path,
        dataset_name: str,
        fps: int,
        features_tabular: dict,
        features_video: dict,
        video_codec: str = "libsvtav1",
        robot_type: str = "franka",
        shard_idx: int = 0,
    ):
        super().__init__(daemon=True, name=f"ShardWriter[{shard_idx:03d}]")
        self._cmd_queue = cmd_queue
        self._shard_root = Path(shard_root)
        self._staging_root = Path(staging_root)
        self._dataset_name = dataset_name
        self._fps = int(fps)
        self._features_tabular = features_tabular
        self._features_video = features_video
        self._video_codec = video_codec
        self._robot_type = robot_type
        self._shard_idx = shard_idx

    # -- video helpers -----------------------------------------------------

    def _open_video_stream(self, path: str, width: int, height: int):
        import av

        options = {
            "crf": self._CRF,
            "g": self._GOP,
            "preset": self._PRESET,
            # Belt-and-braces: many ffmpeg builds ignore these, but the actual
            # silencing is done via fd 2 redirection in ``run()``.
            "loglevel": "error",
            "svtav1-params": "log-level=1",
        }
        container = av.open(path, "w")
        stream = container.add_stream(self._video_codec, self._fps, options=options)
        stream.pix_fmt = self._PIX_FMT
        stream.width = int(width)
        stream.height = int(height)
        return container, stream

    @staticmethod
    def _close_videos(vids: dict) -> None:
        for fkey, (container, stream, _) in vids.items():
            try:
                for packet in stream.encode():
                    container.mux(packet)
                container.close()
            except Exception as e:
                print(f"[ShardWriter] Error closing {fkey}: {e}")

    # -- dataset / metadata helpers ---------------------------------------

    def _make_dataset(self):
        LeRobotDataset, takes_task_kwarg = _import_lerobot_dataset()
        self._add_frame_takes_task_kwarg = takes_task_kwarg

        # LeRobotDataset.create() calls ``root.mkdir(parents=True, exist_ok=False)``
        # internally, so the shard root must not exist when we hand it the path.
        # We only ensure the *parent* exists here.
        if self._shard_root.exists():
            shutil.rmtree(self._shard_root)
        self._shard_root.parent.mkdir(parents=True, exist_ok=True)
        return LeRobotDataset.create(
            repo_id=self._dataset_name,
            root=str(self._shard_root),
            robot_type=self._robot_type,
            fps=self._fps,
            features=self._features_tabular,
        )

    def _add_frame(self, ds, frame: dict, task: str):
        """Version-resilient wrapper around ``LeRobotDataset.add_frame``."""
        if self._add_frame_takes_task_kwarg:
            ds.add_frame(frame, task=task)
        else:
            frame["task"] = task
            ds.add_frame(frame)

    def _patch_video_metadata(self):
        """Add video feature definitions to ``meta/info.json`` post-finalize."""
        info_path = self._shard_root / "meta" / "info.json"
        if not info_path.exists():
            return
        try:
            with open(info_path, "r") as f:
                info = json.load(f)
            features = info.get("features", {})
            for key, feat in self._features_video.items():
                if key not in features:
                    features[key] = feat
            info["features"] = features
            with open(info_path, "w") as f:
                json.dump(info, f, indent=2)
        except Exception as e:
            print(f"[ShardWriter] Error patching metadata: {e}")

    def _patch_undeclared_columns(self):
        """Declare any parquet column that meta/info.json does not. Additive only.

        _build_features_schema() enumerates what the RECORDER knows it produced. The parquet can
        legitimately hold more: rerender copies columns straight through from the source episode
        (action.ee_target, action.relative_ee_target), and --skip_cameras drops a camera from the
        scene BEFORE creation -- so its intrinsics/pose are never declared -- while those columns
        still arrive from the source. A dataset that holds a column it does not declare is one
        LeRobotDataset refuses to open ("Couldn't cast").

        Found 2026-09-11: all 200 problems of sep10 declared 78 non-video features against 82
        parquet columns. The merge then faithfully propagated the template's gap, and the run
        aborted at its loadability gate having rendered everything correctly. --merge_union_schema
        had been masking this class of bug by re-deriving features from arrow after the fact;
        fixing it here means the declaration is right at the source instead.
        """
        info_path = self._shard_root / "meta" / "info.json"
        if not info_path.exists():
            return
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            sample = next(iter(sorted((self._shard_root / "data").glob("*/*.parquet"))), None)
            if sample is None:
                return
            schema = pq.ParquetFile(sample).schema_arrow
            with open(info_path, "r") as f:
                info = json.load(f)
            features = info.get("features", {})
            added = []
            for field in schema:
                if field.name in features:
                    continue
                t = field.type
                if pa.types.is_fixed_size_list(t):
                    inner, n = t.value_type, t.list_size
                elif pa.types.is_list(t) or pa.types.is_large_list(t):
                    inner, n = t.value_type, None
                    if n is None:                      # width is not in the type: read one row
                        col = pq.read_table(sample, columns=[field.name]).column(field.name).to_pylist()
                        n = next((len(v) for v in col if v is not None), 1)
                else:
                    inner, n = t, 1
                dtype = {pa.float32(): "float32", pa.float64(): "float64", pa.int64(): "int64",
                         pa.int32(): "int32", pa.bool_(): "bool",
                         pa.string(): "string"}.get(inner, str(inner))
                features[field.name] = {"dtype": dtype, "shape": (int(n),), "names": None}
                added.append(field.name)
            if added:
                info["features"] = features
                with open(info_path, "w") as f:
                    json.dump(info, f, indent=2)
                print(f"[ShardWriter] declared {len(added)} parquet column(s) info.json omitted: "
                      f"{sorted(added)}", flush=True)
        except Exception as e:                          # never fail a finalized shard over metadata
            print(f"[ShardWriter] Error declaring undeclared columns: {e}", flush=True)

    @staticmethod
    def _malloc_trim() -> None:
        """Return freed pages to the OS to limit heap fragmentation."""
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    # -- main loop --------------------------------------------------------

    def run(self):
        from queue import Empty

        import av  # noqa: F401  (force-load codec libs in subprocess)

        import datasets

        datasets.disable_progress_bar()

        shard_staging = self._staging_root / f"shard_{self._shard_idx:03d}"
        done_staging = shard_staging / "done"
        shard_staging.mkdir(parents=True, exist_ok=True)
        done_staging.mkdir(parents=True, exist_ok=True)

        # ``libsvtav1`` (and friends) write a multi-line config + version
        # banner directly to fd 2 from native code on the *first* encode call
        # for each new stream.  With ``num_envs * num_cameras`` streams opened
        # per second of rollout this floods the terminal.  Redirect fd 2 to a
        # per-shard log file at subprocess startup -- Python tracebacks and
        # codec warnings still get captured (just in the file), and the
        # parent's terminal stays clean.  Per-episode save messages still go
        # to stdout (fd 1) so they remain visible.
        shard_log = self._staging_root / f"shard_{self._shard_idx:03d}.log"
        try:
            log_fd = os.open(str(shard_log), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            os.dup2(log_fd, 2)
            os.close(log_fd)
        except OSError:
            pass

        ds = self._make_dataset()
        print(
            f"[ShardWriter {self._shard_idx:03d}] Dataset created: {ds.root}",
            flush=True,
        )

        open_videos: dict[int, dict[str, Any]] = {}
        env_frame_buffers: dict[int, list[dict]] = {}
        frame_count = 0
        trim_interval = 100

        while True:
            try:
                cmd = self._cmd_queue.get(timeout=2.0)
            except Empty:
                continue

            if cmd is None:
                break

            try:
                op = cmd[0]

                if op == "start_episode":
                    env_idx, cam_configs = cmd[1], cmd[2]
                    self._close_videos(open_videos.pop(env_idx, {}))
                    env_frame_buffers.pop(env_idx, None)
                    env_dir = shard_staging / f"env_{env_idx}"
                    if env_dir.exists():
                        shutil.rmtree(env_dir)
                    env_dir.mkdir(parents=True, exist_ok=True)
                    vids: dict[str, Any] = {}
                    for fkey, (w, h) in cam_configs.items():
                        path = str(env_dir / f"{fkey.replace('.', '_')}.mp4")
                        c, s = self._open_video_stream(path, w, h)
                        vids[fkey] = (c, s, path)
                    open_videos[env_idx] = vids

                elif op == "frame":
                    env_idx, image_dict, tabular_frame = cmd[1], cmd[2], cmd[3]
                    if tabular_frame is not None:
                        env_frame_buffers.setdefault(env_idx, []).append(tabular_frame)
                    vids = open_videos.get(env_idx)
                    if vids is not None and image_dict:
                        for fkey, img in image_dict.items():
                            entry = vids.get(fkey)
                            if entry is None:
                                continue
                            container, stream, _ = entry
                            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                            for packet in stream.encode(frame):
                                container.mux(packet)
                    frame_count += 1
                    if frame_count % trim_interval == 0:
                        self._malloc_trim()

                elif op == "discard_episode":
                    env_idx = cmd[1]
                    env_frame_buffers.pop(env_idx, None)
                    vids = open_videos.pop(env_idx, {})
                    self._close_videos(vids)
                    env_dir = shard_staging / f"env_{env_idx}"
                    if env_dir.exists():
                        shutil.rmtree(env_dir, ignore_errors=True)

                elif op == "end_episode":
                    env_idx = cmd[1]
                    success = bool(cmd[2])
                    error_log = cmd[3] if len(cmd) > 3 else None

                    frames = env_frame_buffers.pop(env_idx, [])
                    vids = open_videos.pop(env_idx, {})
                    self._close_videos(vids)

                    if not frames:
                        # Empty episode -- drop staged MP4s, nothing to save.
                        env_dir = shard_staging / f"env_{env_idx}"
                        if env_dir.exists():
                            shutil.rmtree(env_dir)
                        continue

                    if error_log:
                        for f in frames:
                            f["error"] = error_log

                    frames[-1]["is_last"] = np.array([True], dtype=np.bool_)
                    frames[-1]["is_episode_successful"] = np.array([success], dtype=np.bool_)

                    for f in frames:
                        task = f.pop("task", "manipulation")
                        self._add_frame(ds, f, task)
                    ds.save_episode()
                    ds.episode_buffer = None

                    ep_idx = ds.num_episodes - 1
                    ep_done_dir = done_staging / f"episode_{ep_idx:06d}"
                    ep_done_dir.mkdir(parents=True, exist_ok=True)
                    for fkey, (_, _, path) in vids.items():
                        src = Path(path)
                        if not src.exists():
                            continue
                        dst = ep_done_dir / f"{fkey}.mp4"
                        shutil.move(str(src), str(dst))
                    env_dir = shard_staging / f"env_{env_idx}"
                    if env_dir.exists():
                        shutil.rmtree(env_dir, ignore_errors=True)

                    n = len(frames)
                    del frames
                    self._malloc_trim()
                    label = "SUCCESS" if success else "FAILURE"
                    print(
                        f"[ShardWriter {self._shard_idx:03d}] env {env_idx} "
                        f"episode {ep_idx} ({n} frames, {label})",
                        flush=True,
                    )

                elif op == "finalize":
                    for eidx in list(open_videos):
                        self._close_videos(open_videos.pop(eidx))

                    self._move_staged_videos_into_root(done_staging)

                    if ds.num_episodes > 0:
                        ds.finalize()
                        self._patch_video_metadata()
                        # AFTER the video patch: video features must already be in place, or they
                        # would be re-derived here from arrow with the wrong (non-video) dtype.
                        self._patch_undeclared_columns()
                        print(
                            f"[ShardWriter {self._shard_idx:03d}] finalized: "
                            f"{ds.num_episodes} episodes, {ds.num_frames} frames",
                            flush=True,
                        )
                    else:
                        print(
                            f"[ShardWriter {self._shard_idx:03d}] no episodes, removing {ds.root}",
                            flush=True,
                        )
                        shutil.rmtree(ds.root, ignore_errors=True)
                    shutil.rmtree(shard_staging, ignore_errors=True)
                    break

            except Exception as e:
                op_name = cmd[0] if isinstance(cmd, tuple) else str(cmd)
                print(
                    f"[ShardWriter {self._shard_idx:03d}] Error processing {op_name}: {e}",
                    flush=True,
                )
                import traceback

                traceback.print_exc()

    def _move_staged_videos_into_root(self, done_staging: Path):
        """Move ``done/episode_NNN/<feature>.mp4`` into the LeRobot v3 layout
        ``videos/chunk-{episode_chunk:03d}/{video_key}/episode_{ep:06d}.mp4``.
        """
        if not done_staging.exists():
            return
        for ep_dir in sorted(done_staging.iterdir()):
            if not ep_dir.is_dir() or not ep_dir.name.startswith("episode_"):
                continue
            try:
                ep_idx = int(ep_dir.name[len("episode_") :])
            except ValueError:
                continue
            chunk = ep_idx // 1000
            for src in ep_dir.glob("*.mp4"):
                fkey = src.stem  # "<feature>" (e.g. "observation.images.front")
                dst_dir = self._shard_root / "videos" / f"chunk-{chunk:03d}" / fkey
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / f"episode_{ep_idx:06d}.mp4"
                shutil.move(str(src), str(dst))


# ---------------------------------------------------------------------------
# Main recorder
# ---------------------------------------------------------------------------


def _quaternion_to_euler(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to euler angles [roll, pitch, yaw]."""
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=np.float32)


def _quaternion_to_euler_batched(quats: np.ndarray) -> np.ndarray:
    """Batched (N, 4) [w, x, y, z] -> (N, 3) [roll, pitch, yaw]."""
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = np.where(
        np.abs(sinp) >= 1.0,
        np.copysign(np.pi / 2.0, sinp),
        np.arcsin(np.clip(sinp, -1.0, 1.0)),
    )
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.stack([roll, pitch, yaw], axis=-1).astype(np.float32)


def _quaternion_difference(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """``q2 * inv(q1)``, both as [w, x, y, z]."""
    q1_inv = np.array([q1[0], -q1[1], -q1[2], -q1[3]], dtype=np.float32)
    w = q2[0] * q1_inv[0] - q2[1] * q1_inv[1] - q2[2] * q1_inv[2] - q2[3] * q1_inv[3]
    x = q2[0] * q1_inv[1] + q2[1] * q1_inv[0] + q2[2] * q1_inv[3] - q2[3] * q1_inv[2]
    y = q2[0] * q1_inv[2] - q2[1] * q1_inv[3] + q2[2] * q1_inv[0] + q2[3] * q1_inv[1]
    z = q2[0] * q1_inv[3] + q2[1] * q1_inv[2] - q2[2] * q1_inv[1] + q2[3] * q1_inv[0]
    return np.array([w, x, y, z], dtype=np.float32)


class IsaacDataRecorderLeRobot(IsaacDataRecorderBase):
    """Sharded LeRobot recorder for vectorized Isaac Lab environments.

    Parameters
    ----------
    scene:
        ``InteractiveScene`` holding the robot articulation and cameras.
    data_dir:
        Output directory.  Each shard becomes
        ``<data_dir>/<dataset_name>__shard_{k:03d}/``.
    dataset_name:
        Base name for shard directories; defaults to ``"blocks"``.
    num_envs:
        Total number of vectorized envs.
    num_shards:
        Number of parallel writer subprocesses (= LeRobot shards).
        Defaults to ``min(8, num_envs)``.
    action_dim:
        If set, a ``action.policy`` feature of this shape is recorded.
    fps:
        Video FPS; recorded into both video metadata and the dataset.
    record_every_n_steps:
        Subsample factor applied per-env.  ``1`` records every step.
    wrist_body_name:
        Body whose incoming joint wrench is recorded.
    ee_body_name:
        Body whose pose is recorded as ``observation.state.ee_position``, in the
        robot-base frame the datagen datasets use.  Pass the robot config's
        ``ee_body_name`` (what ``BaseEnv._resolve_ee_body_idx`` uses), or leave
        it unset to fall back to the last body in the chain.
    rich_schema:
        Record replay-native dynamics, poses, calibration, and canonical action
        fields in addition to the compact evaluation schema.
    runtime_env:
        Live environment used to read exposed scene identity and randomization
        configuration for the rich schema. No source-dataset values are copied.
    gripper_binarize_threshold:
        Raw gripper joint target above which the canonical action records closed.
    video_codec:
        PyAV codec for shard MP4s.
    stitch_mode:
        ``"inplace"`` / ``"copy"`` to auto-stitch shards in :meth:`finalize`,
        ``"none"`` to leave shards on disk.
    stitched_dataset_name:
        Name of the merged dataset (if ``stitch_mode != "none"``).  Defaults to
        ``dataset_name``.
    """

    def __init__(
        self,
        scene: InteractiveScene,
        data_dir: str,
        dataset_name: str | None = None,
        num_envs: int = 1,
        num_shards: int = 8,
        action_dim: int | None = None,
        fps: int = 30,
        record_every_n_steps: int = 1,
        wrist_body_name: str = "panda_link7",
        ee_body_name: str | None = None,
        rich_schema: bool = False,
        runtime_env: Any | None = None,
        gripper_binarize_threshold: float = 0.3,
        video_codec: str = "libsvtav1",
        stitch_mode: str = "inplace",
        stitched_dataset_name: str | None = None,
    ):
        if stitch_mode not in ("inplace", "copy", "none"):
            raise ValueError(
                f"stitch_mode must be 'inplace', 'copy', or 'none' (got {stitch_mode!r})"
            )

        self.scene = scene
        self.data_dir = str(Path(data_dir).absolute())
        self.dataset_name = dataset_name or "blocks"
        self.num_envs = int(num_envs)
        self.num_shards = max(1, min(int(num_shards), self.num_envs))
        self.shard_size = math.ceil(self.num_envs / self.num_shards)
        self.fps = int(fps)
        self.record_every_n_steps = max(1, int(record_every_n_steps))
        self.wrist_body_name = wrist_body_name
        self.ee_body_name = ee_body_name
        self.rich_schema = bool(rich_schema)
        self._runtime_env = runtime_env
        self._gripper_binarize_threshold = float(gripper_binarize_threshold)
        self._action_dim = action_dim
        self._video_codec = video_codec
        self._stitch_mode = stitch_mode
        self._stitched_dataset_name = stitched_dataset_name or self.dataset_name

        os.makedirs(self.data_dir, exist_ok=True)

        # Per-env state (numpy arrays for vectorized access)
        self.step_counters = np.zeros(self.num_envs, dtype=np.int64)
        self.success_flags = np.zeros(self.num_envs, dtype=np.bool_)
        self.active_episodes = np.zeros(self.num_envs, dtype=np.bool_)
        self._episode_started = np.zeros(self.num_envs, dtype=np.bool_)
        self._frame_counts = np.zeros(self.num_envs, dtype=np.int64)

        # Symbolic action context (per-env)
        self.hl_actions: list[str] = [""] * self.num_envs
        self.hl_args_dict: list[Any] = [{} for _ in range(self.num_envs)]
        self.ll_actions: list[str] = [""] * self.num_envs
        self.ll_args_dict: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self._cached_hl_args_json: list[str] = [""] * self.num_envs
        self._cached_ll_args_json: list[str] = [""] * self.num_envs
        self._cached_task_descriptions: list[str] = ["manipulation"] * self.num_envs

        # Pending raw policy action (staged by ``set_pending_actions_batched``)
        self._pending_actions: list[np.ndarray | None] = [None] * self.num_envs

        # Pending pd_mode (staged by ``set_pending_pd_modes_batched``). NaN
        # until something stages one, so a run whose gains never switch is
        # distinguishable from one sitting in the compliant mode (0.0).
        self._pending_pd_modes: list[float] = [float("nan")] * self.num_envs

        # One built-but-undispatched frame per env.  Frames are held back a
        # single record call so the action block sampled on call k+1 lands on
        # the observation sampled on call k — see the alignment note in the
        # class docstring.
        self._pending_frames: list[dict[str, Any] | None] = [None] * self.num_envs

        # When False, each frame is dispatched immediately with its own action
        # block (no deferral).  Use for TAMP replay recording where the latched
        # joint_pos_target at record time already describes the command taken
        # FROM the current observation, matching the GT dataset convention.
        self.defer_actions: bool = True

        # Per-env delta tracking
        self.previous_ee_poses: list[np.ndarray | None] = [None] * self.num_envs

        # Wrist and EE bodies (resolved against the first articulation)
        self.wrist_body_idx: int | None = None
        self._init_wrench_sensor()
        self.ee_body_idx: int | None = self._resolve_ee_body_idx()

        # Width of the recorded PD-gain vectors (arm + gripper joints)
        self._n_joints = self._get_joint_count()
        self._object_names = (
            list(self.scene.rigid_objects.keys())
            if self.rich_schema and hasattr(self.scene, "rigid_objects")
            else []
        )
        robot_name = next(iter(self.scene.articulations.keys()), None)
        robot = self.scene.articulations[robot_name] if robot_name is not None else None
        self._robot_link_names = (
            list(getattr(robot, "body_names", ())) if self.rich_schema else []
        )
        self._runtime_feature_keys = self._discover_runtime_feature_keys()

        # Cameras
        self._camera_names = self._get_camera_names()
        self._cam_height, self._cam_width = self._get_camera_resolution()

        # Feature schema
        features = self._build_features_schema()
        self._features_tabular = {k: v for k, v in features.items() if v.get("dtype") != "video"}
        self._features_video = {k: v for k, v in features.items() if v.get("dtype") == "video"}
        self._cam_configs: dict[str, tuple[int, int]] = {}
        for key, feat in self._features_video.items():
            info = feat.get("info", {})
            self._cam_configs[key] = (
                int(info.get("video.width", self._cam_width)),
                int(info.get("video.height", self._cam_height)),
            )

        # Async frame building (overlaps with the next sim step)
        self._frame_build_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="framebuild")
        self._pending_build_future: Future | None = None

        # Spawn one writer subprocess per shard
        self._writer_queues: list[mp.Queue] = []
        self._writers: list[_ShardWriterProcess] = []
        staging_root = Path(self.data_dir) / "_staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        for k in range(self.num_shards):
            shard_root = Path(self.data_dir) / f"{self.dataset_name}__shard_{k:03d}"
            q: mp.Queue = mp.Queue(maxsize=400)
            w = _ShardWriterProcess(
                cmd_queue=q,
                shard_root=shard_root,
                staging_root=staging_root,
                dataset_name=f"{self.dataset_name}__shard_{k:03d}",
                fps=self.fps,
                features_tabular=self._features_tabular,
                features_video=self._features_video,
                video_codec=self._video_codec,
                shard_idx=k,
            )
            w.start()
            self._writer_queues.append(q)
            self._writers.append(w)

        self._staging_root = staging_root
        self._finalized = False
        self.recent_save_times: list[float] = []

        # Saved episodes in save order, as (shard, env_idx, that env's episode
        # ordinal). Nothing in the dataset itself identifies which env produced
        # an episode, so this is what :meth:`merged_episode_index_map` replays to
        # name them.
        self._saved_episodes: list[tuple[int, int, int]] = []
        # Episodes of each env that reached save_episode, saved or dropped. Kept
        # separate from the entries above so a dropped episode consumes an
        # ordinal instead of shifting the env's later episodes.
        self._env_episode_ordinals: list[int] = [0] * self.num_envs

        print("IsaacDataRecorderLeRobot initialized (sharded)")
        print(f"  Dataset:    {self.dataset_name}")
        print(f"  Location:   {self.data_dir}")
        print(f"  num_envs:   {self.num_envs}")
        print(f"  num_shards: {self.num_shards} (shard_size={self.shard_size})")
        print(f"  fps:        {self.fps}")
        print(f"  cameras:    {self._camera_names}")

    # ------------------------------------------------------------------
    # IsaacDataRecorderBase API
    # ------------------------------------------------------------------

    def clear_env_buffer(self, env_idx: int):
        self.reset_env_state(env_idx)

    def append_step(
        self,
        env_idx: int,
        action,
        reward,
        terminated,
        truncated,
        success=None,
        fail=None,
    ):
        """Stash a single env's raw policy action (legacy per-env API).

        Prefer :meth:`set_pending_actions_batched` for vectorized rollouts.
        """
        if action is None:
            self._pending_actions[env_idx] = None
        elif isinstance(action, np.ndarray):
            self._pending_actions[env_idx] = action.astype(np.float32, copy=True)
        else:
            self._pending_actions[env_idx] = np.asarray(action, dtype=np.float32)
        if success is not None:
            self.success_flags[env_idx] = bool(success)

    def append_obs(self, env_idx: int, obs):
        """Legacy per-env shim.

        ``RecordEpisode`` calls this once per env after each step (and at
        reset time).  The vectorized fast path (``record_step_batched``) does
        a single GPU prefetch for all envs instead of one transfer per env,
        so prefer routing through :meth:`record_step_batched` if you can.
        """
        self.record_step_batched([env_idx])

    @property
    def num_steps(self) -> list[int]:
        return [int(c) for c in self._frame_counts]

    def flush_env(self, env_idx: int, save: bool = True):
        if save:
            self.save_episode(env_idx)
        else:
            self._discard_env(env_idx)

    def close(self, clean: bool = True):
        self.finalize()

    # ------------------------------------------------------------------
    # Vectorized API
    # ------------------------------------------------------------------

    def set_pending_actions_batched(self, actions: Any):
        """Stash raw policy actions for every env in one call."""
        if actions is None:
            return
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        for i in range(min(self.num_envs, actions.shape[0])):
            self._pending_actions[i] = actions[i].copy()

    def set_pending_pd_modes_batched(self, pd_modes: Any):
        """Stash the pd_mode in effect in every env this step.

        This is the binary mode the recorded gains reflect (0 compliant, 1
        stiff), not the continuous value a policy may have predicted; it is
        stashed rather than read off the scene because only the caller
        switching gains knows which mode they stand for. Envs left unstaged
        record NaN — "no mode is known" rather than 0.0, which is a real mode.
        """
        if pd_modes is None:
            return
        if isinstance(pd_modes, torch.Tensor):
            pd_modes = pd_modes.detach().cpu().numpy()
        arr = np.asarray(pd_modes, dtype=np.float32).reshape(-1)
        for i in range(min(self.num_envs, arr.shape[0])):
            self._pending_pd_modes[i] = float(arr[i])

    def set_success_flags_batched(self, success: Any):
        """Stash per-env episode success flags."""
        if success is None:
            return
        if isinstance(success, torch.Tensor):
            success = success.detach().cpu().numpy()
        arr = np.asarray(success).astype(bool).reshape(-1)
        n = min(self.num_envs, arr.shape[0])
        # Use OR so a True sticks once observed within the episode.
        self.success_flags[:n] |= arr[:n]

    def update_symbolic_actions(
        self,
        env_idx: int,
        hl_action: str,
        hl_args: Any,
        ll_action: str,
        ll_args: dict[str, Any],
    ):
        """Update per-env symbolic action context (cached JSON for speed)."""
        self.hl_actions[env_idx] = hl_action
        self.hl_args_dict[env_idx] = hl_args if hl_args else {}
        self.ll_actions[env_idx] = ll_action
        self.ll_args_dict[env_idx] = ll_args if ll_args else {}
        self._cached_hl_args_json[env_idx] = json.dumps(hl_args) if hl_args else ""
        self._cached_ll_args_json[env_idx] = (
            json.dumps(self._to_serializable(ll_args)) if ll_args else ""
        )
        task = f"{hl_action}"
        if hl_args:
            task += f" {hl_args}"
        self._cached_task_descriptions[env_idx] = task if task.strip() else "manipulation"

    def write_success(self, env_idx: int, success: bool):
        if success:
            self.success_flags[env_idx] = True

    def record_step(self, env_idx: int = 0):
        """Legacy single-env entry point (back-compat with old call sites)."""
        self.record_step_batched([env_idx])

    def record_step_batched(self, env_indices: Sequence[int]):
        """Record one frame for each env in ``env_indices``.

        Pipeline (per call):
        1. Block on the previous async frame-build so buffers stay coherent.
        2. Increment per-env step counters; filter to envs due for recording.
        3. One batched GPU->CPU prefetch (joint/EE/wrench + uint8 RGB on GPU).
        4. Snapshot previous state for delta computations; advance previous
           state arrays eagerly so the next call sees fresh values.
        5. Submit frame building + per-env message dispatch to the background
           thread; it overlaps with the next ``env.step``.
        """
        if self._pending_build_future is not None:
            self._pending_build_future.result()
            self._pending_build_future = None

        if not env_indices:
            return

        recording_envs: list[int] = []
        for env_idx in env_indices:
            if env_idx < 0 or env_idx >= self.num_envs:
                continue
            self.step_counters[env_idx] += 1
            if self.step_counters[env_idx] % self.record_every_n_steps == 0:
                recording_envs.append(int(env_idx))

        if not recording_envs:
            return

        cache = self._prefetch_scene_data()

        is_first_flags = {}
        for env_idx in recording_envs:
            is_first = not self.active_episodes[env_idx]
            is_first_flags[env_idx] = is_first
            if is_first:
                self.active_episodes[env_idx] = True

        # Snapshot prev EE poses, then advance them for the next call.
        prev_ee_snap: dict[int, np.ndarray | None] = {
            i: (None if self.previous_ee_poses[i] is None else self.previous_ee_poses[i].copy())
            for i in recording_envs
        }
        ee_pose_all = cache.get("ee_pose_b")
        if ee_pose_all is not None:
            for env_idx in recording_envs:
                self.previous_ee_poses[env_idx] = ee_pose_all[env_idx].copy()

        # Consume pending actions atomically (move-from), then advance. The
        # pd_mode command is staged separately but has the same lifetime, so it
        # is snapshotted here too rather than read on the build thread.
        pending_snap: dict[int, np.ndarray | None] = {
            i: self._pending_actions[i] for i in recording_envs
        }
        pd_mode_snap: dict[int, float] = {i: self._pending_pd_modes[i] for i in recording_envs}
        for env_idx in recording_envs:
            self._pending_actions[env_idx] = None
            self._pending_pd_modes[env_idx] = float("nan")

        self._pending_build_future = self._frame_build_pool.submit(
            self._build_and_dispatch_frames,
            cache,
            recording_envs,
            is_first_flags,
            prev_ee_snap,
            pending_snap,
            pd_mode_snap,
        )

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def save_episode(self, env_idx: int = 0):
        """Close ``env_idx``'s episode and route ``end_episode`` to its shard."""
        if self._pending_build_future is not None:
            self._pending_build_future.result()
            self._pending_build_future = None

        # Counted before the early returns below: one call is one finished
        # episode whether or not it holds frames, which is what keeps the
        # ordinal aligned with the harness's per-env episode counter.
        nth = self._env_episode_ordinals[env_idx]
        self._env_episode_ordinals[env_idx] = nth + 1

        if not self.active_episodes[env_idx]:
            return

        # Release the held frame as the terminal row before counting frames —
        # a one-record-call episode has its only frame still pending here.
        self._flush_pending_frame(env_idx)

        if int(self._frame_counts[env_idx]) == 0:
            self._discard_env(env_idx)
            return

        success = bool(self.success_flags[env_idx])
        shard = int(env_idx) // self.shard_size
        self._writer_queues[shard].put(("end_episode", int(env_idx), success, None))
        self._saved_episodes.append((shard, int(env_idx), nth))
        self._episode_started[env_idx] = False
        self._frame_counts[env_idx] = 0
        self.active_episodes[env_idx] = False
        self.reset_env_state(env_idx)

    @property
    def merged_dataset_root(self) -> Path | None:
        """Directory of the stitched dataset, or ``None`` when not stitching."""
        if self._stitch_mode == "none":
            return None
        return Path(self.data_dir) / self._stitched_dataset_name

    def merged_episode_index_map(self) -> dict[tuple[int, int], int]:
        """Map ``(env_idx, that env's n-th episode)`` to stitched episode index.

        Replays how :func:`~toyblocks.utils.lerobot_stitch.stitch_lerobot_shards`
        numbers episodes: shards in ascending index order, and within a shard the
        order they were saved. An env that finishes early therefore takes a lower
        index than lower-numbered envs sharing its shard, which is why the index
        cannot be derived from ``env_idx`` alone. Envs running several episodes
        each are handled the same way; the ordinal is the env's own episode count
        (dropped episodes still consume one), so it lines up with the harness's
        per-env counter and an episode with no frames is simply absent here
        rather than lending its index to the env's next episode.

        Call after :meth:`finalize` — episodes saved later shift the indices of
        every higher shard. Empty when ``stitch_mode="none"`` (episode indices
        then stay shard-local).
        """
        if self._stitch_mode == "none":
            return {}
        per_shard: dict[int, list[tuple[int, int]]] = {}
        for shard, env_idx, nth in self._saved_episodes:
            per_shard.setdefault(shard, []).append((env_idx, nth))

        mapping: dict[tuple[int, int], int] = {}
        global_idx = 0
        for shard in sorted(per_shard):
            for env_idx, nth in per_shard[shard]:
                mapping[(env_idx, nth)] = global_idx
                global_idx += 1
        return mapping

    def _discard_env(self, env_idx: int):
        """Drop any in-flight frames for ``env_idx`` without saving."""
        if self._episode_started[env_idx]:
            shard = int(env_idx) // self.shard_size
            self._writer_queues[shard].put(("discard_episode", int(env_idx)))
        self._episode_started[env_idx] = False
        self._frame_counts[env_idx] = 0
        self.active_episodes[env_idx] = False
        self.reset_env_state(env_idx)

    def reset_env_state(self, env_idx: int):
        """Reset per-env tracking (does not touch the writer subprocess)."""
        self.step_counters[env_idx] = 0
        self.success_flags[env_idx] = False
        self.previous_ee_poses[env_idx] = None
        self.hl_actions[env_idx] = ""
        self.hl_args_dict[env_idx] = {}
        self.ll_actions[env_idx] = ""
        self.ll_args_dict[env_idx] = {}
        self._cached_hl_args_json[env_idx] = ""
        self._cached_ll_args_json[env_idx] = ""
        self._cached_task_descriptions[env_idx] = "manipulation"
        self._pending_actions[env_idx] = None
        self._pending_frames[env_idx] = None

    def finalize(self):
        """Save in-flight episodes, drain shards, optionally stitch."""
        if self._finalized:
            return

        if self._pending_build_future is not None:
            try:
                self._pending_build_future.result()
            finally:
                self._pending_build_future = None

        for env_idx in range(self.num_envs):
            if self.active_episodes[env_idx]:
                self.save_episode(env_idx)

        for q in self._writer_queues:
            q.put(("finalize",))

        for w in self._writers:
            w.join(timeout=600)
            if w.is_alive():
                print(
                    f"[IsaacDataRecorderLeRobot] WARNING: writer {w.name} "
                    f"still alive after 600s, terminating",
                    flush=True,
                )
                w.terminate()
                w.join(timeout=10)

        self._frame_build_pool.shutdown(wait=False)
        self._finalized = True

        if self._stitch_mode != "none":
            self._stitch_shards()

    def _stitch_shards(self):
        try:
            from toyblocks.utils.lerobot_stitch import stitch_lerobot_shards

            stitch_lerobot_shards(
                run_dir=self.data_dir,
                shard_pattern=f"{self.dataset_name}__shard_*",
                merged_name=self._stitched_dataset_name,
                mode=self._stitch_mode,
            )
        except Exception as e:
            print(
                f"[IsaacDataRecorderLeRobot] stitch failed: {e} (shards remain at {self.data_dir})",
                flush=True,
            )
            import traceback

            traceback.print_exc()

    # ------------------------------------------------------------------
    # Scene introspection / schema
    # ------------------------------------------------------------------

    def _init_wrench_sensor(self):
        try:
            robot_name = next(iter(self.scene.articulations.keys()), None)
            if robot_name is None:
                return
            robot = self.scene.articulations[robot_name]
            if hasattr(robot, "body_names"):
                self.wrist_body_idx = robot.body_names.index(self.wrist_body_name)
        except (ValueError, StopIteration):
            self.wrist_body_idx = None

    def _resolve_ee_body_idx(self) -> int | None:
        """Index of the body recorded as ``observation.state.ee_position``.

        Mirrors :meth:`~toyblocks.tasks.base_env.BaseEnv._resolve_ee_body_idx`:
        the recorded pose has to come from the link the robot config names, or
        it describes a different point on the arm than the ``ee_pos`` the policy
        is fed. Only a caller that names no link at all gets the last body in
        the chain, which is what this recorder used before the name reached it.
        """
        robot_name = next(iter(self.scene.articulations.keys()), None)
        if robot_name is None:
            return None
        names = list(getattr(self.scene.articulations[robot_name], "body_names", []) or [])
        if not names:
            return None
        if self.ee_body_name is None:
            print(
                f"[IsaacDataRecorderLeRobot] WARNING: no ee_body_name given; recording "
                f"observation.state.ee_position from the last body '{names[-1]}'"
            )
            return len(names) - 1
        if self.ee_body_name not in names:
            raise ValueError(
                f"ee_body_name '{self.ee_body_name}' not found in articulation body names: {names}"
            )
        return names.index(self.ee_body_name)

    def _get_joint_count(self, default: int = 7) -> int:
        """Number of articulation joints, i.e. the width of the PD-gain vectors."""
        try:
            robot_name = next(iter(self.scene.articulations.keys()), None)
            if robot_name is None:
                return default
            return len(self.scene.articulations[robot_name].joint_names)
        except (AttributeError, StopIteration, TypeError):
            return default

    def _discover_runtime_feature_keys(self) -> set[str]:
        """Return optional metadata fields observable from the live replay env."""
        if not self.rich_schema or self._runtime_env is None:
            return set()
        keys: set[str] = set()
        cfg = getattr(self._runtime_env, "cfg", None)
        randomizations = getattr(self._runtime_env, "randomizations", None)
        if getattr(cfg, "scene_preset_id", None) is not None:
            keys.add("scene_id")
        if getattr(cfg, "robot_id", None) is not None:
            keys.add("robot_id")
        if getattr(cfg, "replay_block_side_length", None) is not None or (
            randomizations and randomizations.get("block_sizes")
        ):
            keys.add("observation.state.cube_scale")
        if randomizations and randomizations.get("friction"):
            keys.add("observation.state.friction_properties")
            keys.add("observation.state.table_friction")
        elif getattr(cfg, "randomize_friction", False) and hasattr(
            self._runtime_env, "block_friction"
        ):
            restitution_range = getattr(cfg, "block_restitution_range", None)
            if (
                isinstance(restitution_range, (tuple, list))
                and len(restitution_range) == 2
                and restitution_range[0] == restitution_range[1]
            ):
                keys.add("observation.state.friction_properties")
        if getattr(cfg, "randomize_friction", False) and hasattr(
            self._runtime_env, "table_friction"
        ):
            keys.add("observation.state.table_friction")
        if randomizations and randomizations.get("table_height") is not None:
            keys.add("observation.state.table_height_delta")
        if getattr(self._runtime_env, "num_scene_profiles", None) or getattr(
            self._runtime_env, "MAX_NON_SIM_STATE_RANDOMIZATIONS", None
        ):
            keys.add("observation.state.profile_id")
        if self._object_names:
            # Live PhysX masses, not tied to any randomization config -- mass
            # is a fixed spawn-time constant today, but this reports whatever
            # the sim actually holds rather than assuming that.
            keys.add("observation.state.object_mass")
            if any(name in _TABLE_OBJECT_NAMES for name in self._object_names):
                keys.add("observation.state.table_mass")
        return keys

    def _get_camera_names(self) -> list[str]:
        from isaaclab.sensors.camera import Camera

        names = []
        for name, sensor in self.scene.sensors.items():
            if isinstance(sensor, Camera) and "tactile" not in name.lower():
                names.append(name)
        return names

    def _get_camera_resolution(self) -> tuple[int, int]:
        from isaaclab.sensors.camera import Camera

        for _, sensor in self.scene.sensors.items():
            if isinstance(sensor, Camera) and hasattr(sensor, "cfg"):
                return int(sensor.cfg.height), int(sensor.cfg.width)
        return (480, 640)

    def _build_features_schema(self) -> dict[str, dict]:
        height, width = self._cam_height, self._cam_width
        features: dict[str, dict] = {
            "is_first": {"dtype": "bool", "shape": (1,), "names": None},
            "is_last": {"dtype": "bool", "shape": (1,), "names": None},
            "observation.state.gripper_position": {
                "dtype": "float32",
                "shape": (1,),
                "names": {"axes": ["gripper"]},
            },
            "observation.state.ee_position": {
                "dtype": "float32",
                "shape": (6,),
                "names": {"axes": ["x", "y", "z", "roll", "pitch", "yaw"]},
            },
            "observation.state.joint_position": {
                "dtype": "float32",
                "shape": (7,),
                "names": {"axes": [f"joint_{i}" for i in range(7)]},
            },
            "observation.state.joint_velocity": {
                "dtype": "float32",
                "shape": (7,),
                "names": {"axes": [f"joint_{i}" for i in range(7)]},
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (8,),
                "names": {"axes": [f"joint_{i}" for i in range(7)] + ["gripper"]},
            },
            "observation.state.wrench": {
                "dtype": "float32",
                "shape": (6,),
                "names": {"axes": ["fx", "fy", "fz", "tx", "ty", "tz"]},
            },
            "observation.state.current_stiffness": {
                "dtype": "float32",
                "shape": (self._n_joints,),
                "names": {"axes": [f"joint_{i}" for i in range(self._n_joints)]},
            },
            "observation.state.current_damping": {
                "dtype": "float32",
                "shape": (self._n_joints,),
                "names": {"axes": [f"joint_{i}" for i in range(self._n_joints)]},
            },
            "observation.state.current_effort_limit": {
                "dtype": "float32",
                "shape": (self._n_joints,),
                "names": {"axes": [f"joint_{i}" for i in range(self._n_joints)]},
            },
            "action.gripper_position": {
                "dtype": "float32",
                "shape": (1,),
                "names": {"axes": ["gripper"]},
            },
            "action.ee_position": {
                "dtype": "float32",
                "shape": (6,),
                "names": {"axes": ["x", "y", "z", "roll", "pitch", "yaw"]},
            },
            "action.joint_position": {
                "dtype": "float32",
                "shape": (7,),
                "names": {"axes": [f"joint_{i}" for i in range(7)]},
            },
            "action.pd_mode": {
                "dtype": "float32",
                "shape": (1,),
                "names": {"axes": ["pd_mode"]},
            },
            "action.is_valid": {"dtype": "bool", "shape": (1,), "names": None},
            "action.high_level_action": {
                "dtype": "string",
                "shape": (1,),
                "names": None,
            },
            "action.high_level_args": {
                "dtype": "string",
                "shape": (1,),
                "names": None,
            },
            "action.low_level_action": {
                "dtype": "string",
                "shape": (1,),
                "names": None,
            },
            "action.low_level_args": {
                "dtype": "string",
                "shape": (1,),
                "names": None,
            },
            "is_episode_successful": {
                "dtype": "bool",
                "shape": (1,),
                "names": None,
            },
            "error": {"dtype": "string", "shape": (1,), "names": None},
        }
        if self.rich_schema:
            joint_axes = {"axes": [f"joint_{i}" for i in range(7)]}
            all_joint_axes = {"axes": [f"joint_{i}" for i in range(self._n_joints)]}
            features.update(
                {
                    "observation.state.joint_acceleration": {
                        "dtype": "float32",
                        "shape": (7,),
                        "names": joint_axes,
                    },
                    "observation.state.joint_effort": {
                        "dtype": "float32",
                        "shape": (7,),
                        "names": joint_axes,
                    },
                    "observation.state.current_velocity_limit": {
                        "dtype": "float32",
                        "shape": (self._n_joints,),
                        "names": all_joint_axes,
                    },
                    "observation.state.current_torque": {
                        "dtype": "float32",
                        "shape": (self._n_joints,),
                        "names": all_joint_axes,
                    },
                    "action.gripper_raw": {
                        "dtype": "float32",
                        "shape": (1,),
                        "names": {"axes": ["gripper_raw"]},
                    },
                    "action.joint_target": {
                        "dtype": "float32",
                        "shape": (7,),
                        "names": joint_axes,
                    },
                    "action.relative_joint_target": {
                        "dtype": "float32",
                        "shape": (7,),
                        "names": joint_axes,
                    },
                    "action": {
                        "dtype": "float32",
                        "shape": (9,),
                        "names": {
                            "axes": [
                                *[f"joint_{i}" for i in range(7)],
                                "gripper",
                                "hard_config",
                            ]
                        },
                    },
                }
            )
            pose_feature = {
                "dtype": "float32",
                "shape": (7,),
                "names": {"axes": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
            }
            for obj_name in self._object_names:
                features[f"observation.state.object_pose.{obj_name}"] = pose_feature
            for link_name in self._robot_link_names:
                features[f"robot.poses.{link_name}"] = pose_feature
            for cam_name in self._camera_names:
                features[f"observation.camera_pose.{cam_name}"] = pose_feature
                features[f"observation.camera_intrinsics.{cam_name}"] = {
                    "dtype": "float32",
                    "shape": (9,),
                    "names": {
                        "axes": [
                            "fx",
                            "s",
                            "cx",
                            "zero1",
                            "fy",
                            "cy",
                            "zero2",
                            "zero3",
                            "one",
                        ]
                    },
                }
            optional_runtime_features = {
                "scene_id": {"dtype": "string", "shape": (1,), "names": None},
                "robot_id": {"dtype": "string", "shape": (1,), "names": None},
                "observation.state.cube_scale": {
                    "dtype": "float32",
                    "shape": (1,),
                    "names": None,
                },
                "observation.state.table_height_delta": {
                    "dtype": "float32",
                    "shape": (1,),
                    "names": None,
                },
                "observation.state.friction_properties": {
                    "dtype": "float32",
                    "shape": (3,),
                    "names": {
                        "axes": [
                            "static_friction",
                            "dynamic_friction",
                            "restitution",
                        ]
                    },
                },
                "observation.state.table_friction": {
                    "dtype": "float32",
                    "shape": (1,),
                    "names": None,
                },
                "observation.state.profile_id": {
                    "dtype": "int64",
                    "shape": (1,),
                    "names": None,
                },
                "observation.state.object_mass": {
                    "dtype": "float32",
                    "shape": (1,),
                    "names": None,
                },
                "observation.state.table_mass": {
                    "dtype": "float32",
                    "shape": (1,),
                    "names": None,
                },
            }
            for key in self._runtime_feature_keys:
                features[key] = optional_runtime_features[key]
        if self._action_dim is not None:
            features["action.policy"] = {
                "dtype": "float32",
                "shape": (int(self._action_dim),),
                "names": {"axes": [f"d{i}" for i in range(int(self._action_dim))]},
            }

        for cam_name in self._camera_names:
            features[f"observation.images.{cam_name}"] = {
                "dtype": "video",
                "shape": [height, width, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.fps": float(self.fps),
                    "video.height": height,
                    "video.width": width,
                    "video.channels": 3,
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }
            features[f"observation.depth.{cam_name}"] = {
                "dtype": "video",
                "shape": [height, width, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.fps": float(self.fps),
                    "video.height": height,
                    "video.width": width,
                    "video.channels": 3,
                    "video.is_depth_map": True,
                    "has_audio": False,
                },
            }
        return features

    # ------------------------------------------------------------------
    # Scene prefetch + frame build (TAMP-style batched pipeline)
    # ------------------------------------------------------------------

    def _prefetch_scene_data(self) -> dict:
        """One batched GPU->CPU prefetch covering all envs.

        - Concatenates ``joint_pos`` and ``joint_pos_target`` into a single
          GPU tensor before a single ``.cpu()`` (halves the host-side latency
          of small tensor transfers).
        - Converts RGB images to uint8 on the GPU before transfer to avoid
          large float32 intermediate copies.
        """
        cache: dict[str, Any] = {}

        robot_name = next(iter(self.scene.articulations.keys()), None)
        cache["robot_name"] = robot_name

        if robot_name is not None:
            art = self.scene.articulations[robot_name]
            d = art.data
            n_joints = d.joint_pos.shape[-1]
            jpt = d.joint_pos_target if hasattr(d, "joint_pos_target") else d.joint_pos
            # All per-joint blocks ride the same transfer; the PD gains are only
            # meaningful next to the joint state they were applied to anyway.
            block_names = [
                "joint_pos",
                "joint_pos_target",
                "joint_stiffness",
                "joint_damping",
                "joint_effort_limits",
                "joint_vel",
            ]
            robot_tensors = [
                d.joint_pos,
                jpt,
                d.joint_stiffness,
                d.joint_damping,
                d.joint_effort_limits,
                d.joint_vel,
            ]
            if self.rich_schema:
                block_names.extend(
                    [
                        "joint_acc",
                        "applied_torque",
                        "joint_vel_limits",
                    ]
                )
                robot_tensors.extend(
                    [
                        d.joint_acc,
                        d.applied_torque,
                        d.joint_vel_limits,
                    ]
                )
            robot_block_gpu = torch.cat(
                robot_tensors,
                dim=-1,
            )
            robot_block = robot_block_gpu.cpu().numpy().astype(np.float32)
            for k, name in enumerate(block_names):
                cache[name] = robot_block[:, k * n_joints : (k + 1) * n_joints]

            if self.ee_body_idx is not None:
                # Base pose rides along so the frame change costs no extra transfer.
                ee_block = (
                    torch.cat(
                        [
                            d.body_link_pose_w[:, self.ee_body_idx, :7],
                            d.root_pos_w,
                            d.root_quat_w,
                        ],
                        dim=-1,
                    )
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                cache["ee_pose_b"] = world_pose_to_local(
                    ee_block[:, :7], ee_block[:, 7:10], ee_block[:, 10:14]
                )
                cache["base_pos_w"] = ee_block[:, 7:10]
                cache["base_quat_w"] = ee_block[:, 10:14]

            if self.rich_schema:
                if "base_pos_w" not in cache:
                    base_pose = (
                        torch.cat([d.root_pos_w, d.root_quat_w], dim=-1)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    cache["base_pos_w"] = base_pose[:, :3]
                    cache["base_quat_w"] = base_pose[:, 3:7]

                link_poses_w = (
                    d.body_link_pose_w[:, :, :7].cpu().numpy().astype(np.float32)
                )
                if link_poses_w.shape[1] != len(self._robot_link_names):
                    raise RuntimeError(
                        "robot body pose count does not match discovered link names"
                    )
                link_poses_b = np.empty_like(link_poses_w)
                for link_idx in range(link_poses_w.shape[1]):
                    link_poses_b[:, link_idx] = world_pose_to_local(
                        link_poses_w[:, link_idx],
                        cache["base_pos_w"],
                        cache["base_quat_w"],
                    )
                cache["robot_link_poses_b"] = link_poses_b

                object_poses_b: dict[str, np.ndarray] = {}
                for obj_name in self._object_names:
                    obj = self.scene.rigid_objects.get(obj_name)
                    if obj is None:
                        continue
                    pose_w = obj.data.root_pose_w
                    if pose_w.ndim == 1:
                        pose_w = pose_w.reshape(1, -1)
                    pose_w_np = pose_w[:, :7].cpu().numpy().astype(np.float32)
                    object_poses_b[obj_name] = world_pose_to_local(
                        pose_w_np,
                        cache["base_pos_w"][: pose_w_np.shape[0]],
                        cache["base_quat_w"][: pose_w_np.shape[0]],
                    )
                cache["object_poses_b"] = object_poses_b

                # Read the live PhysX materials/masses rather than reconstructing
                # them from the spawn-time randomization config. Replay can
                # overwrite those properties per episode after reset.
                for obj_name in self._object_names:
                    obj = self.scene.rigid_objects.get(obj_name)
                    if obj is None:
                        continue
                    is_table = obj_name in _TABLE_OBJECT_NAMES
                    material_key = (
                        "table_material_properties" if is_table else "block_material_properties"
                    )
                    if material_key not in cache:
                        with contextlib.suppress(Exception):
                            materials = obj.root_physx_view.get_material_properties()
                            if isinstance(materials, torch.Tensor):
                                materials = materials.detach().cpu().numpy()
                            materials = np.asarray(materials, dtype=np.float32)
                            if materials.ndim == 3 and materials.shape[-1] >= 3:
                                cache[material_key] = materials[:, 0, :3].copy()
                    mass_key = "table_mass" if is_table else "block_mass"
                    if mass_key not in cache:
                        with contextlib.suppress(Exception):
                            masses = obj.root_physx_view.get_masses()
                            if isinstance(masses, torch.Tensor):
                                masses = masses.detach().cpu().numpy()
                            masses = np.asarray(masses, dtype=np.float32).reshape(
                                masses.shape[0], -1
                            )
                            cache[mass_key] = masses[:, 0].copy()

            if self.wrist_body_idx is not None:
                with contextlib.suppress(Exception):
                    cache["wrenches"] = (
                        d.body_incoming_joint_wrench_b[:, self.wrist_body_idx]
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

        for cam_name in self._camera_names:
            if cam_name not in self.scene.sensors:
                continue
            sensor = self.scene.sensors[cam_name]
            if not (hasattr(sensor, "data") and hasattr(sensor.data, "output")):
                continue
            output = sensor.data.output

            if "rgb" in output:
                rgb_gpu = output["rgb"]
                if rgb_gpu.shape[-1] == 4:
                    rgb_gpu = rgb_gpu[..., :3]
                if rgb_gpu.dtype != torch.uint8:
                    if rgb_gpu.is_floating_point() and rgb_gpu.max().item() <= 1.0:
                        rgb_gpu = (rgb_gpu * 255).to(torch.uint8)
                    else:
                        rgb_gpu = rgb_gpu.to(torch.uint8)
                cache[f"cam_rgb_{cam_name}"] = rgb_gpu.cpu().numpy()

            depth_src = None
            if "depth" in output:
                depth_src = output["depth"]
            elif "distance_to_image_plane" in output:
                depth_src = output["distance_to_image_plane"]
            if depth_src is not None:
                cache[f"cam_depth_{cam_name}"] = depth_src.cpu().numpy().astype(np.float32)

            if self.rich_schema:
                cam_data = sensor.data
                with contextlib.suppress(Exception):
                    cam_pose_w = np.concatenate(
                        [
                            cam_data.pos_w.cpu().numpy().astype(np.float32),
                            cam_data.quat_w_world.cpu().numpy().astype(np.float32),
                        ],
                        axis=-1,
                    )
                    if "base_pos_w" in cache:
                        cache[f"cam_pose_b_{cam_name}"] = world_pose_to_local(
                            cam_pose_w,
                            cache["base_pos_w"][: cam_pose_w.shape[0]],
                            cache["base_quat_w"][: cam_pose_w.shape[0]],
                        )
                    else:
                        cache[f"cam_pose_b_{cam_name}"] = cam_pose_w
                    cache[f"cam_intrinsics_{cam_name}"] = (
                        cam_data.intrinsic_matrices.cpu().numpy().astype(np.float32)
                    )

        if self.rich_schema and self._runtime_env is not None:
            for name in ("block_friction", "table_friction"):
                value = getattr(self._runtime_env, name, None)
                if isinstance(value, torch.Tensor):
                    cache[name] = value.detach().cpu().numpy().astype(np.float32)

        return cache

    # ------------------------------------------------------------------
    # State/action alignment
    # ------------------------------------------------------------------
    #
    # Every field below is sampled *after* ``env.step``, so on record call k it
    # describes the command that drove s_{k-1} -> s_k.  Dispatch is deferred one
    # call so these land on the row holding s_{k-1}, giving each row the observed
    # state paired with the action taken *in* that state.

    _ACTION_NUMERIC_FIELDS: dict[str, tuple[int, ...]] = {
        "action.joint_position": (7,),
        "action.gripper_position": (1,),
        "action.ee_position": (6,),
        "action.pd_mode": (1,),
    }
    _RICH_ACTION_NUMERIC_FIELDS: dict[str, tuple[int, ...]] = {
        "action.gripper_raw": (1,),
        "action.joint_target": (7,),
        "action.relative_joint_target": (7,),
        "action": (9,),
    }

    _ACTION_STRING_FIELDS: tuple[str, ...] = (
        "action.high_level_action",
        "action.high_level_args",
        "action.low_level_action",
        "action.low_level_args",
    )

    def _transfer_action_fields(self, src: dict[str, Any], dst: dict[str, Any]):
        """Move the action block of *src* onto *dst*, leaving observations alone."""
        numeric_fields = dict(self._ACTION_NUMERIC_FIELDS)
        if self.rich_schema:
            numeric_fields.update(self._RICH_ACTION_NUMERIC_FIELDS)
        keys = (*numeric_fields, *self._ACTION_STRING_FIELDS, "action.policy")
        for key in keys:
            if key in src:
                dst[key] = src[key]

    def _clear_action_fields(self, frame: dict[str, Any]):
        """Blank the action block of a terminal frame — no action was taken in it."""
        numeric_fields = dict(self._ACTION_NUMERIC_FIELDS)
        if self.rich_schema:
            numeric_fields.update(self._RICH_ACTION_NUMERIC_FIELDS)
        for key, shape in numeric_fields.items():
            frame[key] = np.zeros(shape, dtype=np.float32)
        for key in self._ACTION_STRING_FIELDS:
            frame[key] = ""
        if self._action_dim is not None:
            frame["action.policy"] = np.zeros(self._action_dim, dtype=np.float32)
        frame["action.is_valid"] = np.array([False], dtype=np.bool_)

    def _build_and_dispatch_frames(
        self,
        cache: dict,
        recording_envs: list[int],
        is_first_flags: dict[int, bool],
        prev_ee_snap: dict[int, np.ndarray | None],
        pending_snap: dict[int, np.ndarray | None],
        pd_mode_snap: dict[int, float],
    ):
        """Build per-env frames and route them to the correct shard queue."""
        for env_idx in recording_envs:
            frame = self._build_frame(
                env_idx,
                cache,
                is_first=is_first_flags[env_idx],
                prev_ee_pose=prev_ee_snap[env_idx],
                pending_action=pending_snap[env_idx],
                pd_mode=pd_mode_snap[env_idx],
            )

            if not self.defer_actions:
                # Replay mode: the latched joint_pos_target already describes
                # the command taken FROM the current observation.  Dispatch
                # immediately without shifting actions forward by one frame.
                self._dispatch_frame(env_idx, frame)
                continue

            # Hold each frame back one call so this call's action block can be
            # moved onto the previous call's observation.  The held frame is
            # released by _flush_pending_frame at episode end.
            pending = self._pending_frames[env_idx]
            self._pending_frames[env_idx] = frame
            if pending is None:
                continue
            self._transfer_action_fields(src=frame, dst=pending)
            self._dispatch_frame(env_idx, pending)

    def _dispatch_frame(self, env_idx: int, frame: dict[str, Any]):
        """Split images off *frame* and route it to ``env_idx``'s shard queue."""
        shard = env_idx // self.shard_size
        q = self._writer_queues[shard]

        if not self._episode_started[env_idx]:
            q.put(("start_episode", int(env_idx), self._cam_configs))
            self._episode_started[env_idx] = True

        image_dict: dict[str, np.ndarray] = {}
        for key in list(frame.keys()):
            val = frame[key]
            if self._is_image_key(key) and isinstance(val, np.ndarray) and val.ndim >= 2:
                image_dict[key] = val
                del frame[key]

        q.put(("frame", int(env_idx), image_dict, frame))
        self._frame_counts[env_idx] += 1

    def _flush_pending_frame(self, env_idx: int):
        """Release the held frame as the episode's terminal row.

        No further command follows it, so its action block is blanked and
        ``action.is_valid`` set False.  ``is_last`` is stamped by the shard
        writer on the final frame it receives.

        When ``defer_actions=False`` (replay mode), no frame is held back, so
        we emit one extra terminal row by reading the current scene state.
        """
        pending = self._pending_frames[env_idx]
        if pending is not None:
            self._pending_frames[env_idx] = None
            self._clear_action_fields(pending)
            self._dispatch_frame(env_idx, pending)
        elif not self.defer_actions:
            cache = self._prefetch_scene_data()
            terminal = self._build_frame(
                env_idx,
                cache,
                is_first=False,
                prev_ee_pose=self.previous_ee_poses[env_idx],
                pending_action=None,
                pd_mode=float("nan"),
            )
            self._clear_action_fields(terminal)
            self._dispatch_frame(env_idx, terminal)

    def _build_frame(
        self,
        env_idx: int,
        cache: dict,
        is_first: bool,
        prev_ee_pose: np.ndarray | None,
        pending_action: np.ndarray | None,
        pd_mode: float,
    ) -> dict[str, Any]:
        frame: dict[str, Any] = {}
        robot_name = cache.get("robot_name")
        effective_pd_mode = pd_mode

        if robot_name is not None:
            joint_pos = cache["joint_pos"][env_idx]
            joint_pos_target = cache["joint_pos_target"][env_idx]
            ee_pose = (cache.get("ee_pose_b", np.zeros((self.num_envs, 7), dtype=np.float32)))[
                env_idx
            ]

            frame["observation.state.joint_position"] = joint_pos[:7].astype(np.float32, copy=True)
            frame["observation.state.joint_velocity"] = cache["joint_vel"][
                env_idx, :7
            ].astype(np.float32, copy=True)
            if self.rich_schema:
                frame["observation.state.joint_acceleration"] = cache["joint_acc"][
                    env_idx, :7
                ].astype(np.float32, copy=True)
                frame["observation.state.joint_effort"] = cache["applied_torque"][
                    env_idx, :7
                ].astype(np.float32, copy=True)

            gripper_val = float(joint_pos[7]) if len(joint_pos) > 7 else 0.0
            frame["observation.state.gripper_position"] = np.array([gripper_val], dtype=np.float32)

            state_vals = np.empty(8, dtype=np.float32)
            state_vals[:7] = joint_pos[:7]
            state_vals[7] = gripper_val
            frame["observation.state"] = state_vals

            ee_pos = ee_pose[:3]
            ee_quat = (
                ee_pose[3:7]
                if len(ee_pose) >= 7
                else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            )
            ee_euler = _quaternion_to_euler(ee_quat)
            frame["observation.state.ee_position"] = np.concatenate([ee_pos, ee_euler]).astype(
                np.float32
            )

            wrenches = cache.get("wrenches")
            frame["observation.state.wrench"] = (
                wrenches[env_idx].astype(np.float32, copy=True)
                if wrenches is not None
                else np.zeros(6, dtype=np.float32)
            )

            for feature, block in (
                ("observation.state.current_stiffness", "joint_stiffness"),
                ("observation.state.current_damping", "joint_damping"),
                ("observation.state.current_effort_limit", "joint_effort_limits"),
            ):
                frame[feature] = cache[block][env_idx][: self._n_joints].astype(
                    np.float32, copy=True
                )
            if self.rich_schema:
                frame["observation.state.current_velocity_limit"] = cache[
                    "joint_vel_limits"
                ][env_idx, : self._n_joints].astype(np.float32, copy=True)
                frame["observation.state.current_torque"] = cache["applied_torque"][
                    env_idx, : self._n_joints
                ].astype(np.float32, copy=True)
                effective_pd_mode = self._pd_mode_from_stiffness(
                    float(cache["joint_stiffness"][env_idx, 0])
                )

            frame["action.joint_position"] = joint_pos_target[:7].astype(np.float32, copy=True)
            if not self.defer_actions and pending_action is not None and len(pending_action) > 7:
                # Replay mode: derive binary gripper flag from the policy
                # action's gripper channel (Isaac Lab BinaryJointPositionAction:
                # negative = close → 1.0, non-negative = open → 0.0).
                gripper_binary_flag = 1.0 if float(pending_action[7]) < 0 else 0.0
                frame["action.gripper_position"] = np.array(
                    [gripper_binary_flag], dtype=np.float32
                )
            else:
                gripper_target = float(joint_pos_target[7]) if len(joint_pos_target) > 7 else 0.0
                frame["action.gripper_position"] = np.array([gripper_target], dtype=np.float32)
            if self.rich_schema:
                raw_gripper_target = (
                    float(joint_pos_target[7]) if len(joint_pos_target) > 7 else 0.0
                )
                gripper_binary = (
                    1.0
                    if raw_gripper_target > self._gripper_binarize_threshold
                    else 0.0
                )
                joint_target = joint_pos_target[:7].astype(np.float32, copy=True)
                relative_target = (joint_target - joint_pos[:7]).astype(np.float32)
                frame["action.joint_target"] = joint_target
                frame["action.relative_joint_target"] = relative_target
                frame["action.gripper_raw"] = np.array(
                    [raw_gripper_target], dtype=np.float32
                )
                frame["action.gripper_position"] = np.array(
                    [gripper_binary], dtype=np.float32
                )
                frame["action"] = np.concatenate(
                    [
                        relative_target,
                        frame["action.gripper_position"],
                        np.array([effective_pd_mode], dtype=np.float32),
                    ]
                ).astype(np.float32)

            if prev_ee_pose is not None:
                pos_delta = ee_pose[:3] - prev_ee_pose[:3]
                quat_delta = _quaternion_difference(prev_ee_pose[3:7], ee_pose[3:7])
                delta_ee = np.concatenate([pos_delta, quat_delta]).astype(np.float32)
            else:
                delta_ee = np.zeros(7, dtype=np.float32)
            ee_pos_action = delta_ee[:3]
            ee_quat_action = (
                delta_ee[3:7]
                if len(delta_ee) >= 7
                else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            )
            ee_euler_action = _quaternion_to_euler(ee_quat_action)
            frame["action.ee_position"] = np.concatenate([ee_pos_action, ee_euler_action]).astype(
                np.float32
            )
        else:
            frame["observation.state.joint_position"] = np.zeros(7, dtype=np.float32)
            frame["observation.state.joint_velocity"] = np.zeros(7, dtype=np.float32)
            if self.rich_schema:
                frame["observation.state.joint_acceleration"] = np.zeros(
                    7, dtype=np.float32
                )
                frame["observation.state.joint_effort"] = np.zeros(7, dtype=np.float32)
            frame["observation.state.gripper_position"] = np.zeros(1, dtype=np.float32)
            frame["observation.state"] = np.zeros(8, dtype=np.float32)
            frame["observation.state.ee_position"] = np.zeros(6, dtype=np.float32)
            frame["observation.state.wrench"] = np.zeros(6, dtype=np.float32)
            for feature in (
                "observation.state.current_stiffness",
                "observation.state.current_damping",
                "observation.state.current_effort_limit",
            ):
                frame[feature] = np.zeros(self._n_joints, dtype=np.float32)
            frame["action.joint_position"] = np.zeros(7, dtype=np.float32)
            frame["action.gripper_position"] = np.zeros(1, dtype=np.float32)
            frame["action.ee_position"] = np.zeros(6, dtype=np.float32)
            if self.rich_schema:
                frame["observation.state.current_velocity_limit"] = np.zeros(
                    self._n_joints, dtype=np.float32
                )
                frame["observation.state.current_torque"] = np.zeros(
                    self._n_joints, dtype=np.float32
                )
                for key, shape in self._RICH_ACTION_NUMERIC_FIELDS.items():
                    frame[key] = np.zeros(shape, dtype=np.float32)

        if self._action_dim is not None:
            if pending_action is not None:
                arr = np.asarray(pending_action, dtype=np.float32).reshape(-1)
                if arr.shape[0] != self._action_dim:
                    padded = np.zeros(self._action_dim, dtype=np.float32)
                    n = min(arr.shape[0], self._action_dim)
                    padded[:n] = arr[:n]
                    arr = padded
                frame["action.policy"] = arr
            else:
                frame["action.policy"] = np.zeros(self._action_dim, dtype=np.float32)

        frame["action.pd_mode"] = np.array([effective_pd_mode], dtype=np.float32)

        frame["action.high_level_action"] = self.hl_actions[env_idx]
        frame["action.high_level_args"] = self._cached_hl_args_json[env_idx]
        frame["action.low_level_action"] = self.ll_actions[env_idx]
        frame["action.low_level_args"] = self._cached_ll_args_json[env_idx]

        frame["is_first"] = np.array([is_first], dtype=np.bool_)
        frame["is_last"] = np.array([False], dtype=np.bool_)
        # Cleared by _clear_action_fields on the terminal row.
        frame["action.is_valid"] = np.array([True], dtype=np.bool_)
        frame["is_episode_successful"] = np.array(
            [bool(self.success_flags[env_idx])], dtype=np.bool_
        )
        frame["error"] = ""
        frame["task"] = self._cached_task_descriptions[env_idx]

        if self.rich_schema:
            link_poses = cache.get("robot_link_poses_b")
            for link_idx, link_name in enumerate(self._robot_link_names):
                if link_poses is not None:
                    frame[f"robot.poses.{link_name}"] = link_poses[
                        env_idx, link_idx
                    ].astype(np.float32, copy=True)
                else:
                    frame[f"robot.poses.{link_name}"] = np.zeros(
                        7, dtype=np.float32
                    )

            object_poses = cache.get("object_poses_b", {})
            for obj_name in self._object_names:
                pose = object_poses.get(obj_name)
                frame[f"observation.state.object_pose.{obj_name}"] = (
                    pose[env_idx].astype(np.float32, copy=True)
                    if pose is not None and env_idx < pose.shape[0]
                    else np.zeros(7, dtype=np.float32)
                )

            self._populate_runtime_metadata(frame, cache, env_idx)

        for cam_name in self._camera_names:
            if self.rich_schema:
                cam_pose = cache.get(f"cam_pose_b_{cam_name}")
                frame[f"observation.camera_pose.{cam_name}"] = (
                    cam_pose[env_idx].astype(np.float32, copy=True)
                    if cam_pose is not None and env_idx < cam_pose.shape[0]
                    else np.zeros(7, dtype=np.float32)
                )
                intrinsics = cache.get(f"cam_intrinsics_{cam_name}")
                frame[f"observation.camera_intrinsics.{cam_name}"] = (
                    intrinsics[env_idx].reshape(-1).astype(np.float32, copy=True)
                    if intrinsics is not None and env_idx < intrinsics.shape[0]
                    else np.zeros(9, dtype=np.float32)
                )
            rgb_key = f"cam_rgb_{cam_name}"
            if rgb_key in cache:
                img = cache[rgb_key][env_idx]
                if img.ndim == 2:
                    img = np.stack([img, img, img], axis=-1)
                elif img.shape[-1] == 1:
                    img = np.concatenate([img, img, img], axis=-1)
                frame[f"observation.images.{cam_name}"] = np.ascontiguousarray(img, dtype=np.uint8)
            else:
                frame[f"observation.images.{cam_name}"] = np.zeros(
                    (self._cam_height, self._cam_width, 3), dtype=np.uint8
                )

            depth_key = f"cam_depth_{cam_name}"
            if depth_key in cache:
                depth = cache[depth_key][env_idx]
                frame[f"observation.depth.{cam_name}"] = self._prepare_depth(depth)
            else:
                frame[f"observation.depth.{cam_name}"] = np.zeros(
                    (self._cam_height, self._cam_width, 3), dtype=np.uint8
                )

        return frame

    @staticmethod
    def _pd_mode_from_stiffness(stiffness: float) -> float:
        """Infer the active binary PD profile from measured first-joint gain."""
        return 0.0 if stiffness <= 100.0 else 1.0

    def _populate_runtime_metadata(
        self, frame: dict[str, Any], cache: dict[str, Any], env_idx: int
    ) -> None:
        """Populate optional fields that are observable from the live replay env."""
        env = self._runtime_env
        cfg = getattr(env, "cfg", None)
        randomizations = getattr(env, "randomizations", None)
        num_profiles = int(
            getattr(env, "num_scene_profiles", None)
            or getattr(env, "MAX_NON_SIM_STATE_RANDOMIZATIONS", None)
            or 1
        )
        profile_idx = env_idx % num_profiles
        if "scene_id" in self._runtime_feature_keys:
            frame["scene_id"] = str(cfg.scene_preset_id)
        if "robot_id" in self._runtime_feature_keys:
            frame["robot_id"] = str(cfg.robot_id)
        if "observation.state.cube_scale" in self._runtime_feature_keys:
            replay_side = getattr(cfg, "replay_block_side_length", None)
            if replay_side is None:
                block_sizes = randomizations["block_sizes"]
                first_block = next(iter(block_sizes))
                replay_side = self._runtime_slot_value(
                    block_sizes[first_block], profile_idx
                )[0]
            frame["observation.state.cube_scale"] = np.array(
                [float(replay_side)], dtype=np.float32
            )
        if "observation.state.table_height_delta" in self._runtime_feature_keys:
            table_delta = self._runtime_slot_value(
                randomizations["table_height"], profile_idx
            )[0]
            frame["observation.state.table_height_delta"] = np.array(
                [table_delta], dtype=np.float32
            )
        if "observation.state.friction_properties" in self._runtime_feature_keys:
            live_block_materials = cache.get("block_material_properties")
            if (
                live_block_materials is not None
                and env_idx < len(live_block_materials)
            ):
                static, dynamic, restitution = live_block_materials[env_idx, :3]
            elif randomizations and randomizations.get("friction"):
                friction_cfg = randomizations["friction"]
                static = self._runtime_slot_value(
                    friction_cfg["static_friction"], profile_idx
                )[0]
                dynamic = self._runtime_slot_value(
                    friction_cfg["dynamic_friction"], profile_idx
                )[0]
                restitution = self._runtime_slot_value(
                    friction_cfg["restitution"], profile_idx
                )[0]
            else:
                friction = cache["block_friction"]
                static = friction[env_idx, 0]
                dynamic = friction[env_idx, 1]
                restitution = cfg.block_restitution_range[0]
            frame["observation.state.friction_properties"] = np.array(
                [static, dynamic, restitution],
                dtype=np.float32,
            )
        if "observation.state.table_friction" in self._runtime_feature_keys:
            live_table_materials = cache.get("table_material_properties")
            if (
                live_table_materials is not None
                and env_idx < len(live_table_materials)
            ):
                table_static = live_table_materials[env_idx, 0]
            elif randomizations and randomizations.get("friction"):
                table_static = self._runtime_slot_value(
                    randomizations["friction"]["static_friction"], profile_idx
                )[0]
            else:
                table_static = cache["table_friction"][env_idx, 0]
            frame["observation.state.table_friction"] = np.array(
                [table_static], dtype=np.float32
            )
        if "observation.state.profile_id" in self._runtime_feature_keys:
            frame["observation.state.profile_id"] = np.array(
                [profile_idx], dtype=np.int64
            )
        if "observation.state.object_mass" in self._runtime_feature_keys:
            frame["observation.state.object_mass"] = np.array(
                [self._live_mass_at(cache, "block_mass", env_idx)], dtype=np.float32
            )
        if "observation.state.table_mass" in self._runtime_feature_keys:
            frame["observation.state.table_mass"] = np.array(
                [self._live_mass_at(cache, "table_mass", env_idx)], dtype=np.float32
            )

    @staticmethod
    def _live_mass_at(cache: dict[str, Any], cache_key: str, env_idx: int) -> float:
        """One env's live-queried mass, or NaN if the PhysX query failed/was absent."""
        masses = cache.get(cache_key)
        if masses is not None and env_idx < len(masses):
            return float(masses[env_idx])
        return float("nan")

    @staticmethod
    def _runtime_slot_value(values: Any, slot: int) -> np.ndarray:
        """Return one live randomization slot as a flat float32 array."""
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        array = np.asarray(values, dtype=np.float32)
        return np.asarray(array[slot % len(array)], dtype=np.float32).reshape(-1)

    # ------------------------------------------------------------------
    # Misc helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_image_key(key: str) -> bool:
        return any(key.startswith(p) for p in _IMAGE_KEY_PREFIXES)

    @staticmethod
    def _prepare_depth(depth: np.ndarray) -> np.ndarray:
        if depth is None:
            return None
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        depth = np.nan_to_num(depth, nan=0.0)
        d_min, d_max = float(np.min(depth)), float(np.max(depth))
        if d_max > d_min:
            norm = ((depth - d_min) / (d_max - d_min) * 255).astype(np.uint8)
        else:
            norm = np.zeros_like(depth, dtype=np.uint8)
        if norm.ndim == 2:
            norm = np.stack([norm, norm, norm], axis=-1)
        return np.ascontiguousarray(norm)

    @staticmethod
    def _to_serializable(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.cpu().numpy().tolist()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (list, tuple)):
            return [IsaacDataRecorderLeRobot._to_serializable(v) for v in value]
        if isinstance(value, dict):
            return {k: IsaacDataRecorderLeRobot._to_serializable(v) for k, v in value.items()}
        try:
            json.dumps(value)
            return value
        except (TypeError, OverflowError):
            return str(value) if value is not None else None
