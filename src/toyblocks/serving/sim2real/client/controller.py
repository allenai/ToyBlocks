"""The robot controller: drives the policy servers and the RCS env (``ModelInference``)."""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass
from pathlib import Path
from queue import Empty
from time import monotonic, sleep
from typing import Any

import cv2
import gymnasium as gym
import numpy as np
import pyarrow.parquet as pq
from rcs.envs.base import RelativeTo
from rcs.envs.storage_wrapper import StorageWrapper
from rcs.utils import SimpleFrameRate
from vlagents.client import RemoteAgent
from vlagents.policies.interface import Obs, SingleAct

from toyblocks.serving.sim2real.client.action_sources import (
    ChunkActionSource,
    CrossfadeActionSource,
)
from toyblocks.serving.sim2real.client.eval_log import (
    EvalLogger,
    eval_output_dir,
    run_metadata,
)
from toyblocks.serving.sim2real.client.goal_queue import (
    GoalQueueMixin,
    _GradedCommand,
    add_prev_front_rgb,
)
from toyblocks.serving.sim2real.client.goals import (
    TARGET_CROP_KEY,
    allowed_goal_actions_display,
    instruction_from_goal,
    is_valid_goal_action,
    src_frame_size_for_point,
    target_front_crop_from_point,
)
from toyblocks.serving.sim2real.client.molmo_planner import MolmoPlannerMixin
from toyblocks.serving.sim2real.client.observations import (
    build_vlagent_obs,
    refresh_policy_obs,
    unpack_single_act,
)
from toyblocks.serving.sim2real.config.client import (
    CONFIG_PATH,
    InferenceConfig,
    load_inference_config,
)
from toyblocks.serving.sim2real.config.hardware import RELATIVETO
from toyblocks.serving.sim2real.robot.cameras import (
    INTERACTIVE_GUI_CAMERAS,
    POINT_PICK_CAMERA,
    camera_color_to_rgb,
    display_available,
    maybe_save_first_frame,
    read_camera_frames,
)
from toyblocks.serving.sim2real.servers.ffstereo import (
    FFStereoClient,
    maybe_save_depth_outputs,
)
from toyblocks.serving.sim2real.servers.molmo2 import Molmo2Client
from toyblocks.serving.sim2real.servers.rpc import (
    enable_rpyc_tcp_nodelay,
    ensure_server_ready,
)

logger = logging.getLogger(__name__)

# Tries per robot for the "go home" command, each after an error recovery.
_HOME_ATTEMPTS = 3
# Skills after which ``go_home_after_skill`` homes the robot (every one but pick).
_GO_HOME_SKILLS: tuple[str, ...] = (
    "place on table",
    "place",
    "flip right",
    "flip left",
    "flip forward",
    "flip backward",
    "rotate cw",
    "rotate ccw",
)
# Consecutive failed policy queries before the loop stops the episode instead
# of retrying (a dead server would otherwise be retried forever).
_ACT_FAILURE_LIMIT = 5


@dataclass(frozen=True)
class _ObsBuildSnapshot:
    """Immutable snapshot of every controller field ``obs_rcs2agents`` reads.

    Built on the main thread at launch time and handed to any worker thread
    that will run the observation-building pipeline (Molmo2 HL, ffstereo
    depth, pose packing, ...). All fields are captured atomically here so
    cross-field coherence is guaranteed even if the main thread later
    hot-reloads the config or a GUI callback updates the target heatmap /
    Molmo prompt.

    Notes:
    - ``cfg`` is captured by reference; a later ``self._cfg = new`` rebind
      on the main thread does not affect this snapshot (Python pointer
      swap; snapshots hold the old object).
    - ``target_heatmap``/``prev_front_rgb``/``ffstereo``/``molmo`` are
      captured by reference too.
      The arrays/clients themselves are treated as read-only by the worker.
    - ``molmo_reset_prev_action`` is the *consumed* value: the flag is
      read-and-cleared on the main thread when the snapshot is built, so
      exactly one worker call after each :meth:`_mark_molmo_reset` sees
      ``True`` and instructs the Molmo2 server to clear its rolling
      ``Previous action: ...`` prefix.
    - ``_latest_frames`` is *not* in the snapshot: it is written under
      ``self._frames_lock`` on both threads (already race-free).
    """

    cfg: InferenceConfig
    target_heatmap: np.ndarray | None
    target_point: tuple[str, float, float] | None
    prev_front_rgb: np.ndarray | None
    prev_play_mode: float
    ffstereo: FFStereoClient | None
    molmo: Molmo2Client | None
    molmo_prompt: str
    molmo_reset_prev_action: bool
    # ``async_molmo`` only: False means "reuse ``molmo_cached``, do not call
    # the HL this build". Like ``molmo_reset_prev_action`` it is the
    # *consumed* value -- the pending flag is read-and-cleared on the main
    # thread when the snapshot is built, so exactly one worker call after
    # each :meth:`_mark_molmo_refresh` runs the HL.
    molmo_run: bool
    # ``(target_heatmap, instruction, target_point)`` from the last HL call,
    # used when ``molmo_run`` is False. ``instruction is None`` means no HL
    # output exists yet (nothing cached), and the caller falls back to
    # ``cfg.instruction``.
    molmo_cached: tuple[np.ndarray | None, str | None, tuple[str, float, float] | None]


_cv2_display_warned = False


def cv2_camera_windows_enabled(cfg: InferenceConfig) -> bool:
    global _cv2_display_warned
    if not cfg.show_camera_windows:
        return False
    if display_available():
        return True
    if not _cv2_display_warned:
        logger.warning(
            "show_camera_windows=true but no DISPLAY/WAYLAND_DISPLAY; "
            "skipping OpenCV camera windows (the browser GUI still shows them)"
        )
        _cv2_display_warned = True
    return False


@dataclass
class _GradedEpisode:
    """A graded command whose parquet files are listed when the client exits."""

    eval_logger: EvalLogger
    command: str
    uuid: str
    dataset_path: str
    step_range: tuple[int, int]


def _read_episode_rows(dataset_path: Path, since: float) -> dict[str, list[tuple[str, int]]]:
    """``{parquet file: [(uuid, step), ...]}`` for files modified after ``since``."""
    rows: dict[str, list[tuple[str, int]]] = {}
    if not dataset_path.is_dir():
        return rows
    for path in dataset_path.rglob("*.parquet"):
        try:
            if path.stat().st_mtime < since:
                continue
            table = pq.read_table(path, columns=["uuid", "step"])
        except Exception:
            logger.warning("could not read uuid/step from %s", path, exc_info=True)
            continue
        rows[str(path)] = list(
            zip(table.column("uuid").to_pylist(), table.column("step").to_pylist(), strict=True)
        )
    return rows


class ModelInference(GoalQueueMixin, MolmoPlannerMixin):
    def __init__(self, env: gym.Env, cfg: InferenceConfig):
        self._init_goal_queue_state(cfg)
        self.env = env
        self.gripper_state = 1
        self._episode_running = False
        # Consecutive ``act`` failures; reset on every successful query.
        self._act_failures = 0
        # Eval log + recordings live in the checkpoint's folder, which is only
        # known once the vlagents server names it -> resolved lazily in the loop.
        self._eval_logger: EvalLogger | None = None
        self._eval_dir_resolved = False
        self._eval_dir_next_try = 0.0
        self._graded_command: _GradedCommand | None = None
        # (uuid, final step count) of the episode reset last, so a verdict that
        # arrives after the reset can still name the step range it graded.
        self._last_episode_end: tuple[str, int] | None = None
        # Every graded command, so its parquet files can be listed once the
        # recording is closed and fully on disk (see ``log_parquet_files``).
        self._graded_episodes: list[_GradedEpisode] = []
        self._started_at = datetime.datetime.now().timestamp()
        enable_rpyc_tcp_nodelay()
        self.remote_agent = RemoteAgent(
            cfg.vlagents_host,
            cfg.vlagents_port,
            cfg.vlagents_model,
            cfg.on_same_machine,
            cfg.jpeg_encoding,
        )
        self.frame_rate = SimpleFrameRate(self._cfg.fps)
        self._camera_windows_enabled = False
        # Execution status fed back as the state's 9th channel (was pd_mode):
        # 1 at episode start, then the previous chunk's last predicted value.
        self._prev_play_mode = 1.0
        self._first_frame_saved = False
        # Fast-FoundationStereo depth server client (built from cfg like the RemoteAgent above)
        self._ffstereo: FFStereoClient | None = (
            FFStereoClient.from_config(cfg) if cfg.use_ffstereo else None
        )
        # Molmo2 HL server client (mirrors the FFStereo pattern above)
        #  JSON edit + ``o`` (reload) can flip ``use_molmo`` on mid-run.
        self._molmo: Molmo2Client | None = Molmo2Client.from_config(cfg) if cfg.use_molmo else None
        # Pluggable per-step action producer. Kept as an attribute (not a
        # per-tick branch on cfg) so future strategies drop in without
        # touching act() / reset sites.
        self._action_source: ChunkActionSource | CrossfadeActionSource = self._build_action_source(
            cfg
        )

    def _build_action_source(
        self, cfg: InferenceConfig
    ) -> ChunkActionSource | CrossfadeActionSource:
        if cfg.temporal_agg:
            if cfg.n_action_steps is None or cfg.n_action_steps <= 0:
                raise ValueError("temporal_agg requires n_action_steps > 0 (chunk horizon H).")
            if cfg.stop_after_action_chunk:
                raise ValueError("temporal_agg is incompatible with stop_after_action_chunk: ")
            if RELATIVETO != RelativeTo.NONE:
                raise ValueError(
                    "temporal_agg currently only supports "
                    "RELATIVETO=RelativeTo.NONE (absolute joint/pose targets); "
                )
            stride = cfg.n_steps_per_prediction or 1
            if stride < 1 or stride > cfg.n_action_steps:
                raise ValueError(
                    f"n_steps_per_prediction must be in [1, n_action_steps]="
                    f"[1, {cfg.n_action_steps}]; got {stride}."
                )
            fade = cfg.temporal_agg_crossfade_steps
            if fade is None or fade < 1 or stride + fade >= cfg.n_action_steps:
                raise ValueError(
                    f"temporal_agg requires temporal_agg_crossfade_steps >= 1 with n_steps_per_prediction + "
                    f"crossfade < n_action_steps ({stride} + {fade} vs {cfg.n_action_steps})."
                )
            return CrossfadeActionSource(
                remote_agent=self.remote_agent,
                build_obs=self.obs_rcs2agents,
                chunk_size=cfg.n_action_steps,
                stride=stride,
                fade=fade,
                snapshot_fn=self._snapshot_for_build,
            )
        return ChunkActionSource(
            remote_agent=self.remote_agent,
            build_obs=self.obs_rcs2agents,
            n_action_steps=cfg.n_action_steps,
            on_refill=self._maybe_reset_configured_origin,
        )

    def _snapshot_for_build(self) -> _ObsBuildSnapshot:
        """Atomically capture the controller state ``obs_rcs2agents`` needs.

        Called on the main thread from both the ``ChunkActionSource``
        obs-build path (when the caller passes ``snapshot=None``) and the
        ``CrossfadeActionSource._launch`` path (before submitting to
        the worker). The Molmo ``reset_prev_action`` flag is read-and-cleared
        here under ``_molmo_lock`` so exactly one downstream ``obs_rcs2agents``
        call after each :meth:`_mark_molmo_reset` sees ``True`` and asks the
        Molmo2 server to clear its rolling ``Previous action:`` prefix.
        """
        if self._cfg.use_ffstereo and self._ffstereo is None:
            self._ffstereo = FFStereoClient.from_config(self._cfg)
        if self._cfg.use_molmo and self._molmo is None:
            self._molmo = Molmo2Client.from_config(self._cfg)
        with self._molmo_lock:
            molmo_prompt = self._molmo_prompt
            # In async mode a build that reuses the cache must not consume the
            # one-shot reset flag -- it makes no HL call, so nothing would
            # carry the reset to the server and the stale ``Previous action:``
            # prefix would survive the episode boundary.
            molmo_run = (not self._cfg.async_molmo) or self._molmo_refresh_pending
            self._molmo_refresh_pending = False
            molmo_reset = self._molmo_reset_prev_action if molmo_run else False
            if molmo_run:
                self._molmo_reset_prev_action = False
            molmo_cached = (
                self._molmo_cached_heatmap,
                self._molmo_cached_instruction,
                self._molmo_cached_target_point,
            )
        return _ObsBuildSnapshot(
            cfg=self._cfg,
            target_heatmap=self._target_heatmap,
            target_point=self._target_point,
            prev_front_rgb=self.prev_front_rgb,
            prev_play_mode=self._prev_play_mode,
            ffstereo=self._ffstereo,
            molmo=self._molmo,
            molmo_prompt=molmo_prompt,
            molmo_reset_prev_action=molmo_reset,
            molmo_run=molmo_run,
            molmo_cached=molmo_cached,
        )

    def _maybe_reset_configured_origin(self) -> None:
        """Callback fired by ChunkActionSource right after a chunk refill."""
        if RELATIVETO != RelativeTo.CONFIGURED_ORIGIN:
            return
        for robot in self.env.get_wrapper_attr("envs"):
            self.env.get_wrapper_attr("envs")[robot].get_wrapper_attr("set_origin_to_current")()

    # ---- evaluation logging ------------------------------------------------

    @property
    def eval_log_path(self) -> str:
        return str(self._eval_logger.path) if self._eval_logger is not None else ""

    @property
    def episode_running(self) -> bool:
        """Overrides the mixin: this controller actually drives a robot."""
        return self._episode_running

    @property
    def pending_verdict_command(self) -> str:
        """Overrides the mixin: ``_graded_command`` is the source of truth here,
        and it survives the episode reset that a grade usually follows."""
        return self._graded_command.goal if self._graded_command is not None else ""

    def _sync_eval_outputs(self) -> None:
        """Point recordings and the eval log at the checkpoint's own folder.

        The checkpoint path arrives only once the vlagents server answers, so
        this retries (throttled) until it resolves; a run whose checkpoint never
        resolves locally keeps recording into the configured ``record_path`` and
        writes no eval log. Never moves the dataset mid-episode.
        """
        if self._eval_dir_resolved:
            return
        now = monotonic()
        if now < self._eval_dir_next_try:
            return
        self._eval_dir_next_try = now + 2.0
        out_dir = eval_output_dir(self._cfg, self.policy_checkpoint)
        if out_dir is None:
            return
        # Open the log as soon as the folder is known, so a verdict for the
        # episode already running has somewhere to go.
        if self._eval_logger is None:
            self._eval_logger = EvalLogger(out_dir)
            self._eval_logger.append(
                run_metadata(
                    self._cfg,
                    self.env,
                    policy_checkpoint=self.policy_checkpoint,
                    record_dir=out_dir,
                )
            )
            logger.info("eval log: %s", self._eval_logger.path)
        if isinstance(self.env, StorageWrapper) and str(self.env.base_dir) != str(out_dir):
            if self._episode_running:
                # Never move the dataset out from under a running episode; the
                # next tick between episodes picks it up.
                return
            logger.info("recording into the checkpoint folder: %s", out_dir)
            self.env.base_dir = str(out_dir)
        self._eval_dir_resolved = True

    def _finish_command_timing(self) -> None:
        """Freeze the run timer: the command being timed has stopped running.

        Called at the moments a command ends -- an operator stop/reload, the
        agent issuing ``done``, or a finished action chunk -- rather than from
        ``_reset_episode``, which runs after the next goal may already have been
        drained in the same loop iteration and would then zero its timer.
        Idempotent: the first call wins until the next goal restarts the timer.
        """
        self._stop_command_timer()
        command = self._graded_command
        if command is not None and command.duration_s is None:
            command.duration_s = monotonic() - command.started_monotonic

    def _drain_verdicts(self) -> None:
        """Apply grades queued by the GUI.

        Drained before commands and goals so a verdict submitted alongside a
        stop, or alongside the next goal, still lands on the command that ran.
        """
        while True:
            try:
                success = self._verdict_queue.get_nowait()
            except Empty:
                break
            self._log_verdict(success)

    def _drain_amendments(self) -> None:
        """Apply corrections to the last grade queued by the GUI.

        Drained after verdicts, so a grade and a correction arriving in the
        same tick are applied in the order they were made. The eval log is
        rewritten first: it is the record, and the tape and success rate must
        not claim a correction that never reached disk.
        """
        while True:
            try:
                success = self._amendment_queue.get_nowait()
            except Empty:
                break
            verdict = "success" if success else "failure"
            target = self._amend_history_if_changed(success)
            if target is None:
                logger.warning("nothing to correct; ignoring %s amendment", verdict)
                continue
            goal, changed = target
            if not changed:
                logger.info("%r is already recorded as %s", goal, verdict)
                continue
            logger.info(
                "corrected the grade for %r to %s -> %s",
                goal,
                verdict,
                self._eval_logger.path if self._eval_logger else "(no log)",
            )

    def _amend_history_if_changed(self, success: bool) -> tuple[str, bool] | None:
        """Rewrite the logged verdict, then mirror it into the tape and tally.

        Returns what :meth:`_amend_history` returns, or None when the log could
        not be rewritten -- in which case nothing in memory is touched either,
        so the GUI keeps agreeing with the file.
        """
        if not self._verdict_history:
            return None
        last = self._verdict_history[-1]
        if bool(last["success"]) == bool(success):
            return str(last["goal"]), False
        if self._eval_logger is None:
            logger.warning(
                "cannot correct a grade: no eval log is open (the checkpoint "
                "folder does not resolve on this machine)"
            )
            return None
        if self._eval_logger.amend_last_verdict(success) is None:
            return None
        return self._amend_history(success)

    def _log_verdict(self, success: bool) -> None:
        verdict = "success" if success else "failure"
        command = self._graded_command
        if command is None:
            # Nothing has run since the last grade -- the first command of a
            # run, or a double grade. There is no skill to attribute this to,
            # so it is dropped rather than misfiled against the next command.
            logger.info("nothing to grade; ignoring %s verdict", verdict)
            return
        duration_s = (
            command.duration_s
            if command.duration_s is not None
            else monotonic() - command.started_monotonic
        )
        # A grade is operator-triggered and rare: always make a fresh attempt at
        # resolving the log location rather than waiting out the retry throttle.
        self._eval_dir_next_try = 0.0
        self._sync_eval_outputs()
        if self._eval_logger is None:
            logger.warning(
                "verdict for %r not logged: the checkpoint folder does not "
                "resolve on this machine (set model_config_path in %s)",
                command.goal,
                CONFIG_PATH.name,
            )
            # Nothing was written, so let the operator grade this command again
            # once the path resolves.
            self._release_verdict_claim()
            return

        # The command's rows are those with this ``uuid`` and ``step`` in
        # ``step_range``. Its parquet files are not listed here: RCS writes rows
        # in batches on a background thread, so the end of the command may not
        # be on disk yet. ``log_parquet_files`` lists them after the recording
        # is closed.
        step_end = command.step_start
        dataset_path: str | None = None
        if isinstance(self.env, StorageWrapper):
            dataset_path = str(self.env.base_dir)
            if self.env.uuid.hex == command.episode_uuid:
                step_end = self.env.step_cnt
            elif (
                self._last_episode_end is not None
                and self._last_episode_end[0] == command.episode_uuid
            ):
                step_end = self._last_episode_end[1]

        self._eval_logger.append(
            {
                "kind": "verdict",
                "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "success": bool(success),
                "command": command.goal,
                "instruction": command.instruction,
                "point": list(command.point) if command.point is not None else None,
                "submitted_at": command.submitted_at,
                "duration_s": round(duration_s, 3),
                "recording": command.recording,
                "episode": {
                    "uuid": command.episode_uuid,
                    "dataset_path": dataset_path,
                    "step_range": [command.step_start, step_end],
                },
            }
        )
        if dataset_path is not None and command.recording:
            self._graded_episodes.append(
                _GradedEpisode(
                    eval_logger=self._eval_logger,
                    command=command.goal,
                    uuid=command.episode_uuid,
                    dataset_path=dataset_path,
                    step_range=(command.step_start, step_end),
                )
            )
        self._record_verdict(command.goal, success, duration_s)
        logger.info(
            "graded %r as %s after %.1fs -> %s",
            command.goal,
            verdict,
            duration_s,
            self._eval_logger.path,
        )
        self._graded_command = None

    def log_parquet_files(self) -> None:
        """Append the parquet files of every graded command to its eval log.

        Call only after the env is closed: ``StorageWrapper.close()`` writes the
        rows still buffered and waits for its writer thread, so every file is
        on disk. Each ``kind="files"`` line names a verdict by ``uuid`` and
        ``step_range`` and lists the files holding rows of that range.
        """
        if not self._graded_episodes:
            return
        # (uuid, step) pairs per file, read once per dataset folder. Only files
        # written during this run can hold its episodes.
        rows_by_dir: dict[str, dict[str, list[tuple[str, int]]]] = {}
        for episode in self._graded_episodes:
            if episode.dataset_path not in rows_by_dir:
                rows_by_dir[episode.dataset_path] = _read_episode_rows(
                    Path(episode.dataset_path), since=self._started_at
                )
            files = rows_by_dir[episode.dataset_path]
            start, end = episode.step_range
            parquet_files = sorted(
                path
                for path, rows in files.items()
                if any(uuid == episode.uuid and start <= step < end for uuid, step in rows)
            )
            episode.eval_logger.append(
                {
                    "kind": "files",
                    "command": episode.command,
                    "uuid": episode.uuid,
                    "step_range": list(episode.step_range),
                    "parquet_files": parquet_files,
                }
            )
        logger.info("listed parquet files for %d graded command(s)", len(self._graded_episodes))
        self._graded_episodes.clear()

    def _move_robots_home(self, *, at_skill_boundary: bool = False) -> bool:
        """Drive every robot to its home pose.

        This env is built with ``home_on_reset=False`` (see ``robot/env.py``), so
        the button is the only way home. It mirrors what ``RobotWrapper.reset``
        used to do -- including recovering from a controller fault and retrying
        -- but bounded, so a robot that cannot home never wedges the loop.

        Runs on the inference thread (the GUI only queues the command) and only
        between episodes: homing under a running policy would fight the action
        chunk still executing. ``at_skill_boundary`` allows it mid-episode at
        an LL skill end, where the chunk has just been dropped. Returns whether
        anything moved.
        """
        if self._episode_running and not at_skill_boundary:
            logger.warning("ignoring home request while an episode is running; stop it first ('q')")
            return False
        try:
            envs = self.env.get_wrapper_attr("envs")
        except Exception:
            logger.exception("cannot reach the robot envs to home them")
            return False
        moved = False
        for name in envs:
            robot = envs[name].get_wrapper_attr("robot")
            for attempt in range(_HOME_ATTEMPTS):
                try:
                    robot.move_home()
                except Exception:
                    logger.warning(
                        "move_home failed for robot %r (attempt %d/%d)",
                        name,
                        attempt + 1,
                        _HOME_ATTEMPTS,
                        exc_info=True,
                    )
                    recover = getattr(robot, "automatic_error_recovery", None)
                    if recover is None:
                        break
                    try:
                        recover()
                    except Exception:
                        logger.exception("error recovery failed for robot %r", name)
                        break
                    sleep(0.1)
                    continue
                logger.info("robot %r moved to its home pose", name)
                moved = True
                break
            else:
                logger.error("giving up homing robot %r", name)
        return moved

    def _reset_episode(self) -> dict[str, Any]:
        """Reset the env and clear per-episode state.

        Stamps the finished episode's final step count first: ``reset()`` mints
        a new uuid and zeroes the counter, and a verdict for the episode that
        just ended can still arrive afterwards.
        """
        if isinstance(self.env, StorageWrapper):
            self._last_episode_end = (self.env.uuid.hex, self.env.step_cnt)
        obs, _ = self.env.reset()
        self._update_latest_frames(obs)
        self._show_camera_windows(obs)
        self._action_source.reset()
        self._prev_play_mode = 1.0  # new episode: first state input is 1
        # Clear Molmo2's rolling ``prev_action_str`` so the "Previous action:"
        # prefix never leaks across episodes. Centralized here so every reset
        # path gets it, the way the inline reset sequences used to.
        self._mark_molmo_reset()
        self._episode_running = False
        return obs

    def _drain_commands(self) -> tuple[bool, bool, bool, bool, bool, bool]:
        start_requested = False
        record_requested = False
        success_requested = False
        stop_requested = False
        reload_requested = False
        home_requested = False

        while True:
            try:
                command = self._command_queue.get_nowait()
            except Empty:
                break

            if command == "e":
                start_requested = True
            elif command == "r":
                record_requested = True
            elif command == "s":
                success_requested = True
            elif command == "q":
                stop_requested = True
            elif command == "o":
                reload_requested = True
            elif command == "h":
                home_requested = True

            if command in {"q", "s", "o"}:
                self._finish_command_timing()

        return (
            start_requested,
            record_requested,
            success_requested,
            stop_requested,
            reload_requested,
            home_requested,
        )

    def _drain_goal_updates(self) -> tuple[bool, bool, bool]:
        goal_updated = False
        start_requested = False
        record_requested = False

        while True:
            try:
                goal, point, auto_start, record = self._goal_queue.get_nowait()
            except Empty:
                break

            # Molmo2 HL text-box submits from the GUI ride on the same queue
            # via the ``__molmo__:`` sentinel so the loop consumes them like
            # a regular goal update. The LL instruction + heatmap are
            # re-derived from the Molmo2 output every step; here we just
            # publish the new HL prompt and ask the loop to refill.
            if isinstance(goal, str) and goal.startswith("__molmo__:"):
                new_prompt = goal[len("__molmo__:") :].strip()
                # ``submit_molmo_prompt`` already wrote through to
                # ``_molmo_prompt`` + ``_cfg.molmo_prompt`` under the lock,
                # so just reset the action buffer and the HL prev-action tracker.
                self._action_source.reset()
                # A new HL instruction is a new task: don't carry the last
                # HL output over as ``Previous action:`` (it belonged to the
                # previous goal).
                self._mark_molmo_reset()
                # A Molmo run is graded as a whole, so the HL prompt is the
                # command a verdict attaches to -- the long-horizon sequence
                # the HL drove, not any one skill inside it. Without this the
                # branch returned before ``_GradedCommand`` was ever built and
                # every Molmo grade was dropped as "nothing to grade".
                # ``point`` is None: under Molmo the target comes from the HL,
                # not from a click.
                self._graded_command = _GradedCommand(
                    goal=new_prompt,
                    instruction=new_prompt,
                    point=None,
                    episode_uuid=(
                        self.env.uuid.hex if isinstance(self.env, StorageWrapper) else ""
                    ),
                    step_start=(self.env.step_cnt if isinstance(self.env, StorageWrapper) else 0),
                    recording=record,
                    submitted_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                    started_monotonic=self._start_command_timer(new_prompt),
                )
                goal_updated = True
                logger.info("updated Molmo2 HL prompt: %s", new_prompt)
                if auto_start:
                    start_requested = True
                continue

            if not is_valid_goal_action(goal):
                logger.warning(
                    "skipping invalid goal %r; allowed actions: %s",
                    goal,
                    allowed_goal_actions_display(),
                )
                continue

            instruction = instruction_from_goal(
                self._cfg,
                goal,
                point,
                src_frame_size=src_frame_size_for_point(point, self.get_latest_frames()),
            )
            self._set_target_point(
                point,
                src_frame_size=src_frame_size_for_point(point, self.get_latest_frames()),
            )
            self._cfg.instruction = instruction
            self._last_submitted_goal = instruction
            if isinstance(self.env, StorageWrapper):
                self.env.set_instruction(instruction)
            self._graded_command = _GradedCommand(
                goal=goal,
                instruction=instruction,
                point=point,
                episode_uuid=(self.env.uuid.hex if isinstance(self.env, StorageWrapper) else ""),
                step_start=(self.env.step_cnt if isinstance(self.env, StorageWrapper) else 0),
                recording=record,
                submitted_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                started_monotonic=self._start_command_timer(goal),
            )
            self._action_source.reset()
            goal_updated = True
            logger.info("updated language goal: %s", instruction)
            if auto_start:
                start_requested = True
            if record:
                record_requested = True

        return goal_updated, start_requested, record_requested

    def _poll_camera_frames(self) -> None:
        try:
            camera_set = self.env.get_wrapper_attr("camera_set")
        except Exception:
            return
        latest = read_camera_frames(camera_set)
        if latest:
            with self._frames_lock:
                # Preserve any ffstereo depth already stashed by obs_rcs2agents.
                self._latest_frames.update(latest)

    def _update_latest_frames(self, obs: dict[str, Any]) -> None:
        frames = obs.get("frames", {})
        latest: dict[str, np.ndarray] = {}
        for cam_name in INTERACTIVE_GUI_CAMERAS:
            frame_data = frames.get(cam_name)
            if frame_data is None:
                continue
            rgb = frame_data.get("rgb", {}).get("data")
            if rgb is not None:
                latest[cam_name] = camera_color_to_rgb(rgb)
            depth_entry = frame_data.get("depth", {}) or {}
            depth_data = depth_entry.get("data")
            if depth_data is not None:
                latest[f"{cam_name.removesuffix('_rgb')}_depth"] = np.asarray(depth_data)
        if latest:
            with self._frames_lock:
                # Merge (don't replace) so ffstereo depth from the previous
                # obs_rcs2agents step stays available for the next GUI refresh.
                self._latest_frames.update(latest)
        else:
            self._poll_camera_frames()

    def obs_rcs2agents(
        self,
        obs: dict,
        info: dict | None = None,
        *,
        snapshot: _ObsBuildSnapshot | None = None,
    ) -> Obs:
        # RGB rides in SingleObs.cameras (JPEG/shared-mem path); depth rides in
        # SingleObs.info["depths"] to bypass JPEG (which cannot represent uint16
        # metric depth) and bilinear resize (which corrupts depth
        # discontinuities). Depth is only sent when the client is configured
        # for it and the env actually captured it. Depth is still recorded by
        # StorageWrapper from the env obs when INCLUDE_DEPTH is enabled,
        # independent of this flag.
        #
        # `snapshot` is a frozen bag of every ``self.*`` field this method
        # reads, taken atomically on the main thread. When passed in from a
        # worker thread (temporal_agg), it makes this function race-free
        # w.r.t. concurrent cfg hot-reload, goal updates, etc. Callers on
        # the main thread can pass ``snapshot=None`` (default) and one will
        # be built here.
        snap = snapshot if snapshot is not None else self._snapshot_for_build()
        cfg = snap.cfg

        cameras = {frame: obs["frames"][frame]["rgb"]["data"] for frame in obs["frames"]}
        if cfg.include_prev_frame:
            add_prev_front_rgb(cameras, snap.prev_front_rgb)

        # Molmo2 HL runs BEFORE ffstereo so the "Molmo2 -> ffstereo -> ManiFlow"
        # pipeline flows in one thread — main thread with ``ChunkActionSource``,
        # worker thread with ``CrossfadeActionSource`` (parallel to
        # the main controller loop consuming blended actions). The parsed
        # ``(language, target_xy)`` replaces the GUI click's
        # ``target_heatmap`` + ``instruction`` so the downstream ManiFlow
        # contract is identical whether the target came from a click or the
        # HL model.
        molmo_target_heatmap: np.ndarray | None = None
        molmo_instruction: str | None = None
        molmo_target_point: tuple[str, float, float] | None = None
        if cfg.use_molmo and snap.molmo_run:
            molmo_target_heatmap, molmo_instruction, molmo_mirror = self._run_molmo_from_snapshot(
                obs, snap
            )
            molmo_target_point = molmo_mirror["target_point"]
            self._publish_molmo(molmo_mirror, molmo_instruction)
            self._cache_molmo(molmo_target_heatmap, molmo_instruction, molmo_target_point)
        elif cfg.use_molmo:
            # async_molmo: the current skill is still running, so reuse the
            # last HL derivation instead of paying for a VLM call per policy
            # query. ``molmo_instruction`` stays None when nothing is cached
            # yet, which falls back to ``cfg.instruction`` below.
            (
                molmo_target_heatmap,
                molmo_instruction,
                molmo_target_point,
            ) = snap.molmo_cached

        depths: dict[str, np.ndarray] | None = None
        intrinsics: dict[str, np.ndarray] | None = None
        if cfg.use_ffstereo:
            assert snap.ffstereo is not None, (
                "cfg.use_ffstereo=True but ffstereo client is None; "
                "_snapshot_for_build should have eagerly initialised it."
            )
            depths, intrinsics = snap.ffstereo.depths_from_frames(
                obs["frames"],
                clip_m=cfg.ffstereo_clip_m,
                clip_min_m=cfg.ffstereo_clip_min_m,
            )
        elif cfg.include_depth:
            depths = {}
            intrinsics = {}
            for frame_name, frame_data in obs["frames"].items():
                depth_entry = frame_data.get("depth", {})
                depth = depth_entry.get("data")
                if depth is None:
                    continue
                depth_key = f"{frame_name.removesuffix('_rgb')}_depth"
                depth_arr = np.asarray(depth)
                if depth_arr.ndim == 3 and depth_arr.shape[-1] == 1:
                    # RCS's SimCameraSet keeps the channel axis its observation space declares;
                    # the ZED driver drops it. The server and the depth snapshot want (H, W).
                    depth_arr = depth_arr[:, :, 0]
                depths[depth_key] = depth_arr
                K = depth_entry.get("intrinsics")
                if K is None:
                    raise ValueError(
                        f"include_depth=true but camera {frame_name!r} has no "
                        f"depth.intrinsics; back-projection requires the depth "
                        f"stream's own K matrix."
                    )
                K_arr = np.asarray(K, dtype=np.float32)
                if not np.any(K_arr):
                    raise ValueError(
                        f"include_depth=true but camera {frame_name!r} has "
                        f"all-zero depth.intrinsics; back-projection would "
                        f"produce a zero pointmap. Check camera calibration."
                    )
                intrinsics[depth_key] = K_arr
            if not depths:
                depths = None
                intrinsics = None
        maybe_save_depth_outputs(
            depths, intrinsics, obs["frames"], "ffstereo" if cfg.use_ffstereo else "zed"
        )

        # Feed the interactive GUI's depth panels. Merge with existing frames so
        # RGB (written by _update_latest_frames on the same step) is preserved.
        # _latest_frames is protected by _frames_lock on both threads.
        if depths:
            with self._frames_lock:
                for key, depth in depths.items():
                    self._latest_frames[key] = np.asarray(depth)

        # Prefer Molmo2's per-step heatmap + LL instruction when it is on;
        # fall back to the click-path values captured in the snapshot.
        if cfg.use_molmo:
            target_heatmap = molmo_target_heatmap
            target_instruction = (
                molmo_instruction if molmo_instruction is not None else cfg.instruction
            )
        else:
            target_heatmap = snap.target_heatmap
            target_instruction = cfg.instruction

        # Target-centered front crop (``--use-target-front-crop``), cropped from
        # the unresized frame (RemoteAgent squashes every camera to 224x224 on
        # the way out) around whichever target the heatmap above came from.
        if cfg.use_target_front_crop >= 0:
            cameras[TARGET_CROP_KEY] = target_front_crop_from_point(
                cameras.get(POINT_PICK_CAMERA),
                molmo_target_point if cfg.use_molmo else snap.target_point,
                bottom_pct=cfg.use_target_front_crop,
            )

        obs_by_robot = {}
        for robot in cfg.robot_keys:
            robot_obs = build_vlagent_obs(
                cameras=cameras,
                joints=obs[robot]["joints"],
                gripper=obs[robot]["gripper"][0],
                instruction=target_instruction,
                robot_key=robot,
                info=dict(
                    # velo=obs[robot]["robot_state"]["dq_d"],
                    ee_xyz=obs[robot]["tquat_flange"][:3],
                    play_mode=snap.prev_play_mode,
                    # The server checks it against the checkpoint's gripper mode.
                    measured_gripper=cfg.measured_gripper,
                ),
                target_heatmap=target_heatmap,
                depths=depths,
                intrinsics=intrinsics,
            )
            obs_by_robot.update(robot_obs.obs)

        return Obs(obs=obs_by_robot, language_instruction=cfg.instruction)

    def act(self, obs: dict) -> dict[str, SingleAct]:
        return self._action_source.act(obs)

    def action_agents2rcs(self, action: dict[str, SingleAct]) -> dict[str, Any]:
        act = {}
        for robot in self._cfg.robot_keys:
            joints, gripper = unpack_single_act(action[robot])
            act[robot] = {
                "joints": np.asarray(joints, dtype=np.float32),
                "gripper": np.asarray([gripper], dtype=np.float32),
            }
        return act

    def _set_camera_windows_enabled(self, enabled: bool) -> None:
        if enabled == self._camera_windows_enabled:
            return
        if not enabled:
            cv2.destroyAllWindows()
        self._camera_windows_enabled = enabled

    def _show_camera_windows(self, obs: dict[str, Any]) -> None:
        if not self._camera_windows_enabled:
            return
        frames = obs.get("frames", {})
        for frame_name, frame_data in frames.items():
            rgb_frame = frame_data.get("rgb", {}).get("data")
            if rgb_frame is None:
                continue
            cv2.imshow(f"camera:{frame_name}", cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)

    def loop(self) -> None:
        obs, _ = self.env.reset()
        first_frame_camera_set = self.env.get_wrapper_attr("camera_set")
        self._first_frame_saved = maybe_save_first_frame(
            self._cfg,
            camera_set=first_frame_camera_set,
            first_frame_saved=self._first_frame_saved,
        )
        self._update_latest_frames(obs)
        use_cv2_windows = cv2_camera_windows_enabled(self._cfg)
        self._set_camera_windows_enabled(use_cv2_windows)
        self._show_camera_windows(obs)
        # first obs_dict build to update the interactive GUI
        _ = self.obs_rcs2agents(obs)
        self.verify_point_goal_format()
        logger.info(
            "interactive GUI active — click a point on %s, enter a goal, and submit",
            POINT_PICK_CAMERA,
        )

        while not self._shutdown_requested.is_set():
            self._sync_eval_outputs()
            self._drain_verdicts()
            self._drain_amendments()
            (
                start_requested,
                record_requested,
                success_requested,
                stop_requested,
                reload_requested,
                home_requested,
            ) = self._drain_commands()
            _goal_updated, goal_start_requested, goal_record_requested = self._drain_goal_updates()
            start_requested = start_requested or goal_start_requested
            record_requested = record_requested or goal_record_requested
            needs_fresh_obs = _goal_updated or (
                (start_requested or record_requested) and not self._episode_running
            )
            if needs_fresh_obs:
                refresh_policy_obs(self.env, obs, self._cfg.robot_keys)
                self._update_latest_frames(obs)
            if _goal_updated:
                # Goal-paced retry: the server may not have been up (or may
                # have been swapped by a reload) when the check last ran.
                self.verify_point_goal_format()

            if reload_requested:
                self._cfg = load_inference_config()
                self._policy_checkpoint = ""
                self._point_goal_format_checked = False
                use_cv2_windows = cv2_camera_windows_enabled(self._cfg)
                self._set_camera_windows_enabled(use_cv2_windows)
                try:
                    self.remote_agent.reconnect(
                        host=self._cfg.vlagents_host,
                        port=self._cfg.vlagents_port,
                        model=self._cfg.vlagents_model,
                        on_same_machine=self._cfg.on_same_machine,
                        jpeg_encoding=self._cfg.jpeg_encoding,
                    )
                    logger.info(
                        "reloaded config from %s with host=%s port=%s model=%s",
                        CONFIG_PATH,
                        self._cfg.vlagents_host,
                        self._cfg.vlagents_port,
                        self._cfg.vlagents_model,
                    )
                except Exception:
                    logger.exception("failed to reconnect after reloading %s", CONFIG_PATH)
                if isinstance(self.env, StorageWrapper):
                    self.env.base_dir = self._cfg.record_path
                    self.env.set_instruction(self._cfg.instruction)
                # A reload can name a different checkpoint: re-resolve the
                # recording folder and start a fresh eval log for it.
                self._eval_dir_resolved = False
                self._eval_dir_next_try = 0.0
                self._eval_logger = None
                obs = self._reset_episode()

            if success_requested:
                if self._episode_running:
                    logger.info("marking episode successful and resetting environment")
                self.env.get_wrapper_attr("success")()
                obs = self._reset_episode()

            if stop_requested:
                if self._episode_running:
                    logger.info("stopping episode and resetting environment")
                obs = self._reset_episode()

            if home_requested and self._move_robots_home():
                # The arm moved outside the policy loop: re-read the state the
                # next chunk will be conditioned on, and refresh the GUI frames.
                refresh_policy_obs(self.env, obs, self._cfg.robot_keys)
                self._update_latest_frames(obs)
                self._show_camera_windows(obs)

            if not self._episode_running:
                try:
                    ensure_server_ready(self.remote_agent)
                except Exception:
                    self._poll_camera_frames()
                    sleep(0.5)
                    continue
                if start_requested or record_requested:
                    if isinstance(self.env, StorageWrapper):
                        self.env.set_instruction(self._cfg.instruction)
                        if record_requested:
                            self.env.start_record()
                    logger.info(
                        "starting episode%s",
                        " with recording" if record_requested else "",
                    )
                    # async_molmo: the cache may hold an HL call made while
                    # the robot was idle (the startup build, or a scene the
                    # operator has since changed). Query once at episode start.
                    self._mark_molmo_refresh()
                    self._episode_running = True
                else:
                    self._poll_camera_frames()
                    sleep(0.05)
                    continue

            try:
                action = self.act(obs)
            except Exception:
                # An inference error (HL or LL RPC) used to propagate out of
                # ``loop`` and kill the controller thread outright -- the GUI
                # stayed up but the episode was dead and no further command
                # did anything. These are recoverable: drop the half-built
                # chunk, re-query the HL, and retry on the next tick. The
                # skill boundary (execution status -1) is where the HL is
                # re-queried, so that is where this fires most often.
                self._act_failures += 1
                logger.exception(
                    "inference failed (%d/%d consecutive); dropping the chunk and retrying",
                    self._act_failures,
                    _ACT_FAILURE_LIMIT,
                )
                self._action_source.reset()
                self._prev_play_mode = 1.0
                if self._cfg.use_molmo:
                    self._mark_molmo_refresh()
                refresh_policy_obs(self.env, obs, self._cfg.robot_keys)
                self._update_latest_frames(obs)
                if self._act_failures >= _ACT_FAILURE_LIMIT:
                    logger.error(
                        "giving up after %d consecutive inference failures; "
                        "stopping the episode (press start to retry)",
                        self._act_failures,
                    )
                    self._finish_command_timing()
                    self._episode_running = False
                    self._act_failures = 0
                sleep(0.5)
                continue
            self._act_failures = 0
            # Molmo2 'done' ends the episode (exec_status -1 only ends skills under use_molmo).
            if self._cfg.use_molmo and self._consume_molmo_done():
                logger.info("Molmo2 HL predicted 'done'; stopping episode")
                self._action_source.reset()
                self._prev_play_mode = 1.0
                self._finish_command_timing()
                self._episode_running = False
                refresh_policy_obs(self.env, obs, self._cfg.robot_keys)
                self._update_latest_frames(obs)
                continue
            # Execution status: -1 stops here and drops the rest of the chunk;
            # 0/1 are fed back as the next inference's state input. It rides in
            # info["play_mode"] because ManiFlowPolicy strips index 8 off the
            # action vector before sending (see ManiFlowPolicy.act in servers/maniflow.py).
            exec_status = min(float(a.info.get("play_mode", 1.0)) for a in action.values())
            if exec_status < -0.5:
                self._action_source.reset()
                self._prev_play_mode = 1.0  # -1 is never fed back
                if self._cfg.use_molmo:
                    # Deliberately no ``_finish_command_timing`` here: under
                    # Molmo this is a *skill* boundary inside a long-horizon
                    # run, and freezing the timer would make the logged
                    # duration measure only up to the first skill. The run's
                    # command ends at ``done``, at an operator stop/grade, or
                    # when inference gives up -- each of which freezes it.
                    # Molmo2 HL drives the task: the execute flag ends the
                    # *skill*, not the episode. Keep ``_episode_running`` set so
                    # the loop keeps calling ``act`` -- that is the only caller
                    # of ``_run_molmo_from_snapshot``, so clearing it would stop
                    # querying the HL too and leave the operator to press Start.
                    # The env is not stepped here, so re-read the observation the
                    # HL is about to look at; otherwise it would see the frame
                    # that just produced the stop and emit the same skill again.
                    # ``prev_action_str`` is deliberately not reset: the finished
                    # skill is the HL's context for choosing the next one.
                    logger.info("execution status -1; skill done, re-querying Molmo2 HL")
                    # With async_molmo the HL is only queried here, at the LL
                    # skill boundary; arm the one-shot so the next obs build
                    # runs it instead of reusing the finished skill's cache.
                    self._mark_molmo_refresh()
                    if self._cfg.go_home_after_skill:
                        with self._molmo_lock:
                            skill = self._molmo_last_language.lower().rstrip(".").strip()
                        if any(skill == s or skill.startswith(s + " ") for s in _GO_HOME_SKILLS):
                            logger.info("skill %r done; going home before the next HL query", skill)
                            self._move_robots_home(at_skill_boundary=True)
                    refresh_policy_obs(self.env, obs, self._cfg.robot_keys)
                    self._update_latest_frames(obs)
                    continue
                self._finish_command_timing()
                logger.info("execution status -1; stopping without moving the robot")
                self._episode_running = False
                continue
            if any(robot_action.done for robot_action in action.values()):
                logger.info("done issued by agent, resetting environment")
                self._finish_command_timing()
                obs = self._reset_episode()
                continue
            self._prev_play_mode = exec_status  # chunk's last step feeds the next obs
            a = self.action_agents2rcs(action)
            obs, _, _, _, info = self.env.step(a)
            self._update_latest_frames(obs)
            self._show_camera_windows(obs)

            if self._cfg.stop_after_action_chunk and self._action_source.just_finished_chunk:
                chunk_size = self._cfg.n_action_steps if self._cfg.n_action_steps is not None else 1
                logger.info(
                    "action chunk complete (%d step(s)); waiting for next command",
                    chunk_size,
                )
                self._finish_command_timing()
                self._episode_running = False
                continue

        self._set_camera_windows_enabled(False)
        self._action_source.close()
