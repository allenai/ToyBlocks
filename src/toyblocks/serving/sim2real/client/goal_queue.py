"""Command, goal and verdict state shared by the robot and dry-run controllers."""

from __future__ import annotations

import copy
import datetime
import logging
import threading
from collections import deque
from dataclasses import dataclass
from queue import Queue
from time import monotonic
from typing import Any, Protocol, runtime_checkable

import numpy as np

from toyblocks.serving.sim2real.client.goals import (
    target_heatmap_from_point,
    target_heatmap_spec_from_point,
)
from toyblocks.serving.sim2real.config.client import (
    InferenceConfig,
    sync_frame_conditioning,
    sync_point_goal_format,
)
from toyblocks.serving.sim2real.robot.cameras import (
    POINT_PICK_CAMERA,
)
from toyblocks.serving.sim2real.servers.rpc import (
    remote_checkpoint_path,
)

logger = logging.getLogger(__name__)

GoalQueueItem = tuple[str, tuple[str, float, float] | None, bool, bool]

# Extra camera carrying the front view frozen at the moment the goal point was
# clicked, which checkpoints trained with ``framework.use_previous_front_frame``
# consume on every inference.
PREV_FRAME_KEY = "prev_front_rgb"


def add_prev_front_rgb(cameras: dict[str, Any], prev_frame: np.ndarray | None) -> dict[str, Any]:
    """Add :data:`PREV_FRAME_KEY` to ``cameras`` (in place), live frame if unset."""
    if POINT_PICK_CAMERA in cameras:
        cameras[PREV_FRAME_KEY] = cameras[POINT_PICK_CAMERA] if prev_frame is None else prev_frame
    return cameras


# Graded commands kept for the GUI's ticker tape. Bounded: this is an operator
# aid, the eval log on disk is the record.
VERDICT_HISTORY = 25


@dataclass
class _GradedCommand:
    """The command a later success/failure verdict attaches to.

    Captured when the goal is submitted rather than when it is graded: by then
    the episode may already have been reset, which mints a new uuid and zeroes
    the step counter, losing the only handles on the recorded data.

    ``started_monotonic`` is stamped here too, so the logged duration measures
    how long the robot actually ran the command -- not how long the operator
    took to grade it afterwards. ``duration_s`` is filled in when the episode
    stops; a grade arriving before that measures up to the moment of grading.
    """

    goal: str
    instruction: str
    point: tuple[str, float, float] | None
    episode_uuid: str
    step_start: int
    recording: bool
    submitted_at: str
    started_monotonic: float
    duration_s: float | None = None


@runtime_checkable
class InferenceController(Protocol):
    """GUI-facing controller API implemented by full and dry-run inference."""

    _cfg: InferenceConfig
    _shutdown_requested: threading.Event

    def submit_command(self, command: str) -> None: ...
    def submit_verdict(self, success: bool) -> None: ...
    def claim_verdict(self, success: bool) -> str: ...
    def claim_amendment(self, success: bool) -> str: ...
    def submit_language_goal(
        self,
        goal: str,
        point: tuple[str, float, float] | None = None,
        *,
        auto_start: bool = True,
        record: bool = False,
    ) -> None: ...
    def submit_molmo_prompt(self, prompt: str, *, auto_start: bool = True) -> None: ...
    def clear_molmo_prompt(self) -> None: ...
    def request_shutdown(self) -> None: ...
    def get_latest_frames(self) -> dict[str, np.ndarray]: ...
    def capture_prev_front_rgb(self) -> None: ...
    @property
    def last_submitted_goal(self) -> str: ...
    @property
    def policy_checkpoint(self) -> str: ...
    @property
    def eval_log_path(self) -> str: ...
    @property
    def target_heatmap_preview(self) -> np.ndarray | None: ...
    @property
    def pending_verdict_command(self) -> str: ...
    @property
    def command_runtime(self) -> tuple[float, bool]: ...
    @property
    def command_history(self) -> list[dict[str, Any]]: ...
    @property
    def verdict_tally(self) -> tuple[int, int]: ...
    @property
    def current_skill(self) -> str: ...
    @property
    def episode_running(self) -> bool: ...
    @property
    def molmo_prompt(self) -> str: ...
    def get_molmo_state(self) -> dict[str, Any]: ...


class GoalQueueMixin:
    """Shared queues and GUI-facing methods for inference controllers."""

    def _init_goal_queue_state(self, cfg: InferenceConfig) -> None:
        self._cfg = cfg
        self._command_queue: Queue[str] = Queue()
        self._goal_queue: Queue[GoalQueueItem] = Queue()
        self._verdict_queue: Queue[bool] = Queue()
        self._shutdown_requested = threading.Event()
        self._frames_lock = threading.Lock()
        self._latest_frames: dict[str, np.ndarray] = {}
        self._last_submitted_goal = cfg.instruction
        self._target_point: tuple[str, float, float] | None = None
        self._target_heatmap: np.ndarray | None = None
        self._target_heatmap_preview: np.ndarray | None = None
        # Front view frozen when the goal point was clicked, sent as
        # ``prev_front_rgb``. Guarded by ``_frames_lock``: the GUI thread
        # captures it, the inference thread reads it while building an obs.
        self._prev_front_rgb: np.ndarray | None = None
        self._policy_checkpoint = ""
        self._point_goal_format_checked = False
        # Run timer for the command currently submitted: started when the goal
        # is applied, stopped when the episode resets. ``_command_ended`` stays
        # None while the command is still running.
        self._command_started: float | None = None
        self._command_ended: float | None = None
        self._pending_verdict_goal = ""
        # The goal the run timer refers to. Unlike ``_pending_verdict_goal``
        # this survives grading, so a frozen time stays labelled with the skill
        # that produced it.
        self._timed_goal = ""
        self._verdict_history: deque[dict[str, Any]] = deque(maxlen=VERDICT_HISTORY)
        # Running totals for every grade this run. Kept apart from
        # ``_verdict_history``, which is a bounded deque and so cannot answer
        # for commands older than :data:`VERDICT_HISTORY`.
        self._verdict_successes = 0
        self._verdict_total = 0
        # One grade per command. Claimed on the caller's thread so a second
        # grade is refused at the source rather than silently dropped a tick
        # later, when the inference loop gets round to the queue.
        self._verdict_lock = threading.Lock()
        self._verdict_claimed = False
        self._amendment_queue: Queue[bool] = Queue()
        # Molmo2 HL state. ``_molmo_lock`` guards every field below so the
        # obs-build thread (worker in temporal_agg mode, main thread
        # otherwise) can publish the latest inference output while the GUI
        # thread reads it — without either side seeing torn state or
        # racing on the one-shot ``reset_prev_action`` flag consumed by
        # ``_snapshot_for_build``. Empty defaults are safe: ``obs_rcs2agents``
        # only touches this state when ``cfg.use_molmo`` is set.
        self._molmo_lock = threading.Lock()
        self._molmo_prompt: str = cfg.molmo_prompt
        # One-shot flag: tell the Molmo2 server to clear its rolling
        # ``prev_action_str`` on the next inference call. Set to True at
        # startup, on every ``env.reset``, and on HL-prompt updates so the
        # ``Previous action:`` prefix never leaks across episodes / re-tasks.
        # ``_snapshot_for_build`` atomically read-and-clears this flag under
        # ``_molmo_lock`` so exactly one worker call consumes it.
        self._molmo_reset_prev_action: bool = True
        # Latest Molmo2 output mirrored for the GUI + recording (all under
        # ``_molmo_lock``).
        self._molmo_last_raw: str = ""
        self._molmo_last_language: str = ""
        self._molmo_last_target_xy: tuple[float, float] | None = None
        self._molmo_last_target_point: tuple[str, float, float] | None = None
        self._molmo_last_prev_action_str: str = ""
        self._molmo_last_model_prompt: str = ""
        # ``async_molmo`` state (also under ``_molmo_lock``): one-shot
        # "the HL is stale, run it on the next obs build" flag plus the
        # cached derivation of the last HL call that every build in between
        # reuses. Pending starts True so the first build always queries.
        self._molmo_refresh_pending: bool = True
        self._molmo_cached_heatmap: np.ndarray | None = None
        self._molmo_cached_instruction: str | None = None
        self._molmo_cached_target_point: tuple[str, float, float] | None = None
        # Set when HL emits ``done``; consumed by the main loop to end the episode.
        self._molmo_done_pending: bool = False

    def _start_command_timer(self, goal: str) -> float:
        """Begin timing ``goal``; returns the monotonic start stamp."""
        self._command_started = monotonic()
        self._command_ended = None
        self._pending_verdict_goal = goal
        self._timed_goal = goal
        # A new command is gradeable again, whatever happened to the last one.
        self._release_verdict_claim()
        return self._command_started

    def _stop_command_timer(self) -> None:
        """Freeze the timer at the moment the episode stopped, once."""
        if self._command_started is not None and self._command_ended is None:
            self._command_ended = monotonic()

    @property
    def command_runtime(self) -> tuple[float, bool]:
        """``(seconds, still running)`` for the command last submitted.

        ``(0.0, False)`` before anything has been submitted. The GUI polls this
        to drive its timer, so it keeps reporting the final duration after the
        episode stops instead of resetting to zero.
        """
        start = self._command_started
        if start is None:
            return 0.0, False
        if self._command_ended is None:
            return monotonic() - start, True
        return self._command_ended - start, False

    @property
    def pending_verdict_command(self) -> str:
        """Goal awaiting a success/failure grade; ``""`` when there is none.

        Empty before the first command of a run, and again after each grade is
        written -- the GUI uses it to say whether a verdict will actually land.
        """
        return self._pending_verdict_goal

    def _record_verdict(self, goal: str, success: bool, duration_s: float) -> None:
        """Remember a grade for the GUI tape, oldest first, and count it.

        The single choke point for "a grade actually landed" -- reached only
        after the eval log line is written -- so the tally never counts a
        verdict that was dropped or refused.
        """
        self._verdict_total += 1
        self._verdict_successes += int(bool(success))
        self._verdict_history.append(
            {
                "goal": goal,
                "success": bool(success),
                "duration_s": round(duration_s, 3),
                "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            }
        )

    @property
    def command_history(self) -> list[dict[str, Any]]:
        """Grades given so far this run, oldest first, capped at
        :data:`VERDICT_HISTORY`. Drives the GUI tape; the eval log is the record."""
        return list(self._verdict_history)

    @property
    def episode_running(self) -> bool:
        """Whether a command is executing on the robot right now."""
        return False

    @property
    def current_skill(self) -> str:
        """Skill the run timer is showing: the one running, or the last to run.

        ``""`` only before the first command of a run, where the GUI falls back
        to a generic label.
        """
        return self._timed_goal

    @property
    def verdict_tally(self) -> tuple[int, int]:
        """``(successes, graded)`` over every command graded this run.

        Uncapped, unlike :attr:`command_history`, and reset only by restarting
        the client -- a reload keeps counting, since it grades the same robot.
        """
        return self._verdict_successes, self._verdict_total

    def verify_point_goal_format(self) -> None:
        """Check point_goal_format against the loaded checkpoint, once.

        Uses the checkpoint path the server reports, so a server on this
        machine needs no configuration; a remote one resolves to nothing and
        leaves the configured format alone. Re-armed by a config reload, since
        that can point at a different checkpoint.
        """
        if self._point_goal_format_checked:
            return
        checkpoint = self.policy_checkpoint
        if not checkpoint and not self._cfg.model_config_path:
            return  # server has not answered yet; retry on the next call
        sync_point_goal_format(self._cfg, checkpoint)
        # The checkpoint the server actually loaded also decides the extra
        # cameras. Like the call above, it wins here (loudly): by this point a
        # CLI flag and a JSON value are indistinguishable, and the checkpoint
        # is the only thing that knows what the encoder expects.
        sync_frame_conditioning(self._cfg, checkpoint, sync_depth=False)
        self._point_goal_format_checked = True

    def _set_target_point(
        self,
        point: tuple[str, float, float] | None,
        *,
        src_frame_size: tuple[float, float] | None = None,
    ) -> None:
        self._target_point = point
        if point is None or not self._cfg.include_heatmap:
            self._target_heatmap = None
            self._target_heatmap_preview = None
            return
        preview = target_heatmap_from_point(
            point,
            src_frame_size,
            target_sigma=self._cfg.target_sigma,
        )
        self._target_heatmap_preview = preview
        # Policy-space (u, v); the server rebuilds the heatmap.
        self._target_heatmap = target_heatmap_spec_from_point(point, src_frame_size)
        if self._target_heatmap is not None:
            logger.info(
                "target_heatmap ready for policy obs: shape=%s",
                self._target_heatmap.shape,
            )
        elif point is not None and self._cfg.include_heatmap:
            logger.warning("include_heatmap=true but failed to build target heatmap")
        elif self._cfg.include_heatmap:
            logger.debug("include_heatmap=true but no point selected yet")

    @property
    def target_heatmap_preview(self) -> np.ndarray | None:
        return self._target_heatmap_preview

    def capture_prev_front_rgb(self) -> None:
        """Freeze the current front frame as the policy's ``prev_front_rgb``.

        Called by the GUI when a goal point is clicked. ``_latest_frames`` holds
        the camera image exactly as the policy sees it -- the click marker and
        the heatmap overlay are drawn on copies at render time and never reach
        it. Falls back to ``None`` (i.e. the live frame) when nothing is there.
        """
        with self._frames_lock:
            frame = self._latest_frames.get(POINT_PICK_CAMERA)
            self._prev_front_rgb = None if frame is None else np.array(frame, copy=True)
        logger.info("captured %s at click", PREV_FRAME_KEY)

    @property
    def prev_front_rgb(self) -> np.ndarray | None:
        with self._frames_lock:
            return self._prev_front_rgb

    def submit_command(self, command: str) -> None:
        self._command_queue.put(command)

    def submit_verdict(self, success: bool) -> None:
        """Grade the command that ran last; applied on the inference thread."""
        self._verdict_queue.put(bool(success))

    def claim_verdict(self, success: bool) -> str:
        """Queue a grade for the pending command, at most once per command.

        Returns the goal the grade was queued against, or ``""`` when there is
        nothing to grade: no command has run yet, or this one was already
        graded -- a "Stop (success/failed)" followed by a "Submit
        (success/failed)" must not write a second line for the same skill.

        The claim is taken here, on the caller's thread, rather than where the
        inference loop drains the queue. The loop can be a tick behind, and a
        GUI that has to answer "was this graded?" immediately would otherwise
        promise a verdict that is later dropped.
        """
        with self._verdict_lock:
            goal = self.pending_verdict_command
            if not goal or self._verdict_claimed:
                return ""
            self._verdict_claimed = True
        self.submit_verdict(success)
        return goal

    def claim_amendment(self, success: bool) -> str:
        """Queue a correction of the last grade, for a mis-graded command.

        Only when nothing is running and nothing is awaiting a grade -- that is
        the state a "Stop (success/failed)" lands in once it has already graded
        the command, so pressing the other one straight after reads as "no,
        that one was the other way round". Returns the goal whose grade will be
        corrected, or ``""`` when this is not that situation: a running command
        or a pending grade belongs to :meth:`claim_verdict`, and a run that has
        graded nothing yet has nothing to correct.
        """
        with self._verdict_lock:
            if self.episode_running or self.pending_verdict_command:
                return ""
            if not self._verdict_history:
                return ""
            goal = str(self._verdict_history[-1]["goal"])
        self._amendment_queue.put(bool(success))
        return goal

    def _amend_history(self, success: bool) -> tuple[str, bool] | None:
        """Correct the last grade in the tape and the tally.

        Returns ``(goal, changed)``, or None when there is nothing to correct.
        ``changed`` is False when the grade already had that value, so callers
        can skip rewriting the log for a no-op.
        """
        if not self._verdict_history:
            return None
        last = self._verdict_history[-1]
        goal = str(last["goal"])
        if bool(last["success"]) == bool(success):
            return goal, False
        last["success"] = bool(success)
        # The command was counted once already; only which way it counted moves.
        self._verdict_successes += 1 if success else -1
        return goal, True

    def _release_verdict_claim(self) -> None:
        """Make the pending command gradeable again (new command, or a claimed
        grade that could not be written)."""
        with self._verdict_lock:
            self._verdict_claimed = False

    def submit_language_goal(
        self,
        goal: str,
        point: tuple[str, float, float] | None = None,
        *,
        auto_start: bool = True,
        record: bool = False,
    ) -> None:
        self._goal_queue.put((goal, point, auto_start, record))

    def request_shutdown(self) -> None:
        self._shutdown_requested.set()

    def get_latest_frames(self) -> dict[str, np.ndarray]:
        with self._frames_lock:
            return copy.deepcopy(self._latest_frames)

    @property
    def last_submitted_goal(self) -> str:
        return self._last_submitted_goal

    @property
    def policy_checkpoint(self) -> str:
        """Checkpoint the vlagents server loaded; ``""`` until it answers.

        Asked of the server once and cached, then retried on every read while
        the answer is still empty (server not up yet, or started from a
        ``servers.maniflow`` without ``exposed_checkpoint_path``). Only an
        already-connected agent is used, so a dry run without a server never
        dials one just to fill in the GUI footer.
        """
        if not self._policy_checkpoint:
            agent = getattr(self, "remote_agent", None)
            if agent is None:
                agent = getattr(self, "_remote_agent", None)
            if agent is not None:
                self._policy_checkpoint = remote_checkpoint_path(agent)
        return self._policy_checkpoint

    @property
    def eval_log_path(self) -> str:
        """Eval log this controller appends to; ``""`` when it writes none."""
        return ""

    # ---- Molmo2 HL state (used by the interactive GUI + inference loop) -----

    @property
    def molmo_prompt(self) -> str:
        with self._molmo_lock:
            return self._molmo_prompt

    def submit_molmo_prompt(self, prompt: str, *, auto_start: bool = True) -> None:
        """Update the HL prompt fed to the Molmo2 server (called from the GUI).

        Piggy-backs on the goal queue so the inference loop consumes it on
        the next iteration like a regular language-goal submission. The
        LL instruction + heatmap are re-derived from the Molmo2 output
        every step, so no click/point is needed.
        """
        prompt = str(prompt or "").strip()
        with self._molmo_lock:
            self._molmo_prompt = prompt
        # Mutating cfg from the caller thread is safe: it's a scalar rebind.
        self._cfg.molmo_prompt = prompt
        self._goal_queue.put((f"__molmo__:{prompt}", None, auto_start, False))

    def clear_molmo_prompt(self) -> None:
        """Forget the HL prompt, so the GUI stops showing a stale one.

        Deliberately does *not* go through the goal queue the way
        :meth:`submit_molmo_prompt` does: this runs when the episode is being
        stopped, and queueing an empty ``__molmo__:`` goal would hand the
        inference loop one more thing to consume on its way down.
        """
        with self._molmo_lock:
            self._molmo_prompt = ""
        self._cfg.molmo_prompt = ""

    def _record_molmo_output(
        self,
        *,
        raw: str,
        language: str,
        target_xy: tuple[float, float] | None,
        target_point: tuple[str, float, float] | None,
        prev_action_str: str = "",
        model_prompt: str = "",
    ) -> None:
        """Publish the latest Molmo2 output under ``_molmo_lock`` (thread-safe).

        Called from ``obs_rcs2agents`` on whichever thread is currently
        building the observation (worker thread in temporal_agg mode).
        """
        with self._molmo_lock:
            self._molmo_last_raw = raw
            self._molmo_last_language = language
            self._molmo_last_target_xy = target_xy
            self._molmo_last_target_point = target_point
            self._molmo_last_prev_action_str = prev_action_str
            self._molmo_last_model_prompt = model_prompt

    def get_molmo_state(self) -> dict[str, Any]:
        """Snapshot of the latest Molmo2 HL output, for the interactive GUI."""
        with self._molmo_lock:
            return {
                "prompt": self._molmo_prompt,
                "raw": self._molmo_last_raw,
                "language": self._molmo_last_language,
                "target_xy": self._molmo_last_target_xy,
                "target_point": self._molmo_last_target_point,
                "prev_action_str": self._molmo_last_prev_action_str,
                "model_prompt": self._molmo_last_model_prompt,
            }

    def _mark_molmo_reset(self) -> None:
        """Flag the Molmo2 server to clear its ``prev_action_str`` on the
        next inference call. Called on every ``env.reset`` and HL-prompt
        change so the ``Previous action:`` prefix never crosses episodes.

        The mirrored prediction is dropped at the same time. It describes the
        episode that just ended, and the GUI paints ``target_point`` onto the
        camera panel unconditionally -- left in place it would show the last
        episode's marker and skill as if they were current, until the next
        inference happens to overwrite them. The operator's HL prompt is
        deliberately kept: that is an input, not a prediction.
        """
        with self._molmo_lock:
            self._molmo_reset_prev_action = True
            self._molmo_last_raw = ""
            self._molmo_last_language = ""
            self._molmo_last_target_xy = None
            self._molmo_last_target_point = None
            self._molmo_last_prev_action_str = ""
            self._molmo_last_model_prompt = ""
            self._molmo_refresh_pending = True
            self._molmo_cached_heatmap = None
            self._molmo_cached_instruction = None
            self._molmo_cached_target_point = None
            self._molmo_done_pending = False

    def _mark_molmo_refresh(self) -> None:
        """Arm one fresh Molmo2 HL call on the next observation build.

        Only consulted when ``cfg.async_molmo`` is set; with the flag off
        every build queries the HL anyway. Called at the low-level skill
        boundary (execution status -1), which is the point at which the
        cached skill + target pixel stop describing what the robot should
        do next. The mirrored prediction and ``prev_action_str`` are
        deliberately left alone: the finished skill is the HL's context for
        choosing the next one (unlike :meth:`_mark_molmo_reset`).
        """
        with self._molmo_lock:
            self._molmo_refresh_pending = True

    def _consume_molmo_done(self) -> bool:
        with self._molmo_lock:
            done = self._molmo_done_pending
            self._molmo_done_pending = False
            return done
