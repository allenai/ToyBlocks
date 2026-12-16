"""The no-robot controller (``DryRunInference``)."""

from __future__ import annotations

import logging
from queue import Empty
from time import sleep
from typing import Any

import numpy as np
from vlagents.client import RemoteAgent

from toyblocks.serving.sim2real.client.goal_queue import GoalQueueMixin, add_prev_front_rgb
from toyblocks.serving.sim2real.client.goals import (
    TARGET_CROP_KEY,
    allowed_goal_actions_display,
    instruction_from_goal,
    is_valid_goal_action,
    src_frame_size_for_point,
    target_front_crop_from_point,
)
from toyblocks.serving.sim2real.client.observations import (
    build_dry_run_obs,
)
from toyblocks.serving.sim2real.config.client import (
    CONFIG_PATH,
    InferenceConfig,
    load_inference_config,
)
from toyblocks.serving.sim2real.robot.cameras import (
    INTERACTIVE_GUI_CAMERAS,
    POINT_PICK_CAMERA,
    maybe_save_first_frame,
    mock_camera_frame,
    read_camera_frames,
    try_open_hardware_camera_set,
)
from toyblocks.serving.sim2real.servers.ffstereo import (
    FFStereoClient,
)
from toyblocks.serving.sim2real.servers.rpc import (
    enable_rpyc_tcp_nodelay,
    remote_agent_act,
)

logger = logging.getLogger(__name__)


class DryRunInference(GoalQueueMixin):
    """Interactive GUI backend without robot motion; uses cameras when available."""

    def __init__(self, cfg: InferenceConfig) -> None:
        self._init_goal_queue_state(cfg)
        self._camera_set = try_open_hardware_camera_set()
        self._using_mock_cameras = self._camera_set is None
        self._live_camera_names: set[str] = set()
        self._latest_frames = self._fallback_frames()
        self._first_frame_saved = False
        # Lazy: dry-run should start without a vlagents server (connect on goal submit).
        self._remote_agent: RemoteAgent | None = None
        # Same story for the ffstereo depth server: only connect on the first
        # frame poll that actually has an L/R pair. If the connect fails once
        # we stop retrying so the poll loop does not spam the log; `o` reload
        # clears the flag to give a restarted server a chance.
        self._ffstereo: FFStereoClient | None = None
        self._ffstereo_init_failed = False
        self._ffstereo_runtime_warned = False
        if self._using_mock_cameras:
            logger.warning("dry-run: no hardware cameras; showing mock frames")
        else:
            self._live_camera_names = set(self._camera_set.camera_names)
            self._poll_camera_frames()
            missing = [cam for cam in INTERACTIVE_GUI_CAMERAS if cam not in self._live_camera_names]
            if missing:
                logger.info(
                    "dry-run using live cameras [%s]; mock placeholders for [%s]",
                    ", ".join(sorted(self._live_camera_names)),
                    ", ".join(missing),
                )
        self._first_frame_saved = maybe_save_first_frame(
            self._cfg,
            camera_set=self._camera_set,
            first_frame_saved=self._first_frame_saved,
        )

    def _fallback_frames(self) -> dict[str, np.ndarray]:
        return {cam: mock_camera_frame(cam) for cam in INTERACTIVE_GUI_CAMERAS}

    def _get_remote_agent(self) -> RemoteAgent:
        if self._remote_agent is None:
            enable_rpyc_tcp_nodelay()
            self._remote_agent = RemoteAgent(
                self._cfg.vlagents_host,
                self._cfg.vlagents_port,
                self._cfg.vlagents_model,
                self._cfg.on_same_machine,
                self._cfg.jpeg_encoding,
            )
        return self._remote_agent

    def _reset_remote_agent(self) -> None:
        if self._remote_agent is None:
            return
        try:
            self._remote_agent.close()
        except Exception:
            logger.exception("failed to close dry-run remote agent")
        self._remote_agent = None

    def _get_ffstereo(self) -> FFStereoClient | None:
        """Return the ffstereo client, connecting on first use.

        Returns ``None`` when ``cfg.use_ffstereo`` is off or the connect has
        already failed this session (see ``_ffstereo_init_failed``).
        """
        if not self._cfg.use_ffstereo or self._ffstereo_init_failed:
            return None
        if self._ffstereo is None:
            try:
                self._ffstereo = FFStereoClient.from_config(self._cfg)
            except Exception:
                logger.exception(
                    "dry-run: failed to connect to ffstereo server at %s:%d; "
                    "depth panels disabled until config reload (o)",
                    self._cfg.ffstereo_host,
                    self._cfg.ffstereo_port,
                )
                self._ffstereo_init_failed = True
                return None
        return self._ffstereo

    def _reset_ffstereo(self) -> None:
        if self._ffstereo is not None:
            try:
                self._ffstereo.close()
            except Exception:
                logger.exception("failed to close dry-run ffstereo client")
        self._ffstereo = None
        self._ffstereo_init_failed = False
        self._ffstereo_runtime_warned = False

    def _rcs_style_frames(self) -> dict[str, dict[str, Any]]:
        """Return frames in the RCS obs format (``{cam: {"rgb": {"data",
        "intrinsics"}}}``) so :class:`FFStereoClient` can pair L/R and
        rescale disparity. ``read_camera_frames`` drops intrinsics and the
        ``_right`` twins, both of which the depth server needs.
        """
        if self._camera_set is None:
            return {}
        frameset = self._camera_set.get_latest_frames()
        if frameset is None:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for cam_name, frame in frameset.frames.items():
            color = getattr(frame.camera, "color", None)
            if color is None or getattr(color, "data", None) is None:
                continue
            K = getattr(color, "intrinsics", None)
            out[cam_name] = {
                "rgb": {
                    "data": np.asarray(color.data),
                    "intrinsics": (np.asarray(K) if K is not None else None),
                }
            }
        return out

    def close(self) -> None:
        self._reset_remote_agent()
        self._reset_ffstereo()
        if self._camera_set is not None:
            try:
                self._camera_set.close()
            except Exception:
                logger.exception("failed to close dry-run cameras")

    def _drain_commands(self) -> None:
        while True:
            try:
                command = self._command_queue.get_nowait()
            except Empty:
                break
            labels = {
                "e": "start",
                "r": "start+record",
                "q": "stop/reset",
                "s": "success/reset",
                "o": "reload config",
                "h": "go home",
            }
            if command == "o":
                self._cfg = load_inference_config()
                self._cfg.dry_run = True
                self._policy_checkpoint = ""
                self._point_goal_format_checked = False
                self._reset_remote_agent()
                # Drop the depth client too so use_ffstereo / host / port
                # toggles in the JSON take effect on the next poll tick.
                self._reset_ffstereo()
                logger.info("dry-run reloaded config from %s", CONFIG_PATH)
                continue
            if command in {"q", "s"}:
                self._stop_command_timer()
            logger.info("dry-run command: %s", labels.get(command, command))

    def _drain_verdicts(self) -> None:
        """Report and discard grades. Dry runs write no eval log, but draining
        keeps the queue bounded and rehearses the GUI's grading flow."""
        while True:
            try:
                success = self._verdict_queue.get_nowait()
            except Empty:
                break
            verdict = "success" if success else "failure"
            if not self._pending_verdict_goal:
                logger.info("dry-run: nothing to grade; ignoring %s verdict", verdict)
                continue
            duration_s, _running = self.command_runtime
            logger.info(
                "dry-run: would grade %r as %s after %.1fs",
                self._pending_verdict_goal,
                verdict,
                duration_s,
            )
            self._record_verdict(self._pending_verdict_goal, success, duration_s)
            self._pending_verdict_goal = ""

    def _drain_amendments(self) -> None:
        """Correct the last grade in the tape and tally; dry runs keep no log."""
        while True:
            try:
                success = self._amendment_queue.get_nowait()
            except Empty:
                break
            verdict = "success" if success else "failure"
            target = self._amend_history(success)
            if target is None:
                logger.warning("nothing to correct; ignoring %s amendment", verdict)
                continue
            logger.info("dry-run: corrected the grade for %r to %s", target[0], verdict)

    def _drain_goal_updates(self) -> bool:
        goal_updated = False
        while True:
            try:
                goal, point, _auto_start, record = self._goal_queue.get_nowait()
            except Empty:
                break

            # Molmo2 HL prompt update (same sentinel as ModelInference). In
            # dry-run there is no policy loop to refill, but the GUI still
            # needs the mirrored prompt to keep the text box in sync.
            if isinstance(goal, str) and goal.startswith("__molmo__:"):
                new_prompt = goal[len("__molmo__:") :].strip()
                # ``submit_molmo_prompt`` already wrote through under the lock;
                # log + set the flag for GUI-visible reset marker.
                self._mark_molmo_reset()
                goal_updated = True
                logger.info("dry-run updated Molmo2 HL prompt: %s", new_prompt)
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
            self._start_command_timer(goal)
            goal_updated = True
            suffix = " (record requested)" if record else ""
            logger.info("dry-run submitted language goal: %s%s", instruction, suffix)
            self._ping_server()

        return goal_updated

    def _ping_server(self) -> None:
        self.verify_point_goal_format()
        try:
            self._poll_camera_frames()
            remote_agent = self._get_remote_agent()
            cameras = self.get_latest_frames()
            if self._cfg.include_prev_frame:
                add_prev_front_rgb(cameras, self.prev_front_rgb)
            if self._cfg.use_target_front_crop >= 0:
                cameras[TARGET_CROP_KEY] = target_front_crop_from_point(
                    cameras.get(POINT_PICK_CAMERA),
                    self._target_point,
                    bottom_pct=self._cfg.use_target_front_crop,
                )
            act = remote_agent_act(
                remote_agent,
                build_dry_run_obs(
                    self._cfg,
                    cameras,
                    target_heatmap=self._target_heatmap,
                ),
            )
            logger.info(
                "dry-run server ping ok (%d action step(s) returned)",
                len(act.acts),
            )
        except Exception:
            logger.warning(
                "dry-run server ping skipped (is vlagents server running?)",
                exc_info=True,
            )

    def _poll_camera_frames(self) -> None:
        if self._camera_set is None:
            return
        latest = read_camera_frames(self._camera_set)
        merged = self._fallback_frames()
        merged.update(latest)

        # ModelInference.obs_rcs2agents runs ffstereo on the RCS obs; dry-run
        # never builds a full obs, so do the same step here off the raw
        # frameset. The GUI's depth panels read the same _latest_frames keys
        # (``<cam>_depth``) whether they came from the ZED driver, the real
        # inference loop, or this call.
        client = self._get_ffstereo()
        if client is not None:
            rcs_frames = self._rcs_style_frames()
            if rcs_frames:
                try:
                    depths, _intrinsics = client.depths_from_frames(
                        rcs_frames,
                        clip_m=self._cfg.ffstereo_clip_m,
                        clip_min_m=self._cfg.ffstereo_clip_min_m,
                    )
                except Exception:
                    # Log once per session: the poll loop runs at 20 Hz and a
                    # broken server would otherwise fill the log.
                    if not self._ffstereo_runtime_warned:
                        logger.exception(
                            "dry-run: ffstereo depths_from_frames failed; "
                            "further errors will be suppressed until config "
                            "reload (o). Common causes: INCLUDE_RIGHT=False "
                            "in config/hardware.py, or the depth server died."
                        )
                        self._ffstereo_runtime_warned = True
                else:
                    for key, depth in depths.items():
                        merged[key] = np.asarray(depth)

        with self._frames_lock:
            self._latest_frames = merged

    def loop(self) -> None:
        if self._using_mock_cameras:
            logger.info(
                "dry-run mode: mock cameras, no robot. "
                "Submit goals from the GUI to test prompt formatting / server connectivity."
            )
        else:
            logger.info(
                "dry-run mode: hardware cameras active, no robot motion. "
                "Submit goals from the GUI to test prompts / server connectivity."
            )
        self.verify_point_goal_format()
        while not self._shutdown_requested.is_set():
            self._drain_verdicts()
            self._drain_amendments()
            self._drain_commands()
            self._drain_goal_updates()
            self._poll_camera_frames()
            sleep(0.05)
