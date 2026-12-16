"""Molmo2 high-level planner calls of the robot controller."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from rcs.envs.storage_wrapper import StorageWrapper

from toyblocks.serving.sim2real.client.goals import (
    format_language_goal,
    policy_space_uv,
    target_heatmap_spec_from_point,
)

if TYPE_CHECKING:
    from toyblocks.serving.sim2real.client.controller import _ObsBuildSnapshot


class MolmoPlannerMixin:
    """Runs the Molmo2 HL for ``ModelInference`` and publishes or caches its output."""

    def _run_molmo_from_snapshot(
        self, obs: dict[str, Any], snap: _ObsBuildSnapshot
    ) -> tuple[np.ndarray | None, str, dict[str, Any]]:
        """Run one Molmo2 HL step and derive ManiFlow's ``target_heatmap`` +
        LL instruction. Pure w.r.t. controller state — safe to call from the
        worker thread.

        Returns ``(target_heatmap, instruction, mirror)``, where ``mirror``
        holds the fields the GUI + recording surface expose
        (``raw``, ``language``, ``target_xy``, ``target_point``,
        ``prev_action_str``, ``model_prompt``). The caller publishes
        ``mirror`` into shared state under ``_molmo_lock`` via
        :meth:`_publish_molmo`.
        """
        assert snap.molmo is not None, (
            "cfg.use_molmo=True but molmo client is None; "
            "_snapshot_for_build should have eagerly initialised it."
        )
        front_entry = obs["frames"].get("front_rgb")
        if front_entry is None or front_entry.get("rgb", {}).get("data") is None:
            raise ValueError(
                "use_molmo=true but obs['frames'] has no 'front_rgb'; "
                "Molmo2 requires the front camera."
            )
        front_rgb = np.asarray(front_entry["rgb"]["data"])
        src_h, src_w = front_rgb.shape[:2]
        src_frame_size = (float(src_w), float(src_h))

        front_view_only = bool(snap.cfg.molmo_front_view_only)
        gripper_rgb: np.ndarray | None = None
        if not front_view_only:
            gripper_entry = obs["frames"].get("gripper_rgb")
            if gripper_entry is None or gripper_entry.get("rgb", {}).get("data") is None:
                raise ValueError(
                    "use_molmo=true and molmo_front_view_only=false but "
                    "obs['frames'] has no 'gripper_rgb'; set "
                    "molmo_front_view_only=true for a front-only checkpoint."
                )
            gripper_rgb = np.asarray(gripper_entry["rgb"]["data"])

        # Send the full front frame at Molmo2's training resolution
        # (``cfg.molmo_input_size``); the server crops it per the checkpoint's
        # training config, and checks ``molmo_input_size`` /
        # ``molmo_front_crop`` / ``molmo_front_view_only`` against that config.
        # The resize is a no-op when the live frame already matches.
        molmo_w, molmo_h = (int(v) for v in snap.cfg.molmo_input_size)
        crop = snap.cfg.molmo_front_crop
        if (src_w, src_h) != (molmo_w, molmo_h):
            front_rgb_molmo_full = cv2.resize(
                front_rgb,
                (molmo_w, molmo_h),
                interpolation=cv2.INTER_AREA,
            )
        else:
            front_rgb_molmo_full = front_rgb

        result = snap.molmo.infer(
            front_rgb_molmo_full,
            snap.molmo_prompt,
            gripper_rgb=gripper_rgb,
            reset_prev_action=snap.molmo_reset_prev_action,
            use_prev_action=snap.cfg.molmo_use_prev_action,
            image_size=(molmo_w, molmo_h),
            front_crop=tuple(int(v) for v in crop) if crop is not None else None,
            front_view_only=front_view_only,
        )
        raw = str(result.get("raw") or "")
        language = str(result.get("language") or "").strip()
        if language.lower().rstrip(".").strip() == "done":
            with self._molmo_lock:
                self._molmo_done_pending = True
        target_xy = result.get("target_xy")
        target_xy_tuple: tuple[float, float] | None
        target_point: tuple[str, float, float] | None
        if target_xy is not None:
            target_xy_tuple = (float(target_xy[0]), float(target_xy[1]))
            # ``target_xy`` is an absolute pixel coordinate in the full
            # Molmo-space frame (``molmo_input_size``) for both answer
            # formats, even when the input the model saw was cropped -- the
            # legacy ``<u,v>`` is labelled in full-frame coords, and the
            # server already lifts an html-v2 0-1000 point out of the crop
            # it took (from the checkpoint's training config). So no
            # (x0, y0) shift here. Lift once from Molmo-space to the live
            # front_rgb canvas (src_w x src_h, i.e. the actual ZED
            # resolution). The GUI marker is drawn on the live frame and the
            # heatmap builder / ``action_goal`` language convert down to the
            # 640x360 ManiFlow policy space themselves via
            # ``src_frame_size``, so staying in live coords here keeps every
            # consumer consistent across Molmo input resolutions. No-op when
            # the live frame already matches ``molmo_input_size``.
            # ``target_xy_tuple`` below stays as the raw Molmo output so the
            # GUI readout matches the raw string.
            target_u = target_xy_tuple[0] * src_w / molmo_w
            target_v = target_xy_tuple[1] * src_h / molmo_h
            target_point = ("front_rgb", target_u, target_v)
        else:
            target_xy_tuple = None
            target_point = None

        # Build the target heatmap locally (no ``self.*`` mutation) using the
        # same 640x360 rescale + Gaussian the click path uses, so ManiFlow
        # sees an identical contract whether the target came from a human
        # click or the HL model.
        target_heatmap: np.ndarray | None = None
        if snap.cfg.include_heatmap and target_point is not None:
            target_heatmap = target_heatmap_spec_from_point(target_point, src_frame_size)

        # Build the LL instruction in the same format as ``instruction_from_goal``:
        # rescale the front-cam pixel into the 640x360 policy space when
        # appending it to the language; fall back to ``action_only`` when
        # Molmo emits no coord or ``point_goal_format=action_only`` is set.
        if language:
            if snap.cfg.point_goal_format == "action_goal" and target_xy_tuple is not None:
                policy_uv = policy_space_uv(target_point, src_frame_size)
                if policy_uv is not None:
                    u, v = policy_uv
                    instruction = format_language_goal(language, "action_goal", u=u, v=v)
                else:
                    instruction = format_language_goal(language, "action_only")
            else:
                instruction = format_language_goal(language, "action_only")
        else:
            # Model produced no parseable language (e.g. empty output): fall
            # back to the raw string so the operator sees what happened
            # instead of a silent no-op instruction.
            instruction = raw

        mirror = {
            "raw": raw,
            "language": language,
            "target_xy": target_xy_tuple,
            "target_point": target_point,
            "prev_action_str": str(result.get("prev_action_str") or ""),
            "model_prompt": str(result.get("model_prompt") or ""),
        }
        return target_heatmap, instruction, mirror

    def _publish_molmo(self, mirror: dict[str, Any], instruction: str) -> None:
        """Publish the derived Molmo state + LL instruction to shared surfaces.

        Called from ``obs_rcs2agents`` on the obs-build thread (worker in
        temporal_agg mode). Every write is guarded by ``_molmo_lock`` so
        the GUI / ``StorageWrapper`` never see torn state.
        """
        self._record_molmo_output(**mirror)
        # ``_cfg.instruction`` and ``_last_submitted_goal`` are scalar
        # rebinds; guarded by the same lock so the GUI reader in
        # ``get_molmo_state()`` sees them consistently with the mirror.
        with self._molmo_lock:
            self._cfg.instruction = instruction
            self._last_submitted_goal = instruction
        if isinstance(self.env, StorageWrapper):
            # StorageWrapper.set_instruction is a simple attribute write;
            # calling it outside the lock is safe (independent surface).
            self.env.set_instruction(instruction)

    def _cache_molmo(
        self,
        target_heatmap: np.ndarray | None,
        instruction: str,
        target_point: tuple[str, float, float] | None,
    ) -> None:
        """Stash the derived HL outputs so ``async_molmo`` builds in between
        skill boundaries can reuse them without calling the server."""
        with self._molmo_lock:
            self._molmo_cached_heatmap = target_heatmap
            self._molmo_cached_instruction = instruction
            self._molmo_cached_target_point = target_point
