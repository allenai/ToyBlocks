"""Scripted-flip geometry and flip RL hooks of the TAMP reorient executor.

The constants and the methods of ``toyblocks.tamp.blocks.executors.ReOrientTrajectory``
that the vecgen flip skills call (tip offset, waypoint geometry, press depth, anchor
cost, ``prepare_rl_env``), copied verbatim minus the TAMP iterator/apply machinery so the
vecgen path runs without TAMP. Keep the tuned constants in sync with the original while
the legacy pipeline still uses it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from toyblocks.vecgen.skills._quat import (
    quat_apply,
    quat_apply_inverse,
    quat_from_angle_axis,
    quat_mul,
)
from toyblocks.vecgen.skills.rl_trajectory import BaseRLTrajectory

if TYPE_CHECKING:
    from toyblocks.tasks.base_env import BaseEnv
    from toyblocks.tasks.flip.flip_env import FlipEnv


class _FakeWrappedTensor:
    """Expose a plain tensor through the ``.torch`` accessor the newton sensor buffers use."""

    def __init__(self, tensor: torch.Tensor):
        self.torch = tensor


class _FakeGripperContactData:
    def __init__(self, num_envs: int, device):
        # (num_envs, history, bodies, 3); FlipEnv.evaluate() reduces over the history/body axes.
        self.net_forces_w_history = _FakeWrappedTensor(
            torch.zeros(num_envs, 1, 1, 3, device=device)
        )


class _FakeGripperContactSensor:
    """Spoof FlipEnv's aggregate gripper contact sensor (always 0 force) for the datagen pseudo
    env, where no contact sensors are spawned but ``FlipEnv.evaluate`` still reads them."""

    def __init__(self, num_envs: int, device):
        self.data = _FakeGripperContactData(num_envs, device)


class ReOrientTrajectory(BaseRLTrajectory):
    rl_task_id: str = "ToyBlocks-Flip-v0"
    ckpt_name: str = "flip"
    # Hold the gripper 80% closed for the whole trajectory
    gripper_hold_target: float = 0.0

    # Scripted contact-flip defaults (ported from TAMP blocks-classic).
    # The flip is a heuristic waypoint sequence — hover over the block's top
    # edge, press into it, pull along the flip direction, retreat — with each
    # waypoint turned into a joint target via IK, executed under the soft
    # "flip" stiffness profile so contact forces stay bounded.
    FLIP_ACTION_DT: float = 0.02
    FLIP_DECIMATION: int = 4
    # Tip placement along the edge axis, positive = inside the block. The
    # gripper is aligned to the pull direction for every flip, so one inset
    # serves all directions (the classic -5 mm outward inset for side flips
    # belonged to its fixed gripper orientation). The compliant arm's tip
    # drifts ~1 cm toward the robot while descending onto the edge, so with no
    # inset forward flips (edge nearest the robot) pressed past the edge and
    # dragged air (4/50 in play); 8 mm keeps the tip on the top face, and the
    # drag slides it onto the edge. Override: TMP3_FLIP_EDGE_INSET (metres).
    FLIP_EDGE_INSET: float = 0.008
    # Press depth below the top face. The PD arm cannot enter the block, so
    # the commanded depth sets the normal force (~k_cart * depth), and it is
    # that force's friction that drags the edge over. Recorded flips that
    # succeeded pressed ~40 mm (by accident, through the tip-offset error) for
    # 40-55 N at kp=300; a 3 mm press gave 2-6 N and the tip slid over the
    # edge with the block tilting <10 deg. The depth is scaled inversely with
    # the active profile's first-joint kp so the force, not the depth, stays
    # constant across profiles (kp=600 -> ~10 mm, which is why "stiff" used to
    # scoot blocks with the fixed 40 mm), and capped so the tip stays
    # FLIP_TABLE_CLEARANCE above the table for small blocks (the legacy 40 mm
    # on a 30 mm block put the IK target under the table -> IK failure ->
    # blind joint fallback). 20 mm (~25 N) is the middle ground: at 35-40 mm
    # the arm deflected 15-25 mm sideways under load before the pull even
    # started, which yawed the block by 15-35 deg (the dominant baseline
    # failure); at 3-6 mm the tip slid over the edge instead of dragging it.
    # TMP3_FLIP_PRESS_DEPTH=<metres> forces a depth.
    FLIP_PRESS_DEPTH_REF: float = 0.020
    FLIP_PRESS_REF_KP: float = 300.0
    # Friction-adaptive press: the drag works through tip friction mu*N, and
    # the block's static friction is randomized 0.1-0.4 per env, so the press
    # is scaled by FLIP_PRESS_REF_FRICTION / mu (gain >= 1, capped). At mu=0.11
    # a 20-30 N press never tipped the block (12-50 deg tilts that fell back)
    # while mu>=0.24 blocks flipped at the same press.
    FLIP_PRESS_REF_FRICTION: float = 0.3
    FLIP_PRESS_MAX_FRICTION_GAIN: float = 2.5
    FLIP_CONTACT_DEPTH_MIN: float = 0.003
    FLIP_CONTACT_DEPTH_MAX: float = 0.05
    FLIP_TABLE_CLEARANCE: float = 0.005
    FLIP_FREE_MOTION_DURATION: float = 0.20
    # Commanded gripper (EE) rotation speed cap for every scripted segment;
    # segments that would turn the gripper faster are stretched. Each joint
    # target is held for one recorded frame (FLIP_DECIMATION physics steps at
    # 0.01 s = one 25 Hz render interval), so FLIP_TARGET_PERIOD, not
    # FLIP_ACTION_DT, is the sim time a target lasts.
    FLIP_MAX_GRIPPER_ANGULAR_SPEED: float = 1.0
    FLIP_TARGET_PERIOD: float = 0.04
    # FK samples along a joint-space segment when measuring its gripper rotation.
    FLIP_ROTATION_SAMPLES: int = 64
    # Minimum sim time of the free motion into the edge-align pose on the first
    # side (left/right) flip attempt, where the gripper yaws onto the pull
    # direction. Retries start from the already-yawed retreat pose.
    FLIP_SIDE_ROTATE_MIN_TIME: float = 1.0
    FLIP_CONTACT_DESCENT_DURATION: float = 0.20
    FLIP_CONTACT_SETTLE_DURATION: float = 0.10
    # Hold over the edge before descending so the overshoot of the approach
    # (velocity feedforward) settles above the block instead of carrying the
    # tip past the edge. Override: TMP3_FLIP_HOVER_SETTLE (seconds).
    FLIP_HOVER_SETTLE_DURATION: float = 0.15
    # Pull length scales with block height: the top edge only has to travel
    # ~H*sin(45deg) to pass the tipping point, and a fixed 9 cm drag under a
    # firm press rolled small blocks a second time (180 deg results).
    FLIP_PULL_DISTANCE: float = 0.11
    FLIP_PULL_DISTANCE_MIN: float = 0.045
    FLIP_PULL_HEIGHT_FACTOR: float = 1.6
    # Pull-down bias (fraction of block height) applied from the first attempt:
    # the contact corner descends by H*(1-cos(theta)) as the block pivots, so a
    # level pull loses it just before the tipping point (observed as 20-40 deg
    # tilts that fall back). Retries use the larger retry fraction below.
    FLIP_PULL_DOWN_BIAS: float = 0.0
    FLIP_PULL_DOWN_HEIGHT_FRACTION: float = 0.2
    FLIP_PULL_DURATION: float = 0.275
    FLIP_PULL_HOLD_DURATION: float = 0.15
    FLIP_RETREAT_HEIGHT: float = 0.12
    FLIP_RETREAT_DURATION: float = 1.00
    FLIP_EDGE_HOVER_HEIGHT: float = 0.012
    # IK link -> closed fingertip contact surface, along the approach axis.
    # 0.1348 is the Robotiq *pad center* with the gripper open (the grasp
    # TCP), not the closed fingertip: the pad bottom is 0.1589 m below
    # robotiq_arg2f_base_link when open and 0.173 m when fully closed (gripper
    # USD collision extents + URDF FK at finger_joint=0.9). With 0.1348 the tip
    # landed ~3.8 cm deeper than every waypoint intended and pinned the block
    # instead of hooking its top edge (the pin force scales with kp, which is
    # what made the flip look stiffness-sensitive). Kept for the Panda hand
    # only; the Robotiq path measures the closed fingertip live (below) and
    # falls back to FLIP_ROBOTIQ_EE_TO_TIP_OFFSET.
    FLIP_EE_TO_TIP_OFFSET: float = 0.1348
    FLIP_ROBOTIQ_EE_TO_TIP_OFFSET: float = 0.173
    # Live fingertip: lowest point of the inner-finger pad in the
    # ``*_inner_finger`` body frame (pad bottom, from the gripper USD), read
    # from the articulation once the gripper has closed. Same contact-point
    # model as flip_env, at the pad bottom rather than the pad middle.
    # TMP3_FLIP_EE_TO_TIP_OFFSET=<metres> forces a constant instead.
    FLIP_ROBOTIQ_FINGER_TIP_LOCAL: tuple[float, float, float] = (0.0433, 0.0, 0.1481)
    FLIP_ROBOTIQ_FINGER_BODY_NAMES: tuple[str, str] = ("left_inner_finger", "right_inner_finger")
    FLIP_PANDA_FULL_CLOSE_TARGET: float = 0.0
    FLIP_ROBOTIQ_FULL_CLOSE_TARGET: float = 0.9
    # Wait for the fingers to actually close before moving: the tip offset is
    # measured on the closed gripper, and an open Robotiq straddles a small
    # block instead of pressing its top edge (the legacy 0 let the fingers ramp
    # closed during the 0.2 s free-motion segment, which is not enough; 20
    # steps measured only finger_joint=0.5 with a 4.1 cm tip gap).
    FLIP_GRIPPER_FULL_CLOSE_WAIT_STEPS: int = 40
    # Seeded IK: each waypoint is solved with the previous anchor as seed and
    # retract config so consecutive anchors stay on one arm configuration.
    # Unseeded solves jumped up to ~0.3 rad between the hover and contact
    # anchors, and joint-space interpolation across such a jump sweeps the tip
    # sideways during a 1.5 cm descent. Larger jumps are logged.
    FLIP_IK_MAX_JOINT_JUMP_RAD: float = 0.6
    # The fingertip footprint is symmetric under a 180 deg gripper yaw, so every
    # flip has two equivalent gripper orientations. Solves IK for both (TMP3_FLIP_YAW_SELECT=0 disables)
    # and keeps the better-conditioned one instead of always taking
    # the (-90, 90] wrap, which near the robot base folds the arm.
    FLIP_YAW_SELECT_DEFAULT: bool = True
    # When no IK solution exists (TMP3_FLIP_NO_BLIND_FALLBACK=0 restores the old fallback), retry with a
    # shorter drag (the drag end is the waypoint that leaves the workspace near
    # the base) and, failing that, skip the attempt instead of running the
    # fixed joint-offset fallback, which cannot flip anything.
    FLIP_NO_BLIND_FALLBACK_DEFAULT: bool = True
    FLIP_PULL_SCALES: tuple[float, ...] = (1.0, 0.75, 0.55)
    # Solve the drag (TMP3_FLIP_CARTESIAN_DRAG=0 disables) (contact -> pull) at evenly spaced
    # points on the straight fingertip line, each IK seeded from the previous one,
    # and execute those dense targets. Linear joint interpolation between the two
    # anchors swings the tip off the edge whenever they sit in different arm
    # configurations (a >1 rad joint jump at 'pull' near the robot), so the block
    # never tips. A drag needing a step above FLIP_DRAG_MAX_STEP_RAD is rejected.
    FLIP_CARTESIAN_DRAG_DEFAULT: bool = True
    FLIP_DRAG_STEPS: int = 12
    FLIP_DRAG_MAX_STEP_RAD: float = 0.35
    # Extra IK seeds for the edge-align pose (with the Cartesian drag): the arm may
    # change configuration during the free move to the edge (in the air) instead of
    # mid-drag. First: mean start configuration of successful forward flips in play
    # (sep30_play_100_small_rr, more extended elbow than failures); second: Franka ready.
    # Each retry drags this fraction further. Near the robot, forward flips used to tip
    # 20-45 deg and fall back: the drag ended just short of the tipping point, and
    # retries only pressed deeper. Overrides: TMP3_FLIP_PULL_FACTOR (x block height),
    # TMP3_FLIP_PULL_MAX (m), TMP3_FLIP_RETRY_PULL_GROWTH.
    FLIP_RETRY_PULL_GROWTH: float = 0.25
    FLIP_EDGE_SEEDS: tuple[tuple[float, ...], ...] = (
        (0.03, 0.30, 0.03, -2.16, 0.01, 2.52, 0.14),
        (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785),
    )
    FLIP_STIFFNESS_SETTLE_STEPS: int = 0
    # Extra scripted-flip attempts when the settled block misses the target
    # orientation (the dominant failure: the fingertip grazes the top edge and
    # the block scoots away instead of tipping). Waypoints are rebuilt from the
    # block's current pose each attempt. Override with
    # TMP3_REORIENT_SCRIPTED_RETRIES (0 disables retries and restores
    # single-attempt behavior).
    FLIP_SCRIPTED_RETRIES: int = 2
    # Retry escalation: repeating identical waypoints fails identically (the
    # miss is geometric, not stochastic), so each retry presses deeper into the
    # edge and holds contact longer before pulling. Depth stays capped by the
    # table clearance (see _retry_contact_depth).
    FLIP_RETRY_CONTACT_DEPTH_STEP: float = 0.004
    FLIP_RETRY_CONTACT_SETTLE_DURATION: float = 0.25
    # Retries bias the pull further downward than the first attempt
    # (FLIP_PULL_DOWN_HEIGHT_FRACTION). The contact corner descends by
    # H*(1-cos(theta)) as the block pivots — ~0.3*H at the 45-degree tipping
    # point — so a too-level pull loses the corner just before it commits
    # (observed as 20-46 degree near-miss tilts). Following the corner down by
    # ~0.35*H keeps the tip pressing through the tipping point; the bias is
    # capped so the pull target stays FLIP_TABLE_CLEARANCE above the table.
    # Override with TMP3_REORIENT_RETRY_PULL_DOWN_FRACTION (0 disables the
    # retry pull-down bias).
    FLIP_RETRY_PULL_DOWN_HEIGHT_FRACTION: float = 0.35
    # Low-level action recorded for each attempt's retreat (and the settle after it). The reorient
    # action's own reorient_retract_traj step is skipped for the scripted flip (LiftTrajectory), so
    # the flip labels its built-in retreat with that name, as the other skills' retracts are labeled.
    RETRACT_LL_ACTION: str = "reorient_retract_traj"

    @staticmethod
    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            print(f"[ReOrientTrajectory] invalid {name}={raw!r}, using {default}")
            return default

    @staticmethod
    def _env_flag(name: str, default: bool) -> bool:
        raw = os.environ.get(name, "").strip().lower()
        if not raw:
            return default
        return raw in ("1", "true", "yes", "on")

    @staticmethod
    def _direction_vector(direction: str, device: torch.device) -> torch.Tensor:
        mapping = {
            "forward": (-1.0, 0.0, 0.0),
            "backward": (1.0, 0.0, 0.0),
            "left_flip": (0.0, -1.0, 0.0),
            "left": (0.0, -1.0, 0.0),
            "right_flip": (0.0, 1.0, 0.0),
            "right": (0.0, 1.0, 0.0),
        }
        return torch.tensor(
            mapping.get(str(direction).strip().lower(), (-1.0, 0.0, 0.0)),
            device=device,
            dtype=torch.float32,
        )

    @staticmethod
    def _clamp_franka_joints(q: torch.Tensor) -> torch.Tensor:
        lower = torch.tensor(
            [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
            device=q.device,
            dtype=q.dtype,
        )
        upper = torch.tensor(
            [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
            device=q.device,
            dtype=q.dtype,
        )
        return torch.max(torch.min(q, upper), lower)

    @staticmethod
    def _forward_flip_gripper_quat(device: torch.device) -> torch.Tensor:
        return torch.tensor(
            [0.0, -0.70710678, 0.70710678, 0.0],
            device=device,
            dtype=torch.float32,
        )

    @classmethod
    def _yawed_flip_gripper_quat(cls, device: torch.device, yaw_rad: float) -> torch.Tensor:
        """Flip gripper orientation rotated about world z by ``yaw_rad``.

        The legacy orientation is fixed in the world frame; rotating it by the
        block's yaw (relative to the requested world flip direction) keeps the
        fingertip square to the edge it presses, for any block yaw.
        """
        base = cls._forward_flip_gripper_quat(device)
        if abs(float(yaw_rad)) < 1e-6:
            return base
        yaw_q = quat_from_angle_axis(
            torch.tensor([float(yaw_rad)], device=device, dtype=torch.float32),
            torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=torch.float32),
        )
        return quat_mul(yaw_q, base.reshape(1, 4)).reshape(4)

    @classmethod
    def _constant_ee_to_tip_offset(cls, robot: Any, device: torch.device) -> torch.Tensor:
        """Fallback IK-link -> fingertip offset (IK-link frame)."""
        z: float | None = None
        raw = os.environ.get("TMP3_FLIP_EE_TO_TIP_OFFSET", "").strip()
        if raw:
            try:
                z = float(raw)
            except ValueError:
                print(f"[ReOrientTrajectory] invalid TMP3_FLIP_EE_TO_TIP_OFFSET={raw!r}, ignoring")
        if z is None:
            z = cls.FLIP_ROBOTIQ_EE_TO_TIP_OFFSET if getattr(robot, "ROBOTIQ", False) else cls.FLIP_EE_TO_TIP_OFFSET
        return torch.tensor([0.0, 0.0, z], device=device, dtype=torch.float32)

    def _measure_ee_to_tip_offset(self, robot: Any, env_index: int) -> torch.Tensor | None:
        """Closed-fingertip midpoint relative to the IK link, in the IK-link frame.

        Reads the live inner-finger body poses (Robotiq only), so the offset is
        exact for the gripper as it actually closed in this sim. Returns
        ``None`` (caller uses the constant) when unavailable, when a constant
        is forced via TMP3_FLIP_EE_TO_TIP_OFFSET, or when the reading is
        implausible (e.g. the fingers did not close).
        """
        if not getattr(robot, "ROBOTIQ", False):
            return None
        if os.environ.get("TMP3_FLIP_EE_TO_TIP_OFFSET", "").strip():
            return None
        art = getattr(robot, "_robot", None)
        ee_ids = getattr(robot, "_ee_link_id", None)
        if art is None or not ee_ids:
            return None
        try:
            finger_ids, _ = art.find_bodies(list(self.FLIP_ROBOTIQ_FINGER_BODY_NAMES))
            body_pos = art.data.body_pos_w[env_index]
            body_quat = art.data.body_quat_w[env_index]
            tip_local = torch.tensor(
                self.FLIP_ROBOTIQ_FINGER_TIP_LOCAL, device=body_pos.device, dtype=body_pos.dtype
            ).expand(len(finger_ids), 3)
            tips = body_pos[finger_ids] + quat_apply(body_quat[finger_ids], tip_local)
            tip_mid = tips.mean(dim=0)
            ee_pos = body_pos[ee_ids[0]]
            ee_quat = body_quat[ee_ids[0]]
            offset = quat_apply_inverse(ee_quat, tip_mid - ee_pos).to(dtype=torch.float32)
            gap = float(torch.linalg.norm(tips[0] - tips[1]))
            finger_q = None
            gripper_ids = getattr(robot, "_gripper_joint_ids", None)
            if gripper_ids is not None:
                finger_q = float(art.data.joint_pos[env_index, gripper_ids].reshape(-1)[0])
            print(
                f"[ReOrientTrajectory] env {env_index}: measured ee->tip offset "
                f"{[round(v, 4) for v in offset.tolist()]} m (tip gap {gap:.4f} m, "
                f"finger_joint={finger_q if finger_q is None else round(finger_q, 3)}; "
                f"legacy constant 0.1348)"
            )
            if not (0.12 <= float(offset[2]) <= 0.20) or float(torch.linalg.norm(offset[:2])) > 0.02:
                print(
                    f"[ReOrientTrajectory] env {env_index}: implausible tip offset, "
                    "falling back to the constant"
                )
                return None
            return offset
        except Exception as exc:
            print(f"[ReOrientTrajectory] tip offset measurement unavailable: {exc}")
            return None

    @staticmethod
    def _block_half_extents(simulator: Any, obj_name: str, env_index: int, device: torch.device) -> torch.Tensor:
        """Per-env half extents of the block in its local frame: the collider's, when the
        simulator measured them (vecgen), else the spawn bbox."""
        from toyblocks.utils import obs_utils

        measured = getattr(simulator, "block_half_extents", None)
        half = measured(obj_name, env_index) if measured is not None else None
        if half is not None:
            return half.to(device=device, dtype=torch.float32)

        bbox = obs_utils.get_bounding_box(simulator.scene[obj_name])  # (num_envs, 2, 3)
        return (0.5 * (bbox[env_index, 1] - bbox[env_index, 0])).to(device=device, dtype=torch.float32)

    @classmethod
    def _press_depth_for_profile(cls, flip_profile: str) -> float:
        """Commanded press depth for the stiffness the flip actually runs at.

        With TMP3_MOTION_UNIFORM_STIFFNESS the flip's profile switch is ignored
        and the motion profile applies, so scale by that one.
        """
        raw = os.environ.get("TMP3_FLIP_PRESS_DEPTH", "").strip()
        if raw:
            try:
                return max(cls.FLIP_CONTACT_DEPTH_MIN, min(float(raw), cls.FLIP_CONTACT_DEPTH_MAX))
            except ValueError:
                print(f"[ReOrientTrajectory] invalid TMP3_FLIP_PRESS_DEPTH={raw!r}, ignoring")
        kp = cls.FLIP_PRESS_REF_KP
        try:
            from toyblocks.utils.stiffness_profiles import get_profile

            # tmp3 compliant_motion: TMP3_MOTION_UNIFORM_STIFFNESS runs every phase at
            # TMP3_MOTION_PROFILE (default "stiff")
            uniform = os.environ.get("TMP3_MOTION_UNIFORM_STIFFNESS", "").strip().lower() in (
                "1", "true", "yes", "on"
            )
            motion_profile = os.environ.get("TMP3_MOTION_PROFILE", "stiff").strip() or "stiff"
            name = motion_profile if uniform else flip_profile
            kp = float(get_profile(name).stiffness[0])
        except Exception as exc:
            print(f"[ReOrientTrajectory] press depth: profile lookup failed ({exc}); assuming kp={kp}")
        depth = cls.FLIP_PRESS_DEPTH_REF * cls.FLIP_PRESS_REF_KP / max(kp, 1.0)
        return max(cls.FLIP_CONTACT_DEPTH_MIN, min(depth, cls.FLIP_CONTACT_DEPTH_MAX))

    @classmethod
    def _press_friction_gain(cls, simulator: Any, obj_name: str, env_index: int) -> float:
        """Press multiplier from the block's static friction (1.0 when unknown)."""
        try:
            mat = simulator.scene[obj_name].root_physx_view.get_material_properties()
            mu = float(mat[env_index, 0, 0])
        except Exception:
            return 1.0
        if not (mu > 1e-3):
            return cls.FLIP_PRESS_MAX_FRICTION_GAIN
        return max(1.0, min(cls.FLIP_PRESS_REF_FRICTION / mu, cls.FLIP_PRESS_MAX_FRICTION_GAIN))

    def _retry_contact_depth(self, attempt: int, top_half_extent: float, friction_gain: float = 1.0) -> float:
        """Contact press depth for a given attempt, kept clear of the table."""
        base = getattr(self, "_flip_press_depth", None)
        if base is None:
            base = self._press_depth_for_profile("flip")
        depth = base * friction_gain + attempt * self.FLIP_RETRY_CONTACT_DEPTH_STEP
        table_cap = 2.0 * top_half_extent - self.FLIP_TABLE_CLEARANCE
        return max(self.FLIP_CONTACT_DEPTH_MIN, min(depth, table_cap))

    @classmethod
    def _retry_pull_down_fraction(cls) -> float:
        raw = os.environ.get("TMP3_REORIENT_RETRY_PULL_DOWN_FRACTION", "").strip()
        if not raw:
            return cls.FLIP_RETRY_PULL_DOWN_HEIGHT_FRACTION
        try:
            return max(0.0, float(raw))
        except ValueError:
            print(
                f"[ReOrientTrajectory] invalid TMP3_REORIENT_RETRY_PULL_DOWN_FRACTION={raw!r}, "
                f"using default {cls.FLIP_RETRY_PULL_DOWN_HEIGHT_FRACTION}"
            )
            return cls.FLIP_RETRY_PULL_DOWN_HEIGHT_FRACTION

    def _build_scripted_flip_waypoint_positions(
        self,
        simulator: Any,
        env_index: int,
        obj_name: str,
        obj_pose: torch.Tensor,
        direction: str,
        attempt: int = 0,
        pull_scale: float = 1.0,
    ) -> tuple[list[torch.Tensor], float]:
        """Fingertip waypoints (world) and the gripper yaw offset for this flip.

        The edge point has always been built from the block's own axes; the
        pull now runs along the block's edge axis too (projected to the table
        plane) instead of the raw world direction, and the returned yaw is the
        gripper rotation about world z that aligns the forward-flip fingertip
        footprint with that pull direction (wrapped to (-90, 90] deg). A pull
        along the world axis on a yawed block has a component along the edge,
        which yaws the block, slides the tip toward a corner, and tumbles the
        block onto a neighbouring face.
        """
        obj_pos = obj_pose[:3]
        obj_quat = obj_pose[3:7]
        device = obj_pose.device

        half_extents = self._block_half_extents(simulator, obj_name, env_index, device)

        x_axis = quat_apply(obj_quat, torch.tensor([1.0, 0.0, 0.0], device=device))
        y_axis = quat_apply(obj_quat, torch.tensor([0.0, 1.0, 0.0], device=device))
        z_axis_obj = quat_apply(obj_quat, torch.tensor([0.0, 0.0, 1.0], device=device))
        world_z = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
        push_axis = self._direction_vector(direction, device)

        axes = [x_axis, y_axis, z_axis_obj]
        top_axis_idx = int(np.argmax([torch.abs(torch.dot(axis, world_z)).item() for axis in axes]))
        top_axis = axes[top_axis_idx].clone()
        if torch.dot(top_axis, world_z).item() < 0.0:
            top_axis = -top_axis

        push_axis_xy = push_axis[:2] / torch.clamp(torch.linalg.norm(push_axis[:2]), min=1e-8)
        candidate_indices = [idx for idx in range(3) if idx != top_axis_idx]
        candidates = [axes[idx] for idx in candidate_indices]
        lateral_dots = [
            torch.abs(torch.dot(axis[:2], push_axis_xy)).item()
            for axis in candidates
        ]
        edge_candidate_idx = int(np.argmax(lateral_dots))
        edge_axis = candidates[edge_candidate_idx].clone()
        if torch.dot(edge_axis[:2], push_axis_xy).item() < 0.0:
            edge_axis = -edge_axis
        # All directions use the same drag flip: hook the top edge on the pull
        # side and drag it outward. The classic port special-cased left flips
        # to the opposite (trailing) edge and pushed across the top; with the
        # tip at its true height that press lands on the top face and shoves
        # the block onto arbitrary faces (0/32 on left-flip problems).
        edge_axis_idx = candidate_indices[edge_candidate_idx]

        # Block-frame pull direction: the edge axis flattened onto the table,
        # signed to match the requested world direction.
        pull_dir = edge_axis.clone()
        pull_dir[2] = 0.0
        pull_dir = pull_dir / torch.clamp(torch.linalg.norm(pull_dir), min=1e-8)
        if torch.dot(pull_dir[:2], push_axis_xy).item() < 0.0:
            pull_dir = -pull_dir
        # Gripper yaw: rotate the forward-flip gripper orientation so the
        # fingertip footprint relative to the pull is the same for every
        # direction. The closed Robotiq tip is ~22 mm wide across the closing
        # axis but only ~8 mm along it; the legacy fixed orientation put the
        # thin dimension along the pull for side flips, so a tip placed on the
        # edge overlapped the block by about a millimetre and dragged air. The
        # footprint is symmetric under 180 deg, so wrap to (-90, 90] deg.
        forward_xy = torch.tensor([-1.0, 0.0], device=device, dtype=torch.float32)
        flip_yaw = math.atan2(
            float(forward_xy[0] * pull_dir[1] - forward_xy[1] * pull_dir[0]),
            float(torch.dot(forward_xy, pull_dir[:2])),
        )
        if flip_yaw > math.pi / 2.0:
            flip_yaw -= math.pi
        elif flip_yaw <= -math.pi / 2.0:
            flip_yaw += math.pi

        top_center = obj_pos + top_axis * half_extents[top_axis_idx]
        edge_inset = min(
            self._env_float("TMP3_FLIP_EDGE_INSET", self.FLIP_EDGE_INSET),
            0.5 * float(half_extents[edge_axis_idx]),
        )
        edge_extent = max(0.0, float(half_extents[edge_axis_idx]) - edge_inset)
        edge_point = top_center + edge_axis * edge_extent
        contact_depth = self._retry_contact_depth(
            attempt,
            float(half_extents[top_axis_idx]),
            friction_gain=self._press_friction_gain(simulator, obj_name, env_index),
        )
        contact_pos = edge_point - top_axis * contact_depth
        block_height = 2.0 * float(half_extents[top_axis_idx])
        down_fraction = (
            self.FLIP_PULL_DOWN_HEIGHT_FRACTION if attempt == 0 else self._retry_pull_down_fraction()
        )
        # Never let the pull target drop below FLIP_TABLE_CLEARANCE above the table.
        pull_down_bias = max(
            self.FLIP_PULL_DOWN_BIAS,
            min(
                down_fraction * block_height,
                (block_height - contact_depth) - self.FLIP_TABLE_CLEARANCE,
            ),
        )
        pull_factor = self._env_float("TMP3_FLIP_PULL_FACTOR", self.FLIP_PULL_HEIGHT_FACTOR)
        pull_max = self._env_float("TMP3_FLIP_PULL_MAX", self.FLIP_PULL_DISTANCE)
        retry_growth = self._env_float("TMP3_FLIP_RETRY_PULL_GROWTH", self.FLIP_RETRY_PULL_GROWTH)
        pull_distance = min(
            pull_max,
            max(self.FLIP_PULL_DISTANCE_MIN, pull_factor * block_height),
        ) * float(pull_scale) * (1.0 + retry_growth * attempt)
        pull_pos = contact_pos + pull_dir * pull_distance - top_axis * pull_down_bias
        return [
            edge_point + world_z * self.FLIP_EDGE_HOVER_HEIGHT,
            contact_pos,
            pull_pos,
            pull_pos + world_z * self.FLIP_RETREAT_HEIGHT,
        ], flip_yaw

    def _flip_anchor_cost(self, anchors: list[torch.Tensor], drag_path: list[torch.Tensor] | None = None) -> float:
        """Lower is better: no reconfiguration during contact, margin from joint limits, little travel."""
        lower = torch.tensor([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], device=anchors[0].device)
        upper = torch.tensor([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], device=anchors[0].device)
        span = upper - lower
        if drag_path:
            # contact -> pull is the dense path; score its largest step, plus the other contact-phase jumps
            pts = [anchors[2], *drag_path]
            drag_step = max(float((b[:7] - a[:7]).abs().max()) for a, b in zip(pts[:-1], pts[1:]))
            other = [float((anchors[2][:7] - anchors[1][:7]).abs().max()), float((anchors[4][:7] - anchors[3][:7]).abs().max())]
            contact_jump = max([drag_step * (self.FLIP_DRAG_STEPS / 2.0)] + other)
        else:
            contact_jump = max(float((b[:7] - a[:7]).abs().max()) for a, b in zip(anchors[1:-1], anchors[2:]))
        margin = min(float(torch.min(torch.minimum(q[:7] - lower, upper - q[:7]) / span)) for q in anchors[1:])
        travel = float((anchors[1][:7] - anchors[0][:7]).abs().sum())
        jump_pen = 10.0 * max(0.0, contact_jump - self.FLIP_IK_MAX_JOINT_JUMP_RAD) + contact_jump
        return jump_pen + 4.0 * max(0.0, 0.08 - margin) / 0.08 + 0.05 * travel

    def modify_env_cfg(self, env_cfg):
        env_cfg.orientation_threshold = 0.15
        env_cfg.distance_threshold = 9999  # disable distance threshold
        return env_cfg

    def prepare_rl_env(self, base_env: BaseEnv, rl_env: FlipEnv, env_data: dict, active_env_ids: Sequence[int]):
        num_envs, device = base_env.num_envs, base_env.device
        if not hasattr(rl_env, "goal_pos"):
            rl_env.goal_pos = torch.zeros(num_envs, 3, device=device)
        if not hasattr(rl_env, "goal_quat"):
            rl_env.goal_quat = torch.zeros(num_envs, 4, device=device)
        if not hasattr(rl_env, "table_height_offset"):
            rl_env.table_height_offset = torch.zeros(num_envs, device=device)

        # Runtime state FlipEnv sets in _after_scene_setup / _reset_episode_buffers but which
        # config_setup_only skips, yet _compute_intermediate_values / evaluate read.
        for _name in (
            "_last_reach_dist", "_last_pos_err", "_last_ori_err",
            "_last_ori_fine", "_last_ori_inner", "_last_pos_inner",
            "_reach_mark", "_ori_mark",
        ):
            if not hasattr(rl_env, _name):
                setattr(rl_env, _name, torch.full((num_envs,), float("nan"), device=device))
        if not hasattr(rl_env, "_in_success"):
            rl_env._in_success = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if not hasattr(rl_env, "_oriented_once"):
            rl_env._oriented_once = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if not hasattr(rl_env, "last_tcp_pos"):
            rl_env.last_tcp_pos = torch.full((num_envs, 3), float("nan"), device=device)
        if not hasattr(rl_env, "last_last_tcp_pos"):
            rl_env.last_last_tcp_pos = torch.full((num_envs, 3), float("nan"), device=device)
        if not hasattr(rl_env, "tcp_rate_max"):
            rl_env.tcp_rate_max = torch.zeros(num_envs, device=device)
        # FlipEnv-specific reach/pos buffers (no RotateEnv equivalent). reach_offset_local is the
        # only one that feeds the observation (via reach_deficit); reset_episode_buffers pins it.
        # flip_start_pos / flip_land_pos feed only the pos reward term, which is unused for success
        # with the distance threshold disabled, so a zero segment is a safe placeholder.
        if not hasattr(rl_env, "_up_axis"):
            rl_env._up_axis = (
                torch.tensor([0.0, 0.0, 1.0], device=device).unsqueeze(0).expand(num_envs, -1)
            )
        if not hasattr(rl_env, "reach_offset_local"):
            rl_env.reach_offset_local = torch.zeros(num_envs, 3, device=device)
        if not hasattr(rl_env, "flip_start_pos"):
            rl_env.flip_start_pos = torch.zeros(num_envs, 3, device=device)
        if not hasattr(rl_env, "flip_land_pos"):
            rl_env.flip_land_pos = torch.zeros(num_envs, 3, device=device)
        # FlipEnv.evaluate() reports gripper-block contact stats the pseudo env has no sensors for;
        # spoof them with zeros (success does not depend on them).
        if not hasattr(rl_env, "ee_force"):
            rl_env.ee_force = torch.zeros(num_envs, device=device)
        if not hasattr(rl_env, "ee_excess_force_cumulative"):
            rl_env.ee_excess_force_cumulative = torch.zeros(num_envs, device=device)
        if not hasattr(rl_env, "ee_force_max"):
            rl_env.ee_force_max = torch.zeros(num_envs, device=device)
        if not hasattr(rl_env, "_gripper_contact_sensor"):
            rl_env._gripper_contact_sensor = _FakeGripperContactSensor(num_envs, device)
        if not hasattr(rl_env, "_tracking_joint_ids"):
            # arm joints only (regularization ignores the held gripper), per _after_scene_setup
            rl_env._tracking_joint_ids = [
                i
                for i, n in enumerate(rl_env.robot.articulation.joint_names)
                if not any(k in n for k in ("finger", "knuckle"))
            ]
        if not hasattr(rl_env, "_finger_joint_ids"):
            rl_env._finger_joint_ids, _ = rl_env.robot.articulation.find_joints(["finger_joint"])
        finger_upper = rl_env.robot.articulation.data.joint_pos_limits.torch[
            0, rl_env._finger_joint_ids, 1
        ]
        self.gripper_hold_target = float(rl_env.cfg.robot.gripper_close_fraction * finger_upper)
        # Action buffers (BaseEnv.__init__ allocates these at the action-space width; the flip
        # policy drives only the arm joints). config_setup_only skips them.
        n_act = len(rl_env.kinematics.joint_ids)
        for _name in ("actions", "prev_actions", "prev_prev_actions"):
            if not hasattr(rl_env, _name):
                setattr(rl_env, _name, torch.zeros(num_envs, n_act, device=device))

        # target poses are env-local (FlipEnv's goal_pos is world minus env_origins), sim layout xyzw
        target_pos = torch.stack(
            [env_data[env_idx]["target_pose"].position for env_idx in active_env_ids]
        ).squeeze(1)
        target_quat = torch.stack(
            [env_data[env_idx]["target_pose"].quaternion for env_idx in active_env_ids]
        ).squeeze(1)
        rl_env.goal_pos[active_env_ids] = target_pos
        rl_env.goal_quat[active_env_ids] = target_quat
        rl_env.table_height_offset[active_env_ids] = base_env.scene.rigid_objects[
            "workspace_table"
        ].data.root_pose_w.torch[active_env_ids, 2]
        rl_env.goal_pos[active_env_ids, 2] = rl_env.block.data.root_pos_w.torch[active_env_ids, 2]
        rl_env.table_penetration = torch.zeros(rl_env.num_envs, device=device)

    def reset_episode_buffers(self, rl_env: FlipEnv, env_ids: Sequence[int]) -> None:
        """FlipEnv._reset_episode_buffers for the pseudo env: the per-episode best-distance marks
        (the reach / ori deficit observations) and rate trackers restart, and the top-face edge the
        block tips over is pinned in the block frame (the pre-flip reach target)."""
        from isaaclab.utils import math as math_utils

        for name in (
            "_last_reach_dist", "_last_pos_err", "_last_ori_err", "_reach_mark", "_ori_mark",
            "_last_ori_fine", "_last_ori_inner", "_last_pos_inner",
        ):
            getattr(rl_env, name)[env_ids] = float("nan")
        rl_env._in_success[env_ids] = False
        rl_env._oriented_once[env_ids] = False
        rl_env.last_tcp_pos[env_ids] = float("nan")
        rl_env.last_last_tcp_pos[env_ids] = float("nan")
        rl_env.tcp_rate_max[env_ids] = 0.0
        rl_env.ee_excess_force_cumulative[env_ids] = 0.0
        rl_env.ee_force_max[env_ids] = 0.0
        for name in ("actions", "prev_actions", "prev_prev_actions"):
            getattr(rl_env, name)[env_ids] = 0.0

        # Isaac Lab 3 math (xyzw) on the sim-layout block / goal / table quats, as FlipEnv does
        block_quat = rl_env.block.data.root_quat_w.torch[env_ids]
        flip_delta_quat = math_utils.quat_mul(
            rl_env.goal_quat[env_ids], math_utils.quat_inv(block_quat)
        )
        table_quat = rl_env.scene.rigid_objects["workspace_table"].data.root_quat_w.torch[env_ids]
        table_up = math_utils.quat_apply(table_quat, rl_env._up_axis[env_ids])
        half_side = (rl_env.block_sizes[env_ids, 0] / 2).unsqueeze(-1)
        offset_world = half_side * (table_up + math_utils.quat_apply(flip_delta_quat, table_up))
        rl_env.reach_offset_local[env_ids] = math_utils.quat_apply(
            math_utils.quat_inv(block_quat), offset_world
        )

    def _setup_asset_references(self, base_env: BaseEnv, rl_env: FlipEnv, env_data: dict, env_ids: Sequence[int]):
        rl_env.block = base_env.scene[env_data[env_ids[0]]["obj"]]
        # config_setup_only skips _setup_scene_objects, so pseudo FlipEnv needs block_sizes.
        if not hasattr(rl_env, "block_sizes"):
            # block_size lives on domain_randomization (dr_cfg), not directly on cfg.
            block_size = torch.tensor(
                rl_env.dr_cfg.block_size, device=base_env.device, dtype=torch.float32
            )
            rl_env.block_sizes = block_size.unsqueeze(0).expand(base_env.num_envs, -1).clone()

        from toyblocks.utils import obs_utils
        bbox = obs_utils.get_bounding_box(rl_env.block)
        rl_env.block_sizes[env_ids] = bbox[env_ids, 1] - bbox[env_ids, 0]
