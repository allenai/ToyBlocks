"""Isaac Lab (PhysX) system identification for the real FR3.

Fits, per arm joint, the three dynamics parameters that are not observable from the FR3's
link-side ``tau_J`` sensor -- rotor inertia (``armature``), Coulomb friction
(``dynamic_friction``) and viscous friction -- so the simulated arm reproduces the joint
motion recorded on the real robot when both are driven by the *same* PD controller and the
*same* commanded joint targets.

Method: **re-seeded single-step prediction error, batched across ``num_envs``**.  For every
recorded transition ``i -> i+1`` the sim is seeded with the real state at ``i``, commanded
the recorded target ``q_des[i]``, stepped one 40 ms control step (4 x 10 ms physics
substeps), and the predicted ``(q, dq)`` compared against the real ``(q, dq)`` at ``i+1``.
Env ``i`` holds transition ``i``, so one batched physics step evaluates the whole
trajectory.  Re-seeding every step means the objective never accumulates drift, which is
what makes it better conditioned than the full-rollout MuJoCo fit in ``sysid.py``.

The controller gains are **locked** to the values the real robot ran (``REAL_KP`` /
``REAL_KD``); only the dynamics parameters are fit.  The robot config ships deliberately
soft gains (stiffness 40 / damping 13) which are *not* the real controller's and are
overridden -- and asserted -- before anything else happens.

Example::

    python -m toyblocks.serving.sim2real.isaac_sysid --headless
    python -m toyblocks.serving.sim2real.isaac_sysid --headless --dry-run
    python -m toyblocks.serving.sim2real.isaac_sysid --headless \
        --validate src/toyblocks/serving/sim2real/sysid_data/isaac_calibrated_params.json
"""

import sys

# Rendering the sim viewport needs Isaac's render pipeline, which is only enabled by
# --enable_cameras. launch_app() parses sys.argv at import time, so this has to happen first
# -- the same trick scripts/evaluate.py uses.
if any(a == "--video" or a.startswith("--video=") for a in sys.argv):
    if "--enable_cameras" not in sys.argv and "--enable-cameras" not in sys.argv:
        sys.argv.append("--enable_cameras")

from toyblocks.cli.isaac_app import launch_app

simulation_app = launch_app()

# Everything below must come after launch_app().
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from toyblocks.tasks._template._template_env import TemplateEnv  # noqa: E402
from toyblocks.tasks._template._template_env_cfg import TemplateEnvCfg  # noqa: E402

logger = logging.getLogger("isaac_sysid")


def _setup_logging() -> None:
    """Own handler, no propagation.

    Both ``launch_app()`` and env construction reconfigure the root logger, so anything that
    relies on the root handlers (or on ``basicConfig``) gets silently swallowed.
    """
    logger.handlers.clear()
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)
    logger.propagate = False


# --- recording constants (must match the run that produced the data) ---------------------
ROBOT_KEY = "right"
FPS = 25
DT = 1.0 / FPS
N_ARM = 7

# Exact gains the real FR3 controller ran during collection (sysid.py:208-210).
# The fr3_robotiq_gripper_softer config ships stiffness=40 / damping=13 on every arm joint;
# those are NOT the real controller's and must never be used here.
REAL_KP = np.array([100.0, 100.0, 100.0, 100.0, 75.0, 150.0, 50.0])  # Nm/rad
REAL_KD = np.array([20.0, 20.0, 20.0, 20.0, 7.5, 15.0, 5.0])  # Nm*s/rad
REAL_EFFORT_LIMIT = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])  # Nm

# --- fit configuration -------------------------------------------------------------------
# Residual weights.  Over a single 40 ms step a constant-velocity predictor already gets
# q[i+1] to 0.04-0.12 deg RMS (vs 0.43-1.09 deg for zero-order hold), so nearly all the
# identifiable dynamics signal lives in the velocity residual -- hence w_dq >> w_q.
W_Q = 0.1
W_DQ = 1.0

# [armature (kg m^2), dynamic/Coulomb friction (Nm), viscous friction (Nm s/rad)].
# Bounds mirror the MuJoCo bands at sysid.py:331-332.  On Isaac Sim >= 5.0 the friction
# params are *efforts* (Nm), not dimensionless coefficients.
PARAM_NAMES = ("armature", "dynamic_friction", "viscous_friction")
PARAM_LO = np.array([0.005, 0.0, 0.0])
PARAM_HI = np.array([1.000, 6.0, 6.0])  # matches sysid.py CAL_HI (reordered)
# Minimum pattern-search step per parameter; search stops once every step is below this.
PARAM_STEP_MIN = np.array([0.005, 0.02, 0.01])
PARAM_STEP_MIN_ABS = np.array([0.03, 0.2, 0.1])
# Step-length multipliers probed simultaneously along each axis. Only used when the objective
# can score a batch of candidates in one shot (the rollout objective); the step objective has
# already spent its envs on transitions, so it probes one scale at a time like sysid.py does.
SEARCH_SCALES = (1.0, 2.0, 4.0, 8.0)

# One coordinate-descent pass by default.  sysid.py:325-327 records the lesson: more passes
# keep lowering the training RMS while pushing the collinear (armature, viscous) pair to
# their bounds, i.e. lower RMS with non-physical parameters.
DEFAULT_PASSES = 1
DEFAULT_MAX_EVALS_PER_JOINT = 40
# Re-seed every DEFAULT_WINDOW control steps.  Chosen empirically on the open-loop rollout
# (the one metric comparable across window sizes): K=1 -> 0.946 deg, K=2 -> 0.938, K=4 -> 0.874.
# K=1 leaves the wrist joints unidentifiable -- over a single 40 ms step their response is
# swamped by measurement noise, so the fit correctly refuses to move them off zero. Four steps
# accumulate enough signal to separate their dynamics.
DEFAULT_WINDOW = 4
HOLDOUT_FRAC = 0.3
# The excitation ramps down over the last RAMP_TIME seconds (sysid.py:276-280), so the tail
# of a contiguous holdout is near-static and flatters the metric.  Report both.
RAMP_TIME = 3.0
DURATION = 40.0

# Viewpoint for the recorded videos, relative to each env's origin (the robot base). The scene
# presets' own cameras are framed on the tabletop and crop the arm, so recording gets its own.
VIDEO_CAMERA = "sysid_camera"
VIDEO_EYE = (1.55, -1.15, 0.95)
VIDEO_TARGET = (0.15, 0.0, 0.45)
VIDEO_SIZE = (640, 480)  # (width, height)


# =========================================================================================
# Data
# =========================================================================================
def load_transitions(folder: str, dt_tol: float = 1e-3) -> dict:
    """Load the real recording and build the set of usable single-step transitions.

    Returns a dict of arrays.  ``q``/``dq``/``q_des`` are the full per-row sequences; ``idx``
    indexes the transitions ``i -> i+1`` that survived the timing filter, so the seed state
    is ``q[idx]`` and the target state is ``q[idx + 1]``.
    """
    import pyarrow.dataset as pds

    rows = pds.dataset(folder, format="parquet").to_table().to_pylist()
    # The file is NOT stored sorted by step (many small row groups) -- sorting is required.
    rows.sort(key=lambda r: r["step"])

    def _rs(key):
        return np.array([r["obs"][ROBOT_KEY]["robot_state"][key] for r in rows], dtype=float)

    # robot_state.q/dq are the libfranka measurement pair the controller itself saw; they are
    # self-consistent with tau_J_d (obs[..]["joints"] differs by up to ~1e-3 rad).
    q = _rs("q")
    dq = _rs("dq")
    tau_j = _rs("tau_J")
    tau_jd = _rs("tau_J_d")
    q_des = np.array([r["env_action"][ROBOT_KEY]["joints"] for r in rows], dtype=float)
    limited = np.array([r["info"][ROBOT_KEY]["limited_absolute_action"] for r in rows], dtype=float)
    ts = np.array([r["timestamp"] for r in rows], dtype=float)

    # The recorded action must be the unclamped absolute target, or replaying it is wrong.
    clamp_err = np.abs(q_des - limited).max()
    assert clamp_err < 1e-9, (
        f"env_action != info.limited_absolute_action (max {clamp_err:.3e}); the relative-movement "
        "clamp bound during collection, so env_action is not the commanded target"
    )

    # Timing filter.  A duplicated reset row at the head shows up as dt ~ 0 and is dropped
    # here automatically (its transition is simply not valid).
    dt = np.diff(ts)
    valid = np.abs(dt - DT) <= dt_tol
    idx = np.flatnonzero(valid)
    logger.info(
        "Loaded %d rows from %s; %d/%d transitions pass |dt-%.0fms| <= %.0fms "
        "(dt mean %.5f s -> %.2f Hz)",
        len(rows),
        folder,
        len(idx),
        len(dt),
        DT * 1e3,
        dt_tol * 1e3,
        dt[valid].mean(),
        1.0 / dt[valid].mean(),
    )
    assert len(idx) > 100, f"only {len(idx)} usable transitions -- check the recording rate"

    _assert_control_law(q_des, q, dq, tau_jd)

    return dict(q=q, dq=dq, q_des=q_des, tau_j=tau_j, tau_jd=tau_jd, ts=ts, idx=idx, t=ts - ts[0])


def _assert_control_law(q_des, q, dq, tau_jd, tol_nm: float = 0.2) -> None:
    """Verify the real controller was ``tau = kp*(q_des - q) - kd*dq`` at the assumed gains.

    libfranka's ``tau_J_d`` is the commanded torque *without* gravity, so it is exactly the PD
    term.  The target in effect when ``obs[i]`` was sampled is ``q_des[i-1]`` -- i.e. obs is
    read before the new action takes effect, which is what makes "seed at i, command q_des[i],
    compare at i+1" the correct convention.  This guard fails loudly if a future recording
    changes the gains or the index convention.
    """
    pred = REAL_KP * (q_des[:-1] - q[1:]) - REAL_KD * dq[1:]
    resid = pred - tau_jd[1:]
    rms = float(np.sqrt((resid**2).mean()))
    per_joint = np.sqrt((resid**2).mean(0))
    logger.info(
        "Control-law check: tau_J_d = kp*(q_des[i-1]-q[i]) - kd*dq[i]  RMS %.4f Nm  per-joint %s",
        rms,
        np.round(per_joint, 4).tolist(),
    )
    assert rms < tol_nm, (
        f"recorded tau_J_d does not match kp*(q_des[i-1]-q[i]) - kd*dq[i] (RMS {rms:.3f} Nm > "
        f"{tol_nm} Nm). The gains in REAL_KP/REAL_KD or the index convention do not match this "
        "recording -- fix before fitting."
    )


def split_train_holdout(idx: np.ndarray, holdout_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous split in time: fit on the first part, hold out the tail."""
    n_train = int(round(len(idx) * (1.0 - holdout_frac)))
    return idx[:n_train], idx[n_train:]


# =========================================================================================
# Isaac harness
# =========================================================================================
def _look_at_quat_world(eye, target, up=(0.0, 0.0, 1.0)) -> tuple:
    """Quaternion (w, x, y, z) aiming a camera from ``eye`` at ``target``.

    Expressed in Isaac Lab's "world" camera convention: +X forward, +Y left, +Z up (see
    ``convert_camera_frame_orientation_convention``). Baking the orientation into the sensor's
    ``OffsetCfg`` is what actually works -- ``Camera.set_world_poses_from_view`` writes straight
    to the underlying view and is overridden by the configured offset, leaving the camera at the
    cfg's identity rotation, i.e. staring off along +X.
    """
    f = np.asarray(target, dtype=float) - np.asarray(eye, dtype=float)
    f /= np.linalg.norm(f)
    left = np.cross(np.asarray(up, dtype=float), f)
    if np.linalg.norm(left) < 1e-8:  # degenerate: looking straight up or down
        left = np.cross(np.array([0.0, 1.0, 0.0]), f)
    left /= np.linalg.norm(left)
    r = np.column_stack([f, left, np.cross(f, left)])

    tr = np.trace(r)
    if tr > 0:
        sq = np.sqrt(tr + 1.0) * 2.0
        q = [
            0.25 * sq,
            (r[2, 1] - r[1, 2]) / sq,
            (r[0, 2] - r[2, 0]) / sq,
            (r[1, 0] - r[0, 1]) / sq,
        ]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        sq = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = [
            (r[2, 1] - r[1, 2]) / sq,
            0.25 * sq,
            (r[0, 1] + r[1, 0]) / sq,
            (r[0, 2] + r[2, 0]) / sq,
        ]
    elif r[1, 1] > r[2, 2]:
        sq = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = [
            (r[0, 2] - r[2, 0]) / sq,
            (r[0, 1] + r[1, 0]) / sq,
            0.25 * sq,
            (r[1, 2] + r[2, 1]) / sq,
        ]
    else:
        sq = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = [
            (r[1, 0] - r[0, 1]) / sq,
            (r[0, 2] + r[2, 0]) / sq,
            (r[1, 2] + r[2, 1]) / sq,
            0.25 * sq,
        ]
    q = np.asarray(q)
    return tuple(q / np.linalg.norm(q))


def _install_video_camera(scene_preset: str) -> None:
    """Register a camera framed on the whole arm into the scene preset.

    ``BaseEnv`` overwrites ``cfg.camera_cfgs`` from the preset registry during construction
    (base_env.py:270), so a camera added to the env cfg beforehand would be discarded -- it has
    to go into the preset itself. The offset is relative to each env's prim, so one pose frames
    the arm identically in every environment.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg

    from toyblocks.scenes import SCENE_PRESETS

    w, h = VIDEO_SIZE
    SCENE_PRESETS[scene_preset].camera_cfgs[VIDEO_CAMERA] = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/SysIdCamera",
        update_period=DT,
        width=w,
        height=h,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 50.0),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=VIDEO_EYE,
            rot=_look_at_quat_world(VIDEO_EYE, VIDEO_TARGET),
            convention="world",
        ),
    )
    logger.info(
        "Video camera %r framed at eye %s -> target %s (per-env frame)",
        VIDEO_CAMERA,
        list(VIDEO_EYE),
        list(VIDEO_TARGET),
    )


class FR3SysIdHarness:
    """A free-space FR3 articulation driven directly, with the real controller gains."""

    def __init__(
        self,
        num_envs: int,
        device: str,
        scene_preset: str,
        robot_id: str,
        spawn_cameras: bool = False,
    ):
        cfg = TemplateEnvCfg()
        cfg.scene.num_envs = num_envs
        # Envs never interact here, so spacing is purely cosmetic -- push them apart when
        # recording so a neighbour's arm does not wander into frame.
        cfg.scene.env_spacing = 8.0 if spawn_cameras else 2.0
        cfg.sim.device = device
        cfg.robot_id = robot_id
        cfg.control_mode = "arm_joint_gripper_binary"
        cfg.scene_preset_id = scene_preset
        cfg.obs_mode = "state"
        cfg.auto_reset = False
        cfg.ignore_terminations = True
        cfg.episode_length_s = 1e6
        cfg.record_metrics = False
        cfg.num_rerenders_on_reset = 0
        # Spawn cameras without putting images in the observation, so the rollout can be
        # rendered without paying for RGB observations on every step.
        cfg.always_spawn_cameras = spawn_cameras
        if spawn_cameras:
            _install_video_camera(scene_preset)

        self.env = TemplateEnv(cfg=cfg)
        self.env.reset()
        _setup_logging()  # env construction reconfigures logging; reinstate our handler
        self.robot = self.env.robot.articulation
        self.num_envs = num_envs
        self.device = self.robot.device
        self.decimation = cfg.decimation

        names = list(self.robot.data.joint_names)
        self.joint_names = [f"panda_joint{i}" for i in range(1, N_ARM + 1)]
        self.arm_ids = [names.index(n) for n in self.joint_names]
        self.other_ids = [i for i in range(len(names)) if i not in set(self.arm_ids)]
        logger.info("Joint order: %s", names)
        logger.info("Arm joint indices: %s", self.arm_ids)

        # Non-arm joints (the Robotiq gripper) are held at their default; the real gripper was
        # commanded once and held for the whole run, acting as a fixed payload on the flange.
        d = self.robot.data
        self._hold_pos = d.default_joint_pos[:, self.other_ids].clone()
        self._hold_vel = torch.zeros_like(self._hold_pos)
        self._zeros_arm = torch.zeros(num_envs, N_ARM, device=self.device)

        self._apply_real_gains()
        self.nominal = self.read_params()
        logger.info(
            "Nominal (USD) params: armature %s  dynamic_friction %s  viscous_friction %s",
            np.round(self.nominal[:, 0], 5).tolist(),
            np.round(self.nominal[:, 1], 5).tolist(),
            np.round(self.nominal[:, 2], 5).tolist(),
        )

    def _t(self, a: np.ndarray) -> torch.Tensor:
        """numpy -> float32 tensor on the sim device."""
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=self.device)

    # -- gains ----------------------------------------------------------------------------
    def _apply_real_gains(self) -> None:
        """Overwrite the config's soft gains with the real controller's, then verify."""
        robot = self.robot
        stiff = robot.data.joint_stiffness.clone()
        damp = robot.data.joint_damping.clone()
        eff = robot.data.joint_effort_limits.clone()
        before = stiff[0, self.arm_ids].cpu().numpy().copy()

        stiff[:, self.arm_ids] = torch.as_tensor(REAL_KP, dtype=stiff.dtype, device=stiff.device)
        damp[:, self.arm_ids] = torch.as_tensor(REAL_KD, dtype=damp.dtype, device=damp.device)
        eff[:, self.arm_ids] = torch.as_tensor(
            REAL_EFFORT_LIMIT, dtype=eff.dtype, device=eff.device
        )
        self.env.set_actuator_gains(stiffness=stiff, damping=damp, effort_limits=eff)

        # These writes bypass the actuator objects, so read back from PhysX itself. A silent
        # failure would leave the fit running on stiffness=40/damping=13 and corrupt everything.
        got_kp = self.robot.root_physx_view.get_dof_stiffnesses()[:, self.arm_ids].cpu().numpy()
        got_kd = self.robot.root_physx_view.get_dof_dampings()[:, self.arm_ids].cpu().numpy()
        assert np.allclose(got_kp, REAL_KP, atol=1e-4), f"stiffness not applied: {got_kp[0]}"
        assert np.allclose(got_kd, REAL_KD, atol=1e-4), f"damping not applied: {got_kd[0]}"
        logger.info(
            "Gains: config %s -> real kp %s / kd %s (verified via PhysX read-back)",
            np.round(before, 1).tolist(),
            REAL_KP.tolist(),
            REAL_KD.tolist(),
        )

        # Keep the actuator copies in sync so data.applied_torque (a python-side
        # reconstruction for implicit actuators) is self-consistent as a diagnostic.
        for act in robot.actuators.values():
            act.stiffness[:] = robot.data.joint_stiffness[:, act.joint_indices]
            act.damping[:] = robot.data.joint_damping[:, act.joint_indices]

    # -- parameters -----------------------------------------------------------------------
    def read_params(self) -> np.ndarray:
        """Current (7, 3) [armature, dynamic_friction, viscous_friction] for env 0."""
        d = self.robot.data
        return np.stack(
            [
                d.joint_armature[0, self.arm_ids].cpu().numpy(),
                d.joint_dynamic_friction_coeff[0, self.arm_ids].cpu().numpy(),
                d.joint_viscous_friction_coeff[0, self.arm_ids].cpu().numpy(),
            ],
            axis=1,
        )

    def set_params(self, params: np.ndarray) -> None:
        """Write parameters into the sim.

        ``params`` is (7, 3) -- applied to every env -- or (num_envs, 7, 3) for a different
        candidate per env (PhysX stores these per-env, so both work).
        """
        p = np.asarray(params, dtype=np.float32)
        if p.ndim == 2:
            p = np.broadcast_to(p, (self.num_envs, N_ARM, 3))
        t = torch.as_tensor(np.ascontiguousarray(p), device=self.device)
        self.robot.write_joint_armature_to_sim(t[..., 0], joint_ids=self.arm_ids)
        # Static friction is tied to dynamic: this excitation is almost always moving, so
        # break-away friction is weakly excited and would not be identifiable on its own.
        self.robot.write_joint_friction_coefficient_to_sim(
            joint_friction_coeff=t[..., 1],
            joint_dynamic_friction_coeff=t[..., 1],
            joint_viscous_friction_coeff=t[..., 2],
            joint_ids=self.arm_ids,
        )

    # -- stepping -------------------------------------------------------------------------
    def _physics_step(self, render: bool = False) -> None:
        for i in range(self.decimation):
            self.env.scene.write_data_to_sim()
            self.env.sim.step(render=False)
            # Render on the last substep only: the scene cameras tick at 25 Hz (update_period
            # 0.04), so one render per control step is exactly one frame.
            if render and i == self.decimation - 1:
                self.env.sim.render()
            self.env.scene.update(self.env.physics_dt)

    def _seed(self, q0: torch.Tensor, dq0: torch.Tensor) -> None:
        self.robot.write_joint_state_to_sim(q0, dq0, joint_ids=self.arm_ids)
        self.robot.write_joint_state_to_sim(
            self._hold_pos, self._hold_vel, joint_ids=self.other_ids
        )
        self.robot.set_joint_position_target(self._hold_pos, joint_ids=self.other_ids)

    def _command(self, q_des: torch.Tensor) -> None:
        self.robot.set_joint_position_target(q_des, joint_ids=self.arm_ids)
        # The real law is kp*(q_des - q) - kd*dq, i.e. desired velocity is zero.
        self.robot.set_joint_velocity_target(self._zeros_arm, joint_ids=self.arm_ids)
        self.robot.write_data_to_sim()

    def predict(self, q0, dq0, q_des_seq) -> tuple[torch.Tensor, torch.Tensor]:
        """Seed once, then run ``K`` commanded control steps.

        ``q0``/``dq0`` are (num_envs, 7); ``q_des_seq`` is (K, num_envs, 7).
        Returns ``(K, num_envs, 7)`` predicted positions and velocities.
        """
        self._seed(q0, dq0)
        qs, dqs = [], []
        for k in range(q_des_seq.shape[0]):
            self._command(q_des_seq[k])
            self._physics_step()
            qs.append(self.robot.data.joint_pos[:, self.arm_ids].clone())
            dqs.append(self.robot.data.joint_vel[:, self.arm_ids].clone())
        return torch.stack(qs), torch.stack(dqs)

    def rollout(
        self, q_des: np.ndarray, q0: np.ndarray, dq0: np.ndarray, n_out: int | None = None
    ) -> np.ndarray:
        """Open-loop replay of the whole target sequence from a single seed, no re-seeding.

        Every env is seeded and commanded identically, so per-env parameter sets give
        independent rollouts in one pass.  Returns ``(n_out, T, 7)``.
        """
        n_out = n_out or self.num_envs
        self._seed(
            self._t(np.broadcast_to(q0, (self.num_envs, N_ARM))),
            self._t(np.broadcast_to(dq0, (self.num_envs, N_ARM))),
        )
        cmd = self._t(np.broadcast_to(q_des[:, None, :], (len(q_des), self.num_envs, N_ARM)))
        out = torch.empty(n_out, len(q_des), N_ARM, device=self.device)
        for i in range(len(q_des)):
            self._command(cmd[i])
            self._physics_step()
            out[:, i] = self.robot.data.joint_pos[:n_out][:, self.arm_ids]
        return out.cpu().numpy()

    def camera_names(self) -> list:
        return list(self.env.cameras)

    def rollout_record(
        self,
        q_des: np.ndarray,
        q0: np.ndarray,
        dq0: np.ndarray,
        n_out: int,
        camera: str,
        on_frame,
    ) -> None:
        """Replay ``q_des`` open-loop while rendering, handing each step's frames to a callback.

        Frames are streamed out rather than accumulated: a 1000-step run at 640x360 for four
        envs is ~2.8 GB if you hold it in memory, and nothing here needs random access.
        ``on_frame`` receives ``(step, uint8 array of shape (n_out, H, W, 3))``.
        """
        cam = self.env.cameras[camera]
        self._seed(
            self._t(np.broadcast_to(q0, (self.num_envs, N_ARM))),
            self._t(np.broadcast_to(dq0, (self.num_envs, N_ARM))),
        )
        cmd = self._t(np.broadcast_to(q_des[:, None, :], (len(q_des), self.num_envs, N_ARM)))
        for i in range(len(q_des)):
            self._command(cmd[i])
            self._physics_step(render=True)
            rgb = cam.data.output["rgb"][:n_out, ..., :3]
            on_frame(i, rgb.clamp(0, 255).to(torch.uint8).cpu().numpy())

    def self_check(self, data: dict, idx: np.ndarray, n: int = 16) -> None:
        """Acceptance tests for the harness and the batched evaluator.

        1. Seeding round-trips: the state read back equals the state written.
        2. The sim's PD torque equals ``kp*(q_des - q) - kd*dq`` at the real gains, which
           jointly confirms the seed, the command and the gains all reached the simulation.
        3. The batched evaluator agrees with a serial one-transition-at-a-time loop.
        """
        n = min(n, self.num_envs, len(idx))
        i0 = idx[:n]

        # Pad to num_envs so every env holds a real transition (env j -> transition j % n).
        sel = np.resize(i0, self.num_envs)
        q0, dq0, qd = self._t(data["q"][sel]), self._t(data["dq"][sel]), self._t(data["q_des"][sel])

        self._seed(q0, dq0)
        back_q = self.robot.data.joint_pos[:, self.arm_ids]
        back_dq = self.robot.data.joint_vel[:, self.arm_ids]
        eq, edq = float((back_q - q0).abs().max()), float((back_dq - dq0).abs().max())
        logger.info("self-check 1/3 seed round-trip: max|dq_pos| %.2e  max|dq_vel| %.2e", eq, edq)
        assert eq < 1e-5 and edq < 1e-4, "write_joint_state_to_sim did not round-trip"

        self._command(qd)
        want = (self._t(REAL_KP[None, :]) * (qd - q0) - self._t(REAL_KD[None, :]) * dq0).clamp(
            -self._t(REAL_EFFORT_LIMIT[None, :]), self._t(REAL_EFFORT_LIMIT[None, :])
        )
        got = self.robot.data.applied_torque[:, self.arm_ids]
        err = float((got - want).abs().max())
        logger.info("self-check 2/3 PD torque vs kp*(q_des-q)-kd*dq: max abs err %.3e Nm", err)
        assert err < 1e-2, f"sim PD torque does not match the real control law (err {err:.3e} Nm)"

        # 3. batched (env j = transition j) vs serial (all envs = transition j, read env 0).
        batched_q, batched_dq = self.predict(q0, dq0, qd[None])
        ser_q, ser_dq = [], []
        for j in range(n):
            one_q = self._t(np.broadcast_to(data["q"][i0[j]], (self.num_envs, N_ARM)))
            one_dq = self._t(np.broadcast_to(data["dq"][i0[j]], (self.num_envs, N_ARM)))
            one_qd = self._t(np.broadcast_to(data["q_des"][i0[j]], (self.num_envs, N_ARM)))
            a, b = self.predict(one_q, one_dq, one_qd[None])
            ser_q.append(a[0, 0])
            ser_dq.append(b[0, 0])
        dq_err = float((batched_q[0, :n] - torch.stack(ser_q)).abs().max())
        dv_err = float((batched_dq[0, :n] - torch.stack(ser_dq)).abs().max())
        logger.info(
            "self-check 3/3 batched vs serial over %d transitions: max|q| %.3e rad  max|dq| %.3e rad/s",
            n,
            dq_err,
            dv_err,
        )
        assert dq_err < 1e-5 and dv_err < 1e-4, "batched evaluator disagrees with the serial loop"
        logger.info("self-check: all 3 passed")

    def close(self) -> None:
        self.env.close()


# =========================================================================================
# Objective
# =========================================================================================
class StepObjective:
    """Batched re-seeded K-step prediction error over a fixed set of transitions."""

    def __init__(self, harness: FR3SysIdHarness, data: dict, idx: np.ndarray, window: int):
        self.h = harness
        self.window = window
        self.idx = self._window_starts(data, idx, window)
        dev, n = harness.device, harness.num_envs
        self.n = len(self.idx)
        self.chunks = []
        for s in range(0, self.n, n):
            sel = np.arange(s, min(s + n, self.n))
            valid = len(sel)
            if valid < n:  # pad the last chunk by repeating; padded rows are masked out
                sel = np.concatenate([sel, np.full(n - valid, sel[-1])])
            i0 = self.idx[sel]
            q0 = torch.as_tensor(data["q"][i0], dtype=torch.float32, device=dev)
            dq0 = torch.as_tensor(data["dq"][i0], dtype=torch.float32, device=dev)
            qd = torch.stack(
                [
                    torch.as_tensor(data["q_des"][i0 + k], dtype=torch.float32, device=dev)
                    for k in range(window)
                ]
            )
            q1 = torch.stack(
                [
                    torch.as_tensor(data["q"][i0 + k + 1], dtype=torch.float32, device=dev)
                    for k in range(window)
                ]
            )
            dq1 = torch.stack(
                [
                    torch.as_tensor(data["dq"][i0 + k + 1], dtype=torch.float32, device=dev)
                    for k in range(window)
                ]
            )
            mask = torch.zeros(n, 1, device=dev)
            mask[:valid] = 1.0
            self.chunks.append((q0, dq0, qd, q1, dq1, mask, valid))

    @staticmethod
    def _window_starts(data: dict, idx: np.ndarray, window: int) -> np.ndarray:
        """Starts ``i`` such that transitions ``i..i+window-1`` are all valid, strided by window."""
        if window == 1:
            return idx
        ok = np.zeros(len(data["q"]), dtype=bool)
        ok[idx] = True
        starts = [i for i in idx if i + window <= len(ok) and ok[i : i + window].all()]
        return np.array(starts[::window], dtype=int)

    def residuals(self, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return per-joint (rms_q [rad], rms_dq [rad/s]) over all transitions."""
        self.h.set_params(params)
        se_q = torch.zeros(N_ARM, device=self.h.device)
        se_dq = torch.zeros(N_ARM, device=self.h.device)
        total = 0
        for q0, dq0, qd, q1, dq1, mask, valid in self.chunks:
            qh, dqh = self.h.predict(q0, dq0, qd)
            se_q += (((qh - q1) ** 2) * mask).sum(dim=(0, 1))
            se_dq += (((dqh - dq1) ** 2) * mask).sum(dim=(0, 1))
            total += valid * self.window
        return (
            np.sqrt((se_q / total).cpu().numpy()),
            np.sqrt((se_dq / total).cpu().numpy()),
        )

    def outliers(self, params: np.ndarray) -> tuple[float, float, float]:
        """p50 / p99 / max of the per-transition position-error norm, in degrees.

        The excitation is free-space, so a max far above p99 flags anomalous transitions --
        unintended contact with the scene being the obvious candidate.
        """
        self.h.set_params(params)
        vals = []
        for q0, dq0, qd, q1, _dq1, _mask, valid in self.chunks:
            qh, _ = self.h.predict(q0, dq0, qd)
            vals.append((qh - q1).norm(dim=-1)[:, :valid].flatten())
        v = np.rad2deg(torch.cat(vals).cpu().numpy())
        return float(np.percentile(v, 50)), float(np.percentile(v, 99)), float(v.max())

    def accel_gain(self, params: np.ndarray) -> np.ndarray:
        """Least-squares slope of simulated vs real velocity change, per joint.

        ``gain < 1`` means the sim under-accelerates for the same command -- too much
        effective inertia (or too much dissipation); ``> 1`` means it over-accelerates.
        Armature can only *add* inertia, so a joint stuck below 1 with armature pinned at its
        floor is telling you the link/payload inertia itself is too large.
        """
        self.h.set_params(params)
        num = torch.zeros(N_ARM, device=self.h.device)
        den = torch.zeros(N_ARM, device=self.h.device)
        for q0, dq0, qd, _q1, dq1, mask, _valid in self.chunks:
            _qh, dqh = self.h.predict(q0, dq0, qd)
            sim = (dqh - dq0[None]) * mask
            real = (dq1 - dq0[None]) * mask
            num += (sim * real).sum(dim=(0, 1))
            den += (real * real).sum(dim=(0, 1))
        return (num / den).cpu().numpy()

    def loss(self, params: np.ndarray) -> np.ndarray:
        """Per-joint weighted loss, the quantity coordinate descent minimises."""
        rq, rdq = self.residuals(params)
        return (W_Q * rq / DT) ** 2 + (W_DQ * rdq / DT) ** 2

    def losses(self, cands: list) -> np.ndarray:
        """(n_cand, 7) losses.  Envs are already spent on transitions here, so this is serial."""
        return np.stack([self.loss(c) for c in cands])

    @property
    def max_batch(self) -> int:
        return 1


class RolloutObjective:
    """MuJoCo-style objective: open-loop replay of a segment, per-joint RMS of the q error.

    Mirrors ``sysid.py:392-403`` -- seed once at the segment's first recorded state, replay
    every recorded target open-loop, and score **position only, in degrees**.  No re-seeding,
    no velocity term.

    The one place this improves on the MuJoCo version is throughput: PhysX stores parameters
    per-env, so N candidate parameter sets are evaluated in a *single* replay (env i = candidate
    i) instead of N sequential ones.  Timing irregularities are ignored exactly as MuJoCo's
    version ignores them -- every step advances a fixed 40 ms.
    """

    def __init__(self, harness: FR3SysIdHarness, data: dict, idx: np.ndarray):
        self.h = harness
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
        self.seed_q = data["q"][i0]
        self.seed_dq = data["dq"][i0]
        self.q_des = data["q_des"][i0:i1]
        self.q_real = data["q"][i0 + 1 : i1 + 1]
        self.n = len(self.q_des)
        assert len(self.q_real) == self.n

    def losses(self, cands: list) -> np.ndarray:
        """Per-joint RMS position error in degrees for each candidate.  Shape (n_cand, 7)."""
        n = len(cands)
        assert n <= self.h.num_envs, "need at least one env per candidate"
        per_env = np.broadcast_to(cands[0], (self.h.num_envs, N_ARM, 3)).copy()
        for i, c in enumerate(cands):
            per_env[i] = c
        self.h.set_params(per_env)
        sim = self.h.rollout(self.q_des, self.seed_q, self.seed_dq, n_out=n)
        return np.rad2deg(np.sqrt(((sim - self.q_real[None]) ** 2).mean(axis=1)))

    def loss(self, params: np.ndarray) -> np.ndarray:
        return self.losses([params])[0]

    @property
    def max_batch(self) -> int:
        return self.h.num_envs


# =========================================================================================
# Optimizer
# =========================================================================================
def coordinate_descent(obj, x0: np.ndarray, passes: int, max_evals: int) -> np.ndarray:
    """Per-joint coordinate descent with a compass (pattern) search over the 3 parameters.

    Hyperparameters are exactly ``sysid.py:413-445``'s: initial step ``max(0.3*|x|, [.03,.2,.1])``,
    halve on a failed round, stop below ``[.005,.02,.01]`` or at ``max_evals``.  The objective is
    injected, so the step-prediction and full-rollout fits differ *only* in what they score.

    One deliberate deviation from the MuJoCo original: it accepts the first improving direction
    and continues from it mid-round, whereas this evaluates all (up to) six perturbations and
    takes the best.  That is the textbook compass search, and it is what lets the rollout
    objective score the whole round in a single batched replay.
    """
    x = np.clip(x0.copy(), PARAM_LO, PARAM_HI)

    def with_row(j: int, row: np.ndarray) -> np.ndarray:
        c = x.copy()
        c[j] = row
        return c

    for sweep in range(passes):
        for j in range(N_ARM):
            xj = x[j].copy()
            step = np.maximum(0.3 * np.abs(xj), PARAM_STEP_MIN_ABS)
            # Joints are dynamically coupled, so joint j's loss moves when earlier joints are
            # re-fitted. Compare against the loss as it stands now, not the initial sweep value.
            best = start = float(obj.loss(with_row(j, xj))[j])
            evals = 1
            while evals < max_evals and np.any(step > PARAM_STEP_MIN):
                # Multi-scale compass: each axis is probed at several step lengths at once.
                # A single-scale search can only travel max_evals/6 * step from its start, which
                # is not enough to reach a physical armature starting from the USD's zero. The
                # extra probes are free whenever the objective can batch them across envs.
                scales = SEARCH_SCALES if obj.max_batch > 1 else (1.0,)
                rows, meta = [], []
                for pi in range(3):
                    for sgn in (1.0, -1.0):
                        for sc in scales:
                            cand = xj.copy()
                            cand[pi] = float(
                                np.clip(xj[pi] + sgn * sc * step[pi], PARAM_LO[pi], PARAM_HI[pi])
                            )
                            if cand[pi] != xj[pi] and not any(
                                np.array_equal(cand, r) for r in rows
                            ):
                                rows.append(cand)
                                meta.append((pi, sc))
                if not rows:
                    step *= 0.5
                    continue
                keep = max(1, min(len(rows), max_evals - evals, obj.max_batch))
                rows, meta = rows[:keep], meta[:keep]
                vals = obj.losses([with_row(j, r) for r in rows])[:, j]
                evals += len(rows)
                k = int(np.argmin(vals))
                if float(vals[k]) < best - 1e-12:
                    best, xj = float(vals[k]), rows[k]
                    # Expand along the winning axis if a long probe won, so the search can
                    # cover ground quickly instead of inching.
                    pi_win, sc_win = meta[k]
                    if sc_win > 1.0:
                        step[pi_win] = min(
                            step[pi_win] * sc_win, PARAM_HI[pi_win] - PARAM_LO[pi_win]
                        )
                else:
                    step *= 0.5
            prev = x[j].copy()
            x[j] = xj
            logger.info(
                "sweep %d joint %d: armature %.4f->%.4f  dyn_fric %.4f->%.4f  "
                "visc_fric %.4f->%.4f  (loss %.5f->%.5f, %d evals)",
                sweep + 1,
                j + 1,
                prev[0],
                xj[0],
                prev[1],
                xj[1],
                prev[2],
                xj[2],
                start,
                best,
                evals,
            )
    return x


# =========================================================================================
# Metrics / reporting
# =========================================================================================
def _rms_deg(rms_rad: np.ndarray) -> list:
    return np.rad2deg(rms_rad).tolist()


# Display names and colours for each parameter set shown in the report.
SET_DISPLAY = {
    "nominal": "nominal (USD)",
    "isaac_sysid": "Isaac sys-id",
    "isaac_step": "Isaac sys-id (step obj.)",
    "isaac_rollout": "Isaac sys-id (rollout obj.)",
    "mujoco_sysid": "MuJoCo sys-id",
}
SET_COLOR = {
    "nominal": "#c2504a",
    "isaac_sysid": "#3a7ca5",
    "isaac_step": "#3a7ca5",
    "isaac_rollout": "#8250a5",
    "mujoco_sysid": "#4c9a52",
}


def load_param_set(path: str) -> tuple[str, np.ndarray]:
    """Load a previously written result JSON; label it by the objective it was fitted with."""
    with open(path) as f:
        prev = json.load(f)
    params = np.stack([prev["calibrated"][k] for k in PARAM_NAMES], axis=1).astype(float)
    label = f"isaac_{prev.get('config', {}).get('objective', 'sysid')}"
    return label, params


def parse_mujoco_params(xml_path: str) -> np.ndarray:
    """Read per-joint (armature, frictionloss, damping) for ``fr3_joint1..7`` from an MJCF.

    MuJoCo and Isaac express the same three per-joint quantities in the same units, so the
    mapping is one-to-one:

    ==================  ======================  ===========
    MuJoCo attribute    Isaac parameter         unit
    ==================  ======================  ===========
    ``armature``        ``armature``            kg m^2
    ``frictionloss``    ``dynamic_friction``    Nm
    ``damping``         ``viscous_friction``    Nm s/rad
    ==================  ======================  ===========

    Values a joint omits fall back to the ``<default><joint .../></default>`` class defaults.
    Caveat: armature is only comparable across the two engines to the extent that the MJCF and
    USD link inertias agree -- armature adds to whatever joint-space inertia the model already
    has, so identical numbers do not guarantee identical total inertia.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(xml_path).getroot()
    keys = ("armature", "frictionloss", "damping")

    defaults: dict[str, float] = {}
    for d in root.iter("default"):
        for j in d.findall("joint"):
            for k in keys:
                if k in j.attrib:
                    defaults[k] = float(j.attrib[k])

    by_name = {j.attrib["name"]: j.attrib for j in root.iter("joint") if "name" in j.attrib}
    out = np.zeros((N_ARM, 3))
    for i in range(N_ARM):
        name = f"fr3_joint{i + 1}"
        assert name in by_name, f"{name} not found in {xml_path}"
        a = by_name[name]
        vals = [float(a.get(k, defaults.get(k, 0.0))) for k in keys]
        # reorder MuJoCo (armature, frictionloss, damping) -> PARAM_NAMES order
        out[i] = [vals[0], vals[1], vals[2]]
    logger.info(
        "MuJoCo sys-id params from %s:\n  armature %s\n  frictionloss (-> dynamic_friction) %s"
        "\n  damping (-> viscous_friction) %s",
        xml_path,
        np.round(out[:, 0], 4).tolist(),
        np.round(out[:, 1], 4).tolist(),
        np.round(out[:, 2], 4).tolist(),
    )
    out_clipped = np.clip(out, PARAM_LO, PARAM_HI)
    if not np.allclose(out, out_clipped):
        logger.warning(
            "MuJoCo params fall outside this script's search bounds and were clipped: %s -> %s",
            out.tolist(),
            out_clipped.tolist(),
        )
    return out_clipped


def evaluate(obj: StepObjective, params: np.ndarray, label: str) -> dict:
    rq, rdq = obj.residuals(params)
    logger.info(
        "%-28s RMS q %s deg | RMS dq %s deg/s",
        label,
        np.round(np.rad2deg(rq), 4).tolist(),
        np.round(np.rad2deg(rdq), 3).tolist(),
    )
    return {"rms_q_deg": _rms_deg(rq), "rms_dq_degs": _rms_deg(rdq)}


def rollout_rms(harness: FR3SysIdHarness, data: dict, param_sets: dict) -> tuple[dict, dict]:
    """Open-loop replay of every named parameter set in a single pass.

    Parameters are per-env in PhysX, so set ``i`` goes in env ``i`` and all of them are seeded
    and commanded identically -- one 1000-step replay yields every curve.
    """
    labels = list(param_sets)
    assert len(labels) <= harness.num_envs, "need at least one env per parameter set"
    per_env = np.broadcast_to(param_sets[labels[0]], (harness.num_envs, N_ARM, 3)).copy()
    for i, lab in enumerate(labels):
        per_env[i] = param_sets[lab]
    harness.set_params(per_env)

    q_real = data["q"]
    sim = harness.rollout(data["q_des"], q_real[0], data["dq"][0], n_out=len(labels))
    rms = {
        lab: np.rad2deg(np.sqrt(((sim[i] - q_real) ** 2).mean(0))) for i, lab in enumerate(labels)
    }
    trajs = {lab: sim[i] for i, lab in enumerate(labels)}
    return rms, trajs


def check_pinned(params: np.ndarray) -> dict:
    """Split bound-hitting parameters into the benign and the suspicious.

    Upper-bound hits are the real warning: the collinear (armature, viscous_friction) pair
    running away is exactly the failure ``sysid.py`` documents.  A friction term resting at
    its lower bound of zero just means the fit found none was needed -- informative, not wrong.
    """
    upper, lower = [], []
    for j in range(N_ARM):
        for p in range(3):
            tag = f"panda_joint{j + 1}.{PARAM_NAMES[p]}={params[j, p]:.4f}"
            if np.isclose(params[j, p], PARAM_HI[p]):
                upper.append(tag)
            elif np.isclose(params[j, p], PARAM_LO[p]):
                lower.append(tag)
    return {"at_upper_bound": upper, "at_lower_bound": lower}


def make_plot(path: str, result: dict, data: dict, trajs: dict, labels: list) -> None:
    """Grouped per-joint error bars plus rollout error traces, one series per parameter set."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    jn = [f"J{i}" for i in range(1, N_ARM + 1)]
    xs = np.arange(N_ARM)
    m = result["metrics"]
    n = len(labels)
    w = 0.8 / n
    fig, ax = plt.subplots(2, 3, figsize=(19, 9))

    def bars(a, by_label, title, ylabel, log=False):
        for i, lab in enumerate(labels):
            a.bar(
                xs + (i - (n - 1) / 2) * w,
                by_label[lab],
                w,
                label=SET_DISPLAY.get(lab, lab),
                color=SET_COLOR.get(lab),
            )
        a.set_xticks(xs, jn)
        a.set_title(title)
        a.set_ylabel(ylabel)
        if log:
            # A position-only objective can leave one joint's velocity error an order of
            # magnitude above the rest; linear axes hide every other bar when that happens.
            a.set_yscale("log")
        a.legend()
        a.grid(axis="y", alpha=0.3)

    bars(
        ax[0, 0],
        {lab: m["holdout"][lab]["rms_q_deg"] for lab in labels},
        "Single-step position error (holdout)",
        "RMS [deg]",
    )
    bars(
        ax[0, 1],
        {lab: m["holdout"][lab]["rms_dq_degs"] for lab in labels},
        "Single-step velocity error (holdout, log scale)",
        "RMS [deg/s]",
        log=True,
    )
    bars(
        ax[0, 2],
        {lab: m["rollout"][lab] for lab in labels},
        "Open-loop rollout error (full run)",
        "RMS [deg]",
    )

    # Tracking *error* over the rollout for the joints the nominal model does worst on.
    # Plotting q(t) directly is useless here -- a 1 deg error on a 40 deg swing is invisible.
    worst = np.argsort(-np.asarray(m["rollout"]["nominal"]))[:3]
    t = data["t"]
    for k, j in enumerate(worst):
        a = ax[1, k]
        a.axhline(0.0, color="k", lw=0.8)
        for lab in labels:
            a.plot(
                t,
                np.rad2deg(trajs[lab][:, j] - data["q"][:, j]),
                color=SET_COLOR.get(lab),
                lw=0.9,
                alpha=0.9,
                label=f"{SET_DISPLAY.get(lab, lab)} ({m['rollout'][lab][j]:.2f} deg RMS)",
            )
        a.set_title(f"Open-loop rollout error: panda_joint{j + 1}")
        a.set_xlabel("t [s]")
        a.set_ylabel("sim - real [deg]")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)

    fig.suptitle(
        "Isaac FR3 system identification -- " + " vs ".join(SET_DISPLAY.get(x, x) for x in labels),
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    logger.info("Wrote %s", path)


def save_videos(
    harness: FR3SysIdHarness,
    data: dict,
    param_sets: dict,
    out_dir: str,
    camera: str,
    fps: int,
    max_steps: int = 0,
) -> list:
    """Render the open-loop replay once and write one mp4 per parameter set, plus a tiled one.

    Parameters are per-env, so every setting is simulated side by side in the *same* render --
    the videos are frame-synchronised by construction rather than by post-hoc alignment.
    """
    import imageio

    from toyblocks.utils.visualization_utils import tile_images

    labels = list(param_sets)
    n = len(labels)
    assert n <= harness.num_envs, "need at least one env per parameter set to render"

    per_env = np.broadcast_to(param_sets[labels[0]], (harness.num_envs, N_ARM, 3)).copy()
    for i, lab in enumerate(labels):
        per_env[i] = param_sets[lab]
    harness.set_params(per_env)

    os.makedirs(out_dir, exist_ok=True)
    paths = [os.path.join(out_dir, f"isaac_sysid_motion_{lab}.mp4") for lab in labels]
    tiled_path = os.path.join(out_dir, "isaac_sysid_motion_compare.mp4")
    writers = [imageio.get_writer(p, fps=fps, quality=8) for p in paths]
    tiled = imageio.get_writer(tiled_path, fps=fps, quality=8)

    try:
        cv2 = None
        try:
            import cv2 as _cv2

            cv2 = _cv2
        except ImportError:
            logger.warning("cv2 unavailable -- the tiled video will have no captions")

        def on_frame(step: int, rgb: np.ndarray) -> None:
            captioned = []
            for i, lab in enumerate(labels):
                writers[i].append_data(rgb[i])
                frame = rgb[i]
                if cv2 is not None:
                    frame = np.ascontiguousarray(frame.copy())
                    text = f"{SET_DISPLAY.get(lab, lab)}   t={step / fps:5.2f}s"
                    cv2.putText(frame, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                    cv2.putText(
                        frame, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
                    )
                captioned.append(frame)
            rows = 2 if len(captioned) > 2 else 1
            tiled.append_data(np.asarray(tile_images(captioned, nrows=rows)))

        q_des = data["q_des"][:max_steps] if max_steps else data["q_des"]
        logger.info(
            "Rendering %d-step open-loop replay from camera '%s' for: %s",
            len(q_des),
            camera,
            ", ".join(labels),
        )
        harness.rollout_record(q_des, data["q"][0], data["dq"][0], n, camera, on_frame)
    finally:
        for w in writers:
            w.close()
        tiled.close()

    for pth in paths + [tiled_path]:
        logger.info("Wrote %s", pth)
    return paths + [tiled_path]


def config_snippet(params: np.ndarray) -> str:
    """Paste-ready ImplicitActuatorCfg fields (JSON stays the source of truth)."""

    def fmt(group, lo, hi):
        sl = slice(lo, hi)
        return (
            f'    "{group}": ImplicitActuatorCfg(\n'
            f'        joint_names_expr=["panda_joint[{lo + 1}-{hi}]"],\n'
            f"        effort_limit_sim={REAL_EFFORT_LIMIT[lo]},\n"
            f"        stiffness={REAL_KP[sl].tolist()},\n"
            f"        damping={REAL_KD[sl].tolist()},\n"
            f"        armature={np.round(params[sl, 0], 6).tolist()},\n"
            f"        friction={np.round(params[sl, 1], 6).tolist()},\n"
            f"        dynamic_friction={np.round(params[sl, 1], 6).tolist()},\n"
            f"        viscous_friction={np.round(params[sl, 2], 6).tolist()},\n"
            f"    ),\n"
        )

    return "{\n" + fmt("panda_shoulder", 0, 4) + fmt("panda_forearm", 4, 7) + "}"


# =========================================================================================
# Main
# =========================================================================================
def main(args) -> None:
    data = load_transitions(args.data)
    train_idx, hold_idx = split_train_holdout(data["idx"], args.holdout_frac)
    # The last RAMP_TIME seconds fade the excitation to zero, so a contiguous holdout tail is
    # near-static; also report the holdout restricted to full-amplitude motion.
    t_cut = DURATION - RAMP_TIME
    hold_amp_idx = hold_idx[data["t"][hold_idx] < t_cut]
    logger.info(
        "Split: %d train / %d holdout transitions (%d of the holdout at full amplitude, t < %.0fs)",
        len(train_idx),
        len(hold_idx),
        len(hold_amp_idx),
        t_cut,
    )

    # Step mode spends envs on transitions (one each); rollout mode spends them on candidate
    # parameter sets, and only ever needs the six compass directions, so stay small and fast.
    n_expected_sets = 2 + len(args.compare or []) + (1 if args.mujoco_xml else 0)
    if args.num_envs:
        n_envs = args.num_envs
    elif args.video:
        # Every env carries a camera, so rendering cost scales with num_envs. One env per
        # parameter set is all the video needs.
        n_envs = n_expected_sets
    elif args.objective == "rollout":
        n_envs = 3 * 2 * len(SEARCH_SCALES)  # one env per compass probe, all scored in one replay
    else:
        n_envs = int(max(len(train_idx), len(hold_idx)))
    h = FR3SysIdHarness(
        n_envs, args.device, args.scene_preset, args.robot_id, spawn_cameras=bool(args.video)
    )
    try:
        obj_train = StepObjective(h, data, train_idx, args.window)
        obj_hold = StepObjective(h, data, hold_idx, args.window)
        obj_hold_amp = StepObjective(h, data, hold_amp_idx, args.window)
        logger.info(
            "Evaluator: %d envs, window K=%d, %d train / %d holdout windows, %d chunk(s)/eval",
            n_envs,
            args.window,
            obj_train.n,
            obj_hold.n,
            len(obj_train.chunks),
        )

        h.self_check(data, train_idx)

        nominal = h.nominal.copy()
        metrics = {
            "train": {},
            "holdout": {},
            "holdout_full_amplitude": {},
            "rollout": {},
            "accel_gain": {},
        }
        objs = {"train": obj_train, "holdout": obj_hold, "holdout_full_amplitude": obj_hold_amp}

        def score(label: str, params: np.ndarray) -> None:
            """Single-step metrics on every split, plus the accel-gain diagnostic."""
            for split, o in objs.items():
                metrics[split][label] = evaluate(o, params, f"{label:<13s} [{split}]")
            metrics["accel_gain"][label] = obj_train.accel_gain(params).tolist()
            logger.info(
                "%-13s accel gain: %s", label, np.round(metrics["accel_gain"][label], 3).tolist()
            )

        score("nominal", nominal)
        p50, p99, pmax = obj_train.outliers(nominal)
        logger.info(
            "nominal per-transition |q error| [deg]: p50 %.4f  p99 %.4f  max %.4f", p50, p99, pmax
        )
        if pmax > 10 * max(p99, 1e-9):
            logger.warning(
                "max per-transition error is %.0fx p99 -- some transitions are anomalous "
                "(unintended contact with the scene?)",
                pmax / p99,
            )

        fit_label = "isaac_sysid"
        if args.validate:
            fit_label, calibrated = load_param_set(args.validate)
            logger.info("Loaded %s params from %s", fit_label, args.validate)
        elif args.dry_run:
            logger.info("--dry-run: harness and data guards OK, skipping the fit.")
            return
        else:
            if args.objective == "rollout":
                fit_obj = RolloutObjective(h, data, train_idx)
                logger.info(
                    "Fitting the MuJoCo-style objective: open-loop replay of the %d-step train "
                    "segment, per-joint RMS of q error [deg], position only, no re-seeding.",
                    fit_obj.n,
                )
            else:
                fit_obj = obj_train
                logger.info(
                    "Fitting the re-seeded %d-step prediction objective over %d windows.",
                    args.window,
                    obj_train.n,
                )
            init = nominal
            if args.init == "mujoco":
                assert args.mujoco_xml, "--init mujoco needs --mujoco-xml"
                init = parse_mujoco_params(args.mujoco_xml)
                logger.info("Initialising the search from the MuJoCo sys-id parameters.")
            calibrated = coordinate_descent(fit_obj, init, args.passes, args.max_evals_per_joint)
            fit_label = f"isaac_{args.objective}"

        sets = {"nominal": nominal, fit_label: calibrated}
        for spec in args.compare or []:
            lab, _, path = spec.partition("=")
            extra_label, extra = load_param_set(path or lab)
            sets[lab if path else extra_label] = extra
            logger.info("Comparing against %s from %s", lab if path else extra_label, path or lab)
        if args.mujoco_xml:
            sets["mujoco_sysid"] = parse_mujoco_params(args.mujoco_xml)
        for label, params in sets.items():
            if label != "nominal":
                score(label, params)

        # One replay of the whole run evaluates every parameter set (env i = set i).
        rms, trajs = rollout_rms(h, data, sets)
        for label in sets:
            metrics["rollout"][label] = rms[label].tolist()
        # A rollout fit on the train segment is scored in-sample there, so also replay the
        # held-out tail from its own seed -- the honest generalisation number for this objective.
        roll_hold = RolloutObjective(h, data, hold_idx)
        metrics["rollout_holdout"] = {}
        for label, params in sets.items():
            metrics["rollout_holdout"][label] = roll_hold.loss(params).tolist()
        logger.info("Open-loop rollout RMS [deg] on the HELD-OUT tail (%d steps):", roll_hold.n)
        for label in sets:
            v = np.asarray(metrics["rollout_holdout"][label])
            logger.info("  %-13s %s  mean %.3f", label, np.round(v, 3).tolist(), v.mean())

        logger.info("Open-loop rollout RMS [deg] over the full run:")
        for label in sets:
            logger.info(
                "  %-13s %s  mean %.3f",
                label,
                np.round(rms[label], 3).tolist(),
                rms[label].mean(),
            )

        pinned = check_pinned(calibrated)
        if pinned["at_upper_bound"]:
            logger.warning(
                "Parameters pinned at their UPPER bound -- collinearity has run away, treat as "
                "non-physical: %s",
                ", ".join(pinned["at_upper_bound"]),
            )
        if pinned["at_lower_bound"]:
            logger.info(
                "Parameters resting at their lower bound (the fit found none was needed): %s",
                ", ".join(pinned["at_lower_bound"]),
            )

        result = {
            "data_folder": os.path.abspath(args.data),
            "note": (
                "Isaac/PhysX FR3 joint dynamics fitted by re-seeded single-step prediction "
                "error, batched across envs. Controller gains locked to the real robot's. "
                "On Isaac Sim >= 5.0 friction parameters are efforts in Nm, not coefficients."
            ),
            "joint_names": h.joint_names,
            "joint_indices": h.arm_ids,
            "fixed": {
                "stiffness": REAL_KP.tolist(),
                "damping": REAL_KD.tolist(),
                "effort_limit": REAL_EFFORT_LIMIT.tolist(),
            },
            "nominal": {k: nominal[:, i].tolist() for i, k in enumerate(PARAM_NAMES)},
            "calibrated": {k: calibrated[:, i].tolist() for i, k in enumerate(PARAM_NAMES)},
            "param_sets": {
                lab: {k: p[:, i].tolist() for i, k in enumerate(PARAM_NAMES)}
                for lab, p in sets.items()
            },
            "metrics": metrics,
            "pinned_at_bound": pinned,
            "config": {
                "objective": args.objective,
                "video_dir": args.video,
                "init": args.init,
                "window_k": args.window,
                "w_q": W_Q,
                "w_dq": W_DQ,
                "bounds": {k: [PARAM_LO[i], PARAM_HI[i]] for i, k in enumerate(PARAM_NAMES)},
                "passes": args.passes,
                "max_evals_per_joint": args.max_evals_per_joint,
                "holdout_frac": args.holdout_frac,
                "n_train_windows": obj_train.n,
                "n_holdout_windows": obj_hold.n,
                "num_envs": n_envs,
                "robot_id": args.robot_id,
                "scene_preset": args.scene_preset,
                "control_rate_hz": FPS,
                "decimation": h.decimation,
            },
        }
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        logger.info("Wrote %s", args.out)

        make_plot(args.plot, result, data, trajs, list(sets))

        if args.video:
            cams = h.camera_names()
            assert cams, "no cameras were spawned -- is the scene preset camera-less?"
            camera = args.video_camera if args.video_camera in cams else cams[0]
            if camera != args.video_camera:
                logger.warning(
                    "camera %r not found; using %r of %s", args.video_camera, camera, cams
                )
            save_videos(h, data, sets, args.video, camera, args.video_fps, args.video_max_steps)

        logger.info("=== FR3 joint dynamics: parameters and full-run rollout RMS ===")
        header = "joint        | armature | dyn_fric | visc_fric | rollout RMS[deg]"
        for label in sets:
            logger.info("-- %s", SET_DISPLAY.get(label, label))
            logger.info("%s", header)
            for j in range(N_ARM):
                logger.info(
                    "  %-10s | %8.4f | %8.4f | %9.4f | %8.3f",
                    h.joint_names[j],
                    sets[label][j, 0],
                    sets[label][j, 1],
                    sets[label][j, 2],
                    rms[label][j],
                )
            logger.info("%s mean rollout RMS %.3f deg", " " * 46, rms[label].mean())
        logger.info("ImplicitActuatorCfg snippet:\n%s", config_snippet(calibrated))
    finally:
        h.close()


if __name__ == "__main__":
    import argparse

    here = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default=str(here / "sysid_data" / "real"),
        help="Folder of parquet recordings from the real robot.",
    )
    parser.add_argument("--out", default=None, help="Output JSON path.")
    parser.add_argument("--plot", default=None, help="Output PNG path.")
    parser.add_argument(
        "--validate",
        default=None,
        help="Skip the fit; replay the parameters in this JSON and re-emit metrics/plots.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the harness, run the data guards and the nominal baseline, then stop.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Transitions evaluated per batched step (default: all of them).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=DEFAULT_WINDOW,
        help="Re-seed every K control steps (K=1 is pure single-step).",
    )
    parser.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    parser.add_argument("--max-evals-per-joint", type=int, default=None)
    parser.add_argument("--holdout-frac", type=float, default=HOLDOUT_FRAC)
    parser.add_argument(
        "--objective",
        choices=("step", "rollout"),
        default="step",
        help="'step': re-seeded --window-step prediction error (velocity weighted). "
        "'rollout': the MuJoCo sysid.py objective -- open-loop replay of the whole train "
        "segment, per-joint RMS of the position error, no re-seeding and no velocity term.",
    )
    parser.add_argument(
        "--init",
        choices=("nominal", "mujoco"),
        default="nominal",
        help="Starting point for the search: the USD nominal, or the MuJoCo sys-id parameters.",
    )
    parser.add_argument(
        "--video",
        nargs="?",
        const="",
        default=None,
        metavar="DIR",
        help="Render the open-loop replay and write one mp4 per parameter set plus a tiled "
        "side-by-side comparison. Optionally takes an output directory (default: next to the "
        "plot). Implies --enable_cameras.",
    )
    parser.add_argument("--video-camera", default=VIDEO_CAMERA, help="Scene camera to render.")
    parser.add_argument("--video-fps", type=int, default=FPS)
    parser.add_argument(
        "--video-max-steps",
        type=int,
        default=0,
        help="Render only the first N control steps (0 = the whole run). Useful for quickly "
        "checking the framing before committing to a full 40 s render.",
    )
    parser.add_argument(
        "--compare",
        action="append",
        default=None,
        metavar="[LABEL=]RESULT.json",
        help="Also evaluate the parameters in this result JSON. Repeatable. Without an explicit "
        "LABEL the set is named after the objective recorded in that file.",
    )
    parser.add_argument(
        "--mujoco-xml",
        default=None,
        help="MJCF whose fitted fr3_joint1..7 armature/frictionloss/damping are evaluated "
        "alongside the Isaac fit, for a like-for-like comparison. Defaults to the "
        "robot-control-stack FR3 model when it is present. Pass '' to skip.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--robot-id", default="fr3_robotiq_gripper_softer")
    parser.add_argument(
        "--scene-preset",
        default="table",
        help="Scene preset. Excitation is free-space, so this only needs to be "
        "collision-free around the home pose.",
    )
    args, _ = parser.parse_known_args()

    if args.mujoco_xml is None:
        default_mjcf = Path("robot-control-stack/assets/robots/fr3/fr3.xml")
        args.mujoco_xml = str(default_mjcf) if default_mjcf.is_file() else ""

    if args.max_evals_per_joint is None:
        # The rollout objective scores a whole compass round per replay, so budget it in rounds.
        per_round = 3 * 2 * len(SEARCH_SCALES)
        args.max_evals_per_joint = (
            per_round * 10 if args.objective == "rollout" else DEFAULT_MAX_EVALS_PER_JOINT
        )

    out_dir = Path(args.data).parent
    args.out = args.out or str(out_dir / "isaac_calibrated_params.json")
    args.plot = args.plot or str(out_dir / "isaac_calibration_validation.png")
    if args.video == "":
        args.video = str(out_dir / "videos")

    _setup_logging()
    try:
        main(args)
    finally:
        simulation_app.close()
