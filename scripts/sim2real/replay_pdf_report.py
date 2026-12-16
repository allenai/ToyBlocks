"""Single-run sim2real replay report as a multi-page PDF.

Reads one ``outputs/replay_logs/<stamp>/`` directory written by ``tools/episode_replay.py``
(``replay_frames.csv`` + ``replay_meta.json``) and writes ``replay_report.pdf`` into
it: a summary page, per-joint RMSE bars, then joint positions, joint velocities,
tracking errors, velocity errors and (newer logs) loop timing.

Signals (per joint):
  sim          q_ds / dq_ds      joint state the simulation recorded
  target       q_sent            dataset joint target sent to the real robot
  clamped cmd  q_cmd             target after the env's per-step clamp (what the
                                 controller actually got; newer logs only)
  real         q_meas / dq_meas  real robot joint state after the step

Alignment: the CSV row ``i`` holds the real state *after* sending target ``i``,
while the dataset row ``i`` holds the sim state *before* action ``i``. The sim
state after the same action is dataset row ``i + 1``, so sim signals are shifted
by one frame (``--no-shift`` disables this). Errors are always measured - reference.

Older logs without ``dq_meas`` / ``dq_ds`` / ``t_wall`` / ``q_cmd`` still work:
real velocity falls back to a Savitzky-Golay derivative of ``q_meas``, sim velocity
is read from the dataset parquet, and the clamp/timing plots are skipped.

Usage (the client's venv, needs matplotlib):
    python scripts/sim2real/replay_pdf_report.py                 # newest log
    python scripts/sim2real/replay_pdf_report.py outputs/replay_logs/<stamp> [-o out.pdf]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from scipy.signal import savgol_filter

from toyblocks.serving.sim2real.tools.episode_replay import (
    _load_episode,
    _load_episodes_meta,
    _stack,
)

# scripts/sim2real/<this file> -> parents[2] is the ToyBlocks repo root.
LOG_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "replay_logs"

N_J = 7
JOINTS = [f"joint {j + 1}" for j in range(N_J)]
JOINTS_PER_PAGE = 4
A4_LANDSCAPE = (11.69, 8.27)

C_SIM = "#1f77b4"
C_TARGET = "#2ca02c"
C_CMD = "#ff7f0e"
C_REAL = "#d62728"
C_GAP = "k"

VEL_WINDOW = 9
VEL_POLY = 2


# --- loading --------------------------------------------------------------------


def _cols(df: pd.DataFrame, prefix: str) -> np.ndarray | None:
    """(T,7) array for ``<prefix>0..6``, or None if missing / all-NaN."""
    names = [f"{prefix}{j}" for j in range(N_J)]
    if not all(n in df for n in names):
        return None
    arr = df[names].to_numpy(dtype=np.float64)
    return None if np.isnan(arr).all() else arr


def _deriv(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Smoothed d/dt of (T,7) positions sampled at (roughly uniform) times ``t``."""
    dt = float(np.median(np.diff(t)))
    window = min(VEL_WINDOW, len(q) - (len(q) + 1) % 2)
    if window <= VEL_POLY:
        return np.gradient(q, t, axis=0)
    return savgol_filter(q, window, VEL_POLY, deriv=1, delta=dt, axis=0, mode="interp")


def _dataset_velocity(meta: dict, n_frames: int) -> np.ndarray | None:
    """Dataset ``observation.state.joint_velocity`` with invalid frames dropped (as the replay does)."""
    try:
        root = Path(meta["dataset_root"])
        ep = _load_episode(root, _load_episodes_meta(root), int(meta["episode"]))
        if "action.is_valid" in ep:
            ep = ep[_stack(ep, "action.is_valid").astype(bool).reshape(-1)]
        vel = _stack(ep, "observation.state.joint_velocity").astype(np.float64)
    except Exception as exc:  # dataset moved / not mounted
        print(f"note: dataset velocity unavailable ({exc.__class__.__name__}: {exc})")
        return None
    if len(vel) != n_frames:
        print(
            f"note: dataset has {len(vel)} valid frames, log has {n_frames}; skipping sim velocity"
        )
        return None
    return vel


@dataclass
class Replay:
    """One replay log, sim signals already shifted onto the real-robot timeline."""

    path: Path
    meta: dict
    t: np.ndarray  # (T,) dataset time of the observed state [s]
    gripper: np.ndarray  # (T,) gripper command sent (1 = open)
    q_sent: np.ndarray  # (T,7)
    q_cmd: np.ndarray | None  # (T,7) clamped command
    q_meas: np.ndarray  # (T,7)
    q_sim: np.ndarray  # (T,7)
    dq_meas: np.ndarray  # (T,7)
    dq_meas_src: str
    dq_sim: np.ndarray | None  # (T,7)
    t_wall: np.ndarray | None  # (T,) wall clock after each step [s]
    shift: int


def load_replay(path: Path, shift: int) -> Replay:
    meta: dict = json.loads((path / "replay_meta.json").read_text())
    df = pd.read_csv(path / "replay_frames.csv")
    n = len(df)
    if n <= shift + 2:
        raise SystemExit(f"{path}: only {n} frames logged")

    t_ds = df["t_ds"].to_numpy(dtype=np.float64)
    q_ds = _cols(df, "q_ds")
    q_sent = _cols(df, "q_sent")
    q_meas = _cols(df, "q_meas")
    assert q_ds is not None and q_sent is not None and q_meas is not None
    dq_ds = _cols(df, "dq_ds")
    if dq_ds is None:
        dq_ds = _dataset_velocity(meta, n)
    t_wall = df["t_wall"].to_numpy(dtype=np.float64) if "t_wall" in df else None

    dq_meas = _cols(df, "dq_meas")
    if dq_meas is not None:
        src = "robot_state.dq"
    else:
        # The robot moves on the wall clock; use it when logged.
        t_for_diff = t_wall if t_wall is not None else t_ds
        dq_meas = _deriv(q_meas, t_for_diff)
        clock = "wall clock" if t_wall is not None else "dataset clock"
        src = f"Savitzky-Golay derivative of q_meas ({clock})"

    real = slice(0, n - shift)  # real rows i
    sim = slice(shift, n)  # sim rows i + shift
    q_cmd = _cols(df, "q_cmd")
    return Replay(
        path=path,
        meta=meta,
        t=t_ds[sim],
        gripper=df["gripper_sent"].to_numpy(dtype=np.float64)[real],
        q_sent=q_sent[real],
        q_cmd=None if q_cmd is None else q_cmd[real],
        q_meas=q_meas[real],
        q_sim=q_ds[sim],
        dq_meas=dq_meas[real],
        dq_meas_src=src,
        dq_sim=None if dq_ds is None else dq_ds[sim],
        t_wall=None if t_wall is None else t_wall[real],
        shift=shift,
    )


# --- pages ----------------------------------------------------------------------


def _rmse(e: np.ndarray) -> np.ndarray:
    return np.sqrt(np.nanmean(e**2, axis=0))


def _shade_gripper(ax: Axes, r: Replay) -> None:
    """Grey bands while the gripper is commanded closed."""
    closed = r.gripper < 0.5
    if not closed.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, closed.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(r.t[a], r.t[b - 1], color="0.85", lw=0, zorder=0)


def _finish(fig: plt.Figure, title: str, pdf: PdfPages) -> None:
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    pdf.savefig(fig)
    plt.close(fig)


def _joint_pages(
    pdf: PdfPages,
    r: Replay,
    title: str,
    unit: str,
    draw: Callable[[Axes, int], None],
    zero_line: bool = False,
) -> None:
    """One row per joint, ``JOINTS_PER_PAGE`` joints per A4-landscape page."""
    for lo in range(0, N_J, JOINTS_PER_PAGE):
        hi = min(lo + JOINTS_PER_PAGE, N_J)
        fig, axes = plt.subplots(
            hi - lo,
            1,
            figsize=(A4_LANDSCAPE[0], min(A4_LANDSCAPE[1], 1.0 + 1.85 * (hi - lo))),
            sharex=True,
            squeeze=False,
        )
        rows = [a[0] for a in axes]
        for ax, j in zip(rows, range(lo, hi)):
            _shade_gripper(ax, r)
            if zero_line:
                ax.axhline(0, color="0.4", lw=0.6)
            draw(ax, j)
            ax.set_ylabel(f"{JOINTS[j]}\n[{unit}]", fontsize=9)
            ax.grid(alpha=0.25, lw=0.4)
            ax.tick_params(labelsize=8)
            ax.legend(fontsize=7, ncol=4, loc="upper right", framealpha=0.9)
        rows[-1].set_xlabel("dataset time [s]   (grey = gripper commanded closed)")
        _finish(fig, f"{title} ({JOINTS[lo]}–{JOINTS[hi - 1]})", pdf)


def page_title(pdf: PdfPages, r: Replay) -> None:
    """Cover page: provenance, signal definitions and headline numbers."""
    m = r.meta
    task = m.get("task")
    tasks = task if isinstance(task, list) else [str(task)]
    trk_real = np.rad2deg(r.q_meas - r.q_sent)
    trk_sim = np.rad2deg(r.q_sim - r.q_sent)
    gap = np.rad2deg(r.q_meas - r.q_sim)
    lines = [
        f"log        {r.path}",
        f"dataset    {m['dataset_root']}",
        f"episode    {m['episode']}   frames {m['n_frames']}   "
        f"{m['n_frames'] / float(m['fps']):.1f} s @ {m['fps']} fps",
        *[f"task       {t}" for t in tasks],
        "",
        "Signals per joint:",
        "    sim          q_ds / dq_ds      joint state the simulation recorded",
        "    target       q_sent            dataset joint target sent to the real robot",
        "    clamped cmd  q_cmd             target after the env's per-step clamp"
        + ("" if r.q_cmd is not None else "   (not in this log)"),
        "    real         q_meas / dq_meas  real robot joint state after the step",
        "",
        f"Alignment: real row i is compared with sim row i+{r.shift} "
        "(the sim state after the same action).",
        "Errors are measured - reference. Grey bands mark frames where the gripper is "
        "commanded closed.",
        f"Real velocity source: {r.dq_meas_src}.",
        "",
        "Headline, all joints (RMSE / max |e|):",
        f"    real - target   {np.sqrt(np.mean(trk_real**2)):6.2f} / {np.abs(trk_real).max():6.2f} deg"
        "     real controller tracking",
        f"    sim  - target   {np.sqrt(np.mean(trk_sim**2)):6.2f} / {np.abs(trk_sim).max():6.2f} deg"
        "     sim controller tracking",
        f"    real - sim      {np.sqrt(np.mean(gap**2)):6.2f} / {np.abs(gap).max():6.2f} deg"
        "     sim-to-real gap",
    ]
    if r.dq_sim is not None:
        dv = r.dq_meas - r.dq_sim
        lines.append(
            f"    dq real - sim   {np.sqrt(np.mean(dv**2)):6.3f} / {np.abs(dv).max():6.3f} rad/s"
        )
    lines += ["", "Per joint RMSE [deg]:   real-target   sim-target   real-sim"]
    for j, (a, b, c) in enumerate(zip(_rmse(trk_real), _rmse(trk_sim), _rmse(gap))):
        lines.append(f"    {JOINTS[j]:<8}           {a:8.2f}     {b:8.2f}   {c:8.2f}")
    if r.t_wall is not None:
        dt_ms = np.diff(r.t_wall) * 1e3
        lines += [
            "",
            f"Loop timing: nominal {1e3 / float(m['fps']):.1f} ms, mean {dt_ms.mean():.1f}, "
            f"p95 {np.percentile(dt_ms, 95):.1f}, max {dt_ms.max():.1f} ms; "
            f"{r.t_wall[-1]:.2f} s wall vs. {r.t[-1] - r.t[0]:.2f} s dataset",
        ]
    fig = plt.figure(figsize=A4_LANDSCAPE)
    fig.text(0.5, 0.93, "Sim2real episode replay", ha="center", fontsize=17, fontweight="bold")
    fig.text(
        0.5,
        0.895,
        "Recorded sim joint targets replayed open-loop on the real FR3 (no policy in the loop)",
        ha="center",
        fontsize=10,
        color="0.3",
    )
    fig.text(0.06, 0.85, "\n".join(lines), va="top", ha="left", fontsize=8.5, family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def page_bars(pdf: PdfPages, r: Replay) -> None:
    """Per-joint RMSE bars: position errors (top) and velocity (bottom)."""
    fig, (a0, a1) = plt.subplots(2, 1, figsize=A4_LANDSCAPE)
    x = np.arange(N_J)
    pos: list[tuple[str, np.ndarray, str]] = [
        ("real - target", np.rad2deg(r.q_meas - r.q_sent), C_REAL),
        ("sim - target", np.rad2deg(r.q_sim - r.q_sent), C_SIM),
        ("real - sim", np.rad2deg(r.q_meas - r.q_sim), C_GAP),
    ]
    if r.q_cmd is not None:
        pos.append(("real - clamped cmd", np.rad2deg(r.q_meas - r.q_cmd), C_CMD))
    vel: list[tuple[str, np.ndarray, str]] = [("real (RMS)", r.dq_meas, C_REAL)]
    if r.dq_sim is not None:
        vel = [("sim (RMS)", r.dq_sim, C_SIM), *vel, ("real - sim", r.dq_meas - r.dq_sim, C_GAP)]

    for ax, series, title, unit in (
        (a0, pos, "Joint position error (RMSE)", "deg"),
        (a1, vel, "Joint velocity (RMS) and velocity error (RMSE)", "rad/s"),
    ):
        w = 0.8 / len(series)
        for k, (name, v, c) in enumerate(series):
            bars = ax.bar(
                x + (k - (len(series) - 1) / 2) * w, _rmse(v), w, label=name, color=c, alpha=0.85
            )
            ax.bar_label(bars, fmt="%.2f", fontsize=6.5, padding=1)
        ax.set_xticks(x, JOINTS, fontsize=8)
        ax.set_ylabel(f"[{unit}]", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.margins(y=0.16)
        ax.grid(axis="y", alpha=0.25, lw=0.4)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8)
    _finish(fig, "Error summary per joint", pdf)


def page_positions(pdf: PdfPages, r: Replay) -> None:
    def draw(ax: Axes, j: int) -> None:
        ax.plot(r.t, r.q_sim[:, j], color=C_SIM, lw=1.1, label="sim")
        ax.plot(r.t, r.q_sent[:, j], color=C_TARGET, lw=0.8, ls="--", label="target")
        if r.q_cmd is not None:
            ax.plot(r.t, r.q_cmd[:, j], color=C_CMD, lw=0.8, ls=":", label="clamped cmd")
        ax.plot(r.t, r.q_meas[:, j], color=C_REAL, lw=1.0, alpha=0.85, label="real")

    _joint_pages(pdf, r, "Joint position — sim vs. target vs. real", "rad", draw)


def page_velocities(pdf: PdfPages, r: Replay) -> None:
    def draw(ax: Axes, j: int) -> None:
        if r.dq_sim is not None:
            ax.plot(
                r.t,
                r.dq_sim[:, j],
                color=C_SIM,
                lw=1.1,
                label=f"sim  RMS {_rmse(r.dq_sim[:, j]):.3f}",
            )
        ax.plot(
            r.t,
            r.dq_meas[:, j],
            color=C_REAL,
            lw=1.0,
            alpha=0.85,
            label=f"real  RMS {_rmse(r.dq_meas[:, j]):.3f}",
        )

    _joint_pages(pdf, r, "Joint velocity — sim vs. real", "rad/s", draw, zero_line=True)


def page_tracking(pdf: PdfPages, r: Replay) -> None:
    def draw(ax: Axes, j: int) -> None:
        series = [
            ("real - target", r.q_meas[:, j] - r.q_sent[:, j], C_REAL, "-"),
            ("sim - target", r.q_sim[:, j] - r.q_sent[:, j], C_SIM, "-"),
            ("real - sim", r.q_meas[:, j] - r.q_sim[:, j], C_GAP, "-"),
        ]
        if r.q_cmd is not None:
            series.append(("real - clamped cmd", r.q_meas[:, j] - r.q_cmd[:, j], C_CMD, ":"))
        for name, e, c, ls in series:
            e = np.rad2deg(e)
            ax.plot(r.t, e, color=c, lw=0.9, ls=ls, label=f"{name}  RMSE {_rmse(e):.2f}")

    _joint_pages(pdf, r, "Joint tracking error (measured - reference)", "deg", draw, zero_line=True)


def page_velocity_error(pdf: PdfPages, r: Replay) -> None:
    dq_sim = r.dq_sim
    assert dq_sim is not None

    def draw(ax: Axes, j: int) -> None:
        e = r.dq_meas[:, j] - dq_sim[:, j]
        ax.plot(r.t, e, color=C_GAP, lw=0.9, label=f"real - sim  RMSE {_rmse(e):.3f}")

    _joint_pages(pdf, r, "Joint velocity error — real - sim", "rad/s", draw, zero_line=True)


def page_timing(pdf: PdfPages, r: Replay) -> None:
    assert r.t_wall is not None
    dt_ms = np.diff(r.t_wall) * 1e3
    nominal = 1e3 / float(r.meta["fps"])
    fig, (a0, a1) = plt.subplots(
        1, 2, figsize=(A4_LANDSCAPE[0], 4.0), gridspec_kw={"width_ratios": [3, 1]}
    )
    a0.plot(np.arange(1, len(r.t_wall)), dt_ms, color="k", lw=0.8)
    a0.axhline(nominal, color=C_TARGET, ls="--", lw=1, label=f"nominal {nominal:.0f} ms")
    a0.set_xlabel("frame")
    a0.set_ylabel("env.step period [ms]")
    a0.grid(alpha=0.25, lw=0.4)
    a0.legend(fontsize=8)
    a1.hist(dt_ms, bins=40, color="0.4")
    a1.axvline(nominal, color=C_TARGET, ls="--", lw=1)
    a1.set_xlabel("[ms]")
    _finish(fig, "Replay loop timing (wall clock)", pdf)


def write_report(r: Replay, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        page_title(pdf, r)
        page_bars(pdf, r)
        page_positions(pdf, r)
        page_velocities(pdf, r)
        page_tracking(pdf, r)
        if r.dq_sim is not None:
            page_velocity_error(pdf, r)
        if r.t_wall is not None:
            page_timing(pdf, r)
        pdf.infodict()["Title"] = f"Sim2real episode replay {r.path.name}"


def newest_log() -> Path:
    dirs = [d for d in LOG_ROOT.iterdir() if (d / "replay_frames.csv").exists()]
    if not dirs:
        raise SystemExit(f"no replay logs under {LOG_ROOT}")
    return max(dirs, key=lambda d: d.name)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "log_dir", nargs="?", type=Path, help="outputs/replay_logs/<stamp> (default: newest)"
    )
    ap.add_argument(
        "-o",
        "--out",
        type=Path,
        default=None,
        help="output PDF (default: <log_dir>/replay_report.pdf)",
    )
    ap.add_argument(
        "--no-shift",
        action="store_true",
        help="compare real row i with sim row i (no 1-frame shift)",
    )
    args = ap.parse_args()

    path: Path = args.log_dir or newest_log()
    out: Path = args.out or path / "replay_report.pdf"
    write_report(load_replay(path, shift=0 if args.no_shift else 1), out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
