#!/usr/bin/env python3
"""End-to-end pipeline for ToyBlocks datagen experiments.

Pipeline:
  task-gen            Generate PDDL tasks              (task_gen/stack_three.py --train)
  env                 Build the env packages + reset states (generate_task_from_pddl.py; only
                      with --vecgen-problems-per-env 1, see below)
  execution           Run vecgen per problem group (scripts/vecgen/run.py)
  render              Render finished execution (opt-in): one --render-pass per look
  merge               Merge successful datasets        (scripts/datagen/merge_datasets.py)
  annotate            Annotate the merged dataset      (annotate_target_xy.py; needs cameras,
                      i.e. --render-pass or --vecgen-record-videos)

The execution stage runs the vecgen engine (scripts/vecgen/run.py):
one Isaac process per problem group plans with FF per env, executes and verifies the skills in
batch and records the LeRobot dataset (Parquet only unless --vecgen-record-videos) into
execution/<slug>/. The flow needs no TAMP checkout.

Every stage runs on this machine, one problem (group) per GPU slot (--local-gpus, default every
visible GPU, x --local-gpu-workers); each step sees a single GPU. Datasets land under
--output-root (default data/): <root>/datasets/unmerged/<exp>/ and
<root>/datasets/merged/train/<exp>/.

With --render-pass FLAGS.yaml[:N] each finished problem is rendered (scripts/render/render.py)
and the merge consumes the rendered episodes instead of the execution data. Repeat the flag for
more looks: each pass renders every episode (N copies each) into its own render/out/job_<pass>
directory and the merge takes them all. --render-pass is the only flag that turns the stage on.
Renders run on the same GPU slots: --render-schedule coupled (default) appends a problem's render
to its execution job, pipelined queues it as its own item the moment that execution finalizes.
The render stage is gated: it fails without its completion marker when a problem the execution
shipped is missing from any pass, unless --merge-allow-missing-problems.

Usage:
  python run_datagen_pipeline.py --experiment-id dec11_stack3
  python run_datagen_pipeline.py --experiment-id dec11_stack3 --interactive
  python run_datagen_pipeline.py --experiment-id dec11_stack3 --local-gpus 0 1
  python run_datagen_pipeline.py --experiment-id dec11_stack3 --resume
  python run_datagen_pipeline.py --experiment-id dec11_stack3 \\
      --task-gen-script "scripts/task_gen/stack_three.py --train --init-readable"
  python run_datagen_pipeline.py --experiment-id dec11_stack3 \\
      --vecgen-extra="--motion stock" --superset-extra="--robot-init-ee-tilt-max 0.3"
  python run_datagen_pipeline.py --experiment-id dec11_stack3 \\
      --render-pass src/toyblocks/domain_randomization/flags/render_flags_plain.yaml \\
      --render-extra="--extra_rgb 224 --extra_depth g12_224 --depth_gop 1000"

--extra_rgb 224 and --extra_depth rg8_55_224 are on by default and --render-extra overrides them.
--extra_rgb 224 writes videos/observation.images.<cam>_224/ (the HVLA training sidecar, Pillow
BILINEAR, byte-compatible with reencode_to_224_batch.py). --extra_depth g12_224 writes the depth
equivalent as lossless gray12le HEVC with a short per-camera GOP -- ~0.16x the bytes of the older
rg8_224 and far cheaper to read cold; both decode to identical depth values. Both emit ONE sidecar
per RENDERED camera, so --render-skip-cameras reduces their cost too.

The defaults are the Dec 11 2026 long-horizon stack-3 recipe: stack_three.py --train
(1000 problems, seed 6303), 32 reset states per problem, 40 problems per multi-problem env package
(scripts/vecgen/make_superset_env.py: 32 envs, 8 scene profiles, train_blocks_large, the wide
randomized robot init, reset states resampled until FF can solve them without the excluded
actions), and per package one run.py at 128 envs over every reset state once (1280 episodes),
32 planner pool slots, the medium profile, RL flip/rotate, b1 motion and the push / move / align
actions excluded. Group k (0-based) runs with seed --seed + k in both tools.

With --vecgen-problems-per-env G > 1 there is no env stage: each vecgen job builds one
multi-problem env package per G PDDLs (envs/problem_grp_<first slug>/: union of the blocks, the
others parked, --env-per-problem reset states per problem) and streams all of the group's
episodes through one process with --exec-num-envs envs, so the Isaac start-up and the episode
tail are paid once per group; data lands in execution/problem_grp_<first slug>/.
With G = 1 the env stage builds one package per problem (generate_task_from_pddl.py) and
execution runs one run.py per problem.

With --resume the pipeline continues an earlier run of the same experiment id:
completed stages (marked by <base>/.pipeline_state/<stage>.done) are skipped and
the first unfinished stage restarts from scratch with its partially written outputs deleted.
Unless task generation reruns, the env and execution stages keep the problems they finished and
redo only the rest; a stage in which a problem failed is left unfinished, so --resume retries it.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


def _read_template_env_cfg(domain_path: str) -> dict[str, str | None]:
    """Parse ``robot_id`` and ``scene_preset_id`` from the template env cfg.

    Reads the file textually (no isaaclab import needed) and returns a dict
    with keys ``robot_id`` and ``scene_preset_id`` (None if not found).
    """
    cfg_path = Path(domain_path) / "template" / "template_env_cfg.py"
    result: dict[str, str | None] = {"robot_id": None, "scene_preset_id": None}
    if not cfg_path.exists():
        log.warning("Template env cfg not found at %s", cfg_path)
        return result
    text = cfg_path.read_text()
    for key in result:
        m = re.search(rf'^\s*{key}\s*(?::\s*\w+)?\s*=\s*["\'](.+?)["\']', text, re.MULTILINE)
        if m:
            result[key] = m.group(1)
    return result


def run(cmd: list[str] | str, *, check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    """Run a command, logging it first."""
    cmd_str = cmd if isinstance(cmd, str) else " ".join(cmd)
    log.info("Running: %s", cmd_str)
    result = subprocess.run(cmd, check=check, **kwargs)
    return result


# Env-generation seed (the reset-state sampler's), fixed so reruns rebuild the same packages.
ENV_GEN_SEED = 0

#: Domain actions the Dec 11 2026 long-horizon recipe never plans with (no RL push / align data):
#: excluded from FF in run.py and, as --require-plan-without, from the reset-state solvability check.
DEFAULT_EXCLUDE_ACTIONS = (
    "push_to_right,push_next_to,move_to_side,move_to_center,"
    "push_align_front,push_align_back,push_align_left,push_align_right"
)


def list_pddls(tasks_dir: str) -> list[Path]:
    """Return the PDDL problems in *tasks_dir*, sorted by file name."""
    pddls = sorted(Path(tasks_dir).glob("*.pddl"))
    if not pddls:
        log.warning("No PDDL problems found in %s", tasks_dir)
    return pddls


def task_slug(pddl: Path) -> str:
    """Slug used for the per-problem output folders (matches ``task_slug_from_pddl_path``)."""
    return pddl.stem.replace("-", "_")


def local_env_argv(args: argparse.Namespace, pddl: Path, envs_dir: str) -> list[str]:
    """argv for one problem's env-generation job (scripts/generate_task_from_pddl.py).

    A module-level builder so the composed argv is testable without running the stage, like
    :func:`superset_env_argv` and :func:`vecgen_run_flags`.

    Spellings are UNDERSCORED here because the target is generate_task_from_pddl.py (tyro). Do
    NOT copy them to the multi-problem superset call: make_superset_env.py is argparse with
    hyphen-only names AND parse_known_args, so an underscore there is silently swallowed back to
    the default.
    """
    cmd = [
        sys.executable,
        "scripts/generate_task_from_pddl.py",
        "--pddl",
        str(pddl),
        "--domain_path",
        args.domain_path,
        "--output_dir",
        envs_dir,
        "--num_reset_states",
        str(args.env_per_problem),
        "--num_envs",
        str(args.num_envs),
        # Baked into the package at codegen time as MAX_NON_SIM_STATE_RANDOMIZATIONS, and used
        # as the SIZE of the block-size / table-height / friction draws.
        "--num_scene_profiles",
        str(args.num_scene_profiles),
        "--seed",
        str(ENV_GEN_SEED),
        "--headless",
    ]
    if args.usd_library:
        cmd += ["--usd_library", args.usd_library]
    if args.block_x_range:
        cmd += ["--block_x_range", args.block_x_range]
    if args.block_y_range:
        cmd += ["--block_y_range", args.block_y_range]
    if not args.fixed_robot_init:
        # generate_task_from_pddl.py samples position only (home orientation); the yaw / tilt /
        # z-max ranges exist in make_superset_env.py alone.
        cmd += [
            "--randomize_robot_init",
            "--robot_init_ee_x_range",
            *(str(v) for v in args.robot_init_ee_x_range),
            "--robot_init_ee_y_range",
            *(str(v) for v in args.robot_init_ee_y_range),
            "--robot_init_ee_z_min",
            str(args.robot_init_ee_z_min),
            "--robot_init_candidates",
            str(args.robot_init_candidates),
            "--robot_init_gripper_closed_prob",
            str(args.robot_init_gripper_closed_prob),
        ]
    return cmd


def robot_init_flags(args: argparse.Namespace) -> list[str]:
    """Robot-init options for make_superset_env.py (randomized unless --fixed-robot-init)."""
    if args.fixed_robot_init:
        return ["--fixed-robot-init"]
    return [
        "--robot-init-ee-x-range",
        *(str(v) for v in args.robot_init_ee_x_range),
        "--robot-init-ee-y-range",
        *(str(v) for v in args.robot_init_ee_y_range),
        "--robot-init-ee-z-min",
        str(args.robot_init_ee_z_min),
        "--robot-init-candidates",
        str(args.robot_init_candidates),
        "--robot-init-gripper-closed-prob",
        str(args.robot_init_gripper_closed_prob),
    ]


def derived_fact_flags(args: argparse.Namespace) -> list[str]:
    """Skill-feasibility options shared by run.py and make_superset_env.py.

    Both must agree: make_superset_env.py uses them for the derived facts of the
    --require-plan-without check, run.py for the facts it plans from.
    """
    flags = [
        "--flip-clearance",
        str(args.flip_clearance),
        "--rotate-clearance",
        str(args.rotate_clearance),
        "--push-path-clear-margin",
        str(args.push_path_clear_margin),
    ]
    if args.push_clear_margin is not None:
        flags += ["--push-clear-margin", str(args.push_clear_margin)]
    if args.push_no_detour:
        flags.append("--push-no-detour")
    return flags


def extra_tokens(chunks: list[str]) -> list[str]:
    """A pass-through flag's values (``--vecgen-extra`` / ``--superset-extra``), shlex-split."""
    return [tok for chunk in chunks for tok in shlex.split(chunk)]


def superset_env_argv(
    args: argparse.Namespace, members: list[Path], envs_dir: str, slug: str, seed: int
) -> list[str]:
    """argv building one multi-problem env package (scripts/vecgen/make_superset_env.py)."""
    cmd = [
        sys.executable,
        "scripts/vecgen/make_superset_env.py",
        "--pddls",
        *(str(m) for m in members),
        "--out-dir",
        envs_dir,
        "--name",
        slug,
        "--domain-path",
        args.domain_path,
        "--num-reset-states",
        str(args.env_per_problem),
        "--num-envs",
        str(args.num_envs),
        "--num-scene-profiles",
        str(args.num_scene_profiles),
        "--seed",
        str(seed),
        "--plan-resamples",
        str(args.plan_resamples),
        "--headless",
    ]
    if args.usd_library:
        cmd += ["--usd-library", args.usd_library]
    cmd += robot_init_flags(args)
    if args.require_plan_without:
        cmd += ["--require-plan-without", args.require_plan_without]
    cmd += derived_fact_flags(args)
    # Last, so a superset-extra option overrides the pipeline's (argparse is last-wins).
    return cmd + extra_tokens(args.superset_extra)


def vecgen_run_flags(args: argparse.Namespace, seed: int) -> list[str]:
    """scripts/vecgen/run.py options shared by the grouped and the per-problem execution jobs."""
    flags = [
        "--num-envs",
        str(args.exec_num_envs),
        "--pool-slots",
        str(args.vecgen_pool_slots),
        "--seed",
        str(seed),
        "--profile",
        args.vecgen_profile,
        "--rl-skills",
        args.vecgen_rl_skills,
        "--mark-complete",
        "--headless",
    ]
    if args.vecgen_exclude_actions:
        flags += ["--exclude-actions", args.vecgen_exclude_actions]
    if args.vecgen_reset_states_once:
        flags.append("--reset-states-once")
    flags += derived_fact_flags(args)
    if args.vecgen_record_videos:
        flags += ["--record-videos", "--enable_cameras"]
    # Last, so a vecgen-extra option overrides the pipeline's (argparse is last-wins).
    return flags + extra_tokens(args.vecgen_extra)


# ── Rendering ──────────────────────────────────────────────────────
# A render reads a frozen directory of symlinks to finished problem dirs (render/src/...), never
# execution/ itself: it fingerprints its whole source and indexes episodes into it, while sibling
# jobs may still be writing there. Every pass (--render-pass FLAGS.yaml[:N]) writes its own
# render/out/job_<pass> directory, so merge's job_* glob takes them all. The per-problem output
# dir name is the DR salt.
RENDER_SPLITS = ("blocks_success", "blocks_failure")
REPO_ROOT = Path(__file__).resolve().parents[2]
#: Run by absolute path with -u, never -m or imported: it sibling-imports from its own directory.
RENDER_SCRIPT = REPO_ROOT / "scripts" / "render" / "render.py"
#: render.py prints "all jobs done" and then can hang in Isaac teardown, so every render goes
#: through this wrapper, which keys completion on the marker and SIGKILLs the group.
RUN_LOCAL_RENDER = REPO_ROOT / "scripts" / "render" / "run_local_render.py"
#: The shipped looks; --render-pass also takes a bare file name from here.
FLAGS_DIR = REPO_ROOT / "src" / "toyblocks" / "domain_randomization" / "flags"
#: The video sidecars and GOPs every pass gets; --render-extra overrides them.
RENDER_SIDECARS = ("--extra_rgb", "224", "--extra_depth", "rg8_55_224",
                   "--extra_rgb_GOP", "2", "--rgb_GOP", "2")
#: Envs per render wave when --render-num-envs is not given.
LOCAL_RENDER_NUM_ENVS = 8
#: Marks a render item in the shared slot pool, so the completion callback can tell "an
#: execution finished, queue its render" from "a render finished".
RENDER_ITEM_PREFIX = "render:"
#: What the MERGE will do with a problem, which is not what the renderer says about it.
RENDER_SHIPPED, RENDER_UNRENDERABLE, RENDER_ABSENT = "shipped", "unrenderable", "absent"
#: ``problem_x__s001`` is a preemption shard of ``problem_x``, not a problem of its own.
SHARD_SUFFIX = re.compile(r"__s\d{3}$")


def render_source_candidates(execution_dir: Path, slug: str) -> list[Path]:
    """A slug's execution dirs: itself, ``problem_grp_<slug>`` and their ``__sNNN`` shards.

    The renderer resolves a shard's env from the base problem. With ``--vecgen-problems-per-env``
    > 1 a group's data lands in ``problem_grp_<first slug>``.
    """
    names = (slug, f"problem_grp_{slug}")
    return [execution_dir / n for n in names] + [
        shard for n in names for shard in sorted(execution_dir.glob(f"{n}__s[0-9][0-9][0-9]"))
    ]


def render_owed_problems(
    execution_dir: Path, slugs: Iterable[str], exclude: set[str] | None = None
) -> list[str]:
    """Problem dir names a render of *slugs* covers: finalized, ``problem_*``, not excluded.

    The render planner only enumerates ``problem_*`` dirs holding a
    ``blocks_success``/``blocks_failure`` dataset.
    """
    owed: list[str] = []
    for slug in slugs:
        for src in render_source_candidates(execution_dir, slug):
            if src.name in owed or (exclude and src.name in exclude):
                continue
            if not any((src / split / "meta" / "info.json").exists() for split in RENDER_SPLITS):
                continue
            if not src.name.startswith("problem_"):
                log.warning("Render: skipping %s (the renderer only picks up problem_* dirs)", src)
                continue
            owed.append(src.name)
    return owed


def stage_render_source(
    execution_dir: Path, staging_dir: Path, slugs: list[str], exclude: set[str] | None = None
) -> list[str]:
    """Symlink the finalized problem dirs for *slugs* into *staging_dir*; returns the names.

    Directory names in *exclude* are left out. Targets are absolute (a relative one resolves
    against the link's own directory), and a link left by an older run pointing elsewhere is
    re-pointed.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    linked = render_owed_problems(execution_dir, slugs, exclude)
    for name in linked:
        link = staging_dir / name
        target = str((execution_dir / name).resolve())
        if link.is_symlink() and os.readlink(link) != target:
            link.unlink()
        if not link.is_symlink():
            os.symlink(target, link)
    return linked


def base_problem_slugs(slugs: Iterable[str]) -> list[str]:
    """Collapse ``<slug>__sNNN`` preemption shards onto their base slug, order preserved.

    ``stage_render_source`` already pulls a slug's shard siblings into that slug's staging dir,
    so feeding it both ``problem_x`` and ``problem_x__s001`` would render the shard twice into
    one output dir, and ``render.py --resume`` rmtree()s the one that has not finalized yet.
    """
    out: list[str] = []
    seen: set[str] = set()
    for slug in slugs:
        base = SHARD_SUFFIX.sub("", slug)
        if base not in seen:
            seen.add(base)
            out.append(base)
    return out


def local_render_num_envs(args: argparse.Namespace) -> int:
    """Envs per render wave: --render-num-envs, else LOCAL_RENDER_NUM_ENVS."""
    return args.render_num_envs if args.render_num_envs is not None else LOCAL_RENDER_NUM_ENVS


def local_render_argv(args: argparse.Namespace, src_dir: Path, out_dir: Path, envs_dir: str, *,
                      flags_path: Path, renders_per_episode: int) -> list[str]:
    """The render.py command for ONE PASS of one problem.

    These differ from render.py's own defaults and change the pixels when omitted:
    --camera_base scene (default "data"), --rtx_warmup_frames 16 (default 1) and --num_envs, a
    floor (plan_block_sizes skips a problem unless it covers every block-size slot of the env
    package). --env_spacing 60 is kept for argv parity with release; Isaac 6 stacks the envs at
    0 m regardless and records env_spacing_built.

    The sidecars (RENDER_SIDECARS) come before ``--render-extra``, which can override them
    (render.py is last-wins), and the pass identity (--flags, -N) comes after it, so a shared
    extra can never rewrite one pass into another.
    """
    argv = [
        sys.executable, "-u", str(RENDER_SCRIPT),
        str(src_dir),
        "--output", str(out_dir),
        "--envs_dir", envs_dir,
        "-N", str(renders_per_episode),
        "--num_envs", str(local_render_num_envs(args)),
        "--skip_initial_step",
        "--resume",
        "--rtx_warmup_frames", "16",
        "--depth_codec", "hevc",
        "--depth_format", "12bit",
        "--depth_gop", "1000",
        "--dr_seeding", "hash",
        "--camera_base", "scene",
    ]
    argv += ["--flags", str(flags_path.resolve())]
    # one flag with every camera: render.py's nargs="*" store makes a repeated flag overwrite
    if args.render_skip_cameras:
        argv += ["--skip_cameras", *args.render_skip_cameras]
    # never leave --skip_cameras last before the extra: nargs="*" would absorb a stray token
    argv += ["--env_spacing", "60"]
    if args.render_skip_failure_episodes:
        argv.append("--skip_failure_episodes")
    if args.render_fail_on_video_defects:
        argv.append("--fail_on_video_defects")
    argv += list(RENDER_SIDECARS)
    argv += render_extra_tokens(args)
    argv += ["--flags", str(flags_path.resolve()), "-N", str(renders_per_episode)]
    return argv


#: Flags --render-extra must not set: each breaks the pipeline's own accounting (--output steers a
#: problem out of its render/out/job_* dir; the episode selectors make the rendered set disagree
#: with what the sweep and the gate expect). Dropped with a warning.
RENDER_EXTRA_DENIED = ("--output", "--envs_dir", "--episodes_file", "--episode_offset",
                       "--max_episodes")


def render_extra_tokens(args: argparse.Namespace) -> list[str]:
    """--render-extra, shlex-split, for the render.py argv (denied options dropped).

    ``--camera_base data`` is dropped too: the execution stage records no
    observation.camera_pose.*, so there is no recorded pose to base on.
    """
    if not getattr(args, "render_extra", None):
        return []
    out: list[str] = []
    for chunk in args.render_extra:
        toks = shlex.split(chunk)
        i = 0
        while i < len(toks):
            tok = toks[i]
            name = tok.split("=", 1)[0]
            if name == "--camera_base":
                val = tok.split("=", 1)[1] if "=" in tok else (
                    toks[i + 1] if i + 1 < len(toks) else "")
                if val == "data":
                    log.warning(
                        "Render: ignoring --camera_base data from --render-extra; the execution "
                        "stage records no camera pose, so --camera_base scene is used"
                    )
                    i += 1 if "=" in tok else 2
                    continue
            if name in RENDER_EXTRA_DENIED:
                log.warning(
                    "Render: ignoring %s from --render-extra; the pipeline owns it "
                    "(a different value silently breaks merge or the episode accounting)", name,
                )
                i += 1 if "=" in tok else 2
                continue
            out.append(tok)
            i += 1
    return out


def render_job_name(flags: str | Path) -> str:
    """Output directory for one pass, named after its flags YAML (``job_<stem>``)."""
    stem = Path(flags).stem
    for prefix in ("render_flags_", "rerender_flags_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
    return f"job_{stem}"


def parse_render_pass(spec: str) -> tuple[str, int]:
    """``FLAGS.yaml`` or ``FLAGS.yaml:N`` -> (path, copies per source episode); N must be >= 1."""
    path, sep, count = spec.rpartition(":")
    if sep and re.fullmatch(r"-?\d+", count):
        if int(count) < 1:
            raise ValueError(f"{spec}: N (copies per source episode) must be at least 1")
        return path, int(count)
    return spec, 1


def _render_pass_arg(spec: str) -> str:
    """argparse type for --render-pass: validates the ':N' suffix, keeps the string."""
    try:
        parse_render_pass(spec)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return spec


def _shipped_flags(flags: str) -> str:
    """A bare file name that is not a file here names one of the looks in FLAGS_DIR."""
    if "/" not in flags and not Path(flags).is_file() and (FLAGS_DIR / flags).is_file():
        return str(FLAGS_DIR / flags)
    return flags


def resolve_render_passes(args: argparse.Namespace) -> list[tuple[str, int]]:
    """Every pass this run should produce, as (flags YAML, copies per source episode).

    ``--render-pass`` is the only source, in the order given; a second pass that would write the
    same job directory is dropped (it would render nothing and exit 0).
    """
    passes = [parse_render_pass(s) for s in (getattr(args, "render_pass", None) or [])]
    passes = [(_shipped_flags(flags), copies) for flags, copies in passes]
    seen: dict[str, str] = {}
    unique: list[tuple[str, int]] = []
    for flags, copies in passes:
        name = render_job_name(flags)
        if name in seen:
            log.warning("Render: %s and %s would both write to %s; keeping the first",
                        seen[name], flags, name)
            continue
        seen[name] = flags
        unique.append((flags, copies))
    return unique


def local_render_passes(args: argparse.Namespace, base: str) -> list[tuple[str, dict[str, Any]]]:
    """The render passes one problem needs: [(job_dir_name, argv_kwargs), ...].

    Each pass is a SEPARATE render.py invocation into its own sibling job dir: one process
    applies one flags dict before the sim is built, and the per-wave levers are scene-global.
    """
    return [
        (render_job_name(flags), {"flags_path": Path(flags), "renders_per_episode": copies})
        for flags, copies in resolve_render_passes(args)
    ]


def local_render_steps(args: argparse.Namespace, base: str, envs_dir: str, slug: str,
                       source_dir: Path | None = None) -> list[str]:
    """Shell steps that stage *slug* and render every pass, appended to its execution job.

    *source_dir* is the problem's recorded dataset dir (default ``<base>/execution/<slug>``; the
    play pipeline passes ``<base>/play/<slug>``). Staging is a one-entry directory of symlinks
    because render.py enumerates the ``problem_*`` CHILDREN of the path it is given.
    """
    src_root = Path(base) / "render" / "src" / slug
    passes = local_render_passes(args, base)
    out_dirs = [Path(base) / "render" / "out" / job for job, _ in passes]
    link = src_root / slug
    return [
        shlex.join(["mkdir", "-p", str(src_root), *(str(d) for d in out_dirs)]),
        shlex.join(["ln", "-sfn", str(source_dir or Path(base) / "execution" / slug), str(link)]),
        # through the hang guard, never render.py directly (it can hang in Isaac teardown)
        *(shlex.join([
            sys.executable, "-u", str(RUN_LOCAL_RENDER),
            "--stall-timeout", str(args.render_stall_timeout), "--",
            *local_render_argv(args, src_root, d, envs_dir, **kw),
        ]) for d, (_job, kw) in zip(out_dirs, passes)),
    ]


def render_problem_complete(out_dir: Path, problem: str) -> bool:
    """True iff the renderer finalized *problem* in *out_dir* (render_params ``completed``)."""
    for split in RENDER_SPLITS:
        rp = out_dir / problem / split / "meta" / "render_params.json"
        if not rp.exists():
            continue
        try:
            with open(rp) as f:
                if json.load(f).get("completed") is True:
                    return True
        except (OSError, ValueError):
            return False
    return False


def local_render_state(out_dir: Path, problem: str) -> str:
    """Classify *problem* in *out_dir* the way merge sees it, not the way the renderer reports it.

    ``completed`` in render_params means TERMINAL, not HAS DATA: render.py finalizes a problem
    with ``episodes_recorded: 0`` and an ``empty_reason`` (bad block size, every source parquet
    unreadable) and no ``info.json``, which merge skips. Three states:
      SHIPPED       blocks_success/meta/info.json exists;
      UNRENDERABLE  finalized empty, or failure-only (merge reads blocks_success only): permanent;
      ABSENT        anything else, which a re-run can still fix.
    """
    completed: dict[str, Any] | None = None
    completed_split: str | None = None
    for split in RENDER_SPLITS:
        rp = out_dir / problem / split / "meta" / "render_params.json"
        if not rp.exists():
            continue
        try:
            with open(rp) as f:
                params = json.load(f)
        except (OSError, ValueError):
            return RENDER_ABSENT
        if params.get("completed") is True:
            completed = params
            completed_split = split
            break
    if completed is None:
        return RENDER_ABSENT
    if (out_dir / problem / "blocks_success" / "meta" / "info.json").exists():
        return RENDER_SHIPPED
    if completed.get("empty_reason") or completed.get("episodes_recorded") == 0:
        return RENDER_UNRENDERABLE
    if completed_split != "blocks_success":
        return RENDER_UNRENDERABLE
    return RENDER_ABSENT


def worst_render_state(states: Iterable[str]) -> str:
    """ABSENT beats UNRENDERABLE beats SHIPPED (a problem owes every pass)."""
    states = list(states)
    for worst in (RENDER_ABSENT, RENDER_UNRENDERABLE):
        if worst in states:
            return worst
    return RENDER_SHIPPED


def merge_shipped_problems(base_dir: Path) -> list[str]:
    """Problem names a merge of *base_dir* would actually ship, via merge's OWN discovery.

    A ``problem_*`` glob is not enough: the execution stage mkdirs each output dir before its job
    runs, so a crashed execution leaves an empty dir the merge never reads.
    """
    if not base_dir.is_dir():
        return []
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from toyblocks.vecgen.recording.merge import (  # noqa: PLC0415
        get_dataset_paths,
        problem_name_from_dataset_path,
    )

    return [problem_name_from_dataset_path(p) for p in get_dataset_paths(base_dir)]


def render_gate(
    shipped: list[str],
    unrenderable: list[str],
    absent: list[str],
    expected: set[str],
    *,
    allow_missing: bool,
    execution_dir: str,
) -> bool:
    """Log the render outcome; False when the render stage must NOT be marked complete.

    Only a problem the merge would have shipped from execution/ (*expected*) can be lost by
    merging render/out instead, so only those fail the run. Once the stage is complete merge reads
    only render/out/job_*, so a missing problem would silently leave the dataset. A problem of
    *expected* that is neither shipped nor unrenderable is lost even when no report listed it.
    """
    lost = sorted(set(expected) - set(shipped) - set(unrenderable))
    no_loss = [d for d in absent if d not in expected]
    log.info("Render: %d problem(s) rendered, %d unrenderable, %d missing",
             len(shipped), len(unrenderable), len(lost))
    if unrenderable:
        log.warning("Render: %d problem(s) can never render (empty source, failure-only or block "
                    "size not in the size table) and carry no episodes: %s",
                    len(unrenderable), " ".join(unrenderable[:20]))
    if no_loss:
        log.info("Render: %d problem dir(s) had nothing the merge would ship; ignoring: %s",
                 len(no_loss), " ".join(no_loss[:20]))
    if not shipped:
        if not expected:
            log.error("Render: %s holds no finalized blocks_success dataset, so there is nothing "
                      "to render or merge; check the execution stage", execution_dir)
        else:
            log.error("Render: nothing was rendered, though %d problem(s) executed. Re-run "
                      "(--resume) to render them; to merge the un-rendered execution tree on "
                      "purpose, re-run without --render-pass", len(expected))
        return False
    if lost:
        log.error("Render: %d of %d problem(s) have a finalized execution dataset but are missing "
                  "from at least one pass, and would be MISSING from the merge: %s",
                  len(lost), len(expected), " ".join(lost[:20]))
        if not allow_missing:
            log.error("Render: refusing to mark the stage complete; re-run (--resume) to finish "
                      "them, or pass --merge-allow-missing-problems to merge what rendered")
            return False
        log.warning("Render: --merge-allow-missing-problems is set, merging %d problem(s) and "
                    "dropping %d", len(shipped), len(lost))
    return True


def render_merge_inputs(
    render_roots: Iterable[Path], owed_passes: set[str]
) -> tuple[list[str], set[str], list[str]]:
    """(merge input dirs, owed passes with no output, job dirs no owed pass produced).

    Inputs are every ``out/job_*`` under *render_roots*. With no owed passes (merge-only or
    resumed run) nothing is stale.
    """
    inputs = sorted(
        {str(d) for root in render_roots for d in (root / "out").glob("job_*") if d.is_dir()}
    )
    present = {Path(d).name for d in inputs}
    stale = sorted(name for name in present if owed_passes and name not in owed_passes)
    return inputs, owed_passes - present, stale


class JobFeed:
    """A job list :func:`run_local_stage` may keep pulling from while the stage is running.

    Render items (``first=True``) are served BEFORE queued execution items, so at one slot at most
    one un-rendered execution dataset sits on disk at a time; at two slots the render takes the
    free slot while the next execution keeps running.
    """

    _RENDER, _EXECUTION, _SENTINEL = 0, 1, 2

    def __init__(self, jobs: Iterable[tuple[str, Any]] = ()) -> None:
        self._q: queue.PriorityQueue[tuple[int, int, Any, Any]] = queue.PriorityQueue()
        self._lock = threading.Lock()
        self._seq = 0
        self._total = 0
        self._closed = False
        for name, build in jobs:
            self.add(name, build)

    def add(
        self,
        name: str,
        build: list[str] | Callable[[int], list[str]],
        *,
        first: bool = False,
    ) -> bool:
        """Queue one job. ``first`` puts it ahead of every execution item still waiting."""
        with self._lock:
            if self._closed:
                # the caller counted it as pending; a silent drop would hang the feeder
                log.error("JobFeed: %s was added after close and will not run", name)
                return False
            self._seq += 1
            self._total += 1
            prio = (self._RENDER if first else self._EXECUTION, self._seq)
        self._q.put((*prio, name, build))
        return True

    def close(self) -> None:
        """Stop the feed once everything already queued has been handed out."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._seq += 1
            seq = self._seq
        self._q.put((self._SENTINEL, seq, None, None))

    @property
    def total(self) -> int:
        with self._lock:
            return self._total

    def __iter__(self) -> Iterator[tuple[str, Any]]:
        """Yield jobs until the feed is closed and drained. Safe for several consumers.

        The sentinel is put back before returning, so every worker sees it and stops.
        """
        while True:
            item = self._q.get()
            if item[0] == self._SENTINEL:
                self._q.put(item)
                return
            yield item[2], item[3]


class LocalRenderScheduler:
    """Queues each problem's render the moment its execution finalizes (--render-schedule pipelined).

    The coupled schedule appends the render to the execution job's own shell chain instead; this
    pipelined mode makes the render an independent item in the SAME slot pool. ``_seen`` makes
    dispatch exactly-once per problem: two renders on one output dir would let
    ``render.py --resume`` rmtree() a live writer's output. The final sweep (both schedules)
    renders whatever the execution stage did not hand over.
    """

    def __init__(
        self,
        args: argparse.Namespace,
        envs_dir: str,
        execution_dir: Path,
        render_dir: Path,
    ) -> None:
        self._args = args
        self._envs_dir = envs_dir
        self._execution = execution_dir
        self._src_root = render_dir / "src"
        self._passes = local_render_passes(args, str(render_dir.parent))
        self._out_dirs = [render_dir / "out" / job for job, _ in self._passes]
        #: The first pass's output dir.
        self.out_dir = self._out_dirs[0]
        self.feed = JobFeed()
        self._lock = threading.Lock()
        self._pending = 0              # queued-or-running items that still owe an on_done
        self._seen: set[str] = set()   # slugs already dealt with (queued, or already rendered)
        self._staged: list[str] = []   # staged problem dir names == render.py output names
        self._skipped: list[str] = []  # deliberately not rendered; still must be REPORTED

    def render_cmd(self, slug: str) -> list[str]:
        """One problem's command: the hang guard wrapping every pass (the seam tests override)."""
        one = [[
            sys.executable, "-u", str(RUN_LOCAL_RENDER),
            "--stall-timeout", str(self._args.render_stall_timeout), "--",
            *local_render_argv(self._args, self._src_root / slug, d, self._envs_dir, **kw),
        ] for d, (_job, kw) in zip(self._out_dirs, self._passes)]
        if len(one) == 1:
            return one[0]
        # every pass as ONE item: a problem is finished only when all of them have landed
        return ["bash", "-c", " && ".join(shlex.join(c) for c in one)]

    def _enqueue(self, slug: str, *, first: bool) -> bool:
        """Stage and queue *slug*. The caller holds the lock. False if there is nothing to do."""
        if slug in self._seen:
            return False
        self._seen.add(slug)
        try:
            linked = stage_render_source(self._execution, self._src_root / slug, [slug])
        except Exception:
            # _seen keeps it from being retried, so report() must still list it
            self._skipped.append(slug)
            raise
        if not linked:
            log.warning("Render: %s has no finalized dataset; not rendering", slug)
            self._skipped.append(slug)
            return False
        self._staged += linked
        if all(self._state_of(d) != RENDER_ABSENT for d in linked):
            log.info("Render: %s is already rendered; skipping", slug)
            return False
        self._pending += 1
        self.feed.add(f"{RENDER_ITEM_PREFIX}{slug}", self.render_cmd(slug), first=first)
        return True

    def arm(self, exec_jobs: list[tuple[str, Any]], slugs: list[str]) -> JobFeed:
        """Load the execution items, plus renders for problems an EARLIER run executed."""
        with self._lock:
            for name, build in exec_jobs:
                self._pending += 1
                self.feed.add(name, build)
            running = {name for name, _ in exec_jobs}
            # skipped on .execution_complete, they would otherwise never be rendered
            for slug in slugs:
                if slug not in running and (self._execution / slug).is_dir():
                    self._enqueue(slug, first=False)
            if self._pending == 0:
                self.feed.close()
        return self.feed

    def on_done(self, name: str, ok: bool) -> None:
        """``run_local_stage`` worker-thread callback. Enqueues only; never renders inline."""
        try:
            with self._lock:
                if not name.startswith(RENDER_ITEM_PREFIX):
                    if ok:
                        self._enqueue(name, first=True)
                    else:
                        # not rendered on purpose, but reported, so the gate sees it
                        log.warning("Render: execution of %s failed; not rendering it", name)
                        self._seen.add(name)
                        self._skipped.append(name)
                self._pending -= 1
                drained = self._pending == 0
        except Exception:
            log.exception("Render: scheduling failed after %s", name)
            with self._lock:
                self._pending -= 1
                drained = self._pending == 0
        if drained:
            self.feed.close()

    def sweep(self, slugs: list[str], slots: list[str | None], log_dir: Path) -> None:
        """Render anything the execution stage did not hand over (resume, or exec disabled)."""
        self.feed = JobFeed()
        with self._lock:
            self._pending = 0
            for slug in base_problem_slugs(slugs):
                # the base dir may be missing when only a shard (problem_x__s001) was written
                if (self._execution / slug).is_dir() or any(
                    self._execution.glob(f"{slug}__s[0-9][0-9][0-9]")
                ):
                    try:
                        self._enqueue(slug, first=False)
                    except OSError:
                        log.exception("Render: could not stage %s", slug)
                        self._skipped.append(slug)
            if self._pending == 0:
                self.feed.close()
                return
        run_local_stage("Render", self.feed, slots, log_dir, on_done=self.on_done)

    def _state_of(self, problem: str) -> str:
        """Worst state across every pass this run owes for *problem*."""
        return worst_render_state(local_render_state(d, problem) for d in self._out_dirs)

    def report(self) -> tuple[list[str], list[str], list[str]]:
        """(shipped, unrenderable, absent) over every problem this scheduler saw.

        Shards are reported individually. `absent` includes problems deliberately skipped (failed
        execution, no finalized dataset): to the merge both mean missing episodes.
        """
        staged = list(dict.fromkeys(self._staged))
        state = {d: self._state_of(d) for d in staged}
        shipped = [d for d in staged if state[d] == RENDER_SHIPPED]
        unrenderable = [d for d in staged if state[d] == RENDER_UNRENDERABLE]
        absent = [d for d in staged if state[d] == RENDER_ABSENT]
        absent += [d for d in dict.fromkeys(self._skipped) if d not in state]
        return shipped, unrenderable, absent


def detect_local_gpus() -> list[str]:
    """GPU ids usable by this process, honouring an existing CUDA_VISIBLE_DEVICES."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return [tok.strip() for tok in visible.split(",") if tok.strip()]
    try:
        listing = subprocess.run(
            ["nvidia-smi", "--list-gpus"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        log.warning("Could not query GPUs via nvidia-smi; running one problem at a time")
        return []
    return [str(i) for i, line in enumerate(listing.splitlines()) if line.strip()]


def run_local_stage(
    label: str,
    jobs: list[tuple[str, list[str] | Callable[[int], list[str]]]] | JobFeed,
    slots: list[str | None],
    log_dir: Path,
    *,
    on_done: Callable[[str, bool], None] | None = None,
) -> list[str]:
    """Run per-problem jobs across GPU slots, continuing past failures.

    Every slot owns one ``CUDA_VISIBLE_DEVICES`` value, so ``len(slots)`` problems
    run at a time. A job is a command, or a ``build_cmd(slot)`` callable for jobs
    that bind a port and need one their concurrent neighbours are not using.
    Output is streamed when there is a single slot or job and written per problem under
    *log_dir* otherwise, since concurrent Isaac Sim logs are unreadable interleaved.

    A single failing problem does not stop the stage; the failure count is reported at the
    end, and the names of the failed jobs are returned.

    *jobs* may be a :class:`JobFeed`, in which case the stage runs until the feed is closed and
    every job it yielded has finished. ``on_done(name, ok)`` is called on the worker thread once a
    job has finished and its slot is free again; it must only ENQUEUE (never run anything or wait
    for a slot). A callback that raises is logged, not propagated.
    """
    if not isinstance(jobs, JobFeed) and not jobs:
        log.warning("%s: nothing to run", label)
        return []

    # a feed's length is unknown up front, so any feed with >1 slot counts as parallel
    parallel = len(slots) > 1 and (isinstance(jobs, JobFeed) or len(jobs) > 1)
    if parallel:
        log_dir.mkdir(parents=True, exist_ok=True)
    available = [str(s) for s in slots if s is not None]
    log.info(
        "%s: %s problem(s) on %s%s",
        label,
        f"{jobs.total}+" if isinstance(jobs, JobFeed) else len(jobs),
        f"GPUs [{', '.join(available)}]" if available else "default GPU",
        f"; logs in {log_dir}" if parallel else "",
    )

    failed: list[str] = []
    failed_lock = threading.Lock()
    index_lock = threading.Lock()
    next_index = 0

    def run_job(slot: int, name: str, build: list[str] | Callable[[int], list[str]]) -> None:
        nonlocal next_index
        with index_lock:
            next_index += 1
            index = next_index
        gpu_id = slots[slot]
        # Bound before the try: build(slot) or open() raising would otherwise leave the exit
        # status unbound and abort the whole stage -- the opposite of this function's
        # continue-past-failures contract.
        rc = 1
        try:
            cmd = build(slot) if callable(build) else build
            env = os.environ.copy()
            if gpu_id is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu_id
            if parallel:
                # NOTE: these three are NOT read by the installed Isaac Sim. They are kept because
                # they cost nothing and other Kit builds do read them, but they must NOT be treated
                # as isolation: concurrent slots still share ~/.cache/ov, ~/.local/share/ov and
                # ~/.nvidia-omniverse.
                env["KIT_CACHE_ROOT"] = f"/tmp/kit-cache-{slot}"
                env["KIT_LOG_DIR"] = f"/tmp/kit-logs-{slot}"
                env["OMNI_USER_CONFIG_DIR"] = f"/tmp/omni-config-{slot}"
                # This one IS read (_video_encoder.resolve_encode_threads). Without it each
                # Isaac process sizes its encode pool from the whole CPU set, so N concurrent
                # slots spin N x ncpu encoder threads over the same cores.
                try:
                    _ncpu = len(os.sched_getaffinity(0))
                except (AttributeError, OSError):
                    _ncpu = os.cpu_count() or 8
                env.setdefault("TMP3_ENCODER_THREADS", str(max(1, _ncpu // len(slots))))
            total = jobs.total if isinstance(jobs, JobFeed) else len(jobs)
            log.info("[%d/%d] %s: %s on GPU %s", index, total, label, name, gpu_id or "default")
            log.info("[sched] %s start %s slot=%d t=%.3f", label, name, slot, time.time())
            if parallel:
                with open(log_dir / f"{name}.log", "w") as log_file:
                    result = run(
                        cmd, check=False, env=env, stdout=log_file, stderr=subprocess.STDOUT
                    )
            else:
                result = run(cmd, check=False, env=env)
            rc = result.returncode
        except Exception:
            log.exception("FAILED %s: %s (the job raised before it could run)", label, name)

        log.info("[sched] %s end %s slot=%d rc=%d t=%.3f", label, name, slot, rc, time.time())
        if rc != 0:
            detail = f" (see {log_dir / f'{name}.log'})" if parallel else ""
            log.warning("FAILED %s: %s%s", label, name, detail)
            with failed_lock:
                failed.append(name)
        if on_done is not None:
            try:
                on_done(name, rc == 0)
            except Exception:
                log.exception("%s: completion callback raised for %s", label, name)

    feed = jobs if isinstance(jobs, JobFeed) else JobFeed(jobs)
    if not isinstance(jobs, JobFeed):
        feed.close()

    def worker(slot: int) -> None:
        """One slot, pulling the next job only when it is free: eager submission would drain the
        feed into the pool's FIFO and lose the render-first priority."""
        for name, build in feed:
            run_job(slot, name, build)

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futures: list[Future[None]] = [pool.submit(worker, i) for i in range(len(slots))]
        for future in futures:
            future.result()

    total = feed.total
    if failed:
        log.warning(
            "%s: %d/%d problem(s) failed: %s", label, len(failed), total, " ".join(failed)
        )
    else:
        log.info("%s: all %d problem(s) succeeded", label, total)
    return failed


STEPS = [
    ("task_gen", "Generate PDDL tasks"),
    ("env", "Generate env packages + reset states"),
    ("exec", "Run vecgen execution"),
    ("render", "Render finished execution (one --render-pass per look)"),
    ("merge", "Merge successful datasets (rendered if render ran)"),
    ("annotate", "Annotate merged dataset (target xy)"),
]

# --resume bookkeeping: a stage that finished writes a marker here, and anything
# without a marker is considered partial, so its outputs are wiped before rerun.
STAGE_STATE_DIR = ".pipeline_state"


def stage_marker(base: str, stage: str) -> Path:
    return Path(base) / STAGE_STATE_DIR / f"{stage}.done"


def mark_stage_complete(base: str, stage: str) -> None:
    marker = stage_marker(base, stage)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps({"stage": stage, "completed_at": datetime.now().isoformat()}, indent=2)
    )
    log.info("Stage '%s' complete (marker: %s)", stage, marker)


def finish_stage(base: str, stage: str, failed: list[str]) -> None:
    """Mark *stage* complete, unless problems failed: then it stays open for --resume."""
    if failed:
        log.warning(
            "Stage '%s' left open: %d problem(s) failed (%s); re-run with --resume to redo them",
            stage, len(failed), " ".join(failed),
        )
        return
    mark_stage_complete(base, stage)


def unfinished_problem_dirs(root: str, marker: str) -> list[Path]:
    """Dirs under *root* whose problem has no *marker* yet; a ``__sNNN`` shard goes with its base.

    A resumed env or exec stage deletes only these: its loop skips the finished problems.
    """
    top = Path(root)
    if not top.is_dir():
        return []
    return [
        d for d in sorted(top.iterdir())
        if d.is_dir() and not (top / SHARD_SUFFIX.sub("", d.name) / marker).exists()
    ]


def _rmtree_retry(target: Path, retries: int = 5, delay: float = 2.0) -> None:
    """rmtree with retries to handle network-filesystem metadata propagation delays."""
    for attempt in range(retries):
        try:
            shutil.rmtree(target)
            return
        except OSError as e:
            if e.errno == 39 and attempt < retries - 1:  # ENOTEMPTY
                log.warning(
                    "rmtree failed (attempt %d/%d, ENOTEMPTY), retrying in %.1fs...",
                    attempt + 1,
                    retries,
                    delay,
                )
                time.sleep(delay)
            else:
                raise


def clear_stage(base: str, stage: str, outputs: list[str]) -> None:
    """Delete a stage's outputs and marker so it reruns from scratch."""
    for path in outputs:
        target = Path(path)
        if target.exists():
            log.info("Resume: deleting partial output %s", target)
            _rmtree_retry(target)
    stage_marker(base, stage).unlink(missing_ok=True)


def apply_resume(
    base: str,
    enabled: dict[str, bool],
    stage_outputs: dict[str, list[str]],
    steps: list[tuple[str, str]] | None = None,
) -> None:
    """Disable stages already completed in *base* and clean the ones that rerun.

    A no-op when *base* does not exist. Otherwise the first ENABLED stage without
    a completion marker is where the pipeline picks up: everything before it is
    skipped, and every stage from there on has its outputs deleted first, since
    a stage interrupted halfway leaves partial data that must not be reused.

    Stages this run disables never write a marker, so they must not decide where
    the run resumes: --vecgen-problems-per-env turns env off, and counting such missing markers resumed
    every vecgen run at 'env' and deleted a finished execution/
    (oct26_stack3_ori_vg_1000x32, 2026-10-27).
    """
    if not Path(base).is_dir():
        log.info("Resume: %s does not exist yet; running the full pipeline", base)
        return

    steps = STEPS if steps is None else steps
    pending = next(
        (i for i, (key, _) in enumerate(steps) if enabled[key] and not stage_marker(base, key).exists()),
        len(steps),
    )
    if pending == len(steps):
        log.info("Resume: all stages already complete in %s", base)

    for i, (key, label) in enumerate(steps):
        if i < pending:
            if enabled[key]:
                log.info("Resume: skipping completed stage '%s' (%s)", key, label)
            enabled[key] = False
        elif enabled[key]:
            clear_stage(base, key, stage_outputs[key])


# Supported type tags for interactive editing:
#   str   – plain string
#   int   – integer (empty → None)
#   float – float (empty → None)
#   bool  – true/1/yes (empty → False)
#   [str] – space-separated list of strings
#   [float] – space-separated list of floats
PARAM_GROUPS: list[tuple[str, str | None, list[tuple[str, str, str]]]] = [
    (
        "General",
        None,
        [
            ("experiment_id", "experiment-id", "str"),
            ("output_root", "output-root", "str"),
            ("dataset_folder", "dataset-folder", "str"),
        ],
    ),
    (
        "Task generation",
        "task_gen",
        [
            ("task_gen_script", "task-gen-script", "str"),
            ("task_gen_count", "task-gen-count", "int"),
            ("task_gen_seed", "task-gen-seed", "int"),
            ("block_size_range", "block-size-range", "[float]"),
            ("table_height_range", "table-height-range", "[float]"),
            ("friction_range", "friction-range", "[float]"),
            ("num_distractors", "num-distractors", "int"),
        ],
    ),
    (
        "Env",
        "env",
        [
            ("num_envs", "num-envs", "int"),
            ("block_x_range", "block-x-range", "str"),
            ("block_y_range", "block-y-range", "str"),
            ("num_scene_profiles", "num-scene-profiles", "int"),
            ("env_per_problem", "env-per-problem", "int"),
            ("fixed_robot_init", "fixed-robot-init", "bool"),
            ("robot_init_ee_x_range", "robot-init-ee-x-range", "[float]"),
            ("robot_init_ee_y_range", "robot-init-ee-y-range", "[float]"),
            ("robot_init_ee_z_min", "robot-init-ee-z-min", "float"),
            ("robot_init_candidates", "robot-init-candidates", "int"),
            ("robot_init_gripper_closed_prob", "robot-init-gripper-closed-prob", "float"),
        ],
    ),
    (
        "Execution",
        "exec",
        [
            ("exec_num_envs", "exec-num-envs", "int"),
            ("seed", "seed", "int"),
            ("vecgen_episodes", "vecgen-episodes", "int"),
            ("vecgen_problems_per_env", "vecgen-problems-per-env", "int"),
            ("vecgen_exclude_actions", "vecgen-exclude-actions", "str"),
            ("require_plan_without", "require-plan-without", "str"),
            ("vecgen_profile", "vecgen-profile", "str"),
            ("vecgen_rl_skills", "vecgen-rl-skills", "str"),
            ("vecgen_record_videos", "vecgen-record-videos", "bool"),
            ("vecgen_extra", "vecgen-extra", "[str]"),
            ("superset_extra", "superset-extra", "[str]"),
        ],
    ),
    (
        "Render",
        "render",
        [
            ("render_pass", "render-pass", "[str]"),
            ("render_schedule", "render-schedule", "str"),
            ("render_skip_cameras", "render-skip-cameras", "[str]"),
            ("render_skip_failure_episodes", "render-skip-failure-episodes", "bool"),
            ("render_num_envs", "render-num-envs", "int"),
            ("render_extra", "render-extra", "[str]"),
        ],
    ),
    (
        "Merge",
        "merge",
        [
            ("merge_cameras", "merge-cameras", "[str]"),
            ("merge_num_workers", "merge-num-workers", "int"),
            ("merge_output_dir", "merge-output-dir", "str"),
        ],
    ),
    (
        "Annotate",
        "annotate",
        [
            ("annotate_num_workers", "annotate-num-workers", "int"),
        ],
    ),
]


def _format_value(val: object) -> str:
    if val is None:
        return "(none)"
    if isinstance(val, list):
        return " ".join(str(v) for v in val)
    return str(val)


def _parse_value(raw: str, type_tag: str) -> object:
    """Convert a raw string to the appropriate Python type."""
    if type_tag == "bool":
        return raw.lower() in ("true", "1", "yes") if raw else False
    if type_tag == "int":
        return int(raw) if raw else None
    if type_tag == "float":
        return float(raw) if raw else None
    if type_tag == "[float]":
        return [float(x) for x in raw.split()]
    if type_tag == "[str]":
        return raw.split()
    return raw or None


def prompt_steps(
    enabled: dict[str, bool], steps: list[tuple[str, str]] | None = None
) -> dict[str, bool]:
    """Show step checklist and let the user toggle entries."""
    steps = STEPS if steps is None else steps
    print()
    print(
        "Pipeline steps (enter numbers to toggle, 'a' for all, 'n' for none, or Enter to confirm):"
    )
    print("-" * 60)
    keys = [k for k, _ in steps]
    while True:
        for i, (key, label) in enumerate(steps, 1):
            mark = "x" if enabled[key] else " "
            print(f"  [{mark}] {i}. {label}")
        print()
        ans = input("Toggle> ").strip().lower()
        if ans == "":
            break
        if ans == "a":
            for k in keys:
                enabled[k] = True
            continue
        if ans == "n":
            for k in keys:
                enabled[k] = False
            continue
        for token in ans.replace(",", " ").split():
            try:
                idx = int(token) - 1
                if 0 <= idx < len(keys):
                    enabled[keys[idx]] = not enabled[keys[idx]]
                else:
                    print(f"  (ignored out-of-range: {token})")
            except ValueError:
                print(f"  (ignored: {token})")
    return enabled


def prompt_params(
    args: argparse.Namespace,
    enabled: dict[str, bool],
    param_groups: list[tuple[str, str | None, list[tuple[str, str, str]]]] | None = None,
) -> None:
    """Show parameters for enabled steps and let the user edit them."""
    param_groups = PARAM_GROUPS if param_groups is None else param_groups
    visible: list[tuple[str, list[tuple[str, str, str]]]] = []
    for group_label, step_key, params in param_groups:
        if step_key is None or enabled.get(step_key, False):
            visible.append((group_label, params))

    if not visible:
        return

    attr_index: dict[str, tuple[str, str]] = {}
    for _, params in visible:
        for attr, display, type_tag in params:
            attr_index[display] = (attr, type_tag)

    print()
    print("Parameters (type 'name=value' to modify, or Enter to confirm):")
    print("-" * 60)
    while True:
        for group_label, params in visible:
            print(f"\n  {group_label}:")
            for attr, display, _ in params:
                val = getattr(args, attr)
                print(f"    {display:24s} = {_format_value(val)}")
        print()
        ans = input("Edit> ").strip()
        if ans == "":
            break
        eq = ans.find("=")
        if eq == -1:
            print("  (use 'name=value' format)")
            continue
        name = ans[:eq].strip()
        raw = ans[eq + 1 :].strip()
        if name not in attr_index:
            print(f"  (unknown parameter: {name})")
            continue
        attr, type_tag = attr_index[name]
        try:
            val = _parse_value(raw, type_tag)
            setattr(args, attr, val)
            print(f"  {name} -> {_format_value(val)}")
        except ValueError as exc:
            print(f"  (invalid value: {exc})")


class _RemovedFlag(argparse.Action):
    """A removed option kept only so it fails LOUDLY with a migration message.

    Without an exact option argparse abbreviates: ``--render-n 16`` would be taken as
    ``--render-num-envs 16``, a run that looks fine and ships the wrong dataset size.
    """

    def __init__(self, option_strings: list[str], dest: str, message: str = "",
                 **kwargs: Any) -> None:
        super().__init__(option_strings, dest, nargs="?", default=None,
                         help=argparse.SUPPRESS, **kwargs)
        self._message = message

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: Any, option_string: str | None = None) -> None:
        parser.error(f"{option_string} has been removed: {self._message}")


#: Spellings of the earlier render CLI, each with what replaced it. The remote-only ones have no
#: replacement: this pipeline renders on this machine.
REMOVED_RENDER_FLAGS: dict[str, str] = {
    "--render": "rendering turns on with --render-pass FLAGS.yaml[:N]",
    "--render-flags": "pass the YAML as --render-pass FLAGS.yaml",
    "--render-n": "copies per source episode are the ':N' suffix on --render-pass, as in "
                  "--render-pass FLAGS.yaml:3",
    "--rerender": "rendering turns on with --render-pass FLAGS.yaml[:N]",
    "--rerender-flags": "pass the YAML as --render-pass FLAGS.yaml",
    "--rerender-n": "copies per source episode are the ':N' suffix on --render-pass, as in "
                    "--render-pass FLAGS.yaml:3",
    "--rerender-local": "every render runs on this machine; --render-pass is enough "
                        "(--render-schedule coupled is the default)",
    "--rerender-schedule": "renamed to --render-schedule",
    **{f"--rerender-{name}": f"renamed to --render-{name}" for name in (
        "skip-cameras", "skip-failure-episodes", "extra")},
    **{f"--rerender-{name}": "remote rendering is not part of this pipeline; renders run on "
                             "this machine" for name in (
        "worker-group", "exclude-hostnames", "merge-incomplete", "image", "orchestrator-cluster",
        "min-runtime")},
    "--no-rerender-merge-incomplete": "remote rendering is not part of this pipeline; renders "
                                      "run on this machine",
}


def add_render_args(parser: argparse.ArgumentParser) -> None:
    """The ``--render*`` flags (shared with run_playdata_pipeline.py).

    ``--render-pass`` is the only flag that turns the stage on; every other flag applies to EVERY
    pass the run produces.
    """
    parser.add_argument(
        "--render-pass",
        action="append",
        type=_render_pass_arg,
        metavar="FLAGS.yaml[:N]",
        help="Render one pass with this domain-randomization flags YAML, optionally N >= 1 copies "
        "of every source episode. Repeat the flag for more looks: each pass renders the same "
        "episodes into its own render/out/job_<name> directory and the merge takes them all. The "
        "only flag that turns the render stage on; every YAML must be readable on this machine. "
        "src/toyblocks/domain_randomization/flags/ ships render_flags_plain.yaml and the "
        "allrand looks; a bare file name from there is enough",
    )
    for flag, message in REMOVED_RENDER_FLAGS.items():
        parser.add_argument(flag, action=_RemovedFlag, message=message)
    parser.add_argument(
        "--render-schedule",
        choices=["pipelined", "coupled"],
        default="coupled",
        help="How each render is scheduled against the executions. 'coupled' (default) appends "
        "the render to that problem's execution job, holding its GPU slot across both; "
        "'pipelined' queues it as its own item in the shared slot pool as soon as that execution "
        "finalizes (own log, timing and exit status), served before queued executions",
    )
    parser.add_argument(
        "--render-skip-cameras",
        nargs="*",
        default=["left_camera"],
        help="Camera names not to render, in every pass (default: left_camera; pass the flag "
             "with no names to render every camera)",
    )
    parser.add_argument(
        "--render-skip-failure-episodes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render only blocks_success, in every pass, as the merge keeps only that split "
             "anyway (default: on)",
    )
    parser.add_argument(
        "--render-extra",
        nargs="*",
        default=[],
        metavar="ARG",
        help="Extra render.py arguments for every pass, appended after the pipeline's own "
        "(overriding the defaults --extra_rgb 224 --extra_depth rg8_55_224 --extra_rgb_GOP 2 "
        "--rgb_GOP 2); the per-pass ones (--flags, -N) and the ones the pipeline owns "
        "(--output, --envs_dir, the episode selectors) are kept. Use the = FORM, "
        "quoted as one string: --render-extra=\"--extra_rgb 224 --extra_depth g12_224 "
        "--depth_gop 1000\". The '=' is not optional for a BARE flag -- argparse reads a "
        "space-separated value starting with '-' as an option of its own, so "
        "--render-extra \"--fail_on_video_defects\" is REJECTED while "
        "--render-extra=\"--fail_on_video_defects\" works. "
        "--extra_rgb 224 writes a 224x224 RGB copy per camera (the HVLA training sidecar), "
        "--extra_depth g12_224 the depth one (lossless gray12le HEVC, short per-camera GOP; "
        "rg8_224 is the older, ~6x larger variant -- both decode to identical depth).",
    )
    parser.add_argument(
        "--render-num-envs",
        type=int,
        default=None,
        help=f"Envs per render wave, in every pass (default: {LOCAL_RENDER_NUM_ENVS}). A FLOOR: "
        "plan_block_sizes skips a problem unless this covers every block-size slot of its env "
        "package (--num-scene-profiles)",
    )
    parser.add_argument(
        "--render-stall-timeout",
        type=int,
        default=3600,
        help="SIGKILL a render that prints nothing for this long (s) (default: 3600). Success is "
        "decided by the 'all jobs done' marker and the on-disk result, never by exit status",
    )
    parser.add_argument(
        "--render-fail-on-video-defects",
        action="store_true",
        help="Fail a problem whose encoder could not publish every video (default: off; "
             "without it the problem finalizes with status=incomplete_videos and "
             "scripts/render/fast_patch.py fills the holes afterwards)",
    )


def add_merge_args(parser: argparse.ArgumentParser) -> None:
    """The ``--merge-*`` / ``--annotate-*`` flags (shared with run_playdata_pipeline.py)."""
    parser.add_argument(
        "--merge-cameras",
        nargs="+",
        default=["all"],
        help="Cameras to keep during merge; 'all' keeps every video feature any problem declares. "
             "Naming keys explicitly drops every other video stream (merge.wants_all_cameras "
             "carries the same warning), so name them only when you intend to drop the rest.",
    )
    parser.add_argument(
        "--merge-num-workers", type=int, default=16, help="Parallel workers for merge (default: 16)"
    )
    parser.add_argument(
        "--merge-allow-missing-problems",
        action="store_true",
        help="Let the render stage complete (and the merge ship) although problems that executed "
             "are missing from a render pass (default: off -- the run fails instead). Their "
             "episodes are gone from the merged dataset for good, because once the render stage "
             "is complete merge reads only render/out/job_*",
    )
    parser.add_argument(
        "--merge-union-schema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="merge_datasets.py --union_schema: declare the union of the problems' columns (e.g. "
        "object poses of blocks only some scenes have) so LeRobotDataset can load a merge whose "
        "problems differ in their blocks. --no-merge-union-schema merges on the intersection.",
    )
    parser.add_argument(
        "--merge-output-dir",
        default=None,
        help="Output dir for merged dataset (default: <output-root>/datasets/merged/train/<experiment-id>)",
    )
    parser.add_argument(
        "--merge-depth-frames",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Extract depth videos to .npy during merge for fast dataloader access (default: enabled)",
    )
    parser.add_argument(
        "--annotate-num-workers",
        type=int,
        default=64,
        help="Parallel workers for annotation (default: 64)",
    )


def build_parser() -> argparse.ArgumentParser:
    """The pipeline's CLI, factored out of main() so tests can read the real defaults."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--experiment-id", required=True, help="Experiment name (e.g. dec11_stack3)"
    )
    parser.add_argument(
        "--interactive", "-i", action="store_true", help="Interactively choose which steps to run"
    )
    parser.add_argument(
        "--local-gpus",
        nargs="+",
        type=int,
        default=None,
        metavar="ID",
        help="GPU ids the stages may use, e.g. --local-gpus 0 1 2 3 (default: every GPU "
        "visible to this process). Each step runs one problem (group) per GPU",
    )
    parser.add_argument(
        "--local-gpu-workers",
        type=int,
        default=1,
        metavar="N",
        help="Concurrent problems (groups) per GPU (default 1, a strict no-op). Applies to "
        "every local stage. Host RAM and VRAM bound this; validate the output of any run "
        "above 1",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a previous run of this experiment id: skip stages already marked "
        "complete and rerun the first unfinished stage from scratch (deleting its partially written "
        "outputs; env and execution keep the problems they finished). A stage in which a problem "
        "failed stays unfinished. A no-op if the experiment directory does not exist",
    )
    parser.add_argument("--skip-task-gen", action="store_true", help="Skip PDDL task generation")
    parser.add_argument(
        "--skip-env", action="store_true", help="Skip env package generation"
    )
    parser.add_argument(
        "--skip-execution", action="store_true", help="Skip vecgen execution"
    )
    parser.add_argument("--skip-merge", action="store_true", help="Skip dataset merging")
    parser.add_argument(
        "--skip-annotate",
        "--skip-annotate-unmerged",
        dest="skip_annotate",
        action="store_true",
        help="Skip annotation of the merged dataset (annotate_target_xy.py)",
    )
    parser.add_argument(
        "--output-root",
        default="data",
        help="Root for every dataset the pipeline writes: <root>/datasets/<dataset-folder>/<exp> "
        "and the merged <root>/datasets/merged/train/<exp> (default: data, relative to the "
        "working directory)",
    )
    parser.add_argument("--dataset-folder", default="unmerged")
    parser.add_argument(
        "--task-gen-script",
        default="scripts/task_gen/stack_three.py --train",
        help="Task generation script, optionally with its own flags, e.g. "
        '"scripts/task_gen/stack_three.py --train --init-readable" '
        "(default: scripts/task_gen/stack_three.py --train)",
    )
    parser.add_argument("--task-gen-count", type=int, default=1000)
    parser.add_argument("--task-gen-seed", type=int, default=6303)
    parser.add_argument(
        "--block-size-range",
        type=float,
        nargs=2,
        default=[0.03, 0.05],
        metavar=("MIN", "MAX"),
        help="Block size range (default: 0.03 0.05)",
    )
    parser.add_argument(
        "--table-height-range",
        type=float,
        nargs=2,
        default=[-0.05, 0.05],
        metavar=("MIN", "MAX"),
        help="Table height range (default: -0.05 0.05)",
    )
    parser.add_argument(
        "--friction-range",
        type=float,
        nargs=2,
        default=[0.5, 0.5],
        metavar=("MIN", "MAX"),
        help="Friction range (default: 0.5 0.5)",
    )
    parser.add_argument(
        "--num-distractors", type=int, default=0, help="Number of distractors per problem"
    )
    # Removed: use --env-per-problem. Kept registered so passing it reports that.
    parser.add_argument("--num-reset-states", type=int, default=None, help=argparse.SUPPRESS)
    # Removed: the pipeline only runs locally. Registered as an exact option so a bare
    # --local reports that instead of matching --local-gpus by prefix.
    parser.add_argument("--local", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--block-x-range",
        type=str,
        default="",
        metavar="SPEC",
        help="--vecgen-problems-per-env 1 only (make_superset_env.py has no such option): "
        "table-frame x window for on-table block spawns. One interval "
        '("[-0.2, 0.58]") or disjoint intervals ("[[-0.2,-0.1],[0.3,0.5]]"), which '
        "spawn nothing in the gap. Overrides ;block_x_range in the PDDL. Empty keeps "
        "the PDDL value, else the sampler default [-0.1, 0.25]. NOTE: offsets are from "
        "the table origin, whose robot-frame position depends on the scene preset; the "
        "usable window is capped by MAX_REACH_RADIUS (0.65 m from the robot base), so "
        "large positive x is mostly unreachable.",
    )
    parser.add_argument(
        "--block-y-range",
        type=str,
        default="",
        metavar="SPEC",
        help="--vecgen-problems-per-env 1 only: table-frame y window for on-table block spawns. "
        "Same format as --block-x-range. Empty keeps the PDDL value, else the default "
        "[-0.30, 0.30].",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=32,
        help="Parallel sim envs while sampling reset states (default: 32); must divide "
        "--env-per-problem",
    )
    parser.add_argument(
        "--num-scene-profiles",
        type=int,
        default=8,
        help="Block-size / table-height / friction profiles baked into each env package. "
        "num-envs and exec-num-envs must each be a multiple of this (default: 8)",
    )
    parser.add_argument(
        "--env-per-problem",
        type=int,
        default=32,
        help="Reset states per problem (default: 32)",
    )
    parser.add_argument(
        "--fixed-robot-init",
        action="store_true",
        help="Start every reset state from the home arm configuration. By default each reset "
        "state gets a random collision-free arm configuration and gripper state over the "
        "ranges below (make_superset_env.py also randomizes the EE yaw / tilt / max height "
        "with its own defaults; override those with --superset-extra)",
    )
    parser.add_argument(
        "--robot-init-ee-x-range",
        type=float,
        nargs=2,
        default=[0.2, 0.7],
        metavar=("MIN", "MAX"),
        help="Env: end-effector x range (m, robot base frame) for robot init poses (default: 0.2 0.7)",
    )
    parser.add_argument(
        "--robot-init-ee-y-range",
        type=float,
        nargs=2,
        default=[-0.45, 0.45],
        metavar=("MIN", "MAX"),
        help="Env: end-effector y range (m, robot base frame) for robot init poses (default: -0.45 0.45)",
    )
    parser.add_argument(
        "--robot-init-ee-z-min",
        type=float,
        default=0.15,
        help="Env: lowest end-effector height (m) (default: 0.15)",
    )
    parser.add_argument(
        "--robot-init-candidates",
        type=int,
        default=64,
        help="Env: end-effector poses tried per env before keeping the home pose (default: 64)",
    )
    parser.add_argument(
        "--robot-init-gripper-closed-prob",
        type=float,
        default=0.5,
        help="Env: probability a reset state starts with the gripper closed (default: 0.5)",
    )
    parser.add_argument(
        "--require-plan-without",
        default=None,
        metavar="ACTIONS",
        help="make_superset_env.py: comma list of actions; reset states FF cannot solve without "
        "them are resampled (default: the --vecgen-exclude-actions list; '' = off)",
    )
    parser.add_argument(
        "--plan-resamples",
        type=int,
        default=50,
        help="make_superset_env.py: resample rounds for --require-plan-without before keeping "
        "a state as is (default: 50)",
    )
    parser.add_argument(
        "--superset-extra",
        nargs="*",
        action="extend",
        default=[],
        metavar="ARG",
        help="Extra scripts/vecgen/make_superset_env.py arguments, appended after the "
        "pipeline's own so they override them; repeats add up. Use the = FORM, quoted as one "
        "string: --superset-extra=\"--robot-init-ee-tilt-max 0.3\" (the '=' is not optional "
        "for a bare flag). make_superset_env.py ignores unknown options, so check spellings",
    )
    parser.add_argument(
        "--flip-clearance",
        type=float,
        default=0.07,
        help="run.py + make_superset_env.py: a flip is infeasible while a neighbour is within "
        "this much (m) (default: 0.07)",
    )
    parser.add_argument(
        "--rotate-clearance",
        type=float,
        default=0.10,
        help="run.py + make_superset_env.py: a rotate is infeasible while a neighbour centre is "
        "within this much (m) (default: 0.10)",
    )
    parser.add_argument(
        "--push-no-detour",
        action="store_true",
        help="run.py + make_superset_env.py: a push + align whose push would have to go around "
        "its target is infeasible",
    )
    parser.add_argument(
        "--push-clear-margin",
        type=float,
        default=None,
        help="run.py + make_superset_env.py: push_align neighbour clearance (m) (default: the "
        "tools' own)",
    )
    parser.add_argument(
        "--push-path-clear-margin",
        type=float,
        default=-1.0,
        help="run.py + make_superset_env.py: the same clearance for the push part only "
        "(default: -1)",
    )
    parser.add_argument(
        "--vecgen-episodes",
        type=int,
        default=None,
        help="vecgen: episodes per problem group (default: every reset state once, i.e. "
        "problems in the group x --env-per-problem)",
    )
    parser.add_argument(
        "--vecgen-exclude-actions",
        default=DEFAULT_EXCLUDE_ACTIONS,
        help="vecgen: comma list of domain actions FF may never plan, also when re-planning "
        f"(default: {DEFAULT_EXCLUDE_ACTIONS}; '' = none)",
    )
    parser.add_argument(
        "--vecgen-problems-per-env",
        type=int,
        default=40,
        help="vecgen: PDDLs sharing one multi-problem env package / process, built inside the "
        "vecgen jobs (no env stage); 1 = one "
        "env-stage package per problem (default: 40)",
    )
    parser.add_argument(
        "--vecgen-reset-states-once",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="vecgen: start every reset state at most once (run.py --reset-states-once; "
        "default: on)",
    )
    parser.add_argument(
        "--vecgen-profile",
        default="medium",
        help="vecgen: run.py --profile, the arm stiffness profile (default: medium)",
    )
    parser.add_argument(
        "--vecgen-rl-skills",
        default="flip,rotate",
        help="vecgen: run.py --rl-skills, skills run with their RL checkpoints "
        "(default: flip,rotate; 'none' = all scripted)",
    )
    parser.add_argument(
        "--vecgen-record-videos",
        action="store_true",
        help="vecgen: also record the scene cameras as LeRobot videos (slower: the physics loop renders)",
    )
    parser.add_argument(
        "--vecgen-pool-slots",
        type=int,
        default=32,
        help="vecgen: cuRobo planner pool slots per process (default: 32)",
    )
    parser.add_argument(
        "--vecgen-extra",
        nargs="*",
        action="extend",
        default=[],
        metavar="ARG",
        help="vecgen: extra scripts/vecgen/run.py arguments, appended to every run.py command "
        "after the pipeline's own, so they override them; repeats add up. "
        "Use the = FORM, quoted as one string: --vecgen-extra=\"--motion stock --max-attempts 3\" "
        "(the '=' is not optional for a bare flag). run.py ignores unknown options, so check "
        "spellings",
    )
    parser.add_argument(
        "--exec-num-envs",
        type=int,
        default=128,
        help="Execution: parallel Isaac Sim environments (default: 128)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=6303,
        help="Execution seed: problem group k runs make_superset_env.py and run.py with "
        "seed + k (default: 6303)",
    )
    add_render_args(parser)
    add_merge_args(parser)
    parser.add_argument(
        "--randomize-scene",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scene randomization (block size, table height, friction) over the ranges above",
    )
    parser.add_argument(
        "--domain-path",
        default="src/toyblocks/tamp/blocks",
        help="Path to the TAMP domain (default: src/toyblocks/tamp/blocks)",
    )
    parser.add_argument(
        "--usd-library",
        default="train_blocks_large",
        help="Glyph asset library for USD block resolution at codegen time "
        "(e.g. train_blocks_large). Empty uses the default (train_blocks_large). Forwarded to "
        "the env builders.",
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Override params for a fast smoke test: one problem, no distractors, "
        "fixed block size/table height/friction, 16 envs",
    )
    parser.add_argument(
        "--single-task-gen",
        action="store_true",
        help="Generate a single task with 8960 envs and no distractors",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.smoke_test:
        args.num_distractors = 0
        args.num_envs = 16
        args.env_per_problem = 16
        args.exec_num_envs = 16
        args.task_gen_count = 1

    if args.single_task_gen:
        args.task_gen_count = 1
        args.env_per_problem = 8960
        args.num_distractors = 0

    if args.smoke_test or not args.randomize_scene:
        args.block_size_range = [0.04, 0.04]
        args.table_height_range = [0.0, 0.0]
        args.friction_range = [0.4, 0.4]

    exp = args.experiment_id

    # ── Resolve which steps are enabled ────────────────────────────────
    enabled = {
        "task_gen": not args.skip_task_gen,
        "env": not args.skip_env,
        "exec": not args.skip_execution,
        "render": bool(resolve_render_passes(args)),
        "merge": not args.skip_merge,
        "annotate": not args.skip_annotate,
    }

    if args.interactive:
        enabled = prompt_steps(enabled)
        prompt_params(args, enabled)
        exp = args.experiment_id
        # the coupled schedule renders from resolve_render_passes, not from enabled["render"],
        # so unticking the stage must drop the passes too
        if not enabled["render"]:
            args.render_pass = []
        elif not resolve_render_passes(args):
            log.error("Render: the stage is ticked but no --render-pass was given, so there is "
                      "nothing to render. Pass --render-pass FLAGS.yaml[:N]")
            return 1

    # ── Validate parameters ──────────────────────────────────────────
    if args.local:
        log.error(
            "--local has been removed: this pipeline only runs locally, so there is no "
            "backend to select. Drop the flag. (--local-gpus and --local-gpu-workers still "
            "choose which GPUs to use and how many problems to run on each.)"
        )
        return 1
    if args.num_reset_states is not None:
        log.error(
            "--num-reset-states has never had an effect and has been removed: the env stage "
            "passes --env-per-problem to the generator as its reset-state count. Use "
            "--env-per-problem (default %d) instead.", parser.get_default("env_per_problem"),
        )
        return 1
    if args.require_plan_without is None:
        args.require_plan_without = args.vecgen_exclude_actions
    args.render_coupled = args.render_schedule == "coupled"

    if enabled["render"]:
        if args.vecgen_record_videos:
            log.error("the render supplies the videos; drop --vecgen-record-videos "
                      "(vecgen stays parquet-only and the render renders the cameras)")
            return 1
        # is_file() raises PermissionError (not False) for a path under an unreadable dir
        for flags, _copies in resolve_render_passes(args):
            try:
                readable = Path(flags).is_file()
            except OSError:
                readable = False
            if not readable:
                log.error("the render needs a flags YAML readable on THIS machine; %s is not", flags)
                return 1
        render_envs = local_render_num_envs(args)
        # render.py spawns env i at block-size slot i % profiles: fewer envs skip every problem
        if render_envs < args.num_scene_profiles:
            log.error(
                "--render-num-envs (%d) must be at least --num-scene-profiles (%d): the render "
                "spawns env i at block-size slot i %% %d, so %d envs leave the remaining slots "
                "without an env and every problem is skipped",
                render_envs, args.num_scene_profiles, args.num_scene_profiles, render_envs,
            )
            return 1

    if enabled["env"] and args.env_per_problem % args.num_envs != 0:
        log.error(
            "env-per-problem (%d) must be divisible by num-envs (%d)",
            args.env_per_problem,
            args.num_envs,
        )
        return 1

    # The generated env package asserts this at every instantiation, so execution
    # inherits the constraint from the profile count baked in at codegen time.
    for stage, flag, envs in (
        ("env", "num-envs", args.num_envs),
        ("exec", "exec-num-envs", args.exec_num_envs),
    ):
        if (
            enabled[stage]
            and envs >= args.num_scene_profiles
            and envs % args.num_scene_profiles != 0
        ):
            log.error(
                "%s (%d) must be a multiple of num-scene-profiles (%d)",
                flag,
                envs,
                args.num_scene_profiles,
            )
            return 1

    # Recorded before the default is filled in, so the grouped path below can tell an
    # explicit count from an unset one.
    args.vecgen_episodes_explicit = args.vecgen_episodes is not None
    if args.vecgen_episodes is None:
        args.vecgen_episodes = args.env_per_problem
    if args.vecgen_problems_per_env > 1:
        if args.env_per_problem % args.num_envs or args.exec_num_envs % args.num_scene_profiles:
            log.error("multi-problem packages: --num-envs must divide --env-per-problem and "
                      "--num-scene-profiles must divide --exec-num-envs")
            return 1
        if args.block_x_range or args.block_y_range:
            # make_superset_env.py has no such option and ignores unknown ones, so forwarding
            # them would silently do nothing.
            log.error("--block-x-range / --block-y-range need --vecgen-problems-per-env 1 "
                      "(make_superset_env.py has no block spawn window; set ;block_x_range / "
                      ";block_y_range in the PDDLs instead)")
            return 1
        if enabled["env"]:
            log.info("--vecgen-problems-per-env: no env stage (the vecgen jobs build the "
                     "multi-problem packages)")
        enabled["env"] = False

    # ── Pin git commit for reproducibility ───────────────────────────
    toyblocks_commit_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    log.info("Pinned commit: ToyBlocks=%s", toyblocks_commit_sha)

    # ── Paths ──────────────────────────────────────────────────────────
    # Absolute: the per-stage subprocesses must not depend on the working directory a
    # relative --output-root was given in.
    output_root = os.path.abspath(args.output_root)
    base = f"{output_root}/datasets/{args.dataset_folder}/{exp}"
    tasks_dir = f"{base}/tasks"
    envs_dir = f"{base}/envs"
    execution_data_dir = f"{base}/execution"
    local_logs_dir = Path(base) / "local_logs"
    render_dir = Path(base) / "render"
    merge_output_dir = os.path.abspath(args.merge_output_dir or f"{output_root}/datasets/merged/train/{exp}")

    log.info("Experiment: %s", exp)
    log.info("Base path:  %s", base)

    # ── Resume: skip completed stages, wipe the partial ones ─────────
    if args.resume:
        # a task_gen rerun names its problems anew, so everything after it is deleted; otherwise
        # env and exec redo only their unfinished problems
        new_tasks = enabled["task_gen"] and not stage_marker(base, "task_gen").exists()
        exec_redo = unfinished_problem_dirs(execution_data_dir, ".execution_complete")
        apply_resume(
            base,
            enabled,
            {
                "task_gen": [tasks_dir],
                "env": [envs_dir] if new_tasks
                else [str(d) for d in unfinished_problem_dirs(envs_dir, "reset_states.pkl")],
                # Renders are derived from execution/ and are wiped with it.
                "exec": [execution_data_dir, str(render_dir)] if new_tasks else [
                    str(p) for d in exec_redo
                    for p in (d, render_dir / "src" / SHARD_SUFFIX.sub("", d.name),
                              *render_dir.glob(f"out/*/{d.name}"))
                ],
                # A rerun renders only what is not on disk yet (render.py --resume, and the
                # scheduler skips problems every pass already shipped).
                "render": [],
                "merge": [merge_output_dir],
                # Annotation edits the merged dataset in place; rerunning it
                # re-annotates.
                "annotate": [],
            },
        )

    # ── GPU fan-out ───────────────────────────────────────────────────
    # One problem per GPU slot (--local-gpus x --local-gpu-workers); every stage runs single-GPU
    # jobs and scales out by spreading problems over more slots.
    local_slots: list[str | None] = [None]
    local_gpus = (
        [str(gpu) for gpu in args.local_gpus] if args.local_gpus else detect_local_gpus()
    )
    # A slot is one concurrent problem, so repeating a GPU id oversubscribes that card.
    # Per-slot separation is weaker than it looks: the KIT_*/OMNI_* vars run_local_stage sets
    # are not read by the installed Isaac, so concurrent slots DO share the Omniverse caches
    # and user config. Only TMP3_ENCODER_THREADS actually takes effect. Validate the output
    # of any run above 1 worker.
    workers = max(1, args.local_gpu_workers)
    if local_gpus:
        local_slots = [g for g in local_gpus for _ in range(workers)]
    elif workers > 1:
        local_slots = [None] * workers
    log.info(
        "Local mode: %s%s",
        f"{len(local_gpus)} GPU(s) [{', '.join(local_gpus)}]"
        if local_gpus
        else "no GPUs detected",
        f", {workers} concurrent problem(s) per GPU ({len(local_slots)} slots)"
        if workers > 1
        else "",
    )

    # ── Read robot_id / scene_preset_id from the env template ─────────
    template_cfg = _read_template_env_cfg(args.domain_path)
    log.info(
        "Template env cfg: robot_id=%s, scene_preset_id=%s",
        template_cfg["robot_id"],
        template_cfg["scene_preset_id"],
    )

    # ── Save pipeline config for reproducibility ─────────────────────
    config = {
        **{
            k: v
            for k, v in vars(args).items()
            if isinstance(v, (str, int, float, bool, list, type(None)))
        },
        "experiment_id": exp,
        "toyblocks_commit_sha": toyblocks_commit_sha,
        "scene_preset_id": template_cfg["scene_preset_id"],
        "robot_id": template_cfg["robot_id"],
        "enabled_steps": enabled,
    }
    Path(base).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_path = Path(base) / f"run_datagen_pipeline_config_{timestamp}.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    log.info("Saved pipeline config to %s", config_path)

    # ── Task generation ───────────────────────────────────────────────
    if enabled["task_gen"]:
        log.info("=" * 60)
        log.info("Task generation: Generate PDDL tasks")
        log.info("=" * 60)
        # Split so the script can carry its own flags, e.g.
        # --task-gen-script "scripts/task_gen/stack_three.py --train --init-readable".
        # A bare path splits to a single element, so existing values are unaffected.
        run(
            [
                sys.executable,
                *shlex.split(args.task_gen_script),
                "--count",
                str(args.task_gen_count),
                "--out-dir",
                tasks_dir,
                "--seed",
                str(args.task_gen_seed),
                "--block-size-range",
                str(args.block_size_range[0]),
                str(args.block_size_range[1]),
                "--table-height-range",
                str(args.table_height_range[0]),
                str(args.table_height_range[1]),
                "--friction-range",
                str(args.friction_range[0]),
                str(args.friction_range[1]),
                "--num_distractors",
                str(args.num_distractors),
            ]
        )
        mark_stage_complete(base, "task_gen")

    # ── Env: build the env packages + reset states ───────────────────
    if enabled["env"]:
        log.info("=" * 60)
        log.info("Env: Generate envs + reset states locally")
        log.info("=" * 60)
        Path(envs_dir).mkdir(parents=True, exist_ok=True)
        env_jobs: list[tuple[str, list[str] | Callable[[int], list[str]]]] = []
        for pddl in list_pddls(tasks_dir):
            slug = task_slug(pddl)
            if (Path(envs_dir) / slug / "reset_states.pkl").exists():
                log.info("Skipping %s (reset_states.pkl exists)", slug)
                continue
            env_jobs.append((slug, local_env_argv(args, pddl, envs_dir)))
        failed = run_local_stage("Env", env_jobs, local_slots, local_logs_dir / "env")
        finish_stage(base, "env", failed)

    # ── Render scheduler (shared by the execution and render stages) ──
    local_render: LocalRenderScheduler | None = None
    if enabled["render"]:
        local_render = LocalRenderScheduler(args, envs_dir, Path(execution_data_dir), render_dir)

    # ── Execution ──────────────────────────────────────────────────
    if enabled["exec"]:
        log.info("=" * 60)
        log.info("Execution: Run vecgen locally (Isaac Sim)")
        log.info("=" * 60)
        exec_jobs: list[tuple[str, list[str] | Callable[[int], list[str]]]] = []
        group = args.vecgen_problems_per_env
        pddls_all = list_pddls(tasks_dir)
        for g0 in range(0, len(pddls_all) if group > 1 else 0, group):
            # multi-problem package per group: build it (unless present), then stream it
            members = pddls_all[g0 : g0 + group]
            # "problem_" prefix: merge_datasets.py takes problem_*/blocks_success as the layout
            slug = f"problem_grp_{task_slug(members[0])}"
            env_path = Path(envs_dir) / slug
            out_dir = Path(execution_data_dir) / slug
            if (out_dir / ".execution_complete").exists():
                log.info("Skipping %s (already collected)", slug)
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            seed = args.seed + g0 // group
            build = superset_env_argv(args, members, envs_dir, slug, seed)
            stream = [
                sys.executable,
                "-u",
                "scripts/vecgen/run.py",
                "--env-path",
                str(env_path),
                "--domain",
                f"{args.domain_path}/domain.pddl",
                "--episodes",
                # One episode per reset state across the group, unless a count was given.
                str(args.vecgen_episodes if args.vecgen_episodes_explicit
                    else len(members) * args.env_per_problem),
                "--record",
                str(out_dir),
                *vecgen_run_flags(args, seed),
            ]
            steps = ([] if (env_path / "problems.json").exists() else [shlex.join(build)])
            # coupled: the render runs in the same job, holding the slot across both phases
            rr = (local_render_steps(args, base, envs_dir, slug)
                  if local_render is not None and args.render_coupled else [])
            exec_jobs.append(
                (slug, ["bash", "-c", " && ".join([*steps, shlex.join(stream), *rr])])
            )
        for pddl in pddls_all if group == 1 else []:
            slug = task_slug(pddl)
            out_dir = Path(execution_data_dir) / slug
            env_path = Path(envs_dir) / slug
            if not env_path.is_dir():
                log.info("Skipping %s (no env at %s)", slug, env_path)
                continue
            if (out_dir / ".execution_complete").exists():
                log.info("Skipping %s (already collected)", slug)
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-u",
                "scripts/vecgen/run.py",
                "--env-path",
                str(env_path),
                "--pddl",
                str(pddl),
                "--domain",
                f"{args.domain_path}/domain.pddl",
                "--episodes",
                str(args.vecgen_episodes),
                "--record",
                str(out_dir),
                *vecgen_run_flags(args, args.seed),
            ]
            if local_render is not None and args.render_coupled:
                rr = local_render_steps(args, base, envs_dir, slug)
                exec_jobs.append((slug, ["bash", "-c", " && ".join([shlex.join(cmd), *rr])]))
            else:
                exec_jobs.append((slug, cmd))
        if local_render is not None and not args.render_coupled:
            # Pipelined: execution items and their renders share one slot pool and a problem's
            # render is queued by on_done the moment its execution finalizes. Never armed when
            # coupled: its render already runs in each job's chain, and a second render.py on
            # the same output dir would be rmtree()d by --resume. slugs_all also recovers
            # problems an earlier invocation executed (ungrouped path).
            slugs_all = (
                [s for s, _ in exec_jobs] if group > 1 else [task_slug(p) for p in pddls_all]
            )
            failed = run_local_stage(
                "Execution",
                local_render.arm(exec_jobs, slugs_all),
                local_slots,
                local_logs_dir / "execution",
                on_done=local_render.on_done,
            )
        else:
            failed = run_local_stage(
                "Execution", exec_jobs, local_slots, local_logs_dir / "execution"
            )
        # a failed render (its own item, or the tail of a coupled job) is the render gate's call
        finish_stage(base, "exec", [
            n for n in failed if not n.startswith(RENDER_ITEM_PREFIX)
            and not (Path(execution_data_dir) / n / ".execution_complete").exists()
        ])

    # ── Render: finish every pass, then gate on what the merge would lose ───
    if local_render is not None:
        log.info("=" * 60)
        log.info("Render: Render finished execution")
        log.info("=" * 60)
        # From disk, not from this invocation's exec_jobs: a resumed run may start here, and
        # coupled execution loops skip every problem that already finished.
        slugs_all = [
            d.name for d in sorted(Path(execution_data_dir).glob("problem_*")) if d.is_dir()
        ]
        local_render.sweep(slugs_all, local_slots, local_logs_dir / "render")
        shipped, unrenderable, absent = local_render.report()
        if not render_gate(
            shipped,
            unrenderable,
            absent,
            set(merge_shipped_problems(Path(execution_data_dir))),
            allow_missing=args.merge_allow_missing_problems,
            execution_dir=execution_data_dir,
        ):
            return 1
        mark_stage_complete(base, "render")

    # ── Merge successful datasets ─────────────────────────────────
    # Rendered episodes replace the execution data whenever the render
    # stage ran, in this invocation or an earlier (resumed) one.
    render_ran = enabled["render"] or stage_marker(base, "render").exists()
    if enabled["merge"]:
        log.info("=" * 60)
        log.info(
            "Merge: Merge successful datasets (%s)", "rendered" if render_ran else "execution"
        )
        log.info("=" * 60)
        if render_ran:
            owed = {render_job_name(f) for f, _ in resolve_render_passes(args)}
            merge_input_dirs, missing_passes, stale = render_merge_inputs([render_dir], owed)
            if not merge_input_dirs:
                log.error("Merge: render ran but no outputs found under %s", render_dir / "out")
                return 1
            log.info("Merge: input job dirs: %s", " ".join(Path(d).name for d in merge_input_dirs))
            if missing_passes:
                # e.g. a --render-pass added to a --resume whose render marker already exists
                log.error(
                    "Merge: %s was asked for but never rendered, so the merged dataset would be "
                    "smaller than this command describes. Re-run without --resume, or delete "
                    "%s to re-run the render stage.",
                    " ".join(sorted(missing_passes)), stage_marker(base, "render"),
                )
                return 1
            if stale:
                # the gate checked only the owed passes; these would ship unchecked
                log.error(
                    "Merge: %s left by an earlier run (a dropped --render-pass) and NOT produced "
                    "by this one; merge reads every job_* dir, so delete them to ship only what "
                    "this command rendered", " ".join(stale),
                )
                return 1
        else:
            merge_input_dirs = [execution_data_dir]
        merge_cmd = [
            sys.executable,
            "scripts/datagen/merge_datasets.py",
            "--input_dirs",
            *merge_input_dirs,
            "--output_dir",
            merge_output_dir,
            "--cameras",
            *args.merge_cameras,
            "--num_workers",
            str(args.merge_num_workers),
            # Problems differing in their blocks need the union schema to stay loadable.
            *(["--union_schema"] if args.merge_union_schema else []),
        ]

        run(merge_cmd)
        shutil.copy(config_path, Path(merge_output_dir) / config_path.name)
        log.info("Copied pipeline config to %s", Path(merge_output_dir) / config_path.name)
        mark_stage_complete(base, "merge")

    # ── Annotate the merged dataset ───────────────────────────────
    # The annotator projects goals into the front camera and refuses a dataset that records
    # none, which is what vecgen writes unless it records videos or the episodes were rendered.
    if enabled["annotate"] and not render_ran and not args.vecgen_record_videos:
        log.warning("Annotate: skipped, the dataset records no camera (pixel goals need "
                    "--render-pass or --vecgen-record-videos)")
        enabled["annotate"] = False
    if enabled["annotate"]:
        log.info("=" * 60)
        log.info("Annotate: Run annotate_target_xy.py on the merged dataset")
        log.info("=" * 60)
        if not Path(merge_output_dir).is_dir():
            log.error("Annotate: merged dataset not found at %s", merge_output_dir)
            return 1
        # The annotator exits non-zero when it wrote no goal columns; without
        # them the dataset trains unconditioned, so treat that as a failure.
        result = run(
            [
                sys.executable,
                "src/toyblocks/data_annotation/annotate_target_xy.py",
                merge_output_dir,
                "-j",
                str(args.annotate_num_workers),
            ],
            check=False,
        )
        if result.returncode != 0:
            log.error("Annotation FAILED (exit %d) for %s", result.returncode, merge_output_dir)
            return 1
        mark_stage_complete(base, "annotate")

    # ── Plot sample episode (always runs after merge) ──────────────
    plot_dataset = merge_output_dir
    if Path(plot_dataset).exists():
        log.info("=" * 60)
        log.info("Plot: Plot sample episode from merged dataset")
        log.info("=" * 60)
        plot_output = str(Path(plot_dataset) / "episode_0.png")
        run(
            [
                sys.executable,
                "scripts/datagen/plot_episode.py",
                "--dataset",
                plot_dataset,
                "--episode",
                "0",
                "--output",
                plot_output,
            ]
        )
        log.info("Plot saved to %s", plot_output)

    log.info("=" * 60)
    log.info("Pipeline complete!")
    log.info("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
