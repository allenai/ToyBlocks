#!/usr/bin/env python3
"""Pick single-action episodes from a merged atomic_skills.py run, N per skill.

vecgen writes several problems into one ``problem_grp_*`` dataset, so selection is
per episode of the merged dataset (merge_datasets.py output), not per problem dir.
Each episode is read from the per-frame ``action.high_level_action`` /
``action.high_level_args`` columns and accepted only if its plan, ignoring
``init`` / ``move_to`` / ``done``, is exactly one action on the goal block:

    pnp_table_block  -> pnp
    pnp_block_table  -> pnp_table
    reorient <dir>   -> flip_forward / flip_backward / flip_left / flip_right
    rotate <dir>     -> rotate_cw / rotate_ccw
    push_align_<side> -> push align (with both a push_traj and an align_traj segment)

so plans that also push (push_to_right, push_next_to), isolate, align,
move_to_side / move_to_center, or re-place the block first (pnp_table_table)
are dropped. Rotates are also dropped unless the goal block turns
--min_rotate_deg..--max_rotate_deg (default 45..90) between the first and last
frame (``observation.state.object_pose.<block>``): the +-30 deg spawn yaw makes a
nominal 90 deg rotate turn 60..120 deg, and past 90 deg it is split into an align
twist plus the 90 deg step. vecgen also splits some rotates under 90 deg into
several grasp-and-twist steps, so rotates whose gripper closes (> GRIP_CLOSED) in more
than --max_rotate_twists (default 1) ``rotate_traj`` segments are dropped too, whether or
not each twist turns the block (vecgen's idle second sub-step keeps the gripper open).

--per_skill episodes are drawn per skill round-robin over source problems (one
from every problem before a second from any) and written to --out as
``{source_dataset, skills, episodes}``, the episode_selection.json layout of the
oct23 balanced125 datasets, with the same skill labels (stack, unstack,
flip forward, ..., rotate ccw).

Usage:
    python scripts/datagen/select_atomic_episodes.py \
        --dataset_dir data/datasets/merged/train/<exp> --out .../<exp>_balanced125_selection.json \
        --per_skill 125 --min_rotate_deg 45 --max_rotate_deg 90 --max_rotate_twists 1 --seed 0
"""

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

#: High-level actions that are bookkeeping, not a skill.
IGNORED_ACTIONS: set[str] = {"", "init", "done", "move_to"}
#: reorient flip_dir -> skill label (the oct23 balanced125 episode_selection.json labels).
FLIP_SKILLS: dict[str, str] = {
    "forward": "flip forward",
    "backward": "flip backward",
    "left_flip": "flip left",
    "right_flip": "flip right",
}
SKILLS: list[str] = ["stack", "unstack", *FLIP_SKILLS.values(), "rotate cw", "rotate ccw", "push align"]
COLUMNS: list[str] = [
    "episode_index", "action.high_level_action", "action.high_level_args", "action.low_level_action",
    "observation.state.gripper_position", "pddl_goal", "source_problem",
]
POSE_PREFIX = "observation.state.object_pose."
GOAL_PRED = re.compile(r"\((on|on_table|ori_of|on_front|on_back|on_left|on_right)\s+(\S+)")
#: Low-level segments a push_align episode must have: one push and one align each (vecgen skips
#: the push when the align policy alone reaches the goal).
PUSH_ALIGN_PHASES: tuple[str, ...] = ("push_traj", "align_traj")
#: Low-level label of a rotate's grasp-and-twist segment.
TWIST_ACTION = "rotate_traj"
#: Gripper position above which a twist segment has closed on the block (idle segments stay < 0.05).
GRIP_CLOSED = 0.1


def plan_of(frames: pd.DataFrame) -> list[tuple[str, list[str]]]:
    """Collapse per-frame high-level actions to the plan, dropping bookkeeping actions."""
    plan: list[tuple[str, list[str]]] = []
    prev: tuple[str, str] | None = None
    for name, args in zip(frames["action.high_level_action"], frames["action.high_level_args"]):
        if (name, args) == prev:
            continue
        prev = (name, args)
        if name not in IGNORED_ACTIONS:
            plan.append((name, json.loads(args) if args else []))
    return plan


def classify(frames: pd.DataFrame) -> tuple[str | None, str, str | None]:
    """Return (skill, reason, target): the skill when the episode is one atomic action, else None and why."""
    plan = plan_of(frames)
    if len(plan) != 1:
        return None, ("actions:" + "+".join(name for name, _ in plan)) if plan else "empty_plan", None
    name, args = plan[0]
    goal = GOAL_PRED.search(str(frames["pddl_goal"].iloc[0]))
    goal_block = goal.group(2) if goal else None
    if name == "pnp_table_block":
        skill, target = "stack", args[1]
    elif name == "pnp_block_table":
        skill, target = "unstack", args[1]
    elif name == "reorient":
        skill, target = FLIP_SKILLS[args[2]], args[1]
    elif name == "rotate":
        skill, target = f"rotate {args[2]}", args[1]
    elif name.startswith("push_align_"):
        low_level = set(frames["action.low_level_action"])
        if not all(phase in low_level for phase in PUSH_ALIGN_PHASES):
            return None, "push_align_without_push", None
        skill, target = "push align", args[1]
    else:
        return None, f"actions:{name}", None
    if target != goal_block:
        return None, "wrong_block", None
    return skill, skill, target


def turned_deg(poses: np.ndarray) -> float:
    """Angle (deg) the block turned between the first and last frame; poses are (T, 7) x y z qw qx qy qz."""
    q0, q1 = poses[0, 3:7], poses[-1, 3:7]
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(q0, q1))))))


def twist_count(gripper: np.ndarray, low_level: list[str]) -> int:
    """Twist segments (contiguous ``rotate_traj`` frames) in which the gripper closes above GRIP_CLOSED."""
    count, start = 0, None
    for i, name in enumerate([*low_level, ""]):
        if name == TWIST_ACTION and start is None:
            start = i
        elif name != TWIST_ACTION and start is not None:
            count += int(gripper[start:i].max() > GRIP_CLOSED)
            start = None
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Select single-action atomic-skill episodes, N per skill")
    parser.add_argument("--dataset_dir", type=Path, required=True, help="Merged LeRobot dataset of an atomic run")
    parser.add_argument("--out", type=Path, required=True, help="Selection JSON to write")
    parser.add_argument("--per_skill", type=int, default=125, help="Episodes to keep per skill (default: 125)")
    parser.add_argument("--min_rotate_deg", type=float, default=45.0,
                        help="Drop rotates whose goal block turns less than this (default: 45)")
    parser.add_argument("--max_rotate_deg", type=float, default=90.0,
                        help="Drop rotates whose goal block turns more than this (default: 90)")
    parser.add_argument("--max_rotate_twists", type=int, default=1,
                        help="Drop rotates whose gripper closes in more twist segments than this (default: 1)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for choosing among accepted episodes")
    args = parser.parse_args()

    accepted: dict[str, list[tuple[int, str]]] = defaultdict(list)
    reasons: Counter[str] = Counter()
    rotate_deg: dict[int, float] = {}
    rotate_twists: dict[int, int] = {}
    # Merged data can split an episode across two files: carry the last episode of each file
    # over to the next so every episode is classified on all of its frames.
    carry: pd.DataFrame | None = None
    files = sorted((args.dataset_dir / "data").glob("*/*.parquet"))
    for i, f in enumerate(files):
        pose_cols = [c for c in pq.read_schema(f).names if c.startswith(POSE_PREFIX)]
        frames = pd.read_parquet(f, columns=COLUMNS + pose_cols)
        if carry is not None:
            frames = pd.concat([carry, frames], ignore_index=True)
        groups = list(frames.groupby("episode_index", sort=True))
        if i < len(files) - 1:
            carry = groups.pop()[1]
        for ep_idx, ep in groups:
            skill, reason, target = classify(ep)
            if skill is not None and skill.startswith("rotate "):
                poses = np.stack(ep[POSE_PREFIX + target].to_numpy())
                deg = turned_deg(poses)
                gripper = ep["observation.state.gripper_position"].to_numpy(dtype=float)
                twists = twist_count(gripper, ep["action.low_level_action"].tolist())
                rotate_deg[int(ep_idx)] = deg
                rotate_twists[int(ep_idx)] = twists
                if deg > args.max_rotate_deg:
                    skill, reason = None, "rotate_over_max_deg"
                elif deg < args.min_rotate_deg:
                    skill, reason = None, "rotate_under_min_deg"
                elif twists > args.max_rotate_twists:
                    skill, reason = None, "rotate_too_many_twists"
            reasons[reason] += 1
            if skill is not None:
                accepted[skill].append((int(ep_idx), str(ep["source_problem"].iloc[0])))

    rng = random.Random(args.seed)
    selected: dict[str, list[int]] = {}
    num_problems: dict[str, int] = {}
    for skill in SKILLS:
        by_problem: dict[str, list[int]] = defaultdict(list)
        for ep_idx, problem in accepted.get(skill, []):
            by_problem[problem].append(ep_idx)
        queues = list(by_problem.values())
        rng.shuffle(queues)
        for q in queues:
            rng.shuffle(q)
        # Round-robin: one episode from every problem before a second from any.
        picked: list[int] = []
        used = 0
        while len(picked) < args.per_skill and any(queues):
            for q in queues:
                if q and len(picked) < args.per_skill:
                    picked.append(q.pop())
            # The first pass takes one episode from each problem it reaches.
            used = used or len(picked)
        selected[skill] = sorted(picked)
        num_problems[skill] = used

    skill_of = {ep: skill for skill, eps in selected.items() for ep in eps}
    selection = {
        "source_dataset": str(args.dataset_dir.resolve()),
        "skills": selected,
        "episodes": [
            {"episode_index": i, "source_episode_index": ep, "skill": skill_of[ep]}
            for i, ep in enumerate(sorted(skill_of))
        ],
        "filters": {
            "per_skill": args.per_skill,
            "min_rotate_deg": args.min_rotate_deg,
            "max_rotate_deg": args.max_rotate_deg,
            "max_rotate_twists": args.max_rotate_twists,
            "seed": args.seed,
        },
        "accepted": {s: len(accepted.get(s, [])) for s in SKILLS},
        "selected_problems": num_problems,
        "reasons": dict(reasons.most_common()),
        "rotate_deg": {str(ep): round(d, 2) for ep, d in sorted(rotate_deg.items())},
        "rotate_twists": {str(ep): n for ep, n in sorted(rotate_twists.items())},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selection, indent=2))
    print(json.dumps({k: selection[k] for k in ("accepted", "reasons")}, indent=2))
    print(json.dumps({s: f"{len(e)} episodes from {num_problems[s]} problems" for s, e in selected.items()}, indent=2))
    short = {s: len(e) for s, e in selected.items() if len(e) < args.per_skill}
    if short:
        print(f"WARNING: fewer than {args.per_skill} episodes for {short}")


if __name__ == "__main__":
    main()
