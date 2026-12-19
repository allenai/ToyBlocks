"""The live symbolic state the oracle checks its plan against, and the replan problem.

The oracle plans once with FF and then only checks each step's *new* facts. When the
world drifts from the plan (a missed or out-of-order skill, a dropped block), the
remaining steps can name a block that is stacked or covered. These helpers read the
facts that matter for that -- ``on`` / ``on_table`` / ``clear`` / ``ori_of`` -- off the
live sim with the success gate's own checks (:mod:`pddl_goal_tensor_conversions`), test
a plan step's preconditions against them, and build a corrected ``:init`` to re-plan
from. Everything but :func:`read_live_state` is pure.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

# Facts the sim can tell us, replaced wholesale on a re-plan. Everything else in the
# plan's expected state (static tables, ``initialized``, obstruction / side facts) is
# kept: those cannot be read reliably off the poses.
OBSERVED_PREDICATES = frozenset({"on", "on_table", "clear", "ori_of"})
# Geometric facts vecgen datagen derives from the block poses before planning
# (:func:`toyblocks.vecgen.symbolic.derived.derived_facts`): replaced on a re-plan when
# the live ones are given, since the plan's copies describe where the blocks started.
DERIVED_PREDICATES = frozenset(
    {"cant_flip", "reorient_obstructs", "cant_rotate", "rotate_obstructs"}
)
# Gripper-side facts reset on a re-plan: it happens at a skill boundary, hand empty.
GRIPPER_PREDICATES = frozenset({"handempty", "holding", "at"})
PNP_ACTIONS = ("move_to_side", "move_to_center")
_COMPLEX_GOAL = re.compile(r"\(\s*(exists|forall|or|imply)\b", re.IGNORECASE)


def norm_fact(fact: str) -> str:
    """``"(on_table  a t )"`` -> ``"(on_table a t)"``; the oracle's FF-state parser leaves a
    space in zero-arity facts (``"(initialized )"``), which PDDL would not round-trip."""
    return "(" + " ".join(fact.strip().strip("()").split()).lower() + ")"


def fact(pred: str, args: Sequence[str]) -> str:
    return norm_fact(f"({pred} {' '.join(args)})")


def parse_fact(text: str) -> tuple[str, tuple[str, ...]]:
    parts = norm_fact(text)[1:-1].split()
    return parts[0], tuple(parts[1:])


def flat_goal_literals(problem_text: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The goal's grounded positive literals, when the goal is a plain conjunction.

    Empty for ``exists`` / ``forall`` / ``or`` goals: their literals are not each
    required, and FF compiles such goals into a final ``REACH-GOAL`` action anyway, so
    the plan's last real action has a printed after-state.
    """
    from toyblocks.tamp.blocks.template.codegen import (
        extract_goal_block,
        parse_pddl_goal_from_text,
    )

    if _COMPLEX_GOAL.search(extract_goal_block(problem_text)):
        return ()
    out = []
    for p in parse_pddl_goal_from_text(problem_text):
        args = tuple(a.lower() for a in p.get("args", []))
        if p.get("negated") or any(a.startswith("?") for a in args):
            continue
        out.append((str(p["name"]).lower(), args))
    return tuple(out)


def replace_init(problem_text: str, facts: Iterable[str]) -> str:
    """``problem_text`` with its ``(:init ...)`` body replaced by ``facts``."""
    m = re.search(r"\(:init\b", problem_text, re.IGNORECASE)
    if not m:
        raise ValueError("problem has no (:init ...) section")
    depth, i = 0, m.start()
    while i < len(problem_text):
        if problem_text[i] == "(":
            depth += 1
        elif problem_text[i] == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    if depth:
        raise ValueError("unbalanced (:init ...) section")
    body = "\n".join(f"        {f}" for f in sorted(facts))
    return problem_text[: m.start()] + f"(:init\n{body}\n    )" + problem_text[i + 1 :]


@dataclass
class LiveState:
    """What the sim shows for the problem's blocks."""

    support: dict[str, str | None] = field(default_factory=dict)  # block -> block it is on
    on_table: set[str] = field(default_factory=set)
    ori: dict[str, str] = field(default_factory=dict)  # only blocks within an orientation's tolerance

    def above(self, block: str) -> list[str]:
        return sorted(b for b, s in self.support.items() if s == block)

    def clear(self, block: str) -> bool:
        return not self.above(block)


def read_live_state(base_env: Any, env_index: int, blocks: Sequence[str]) -> LiveState:
    """``on`` / ``on_table`` / ``ori_of`` for ``blocks`` in env ``env_index``, with the success
    gate's checks. A block is on the highest block it is ``on``, and on the table when it is
    on no block (blocks never leave the table in these tasks; vecgen's live re-plan does
    the same), so a tilted block still gets a support FF can pick it from."""
    from toyblocks.tamp.blocks.pddl_goal_tensor_conversions import (
        ORI_QUATERNIONS,
        goal_conjunct_holds,
        goal_ori_of,
        root_pose_host,
    )

    def holds(pred: str, *args: str) -> bool:
        return goal_conjunct_holds(base_env, env_index, pred, args)

    z = {b: float(root_pose_host(base_env, b)[env_index, 2]) for b in blocks}
    live = LiveState()
    for a in blocks:
        below = [b for b in blocks if b != a and holds("on", a, b)]
        live.support[a] = max(below, key=z.__getitem__) if below else None
        if live.support[a] is None:
            live.on_table.add(a)
        faces = [label for label in ORI_QUATERNIONS if holds("ori_of", a, label)]
        if len(faces) > 1:
            # H / I / O under set_symmetric_glyph_ori_of: ori_of also holds for the face
            # turned 180 degrees about x. Plan from the block's own face, the exact match,
            # not that twin (a rotate would otherwise become a pair of flips).
            exact = [f for f in faces if bool(goal_ori_of(base_env, (a, f))[env_index])]
            faces = exact or faces
        if faces:
            live.ori[a] = faces[0]
    return live


def step_violations(
    action: str, obj: str, target: str | None, live: LiveState, faces: tuple[str, str] | None = None
) -> list[str]:
    """Preconditions of a plan step the live world breaks (the domain requires a clear pick
    block and a clear place target; rotate / reorient also need the block on the table).

    ``faces``: a rotate / reorient step's (start, end) orientation. The block must show one
    of them (end: already turned, waiting for the step to close); any other orientation the
    sim can classify means the step cannot reach its end face (e.g. a place set the block
    down yawed a quarter turn), so the plan is stale."""
    why = []
    if obj and obj in live.support:
        if not live.clear(obj):
            why.append(f"{obj} is not clear ({', '.join(live.above(obj))} on it)")
        if action in ("rotate", "reorient") and live.support[obj] is not None:
            why.append(f"{obj} is stacked on {live.support[obj]}")
        if faces and obj in live.ori and live.ori[obj] not in faces:
            why.append(f"{obj} is in {live.ori[obj]}, not {faces[0]} (or {faces[1]})")
    if target and target in live.support and not live.clear(target):
        why.append(f"place target {target} is not clear ({', '.join(live.above(target))} on it)")
    return why


def skill_blockers(action: str, block: str, direction: str, derived: Iterable[str]) -> list[str]:
    """Why datagen's flip / rotate rules forbid ``action`` (``rotate`` / ``reorient``) on
    ``block`` in ``direction`` where the blocks stand now (``derived``: the live
    :data:`DERIVED_PREDICATES` facts), e.g. a place set it down against a neighbour."""
    facts = {parse_fact(f) for f in derived}
    if action == "rotate":
        cant, obstructs = ("cant_rotate", (block,)), "rotate_obstructs"
    elif action == "reorient":
        cant, obstructs = ("cant_flip", (block, direction)), "reorient_obstructs"
    else:
        return []
    why = [f"{block} cannot {action} {direction} from where it stands"] if cant in facts else []
    near = sorted(a[0] for p, a in facts if p == obstructs and a[1:] == (block, direction))
    if near:
        why.append(f"{', '.join(near)} too close for {block} to {action} {direction}")
    return why


def corrected_init(
    expected: Iterable[str],
    live: LiveState,
    table: str,
    gripper: str,
    derived: Iterable[str] | None = None,
) -> list[str]:
    """The plan's expected state with the observed facts replaced by the live ones.

    Observed facts are dropped for every block the sim reports on; an orientation the
    sim cannot classify (block tilted past tolerance) keeps the expected one. With
    ``derived`` (the live :data:`DERIVED_PREDICATES` facts), the expected ones are replaced
    by it.
    """
    blocks = set(live.support)
    out = set(map(norm_fact, derived or ()))
    for f in map(norm_fact, expected):
        pred, args = parse_fact(f)
        if pred in GRIPPER_PREDICATES or (derived is not None and pred in DERIVED_PREDICATES):
            continue
        if pred in OBSERVED_PREDICATES and args and args[0] in blocks:
            if pred != "ori_of" or args[0] in live.ori:
                continue
        out.add(f)
    for b in blocks:
        if live.support[b] is not None:
            out.add(fact("on", (b, live.support[b])))
        elif b in live.on_table:
            out.add(fact("on_table", (b, table)))
        if live.clear(b):
            out.add(fact("clear", (b,)))
        if b in live.ori:
            out.add(fact("ori_of", (b, live.ori[b])))
    out.add(fact("handempty", (gripper,)))
    return sorted(out)


def blocks_and_table(expected: Iterable[str]) -> tuple[list[str], str]:
    """Problem blocks (every block has an ``ori_of``) and the table name, from a state."""
    blocks, table = set(), "workspace_table"
    for f in expected:
        pred, args = parse_fact(f)
        if pred == "ori_of" and args:
            blocks.add(args[0])
        elif pred == "on_table" and len(args) == 2:
            table = args[1]
    return sorted(blocks), table
