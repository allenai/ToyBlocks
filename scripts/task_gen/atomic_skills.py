#!/usr/bin/env python3
"""Generate single atomic-skill problems in the stack_three.py letter + digit + color scenes.

Scene: drawn like stack_three.py -- --num-blocks MIN MAX blocks (default 10 10) with
exactly --num-letters letter blocks (default 4), at most --max-color color cubes
(default 4) and digit blocks for the rest, all from the --train / --val split pools.
Init towers are capped at --max-init-stack blocks and every block gets a random
orientation (or one drawn from --init-ori).

Splits (--train, the default, or --val) are stack_three.SPLITS:
    train: letters C D E F G H J K L M N P Q S U V W X Y Z, digits 1 3 5,
           colors red blue green white
    val:   letters A R O B T I, digits 2 4, colors yellow pink gray purple
--colors narrows the split's colors (e.g. --colors red green blue).

Each problem asks for exactly one atomic skill on one block. Problem i gets skill
--skills[i % len(--skills)], so --count 8N with the default 8 skills yields N of each:

    pnp            X on table and clear, Y clear      -> (on X Y) (clear X)
    pnp_table      X clear on top of Y, Y on table     -> (on_table X) (clear X)
    flip_forward   G on table and clear, ori o        -> (ori_of G forward(o)) (clear G)
    flip_backward  ... backward(o)
    flip_left      ... left_flip(o)
    flip_right     ... right_flip(o)
    rotate_cw      G on table and clear, ori o        -> (ori_of G cw(o)) (clear G)
    rotate_ccw     ... ccw(o)

X and Y are any scene blocks; G is always a glyph block (a color cube looks the
same after a flip or rotate).

Usage:
    python scripts/task_gen/atomic_skills.py --count 8 --seed 0 --preview
    python scripts/task_gen/atomic_skills.py --train --count 512 --out-dir .../tasks --seed 42
    python scripts/task_gen/atomic_skills.py --val --count 512 --out-dir .../tasks --seed 43
"""

import argparse
import dataclasses
import random

from toyblocks.task_gen.height_capped_spec import HeightCappedSpec
from stack_three import COLOR_CUBES, SPLITS, SceneSamplingSpec, Split

from toyblocks.task_gen import And, Block, Clear, On, OnTable, OriOf, Pred, ProblemSpec
from toyblocks.task_gen.orientations import ORIENTATIONS, flip, yaw
from toyblocks.task_gen.resolved_init import ResolvedInit

#: Flip skills -> direction key in ``FLIP_TABLES``.
FLIP_SKILLS: dict[str, str] = {
    "flip_forward": "forward",
    "flip_backward": "backward",
    "flip_left": "left_flip",
    "flip_right": "right_flip",
}
#: Rotate skills -> yaw direction.
ROTATE_SKILLS: dict[str, str] = {"rotate_cw": "cw", "rotate_ccw": "ccw"}
SKILLS: tuple[str, ...] = ("pnp", "pnp_table", *FLIP_SKILLS, *ROTATE_SKILLS)
DEFAULT_NUM_BLOCKS: tuple[int, int] = (10, 10)


class AtomicSkillSpec(SceneSamplingSpec):
    """stack_three.py scenes with a one-skill goal, cycling through ``skills`` per problem."""

    def __init__(
        self,
        split: Split,
        num_blocks: tuple[int, int],
        num_letters: int,
        max_color: int,
        max_init_stack: int,
        skills: list[str],
        init_oris: list[str] | None = None,
    ) -> None:
        super().__init__(split, num_blocks, num_letters, max_color, max_init_stack, init_oris=init_oris)
        self.skills = skills
        self._num_built = 0
        #: (skill, target block, other block or None) of the current problem.
        self.task: tuple[str, str, str | None] | None = None

    def _build_init(self, active_blocks: list[Block]):
        """Pin the target's placement for this problem's skill, then sample the rest of the scene."""
        skill = self.skills[self._num_built % len(self.skills)]
        self._num_built += 1
        names = [b.name for b in active_blocks]
        glyphs = [n for n in names if n not in self.color_names]

        parts: list[Pred] = []
        if skill == "pnp":
            target, place_on = random.sample(names, 2)
            parts += [OnTable(target), Clear(target), Clear(place_on)]
            self.task = (skill, target, place_on)
        elif skill == "pnp_table":
            target, below = random.sample(names, 2)
            parts += [On(target, below), Clear(target), OnTable(below)]
            self.task = (skill, target, below)
        else:
            target = random.choice(glyphs)
            parts += [OnTable(target), Clear(target)]
            self.task = (skill, target, None)
        if self.init_oris:
            # An explicit ori_of keeps ProblemSpec from drawing a random one for that block.
            parts += [OriOf(n, random.choice(self.init_oris)) for n in names]
        self.init_spec.predicates = And(*parts)
        # Skip SceneSamplingSpec._build_init: it would overwrite the init with its isolate setup.
        return HeightCappedSpec._build_init(self, active_blocks)


def build_spec(
    split: Split,
    skills: list[str],
    num_blocks: tuple[int, int] = DEFAULT_NUM_BLOCKS,
    num_letters: int = 4,
    max_color: int = 4,
    max_init_stack: int = 2,
    init_oris: list[str] | None = None,
    block_size_range: tuple[float, float] | None = None,
    table_height_range: tuple[float, float] | None = None,
    friction_range: tuple[float, float] | None = None,
) -> ProblemSpec:
    lo, hi = num_blocks
    if lo > hi or lo < max(2, num_letters):
        raise ValueError("--num-blocks must satisfy max(2, --num-letters) <= MIN <= MAX")
    if num_letters < 1:
        raise ValueError("flip / rotate need at least one glyph block per scene; raise --num-letters")
    if num_letters > len(split.letters):
        raise ValueError(f"--num-letters exceeds the split's {len(split.letters)} letters")
    if hi - num_letters > min(max_color, len(split.colors)) + len(split.digits):
        raise ValueError("not enough digits / colors in the split for --num-blocks MAX")
    unknown = sorted(set(init_oris or ()) - set(ORIENTATIONS))
    if unknown:
        raise ValueError(f"--init-ori: unknown orientation(s) {unknown}; expected o1..o{len(ORIENTATIONS)}")
    spec = AtomicSkillSpec(split, num_blocks, num_letters, max_color, max_init_stack, skills, init_oris)
    spec.init_spec.random_stacking = True
    spec.init_spec.random_ori = True

    def skill_goal(init: ResolvedInit) -> And:
        assert spec.task is not None
        skill, target, other = spec.task
        if skill == "pnp":
            assert other is not None
            return And(On(target, other), Clear(target))
        if skill == "pnp_table":
            return And(OnTable(target), Clear(target))
        init_ori = init.arg("ori_of", target)
        if skill in FLIP_SKILLS:
            goal_ori = flip(init_ori, FLIP_SKILLS[skill])
        else:
            goal_ori = yaw(init_ori, ROTATE_SKILLS[skill])
        return And(OriOf(target, goal_ori), Clear(target))

    spec.goal = skill_goal
    if block_size_range is not None:
        spec.block_size_range = block_size_range
    if table_height_range is not None:
        spec.table_height_range = table_height_range
    if friction_range is not None:
        spec.friction_range = friction_range
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate single atomic-skill problems in letter + digit + color scenes")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument("--train", dest="split", action="store_const", const="train", default="train",
                             help="Training pools: letters minus A R O B T I, digits 1 3 5, colors red blue green white (default)")
    split_group.add_argument("--val", dest="split", action="store_const", const="val",
                             help="Validation pools: letters A R O B T I, digits 2 4, colors yellow pink gray purple")
    parser.add_argument("--colors", nargs="+", default=None, choices=list(COLOR_CUBES),
                        help="Color cubes to draw from instead of the split's (default: the split's colors)")
    parser.add_argument("--skills", nargs="+", default=list(SKILLS), choices=list(SKILLS),
                        help="Skills cycled through problem by problem (default: all 8)")
    parser.add_argument("--num-blocks", type=int, nargs=2, default=list(DEFAULT_NUM_BLOCKS), metavar=("MIN", "MAX"),
                        help="Blocks per scene, drawn with weight proportional to the count (default: 10 10)")
    parser.add_argument("--num-letters", type=int, default=4, help="Letter blocks in every scene (default: 4)")
    parser.add_argument("--max-color", type=int, default=4, help="Max color cubes per scene (default: 4)")
    parser.add_argument("--max-init-stack", type=int, default=2,
                        help="Tallest init tower in blocks; 1 puts every block on the table (default: 2)")
    parser.add_argument("--init-ori", nargs="+", default=None, metavar="ORI",
                        help="Initial orientation(s) drawn uniformly per block (default: uniform over all 24)")
    parser.add_argument("--block-size-range", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    parser.add_argument("--table-height-range", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    parser.add_argument("--friction-range", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    parser.add_argument("--num_distractors", type=int, default=0, help="Ignored; accepted for the datagen pipeline")
    parser.add_argument("--preview", action="store_true", help="Print one PDDL per skill without writing")
    args = parser.parse_args()

    split = SPLITS[args.split]
    if args.colors is not None:
        split = dataclasses.replace(split, colors=tuple(args.colors))
    spec = build_spec(
        split,
        args.skills,
        num_blocks=(args.num_blocks[0], args.num_blocks[1]),
        num_letters=args.num_letters,
        max_color=args.max_color,
        max_init_stack=args.max_init_stack,
        init_oris=args.init_ori,
        block_size_range=tuple(args.block_size_range) if args.block_size_range else None,
        table_height_range=tuple(args.table_height_range) if args.table_height_range else None,
        friction_range=tuple(args.friction_range) if args.friction_range else None,
    )
    if args.preview:
        if args.seed is not None:
            random.seed(args.seed)
        for _ in args.skills:
            print(f"; skill = {spec.skills[spec._num_built % len(spec.skills)]}")
            print(spec.preview())
        return
    spec.generate(count=args.count, out_dir=args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
