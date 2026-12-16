#!/usr/bin/env python3
"""Generate push + align problems in the letter + digit + color scenes of stack_three.py.

Scene and init are those of stack_three.py: --train (default) or --val pools,
--num-blocks MIN MAX blocks with --num-letters letters and at most --max-color
color cubes, random stacking capped at --max-init-stack, every block at a random
orientation.

Goal: --num-pairs MIN MAX (default 2 3) relations (on_<side> a b), each pushing one block
flush onto a side of another, the side drawn per pair (front / back / left / right, in b's
edge frame, :mod:`toyblocks.vecgen.symbolic.sides`). The pairs share no block, and every
block in them starts on the table and clear; a scene with too few such blocks is redrawn
(--max-init-stack 1 puts every block on the table). Blocks in a push path are moved aside
first (vecgen pick + place on the table), so keep pnp_table_table when executing and
exclude the other block-moving actions (vecgen --exclude-actions) to keep the data
push + align.

Usage:
    python scripts/task_gen/push_align_scene.py --count 10 --seed 0 --preview
    python scripts/task_gen/push_align_scene.py --num-pairs 2 3 --max-init-stack 1 --count 500 --out-dir .../tasks
"""

import argparse
import random

from stack_three import DEFAULT_NUM_BLOCKS, SPLITS, SceneSamplingSpec, Split

from toyblocks.task_gen import And, OnBack, OnFront, OnLeft, OnRight
from toyblocks.task_gen.resolved_init import ResolvedInit

TABLE = "workspace_table"
INIT_RETRIES = 100
SIDE_PREDICATES = {"front": OnFront, "back": OnBack, "left": OnLeft, "right": OnRight}


class TooFewFreeBlocks(ValueError):
    """The sampled init has too few blocks on the table and clear for the pairs."""


class PushAlignSceneSpec(SceneSamplingSpec):
    """Scene spec that redraws the init until enough blocks are free for the pairs."""

    def _build_pddl(self, active_blocks):
        for _ in range(INIT_RETRIES):
            try:
                return super()._build_pddl(active_blocks)
            except TooFewFreeBlocks:
                continue
        raise RuntimeError(f"too few blocks on the table and clear after {INIT_RETRIES} inits")


def free_blocks(init: ResolvedInit, blocks: list[str]) -> list[str]:
    """Blocks that start on the table with nothing on top of them."""
    covered = {p.args[1] for p in init.predicates if p.name == "on"}
    return sorted(b for b in blocks if init.has("on_table", b, TABLE) and b not in covered)


def build_spec(
    split: Split,
    num_blocks: tuple[int, int] = DEFAULT_NUM_BLOCKS,
    num_letters: int = 4,
    max_color: int = 4,
    max_init_stack: int = 2,
    num_pairs: tuple[int, int] = (2, 3),
    block_size_range: tuple[float, float] | None = None,
    table_height_range: tuple[float, float] | None = None,
    friction_range: tuple[float, float] | None = None,
) -> PushAlignSceneSpec:
    if not 1 <= num_pairs[0] <= num_pairs[1]:
        raise ValueError(f"--num-pairs must satisfy 1 <= MIN <= MAX, got {num_pairs}")
    if num_blocks[0] < 2 * num_pairs[0]:
        raise ValueError(f"--num-blocks MIN must be at least 2 x --num-pairs MIN = {2 * num_pairs[0]}")
    spec = PushAlignSceneSpec(split, num_blocks, num_letters, max_color, max_init_stack)
    spec.init_spec.random_stacking = True
    spec.init_spec.random_ori = True

    def push_align_goal(init: ResolvedInit) -> And:
        names = sorted({p.args[0] for p in init.predicates if p.name == "ori_of"})
        candidates = free_blocks(init, names)
        if len(candidates) < 2 * num_pairs[0]:  # PushAlignSceneSpec draws a new init
            raise TooFewFreeBlocks(f"{len(candidates)} blocks start on the table and clear")
        k = random.randint(num_pairs[0], min(num_pairs[1], len(candidates) // 2))
        chosen = random.sample(candidates, 2 * k)
        preds = [
            SIDE_PREDICATES[random.choice(sorted(SIDE_PREDICATES))](chosen[2 * i], chosen[2 * i + 1])
            for i in range(k)
        ]
        return And(*preds)

    spec.goal = push_align_goal
    if block_size_range is not None:
        spec.block_size_range = block_size_range
    if table_height_range is not None:
        spec.table_height_range = table_height_range
    if friction_range is not None:
        spec.friction_range = friction_range
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate push + align problems in letter + digit + color scenes")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument("--train", dest="split", action="store_const", const="train", default="train",
                             help="Training pools of stack_three.py (default)")
    split_group.add_argument("--val", dest="split", action="store_const", const="val",
                             help="Validation pools of stack_three.py")
    parser.add_argument("--num-pairs", type=int, nargs=2, default=[2, 3], metavar=("MIN", "MAX"),
                        help="Push + align relations per problem, uniform in [MIN, MAX] (default: 2 3)")
    parser.add_argument("--num-blocks", type=int, nargs=2, default=list(DEFAULT_NUM_BLOCKS), metavar=("MIN", "MAX"),
                        help="Blocks per scene, drawn with weight proportional to the count (default: 4 10)")
    parser.add_argument("--num-letters", type=int, default=4, help="Letter blocks in every scene (default: 4)")
    parser.add_argument("--max-color", type=int, default=4, help="Max color cubes per scene (default: 4)")
    parser.add_argument("--max-init-stack", type=int, default=2,
                        help="Tallest init tower in blocks; 1 puts every block on the table (default: 2)")
    parser.add_argument("--block-size-range", type=float, nargs=2, default=[0.03, 0.05], metavar=("MIN", "MAX"),
                        help="block edge length range (m); MIN = MAX for a fixed size (default 0.03 0.05)")
    parser.add_argument("--table-height-range", type=float, nargs=2, default=[-0.05, 0.05], metavar=("MIN", "MAX"),
                        help="table height offset range (m) (default -0.05 0.05)")
    parser.add_argument("--friction-range", type=float, nargs=2, default=[0.5, 0.5], metavar=("MIN", "MAX"),
                        help="block friction range (default 0.5 0.5)")
    parser.add_argument("--num_distractors", type=int, default=0, help="Ignored; accepted for the datagen pipeline")
    parser.add_argument("--preview", action="store_true", help="Print one PDDL without writing")
    args = parser.parse_args()

    spec = build_spec(
        SPLITS[args.split],
        num_blocks=(args.num_blocks[0], args.num_blocks[1]),
        num_letters=args.num_letters,
        max_color=args.max_color,
        max_init_stack=args.max_init_stack,
        num_pairs=(args.num_pairs[0], args.num_pairs[1]),
        block_size_range=tuple(args.block_size_range) if args.block_size_range else None,
        table_height_range=tuple(args.table_height_range) if args.table_height_range else None,
        friction_range=tuple(args.friction_range) if args.friction_range else None,
    )
    if args.preview:
        if args.seed is not None:
            random.seed(args.seed)
        print(spec.preview())
        return
    spec.generate(count=args.count, out_dir=args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
