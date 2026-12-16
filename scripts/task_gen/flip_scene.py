#!/usr/bin/env python3
"""Generate flip problems in the letter + digit + color scenes of stack_three.py.

Scene and init are those of stack_three.py: --train (default) or --val pools,
--num-blocks MIN MAX blocks with --num-letters letters and at most --max-color
color cubes, random stacking capped at --max-init-stack, every block at a random
orientation.

Goal: --num-targets MIN MAX letter or digit blocks (default 2 3), each starting on
the table and clear (reorient's precondition), tipped over by one flip each:
(clear T) (ori_of T o2) with o2 = flip(o, d), o being T's initial orientation and d
drawn per block from --direction (forward, backward, left_flip, right_flip, or any).
A scene with fewer than MIN such blocks is redrawn; --max-init-stack 1 puts every
block on the table. --num-towers MIN MAX instead builds exactly n background towers
(n uniform in [MIN, MAX], each 2 to --max-init-stack blocks tall) from the other blocks,
keeping as many glyph blocks as the --num-targets MAX on the table and clear; when the towers need
more blocks than the drawn count, the scene grows by extra letters. Color cubes look the
same in every orientation and are never the target. To keep the data flip-only, exclude the other block-moving actions when
executing (vecgen --exclude-actions), so a scene that flips alone cannot solve fails
instead of becoming a pick-and-place episode.

Usage:
    python scripts/task_gen/flip_scene.py --count 10 --seed 0 --preview
    python scripts/task_gen/flip_scene.py --num-targets 2 3 --max-init-stack 1 --count 640 --out-dir .../tasks
"""

import argparse
import random

from stack_three import DEFAULT_NUM_BLOCKS, SPLITS, SceneSamplingSpec, Split

from toyblocks.task_gen import And, Block, Clear, On, OnTable, OriOf
from toyblocks.task_gen.orientations import flip
from toyblocks.task_gen.predicates import Pred
from toyblocks.task_gen.resolved_init import ResolvedInit

TABLE = "workspace_table"
INIT_RETRIES = 100
FLIP_DIRECTIONS = ("forward", "backward", "left_flip", "right_flip")


class TooFewFlippableBlocks(ValueError):
    """The sampled init has too few letter or digit blocks on the table and clear."""


class TowerSceneSpec(SceneSamplingSpec):
    """SceneSamplingSpec with an optional fixed number of background towers.

    With ``num_towers`` set, every problem draws n towers (n uniform in ``num_towers``), each
    2 to ``max_init_stack`` blocks tall, built from random blocks other than ``num_free``
    glyph blocks that stay on the table and clear (the targets' pool). The block count is
    the usual draw, raised (with extra letters) to fit the towers plus ``num_free``.
    Without it, the init is stack_three's random stacking capped at ``max_init_stack``.
    """

    def __init__(
        self,
        split: Split,
        num_blocks: tuple[int, int],
        num_letters: int,
        max_color: int,
        max_init_stack: int,
        num_towers: tuple[int, int] | None = None,
        num_free: int = 0,
    ) -> None:
        super().__init__(split, num_blocks, num_letters, max_color, max_init_stack)
        self.num_towers = num_towers
        self.num_free = num_free
        #: The current problem's tower heights (``num_towers`` mode).
        self.tower_heights: list[int] = []

    def _sample_active_blocks(self) -> list[Block]:
        if self.num_towers is None:
            return super()._sample_active_blocks()
        tallest = max(2, self.max_stack_height or 2)
        n_towers = random.randint(self.num_towers[0], self.num_towers[1])
        self.tower_heights = [random.randint(2, tallest) for _ in range(n_towers)]
        counts = list(range(self.num_blocks[0], self.num_blocks[1] + 1))
        drawn = random.choices(counts, weights=[float(c) for c in counts])[0]
        total = max(drawn, sum(self.tower_heights) + self.num_free)
        n_letters = max(self.num_letters, total - len(self.split.digits) - min(self.max_color, len(self.split.colors)))
        saved = (self.num_blocks, self.num_letters)
        self.num_blocks, self.num_letters = (total, total), n_letters
        try:
            return super()._sample_active_blocks()
        finally:
            self.num_blocks, self.num_letters = saved

    def _random_stacking(self, blocks: list[str], explicit_clear: set[str]) -> list[Pred]:
        if self.num_towers is None:
            return super()._random_stacking(blocks, explicit_clear)
        free = set(random.sample([b for b in blocks if b in self.glyph_of], self.num_free))
        pool = random.sample([b for b in blocks if b not in free], sum(self.tower_heights))
        towers: list[list[str]] = []
        for h in self.tower_heights:
            towers.append(pool[:h])
            pool = pool[h:]
        in_tower = {b for t in towers for b in t}
        preds: list[Pred] = [OnTable(b, TABLE) for b in blocks if b not in in_tower]
        for tower in towers:
            preds.append(OnTable(tower[0], TABLE))
            preds += [On(top, below) for below, top in zip(tower, tower[1:], strict=False)]
        tops = {t[-1] for t in towers}
        preds += [Clear(b) for b in blocks if (b not in in_tower or b in tops) and b not in explicit_clear]
        return preds


class FlipSceneSpec(TowerSceneSpec):
    """Scene spec that redraws the init until enough glyph blocks can be flipped."""

    def _build_pddl(self, active_blocks):
        for _ in range(INIT_RETRIES):
            try:
                return super()._build_pddl(active_blocks)
            except TooFewFlippableBlocks:
                continue
        raise RuntimeError(f"too few flippable letter or digit blocks after {INIT_RETRIES} inits")


def flippable_glyph_blocks(init: ResolvedInit, glyph_blocks: set[str]) -> list[str]:
    """Glyph blocks that start on the table with nothing on top of them."""
    covered = {p.args[1] for p in init.predicates if p.name == "on"}
    return sorted(b for b in glyph_blocks if init.has("on_table", b, TABLE) and b not in covered)


def build_spec(
    split: Split,
    num_blocks: tuple[int, int] = DEFAULT_NUM_BLOCKS,
    num_letters: int = 4,
    max_color: int = 4,
    max_init_stack: int = 2,
    direction: str = "all",
    num_targets: tuple[int, int] = (2, 3),
    num_towers: tuple[int, int] | None = None,
    block_size_range: tuple[float, float] | None = None,
    table_height_range: tuple[float, float] | None = None,
    friction_range: tuple[float, float] | None = None,
) -> FlipSceneSpec:
    if direction not in (*FLIP_DIRECTIONS, "all"):
        raise ValueError(f"--direction must be one of {FLIP_DIRECTIONS} or all, got {direction!r}")
    if not 1 <= num_targets[0] <= num_targets[1]:
        raise ValueError(f"--num-targets must satisfy 1 <= MIN <= MAX, got {num_targets}")
    if num_towers is not None and not 0 <= num_towers[0] <= num_towers[1]:
        raise ValueError(f"--num-towers must satisfy 0 <= MIN <= MAX, got {num_towers}")
    directions = list(FLIP_DIRECTIONS) if direction == "all" else [direction]
    spec = FlipSceneSpec(
        split, num_blocks, num_letters, max_color, max_init_stack, num_towers=num_towers, num_free=num_targets[1]
    )
    spec.init_spec.random_stacking = True
    spec.init_spec.random_ori = True

    def flip_goal(init: ResolvedInit) -> And:
        candidates = flippable_glyph_blocks(init, set(spec.glyph_of))
        if len(candidates) < num_targets[0]:  # FlipSceneSpec draws a new init
            raise TooFewFlippableBlocks(f"{len(candidates)} letter / digit blocks start on the table and clear")
        k = random.randint(num_targets[0], min(num_targets[1], len(candidates)))
        preds = []
        for target in random.sample(candidates, k):
            init_ori = init.arg("ori_of", target)
            goal_ori = flip(init_ori, random.choice(directions))
            assert goal_ori != init_ori, f"flip produced a no-op: {init_ori} -> {goal_ori}"
            preds += [Clear(target), OriOf(target, goal_ori)]
        return And(*preds)

    spec.goal = flip_goal
    if block_size_range is not None:
        spec.block_size_range = block_size_range
    if table_height_range is not None:
        spec.table_height_range = table_height_range
    if friction_range is not None:
        spec.friction_range = friction_range
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate flip problems in letter + digit + color scenes")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument("--train", dest="split", action="store_const", const="train", default="train",
                             help="Training pools of stack_three.py (default)")
    split_group.add_argument("--val", dest="split", action="store_const", const="val",
                             help="Validation pools of stack_three.py")
    parser.add_argument("--direction", default="all", choices=[*FLIP_DIRECTIONS, "all"],
                        help="Flip direction (default: any of the four, uniform)")
    parser.add_argument("--num-targets", type=int, nargs=2, default=[2, 3], metavar=("MIN", "MAX"),
                        help="Blocks to flip per problem, uniform in [MIN, MAX] (default: 2 3)")
    parser.add_argument("--num-blocks", type=int, nargs=2, default=list(DEFAULT_NUM_BLOCKS), metavar=("MIN", "MAX"),
                        help="Blocks per scene, drawn with weight proportional to the count (default: 4 10)")
    parser.add_argument("--num-letters", type=int, default=4, help="Letter blocks in every scene (default: 4)")
    parser.add_argument("--max-color", type=int, default=4, help="Max color cubes per scene (default: 4)")
    parser.add_argument("--max-init-stack", type=int, default=2,
                        help="Tallest init tower in blocks; 1 puts every block on the table (default: 2)")
    parser.add_argument("--num-towers", type=int, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="Exactly n background towers per problem, n uniform in [MIN, MAX], each 2 to "
                             "--max-init-stack blocks tall (default: stack_three's random stacking)")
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
        direction=args.direction,
        num_targets=(args.num_targets[0], args.num_targets[1]),
        num_towers=(args.num_towers[0], args.num_towers[1]) if args.num_towers else None,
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
