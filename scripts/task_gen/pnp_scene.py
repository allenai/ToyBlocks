#!/usr/bin/env python3
"""Generate pick-and-place problems in the letter + digit + color scenes of stack_three.py.

Scene is that of stack_three.py: --train (default) or --val pools, --num-blocks MIN MAX
blocks with --num-letters letters and at most --max-color color cubes, every block at a
random orientation. Each problem takes --num-moves MIN MAX (default 2 3) pick-and-places,
in one of two modes:

  * ``--mode stack``: every block starts on the table; the goal stacks blocks into
    towers, each (on top below) one place onto a block. The moves are split into towers
    at random: 2 moves = one 3-block tower or two 2-block towers, 3 moves = one 4-block
    tower, a 3- and a 2-block tower, or three 2-block towers.
  * ``--mode unstack``: the init holds towers of 2 or 3 blocks (2 moves = one 3-block
    tower or two 2-block towers, 3 moves = a 3- and a 2-block tower or three 2-block
    towers), the other blocks on the table; the goal puts every block above a tower's
    bottom on the table, (on_table b), one place onto the table each.

Pick-and-place keeps a block's orientation (``ori_pnp_reachable o o``), so there is no
orientation goal. To keep the data pick-and-place only, exclude rotate, reorient and the
push actions when executing (vecgen --exclude-actions).

Usage:
    python scripts/task_gen/pnp_scene.py --mode stack --count 10 --seed 0 --preview
    python scripts/task_gen/pnp_scene.py --mode unstack --count 640 --out-dir .../tasks --seed 42
"""

import argparse
import random

from stack_three import DEFAULT_NUM_BLOCKS, SPLITS, SceneSamplingSpec, Split

from toyblocks.task_gen import And, Clear, On, OnTable
from toyblocks.task_gen.predicates import Pred
from toyblocks.task_gen.resolved_init import ResolvedInit

TABLE = "workspace_table"
INIT_RETRIES = 100
#: Tower heights (in blocks) per number of moves: a tower of h blocks takes h - 1 moves.
STACK_TOWERS: dict[int, list[list[int]]] = {
    2: [[3], [2, 2]],
    3: [[4], [3, 2], [2, 2, 2]],
}
UNSTACK_TOWERS: dict[int, list[list[int]]] = {
    2: [[3], [2, 2]],
    3: [[3, 2], [2, 2, 2]],
}


class TooFewFreeBlocks(ValueError):
    """The sampled init has too few blocks on the table and clear for the towers."""


def free_blocks(init: ResolvedInit, blocks: list[str]) -> list[str]:
    """Blocks that start on the table with nothing on top of them."""
    covered = {p.args[1] for p in init.predicates if p.name == "on"}
    return sorted(b for b in blocks if init.has("on_table", b, TABLE) and b not in covered)


def pick_towers(table: dict[int, list[list[int]]], num_moves: tuple[int, int], num_blocks: int) -> list[int]:
    """Tower heights for a random move count in ``num_moves`` that fit in ``num_blocks`` blocks."""
    options = [t for k in range(num_moves[0], num_moves[1] + 1) for t in table[k] if sum(t) <= num_blocks]
    if not options:
        raise TooFewFreeBlocks(f"no tower layout for {num_moves} moves fits {num_blocks} blocks")
    return random.choice(options)


class PnPSceneSpec(SceneSamplingSpec):
    """Scene spec for --mode stack / unstack (see the module docstring)."""

    def __init__(
        self,
        split: Split,
        num_blocks: tuple[int, int],
        num_letters: int,
        max_color: int,
        mode: str,
        num_moves: tuple[int, int],
    ) -> None:
        # max_init_stack only caps HeightCappedSpec's random stacking, which _random_stacking replaces
        super().__init__(split, num_blocks, num_letters, max_color, max_init_stack=4)
        self.mode = mode
        self.num_moves = num_moves
        #: unstack: the current problem's init towers, bottom -> top.
        self.towers: list[list[str]] = []

    def _build_pddl(self, active_blocks):
        for _ in range(INIT_RETRIES):
            try:
                return super()._build_pddl(active_blocks)
            except TooFewFreeBlocks:
                continue
        raise RuntimeError(f"no feasible tower layout after {INIT_RETRIES} inits")

    def _random_stacking(self, blocks: list[str], explicit_clear: set[str]) -> list[Pred]:
        """stack: every block on the table; unstack: towers of :data:`UNSTACK_TOWERS`."""
        self.towers = []
        if self.mode == "unstack":
            heights = pick_towers(UNSTACK_TOWERS, self.num_moves, len(blocks))
            pool = random.sample(blocks, sum(heights))
            for h in heights:
                self.towers.append(pool[:h])
                pool = pool[h:]
        in_tower = {b for t in self.towers for b in t}
        preds: list[Pred] = [OnTable(b, TABLE) for b in blocks if b not in in_tower]
        for tower in self.towers:
            preds.append(OnTable(tower[0], TABLE))
            preds += [On(top, below) for below, top in zip(tower, tower[1:], strict=False)]
        tops = {t[-1] for t in self.towers}
        preds += [Clear(b) for b in blocks if (b not in in_tower or b in tops) and b not in explicit_clear]
        return preds


def build_spec(
    split: Split,
    mode: str = "stack",
    num_moves: tuple[int, int] = (2, 3),
    num_blocks: tuple[int, int] = DEFAULT_NUM_BLOCKS,
    num_letters: int = 4,
    max_color: int = 4,
    block_size_range: tuple[float, float] | None = None,
    table_height_range: tuple[float, float] | None = None,
    friction_range: tuple[float, float] | None = None,
) -> PnPSceneSpec:
    if mode not in ("stack", "unstack"):
        raise ValueError(f"--mode must be stack or unstack, got {mode!r}")
    if not 2 <= num_moves[0] <= num_moves[1] <= 3:
        raise ValueError(f"--num-moves must satisfy 2 <= MIN <= MAX <= 3, got {num_moves}")
    spec = PnPSceneSpec(split, num_blocks, num_letters, max_color, mode=mode, num_moves=num_moves)
    spec.init_spec.random_stacking = True
    spec.init_spec.random_ori = True

    def stack_goal(init: ResolvedInit) -> And:
        names = sorted({p.args[0] for p in init.predicates if p.name == "ori_of"})
        candidates = free_blocks(init, names)
        heights = pick_towers(STACK_TOWERS, num_moves, len(candidates))
        pool = random.sample(candidates, sum(heights))
        preds = []
        for h in heights:
            tower, pool = pool[:h], pool[h:]
            preds += [On(top, below) for below, top in zip(tower, tower[1:], strict=False)]
        return And(*preds)

    def unstack_goal(init: ResolvedInit) -> And:
        assert spec.towers, "unstack init built no towers"
        return And(*[OnTable(b, TABLE) for tower in spec.towers for b in tower[1:]])

    spec.goal = stack_goal if mode == "stack" else unstack_goal
    if block_size_range is not None:
        spec.block_size_range = block_size_range
    if table_height_range is not None:
        spec.table_height_range = table_height_range
    if friction_range is not None:
        spec.friction_range = friction_range
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pick-and-place problems in letter + digit + color scenes")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument("--train", dest="split", action="store_const", const="train", default="train",
                             help="Training pools of stack_three.py (default)")
    split_group.add_argument("--val", dest="split", action="store_const", const="val",
                             help="Validation pools of stack_three.py")
    parser.add_argument("--mode", default="stack", choices=["stack", "unstack"],
                        help="stack: place blocks onto blocks; unstack: take towers down onto the table")
    parser.add_argument("--num-moves", type=int, nargs=2, default=[2, 3], metavar=("MIN", "MAX"),
                        help="Pick-and-places per problem, uniform over the layouts of [MIN, MAX] (default: 2 3)")
    parser.add_argument("--num-blocks", type=int, nargs=2, default=list(DEFAULT_NUM_BLOCKS), metavar=("MIN", "MAX"),
                        help="Blocks per scene, drawn with weight proportional to the count (default: 4 10)")
    parser.add_argument("--num-letters", type=int, default=4, help="Letter blocks in every scene (default: 4)")
    parser.add_argument("--max-color", type=int, default=4, help="Max color cubes per scene (default: 4)")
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
        mode=args.mode,
        num_moves=(args.num_moves[0], args.num_moves[1]),
        num_blocks=(args.num_blocks[0], args.num_blocks[1]),
        num_letters=args.num_letters,
        max_color=args.max_color,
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
