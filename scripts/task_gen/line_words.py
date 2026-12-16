#!/usr/bin/env python3
"""Generate line (word) problems in the letter + digit + color scenes of stack_three.py.

Scene and init are those of stack_three.py: --train (default) or --val pools, --num-blocks
MIN MAX blocks with --num-letters letters and at most --max-color color cubes, random
stacking capped at --max-init-stack (default 1: every block on the table), every block at a
random orientation, or, as in stack_three.py, --init-readable (every block starts readable)
or --init-flip-unreadable (glyph blocks start one or more left / right flips from readable).

Goal: --length glyph blocks (letters / digits; color cubes carry no character) that start on
the table and clear form a word read left -> right from the front camera. One block of the word
is the anchor, which stays put; the others are pushed flush outward from it, each onto the side
of its neighbour nearer the anchor: ``(on_left w[i] w[i+1])`` left of the anchor,
``(on_right w[i] w[i-1])`` right of it (sides as seen from the front camera, in the neighbour's
edge frame, :mod:`toyblocks.vecgen.symbolic.sides`). The domain only pushes a block no other
block has been pushed against, so the chain grows outward from the anchor. Every word block
ends readable as in stack_three.py (--glyph-ori, default o2, or an orientation that shows the
same glyph, as an ``(or ...)`` goal); the domain forbids turning a block once it or a neighbour
has been pushed flush, so the turns come first. A word that already holds in the init is
resampled; a scene with too few free glyph blocks is redrawn.

Execute with push_align_left / push_align_right, rotate and reorient enabled and the other
block-moving actions excluded (vecgen --exclude-actions), and --push-no-detour (make_superset_env.py and run.py) so reset
states whose pushes would go around their target are redrawn.

Usage:
    python scripts/task_gen/line_words.py --length 3 --count 10 --seed 0 --preview
    python scripts/task_gen/line_words.py --length 4 --init-flip-unreadable --count 300 --out-dir .../tasks
"""

import argparse
import random

from push_align_scene import PushAlignSceneSpec, TooFewFreeBlocks, free_blocks
from stack_three import DEFAULT_NUM_BLOCKS, SPLITS, Split, _holds, glyph_goal_oris

from toyblocks.tamp.blocks.glyph_blocks import block_type
from toyblocks.task_gen import And, OnLeft, OnRight, Or, OriOf
from toyblocks.task_gen.orientations import ORIENTATIONS
from toyblocks.task_gen.predicates import Expr
from toyblocks.task_gen.resolved_init import ResolvedInit

GOAL_RETRIES = 100


def word_relations(word: list[str], anchor: int) -> list[Expr]:
    """Side relations that build ``word`` (left -> right) outward from ``word[anchor]``."""
    rels: list[Expr] = [OnLeft(word[i], word[i + 1]) for i in range(anchor)]
    rels += [OnRight(word[i], word[i - 1]) for i in range(anchor + 1, len(word))]
    return rels


def build_spec(
    split: Split,
    length: int = 3,
    num_blocks: tuple[int, int] = DEFAULT_NUM_BLOCKS,
    num_letters: int = 4,
    max_color: int = 4,
    max_init_stack: int = 1,
    glyph_ori: str = "o2",
    init_readable: bool = False,
    init_flip_unreadable: bool = False,
    block_size_range: tuple[float, float] | None = None,
    table_height_range: tuple[float, float] | None = None,
    friction_range: tuple[float, float] | None = None,
) -> PushAlignSceneSpec:
    if length < 2:
        raise ValueError("--length must be at least 2")
    if num_letters > len(split.letters):
        raise ValueError(f"--num-letters exceeds the split's {len(split.letters)} letters")
    if num_blocks[0] < max(length, num_letters) or num_blocks[0] > num_blocks[1]:
        raise ValueError("--num-blocks must satisfy max(--length, --num-letters) <= MIN <= MAX")
    if glyph_ori not in ORIENTATIONS:
        raise ValueError(f"--glyph-ori: unknown orientation {glyph_ori!r}; expected o1..o{len(ORIENTATIONS)}")
    if init_readable and init_flip_unreadable:
        raise ValueError("--init-readable and --init-flip-unreadable are mutually exclusive")
    spec = PushAlignSceneSpec(
        split, num_blocks, num_letters, max_color, max_init_stack,
        init_readable_ori=glyph_ori if init_readable or init_flip_unreadable else None,
        init_flip_unreadable=init_flip_unreadable,
    )
    spec.init_spec.random_stacking = True
    spec.init_spec.random_ori = True

    def ori_goal(block: str) -> Expr:
        glyph = spec.glyph_of[block]
        oris = glyph_goal_oris(glyph, glyph_ori) if block_type(glyph) == "block_letter" else [glyph_ori]
        return OriOf(block, oris[0]) if len(oris) == 1 else Or(*[OriOf(block, o) for o in oris])

    def line_goal(init: ResolvedInit) -> And:
        names = sorted({p.args[0] for p in init.predicates if p.name == "ori_of"})
        candidates = [b for b in free_blocks(init, names) if b in spec.glyph_of]
        if len(candidates) < length:  # PushAlignSceneSpec draws a new init
            raise TooFewFreeBlocks(f"{len(candidates)} glyph blocks start on the table and clear")
        for _ in range(GOAL_RETRIES):
            word = random.sample(candidates, length)
            preds = word_relations(word, random.randrange(length)) + [ori_goal(b) for b in word]
            if not all(_holds(init, p) for p in preds):
                return And(*preds)
        raise RuntimeError("could not sample a word that does not already hold")

    spec.goal = line_goal
    if block_size_range is not None:
        spec.block_size_range = block_size_range
    if table_height_range is not None:
        spec.table_height_range = table_height_range
    if friction_range is not None:
        spec.friction_range = friction_range
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate line (word) problems in letter + digit + color scenes")
    parser.add_argument("--length", type=int, default=3, help="Blocks in the word (default: 3)")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument("--train", dest="split", action="store_const", const="train", default="train",
                             help="Training pools of stack_three.py (default)")
    split_group.add_argument("--val", dest="split", action="store_const", const="val",
                             help="Validation pools of stack_three.py")
    parser.add_argument("--num-blocks", type=int, nargs=2, default=list(DEFAULT_NUM_BLOCKS), metavar=("MIN", "MAX"),
                        help="Blocks per scene, drawn with weight proportional to the count (default: 4 10)")
    parser.add_argument("--num-letters", type=int, default=4, help="Letter blocks in every scene (default: 4)")
    parser.add_argument("--max-color", type=int, default=4, help="Max color cubes per scene (default: 4)")
    parser.add_argument("--max-init-stack", type=int, default=1,
                        help="Tallest init tower in blocks; 1 puts every block on the table (default: 1)")
    parser.add_argument("--glyph-ori", default="o2",
                        help="Readable orientation of the word's blocks; symmetric letters also accept the "
                             "orientations that show the same glyph (default: o2)")
    init_group = parser.add_mutually_exclusive_group()
    init_group.add_argument("--init-readable", action="store_true",
                            help="Start every block readable (letters at any goal orientation)")
    init_group.add_argument("--init-flip-unreadable", action="store_true",
                            help="Start glyph blocks one or more left / right flips from readable")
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
        length=args.length,
        num_blocks=(args.num_blocks[0], args.num_blocks[1]),
        num_letters=args.num_letters,
        max_color=args.max_color,
        max_init_stack=args.max_init_stack,
        glyph_ori=args.glyph_ori,
        init_readable=args.init_readable,
        init_flip_unreadable=args.init_flip_unreadable,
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
