#!/usr/bin/env python3
"""Generate 4-block stacking problems in letter + digit + color scenes.

Same scene, init and flags as stack_three.py (see its docstring); the goal is four
scene blocks stacked bottom -> top, the bottom one on the table and the top one
clear, glyph blocks readable (--glyph-ori, symmetric letters accept every orientation
that shows the same glyph); --train / --val pick the block pools.

Usage:
    python scripts/task_gen/stack_four.py --count 10 --seed 0 --preview
    python scripts/task_gen/stack_four.py --count 300 --out-dir .../tasks --seed 42
"""

from stack_three import main

if __name__ == "__main__":
    main(stack_size=4)
