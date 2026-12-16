"""Stitch ``IsaacDataRecorderLeRobot`` shards into one merged LeRobot dataset.

Usage::

    python -m toyblocks.scripts.stitch_lerobot_shards <run_dir> \
        [--shard-pattern '*__shard_*'] \
        [--merged-name NAME] \
        [--mode inplace|copy]

``<run_dir>`` is the directory passed as ``data_dir`` to the recorder
(typically ``<output_dir>/lerobot_dataset/``).  It contains one
``<dataset_name>__shard_NNN/`` directory per writer subprocess.

``--mode inplace`` (default) moves parquets / videos into the merged dataset
and removes the shard directories.  ``--mode copy`` leaves the shards intact.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from toyblocks.utils.lerobot_stitch import stitch_lerobot_shards


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        type=str,
        help=(
            "Directory containing the shard sub-directories "
            "(e.g. <output_dir>/lerobot_dataset)."
        ),
    )
    parser.add_argument(
        "--shard-pattern",
        type=str,
        default="*__shard_*",
        help="Glob pattern (under run_dir) identifying shards.",
    )
    parser.add_argument(
        "--merged-name",
        type=str,
        default=None,
        help=(
            "Output directory name (under run_dir).  Defaults to the prefix "
            "common to all shards (e.g. 'blocks' for 'blocks__shard_000/')."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("inplace", "copy"),
        default="inplace",
        help=(
            "inplace: move files into merged dataset and delete shard dirs "
            "(fast, no extra disk).  copy: copy files; keep shards intact "
            "(safer, ~2x disk during stitch)."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-shard progress prints.",
    )
    args = parser.parse_args(argv)

    merged = stitch_lerobot_shards(
        run_dir=args.run_dir,
        shard_pattern=args.shard_pattern,
        merged_name=args.merged_name,
        mode=args.mode,
        verbose=not args.quiet,
    )
    if merged is None:
        return 1
    print(merged)
    return 0


if __name__ == "__main__":
    sys.exit(main())
