"""Print a dataset's episode indices grouped by cube scale, one comma-separated group per line.

``evaluate.py --replay`` runs one env, so a replay task package can hold one cube-scale spawn
slot: replay each line's episodes with its own ``generate_task_from_dataset.py`` package.

    python scripts/eval/episode_groups.py --dataset-path <record dir>/blocks_success
"""

from __future__ import annotations

from dataclasses import dataclass

import tyro

from toyblocks.utils.episode_dataset import CUBE_SCALE_DECIMALS, load_setups


@dataclass
class Args:
    dataset_path: str
    """LeRobot dataset root (or directory of roots)."""


def episode_groups(setups: list[dict]) -> list[list[int]]:
    """Episode indices per distinct cube scale, ordered by scale; no recorded scale is one group."""
    groups: dict[float, list[int]] = {}
    for s in setups:
        scale = s.get("cube_scale")
        key = round(float(scale), CUBE_SCALE_DECIMALS) if scale is not None else float("-inf")
        groups.setdefault(key, []).append(int(s["episode_index"]))
    return [sorted(groups[k]) for k in sorted(groups)]


def main(args: Args) -> None:
    setups = load_setups(args.dataset_path)
    if not setups:
        raise SystemExit(f"no episodes found at {args.dataset_path}")
    for group in episode_groups(setups):
        print(",".join(map(str, group)))


if __name__ == "__main__":
    main(tyro.cli(Args))
