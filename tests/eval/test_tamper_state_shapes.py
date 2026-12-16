"""TAMPER reset states keep each captured leaf's trailing shape, so vecgen can restore them."""
from pathlib import Path
from types import SimpleNamespace

import torch

from toyblocks.eval.tamper import TamperCollector
from toyblocks.utils.reset_states_io import load_reset_states


def test_saved_states_keep_trailing_shapes(tmp_path: Path) -> None:
    collector = TamperCollector(SimpleNamespace(num_scene_profiles=1), tmp_path / "out", source_env_path=tmp_path)
    collector._write_problems_index = lambda dest, indices: [None] * len(indices)
    collector._copy_env_package_files = lambda dest: []
    for i in range(3):
        collector._states.append({
            "joint_position_target_history": torch.full((1, 2, 13), float(i)),
            "link_mass": {"inertia": torch.zeros(1, 20, 9)},
            "joint_position": torch.zeros(1, 13),
        })
        collector._records.append({"pddl_problem_file": None, "scene_profile_id": 0, "reason": "timeout"})

    summary = collector.save()

    states, profile_ids, _ = load_reset_states(Path(summary["problems"]["unknown_problem"]["dir"]) / "reset_states.pkl")
    assert tuple(states["joint_position_target_history"].shape) == (3, 2, 13)
    assert tuple(states["link_mass"]["inertia"].shape) == (3, 20, 9)
    assert tuple(states["joint_position"].shape) == (3, 13)
    assert states["joint_position_target_history"][2].min() == 2.0
    assert list(profile_ids) == [0, 0, 0]
