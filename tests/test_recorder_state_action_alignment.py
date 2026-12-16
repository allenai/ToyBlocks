"""Each recorded row must hold an observed state and the action taken *in* it.

``RecordEpisode`` records after ``env.step``, so one sample yields s_k next to
the command that produced it (a_k, which drove s_{k-1} -> s_k). Writing both to a
single row is off by one. The recorder defers dispatch a call to correct this;
these tests pin that behaviour down.

The sim imports are stubbed only when absent, so this runs standalone
(``pytest --noconftest``) and also under the Isaac-backed suite, where
``conftest`` has already imported the real modules.
"""

import sys
import types
from typing import Any

import numpy as np
import pytest


def _install_sim_stubs() -> None:
    """Cut the two heavy imports ``lerobot_recorder`` makes.

    Stubbing exactly these keeps the deep ``toyblocks.tasks.base_env`` ->
    ``isaaclab.sim`` chain from loading; nothing else in the module needs Isaac.
    """
    specs = {
        "isaaclab": (),
        "isaaclab.scene": (),
        "isaaclab.scene.interactive_scene": ("InteractiveScene",),
        "toyblocks.utils.dataset_recording_utils": ("IsaacDataRecorderBase",),
    }
    for name, attrs in specs.items():
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        for attr in attrs:
            setattr(module, attr, type(attr, (), {}))
        sys.modules[name] = module


_install_sim_stubs()

from toyblocks.utils.lerobot_recorder import IsaacDataRecorderLeRobot  # noqa: E402

ENV = 0
ACTION_DIM = 4


class _FakeQueue:
    def __init__(self) -> None:
        self.items: list[tuple[Any, ...]] = []

    def put(self, item: tuple[Any, ...]) -> None:
        self.items.append(item)


class _Harness:
    """Drives the recorder's dispatch path with synthetic frames."""

    def __init__(self) -> None:
        rec = object.__new__(IsaacDataRecorderLeRobot)
        rec.defer_actions = True
        rec.rich_schema = False
        rec.num_envs = 1
        rec.shard_size = 1
        rec._action_dim = ACTION_DIM
        rec._pending_frames = [None]
        rec._pending_actions = [None]
        rec._episode_started = np.zeros(1, dtype=np.bool_)
        rec._frame_counts = np.zeros(1, dtype=np.int64)
        rec._cam_configs = {}
        rec.active_episodes = np.zeros(1, dtype=np.bool_)
        rec.success_flags = np.zeros(1, dtype=np.bool_)
        rec.step_counters = np.zeros(1, dtype=np.int64)
        rec.previous_ee_poses = [None]
        rec.hl_actions = [""]
        rec.hl_args_dict = [{}]
        rec.ll_actions = [""]
        rec.ll_args_dict = [{}]
        rec._cached_hl_args_json = [""]
        rec._cached_ll_args_json = [""]
        rec._cached_task_descriptions = [""]
        self.queue = _FakeQueue()
        rec._writer_queues = [self.queue]
        self.rec = rec

    @property
    def emitted(self) -> list[dict[str, Any]]:
        return [item[3] for item in self.queue.items if item[0] == "frame"]

    def record(self, step: int) -> None:
        """Feed one synthetic sample: state s_<step> beside command a_<step>."""
        frame = _sample(step)
        self.rec._build_frame = lambda *a, **k: frame
        self.rec._build_and_dispatch_frames(
            cache={"robot_name": "robot"},
            recording_envs=[ENV],
            is_first_flags={ENV: step == 0},
            prev_ee_snap={ENV: None},
            pending_snap={ENV: None},
            pd_mode_snap={ENV: 0.0},
        )

    def end_episode(self) -> None:
        self.rec._flush_pending_frame(ENV)


def _sample(step: int) -> dict[str, Any]:
    """A frame as built post-step: observation s_<step>, action block a_<step>."""
    frame: dict[str, Any] = {
        "observation.state": np.full(8, step, dtype=np.float32),
        "observation.state.joint_position": np.full(7, step, dtype=np.float32),
        "observation.state.wrench": np.full(6, step, dtype=np.float32),
        "is_first": np.array([step == 0], dtype=np.bool_),
        "is_last": np.array([False], dtype=np.bool_),
        "action.is_valid": np.array([True], dtype=np.bool_),
        "action.policy": np.full(ACTION_DIM, step, dtype=np.float32),
    }
    for key, shape in IsaacDataRecorderLeRobot._ACTION_NUMERIC_FIELDS.items():
        frame[key] = np.full(shape, step, dtype=np.float32)
    for key in IsaacDataRecorderLeRobot._ACTION_STRING_FIELDS:
        frame[key] = f"{key}@{step}"
    return frame


def _run(num_steps: int) -> list[dict[str, Any]]:
    harness = _Harness()
    for step in range(num_steps):
        harness.record(step)
    harness.end_episode()
    return harness.emitted


def test_row_count_matches_sample_count() -> None:
    """Deferral must not drop or duplicate rows."""
    assert len(_run(5)) == 5


def test_action_block_lands_on_the_preceding_observation() -> None:
    """Row t must carry s_t with a_{t+1} — the action taken in s_t."""
    rows = _run(5)
    for t, row in enumerate(rows[:-1]):
        assert row["observation.state"][0] == pytest.approx(t)
        assert row["action.joint_position"][0] == pytest.approx(t + 1)
        assert row["action.gripper_position"][0] == pytest.approx(t + 1)
        assert row["action.ee_position"][0] == pytest.approx(t + 1)
        assert row["action.policy"][0] == pytest.approx(t + 1)
        assert row["action.high_level_action"] == f"action.high_level_action@{t + 1}"


def test_pure_observations_stay_on_their_own_row() -> None:
    """Sensor readings must not be dragged along by the action shift."""
    rows = _run(4)
    for t, row in enumerate(rows):
        assert row["observation.state.joint_position"][0] == pytest.approx(t)
        assert row["observation.state.wrench"][0] == pytest.approx(t)


def test_terminal_row_is_a_state_with_no_action() -> None:
    """The last row is the state the episode reached; nothing was commanded in it."""
    last = _run(5)[-1]
    assert last["observation.state"][0] == pytest.approx(4)
    assert not bool(last["action.is_valid"][0])
    for key, shape in IsaacDataRecorderLeRobot._ACTION_NUMERIC_FIELDS.items():
        assert np.array_equal(last[key], np.zeros(shape, dtype=np.float32)), key
    for key in IsaacDataRecorderLeRobot._ACTION_STRING_FIELDS:
        assert last[key] == "", key
    assert np.array_equal(last["action.policy"], np.zeros(ACTION_DIM, dtype=np.float32))


def test_non_terminal_rows_are_marked_valid() -> None:
    rows = _run(5)
    assert all(bool(row["action.is_valid"][0]) for row in rows[:-1])


def test_is_first_stays_with_the_initial_state() -> None:
    rows = _run(5)
    assert bool(rows[0]["is_first"][0])
    assert not any(bool(row["is_first"][0]) for row in rows[1:])


def test_single_sample_episode_emits_one_actionless_row() -> None:
    """An episode with one record call still yields its terminal state."""
    rows = _run(1)
    assert len(rows) == 1
    assert rows[0]["observation.state"][0] == pytest.approx(0)
    assert not bool(rows[0]["action.is_valid"][0])


def test_reset_drops_the_held_frame() -> None:
    """A held frame must not leak into the next episode."""
    harness = _Harness()
    harness.record(0)
    assert harness.rec._pending_frames[ENV] is not None
    harness.rec.reset_env_state(ENV)
    assert harness.rec._pending_frames[ENV] is None


def test_flush_is_idempotent() -> None:
    """save_episode and finalize can both reach the flush; only one row may result."""
    harness = _Harness()
    harness.record(0)
    harness.record(1)
    harness.end_episode()
    harness.end_episode()
    assert len(harness.emitted) == 2
