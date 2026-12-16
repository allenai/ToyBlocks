"""A long wave must SPEAK -- and only a wave that is actually advancing may speak.

On 2026-10-09 (oct09_stack2_rg855) and 2026-10-06 (oct06_stack3) renders were killed mid-flight
for being SLOW rather than stuck. replay_job's wave rollout is the whole silent window: a 32-env
wave of 2500-frame episodes sits in it 60+ min printing nothing, and every render watchdog keys on
OUTPUT, so that one silence trips all three. A healthy 18-episode batch measured 60.5 min -- 30s
past --stall_timeout -- and 12 jobs died rendering correctly.

The in-wave heartbeat fixes that, but it must be gated on FRAMES ADVANCING, not on wall clock
alone, or a render creeping forward one frame an hour becomes immortal instead of being reaped by
run_local_render's --stall-timeout as the corpse it is.

These execute the shipped code: the gate is compiled straight out of render.py.
"""
import ast
from pathlib import Path

import pytest

RENDER_DIR = Path(__file__).resolve().parents[2] / "scripts" / "render"
RR_SRC = (RENDER_DIR / "render.py").read_text(encoding="utf-8")


def _module_const(src, name):
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found")


def _heartbeat_node():
    """The `if ...: print(...)` the patch added inside replay_job's frame loop."""
    for fn in ast.walk(ast.parse(RR_SRC)):
        if isinstance(fn, ast.FunctionDef) and fn.name == "replay_job":
            for node in ast.walk(fn):
                if isinstance(node, ast.If) and "_hb_t" in ast.unparse(node.test):
                    return node
    raise AssertionError("in-wave heartbeat not found in replay_job")


# ----------------------------------------------------------------- the gate must require progress
def _gate():
    """The shipped condition, compiled from render.py -- not a paraphrase of it."""
    test_src = ast.unparse(_heartbeat_node().test)
    code = compile(ast.Expression(ast.parse(test_src, mode="eval").body), "<gate>", "eval")
    return lambda **ns: eval(code, {"time": _FakeTime(ns.pop("now"))}, ns)


class _FakeTime:
    def __init__(self, now):
        self._now = now

    def time(self):
        return self._now


EVERY_S = _module_const(RR_SRC, "WAVE_HEARTBEAT_EVERY_S")
STEPS = _module_const(RR_SRC, "WAVE_HEARTBEAT_STEPS")


def _replay(max_t, sec_per_frame, horizon=None):
    """Run the real gate over a wave and return (lines emitted, worst silence in seconds)."""
    gate = _gate()
    stride = max(1, max_t // STEPS)
    hb_t, hb_next, now, last, worst, n = -1, EVERY_S, 0.0, 0.0, 0.0, 0
    for t in range(max_t):
        now += sec_per_frame
        if horizon is not None and now > horizon:
            break
        if gate(now=now, t=t, _hb_t=hb_t, _hb_stride=stride, _hb_next=hb_next):
            hb_t, hb_next = t, now + EVERY_S
            worst = max(worst, now - last)
            last, n = now, n + 1
    return n, max(worst, now - last)


@pytest.mark.parametrize("max_t,spf,label", [
    (2500, 1.45, "the 60.5-min wave that was being SIGKILLed"),
    (4000, 1.40, "a 93-min wave"),
    (2412, 0.045, "a 1-env wave"),
])
def test_healthy_wave_beats_stall_timeout(max_t, spf, label):
    """--stall_timeout is 3600s; a healthy wave must never approach it."""
    n, worst = _replay(max_t, spf)
    assert worst < 3600, f"{label}: {worst:.0f}s of silence would be SIGKILLed"
    assert n > 0


def test_creeping_render_is_still_reaped():
    """One frame an hour must NOT buy immortality.

    The frames gate is the whole point: wall clock alone would let a render that advances a single
    frame per hour reset run_local_render's --stall-timeout forever, holding a GPU slot.
    """
    n, worst = _replay(2500, 3600.0, horizon=28800)
    assert n == 0, "a creeping render must not emit a liveness line"
    assert worst > 3600, "its silence must exceed --stall-timeout so it is reaped"


def test_backpressure_parked_mid_frame_stays_silent():
    """A render blocked INSIDE the loop body never reaches the gate, so it cannot chatter."""
    n, _ = _replay(2500, 1.45, horizon=0.0)
    assert n == 0
