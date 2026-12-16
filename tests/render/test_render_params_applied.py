"""render_params records what the render applied: the env spacing it was asked for, and the cameras
a fixed (non-randomized) camera override actually produced.

* env_spacing: fast_patch rebuilds a render's argv from render_params args with
  rargs.get("env_spacing", 60), so the requested value has to be recorded, and only when set (a
  recorded None would drop the flag). Isaac 6 builds envs at its own spacing; that is recorded
  separately as env_spacing_built.
* cameras: a fixed override used to record flags["cameras"], the REQUEST, which can name a camera
  --skip_cameras never spawned or an override the build dropped. episodes[].cameras must be the
  built cameras, in the schema the randomized branch writes.

render.py launches Isaac at import, so the parser, _rp_args and the record statement are exec'd
out of its AST.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any

import pytest

RENDER = Path(__file__).resolve().parents[2] / "scripts" / "render" / "render.py"
TREE = ast.parse(RENDER.read_text(encoding="utf-8"))


def _is_parser_stmt(n: ast.stmt) -> bool:
    if isinstance(n, ast.Assign):
        return any(getattr(t, "id", None) == "parser" for t in n.targets)
    return (
        isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and getattr(n.value.func.value, "id", None) == "parser"
    )


def _rp_args(argv: list[str], layout: dict[str, Any]) -> dict[str, Any]:
    stmts = [n for n in TREE.body if _is_parser_stmt(n)]
    stmts += [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_rp_args"]
    ns: dict[str, Any] = {"argparse": argparse}
    exec(compile(ast.Module(body=stmts, type_ignores=[]), "render.py", "exec"), ns)
    ns["args_cli"] = ns["parser"].parse_args(argv)
    ns["_RENDER_LAYOUT"] = layout
    return ns["_rp_args"]()


LAYOUT = {"camera_renderer": "isaac_rtx", "env_spacing_built": 0.0, "rtx_texture_lod_bias": -16}
ARGV = ["/data/src", "--output", "/data/out", "--flags", "/f/render_flags_plain.yaml"]


def test_env_spacing_is_recorded_when_the_run_sets_it() -> None:
    args = _rp_args(ARGV + ["--env_spacing", "60"], LAYOUT)
    assert args["env_spacing"] == 60.0 and isinstance(args["env_spacing"], float)
    assert args["env_spacing_built"] == 0.0, "the isaac 6 built spacing is recorded alongside"


def test_env_spacing_is_absent_when_unset() -> None:
    """Absent, not None: fast_patch's rargs.get("env_spacing", 60) default must still apply."""
    args = _rp_args(ARGV, LAYOUT)
    assert "env_spacing" not in args
    assert args["flags_file"] == "/f/render_flags_plain.yaml"


def test_pixel_affecting_args_are_recorded() -> None:
    args = _rp_args(ARGV + ["--num_envs", "16", "--camera_base", "scene"], LAYOUT)
    assert (args["num_envs"], args["camera_base"]) == (16, "scene")
    for key in ("dr_seeding", "rtx_warmup_frames", "renders_per_episode", "camera_renderer"):
        assert key in args, f"_rp_args no longer records {key}"


def test_skip_cameras_is_recorded_on_its_own() -> None:
    """fast_patch forwards it; without it a patch renders cameras the dataset does not declare."""
    args = _rp_args(ARGV + ["--skip_cameras", "left_camera"], LAYOUT)
    assert args["skip_cameras"] == ["left_camera"]
    assert "render_scale" not in args and "skip_depth" not in args


def test_skip_cameras_is_absent_when_unset() -> None:
    assert "skip_cameras" not in _rp_args(ARGV, LAYOUT)


def test_camera_base_records_the_requested_base() -> None:
    """A --no-video source falls back to 'scene' for its own problem only; the args block keeps
    the base the run asked for, which is what a patch over several problems must pass."""
    stmts = [n for n in TREE.body if _is_parser_stmt(n)]
    stmts += [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_rp_args"]
    ns: dict[str, Any] = {"argparse": argparse, "_RENDER_LAYOUT": LAYOUT}
    exec(compile(ast.Module(body=stmts, type_ignores=[]), "render.py", "exec"), ns)
    ns["args_cli"] = ns["parser"].parse_args(ARGV)
    ns["args_cli"]._camera_base_requested = "data"
    ns["args_cli"].camera_base = "scene"
    assert ns["_rp_args"]()["camera_base"] == "data"


def _fixed_override_branch() -> ast.If:
    """The `elif flags.get("cameras"):` that records a fixed camera override per episode."""
    hits = [
        n
        for n in ast.walk(TREE)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Call)
        and isinstance(n.test.func, ast.Attribute)
        and n.test.func.attr == "get"
        and getattr(n.test.func.value, "id", None) == "flags"
        and [getattr(a, "value", None) for a in n.test.args] == ["cameras"]
        and any(
            isinstance(t, ast.Subscript) and getattr(t.value, "id", None) == "rec"
            for s in n.body
            if isinstance(s, ast.Assign)
            for t in s.targets
        )
    ]
    assert len(hits) == 1, "expected exactly one fixed-override record branch"
    return hits[0]


def _record(flags: dict[str, Any], initial: dict[str, Any]) -> dict[str, Any]:
    body = ast.Module(body=_fixed_override_branch().body, type_ignores=[])
    ns: dict[str, Any] = {"rec": {}, "flags": flags, "initial": initial}
    exec(compile(body, "render.py", "exec"), ns)
    return ns["rec"]


BUILT = {
    "camera:front_camera": {
        "position": [1.0, 0.0, 0.5],
        "rotation": [1.0, 0.0, 0.0, 0.0],
        "vertical_fov_deg": 47.2,
    }
}
FLAGS = {
    "cameras": {
        "front_camera": {"position": [1.0, 0.0, 0.5]},
        "left_camera": {"position": [0.0, 1.0, 0.5]},
        "gripper_camera": {"position": [0.1, 0.0, 0.0]},
    }
}


def test_fixed_override_records_the_built_cameras_not_the_request() -> None:
    rec = _record(FLAGS, {"cameras": BUILT})
    assert rec["cameras"] == BUILT
    assert "left_camera" not in str(rec["cameras"]), "a skipped camera was never rendered"


def test_fixed_override_record_is_a_copy() -> None:
    initial = {"cameras": {k: dict(v) for k, v in BUILT.items()}}
    rec = _record(FLAGS, initial)
    rec["cameras"]["camera:front_camera"]["vertical_fov_deg"] = 0.0
    assert initial["cameras"]["camera:front_camera"]["vertical_fov_deg"] == pytest.approx(47.2)


def test_fixed_override_without_built_cameras_records_none() -> None:
    assert _record(FLAGS, {})["cameras"] == {}
