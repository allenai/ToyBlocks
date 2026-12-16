"""    python scripts/render/test_robot_camera_options.py

--skip_cameras / --render_scale / --skip_depth must also reach ROBOT-mounted cameras. build.py only
edits the sim2real preset, and BaseEnv adds the robot's cameras (gripper_camera) afterwards, so
`--skip_cameras gripper_camera` used to print a warning and render the camera anyway.
render._robot_camera_options wraps BaseEnv._setup_scene_config (which spawns cfg.camera_cfgs, robot
cameras included) for the duration of gym.make.

The class is loaded from render.py's source by AST, with ToyBlocks stubbed: no Isaac, no GPU.
"""
import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
_failures: list[str] = []


def _check(name, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f": got {got!r}, want {want!r}"))
    if not ok:
        _failures.append(name)


def _load_class():
    src = (HERE / "render.py").read_text()
    node = next(n for n in ast.parse(src).body
                if isinstance(n, ast.ClassDef) and n.name == "_robot_camera_options")
    ns: dict = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "render.py", "exec"), ns)
    return ns["_robot_camera_options"]


def _stub_toyblocks(calls):
    """toyblocks.tasks.base_env.BaseEnv with the one method the hook wraps."""

    class BaseEnv:
        def _setup_scene_config(self):
            calls.append("orig")

    base_env = types.ModuleType("toyblocks.tasks.base_env")
    base_env.BaseEnv = BaseEnv
    tasks = types.ModuleType("toyblocks.tasks")
    pkg = types.ModuleType("toyblocks")
    pkg.__path__ = []
    tasks.__path__ = []
    sys.modules.update({"toyblocks": pkg, "toyblocks.tasks": tasks,
                        "toyblocks.tasks.base_env": base_env})
    return BaseEnv


def _env(base_env_cls):
    """An env as BaseEnv has it when it spawns cameras: preset (already scaled) + robot."""
    env = base_env_cls()
    env.cfg = SimpleNamespace(camera_cfgs={
        "front_camera": SimpleNamespace(width=1280, height=720, data_types=["rgb"]),
        "gripper_camera": SimpleNamespace(width=640, height=360,
                                          data_types=["rgb", "distance_to_image_plane"]),
    })
    env._robot_cfg = SimpleNamespace(cameras={"gripper_camera": None})
    return env


def main():
    opts_cls = _load_class()

    print("A: no options -> the hook is untouched")
    calls: list = []
    base_env = _stub_toyblocks(calls)
    orig = base_env._setup_scene_config
    with opts_cls(None, None, False):
        _check("hook not wrapped", base_env._setup_scene_config is orig, True)

    print("B: --skip_cameras gripper_camera drops the robot camera")
    env = _env(base_env)
    with opts_cls(["left_camera", "camera:gripper_camera"], None, False):
        env._setup_scene_config()
    _check("original hook still called", calls, ["orig"])
    _check("gripper removed, front kept", sorted(env.cfg.camera_cfgs), ["front_camera"])
    _check("hook restored after gym.make", base_env._setup_scene_config is orig, True)

    print("C: --render_scale / --skip_depth reach robot cameras, preset cameras are not re-scaled")
    env = _env(base_env)
    with opts_cls([], 2.0, True):
        env._setup_scene_config()
    g, f = env.cfg.camera_cfgs["gripper_camera"], env.cfg.camera_cfgs["front_camera"]
    _check("gripper scaled", (g.width, g.height), (1280, 720))
    _check("gripper depth dropped", g.data_types, ["rgb"])
    _check("front (preset) untouched here", (f.width, f.height), (1280, 720))

    print()
    if _failures:
        print(f"{len(_failures)} FAILURE(S): {_failures}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
