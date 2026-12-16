"""
Base arguments for all CLI commands that use the isaac app launcher, serves as a typed replacement for argparse
"""
from dataclasses import dataclass, field, make_dataclass
from toyblocks.tasks.base_env_cfg import BaseEnvCfg
import sys
from typing import Any, TypeVar
from tyro.conf import Suppress


@dataclass
class BaseArgs:
    """Base arguments for all CLI commands that open isaac, serves as a typed replacement for argparse"""
    disable_fabric: bool = False
    """Disable fabric and use USD I/O operations."""
    headless: bool = False
    """Force display off at all times."""
    enable_cameras: bool = False
    """Enable camera sensors and relevant extension dependencies."""
    device: str = "cuda:0"
    """The device to run the simulation on. Can be "cpu", "cuda", "cuda:N", where N is the device ID"""
    verbose: bool = False
    """Enable verbose-level log output from the SimulationApp."""
    info: bool = False
    """Enable info-level log output from the SimulationApp."""
    experience: str = ""
    """The experience file to load when launching the SimulationApp. If an empty string is provided, the experience file is determined based on the headless flag."""
    kit_args: str = ""
    """Command line arguments for Omniverse Kit as a string separated by a space delimiter. Example usage: --kit_args "--ext-folder=/path/to/ext1 --ext-folder=/path/to/ext2"""
    rendering_mode: str = "balanced"
    """Sets the rendering mode. Preset settings files can be found in apps/rendering_modes. Can be "performance", "balanced", or "quality". Individual settings can be overwritten by using the RenderCfg class."""
    env_cfg: Suppress[Any] = None
    """The environment configuration to use. This is automatically populated by the add_env_cfg_args decorator."""
    
T = TypeVar('T', bound=BaseArgs)

#: ``--env-cfg.<path> [value]`` overrides pulled out of ``sys.argv`` by :func:`add_env_cfg_args`.
_ENV_CFG_PREFIXES: tuple[str, ...] = ("--env-cfg.", "--env_cfg.")


def _pop_env_cfg_overrides() -> list[tuple[str, str | None]]:
    """Remove ``--env-cfg.<path> [value]`` / ``--env-cfg.<path>=value`` from ``sys.argv``.

    Isaac Lab 3 cfg classes cannot be introspected by tyro (fields annotated with names imported
    only under ``TYPE_CHECKING``, e.g. ``DirectRLEnvCfg.xr: XrCfg``), so the env cfg is an opaque
    tyro field and these overrides are applied by :func:`apply_env_cfg_overrides` instead.
    A flag followed by another ``--`` option (or nothing) is a boolean switch."""
    out: list[tuple[str, str | None]] = []
    argv = sys.argv[1:]
    keep = [sys.argv[0]]
    i = 0
    while i < len(argv):
        a = argv[i]
        prefix = next((p for p in _ENV_CFG_PREFIXES if a.startswith(p)), None)
        if prefix is None:
            keep.append(a)
            i += 1
            continue
        key = a[len(prefix):]
        if "=" in key:
            key, value = key.split("=", 1)
            i += 1
        elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            value = argv[i + 1]
            i += 2
        else:
            value = None
            i += 1
        out.append((key, value))
    sys.argv[:] = keep
    return out


def _coerce(value: str | None, current: Any, key: str) -> Any:
    if value is None:  # bare switch: --env-cfg.x / --env-cfg.no-x
        return not key.split(".")[-1].startswith("no-")
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes", "on")
    if isinstance(current, (int, float)):
        # a float field may carry an int default (episode_length_s = 30)
        number = float(value)
        return int(number) if isinstance(current, int) and number.is_integer() and "." not in value else number
    if current is None and value.lower() in ("none", "null"):
        return None
    if isinstance(current, (tuple, list)):
        import ast

        parsed = ast.literal_eval(value)
        return type(current)(parsed if isinstance(parsed, (tuple, list)) else (parsed,))
    if current is None:
        import ast

        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def apply_env_cfg_overrides(env_cfg: Any, overrides: list[tuple[str, str | None]]) -> None:
    """Set each ``a.b-c`` override on ``env_cfg`` (``-`` and ``_`` are the same), typed by the
    current value. Unknown paths raise ``AttributeError``."""
    for key, value in overrides:
        parts = key.replace("-", "_").split(".")
        name = parts[-1]
        if value is None and name.startswith("no_"):
            name = name[3:]
        obj = env_cfg
        for part in parts[:-1]:
            obj = getattr(obj, part)
        if not hasattr(obj, name):
            raise AttributeError(f"--env-cfg.{key}: {type(obj).__name__} has no field {name!r}")
        setattr(obj, name, _coerce(value, getattr(obj, name), key))
        print(f"[INFO]: --env-cfg.{key} -> {getattr(obj, name)!r}")
def add_env_cfg_args(args: T) -> T:
    """
    if you want a script/cli tool that has a --task argument and a corresponding typed env_cfg argument, decorate the Args class with this

    e.g.

    @add_env_cfg_args
    @dataclass
    class MyArgs(BaseArgs):
        # ...
    
    tyro.cli(MyArgs)
    """
    from isaaclab_tasks.utils import parse_env_cfg
    # Save the task id from sys.argv if specified, otherwise use Args default and add it to sys.argv
    specified_task = None
    for i, arg in enumerate(sys.argv):
        if arg.startswith("--task"):
            # Could be --task=TaskName or --task TaskName
            if "=" in arg:
                specified_task = arg.split("=")[1]
            elif (i + 1) < len(sys.argv):
                specified_task = sys.argv[i + 1]
            break
    if specified_task is None:
        specified_task = args.task
    if not specified_task:
        # no task to read a cfg from (e.g. --help without --task): env_cfg stays None
        return args
    # now we need to find the correct env config
    env_cfg: BaseEnvCfg = parse_env_cfg(
        specified_task, #device=args.device, num_envs=args.num_envs, use_fabric=not args.disable_fabric
    )
    overrides = _pop_env_cfg_overrides()
    cfg_cls = env_cfg.__class__

    def _env_cfg_factory() -> Any:
        cfg = cfg_cls()
        apply_env_cfg_overrides(cfg, overrides)
        return cfg

    parent_post_init = getattr(args, "__post_init__", None)

    def __post_init__(self: Any) -> None:
        # built after tyro: a cfg instance as the field default would be introspected by tyro
        if self.env_cfg is None:
            self.env_cfg = _env_cfg_factory()
        if parent_post_init is not None:
            parent_post_init(self)

    args = make_dataclass(
        BaseArgs.__name__,
        [("env_cfg", Suppress[Any], field(default=None))],
        bases=(args,),
        namespace={"__post_init__": __post_init__},
    )
    return args