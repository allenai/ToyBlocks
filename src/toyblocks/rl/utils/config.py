import copy
import dataclasses
from pathlib import Path
from typing import TypeVar, get_type_hints

import tyro

from toyblocks.rl.envs.make import EnvConfig

ConfigT = TypeVar("ConfigT")
_EMPTY_SHELL_CACHE: dict[type, type] = {}


def resolve_path(path: str | Path) -> Path:
    """Expand ``~`` for filesystem use without mutating the caller's stored value.

    Use this at the point a path is actually opened/read/written. Prefer keeping
    config fields in their original (possibly ``~``-relative) form so logged
    configs (e.g. to wandb) stay portable across machines/users.
    """

    return Path(path).expanduser()


def empty_shell(config_type: type) -> type:
    """Create a recursive dataclass containing optional overrides for ``config_type``."""

    assert dataclasses.is_dataclass(config_type), f"Expected a dataclass type, got {config_type}"
    if config_type in _EMPTY_SHELL_CACHE:
        return _EMPTY_SHELL_CACHE[config_type]

    type_hints = get_type_hints(config_type)
    shell_fields = []
    for source_field in dataclasses.fields(config_type):
        if not source_field.init:
            continue

        field_type = type_hints[source_field.name]
        if dataclasses.is_dataclass(field_type):
            shell_type = empty_shell(field_type)
            shell_fields.append(
                (
                    source_field.name,
                    shell_type,
                    dataclasses.field(default_factory=shell_type),
                )
            )
        else:
            shell_fields.append(
                (
                    source_field.name,
                    field_type | None,
                    dataclasses.field(default=None),
                )
            )

    shell_type = dataclasses.make_dataclass(
        f"Empty{config_type.__name__}",
        shell_fields,
        namespace={"__module__": config_type.__module__},
    )
    _EMPTY_SHELL_CACHE[config_type] = shell_type
    return shell_type


def apply_overrides(config: ConfigT, overrides: object) -> ConfigT:
    """Apply non-``None`` values from an empty shell to a copy of ``config``."""

    assert dataclasses.is_dataclass(config), f"Expected a dataclass instance, got {type(config)}"
    assert dataclasses.is_dataclass(overrides), (
        f"Expected a dataclass override instance, got {type(overrides)}"
    )
    result = copy.deepcopy(config)
    _apply_overrides(result, overrides)
    return result


def _apply_overrides(config: object, overrides: object) -> None:
    for override_field in dataclasses.fields(overrides):
        override = getattr(overrides, override_field.name)
        if override is None:
            continue

        current = getattr(config, override_field.name)
        if dataclasses.is_dataclass(current) and dataclasses.is_dataclass(override):
            _apply_overrides(current, override)
        else:
            setattr(config, override_field.name, copy.deepcopy(override))


def config_cli(base_configs: dict[str, tuple[str, ConfigT]]) -> ConfigT:
    """``tyro.extras.overridable_config_cli`` that also routes ``--<field>.env-cfg.*`` args onto
    ``<field>._post_parse_cfg_args`` for every ``EnvConfig`` field, since the task cfg they target is only
    parsed in ``EnvConfig.setup`` once a SimulationApp is running."""
    config, unknown_args = tyro.cli(
        tyro.extras.subcommand_type_from_defaults(
            defaults={name: cfg for name, (_, cfg) in base_configs.items()},
            descriptions={name: desc for name, (desc, _) in base_configs.items()},
        ),
        config=(tyro.conf.AvoidSubcommands,),
        return_unknown_args=True,
    )
    env_configs: dict[str, EnvConfig] = {
        f"--{f.name.replace('_', '-')}.env-cfg.": getattr(config, f.name)
        for f in dataclasses.fields(config)
        if isinstance(getattr(config, f.name), EnvConfig)
    }
    target: EnvConfig | None = None
    for arg in unknown_args:
        flag, sep, value = arg.partition("=")
        if flag.startswith("--"):
            flag = flag.replace("_", "-")
            prefix = next((p for p in env_configs if flag.startswith(p)), None)
            assert prefix is not None, f"Unrecognized argument {arg!r}"
            target = env_configs[prefix]
            arg = "--" + flag.removeprefix(prefix) + sep + value
        assert target is not None, f"Unrecognized argument {arg!r}"
        target._post_parse_cfg_args.append(arg)
    return config