"""Load Isaac Sim 5.1 codegen env packages on Isaac 6.

Datasets rendered on 5.1 (and the dec11_i6_* vecgen datasets, whose env packages were rewritten
with the 5.1 template for the 5.1 render) carry an ``env.py`` that Isaac 6's ``BaseEnv`` cannot
build (no ``_setup_domain_randomization_values``, 5.1 ``create_cuboid`` / ``create_toy_block``
signatures). :func:`isaac6_env_file` regenerates the package with this checkout's codegen and
splices in the source's literal tables (block specs, per-slot sizes, table heights, friction), so
every env slot spawns exactly what the episodes were recorded with.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path
from typing import Any

#: suffix of the regenerated package (also its import name), so it never shadows the source
I6_SUFFIX = "__isaac6"
_TABLE_KEYS = ("block_names", "block_specs", "randomizations",
               "MAX_NON_SIM_STATE_RANDOMIZATIONS", "derive_block_scale_from_size")


def is_isaac6_package(env_py: str) -> bool:
    return "_setup_domain_randomization_values" in env_py


def _scene_tables(tree: ast.Module) -> dict[str, Any]:
    """Literal assignments of ``_setup_scene_objects`` plus the class's ``_GOAL_TEXTS``."""
    out: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_setup_scene_objects":
            for stmt in ast.walk(node):
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and stmt.targets[0].id in _TABLE_KEYS):
                    out[stmt.targets[0].id] = ast.literal_eval(stmt.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == "_GOAL_TEXTS" and node.value is not None:
            out["_GOAL_TEXTS"] = ast.literal_eval(node.value)
    missing = [k for k in (*_TABLE_KEYS[:3], "_GOAL_TEXTS") if k not in out]
    if missing:
        raise ValueError(f"5.1 env package: could not read {missing} from env.py")
    return out


def _cfg_scene_preset(cfg_py: str) -> str | None:
    for node in ast.walk(ast.parse(cfg_py)):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(tgt, ast.Name) and tgt.id == "scene_preset_id" and node.value is not None:
                return ast.literal_eval(node.value)
    return None


def _splice(code: str, name: str, value: Any) -> str:
    """Replace the generated ``<indent>name = <literal>`` line with the source's literal."""
    lines = code.split("\n")
    start = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("def _setup_scene_objects("))
    hits = [i for i, ln in enumerate(lines) if i > start and ln.lstrip().startswith(f"{name} = ")]
    if not hits:
        raise ValueError(f"generated _setup_scene_objects has no '{name} = ' line")
    i = hits[0]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    lines[i] = f"{indent}{name} = {value!r}"
    return "\n".join(lines)


def isaac6_env_file(env_file: str, cache_root: str) -> str:
    """``env_file`` itself when it is an Isaac 6 package, else the ``env.py`` of an Isaac 6
    package regenerated under ``cache_root`` with the source's exact scene tables."""
    from toyblocks.tamp.blocks import template as _template
    from toyblocks.tamp.blocks.template.codegen import generate_environment_code, write_env_package

    src_dir = Path(env_file).resolve().parent
    env_py = (src_dir / "env.py").read_text()
    if is_isaac6_package(env_py):
        return env_file
    tables = _scene_tables(ast.parse(env_py))
    name = src_dir.name
    out_dir = Path(cache_root) / f"{name}{I6_SUFFIX}"
    stamp = out_dir / ".source_env_py_size"
    if (out_dir / "env.py").exists() and stamp.exists() and stamp.read_text() == str(len(env_py)):
        return str(out_dir / "env.py")
    max_slots = int(tables.get("MAX_NON_SIM_STATE_RANDOMIZATIONS", 8))
    info = generate_environment_code(
        domain_path=str(Path(_template.__file__).resolve().parents[1]),
        task_name=f"{name}{I6_SUFFIX}",
        block_names=list(tables["block_names"]),
        goal_texts=list(tables["_GOAL_TEXTS"]),
        goal_display_name=name,
        scene_preset_id=_cfg_scene_preset((src_dir / "env_cfg.py").read_text()),
        max_non_sim_state_randomizations=max_slots,
    )
    code = info["env_code"]
    for key in _TABLE_KEYS:
        if key in tables:
            code = _splice(code, key, tables[key])
    info["env_code"] = code
    if out_dir.exists():
        shutil.rmtree(out_dir)
    write_env_package(str(out_dir), env_info=info, env_id=f"{name}{I6_SUFFIX}-v0")
    for extra in ("problems", "problems.json", "profiles.json", "non_sim_state_randomizations.json"):
        p = src_dir / extra
        if p.is_dir():
            shutil.copytree(p, out_dir / extra)
        elif p.exists():
            shutil.copy2(p, out_dir / extra)
    (out_dir / "source_env.json").write_text(json.dumps({"source": str(src_dir)}, indent=1))
    stamp.write_text(str(len(env_py)))
    print(f"[render] env package {name}: 5.1 codegen -> Isaac 6 codegen at {out_dir} "
          f"({len(tables['block_names'])} blocks, {max_slots} slots, source tables kept)")
    return str(out_dir / "env.py")
