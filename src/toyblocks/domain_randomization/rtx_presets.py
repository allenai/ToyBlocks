"""Named launch-time RTX settings for the render (``rtx_preset:`` in a flags yaml).

A preset is ``rtx_presets/<name>.yaml`` holding a ``carb_settings`` mapping. It is applied as kit
args before the app launches, under the flags' own ``carb_settings`` (those win on a shared key).
``isaac6`` keeps Isaac Lab 3's headless rendering kit; ``isaac51`` pins the values Isaac Sim 5.1
rendered with (Isaac Lab 2's kit plus its ``balanced`` rendering mode).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PRESET_DIR = Path(__file__).resolve().parent / "rtx_presets"


def available() -> list[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.yaml"))


def preset_carb_settings(name: str | None) -> dict[str, Any]:
    """The preset's carb settings (``{}`` for no preset)."""
    if not name:
        return {}
    path = PRESET_DIR / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"unknown rtx_preset {name!r}; have {available()}")
    return dict((yaml.safe_load(path.read_text()) or {}).get("carb_settings") or {})


def merged_carb_settings(flags: dict[str, Any], override: str | None = None) -> dict[str, Any]:
    """Preset (``override`` or ``flags['rtx_preset']``) under the flags' own ``carb_settings``."""
    name = override or (flags or {}).get("rtx_preset")
    return {**preset_carb_settings(name), **dict((flags or {}).get("carb_settings") or {})}
