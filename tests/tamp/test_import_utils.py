"""resolve_module_from_path maps a domain folder to its importable module path."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from toyblocks.utils.import_utils import resolve_module_from_path


@pytest.fixture
def fake_pkg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # a checkout directory named like the package it holds: <tmp>/fakepkg/src/fakepkg
    pkg_dir = tmp_path / "fakepkg" / "src" / "fakepkg"
    (pkg_dir / "tamp" / "blocks").mkdir(parents=True)
    module = types.ModuleType("fakepkg")
    module.__path__ = [str(pkg_dir)]
    monkeypatch.setitem(sys.modules, "fakepkg", module)
    return pkg_dir


def test_absolute_path_inside_same_named_checkout(fake_pkg: Path) -> None:
    assert resolve_module_from_path(fake_pkg / "tamp" / "blocks") == "fakepkg.tamp.blocks"
    assert resolve_module_from_path(str(fake_pkg / "tamp" / "blocks")) == "fakepkg.tamp.blocks"


def test_relative_path(fake_pkg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(fake_pkg.parent.parent)
    assert resolve_module_from_path("src/fakepkg/tamp/blocks") == "fakepkg.tamp.blocks"


def test_unverifiable_path_keeps_first_match(fake_pkg: Path) -> None:
    assert resolve_module_from_path("elsewhere/fakepkg/tamp") == "fakepkg.tamp"


def test_no_loaded_module() -> None:
    assert resolve_module_from_path("no/such/module_dir") is None


def test_repo_domain_path() -> None:
    import toyblocks

    domain = Path(toyblocks.__path__[0]) / "tamp" / "blocks"
    assert resolve_module_from_path(domain) == "toyblocks.tamp.blocks"
