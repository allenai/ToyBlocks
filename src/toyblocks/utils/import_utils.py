from pathlib import Path
import sys
from typing import overload

@overload
def resolve_module_from_path(path: str) -> str | None: ...
@overload
def resolve_module_from_path(path: Path) -> str | None: ...
def resolve_module_from_path(path: str | Path) -> str | None:
    """
    Resolve a module from a filepath (e.g. src/toyblocks/tamp/blocks/ -> toyblocks.tamp.blocks).

    Finds the root module from the filepath and returns the module path string that can be imported via importlib.import_module.
    A path part counts as the root only if it is that loaded package's directory, so a checkout
    named like the package (e.g. /root/toyblocks/src/toyblocks/...) resolves to the inner one.

    Returns None if no module is found.
    """
    if isinstance(path, str):
        path = Path(path)
    module_path_parts = path.parts
    fallback = None
    for i, module in enumerate(module_path_parts):
        if module not in sys.modules:
            continue
        dotted = ".".join(module_path_parts[i:])
        package_dirs = {Path(d).resolve() for d in getattr(sys.modules[module], "__path__", ())}
        if Path(*module_path_parts[: i + 1]).resolve() in package_dirs:
            return dotted
        fallback = fallback or dotted
    return fallback