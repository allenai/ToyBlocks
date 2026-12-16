"""
Code to launch the Isaac App. Must be run at the top of every scrip that uses the simulator or imports anything isaac related
"""

import argparse
import os
import sys

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

from isaaclab.app import AppLauncher  # noqa: E402  (import after the EULA env var is set)


def _enable_legacy_isaac_extensions() -> None:
    """Enable deprecated Isaac Sim Kit extensions the TAMP datagen backend imports.
    """
    try:
        import isaacsim
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        deprecated_dir = os.path.join(os.path.dirname(isaacsim.__file__), "extsDeprecated")
        if os.path.isdir(deprecated_dir):
            manager.add_path(deprecated_dir)
        manager.set_extension_enabled_immediate("isaacsim.core.prims", True)
    except Exception:
        pass


# Isaac Sim's RTX refuses drivers 570.00-570.158.00 (some cluster nodes run
# 570.124) and its cameras then render black; the Newton Warp renderer is unaffected.
_RTX_DRIVER_CHECK_OFF = "--/rtx/verifyDriverVersion/enabled=false"


def _with_rtx_kit_args(kit_args: str) -> str:
    """``kit_args`` plus the RTX driver-check override when TOYBLOCKS_CAMERA_RENDERER=isaac_rtx."""
    if os.environ.get("TOYBLOCKS_CAMERA_RENDERER") != "isaac_rtx" or _RTX_DRIVER_CHECK_OFF in kit_args:
        return kit_args
    return f"{kit_args} {_RTX_DRIVER_CHECK_OFF}".strip()


def launch_app():
    # Import the venv's Warp before the Omniverse app starts: Isaac Sim's omni.warp.core
    # extension otherwise puts its bundled (older) Warp first on sys.path, and cuRobo
    # needs the Warp version pinned in pyproject.
    import warp  # noqa: F401

    parser = argparse.ArgumentParser(description="Launch the Isaac App.")
    AppLauncher.add_app_launcher_args(parser)
    for _flag in ("--headless", "--enable_cameras"):
        if _flag not in parser._option_string_actions:
            parser.add_argument(_flag, action="store_true", default=False)
    parser._option_string_actions.pop("-h")
    parser._option_string_actions.pop("--help")
    args, _ = parser.parse_known_args()
    args.kit_args = _with_rtx_kit_args(getattr(args, "kit_args", "") or "")
    # Remove any instance of '-h' and '--help' from sys.argv to avoid triggering the default isaac help message
    original_argv = sys.argv
    sys.argv = [arg for arg in sys.argv if arg not in ("-h", "--help")]
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    sys.argv = original_argv
    _enable_legacy_isaac_extensions()
    return simulation_app


def launch_app_no_cli(
    *,
    headless: bool = False,
    enable_cameras: bool = False,
    device: str = "cuda:0",
    experience: str = "",
    kit_args: str = "",
    rendering_mode: str = "balanced",
    **kwargs,
):
    app_launcher = AppLauncher(
        headless=headless,
        enable_cameras=enable_cameras,
        device=device,
        experience=experience,
        kit_args=_with_rtx_kit_args(kit_args),
        rendering_mode=rendering_mode,
        **kwargs,
    )
    simulation_app = app_launcher.app
    _enable_legacy_isaac_extensions()
    return simulation_app