"""Isaac Sim launch for the env-randomization tests.

These tests require Isaac Lab / IsaacSim with GPU access. The app must be
launched before any isaac import happens, so it is done at collection time here
rather than in the rootdir conftest -- the rootdir conftest is also loaded for
the CPU-only test tiers, which must be collectable without Isaac Lab.

Run:
    pytest tests/env_randomization -v
    pytest tests/env_randomization -v --scene droid_with_box_table
"""

import os
import sys

import pytest
from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """Leave the process carrying pytest's status, before Kit's shutdown runs.

    Kit's shutdown runs at interpreter exit and returns 0 regardless of the test
    outcome, so a failing test here reported ``1 failed`` and the CI step still
    passed. ``trylast`` so the terminal reporter (and any junit/report writer)
    has already run. No ``simulation_app.close()``: the repo skips it
    deliberately because it hangs -- see the comment in
    ``scripts/generate_task_from_pddl.py``.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(exitstatus))
