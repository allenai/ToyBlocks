"""Shared helpers for the sim2real tests.

Most of ``toyblocks.serving.sim2real`` imports rcs and vlagents, which only the
``deployment`` extra installs, so test modules that need them skip without them
(``pytest.importorskip``). ``test_target_heatmap.py`` needs neither. No test
here touches a robot, a camera or a GPU: the robot connection, the gripper and
the policy model are replaced by fakes.

    uv pip install -e '.[dev,deployment]'
    pytest tests/sim2real -v
"""

from __future__ import annotations

import socket

import pytest


@pytest.fixture
def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        return int(sock.getsockname()[1])
