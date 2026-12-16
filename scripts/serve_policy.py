"""Generic policy server — loads any BasePolicy subclass and serves it.

This script is a thin launcher.  ToyBlocks provides the interface
(:class:`~toyblocks.serving.BasePolicy`) and the transport
(:class:`~toyblocks.serving.PolicyServer`); the **model implementation
lives in the model's own repository**.

Usage::

    python scripts/serve_policy.py \\
        --policy_cls my_package.my_module.MyPolicy \\
        --port 8000

The class referenced by ``--policy_cls`` must:

1. Be a subclass of ``toyblocks.serving.BasePolicy``.
2. Implement ``infer(obs: dict) -> dict`` returning at least
   ``{"actions": np.ndarray}``.
3. Have a no-argument constructor (all config should be handled
   internally or via env vars / config files).

The server is a WebSocket+msgpack server that is wire-compatible with
``scripts/evaluate.py``.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import socket

import tyro

from toyblocks.serving import BasePolicy, PolicyServer


@dataclasses.dataclass
class Args:
    """Policy serving arguments."""

    policy_cls: str = ""
    """Fully-qualified class name for the policy to serve
    (e.g. 'my_package.my_module.MyPolicy'). The class must subclass
    ``toyblocks.serving.BasePolicy`` and have a no-arg constructor."""

    host: str = "0.0.0.0"
    """Host to bind the WebSocket server to."""
    port: int = 8000
    """Port to bind the WebSocket server to."""


def _load_policy(cls_path: str) -> BasePolicy:
    """Dynamically import and instantiate a BasePolicy subclass."""
    if not cls_path:
        raise ValueError(
            "--policy_cls is required.\n"
            "Example: --policy_cls my_package.my_module.MyPolicy"
        )

    module_path, _, cls_name = cls_path.rpartition(".")
    if not module_path:
        raise ValueError(
            f"--policy_cls must be a fully-qualified name "
            f"(e.g. 'pkg.module.ClassName'), got {cls_path!r}"
        )

    module = importlib.import_module(module_path)
    cls = getattr(module, cls_name)

    if not (isinstance(cls, type) and issubclass(cls, BasePolicy)):
        raise TypeError(
            f"{cls_path} is not a subclass of toyblocks.serving.BasePolicy"
        )

    return cls()


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, force=True)

    policy = _load_policy(args.policy_cls)

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Serving %s on %s (%s), port %d", args.policy_cls, hostname, local_ip, args.port)

    server = PolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
    )
    server.serve_forever()


if __name__ == "__main__":
    main(tyro.cli(Args))
