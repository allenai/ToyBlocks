#!/usr/bin/env python3
"""Run render.py to completion and then actually make it exit.

render.py prints ``[render] all jobs done`` immediately before a teardown that can hang --
Isaac/Kit does not reliably return from ``simulation_app.close()``. The datagen and play
pipelines run it inside a ``bash -c a && b`` chain or as one item of the local GPU-slot pool,
where a hang does not just waste a GPU, it blocks ``run_local_stage`` forever and the pipeline
never reaches merge.

So success is decided by the log marker and the on-disk result, never by the exit status.
Output is read on a thread, so the stall and hard timeouts are checked every couple of seconds
even while the child is alive and silent.

    python scripts/render/run_local_render.py -- <the full render.py argv>

Exit codes: 0 marker seen, 3 stall timeout, 4 hard timeout, 5 exited 0 without the marker,
otherwise the child's own non-zero exit code.
"""
from __future__ import annotations

import argparse
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import IO

MARKER = "all jobs done"   # render.py prints this just before its teardown
GRACE_SECONDS = 30         # let it close cleanly after the marker before we SIGKILL the pgid
POLL_SECONDS = 2.0         # how often the timeouts are checked while the child is silent
EXIT_DRAIN_SECONDS = 5.0   # after the child exits, how long to wait for its pipe to reach EOF


def _killpg(pgid: int) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        time.sleep(2)


def _pump(stream: IO[str], lines: queue.Queue[str | None]) -> None:
    """Forward every line of *stream* into *lines*; None marks EOF."""
    try:
        for line in stream:
            lines.put(line)
    except (OSError, ValueError):  # pipe closed by our own kill
        pass
    finally:
        lines.put(None)


def _echo(line: str) -> None:
    sys.stdout.write(line)
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stall-timeout", type=int, default=3600,
                    help="SIGKILL if the render prints nothing for this long (0 disables)")
    ap.add_argument("--hard-timeout", type=int, default=0,
                    help="SIGKILL after this many seconds regardless (0 disables)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="-- followed by the render.py command line")
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        print("[run_local_render] no command given", file=sys.stderr)
        return 2

    started = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True, text=True, errors="replace", bufsize=1)
    pgid = os.getpgid(proc.pid)
    lines: queue.Queue[str | None] = queue.Queue()
    assert proc.stdout is not None
    threading.Thread(target=_pump, args=(proc.stdout, lines), daemon=True).start()
    last_out = time.monotonic()
    eof = False
    exited_at: float | None = None

    while True:
        try:
            line = lines.get(timeout=POLL_SECONDS)
        except queue.Empty:
            line = ""
        if line is None:
            eof = True
        elif line:
            _echo(line)
            last_out = time.monotonic()
            if MARKER in line:
                print(f"[run_local_render] marker seen; {GRACE_SECONDS}s grace then SIGKILL "
                      f"(render.py can hang in teardown)", flush=True)
                deadline = time.monotonic() + GRACE_SECONDS
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        rest = lines.get(timeout=min(1.0, max(0.0, deadline - time.monotonic())))
                    except queue.Empty:
                        continue
                    if rest:
                        _echo(rest)
                if proc.poll() is None:
                    _killpg(pgid)
                print(f"[run_local_render] done in {int(time.monotonic() - started)}s", flush=True)
                return 0

        if proc.poll() is not None:
            # keep reading until EOF so a marker still in the pipe is not missed; a grandchild
            # holding the pipe open bounds that wait
            exited_at = exited_at if exited_at is not None else time.monotonic()
            if not eof and time.monotonic() - exited_at < EXIT_DRAIN_SECONDS:
                continue
            _killpg(pgid)
            rc = proc.returncode
            print(f"[run_local_render] exited rc={rc} WITHOUT the '{MARKER}' marker", flush=True)
            return rc if rc else 5

        now = time.monotonic()
        if args.stall_timeout and now - last_out > args.stall_timeout:
            print(f"[run_local_render] no output for {int(now - last_out)}s -> SIGKILL", flush=True)
            _killpg(pgid)
            return 3
        if args.hard_timeout and now - started > args.hard_timeout:
            print(f"[run_local_render] hard timeout {args.hard_timeout}s -> SIGKILL", flush=True)
            _killpg(pgid)
            return 4


if __name__ == "__main__":
    sys.exit(main())
