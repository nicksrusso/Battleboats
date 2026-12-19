"""Spawn process-pool helpers: SIGTERM-aware stop and a shutdown that reaps children.

``ProcessPoolExecutor.shutdown(wait=False)`` returns while workers are still
alive. If the parent then exits, those spawn children are reparented to PID 1.
League trainers install a stop flag on SIGTERM/SIGINT, leave the collection
loop, and call ``shutdown_executor`` so every worker is joined or killed.
"""

from __future__ import annotations

import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, List, Optional


class StopFlag:
    """Set by SIGTERM/SIGINT so the trainer can save state and reap workers."""

    def __init__(self) -> None:
        self.requested = False
        self.signum: Optional[int] = None

    def install(self) -> "StopFlag":
        def _handle(signum: int, _frame: Any) -> None:
            self.requested = True
            self.signum = int(signum)

        signal.signal(signal.SIGTERM, _handle)
        signal.signal(signal.SIGINT, _handle)
        return self

    def reason(self) -> Optional[str]:
        if not self.requested:
            return None
        name = signal.Signals(self.signum).name if self.signum is not None else "signal"
        return f"{name} received"


def executor_processes(ex: ProcessPoolExecutor) -> List[Any]:
    procs = getattr(ex, "_processes", None) or {}
    return [p for p in procs.values() if p is not None]


def shutdown_executor(
    ex: Optional[ProcessPoolExecutor],
    *,
    timeout: float = 30.0,
    kill_timeout: float = 5.0,
) -> None:
    """Cancel pending work, then join / terminate / kill every worker process."""
    if ex is None:
        return
    # Snapshot first: shutdown() may clear executor._processes while workers
    # are still running, which is how spawn children get reparented to PID 1.
    procs = executor_processes(ex)
    try:
        ex.shutdown(wait=False, cancel_futures=True)
    except TypeError:
        ex.shutdown(wait=False)
    deadline = time.time() + max(0.0, timeout)
    for p in procs:
        remaining = max(0.0, deadline - time.time())
        p.join(remaining)
    for p in procs:
        if p.is_alive():
            p.terminate()
    deadline = time.time() + max(0.0, kill_timeout)
    for p in procs:
        remaining = max(0.0, deadline - time.time())
        p.join(remaining)
        if p.is_alive():
            try:
                p.kill()
            except OSError:
                pass
            p.join(1.0)


def child_pids(parent: Optional[int] = None) -> List[int]:
    """PIDs whose parent is ``parent`` (default: this process), from /proc."""
    parent = os.getpid() if parent is None else int(parent)
    out: List[int] = []
    proc = "/proc"
    try:
        names = os.listdir(proc)
    except OSError:
        return out
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc, name, "stat"), encoding="utf-8") as fh:
                st = fh.read().split()
            if int(st[3]) == parent:
                out.append(int(st[0]))
        except (OSError, ValueError, IndexError):
            continue
    return out


def wait_until(pred: Callable[[], bool], timeout: float, interval: float = 0.05) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return pred()
