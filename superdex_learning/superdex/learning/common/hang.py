# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Diagnostics for a stuck or slow distributed run: log lines tagged with their rank, every Python
thread's stack dumped when a phase of an iteration stalls (and on SIGUSR1), and the logs flushed
before a scheduler's kill. None of it changes what a run computes."""

from __future__ import annotations

import faulthandler
import logging
import signal
import sys
import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import TypeVar

logger: logging.Logger = logging.getLogger(__name__)
_T = TypeVar("_T")

# superdex-train's --hang_dump_s default: a phase without progress this long dumps the stacks.
HANG_DUMP_S: float = 600.0


def tag_rank_logs(rank: int, world_size: int) -> None:
    """Prefixes every log line of the root logger's handlers with ``[rank r/W]``."""
    formatter = logging.Formatter(f"%(asctime)s [rank {rank}/{world_size}] %(message)s")
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)


def line_buffered_output() -> None:
    """Writes stdout and stderr out at every line, so a killed process keeps what it printed."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(line_buffering=True)


def flush_logs() -> None:
    """Flushes the root logger's handlers, stdout and stderr."""
    for handler in logging.getLogger().handlers:
        handler.flush()
    sys.stdout.flush()
    sys.stderr.flush()


def dump_stacks(reason: str) -> None:
    """Logs `reason`, then every Python thread's stack to stderr."""
    logger.error("%s; every thread's stack follows", reason)
    flush_logs()
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    sys.stderr.flush()


def dump_stacks_on_sigusr1() -> None:
    """``kill -USR1 <pid>`` dumps every Python thread's stack to stderr, even while one holds the
    GIL in C++. Linux and macOS only: Windows has no SIGUSR1."""
    if sys.platform == "win32":
        logger.info("Windows has no SIGUSR1: stacks dump only when a phase stalls")
        return
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)


def call_bounded(
    fn: Callable[[], _T], timeout_s: float, *, name: str | None = None
) -> tuple[bool, _T | None]:
    """Runs `fn` on a daemon thread for at most `timeout_s`: ``(True, its result)``, or
    ``(False, None)`` while it is still running (it goes on in the background). Its error is
    raised here."""
    out: list[_T] = []
    err: list[BaseException] = []

    def target() -> None:
        try:
            out.append(fn())
        except BaseException as exc:  # noqa: B036 -- raised on the caller's thread
            err.append(exc)

    thread = threading.Thread(target=target, name=name, daemon=True)
    thread.start()
    thread.join(max(timeout_s, 0.0))
    if thread.is_alive():
        return False, None
    if err:
        raise err[0]
    return True, out[0]


class HangWatchdog:
    """While entered with a positive `timeout_s`, a thread dumps the stacks (dump_stacks) once each
    time `timeout_s` passes without a beat, naming the phase the last beat began; it never stops
    the run. 0 turns it off."""

    def __init__(self, timeout_s: float, rank: int = 0) -> None:
        self.timeout_s, self.rank = timeout_s, rank
        self._phase = "start"
        self._last = time.monotonic()
        self._dumped = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def beat(self, phase: str) -> None:
        with self._lock:
            self._phase, self._last, self._dumped = phase, time.monotonic(), False

    def __enter__(self) -> HangWatchdog:
        if self.timeout_s > 0:
            self.beat("start")
            self._thread = threading.Thread(
                target=self._watch, name="hang_watchdog", daemon=True
            )
            self._thread.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _watch(self) -> None:
        while not self._stop.wait(min(self.timeout_s, 5.0)):
            with self._lock:
                stalled = time.monotonic() - self._last
                due = not self._dumped and stalled >= self.timeout_s
                if due:
                    self._dumped = True
                phase = self._phase
            if due:
                dump_stacks(
                    f"rank {self.rank}: no progress for {stalled:.0f} s in {phase} "
                    f"(--hang_dump_s {self.timeout_s:g})"
                )
