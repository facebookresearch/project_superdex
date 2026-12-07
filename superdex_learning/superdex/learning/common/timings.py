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

"""The trainer's phases, each timed once: a log row's seconds and its ``time/<phase>_s`` breakdown
come from the same measurement.

    with shared().phase("collect") as collecting:
        w = collect()
    collect_s = collecting.seconds

A phase entered inside another on the same thread is named by its path (``learn/minibatches``);
phases may run on several threads at once, each nesting its own. On CUDA a phase is host time:
kernels it launched can finish in a later one.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class Span:
    seconds: float = 0.0
    """The phase's seconds, once it ends."""


class Timings:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local = threading.local()
        self._total: dict[str, float] = {}
        self._window: dict[str, float] = {}
        self._laps: dict[str, float] = {}

    @contextmanager
    def phase(self, name: str) -> Iterator[Span]:
        """Times the ``with`` body as phase `name`, nested in this thread's open phase."""
        stack = self._stack()
        stack.append(f"{stack[-1]}/{name}" if stack else name)
        span = Span()
        start = time.perf_counter()
        try:
            yield span
        finally:
            span.seconds = time.perf_counter() - start
            self._add(stack.pop(), span.seconds)

    def record(self, name: str, seconds: float) -> None:
        """Adds `seconds` timed elsewhere as phase `name`, nested in this thread's open phase."""
        stack = self._stack()
        self._add(f"{stack[-1]}/{name}" if stack else name, seconds)

    def lap(self, name: str) -> float:
        """Ends phase `name` and starts the next: the seconds since its previous lap (0 for the
        first, which only starts the clock)."""
        now = time.perf_counter()
        with self._lock:
            start = self._laps.get(name, now)
            self._laps[name] = now
        if now > start:
            self._add(name, now - start)
        return now - start

    def total_s(self, name: str) -> float:
        """The seconds of every phase named `name` so far, wherever it nests."""
        with self._lock:
            return self._total.get(name, 0.0)

    def take(self) -> dict[str, float]:
        """The seconds of each phase, by path, since the previous `take`."""
        with self._lock:
            window, self._window = self._window, {}
        return window

    def _stack(self) -> list[str]:
        if not hasattr(self._local, "stack"):
            self._local.stack = []
        return self._local.stack

    def _add(self, path: str, seconds: float) -> None:
        name = path.rpartition("/")[2]
        with self._lock:
            self._total[name] = self._total.get(name, 0.0) + seconds
            self._window[path] = self._window.get(path, 0.0) + seconds


_shared: Timings | None = None


def shared() -> Timings:
    """The process's timings, which every part of the trainer adds its phases to."""
    global _shared
    if _shared is None:
        _shared = Timings()
    return _shared
