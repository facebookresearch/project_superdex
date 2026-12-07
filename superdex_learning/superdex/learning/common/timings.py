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
come from the same measurement, and so do the trace's events.

    with shared().phase("collect") as collecting:
        w = collect()
    collect_s = collecting.seconds

A phase entered inside another on the same thread is named by its path (``learn/minibatches``);
phases may run on several threads at once, each nesting its own. On CUDA a phase is host time:
kernels it launched can finish in a later one.

After `trace_to`, each phase and lap is also an event, with its start and end on its thread, in a
Chrome JSON trace that Perfetto opens. A trace file is written at each `take` as plain JSON,
``<stem>.json.part``, whose closing bracket Perfetto does without, so a trace whose writer died
still opens. When it closes (the next `trace_to`, or `close_trace`), it is gzipped to
``<stem>.json.gz``, which Perfetto opens too, or left as ``<stem>.json`` if it cannot be. Syncs of
a run directory skip ``.part`` and ``.tmp`` files, so they copy each file once, closed. A trace
that cannot be written is a warning, and the timings go on without it.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import logging
import os
import shutil
import threading
import time
import zlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

logger: logging.Logger = logging.getLogger(__name__)

# A phase's name, start and end (`time.perf_counter`) and thread name.
Event = tuple[str, float, float, str]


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
        self._trace: _Trace | None = None
        self._events: list[Event] = []
        # Microseconds from `time.perf_counter` to the wall clock, shared by every trace file.
        self._offset_us: float | None = None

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
            end = time.perf_counter()
            span.seconds = end - start
            self._add(stack.pop(), span.seconds, (start, end))

    def record(self, name: str, seconds: float) -> None:
        """Adds `seconds` timed elsewhere as phase `name`, nested in this thread's open phase (not
        an event: it has no start)."""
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
            self._add(name, now - start, (start, now))
        return now - start

    def total_s(self, name: str) -> float:
        """The seconds of every phase named `name` so far, wherever it nests."""
        with self._lock:
            return self._total.get(name, 0.0)

    def take(self) -> dict[str, float]:
        """The seconds of each phase, by path, since the previous `take`; their events go to the
        trace."""
        with self._lock:
            window, self._window = self._window, {}
            events, self._events = self._events, []
            trace = self._trace
        if trace is not None:
            self._write(trace, events)
        return window

    def trace_to(self, stem: str, pid: int = 0, name: str = "") -> None:
        """Phases from now on are also events, of process `pid` named `name`, in a new trace file,
        `stem` and an extension (see above); the trace open before gets the events so far and
        closes."""
        if self._offset_us is None:
            self._offset_us = (time.time() - time.perf_counter()) * 1e6
        try:
            trace = _Trace(stem, pid, name or str(pid), self._offset_us)
        except OSError as error:
            logger.warning("stopped tracing: %s", error)
            self._swap(None)
            return
        self._swap(trace)

    def close_trace(self) -> None:
        """Writes the events since the last `take` and closes the trace, if one is open."""
        self._swap(None)

    @property
    def trace_bytes(self) -> int:
        """The open trace file's size so far, 0 when none is open."""
        trace = self._trace
        return trace.size if trace is not None else 0

    def _stack(self) -> list[str]:
        if not hasattr(self._local, "stack"):
            self._local.stack = []
        return self._local.stack

    def _add(
        self, path: str, seconds: float, interval: tuple[float, float] | None = None
    ) -> None:
        name = path.rpartition("/")[2]
        with self._lock:
            self._total[name] = self._total.get(name, 0.0) + seconds
            self._window[path] = self._window.get(path, 0.0) + seconds
            if self._trace is not None and interval is not None:
                self._events.append((name, *interval, threading.current_thread().name))

    def _swap(self, trace: _Trace | None) -> None:
        """`trace` gets the events from now on; the one before gets those so far and closes."""
        with self._lock:
            old, self._trace = self._trace, trace
            events, self._events = self._events, []
        if old is not None:
            self._write(old, events)
            old.close()

    def _write(self, trace: _Trace, events: Sequence[Event]) -> None:
        try:
            trace.write(events)
        except OSError as error:
            logger.warning("stopped tracing (%s); the timings go on", error)
            with self._lock:
                if self._trace is trace:
                    self._trace = None
            trace.close()


class _Trace:
    """A Chrome JSON trace in its array form, one record per line. A thread is a track by its name
    (the learner's thread, started anew for each update, is one track), with the same id in every
    file, so the files of a rank open as one. Times are whole microseconds of the wall clock, so
    traces from several hosts line up, and nested phases stay nested: Perfetto reads microseconds
    since 1970 into a double, which rounds a fraction away."""

    def __init__(self, stem: str, pid: int, name: str, offset_us: float) -> None:
        os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
        self.path = stem + ".json.part"
        self._file = open(self.path, "w", encoding="utf-8", newline="\n")
        self._pid = pid
        self._offset_us = offset_us
        self._threads: set[str] = set()
        self.size = 0
        try:
            self._emit(
                [
                    self._event("M", "process_name", 0, args={"name": name}),
                    self._event("M", "process_sort_index", 0, args={"sort_index": pid}),
                ]
            )
        except BaseException:
            with contextlib.suppress(OSError):
                self._file.close()
            raise

    def write(self, events: Sequence[Event]) -> None:
        records = []
        for name, start, end, thread in events:
            tid = zlib.crc32(thread.encode())
            if thread not in self._threads:
                self._threads.add(thread)
                records.append(
                    self._event("M", "thread_name", tid, args={"name": thread})
                )
            ts = int(self._offset_us + start * 1e6)
            dur = int(self._offset_us + end * 1e6) - ts
            records.append(self._event("X", name, tid, ts=ts, dur=dur))
        self._emit(records)

    def close(self) -> None:
        """Ends the file and gzips it, once. A trace without its closing bracket still opens."""
        if self._file.closed:
            return
        with contextlib.suppress(OSError):
            self._file.write("\n]\n")
        with contextlib.suppress(OSError):
            self._file.close()
        _gzip(self.path)

    def _event(self, ph: str, name: str, tid: int, **more: object) -> dict[str, object]:
        return {"name": name, "ph": ph, "pid": self._pid, "tid": tid, **more}

    def _emit(self, records: Sequence[Mapping[str, object]]) -> None:
        if not records:
            return
        lines = (json.dumps(r, separators=(",", ":")) for r in records)
        text = ("[\n" if self.size == 0 else ",\n") + ",\n".join(lines)
        self._file.write(text)
        self._file.flush()
        self.size += len(text)


def trace_stem(directory: str, rank: int, first: int) -> str:
    """A new trace file's name in `directory`, without its extension, for `rank` from iteration
    `first` on: ``rank<k>-it<first>-<unix time>``, numbered (``.2``, ...) when a file of that name
    is there. The time keeps an attempt that starts again from the same checkpoint from overwriting
    an earlier one's file, here or in a sync directory."""
    stem = os.path.join(directory, f"rank{rank}-it{first}-{int(time.time())}")
    free, n = stem, 1
    while any(
        os.path.exists(free + ext) for ext in (".json.part", ".json.gz", ".json")
    ):
        n += 1
        free = f"{stem}.{n}"
    return free


def close_left_open(directory: str, rank: int) -> None:
    """Gzips the trace files of `rank` in `directory` that a process which died left open. A
    directory that cannot be read is a warning: the run goes on, writing its own trace."""
    try:
        names = sorted(os.listdir(directory))
    except FileNotFoundError:
        return
    except OSError as error:
        logger.warning("trace files left open in %s not closed: %s", directory, error)
        return
    for name in names:
        if name.startswith(f"rank{rank}-") and name.endswith(".json.part"):
            _gzip(os.path.join(directory, name))


def _gzip(part: str) -> None:
    """``<stem>.json.part`` to ``<stem>.json.gz``, or to ``<stem>.json`` if it cannot be gzipped
    (a full disk, say): the file is closed either way."""
    stem = part.removesuffix(".json.part")
    try:
        with open(part, "rb") as src, gzip.open(stem + ".json.gz.tmp", "wb", 6) as dst:
            shutil.copyfileobj(src, dst)
        os.replace(stem + ".json.gz.tmp", stem + ".json.gz")
    except OSError as error:
        logger.warning("%s.json left uncompressed: %s", stem, error)
        with contextlib.suppress(OSError):
            os.remove(stem + ".json.gz.tmp")
        with contextlib.suppress(OSError):
            os.replace(part, stem + ".json")
        return
    with contextlib.suppress(OSError):
        os.remove(part)


_shared: Timings | None = None


def shared() -> Timings:
    """The process's timings, which every part of the trainer adds its phases to."""
    global _shared
    if _shared is None:
        _shared = Timings()
    return _shared
