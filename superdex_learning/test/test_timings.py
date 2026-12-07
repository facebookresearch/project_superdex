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

import gzip
import json
import os
import tempfile
import threading
import time
import unittest
from typing import Any, IO
from unittest import mock

from superdex.learning.common import timings as timings_module
from superdex.learning.common.timings import (
    close_left_open,
    shared,
    Timings,
    trace_stem,
)


class TimingsTest(unittest.TestCase):
    def test_phases_nest_by_path_and_total_by_their_own_name(self) -> None:
        timings = Timings()
        for _ in range(2):
            with timings.phase("learn") as learning, timings.phase("grad_sync"):
                timings.record("all_reduce", 0.25)
        window = timings.take()
        self.assertEqual(
            set(window), {"learn", "learn/grad_sync", "learn/grad_sync/all_reduce"}
        )
        self.assertEqual(window["learn/grad_sync/all_reduce"], 0.5)
        self.assertEqual(window["learn"], timings.total_s("learn"))
        self.assertLess(learning.seconds, window["learn"])
        self.assertEqual(timings.total_s("all_reduce"), 0.5)
        self.assertEqual(timings.take(), {})

    def test_each_thread_nests_its_own_phases(self) -> None:
        timings = Timings()
        inside = threading.Barrier(2)

        def run(name: str) -> None:
            with timings.phase(name):
                inside.wait()
                with timings.phase("inner"):
                    pass

        threads = [
            threading.Thread(target=run, args=(n,)) for n in ("collect", "learn")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(
            set(timings.take()), {"collect", "collect/inner", "learn", "learn/inner"}
        )

    def test_a_lap_times_from_the_previous_one(self) -> None:
        timings = Timings()
        self.assertEqual(timings.lap("iteration"), 0.0)
        time.sleep(0.01)
        self.assertGreater(timings.lap("iteration"), 0.009)
        self.assertEqual(list(timings.take()), ["iteration"])
        self.assertIs(shared(), shared())

    def test_a_trace_has_each_phase_and_lap_on_its_thread_and_opens_unclosed(
        self,
    ) -> None:
        timings = Timings()

        def learn() -> None:
            with timings.phase("learn"), timings.phase("grad_sync"):
                time.sleep(0.001)

        with tempfile.TemporaryDirectory() as d:
            stem = os.path.join(d, "trace", "rank3")
            timings.trace_to(stem, 3, "rank 3")
            timings.lap("iteration")
            with timings.phase("collect"):
                timings.record("fill_grid", 0.5)
                for _ in range(2):  # a new thread each update, as the learner's
                    learner = threading.Thread(target=learn, name="update")
                    learner.start()
                    learner.join()
            timings.lap("iteration")
            timings.take()
            with open(stem + ".json.part") as f:
                unclosed = f.read()
            timings.close_trace()
            records = _records(stem + ".json.gz")
            self.assertEqual(os.listdir(os.path.dirname(stem)), ["rank3.json.gz"])
        self.assertEqual(json.loads(unclosed + "]"), records)
        self.assertEqual({r["pid"] for r in records}, {3})
        spans = {r["name"]: r for r in records if r["ph"] == "X"}
        self.assertEqual(set(spans), {"iteration", "collect", "learn", "grad_sync"})
        named = [r for r in records if r["ph"] == "M" and "name" in r["args"]]
        names = {r["tid"]: r["args"]["name"] for r in named}
        self.assertEqual(names[0], "rank 3")
        self.assertEqual(names[spans["learn"]["tid"]], "update")
        learns = [r for r in records if r["name"] == "learn"]
        self.assertEqual([r["tid"] for r in learns], [spans["learn"]["tid"]] * 2)
        for inner, outer in (("grad_sync", "learn"), ("learn", "collect")):
            a, b = spans[inner], spans[outer]
            self.assertLessEqual(b["ts"], a["ts"])
            self.assertLessEqual(a["ts"] + a["dur"], b["ts"] + b["dur"])

    def test_a_new_trace_file_takes_over_without_losing_an_event(self) -> None:
        timings = Timings()
        with tempfile.TemporaryDirectory() as d:
            stems = [os.path.join(d, "it0"), os.path.join(d, "it1")]
            timings.trace_to(stems[0])
            with timings.phase("collect"):
                pass
            timings.take()
            self.assertEqual(
                timings.trace_bytes, os.path.getsize(stems[0] + ".json.part")
            )
            with timings.phase("learn"):
                pass
            timings.trace_to(stems[1])
            self.assertEqual(sorted(os.listdir(d)), ["it0.json.gz", "it1.json.part"])
            with timings.phase("collect"):
                pass
            timings.close_trace()
            self.assertEqual(timings.trace_bytes, 0)
            files = [
                [r for r in _records(stem + ".json.gz") if r["ph"] == "X"]
                for stem in stems
            ]
        self.assertEqual(
            [[r["name"] for r in f] for f in files], [["collect", "learn"], ["collect"]]
        )
        self.assertEqual(len({r["tid"] for f in files for r in f}), 1)

    def test_a_clock_step_between_two_files_shifts_neither(self) -> None:
        timings = Timings()
        with tempfile.TemporaryDirectory() as d:
            stems = [os.path.join(d, "it0"), os.path.join(d, "it1")]
            timings.trace_to(stems[0])
            with timings.phase("collect"):
                pass
            stepped = time.time() + 3600
            with mock.patch.object(timings_module.time, "time", return_value=stepped):
                timings.trace_to(stems[1])
            with timings.phase("learn"):
                pass
            timings.close_trace()
            events = [
                r
                for stem in stems
                for r in _records(stem + ".json.gz")
                if r["ph"] == "X"
            ]
        first, second = events
        self.assertGreaterEqual(second["ts"], first["ts"] + first["dur"])
        self.assertLess(second["ts"] - first["ts"], 1_000_000)

    def test_a_trace_file_whose_first_lines_fail_is_closed(self) -> None:
        opened = []

        def recording(path: str, mode: str, **options: Any) -> IO[str]:
            f = open(path, mode, **options)  # noqa: SIM115
            opened.append(f)
            return f

        timings = Timings()
        full = OSError(28, "No space left on device")
        with tempfile.TemporaryDirectory() as d:
            with (
                mock.patch.object(timings_module, "open", recording, create=True),
                mock.patch.object(timings_module._Trace, "_emit", side_effect=full),
                self.assertLogs(timings_module.logger, "WARNING") as logs,
            ):
                timings.trace_to(os.path.join(d, "rank0"))
        self.assertIn("stopped tracing", logs.output[0])
        self.assertEqual(timings.trace_bytes, 0)
        self.assertTrue(opened and opened[0].closed)

    def test_a_trace_that_cannot_be_written_never_stops_the_timings(self) -> None:
        timings = Timings()
        with self.assertLogs(timings_module.logger, "WARNING") as logs:
            timings.trace_to("/dev/null/trace/rank0")
        self.assertIn("stopped tracing", logs.output[0])
        with tempfile.TemporaryDirectory() as d:
            timings.trace_to(os.path.join(d, "rank0"))
            full = OSError(28, "No space left on device")
            with (
                mock.patch.object(timings_module._Trace, "write", side_effect=full),
                self.assertLogs(timings_module.logger, "WARNING") as logs,
            ):
                with timings.phase("collect"):
                    pass
                self.assertIn("collect", timings.take())
            self.assertIn("stopped tracing", logs.output[0])
            self.assertEqual(timings.trace_bytes, 0)
            self.assertEqual(os.listdir(d), ["rank0.json.gz"])
            with timings.phase("learn"):
                pass
            self.assertIn("learn", timings.take())

    def test_a_trace_that_cannot_be_gzipped_stays_a_closed_plain_file(self) -> None:
        timings = Timings()
        full = OSError(28, "No space left on device")
        with tempfile.TemporaryDirectory() as d:
            timings.trace_to(os.path.join(d, "rank0"))
            with timings.phase("collect"):
                pass
            with (
                mock.patch.object(timings_module.gzip, "open", side_effect=full),
                self.assertLogs(timings_module.logger, "WARNING") as logs,
            ):
                timings.close_trace()
            self.assertEqual(os.listdir(d), ["rank0.json"])
            with open(os.path.join(d, "rank0.json")) as f:
                self.assertIn("collect", [r["name"] for r in json.load(f)])
        self.assertIn("rank0.json left uncompressed", logs.output[0])

    def test_each_attempt_traces_to_a_file_of_its_own(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(timings_module.time, "time", return_value=1000.5),
        ):
            first = trace_stem(d, 3, 120)
            open(first + ".json.gz", "w").close()
            again = trace_stem(d, 3, 120)
        self.assertEqual(os.path.basename(first), "rank3-it120-1000")
        self.assertEqual(os.path.basename(again), "rank3-it120-1000.2")

    def test_the_files_a_dead_process_left_open_are_gzipped_by_the_next(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cut = '[\n{"name":"collect","ph":"X","pid":3},\n{"name":"le'
            for name in ("rank3-it0-1.json.part", "rank4-it0-1.json.part"):
                with open(os.path.join(d, name), "w") as f:
                    f.write(cut)
            close_left_open(d, 3)
            self.assertEqual(
                sorted(os.listdir(d)), ["rank3-it0-1.json.gz", "rank4-it0-1.json.part"]
            )
            with gzip.open(os.path.join(d, "rank3-it0-1.json.gz"), "rt") as f:
                self.assertEqual(f.read(), cut)

    def test_a_trace_directory_that_cannot_be_read_is_left_alone(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            close_left_open(os.path.join(d, "missing"), 0)
            denied = PermissionError(13, "Permission denied")
            with (
                mock.patch.object(timings_module.os, "listdir", side_effect=denied),
                self.assertLogs(timings_module.logger, "WARNING"),
            ):
                close_left_open(d, 0)


def _records(path: str) -> list[dict[str, Any]]:
    with gzip.open(path, "rt") as f:
        return json.load(f)
