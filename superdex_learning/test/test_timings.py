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

import threading
import time
import unittest

from superdex.learning.common.timings import shared, Timings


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
