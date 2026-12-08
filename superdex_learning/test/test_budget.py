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

import torch.distributed as dist
from superdex.learning.common.budget import GlobalBudget


class FakeCollector:
    """A window of `streams` streams that advances `speed` rounds per poll, up to `max_rounds`,
    and stops where it is on stop_window. Collectors sharing a `lockstep` barrier poll together,
    so that their speeds are per poll rather than per thread scheduling, until one completes."""

    def __init__(
        self,
        streams: int,
        speed: int,
        max_rounds: int,
        lockstep: threading.Barrier | None = None,
    ) -> None:
        self.streams, self.speed, self.max_rounds = streams, speed, max_rounds
        self.lockstep = lockstep
        self.rounds = 0
        self.stopped = False

    def pop_event(self, timeout: float = 600.0) -> dict | None:
        if self.lockstep is not None:
            try:
                self.lockstep.wait(timeout=60.0)
            except threading.BrokenBarrierError:
                pass  # the other collector completed
        if self.stopped or self.rounds >= self.max_rounds:
            if self.lockstep is not None:
                self.lockstep.abort()
            return {
                "kind": "complete",
                "status": "complete",
                "decisions": self.rounds * self.streams,
            }
        self.rounds = min(self.rounds + self.speed, self.max_rounds)
        return None

    def window_decisions(self) -> int:
        return self.rounds * self.streams

    def stop_window(self) -> bool:
        self.stopped = True
        return True


class GlobalBudgetTest(unittest.TestCase):
    def test_ranks_stop_together_at_the_budget(self) -> None:
        """Two ranks, 4 streams each, one three times faster: together they take the budget of
        24 rounds x 8 streams, the fast rank most of it."""
        master = dist.TCPStore(
            "localhost", 0, 2, is_master=True, wait_for_workers=False
        )
        client = dist.TCPStore("localhost", master.port, 2, is_master=False)
        lockstep = threading.Barrier(2)
        fast, slow = (
            FakeCollector(4, speed=3, max_rounds=48, lockstep=lockstep),
            FakeCollector(4, speed=1, max_rounds=48, lockstep=lockstep),
        )
        results: dict[str, dict] = {}

        def rank(name: str, store: dist.Store, collector: FakeCollector) -> None:
            budget = GlobalBudget(store, decisions=24 * 8, poll_s=0.001)
            results[name] = dict(
                budget.drain(collector, 7, lambda e: None, timeout=10.0)
            )

        threads = [
            threading.Thread(target=rank, args=("fast", master, fast)),
            threading.Thread(target=rank, args=("slow", client, slow)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        total = results["fast"]["decisions"] + results["slow"]["decisions"]
        # Each rank overshoots by at most the rounds it takes between two polls.
        self.assertGreaterEqual(total, 24 * 8)
        self.assertLessEqual(total, 24 * 8 + 4 * (3 + 1) * 2)
        self.assertGreater(results["fast"]["decisions"], results["slow"]["decisions"])

    def test_a_rank_that_finds_the_budget_met_takes_its_floor(self) -> None:
        """Rank 0 starts after the others have taken the budget, as when it evaluates: it still
        takes `min_local` decisions."""
        store = dist.HashStore()
        store.add("window/3/decisions", 24 * 8)
        collector = FakeCollector(4, speed=1, max_rounds=48)
        budget = GlobalBudget(store, decisions=24 * 8, min_local=8, poll_s=0.001)

        complete = budget.drain(collector, 3, lambda e: None, timeout=10.0)

        self.assertGreaterEqual(complete["decisions"], 8)

    def test_a_window_that_ends_at_its_cap_reports_every_decision(self) -> None:
        """Complete follows the last advance with no poll in between."""

        class EndsAtCap(FakeCollector):
            def pop_event(self, timeout: float = 600.0) -> dict | None:
                event = super().pop_event(timeout)
                return super().pop_event(timeout) if event is None else event

        store = dist.HashStore()
        budget = GlobalBudget(store, decisions=10**6, poll_s=0.001)

        complete = budget.drain(
            EndsAtCap(4, speed=1, max_rounds=5), 1, lambda e: None, 10.0
        )

        self.assertEqual(complete["decisions"], 5 * 4)
        self.assertEqual(store.add("window/1/decisions", 0), 5 * 4)

    def test_the_idle_timeout_is_wall_time(self) -> None:
        """A poll that returns later than asked, as on a coarse system timer, still counts its
        whole wait toward the timeout."""

        class Silent(FakeCollector):
            def pop_event(self, timeout: float = 600.0) -> dict | None:
                time.sleep(0.02)
                return None

        budget = GlobalBudget(dist.HashStore(), decisions=10**6, poll_s=0.001)
        start = time.monotonic()

        with self.assertRaises(TimeoutError):
            budget.drain(Silent(4, speed=1, max_rounds=5), 1, lambda e: None, 0.2)

        self.assertLess(time.monotonic() - start, 2.0)
