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

"""A window's decisions as one global budget over ranks, so fast ranks collect more and nobody waits
at a fixed per-rank quota (``superdex-train --stop global_budget``).

Every rank starts a window of up to ``max_steps_per_env`` rounds, adds its live decision count to
a shared ``TCPStore`` counter while it drains events, and stops its window once the ranks together
reached the budget. The stop is ragged: each stream ends after its decision in flight, without
catching up to the others, so one slow env never holds its rank's other cores. Each rank learns
from a [T_r, N_r] grid whose rows past a stream's end are invalid; RowWeightedPPO counts only the
streams' decisions and weighs the ranks by them.

The Collector's ``window_decisions()`` is the live count and ``stop_window()`` the ragged stop:
live episodes continue in the next window, and Complete counts the decisions the streams took.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import torch.distributed as dist


class StoppableCollector(Protocol):
    def pop_event(self, timeout: float = 600.0) -> Mapping[str, Any] | None: ...
    def window_decisions(self) -> int: ...
    def stop_window(self) -> bool: ...


class GlobalBudget:
    """`min_local`: the decisions each rank takes before the budget may stop it, so that a rank
    that falls behind (rank 0 evaluating, say) still learns from enough rows."""

    def __init__(
        self,
        store: dist.Store,
        decisions: int,
        min_local: int = 0,
        poll_s: float = 0.002,
    ) -> None:
        self.store, self.decisions, self.min_local = store, decisions, min_local
        self.poll_s = poll_s

    def drain(
        self,
        collector: StoppableCollector,
        window: int,
        on_record: Callable[[Mapping[str, Any]], None],
        timeout: float,
    ) -> Mapping[str, Any]:
        """Hands every record of `window` to `on_record` and returns its Complete event, stopping
        the window once the ranks' decisions in it reach the budget. The budget is checked when no
        event came within `poll_s`, and at least every `poll_s` while records arrive."""
        key = f"window/{window}/decisions"
        reported, stopped = 0, False
        checked = last_event = time.monotonic()
        while True:
            event = collector.pop_event(self.poll_s)
            if event is not None:
                last_event = time.monotonic()
                if event["kind"] == "complete":
                    if not stopped:
                        self.store.add(key, event["decisions"] - reported)
                    return event
                on_record(event)
            elif time.monotonic() - last_event > timeout:
                raise TimeoutError(f"no Collector event in {timeout} s")
            now = time.monotonic()
            if stopped or (event is not None and now - checked < self.poll_s):
                continue
            checked = now
            done = collector.window_decisions()
            total = self.store.add(key, done - reported)
            reported = done
            if total >= self.decisions and done >= self.min_local:
                collector.stop_window()
                stopped = True
