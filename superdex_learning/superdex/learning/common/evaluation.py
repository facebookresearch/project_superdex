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

"""The success rate of a fixed evaluation, with its Wilson 95% interval."""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import NamedTuple

import torch.distributed as dist
from superdex.lab import SUCCESS
from superdex.lab.rollout.grid import EVAL_FIRST as EVAL_FIRST

logger: logging.Logger = logging.getLogger(__name__)


EvalContext = tuple[int, str]


class EvalCounts(NamedTuple):
    outcomes: int
    count: int
    metric: int | None = None


def canonical_eval_contexts(contexts: Sequence[EvalContext]) -> list[EvalContext]:
    """Give identical loaded labs the first rank's label, regardless of CLI spelling."""
    labels: dict[str, int] = {}
    return [(labels.setdefault(digest, lab), digest) for lab, digest in contexts]


EVAL_SETUP_TIMEOUT_S: float = 600.0
"""Bound plan exchange and policy preparation independently of Collector events."""


class EvaluationRound:
    """Use the process group's store, not collectives, for a fixed evaluation round."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        *,
        setup_timeout_s: float,
        event_timeout_s: float,
        scope: str = "rollout",
    ) -> None:
        # Planning camera slots must not advance the rollout sequence.
        store = dist.distributed_c10d._get_default_store()
        root = f"periodic_eval/{scope}"
        ordinal = store.add(f"{root}/sequence/{rank}", 1)
        self._store = dist.PrefixStore(f"{root}/{ordinal}", store)
        self._rank = rank
        self._plans = [f"plan/{r}" for r in range(world_size)]
        self._states = [f"state/{r}" for r in range(world_size)]
        self._results = [f"result/{r}" for r in range(world_size)]
        self._setup_s = setup_timeout_s
        self._event_s = event_timeout_s
        self._poll_s = min(0.25, setup_timeout_s / 4, event_timeout_s / 4)
        self._setup_deadline = time.monotonic() + setup_timeout_s
        self._next_beat = 0.0
        self._beats = 0
        self.result_scores: list[dict[str, float]] = []

    def __enter__(self) -> EvaluationRound:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if error is not None:
            self._fail(error)
        # A late rank still needs the decision. Only the last rank can reclaim it.
        try:
            if self._store.add("exited", 1) == len(self._plans):
                for key in (
                    *self._plans,
                    *self._states,
                    *self._results,
                    "decision",
                    "exited",
                ):
                    self._store.delete_key(key)
        except RuntimeError:
            logger.exception("Could not reclaim evaluation round records")

    def _fail(self, error: BaseException) -> bytes:
        try:
            return self._store.compare_set(
                "decision", "", f"rank {self._rank}: {type(error).__name__}: {error}"
            )
        except Exception:
            logger.exception("Could not signal the local evaluation failure")
            return b""

    def _check(self, decision: bytes | None = None) -> None:
        if decision is None and self._store.check(["decision"]):
            decision = self._store.get("decision")
        if decision and decision != b"ok":
            raise RuntimeError(f"evaluation shard failed on {decision.decode()}")

    def _timeout(self, message: str) -> None:
        error = TimeoutError(message)
        # A waiter can have sampled an old state just before a peer finalized all
        # results. Only one terminal decision may win, even in that race.
        if self._fail(error) != b"ok":
            raise error

    def plan(
        self, context: EvalContext, episodes: int, split: bool
    ) -> list[EvalContext]:
        if not all(math.isfinite(s) and s > 0 for s in (self._setup_s, self._event_s)):
            raise ValueError("distributed evaluation requires finite positive timeouts")
        self._check()
        self._store.set(self._states[self._rank], "setup")
        self._store.set(self._plans[self._rank], json.dumps((context, episodes, split)))
        while True:
            ready = self._store.check(self._plans)
            self._check()
            if time.monotonic() >= self._setup_deadline:
                self._timeout("timed out waiting for the periodic evaluation plan")
            if ready:
                break
            time.sleep(self._poll_s)

        contexts: list[EvalContext] = []
        for rank, payload in enumerate(self._store.multi_get(self._plans)):
            (lab, digest), n, shard = json.loads(payload)
            if (n, shard) != (episodes, split):
                raise ValueError(
                    "ranks disagree on eval_episodes or eval_shard: "
                    f"rank {self._rank} has {(episodes, split)}, rank {rank} has {(n, shard)}"
                )
            if n < 1:
                raise ValueError(f"invalid eval_episodes on rank {rank}: {n}")
            contexts.append((lab, digest))
        self._check()
        self._setup_deadline = time.monotonic() + self._setup_s
        return canonical_eval_contexts(contexts)

    def check_setup(self) -> None:
        self._check()
        if time.monotonic() >= self._setup_deadline:
            self._timeout(
                f"no periodic evaluation setup progress from rank {self._rank}"
            )

    def beat(self) -> None:
        now = time.monotonic()
        if now >= self._next_beat:
            self._check()
            self._beats += 1
            self._store.set(self._states[self._rank], str(self._beats))
            self._next_beat = now + self._poll_s

    def results(
        self,
        local: EvalCounts,
        expected_counts: Sequence[int],
        *,
        scores: Mapping[str, float] | None = None,
    ) -> list[EvalCounts]:
        self._check()
        check_evaluation_count(self._rank, local, expected_counts[self._rank])
        self._store.set(
            self._results[self._rank], json.dumps((*local, dict(scores or {})))
        )
        self._store.set(self._states[self._rank], "done")
        self._wait_for_results()
        results: list[EvalCounts] = []
        self.result_scores = []
        for rank, payload in enumerate(self._store.multi_get(self._results)):
            outcomes, count, metric, reported_scores = json.loads(payload)
            self.result_scores.append(reported_scores)
            result = EvalCounts(outcomes, count, metric)
            check_evaluation_count(rank, result, expected_counts[rank])
            results.append(result)
        return results

    def _wait_for_results(self) -> None:
        pending = dict.fromkeys(range(len(self._states)), (b"", time.monotonic()))
        while pending:
            self._check()
            ranks = list(pending)
            states = self._store.multi_get([self._states[r] for r in ranks])
            now = time.monotonic()
            for rank, state in zip(ranks, states, strict=True):
                previous, last = pending[rank]
                if state == b"done":
                    del pending[rank]
                elif state != previous:
                    pending[rank] = (state, now)
                elif state == b"setup":
                    if now - last >= self._setup_s:
                        self._timeout(
                            f"no periodic evaluation setup progress from rank {rank}"
                        )
                elif now - last >= self._event_s + 2 * self._poll_s:
                    self._timeout(f"no periodic evaluation progress from rank {rank}")
            if pending:
                time.sleep(self._poll_s)

    def commit(self) -> None:
        self._check(self._store.compare_set("decision", "", "ok"))


def check_evaluation_count(rank: int, result: EvalCounts, expected: int) -> None:
    if result.count != expected or not 0 <= result.outcomes <= result.count:
        reported = result.outcomes
    elif result.metric is not None and not 0 <= result.metric <= result.count:
        reported = result.metric
    else:
        return
    raise ValueError(
        f"evaluation rank {rank} returned {reported} successes in {result.count} episodes "
        f"(expected {expected} episodes)"
    )


def evaluation_shard(
    contexts: Sequence[EvalContext], rank: int, episodes: int, *, split: bool = True
) -> tuple[int, int]:
    """The rank's contiguous (first ID, count) among peers with the same resolved lab."""
    mine = contexts[rank]
    peers = [r for r, context in enumerate(contexts) if context == mine]
    index = peers.index(rank)
    if not split:
        return EVAL_FIRST, episodes if index == 0 else 0
    size, extra = divmod(episodes, len(peers))
    return EVAL_FIRST + index * size + min(index, extra), size + int(index < extra)


def periodic_metrics(
    contexts: Sequence[EvalContext],
    results: Sequence[EvalCounts],
    lab_names: Sequence[str],
    sources: Sequence[str] | None = None,
) -> dict[str, float]:
    """Pool integer episode counts, not rates, and report each distinct lab context. With
    `sources` (each lab's `lab_files.success_source`), only the labs whose episodes can succeed
    count, and there is no report when none of them can (the rate would read 0 for any policy).
    If any active shard of a metric lab has no metric count, all shards of that lab use outcome
    counts instead."""
    grouped: dict[EvalContext, list[EvalCounts]] = {}
    for context, result in zip(contexts, results, strict=True):
        if sources is not None and not sources[context[0]]:
            continue
        grouped.setdefault(context, []).append(result)
    labs: dict[EvalContext, tuple[int, int]] = {}
    for context, shard_results in grouped.items():
        active = [r for r in shard_results if r.count > 0]
        n = sum(r.count for r in active)
        if sources is not None and sources[context[0]] == "metric":
            if all(r.metric is not None for r in active):
                labs[context] = (
                    sum(r.metric for r in active if r.metric is not None),
                    n,
                )
                continue
            logger.warning(
                "lab %s evaluation counts Success outcomes across all shards: "
                "a shard lacked a successMetric rate",
                lab_names[context[0]],
            )
        labs[context] = (sum(r.outcomes for r in active), n)
    if sources is not None and not labs:
        return {}
    successes = sum(s for s, _ in labs.values())
    count = sum(n for _, n in labs.values())
    low, high = wilson(successes, count)
    out = {
        "eval/success_reset": successes / count,
        "eval/success_reset_low": low,
        "eval/success_reset_high": high,
    }
    if len(labs) > 1:
        names = [lab_names[lab] for lab, _ in labs]
        for (lab, digest), (s, n) in sorted(labs.items()):
            name = lab_names[lab]
            if names.count(name) > 1:
                name = f"{name}/{lab}/{digest[:12]}"
            out[f"eval/success_reset/{name}"] = s / n
    return out


def wilson(
    successes: int, count: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if count < 1 or not 0 <= successes <= count:
        raise ValueError("invalid full-outcome evaluation denominator")
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = (
        z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def success_rate(pieces: Sequence[Mapping]) -> tuple[float, float, float]:
    """The share of episodes that ended in SUCCESS, and its interval's bounds."""
    successes = sum(p["outcome"] == SUCCESS for p in pieces)
    return (successes / len(pieces), *wilson(successes, len(pieces)))
