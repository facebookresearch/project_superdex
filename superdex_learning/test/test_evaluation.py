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

import json
import multiprocessing
import os
import tempfile
import time
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Barrier, Event
from typing import Any
from unittest import mock

import torch.distributed as dist
from superdex.lab import SUCCESS
from superdex.learning.common.evaluation import (
    canonical_eval_contexts,
    check_evaluation_count,
    EVAL_FIRST,
    EvalCounts,
    evaluation_shard,
    EvaluationRound,
    periodic_metrics,
    wilson,
)
from superdex.learning.common.run import evaluation_plan, Policy, RunConfig, Runner


EvalOutcome = dict[str, float] | tuple[str, str]
EvalResult = tuple[EvalOutcome, EvalOutcome | None, int]


def _eval_outcome(runner: Runner) -> EvalOutcome:
    try:
        return runner.evaluate()
    except Exception as error:
        return type(error).__name__, str(error)


def _make_runner(
    rank: int, directory: str, mode: str
) -> tuple[Runner, mock.Mock, mock.Mock]:
    runner = object.__new__(Runner)
    runner.rank, runner.world_size = rank, 2
    runner.out, runner.lab_index = directory, rank
    runner.lab_names = ["reach", "reach-alias"]
    runner.cfg = RunConfig(
        eval_episodes=11 if rank == 1 and mode == "episode_mismatch" else 12,
        eval_shard=mode == "sharded" or (rank == 1 and mode == "shard_mismatch"),
    )
    runner.event_timeout_s = 0.8
    runner.eval_setup_timeout_s = 1.2 if mode in ("late_setup", "late_plan") else 6.0
    runner.algorithm = algorithm = mock.Mock()
    runner.collector = collector = mock.Mock(evaluation_context=["{}"])
    collector.eval_summary.return_value = (
        json.dumps(
            {
                "metrics": {"progress": 0.25},
                "successSource": "metric:score",
                "successRate": 0.5,
            }
        )
        if mode == "legacy_scores" and rank == 0
        else "{}",
        [],
    )
    if rank == 0 and mode == "plan_error":
        type(collector).evaluation_context = mock.PropertyMock(
            side_effect=ValueError("cannot read the evaluation context")
        )
    return runner, algorithm, collector


def _exercise_rank(
    rank: int, directory: str, mode: str, idle_done: Event
) -> EvalResult:
    runner, algorithm, collector = _make_runner(rank, directory, mode)
    complete = {
        "kind": "complete",
        "status": "complete",
        "episodes": {"short_count": 11, "sharded": 6}.get(mode, 12),
        "outcome_counts": {SUCCESS: 3},
    }
    prepare, pop_event = _collector_callbacks(mode, idle_done, complete)
    algorithm.policy.return_value = Policy("", prepare=prepare)
    collector.pop_event.side_effect = pop_event
    if mode == "slow":
        _, first, count = evaluation_plan(collector, rank, rank, 2, runner.cfg)
        if (first, count) != (EVAL_FIRST, 12 if rank == 0 else 0):
            raise AssertionError(
                f"incorrect camera plan on rank {rank}: {(first, count)}"
            )
    if rank == 0 and mode == "late_plan" and not idle_done.wait(timeout=10):
        raise AssertionError("idle rank did not time out waiting for the plan")

    first_outcome = _eval_outcome(runner)
    if mode == "sharded":
        collector.start.assert_called_once_with(
            first_episode=EVAL_FIRST + 6 * rank, count=6
        )
    if rank == 1:
        idle_done.set()
    second_outcome = None
    if mode in ("slow", "late_plan", "late_setup", "late_result"):
        algorithm.policy.return_value = Policy("")
        collector.pop_event.side_effect = [{**complete, "outcome_counts": {SUCCESS: 9}}]
        second_outcome = _eval_outcome(runner)
    return first_outcome, second_outcome, collector.start.call_count


def _collector_callbacks(
    mode: str, idle_done: Event, complete: dict
) -> tuple[Callable[[int], None], Callable[[float], dict | None]]:
    events = iter([{"kind": "record"}] * 12 + [complete])

    def prepare(_: int) -> None:
        if mode == "slow":
            time.sleep(1.65)  # Longer than a Collector-event stall, but still setup.
        if mode == "late_setup" and not idle_done.wait(timeout=10):
            raise AssertionError("idle rank did not time out in setup")

    def pop_event(timeout: float) -> dict | None:
        if mode == "failure":
            return {"kind": "complete", "status": "failed", "failure": "test shard"}
        if mode in ("late_result", "stalled"):
            if not idle_done.wait(timeout=10):
                raise AssertionError("idle rank did not time out after Collector start")
            return complete if mode == "late_result" else None
        if mode == "slow":
            time.sleep(0.2)
            return next(events)
        return complete

    return prepare, pop_event


def _run_eval_rank(
    rank: int,
    port: int,
    directory: str,
    mode: str,
    ready: Barrier,
    idle_done: Event,
    results: Queue,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    ready.wait(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, 3, is_master=False)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=2)
    )
    try:
        with mock.patch.object(
            dist, "all_gather_object", wraps=dist.all_gather_object
        ) as gather:
            result = _exercise_rank(rank, directory, mode, idle_done)
            gather.assert_not_called()
        dist.barrier()  # The rollout must not leave the process group wedged.
        results.put((rank, result))
    finally:
        dist.destroy_process_group()


class EvaluationStoreTest(unittest.TestCase):
    def test_late_timeout_cannot_overwrite_success_or_leak_into_next_round(
        self,
    ) -> None:
        store = dist.HashStore()
        timeouts = {"setup_timeout_s": 5.0, "event_timeout_s": 5.0}
        with mock.patch.object(
            dist.distributed_c10d, "_get_default_store", return_value=store
        ):
            with EvaluationRound(0, 2, **timeouts) as first:
                first.beat()
                first.commit()
            with self.assertRaisesRegex(ValueError, "next round"):
                with EvaluationRound(0, 2, **timeouts):
                    raise ValueError("next round")
            # An expired setup deadline must lose to the first round's existing success.
            with EvaluationRound(
                1, 2, setup_timeout_s=0.0, event_timeout_s=5.0
            ) as late:
                late.check_setup()
                late.commit()
            with self.assertRaisesRegex(RuntimeError, "rank 0: ValueError: next round"):
                with EvaluationRound(1, 2, **timeouts) as peer:
                    peer.commit()
            self.assertEqual(store.num_keys(), 2)

    def test_successful_rounds_release_all_per_round_records(self) -> None:
        store = dist.HashStore()
        initial_keys = store.num_keys()

        def evaluate(rank: int) -> list[EvalCounts]:
            with EvaluationRound(
                rank, 2, setup_timeout_s=5.0, event_timeout_s=5.0
            ) as progress:
                progress.plan((0, "lab"), 2, True)
                result = progress.results(EvalCounts(rank, 1), [1, 1])
                progress.commit()
                return result

        with (
            mock.patch.object(
                dist.distributed_c10d, "_get_default_store", return_value=store
            ),
            ThreadPoolExecutor(max_workers=2) as ranks,
        ):
            for _ in range(3):
                self.assertEqual(
                    list(ranks.map(evaluate, range(2))),
                    [[EvalCounts(0, 1), EvalCounts(1, 1)]] * 2,
                )
                self.assertEqual(store.num_keys(), initial_keys + 2)

    def test_late_rank_observes_failure_before_the_round_is_reclaimed(self) -> None:
        store = dist.HashStore()
        empty = store.num_keys()
        timeouts = {"setup_timeout_s": 1.0, "event_timeout_s": 1.0}
        with mock.patch.object(
            dist.distributed_c10d, "_get_default_store", return_value=store
        ):
            for _ in range(3):
                with self.assertRaisesRegex(ValueError, "failed before planning"):
                    with EvaluationRound(0, 2, **timeouts):
                        raise ValueError("failed before planning")

                with self.assertRaisesRegex(
                    RuntimeError, "rank 0: ValueError: failed before planning"
                ):
                    with EvaluationRound(1, 2, **timeouts) as late:
                        late.plan((0, "lab"), 2, True)

                # Only the two rank sequence keys may survive a fully exited round.
                self.assertEqual(store.num_keys(), empty + 2)


def run_two_ranks(
    target: Callable[..., None],
    make_args: Callable[[int, int, Barrier, Queue], tuple[Any, ...]],
    *,
    timeout_s: float = 45.0,
    join_s: float = 10.0,
) -> dict[int, Any]:
    """Spawn 2 Gloo test ranks with a shared TCPStore, barrier, and result queue."""
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Barrier(2)
    results: Queue = ctx.Queue()
    store = dist.TCPStore("127.0.0.1", 0, 3, is_master=True, wait_for_workers=False)
    procs = [
        ctx.Process(target=target, args=make_args(r, store.port, ready, results))
        for r in range(2)
    ]
    try:
        for p in procs:
            p.start()
        out = dict(results.get(timeout=timeout_s) for _ in procs)
    finally:
        for p in procs:
            if p.pid is None:
                continue
            p.join(timeout=join_s)
            if p.is_alive():
                p.kill()
                p.join()
        results.close()
    codes = [p.exitcode for p in procs]
    if codes != [0, 0]:
        raise AssertionError(f"2-rank subprocesses exited with {codes}")
    return out


class EvaluationCoordinationTest(unittest.TestCase):
    def _run(self, mode: str) -> dict[int, EvalResult]:
        done = multiprocessing.get_context("spawn").Event()
        with tempfile.TemporaryDirectory() as path:
            return run_two_ranks(
                _run_eval_rank,
                lambda r, port, ready, q: (r, port, path, mode, ready, done, q),
            )

    @staticmethod
    def _metrics(successes: int) -> dict[str, float]:
        low, high = wilson(successes, 12)
        return {
            "eval/success_reset": successes / 12,
            "eval/success_reset_low": low,
            "eval/success_reset_high": high,
        }

    def test_idle_rank_outwaits_setup_and_rollout_past_event_and_gloo_timeouts(
        self,
    ) -> None:
        self.assertEqual(
            self._run("slow"),
            {
                0: (self._metrics(3), self._metrics(9), 2),
                1: (self._metrics(3), self._metrics(9), 0),
            },
        )

    def test_default_single_lab_scores_are_shared_by_the_active_rank(self) -> None:
        metrics = {
            **self._metrics(3),
            "eval/progress": 0.25,
            "eval/success_metric_rate": 0.5,
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                dist.distributed_c10d,
                "_get_default_store",
                return_value=dist.HashStore(),
            ),
            ThreadPoolExecutor(max_workers=2) as ranks,
        ):
            results = list(
                ranks.map(
                    lambda rank: _exercise_rank(
                        rank, directory, "legacy_scores", mock.Mock()
                    ),
                    range(2),
                )
            )
        self.assertEqual(results, [(metrics, None, 1), (metrics, None, 0)])

    def test_two_active_ranks_pool_exact_shard_counts(self) -> None:
        metrics = self._metrics(6)
        self.assertEqual(
            self._run("sharded"), {0: (metrics, None, 1), 1: (metrics, None, 1)}
        )

    def _assert_rank_failure(
        self, mode: str, kind: str, message: str, starts: int
    ) -> None:
        peer = f"evaluation shard failed on rank 0: {kind}: {message}"
        self.assertEqual(
            self._run(mode),
            {0: ((kind, message), None, starts), 1: (("RuntimeError", peer), None, 0)},
        )

    def test_local_shard_failure_reaches_idle_rank(self) -> None:
        self._assert_rank_failure(
            "failure", "RuntimeError", "evaluation failed: test shard", 1
        )

    def test_plan_error_reaches_other_rank_without_dispatch(self) -> None:
        self._assert_rank_failure(
            "plan_error", "ValueError", "cannot read the evaluation context", 0
        )

    def test_late_rank_observes_waiter_failure_and_can_enter_a_fresh_round(
        self,
    ) -> None:
        for mode, message, starts in (
            ("late_plan", "timed out waiting for the periodic evaluation plan", 1),
            ("late_setup", "no periodic evaluation setup progress from rank 0", 1),
            ("late_result", "no periodic evaluation progress from rank 0", 2),
        ):
            with self.subTest(stage=mode):
                metrics = self._metrics(9)
                self.assertEqual(
                    self._run(mode),
                    {
                        0: (
                            (
                                "RuntimeError",
                                f"evaluation shard failed on rank 1: TimeoutError: {message}",
                            ),
                            metrics,
                            starts,
                        ),
                        1: (("TimeoutError", message), metrics, 0),
                    },
                )

    def test_missing_collector_event_keeps_the_local_deadline(self) -> None:
        self.assertEqual(
            self._run("stalled"),
            {
                0: (("TimeoutError", "no Collector event in 0.8 s"), None, 1),
                1: (
                    ("TimeoutError", "no periodic evaluation progress from rank 0"),
                    None,
                    0,
                ),
            },
        )

    def test_config_disagreement_fails_both_ranks_before_dispatch(self) -> None:
        for mode in ("episode_mismatch", "shard_mismatch"):
            with self.subTest(mode=mode):
                for result, second, starts in self._run(mode).values():
                    if not isinstance(result, tuple):
                        self.fail(f"mismatched eval config returned metrics: {result}")
                    self.assertIn(
                        "ranks disagree on eval_episodes or eval_shard", result[1]
                    )
                    self.assertIsNone(second)
                    self.assertEqual(starts, 0)

    def test_rank_with_incomplete_count_fails_instead_of_pooling(self) -> None:
        self._assert_rank_failure(
            "short_count", "RuntimeError", "evaluation completed 11 of 12 episodes", 1
        )


class EvaluationTest(unittest.TestCase):
    def test_single_rank_rejects_empty_manifest_before_dispatch(self) -> None:
        runner, algorithm, collector = _make_runner(0, "unused", "single")
        runner.world_size = 1
        runner.cfg.eval_episodes = 0

        with self.assertRaisesRegex(ValueError, "eval_episodes must be positive"):
            runner.evaluate()

        algorithm.policy.assert_not_called()
        collector.start.assert_not_called()

    def test_shards_are_contiguous_in_rank_order_with_empty_ranks(self) -> None:
        a, b = (0, "a"), (1, "b")
        contexts = [a, b, a, a, b, a]
        for episodes, expected_sizes in (
            (7, [2, 4, 2, 2, 3, 1]),
            (2, [1, 1, 1, 0, 1, 0]),
        ):
            with self.subTest(episodes=episodes):
                shards = [
                    evaluation_shard(contexts, r, episodes)
                    for r in range(len(contexts))
                ]
                self.assertEqual([count for _, count in shards], expected_sizes)
                for context in (a, b):
                    ids = [
                        episode
                        for group, (first, count) in zip(contexts, shards, strict=True)
                        if group == context
                        for episode in range(first, first + count)
                    ]
                    self.assertEqual(
                        ids, list(range(EVAL_FIRST, EVAL_FIRST + episodes))
                    )

    def test_unsplit_evaluation_runs_only_on_each_labs_first_rank(self) -> None:
        contexts = [(0, "a"), (0, "a"), (0, "variant"), (0, "a"), (0, "variant")]
        self.assertEqual(
            [
                evaluation_shard(contexts, r, 7, split=False)
                for r in range(len(contexts))
            ],
            [
                (EVAL_FIRST, 7),
                (EVAL_FIRST, 0),
                (EVAL_FIRST, 7),
                (EVAL_FIRST, 0),
                (EVAL_FIRST, 0),
            ],
        )

    def test_aliases_share_one_episode_set_without_merging_other_contexts(self) -> None:
        contexts = canonical_eval_contexts(
            [(1, "reach"), (0, "reach"), (0, "domain-variant")]
        )
        self.assertEqual(contexts, [(1, "reach"), (1, "reach"), (0, "domain-variant")])
        self.assertEqual(
            [evaluation_shard(contexts, r, 3) for r in range(3)],
            [(EVAL_FIRST, 2), (EVAL_FIRST + 2, 1), (EVAL_FIRST, 3)],
        )

    def test_metrics_weight_episodes_and_distinguish_option_contexts(self) -> None:
        a, b, c = (0, "a"), (1, "b"), (0, "variant")
        contexts = [a, b, a, c]
        results = [
            EvalCounts(2, 2),
            EvalCounts(0, 3),
            EvalCounts(0, 1),
            EvalCounts(3, 3),
        ]
        self.assertEqual(evaluation_shard(contexts, 3, 3), (EVAL_FIRST, 3))
        low, high = wilson(5, 9)
        self.assertEqual(
            periodic_metrics(contexts, results, ["reach", "lift"]),
            {
                "eval/success_reset": 5 / 9,
                "eval/success_reset_low": low,
                "eval/success_reset_high": high,
                "eval/success_reset/lift": 0.0,
                "eval/success_reset/reach/0/a": 2 / 3,
                "eval/success_reset/reach/0/variant": 1.0,
            },
        )

    def test_labs_whose_episodes_cannot_succeed_report_no_success_rate(self) -> None:
        a, b = (0, "a"), (1, "b")
        self.assertEqual(
            periodic_metrics(
                [a, b],
                [EvalCounts(0, 2), EvalCounts(0, 3)],
                ["reach", "walk"],
                ["", ""],
            ),
            {},
        )
        low, high = wilson(1, 2)
        self.assertEqual(
            periodic_metrics(
                [a, b],
                [EvalCounts(1, 2), EvalCounts(0, 3)],
                ["lift", "walk"],
                ["metric", ""],
            ),
            {
                "eval/success_reset": 0.5,
                "eval/success_reset_low": low,
                "eval/success_reset_high": high,
            },
        )

    def _single_rank_runner(self, sources: list[str]) -> tuple[Runner, mock.Mock]:
        """A one-rank runner of lab "lift" whose 4 evaluation episodes end with 1 Success outcome."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        runner = object.__new__(Runner)
        runner.rank, runner.world_size, runner.lab_index = 0, 1, 0
        runner.out = tmp.name
        runner.lab_names, runner.success_sources = ["lift"], sources
        runner.cfg = RunConfig(eval_episodes=4)
        runner.algorithm = mock.Mock()
        runner.algorithm.policy.return_value = Policy("")
        runner.collector = collector = mock.Mock(evaluation_context=["{}"])
        collector.pop_event.return_value = {
            "kind": "complete",
            "status": "complete",
            "episodes": 4,
            "outcome_counts": {SUCCESS: 1},
        }
        return runner, collector

    def test_a_success_metric_lab_counts_successes_as_superdex_eval_does(self) -> None:
        runner, collector = self._single_rank_runner(["metric"])
        collector.eval_summary.return_value = (
            json.dumps(
                {
                    "episodes": 4,
                    "successRate": 0.75,
                    "successSource": "metric:lift/episode_success",
                }
            ),
            [],
        )
        low, high = wilson(3, 4)
        metrics = runner.evaluate()
        self.assertEqual(
            {k: v for k, v in metrics.items() if k.startswith("eval/success_reset")},
            {
                "eval/success_reset": 0.75,
                "eval/success_reset_low": low,
                "eval/success_reset_high": high,
            },
        )

    def test_without_the_scorers_rate_a_metric_lab_counts_success_outcomes(
        self,
    ) -> None:
        runner, collector = self._single_rank_runner(["metric"])
        collector.eval_summary.side_effect = OverflowError("a mean is not finite")
        with self.assertLogs("superdex.learning.common.evaluation", "WARNING") as logs:
            metrics = runner.evaluate()
        self.assertEqual(metrics["eval/success_reset"], 0.25)
        self.assertIn("counts Success outcomes", logs.output[0])

    def test_sharded_metric_lab_falls_back_to_outcomes_across_all_shards(
        self,
    ) -> None:
        def run_rank(rank: int, directory: str) -> dict[str, float]:
            runner = object.__new__(Runner)
            runner.rank, runner.world_size = rank, 2
            runner.out, runner.lab_index = directory, 0
            runner.lab_names, runner.success_sources = ["lift"], ["metric"]
            runner.cfg = RunConfig(eval_episodes=12, eval_shard=True)
            runner.event_timeout_s = 2.0
            runner.eval_setup_timeout_s = 6.0
            runner.algorithm = mock.Mock()
            runner.algorithm.policy.return_value = Policy("")
            runner.collector = collector = mock.Mock(evaluation_context=["{}"])
            collector.pop_event.return_value = {
                "kind": "complete",
                "status": "complete",
                "episodes": 6,
                "outcome_counts": {SUCCESS: 1 if rank == 0 else 2},
            }
            if rank == 0:
                collector.eval_summary.return_value = (
                    json.dumps(
                        {
                            "episodes": 6,
                            "successRate": 5 / 6,
                            "successSource": "metric:lift/ok",
                        }
                    ),
                    [],
                )
            else:
                collector.eval_summary.side_effect = OverflowError(
                    "a mean is not finite"
                )
            return runner.evaluate()

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                dist.distributed_c10d,
                "_get_default_store",
                return_value=dist.HashStore(),
            ),
            self.assertLogs("superdex.learning.common.evaluation", "WARNING") as logs,
            ThreadPoolExecutor(max_workers=2) as ranks,
        ):
            results = list(ranks.map(lambda r: run_rank(r, directory), range(2)))
        low, high = wilson(3, 12)
        expected = {
            "eval/success_reset": 0.25,
            "eval/success_reset_low": low,
            "eval/success_reset_high": high,
        }
        self.assertEqual(results, [expected, expected])
        self.assertTrue(
            any("lift" in line and "outcomes" in line for line in logs.output)
        )

    def test_periodic_metrics_falls_back_per_lab_and_ignores_idle_shards(
        self,
    ) -> None:
        lift, place = (0, "lift"), (1, "place")
        with self.assertLogs("superdex.learning.common.evaluation", "WARNING") as logs:
            out = periodic_metrics(
                [lift, lift, place, place],
                [
                    EvalCounts(1, 6, 5),
                    EvalCounts(2, 6),
                    EvalCounts(0, 4, 4),
                    EvalCounts(0, 0),
                ],
                ["lift", "place"],
                ["metric", "metric"],
            )
        low, high = wilson(7, 16)
        self.assertEqual(
            out,
            {
                "eval/success_reset": 7 / 16,
                "eval/success_reset_low": low,
                "eval/success_reset_high": high,
                "eval/success_reset/lift": 0.25,
                "eval/success_reset/place": 1.0,
            },
        )
        self.assertEqual(len(logs.output), 1)
        self.assertIn("lift", logs.output[0])
        self.assertNotIn("place", logs.output[0])
        with self.assertRaisesRegex(ValueError, "returned 5 successes in 4 episodes"):
            check_evaluation_count(0, EvalCounts(1, 4, 5), 4)
