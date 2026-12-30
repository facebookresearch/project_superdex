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

"""Runner lifecycle hooks: `PreparesWindow`, `PendingUpdates` and ``save_final``."""

from __future__ import annotations

import gc
import os
import tempfile
import time
import unittest
import weakref
from datetime import timedelta
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Barrier
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import superdex.lab as sdl
import torch
import torch.distributed as dist
from superdex.learning.common import run as run_module
from superdex.learning.common.distributed import gather
from superdex.learning.common.records import Window
from superdex.learning.common.run import (
    EnvSpec,
    model_state,
    parameters_sha256,
    Policy,
    RunConfig,
    Runner,
    state_sha256,
    StopReason,
    SupportsOverlapUpdate,
    write_zero_policy,
)
from superdex.learning.ppo.ppo import default_config, Ppo

from .test_evaluation import run_two_ranks
from .test_trainer import asset, LAB


class LifecycleAlgorithm:
    """Records its updates, snapshots and saves in order."""

    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec
        self.iteration = -1
        self.events: list[tuple[str, int]] = []
        self.policy_follows: list[tuple[str, int]] = []
        self.snapshot_error: Exception | None = None

    def check_overlap_update(self) -> None:
        pass

    def begin_iteration(self, iteration: int) -> None:
        self.iteration = iteration

    def policy(self, path: str, explore: bool) -> Policy:
        self.policy_follows = self.events[-1:]
        return Policy(write_zero_policy(path, self.spec))

    def learn(self, w: Window) -> dict[str, float]:
        self.events.append(("learn", self.iteration))
        return {"Train/mean_reward": 0.0}

    def prepare_snapshot(
        self, iteration: int, *, timeout_s: float | None = None
    ) -> None:
        self.events.append(("snapshot", iteration))
        if self.snapshot_error is not None:
            raise self.snapshot_error

    def state_dict(self) -> dict[str, Any]:
        self.events.append(("state_dict", self.iteration))
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass


class TrackingRecipe:
    def __init__(self) -> None:
        self.order: list[tuple[str, int]] = []

    def prepare_window(self, iteration: int) -> None:
        self.order.append(("prepare_window", iteration))

    def globals(self) -> dict[str, float]:
        self.order.append(("globals", len(self.order)))
        return {}

    def observe(
        self, w: Window, steps: int, clock: int, world_size: int
    ) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any], clock: int) -> None:
        pass


class CountingRecipe(TrackingRecipe):
    """Keeps its windows' draws, which a resume must not repeat, and pushes their count."""

    def __init__(self) -> None:
        super().__init__()
        self.draws: list[int] = []

    def prepare_window(self, iteration: int) -> None:
        self.draws.append(iteration)

    def globals(self) -> dict[str, float]:
        return {"push_ramp": float(len(self.draws))}

    def state_dict(self) -> dict[str, Any]:
        return {"draws": self.draws}


class RunnerLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = self.enterContext(tempfile.TemporaryDirectory())
        self.collector = self.enterContext(sdl.Collector(asset(LAB), 1, seed=0))
        self.alg = LifecycleAlgorithm(EnvSpec.of(self.collector))
        self.runner = Runner("t", RunConfig(), self.collector, self.alg, 2, 2, self.dir)

    def test_unsaved_last_iteration_still_drains_before_export(self) -> None:
        self.runner.run(range(3), save_interval=10, save_final=False)
        self.assertEqual(
            self.alg.events,
            [
                ("learn", 0),
                ("snapshot", 0),
                ("state_dict", 0),
                ("learn", 1),
                ("learn", 2),
                ("snapshot", 2),
            ],
        )
        self.assertNotIn("model_2.pt", os.listdir(self.dir))
        self.assertEqual(self.alg.policy_follows, [("snapshot", 2)])

    def test_the_last_iteration_is_saved_once_by_default(self) -> None:
        self.runner.run(range(3), save_interval=10)
        self.assertEqual(
            self.alg.events[-3:], [("learn", 2), ("snapshot", 2), ("state_dict", 2)]
        )
        self.assertIn("model_2.pt", os.listdir(self.dir))

    def _check_evaluations(self, cfg: RunConfig, expected: list[int]) -> None:
        snapshots = []

        def evaluate() -> dict[str, float]:
            snapshots.append(self.alg.events[-1])
            return {}

        self.runner.cfg = cfg
        with mock.patch.object(self.runner, "evaluate", side_effect=evaluate):
            self.runner.run(range(4), save_interval=10)
        self.assertEqual(snapshots, [("snapshot", it) for it in expected])
        self.assertEqual(
            [it for event, it in self.alg.events if event == "state_dict"], [0, 3]
        )

    def test_default_evaluation_includes_the_last_update(self) -> None:
        self._check_evaluations(RunConfig(eval_every=3), [2, 3])

    def test_saving_alone_does_not_evaluate(self) -> None:
        self._check_evaluations(RunConfig(), [])

    def test_override_selects_snapshots_without_changing_saves(self) -> None:
        seen: list[tuple[int, bool]] = []

        class OnlySecondUpdate(RunConfig):
            def evaluation_due(self, iteration: int, *, last: bool) -> bool:
                seen.append((iteration, last))
                return iteration == 1

        self._check_evaluations(
            OnlySecondUpdate(initial_eval=True, eval_every=3), [-1, 1]
        )
        self.assertEqual(seen, [(0, False), (1, False), (2, False), (3, True)])

    def test_stopping_skips_evaluation_due_check(self) -> None:
        with mock.patch.object(self.runner.cfg, "evaluation_due") as due:
            self.runner.run(range(4, 6), 10, SimpleNamespace(requested=True))
        due.assert_not_called()
        self.assertIn("model_4.pt", os.listdir(self.dir))

    def test_stop_during_initial_eval_saves_iteration_zero(self) -> None:
        stop = _Stop()

        def evaluate() -> dict[str, float]:
            stop.requested = True
            return {}

        self.runner.cfg.initial_eval = True
        with mock.patch.object(self.runner, "evaluate", side_effect=evaluate):
            self.assertTrue(self.runner.run(range(3), 10, stop))
        self.assertIs(self.runner.stop_reason, StopReason.PREEMPTED)
        self.assertIn("model_0.pt", os.listdir(self.dir))
        self.assertEqual(
            [e for e in self.alg.events if e[0] == "learn"], [("learn", 0)]
        )

    def test_capture_hook_runs_after_snapshot_only_when_scheduled(self) -> None:
        events: list[tuple[str, int, Any]] = []

        class _Hook:
            def capture_policy(
                self, algorithm: Any, iteration: int, out_dir: str, rank: int
            ) -> bool:
                events.append(("capture", iteration, algorithm.events[-1]))
                return False

        def evaluate() -> dict[str, float]:
            events.append(("evaluate", self.alg.iteration, self.alg.events[-1]))
            return {}

        self.runner.cfg = RunConfig(initial_eval=True, eval_every=3)
        self.runner.capture_hook = _Hook()
        with mock.patch.object(self.runner, "evaluate", side_effect=evaluate):
            self.runner.run(range(4), save_interval=10)
        self.assertEqual(
            events,
            [
                ("capture", -1, ("snapshot", -1)),
                ("evaluate", -1, ("snapshot", -1)),
                ("capture", 2, ("snapshot", 2)),
                ("evaluate", 2, ("snapshot", 2)),
                ("capture", 3, ("snapshot", 3)),
                ("evaluate", 3, ("snapshot", 3)),
            ],
        )

    def test_dedicated_capture_hook_skips_local_evaluate(self) -> None:
        captured: list[int] = []

        class _DedicatedHook:
            def capture_policy(
                self, algorithm: Any, iteration: int, out_dir: str, rank: int
            ) -> bool:
                captured.append(iteration)
                return True

        self.runner.cfg = RunConfig(initial_eval=True, eval_every=3)
        self.runner.capture_hook = _DedicatedHook()
        with mock.patch.object(self.runner, "evaluate") as evaluate:
            self.runner.run(range(4), save_interval=10)
        self.assertEqual(captured, [-1, 2, 3])
        evaluate.assert_not_called()


class FailedDrainTest(unittest.TestCase):
    def test_a_failed_drain_still_checkpoints_an_early_stop(self) -> None:
        # Preemption often takes the learner first: keep the progress already applied.
        for error, stop, iterations in (
            (ConnectionError("gone"), True, 3),
            (TimeoutError("gone"), True, 3),
            # A reply that failed to load may have changed some weights.
            (RuntimeError("gone"), True, 3),
            (ConnectionError("gone"), True, 1),
            (ConnectionError("gone"), False, 3),
        ):
            with (
                self.subTest(error=error, stop=stop, iterations=iterations),
                tempfile.TemporaryDirectory() as d,
                sdl.Collector(asset(LAB), 1, seed=0) as collector,
            ):
                alg = LifecycleAlgorithm(EnvSpec.of(collector))
                drain = alg.prepare_snapshot = mock.Mock(side_effect=error)
                runner = Runner("t", RunConfig(), collector, alg, 2, 2, d)
                args = range(iterations), 10, SimpleNamespace(requested=stop)
                early = stop and iterations > 1
                saved = early and isinstance(error, OSError)
                if saved:
                    with self.assertLogs(run_module.logger, "ERROR") as logs:
                        self.assertTrue(runner.run(*args))
                    self.assertIn("gone", "".join(logs.output))
                else:
                    with self.assertRaisesRegex(type(error), "gone"):
                        runner.run(*args)
                self.assertEqual("model_0.pt" in os.listdir(d), saved)
                limit = runner.stop_drain_timeout_s if early else None
                drain.assert_called_once_with(0, timeout_s=limit)


class PreparesWindowTest(unittest.TestCase):
    def test_prepare_window_runs_once_before_each_window_in_both_loops(self) -> None:
        for overlap in (False, True):
            with (
                self.subTest(overlap=overlap),
                tempfile.TemporaryDirectory() as d,
                sdl.Collector(asset(LAB), 1, seed=0) as collector,
            ):
                recipe = TrackingRecipe()
                alg = LifecycleAlgorithm(EnvSpec.of(collector))
                Runner(
                    "t",
                    RunConfig(),
                    collector,
                    alg,
                    2,
                    2,
                    d,
                    recipe=recipe,
                    overlap_update=overlap,
                ).run(range(2, 9, 3), save_interval=10)
                self.assertEqual(
                    [e for e in recipe.order if e[0] == "prepare_window"],
                    [("prepare_window", i) for i in (2, 5, 8)],
                )
                for i, event in enumerate(recipe.order):
                    if event[0] == "prepare_window":
                        self.assertEqual(recipe.order[i + 1][0], "globals")

    def test_overlapped_checkpoints_leave_out_the_next_windows_preparation(
        self,
    ) -> None:
        saved: dict[bool, list[Any]] = {}
        for overlap in (False, True):
            with (
                tempfile.TemporaryDirectory() as d,
                sdl.Collector(asset(LAB), 1, seed=0) as collector,
            ):
                recipe = CountingRecipe()
                runner = Runner(
                    "t",
                    RunConfig(),
                    collector,
                    LifecycleAlgorithm(EnvSpec.of(collector)),
                    2,
                    2,
                    d,
                    recipe=recipe,
                    overlap_update=overlap,
                )
                runner.run(range(3), save_interval=1)
                infos = [
                    torch.load(os.path.join(d, f"model_{i}.pt"))["infos"]
                    for i in range(3)
                ]
                saved[overlap] = [(i["recipe"], i["env_state"]) for i in infos]
        self.assertEqual(
            [state for state, _ in saved[True]],
            [{"draws": [0]}, {"draws": [0, 1]}, {"draws": [0, 1, 2]}],
        )
        self.assertEqual(saved[True], saved[False])


class _Stop:
    requested: bool = False


def _drain_slowly(alg: LifecycleAlgorithm, store: dist.Store, rank: int) -> None:
    """Rank 1 drains for two seconds; each rank records whether it voted after that."""

    def drain(iteration: int, *, timeout_s: float | None = None) -> None:
        alg.events.append(("snapshot", iteration))
        if rank == 1:
            time.sleep(2)
            store.set("test/drained", "1")

    def vote(values: list[float], world_size: int) -> list[list[float]]:
        if alg.events[-1:] == [("snapshot", 0)]:
            drained = store.check(["test/drained"])
            alg.events.append(("vote_after_drains", int(drained)))
        return gather(values, world_size)

    alg.prepare_snapshot = drain
    mock.patch.object(run_module, "gather", vote).start()


def _run_rank(  # noqa: C901
    rank: int, port: int, directory: str, mode: str, ready: Barrier, results: Queue
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    ready.wait(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, 3, is_master=False)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    out = os.path.join(directory, str(rank))
    os.makedirs(out)
    stop = _Stop()
    try:
        with sdl.Collector(asset(LAB), 1, seed=rank) as collector:
            alg = LifecycleAlgorithm(EnvSpec.of(collector))
            if rank == 1 and mode in ("snapshot_fails", "both_fail", "stop_load_fails"):
                alg.snapshot_error = RuntimeError("snapshot failed")
            if rank == 1 and mode == "stop_drain_fails":
                alg.snapshot_error = ConnectionError("learner gone")
            stop.requested = mode.startswith("stop_") and rank == 0

            if mode == "stop_drain_slow":
                _drain_slowly(alg, store, rank)
            cfg = RunConfig(eval_every=1 if mode.startswith("eval_") else 0)
            runner = Runner("t", cfg, collector, alg, 2, 2, out, rank, 2)

            runner.background_logging = mode in (
                "rank_log_fails",
                "both_fail",
                "standalone_learn",
            )
            if rank == 1 and mode == "rank_log_fails":
                runner._write_rank_log = mock.Mock(side_effect=OSError("rank log full"))
            if rank == 1 and mode in ("both_fail", "standalone_learn"):
                runner.episodes.add = mock.Mock(side_effect=OSError("episode log full"))

            if rank == 0 and mode == "eval_preempt_log_fails":
                runner._rank_log = mock.Mock(side_effect=OSError("rank log full"))

            def evaluate() -> dict[str, float]:
                stop.requested = rank == 1
                return {}

            with (
                mock.patch.object(runner, "evaluate", side_effect=evaluate),
                mock.patch.object(
                    runner,
                    "save",
                    wraps=runner.save,
                    side_effect=OSError("disk full") if mode == "save_fails" else None,
                ),
            ):
                try:
                    if mode == "standalone_learn":
                        runner.learn(runner.collect(0))
                        outcome: object = "learned"
                    else:
                        outcome = runner.run(range(3), 10, stop)
                except Exception as exc:
                    outcome = f"{type(exc).__name__}: {exc}"
                    if mode == "both_fail":
                        outcome = (outcome, getattr(exc, "__notes__", []))
            if mode == "rank_log_fails" and os.path.exists(
                os.path.join(out, "model_0.pt")
            ):
                alg.events.append(("published", 0))
        state = runner.stop_reason.name, alg.events, runner.stop_requested
        results.put((rank, (outcome, *state)))
    finally:
        dist.destroy_process_group()


class TwoRankAgreementTest(unittest.TestCase):
    def run_ranks(self, mode: str) -> dict[int, Any]:
        with tempfile.TemporaryDirectory() as d:
            return run_two_ranks(
                _run_rank,
                lambda r, port, ready, results: (r, port, d, mode, ready, results),
            )

    def test_failed_rank_log_prevents_checkpoint_publication(self) -> None:
        out = self.run_ranks("rank_log_fails")
        self.assertEqual(out[1][0], "OSError: rank log full")
        self.assertIn("failed on rank(s) [1]", out[0][0])
        self.assertNotIn(("published", 0), out[0][2])
        self.assertNotIn(("state_dict", 0), out[0][2])

    def test_failed_snapshot_keeps_the_deferred_episode_log_error(self) -> None:
        out = self.run_ranks("both_fail")
        error, notes = out[1][0]
        self.assertEqual(error, "RuntimeError: snapshot failed")
        self.assertEqual(sum("episode log full" in note for note in notes), 1)
        self.assertIn("failed on rank(s) [1]", out[0][0][0])

    def test_learn_outside_a_run_raises_its_ranks_episode_log_error(self) -> None:
        out = self.run_ranks("standalone_learn")
        self.assertEqual(out[0][0], "learned")
        self.assertEqual(out[1][0], "OSError: episode log full")

    def test_rank_zeros_failed_checkpoint_fails_both_ranks(self) -> None:
        out = self.run_ranks("save_fails")
        self.assertEqual(out[0][:2], ("OSError: disk full", StopReason.FAILED.name))
        self.assertEqual(
            out[1][:2],
            (
                "RuntimeError: iteration 0's checkpoint failed on rank(s) [0]",
                StopReason.FAILED.name,
            ),
        )

    def test_a_ranks_failed_snapshot_fails_both_before_saving(self) -> None:
        out = self.run_ranks("snapshot_fails")
        self.assertEqual(out[1][0], "RuntimeError: snapshot failed")
        self.assertEqual(
            out[0][0],
            "RuntimeError: iteration 0's updates in flight failed on rank(s) [1]",
        )
        for rank in (0, 1):
            self.assertNotIn(("state_dict", 0), out[rank][2])

    def test_a_ranks_failed_drain_does_not_cost_a_stop_its_checkpoint(self) -> None:
        out = self.run_ranks("stop_drain_fails")
        for rank in (0, 1):
            self.assertEqual(out[rank][:2], (True, StopReason.PREEMPTED.name))
        self.assertIn(("state_dict", 0), out[0][2])

    def test_ranks_vote_only_after_every_rank_has_drained(self) -> None:
        # A vote cast earlier would time out when a drain outlasts --dist_timeout_s.
        out = self.run_ranks("stop_drain_slow")
        for rank in (0, 1):
            self.assertEqual(out[rank][:2], (True, StopReason.PREEMPTED.name))
            self.assertIn(("vote_after_drains", 1), out[rank][2])

    def test_a_stop_that_meets_a_failure_still_reaches_every_rank(self) -> None:
        # Rank 0's final sync must fit the grace period even though the run failed.
        out = self.run_ranks("eval_preempt_log_fails")
        self.assertEqual(out[0][0], "OSError: rank log full")
        self.assertIn("failed on rank(s) [0]", out[1][0])
        for rank in (0, 1):
            self.assertEqual(out[rank][1], StopReason.FAILED.name)
            self.assertTrue(out[rank][3])

    def test_a_ranks_half_loaded_update_stops_every_ranks_checkpoint(self) -> None:
        out = self.run_ranks("stop_load_fails")
        self.assertEqual(out[1][0], "RuntimeError: snapshot failed")
        self.assertIn("failed on rank(s) [1]", out[0][0])
        self.assertNotIn(("state_dict", 0), out[0][2])

    def test_a_stop_during_one_ranks_evaluation_stops_both_after_a_checkpoint(
        self,
    ) -> None:
        out = self.run_ranks("eval_preempt")
        self.assertEqual(out[0][2][-2:], [("snapshot", 0), ("state_dict", 0)])
        for rank in (0, 1):
            self.assertEqual(out[rank][:2], (True, StopReason.PREEMPTED.name))
            learned = [e for e in out[rank][2] if e[0] == "learn"]
            self.assertEqual(learned, [("learn", 0)])


class SupportsOverlapUpdateTest(unittest.TestCase):
    def test_runner_enforces_supports_overlap_update_and_real_ppo_opts_in(self) -> None:
        class PlainAlg:
            def policy(self, path: str, explore: bool) -> Policy:
                return Policy(path)

            def learn(self, w: Window) -> dict[str, float]:
                return {}

            def state_dict(self) -> dict[str, Any]:
                return {}

            def load_state_dict(self, state: dict[str, Any]) -> None:
                pass

        class RefusingAlg(PlainAlg):
            def check_overlap_update(self) -> None:
                raise ValueError("refused overlap")

        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spy = mock.MagicMock(wraps=collector)
            plain = PlainAlg()
            self.assertNotIsInstance(plain, SupportsOverlapUpdate)
            with self.assertRaisesRegex(ValueError, "does not support overlap_update"):
                Runner(
                    "t",
                    RunConfig(),
                    spy,
                    plain,
                    2,
                    2,
                    d,
                    overlap_update=True,
                    eval_envs=2,
                )
            spy.set_eval_envs.assert_not_called()
            spy.open_stream.assert_not_called()

            refusing = RefusingAlg()
            self.assertIsInstance(refusing, SupportsOverlapUpdate)
            with self.assertRaisesRegex(ValueError, "refused overlap"):
                Runner(
                    "t",
                    RunConfig(),
                    spy,
                    refusing,
                    2,
                    2,
                    d,
                    overlap_update=True,
                    eval_envs=2,
                )
            spy.set_eval_envs.assert_not_called()

            spec = EnvSpec.of(collector)
            cfg = default_config()
            cfg["num_steps_per_env"] = 4
            cfg["actor"]["hidden_dims"] = [16]
            cfg["critic"]["hidden_dims"] = [16]
            ppo = Ppo(spec, cfg, np.ones(spec.action_dim), num_envs=2)
            self.assertIsInstance(ppo, SupportsOverlapUpdate)
            runner = Runner(
                "t", RunConfig(), collector, ppo, 2, 4, d, overlap_update=True
            )
            self.assertTrue(runner.overlap_update)

    def test_run_checks_an_algorithm_replaced_under_overlap(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)
            runner = Runner(
                "t",
                RunConfig(),
                collector,
                LifecycleAlgorithm(spec),
                2,
                2,
                d,
                overlap_update=True,
            )
            replaced = LifecycleAlgorithm(spec)
            runner.algorithm = replaced
            with (
                mock.patch.object(
                    replaced,
                    "check_overlap_update",
                    side_effect=ValueError("refused overlap"),
                ),
                self.assertRaisesRegex(ValueError, "refused overlap"),
            ):
                runner.run(range(2), 10)
            self.assertEqual(replaced.events, [])
            self.assertFalse(runner.stream_open)

    def test_enabling_overlap_after_construction_is_checked_too(self) -> None:
        class RefusingAlgorithm(LifecycleAlgorithm):
            def check_overlap_update(self) -> None:
                raise ValueError("refused overlap")

        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)
            runner = Runner(
                "t", RunConfig(), collector, RefusingAlgorithm(spec), 2, 2, d
            )
            with self.assertRaisesRegex(ValueError, "refused overlap"):
                runner.overlap_update = True
            self.assertFalse(runner.overlap_update)
            runner.algorithm = LifecycleAlgorithm(spec)
            runner.overlap_update = True
            self.assertTrue(runner.overlap_update)

    def _check_window_release(self, overlap: bool) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)
            win_refs: list[weakref.ref[Any]] = []
            grid_refs: list[weakref.ref[Any]] = []
            alive_on_next_collect: list[tuple[bool, bool]] = []
            alive_on_next_learn: list[tuple[bool, bool]] = []

            class TrackingAlgorithm(LifecycleAlgorithm):
                def learn(self, w: Any) -> dict[str, float]:
                    if win_refs:
                        gc.collect()
                        alive_on_next_learn.append(
                            (
                                win_refs[-1]() is not None,
                                grid_refs[-1]() is not None,
                            )
                        )
                    win_refs.append(weakref.ref(w))
                    grid_refs.append(weakref.ref(w.telemetry))
                    return super().learn(w)

            alg = TrackingAlgorithm(spec)
            runner = Runner(
                "t", RunConfig(), collector, alg, 2, 2, d, overlap_update=overlap
            )
            real_collect = runner.collect

            def spy_collect(iteration: int) -> Any:
                if win_refs:
                    gc.collect()
                    alive_on_next_collect.append(
                        (
                            win_refs[-1]() is not None,
                            grid_refs[-1]() is not None,
                        )
                    )
                return real_collect(iteration)

            with mock.patch.object(runner, "collect", side_effect=spy_collect):
                runner.run(range(2), save_interval=10, save_final=False)

            gc.collect()
            self.assertEqual(len(win_refs), 2)
            self.assertEqual(alive_on_next_learn, [(False, False)])
            if not overlap:
                self.assertEqual(alive_on_next_collect, [(False, False)])
            self.assertTrue(all(ref() is None for ref in win_refs))
            self.assertTrue(all(ref() is None for ref in grid_refs))

    def test_completed_window_and_grid_are_released_before_next_rollout_finishes(
        self,
    ) -> None:
        for overlap in (False, True):
            with self.subTest(overlap_update=overlap):
                self._check_window_release(overlap)


class ModelStateTest(unittest.TestCase):
    def test_model_state_copies_cpu_views_and_skips_extra_copy_for_cuda(self) -> None:
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        model = torch.nn.Module()
        model.register_buffer("cpu_view", base[1:3])
        expected = parameters_sha256((model,))
        cpu_snap = model_state((model,))
        self.assertFalse(np.shares_memory(cpu_snap[0], base.numpy()))
        base.fill_(-5.0)
        self.assertEqual(state_sha256(cpu_snap), expected)
        self.assertNotEqual(parameters_sha256((model,)), expected)

        host = torch.arange(6, dtype=torch.float32)
        cuda_tensor = mock.Mock(device=torch.device("cuda", 0))
        cuda_tensor.detach.return_value.cpu.return_value = host
        fake_model = mock.Mock()
        fake_model.state_dict.return_value = {"w": cuda_tensor}
        cuda_snap = model_state((fake_model,))
        self.assertEqual(cuda_snap[0].ctypes.data, host.data_ptr())
