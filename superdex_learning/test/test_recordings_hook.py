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

import argparse
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from superdex.learning import trainer
from superdex.learning.common import record_worker, run as run_mod
from superdex.learning.common.run import RunConfig, Runner


class FakeWorker:
    stops: list[float] = []

    def __init__(self, job: record_worker.Job) -> None:
        self.job = job

    def stop(self, timeout_s: float = record_worker.STOP_S) -> None:
        FakeWorker.stops.append(timeout_s)


def preemption(requested: bool) -> trainer.Preemption:
    stop = trainer.Preemption()
    stop._signalled = requested
    return stop


class RecordingsHookTest(unittest.TestCase):
    def setUp(self) -> None:
        FakeWorker.stops = []
        self.args = argparse.Namespace(log_dir="/run", revision=None)
        job = record_worker.Job(log_dir="/run", lab="lab", recorder=["rec"])
        self.job_for = mock.Mock(return_value=job)
        for target, value in (
            ("job_for", self.job_for),
            ("Worker", FakeWorker),
        ):
            patch = mock.patch.object(record_worker, target, value)
            patch.start()
            self.addCleanup(patch.stop)

    def enter(self, cfg: RunConfig, stop: trainer.Preemption, rank: int = 0) -> None:
        with trainer._recordings(self.args, "lab", cfg, trainer.Training(), stop, rank):
            pass

    def test_off_by_default_starts_no_worker(self) -> None:
        self.enter(RunConfig(), preemption(False))
        self.job_for.assert_not_called()
        self.assertEqual(FakeWorker.stops, [])

    def test_only_rank_0_starts_a_worker(self) -> None:
        for rank in (1, 2):
            self.enter(RunConfig(record_every=1), preemption(False), rank)
        self.job_for.assert_not_called()
        self.assertEqual(FakeWorker.stops, [])
        self.enter(RunConfig(record_every=1), preemption(False), 0)
        self.job_for.assert_called_once()

    def test_missing_tool_fails_before_the_run_starts(self) -> None:
        self.job_for.side_effect = FileNotFoundError("SUPERDEX_RECORD_EPISODES")
        entered = False
        with self.assertRaises(FileNotFoundError):
            with trainer._recordings(
                self.args,
                "lab",
                RunConfig(record_every=1),
                trainer.Training(),
                preemption(False),
                0,
            ):
                entered = True
        self.assertFalse(entered)
        self.assertEqual(FakeWorker.stops, [])

    def test_normal_end_waits_and_preemption_does_not(self) -> None:
        self.enter(RunConfig(record_every=2), preemption(False))
        self.enter(RunConfig(record_every=2), preemption(True))
        self.assertEqual(FakeWorker.stops, [record_worker.STOP_S, 0.0])

    def test_failed_run_stops_the_worker_at_once(self) -> None:
        with self.assertRaises(RuntimeError):
            with trainer._recordings(
                self.args,
                "lab",
                RunConfig(record_every=1),
                trainer.Training(),
                preemption(False),
                0,
            ):
                raise RuntimeError("run failed")
        self.assertEqual(FakeWorker.stops, [0.0])

    def test_remote_rank_or_final_iteration_preemption_stops_worker_at_once(
        self,
    ) -> None:
        # Rank 0's local preemption flag stays False while a distributed stop occurred.
        with trainer._recordings(
            self.args,
            "lab",
            RunConfig(record_every=1),
            trainer.Training(),
            preemption(False),
            0,
            preempted=lambda: True,
        ):
            pass
        self.assertEqual(FakeWorker.stops, [0.0])

    def test_runner_sets_preempted_when_remote_rank_preempts_on_final_iteration(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = object.__new__(Runner)
            runner.algorithm = mock.Mock(spec=[])
            runner.cfg = RunConfig(eval_every=0, initial_eval=False)
            runner.out = tmp
            runner.task = "lab"
            runner.rank = 0
            runner.world_size = 2
            runner.lab_index = 0
            runner.lab_names = ["lab"]
            runner.overlap_update = False
            runner.hang_dump_s = 0.0
            runner.allocated_episodes = 0
            runner.preempted = False
            runner.timings = mock.Mock()
            runner.timings.phase.return_value = mock.MagicMock(
                __enter__=lambda s: types.SimpleNamespace(seconds=0.1),
                __exit__=lambda *a: None,
            )
            runner.timings.lap.return_value = 0.2
            runner.timings.take.return_value = {}
            runner.timings.trace_bytes = 0
            runner._trace_from = mock.Mock()
            runner._next_trace_file = mock.Mock()
            runner._rank_log = mock.Mock()
            runner._leave_policy = mock.Mock()
            runner.save = mock.Mock()
            telemetry = types.SimpleNamespace(lengths=np.array([4]), sim_s=0.05)
            runner.collect = mock.Mock(
                return_value=types.SimpleNamespace(telemetry=telemetry)
            )
            runner.learn = mock.Mock(return_value={"Train/mean_reward": 1.0})

            def fake_gather(local: list[float], world_size: int) -> list[list[float]]:
                remote = list(local)
                if len(remote) > 5:
                    remote[5] = 1.0  # nonzero rank requested preemption
                return [local, remote]

            with (
                mock.patch.object(run_mod, "gather", side_effect=fake_gather),
                mock.patch.object(run_mod.dist, "barrier"),
                mock.patch.object(run_mod, "RunLog") as run_log,
            ):
                run_log.return_value = mock.Mock()
                early = runner.run(range(0, 1), 1, preemption(False))
            self.assertFalse(early)
            self.assertTrue(runner.preempted)
