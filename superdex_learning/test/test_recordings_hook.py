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
import unittest
from unittest import mock

from superdex.learning import trainer
from superdex.learning.common import record_worker
from superdex.learning.common.run import RunConfig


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
