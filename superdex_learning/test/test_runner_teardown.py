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

from __future__ import annotations

import itertools
import tempfile
import threading
import time
import unittest
from typing import Any, cast
from unittest import mock

import superdex.lab as sdl
import torch.distributed as dist
from superdex.learning import trainer
from superdex.learning.common import run as run_module
from superdex.learning.common.hang import call_bounded
from superdex.learning.common.run import (
    CloseableAlgorithm,
    EnvSpec,
    Policy,
    RunConfig,
    Runner,
    StopReason,
    write_zero_policy,
)

from .test_trainer import asset, flags, LAB


class _ClosingAlg:
    def __init__(
        self,
        spec: EnvSpec,
        *,
        hang: threading.Event | None = None,
        error: Exception | None = None,
    ) -> None:
        self._spec, self._hang, self._error = spec, hang, error
        self.closes: list[tuple[StopReason, float]] = []

    def policy(self, path: str, explore: bool = True) -> Policy:
        write_zero_policy(path, self._spec)
        return Policy(path)

    def learn(self, w: Any) -> dict[str, float]:
        return {"Train/mean_reward": 0.0}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass

    def close_training(self, *, reason: StopReason, deadline: float) -> None:
        self.closes.append((reason, deadline))
        if self._hang is not None:
            self._hang.wait(5.0)
        if self._error is not None:
            raise self._error


class _ClosingTraining(trainer.Training):
    def __init__(
        self, hang: threading.Event | None, *, error: Exception | None = None
    ) -> None:
        super().__init__()
        self.hang, self.error = hang, error
        self.built: list[_ClosingAlg] = []

    def make_algorithm(self, *args: Any, **kwargs: Any) -> _ClosingAlg:
        self.built.append(_ClosingAlg(args[2], hang=self.hang, error=self.error))
        return self.built[-1]


class RunnerTeardownTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = self.enterContext(tempfile.TemporaryDirectory())
        self.collector = self.enterContext(sdl.Collector(asset(LAB), 1, seed=0))
        self.spec = EnvSpec.of(self.collector)

    def runner(self, alg: Any, close_timeout_s: float = 30.0) -> Runner:
        return Runner(
            "t",
            RunConfig(),
            self.collector,
            alg,
            2,
            2,
            self.dir,
            close_timeout_s=close_timeout_s,
        )

    def test_a_run_closes_the_algorithm_once_by_its_deadline_and_cannot_run_again(
        self,
    ) -> None:
        alg = _ClosingAlg(self.spec)
        self.assertIsInstance(alg, CloseableAlgorithm)
        runner = self.runner(alg, close_timeout_s=5.0)
        start = time.monotonic()
        runner.run(range(1), save_interval=1)
        runner.close(StopReason.FAILED)
        ((reason, deadline),) = alg.closes
        self.assertIs(reason, StopReason.NONE)
        self.assertTrue(start + 5.0 <= deadline <= time.monotonic() + 5.0)
        with self.assertRaisesRegex(RuntimeError, "cannot run again"):
            runner.run(range(1), save_interval=1)

    def test_a_failed_run_closes_with_failed_and_keeps_its_error(self) -> None:
        alg = _ClosingAlg(self.spec, error=OSError("close failed"))
        runner = self.runner(alg)
        with (
            mock.patch.object(runner, "learn", side_effect=ValueError("learn failed")),
            self.assertRaisesRegex(ValueError, "learn failed"),
        ):
            runner.run(range(1), save_interval=1)
        self.assertIs(runner.stop_reason, StopReason.FAILED)
        self.assertEqual([r for r, _ in alg.closes], [StopReason.FAILED])

    def test_a_failing_log_close_still_closes_the_algorithm_with_failed(self) -> None:
        alg = _ClosingAlg(self.spec)
        runner = self.runner(alg)
        with (
            mock.patch.object(run_module.RunLog, "close", side_effect=OSError("full")),
            self.assertRaisesRegex(OSError, "full"),
        ):
            runner.run(range(1), save_interval=1)
        self.assertEqual([r for r, _ in alg.closes], [StopReason.FAILED])

    def test_interrupted_log_close_preserves_the_training_error(self) -> None:
        alg = _ClosingAlg(self.spec)
        runner = self.runner(alg)
        primary = ValueError("learn failed")
        with (
            mock.patch.object(runner, "learn", side_effect=primary),
            mock.patch.object(
                run_module.RunLog, "close", side_effect=KeyboardInterrupt
            ),
            mock.patch.object(runner.timings, "close_trace") as close_trace,
            self.assertRaises((ValueError, KeyboardInterrupt)) as caught,
        ):
            runner.run(range(1), save_interval=1)
        self.assertIs(caught.exception, primary)
        close_trace.assert_called_once_with()
        self.assertEqual([r for r, _ in alg.closes], [StopReason.FAILED])

    def test_a_hung_close_times_out_within_its_budget(self) -> None:
        release = threading.Event()
        alg = _ClosingAlg(self.spec, hang=release)
        runner = self.runner(alg, close_timeout_s=0.1)
        start = time.monotonic()
        with self.assertRaisesRegex(TimeoutError, "close_training did not finish"):
            runner.run(range(1), save_interval=1)
        release.set()
        self.assertLess(time.monotonic() - start, 4.0)
        self.assertIs(runner.stop_reason, StopReason.FAILED)
        self.assertEqual(call_bounded(lambda: 42, 1.0), (True, 42))


class TrainTeardownTest(unittest.TestCase):
    def test_a_failed_train_keeps_the_process_group_only_while_a_close_runs(
        self,
    ) -> None:
        # The run fails while the runner is built, before it runs, and while it runs.
        stages = ((Runner, "__init__"), (trainer, "_resume"), (Runner, "learn"))
        for (owner, name), hung in itertools.product(stages, (False, True)):
            release = threading.Event()
            training = _ClosingTraining(release if hung else None)
            with (
                self.subTest(stage=name, hung=hung),
                tempfile.TemporaryDirectory() as d,
                mock.patch.object(Runner, "close_timeout_s", 0.1),
                mock.patch.dict(
                    cast(Any, Runner.__init__).__kwdefaults__, close_timeout_s=0.1
                ),
                mock.patch.object(owner, name, side_effect=ValueError("no run")),
            ):
                dist.init_process_group(
                    "gloo", init_method=f"file://{d}/store", rank=0, world_size=1
                )
                try:
                    with self.assertRaisesRegex(ValueError, "no run"):
                        trainer.main(flags(f"{d}/run", 1), training)
                    self.assertEqual(dist.is_initialized(), hung)
                finally:
                    release.set()
                    if dist.is_initialized():
                        dist.destroy_process_group()
                (algorithm,) = training.built
                self.assertEqual([r for r, _ in algorithm.closes], [StopReason.FAILED])

    def test_resume_keyboard_interrupt_closes_once_as_failed_and_propagates(
        self,
    ) -> None:
        training = _ClosingTraining(None, error=RuntimeError("close failed"))
        interrupt = KeyboardInterrupt("ctrl-c")
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(trainer, "_resume", side_effect=interrupt),
            self.assertRaises((KeyboardInterrupt, RuntimeError)) as caught,
        ):
            trainer.main(flags(f"{d}/run", 1), training)
        self.assertIs(caught.exception, interrupt)
        (algorithm,) = training.built
        self.assertEqual([r for r, _ in algorithm.closes], [StopReason.FAILED])

    def test_preemption_system_exit_closes_cleanly_without_failing(self) -> None:
        training = _ClosingTraining(None)

        def _preempted(runner: Runner, *_args: Any, **_kwargs: Any) -> bool:
            runner.stop_reason = StopReason.PREEMPTED
            return True

        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(Runner, "run", _preempted),
            self.assertRaises(SystemExit) as caught,
        ):
            trainer.main(flags(f"{d}/run", 1), training)
        self.assertEqual(caught.exception.code, trainer.Preemption.EXIT_STATUS)
        (algorithm,) = training.built
        self.assertEqual([r for r, _ in algorithm.closes], [StopReason.PREEMPTED])
