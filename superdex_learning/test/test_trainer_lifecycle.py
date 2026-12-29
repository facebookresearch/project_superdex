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

"""Trainer shutdown, final mirror, and agreement across ranks."""

from __future__ import annotations

import os
import signal
import tempfile
import threading
import time
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Barrier
from pathlib import Path
from typing import Any
from unittest import mock

import superdex.lab as sdl
import torch.distributed as dist
from superdex.learning import trainer
from superdex.learning.common import run as run_module
from superdex.learning.common.checkpoints import LocalSyncer
from superdex.learning.common.distributed import gather
from superdex.learning.common.run import EnvSpec, RunConfig, Runner, StopReason

from .test_evaluation import run_two_ranks
from .test_trainer import asset, flags, LAB, StubAlgorithm


class ClosingAlgorithm(StubAlgorithm):
    def __init__(self, spec: EnvSpec, *, close_error: Exception | None = None) -> None:
        super().__init__(spec)
        self.reasons: list[StopReason] = []
        self._close_error = close_error

    def close_training(self, *, reason: StopReason, deadline: float) -> None:
        self.reasons.append(reason)
        if self._close_error is not None:
            raise self._close_error


class ClosingTraining(trainer.Training):
    def __init__(self, *, close_error: Exception | None = None) -> None:
        self.created: list[ClosingAlgorithm] = []
        self._close_error = close_error

    def make_algorithm(self, *args: Any, **kwargs: Any) -> ClosingAlgorithm:
        self.created.append(ClosingAlgorithm(args[2], close_error=self._close_error))
        return self.created[-1]


@dataclass
class SyncCase:
    """A two-rank run of one iteration and what its shutdown meets."""

    sync_s: float = 0.0
    final_sync_timeout_s: float = 30.0
    notices: tuple[int, ...] = ()
    """The ranks that see a preemption notice."""
    export_fails: bool = False
    sync_fails: bool = False
    peer_wait_s: float = 600.0
    log_dir: str = ""


class TrainerLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log_dir = str(self.root / "run")
        self.training = ClosingTraining()

    def test_rejected_argument_creates_no_directory(self) -> None:
        with self.assertRaisesRegex(ValueError, "--iterations"):
            trainer.main(flags(self.log_dir, 0))
        self.assertFalse(Path(self.log_dir).exists())

    def test_close_once_on_failure_completion_resume_and_eval(self) -> None:
        args = flags(self.log_dir, 1, "eval_episodes=1")
        with self.assertRaisesRegex(ValueError, "needs a checkpoint"):
            trainer.main([*args, "--eval_only"], self.training)
        trainer.main(args, self.training)
        trainer.main(args, self.training)  # Already complete.
        trainer.main([*args, "--eval_only"], self.training)
        self.assertEqual(
            [alg.reasons for alg in self.training.created],
            [
                [StopReason.FAILED],
                [StopReason.NONE],
                [StopReason.NONE],
                [StopReason.NONE],
            ],
        )

    def test_runner_init_gather_failure_closes_algorithm_and_keeps_error(self) -> None:
        args = flags(self.log_dir, 1)
        primary = RuntimeError("initial gather failed")
        with (
            mock.patch.object(run_module, "gather", side_effect=primary),
            self.assertRaises(RuntimeError) as caught,
        ):
            trainer.main(args, self.training)
        self.assertIs(caught.exception, primary)
        self.assertEqual(len(self.training.created), 1)
        self.assertEqual(self.training.created[0].reasons, [StopReason.FAILED])

        timed_out_close = ClosingTraining(close_error=TimeoutError("close timed out"))
        with (
            mock.patch.object(run_module, "gather", side_effect=primary),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "destroy_process_group") as destroy_pg,
            self.assertLogs(trainer.logger, "ERROR") as logs,
            self.assertRaises(RuntimeError) as caught2,
        ):
            trainer.main(flags(str(self.root / "run2"), 1), timed_out_close)
        self.assertIs(caught2.exception, primary)
        self.assertEqual(timed_out_close.created[0].reasons, [StopReason.FAILED])
        self.assertTrue(
            any("closing the algorithm failed too" in m for m in logs.output)
        )
        destroy_pg.assert_not_called()

    def test_runner_close_timeout_skips_destroy_process_group(self) -> None:
        timed_out_close = ClosingTraining(close_error=TimeoutError("close timed out"))
        with (
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "destroy_process_group") as destroy_pg,
            self.assertRaisesRegex(TimeoutError, "close timed out"),
        ):
            trainer.main(flags(self.log_dir, 1), timed_out_close)
        self.assertEqual(timed_out_close.created[0].reasons, [StopReason.NONE])
        destroy_pg.assert_not_called()

    def test_preemption_bounds_the_final_mirror_and_exits_for_requeue(self) -> None:
        release, finished = threading.Event(), threading.Event()

        @contextmanager
        def slow_sync() -> Iterator[None]:
            yield
            release.wait(5)
            finished.set()

        notice = self.root / "notice"
        notice.touch()
        self.training.final_sync_timeout_s = 0.05
        try:
            with (
                mock.patch.object(
                    self.training, "preemption_notice", return_value=str(notice)
                ),
                mock.patch.object(trainer, "synced", return_value=slow_sync()),
                self.assertLogs(trainer.logger, "WARNING") as logs,
                self.assertRaises(SystemExit) as stopped,
            ):
                trainer.main(
                    flags(self.log_dir, 2, "--sync_dir", str(self.root / "sync")),
                    self.training,
                )
            self.assertFalse(finished.is_set())
            self.assertIn("the final sync took over", " ".join(logs.output))
            self.assertEqual(stopped.exception.code, trainer.Preemption.EXIT_STATUS)
            self.assertEqual(self.training.created[0].reasons, [StopReason.PREEMPTED])
        finally:
            release.set()
        self.assertTrue(finished.wait(5))

    def test_preemption_bounds_mirror_even_when_sink_exit_fails(self) -> None:
        closed = []

        @contextmanager
        def mirror() -> Iterator[None]:
            try:
                yield
            finally:
                closed.append(threading.current_thread().name)

        @contextmanager
        def sink() -> Iterator[None]:
            yield
            raise OSError("sink flush failed")

        notice = self.root / "notice"
        notice.touch()
        self.training.final_sync_timeout_s = 2.5
        with (
            mock.patch.object(
                self.training, "preemption_notice", return_value=str(notice)
            ),
            mock.patch.object(self.training, "log_sink", return_value=sink()),
            mock.patch.object(trainer, "synced", return_value=mirror()),
            mock.patch.object(
                trainer, "call_bounded", wraps=trainer.call_bounded
            ) as bounded,
            self.assertRaisesRegex(OSError, "sink flush failed"),
        ):
            trainer.main(
                flags(self.log_dir, 2, "--sync_dir", str(self.root / "sync")),
                self.training,
            )
        bounded.assert_called_once_with(mock.ANY, 2.5, name="final_sync")
        self.assertEqual(closed, ["final_sync"])

    def test_preemption_bounds_mirror_when_policy_export_fails(self) -> None:
        notice = self.root / "notice"
        notice.touch()
        self.training.final_sync_timeout_s = 2.5
        closed = []

        @contextmanager
        def mirror() -> Iterator[None]:
            try:
                yield
            finally:
                closed.append(threading.current_thread().name)

        with (
            mock.patch.object(
                self.training, "preemption_notice", return_value=str(notice)
            ),
            mock.patch.object(trainer, "synced", return_value=mirror()),
            mock.patch.object(
                Runner, "_leave_policy", side_effect=OSError("export failed")
            ),
            mock.patch.object(
                trainer, "call_bounded", wraps=trainer.call_bounded
            ) as bounded,
            self.assertRaisesRegex(OSError, "export failed"),
        ):
            trainer.main(
                flags(self.log_dir, 2, "--sync_dir", str(self.root / "sync")),
                self.training,
            )
        self.assertEqual(self.training.created[0].reasons, [StopReason.FAILED])
        bounded.assert_called_once_with(mock.ANY, 2.5, name="final_sync")
        self.assertEqual(closed, ["final_sync"])

    def test_a_failed_final_sync_keeps_the_error_that_ended_a_preempted_run(
        self,
    ) -> None:
        @contextmanager
        def failing_sink() -> Iterator[None]:
            yield
            raise OSError("sink flush failed")

        def failing_sync(syncer: LocalSyncer) -> None:
            if threading.current_thread().name == "final_sync":
                raise OSError("mirror full")

        notice = self.root / "notice"
        notice.touch()
        for name, sink, export, error in (
            ("run", nullcontext(), OSError("export failed"), "export failed"),
            ("sink", failing_sink(), None, "sink flush failed"),
            ("sync", nullcontext(), None, "mirror full"),
        ):
            with (
                self.subTest(name),
                mock.patch.object(
                    self.training, "preemption_notice", return_value=str(notice)
                ),
                mock.patch.object(self.training, "log_sink", return_value=sink),
                mock.patch.object(LocalSyncer, "sync", failing_sync),
                mock.patch.object(Runner, "_leave_policy", side_effect=export),
                self.assertRaisesRegex(OSError, error),
            ):
                trainer.main(
                    flags(
                        str(self.root / name), 2, "--sync_dir", str(self.root / "sync")
                    ),
                    self.training,
                )

    def test_gather_error_does_not_mask_local_failure(self) -> None:
        error = RuntimeError("gather failed")
        with (
            sdl.Collector(asset(LAB), 1, seed=0) as collector,
            mock.patch(
                "superdex.learning.common.run.gather",
                side_effect=[[[2.0], [2.0]], error, error],
            ),
        ):
            alg = StubAlgorithm(EnvSpec.of(collector))
            runner = Runner("t", RunConfig(), collector, alg, 2, 2, self.log_dir, 0, 2)
            with self.assertRaises(OSError) as local, runner.agree("the run"):
                raise OSError("sink flush failed")
            self.assertIs(local.exception.__cause__, error)
            with self.assertRaises(RuntimeError) as remote, runner.agree("the run"):
                pass
            self.assertIs(remote.exception, error)

    def test_sink_entry_failure_stops_both_ranks_before_run(self) -> None:
        out = run_two_ranks(_run_failing_sink_rank, lambda *args: (*args, True))
        self.assertEqual(out[0], ("OSError: sink setup failed", 0))
        self.assertEqual(out[1], ("RuntimeError: run setup failed on rank(s) [0]", 0))

    def test_sink_failure_reaches_peer(self) -> None:
        out = run_two_ranks(_run_failing_sink_rank, lambda *args: (*args, False))
        self.assertEqual(out[0], ("OSError: sink flush failed", 1))
        self.assertEqual(out[1], ("RuntimeError: the run failed on rank(s) [0]", 1))

    def run_syncs(self, case: SyncCase) -> dict[int, Any]:
        return run_two_ranks(_run_sync_rank, lambda *args: (*args, case))

    def test_a_late_final_sync_requeues_every_rank_of_a_finished_run(self) -> None:
        requeue = trainer.Preemption.EXIT_STATUS
        for sync_s, expected in ((30, requeue), (0, "ok")):
            with self.subTest(sync_s=sync_s):
                case = SyncCase(sync_s=sync_s, final_sync_timeout_s=0.5, notices=(0, 1))
                out = self.run_syncs(case)
                self.assertEqual([out[r][0] for r in (0, 1)], [expected, expected])

    def test_peers_vote_only_after_rank_zeros_final_sync(self) -> None:
        # A vote cast earlier would time out when the sync outlasts --dist_timeout_s.
        for notices in ((), (0, 1)):
            with self.subTest(notices=notices):
                out = self.run_syncs(SyncCase(sync_s=2, notices=notices))
                self.assertEqual([out[r][0] for r in (0, 1)], ["ok", "ok"])
                self.assertTrue(out[1][2])

    def test_peers_do_not_wait_forever_for_a_hung_final_sync(self) -> None:
        # They then vote, and that collective's own timeout ends a hang.
        out = self.run_syncs(SyncCase(sync_s=8, peer_wait_s=1))
        self.assertEqual([out[r][0] for r in (0, 1)], ["ok", "ok"])
        self.assertFalse(out[1][2])

    def test_a_peers_preemption_bounds_the_sync_of_a_rank_that_fails(self) -> None:
        out = self.run_syncs(SyncCase(notices=(1,), export_fails=True))
        self.assertEqual(out[0][:2], ("OSError: export failed", ["final_sync"]))

    def test_a_finished_runs_resume_retries_its_final_sync(self) -> None:
        mirror = self.root / "mirror"
        args = flags(self.log_dir, 1, "--sync_dir", str(mirror))
        with mock.patch.object(trainer, "synced", return_value=nullcontext()):
            trainer.main(args, self.training)
        self.assertFalse(mirror.exists())
        trainer.main(args, self.training)
        self.assertTrue((mirror / "model_0.pt").exists())

        with (
            mock.patch.object(LocalSyncer, "sync", side_effect=OSError("mirror full")),
            self.assertRaisesRegex(OSError, "mirror full"),
        ):
            trainer.main(args, self.training)
        self.assertEqual(self.training.created[-1].reasons, [StopReason.FAILED])

    def test_a_finished_runs_sync_retry_decides_every_ranks_outcome(self) -> None:
        trainer.main(flags(self.log_dir, 1), self.training)
        for fails, expected in (
            (
                True,
                [
                    "OSError: mirror full",
                    "RuntimeError: the final sync failed on rank(s) [0]",
                ],
            ),
            (False, ["ok", "ok"]),
        ):
            with self.subTest(fails=fails):
                out = self.run_syncs(
                    SyncCase(sync_s=2, sync_fails=fails, log_dir=self.log_dir)
                )
                self.assertEqual([out[r][0] for r in (0, 1)], expected)
                self.assertTrue(out[1][2])
                self.assertEqual([len(out[r][1]) for r in (0, 1)], [1, 0])

    def test_a_ranks_own_collect_failure_exits_without_waiting_for_peers(self) -> None:
        out = run_two_ranks(_run_failing_collect_rank, lambda *args: args)
        self.assertEqual(out[1][0], "RuntimeError: collect failed")
        self.assertLess(out[1][1], 5.0, out)

    def test_store_init_failure_closes_the_learner(self) -> None:
        class FailingStore:
            def add(self, key: str, amount: int) -> int:
                raise RuntimeError("store add failed")

        for name, side_effect, pattern in (
            ("shared_store", RuntimeError("store unavailable"), "store unavailable"),
            ("store_add", [FailingStore()], "store add failed"),
        ):
            with self.subTest(name):
                with (
                    mock.patch.dict("os.environ", RANK="0", WORLD_SIZE="2"),
                    mock.patch.object(
                        self.training, "init_process_group", return_value={}
                    ),
                    mock.patch.object(
                        run_module, "gather", return_value=[[2.0], [2.0]]
                    ),
                    mock.patch.object(
                        trainer, "_shared_store", side_effect=side_effect
                    ),
                    self.assertRaisesRegex(RuntimeError, pattern),
                ):
                    trainer.main(
                        flags(str(self.root / name), 1, "--stop", "quota"),
                        self.training,
                    )
                self.assertEqual(self.training.created[-1].reasons, [StopReason.FAILED])

    def test_sigterm_during_normal_final_sync_bounds_it_and_exits_for_requeue(
        self,
    ) -> None:
        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        @contextmanager
        def slow_sync() -> Iterator[None]:
            yield
            entered.set()
            release.wait(5)
            finished.set()

        def send_sigterm() -> None:
            if entered.wait(5):
                os.kill(os.getpid(), signal.SIGTERM)

        self.training.final_sync_timeout_s = 0.05
        sender = threading.Thread(target=send_sigterm, daemon=True)
        sender.start()
        try:
            with (
                mock.patch.object(trainer, "synced", return_value=slow_sync()),
                self.assertLogs(trainer.logger, "WARNING") as logs,
                self.assertRaises(SystemExit) as stopped,
            ):
                trainer.main(
                    flags(self.log_dir, 1, "--sync_dir", str(self.root / "sync")),
                    self.training,
                )
            self.assertFalse(finished.is_set())
            self.assertIn("the final sync took over", " ".join(logs.output))
            self.assertEqual(stopped.exception.code, trainer.Preemption.EXIT_STATUS)
        finally:
            release.set()
            sender.join(timeout=5)
        self.assertTrue(finished.wait(5))

    def test_sigterm_during_normal_final_sync_completes_when_within_timeout(
        self,
    ) -> None:
        entered = threading.Event()
        signalled = threading.Event()
        finished = threading.Event()

        @contextmanager
        def quick_sync() -> Iterator[None]:
            yield
            entered.set()
            signalled.wait(5)
            finished.set()

        def send_sigterm() -> None:
            if entered.wait(5):
                os.kill(os.getpid(), signal.SIGTERM)
                signalled.set()

        self.training.final_sync_timeout_s = 2.0
        sender = threading.Thread(target=send_sigterm, daemon=True)
        sender.start()
        try:
            with mock.patch.object(trainer, "synced", return_value=quick_sync()):
                trainer.main(
                    flags(self.log_dir, 1, "--sync_dir", str(self.root / "sync")),
                    self.training,
                )
        finally:
            signalled.set()
            sender.join(timeout=5)
        self.assertTrue(finished.is_set())

    def test_normal_final_sync_error_propagates_inside_outer_except_block(
        self,
    ) -> None:
        for preempted in (False, True):
            with self.subTest(preempted=preempted):
                notice = self.root / f"notice_{preempted}"
                if preempted:
                    notice.touch()
                try:
                    raise RuntimeError("ambient outer error")
                except RuntimeError:
                    with (
                        mock.patch.object(
                            self.training,
                            "preemption_notice",
                            return_value=str(notice) if preempted else "",
                        ),
                        mock.patch.object(
                            LocalSyncer, "sync", side_effect=OSError("mirror full")
                        ),
                        self.assertRaisesRegex(OSError, "mirror full"),
                    ):
                        trainer.main(
                            flags(
                                str(self.root / f"outer_{preempted}"),
                                1,
                                "--sync_dir",
                                str(self.root / f"sync_{preempted}"),
                            ),
                            self.training,
                        )

    def test_process_group_sigterm_during_normal_final_sync_requeues_every_rank(
        self,
    ) -> None:
        self._assert_mid_sync_preemption_requeues_every_rank("sigterm")

    def test_peer_only_preemption_notice_during_normal_final_sync_requeues_every_rank(
        self,
    ) -> None:
        self._assert_mid_sync_preemption_requeues_every_rank("peer_notice")

    def test_completed_resume_installs_preemption_on_every_rank_before_mirror(
        self,
    ) -> None:
        completed = str(self.root / "completed_sigterm_order")
        trainer.main(flags(completed, 1), self.training)
        out = run_two_ranks(
            _run_completed_resume_preemption_order_rank,
            lambda *args: (*args, completed),
        )
        requeue = trainer.Preemption.EXIT_STATUS
        self.assertEqual([out[r][0] for r in (0, 1)], [requeue, requeue])
        self.assertTrue(out[0][1])

    def test_peer_preemption_during_recording_drain_does_not_abort_wait(self) -> None:
        requeue = trainer.Preemption.EXIT_STATUS
        for already_stopped, expected in (
            (False, ["ok", "ok"]),
            (True, [requeue, requeue]),
        ):
            with self.subTest(already_stopped=already_stopped):
                out = run_two_ranks(
                    _run_recording_drain_peer_preemption_rank,
                    lambda *args, already_stopped=already_stopped: (
                        *args,
                        already_stopped,
                    ),
                )
                self.assertEqual([out[r][0] for r in (0, 1)], expected)
                self.assertTrue(out[1][1])

    def _assert_mid_sync_preemption_requeues_every_rank(self, mode: str) -> None:
        completed = str(self.root / f"completed_{mode}")
        trainer.main(flags(completed, 1), self.training)
        requeue = trainer.Preemption.EXIT_STATUS
        for case, log_dir in (("normal", ""), ("completed_resume", completed)):
            with self.subTest(case=case):
                out = run_two_ranks(
                    _run_mid_sync_preemption_rank,
                    lambda *args, log_dir=log_dir: (*args, mode, log_dir),
                )
                self.assertEqual([out[r][0] for r in (0, 1)], [requeue, requeue])
                self.assertLess(max(out[r][1] for r in (0, 1)), 5.0, out)


def _run_sync_rank(
    rank: int, port: int, ready: Barrier, results: Queue, case: SyncCase
) -> None:
    """Train one iteration; report how it ended, the threads that ended its mirror, and whether
    that was before this rank's last vote."""
    threads: list[str] = []
    after_sync = False

    @contextmanager
    def sync() -> Iterator[None]:
        try:
            yield
        finally:
            threads.append(threading.current_thread().name)
            time.sleep(case.sync_s)
            store.set("test/synced", "1")
            if case.sync_fails:
                raise OSError("mirror full")

    ready.wait(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, 3, is_master=False)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    training = ClosingTraining()
    training.final_sync_timeout_s = case.final_sync_timeout_s

    def vote(values: list[float], world_size: int) -> list[list[float]]:
        nonlocal after_sync
        after_sync = store.check(["test/synced"])
        return gather(values, world_size)

    export = OSError("export failed") if case.export_fails and rank == 0 else None
    with (
        tempfile.TemporaryDirectory() as out,
        tempfile.NamedTemporaryFile() as notice,
        mock.patch.dict("os.environ", RANK=str(rank), WORLD_SIZE="2"),
        mock.patch.object(
            training,
            "preemption_notice",
            return_value=notice.name if rank in case.notices else "",
        ),
        mock.patch.object(trainer, "synced", return_value=sync()),
        mock.patch.object(Runner, "_leave_policy", side_effect=export),
        mock.patch.object(run_module, "gather", vote),
        mock.patch.object(trainer, "PEER_SYNC_WAIT_S", case.peer_wait_s),
    ):
        outcome: Any = "ok"
        args = flags(case.log_dir or out, 1, "--stop", "quota", "--sync_dir", "mirror")
        try:
            trainer.main(args, training)
        except SystemExit as stopped:
            outcome = stopped.code
        except Exception as exc:
            outcome = f"{type(exc).__name__}: {exc}"
        results.put((rank, (outcome, threads, after_sync)))


def _run_failing_collect_rank(
    rank: int, port: int, ready: Barrier, results: Queue
) -> None:
    ready.wait(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, 3, is_master=False)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    # As on GPUs, where NCCL runs the barrier and Gloo the votes: neither can end the other.
    barrier, barriers = dist.barrier, dist.new_group(backend="gloo")
    assert isinstance(barriers, dist.ProcessGroup)
    failed_at = time.monotonic()

    def finish(self: Runner, iteration: int, grid: Any) -> Any:
        nonlocal failed_at
        if rank == 1:
            failed_at = time.monotonic()
            raise RuntimeError("collect failed")
        return finish_window(self, iteration, grid)

    finish_window = Runner._finish_window
    with (
        tempfile.TemporaryDirectory() as out,
        mock.patch.dict("os.environ", RANK=str(rank), WORLD_SIZE="2"),
        mock.patch.object(Runner, "_finish_window", finish),
        mock.patch.object(dist, "barrier", lambda: barrier(group=barriers)),
    ):
        outcome = "ok"
        try:
            trainer.main(flags(out, 1, "--stop", "quota"), ClosingTraining())
        except Exception as exc:
            outcome = f"{type(exc).__name__}: {exc}"
        results.put((rank, (outcome, time.monotonic() - failed_at)))


def _run_failing_sink_rank(
    rank: int, port: int, ready: Barrier, results: Queue, fail_entry: bool
) -> None:
    @contextmanager
    def sink() -> Iterator[None]:
        if fail_entry:
            raise OSError("sink setup failed")
        yield
        raise OSError("sink flush failed")

    ready.wait(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, 3, is_master=False)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    training = ClosingTraining()
    with (
        tempfile.TemporaryDirectory() as out,
        mock.patch.dict("os.environ", RANK=str(rank), WORLD_SIZE="2"),
        mock.patch.object(training, "log_sink", return_value=sink()),
        mock.patch.object(Runner, "run", autospec=True, side_effect=Runner.run) as run,
    ):
        try:
            trainer.main(flags(out, 1, "--stop", "quota"), training)
        except Exception as exc:
            results.put((rank, (f"{type(exc).__name__}: {exc}", run.call_count)))
        else:
            results.put((rank, ("ok", run.call_count)))


def _trigger_mid_sync_preemption(
    store: dist.Store, rank: int, mode: str, notice_path: str, triggered_at: list[float]
) -> None:
    deadline = time.monotonic() + 10.0
    while not store.check(["test/in_sync", "test/peer_waiting"]):
        if time.monotonic() >= deadline:
            return
        time.sleep(0.02)
    triggered_at[0] = time.monotonic()
    if mode == "sigterm":
        os.kill(os.getpid(), signal.SIGTERM)
    elif mode == "peer_notice" and rank == 1:
        Path(notice_path).touch()


def _run_mid_sync_preemption_rank(
    rank: int,
    port: int,
    ready: Barrier,
    results: Queue,
    mode: str,
    log_dir: str = "",
) -> None:
    """Trigger preemption only after rank 0 enters its normal final sync and rank 1 is waiting
    in `_RankZeroFirst.__exit__`."""
    ready.wait(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, 3, is_master=False)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=10)
    )
    training = ClosingTraining()
    training.final_sync_timeout_s = 0.2
    release = threading.Event()
    triggered_at = [0.0]

    @contextmanager
    def slow_sync() -> Iterator[None]:
        try:
            yield
        finally:
            store.set("test/in_sync", "1")
            release.wait(8.0)

    original_exit = trainer._RankZeroFirst.__exit__

    def tracked_exit(self: trainer._RankZeroFirst, *exc: object) -> None:
        if rank == 1:
            store.set("test/peer_waiting", "1")
        original_exit(self, *exc)

    with tempfile.TemporaryDirectory() as out:
        notice_path = os.path.join(out, "preempt_notice")
        notice = notice_path if mode == "peer_notice" and rank == 1 else ""
        watcher = threading.Thread(
            target=_trigger_mid_sync_preemption,
            args=(store, rank, mode, notice_path, triggered_at),
            daemon=True,
        )
        watcher.start()
        try:
            with (
                mock.patch.dict("os.environ", RANK=str(rank), WORLD_SIZE="2"),
                mock.patch.object(training, "preemption_notice", return_value=notice),
                mock.patch.object(trainer, "synced", return_value=slow_sync()),
                mock.patch.object(trainer._RankZeroFirst, "__exit__", tracked_exit),
            ):
                outcome: Any = "ok"
                args = flags(
                    log_dir or out, 1, "--stop", "quota", "--sync_dir", "mirror"
                )
                try:
                    trainer.main(args, training)
                except SystemExit as stopped:
                    outcome = stopped.code
                except Exception as exc:
                    outcome = f"{type(exc).__name__}: {exc}"
                elapsed = time.monotonic() - triggered_at[0] if triggered_at[0] else 0.0
                results.put((rank, (outcome, elapsed)))
        finally:
            release.set()
            watcher.join(timeout=5)


def _trigger_on_store_keys(
    store: dist.Store,
    keys: list[str],
    action: Callable[[], None],
    timeout_s: float = 10.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    while not store.check(keys):
        if time.monotonic() >= deadline:
            return
        time.sleep(0.02)
    action()


def _run_completed_resume_preemption_order_rank(
    rank: int, port: int, ready: Barrier, results: Queue, log_dir: str
) -> None:
    """Delay rank 1's `load_saved` and send SIGTERM as soon as rank 0 enters mirror teardown."""
    ready.wait(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, 3, is_master=False)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=10)
    )
    training = ClosingTraining()
    training.final_sync_timeout_s = 0.2
    release = threading.Event()
    peer_ready_before_sync = False

    original_load = Runner.load_saved
    original_enter = trainer.Preemption.__enter__

    def slow_load(
        self: Runner,
        saved: Any,
        directory: str | None = None,
        *,
        eval_only: bool = False,
    ) -> int:
        if rank == 1:
            time.sleep(0.4)
        return original_load(self, saved, directory, eval_only=eval_only)

    def tracked_enter(self: trainer.Preemption) -> trainer.Preemption:
        result = original_enter(self)
        if rank == 1:
            store.set("test/rank1_preemption_ready", "1")
        return result

    @contextmanager
    def slow_sync() -> Iterator[None]:
        nonlocal peer_ready_before_sync
        try:
            yield
        finally:
            peer_ready_before_sync = store.check(["test/rank1_preemption_ready"])
            store.set("test/in_sync", "1")
            release.wait(8.0)

    watcher = threading.Thread(
        target=_trigger_on_store_keys,
        args=(store, ["test/in_sync"], lambda: os.kill(os.getpid(), signal.SIGTERM)),
        daemon=True,
    )
    watcher.start()
    try:
        with (
            mock.patch.dict("os.environ", RANK=str(rank), WORLD_SIZE="2"),
            mock.patch.object(Runner, "load_saved", slow_load),
            mock.patch.object(trainer.Preemption, "__enter__", tracked_enter),
            mock.patch.object(trainer, "synced", return_value=slow_sync()),
        ):
            outcome: Any = "ok"
            args = flags(log_dir, 1, "--stop", "quota", "--sync_dir", "mirror")
            try:
                trainer.main(args, training)
            except SystemExit as stopped:
                outcome = stopped.code
            except Exception as exc:
                outcome = f"{type(exc).__name__}: {exc}"
            results.put((rank, (outcome, peer_ready_before_sync)))
    finally:
        release.set()
        watcher.join(timeout=5)


def _run_recording_drain_peer_preemption_rank(
    rank: int,
    port: int,
    ready: Barrier,
    results: Queue,
    already_stopped: bool = False,
) -> None:
    """Trigger preemption before or during rank 0's recording drain without a mirror."""
    ready.wait(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, 3, is_master=False)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=10)
    )
    training = ClosingTraining()
    training.final_sync_timeout_s = 0.1
    after_recordings = False

    @contextmanager
    def slow_recordings(*args: Any, **kwargs: Any) -> Iterator[None]:
        try:
            yield
        finally:
            if rank == 0:
                store.set("test/draining_recordings", "1")
                time.sleep(0.8)
                store.set("test/recordings_done", "1")

    original_exit = trainer._RankZeroFirst.__exit__

    def tracked_exit(self: trainer._RankZeroFirst, *exc: object) -> None:
        if rank == 1:
            store.set("test/peer_waiting", "1")
        original_exit(self, *exc)

    def vote(values: list[float], world_size: int) -> list[list[float]]:
        nonlocal after_recordings
        after_recordings = store.check(["test/recordings_done"])
        return gather(values, world_size)

    with tempfile.TemporaryDirectory() as out:
        notice_path = os.path.join(out, "preempt_notice")
        notice = notice_path if rank == 1 else ""
        if already_stopped and rank == 1:
            Path(notice_path).touch()
        watcher = threading.Thread(
            target=_trigger_on_store_keys,
            args=(
                store,
                ["test/draining_recordings", "test/peer_waiting"],
                lambda: (
                    Path(notice_path).touch()
                    if rank == 1 and not already_stopped
                    else None
                ),
            ),
            daemon=True,
        )
        watcher.start()
        try:
            with (
                mock.patch.dict("os.environ", RANK=str(rank), WORLD_SIZE="2"),
                mock.patch.object(training, "preemption_notice", return_value=notice),
                mock.patch.object(trainer, "_recordings", slow_recordings),
                mock.patch.object(trainer._RankZeroFirst, "__exit__", tracked_exit),
                mock.patch.object(run_module, "gather", vote),
                mock.patch.object(trainer, "STOP_SYNC_SLACK_S", 0.1),
                mock.patch.object(trainer, "PEER_SYNC_WAIT_S", 10.0),
            ):
                outcome: Any = "ok"
                iterations = 2 if already_stopped else 1
                try:
                    trainer.main(flags(out, iterations, "--stop", "quota"), training)
                except SystemExit as stopped:
                    outcome = stopped.code
                except Exception as exc:
                    outcome = f"{type(exc).__name__}: {exc}"
                results.put((rank, (outcome, after_recordings)))
        finally:
            watcher.join(timeout=5)
