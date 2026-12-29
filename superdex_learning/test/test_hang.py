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

import io
import logging
import signal
import sys
import tempfile
import time
import unittest
from unittest import mock

from superdex.learning import trainer
from superdex.learning.common import hang
from superdex.learning.common.run import _row


class HangWatchdogTest(unittest.TestCase):
    def test_a_stalled_phase_dumps_once_until_the_next_beat(self) -> None:
        with mock.patch.object(hang, "dump_stacks") as dump:
            with hang.HangWatchdog(0.1, rank=3) as watchdog:
                watchdog.beat("iteration 7's update")
                time.sleep(0.5)
                first = dump.call_count
                watchdog.beat("iteration 8's collect")
                time.sleep(0.5)

        self.assertEqual(first, 1)
        self.assertEqual(dump.call_count, 2)
        self.assertIn("rank 3", dump.call_args_list[0].args[0])
        self.assertIn("iteration 7's update", dump.call_args_list[0].args[0])
        self.assertIn("iteration 8's collect", dump.call_args_list[1].args[0])

    def test_zero_never_dumps(self) -> None:
        with mock.patch.object(hang, "dump_stacks") as dump:
            with hang.HangWatchdog(0.0) as watchdog:
                watchdog.beat("collect")
                time.sleep(0.2)

        dump.assert_not_called()


class DiagnosticsTest(unittest.TestCase):
    def test_a_dump_writes_every_threads_stack(self) -> None:
        with tempfile.TemporaryFile("w+") as err, mock.patch.object(sys, "stderr", err):
            with self.assertLogs(hang.logger, logging.ERROR) as logs:
                hang.dump_stacks("rank 0: stuck")
            err.seek(0)
            written = err.read()

        self.assertIn("rank 0: stuck", logs.output[0])
        self.assertIn("test_a_dump_writes_every_threads_stack", written)

    def test_every_log_line_names_its_rank(self) -> None:
        root = logging.getLogger()
        out = io.StringIO()
        handler = logging.StreamHandler(out)
        root.addHandler(handler)
        try:
            hang.tag_rank_logs(5, 8)
            logging.getLogger("superdex.learning.test").warning("collect done")
        finally:
            root.removeHandler(handler)

        self.assertIn("[rank 5/8] collect done", out.getvalue())

    def test_sigterm_requests_stop_without_logging_or_flushing(self) -> None:
        with (
            trainer.Preemption() as preemption,
            self.assertNoLogs(trainer.logger, logging.DEBUG),
            mock.patch.object(sys, "stdout") as stdout,
            mock.patch.object(sys, "stderr") as stderr,
        ):
            self.assertFalse(preemption.requested)
            signal.raise_signal(signal.SIGTERM)
            self.assertTrue(preemption.requested)

        self.assertEqual(stdout.mock_calls, [])
        self.assertEqual(stderr.mock_calls, [])


class StragglerTest(unittest.TestCase):
    def test_the_row_names_the_slowest_collect_and_its_ratio_to_the_median(
        self,
    ) -> None:
        ranks = [
            [1.0, 0.5, 2.0, 10, 1.0],
            [1.5, 0.5, 2.0, 10, 1.0],
            [4.5, 0.5, 5.0, 10, 1.0],
        ]

        row = _row(0, ranks, 0, {})

        self.assertEqual(row["straggler_rank"], 2)
        self.assertEqual(row["straggler_x"], 3.0)
        self.assertEqual(row["rank_collect_s"], [1.0, 1.5, 4.5])
