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
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from superdex.learning.common import record_worker
from superdex.learning.common.run import RunConfig

# Stand-ins for the tools: each appends its argv to ARGV_LOG and writes what the real one would.
RECORDER = """
import json, os, sys
open(os.environ["ARGV_LOG"], "a").write(json.dumps(sys.argv[1:]) + "\\n")
if os.environ.get("FAIL"):
    sys.exit(3)
out = sys.argv[sys.argv.index("--out") + 1]
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "episode_0.rrd"), "w").write("rrd")
"""
EXPORTER = """
import json, os, sys
open(os.environ["ARGV_LOG"], "a").write(json.dumps(sys.argv[1:]) + "\\n")
os.makedirs(sys.argv[sys.argv.index("--out") + 1], exist_ok=True)
"""
RENDERER = """
import json, os, sys
open(os.environ["ARGV_LOG"], "a").write(json.dumps(sys.argv[1:]) + "\\n")
out = sys.argv[sys.argv.index("--out") + 1]
stem = os.path.basename(sys.argv[2])[: -len(".rrd")]
open(os.path.join(out, stem + ".mp4"), "w").write("mp4")
json.dump({"video": {"files": {"mp4": stem + ".mp4"}}}, open(os.path.join(out, stem + ".video.json"), "w"))
"""


class RecordWorkerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.log = os.path.join(self.dir, "argv.jsonl")
        env = mock.patch.dict(os.environ, {"ARGV_LOG": self.log})
        env.start()
        self.addCleanup(env.stop)

    def tool(self, name: str, source: str) -> list[str]:
        path = os.path.join(self.dir, name + ".py")
        with open(path, "w") as f:
            f.write(source)
        return [sys.executable, path]

    def run_dir(self, *iterations: int) -> str:
        run = os.path.join(self.dir, "run")
        os.makedirs(run, exist_ok=True)
        for it in iterations:
            for ext in ("pt", "superdex_policy"):
                open(os.path.join(run, f"model_{it}.{ext}"), "w").close()
        return run

    def argvs(self) -> list[list[str]]:
        with open(self.log) as f:
            return [json.loads(line) for line in f]

    def test_checkpoints_are_whole_ones_ascending(self) -> None:
        run = self.run_dir(100, 20)
        open(os.path.join(run, "model_300.json"), "w").close()
        self.assertEqual(record_worker.checkpoints(run), [20, 100])
        self.assertEqual(record_worker.checkpoints(os.path.join(self.dir, "none")), [])

    def test_record_writes_recording_bundle_and_video(self) -> None:
        run = self.run_dir(5)
        job = record_worker.Job(
            log_dir=run,
            lab="lab.superdex_lab",
            recorder=self.tool("recorder", RECORDER),
            episodes=2,
            seconds=8.0,
            exporter=self.tool("exporter", EXPORTER),
            renderer=self.tool("renderer", RENDERER),
            revision="abc",
        )
        row = record_worker.record(job, 5)
        self.assertNotIn("error", row)
        out = os.path.join(run, "records", "5")
        self.assertEqual(row["recordings"], [os.path.join(out, "rec", "episode_0.rrd")])
        self.assertTrue(os.path.isdir(row["bundle"]))
        self.assertEqual(row["video"], os.path.join(out, "episode_0.mp4"))
        record, export, render = self.argvs()
        self.assertEqual(
            record[record.index("--policy") + 1],
            os.path.join(run, "model_5.superdex_policy"),
        )
        for flag, value in (
            ("--variant", "play"),
            ("--globals", "eval"),
            ("--episodes", "2"),
            ("--seconds", "8.0"),
            ("--revision", "abc"),
        ):
            self.assertEqual(record[record.index(flag) + 1], value)
        self.assertIn("--viz", record)
        self.assertEqual(export[-1], row["recordings"][0])
        self.assertEqual(render[:2], ["render", row["recordings"][0]])

    def test_failed_recording_is_a_row(self) -> None:
        run = self.run_dir(5)
        job = record_worker.Job(
            log_dir=run, lab="lab", recorder=self.tool("recorder", RECORDER)
        )
        with mock.patch.dict(os.environ, {"FAIL": "1"}):
            row = record_worker.record(job, 5)
        self.assertIn("CalledProcessError", row["error"])
        self.assertNotIn("recordings", row)

    def test_timed_out_tool_takes_its_children_with_it(self) -> None:
        pid_file = os.path.join(self.dir, "child.pid")
        tool = self.tool(
            "hang",
            "import subprocess, sys, time\n"
            f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({pid_file!r}, 'w').write(str(child.pid))\n"
            "time.sleep(60)\n",
        )
        with self.assertRaises(subprocess.TimeoutExpired):
            record_worker._run(tool, 2.0)
        with open(pid_file) as f:
            child = int(f.read())
        for _ in range(50):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            self.fail(f"the tool's child {child} outlived the tool")

    def test_run_records_only_the_newest_checkpoint(self) -> None:
        run = self.run_dir(10, 20, 30)
        job = record_worker.Job(
            log_dir=run, lab="lab", recorder=self.tool("recorder", RECORDER)
        )
        stop = threading.Event()
        stop.set()
        with mock.patch.object(os, "nice"), mock.patch.object(signal, "signal"):
            record_worker.run(job, stop)
        with open(os.path.join(run, record_worker.RESULTS)) as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual([(r["iteration"], r["skipped"]) for r in rows], [(30, 2)])

    def test_run_ends_when_the_trainer_is_gone(self) -> None:
        run = self.run_dir(10)
        job = record_worker.Job(
            log_dir=run, lab="lab", recorder=self.tool("recorder", RECORDER)
        )
        gone = mock.Mock()
        gone.is_alive.return_value = False
        with (
            mock.patch.object(os, "nice"),
            mock.patch.object(signal, "signal"),
            mock.patch("multiprocessing.parent_process", return_value=gone),
        ):
            record_worker.run(job, threading.Event())  # stop never set: returns anyway
        self.assertFalse(os.path.exists(self.log))

    def test_unexpected_error_in_a_recording_is_a_row(self) -> None:
        run = self.run_dir(5)
        job = record_worker.Job(log_dir=run, lab="lab", recorder=["unused"])
        with mock.patch.object(record_worker, "_record", side_effect=TypeError("bad")):
            row = record_worker.record(job, 5)
        self.assertTrue(row["error"].startswith("TypeError: bad"))

    def test_results_write_failure_does_not_end_the_worker(self) -> None:
        run = self.run_dir(10)
        os.makedirs(
            os.path.join(run, record_worker.RESULTS)
        )  # open(..., "a") fails on it
        job = record_worker.Job(
            log_dir=run, lab="lab", recorder=self.tool("recorder", RECORDER)
        )
        stop = threading.Event()
        stop.set()
        with mock.patch.object(os, "nice"), mock.patch.object(signal, "signal"):
            with self.assertLogs(record_worker.logger, "WARNING"):
                record_worker.run(job, stop)  # returns instead of raising
        self.assertEqual(len(self.argvs()), 1)

    def test_sigterm_handler_kills_the_group_without_waiting(self) -> None:
        tool = mock.Mock(pid=12345)
        with (
            mock.patch.object(record_worker, "_tool", tool),
            mock.patch.object(os, "killpg") as killpg,
        ):
            with self.assertRaises(SystemExit):
                record_worker._on_sigterm(signal.SIGTERM, None)
        killpg.assert_called_once_with(12345, signal.SIGKILL)
        tool.wait.assert_not_called()

    def test_interrupted_tool_takes_its_children_with_it(self) -> None:
        pid_file = os.path.join(self.dir, "child.pid")
        tool = self.tool(
            "hang",
            "import subprocess, sys, time\n"
            f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({pid_file!r}, 'w').write(str(child.pid))\n"
            "time.sleep(60)\n",
        )
        # The test runner may replace or ignore SIGINT's handler: use Python's default one here, so
        # the signal below raises KeyboardInterrupt in this (main) thread.
        self.assertIs(threading.current_thread(), threading.main_thread())
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        # A real SIGINT (interrupt_main only schedules the handler, which a select() blocked in C
        # would not run until it returns).
        timer = threading.Timer(
            2.0, signal.pthread_kill, (threading.main_thread().ident, signal.SIGINT)
        )
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(KeyboardInterrupt):
            record_worker._run(tool, 60.0)
        with open(pid_file) as f:
            child = int(f.read())
        for _ in range(50):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            self.fail(f"the tool's child {child} outlived the interrupted tool")

    def test_stop_reports_a_worker_that_ended_early(self) -> None:
        worker = record_worker.Worker.__new__(record_worker.Worker)
        worker._stop = mock.Mock()
        worker._process = mock.Mock(exitcode=1)
        worker._process.is_alive.return_value = False
        with self.assertLogs(record_worker.logger, "WARNING") as logs:
            worker.stop(0.0)
        self.assertIn("ended early (exit code 1)", logs.output[0])

    def test_missing_requested_tools_fail_naming_the_variable(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "PATH": self.dir,
                "SUPERDEX_RECORD_EPISODES": "",
                "SUPERDEX_REPLAY_EXPORT": "",
            },
        ):
            with self.assertRaisesRegex(FileNotFoundError, "SUPERDEX_RECORD_EPISODES"):
                record_worker.job_for(self.dir, "lab", 1, 1, 0.0, False, False)
        with mock.patch.dict(
            os.environ,
            {
                "PATH": self.dir,
                "SUPERDEX_RECORD_EPISODES": "rec --x",
                "SUPERDEX_REPLAY_EXPORT": "",
            },
        ):
            with self.assertRaisesRegex(FileNotFoundError, "SUPERDEX_REPLAY_EXPORT"):
                record_worker.job_for(self.dir, "lab", 3, 1, 0.0, True, False)
            job = record_worker.job_for(self.dir, "lab", 3, 1, 0.0, False, False)
        self.assertEqual(
            (job.recorder, job.every, job.exporter, job.renderer),
            (["rec", "--x"], 3, None, None),
        )
        with (
            mock.patch.dict(
                os.environ,
                {"PATH": self.dir, "SUPERDEX_RECORD_EPISODES": "rec", "RRD_VIDEO": ""},
            ),
            mock.patch.object(record_worker, "renderer_command", return_value=None),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "RRD_VIDEO"):
                record_worker.job_for(self.dir, "lab", 1, 1, 0.0, False, True)

    def test_run_config_refuses_bad_recording_options(self) -> None:
        self.assertEqual(RunConfig().record_every, 0)
        for bad in (
            {"record_every": -1},
            {"record_episodes": 0},
            {"record_seconds": -1.0},
        ):
            with self.assertRaises(ValueError):
                RunConfig(**bad)
