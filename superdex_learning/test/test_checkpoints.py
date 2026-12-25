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

import contextlib
import json
import os
import tempfile
import unittest
from collections.abc import Iterator
from unittest import mock

from superdex.learning.common import checkpoints
from superdex.learning.common.checkpoints import (
    fetch,
    latest_checkpoint,
    LocalSyncer,
    LOG,
    restore,
    synced,
    trim_log,
)


def touch(path: str, text: str = "") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def checkpoint(directory: str, iteration: int) -> None:
    for suffix in ("json", "superdex_policy", "pt"):
        touch(os.path.join(directory, f"model_{iteration}.{suffix}"), str(iteration))


class FakeMirror:
    """A blob store at ``fake://<name>``: one local directory per name."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.calls: list[str] = []

    def _local(self, url: str) -> str:
        return os.path.join(self.root, url.removeprefix("fake://"))

    def restore(self, url: str, log_dir: str) -> str | None:
        self.calls.append("restore")
        return restore(self._local(url), log_dir)

    def fetch(self, url: str) -> str:
        self.calls.append("fetch")
        return fetch(self._local(url))

    @contextlib.contextmanager
    def synced(self, log_dir: str, url: str, interval_s: float) -> Iterator[None]:
        self.calls.append("synced")
        with LocalSyncer(log_dir, self._local(url), interval_s):
            yield


class CheckpointsTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.run_dir = os.path.join(self.root, "run")
        checkpoint(self.run_dir, 2)
        checkpoint(self.run_dir, 10)
        touch(os.path.join(self.run_dir, "model_11.pt.tmp"))
        rows = [json.dumps({"iteration": i}) + "\n" for i in range(12)]
        touch(os.path.join(self.run_dir, LOG), "".join(rows))

    def test_the_latest_whole_checkpoint(self) -> None:
        self.assertEqual(
            latest_checkpoint(self.run_dir), os.path.join(self.run_dir, "model_10.pt")
        )
        self.assertIsNone(latest_checkpoint(os.path.join(self.root, "missing")))

    def test_a_resume_trims_the_log_past_its_checkpoint(self) -> None:
        trim_log(self.run_dir, 10)
        with open(os.path.join(self.run_dir, LOG)) as f:
            self.assertEqual([json.loads(r)["iteration"] for r in f], list(range(11)))

    def test_a_mirror_restores_into_a_fresh_run_directory(self) -> None:
        fresh = os.path.join(self.root, "fresh")
        self.assertEqual(
            restore(self.run_dir, fresh), os.path.join(fresh, "model_10.pt")
        )
        self.assertEqual(
            sorted(os.listdir(fresh)),
            [LOG, "model_10.json", "model_10.pt", "model_10.superdex_policy"],
        )
        self.assertIsNone(restore(os.path.join(self.root, "empty"), fresh))

    def test_fetch_takes_a_file_or_a_run_directorys_latest(self) -> None:
        pt = os.path.join(self.run_dir, "model_2.pt")
        self.assertEqual(fetch(pt), pt)
        self.assertEqual(fetch(self.run_dir), os.path.join(self.run_dir, "model_10.pt"))
        with self.assertRaises(FileNotFoundError):
            fetch(os.path.join(self.root, "nothing"))

    def test_urls_of_a_mirror_plug_in_go_to_it(self) -> None:
        mirror = FakeMirror(self.root)
        mirrors = {"fake://": mirror}
        fresh = os.path.join(self.root, "fresh")
        self.assertEqual(
            restore("fake://run", fresh, mirrors), os.path.join(fresh, "model_10.pt")
        )
        self.assertEqual(
            fetch("fake://run", mirrors), os.path.join(self.run_dir, "model_10.pt")
        )
        with synced(fresh, "fake://copy", 60.0, mirrors):
            touch(os.path.join(fresh, "model_11.pt"))
        self.assertTrue(os.path.isfile(os.path.join(self.root, "copy", "model_11.pt")))
        self.assertEqual(mirror.calls, ["restore", "fetch", "synced"])
        # Without the plug-in, the URL is a local path.
        with self.assertRaises(FileNotFoundError):
            fetch("fake://run")

    def test_a_local_mirror_copies_on_exit_and_skips_partial_files(self) -> None:
        mirror = os.path.join(self.root, "mirror")
        with synced(self.run_dir, mirror, 60.0):
            pass
        self.assertIn("model_10.pt", os.listdir(mirror))
        self.assertNotIn("model_11.pt.tmp", os.listdir(mirror))

    def test_sync_copies_companions_and_replay_before_markers_in_iteration_order(
        self,
    ) -> None:
        touch(os.path.join(self.run_dir, "replay", "s0.pt"), "r0")
        touch(os.path.join(self.run_dir, "replay_segments", "seg_0.pt"), "seg0")
        mirror = os.path.join(self.root, "mirror_order")
        copied: list[str] = []
        real_copy = checkpoints.copy_file

        def record_copy(src: str, dst: str) -> None:
            copied.append(os.path.relpath(dst, mirror).replace(os.sep, "/"))
            real_copy(src, dst)

        with mock.patch.object(checkpoints, "copy_file", side_effect=record_copy):
            LocalSyncer(self.run_dir, mirror, 60.0).sync()

        self.assertEqual(copied[-2:], ["model_2.pt", "model_10.pt"])
        for prereq in (
            LOG,
            "model_2.json",
            "model_2.superdex_policy",
            "model_10.json",
            "model_10.superdex_policy",
            "replay/s0.pt",
            "replay_segments/seg_0.pt",
        ):
            self.assertIn(prereq, copied)
            self.assertLess(copied.index(prereq), copied.index("model_2.pt"))

    def test_sync_withholds_markers_when_companion_copy_fails_and_recovers(
        self,
    ) -> None:
        mirror = os.path.join(self.root, "mirror_fail")
        real_copy = checkpoints.copy_file
        fail_once = [True]

        def flaky_copy(src: str, dst: str) -> None:
            if fail_once[0] and src.endswith("model_10.json"):
                fail_once[0] = False
                raise OSError("transient mirror write error")
            real_copy(src, dst)

        syncer = LocalSyncer(self.run_dir, mirror, 60.0)
        with mock.patch.object(checkpoints, "copy_file", side_effect=flaky_copy):
            with self.assertRaises(OSError):
                syncer.sync()
        self.assertFalse(os.path.exists(os.path.join(mirror, "model_2.pt")))
        self.assertFalse(os.path.exists(os.path.join(mirror, "model_10.pt")))

        syncer.sync()
        self.assertTrue(os.path.isfile(os.path.join(mirror, "model_2.pt")))
        self.assertTrue(os.path.isfile(os.path.join(mirror, "model_10.pt")))

    def test_a_file_vanished_before_its_copy_withholds_markers_until_the_next_sync(
        self,
    ) -> None:
        vanished = touch(os.path.join(self.run_dir, "model_10.zz"), "gone")
        mirror = os.path.join(self.root, "mirror_vanished")
        real_copy = checkpoints.copy_file

        def delete_companion(src: str, dst: str) -> None:
            if os.path.exists(vanished):
                os.remove(vanished)
            real_copy(src, dst)

        syncer = LocalSyncer(self.run_dir, mirror, 60.0)
        with (
            mock.patch.object(checkpoints, "copy_file", side_effect=delete_companion),
            self.assertRaisesRegex(FileNotFoundError, "model_10.zz vanished"),
        ):
            syncer.sync()
        self.assertFalse(os.path.exists(os.path.join(mirror, "model_10.pt")))
        syncer.sync()
        self.assertTrue(os.path.isfile(os.path.join(mirror, "model_10.pt")))
