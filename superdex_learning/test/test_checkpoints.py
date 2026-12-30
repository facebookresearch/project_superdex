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
import contextlib
import json
import os
import tempfile
import unittest
from collections.abc import Iterator
from typing import Any
from unittest import mock

import torch
from superdex.learning.common import checkpoints
from superdex.learning.common.checkpoints import (
    fetch,
    is_partial_file,
    latest_checkpoint,
    LocalSyncer,
    LOG,
    REPLAY,
    replay_files,
    restore,
    synced,
    trim_log,
)
from superdex.learning.trainer import resume_checkpoint


def touch(path: str, text: str = "") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def checkpoint(directory: str, iteration: int) -> None:
    for suffix in ("json", "superdex_policy"):
        touch(os.path.join(directory, f"model_{iteration}.{suffix}"), str(iteration))
    save(directory, iteration)


def save(directory: str, iteration: int, locator: dict[str, Any] | None = None) -> None:
    infos = {} if locator is None else {"replay_locator": locator}
    path = os.path.join(directory, f"model_{iteration}.pt")
    torch.save({"iter": iteration, "infos": infos}, path)


class FakeMirror:
    """A blob store at ``fake://<name>``: one local directory per name."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.calls: list[str] = []

    def _local(self, url: str) -> str:
        return os.path.join(self.root, url.removeprefix("fake://"))

    def restore(
        self, url: str, log_dir: str, *, fetch_replay: bool = True
    ) -> str | None:
        self.calls.append("restore with replay" if fetch_replay else "restore")
        return restore(self._local(url), log_dir, fetch_replay=fetch_replay)

    def fetch(
        self, url: str, *, fetch_replay: bool = False, dest: str | None = None
    ) -> str:
        self.calls.append("fetch with replay" if fetch_replay else "fetch")
        local = self._local(url)
        if dest is None:
            return fetch(local, fetch_replay=fetch_replay)
        if os.path.isdir(local):
            ckpt = restore(local, dest, fetch_replay=fetch_replay)
            if ckpt is None:
                raise FileNotFoundError(f"no checkpoint in {url}")
            return ckpt
        out = os.path.join(dest, os.path.basename(local))
        checkpoints.copy_file(local, out)
        return out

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

    def test_a_restore_cut_short_leaves_no_checkpoint_for_the_retry(self) -> None:
        folder = "replay_segments/b"
        shards = [f"{folder}/{name}" for name in ("a.pt", "b.pt", "manifest.json")]
        for name in (*shards, REPLAY):
            touch(os.path.join(self.run_dir, name), name)
        names = [{"filename": "a.pt"}, {"filename": "b.pt"}]
        save(self.run_dir, 10, {"rel_path": folder, "shards": names})
        # Pure replay_files validation never creates directories on disk.
        probe = os.path.join(self.root, "pure_probe")
        os.mkdir(probe)
        self.assertEqual(
            replay_files(os.path.join(self.run_dir, "model_10.pt"), probe), shards
        )
        self.assertEqual(os.listdir(probe), [])

        others = [*shards, "model_10.json", "model_10.superdex_policy", REPLAY, LOG]
        real_copy = checkpoints.copy_file
        for failing in (*others, "model_10.pt"):
            fresh = os.path.join(self.root, "cut_" + failing.replace("/", "_"))
            whole = os.path.join(fresh, "model_10.pt")

            def cut_short(
                source: str, destination: str, failing: str = failing
            ) -> None:
                if source == os.path.join(self.run_dir, failing):
                    raise OSError("disk full")
                real_copy(source, destination)

            with self.subTest(failing):
                with (
                    mock.patch.object(checkpoints, "copy_file", cut_short),
                    self.assertRaisesRegex(OSError, "disk full"),
                ):
                    restore(self.run_dir, fresh)
                self.assertIsNone(latest_checkpoint(fresh))
                self.assertEqual(restore(self.run_dir, fresh), whole)
                for name in (*others, "model_10.pt"):
                    with (
                        open(os.path.join(self.run_dir, name), "rb") as source,
                        open(os.path.join(fresh, name), "rb") as copy,
                    ):
                        self.assertEqual(copy.read(), source.read(), name)

        os.remove(os.path.join(self.run_dir, shards[1]))
        fresh = os.path.join(self.root, "lost_shard")
        with self.assertRaisesRegex(FileNotFoundError, "b.pt"):
            restore(self.run_dir, fresh)
        self.assertIsNone(latest_checkpoint(fresh))
        # An evaluation reads no replay.
        fresh = os.path.join(self.root, "evaluation")
        self.assertIsNotNone(restore(self.run_dir, fresh, fetch_replay=False))
        self.assertFalse({REPLAY, "replay_segments"} & {*os.listdir(fresh)})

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
        self.assertEqual(mirror.calls, ["restore with replay", "fetch", "synced"])
        # Without the plug-in, the URL is a local path.
        with self.assertRaises(FileNotFoundError):
            fetch("fake://run")

    def test_only_a_training_resume_asks_a_mirror_for_the_replay(self) -> None:
        touch(os.path.join(self.run_dir, REPLAY))
        for flag, call in (("resume_from", "fetch"), ("sync_dir", "restore")):
            mirror = FakeMirror(self.root)
            for eval_only in (False, True):
                args = argparse.Namespace(
                    log_dir=os.path.join(self.root, f"fresh_{call}_{eval_only}"),
                    sync_dir="",
                    resume_from="",
                    eval_only=eval_only,
                )
                setattr(args, flag, "fake://run")
                checkpoint, _ = resume_checkpoint(
                    args, {"fake://": mirror}, args.log_dir
                )
                self.assertIsNotNone(checkpoint)
                if flag == "sync_dir":
                    copied = REPLAY in os.listdir(args.log_dir)
                    self.assertEqual(copied, not eval_only)
            self.assertEqual(mirror.calls, [f"{call} with replay", call])

    def test_a_local_mirror_copies_on_exit_and_skips_partial_files(self) -> None:
        touch(os.path.join(self.run_dir, "seg.pt.part.123.456"))
        touch(os.path.join(self.run_dir, "seg.pt.part.123.456.bak"))
        self.assertTrue(is_partial_file("seg.pt.part.123.456"))
        self.assertFalse(is_partial_file("seg.pt"))
        mirror = os.path.join(self.root, "mirror")
        with synced(self.run_dir, mirror, 60.0):
            pass
        entries = os.listdir(mirror)
        self.assertIn("model_10.pt", entries)
        self.assertFalse(
            {"model_11.pt.tmp", "seg.pt.part.123.456", "seg.pt.part.123.456.bak"}
            & {*entries}
        )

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

    def test_copy_file_unlinks_part_on_copy_or_replace_failure(self) -> None:
        src = touch(os.path.join(self.root, "src.bin"), "payload")
        dst = os.path.join(self.root, "out", "dst.bin")
        part = dst + ".part"

        def fail_mid_copy(_src: str, target: str) -> None:
            touch(target, "partial")
            raise OSError("disk full")

        with (
            mock.patch.object(checkpoints.shutil, "copy2", side_effect=fail_mid_copy),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            checkpoints.copy_file(src, dst)
        self.assertFalse(os.path.lexists(part))

        with (
            mock.patch.object(
                checkpoints.os, "replace", side_effect=OSError("rename failed")
            ),
            self.assertRaisesRegex(OSError, "rename failed"),
        ):
            checkpoints.copy_file(src, dst)
        self.assertFalse(os.path.lexists(part))

    def test_replay_files_and_restore_reject_source_shard_and_manifest_symlinks(
        self,
    ) -> None:
        secret = touch(os.path.join(self.root, "secret.txt"), "secret")
        for kind in ("shard", "manifest"):
            with self.subTest(kind=kind):
                mirror = os.path.join(self.root, f"mirror_link_{kind}")
                dest = os.path.join(self.root, f"dest_link_{kind}")
                os.makedirs(os.path.join(mirror, "shards"), exist_ok=True)
                shard_path = os.path.join(mirror, "shards", "seg_0.pt")
                manifest_path = os.path.join(mirror, "shards", "manifest.json")
                if kind == "shard":
                    os.symlink(secret, shard_path)
                    touch(manifest_path, "{}")
                else:
                    touch(shard_path, "data")
                    os.symlink(secret, manifest_path)
                ckpt = os.path.join(mirror, "model_0.pt")
                torch.save(
                    {
                        "iter": 0,
                        "infos": {
                            "replay_locator": {
                                "rel_path": "shards",
                                "shards": [{"filename": "seg_0.pt"}],
                            }
                        },
                    },
                    ckpt,
                )
                with self.assertRaisesRegex(ValueError, "unsafe replay locator"):
                    replay_files(ckpt, dest)
                with self.assertRaisesRegex(ValueError, "unsafe replay locator"):
                    restore(mirror, dest)
        dir_link = os.path.join(self.root, "link_dir")
        os.symlink(self.run_dir, dir_link)
        self.assertTrue(
            checkpoints.has_symlink(self.root, os.path.join(dir_link, "model_2.pt"))
        )
        self.assertFalse(
            checkpoints.has_symlink(self.root, os.path.join(self.run_dir, "model_2.pt"))
        )

    def test_companion_iteration(self) -> None:
        self.assertEqual(checkpoints.companion_iteration("model_12.json"), 12)
        self.assertEqual(checkpoints.companion_iteration("model_12.camera.pt"), 12)
        self.assertIsNone(checkpoints.companion_iteration("model_12.pt"))
        self.assertIsNone(checkpoints.companion_iteration("model_12."))
        self.assertIsNone(checkpoints.companion_iteration("log.jsonl"))

    def test_restore_withholds_marker_on_replay_copy_failure_and_recovers_on_retry(
        self,
    ) -> None:
        touch(os.path.join(self.run_dir, REPLAY), "replay-bytes")
        fresh = os.path.join(self.root, "retry_replay")
        real_copy = checkpoints.copy_file

        def flaky_copy(src: str, dst: str) -> None:
            if os.path.basename(dst) == REPLAY:
                raise OSError("injected replay copy error")
            real_copy(src, dst)

        with (
            mock.patch.object(checkpoints, "copy_file", side_effect=flaky_copy),
            self.assertRaisesRegex(OSError, "injected replay copy error"),
        ):
            restore(self.run_dir, fresh)

        self.assertIsNone(latest_checkpoint(fresh))
        self.assertFalse(os.path.exists(os.path.join(fresh, "model_10.pt")))

        self.assertEqual(
            restore(self.run_dir, fresh), os.path.join(fresh, "model_10.pt")
        )
        with open(os.path.join(fresh, REPLAY), encoding="utf-8") as f:
            self.assertEqual(f.read(), "replay-bytes")

    def test_restore_raises_when_marker_disappears_mid_restore(self) -> None:
        touch(os.path.join(self.run_dir, REPLAY), "replay-bytes")
        fresh = os.path.join(self.root, "pruned_marker")
        real_copy = checkpoints.copy_file

        def prune_on_replay(src: str, dst: str) -> None:
            real_copy(src, dst)
            if os.path.basename(dst) == REPLAY:
                os.unlink(os.path.join(self.run_dir, "model_10.pt"))

        with (
            mock.patch.object(checkpoints, "copy_file", side_effect=prune_on_replay),
            self.assertRaises(FileNotFoundError),
        ):
            restore(self.run_dir, fresh)
