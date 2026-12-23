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

import dataclasses
import os
import tempfile
import unittest
from collections import defaultdict, OrderedDict
from pathlib import Path
from typing import NamedTuple

import torch
from superdex.learning.common.storage import (
    atomic_write_stream,
    cpu_snapshot,
    fsync_dir,
    fsync_file,
    remove_part_quietly,
)


class _Pair(NamedTuple):
    left: torch.Tensor
    right: int


@dataclasses.dataclass(frozen=True)
class _Box:
    weight: torch.Tensor
    tag: str


class StoragePrimitivesTest(unittest.TestCase):
    def test_atomic_write_stream_commits_and_cleans_up_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "checkpoint.bin"
            atomic_write_stream(target, lambda f: (f.write(b"v1"), None)[1], mode=0o600)
            self.assertEqual(target.read_bytes(), b"v1")
            self.assertEqual(os.stat(target).st_mode & 0o777, 0o600)
            fsync_file(target)
            fsync_dir(tmp)

            def _fail(f: object) -> None:
                f.write(b"partial")  # type: ignore[attr-defined]
                raise RuntimeError("boom")

            with self.assertRaisesRegex(RuntimeError, "boom"):
                atomic_write_stream(target, _fail)
            self.assertEqual(target.read_bytes(), b"v1")
            self.assertEqual(list(Path(tmp).glob("*.part")), [])

            remove_part_quietly(Path(tmp) / "does_not_exist.part")
            nested = Path(tmp) / "a" / "b" / "nested.bin"
            with self.assertRaises(FileNotFoundError):
                atomic_write_stream(nested, lambda f: (f.write(b"v2"), None)[1])
            atomic_write_stream(
                nested, lambda f: (f.write(b"v2"), None)[1], create_dirs=True
            )
            self.assertEqual(nested.read_bytes(), b"v2")

    def test_cpu_snapshot_clones_tensors_and_nested_containers(self) -> None:
        t = torch.tensor([1.0, 2.0])
        src = {"w": t, "alias": t, "nested": [t, (t, {"scalar": 3})]}
        snap = cpu_snapshot(src)
        with torch.no_grad():
            t.mul_(10.0)
        self.assertEqual(snap["w"].device.type, "cpu")
        self.assertTrue(torch.equal(snap["w"], torch.tensor([1.0, 2.0])))
        self.assertIs(snap["w"], snap["alias"])
        self.assertIsInstance(snap["nested"][1], tuple)
        self.assertTrue(torch.equal(snap["nested"][0], torch.tensor([1.0, 2.0])))
        self.assertEqual(snap["nested"][1][1]["scalar"], 3)

    def test_cpu_snapshot_preserves_namedtuple_defaultdict_ordereddict_set_and_dataclass(
        self,
    ) -> None:
        t = torch.tensor([3.0, 4.0])
        dd: defaultdict[str, list[torch.Tensor]] = defaultdict(list)
        dd["a"].append(t)
        od = OrderedDict([("first", t), ("second", 2)])
        src = {
            "pair": _Pair(t, 7),
            "dd": dd,
            "od": od,
            "box": _Box(t, "ok"),
            "tags": frozenset({"x", "y"}),
        }
        snap = cpu_snapshot(src)
        with torch.no_grad():
            t.mul_(5.0)
        self.assertIsInstance(snap["pair"], _Pair)
        self.assertTrue(torch.equal(snap["pair"].left, torch.tensor([3.0, 4.0])))
        self.assertIsInstance(snap["dd"], defaultdict)
        self.assertIs(snap["dd"].default_factory, list)
        self.assertTrue(torch.equal(snap["dd"]["a"][0], torch.tensor([3.0, 4.0])))
        self.assertIsInstance(snap["od"], OrderedDict)
        self.assertEqual(list(snap["od"].keys()), ["first", "second"])
        self.assertIsInstance(snap["box"], _Box)
        self.assertTrue(torch.equal(snap["box"].weight, torch.tensor([3.0, 4.0])))
        self.assertEqual(snap["tags"], frozenset({"x", "y"}))
