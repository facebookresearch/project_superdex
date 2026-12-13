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

"""Checks assets/release_recipes.json against superdex_lab/release_labs.txt."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _path(env: str, relative: str) -> Path:
    value = os.environ.get(env)
    return Path(value) if value else _HERE / relative


def _release_labs() -> set[str]:
    text = _path("SUPERDEX_RELEASE_LABS", "../release_labs.txt").read_text(
        encoding="utf-8"
    )
    labs = set()
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            labs.add(line.split()[0])
    return labs


def _recipes() -> dict[str, object]:
    path = _path("SUPERDEX_RELEASE_RECIPES", "../../assets/release_recipes.json")
    return json.loads(path.read_text(encoding="utf-8"))


class ReleaseRecipesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = _recipes()
        self.labs = self.doc["labs"]

    def test_format_version(self) -> None:
        self.assertEqual(self.doc["format_version"], 1)

    def test_every_key_is_a_release_lab(self) -> None:
        missing = sorted(set(self.labs) - _release_labs())
        self.assertEqual(missing, [], "keys not in release_labs.txt")

    def test_train_or_train_from(self) -> None:
        for key, entry in self.labs.items():
            with self.subTest(lab=key):
                self.assertEqual(("train" in entry) + ("train_from" in entry), 1)
                source = entry.get("train_from")
                if source is not None:
                    self.assertIn("train", self.labs.get(source, {}))

    def test_train_fields(self) -> None:
        for key, entry in self.labs.items():
            train = entry.get("train")
            if train is None:
                continue
            with self.subTest(lab=key):
                for field in ("lab", "learn", "hosts", "num_envs_per_rank", "threads"):
                    self.assertIn(field, train)
                self.assertIn(train["stop"], ("quota", "global_budget"))
                self.assertGreater(train["iterations"], 0)

    def test_read_fields(self) -> None:
        for key, entry in self.labs.items():
            read = entry["read"]
            with self.subTest(lab=key):
                self.assertRegex(read["checkpoint"], r"^model_\d+$")
                self.assertTrue(read["labs"])
                bar = read.get("bar")
                if bar and bar["machine_checkable"]:
                    self.assertTrue(bar["all_of"])
                    self.assertFalse(bar["extra_checks"])
