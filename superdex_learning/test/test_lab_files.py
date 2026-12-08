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
import tempfile
import unittest

from superdex.learning.lab_files import (
    copy_lab,
    find_up,
    lab_name,
    lab_path,
    pool_labs,
    read_lab,
    read_learn,
    write_run_lab,
)


def write(path: str, data: object) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(data if isinstance(data, str) else json.dumps(data))
    return path


class LabFilesTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.realpath(tmp.name)
        self.lab = write(
            os.path.join(self.root, "task", "a.superdex_lab"),
            {"base": "base/b.superdex_lab", "scene": "scene.json", "maxSteps": 7},
        )
        write(
            os.path.join(self.root, "task", "base", "b.superdex_lab"),
            {
                "task": "t.superdex_task",
                "maxSteps": 3,
                "slots": {"arm": {"controllerModel": "m"}},
            },
        )

    def test_labs_go_by_path_or_by_a_trainers_name(self) -> None:
        self.assertEqual(lab_path(self.lab), self.lab)
        self.assertEqual(lab_path("a", {"a": self.lab}), self.lab)
        with self.assertRaisesRegex(ValueError, "neither a .superdex_lab nor"):
            lab_path("a")
        with self.assertRaisesRegex(ValueError, r"nor one of \['b'\]"):
            lab_path("a", {"b": self.lab})

    def test_a_relative_path_is_found_up_from_the_working_directory(self) -> None:
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.makedirs(os.path.join(self.root, "deep", "er"))
        os.chdir(os.path.join(self.root, "deep", "er"))
        self.assertEqual(find_up("task/a.superdex_lab"), self.lab)
        with self.assertRaises(FileNotFoundError):
            find_up("task/missing.superdex_lab")

    def test_a_read_lab_merges_its_base_with_paths_absolute(self) -> None:
        lab = read_lab(self.lab)
        task = os.path.join(self.root, "task")
        self.assertEqual(lab["maxSteps"], 7)
        self.assertEqual(lab["directory"], task)
        self.assertEqual(lab["scene"], os.path.join(task, "scene.json"))
        self.assertEqual(lab["task"], os.path.join(task, "base", "t.superdex_task"))
        self.assertEqual(
            lab["slots"]["arm"]["controllerModel"], os.path.join(task, "m")
        )
        self.assertNotIn("base", lab)

    def test_a_pool_runs_from_its_written_copies(self) -> None:
        pool = write(
            os.path.join(self.root, "task", "p.superdex_labs"),
            "# one lab\n\na.superdex_lab\n",
        )
        self.assertEqual(pool_labs(pool), [self.lab])
        self.assertEqual(lab_name(pool), "p")
        out = os.path.join(self.root, "params")
        written = write_run_lab(pool, copy_lab, out)
        with open(written) as f:
            members = f.read().split()
        self.assertEqual(members, [os.path.join(out, "p", "a.superdex_lab")])
        with open(members[0]) as f:
            self.assertEqual(json.load(f), read_lab(self.lab))

    def test_a_learn_file_holds_an_object(self) -> None:
        good = write(os.path.join(self.root, "x.ppo.superdex_learn"), {"a": 1})
        bad = write(os.path.join(self.root, "y.ppo.superdex_learn"), [1])
        self.assertEqual(read_learn(good), {"a": 1})
        with self.assertRaisesRegex(ValueError, "JSON object"):
            read_learn(bad)
