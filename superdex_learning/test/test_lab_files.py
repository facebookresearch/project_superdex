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

import copy
import json
import os
import tempfile
import unittest
from unittest import mock

from superdex.lab.lab_schema import author_lab, flatten_lab, read_lab_file
from superdex.learning.lab_files import (
    copy_lab,
    find_up,
    lab_name,
    lab_path,
    pool_labs,
    read_lab,
    read_learn,
    success_source,
    write_lab_file,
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
        deep = os.path.join(self.root, "deep", "er")
        os.makedirs(deep)
        with mock.patch("os.getcwd", return_value=deep):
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

    def test_a_composed_labs_task_base_names_entries_of_its_shared_part(self) -> None:
        part = {"task": "t.superdex_task", "maxSteps": 5, "settleSteps": 3}
        part |= {"dr": [{"key": "k"}], "observations": [{"name": "a"}, {"name": "b"}]}
        part |= {
            "metrics": [{"name": "m"}, {"name": "m"}],
            "records": [{"feature": "f"}],
            "taskSpawnablePrefabs": [{"name": "cube", "path": "cube.superdex_prefab"}],
        }
        part_path = write(os.path.join(self.root, "part", "p.superdex_lab"), part)
        base = {"base": "../part/p.superdex_lab", "maxSteps": 7, "dr": ["k"]}
        base |= {"metrics": [], "records": [], "taskSpawnablePrefabs": ["cube"]}
        base["observations"] = ["b", {"name": "c"}, "a"]
        base_path = os.path.join(self.root, "task", "on_a_part.superdex_lab")
        write(base_path, base)
        own = {"base": "on_a_part.superdex_lab", "controlBase": "c.superdex_lab"}
        lab = write(os.path.join(self.root, "task", "composed.superdex_lab"), own)

        values = read_lab(lab)
        self.assertEqual([o["name"] for o in values["observations"]], ["b", "c", "a"])
        self.assertEqual((values["maxSteps"], values["settleSteps"]), (7, 3))
        self.assertEqual(values["dr"], part["dr"])
        self.assertEqual(
            (values["task"], values["taskSpawnablePrefabs"][0]["path"]),
            tuple(
                os.path.join(self.root, "part", f)
                for f in ("t.superdex_task", "cube.superdex_prefab")
            ),
        )

        for change, problem in (
            ({"observations": ["d"]}, "observations names 'd', which"),
            ({"metrics": ["m"]}, "has more than once"),
            ({"records": [""]}, "records names '', which"),
        ):
            write(base_path, {**base, **change})
            with self.assertRaisesRegex(ValueError, problem):
                read_lab(lab)
        del base["observations"]
        write(base_path, base)
        with self.assertRaisesRegex(ValueError, "needs its own observations"):
            read_lab(lab)
        write(part_path, {**part, "controlBase": "c.superdex_lab"})
        with self.assertRaisesRegex(ValueError, "names a base itself"):
            read_lab(lab)

    def test_success_comes_from_a_metric_a_success_end_or_task_criteria(self) -> None:
        task = write(os.path.join(self.root, "task", "base", "t.superdex_task"), {})
        ended = write(
            os.path.join(self.root, "task", "ended.superdex_lab"),
            {
                "base": "base/b.superdex_lab",
                "terminations": [{"name": "goal", "feature": "f", "success": True}],
            },
        )
        scored = write(
            os.path.join(self.root, "task", "scored.superdex_lab"),
            {"base": "base/b.superdex_lab", "successMetric": "lift/episode_success"},
        )
        self.assertEqual(
            [success_source(lab) for lab in (self.lab, ended, scored)],
            ["", "outcome", "metric"],
        )
        write(task, {"terminationCriteria": {"success": {"criteria": [{}]}}})
        self.assertEqual(success_source(self.lab), "outcome")
        native = write(
            os.path.join(self.root, "task", "native.superdex_lab"),
            {
                "scene": "scene.json",
                "physicsHz": 200,
                "episodeS": 10.0,
                "criteria": {"success": {"combinator": "All", "criteria": [{}]}},
            },
        )
        self.assertEqual(success_source(native), "outcome")
        native_empty = write(
            os.path.join(self.root, "task", "native_empty.superdex_lab"),
            {"scene": "scene.json", "physicsHz": 200, "episodeS": 10.0},
        )
        self.assertEqual(success_source(native_empty), "")

    def test_a_pool_succeeds_as_its_labs_do_or_by_outcome_when_they_differ(
        self,
    ) -> None:
        write(os.path.join(self.root, "task", "base", "t.superdex_task"), {})
        write(
            os.path.join(self.root, "task", "scored.superdex_lab"),
            {"base": "base/b.superdex_lab", "successMetric": "lift/episode_success"},
        )
        pools = {
            "same.superdex_labs": "scored.superdex_lab\nscored.superdex_lab\n",
            "none.superdex_labs": "a.superdex_lab\n",
            "mixed.superdex_labs": "a.superdex_lab\nscored.superdex_lab\n",
        }
        sources = {
            name: success_source(write(os.path.join(self.root, "task", name), text))
            for name, text in pools.items()
        }
        self.assertEqual(
            sources,
            {
                "same.superdex_labs": "metric",
                "none.superdex_labs": "",
                "mixed.superdex_labs": "outcome",
            },
        )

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
        self.assertEqual(members, [os.path.join(out, "p", "0", "a.superdex_lab")])
        with open(members[0]) as f:
            self.assertEqual(json.load(f), read_lab(self.lab))

    def test_a_pool_runs_from_a_relative_staging_directory(self) -> None:
        pool = write(
            os.path.relpath(os.path.join(self.root, "task", "p.superdex_labs")),
            "a.superdex_lab\n",
        )

        written = write_run_lab(
            pool,
            copy_lab,
            os.path.relpath(os.path.join(self.root, "run", "params", "labs", "0")),
        )

        self.assertEqual(
            [read_lab(member) for member in pool_labs(written)], [read_lab(self.lab)]
        )

    def test_a_pool_isolates_member_names_on_case_insensitive_filesystems(self) -> None:
        task = os.path.join(self.root, "task")
        names = [
            "left/Reach.superdex_lab",
            "right/reach.superdex_lab",
            "third/Reach.superdex_lab",
        ]
        for index, name in enumerate(names):
            write(os.path.join(task, name), {"seed": 100 + index})
        pool = write(
            os.path.join(task, "p.superdex_labs"), "\n".join([*names, names[0]])
        )
        paths = pool_labs(
            write_run_lab(pool, copy_lab, os.path.join(self.root, "params"))
        )
        self.assertEqual(len({path.casefold() for path in paths}), 4)
        self.assertEqual(
            [read_lab(path)["seed"] for path in paths], [100, 101, 102, 100]
        )

    def test_a_learn_file_holds_an_object(self) -> None:
        good = write(os.path.join(self.root, "x.ppo.superdex_learn"), {"a": 1})
        bad = write(os.path.join(self.root, "y.ppo.superdex_learn"), [1])
        self.assertEqual(read_learn(good), {"a": 1})
        with self.assertRaisesRegex(ValueError, "JSON object"):
            read_learn(bad)


class LabAuthoringTest(unittest.TestCase):
    def test_raw_flattening_and_authoring_do_not_resolve_paths_or_mutate(self) -> None:
        flat = {
            "scene": "../scene.superdex_scene",
            "base": "base.superdex_lab",
            "slots": {"right": {"bot": "robot"}},
            "actions": [],
            "episodeS": 4,
            "variants": {
                "eval": {
                    "physicsHz": 400,
                    "dropNoise": True,
                    "actuatorMode": "explicit",
                }
            },
        }
        original = copy.deepcopy(flat)
        authored = author_lab(flat)
        self.assertEqual(authored["embodiment"], {"slots": flat["slots"]})
        self.assertEqual(authored["control"], {"actions": []})
        self.assertEqual(authored["reset"], {"episodeS": 4})
        self.assertEqual(
            authored["variants"]["eval"],
            {
                "integration": {"physicsHz": 400},
                "outputs": {"dropNoise": True},
                "embodiment": {"actuatorMode": "explicit"},
            },
        )
        self.assertEqual(flatten_lab(authored), original)
        self.assertEqual(flat, original)
        with tempfile.TemporaryDirectory() as directory:
            path = write_lab_file(authored, directory, "a.superdex_lab")
            self.assertEqual(read_lab_file(path), original)

    def test_sections_flatten_before_whole_key_base_merging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = {
                "scene": "scene.superdex_scene",
                "task": "task.superdex_task",
                "control": {"controlHz": 50, "actions": [{"controller": "arm"}]},
                "embodiment": {
                    "slots": {"arm": {"bot": "robot"}},
                    "robots": "robots.superdex_robots",
                },
                "outputs": {
                    "observations": ["arm.joints"],
                    "measurements": {"arm": "old", "hand": "other"},
                },
                "reset": {"seed": 7, "poseClasses": {"old": {"posX": [1, 2]}}},
            }
            write_lab_file(base, directory, "base.superdex_lab")
            child = {
                "base": "../base.superdex_lab",
                "control": {"clipActions": 1},
                "outputs": {"observations": [], "measurements": {"arm": "new"}},
                "reset": {"poseClasses": {"new": {"posY": [3, 4]}}},
            }
            path = write_lab_file(
                child, os.path.join(directory, "child"), "a.superdex_lab"
            )
            values = read_lab(path)
            self.assertEqual(values["controlHz"], 50)
            self.assertEqual(values["actions"], [{"controller": "arm"}])
            self.assertEqual(values["observations"], [])
            self.assertEqual(values["measurements"], {"arm": "new"})
            self.assertEqual(values["poseClasses"], {"new": {"posY": [3, 4]}})
            self.assertEqual(values["seed"], 7)
            self.assertEqual(
                values["scene"], os.path.join(directory, "scene.superdex_scene")
            )
            self.assertEqual(
                values["robots"], os.path.join(directory, "robots.superdex_robots")
            )

    def test_flat_and_sectioned_files_mix_in_either_base_direction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for base_grouped, child_grouped in ((False, True), (True, False)):
                base = {"scene": "s", "task": "t", "controlHz": 50, "seed": 7}
                child = {"base": "base.superdex_lab", "clipActions": 1}
                write_lab_file(
                    author_lab(base) if base_grouped else base,
                    directory,
                    "base.superdex_lab",
                )
                path = write_lab_file(
                    author_lab(child) if child_grouped else child,
                    directory,
                    "child.superdex_lab",
                )
                values = read_lab(path)
                self.assertEqual(
                    (values["controlHz"], values["seed"], values["clipActions"]),
                    (50, 7, 1),
                )

    def test_sections_reject_wrong_owners_nonobjects_duplicates_and_unknowns(
        self,
    ) -> None:
        invalid = [
            {section: value}
            for section, value in (
                ("embodiment", []),
                ("control", None),
                ("integration", "bdf2"),
                ("reset", False),
                ("outputs", 1),
            )
        ] + [
            {"control": {"physicsHz": 200}},
            {"reset": {"scene": "s"}},
            {"outputs": {"observatons": []}},
            {"slot": {}},
            {"typo": 1},
            {"controlHz": 20, "control": {"controlHz": 20}},
            {"observations": [], "outputs": {"observations": []}},
            {"variants": {"eval": {"dropNoise": True, "outputs": {"dropNoise": True}}}},
            {"variants": {"eval": {"control": {"actions": []}}}},
            {"variants": {"eval": {"reset": {"dropNoise": True}}}},
            {"variants": {"eval": {"embodiment": []}}},
        ]
        for data in invalid:
            with self.subTest(data=data), self.assertRaises(ValueError):
                flatten_lab(data)

    def test_bad_base_section_cannot_be_hidden_by_child_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            write_lab_file(
                {"controlHz": 20, "control": {"controlHz": 20}},
                directory,
                "base.superdex_lab",
            )
            path = write_lab_file(
                {"base": "base.superdex_lab", "control": {"controlHz": 50}},
                directory,
                "child.superdex_lab",
            )
            with self.assertRaisesRegex(ValueError, "both flat"):
                read_lab(path)

    def test_duplicate_json_keys_are_refused_even_in_nested_sections(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "a.superdex_lab")
            with open(path, "w") as stream:
                stream.write('{"control": {"controlHz": 20, "controlHz": 20}}')
            with self.assertRaisesRegex(ValueError, "twice"):
                read_lab_file(path)
