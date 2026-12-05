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

"""The near-limit goal pool repeats the train goals by their joints' limit margin, never takes an
eval task, and refuses pools that do not fit together."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest

from superdex.lab.tools.near_limit_goals import encode_pool, fnv1a64, main, read_pool

LIMITS = [[-1.0, 1.0], [0.0, 4.0]]


def pose(i: int) -> list[float]:
    return [0.1 * i, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0]


def write(path: str, rows: list[list[float]], columns: int) -> str:
    data = b"".join(struct.pack(f"<{columns}f", *row) for row in rows)
    with open(path, "wb") as f:
        f.write(encode_pool({"seed": 1}, columns, data))
    return path


class NearLimitGoalsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # Source rows: joints, pose, scene contact, self collision, in workspace. The draws reach
        # both ends of each joint's range.
        self.joints = [
            [-0.95, 2.0],  # 0: near joint 0's lower limit (2.5% of its range)
            [0.0, 2.0],  # 1: far from both limits
            [0.0, 3.7],  # 2: near joint 1's upper limit (7.5%)
            [0.5, 1.0],  # 3: an eval goal
            [0.2, 2.5],  # 4: an eval start
            [-1.0, 0.0],  # 5: scene contact
            [1.0, 4.0],  # 6: out of the workspace
            [0.1, 1.5],  # 7: far
        ]
        flags = [[0, 0, 1]] * 5 + [[1, 0, 1], [0, 0, 0], [0, 0, 1]]
        source = [q + pose(i) + f for i, (q, f) in enumerate(zip(self.joints, flags))]
        self.train = [0, 1, 2, 7]
        self.source = write(self.path("source"), source, 12)
        self.goals = write(self.path("goals"), [pose(i) for i in self.train], 7)
        task = self.joints[4] + pose(3) + self.joints[3]
        self.tasks = write(self.path("tasks"), [task], 11)

    def path(self, name: str) -> str:
        return os.path.join(self.tmp.name, f"{name}.pose_pool")

    def run_tool(self, *extra: str, goals: str | None = None) -> str:
        out = self.path("out")
        main(
            [
                f"--source={self.source}",
                f"--goals={goals or self.goals}",
                f"--eval-tasks={self.tasks}",
                f"--limits={json.dumps(LIMITS)}",
                f"--out={out}",
                *extra,
            ]
        )
        return out

    def test_repeats_near_goals_and_records_the_draw_shares(self) -> None:
        pool = read_pool(
            self.run_tool("--within=0.1", "--near-copies=3", "--far-copies=1")
        )

        rows = [tuple(round(v, 6) for v in pool.row(i)) for i in range(pool.rows)]
        expected = [pose(0)] * 3 + [pose(1)] + [pose(2)] * 3 + [pose(7)]
        self.assertEqual(rows, [tuple(round(v, 6) for v in p) for p in expected])
        near = pool.header["nearLimit"]
        self.assertEqual(near["nearGoals"], 2)
        self.assertEqual(near["nearShareUniform"], 0.5)
        self.assertEqual(near["nearShareOfDraws"], 0.75)
        self.assertEqual(near["drawsFromNearGoalsAlone"], 0.5)
        self.assertEqual(near["evalRowsSkipped"], 2)
        self.assertEqual(near["goalsFnv1a64"], read_pool(self.goals).fnv1a64)
        self.assertEqual(pool.header["seed"], 1)

    def test_a_tighter_band_counts_fewer_goals(self) -> None:
        pool = read_pool(self.run_tool("--within=0.05"))

        self.assertEqual(pool.header["nearLimit"]["nearGoals"], 1)
        self.assertEqual(pool.rows, 3 + 2 * 3)

    def test_refuses_a_train_goal_missing_from_the_source(self) -> None:
        goals = write(self.path("bad_goals"), [pose(i) for i in (0, 1, 3, 7)], 7)

        with self.assertRaisesRegex(ValueError, "train goal|eval task"):
            self.run_tool(goals=goals)

    def test_refuses_limits_the_source_did_not_draw_from(self) -> None:
        with self.assertRaisesRegex(ValueError, "do not reach the limits"):
            main(
                [
                    f"--source={self.source}",
                    f"--goals={self.goals}",
                    f"--eval-tasks={self.tasks}",
                    "--limits=[[-2, 2], [0, 4]]",
                    f"--out={self.path('out')}",
                ]
            )

    def test_hashes_as_the_cpp_loader(self) -> None:
        # FNV-1a 64 of the empty string and of "a", the published test vectors.
        self.assertEqual(fnv1a64(b""), "cbf29ce484222325")
        self.assertEqual(fnv1a64(b"a"), "af63dc4c8601ec8c")
