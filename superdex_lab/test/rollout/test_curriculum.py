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

import unittest

import numpy as np
from superdex.lab.rollout.curriculum import CurriculumTracker


class _FakeCurriculumCollector:
    def __init__(self) -> None:
        self.curriculum_names = ["gravity", "logged_stat"]
        self.curriculum_globals = ["gravity_scale", ""]
        self.global_defaults = [0.25]
        self.pool_calls: list[tuple[list[float], list[float], int, int]] = []
        self.windows: list[tuple[int, int]] = []
        self.pushed_globals: list[dict[str, float]] = []

    def global_names(self) -> list[str]:
        return ["gravity_scale"]

    def pool_curricula(
        self,
        values: list[float],
        step_sums: list[float],
        common_step: int,
        envs: int,
        previous_common_step: int,
    ) -> list[float]:
        self.windows.append((previous_common_step, common_step))
        self.pool_calls.append((list(values), list(step_sums), common_step, envs))
        return [values[0] + 0.1, values[1] + 1.0]

    def set_globals(self, values: dict[str, float]) -> None:
        self.pushed_globals.append(dict(values))


class CurriculumTrackerTest(unittest.TestCase):
    def test_step_pools_pushes_only_declared_globals_and_roundtrips_state(self) -> None:
        collector = _FakeCurriculumCollector()
        tracker = CurriculumTracker(collector, total_envs=4)
        self.assertTrue(tracker.has_curricula)
        self.assertEqual(tracker.curriculum, {"gravity_scale": 0.25})

        sums = np.array([[0.0, 0.0], [1.0, 2.0]], dtype=np.float64)
        metrics = tracker.step(sums, decisions=8)
        self.assertEqual(tracker.common_step_counter, 2)
        self.assertEqual(
            collector.pool_calls,
            [([0.25, 0.0], [0.0, 0.0, 1.0, 2.0], 2, 4)],
        )
        # Logged-only keys stay local and are not pushed.
        self.assertEqual(collector.pushed_globals, [{"gravity_scale": 0.35}])
        self.assertAlmostEqual(metrics["Curriculum/gravity_scale"], 0.35)
        self.assertAlmostEqual(metrics["Curriculum/logged_stat"], 1.0)

        saved = tracker.state_dict()
        self.assertEqual(saved["common_step_counter"], 2)
        self.assertAlmostEqual(saved["curriculum"]["gravity_scale"], 0.35)

        collector2 = _FakeCurriculumCollector()
        restored = CurriculumTracker(collector2, total_envs=4)
        restored.load_state_dict(
            {
                "common_step_counter": 5,
                "curriculum": {"gravity_scale": 0.8, "old": 1.0},
            },
            push=True,
        )
        self.assertEqual(restored.common_step_counter, 5)
        self.assertEqual(collector2.pushed_globals, [{"gravity_scale": 0.8}])

        # Restored step counter must survive a later total_envs change.
        restored.step(sums, decisions=16, total_envs=16)
        self.assertEqual(restored.common_step_counter, 6)
        self.assertEqual(collector2.pool_calls[-1][2], 6)
        self.assertEqual(collector2.pool_calls[-1][3], 16)
        self.assertEqual(collector2.windows, [(5, 6)])

    def test_ragged_windows_use_the_cumulative_decision_clock(self) -> None:
        collector = _FakeCurriculumCollector()
        tracker = CurriculumTracker(collector, total_envs=4)
        sums = np.zeros((3, 2))
        sums[-1, 0] = 1.0

        # Runner advances before pooling. The sampler does both in step().
        tracker.advance(7)
        tracker.pool(sums)
        tracker.step(sums, decisions=9)

        self.assertEqual(collector.windows, [(0, 1), (1, 4)])
        self.assertEqual(collector.pool_calls[0][1], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    def test_reduce_sums_hook_and_atomic_rollback(self) -> None:
        collector = _FakeCurriculumCollector()
        tracker = CurriculumTracker(collector, total_envs=8)
        sums = np.array([[1.0, 0.5]], dtype=np.float64)
        tracker.step(
            sums,
            decisions=16,
            reduce_sums=lambda arr: arr * 2.0,
        )
        self.assertEqual(
            collector.pool_calls,
            [([0.25, 0.0], [2.0, 1.0], 2, 8)],
        )

        # Failed pool leaves clock unchanged.
        with self.assertRaises(ValueError):
            tracker.step(
                sums,
                decisions=16,
                total_envs=16,
                reduce_sums=lambda arr: np.zeros((1, 3), dtype=np.float64),
            )
        self.assertEqual(tracker.common_step_counter, 2)
        self.assertEqual(tracker.total_envs, 8)
