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

    def test_ragged_checkpoint_keeps_total_and_partial_step(self) -> None:
        sums = np.zeros((1, 2))
        original = CurriculumTracker(_FakeCurriculumCollector(), total_envs=8)
        original.step(sums, decisions=83)
        collector = _FakeCurriculumCollector()
        restored = CurriculumTracker(collector, total_envs=8)
        saved = original.state_dict()
        self.assertEqual(saved["decisions_since_base"], 3)
        restored.load_state_dict(saved)
        self.assertEqual(
            (restored.decisions_all, restored.common_step_counter), (83, 10)
        )
        for delta in (4, 1, 7, 1):
            restored.step(sums, decisions=delta)
            original.step(sums, decisions=delta)
            self.assertEqual(restored.state_dict(), original.state_dict())
        self.assertEqual(collector.windows, [(10, 10), (10, 11), (11, 11), (11, 12)])

    def test_checkpoint_after_resize_uses_current_width_for_the_remainder(self) -> None:
        sums = np.zeros((1, 2))
        tracker = CurriculumTracker(_FakeCurriculumCollector(), total_envs=8)
        tracker.step(sums, decisions=83)
        saved = tracker.state_dict()
        tracker.step(sums, decisions=2, total_envs=4)
        restored = CurriculumTracker(_FakeCurriculumCollector(), total_envs=8)
        restored.load_state_dict(saved, total_envs=4)
        restored.step(sums, decisions=2)
        self.assertEqual(restored.state_dict(), tracker.state_dict())
        restored.advance(2)
        self.assertEqual(
            (restored.decisions_all, restored.common_step_counter), (87, 11)
        )

    def test_legacy_clock_starts_at_a_whole_step(self) -> None:
        tracker = CurriculumTracker(_FakeCurriculumCollector(), total_envs=8)
        tracker.advance(7)
        tracker.load_state_dict({"common_step_counter": 10, "curriculum": {}})
        self.assertEqual(tracker.decisions_all, 80)
        tracker.advance(7)
        self.assertEqual(tracker.common_step_counter, 10)
        tracker.advance(1)
        self.assertEqual(tracker.common_step_counter, 11)

    def test_resume_between_advance_and_pool_keeps_previous_boundary(self) -> None:
        collector = _FakeCurriculumCollector()
        tracker = CurriculumTracker(collector, total_envs=8)
        sums = np.zeros((1, 2))
        tracker.step(sums, decisions=79)
        tracker.advance(4)
        tracker.load_state_dict(tracker.state_dict())
        tracker.pool(sums)
        self.assertEqual(collector.windows[-1], (9, 10))

    def test_invalid_clock_fields_rejected_without_mutating_state(self) -> None:
        tracker = CurriculumTracker(_FakeCurriculumCollector(), total_envs=8)
        tracker.advance(83)
        saved = tracker.state_dict()
        for key, value, exc in (
            ("decisions_since_base", 1.5, TypeError),
            ("decisions_since_base", True, TypeError),
            ("decisions_since_base", 8, ValueError),
            ("total_envs", 0, ValueError),
            ("last_pooled_step", -1, ValueError),
        ):
            with self.assertRaises(exc):
                tracker.load_state_dict({**saved, key: value}, total_envs=4)
            self.assertEqual(tracker.state_dict(), saved)

        for bad_envs, exc in (
            (True, TypeError),
            (1.5, TypeError),
            (0, ValueError),
            (-1, ValueError),
        ):
            with self.assertRaises(exc):
                tracker.load_state_dict(saved, total_envs=bad_envs)  # type: ignore[arg-type]
            self.assertEqual(tracker.state_dict(), saved)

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
