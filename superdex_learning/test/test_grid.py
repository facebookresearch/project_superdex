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
from superdex.lab import DRIVER_POLICY, FAILURE, NONFINITE, RUNNING, TIME_LIMIT
from superdex.lab.rollout.grid import Grid
from superdex.learning.common.episodes import EpisodeLog, lab_failure_terminations
from superdex.learning.common.records import Window
from superdex.learning.common.run import nonfinite_causes

OBS = [("o", 2)]
ACT = 1


def event(episode: int, t0: int, states: list[float], outcome: int = RUNNING) -> dict:
    """A record whose state rows are `states` (T+1 values), whose actions are the decision
    indices t0, t0+1, ... and whose env has no terms."""
    k = len(states) - 1
    rows = np.asarray(states, np.float32)[:, None]
    return {
        "kind": "record",
        "episode": episode,
        "t0": t0,
        "steps": k,
        "outcome": outcome,
        "observation": np.hstack([rows, -rows]),
        "record": np.hstack([rows, 10 * rows, 100 * rows]),
        "action": np.arange(t0, t0 + k, dtype=np.float32)[:, None],
        "policy_mean": np.zeros((k, ACT), np.float32),
        "driver": np.full(k, DRIVER_POLICY, np.uint8),
        "transition_valid": np.ones(k, np.uint8),
        "advanced_seconds": 0.5 * k,
        "reward": np.zeros(k, np.float32),
        "reward_terms": np.zeros((k, 0), np.float32),
        "metrics": np.zeros((k, 0), np.float32),
        "curriculum": np.zeros(0, np.float32),
    }


def grid(steps: int = 3, envs: int = 2) -> Grid:
    return Grid(steps, 100, OBS, envs, ACT, terms=(0, 0, 0))


class LearningGridTest(unittest.TestCase):
    def test_nonfinite_episodes_count_by_cause(self) -> None:
        g = grid(steps=1, envs=5)
        ends = [(NONFINITE, "state"), (NONFINITE, "action"), (NONFINITE, "state")]
        ends += [(NONFINITE, "bounds"), (FAILURE, "dropped")]
        for episode, (outcome, failure) in enumerate(ends, start=100):
            e = event(episode, 0, [0.0, 1.0], outcome)
            e["failure"] = failure
            g.add(e)
        g.finish(1)

        self.assertEqual(
            nonfinite_causes(g),
            {
                "train/nonfinite/action": 1.0,
                "train/nonfinite/targets": 0.0,
                "train/nonfinite/state": 2.0,
                "train/nonfinite/termination": 0.0,
                "train/nonfinite/bounds": 1.0,
            },
        )


class EpisodeLogTest(unittest.TestCase):
    def test_episode_logs_span_windows(self) -> None:
        log = EpisodeLog(envs=2, episode_length_s=2.0)
        # Window 1: stream 0 ends episode 100 after 3 decisions; stream 1's episode 101 runs on.
        first = grid()
        failed = event(100, 0, [0.0, 1.0, 2.0, 3.0], FAILURE)
        failed["failure"] = "block_dropped"
        first.add(failed)
        first.add(event(101, 0, [0.0, 1.0, 2.0, 3.0]))
        first.finish(3)
        ones = np.ones((3, 2), np.float32)
        log.add(
            first, {"r": ones}, {"Metrics/x": (first.obs[..., 0] + 1, "last")}, ones
        )
        # Window 2: stream 1 ends episode 101 after 2 more decisions; stream 0 starts 102.
        second = grid()
        second.add(event(101, 3, [3.0, 4.0, 5.0], TIME_LIMIT))
        second.add(event(102, 0, [0.0, 1.0, 2.0, 3.0]))
        second.add(event(103, 0, [0.0, 1.0]))
        second.finish(3)
        log.add(
            second,
            {"r": 2 * ones},
            {"Metrics/x": (second.obs[..., 0] + 1, "last")},
            2 * ones,
        )

        self.assertEqual(
            log.summary(),
            {
                # Episode 100: 3 x 1; episode 101: 3 x 1 + 2 x 2, both per 2 s of time limit.
                "Episode_Reward/r": (3.0 / 2 + 7.0 / 2) / 2,
                "Episode_Termination/block_dropped": 0.5,
                "Episode_Termination/time_out": 0.5,
                "Metrics/x": (3.0 + 5.0) / 2,
                "Train/mean_reward": (3.0 + 7.0) / 2,
                "Train/mean_episode_length": (3.0 + 5.0) / 2,
            },
        )

    def test_a_min_metric_logs_the_episodes_smallest_value(self) -> None:
        log = EpisodeLog(envs=2, episode_length_s=1.0)
        # Stream 0 ends episode 100 after 3 decisions; stream 1's episode 101 runs on.
        window = grid()
        window.add(event(100, 0, [0.0, 1.0, 2.0, 3.0], TIME_LIMIT))
        window.add(event(101, 0, [0.0, 1.0, 2.0, 3.0]))
        window.finish(3)
        clearance = np.array([[0.3, 9.0], [0.1, 9.0], [0.2, 9.0]], np.float32)
        zeros = np.zeros((3, 2), np.float32)
        log.add(window, {}, {"Metrics/clearance": (clearance, "min")}, zeros)

        self.assertAlmostEqual(log.summary()["Metrics/clearance"], 0.1, places=6)

    def test_a_min_metric_skips_each_nan_value_as_the_cpp_reduce_does(self) -> None:
        # Stream 0 ends episode 100 after 3 decisions; stream 1's episode 101 runs on. A NaN
        # between two values leaves the smaller of them; values that are all NaN log inf.
        for values, logged in (([0.3, np.nan, 0.2], 0.2), ([np.nan] * 3, np.inf)):
            with self.subTest(values=values):
                log = EpisodeLog(envs=2, episode_length_s=1.0)
                window = grid()
                window.add(event(100, 0, [0.0, 1.0, 2.0, 3.0], TIME_LIMIT))
                window.add(event(101, 0, [0.0, 1.0, 2.0, 3.0]))
                window.finish(3)
                clearance = np.array([[v, 9.0] for v in values], np.float32)
                zeros = np.zeros((3, 2), np.float32)
                log.add(window, {}, {"Metrics/clearance": (clearance, "min")}, zeros)

                self.assertAlmostEqual(
                    log.summary()["Metrics/clearance"], logged, places=6
                )

    def test_expected_terminations_log_from_the_first_ended_episode(self) -> None:
        """Expected terms read 0 until an episode ends there; every other log is unchanged."""
        logs = []
        for expected in ([], ["arm_fault", "block_dropped"]):
            log = EpisodeLog(envs=2, episode_length_s=2.0)
            log.expect(expected, {"arm_fault"} if expected else ())
            window = grid()
            window.add(event(100, 0, [0.0, 1.0], TIME_LIMIT))
            window.add(event(102, 0, [0.0, 1.0, 2.0]))
            window.add(event(101, 0, [0.0, 1.0, 2.0, 3.0]))
            window.finish(3)
            ones = np.ones((3, 2), np.float32)
            log.add(window, {"r": ones}, {}, ones)
            logs.append(log.summary())
        lazy, expected = logs
        self.assertNotIn("Episode_Termination/arm_fault", lazy)
        self.assertEqual(
            expected,
            {
                **lazy,
                "Episode_Termination/arm_fault": 0.0,
                "Episode_Termination/block_dropped": 0.0,
                "Episode_Fault/any": 0.0,
            },
        )

    def test_the_fault_share_counts_episodes_that_end_on_a_fault(self) -> None:
        log = EpisodeLog(envs=2, episode_length_s=2.0)
        ones = np.ones((3, 2), np.float32)
        first = grid()
        first.add(event(100, 0, [0.0, 1.0], TIME_LIMIT))
        first.add(event(102, 0, [0.0, 1.0, 2.0]))
        first.add(event(101, 0, [0.0, 1.0, 2.0, 3.0]))
        first.finish(3)
        log.add(first, {}, {}, ones)
        # Expected after an episode ended: that episode counts 0 for the new keys.
        log.expect(["fault", "block_dropped"], {"fault"})
        second = grid()
        failed = event(102, 2, [2.0, 3.0], FAILURE)
        failed["failure"] = "fault"
        second.add(failed)
        second.add(event(104, 0, [0.0, 1.0, 2.0]))
        second.add(event(101, 3, [3.0, 4.0, 5.0, 6.0]))
        second.finish(3)
        log.add(second, {}, {}, ones)

        summary = log.summary()
        self.assertEqual(summary["Episode_Fault/any"], 0.5)
        self.assertEqual(summary["Episode_Termination/fault"], 0.5)
        self.assertEqual(summary["Episode_Termination/block_dropped"], 0.0)

    def test_a_labs_failure_terminations_and_their_faults(self) -> None:
        lab = {
            "commands": [{"name": "goal", "kind": "pose_command"}],
            "terminations": [
                {"name": "dropped", "feature": "task.object_height"},
                {"name": "fault", "feature": "end_effector.fault"},
                {"name": "diff_ik_fault", "feature": "arm.filter.fault"},
                {"name": "right_fault", "feature": "right.arm.fault"},
                {"name": "wrong_move", "feature": "goal.fault"},
                {"name": "done", "feature": "task.goal_reached", "success": True},
                {"name": "ran_out", "feature": "plan.left", "timeOut": True},
            ],
        }
        self.assertEqual(
            lab_failure_terminations(lab),
            (
                ["dropped", "fault", "diff_ik_fault", "right_fault", "wrong_move"],
                frozenset({"fault", "diff_ik_fault", "right_fault"}),
            ),
        )

    def test_termination_terms_follow_failure_reasons(self) -> None:
        log = EpisodeLog(envs=2, episode_length_s=2.0)
        ones = np.ones((3, 2), np.float32)
        first = grid()
        first.add(event(100, 0, [0.0, 1.0], TIME_LIMIT))
        first.add(event(102, 0, [0.0, 1.0, 2.0]))
        first.add(event(101, 0, [0.0, 1.0, 2.0, 3.0]))
        first.finish(3)
        log.add(first, {}, {"Metrics/x": (first.obs[..., 0] + 1, "sum")}, ones)
        self.assertEqual(log.summary()["Metrics/x"], 1.0)
        second = grid()
        failed = event(102, 2, [2.0, 3.0], FAILURE)
        failed["failure"] = "ee_ground_collision"
        second.add(failed)
        second.add(event(104, 0, [0.0, 1.0, 2.0]))
        second.add(event(101, 3, [3.0, 4.0, 5.0, 6.0]))
        second.finish(3)
        log.add(second, {}, {}, ones)

        summary = log.summary()
        # The first episode timed out before any failure was seen: it counts 0 for that term.
        self.assertEqual(summary["Episode_Termination/time_out"], 0.5)
        self.assertEqual(summary["Episode_Termination/ee_ground_collision"], 0.5)
        self.assertEqual(summary["Train/mean_episode_length"], (1.0 + 3.0) / 2)

    def test_non_finite_endings_log_as_a_termination_and_say_what(self) -> None:
        log = EpisodeLog(envs=2, episode_length_s=2.0)
        ones = np.ones((3, 2), np.float32)
        window = grid()
        window.add(event(100, 0, [0.0, 1.0], TIME_LIMIT))
        window.add(event(102, 0, [0.0, 1.0, 2.0]))
        bad = event(101, 0, [0.0, 1.0, 2.0, 3.0], NONFINITE)
        bad["non_finite"] = "state: fr3_v2_dg5f_right joint fr3_joint4 velocity"
        window.add(bad)
        window.finish(3)

        log.add(window, {}, {}, ones)

        summary = log.summary()
        self.assertEqual(summary["Episode_Termination/time_out"], 0.5)
        self.assertEqual(summary["Episode_Termination/nan_guard"], 0.5)
        # The time-out ended before any non-finite ending was seen: it counts 0 for the source.
        self.assertEqual(summary["Episode_NonFinite/state"], 0.5)

    def test_a_non_finite_termination_feature_logs_its_source(self) -> None:
        log = EpisodeLog(envs=2, episode_length_s=2.0)
        window = grid()
        bad = event(100, 0, [0.0, 1.0], NONFINITE)
        bad["failure"] = "termination"
        window.add(bad)
        window.add(event(102, 0, [0.0, 1.0, 2.0]))
        window.add(event(101, 0, [0.0, 1.0, 2.0, 3.0]))
        window.finish(3)

        log.add(window, {}, {}, np.ones((3, 2), np.float32))

        self.assertEqual(log.summary()["Episode_NonFinite/termination"], 1.0)

    def test_ended_episodes_log_their_capped_newton_steps(self) -> None:
        log = EpisodeLog(envs=2, episode_length_s=2.0)
        window = grid()
        stats = {"capped_steps": 13, "severe_steps": 5, "max_capped_residual": 1430.0}
        capped = event(100, 0, [0.0, 1.0, 2.0, 3.0], TIME_LIMIT)
        capped["solver"] = stats
        clean = event(101, 0, [0.0, 1.0, 2.0, 3.0], TIME_LIMIT)
        clean["solver"] = {
            "capped_steps": 0,
            "severe_steps": 0,
            "max_capped_residual": 0.0,
        }
        window.add(capped)
        window.add(clean)
        window.finish(3)

        log.add(window, {}, {}, np.ones((3, 2), np.float32))

        summary = log.summary()
        self.assertEqual(summary["Solver/capped_steps"], 6.5)
        self.assertEqual(summary["Solver/severe_steps"], 2.5)
        self.assertEqual(summary["Solver/capped_episode"], 0.5)
        self.assertEqual(summary["Solver/severe_episode"], 0.5)
        self.assertEqual(summary["Solver/max_capped_residual"], 1430.0)
        self.assertEqual(summary["Solver/mean_max_capped_residual"], 715.0)

    def test_ended_episodes_log_their_capped_steps_by_residual_decade(self) -> None:
        log = EpisodeLog(envs=2, episode_length_s=2.0)
        window = grid()
        # ep220 base: [1e-1,1) 7, [1,10) 1, [10,100) 1, [100,1e3) 2, >=1e3 2.
        decades = [0, 0, 0, 0, 0, 0, 7, 1, 1, 2, 2]
        base = {"capped_steps": 13, "severe_steps": 5, "max_capped_residual": 1920.0}
        capped = event(100, 0, [0.0, 1.0, 2.0, 3.0], TIME_LIMIT)
        capped["solver"] = {
            **base,
            "capped_by_residual_decade": decades,
            "capped_residual_non_finite": 0,
        }
        clean = event(101, 0, [0.0, 1.0, 2.0, 3.0], TIME_LIMIT)
        clean["solver"] = {
            "capped_steps": 0,
            "severe_steps": 0,
            "max_capped_residual": 0.0,
            "capped_by_residual_decade": [0] * 11,
            "capped_residual_non_finite": 1,
        }
        window.add(capped)
        window.add(clean)
        window.finish(3)

        log.add(window, {}, {}, np.ones((3, 2), np.float32))

        summary = log.summary()
        self.assertEqual(summary["Solver/capped_residual/ge_0.1"], 3.5)
        self.assertEqual(summary["Solver/capped_residual/ge_1000"], 1.0)
        self.assertEqual(summary["Solver/capped_residual/lt_1e-06"], 0.0)
        self.assertEqual(summary["Solver/capped_residual/non_finite"], 0.5)
        self.assertEqual(
            len([k for k in summary if k.startswith("Solver/capped_residual/")]), 12
        )

    def test_empty_window_from_episodes_preserves_shapes(self) -> None:
        empty_w = Window.from_episodes(
            [], ["r"], [3], obs_dim=4, action_dim=2, include_policy_mean=True
        )
        self.assertEqual(empty_w.num_episodes, 0)
        self.assertEqual(empty_w.num_steps, 0)
        self.assertEqual(empty_w["obs.actor"].shape, (0, 4))
        self.assertEqual(empty_w["act.exec"].shape, (0, 2))
        self.assertEqual(empty_w["act.mean"].shape, (0, 2))
        self.assertEqual(empty_w["rec.r"].shape, (0, 3))
