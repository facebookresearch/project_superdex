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
from superdex.learning.common.episodes import EpisodeLog, lab_failure_terminations
from superdex.learning.common.grid import Grid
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


class GridTest(unittest.TestCase):
    def test_cut_last_makes_a_streams_last_decision_its_final_successor(self) -> None:
        """A cut stream ends a decision earlier, its last decision invalid and its final
        successor; the other streams and the grid itself are unchanged."""
        g = grid()
        g.add(event(100, 0, [10.0, 11.0, 12.0, 13.0]))
        g.add(event(101, 5, [1.0, 2.0], TIME_LIMIT))
        g.add(event(103, 0, [20.0, 21.0, 22.0]))
        g.finish(3)
        cut = g.cut_last(np.array([True, False]))
        np.testing.assert_array_equal(cut.lengths, [2, 3])
        np.testing.assert_array_equal(cut.final_obs[:, 0], [12.0, 22.0])
        np.testing.assert_array_equal(cut.invalid[:, 0], [False, False, True])
        np.testing.assert_array_equal(g.lengths, [3, 3])
        np.testing.assert_array_equal(g.final_obs[:, 0], [13.0, 22.0])
        np.testing.assert_array_equal(g.invalid[:, 0], [False, False, False])

    def test_episode_stride_routes_records_to_their_local_slots(self) -> None:
        g = Grid(3, 8, OBS, 2, ACT, episode_stride=2)
        g.add(event(8, 0, [10.0, 11.0]))
        g.add(event(10, 0, [20.0, 21.0]))
        self.assertEqual([(p.stream, p.episode) for p in g.pieces], [(0, 8), (1, 10)])
        with self.assertRaisesRegex(ValueError, "not assigned to this rank"):
            g.add(event(9, 0, [30.0, 31.0]))

    def test_a_new_episode_can_start_partway_after_a_terminal_piece(self) -> None:
        g = grid(steps=2, envs=1)
        g.add(event(100, 1, [0.0, 1.0], TIME_LIMIT))
        g.add(event(101, 1, [2.0, 3.0], TIME_LIMIT))
        g.finish(2)
        np.testing.assert_array_equal(g.episode_step[:, 0], [1, 1])
        self.assertEqual([piece.episode for piece in g.pieces], [100, 101])

    def test_rejects_duplicate_and_unterminated_pieces(self) -> None:
        for previous_outcome, episode in ((TIME_LIMIT, 100), (RUNNING, 101)):
            with self.subTest(previous_outcome=previous_outcome, episode=episode):
                g = grid(steps=2, envs=1)
                g.add(event(100, 1, [0.0, 1.0], previous_outcome))
                with self.assertRaisesRegex(ValueError, "continued a piece"):
                    g.add(event(episode, 0, [2.0, 3.0], TIME_LIMIT))

    def test_streams_are_episode_residues_and_pieces_fill_in_order(self) -> None:
        g = grid()
        # Stream 1 continues episode 101 from the last window, ends it, and starts episode 103.
        g.add(event(101, 5, [1.0, 2.0], TIME_LIMIT))
        g.add(event(100, 0, [10.0, 11.0, 12.0, 13.0]))
        g.add(event(103, 0, [20.0, 21.0, 22.0]))
        g.finish(3)

        np.testing.assert_array_equal(g.obs[:, 1, 0], [1.0, 20.0, 21.0])
        np.testing.assert_array_equal(g.final_obs[:, 0], [13.0, 22.0])
        np.testing.assert_array_equal(g.episode_step[:, 1], [5, 0, 1])
        np.testing.assert_array_equal(g.done[:, 1], [True, False, False])
        np.testing.assert_array_equal(g.time_out[:, 1], [True, False, False])
        self.assertEqual(g.sim_s, 0.5 * 6)

    def test_critic_channel_and_failure_reasons(self) -> None:
        g = Grid(2, 100, OBS, 1, ACT, critic_dim=1)
        e = event(100, 0, [0.0, 1.0, 2.0], FAILURE)
        e["critic"] = np.array([[5.0], [6.0], [7.0]], np.float32)
        e["failure"] = "ee_ground_collision"
        g.add(e)
        g.finish(2)
        np.testing.assert_array_equal(g.critic[:, 0, 0], [5.0, 6.0])
        np.testing.assert_array_equal(g.final_critic[:, 0], [7.0])
        self.assertEqual(g.pieces[0].failure, "ee_ground_collision")

    def test_failure_is_terminal_and_nonfinite_is_invalid(self) -> None:
        g = grid(steps=2, envs=1)
        g.add(event(100, 0, [0.0, 1.0], FAILURE))
        nonfinite = event(101, 0, [0.0, 1.0], NONFINITE)
        nonfinite["transition_valid"][-1] = 0  # as the Collector writes it
        g.add(nonfinite)
        g.finish(2)
        np.testing.assert_array_equal(g.done[:, 0], [True, True])
        np.testing.assert_array_equal(g.time_out[:, 0], [False, False])
        np.testing.assert_array_equal(g.invalid[:, 0], [False, True])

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

    def test_an_end_on_the_last_allowed_decision_is_also_a_time_out(self) -> None:
        g = Grid(2, 100, OBS, 2, ACT, max_steps=7)
        g.add(event(100, 5, [0.0, 1.0, 2.0], FAILURE))
        g.add(event(101, 4, [0.0, 1.0, 2.0], FAILURE))
        g.finish(2)
        np.testing.assert_array_equal(g.done[:, 0], [False, True])
        np.testing.assert_array_equal(g.time_out[:, 0], [False, True])
        np.testing.assert_array_equal(g.time_out[:, 1], [False, False])

    def test_pieces_keep_their_episode_and_first_decision(self) -> None:
        g = grid()
        g.add(event(101, 5, [1.0, 2.0], TIME_LIMIT))
        g.add(event(100, 0, [0.0, 1.0]))
        self.assertEqual(
            [(p.episode, p.t0, p.stream, p.start) for p in g.pieces],
            [(101, 5, 1, 0), (100, 0, 0, 0)],
        )

    def test_refuses_a_continuation_after_a_live_piece(self) -> None:
        g = grid()
        g.add(event(100, 0, [0.0, 1.0]))
        with self.assertRaisesRegex(ValueError, "continued"):
            g.add(event(102, 0, [0.0, 1.0]))

    def test_finish_requires_every_stream_full(self) -> None:
        g = grid()
        g.add(event(100, 0, [0.0, 1.0, 2.0, 3.0]))
        with self.assertRaisesRegex(ValueError, r"streams \[1\]"):
            g.finish(3)

    def test_a_stopped_window_keeps_each_streams_decisions(self) -> None:
        g = grid(steps=4)
        g.add(event(100, 0, [0.0, 1.0, 2.0]))
        g.add(event(101, 0, [0.0, 1.0]))
        g.finish_ragged(3)
        self.assertEqual((g.steps, g.obs.shape, g.done.shape), (2, (2, 2, 2), (2, 2)))
        np.testing.assert_array_equal(g.lengths, [2, 1])
        np.testing.assert_array_equal(g.invalid[:, 1], [False, True])
        np.testing.assert_array_equal(g.final_obs[:, 0], [2.0, 1.0])
        short = grid(steps=4)
        short.add(event(100, 0, [0.0, 1.0, 2.0]))
        with self.assertRaisesRegex(ValueError, "2 decisions, not 3"):
            short.finish_ragged(3)

    def test_window_carries_its_terms_and_true_successors(self) -> None:
        g = Grid(3, 100, OBS, 1, ACT, terms=(2, 1, 1))

        def with_terms(e: dict, base: float) -> dict:
            k = e["steps"]
            terms = base + np.arange(2 * k, dtype=np.float32).reshape(k, 2)
            return {
                **e,
                "reward": terms.sum(axis=1),
                "reward_terms": terms,
                "metrics": np.full((k, 1), base, np.float32),
                "curriculum": np.array([base], np.float32),
            }

        # Episode 100 ends after two decisions; episode 101 starts in the window's last row.
        g.add(with_terms(event(100, 0, [1.0, 2.0, 3.0], FAILURE), 10.0))
        g.add(with_terms(event(101, 0, [5.0, 6.0]), 20.0))
        g.finish(3)

        np.testing.assert_array_equal(g.obs[:, 0, 0], [1.0, 2.0, 5.0])
        np.testing.assert_array_equal(g.reward[:, 0], [21.0, 25.0, 41.0])
        np.testing.assert_array_equal(g.term_rewards[1, 0], [12.0, 13.0])
        np.testing.assert_array_equal(g.metrics[:, 0, 0], [10.0, 10.0, 20.0])
        # Only the decision that ended an episode carries its contributions.
        np.testing.assert_array_equal(g.curriculum[:, 0, 0], [0.0, 10.0, 0.0])
        np.testing.assert_array_equal(g.done[:, 0], [False, True, False])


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

    def test_opt_in_adapter_fields_terminal_copy_cut_last_and_keep_copy(self) -> None:
        # terms=None skips term writes even when the event carries non-empty term arrays.
        g = Grid(
            7,
            100,
            OBS,
            envs=2,
            action_dim=ACT,
            critic_dim=0,
            terms=None,
            max_steps=2,
            store_policy_mean=True,
            store_driver=True,
            store_terminal=True,
            bootstrap_done_at_max_steps=False,
        )
        e0 = event(100, 0, [0.0, 1.0, 2.0], FAILURE)
        e0["reward_terms"] = np.ones((2, 13), np.float32)
        e0["metrics"] = np.ones((2, 4), np.float32)
        e0["curriculum"] = np.ones(3, np.float32)
        e0["policy_mean"] = np.array([[0.25], [0.5]], np.float32)
        e2 = event(102, 0, [10.0, 11.0], RUNNING)
        e1 = event(101, 0, [20.0, 21.0, 22.0, 23.0], TIME_LIMIT)
        g.add(e0)
        g.add(e2)
        g.add(e1)
        g.finish(3)

        # _keep(3) on an oversized grid (rounds < steps) copies slices to free the base buffer.
        self.assertIsNone(g.obs.base)
        g_near = Grid(5, 100, OBS, envs=2, action_dim=ACT, terms=None)
        g_near.add(e0)
        g_near.add(e2)
        g_near.add(e1)
        g_near.finish(3)
        self.assertIsNone(g_near.obs.base)
        self.assertFalse(g.ragged)
        self.assertTrue(g.taken.all())
        assert g.policy_mean is not None and g.driver is not None
        np.testing.assert_allclose(g.policy_mean[:2, 0], e0["policy_mean"])
        self.assertTrue((g.driver == DRIVER_POLICY).all())

        # bootstrap_done_at_max_steps=False keeps FAILURE at max_steps=2 terminal, not time_out.
        self.assertFalse(bool(g.time_out[1, 0]))
        self.assertTrue(bool(g.time_out[2, 1]))

        # terminal_obs is an owned 1D copy (never shares memory with event["observation"]).
        self.assertIn((1, 0), g.terminal_obs)
        self.assertFalse(np.shares_memory(g.terminal_obs[(1, 0)], e0["observation"]))
        np.testing.assert_array_equal(g.terminal_obs[(1, 0)], e0["observation"][-1])
        self.assertEqual(g.terminal_critic, {})

        # cut_last deep-copies and prunes cut terminal keys without mutating parent grid.
        cut = g.cut_last(np.array([False, True]))
        self.assertNotIn((2, 1), cut.terminal_obs)
        self.assertIn((2, 1), g.terminal_obs)

        # store_policy_mean=True and store_driver=True raise at finish() if omitted.
        g_missing = Grid(2, 100, OBS, 1, ACT, store_policy_mean=True)
        ev_no_mean = event(100, 0, [0.0, 1.0, 2.0], RUNNING)
        ev_no_mean["policy_mean"] = None
        g_missing.add(ev_no_mean)
        with self.assertRaisesRegex(ValueError, "policy_mean"):
            g_missing.finish(2)

        g_no_drv = Grid(2, 100, OBS, 1, ACT, store_driver=True)
        ev_no_drv = event(100, 0, [0.0, 1.0, 2.0], RUNNING)
        ev_no_drv.pop("driver")
        g_no_drv.add(ev_no_drv)
        with self.assertRaisesRegex(ValueError, "driver"):
            g_no_drv.finish(2)

        # Empty Window.from_episodes([]) preserves obs_dim/action_dim and optional columns.
        empty_w = Window.from_episodes(
            [], ["r"], [3], obs_dim=4, action_dim=2, include_policy_mean=True
        )
        self.assertEqual(empty_w.num_episodes, 0)
        self.assertEqual(empty_w.num_steps, 0)
        self.assertEqual(empty_w["obs.actor"].shape, (0, 4))
        self.assertEqual(empty_w["act.exec"].shape, (0, 2))
        self.assertEqual(empty_w["act.mean"].shape, (0, 2))
        self.assertEqual(empty_w["rec.r"].shape, (0, 3))

        # Piece.solver is retained even when terms=None; store_* properties are public.
        g_solver = Grid(
            3, 100, OBS, envs=1, action_dim=ACT, terms=None, store_terminal=True
        )
        self.assertFalse(g_solver.store_terms)
        self.assertTrue(g_solver.store_terminal)
        e_sol = event(100, 0, [0.0, 1.0, 2.0, 3.0], TIME_LIMIT)
        e_sol["solver"] = {"capped_steps": 2}
        g_solver.add(e_sol)
        g_solver.finish(3)
        self.assertEqual(g_solver.pieces[0].solver, {"capped_steps": 2})
