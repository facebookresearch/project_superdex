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
import pickle
import types
import unittest
from typing import cast
from unittest import mock

import numpy as np
from superdex.lab import DRIVER_POLICY, FAILURE, NONFINITE, RUNNING, SUCCESS, TIME_LIMIT
from superdex.lab.rollout.grid import Grid, Piece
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


def _bits(values: object, zeros: bool = False) -> bytes:
    """The bytes of `values` as float64, every NaN made the same: which NaN an operation on two NaNs
    returns depends on its operand order, and no log tells NaNs apart. With `zeros`, every zero
    too: which zero fmin returns of two depends on its order as well, and no log tells them apart
    (a summary's mean adds them to the same float)."""
    a = np.asarray(values, dtype=np.float64)
    a = np.where(np.isnan(a), np.nan, a)
    return (np.where(a == 0.0, 0.0, a) if zeros else a).tobytes()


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

    def test_add_gives_the_bits_of_one_piece_and_key_at_a_time(self) -> None:
        """`add` reduces the pieces of a length and the arrays of a dtype together, and adds the
        pieces that cover the whole window to their streams at once; its logs and live sums are
        those of `_add_pieces`, which reduces each piece's column alone (a NaN's sign bit aside,
        and a zero min's: see the next test)."""
        rng = np.random.default_rng(0)
        special = np.array([np.nan, np.inf, -np.inf, -0.0, 0.0])
        for envs in (1, 7):
            together = EpisodeLog(envs=envs, episode_length_s=2.0)
            alone = EpisodeLog(envs=envs, episode_length_s=2.0)
            for window, steps in enumerate((1, 5, 8, 9, 16, 37, 130, 260)):
                pieces = []
                for stream in range(envs):
                    start = 0
                    while start < steps:
                        whole = start == 0 and rng.random() < 0.5
                        n = steps if whole else int(rng.integers(1, steps - start + 1))
                        last = start + n == steps
                        outcome = (
                            RUNNING
                            if last and rng.random() < 0.5
                            else int(
                                rng.choice([SUCCESS, TIME_LIMIT, FAILURE, NONFINITE])
                            )
                        )
                        pieces.append(
                            Piece(
                                stream=stream,
                                start=start,
                                steps=n,
                                outcome=outcome,
                                failure=str(rng.choice(["", "block_dropped", "fell"])),
                                non_finite="state: hand"
                                if outcome == NONFINITE
                                else "",
                            )
                        )
                        start += n

                def values(
                    dtype: type, shape: tuple[int, int] = (steps, envs)
                ) -> np.ndarray:
                    v = rng.standard_normal(shape) * 10 ** rng.uniform(-3, 3, shape)
                    odd = rng.random(shape) < 0.05
                    v[odd] = rng.choice(special, int(odd.sum()))
                    return v.astype(dtype)

                terms = {"r": values(np.float32), "r64": values(np.float64)}
                metrics = {
                    "Metrics/mean": (values(np.float32), "mean"),
                    "Metrics/max": (values(np.float32), "max"),
                    "Metrics/min": (values(np.float64), "min"),
                    "Metrics/sum": (values(np.float32), "sum"),
                }
                if window >= 3:
                    metrics["Metrics/late"] = (values(np.float32), "last")
                if window == 5:
                    del metrics["Metrics/sum"]
                reward = values(np.float32)
                order = rng.permutation(len(pieces))
                window_grid = cast(
                    Grid,
                    types.SimpleNamespace(
                        pieces=[pieces[i] for i in order], steps=steps
                    ),
                )
                together.add(window_grid, terms, metrics, reward)
                with mock.patch(
                    "superdex.learning.common.episodes._piece_reductions",
                    return_value=None,
                ):
                    alone.add(window_grid, terms, metrics, reward)
                self.assertEqual(
                    _bits(together._table[:, 3], zeros=True),
                    _bits(alone._table[:, 3], zeros=True),
                )
                for mine, theirs in (
                    (together._table[:, :3], alone._table[:, :3]),
                    (together._total, alone._total),
                    (together._length, alone._length),
                    (list(together.summary().values()), list(alone.summary().values())),
                ):
                    self.assertEqual(_bits(mine), _bits(theirs))
                self.assertEqual(together._history.keys(), alone._history.keys())
                for key, history in together._history.items():
                    self.assertEqual(_bits(history), _bits(alone._history[key]), key)

    def test_add_logs_the_bits_of_one_piece_at_a_time_on_zeros_nans_and_infinities(
        self,
    ) -> None:
        """Windows of signed zeros, NaNs and infinities only, at the lengths where numpy's
        pairwise summation changes branch: `add` logs (`summary`) the same floats as
        `_add_pieces`, which reduces each piece's column alone. Its episodes' values are those
        floats too, but for the sign of a zero "min" (np.fmin.reduce of one column orders its
        comparisons unlike the elementwise fmin of a block) and of a NaN: a key's summary is the
        mean of its recent episodes, and adding a zero of either sign gives the same float."""
        rng = np.random.default_rng(1)
        envs = 5
        together = EpisodeLog(envs=envs, episode_length_s=1.0)
        alone = EpisodeLog(envs=envs, episode_length_s=1.0)
        choices = (
            np.array([-0.0, 0.0]),
            np.array([-0.0, 0.0, np.nan]),
            np.array([-0.0, np.inf, -np.inf]),
        )
        for steps in (1, 7, 8, 9, 127, 128, 129, 255, 256, 257):
            for values in choices:
                pieces = [
                    Piece(stream=s, start=0, steps=steps, outcome=SUCCESS)
                    for s in range(envs)
                ]

                def draw(
                    dtype: type, values: np.ndarray = values, steps: int = steps
                ) -> np.ndarray:
                    return rng.choice(values, (steps, envs)).astype(dtype)

                terms = {"r": draw(np.float32), "r64": draw(np.float64)}
                metrics = {
                    f"Metrics/{how}": (draw(np.float32), how)
                    for how in ("mean", "last", "max", "min", "sum")
                }
                grid = cast(Grid, types.SimpleNamespace(pieces=pieces, steps=steps))
                reward = draw(np.float32)
                together.add(grid, terms, metrics, reward)
                with mock.patch(
                    "superdex.learning.common.episodes._piece_reductions",
                    return_value=None,
                ):
                    alone.add(grid, terms, metrics, reward)
                ours, theirs = together.summary(), alone.summary()
                self.assertEqual(list(ours), list(theirs))
                self.assertEqual(
                    _bits(list(ours.values())), _bits(list(theirs.values()))
                )
                for key, history in together._history.items():
                    self.assertEqual(
                        _bits(history, zeros=key == "Metrics/min"),
                        _bits(alone._history[key], zeros=key == "Metrics/min"),
                        (key, steps),
                    )

    def test_a_copied_or_pickled_log_goes_on_like_the_original(self) -> None:
        """The live sums are kept once, in the table, so a deep copy or a pickle of a log taken
        mid-episode ends that episode with the same logs as the original: a reward of 1 in each
        of two windows logs 2."""
        ones = np.ones((1, 1), np.float32)
        terms = {"r": ones}
        metrics = {"Metrics/sum": (ones, "sum")}

        def window(outcome: int) -> Grid:
            piece = Piece(stream=0, start=0, steps=1, outcome=outcome)
            return cast(Grid, types.SimpleNamespace(pieces=[piece], steps=1))

        log = EpisodeLog(envs=1, episode_length_s=1.0)
        log.add(window(RUNNING), terms, metrics, ones)
        for other in (log, copy.deepcopy(log), pickle.loads(pickle.dumps(log))):
            other.add(window(SUCCESS), terms, metrics, ones)
            summary = other.summary()
            for key in ("Episode_Reward/r", "Metrics/sum", "Train/mean_reward"):
                self.assertEqual(summary[key], 2.0, key)

    def test_a_piece_of_no_steps_adds_nothing_but_can_end_its_episode(self) -> None:
        """A piece of no steps (the Collector delivers none) adds nothing to its stream, with or
        without keys and in either path, and its ending comes before the rest of the window:
        stream 0's first episode logs the first window only."""
        reward = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
        first = [Piece(stream=s, start=0, steps=2, outcome=RUNNING) for s in (0, 1)]
        second = [
            Piece(stream=0, start=0, steps=0, outcome=SUCCESS),
            Piece(stream=0, start=0, steps=2, outcome=RUNNING),
            Piece(stream=1, start=0, steps=2, outcome=TIME_LIMIT),
            Piece(stream=1, start=1, steps=0, outcome=RUNNING),
        ]
        for keys in (False, True):
            terms = {"r": reward} if keys else {}
            metrics = {"Metrics/max": (reward, "max")} if keys else {}

            def run(
                batched: bool,
                terms: dict[str, np.ndarray] = terms,
                metrics: dict[str, tuple[np.ndarray, str]] = metrics,
            ) -> EpisodeLog:
                log = EpisodeLog(envs=2, episode_length_s=1.0)
                for pieces, scale in ((first, 1), (second, 10)):
                    grid = cast(Grid, types.SimpleNamespace(pieces=pieces, steps=2))
                    window = (grid, terms, metrics, reward * np.float32(scale))
                    if batched:
                        log.add(*window)
                        continue
                    with mock.patch(
                        "superdex.learning.common.episodes._piece_reductions",
                        return_value=None,
                    ):
                        log.add(*window)
                return log

            together, alone = run(True), run(False)
            for log in (together, alone):
                self.assertEqual(list(log._history["Train/mean_reward"]), [4.0, 66.0])
                self.assertEqual(
                    list(log._history["Train/mean_episode_length"]), [2.0, 4.0]
                )
                self.assertEqual(list(log._total), [40.0, 0.0])
                self.assertEqual(list(log._length), [2, 0])
                if keys:
                    self.assertEqual(
                        list(log._history["Episode_Reward/r"]), [4.0, 12.0]
                    )
                    self.assertEqual(list(log._history["Metrics/max"]), [3.0, 4.0])
            self.assertEqual(_bits(together._table), _bits(alone._table))
            self.assertEqual(together._history.keys(), alone._history.keys())
