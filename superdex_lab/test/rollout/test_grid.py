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
from typing import Any

import numpy as np
from superdex.lab import (
    DRIVER_EXPERT,
    DRIVER_POLICY,
    DRIVER_SCRIPTED,
    FAILURE,
    NONFINITE,
    RUNNING,
    TIME_LIMIT,
)
from superdex.lab.rollout.grid import Grid, Piece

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


def _make_sample_grid_kwargs(
    *, critic_dim: int = 2, with_images: bool = False
) -> dict[str, Any]:
    obs = np.array(
        [
            [[1.0, -1.0], [10.0, -10.0]],
            [[2.0, -2.0], [20.0, -20.0]],
            [[5.0, -5.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    next_obs = np.array(
        [
            [[2.0, -2.0], [11.0, -11.0]],
            [[3.0, -3.0], [21.0, -21.0]],
            [[6.0, -6.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    action = np.array(
        [[[0.1], [0.2]], [[0.3], [0.4]], [[0.5], [0.0]]], dtype=np.float32
    )
    reward = np.array([[1.5, 2.5], [3.5, -0.5], [4.5, 0.0]], dtype=np.float32)
    outcome = np.array(
        [[RUNNING, TIME_LIMIT], [FAILURE, RUNNING], [RUNNING, RUNNING]], dtype=np.int64
    )
    episode_step = np.array([[4, 6], [5, 0], [0, 0]], dtype=np.int64)
    valid = np.array([[True, True], [True, True], [True, False]], dtype=bool)
    lengths = np.array([3, 2], dtype=np.int64)
    pieces = [
        Piece(
            stream=0,
            start=0,
            steps=2,
            outcome=FAILURE,
            failure="drop",
            episode=10,
            t0=4,
        ),
        Piece(stream=1, start=0, steps=1, outcome=TIME_LIMIT, episode=12, t0=6),
        Piece(stream=0, start=2, steps=1, outcome=RUNNING, episode=14, t0=0),
        Piece(stream=1, start=1, steps=1, outcome=RUNNING, episode=16, t0=0),
    ]
    channels: dict[str, np.ndarray] = {
        "driver": np.array(
            [
                [DRIVER_POLICY, DRIVER_EXPERT],
                [DRIVER_POLICY, DRIVER_SCRIPTED],
                [DRIVER_POLICY, DRIVER_POLICY],
            ],
            dtype=np.uint8,
        ),
        "policy_mean": action + np.float32(0.25),
    }
    finals: dict[str, np.ndarray] = {
        "obs": np.array([[6.0, -6.0], [21.0, -21.0]], dtype=np.float32),
    }
    if critic_dim:
        critic = np.arange(3 * 2 * critic_dim, dtype=np.float32).reshape(
            3, 2, critic_dim
        )
        next_critic = critic.copy() + 100.0
        next_critic[0, 0] = critic[1, 0]
        channels["critic"] = critic
        channels["next_critic"] = next_critic
    if with_images:
        ego = np.arange(3 * 2 * 3 * 2 * 2, dtype=np.uint8).reshape(3, 2, 3, 2, 2)
        next_ego = (ego.astype(np.int32) + 50).astype(np.uint8)
        next_ego[0, 0] = ego[1, 0]
        channels["image.ego"] = ego
        channels["next_image.ego"] = next_ego
        finals["image.ego"] = np.stack([next_ego[2, 0], next_ego[1, 1]], axis=0)
    return {
        "obs": obs,
        "next_obs": next_obs,
        "action": action,
        "reward": reward,
        "outcome": outcome,
        "episode_step": episode_step,
        "valid": valid,
        "lengths": lengths,
        "pieces": pieces,
        "channels": channels,
        "finals": finals,
        "first_episode": 10,
        "episode_stride": 2,
        "max_steps": 7,
        "store_terminal": True,
        "sim_s": 2.5,
        "policy_version": 7,
    }


def _grid_terminals(g: Grid) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    out: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for k, obs_v in g.terminal_obs.items():
        entry = {"obs": obs_v}
        if g.critic_dim:
            entry["critic"] = g.terminal_critic[k]
        out[k] = entry
    return out


class GridFromArraysTest(unittest.TestCase):
    def test_from_arrays_matches_event_built_grid_and_passes_extra_channels(
        self,
    ) -> None:
        ref = Grid(
            5,
            10,
            OBS,
            envs=2,
            action_dim=ACT,
            critic_dim=2,
            terms=(2, 1, 1),
            max_steps=7,
            store_policy_mean=True,
            store_driver=True,
            store_terminal=True,
            bootstrap_done_at_max_steps=True,
            episode_stride=2,
        )
        e0 = event(10, 4, [1.0, 2.0, 3.0], NONFINITE)
        e0["critic"] = np.array(
            [[10.0, 11.0], [12.0, 13.0], [np.nan, 15.0]], np.float32
        )
        e0["observation"][-1, 0] = np.inf
        e0["transition_valid"][-1] = 0
        e0["reward"] = np.array([1.25, -0.75], np.float32)
        e0["reward_terms"] = np.array([[1.0, 0.25], [-0.5, -0.25]], np.float32)
        e0["metrics"] = np.array([[0.3], [0.4]], np.float32)
        e0["curriculum"] = np.array([0.8], np.float32)
        e0["driver"] = np.array([DRIVER_POLICY, DRIVER_EXPERT], np.uint8)
        e0["policy_mean"] = np.array([[0.1], [0.2]], np.float32)
        e0["failure"] = "state"
        e0["non_finite"] = "state: joint0"
        e0["solver"] = {"capped_steps": 1}

        e1 = event(12, 6, [10.0, 11.0], FAILURE)
        e1["critic"] = np.array([[20.0, 21.0], [22.0, 23.0]], np.float32)
        e1["reward"] = np.array([2.0], np.float32)
        e1["reward_terms"] = np.array([[1.5, 0.5]], np.float32)
        e1["metrics"] = np.array([[0.9]], np.float32)
        e1["curriculum"] = np.array([0.2], np.float32)
        e1["driver"] = np.array([DRIVER_SCRIPTED], np.uint8)
        e1["policy_mean"] = np.array([[0.5]], np.float32)
        e1["failure"] = "dropped"

        e2 = event(14, 0, [5.0, 6.0], RUNNING)
        e2["critic"] = np.array([[30.0, 31.0], [32.0, 33.0]], np.float32)
        e2["reward"] = np.array([3.0], np.float32)
        e2["reward_terms"] = np.array([[2.0, 1.0]], np.float32)
        e2["metrics"] = np.array([[0.7]], np.float32)
        e2["curriculum"] = np.array([0.0], np.float32)
        e2["policy_mean"] = np.array([[0.9]], np.float32)

        for ev in (e0, e1, e2):
            ref.add(ev)
        ref.finish_ragged(4)
        ref.policy_version = 9
        noise_scale = np.full((ref.steps, ref.envs, 1), 0.25, np.float32)
        noise_scale[1, 0, 0] = np.nan  # NONFINITE row (taken=True, valid=False) allowed

        assert ref.policy_mean is not None and ref.driver is not None
        rebuilt = Grid.from_arrays(
            ref.obs,
            ref.next_obs,
            ref.action,
            ref.reward,
            ref.outcome,
            ref.episode_step,
            ref.valid,
            ref.lengths,
            ref.pieces,
            channels={
                "critic": ref.critic,
                "next_critic": ref.next_critic,
                "policy_mean": ref.policy_mean,
                "driver": ref.driver,
                "term_rewards": ref.term_rewards,
                "metrics": ref.metrics,
                "curriculum": ref.curriculum,
                "noise_scale": noise_scale,
            },
            finals={"obs": ref.final_obs, "critic": ref.final_critic},
            terminals=_grid_terminals(ref),
            first_episode=ref.first_episode,
            episode_stride=ref.episode_stride,
            max_steps=ref.max_steps,
            store_terminal=True,
            sim_s=ref.sim_s,
            policy_version=ref.policy_version,
            ragged=ref.ragged,
        )
        self.assertIsInstance(rebuilt, Grid)
        self.assertEqual(rebuilt.pieces, ref.pieces)
        self.assertEqual(rebuilt.policy_version, 9)
        self.assertEqual(rebuilt.sim_s, ref.sim_s)
        self.assertEqual(rebuilt.ragged, ref.ragged)
        self.assertEqual(rebuilt.has_nonfinite, ref.has_nonfinite)
        self.assertTrue(rebuilt.has_nonfinite)
        np.testing.assert_array_equal(rebuilt.channels["noise_scale"], noise_scale)
        for attr in (
            "obs",
            "next_obs",
            "final_obs",
            "action",
            "critic",
            "next_critic",
            "final_critic",
            "reward",
            "outcome",
            "episode_step",
            "valid",
            "lengths",
            "taken",
            "done",
            "time_out",
            "invalid",
            "policy_mean",
            "driver",
            "term_rewards",
            "metrics",
            "curriculum",
        ):
            np.testing.assert_array_equal(
                getattr(rebuilt, attr), getattr(ref, attr), err_msg=attr
            )
        self.assertEqual(set(rebuilt.terminal_obs), set(ref.terminal_obs))
        self.assertEqual(set(rebuilt.terminal_critic), set(ref.terminal_critic))
        for k in ref.terminal_obs:
            np.testing.assert_array_equal(rebuilt.terminal_obs[k], ref.terminal_obs[k])
            np.testing.assert_array_equal(
                rebuilt.terminal_critic[k], ref.terminal_critic[k]
            )
        # Defensive copies isolate the Grid from subsequent caller mutations.
        ref.obs[0, 0, 0] = 999.0
        noise_scale[0, 0, 0] = 999.0
        self.assertNotEqual(float(rebuilt.obs[0, 0, 0]), 999.0)
        self.assertNotEqual(float(rebuilt.channels["noise_scale"][0, 0, 0]), 999.0)

    def test_cut_last_self_consistent_across_reset_boundaries_and_zero_length(
        self,
    ) -> None:
        g = Grid.from_arrays(**_make_sample_grid_kwargs(critic_dim=2, with_images=True))
        self.assertIn((1, 0), g.terminal_obs)
        self.assertIn((0, 1), g.terminal_obs)
        self.assertIn((1, 0), g.terminal_critic)

        # Cut 1: drops 1-step post-reset trailing pieces (ep 14 on s0, ep 16 on s1).
        # Must restore final_* from retained terminals' pre-reset successors, not reset obs.
        cut = g.cut_last(np.array([True, True]))
        self.assertIsInstance(cut, Grid)
        np.testing.assert_array_equal(cut.lengths, [2, 1])
        self.assertEqual(
            [(p.episode, p.steps, p.outcome) for p in cut.pieces],
            [
                (10, 2, FAILURE),
                (12, 1, TIME_LIMIT),
            ],
        )
        np.testing.assert_array_equal(cut.final_obs[0], [3.0, -3.0])
        np.testing.assert_array_equal(cut.final_obs[1], [11.0, -11.0])
        np.testing.assert_array_equal(cut.final_critic[0], g.next_critic[1, 0])
        np.testing.assert_array_equal(cut.final_critic[1], g.next_critic[0, 1])
        np.testing.assert_array_equal(
            cut.finals["image.ego"][0], g.channels["next_image.ego"][1, 0]
        )
        np.testing.assert_array_equal(
            cut.finals["image.ego"][1], g.channels["next_image.ego"][0, 1]
        )
        self.assertFalse(bool(cut.valid[2, 0]))
        self.assertFalse(bool(cut.valid[1, 1]))
        self.assertFalse(bool(cut.taken[2, 0]))
        self.assertFalse(bool(cut.taken[1, 1]))
        self.assertIn((1, 0), cut.terminal_obs)
        self.assertIn((0, 1), cut.terminal_obs)

        # Cut 2: trims ep 10 from 2 -> 1 (outcome -> RUNNING) and drops 1-step TIME_LIMIT ep 12 -> 0.
        cut2 = cut.cut_last(np.array([True, True]))
        np.testing.assert_array_equal(cut2.lengths, [1, 0])
        self.assertEqual(
            cut2.pieces,
            [Piece(stream=0, start=0, steps=1, outcome=RUNNING, episode=10, t0=4)],
        )
        np.testing.assert_array_equal(cut2.final_obs[0], [2.0, -2.0])
        np.testing.assert_array_equal(cut2.final_obs[1], [0.0, 0.0])
        np.testing.assert_array_equal(cut2.final_critic[0], g.critic[1, 0])
        np.testing.assert_array_equal(cut2.final_critic[1], [0.0, 0.0])
        np.testing.assert_array_equal(
            cut2.finals["image.ego"][0], g.channels["image.ego"][1, 0]
        )
        self.assertTrue(bool((cut2.finals["image.ego"][1] == 0).all()))
        # Untaken rows have done=False, time_out=False, outcome=RUNNING, valid=False.
        self.assertFalse(bool(cut2.done[1, 0]))
        self.assertFalse(bool(cut2.done[0, 1]))
        self.assertFalse(bool(cut2.time_out[0, 1]))
        self.assertEqual(int(cut2.outcome[0, 1]), RUNNING)
        self.assertEqual(int(cut2.episode_step[0, 1]), 0)
        self.assertEqual(cut2.terminal_obs, {})
        self.assertEqual(cut2.terminal_critic, {})
        # Parent grid is untouched.
        self.assertIn((1, 0), g.terminal_obs)
        self.assertIn((0, 1), g.terminal_obs)
        self.assertEqual(len(g.pieces), 4)

        # Both cut and cut2 pass Grid.from_arrays validation cleanly!
        for cut_g in (cut, cut2):
            assert cut_g.policy_mean is not None and cut_g.driver is not None
            rebuilt = Grid.from_arrays(
                cut_g.obs,
                cut_g.next_obs,
                cut_g.action,
                cut_g.reward,
                cut_g.outcome,
                cut_g.episode_step,
                cut_g.valid,
                cut_g.lengths,
                cut_g.pieces,
                channels={
                    "critic": cut_g.critic,
                    "next_critic": cut_g.next_critic,
                    "policy_mean": cut_g.policy_mean,
                    "driver": cut_g.driver,
                    **cut_g.channels,
                },
                finals={
                    "obs": cut_g.final_obs,
                    "critic": cut_g.final_critic,
                    **cut_g.finals,
                },
                terminals=_grid_terminals(cut_g),
                first_episode=cut_g.first_episode,
                episode_stride=cut_g.episode_stride,
                max_steps=cut_g.max_steps,
                store_terminal=True,
                sim_s=cut_g.sim_s,
                policy_version=cut_g.policy_version,
                ragged=cut_g.ragged,
            )
            self.assertEqual(rebuilt.pieces, cut_g.pieces)
            np.testing.assert_array_equal(rebuilt.final_obs, cut_g.final_obs)

        # Zero-length stream cut, wrong shape, and non-bool mask fail closed.
        with self.assertRaisesRegex(ValueError, "zero-length"):
            cut2.cut_last(np.array([False, True]))
        with self.assertRaisesRegex(ValueError, "bool"):
            g.cut_last(np.array([True]))
        with self.assertRaisesRegex(ValueError, "bool"):
            g.cut_last(np.array([1, 0], dtype=np.int64))

    def test_cut_last_large_env_count_preserves_piece_order_and_boundary_finals(
        self,
    ) -> None:
        envs = 1024
        obs = np.zeros((2, envs, 2), np.float32)
        obs[0, :, 0] = np.arange(envs, dtype=np.float32)
        obs[1, :, 0] = np.arange(envs, dtype=np.float32) + 10000.0
        next_obs = np.zeros((2, envs, 2), np.float32)
        next_obs[0, :, 0] = np.where(
            np.arange(envs) % 2 == 0,
            obs[1, :, 0],
            np.arange(envs, dtype=np.float32) + 5000.0,
        )
        next_obs[1, :, 0] = np.arange(envs, dtype=np.float32) + 20000.0
        outcome = np.full((2, envs), RUNNING, np.int64)
        outcome[0, 1::2] = TIME_LIMIT
        ep_step = np.zeros((2, envs), np.int64)
        ep_step[1, 0::2] = 1
        pieces = []
        for s in range(envs):
            if s % 2 == 0:
                pieces.append(Piece(s, 0, 2, RUNNING, episode=s, t0=0))
            else:
                pieces.append(Piece(s, 0, 1, TIME_LIMIT, episode=s, t0=0))
                pieces.append(Piece(s, 1, 1, RUNNING, episode=envs + s, t0=0))
        g = Grid.from_arrays(
            obs,
            next_obs,
            np.zeros((2, envs, 1), np.float32),
            np.ones((2, envs), np.float32),
            outcome,
            ep_step,
            np.ones((2, envs), bool),
            np.full(envs, 2, np.int64),
            pieces,
            store_terminal=True,
        )
        cut = g.cut_last(np.ones(envs, bool))
        self.assertEqual(len(cut.pieces), envs)
        np.testing.assert_array_equal(cut.lengths, np.ones(envs, np.int64))
        # Even streams trimmed mid-piece keep obs[1]; odd streams restore pre-reset next_obs[0].
        expected_final = np.where(
            np.arange(envs) % 2 == 0,
            obs[1, :, 0],
            np.arange(envs, dtype=np.float32) + 5000.0,
        )
        np.testing.assert_array_equal(cut.final_obs[:, 0], expected_final)
        self.assertEqual([p.stream for p in cut.pieces], list(range(envs)))

    def test_cut_last_narrow_grid_with_store_terminal_across_reset_and_repeated_cuts(
        self,
    ) -> None:
        g = Grid(
            3,
            10,
            OBS,
            envs=1,
            action_dim=ACT,
            critic_dim=2,
            wide=False,
            store_terminal=True,
        )
        e0 = event(10, 0, [1.0, 2.0, 3.0], FAILURE)
        e0["critic"] = np.array([[10.0, 11.0], [12.0, 13.0], [14.0, 15.0]], np.float32)
        e1 = event(11, 0, [20.0, 21.0], RUNNING)
        e1["critic"] = np.array([[30.0, 31.0], [32.0, 33.0]], np.float32)
        g.add(e0)
        g.add(e1)
        g.finish(3)
        self.assertFalse(g.wide)
        self.assertEqual(g.final_obs.shape, (1, 0))
        self.assertEqual(g.final_critic.shape, (1, 0))
        self.assertIn((1, 0), g.terminal_obs)
        self.assertIn((1, 0), g.terminal_critic)

        # Cut 1: drops 1-step post-reset ep 11 across reset boundary without shape error.
        c1 = g.cut_last(np.array([True]))
        np.testing.assert_array_equal(c1.lengths, [2])
        self.assertEqual(c1.final_obs.shape, (1, 0))
        self.assertEqual(c1.final_critic.shape, (1, 0))
        self.assertEqual(
            [(p.episode, p.steps, p.outcome) for p in c1.pieces], [(10, 2, FAILURE)]
        )
        self.assertIn((1, 0), c1.terminal_obs)
        self.assertIn((1, 0), c1.terminal_critic)

        # Cut 2: trims ep 10 from 2 -> 1 and prunes terminal_obs/terminal_critic at (1, 0).
        c2 = c1.cut_last(np.array([True]))
        np.testing.assert_array_equal(c2.lengths, [1])
        self.assertEqual(
            [(p.episode, p.steps, p.outcome) for p in c2.pieces], [(10, 1, RUNNING)]
        )
        self.assertEqual(c2.terminal_obs, {})
        self.assertEqual(c2.terminal_critic, {})

        # Cut 3: drops remaining step to 0.
        c3 = c2.cut_last(np.array([True]))
        np.testing.assert_array_equal(c3.lengths, [0])
        self.assertEqual(c3.pieces, [])
        self.assertIn((1, 0), g.terminal_obs)

    def test_empty_streams_and_multi_collector_routing_opt_out(self) -> None:
        base = _make_sample_grid_kwargs(critic_dim=0)
        # Empty rollout (steps=0, envs=2, all lengths=0) succeeds as ragged.
        empty = Grid.from_arrays(
            np.zeros((0, 2, 2), np.float32),
            np.zeros((0, 2, 2), np.float32),
            np.zeros((0, 2, 1), np.float32),
            np.zeros((0, 2), np.float32),
            np.full((0, 2), RUNNING, np.int64),
            np.zeros((0, 2), np.int64),
            np.zeros((0, 2), bool),
            np.zeros(2, np.int64),
            [],
        )
        self.assertTrue(empty.ragged)
        self.assertEqual(empty.obs.shape, (0, 2, 2))
        with self.assertRaisesRegex(ValueError, "ragged=False"):
            Grid.from_arrays(
                np.zeros((0, 2, 2), np.float32),
                np.zeros((0, 2, 2), np.float32),
                np.zeros((0, 2, 1), np.float32),
                np.zeros((0, 2), np.float32),
                np.full((0, 2), RUNNING, np.int64),
                np.zeros((0, 2), np.int64),
                np.zeros((0, 2), bool),
                np.zeros(2, np.int64),
                [],
                ragged=False,
            )
        # Misrouted episode fails default check_stream_routing=True, passes when False.
        merged_pieces = [
            Piece(stream=0, start=0, steps=2, outcome=FAILURE, episode=10, t0=4),
            Piece(stream=1, start=0, steps=1, outcome=TIME_LIMIT, episode=100, t0=6),
            Piece(stream=0, start=2, steps=1, outcome=RUNNING, episode=14, t0=0),
            Piece(stream=1, start=1, steps=1, outcome=RUNNING, episode=102, t0=0),
        ]
        bad_merged: dict[str, Any] = {**base, "pieces": merged_pieces}
        with self.assertRaisesRegex(ValueError, "invalid piece"):
            Grid.from_arrays(**bad_merged)
        ok_merged: dict[str, Any] = {
            **base,
            "pieces": merged_pieces,
            "check_stream_routing": False,
        }
        merged = Grid.from_arrays(**ok_merged)
        self.assertEqual([p.episode for p in merged.pieces], [10, 100, 14, 102])

    def test_from_arrays_fail_closed_validation(self) -> None:
        base = _make_sample_grid_kwargs(critic_dim=2, with_images=True)

        def variant(**overrides: Any) -> dict[str, Any]:
            kw = {
                **base,
                "channels": dict(base["channels"]),
                "finals": dict(base["finals"]),
            }
            if "ch_set" in overrides:
                kw["channels"].update(overrides.pop("ch_set"))
            if "ch_del" in overrides:
                for k in overrides.pop("ch_del"):
                    kw["channels"].pop(k, None)
            if "fin_set" in overrides:
                kw["finals"].update(overrides.pop("fin_set"))
            if "fin_del" in overrides:
                for k in overrides.pop("fin_del"):
                    kw["finals"].pop(k, None)
            kw.update(overrides)
            return kw

        bad_valid = base["valid"].copy()
        bad_valid[2, 1] = True  # untaken row marked valid
        bad_outcome_untaken = base["outcome"].copy()
        bad_outcome_untaken[2, 1] = FAILURE
        bad_outcome_code = base["outcome"].copy()
        bad_outcome_code[0, 0] = 99
        bad_next_obs = base["next_obs"].copy()
        bad_next_obs[0, 0, 0] = 999.0  # mid-piece discontinuity
        bad_final_obs = base["finals"]["obs"].copy()
        bad_final_obs[0, 0] = 999.0
        bad_next_ego = base["channels"]["next_image.ego"].copy()
        bad_next_ego[0, 0, 0, 0, 0] ^= 1
        bad_ep_step = base["episode_step"].copy()
        bad_ep_step[1, 0] = 99
        bad_driver = base["channels"]["driver"].copy()
        bad_driver[0, 0] = 99
        nan_obs = base["obs"].copy()
        nan_obs[0, 0, 0] = np.nan
        nan_next_obs = base["next_obs"].copy()
        nan_next_obs[2, 0, 0] = np.inf
        nan_reward = base["reward"].copy()
        nan_reward[0, 0] = np.nan
        nan_action = base["action"].copy()
        nan_action[0, 0, 0] = np.inf
        nan_critic = base["channels"]["critic"].copy()
        nan_critic[0, 0, 0] = np.nan
        nan_extra = np.zeros((3, 2, 1), np.float32)
        nan_extra[0, 0, 0] = np.nan
        nonfinite_valid_out = base["outcome"].copy()
        nonfinite_valid_out[1, 0] = NONFINITE
        nonfinite_pieces = [
            Piece(0, 0, 2, NONFINITE, episode=10, t0=4),
            Piece(1, 0, 1, TIME_LIMIT, episode=12, t0=6),
            Piece(0, 2, 1, RUNNING, episode=14, t0=0),
            Piece(1, 1, 1, RUNNING, episode=16, t0=0),
        ]

        cases: list[tuple[str, dict[str, Any], type[Exception]]] = [
            ("obs_float64", variant(obs=base["obs"].astype(np.float64)), ValueError),
            ("valid_uint8", variant(valid=base["valid"].astype(np.uint8)), ValueError),
            ("lengths_oob", variant(lengths=np.array([4, 2], np.int64)), ValueError),
            ("ragged_false_mismatch", variant(ragged=False), ValueError),
            ("untaken_valid", variant(valid=bad_valid), ValueError),
            ("untaken_outcome", variant(outcome=bad_outcome_untaken), ValueError),
            ("unknown_outcome", variant(outcome=bad_outcome_code), ValueError),
            (
                "nonfinite_with_valid_true",
                variant(outcome=nonfinite_valid_out, pieces=nonfinite_pieces),
                ValueError,
            ),
            ("nan_valid_obs", variant(obs=nan_obs), ValueError),
            (
                "inf_valid_next_obs",
                variant(next_obs=nan_next_obs, fin_del=("obs",)),
                ValueError,
            ),
            ("nan_valid_reward", variant(reward=nan_reward), ValueError),
            ("inf_valid_action", variant(action=nan_action), ValueError),
            ("nan_valid_critic", variant(ch_set={"critic": nan_critic}), ValueError),
            (
                "nan_extra_channel",
                variant(ch_set={"noise_scale": nan_extra}),
                ValueError,
            ),
            (
                "bad_extra_shape",
                variant(ch_set={"noise_scale": np.zeros((2, 2), np.float32)}),
                ValueError,
            ),
            (
                "uint64_policy_version_overflow",
                variant(policy_version=np.uint64((1 << 64) - 1)),
                ValueError,
            ),
            ("empty_pieces", variant(pieces=[]), ValueError),
            (
                "zero_step_piece",
                variant(pieces=[Piece(0, 0, 0, RUNNING, episode=10)]),
                ValueError,
            ),
            ("mid_piece_next_obs", variant(next_obs=bad_next_obs), ValueError),
            (
                "final_obs_mismatch",
                variant(fin_set={"obs": bad_final_obs}),
                ValueError,
            ),
            ("critic_without_next", variant(ch_del=("next_critic",)), ValueError),
            ("next_critic_without_critic", variant(ch_del=("critic",)), ValueError),
            ("finals_without_next", variant(ch_del=("next_image.ego",)), ValueError),
            ("orphan_next_channel", variant(ch_del=("image.ego",)), ValueError),
            (
                "next_channel_discontinuity",
                variant(ch_set={"next_image.ego": bad_next_ego}),
                ValueError,
            ),
            (
                "paired_channel_dtype_mismatch",
                variant(
                    ch_set={
                        "pointnet": np.zeros((3, 2, 4), np.float32),
                        "next_pointnet": np.zeros((3, 2, 4), np.int32),
                    },
                ),
                ValueError,
            ),
            (
                "unknown_finals_key",
                variant(fin_set={"bogus": np.zeros((2, 1), np.float32)}),
                ValueError,
            ),
            ("episode_step_mismatch", variant(episode_step=bad_ep_step), ValueError),
            ("unknown_driver", variant(ch_set={"driver": bad_driver}), ValueError),
            (
                "partial_terms",
                variant(ch_set={"term_rewards": np.zeros((3, 2, 1), np.float32)}),
                ValueError,
            ),
            (
                "wrong_terminal_keys",
                variant(terminals={(0, 0): {"obs": np.zeros(2, np.float32)}}),
                ValueError,
            ),
            (
                "terminal_critic_no_critic",
                variant(
                    ch_del=("critic", "next_critic"),
                    terminals={
                        (1, 0): {
                            "obs": base["next_obs"][1, 0],
                            "critic": np.zeros(2, np.float32),
                        },
                        (0, 1): {
                            "obs": base["next_obs"][0, 1],
                            "critic": np.zeros(2, np.float32),
                        },
                    },
                ),
                ValueError,
            ),
            ("bool_max_steps", variant(max_steps=True), TypeError),
            ("neg_sim_s", variant(sim_s=-1.0), ValueError),
            ("nan_sim_s", variant(sim_s=float("nan")), ValueError),
            (
                "duplicate_episode",
                variant(
                    pieces=[
                        Piece(0, 0, 2, FAILURE, episode=10, t0=4),
                        Piece(1, 0, 1, TIME_LIMIT, episode=10, t0=6),
                        Piece(0, 2, 1, RUNNING, episode=14, t0=0),
                        Piece(1, 1, 1, RUNNING, episode=16, t0=0),
                    ]
                ),
                ValueError,
            ),
            (
                "driver_paired_with_next_driver",
                variant(ch_set={"next_driver": base["channels"]["driver"].copy()}),
                ValueError,
            ),
            (
                "continue_after_running",
                variant(
                    outcome=np.full((3, 2), RUNNING, np.int64),
                    pieces=[
                        Piece(0, 0, 2, RUNNING, episode=10, t0=4),
                        Piece(0, 2, 1, RUNNING, episode=14, t0=0),
                        Piece(1, 0, 2, RUNNING, episode=12, t0=6),
                    ],
                ),
                ValueError,
            ),
        ]
        for label, bad_kw, exc in cases:
            with self.subTest(case=label):
                with self.assertRaises(exc):
                    Grid.from_arrays(**bad_kw)

    def test_lazy_dense_successors_and_sparse_gather(self) -> None:
        g = Grid(6, 100, OBS, envs=2, action_dim=ACT, critic_dim=2)
        e0 = event(100, 0, [1.0, 2.0, 99.0], TIME_LIMIT)
        e0["critic"] = np.array(
            [[10.0, -10.0], [20.0, -20.0], [990.0, -990.0]], np.float32
        )
        e1 = event(102, 0, [30.0, 31.0], RUNNING)
        e1["critic"] = np.array([[300.0, -300.0], [310.0, -310.0]], np.float32)
        e2 = event(101, 0, [5.0, float("nan")], NONFINITE)
        e2["critic"] = np.array([[50.0, -50.0], [float("inf"), -51.0]], np.float32)
        e2["transition_valid"][-1] = 0
        e3 = event(103, 0, [7.0, 8.0], RUNNING)
        e3["critic"] = np.array([[70.0, -70.0], [80.0, -80.0]], np.float32)
        for ev in (e0, e1, e2, e3):
            g.add(ev)
        g.finish_ragged(5)

        self.assertIsNone(g._next_obs)
        self.assertIsNone(g._next_critic)

        mask = np.ones((3, 2), dtype=bool)
        gathered_obs = g.gather_next(mask)
        gathered_crit = g.gather_next(mask, critic=True)
        self.assertIsNone(g._next_obs)
        self.assertIsNone(g._next_critic)

        # cut_last keeps finals right and stays lazy.
        cut_lazy = g.cut_last(np.array([True, True]))
        self.assertIsNone(g._next_obs)
        self.assertIsNone(cut_lazy._next_obs)
        np.testing.assert_array_equal(cut_lazy.final_obs[0], [99.0, -99.0])
        np.testing.assert_array_equal(cut_lazy.final_critic[0], [990.0, -990.0])
        self.assertTrue(np.isnan(cut_lazy.final_obs[1, 0]))
        self.assertTrue(np.isinf(cut_lazy.final_critic[1, 0]))

        # First read builds once and matches gather.
        nxt_obs = g.next_obs
        nxt_crit = g.next_critic
        self.assertIs(g.next_obs, nxt_obs)
        self.assertIs(g.next_critic, nxt_crit)
        np.testing.assert_array_equal(gathered_obs, nxt_obs[mask])
        np.testing.assert_array_equal(gathered_crit, nxt_crit[mask])
        np.testing.assert_array_equal(nxt_obs[:, 0, 0], [2.0, 99.0, 31.0])
        np.testing.assert_array_equal(nxt_crit[:, 0, 0], [20.0, 990.0, 310.0])
        self.assertTrue(np.isnan(nxt_obs[0, 1, 0]))
        np.testing.assert_array_equal(nxt_obs[1:, 1, 0], [8.0, 0.0])
        self.assertTrue(np.isinf(nxt_crit[0, 1, 0]))
        np.testing.assert_array_equal(nxt_crit[1:, 1, 0], [80.0, 0.0])

        cut_mat = g.cut_last(np.array([True, True]))
        self.assertIsNot(cut_mat.next_obs, g.next_obs)
        self.assertIsNot(cut_mat.next_critic, g.next_critic)
        np.testing.assert_array_equal(cut_mat.next_obs, cut_lazy.next_obs)
        np.testing.assert_array_equal(cut_mat.next_critic, cut_lazy.next_critic)
        np.testing.assert_array_equal(
            cut_mat.gather_next(mask), cut_lazy.gather_next(mask)
        )
        np.testing.assert_array_equal(
            cut_mat.gather_next(mask, critic=True),
            cut_lazy.gather_next(mask, critic=True),
        )

    def test_gather_next_uint8_mask_matches_bool_lazy_and_cached(self) -> None:
        g = Grid(3, 100, OBS, envs=2, action_dim=ACT, critic_dim=2)
        e0 = event(100, 0, [1.0, 2.0, 99.0], TIME_LIMIT)
        e0["critic"] = np.array(
            [[10.0, -10.0], [20.0, -20.0], [990.0, -990.0]], np.float32
        )
        e1 = event(102, 0, [30.0, 31.0], RUNNING)
        e1["critic"] = np.array([[300.0, -300.0], [310.0, -310.0]], np.float32)
        e2 = event(101, 0, [5.0, 6.0, 7.0, 8.0], RUNNING)
        e2["critic"] = np.array(
            [[50.0, -50.0], [60.0, -60.0], [70.0, -70.0], [80.0, -80.0]], np.float32
        )
        for ev in (e0, e1, e2):
            g.add(ev)
        g.finish(3)

        masks = [
            np.array([[False, True], [True, False], [True, True]], dtype=bool),
            np.array([[True, False], [False, True], [False, False]], dtype=bool),
            np.zeros((3, 2), dtype=bool),
        ]
        lazy_results = [
            (
                g.gather_next(m.astype(np.uint8)),
                g.gather_next(m.astype(np.uint8), critic=True),
            )
            for m in masks
        ]
        self.assertIsNone(g._next_obs)
        self.assertIsNone(g._next_critic)

        expected_obs, expected_crit = g.next_obs, g.next_critic
        for m, (lazy_obs, lazy_crit) in zip(masks, lazy_results):
            m_u8 = m.astype(np.uint8)
            np.testing.assert_array_equal(lazy_obs, expected_obs[m])
            np.testing.assert_array_equal(lazy_crit, expected_crit[m])
            np.testing.assert_array_equal(g.gather_next(m_u8), expected_obs[m])
            np.testing.assert_array_equal(
                g.gather_next(m_u8, critic=True), expected_crit[m]
            )

    def test_next_obs_and_next_critic_are_read_only(self) -> None:
        g = Grid(2, 100, OBS, envs=1, action_dim=ACT, critic_dim=2)
        ev = event(100, 0, [1.0, 2.0, 3.0], RUNNING)
        ev["critic"] = np.array(
            [[10.0, -10.0], [20.0, -20.0], [30.0, -30.0]], np.float32
        )
        g.add(ev)
        g.finish(2)

        from_arr = Grid.from_arrays(**_make_sample_grid_kwargs(critic_dim=2))
        for target in (g, from_arr):
            self.assertFalse(target.next_obs.flags.writeable)
            self.assertFalse(target.next_critic.flags.writeable)
            with self.assertRaises(ValueError):
                target.next_obs[0, 0] = 0.0
            with self.assertRaises(ValueError):
                target.next_critic[0, 0] = 0.0
            for attr, arr in (
                ("next_obs", target.obs),
                ("next_critic", target.critic),
            ):
                with self.assertRaises(AttributeError):
                    setattr(target, attr, np.zeros_like(arr))

    def test_from_arrays_append_preserves_mid_window_reset_successors(self) -> None:
        obs = np.array(
            [
                [[1.0, -1.0], [5.0, -5.0]],
                [[2.0, -2.0], [6.0, -6.0]],
                [[0.0, 0.0], [7.0, -7.0]],
            ],
            dtype=np.float32,
        )
        next_obs = np.array(
            [
                [[99.0, -99.0], [6.0, -6.0]],
                [[88.0, -88.0], [7.0, -7.0]],
                [[0.0, 0.0], [8.0, -8.0]],
            ],
            dtype=np.float32,
        )
        critic = obs * np.float32(10.0)
        next_critic = next_obs * np.float32(10.0)
        outcome = np.array(
            [[TIME_LIMIT, RUNNING], [FAILURE, RUNNING], [RUNNING, RUNNING]],
            dtype=np.int64,
        )
        g = Grid.from_arrays(
            obs,
            next_obs,
            np.zeros((3, 2, ACT), np.float32),
            np.zeros((3, 2), np.float32),
            outcome,
            np.array([[0, 0], [0, 1], [0, 2]], dtype=np.int64),
            np.array([[True, True], [True, True], [False, True]], dtype=bool),
            np.array([2, 3], dtype=np.int64),
            [
                Piece(0, 0, 1, TIME_LIMIT, episode=10, t0=0),
                Piece(0, 1, 1, FAILURE, episode=12, t0=0),
                Piece(1, 0, 3, RUNNING, episode=11, t0=0),
            ],
            channels={"critic": critic, "next_critic": next_critic},
            first_episode=10,
        )
        # Materialize the cache first so append proves caches are strictly disposable.
        _ = g.next_obs, g.next_critic
        ev = event(14, 0, [3.0, 4.0], RUNNING)
        ev["critic"] = np.array([[30.0, -30.0], [40.0, -40.0]], np.float32)
        g.add(ev)
        g.finish(3)

        self.assertIsNone(g._next_obs)
        self.assertIsNone(g._next_critic)
        mask = np.array([[True, False], [True, False], [True, False]], dtype=bool)
        expected_obs = np.array([[99.0, -99.0], [88.0, -88.0], [4.0, -4.0]], np.float32)
        expected_crit = expected_obs * np.float32(10.0)
        for r in range(3):
            np.testing.assert_array_equal(g.next_at(r, 0), expected_obs[r])
            np.testing.assert_array_equal(
                g.next_at(r, 0, critic=True), expected_crit[r]
            )
        np.testing.assert_array_equal(g.next_at(0, 1), [6.0, -6.0])
        np.testing.assert_array_equal(g.next_at(2, 1, critic=True), [80.0, -80.0])
        self.assertIsNone(g._next_obs)
        self.assertIsNone(g._next_critic)
        np.testing.assert_array_equal(g.gather_next(mask), expected_obs)
        np.testing.assert_array_equal(g.gather_next(mask, critic=True), expected_crit)
        np.testing.assert_array_equal(g.next_obs[:, 0], expected_obs)
        np.testing.assert_array_equal(g.next_critic[:, 0], expected_crit)
        cut = g.cut_last(np.array([True, False]))
        self.assertIsNone(cut._next_obs)
        self.assertIsNone(cut._next_critic)
        np.testing.assert_array_equal(cut.final_obs[0], [88.0, -88.0])
        np.testing.assert_array_equal(cut.final_critic[0], [880.0, -880.0])
