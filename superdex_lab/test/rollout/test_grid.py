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
