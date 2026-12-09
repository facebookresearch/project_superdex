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

"""The runner config's ``timeout_bootstrap``: ``current_state`` (RSL-RL's, the default)
bootstraps a time limit from V(s_t), ``next_state`` from V(s_{t+1}); an unknown value is refused
before the run starts."""

import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch
from superdex.lab import DRIVER_POLICY, FAILURE, RUNNING, SUCCESS, TIME_LIMIT
from superdex.learning import trainer
from superdex.learning.common.grid import Grid
from superdex.learning.common.run import EnvSpec
from superdex.learning.ppo.ppo import (
    default_config,
    Ppo,
    timeout_bootstrap,
    TimeoutBootstrap,
)

T, N, OBS, ACT = 4, 2, 3, 1


def small_cfg(mode: str | None) -> dict[str, Any]:
    """PPO's default config with 8-unit MLPs, one update pass, gamma 0.9, and `mode` as its
    ``timeout_bootstrap`` (None: the key absent)."""
    cfg = default_config()
    cfg["actor"]["hidden_dims"] = cfg["critic"]["hidden_dims"] = [8]
    cfg["num_steps_per_env"] = T
    cfg["algorithm"].update(
        gamma=0.9, lam=0.95, num_mini_batches=1, num_learning_epochs=1, schedule="fixed"
    )
    if mode is None:
        cfg.pop("timeout_bootstrap")
    else:
        cfg["timeout_bootstrap"] = mode
    return cfg


def return_at_timeout(cfg: dict[str, Any]) -> float:
    """The return `Ppo.learn` stores for a TIME_LIMIT decision (stream 0, t=0), with V(s) =
    obs[..., 0]: the decision's obs 2.0, its genuine successor 5.0, reward 1.0, gamma 0.9."""
    torch.manual_seed(0)
    ppo = Ppo(EnvSpec([("x", OBS)], [("a", ACT)], []), cfg, np.ones(ACT), N)
    obs = np.ones((T, N, OBS), np.float32)
    obs[0, 0, :] = 2.0
    next_obs = obs.copy()
    next_obs[0, 0, :] = 5.0
    done = np.zeros((T, N), bool)
    done[0, 0] = True
    outcome = np.full((T, N), RUNNING, np.int64)
    outcome[0, 0] = TIME_LIMIT
    reward = np.zeros((T, N), np.float32)
    reward[0, 0] = 1.0
    grid = mock.MagicMock()
    grid.steps, grid.envs = T, N
    grid.obs, grid.critic = obs, obs.copy()
    grid.next_obs, grid.next_critic = next_obs, next_obs.copy()
    grid.final_obs = np.ones((N, OBS), np.float32)
    grid.final_critic = np.ones((N, OBS), np.float32)
    grid.action = np.zeros((T, N, ACT), np.float32)
    grid.reward = reward
    grid.done = done
    grid.time_out = done.copy()
    grid.invalid = np.zeros((T, N), bool)
    grid.outcome = outcome
    grid.lengths = np.full(N, T, np.int64)
    w = mock.MagicMock()
    w.grid = grid
    w.__getitem__.side_effect = lambda k: (
        np.full(T * N, DRIVER_POLICY) if k == "driver" else None
    )
    with (
        mock.patch.object(
            ppo.alg.critic, "forward", side_effect=lambda td: td["critic"][..., :1]
        ),
        mock.patch.object(ppo.alg, "update", return_value={"value": 0.0}),
    ):
        ppo.learn(w, warm=False)
    return float(ppo.alg.storage.returns[0, 0, 0])


class TimeoutBootstrapTest(unittest.TestCase):
    def test_the_default_is_current_state(self) -> None:
        self.assertEqual(default_config()["timeout_bootstrap"], "current_state")
        self.assertIs(
            timeout_bootstrap("current_state"), TimeoutBootstrap.CURRENT_STATE
        )
        self.assertIs(timeout_bootstrap("next_state"), TimeoutBootstrap.NEXT_STATE)

    def test_current_state_bootstraps_the_decisions_own_value(self) -> None:
        # r + gamma * V(s_t) = 1.0 + 0.9 * 2.0
        self.assertAlmostEqual(
            return_at_timeout(small_cfg("current_state")), 2.8, places=5
        )

    def test_next_state_bootstraps_the_genuine_successor(self) -> None:
        # r + gamma * V(s_{t+1}) = 1.0 + 0.9 * 5.0
        self.assertAlmostEqual(
            return_at_timeout(small_cfg("next_state")), 5.5, places=5
        )

    def test_absent_key_is_current_state(self) -> None:
        self.assertAlmostEqual(return_at_timeout(small_cfg(None)), 2.8, places=5)

    def test_an_unknown_value_is_refused(self) -> None:
        spec = EnvSpec([("x", OBS)], [("a", ACT)], [])
        for bad in ("next", "", None, 1):
            cfg = small_cfg("current_state")
            cfg["timeout_bootstrap"] = (
                bad  # present, so None is a value here, not an absent key
            )
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(
                    ValueError, "timeout_bootstrap must be one of"
                ):
                    Ppo(spec, cfg, np.ones(ACT), N)

    def test_set_next_state_reaches_the_runner_config(self) -> None:
        values = trainer.settings(None, ["timeout_bootstrap=next_state"])
        self.assertEqual(values["timeout_bootstrap"], "next_state")
        _, cfg, _ = trainer.Training().split_settings(values, "ppo")
        self.assertEqual(cfg["timeout_bootstrap"], "next_state")
        _, cfg, _ = trainer.Training().split_settings(trainer.settings(None, []), "ppo")
        self.assertEqual(cfg["timeout_bootstrap"], "current_state")

    def test_an_unknown_value_fails_in_the_settings_before_the_run(self) -> None:
        values = trainer.settings(None, ["timeout_bootstrap=next"])
        with self.assertRaisesRegex(ValueError, "timeout_bootstrap must be one of"):
            trainer.Training().split_settings(values, "ppo")

    def test_terminal_outcome_at_max_steps_skips_bootstrap_under_next_state(
        self,
    ) -> None:
        def run(mode: str, terminal_outcome: int) -> tuple[float, float]:
            torch.manual_seed(0)
            ppo = Ppo(
                EnvSpec([("x", OBS)], [("a", ACT)], []),
                small_cfg(mode),
                np.ones(ACT),
                N,
            )
            grid = Grid(T, 100, [("x", OBS)], N, ACT, max_steps=T)
            obs_seq = np.ones((T + 1, OBS), np.float32)
            obs_seq[T - 1, :] = 2.0
            obs_seq[T, :] = 10.0
            for s, outcome in ((0, terminal_outcome), (1, TIME_LIMIT)):
                grid.add(
                    {
                        "episode": 100 + s,
                        "t0": 0,
                        "steps": T,
                        "outcome": outcome,
                        "observation": obs_seq,
                        "action": np.zeros((T, ACT), np.float32),
                        "transition_valid": np.ones(T, bool),
                        "advanced_seconds": 0.0,
                        "reward": np.array([0.0] * (T - 1) + [1.0], np.float32),
                        "reward_terms": np.zeros((T, 0), np.float32),
                        "metrics": np.zeros((T, 0), np.float32),
                        "curriculum": np.zeros(0, np.float32),
                    }
                )
            grid.finish(T)
            # Grid.time_out flags both streams at step T - 1 == max_steps - 1.
            self.assertTrue(bool(grid.time_out[T - 1, 0]))
            self.assertTrue(bool(grid.time_out[T - 1, 1]))
            w = mock.MagicMock()
            w.grid = grid
            w.__getitem__.side_effect = lambda k: (
                np.full(T * N, DRIVER_POLICY) if k == "driver" else None
            )
            with (
                mock.patch.object(
                    ppo.alg.critic,
                    "forward",
                    side_effect=lambda td: td["critic"][..., :1],
                ),
                mock.patch.object(ppo.alg, "update", return_value={"value": 0.0}),
            ):
                ppo.learn(w, warm=False)
            return (
                float(ppo.alg.storage.returns[T - 1, 0, 0]),
                float(ppo.alg.storage.returns[T - 1, 1, 0]),
            )

        for terminal_outcome in (FAILURE, SUCCESS):
            with self.subTest(outcome=terminal_outcome):
                # current_state preserves RSL-RL/mjlab parity: both bootstrap r + gamma * V(s_t).
                ret_term_curr, ret_tl_curr = run("current_state", terminal_outcome)
                self.assertAlmostEqual(ret_term_curr, 2.8, places=5)
                self.assertAlmostEqual(ret_tl_curr, 2.8, places=5)
                # next_state skips bootstrapping genuine terminal outcomes on max_steps (R = r),
                # while true TIME_LIMIT bootstraps r + gamma * V(s_{t+1}).
                ret_term_next, ret_tl_next = run("next_state", terminal_outcome)
                self.assertAlmostEqual(ret_term_next, 1.0, places=5)
                self.assertAlmostEqual(ret_tl_next, 10.0, places=5)


if __name__ == "__main__":
    unittest.main()
