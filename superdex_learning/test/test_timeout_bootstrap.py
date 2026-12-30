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
from rsl_rl.modules import EmpiricalNormalization
from superdex.lab import DRIVER_POLICY, FAILURE, RUNNING, SUCCESS, TIME_LIMIT
from superdex.lab.rollout.grid import Grid
from superdex.learning import trainer
from superdex.learning.common.records import WindowBuilder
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


def _rec(
    episode: int,
    obs: np.ndarray,
    outcome: int,
    reward: np.ndarray | None = None,
    **extra: Any,
) -> dict[str, Any]:
    steps = len(obs) - 1
    return {
        "episode": episode,
        "t0": 0,
        "steps": steps,
        "outcome": outcome,
        "observation": obs,
        "action": np.zeros((steps, ACT), np.float32),
        "transition_valid": np.ones(steps, bool),
        "advanced_seconds": 0.0,
        "reward": np.zeros(steps, np.float32) if reward is None else reward,
        **extra,
    }


def return_at_timeout(cfg: dict[str, Any]) -> float:
    """The return `Ppo.learn` stores for a TIME_LIMIT decision (stream 0, t=0), with V(s) =
    obs[..., 0]: the decision's obs 2.0, its genuine successor 5.0, reward 1.0, gamma 0.9."""
    torch.manual_seed(0)
    ppo = Ppo(EnvSpec([("x", OBS)], [("a", ACT)], []), cfg, np.ones(ACT), N)
    grid = Grid(T, 0, [("x", OBS)], N, ACT)
    grid.add(
        _rec(
            0,
            np.array([[2.0] * OBS, [5.0] * OBS], np.float32),
            TIME_LIMIT,
            np.array([1.0], np.float32),
        )
    )
    grid.add(_rec(2, np.ones((T, OBS), np.float32), RUNNING))
    grid.add(_rec(1, np.ones((T + 1, OBS), np.float32), RUNNING))
    grid.finish(T)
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

    def test_next_state_critic_normalizer_learns_mid_window_timeout_successors(
        self,
    ) -> None:
        def run(
            mode: str, lengths: tuple[int, int] = (T, T)
        ) -> tuple[EmpiricalNormalization, EmpiricalNormalization]:
            torch.manual_seed(0)
            cfg = small_cfg(mode)
            cfg["actor"]["obs_normalization"] = True
            cfg["critic"]["obs_normalization"] = True
            ppo = Ppo(EnvSpec([("x", OBS)], [("a", ACT)], []), cfg, np.ones(ACT), N)
            # Stream 0 ends mid-window at t=0 (TIME_LIMIT) with successor 100.0; obs[1, 0] is the
            # next episode's reset state (1.0). Stream 1 ends on its last taken row with final 10.0.
            grid = Grid(T, 0, [("x", OBS)], N, ACT)
            grid.add(
                _rec(0, np.array([[1.0] * OBS, [100.0] * OBS], np.float32), TIME_LIMIT)
            )
            grid.add(_rec(2, np.ones((lengths[0], OBS), np.float32), RUNNING))
            s1_obs = np.ones((lengths[1] + 1, OBS), np.float32)
            s1_obs[-1] = 10.0
            grid.add(_rec(1, s1_obs, TIME_LIMIT))
            grid.finish_ragged(sum(lengths))
            w = mock.MagicMock()
            w.grid = grid
            w.__getitem__.side_effect = lambda k: (
                np.full(T * N, DRIVER_POLICY) if k == "driver" else None
            )
            with mock.patch.object(ppo.alg, "update", return_value={"value": 0.0}):
                ppo.learn(w, warm=False)
            actor_norm = ppo.alg.actor.obs_normalizer
            critic_norm = ppo.alg.critic.obs_normalizer
            assert isinstance(actor_norm, EmpiricalNormalization)
            assert isinstance(critic_norm, EmpiricalNormalization)
            return actor_norm, critic_norm

        actor_curr, critic_curr = run("current_state")
        self.assertEqual(int(actor_curr.count), T * N)
        self.assertEqual(int(critic_curr.count), T * N)
        self.assertAlmostEqual(float(critic_curr._mean[0, 0]), 17.0 / 8.0, places=5)

        actor_next, critic_next = run("next_state")
        self.assertEqual(int(actor_next.count), T * N)
        self.assertAlmostEqual(float(actor_next._mean[0, 0]), 17.0 / 8.0, places=5)
        # Critic sees the 8 `seen` rows plus 1 mid-window successor (100.0); window-end 10.0 is
        # already in `seen` via `final` and must not be double-counted.
        self.assertEqual(int(critic_next.count), T * N + 1)
        self.assertAlmostEqual(float(critic_next._mean[0, 0]), 117.0 / 9.0, places=5)

        # Ragged window: stream 1 ends at its own last row (t=1 < T-1), also already in `seen`.
        _, critic_ragged = run("next_state", lengths=(T, 2))
        self.assertEqual(int(critic_ragged.count), T + 2 + 1)
        self.assertAlmostEqual(
            float(critic_ragged._mean[0, 0]), (5.0 + 10.0 + 100.0) / 7.0, places=5
        )

    def test_next_state_positive_push_repro_on_zero_reward_plateau(self) -> None:
        """Minimal repro of the report's plateau mechanism: on a zero-reward time-limited episode
        whose critic sits on a positive value ramp V(s_t) = V0 * gamma^-t, next_state leaves the
        elevated target uncontracted and adds a positive GAE push decaying by gamma*lam back from
        the cut, while current_state contracts V(s_T) by (1 - gamma) * V(s_T)."""
        gamma, lam, v0 = 0.99, 0.95, 10.0
        v_steps = np.array([v0 * (gamma**-t) for t in range(T + 1)], np.float32)

        def run(mode: str) -> tuple[np.ndarray, np.ndarray]:
            torch.manual_seed(0)
            cfg = small_cfg(mode)
            cfg["algorithm"].update(gamma=gamma, lam=lam)
            ppo = Ppo(EnvSpec([("x", OBS)], [("a", ACT)], []), cfg, np.ones(ACT), 1)
            grid = Grid(T, 0, [("x", OBS)], 1, ACT)
            grid.add(_rec(0, np.repeat(v_steps[:, None], OBS, axis=1), TIME_LIMIT))
            grid.finish(T)
            w = mock.MagicMock()
            w.grid = grid
            w.__getitem__.side_effect = lambda k: (
                np.full(T, DRIVER_POLICY) if k == "driver" else None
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
            returns = ppo.alg.storage.returns[:, 0, 0].numpy()
            values = ppo.alg.storage.values[:, 0, 0].numpy()
            return returns, returns - values

        ret_curr, raw_adv_curr = run("current_state")
        ret_next, raw_adv_next = run("next_state")
        # Under next_state, R_T = gamma * V(s_{T+1}) = V(s_T) (no contraction); under current_state,
        # R_T = gamma * V(s_T) < V(s_T).
        self.assertAlmostEqual(float(ret_next[T - 1]), float(v_steps[T - 1]), places=4)
        self.assertAlmostEqual(
            float(ret_curr[T - 1]), float(gamma * v_steps[T - 1]), places=4
        )
        # The advantage push from next_state vs current_state decays by (gamma * lam) per step back.
        boot_push = gamma * float(v_steps[T] - v_steps[T - 1])
        expected_push = np.array(
            [boot_push * ((gamma * lam) ** (T - 1 - t)) for t in range(T)], np.float32
        )
        np.testing.assert_allclose(
            raw_adv_next - raw_adv_curr, expected_push, atol=1e-4
        )

    def test_ppo_learn_keeps_dense_successors_lazy_with_identical_bootstrap(
        self,
    ) -> None:
        def make_window(materialize_eager: bool) -> tuple[Any, Grid]:
            g = Grid(T, 0, [("x", OBS)], N, ACT, critic_dim=OBS, store_driver=True)
            b = WindowBuilder(g, [], [])

            # Stream 0 resets mid-window on TIME_LIMIT with a distinct pre-reset state 9.0.
            def wb_rec(
                ep: int,
                obs: np.ndarray,
                crit: np.ndarray,
                outcome: int,
                reward: np.ndarray | None = None,
                t0: int = 0,
            ) -> dict[str, Any]:
                k = len(obs) - 1
                return _rec(
                    ep,
                    obs,
                    outcome,
                    reward,
                    t0=t0,
                    critic=crit,
                    policy_version=0,
                    record=np.zeros((k + 1, 0), np.float32),
                    driver=np.full(k, DRIVER_POLICY, np.uint8),
                )

            ev0 = wb_rec(
                0,
                np.array([[1.0] * OBS, [2.0] * OBS, [9.0] * OBS], np.float32),
                np.array([[1.5] * OBS, [2.5] * OBS, [9.5] * OBS], np.float32),
                TIME_LIMIT,
                np.array([0.0, 1.0], np.float32),
                t0=10,
            )
            ev1 = wb_rec(
                2,
                np.array([[3.0] * OBS, [4.0] * OBS, [5.0] * OBS], np.float32),
                np.array([[3.5] * OBS, [4.5] * OBS, [5.5] * OBS], np.float32),
                RUNNING,
            )
            ev2 = wb_rec(
                1,
                np.full((T + 1, OBS), 0.5, np.float32),
                np.full((T + 1, OBS), 0.75, np.float32),
                RUNNING,
            )
            for ev in (ev0, ev1, ev2):
                b.add(ev)
            g.finish(T)
            if materialize_eager:
                _ = g.next_obs, g.next_critic
            return b.finish(), g

        spec = EnvSpec([("x", OBS)], [("a", ACT)], [], critic=[("c", OBS)])
        for mode, norm in (("current_state", False), ("next_state", True)):
            cfg = small_cfg(mode)
            cfg["actor"]["obs_normalization"] = norm
            cfg["critic"]["obs_normalization"] = norm

            def run_once(
                eager: bool, run_cfg: dict[str, Any] = cfg
            ) -> tuple[np.ndarray, float, Grid]:
                torch.manual_seed(0)
                ppo = Ppo(spec, run_cfg, np.ones(ACT), N)
                w, g = make_window(eager)
                with (
                    mock.patch.object(
                        ppo.alg.critic,
                        "forward",
                        side_effect=lambda td: td["critic"][..., :1],
                    ),
                    mock.patch.object(ppo.alg, "update", return_value={"value": 0.0}),
                ):
                    ppo.learn(w, warm=False)
                ret = ppo.alg.storage.returns.numpy().copy()
                cn = ppo.alg.critic.obs_normalizer
                mean = (
                    float(cn._mean.reshape(-1)[0].item())
                    if isinstance(cn, EmpiricalNormalization)
                    else 0.0
                )
                return ret, mean, g

            lazy_ret, lazy_mean, lazy_g = run_once(False)
            eager_ret, eager_mean, _ = run_once(True)
            self.assertIsNone(vars(lazy_g)["_next_obs"])
            self.assertIsNone(vars(lazy_g)["_next_critic"])
            np.testing.assert_array_equal(lazy_ret, eager_ret)
            self.assertEqual(lazy_mean, eager_mean)
            if mode == "next_state":
                # r + gamma * V(s_{t+1}) = 1.0 + 0.9 * 9.5 = 9.55 at (t=1, stream=0).
                self.assertAlmostEqual(float(lazy_ret[1, 0, 0]), 9.55, places=5)


if __name__ == "__main__":
    unittest.main()
