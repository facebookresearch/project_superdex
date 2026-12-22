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

"""Characterization tests of the particle swarm optimizer."""

import math
import unittest

import numpy as np
from apps.mpc.controller import OptimizerSettings
from apps.mpc.curves import create_curve, CurveParams, CurveType, ParametricCurve
from apps.mpc.pso import ParticleSwarmOptimizer, PSOParams, reflect_into_unit_interval

########################################################################################

_TARGET = np.array([0.2, 0.7, 0.4, 0.9])


def _curve() -> ParametricCurve:
    """Piecewise linear curve with 2 action dimensions and 2 knots: 4 parameters."""
    return create_curve(
        CurveParams(
            type=CurveType.PIECEWISE_LINEAR,
            control_limits=((-1.0, 1.0, math.inf),) * 2,
            number_of_knots=2,
        )
    )


def _quadratic(positions: np.ndarray) -> np.ndarray:
    return -np.sum((positions[:, : len(_TARGET)] - _TARGET) ** 2, axis=1)


class _Recorder:
    """Evaluator recording every evaluated population."""

    def __init__(self, reward_fn=_quadratic) -> None:
        self.reward_fn = reward_fn
        self.positions: list[np.ndarray] = []
        self.rewards: list[np.ndarray] = []

    def __call__(self, positions: np.ndarray) -> np.ndarray:
        rewards = self.reward_fn(positions)
        self.positions.append(positions.copy())
        self.rewards.append(np.asarray(rewards, dtype=float).copy())
        return rewards


class PSOTest(unittest.TestCase):
    def _optimize(
        self,
        recorder=None,
        curve: ParametricCurve | None = None,
        initial_guesses: np.ndarray | None = None,
        params: PSOParams | None = None,
        **settings,
    ) -> tuple[np.ndarray, ParticleSwarmOptimizer]:
        optimizer = ParticleSwarmOptimizer(params or PSOParams())
        self.addCleanup(optimizer.close)
        settings.setdefault("population", 10)
        result = optimizer.optimize(
            OptimizerSettings(**settings),
            curve or _curve(),
            recorder or _Recorder(),
            initial_guesses,
        )
        return result, optimizer

    def test_defaults(self) -> None:
        self.assertEqual(PSOParams(), PSOParams(w=0.8, c1=0.2, c2=0.2))

    def test_reflection(self) -> None:
        np.testing.assert_allclose(
            reflect_into_unit_interval(
                np.array([-0.3, 1.3, 2.5, -2.2, 0.4, 3.0, -1.0])
            ),
            [0.3, 0.7, 0.5, 0.2, 0.4, 1.0, 1.0],
        )

    def test_converges_on_a_quadratic(self) -> None:
        result, _ = self._optimize(population=40, num_iteration=60)
        np.testing.assert_allclose(result, _TARGET, atol=0.05)

    def test_is_deterministic_for_a_seed(self) -> None:
        first, _ = self._optimize(num_iteration=5, seed=3)
        second, _ = self._optimize(num_iteration=5, seed=3)
        other, _ = self._optimize(num_iteration=5, seed=4)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other))

    def test_global_stream_seeding_is_deterministic(self) -> None:
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        np.random.seed(11)
        first, _ = self._optimize(num_iteration=5, seed=None)
        second, _ = self._optimize(num_iteration=5, seed=None)
        np.random.seed(12)
        other, _ = self._optimize(num_iteration=5, seed=None)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other))

    def test_generator_is_recreated_for_every_optimization(self) -> None:
        optimizer = ParticleSwarmOptimizer(PSOParams())
        self.addCleanup(optimizer.close)
        settings = OptimizerSettings(population=10, num_iteration=5)
        first = optimizer.optimize(settings, _curve(), _Recorder(), None)
        second = optimizer.optimize(settings, _curve(), _Recorder(), None)
        np.testing.assert_array_equal(first, second)

    def test_guesses_seed_particles_round_robin_unclamped(self) -> None:
        guesses = np.array([[-0.5, 0.1, 0.2, 0.3], [1.5, 0.6, 0.7, 0.8]])
        recorder = _Recorder()
        _, optimizer = self._optimize(
            recorder, population=5, num_iteration=0, initial_guesses=guesses
        )
        # Each guess is rolled out once; particles sharing a guess share its reward.
        np.testing.assert_array_equal(recorder.positions[0], guesses)
        np.testing.assert_array_equal(
            optimizer.sampled_parameters, guesses[[0, 1, 0, 1, 0]]
        )
        np.testing.assert_array_equal(
            optimizer.sampled_rewards, recorder.rewards[0][[0, 1, 0, 1, 0]]
        )

    def test_random_initialization_and_updates_stay_in_unit_interval(self) -> None:
        recorder = _Recorder()
        self._optimize(recorder, num_iteration=10)
        for positions in recorder.positions:
            self.assertTrue(np.all((positions >= 0.0) & (positions <= 1.0)))

    def test_evaluations_and_callbacks(self) -> None:
        recorder = _Recorder()
        iterations = []
        optimizer = ParticleSwarmOptimizer(PSOParams())
        self.addCleanup(optimizer.close)
        optimizer.optimize(
            OptimizerSettings(population=10, num_iteration=4),
            _curve(),
            recorder,
            None,
            lambda iteration, rewards: iterations.append((iteration, rewards.copy())),
        )
        self.assertEqual(len(recorder.positions), 5)
        self.assertEqual([i for i, _ in iterations], [0, 1, 2, 3, 4])
        for (_, rewards), recorded in zip(iterations, recorder.rewards):
            np.testing.assert_array_equal(rewards, recorded)

    def test_sampled_are_personal_bests(self) -> None:
        recorder = _Recorder()
        result, optimizer = self._optimize(recorder, num_iteration=6)
        rewards = np.stack(recorder.rewards)
        np.testing.assert_array_equal(optimizer.sampled_rewards, rewards.max(axis=0))
        best = np.argmax(rewards, axis=0)
        positions = np.stack(recorder.positions)
        np.testing.assert_array_equal(
            optimizer.sampled_parameters, positions[best, np.arange(len(best))]
        )
        global_best = np.unravel_index(np.argmax(rewards), rewards.shape)
        np.testing.assert_array_equal(result, positions[global_best])

    def test_bests_only_change_on_strict_improvement(self) -> None:
        guesses = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]])
        result, optimizer = self._optimize(
            _Recorder(lambda p: np.zeros(len(p))),
            population=2,
            num_iteration=5,
            initial_guesses=guesses,
        )
        np.testing.assert_array_equal(optimizer.sampled_parameters, guesses)
        np.testing.assert_array_equal(result, guesses[0])

    def test_params_control_swarm_update(self) -> None:
        guesses = np.array([[0.1, 0.2, 0.3, 0.4]])
        recorder = _Recorder()
        self._optimize(
            recorder,
            population=1,
            num_iteration=1,
            initial_guesses=guesses,
            params=PSOParams(w=0.0, c1=0.0, c2=0.0),
        )
        np.testing.assert_array_equal(recorder.positions[1], guesses)

    def test_history_records_the_initial_swarm_and_every_iteration(self) -> None:
        recorder = _Recorder()
        _, optimizer = self._optimize(recorder, num_iteration=3)
        history = optimizer.history()
        np.testing.assert_array_equal(history.iterations, [0, 1, 2, 3])
        np.testing.assert_array_equal(
            history.reward_max, [r.max() for r in recorder.rewards]
        )
        np.testing.assert_array_equal(
            history.reward_min, [r.min() for r in recorder.rewards]
        )
        np.testing.assert_array_equal(
            history.last_run_max, [r.max() for r in recorder.rewards]
        )
        np.testing.assert_allclose(
            history.last_run_mean, [r.mean() for r in recorder.rewards]
        )
        np.testing.assert_array_equal(
            history.last_run_min, [r.min() for r in recorder.rewards]
        )

    def test_invalid_settings_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "Population must be positive"):
            self._optimize(population=0)
        with self.assertRaisesRegex(ValueError, "multiple of dimension"):
            self._optimize(initial_guesses=np.zeros(3))
        with self.assertRaisesRegex(ValueError, "rewards of shape"):
            self._optimize(_Recorder(lambda p: np.zeros(len(p) + 1)))
        for value in (math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "non-finite rewards"):
                self._optimize(_Recorder(lambda p, v=value: np.full(len(p), v)))

    def test_swarm_update_follows_the_pso_equations(self) -> None:
        # Personal and global bests differ from the second update on, so c1 and c2 are
        # both exercised; the draws follow the generator's documented order.
        guesses = np.array(
            [[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.7, 0.6], [0.5, 0.5, 0.5, 0.5]]
        )
        params = PSOParams(w=0.7, c1=0.3, c2=0.6)
        recorder = _Recorder()
        self._optimize(
            recorder,
            population=3,
            num_iteration=3,
            initial_guesses=guesses,
            params=params,
            seed=7,
        )

        rng = np.random.Generator(np.random.MT19937(7))
        position = guesses.copy()
        velocity = rng.uniform(-1.0, 1.0, position.shape)
        reward = _quadratic(position)
        best_position, best_reward = position.copy(), reward.copy()
        global_position, global_reward = position[np.argmax(reward)], reward.max()
        for iteration in range(1, 4):
            r = rng.random((*position.shape, 2))
            velocity = (
                params.w * velocity
                + r[..., 0] * params.c1 * (best_position - position)
                + r[..., 1] * params.c2 * (global_position - position)
            )
            position = reflect_into_unit_interval(position + velocity)
            np.testing.assert_allclose(
                recorder.positions[iteration], position, atol=1e-12
            )
            reward = _quadratic(position)
            improved = reward > best_reward
            best_position[improved] = position[improved]
            best_reward[improved] = reward[improved]
            if reward.max() > global_reward:
                global_position, global_reward = (
                    position[np.argmax(reward)],
                    reward.max(),
                )
