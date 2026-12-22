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

"""Characterization tests of the MPPI optimizer."""

import contextlib
import math
import unittest

import numpy as np
from apps.mpc.controller import OptimizerSettings
from apps.mpc.curves import create_curve, CurveParams, CurveType, ParametricCurve
from apps.mpc.mppi import MPPIOptimizer, MPPIParams

########################################################################################

_TARGET = np.array([0.2, 0.7, 0.4, 0.9])
_LIMITS = ((-1.0, 1.0, math.inf),) * 2
_DEFAULT_GUESS = object()


def _curve(curve_type: CurveType = CurveType.PIECEWISE_LINEAR, knots: int = 2):
    """Curve with 2 action dimensions: 4 parameters with the defaults."""
    return create_curve(
        CurveParams(type=curve_type, control_limits=_LIMITS, number_of_knots=knots)
    )


def _quadratic(positions: np.ndarray) -> np.ndarray:
    return -np.sum((positions - _TARGET) ** 2, axis=1)


class _Recorder:
    def __init__(self, reward_fn=_quadratic) -> None:
        self.reward_fn = reward_fn
        self.positions: list[np.ndarray] = []
        self.rewards: list[np.ndarray] = []

    def __call__(self, positions: np.ndarray) -> np.ndarray:
        rewards = np.asarray(self.reward_fn(positions), dtype=float)
        self.positions.append(positions.copy())
        self.rewards.append(rewards.copy())
        return rewards


class MPPITest(unittest.TestCase):
    def _optimize(
        self,
        recorder=None,
        curve: ParametricCurve | None = None,
        noise_curve: CurveParams | None = None,
        initial_guesses: np.ndarray | None | object = _DEFAULT_GUESS,
        population: int = 16,
        num_iteration: int = 1,
        seed: int = 5489,
        beta: float = 10.0,
        sigma: tuple[float, ...] = (),
        include_nominal: bool = True,
        clamp_parameters: bool = True,
    ) -> tuple[np.ndarray, MPPIOptimizer]:
        curve = curve or _curve()
        optimizer = MPPIOptimizer(
            MPPIParams(
                beta=beta,
                sigma=sigma,
                include_nominal=include_nominal,
                clamp_parameters=clamp_parameters,
                noise_curve=noise_curve,
            )
        )
        self.addCleanup(optimizer.close)
        if initial_guesses is _DEFAULT_GUESS:
            initial_guesses = np.full(curve.dimension, 0.5)
        result = optimizer.optimize(
            OptimizerSettings(
                population=population,
                num_iteration=num_iteration,
                seed=seed,
            ),
            curve,
            recorder or _Recorder(),
            initial_guesses,
        )
        return result, optimizer

    def test_history_records_every_iteration_and_replaces_the_last_run(self) -> None:
        recorder = _Recorder()
        optimizer = MPPIOptimizer(MPPIParams(sigma=(0.1,)))
        self.addCleanup(optimizer.close)
        for seed in (1, 2):
            optimizer.optimize(
                OptimizerSettings(population=8, num_iteration=2, seed=seed),
                _curve(),
                recorder,
                np.full(4, 0.5),
            )
        history = optimizer.history()
        np.testing.assert_array_equal(history.iterations, [0, 1, 2, 3])
        np.testing.assert_array_equal(
            history.reward_max, [r.max() for r in recorder.rewards]
        )
        self.assertFalse(np.array_equal(recorder.rewards[1], recorder.rewards[3]))
        np.testing.assert_array_equal(
            history.last_run_max, [r.max() for r in recorder.rewards[2:]]
        )

    def test_all_non_finite_rewards_raise(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "no finite reward"),
            ):
                self._optimize(_Recorder(lambda p, b=bad: np.full(len(p), b)))

    def test_non_finite_candidates_get_no_weight(self) -> None:
        def rewards(positions: np.ndarray) -> np.ndarray:
            values = -np.arange(len(positions), dtype=float)
            values[0] = math.nan
            values[1] = math.inf
            return values

        for beta in (0.5, math.inf):
            with self.subTest(beta=beta):
                recorder = _Recorder(rewards)
                result, _ = self._optimize(recorder, population=8, beta=beta)
                values, positions = recorder.rewards[0][2:], recorder.positions[0][2:]
                weights = np.exp(beta * (values - values.max()))
                expected = (
                    positions[0]
                    if math.isinf(beta)
                    else weights @ positions / weights.sum()
                )
                np.testing.assert_allclose(result, expected)

    def test_check_rejects_unusable_settings_before_any_rollout(self) -> None:
        curve = _curve()
        for name, params, population, message in (
            ("sigma_size", MPPIParams(sigma=(0.1, 0.2, 0.3)), 16, "divide"),
            ("rejection_sigma", MPPIParams(sigma=(1.5,)), 16, "at most 1"),
        ):
            with self.subTest(name):
                optimizer = MPPIOptimizer(params)
                self.addCleanup(optimizer.close)
                with self.assertRaisesRegex(ValueError, message):
                    optimizer.check(OptimizerSettings(population=population), curve)
        unclamped = MPPIOptimizer(MPPIParams(sigma=(1.5,), clamp_parameters=False))
        self.addCleanup(unclamped.close)
        unclamped.check(OptimizerSettings(), curve)

    def test_defaults(self) -> None:
        self.assertEqual(
            MPPIParams(),
            MPPIParams(
                beta=10.0,
                sigma=(),
                include_nominal=True,
                clamp_parameters=True,
                noise_curve=None,
            ),
        )

    # Reward differences between candidates are ~sigma^2, hence a large finite beta.
    def test_converges_on_a_quadratic(self) -> None:
        for name, beta in [("weighted", 200.0), ("predictive_sampling", math.inf)]:
            with self.subTest(name):
                result, _ = self._optimize(
                    population=64, num_iteration=30, sigma=(0.1,), beta=beta
                )
                np.testing.assert_allclose(result, _TARGET, atol=0.05)

    def test_is_deterministic_for_a_seed(self) -> None:
        first, _ = self._optimize(num_iteration=3, seed=3)
        second, _ = self._optimize(num_iteration=3, seed=3)
        other, _ = self._optimize(num_iteration=3, seed=4)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other))

    def test_guesses_are_evaluated_unperturbed_every_iteration(self) -> None:
        guesses = np.array([[0.5, 0.5, 0.5, 0.5], [0.1, 1.5, 0.3, -0.2]])
        recorder = _Recorder()
        self._optimize(recorder, num_iteration=3, initial_guesses=guesses)
        for positions in recorder.positions:
            np.testing.assert_array_equal(positions[:2], np.clip(guesses, 0.0, 1.0))

    def test_without_nominal_every_candidate_is_perturbed(self) -> None:
        recorder = _Recorder()
        self._optimize(recorder, include_nominal=False)
        self.assertFalse(np.any(np.all(recorder.positions[0] == 0.5, axis=1)))

    def test_rejection_sampling_keeps_candidates_in_unit_interval(self) -> None:
        recorder = _Recorder()
        self._optimize(
            recorder,
            population=64,
            initial_guesses=np.array([0.0, 1.0, 0.02, 0.98]),
            sigma=(1.0,),
        )
        positions = recorder.positions[0]
        self.assertTrue(np.all((positions >= 0.0) & (positions <= 1.0)))
        # Resampled, not clipped: perturbed candidates never land on the bounds.
        samples = positions[1:]
        self.assertTrue(np.all((samples > 0.0) & (samples < 1.0)))

    def test_without_clamping_candidates_leave_unit_interval(self) -> None:
        recorder = _Recorder()
        self._optimize(
            recorder,
            population=64,
            initial_guesses=np.full(4, 1.5),
            sigma=(1.0,),
            clamp_parameters=False,
            include_nominal=False,
            beta=math.inf,
        )
        positions = recorder.positions[0]
        self.assertTrue(np.any((positions < 0.0) | (positions > 1.0)))
        self.assertTrue(np.any(positions > 1.5))

    def test_initial_solution_is_clamped(self) -> None:
        result, _ = self._optimize(
            initial_guesses=np.array([1.5, -0.5, 0.5, 0.5]),
            sigma=(0.0,),
            include_nominal=False,
        )
        np.testing.assert_array_equal(result, [1.0, 0.0, 0.5, 0.5])

    def test_sigma_is_cycled_over_parameters(self) -> None:
        recorder = _Recorder()
        self._optimize(recorder, sigma=(0.0, 0.2), include_nominal=False)
        positions = recorder.positions[0]
        np.testing.assert_array_equal(positions[:, [0, 2]], 0.5)
        self.assertTrue(np.all(positions[:, [1, 3]] != 0.5))

    def test_invalid_sigma_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "divide dimension"):
            self._optimize(sigma=(0.1, 0.1, 0.1))
        with self.assertRaisesRegex(ValueError, "non-negative and finite"):
            self._optimize(sigma=(-0.1,))
        with self.assertRaisesRegex(ValueError, "non-negative and finite"):
            self._optimize(sigma=(math.inf,))

    def test_guess_is_mandatory(self) -> None:
        with self.assertRaisesRegex(ValueError, "initial guess must be provided"):
            self._optimize(initial_guesses=None)

    def test_finite_beta_averages_with_reward_weights(self) -> None:
        recorder = _Recorder(lambda p: -np.arange(len(p), dtype=float))
        beta = 0.5
        iterations = []
        optimizer = MPPIOptimizer(MPPIParams(beta=beta, sigma=(0.1,)))
        self.addCleanup(optimizer.close)
        guesses = np.full(4, 0.5)
        result = optimizer.optimize(
            OptimizerSettings(population=8),
            _curve(),
            recorder,
            guesses,
            lambda iteration, rewards: iterations.append((iteration, rewards.copy())),
        )
        rewards, positions = recorder.rewards[0], recorder.positions[0]
        weights = np.exp(beta * (rewards - rewards.max()))
        np.testing.assert_allclose(result, weights @ positions / weights.sum())
        np.testing.assert_array_equal(optimizer.sampled_rewards, rewards)
        np.testing.assert_array_equal(optimizer.sampled_parameters, positions)
        self.assertEqual(iterations[0][0], 0)
        np.testing.assert_array_equal(iterations[0][1], rewards)

    def test_infinite_beta_selects_the_best_candidate(self) -> None:
        recorder = _Recorder()
        result, optimizer = self._optimize(recorder, beta=math.inf, sigma=(0.2,))
        rewards, positions = recorder.rewards[0], recorder.positions[0]
        np.testing.assert_array_equal(result, positions[np.argmax(rewards)])
        np.testing.assert_array_equal(optimizer.sampled_rewards, rewards)

    def test_iterations_start_from_the_updated_solution(self) -> None:
        recorder = _Recorder()
        guess = np.zeros(4)
        self._optimize(
            recorder,
            initial_guesses=guess,
            num_iteration=2,
            beta=math.inf,
            sigma=(0.3,),
            include_nominal=False,
            clamp_parameters=False,
        )
        best = recorder.positions[0][np.argmax(recorder.rewards[0])]
        center = recorder.positions[1].mean(axis=0)
        self.assertLess(np.linalg.norm(center - best), np.linalg.norm(center - guess))

    def test_invalid_beta_raises(self) -> None:
        for beta in (-1.0, -math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, "beta"):
                MPPIOptimizer(MPPIParams(beta=beta))

    def test_noise_curve_shapes_the_perturbations(self) -> None:
        curve = _curve(CurveType.PIECEWISE_LINEAR, knots=5)
        noise_curve = CurveParams(
            type=CurveType.PIECEWISE_LINEAR, control_limits=_LIMITS, number_of_knots=2
        )
        recorder = _Recorder(lambda p: np.zeros(len(p)))
        self._optimize(
            recorder,
            curve=curve,
            noise_curve=noise_curve,
            sigma=(0.1,),
            clamp_parameters=False,
            include_nominal=False,
        )
        deltas = recorder.positions[0].reshape(-1, 5, 2) - 0.5
        self.assertTrue(np.any(deltas != 0.0))
        np.testing.assert_allclose(np.diff(deltas, n=2, axis=1), 0.0, atol=1e-12)

    def test_noise_curve_does_not_mutate_the_input_curve(self) -> None:
        noise_curve = CurveParams(
            type=CurveType.PIECEWISE_LINEAR, control_limits=_LIMITS, number_of_knots=2
        )
        for reward in (0.0, math.nan):
            with self.subTest(reward=reward):
                curve = _curve(CurveType.PIECEWISE_LINEAR, knots=5)
                original = np.linspace(0.1, 0.9, curve.dimension)
                curve.set_parameters(original)
                recorder = _Recorder(lambda p, reward=reward: np.full(len(p), reward))
                error = (
                    self.assertRaisesRegex(ValueError, "no finite reward")
                    if math.isnan(reward)
                    else contextlib.nullcontext()
                )
                with error:
                    self._optimize(
                        recorder, curve=curve, noise_curve=noise_curve, sigma=(0.1,)
                    )
                np.testing.assert_array_equal(curve.parameters, original)

    def test_noise_curve_samples_are_clipped(self) -> None:
        curve = _curve(CurveType.PIECEWISE_LINEAR, knots=5)
        noise_curve = CurveParams(
            type=CurveType.PIECEWISE_LINEAR, control_limits=_LIMITS, number_of_knots=2
        )
        recorder = _Recorder(lambda p: np.zeros(len(p)))
        self._optimize(recorder, curve=curve, noise_curve=noise_curve, sigma=(2.0,))
        positions = recorder.positions[0]
        self.assertTrue(np.all((positions >= 0.0) & (positions <= 1.0)))

    def test_sigma_divides_the_noise_curve_dimension(self) -> None:
        noise_curve = CurveParams(
            type=CurveType.PIECEWISE_LINEAR, control_limits=_LIMITS, number_of_knots=2
        )
        with self.assertRaisesRegex(ValueError, "divide dimension"):
            self._optimize(noise_curve=noise_curve, sigma=(0.1, 0.1, 0.1))

    def test_noise_curve_requires_add_noise_support(self) -> None:
        curve = _curve(CurveType.MULTI_SINE_WAVE)
        noise_curve = CurveParams(
            type=CurveType.PIECEWISE_LINEAR, control_limits=_LIMITS, number_of_knots=2
        )
        with self.assertRaisesRegex(ValueError, "not supported"):
            self._optimize(curve=curve, noise_curve=noise_curve)

    def test_noise_curve_dimension_must_match(self) -> None:
        noise_curve = CurveParams(
            type=CurveType.PIECEWISE_LINEAR,
            control_limits=_LIMITS[:1],
            number_of_knots=2,
        )
        with self.assertRaisesRegex(ValueError, "target dimension"):
            self._optimize(noise_curve=noise_curve)
