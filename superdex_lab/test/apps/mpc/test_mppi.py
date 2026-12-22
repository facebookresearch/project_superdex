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
import threading
import unittest

import numpy as np
from apps.mpc.controller import OptimizerSettings
from apps.mpc.curves import create_curve, CurveParams, CurveType, ParametricCurve
from apps.mpc.mppi import MPPIOptimizer, MPPIParams
from apps.mpc.rollout import Evaluation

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
        seed: int | None = 5489,
        beta: float = 10.0,
        sigma: tuple[float, ...] = (),
        include_nominal: bool = True,
        clamp_parameters: bool = True,
        ou_beta: float = 0.0,
    ) -> tuple[np.ndarray, MPPIOptimizer]:
        curve = curve or _curve()
        optimizer = MPPIOptimizer(
            MPPIParams(
                beta=beta,
                sigma=sigma,
                include_nominal=include_nominal,
                clamp_parameters=clamp_parameters,
                noise_curve=noise_curve,
                ou_beta=ou_beta,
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
                ou_beta=0.0,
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
        optimizer = MPPIOptimizer(MPPIParams())
        self.addCleanup(optimizer.close)
        for beta in (-1.0, -math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, "beta"):
                MPPIOptimizer(MPPIParams(beta=beta))
            with self.assertRaisesRegex(ValueError, "beta"):
                optimizer.params = MPPIParams(beta=beta)
        self.assertEqual(MPPIParams(), optimizer.params)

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


class _SuccessRecorder(_Recorder):
    """Reports the candidates whose index is in ``successful`` as successful."""

    def __init__(self, reward_fn, successful: tuple[int, ...]) -> None:
        super().__init__(reward_fn)
        self.successful = successful

    def __call__(self, positions: np.ndarray) -> Evaluation:
        rewards = super().__call__(positions)
        successes = np.zeros(len(positions), dtype=bool)
        successes[list(self.successful)] = True
        return Evaluation(rewards, successes)


class MPPIExtensionsTest(unittest.TestCase):
    """Ornstein-Uhlenbeck perturbations, successes and settings updates."""

    _optimize = MPPITest._optimize

    def setUp(self) -> None:
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)

    @staticmethod
    def _reference_ou(
        rng: np.random.RandomState,
        samples: int,
        knots: int,
        sigma: np.ndarray,
        beta: float,
    ) -> np.ndarray:
        """The reference Ornstein-Uhlenbeck recurrence, on ``randn``."""
        noise = np.zeros((samples, knots, sigma.size))
        noise[:, 0, :] = rng.randn(samples, sigma.size) * sigma
        sigma_eps = np.sqrt(max(0.0, 1.0 - beta * beta))
        for knot in range(1, knots):
            eps = rng.randn(samples, sigma.size) * (sigma_eps * sigma)
            noise[:, knot, :] = beta * noise[:, knot - 1, :] + eps
        return noise

    def test_ou_perturbations_match_the_reference_recurrence_bitwise(self) -> None:
        curve = _curve(CurveType.PIECEWISE_CONSTANT, knots=5)
        sigma = np.array([0.1, 0.2])
        guess = np.linspace(-0.4, 0.4, curve.dimension)
        np.random.seed(123)
        state = np.random.get_state()
        reference = np.random.RandomState()
        reference.set_state(state)
        noise = self._reference_ou(reference, 7, 5, sigma, 0.85)
        recorder = _Recorder(lambda p: np.zeros(len(p)))
        self._optimize(
            recorder,
            curve=curve,
            initial_guesses=guess,
            population=8,
            seed=None,
            sigma=tuple(sigma),
            clamp_parameters=False,
            ou_beta=0.85,
        )
        positions = recorder.positions[0]
        np.testing.assert_array_equal(positions[0], guess)
        np.testing.assert_array_equal(positions[1:], guess + noise.reshape(7, -1))
        np.testing.assert_array_equal(np.random.get_state()[1], state[1])

    def test_zero_ou_beta_draws_independent_perturbations(self) -> None:
        sigma = np.array([0.1, 0.2])
        recorder = _Recorder()
        self._optimize(
            recorder, sigma=tuple(sigma), clamp_parameters=False, ou_beta=0.0
        )
        rng = np.random.Generator(np.random.MT19937(5489))
        expected = 0.5 + rng.normal(0.0, np.tile(sigma, (15, 2)).ravel()).reshape(15, 4)
        np.testing.assert_array_equal(recorder.positions[0][1:], expected)

    def test_ou_perturbations_allow_no_samples(self) -> None:
        recorder = _Recorder()
        self._optimize(recorder, population=1, sigma=(0.1,), ou_beta=0.5)
        np.testing.assert_array_equal(recorder.positions[0], np.full((1, 4), 0.5))

    def test_ou_perturbations_reject_sigma_varying_across_knots(self) -> None:
        with self.assertRaisesRegex(ValueError, "same sigma for every knot"):
            self._optimize(sigma=(0.1, 0.2, 0.3, 0.4), ou_beta=0.5)

    def test_check_validates_ou_before_optimizing(self) -> None:
        optimizer = MPPIOptimizer(MPPIParams(sigma=(0.1, 0.2, 0.3, 0.4), ou_beta=0.5))
        self.addCleanup(optimizer.close)
        with self.assertRaisesRegex(ValueError, "must divide the action dimension"):
            optimizer.check(OptimizerSettings(population=4), _curve())
        optimizer.params = MPPIParams(sigma=(0.1,), ou_beta=0.5)
        sine = _curve(CurveType.MULTI_SINE_WAVE_FIXED_FREQUENCY)
        with self.assertRaisesRegex(ValueError, "Bezier or piecewise"):
            optimizer.check(OptimizerSettings(population=4), sine)

    def test_ou_perturbations_are_correlated_along_knots(self) -> None:
        curve = _curve(CurveType.PIECEWISE_LINEAR, knots=6)
        recorder = _Recorder(lambda p: np.zeros(len(p)))
        self._optimize(
            recorder,
            curve=curve,
            population=20000,
            sigma=(0.1,),
            clamp_parameters=False,
            include_nominal=False,
            ou_beta=0.8,
        )
        noise = recorder.positions[0].reshape(-1, 6, 2) - 0.5
        np.testing.assert_allclose(noise.std(axis=0), 0.1, rtol=0.03)
        lag = np.corrcoef(noise[:, 2, 0], noise[:, 3, 0])[0, 1]
        self.assertAlmostEqual(lag, 0.8, delta=0.02)

    def test_ou_samples_are_clipped(self) -> None:
        recorder = _Recorder(lambda p: np.zeros(len(p)))
        self._optimize(
            recorder,
            curve=_curve(CurveType.BEZIER_CURVE, knots=4),
            population=64,
            sigma=(2.0,),
            ou_beta=0.5,
        )
        positions = recorder.positions[0]
        self.assertTrue(np.all((positions >= 0.0) & (positions <= 1.0)))
        self.assertTrue(np.any((positions == 0.0) | (positions == 1.0)))

    def test_invalid_ou_settings_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, r"ou_beta must be in \[0, 1\]"):
            MPPIOptimizer(MPPIParams(ou_beta=1.5))
        noise_curve = CurveParams(
            type=CurveType.PIECEWISE_LINEAR, control_limits=_LIMITS, number_of_knots=2
        )
        with self.assertRaisesRegex(ValueError, "noise curve"):
            MPPIOptimizer(MPPIParams(ou_beta=0.5, noise_curve=noise_curve))
        with self.assertRaisesRegex(ValueError, "ordered in time"):
            self._optimize(curve=_curve(CurveType.MULTI_SINE_WAVE), ou_beta=0.5)

    def test_successful_candidates_win(self) -> None:
        for name, beta in [("weighted", 0.5), ("predictive_sampling", math.inf)]:
            with self.subTest(name):
                try:
                    recorder = _SuccessRecorder(
                        lambda p: -np.arange(len(p), dtype=float), successful=(3, 5, 6)
                    )
                    result, optimizer = self._optimize(
                        recorder, population=8, sigma=(0.1,), beta=beta
                    )
                    positions, rewards = recorder.positions[0], recorder.rewards[0]
                    winners = [3, 5, 6]
                    if math.isinf(beta):
                        np.testing.assert_array_equal(result, positions[3])
                    else:
                        weights = np.exp(
                            beta * (rewards[winners] - rewards[winners].max())
                        )
                        np.testing.assert_allclose(
                            result, weights @ positions[winners] / weights.sum()
                        )
                    np.testing.assert_array_equal(
                        optimizer.sampled_successes, np.isin(np.arange(8), winners)
                    )
                finally:
                    self.doCleanups()
                    self.setUp()

    def test_ties_between_successes_go_to_the_lowest_index(self) -> None:
        recorder = _SuccessRecorder(lambda p: np.zeros(len(p)), successful=(4, 2))
        result, _ = self._optimize(recorder, population=8, sigma=(0.1,), beta=math.inf)
        np.testing.assert_array_equal(result, recorder.positions[0][2])

    def test_without_successes_the_best_candidate_wins(self) -> None:
        recorder = _SuccessRecorder(
            lambda p: -np.arange(len(p), dtype=float), successful=()
        )
        result, optimizer = self._optimize(
            recorder, population=8, sigma=(0.1,), beta=math.inf
        )
        np.testing.assert_array_equal(result, recorder.positions[0][0])
        np.testing.assert_array_equal(optimizer.sampled_successes, [False] * 8)

    def test_params_can_change_between_optimizations(self) -> None:
        optimizer = MPPIOptimizer(MPPIParams(sigma=(0.0,)))
        self.addCleanup(optimizer.close)
        recorder = _Recorder()
        settings = OptimizerSettings(population=4)
        optimizer.optimize(settings, _curve(), recorder, np.full(4, 0.5))
        np.testing.assert_array_equal(recorder.positions[0], 0.5)
        optimizer.params = MPPIParams(sigma=(0.1,))
        self.assertEqual(optimizer.params, MPPIParams(sigma=(0.1,)))
        optimizer.optimize(settings, _curve(), recorder, np.full(4, 0.5))
        self.assertTrue(np.any(recorder.positions[1][1:] != 0.5))

    def test_params_cannot_change_during_an_optimization(self) -> None:
        optimizer = MPPIOptimizer(MPPIParams(sigma=(0.1,)))
        self.addCleanup(optimizer.close)
        release = threading.Event()
        self.addCleanup(release.set)

        def evaluate(positions: np.ndarray) -> np.ndarray:
            release.wait()
            return np.zeros(len(positions))

        optimizer.optimize_async(
            OptimizerSettings(population=4), _curve(), evaluate, np.full(4, 0.5)
        )
        with self.assertRaisesRegex(RuntimeError, "in flight"):
            optimizer.params = MPPIParams()
        release.set()
        optimizer.join()

    def test_params_cannot_change_while_join_waits(self) -> None:
        optimizer = MPPIOptimizer(MPPIParams(sigma=(0.1,)))
        self.addCleanup(optimizer.close)

        def change_params(iteration: int, rewards: np.ndarray) -> None:
            optimizer.params = MPPIParams()

        with self.assertRaisesRegex(RuntimeError, "in flight"):
            optimizer.optimize(
                OptimizerSettings(population=4),
                _curve(),
                _Recorder(),
                np.full(4, 0.5),
                change_params,
            )
        self.assertFalse(optimizer.is_running)

    def test_params_update_rebuilds_the_noise_curve(self) -> None:
        optimizer = MPPIOptimizer(MPPIParams(sigma=(0.1,)))
        self.addCleanup(optimizer.close)
        optimizer.params = MPPIParams(
            sigma=(0.1,),
            clamp_parameters=False,
            include_nominal=False,
            noise_curve=CurveParams(
                type=CurveType.PIECEWISE_LINEAR,
                control_limits=_LIMITS,
                number_of_knots=2,
            ),
        )
        recorder = _Recorder(lambda p: np.zeros(len(p)))
        optimizer.optimize(
            OptimizerSettings(population=8),
            _curve(CurveType.PIECEWISE_LINEAR, knots=5),
            recorder,
            np.full(10, 0.5),
        )
        deltas = recorder.positions[0].reshape(-1, 5, 2) - 0.5
        np.testing.assert_allclose(np.diff(deltas, n=2, axis=1), 0.0, atol=1e-12)
