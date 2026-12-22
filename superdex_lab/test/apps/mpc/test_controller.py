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

"""Tests of the MPC optimizer protocol and the receding-horizon controller (ported from
the mochi_mpc binding tests and MPCControlBase behavior)."""

import concurrent.futures
import dataclasses
import functools
import math
import threading
import unittest
from unittest import mock

import gymnasium as gym
import numpy as np
from apps.mpc import controller as controller_module
from apps.mpc.controller import (
    evaluate_candidates,
    make_generator,
    MPCController,
    Optimizer,
    OptimizerSettings,
    PlanResult,
    Schedule,
)
from apps.mpc.curves import CurveParams, CurveType, ParametricCurve, transfer_by_refit
from apps.mpc.mppi import MPPIOptimizer, MPPIParams
from apps.mpc.pso import ParticleSwarmOptimizer, PSOParams
from apps.mpc.rollout import (
    curve_actions,
    Evaluation,
    rollout_steps,
    RolloutEvaluator,
    RolloutScoring,
)
from test.apps.mpc.toy_env import (
    _bezier,
    _BEZIER,
    _DIM,
    _DT,
    _LIMITS,
    _point_mass_fn,
    _reference_return,
    FaultyPointMassEnv,
    PointMassEnv,
)

########################################################################################


class _RecordingOptimizer(Optimizer):
    """Evaluates the first guess, records it, and returns it plus ``delta``. With
    ``gate``, optimizations after the first wait for it."""

    def __init__(
        self,
        delta: float = 0.01,
        fail_on_call: int | None = None,
        gate: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self.delta = delta
        self.fail_on_call = fail_on_call
        self.gate = gate
        self.calls: list[tuple[np.ndarray, float, ParametricCurve]] = []

    def _run(
        self, settings, curve, evaluate, initial_guesses, callback, rng
    ) -> np.ndarray:
        if self.gate is not None and self.calls:
            self.gate.wait()
        if self.fail_on_call == len(self.calls):
            self.calls.append((np.zeros(0), 0.0, curve))
            raise RuntimeError("optimization failed")
        guesses = self._split_initial_guesses(
            settings, initial_guesses, curve.dimension, mandatory=False
        )
        guess = curve.parameters if len(guesses) == 0 else guesses[0]
        reward = float(evaluate(guess[None])[0])
        recorded = np.zeros(0) if len(guesses) == 0 else guess.copy()
        self.calls.append((recorded, reward, curve))
        return guess + self.delta


########################################################################################


class _DrawingOptimizer(Optimizer):
    """Returns the first parameters' worth of normal draws of its sampling generator,
    drawn once `start` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.start = threading.Event()

    def _run(
        self, settings, curve, evaluate, initial_guesses, callback, rng
    ) -> np.ndarray:
        self.start.wait()
        return rng.standard_normal(curve.dimension)


########################################################################################


class SettingsTest(unittest.TestCase):
    def test_optimizer_defaults(self) -> None:
        self.assertEqual(
            OptimizerSettings(),
            OptimizerSettings(population=64, num_iteration=1, seed=5489),
        )

    def test_schedule_defaults(self) -> None:
        self.assertEqual(
            Schedule(),
            Schedule(
                mode="online",
                replan_every=1,
                in_opt=False,
                asynchronous=True,
                warm_start=True,
                initial_guess=0.5,
                reset_seed=0,
            ),
        )

    def test_settings_are_copied_not_shared(self) -> None:
        settings = OptimizerSettings(population=8)
        changed = dataclasses.replace(settings, population=16)
        self.assertEqual((settings.population, changed.population), (8, 16))

    def test_split_initial_guesses(self) -> None:
        settings = OptimizerSettings(population=3)
        np.testing.assert_array_equal(
            Optimizer._split_initial_guesses(
                settings, np.arange(6.0), 2, mandatory=True
            ),
            [[0, 1], [2, 3], [4, 5]],
        )
        empty = Optimizer._split_initial_guesses(
            OptimizerSettings(), None, 2, mandatory=False
        )
        self.assertEqual(empty.shape, (0, 2))

    def test_split_initial_guesses_validation(self) -> None:
        cases = [
            (
                OptimizerSettings(population=0),
                None,
                2,
                False,
                "Population must be positive",
            ),
            (OptimizerSettings(), None, 0, False, "dimension must be positive"),
            (OptimizerSettings(), np.zeros(3), 2, False, "multiple of dimension"),
            (OptimizerSettings(), None, 2, True, "initial guess must be provided"),
            (
                OptimizerSettings(population=1),
                np.zeros(4),
                2,
                False,
                "must not exceed population",
            ),
        ]
        for settings, guesses, dimension, mandatory, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                Optimizer._split_initial_guesses(
                    settings, guesses, dimension, mandatory
                )


class SamplingGeneratorTest(unittest.TestCase):
    def setUp(self) -> None:
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)

    def test_integer_seeds_create_a_mersenne_twister_generator(self) -> None:
        expected = np.random.Generator(np.random.MT19937(3)).standard_normal(4)
        np.testing.assert_array_equal(make_generator(3).standard_normal(4), expected)

    def test_none_copies_the_global_stream_and_leaves_it_untouched(self) -> None:
        np.random.seed(123)
        np.random.randn()  # Leaves a cached Gaussian in the legacy state.
        state = np.random.get_state()
        draws = make_generator(None).standard_normal((3, 2))
        after = np.random.get_state()
        self.assertEqual(state[2:], after[2:])
        np.testing.assert_array_equal(state[1], after[1])
        np.testing.assert_array_equal(draws, np.random.randn(3, 2))

    def test_global_stream_is_captured_at_launch(self) -> None:
        optimizer = _DrawingOptimizer()
        self.addCleanup(optimizer.close)
        self.addCleanup(optimizer.start.set)
        curve = _bezier(np.full(8, 0.5))
        np.random.seed(123)
        expected = np.random.RandomState(123).standard_normal(8)
        optimizer.optimize_async(
            OptimizerSettings(seed=None), curve, lambda p: np.zeros(len(p)), None
        )
        # The worker draws only after the reseed, so a generator created on the
        # worker would see the 999 stream.
        np.random.seed(999)
        optimizer.start.set()
        np.testing.assert_array_equal(optimizer.join(), expected)

    def test_evaluations_report_successes(self) -> None:
        positions = np.zeros((2, 1))
        evaluation = evaluate_candidates(
            lambda p: Evaluation(np.array([1.0, 2.0]), np.array([True, False])),
            positions,
        )
        np.testing.assert_array_equal(evaluation.successes, [True, False])
        self.assertIsNone(
            evaluate_candidates(lambda p: np.zeros(2), positions).successes
        )
        for bad in (np.array([1, 0]), np.array([True])):
            with self.assertRaisesRegex(ValueError, "successes"):
                evaluate_candidates(
                    lambda p, b=bad: Evaluation(np.zeros(2), b), positions
                )


class OptimizerTest(unittest.TestCase):
    def test_async_protocol(self) -> None:
        optimizer = _RecordingOptimizer()
        self.addCleanup(optimizer.close)
        curve = _bezier(np.full(8, 0.5))
        settings = OptimizerSettings()
        release = threading.Event()
        # Runs before optimizer.close, so a failed assertion cannot block its shutdown.
        self.addCleanup(release.set)

        def evaluate(parameters: np.ndarray) -> np.ndarray:
            release.wait()
            return np.zeros(len(parameters))

        with self.assertRaisesRegex(RuntimeError, "no optimization in flight"):
            optimizer.join()
        optimizer.optimize_async(settings, curve, evaluate, curve.parameters)
        self.assertTrue(optimizer.is_running)
        with self.assertRaisesRegex(RuntimeError, "in flight"):
            optimizer.optimize_async(settings, curve, evaluate, curve.parameters)
        release.set()
        np.testing.assert_allclose(optimizer.join(), np.full(8, 0.51))
        self.assertFalse(optimizer.is_running)

    def test_curve_is_copied(self) -> None:
        optimizer = _RecordingOptimizer()
        self.addCleanup(optimizer.close)
        curve = _bezier(np.full(8, 0.5))
        settings = OptimizerSettings()
        optimizer.optimize(
            settings, curve, lambda p: np.zeros(len(p)), curve.parameters
        )
        self.assertIsNot(optimizer.calls[0][2], curve)

    def test_errors_surface_on_join(self) -> None:
        optimizer = _RecordingOptimizer(fail_on_call=0)
        self.addCleanup(optimizer.close)
        curve = _bezier(np.full(8, 0.5))
        settings = OptimizerSettings()
        optimizer.optimize_async(
            settings, curve, lambda p: np.zeros(len(p)), curve.parameters
        )
        with self.assertRaisesRegex(RuntimeError, "optimization failed"):
            optimizer.join()
        self.assertFalse(optimizer.is_running)

    def test_interrupted_join_keeps_the_optimization_tracked(self) -> None:
        optimizer = _RecordingOptimizer()
        self.addCleanup(optimizer.close)
        curve = _bezier(np.full(8, 0.5))
        release = threading.Event()
        self.addCleanup(release.set)
        optimizer.optimize_async(
            OptimizerSettings(),
            curve,
            lambda p: (release.wait(), np.zeros(len(p)))[1],
            curve.parameters,
        )
        with mock.patch.object(
            concurrent.futures.Future, "result", side_effect=KeyboardInterrupt
        ):
            with self.assertRaises(KeyboardInterrupt):
                optimizer.join()
        self.assertTrue(optimizer.is_running)
        release.set()
        np.testing.assert_allclose(optimizer.join(), np.full(8, 0.51))
        self.assertFalse(optimizer.is_running)

    def test_reuse_after_close_raises(self) -> None:
        optimizer = _RecordingOptimizer()
        optimizer.close()
        curve = _bezier(np.full(8, 0.5))
        with self.assertRaisesRegex(RuntimeError, "after close"):
            optimizer.optimize_async(
                OptimizerSettings(), curve, lambda p: np.zeros(len(p)), None
            )

    def test_history_records_every_evaluation(self) -> None:
        optimizer = _RecordingOptimizer()
        self.addCleanup(optimizer.close)
        curve = _bezier(np.full(8, 0.5))
        clock = mock.Mock(perf_counter=mock.Mock(side_effect=[0.0, 0.5, 1.0, 1.25]))
        with mock.patch.object(controller_module, "time", clock):
            for reward in (3.0, -1.0):
                optimizer.optimize(
                    OptimizerSettings(),
                    curve,
                    lambda p, r=reward: np.full(len(p), r),
                    curve.parameters,
                )

        history = optimizer.history()
        np.testing.assert_array_equal(history.iterations, [0, 1])
        np.testing.assert_allclose(history.seconds, [0.5, 0.25])
        np.testing.assert_allclose(history.total_seconds, [0.5, 0.75])
        np.testing.assert_array_equal(history.reward_max, [3.0, -1.0])
        np.testing.assert_array_equal(history.reward_min, [3.0, -1.0])
        self.assertEqual(np.int64, history.iterations.dtype)
        np.testing.assert_array_equal(history.last_run_max, [-1.0])
        np.testing.assert_array_equal(history.last_run_mean, [-1.0])
        np.testing.assert_array_equal(history.last_run_min, [-1.0])

    def test_history_is_readable_during_an_optimization(self) -> None:
        optimizer = _RecordingOptimizer()
        self.addCleanup(optimizer.close)
        curve = _bezier(np.full(8, 0.5))
        release = threading.Event()
        self.addCleanup(release.set)

        def evaluate(parameters: np.ndarray) -> np.ndarray:
            release.wait()
            return np.zeros(len(parameters))

        optimizer.optimize_async(OptimizerSettings(), curve, evaluate, curve.parameters)
        history = optimizer.history()
        self.assertEqual(0, len(history.iterations))
        self.assertEqual(0, len(history.last_run_max))
        release.set()
        optimizer.join()
        self.assertEqual(1, len(optimizer.history().iterations))

    def test_failed_submit_leaves_the_optimizer_idle(self) -> None:
        optimizer = _RecordingOptimizer()
        curve = _bezier(np.full(8, 0.5))
        optimizer.close()
        with self.assertRaises(RuntimeError):
            optimizer.optimize_async(
                OptimizerSettings(), curve, lambda p: np.zeros(len(p)), None
            )
        self.assertFalse(optimizer.is_running)

    def test_history_shows_the_optimization_in_flight(self) -> None:
        first_done, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        class _TwoEvaluations(_RecordingOptimizer):
            def _run(self, settings, curve, evaluate, initial_guesses, callback, rng):
                evaluate(curve.parameters[None])
                first_done.set()
                release.wait()
                return super()._run(
                    settings, curve, evaluate, initial_guesses, callback, rng
                )

        optimizer = _TwoEvaluations()
        self.addCleanup(optimizer.close)
        curve = _bezier(np.full(8, 0.5))
        release.set()
        optimizer.optimize(
            OptimizerSettings(), curve, lambda p: np.full(len(p), 7.0), curve.parameters
        )
        release.clear()
        first_done.clear()
        optimizer.optimize_async(
            OptimizerSettings(), curve, lambda p: np.full(len(p), 3.0), curve.parameters
        )
        self.assertTrue(first_done.wait(timeout=10))
        history = optimizer.history()
        np.testing.assert_array_equal(history.reward_max, [7.0, 7.0, 3.0])
        # The completed optimization stays the last run until the new one finishes.
        np.testing.assert_array_equal([7.0, 7.0], history.last_run_max)
        release.set()
        optimizer.join()
        np.testing.assert_array_equal([3.0, 3.0], optimizer.history().last_run_max)

    def test_history_window_is_bounded(self) -> None:
        class _TwoIterationWindow(_RecordingOptimizer):
            HISTORY_WINDOW = 2

        optimizer = _TwoIterationWindow()
        self.addCleanup(optimizer.close)
        curve = _bezier(np.full(8, 0.5))
        for _ in range(3):
            optimizer.optimize(
                OptimizerSettings(), curve, lambda p: np.ones(len(p)), curve.parameters
            )
        np.testing.assert_array_equal(optimizer.history().iterations, [1, 2])


class MPCControllerTest(unittest.TestCase):
    def _controller(self, optimizer: Optimizer, **kwargs) -> MPCController:
        schedule = kwargs.pop("schedule", None)
        if schedule is None:
            schedule = Schedule(
                initial_guess=kwargs.pop("initial_guess", np.linspace(0.2, 0.8, 8))
            )
        controller = MPCController(
            kwargs.pop("env_fn", _point_mass_fn()),
            optimizer,
            kwargs.pop("curve_params", _BEZIER),
            kwargs.pop("settings", OptimizerSettings(population=2)),
            schedule,
            num_envs=2,
            **kwargs,
        )
        self.addCleanup(controller.close)
        return controller

    def _env(self) -> PointMassEnv:
        env = PointMassEnv(dim=_DIM)
        env.reset(seed=0)
        return env

    def test_bootstrap_optimizes_synchronously_then_launches(self) -> None:
        optimizer = _RecordingOptimizer()
        initial = np.linspace(0.2, 0.8, 8)
        controller = self._controller(optimizer, initial_guess=initial)
        env = self._env()
        action = controller.act(env)
        controller.reset()  # Wait for the launched optimization.

        self.assertEqual(len(optimizer.calls), 2)
        np.testing.assert_allclose(optimizer.calls[0][0], initial)
        np.testing.assert_allclose(optimizer.calls[1][0], initial + 0.01)
        np.testing.assert_allclose(action, _bezier(initial + 0.01).apply_control(0.0))
        self.assertAlmostEqual(
            optimizer.calls[0][1], _reference_return(_bezier(initial), np.zeros((0, 2)))
        )

    def test_stale_stride_rebases_the_result_when_installed(self) -> None:
        optimizer = _RecordingOptimizer()
        controller = self._controller(
            optimizer,
            schedule=Schedule(replan_every=2, initial_guess=np.linspace(0.2, 0.8, 8)),
        )
        env = self._env()
        actions = []
        for _ in range(3):
            actions.append(controller.act(env))
            env.step(actions[-1])
        plan_step = controller.plan_step
        optimizer.join()  # Wait for the launched optimization.

        self.assertEqual(len(optimizer.calls), 3)
        # The optimization launched at step 0 is installed at step 2 and applied from
        # its third step, as its rollouts started two steps before.
        installed = _bezier(optimizer.calls[1][0] + 0.01)
        np.testing.assert_allclose(controller.curve.parameters, installed.parameters)
        self.assertEqual(3, plan_step)
        np.testing.assert_allclose(actions[2], installed.apply_control(2 * _DT))
        # The next optimization is warm-started from the plan re-based to step 2.
        guess = installed.copy()
        guess.shift_time_offset(2 * _DT)
        np.testing.assert_allclose(optimizer.calls[2][0], guess.parameters)

    def test_in_opt_stride_pre_rolls_and_is_not_rebased(self) -> None:
        optimizer = _RecordingOptimizer()
        initial = np.linspace(0.2, 0.8, 8)
        controller = self._controller(
            optimizer,
            schedule=Schedule(replan_every=2, in_opt=True, initial_guess=initial),
        )
        env = self._env()
        for _ in range(3):
            env.step(controller.act(env))

        committed = _bezier(initial + 0.01)
        guess = committed.copy()
        guess.shift_time_offset(2 * _DT)
        np.testing.assert_allclose(optimizer.calls[1][0], guess.parameters)
        pre_roll = curve_actions(committed, 2, _DT)
        self.assertAlmostEqual(
            optimizer.calls[1][1], _reference_return(guess, pre_roll), places=12
        )
        np.testing.assert_allclose(controller.curve.parameters, guess.parameters + 0.01)
        self.assertEqual(1, controller.plan_step)

    def test_horizon_switch_transfers_and_bootstraps(self) -> None:
        optimizer = _RecordingOptimizer()
        transfers = []

        def transfer(old: ParametricCurve, new: ParametricCurve) -> None:
            transfers.append((old, new))
            new.set_parameters(old.parameters)

        controller = self._controller(optimizer, transfer_parameters=transfer)
        env = self._env()
        env.step(controller.act(env))
        first = controller.curve
        short = dataclasses.replace(_BEZIER, horizon=0.25)
        controller.set_curve_params(short)
        env.step(controller.act(env))
        optimizer.join()  # Wait for the launched optimization.

        self.assertEqual(len(transfers), 1)
        # The applied plan is transferred as re-based to the current step.
        rebased = first.copy()
        rebased.shift_time_offset(_DT)
        np.testing.assert_allclose(transfers[0][0].parameters, rebased.parameters)
        self.assertEqual(controller.curve.params.horizon, 0.25)
        self.assertEqual(len(optimizer.calls), 4)  # Bootstrapped again.
        self.assertEqual(optimizer.calls[2][2].params.horizon, 0.25)

        controller.set_curve_params(_BEZIER)
        env.step(controller.act(env))
        self.assertIs(controller.curve, first)  # Curves are cached by horizon.
        self.assertEqual(len(transfers), 2)

    def test_curves_cannot_be_switched_in_pre_optimize_mode(self) -> None:
        controller = self._controller(
            _RecordingOptimizer(), schedule=Schedule(mode="pre_optimize")
        )
        with self.assertRaisesRegex(ValueError, "only be switched in online mode"):
            controller.set_curve_params(dataclasses.replace(_BEZIER, horizon=0.25))

    def test_knot_plans_are_replayed_without_resampling(self) -> None:
        # With a control step below half the knot spacing, per-step shifting of a
        # piecewise constant curve would never leave its first knot.
        params = CurveParams(
            type=CurveType.PIECEWISE_CONSTANT,
            control_limits=_LIMITS,
            horizon=0.5,
            number_of_knots=3,
        )
        parameters = np.array([0.1, 0.2, 0.5, 0.6, 0.8, 0.9])
        controller = self._controller(
            _RecordingOptimizer(),
            curve_params=params,
            schedule=Schedule(mode="pre_optimize"),
            preoptimized_parameters=parameters,
        )
        env = self._env()
        actions = [controller.act(env) for _ in range(12)]
        expected = curve_actions(_bezier(parameters, params), 12, _DT)
        np.testing.assert_array_equal(actions, expected)
        self.assertEqual(3, len({tuple(a) for a in actions}))

    def test_advance_seed_offsets_each_optimization_until_reset(self) -> None:
        for advance, offsets in ((False, [0] * 5), (True, [0, 1, 2, 0, 1])):
            with self.subTest(advance=advance):
                optimizer = _RecordingOptimizer()
                seeds: list[int] = []
                run = optimizer._run

                def recording_run(settings, *args, run=run, seeds=seeds):
                    seeds.append(settings.seed)
                    return run(settings, *args)

                optimizer._run = recording_run
                controller = MPCController(
                    _point_mass_fn(),
                    optimizer,
                    _BEZIER,
                    OptimizerSettings(population=2, advance_seed=advance),
                    Schedule(replan_every=1, initial_guess=0.5),
                    num_envs=2,
                )
                self.addCleanup(controller.close)
                env = self._env()
                controller.act(env)
                controller.act(env)
                controller.reset()
                controller.act(env)
                controller.close()
                self.assertEqual([5489 + offset for offset in offsets], seeds)

    def test_last_step_launches_no_further_optimization(self) -> None:
        optimizer = _RecordingOptimizer()
        controller = self._controller(optimizer)
        env = self._env()
        controller.act(env, last=True)
        controller.close()
        self.assertEqual(1, len(optimizer.calls))

    def test_online_pso_drives_the_point_mass_to_its_target(self) -> None:
        controller = MPCController(
            _point_mass_fn(),
            ParticleSwarmOptimizer(PSOParams()),
            _BEZIER,
            OptimizerSettings(population=16, num_iteration=10),
            Schedule(replan_every=2, initial_guess=0.5),
            num_envs=2,
        )
        self.addCleanup(controller.close)
        env = self._env()
        num_steps = 30
        distances = []
        for step in range(num_steps):
            env.step(controller.act(env, last=step + 1 == num_steps))
            distances.append(float(np.max(np.abs(env.position - 0.25))))
        # Starting at 0, the target 0.25 is 5 steps away at full speed. Once there, the
        # small population leaves a steady-state error of a few hundredths.
        reached = next(i for i, d in enumerate(distances) if d < 0.02)
        self.assertLessEqual(reached, 8, distances)
        self.assertLess(max(distances[reached:]), 0.05, distances)

    def test_horizon_switch_requires_a_transfer(self) -> None:
        controller = self._controller(_RecordingOptimizer())
        env = self._env()
        controller.act(env)
        with self.assertRaises(NotImplementedError):
            controller.set_curve_params(dataclasses.replace(_BEZIER, horizon=0.25))
        controller.act(env)

    def test_invalid_switches_keep_the_current_curve(self) -> None:
        controller = self._controller(
            _RecordingOptimizer(), transfer_parameters=transfer_by_refit
        )
        env = self._env()
        controller.act(env)
        curve = controller.curve
        with self.assertRaisesRegex(ValueError, "replan window"):
            controller.set_curve_params(dataclasses.replace(_BEZIER, horizon=_DT))
        with self.assertRaisesRegex(ValueError, "number_of_knots"):
            controller.set_curve_params(dataclasses.replace(_BEZIER, number_of_knots=2))
        controller.act(env)
        self.assertIs(curve, controller.curve)

    def test_failed_refit_cancels_curve_switch(self) -> None:
        optimizer = _RecordingOptimizer()
        controller = self._controller(optimizer, transfer_parameters=transfer_by_refit)
        env = self._env()
        env.step(controller.act(env))
        active = controller.curve
        controller.set_curve_params(
            dataclasses.replace(_BEZIER, type=CurveType.MULTI_SINE_WAVE)
        )

        with self.assertRaisesRegex(ValueError, "add_noise"):
            controller.act(env)

        self.assertIs(active, controller.curve)
        self.assertTrue(optimizer.is_running)
        env.step(controller.act(env))
        self.assertIs(active, controller.curve)

    def test_bad_window_queued_before_prepare_cancels_switch(self) -> None:
        controller = self._controller(
            _RecordingOptimizer(), transfer_parameters=transfer_by_refit
        )
        env = self._env()
        active = controller.curve
        controller.set_curve_params(dataclasses.replace(_BEZIER, horizon=_DT))

        with self.assertRaisesRegex(ValueError, "replan window"):
            controller.prepare(env)

        env.step(controller.act(env))
        self.assertIs(active, controller.curve)

    def test_curve_switch_checks_optimizer_before_queueing(self) -> None:
        optimizer = MPPIOptimizer(MPPIParams(sigma=(0.1,) * 4))
        transfer = mock.Mock()
        controller = self._controller(optimizer, transfer_parameters=transfer)
        env = self._env()
        controller.prepare(env)
        curve = controller.curve
        incompatible = dataclasses.replace(_BEZIER, number_of_knots=3)
        with self.assertRaisesRegex(ValueError, "Sigma size must divide dimension"):
            controller.set_curve_params(incompatible)
        controller.act(env, last=True)
        self.assertIs(curve, controller.curve)
        transfer.assert_not_called()

    def test_optimization_errors_surface_at_the_next_boundary(self) -> None:
        optimizer = _RecordingOptimizer(fail_on_call=1)
        controller = self._controller(optimizer)
        env = self._env()
        env.step(controller.act(env))
        with self.assertRaisesRegex(RuntimeError, "optimization failed"):
            controller.act(env)
        # The next action re-plans from the current state instead of joining nothing.
        env.step(controller.act(env))
        optimizer.join()  # Wait for the launched optimization.
        self.assertEqual(len(optimizer.calls), 4)

    def test_reset_and_close_discard_a_failed_optimization(self) -> None:
        controller = self._controller(_RecordingOptimizer(fail_on_call=1))
        env = self._env()
        env.step(controller.act(env))
        with self.assertLogs(controller_module.logger, level="WARNING"):
            controller.reset()
        controller = self._controller(_RecordingOptimizer(fail_on_call=1))
        env.step(controller.act(env))
        with self.assertLogs(controller_module.logger, level="WARNING"):
            controller.close()

    def test_failed_workers_are_respawned_by_the_next_replan(self) -> None:
        optimizer = _RecordingOptimizer()
        controller = self._controller(optimizer)
        controller._env_fn = functools.partial(FaultyPointMassEnv, "raise", dim=_DIM)
        env = self._env()
        with self.assertRaisesRegex(RuntimeError, "failed in mpc_rollout"):
            controller.act(env)
        failed = controller._evaluator
        self.assertTrue(failed.closed)

        controller._env_fn = _point_mass_fn()
        env.step(controller.act(env))
        optimizer.join()  # Wait for the launched optimization.
        self.assertIsNot(controller._evaluator, failed)
        self.assertFalse(controller._evaluator.closed)

    def test_interrupted_close_closes_the_workers_after_the_optimization(self) -> None:
        gate = threading.Event()
        self.addCleanup(gate.set)
        optimizer = _RecordingOptimizer(gate=gate)
        controller = self._controller(optimizer)
        controller.act(self._env())  # Launches a second optimization, held by the gate.
        evaluator = controller._evaluator
        events = []
        close = evaluator.close

        def record_close() -> None:
            events.append(("workers closed", len(optimizer.calls)))
            close()

        threading.Timer(0.2, gate.set).start()
        with mock.patch.object(evaluator, "close", side_effect=record_close):
            with mock.patch.object(
                concurrent.futures.Future, "result", side_effect=KeyboardInterrupt
            ):
                with self.assertRaises(KeyboardInterrupt):
                    controller.close()
        # The workers were closed once the interrupted optimization had completed.
        self.assertEqual(events, [("workers closed", 2)])

    def test_action_wrappers_are_rejected(self) -> None:
        controller = self._controller(_RecordingOptimizer())
        env = gym.wrappers.RescaleAction(self._env(), -2.0, 2.0)
        with self.assertRaisesRegex(ValueError, "action wrappers"):
            controller.prepare(env)
        # Same action space as the environment, still an action wrapper.
        base = self._env()
        env = gym.wrappers.TransformAction(base, lambda a: 2.0 * a, base.action_space)
        with self.assertRaisesRegex(ValueError, "action wrappers"):
            controller.prepare(gym.wrappers.TimeLimit(env, max_episode_steps=10))
        controller.prepare(gym.wrappers.TimeLimit(self._env(), max_episode_steps=10))

    def test_reset_bootstraps_again(self) -> None:
        optimizer = _RecordingOptimizer()
        initial = np.linspace(0.2, 0.8, 8)
        controller = self._controller(optimizer, initial_guess=initial)
        env = self._env()
        env.step(controller.act(env))
        controller.reset()
        np.testing.assert_array_equal(controller.curve.parameters, initial)
        env.reset(seed=0)
        controller.act(env)
        controller.reset()  # Wait for the launched optimization.
        self.assertEqual(len(optimizer.calls), 4)
        # The new episode is warm-started from the initial guess, not the last plan.
        np.testing.assert_allclose(optimizer.calls[2][0], initial)

    def test_online_reset_restores_the_initial_curve(self) -> None:
        controller = self._controller(
            _RecordingOptimizer(),
            transfer_parameters=lambda old, new: new.set_parameters(old.parameters),
        )
        env = self._env()
        env.step(controller.act(env))
        first = controller.curve
        controller.set_curve_params(dataclasses.replace(_BEZIER, horizon=0.25))
        env.step(controller.act(env))
        self.assertIsNot(controller.curve, first)

        controller.reset()

        self.assertIs(controller.curve, first)
        np.testing.assert_array_equal(first.parameters, np.linspace(0.2, 0.8, 8))

    def test_pre_optimize_runs_once_during_prepare_and_replays(self) -> None:
        optimizer = _RecordingOptimizer()
        initial = np.linspace(0.2, 0.8, 8)
        controller = self._controller(
            optimizer,
            schedule=Schedule(mode="pre_optimize", initial_guess=initial),
        )
        env = self._env()
        controller.prepare(env)
        self.assertEqual(len(optimizer.calls), 1)

        actions = []
        for _ in range(3):
            actions.append(controller.act(env))
            env.step(actions[-1])
        replay = _bezier(initial + 0.01)
        for action in actions:
            np.testing.assert_allclose(action, replay.apply_control(0.0))
            replay.shift_time_offset(_DT)
        self.assertEqual(len(optimizer.calls), 1)

    def test_preoptimized_plan_does_not_create_workers(self) -> None:
        optimizer = _RecordingOptimizer()
        parameters = np.linspace(0.1, 0.9, 8)
        controller = self._controller(
            optimizer,
            schedule=Schedule(mode="pre_optimize"),
            preoptimized_parameters=parameters,
        )
        env = self._env()
        controller.prepare(env)

        self.assertIsNone(controller._evaluator)
        self.assertEqual(optimizer.calls, [])
        np.testing.assert_allclose(
            controller.act(env), _bezier(parameters).apply_control(0.0)
        )

    def test_pre_optimize_reset_replays_from_the_start(self) -> None:
        optimizer = _RecordingOptimizer()
        controller = self._controller(optimizer, schedule=Schedule(mode="pre_optimize"))
        env = self._env()
        first = controller.act(env)
        for _ in range(2):
            env.step(controller.act(env))
        controller.reset()
        np.testing.assert_array_equal(controller.act(self._env()), first)
        self.assertEqual(len(optimizer.calls), 1)

    def test_pre_optimize_has_no_replan_window_constraint(self) -> None:
        controller = self._controller(
            _RecordingOptimizer(),
            schedule=Schedule(mode="pre_optimize", replan_every=100),
        )
        controller.prepare(self._env())
        self.assertEqual(controller.curve.params.horizon, _BEZIER.horizon)

    def test_online_without_warm_start_passes_no_guesses(self) -> None:
        optimizer = _RecordingOptimizer()
        controller = self._controller(
            optimizer,
            schedule=Schedule(
                warm_start=False,
                initial_guess=np.linspace(0.2, 0.8, 8),
            ),
        )
        controller.act(self._env())
        controller.reset()
        self.assertEqual(len(optimizer.calls), 2)
        self.assertEqual(optimizer.calls[0][0].size, 0)
        self.assertEqual(optimizer.calls[1][0].size, 0)

    def test_curves_are_cached_by_parameters(self) -> None:
        transfers = []
        controller = self._controller(
            _RecordingOptimizer(),
            transfer_parameters=lambda old, new: transfers.append((old, new)),
            initial_guess=None,
        )
        env = self._env()
        controller.act(env)
        first = controller.curve
        controller.set_curve_params(dataclasses.replace(_BEZIER, number_of_knots=5))
        controller.act(env)
        self.assertEqual(len(transfers), 1)
        self.assertIsNot(controller.curve, first)
        self.assertEqual(controller.curve.params.number_of_knots, 5)

    def test_invalid_configurations_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "replan_every must be >= 1"):
            self._controller(_RecordingOptimizer(), schedule=Schedule(replan_every=0))
        controller = self._controller(
            _RecordingOptimizer(), schedule=Schedule(replan_every=10)
        )
        with self.assertRaisesRegex(ValueError, "replan window"):
            controller.prepare(self._env())
        # The 0.5 s horizon rolls out 10 steps: a stale plan of 6-step windows would
        # run to step 12 without in_opt, but fits with in_opt.
        controller = self._controller(
            _RecordingOptimizer(), schedule=Schedule(replan_every=6)
        )
        with self.assertRaisesRegex(ValueError, "Without in_opt"):
            controller.prepare(self._env())
        self._controller(
            _RecordingOptimizer(), schedule=Schedule(replan_every=6, in_opt=True)
        ).prepare(self._env())
        # Synchronous plans are installed fresh and may be committed for every
        # rolled-out step, so only that bounds the window.
        steps = rollout_steps(_BEZIER.horizon, _DT)
        self._controller(
            _RecordingOptimizer(),
            schedule=Schedule(replan_every=steps, asynchronous=False, warm_start=False),
        ).prepare(self._env())
        controller = self._controller(
            _RecordingOptimizer(),
            schedule=Schedule(
                replan_every=steps + 1, asynchronous=False, warm_start=False
            ),
        )
        with self.assertRaisesRegex(ValueError, "rolled-out steps"):
            controller.prepare(self._env())
        with self.assertRaisesRegex(ValueError, "online schedules"):
            self._controller(
                _RecordingOptimizer(),
                schedule=Schedule(mode="pre_optimize", asynchronous=False),
            )
        with self.assertRaisesRegex(ValueError, "ignores successes"):
            self._controller(
                _RecordingOptimizer(),
                rollout_scoring=RolloutScoring(success_key="success"),
            )
        with self.assertRaisesRegex(ValueError, "initial_guess"):
            self._controller(_RecordingOptimizer(), initial_guess=np.zeros(3))
        with self.assertRaisesRegex(ValueError, "preoptimized_parameters"):
            self._controller(_RecordingOptimizer(), preoptimized_parameters=np.zeros(8))
        with self.assertRaisesRegex(ValueError, "Unknown schedule mode"):
            self._controller(_RecordingOptimizer(), schedule=Schedule(mode="offline"))
        with self.assertRaisesRegex(ValueError, "in_opt"):
            self._controller(
                _RecordingOptimizer(),
                schedule=Schedule(in_opt=True, asynchronous=False),
            )
        with self.assertRaisesRegex(ValueError, "guess_fn"):
            self._controller(_RecordingOptimizer(), guess_fn=lambda env: np.zeros(8))
        with self.assertRaisesRegex(ValueError, "plan_callback"):
            self._controller(
                _RecordingOptimizer(),
                schedule=Schedule(mode="pre_optimize"),
                plan_callback=lambda result: None,
            )

    def test_zero_step_horizons_are_rejected_before_any_rollout(self) -> None:
        for schedule in (Schedule(), Schedule(mode="pre_optimize")):
            with self.subTest(mode=schedule.mode):
                optimizer = _RecordingOptimizer()
                controller = self._controller(
                    optimizer,
                    curve_params=dataclasses.replace(_BEZIER, horizon=1e-12),
                    schedule=schedule,
                )
                with self.assertRaisesRegex(ValueError, "at least one rollout step"):
                    controller.prepare(self._env())
                self.assertEqual([], optimizer.calls)

    def test_control_time_step_mismatches_raise(self) -> None:
        controller = self._controller(_RecordingOptimizer())
        controller.prepare(self._env())
        env = PointMassEnv(dim=_DIM, control_frequency=10)
        env.reset(seed=0)
        with self.assertRaisesRegex(ValueError, "different control time step"):
            controller.prepare(env)

        controller = self._controller(_RecordingOptimizer())
        controller._env_fn = functools.partial(
            PointMassEnv, dim=_DIM, control_frequency=10
        )
        with mock.patch.object(RolloutEvaluator, "close", autospec=True) as close:
            with self.assertRaisesRegex(ValueError, "different control time steps"):
                controller.act(self._env())
        close.assert_called_once()

    def _sync_schedule(self, **kwargs) -> Schedule:
        return Schedule(
            asynchronous=False,
            initial_guess=kwargs.pop("initial_guess", np.linspace(0.2, 0.8, 8)),
            **kwargs,
        )

    def test_synchronous_replans_from_the_current_state(self) -> None:
        optimizer = _RecordingOptimizer()
        initial = np.linspace(0.2, 0.8, 8)
        controller = self._controller(
            optimizer, schedule=self._sync_schedule(replan_every=2)
        )
        env = self._env()
        actions, positions = [], []
        for _ in range(3):
            positions.append(env.position)
            actions.append(controller.act(env))
            self.assertFalse(optimizer.is_running)
            env.step(actions[-1])

        self.assertEqual(len(optimizer.calls), 2)
        first = _bezier(initial + 0.01)
        np.testing.assert_allclose(optimizer.calls[0][0], initial)
        np.testing.assert_allclose(actions[0], first.apply_control(0.0))
        np.testing.assert_allclose(actions[1], first.apply_control(_DT))
        # The second optimization starts from the live state at step 2, warm-started
        # from the first plan re-based to step 2, and is played from its start.
        guess = first.copy()
        guess.shift_time_offset(2 * _DT)
        np.testing.assert_allclose(optimizer.calls[1][0], guess.parameters)
        self.assertAlmostEqual(
            optimizer.calls[1][1],
            _reference_return(guess, np.zeros((0, _DIM)), positions[2]),
            places=12,
        )
        second = _bezier(guess.parameters + 0.01)
        np.testing.assert_allclose(actions[2], second.apply_control(0.0))
        self.assertEqual(1, controller.plan_step)

    def test_guess_fn_supplies_the_guesses_from_the_live_env(self) -> None:
        optimizer = _RecordingOptimizer()
        envs = []

        def guess_fn(env) -> np.ndarray:
            envs.append(env)
            return np.full(8, 0.3)

        controller = self._controller(
            optimizer, schedule=self._sync_schedule(), guess_fn=guess_fn
        )
        env = self._env()
        controller.act(env)
        np.testing.assert_array_equal(optimizer.calls[0][0], np.full(8, 0.3))
        self.assertEqual(envs, [env])

    def test_plan_callback_sets_the_commit_length(self) -> None:
        optimizer = _RecordingOptimizer()
        results: list[PlanResult] = []
        lengths = iter((3, None, None))

        def plan_callback(result: PlanResult) -> int | None:
            results.append(result)
            return next(lengths)

        controller = self._controller(
            optimizer,
            schedule=self._sync_schedule(replan_every=2),
            plan_callback=plan_callback,
        )
        env = self._env()
        for _ in range(6):
            env.step(controller.act(env))

        self.assertEqual([r.step_count for r in results], [0, 3, 5])
        np.testing.assert_allclose(
            results[0].parameters, np.linspace(0.2, 0.8, 8) + 0.01
        )
        self.assertEqual(len(optimizer.calls), 3)

    def test_plan_callback_commit_length_is_validated(self) -> None:
        steps = rollout_steps(_BEZIER.horizon, _DT)
        for length in (0, steps + 1, 2.0, True):
            with self.subTest(length=length):
                controller = self._controller(
                    _RecordingOptimizer(),
                    schedule=self._sync_schedule(),
                    plan_callback=lambda result, n=length: n,
                )
                with self.assertRaisesRegex(ValueError, "commit steps"):
                    controller.act(self._env())
        controller = self._controller(
            _RecordingOptimizer(),
            schedule=self._sync_schedule(),
            plan_callback=lambda result: steps,
        )
        env = self._env()
        for _ in range(steps):
            env.step(controller.act(env))
        self.assertEqual(steps, controller.plan_step)

    def test_plan_callback_runs_asynchronously_without_commit_lengths(self) -> None:
        step_counts = []
        controller = self._controller(
            _RecordingOptimizer(),
            plan_callback=lambda result: step_counts.append(result.step_count),
        )
        env = self._env()
        for _ in range(3):
            env.step(controller.act(env))
        self.assertEqual(step_counts, [0, 1, 2])
        controller = self._controller(
            _RecordingOptimizer(), plan_callback=lambda result: 2
        )
        env = self._env()
        with self.assertWarnsRegex(UserWarning, "only synchronous"):
            env.step(controller.act(env))
        # The plan stays installed and the next optimization is launched.
        self.assertTrue(controller._optimizer.is_running)

    def test_rollout_scoring_reports_successes_to_the_plan(self) -> None:
        results: list[PlanResult] = []
        controller = self._controller(
            MPPIOptimizer(MPPIParams(beta=math.inf, sigma=(0.1,))),
            env_fn=_point_mass_fn(success_after=1),
            settings=OptimizerSettings(population=4),
            schedule=self._sync_schedule(),
            plan_callback=results.append,
            rollout_scoring=RolloutScoring(success_key="success"),
        )
        controller.act(self._env())
        np.testing.assert_array_equal(results[0].sampled_successes, [True] * 4)
        self.assertEqual(results[0].sampled_rewards.shape, (4,))

    def test_failed_rollout_reset_is_followed_by_fresh_workers(self) -> None:
        controller = self._controller(
            _RecordingOptimizer(),
            env_fn=functools.partial(
                FaultyPointMassEnv, "raise", fail_on_reset_seed=42, dim=_DIM
            ),
            schedule=self._sync_schedule(),
        )
        env = self._env()
        controller.act(env)
        failed = controller._evaluator
        with self.assertRaisesRegex(RuntimeError, "failed in reset"):
            controller.reset(rollout_seed=42)
        self.assertTrue(failed.closed)

        controller.act(env)
        self.assertIsNot(controller._evaluator, failed)
        self.assertFalse(controller._evaluator.closed)

    def test_reset_seeds_the_rollout_environments(self) -> None:
        controller = self._controller(
            _RecordingOptimizer(), schedule=self._sync_schedule()
        )
        controller.reset(rollout_seed=[4, 4])
        controller.act(self._env())
        vector_env = controller._evaluator._vector_env
        self.assertEqual(list(vector_env.call("get_reset_seed")), [4, 4])
        controller.reset(rollout_seed=9)
        self.assertEqual(list(vector_env.call("get_reset_seed")), [9, 10])
        controller.reset()
        self.assertEqual(list(vector_env.call("get_reset_seed")), [9, 10])
