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

"""Parametric curve tests, ported from the mochi_mpc ``ControllerTest`` suite
(``mochi_parametric_controller_test.cpp``). Radial-group, mimic and gradient tests are
not ported: those features are handled by the environment action mapping, and the
gradient-based planner is not migrated."""

import math
import os
import tempfile
import unittest
import warnings

import gymnasium as gym
import numpy as np
from apps.mpc.curves import (
    BezierCurve,
    create_curve,
    CurveParams,
    CurveType,
    MultiSineWave,
    ParametricCurve,
    PiecewiseConstant,
    PiecewiseLinear,
    soft_clamp,
    transfer_by_refit,
)

########################################################################################

_NUM_DOFS = 6
_CLAMPS = (0.0, math.inf, 10.0)


def _limits(clamp: float, num_dofs: int = _NUM_DOFS) -> tuple:
    """Asymmetric limits growing with the DOF index, as in the original tests."""
    return tuple(
        (-(i + 1) / num_dofs, (i + 1) / num_dofs / 2.0, clamp) for i in range(num_dofs)
    )


def _curve(
    curve_type: CurveType,
    clamp: float = 0.0,
    n_wave: int = 5,
    number_of_knots: int = 4,
    num_dofs: int = _NUM_DOFS,
    **kwargs,
) -> ParametricCurve:
    return create_curve(
        CurveParams(
            type=curve_type,
            control_limits=_limits(clamp, num_dofs),
            max_frequency=3.0,
            horizon=1.0,
            n_wave=n_wave,
            number_of_knots=number_of_knots,
            **kwargs,
        )
    )


def _random_parameters(curve: ParametricCurve, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, curve.dimension)


class CurveTest(unittest.TestCase):
    def _check_curve(self, curve: ParametricCurve) -> None:
        """Port of ``TestController``: the applied control is the target mapped to the
        limits, and shifting preserves the trajectory."""
        curve.set_parameters(_random_parameters(curve))
        time, shift = 0.1, 0.05
        target = curve.compute_target(time)

        limits = np.asarray(curve.params.control_limits)
        if np.all(limits[:, 2] == 0.0):
            lower, upper = limits[:, 0], limits[:, 1]
            normalized = (curve.apply_control(time) - lower) / (upper - lower)
            np.testing.assert_allclose(normalized, target, rtol=0.0, atol=1e-4)

        curve.shift_time_offset(shift)
        np.testing.assert_allclose(
            curve.compute_target(time - shift), target, rtol=0.0, atol=1e-4
        )

    def test_parameter_order(self) -> None:
        for name, curve_type in [
            ("multi_sine_wave", CurveType.MULTI_SINE_WAVE),
            ("fixed_frequency", CurveType.MULTI_SINE_WAVE_FIXED_FREQUENCY),
            ("bezier", CurveType.BEZIER_CURVE),
        ]:
            with self.subTest(name):
                curve = _curve(curve_type)
                parameters = _random_parameters(curve)
                curve.set_parameters(parameters)
                time = 0.3
                baseline = curve.compute_target(time)
                for d in range(curve.dimension):
                    perturbed = parameters.copy()
                    perturbed[d] += 0.01
                    curve.set_parameters(perturbed)
                    target = curve.compute_target(time)
                    affected = d % curve.target_dimension
                    self.assertNotEqual(
                        target[affected], baseline[affected], f"param {d}"
                    )
                    others = np.arange(curve.target_dimension) != affected
                    np.testing.assert_array_equal(target[others], baseline[others])

    def test_multi_sine_wave(self) -> None:
        for name, clamp in [(f"clamp_{clamp}", clamp) for clamp in _CLAMPS]:
            with self.subTest(name):
                self._check_curve(_curve(CurveType.MULTI_SINE_WAVE, clamp))

    def test_multi_sine_wave_fixed_frequency(self) -> None:
        for name, clamp in [(f"clamp_{clamp}", clamp) for clamp in _CLAMPS]:
            with self.subTest(name):
                self._check_curve(
                    _curve(CurveType.MULTI_SINE_WAVE_FIXED_FREQUENCY, clamp)
                )

    def test_bezier_curve_variable_order(self) -> None:
        for name, knots, clamp in [
            (f"knots_{knots}_clamp_{clamp}", knots, clamp)
            for knots in range(3, 10)
            for clamp in _CLAMPS
        ]:
            with self.subTest(name):
                self._check_curve(
                    _curve(CurveType.BEZIER_CURVE, clamp, number_of_knots=knots)
                )

    def test_bezier_curve_invalid_order(self) -> None:
        for name, order in [(f"order_{order}", order) for order in (0, -1, 1, 9)]:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "number_of_knots"):
                    _curve(CurveType.BEZIER_CURVE, number_of_knots=order + 1)

    def test_piecewise_linear(self) -> None:
        for name, clamp in [(f"clamp_{clamp}", clamp) for clamp in _CLAMPS]:
            with self.subTest(name):
                self._check_curve(
                    _curve(CurveType.PIECEWISE_LINEAR, clamp, number_of_knots=101)
                )

    def test_piecewise_constant(self) -> None:
        for name, clamp in [(f"clamp_{clamp}", clamp) for clamp in _CLAMPS]:
            with self.subTest(name):
                self._check_curve(
                    _curve(CurveType.PIECEWISE_CONSTANT, clamp, number_of_knots=101)
                )

    def test_add_noise_sine_wave_raises(self) -> None:
        for name, curve_type in [
            ("multi_sine_wave", CurveType.MULTI_SINE_WAVE),
            ("fixed_frequency", CurveType.MULTI_SINE_WAVE_FIXED_FREQUENCY),
        ]:
            with self.subTest(name):
                curve, noise = _curve(curve_type), _curve(curve_type)
                with self.assertRaisesRegex(ValueError, "not supported"):
                    curve.add_noise(noise)

    def test_add_noise_additivity(self) -> None:
        for name, curve_type, knots, tolerance in [
            ("piecewise_linear", CurveType.PIECEWISE_LINEAR, 10, 1e-6),
            # Power-of-2 denominator: the sample time step 1/8 is exact.
            ("piecewise_constant", CurveType.PIECEWISE_CONSTANT, 9, 1e-6),
            ("bezier", CurveType.BEZIER_CURVE, 5, 1e-4),
        ]:
            with self.subTest(name):
                curve = _curve(curve_type, number_of_knots=knots)
                noise = _curve(curve_type, number_of_knots=knots)
                rng = np.random.default_rng(42)
                p1 = rng.uniform(-1.0, 1.0, curve.dimension)
                p2 = rng.uniform(-1.0, 1.0, curve.dimension)
                curve.set_parameters(p1)
                noise.set_parameters(p2)
                curve.add_noise(noise)
                np.testing.assert_allclose(
                    curve.parameters, p1 + p2, rtol=0.0, atol=tolerance
                )

    def test_add_noise_dimension_mismatch_raises(self) -> None:
        curve = _curve(CurveType.PIECEWISE_CONSTANT)
        noise = _curve(CurveType.PIECEWISE_CONSTANT, num_dofs=_NUM_DOFS // 2)
        with self.assertRaisesRegex(ValueError, "target dimension"):
            curve.add_noise(noise)

    def test_bezier_curve_clamped_values(self) -> None:
        curve = create_curve(
            CurveParams(
                type=CurveType.BEZIER_CURVE,
                control_limits=((-1.0, 1.0, 0.0), (0.0, 2.0, 0.0)),
                use_input_clamping=True,
            )
        )
        self.assertEqual(curve.dimension, 8)
        curve.set_parameters([-0.5, 1.5, 0.3, 0.7, 2.0, -1.0, 0.5, 0.8])
        self.assertTrue(np.all((curve.parameters >= 0.0) & (curve.parameters <= 1.0)))

    def test_input_clamping_disabled_no_clamp(self) -> None:
        curve = create_curve(
            CurveParams(
                type=CurveType.BEZIER_CURVE,
                control_limits=((-1.0, 1.0, 0.0), (0.0, 2.0, 0.0)),
                use_input_clamping=False,
            )
        )
        curve.set_parameters([-0.5, 1.5, 0.3, 0.7, 2.0, -1.0, 0.5, 0.8])
        np.testing.assert_allclose(
            curve.parameters[[0, 1, 4, 5]], [-0.5, 1.5, 2.0, -1.0], atol=1e-6
        )

    def test_sine_wave_input_clamping_clamps_amplitudes_only(self) -> None:
        curve = _curve(CurveType.MULTI_SINE_WAVE, use_input_clamping=True)
        parameters = np.full(curve.dimension, 1.5)
        curve.set_parameters(parameters)
        waves = curve.parameters.reshape(curve.params.n_wave, 3, _NUM_DOFS)
        np.testing.assert_array_equal(waves[:, 0], 1.0)
        np.testing.assert_array_equal(waves[:, 1:], 1.5)

    def test_save_load_round_trip(self) -> None:
        curve = _curve(CurveType.BEZIER_CURVE)
        parameters = _random_parameters(curve)
        curve.set_parameters(parameters)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "params.json")
            curve.save(path)
            loaded = _curve(CurveType.BEZIER_CURVE)
            loaded.load(path)
            np.testing.assert_array_equal(loaded.parameters, parameters)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                _curve(CurveType.BEZIER_CURVE, number_of_knots=5).load(path)

    def test_set_parameters_rejects_wrong_size(self) -> None:
        curve = _curve(CurveType.BEZIER_CURVE)
        with self.assertRaisesRegex(ValueError, "Incorrect parameters size"):
            curve.set_parameters(np.zeros(curve.dimension + 1))

    def test_invalid_control_limits_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            create_curve(CurveParams(type=CurveType.BEZIER_CURVE, control_limits=()))
        with self.assertRaisesRegex(ValueError, "lower must be below upper"):
            create_curve(
                CurveParams(
                    type=CurveType.BEZIER_CURVE, control_limits=((1.0, 1.0, 0.0),)
                )
            )
        for limits in (
            (-math.inf, 1.0, 0.0),
            (0.0, math.inf, 0.0),
            (math.nan, 1.0, 0.0),
        ):
            with self.assertRaisesRegex(ValueError, "must be finite"):
                create_curve(
                    CurveParams(type=CurveType.BEZIER_CURVE, control_limits=(limits,))
                )

    def test_invalid_knot_curves_raise(self) -> None:
        for name, curve_type in [
            ("piecewise_linear", CurveType.PIECEWISE_LINEAR),
            ("piecewise_constant", CurveType.PIECEWISE_CONSTANT),
        ]:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "number_of_knots"):
                    _curve(curve_type, number_of_knots=1)

    def test_non_positive_or_infinite_horizon_raises(self) -> None:
        for name, curve_type in [
            (curve_type.name, curve_type) for curve_type in CurveType
        ]:
            with self.subTest(name):
                for horizon in (0.0, -1.0, math.inf):
                    with self.assertRaisesRegex(ValueError, "horizon"):
                        create_curve(
                            CurveParams(
                                type=curve_type,
                                control_limits=_limits(0.0),
                                horizon=horizon,
                            )
                        )

    def test_knot_curve_input_clamping(self) -> None:
        for name, curve_type in [
            ("piecewise_linear", CurveType.PIECEWISE_LINEAR),
            ("piecewise_constant", CurveType.PIECEWISE_CONSTANT),
        ]:
            with self.subTest(name):
                curve = _curve(curve_type, use_input_clamping=True)
                parameters = np.linspace(-1.0, 2.0, curve.dimension)
                curve.set_parameters(parameters)
                np.testing.assert_array_equal(
                    curve.parameters, np.clip(parameters, 0.0, 1.0)
                )

    def test_knot_times_select_their_sample(self) -> None:
        for name, curve_type in [
            ("piecewise_linear", CurveType.PIECEWISE_LINEAR),
            ("piecewise_constant", CurveType.PIECEWISE_CONSTANT),
        ]:
            with self.subTest(name):
                num_knots = 10
                curve = create_curve(
                    CurveParams(
                        type=curve_type,
                        control_limits=((0.0, 1.0, 0.0),),
                        horizon=1.0,
                        number_of_knots=num_knots,
                    )
                )
                samples = np.arange(num_knots) / num_knots
                curve.set_parameters(samples)
                time_step = 1.0 / (num_knots - 1)
                for k in range(num_knots):
                    np.testing.assert_array_equal(
                        curve.compute_target(k * time_step), samples[k]
                    )
                refit = curve.copy()
                transfer_by_refit(curve, refit)
                np.testing.assert_array_equal(refit.parameters, samples)

    def test_sine_wave_matches_its_formula(self) -> None:
        curve = create_curve(
            CurveParams(
                type=CurveType.MULTI_SINE_WAVE,
                control_limits=((0.0, 1.0, 0.0),),
                max_frequency=2.0,
                n_wave=1,
            )
        )
        amplitude, frequency, phase = 0.8, 0.25, 0.1
        curve.set_parameters([amplitude, frequency, phase])
        for time in (0.0, 0.3, 1.7):
            expected = 0.5 + 0.5 * amplitude * math.sin(
                2.0 * math.pi * (time * frequency * 2.0 + phase)
            )
            self.assertAlmostEqual(curve.compute_target(time)[0], expected, places=12)

    def test_bezier_curve_matches_bernstein_form(self) -> None:
        curve = create_curve(
            CurveParams(
                type=CurveType.BEZIER_CURVE,
                control_limits=((0.0, 1.0, 0.0),),
                horizon=2.0,
                number_of_knots=3,
            )
        )
        p0, p1, p2 = 0.2, 0.9, 0.4
        curve.set_parameters([p0, p1, p2])
        for time in (0.0, 0.5, 1.0, 2.0):
            u = time / 2.0
            expected = (1 - u) ** 2 * p0 + 2 * u * (1 - u) * p1 + u**2 * p2
            self.assertAlmostEqual(curve.compute_target(time)[0], expected, places=12)

    def test_misaligned_knot_shift_warns_once(self) -> None:
        curve = _curve(CurveType.PIECEWISE_LINEAR, number_of_knots=11)
        with self.assertWarnsRegex(RuntimeWarning, "not aligned"):
            curve.shift_time_offset(0.05)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            for _ in range(3):
                curve.copy().shift_time_offset(0.05)
        self.assertEqual(len(caught), 1)

    def test_piecewise_linear_aligned_shift_moves_samples(self) -> None:
        curve = create_curve(
            CurveParams(
                type=CurveType.PIECEWISE_LINEAR,
                control_limits=((-1.0, 1.0, 0.0),),
                horizon=1.0,
                number_of_knots=3,
            )
        )
        curve.set_parameters([0.0, 1.0, 4.0])
        self.assertAlmostEqual(curve.compute_target(0.25)[0], 0.5)
        curve.shift_time_offset(0.5)
        np.testing.assert_allclose(curve.parameters, [1.0, 4.0, 4.0])

    def test_piecewise_linear_misaligned_shift_interpolates(self) -> None:
        curve = create_curve(
            CurveParams(
                type=CurveType.PIECEWISE_LINEAR,
                control_limits=((-1.0, 1.0, 0.0),),
                horizon=1.0,
                number_of_knots=3,
            )
        )
        curve.set_parameters([0.0, 1.0, 0.0])
        with self.assertWarns(RuntimeWarning):
            curve.shift_time_offset(0.3)  # 0.6 of the 0.5 s sample step.
        np.testing.assert_allclose(curve.parameters, [0.6, 0.4, 0.0])

    def test_piecewise_constant_holds_samples(self) -> None:
        curve = create_curve(
            CurveParams(
                type=CurveType.PIECEWISE_CONSTANT,
                control_limits=((-1.0, 1.0, 0.0),),
                horizon=1.0,
                number_of_knots=3,
            )
        )
        curve.set_parameters([0.1, 0.2, 0.3])
        self.assertEqual(curve.compute_target(0.49)[0], 0.1)
        self.assertEqual(curve.compute_target(0.5)[0], 0.2)
        self.assertEqual(curve.compute_target(5.0)[0], 0.3)
        curve.shift_time_offset(0.5)
        np.testing.assert_array_equal(curve.parameters, [0.2, 0.3, 0.3])

    def test_piecewise_constant_shift_holds_like_the_curve(self) -> None:
        curve = create_curve(
            CurveParams(
                type=CurveType.PIECEWISE_CONSTANT,
                control_limits=((-1.0, 1.0, 0.0),),
                horizon=1.0,
                number_of_knots=3,
            )
        )
        curve.set_parameters([0.1, 0.5, 0.9])
        shifted = curve.copy()
        with self.assertWarns(RuntimeWarning):
            shifted.shift_time_offset(0.25)
        # The shifted samples are the held values of the curve at their times.
        for k in range(3):
            self.assertEqual(
                shifted.compute_target(k * 0.5)[0],
                curve.compute_target(k * 0.5 + 0.25)[0],
            )

    def test_bezier_curve_holds_its_ends_outside_the_horizon(self) -> None:
        curve = _curve(CurveType.BEZIER_CURVE)
        curve.set_parameters(_random_parameters(curve))
        np.testing.assert_array_equal(
            curve.compute_target(1.5), curve.compute_target(1.0)
        )
        np.testing.assert_array_equal(
            curve.compute_target(-0.5), curve.compute_target(0.0)
        )

    def test_bezier_shift_applies_input_clamping(self) -> None:
        curve = create_curve(
            CurveParams(
                type=CurveType.BEZIER_CURVE,
                control_limits=((-1.0, 1.0, 0.0),),
                use_input_clamping=True,
            )
        )
        curve.set_parameters([0.0, 1.0, 1.0, 0.0])
        curve.shift_time_offset(0.25)
        self.assertTrue(np.all((curve.parameters >= 0.0) & (curve.parameters <= 1.0)))

    def test_transfer_by_refit_reproduces_the_old_curve(self) -> None:
        old = _curve(CurveType.BEZIER_CURVE)
        old.set_parameters(_random_parameters(old))
        new = create_curve(
            CurveParams(
                type=CurveType.BEZIER_CURVE,
                control_limits=_limits(0.0),
                horizon=0.5,
                number_of_knots=4,
            )
        )
        transfer_by_refit(old, new)
        for time in (0.0, 0.25, 0.5):
            np.testing.assert_allclose(
                new.compute_target(time), old.compute_target(time), atol=1e-9
            )

    def test_curve_types(self) -> None:
        self.assertIsInstance(_curve(CurveType.MULTI_SINE_WAVE), MultiSineWave)
        self.assertIsInstance(_curve(CurveType.BEZIER_CURVE), BezierCurve)
        self.assertIsInstance(_curve(CurveType.PIECEWISE_LINEAR), PiecewiseLinear)
        self.assertIsInstance(_curve(CurveType.PIECEWISE_CONSTANT), PiecewiseConstant)
        dimensions = {
            CurveType.MULTI_SINE_WAVE: 3 * 5 * _NUM_DOFS,
            CurveType.MULTI_SINE_WAVE_FIXED_FREQUENCY: 2 * 5 * _NUM_DOFS,
            CurveType.BEZIER_CURVE: 4 * _NUM_DOFS,
            CurveType.PIECEWISE_LINEAR: 4 * _NUM_DOFS,
            CurveType.PIECEWISE_CONSTANT: 4 * _NUM_DOFS,
        }
        for curve_type, dimension in dimensions.items():
            self.assertEqual(_curve(curve_type).dimension, dimension)

    def test_params_for_action_space(self) -> None:
        space = gym.spaces.Box(np.array([-1.0, 0.0]), np.array([2.0, 3.0]))
        params = CurveParams.for_action_space(
            CurveType.BEZIER_CURVE, space, horizon=2.0
        )
        self.assertEqual(
            params.control_limits, ((-1.0, 2.0, math.inf), (0.0, 3.0, math.inf))
        )
        self.assertEqual(params.horizon, 2.0)


class SoftClampTest(unittest.TestCase):
    def test_branches(self) -> None:
        x = np.array([-0.5, 0.25, 1.5])
        np.testing.assert_array_equal(soft_clamp(x, 0.0), x)
        np.testing.assert_array_equal(soft_clamp(x, -1.0), x)
        np.testing.assert_array_equal(soft_clamp(x, math.inf), [0.0, 0.25, 1.0])
        alpha = 10.0
        expected = (
            np.log1p(np.exp(alpha * x)) - np.log1p(np.exp(alpha * (x - 1.0)))
        ) / alpha
        np.testing.assert_allclose(soft_clamp(x, alpha), expected, rtol=1e-12)

    def test_large_alpha_approaches_exact_clamping(self) -> None:
        x = np.linspace(-1.0, 2.0, 31)
        np.testing.assert_allclose(soft_clamp(x, 1e6), np.clip(x, 0.0, 1.0), atol=1e-5)

    def test_per_element_alpha(self) -> None:
        np.testing.assert_array_equal(
            soft_clamp(np.array([2.0, 2.0]), np.array([0.0, math.inf])), [2.0, 1.0]
        )
