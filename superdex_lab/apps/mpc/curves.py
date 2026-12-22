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

"""
Parametric curves of the model predictive controllers (MPC) of SuperDex Lab.

A curve ``u(t)`` maps time to an action. Its parameters conventionally use the
normalized domain ``[0, 1]^K``; curves enforce that domain only when input clamping is
enabled. The normalized output is clamped and mapped to the control limits of every
action dimension.
"""

from __future__ import annotations

import abc
import copy
import dataclasses
import enum
import json
import math
import warnings
from typing import Any

import gymnasium as gym
import numpy as np


def soft_clamp(value: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """
    Clamps ``value`` to ``[0, 1]``: identity where ``alpha <= 0``, exact clamping where
    ``alpha`` is infinite, and the smooth clamping
    ``(log(1 + exp(alpha x)) - log(1 + exp(alpha (x - 1)))) / alpha`` otherwise.
    """
    value, alpha = np.broadcast_arrays(
        np.asarray(value, dtype=float), np.asarray(alpha, dtype=float)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        smooth = (
            np.logaddexp(0.0, alpha * value) - np.logaddexp(0.0, alpha * (value - 1.0))
        ) / alpha
    clamped = np.where(np.isinf(alpha), np.clip(value, 0.0, 1.0), smooth)
    return np.where(alpha <= 0.0, value, clamped)


def bernstein_coefficients(t: float, order: int) -> np.ndarray:
    """Coefficients of the ``order + 1`` Bezier control points at parameter ``t``."""
    i = np.arange(order + 1)
    binomials = np.array([math.comb(order, k) for k in i], dtype=float)
    return binomials * (1.0 - t) ** (order - i) * t**i


class CurveType(enum.Enum):
    MULTI_SINE_WAVE = enum.auto()
    MULTI_SINE_WAVE_FIXED_FREQUENCY = enum.auto()
    BEZIER_CURVE = enum.auto()
    PIECEWISE_LINEAR = enum.auto()
    PIECEWISE_CONSTANT = enum.auto()


@dataclasses.dataclass(frozen=True)
class CurveParams:
    """Construction parameters of a :class:`ParametricCurve`."""

    type: CurveType
    control_limits: tuple[tuple[float, float, float], ...]
    """Per action dimension ``(lower, upper, alpha)``: the normalized curve output is
    clamped to ``[0, 1]`` with `soft_clamp` and ``alpha``, then mapped to
    ``[lower, upper]``. A finite positive ``alpha`` never reaches the limits (``alpha =
    10`` covers 6.9-93.1 % of the range, ``alpha = 1`` only 38-62 %), and ``alpha <= 0``
    does not clamp, so actions can exceed the limits."""
    max_frequency: float = 1.0
    """Maximum frequency of the sine waves [Hz]."""
    n_wave: int = 5
    """Number of sine waves per action dimension."""
    horizon: float = 1.0
    """Time span of the curve [s]: the domain of the Bezier and piecewise curves, and the
    rollout length of every curve."""
    number_of_knots: int = 4
    """Number of Bezier control points, or of samples of the piecewise curves."""
    use_input_clamping: bool = False
    """If True, parameters are clamped to ``[0, 1]`` when set (for sine curves, only the
    amplitudes). This keeps Bezier and piecewise curves in ``[0, 1]``, and sine curves
    only with a single wave."""

    @classmethod
    def for_action_space(
        cls,
        curve_type: CurveType,
        action_space: gym.spaces.Box,
        alpha: float = math.inf,
        **kwargs: Any,
    ) -> CurveParams:
        """Parameters whose control limits are the bounds of ``action_space``."""
        limits = tuple(
            (float(low), float(high), alpha)
            for low, high in zip(action_space.low.ravel(), action_space.high.ravel())
        )
        return cls(type=curve_type, control_limits=limits, **kwargs)


class ParametricCurve(abc.ABC):
    """
    Time-parameterized control signal with parameters in ``[0, 1]^K``. The normalized
    output (`compute_target`) is mapped to the control limits by `apply_control`, and
    `shift_time_offset` re-bases the curve for receding-horizon control.
    """

    def __init__(self, params: CurveParams) -> None:
        limits = np.asarray(params.control_limits, dtype=float).reshape(-1, 3)
        if len(limits) == 0:
            raise ValueError("Control limits must not be empty.")
        if not np.all(np.isfinite(limits[:, :2])):
            raise ValueError(
                "Control limits must be finite; pass explicit limits for unbounded "
                "action spaces."
            )
        if np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("Incorrect control limits: lower must be below upper.")
        if not 0.0 < params.horizon < math.inf:
            raise ValueError(
                f"horizon must be positive and finite, got {params.horizon}."
            )
        self.params = params
        self._limits = limits
        self._parameters = np.zeros(self.dimension)

    @property
    def target_dimension(self) -> int:
        """Number of action dimensions."""
        return len(self._limits)

    @property
    @abc.abstractmethod
    def dimension(self) -> int:
        """Number of parameters."""

    @property
    def parameters(self) -> np.ndarray:
        return self._parameters.copy()

    def set_parameters(self, parameters: np.ndarray) -> None:
        values = np.array(parameters, dtype=float).ravel()
        if values.size != self.dimension:
            raise ValueError(
                f"Incorrect parameters size: expected {self.dimension}, got "
                f"{values.size}."
            )
        if self.params.use_input_clamping:
            self._clamp_inputs(values)
        self._parameters = values

    @abc.abstractmethod
    def compute_target(self, time: float) -> np.ndarray:
        """Normalized output at ``time``, before clamping and mapping to the limits."""

    def apply_control(self, time: float) -> np.ndarray:
        """Control at ``time``, clamped and mapped to the control limits."""
        target = soft_clamp(self.compute_target(time), self._limits[:, 2])
        lower, upper = self._limits[:, 0], self._limits[:, 1]
        return lower + (upper - lower) * target

    @abc.abstractmethod
    def shift_time_offset(self, time_offset: float) -> None:
        """Re-bases the curve so that its new time zero is the old ``time_offset``."""

    def add_noise(self, noise: ParametricCurve) -> None:
        """Adds the normalized output of ``noise`` to the curve."""
        raise ValueError(f"add_noise is not supported by {type(self).__name__}.")

    def copy(self) -> ParametricCurve:
        return copy.deepcopy(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            json.dump({"params": self._parameters.tolist()}, file)
            file.write("\n")

    def load(self, path: str) -> None:
        """Loads parameters written by ``save``, applying input clamping."""
        with open(path, encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict) or set(payload) != {"params"}:
            raise ValueError("Expected an object containing only 'params'.")
        values = np.asarray(payload["params"], dtype=float)
        if values.size != self.dimension:
            raise ValueError(
                f"Parameter size mismatch in file: expected {self.dimension}, got "
                f"{values.size}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Parameters must be finite.")
        self.set_parameters(values)

    def _clamp_inputs(self, parameters: np.ndarray) -> None:
        """Clamps, in place, the parameters of a curve with input clamping. By default,
        parameters are left unconstrained."""
        del parameters

    def _check_noise(self, noise: ParametricCurve) -> None:
        if noise.target_dimension != self.target_dimension:
            raise ValueError(
                "Noise curve target dimension must match this curve's target dimension."
            )


class _SineWaveCurve(ParametricCurve):
    """Sum of ``n_wave`` sine waves per action dimension, stored wave-major as
    ``(n_wave, params_per_wave, target_dimension)`` with the phase last."""

    _params_per_wave: int

    @property
    def dimension(self) -> int:
        return self._params_per_wave * self.params.n_wave * self.target_dimension

    def _waves(self, parameters: np.ndarray | None = None) -> np.ndarray:
        values = self._parameters if parameters is None else parameters
        return values.reshape(
            self.params.n_wave, self._params_per_wave, self.target_dimension
        )

    @abc.abstractmethod
    def _frequencies(self, waves: np.ndarray) -> np.ndarray:
        """Frequency [Hz] of every wave, broadcastable to ``waves[:, 0]``."""

    def compute_target(self, time: float) -> np.ndarray:
        waves = self._waves()
        angles = 2.0 * np.pi * (time * self._frequencies(waves) + waves[:, -1])
        return 0.5 + np.sum(np.sin(angles) * waves[:, 0] * 0.5, axis=0)

    def shift_time_offset(self, time_offset: float) -> None:
        waves = self._waves()
        phase = waves[:, -1] + time_offset * self._frequencies(waves)
        waves[:, -1] = phase - np.floor(phase)

    def _clamp_inputs(self, parameters: np.ndarray) -> None:
        # Amplitudes in [0, 1] bound each wave; the sum of n_wave waves spans
        # [0.5 - n_wave / 2, 0.5 + n_wave / 2], as in the original controller.
        amplitudes = self._waves(parameters)[:, 0]
        np.clip(amplitudes, 0.0, 1.0, out=amplitudes)


class MultiSineWave(_SineWaveCurve):
    """Sine waves with optimized amplitude, frequency and phase."""

    _params_per_wave = 3

    def _frequencies(self, waves: np.ndarray) -> np.ndarray:
        return waves[:, 1] * self.params.max_frequency


class MultiSineWaveFixedFrequency(_SineWaveCurve):
    """Sine waves with optimized amplitude and phase, at frequencies
    ``max_frequency * (j + 1) / n_wave``."""

    _params_per_wave = 2

    def _frequencies(self, waves: np.ndarray) -> np.ndarray:
        n_wave = self.params.n_wave
        return (self.params.max_frequency * np.arange(1, n_wave + 1) / n_wave)[:, None]


class BezierCurve(ParametricCurve):
    """Bezier curve over the horizon, with ``number_of_knots`` control points stored
    control-point-major as ``(number_of_knots, target_dimension)``. It holds its end
    values outside of the horizon. A shift reproduces the curve over the rest of the
    horizon and extends it polynomially to the new horizon end, rather than holding the
    end value as the unshifted curve does. With clamping, the shifted control points are
    clipped to [0, 1], so the warm start can deviate from the rest of the plan."""

    MIN_ORDER = 2
    MAX_ORDER = 8

    def __init__(self, params: CurveParams) -> None:
        self._order = params.number_of_knots - 1
        if not self.MIN_ORDER <= self._order <= self.MAX_ORDER:
            raise ValueError(
                f"number_of_knots must be in [{self.MIN_ORDER + 1}, "
                f"{self.MAX_ORDER + 1}], got {params.number_of_knots}."
            )
        super().__init__(params)
        # Control-point nodes k / order and the Bernstein basis evaluated at them.
        self._nodes = np.arange(self._order + 1) / self._order
        self._node_basis = np.stack(
            [bernstein_coefficients(t, self._order) for t in self._nodes]
        )

    @property
    def dimension(self) -> int:
        return (self._order + 1) * self.target_dimension

    def _control_points(self) -> np.ndarray:
        return self._parameters.reshape(self._order + 1, self.target_dimension)

    def compute_target(self, time: float) -> np.ndarray:
        u = min(max(time / self.params.horizon, 0.0), 1.0)
        return bernstein_coefficients(u, self._order) @ self._control_points()

    def shift_time_offset(self, time_offset: float) -> None:
        # Control points reproducing the curve from t + shift: basis @ shifted = rhs @ cp,
        # where both sides are evaluated at the control-point nodes.
        shift = time_offset / self.params.horizon
        rhs = np.stack(
            [bernstein_coefficients(t + shift, self._order) for t in self._nodes]
        )
        self.set_parameters(
            np.linalg.solve(self._node_basis, rhs @ self._control_points())
        )

    def add_noise(self, noise: ParametricCurve) -> None:
        # Fits control-point deltas interpolating the noise at the nodes k / order.
        self._check_noise(noise)
        samples = np.stack(
            [noise.compute_target(t * self.params.horizon) for t in self._nodes]
        )
        self._parameters = (
            self._control_points() + np.linalg.solve(self._node_basis, samples)
        ).ravel()

    def _clamp_inputs(self, parameters: np.ndarray) -> None:
        # By the convex hull property, the curve stays within its control points.
        np.clip(parameters, 0.0, 1.0, out=parameters)


class _KnotCurve(ParametricCurve):
    """Curve through ``number_of_knots`` samples evenly spaced over the horizon, stored
    sample-major as ``(number_of_knots, target_dimension)``."""

    def __init__(self, params: CurveParams) -> None:
        if params.number_of_knots < 2:
            raise ValueError("number_of_knots must be >= 2.")
        self._num_samples = params.number_of_knots
        self._time_step = params.horizon / (params.number_of_knots - 1)
        super().__init__(params)

    @property
    def dimension(self) -> int:
        return self._num_samples * self.target_dimension

    def _knots(self) -> np.ndarray:
        return self._parameters.reshape(self._num_samples, self.target_dimension)

    def _sample_position(self, time: float) -> float:
        """``time`` in sample units, clamped to the samples."""
        s = min(max(time / self._time_step, 0.0), float(self._num_samples - 1))
        return float(_snap_to_samples(np.array(s)))

    def add_noise(self, noise: ParametricCurve) -> None:
        self._check_noise(noise)
        knots = self._knots()
        for k in range(self._num_samples):
            knots[k] += noise.compute_target(k * self._time_step)

    def _warn_if_misaligned(self, time_offset: float) -> None:
        # A warning, rather than a log, is shown once per offset and sample step, as
        # online re-bases repeat the same shift every replan.
        remainder = math.fmod(abs(time_offset), self._time_step)
        tolerance = 1e-4 * self._time_step
        if tolerance < remainder < self._time_step - tolerance:
            warnings.warn(
                f"{type(self).__name__}.shift_time_offset: time offset {time_offset} is "
                f"not aligned with the sample time step {self._time_step}.",
                RuntimeWarning,
                stacklevel=3,
            )

    def _shifted_sample_positions(self, time_offset: float) -> np.ndarray:
        last = self._num_samples - 1
        positions = np.arange(self._num_samples) + time_offset / self._time_step
        return _snap_to_samples(np.clip(positions, 0.0, last))

    def _clamp_inputs(self, parameters: np.ndarray) -> None:
        # Both interpolations stay within the samples.
        np.clip(parameters, 0.0, 1.0, out=parameters)


class PiecewiseLinear(_KnotCurve):
    """Linear interpolation between samples."""

    def compute_target(self, time: float) -> np.ndarray:
        s = self._sample_position(time)
        lo = math.floor(s)
        hi = min(lo + 1, self._num_samples - 1)
        alpha = s - lo
        knots = self._knots()
        return (1.0 - alpha) * knots[lo] + alpha * knots[hi]

    def shift_time_offset(self, time_offset: float) -> None:
        self._warn_if_misaligned(time_offset)
        last = self._num_samples - 1
        s = self._shifted_sample_positions(time_offset)
        lo = np.floor(s).astype(int)
        hi = np.minimum(lo + 1, last)
        alpha = (s - lo)[:, None]
        knots = self._knots()
        self._parameters = ((1.0 - alpha) * knots[lo] + alpha * knots[hi]).ravel()


class PiecewiseConstant(_KnotCurve):
    """Zero-order hold of the samples. The last sample is only held from the horizon
    on, which rollouts do not reach, so the optimization does not see it."""

    def compute_target(self, time: float) -> np.ndarray:
        return self._knots()[math.floor(self._sample_position(time))].copy()

    def shift_time_offset(self, time_offset: float) -> None:
        self._warn_if_misaligned(time_offset)
        indices = np.floor(self._shifted_sample_positions(time_offset)).astype(int)
        self._parameters = self._knots()[indices].ravel()


def _snap_to_samples(positions: np.ndarray) -> np.ndarray:
    """Snaps sample positions within rounding of a sample to it, so that ``k *
    time_step`` maps to sample ``k`` (e.g. ``7 * (1/9) / (1/9) = 6.999999999999999``)."""
    rounded = np.round(positions)
    return np.where(np.abs(positions - rounded) < 1e-9, rounded, positions)


_CURVE_CLASSES: dict[CurveType, type[ParametricCurve]] = {
    CurveType.MULTI_SINE_WAVE: MultiSineWave,
    CurveType.MULTI_SINE_WAVE_FIXED_FREQUENCY: MultiSineWaveFixedFrequency,
    CurveType.BEZIER_CURVE: BezierCurve,
    CurveType.PIECEWISE_LINEAR: PiecewiseLinear,
    CurveType.PIECEWISE_CONSTANT: PiecewiseConstant,
}


def create_curve(params: CurveParams) -> ParametricCurve:
    return _CURVE_CLASSES[params.type](params)


def transfer_by_refit(old: ParametricCurve, new: ParametricCurve) -> None:
    """Horizon-switch transfer fitting ``new`` to the output of ``old`` (for curves
    supporting `add_noise`). For Bezier curves of the same order it is exact only when
    the new horizon is not longer than the old one, since the old curve holds its end
    value past its horizon."""
    new.set_parameters(np.zeros(new.dimension))
    new.add_noise(old)
