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

"""Model predictive path integral (MPPI) optimization of MPC curve parameters."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from .controller import (
    evaluate_candidates,
    Evaluator,
    IterationCallback,
    Optimizer,
    OptimizerSettings,
    SamplingGenerator,
)
from .curves import create_curve, CurveParams, CurveType, ParametricCurve

_TIME_MAJOR_CURVE_TYPES = frozenset(
    {CurveType.BEZIER_CURVE, CurveType.PIECEWISE_LINEAR, CurveType.PIECEWISE_CONSTANT}
)
"""Curves whose parameters are stored as ``(number_of_knots, target_dimension)``."""


@dataclasses.dataclass(frozen=True)
class MPPIParams:
    """MPPI settings. The defaults are those of the C++ optimizer; recipes default to
    the MPC samples' predictive sampling (infinite ``beta``, ``sigma`` 0.1)."""

    beta: float = 10.0
    """Inverse temperature of the reward weights. Infinite selects the best sample.
    It multiplies the horizon-summed rewards directly, so its effect depends on the
    reward scale of the environment: rescaling the rewards needs a rescaled beta."""
    sigma: tuple[float, ...] = ()
    """Standard deviations cycled over parameters, in normalized parameter units (the
    parameters live in ``[0, 1]``). Empty means ``(1.0,)``. At most 1 when
    ``clamp_parameters`` rejection-samples the perturbations (without a noise
    curve or ``ou_beta``, which clip)."""
    include_nominal: bool = True
    """If True, the guesses are evaluated unperturbed as the first candidates. A
    population no larger than the number of guesses then evaluates only them."""
    clamp_parameters: bool = True
    """If True, candidates are kept in ``[0, 1]``, including the guesses. A curve
    without ``use_input_clamping`` can hold parameters outside ``[0, 1]`` (e.g. after
    the warm-start shift), and its unperturbed nominal is then evaluated clipped, not
    as applied. Enable ``use_input_clamping`` to keep both identical."""
    noise_curve: CurveParams | None = None
    """Curve whose parameter space the perturbations are drawn in, then added to the
    solution with `ParametricCurve.add_noise`. It must be zero-centered (zero parameters
    give zero output) and unclamped, so that it perturbs rather than offsets or saturates
    the plan. ``sigma`` then cycles over its parameters."""
    ou_beta: float = 0.0
    """Correlation in ``[0, 1]`` of the perturbations of successive knots: an
    Ornstein-Uhlenbeck process ``n_k = ou_beta n_{k-1} + sqrt(1 - ou_beta^2) eps_k``
    with ``eps_k ~ N(0, sigma_k^2)``, keeping the standard deviation of every knot at
    sigma, which must therefore be the same for every knot (``len(sigma)`` must divide
    the action dimension). Knots are ``horizon / (number_of_knots - 1)`` apart, so the
    correlation time scales with that spacing; Bezier knots are control points, not
    time samples. With ``clamp_parameters``, the samples are clipped rather than
    rejection-sampled, which would break the correlation, so mass piles up at the
    bounds and any positive value differs in shape from 0, which draws every parameter
    independently."""


class MPPIOptimizer(Optimizer):
    """
    Sampling-based optimization warm-started from the first guess.

    Every iteration evaluates a population of candidates: with ``include_nominal``, the
    ``N`` guesses unperturbed, then Gaussian perturbations of the current solution.
    The perturbations are drawn per parameter with standard deviation
    ``sigma[d % len(sigma)]``, resampled until in ``[0, 1]`` with ``clamp_parameters``:
    a truncated Gaussian, whose samples lean inward near the bounds. Sine-curve phases
    are truncated likewise rather than wrapped, so they cannot cross the period
    boundary, and averaging them across it (finite ``beta``) is not meaningful: use an
    infinite ``beta`` with sine curves.
    With a noise curve, they are instead drawn in the parameter space of the noise
    curve and added to the solution with `ParametricCurve.add_noise`, then clipped with
    ``clamp_parameters``.
    With ``ou_beta > 0``, they follow an Ornstein-Uhlenbeck process along the knots of
    Bezier or piecewise curves, drawn knot by knot for all samples, then clipped.

    The solution becomes the average of the candidates weighted by
    ``exp(beta * (reward - max_reward))`` or, with an infinite ``beta``, the best
    candidate ("predictive sampling"). Candidates with non-finite rewards (e.g. a
    diverging rollout) get no weight; an iteration where no reward is finite raises.
    When the evaluator reports successes and some finite candidate succeeded, only the
    successful candidates are weighted or selected. `sampled_parameters` are the last
    candidates and `sampled_rewards` and `sampled_successes` their rewards and
    successes.
    """

    USES_SUCCESSES = True

    def __init__(self, params: MPPIParams) -> None:
        super().__init__()
        self.params = params

    @property
    def params(self) -> MPPIParams:
        return self._params

    @params.setter
    def params(self, params: MPPIParams) -> None:
        """Replaces the settings of the next optimizations."""
        if self.is_running:
            raise RuntimeError(
                "MPPIParams cannot change while an optimization is in flight."
            )
        if not (params.beta >= 0.0):
            raise ValueError(f"beta must be >= 0 or inf, got {params.beta}.")
        if not 0.0 <= params.ou_beta <= 1.0:
            raise ValueError(f"ou_beta must be in [0, 1], got {params.ou_beta}.")
        if params.ou_beta > 0.0 and params.noise_curve is not None:
            raise ValueError("ou_beta cannot be combined with a noise curve.")
        noise = None if params.noise_curve is None else create_curve(params.noise_curve)
        self._params = params
        self._noise = noise

    def check(self, settings: OptimizerSettings, curve: ParametricCurve) -> None:
        super().check(settings, curve)
        sigma = self._sigma(
            curve.dimension if self._noise is None else self._noise.dimension
        )
        if self._params.ou_beta > 0.0:
            self._check_ou(curve)
            width = curve.target_dimension
            knot_sigma = sigma.reshape(-1, width)
            if np.any(knot_sigma != knot_sigma[0]):
                raise ValueError(
                    "ou_beta requires the same sigma for every knot: the length of "
                    f"sigma ({len(self._params.sigma)}) must divide the action "
                    f"dimension ({width})."
                )

    def _check_ou(self, curve: ParametricCurve) -> None:
        if curve.params.type not in _TIME_MAJOR_CURVE_TYPES:
            raise ValueError(
                "ou_beta requires a Bezier or piecewise curve, whose parameters are "
                "ordered in time."
            )

    def _run(
        self,
        settings: OptimizerSettings,
        curve: ParametricCurve,
        evaluate: Evaluator,
        initial_guesses: np.ndarray | None,
        callback: IterationCallback | None,
        rng: SamplingGenerator,
    ) -> np.ndarray:
        params = self._params
        if params.ou_beta > 0.0:
            self._check_ou(curve)
        dimension = curve.dimension
        guesses = self._split_initial_guesses(
            settings, initial_guesses, dimension, mandatory=True
        )
        noise = None if self._noise is None else self._noise.copy()
        sigma = self._sigma(dimension if noise is None else noise.dimension)
        num_nominal = len(guesses) if params.include_nominal else 0
        num_samples = settings.population - num_nominal
        nominal = guesses[:num_nominal]
        solution = guesses[0].copy()
        if params.clamp_parameters:
            nominal = np.clip(nominal, 0.0, 1.0)
            solution = np.clip(solution, 0.0, 1.0)

        positions, rewards = np.zeros((0, dimension)), np.zeros(0)
        successes = None
        for iteration in range(settings.num_iteration):
            if noise is not None:
                samples = self._perturb_with_curve(
                    rng, solution, curve, noise, sigma, num_samples
                )
            elif params.ou_beta > 0.0:
                samples = self._perturb_ou(
                    rng, solution, sigma, num_samples, curve.target_dimension
                )
            else:
                samples = self._perturb(rng, solution, sigma, num_samples)
            positions = np.concatenate([nominal, samples])

            evaluation = evaluate_candidates(evaluate, positions, require_finite=False)
            rewards, successes = evaluation.rewards, evaluation.successes
            if callback is not None:
                callback(iteration, rewards)

            finite = np.isfinite(rewards)
            if not np.any(finite):
                raise ValueError(f"The evaluator returned no finite reward: {rewards}.")
            usable = finite
            if successes is not None and np.any(successes & finite):
                usable = successes & finite
            candidates, scores = positions[usable], rewards[usable]
            if math.isfinite(params.beta):
                weights = np.exp(params.beta * (scores - scores.max()))
                solution = (weights / weights.sum()) @ candidates
            else:
                solution = candidates[int(np.argmax(scores))].copy()

        self.sampled_parameters = positions
        self.sampled_rewards = rewards
        self.sampled_successes = successes
        return solution

    def _sigma(self, dimension: int) -> np.ndarray:
        """Standard deviation of every sampled parameter."""
        sigma = np.asarray(self._params.sigma or (1.0,), dtype=float)
        if dimension % sigma.size != 0:
            raise ValueError("Sigma size must divide dimension evenly.")
        if np.any(sigma < 0.0) or not np.all(np.isfinite(sigma)):
            raise ValueError("All sigma values must be non-negative and finite.")
        # Rejection sampling needs ever more draws as sigma outgrows [0, 1].
        if (
            self._params.clamp_parameters
            and self._noise is None
            and self._params.ou_beta == 0.0
            and np.any(sigma > 1.0)
        ):
            raise ValueError("With clamp_parameters, sigma must be at most 1.")
        return np.tile(sigma, dimension // sigma.size)

    def _perturb(
        self,
        rng: SamplingGenerator,
        solution: np.ndarray,
        sigma: np.ndarray,
        num_samples: int,
    ) -> np.ndarray:
        """Gaussian perturbations, resampled until in ``[0, 1]`` when clamping."""
        samples = np.tile(solution, (num_samples, 1))
        pending = np.tile(sigma > 0.0, (num_samples, 1))
        scale = np.broadcast_to(sigma, samples.shape)
        while np.any(pending):
            samples[pending] = solution[np.nonzero(pending)[1]] + rng.normal(
                0.0, scale[pending]
            )
            if not self._params.clamp_parameters:
                break
            pending &= (samples < 0.0) | (samples > 1.0)
        return samples

    def _perturb_ou(
        self,
        rng: SamplingGenerator,
        solution: np.ndarray,
        sigma: np.ndarray,
        num_samples: int,
        width: int,
    ) -> np.ndarray:
        """Ornstein-Uhlenbeck perturbations along the knots, drawn knot by knot for all
        samples, then clipped when clamping: resampling single knots, as the independent
        draws do, would break their correlation."""
        beta = self._params.ou_beta
        num_knots = solution.size // width
        knot_sigma = sigma.reshape(num_knots, width)
        if np.any(knot_sigma != knot_sigma[0]):
            raise ValueError("ou_beta requires the same sigma for every knot.")
        sigma_eps = np.sqrt(max(0.0, 1.0 - beta * beta))
        noise = np.zeros((num_samples, num_knots, width))
        noise[:, 0, :] = rng.standard_normal((num_samples, width)) * knot_sigma[0]
        for knot in range(1, num_knots):
            eps = rng.standard_normal((num_samples, width)) * (
                sigma_eps * knot_sigma[knot]
            )
            noise[:, knot, :] = beta * noise[:, knot - 1, :] + eps
        samples = solution + noise.reshape(num_samples, solution.size)
        if self._params.clamp_parameters:
            np.clip(samples, 0.0, 1.0, out=samples)
        return samples

    def _perturb_with_curve(
        self,
        rng: SamplingGenerator,
        solution: np.ndarray,
        working_curve: ParametricCurve,
        noise: ParametricCurve,
        sigma: np.ndarray,
        num_samples: int,
    ) -> np.ndarray:
        """Shape perturbations using the private curve copy from ``optimize_async``."""
        samples = np.empty((num_samples, working_curve.dimension))
        for i in range(num_samples):
            noise.set_parameters(rng.normal(0.0, sigma))
            working_curve.set_parameters(solution)
            working_curve.add_noise(noise)
            samples[i] = working_curve.parameters
        if self._params.clamp_parameters:
            np.clip(samples, 0.0, 1.0, out=samples)
        return samples
