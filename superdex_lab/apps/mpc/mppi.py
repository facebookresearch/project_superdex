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
    make_generator,
    Optimizer,
    OptimizerSettings,
)
from .curves import create_curve, CurveParams, ParametricCurve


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
    curve)."""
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

    The solution becomes the average of the candidates weighted by
    ``exp(beta * (reward - max_reward))`` or, with an infinite ``beta``, the best
    candidate ("predictive sampling"). Candidates with non-finite rewards (e.g. a
    diverging rollout) get no weight; an iteration where no reward is finite raises.
    `sampled_parameters` are the last candidates and `sampled_rewards` their rewards.
    """

    def __init__(self, params: MPPIParams) -> None:
        if not (params.beta >= 0.0):
            raise ValueError(f"beta must be >= 0 or inf, got {params.beta}.")
        super().__init__()
        self._params = params
        self._noise = (
            None if params.noise_curve is None else create_curve(params.noise_curve)
        )

    def check(self, settings: OptimizerSettings, curve: ParametricCurve) -> None:
        super().check(settings, curve)
        self._sigma(curve.dimension if self._noise is None else self._noise.dimension)

    def _run(
        self,
        settings: OptimizerSettings,
        curve: ParametricCurve,
        evaluate: Evaluator,
        initial_guesses: np.ndarray | None,
        callback: IterationCallback | None,
    ) -> np.ndarray:
        dimension = curve.dimension
        guesses = self._split_initial_guesses(
            settings, initial_guesses, dimension, mandatory=True
        )
        noise = None if self._noise is None else self._noise.copy()
        sigma = self._sigma(dimension if noise is None else noise.dimension)
        rng = make_generator(settings.seed)
        num_nominal = len(guesses) if self._params.include_nominal else 0
        num_samples = settings.population - num_nominal
        nominal = guesses[:num_nominal]
        solution = guesses[0].copy()
        if self._params.clamp_parameters:
            nominal = np.clip(nominal, 0.0, 1.0)
            solution = np.clip(solution, 0.0, 1.0)

        positions, rewards = np.zeros((0, dimension)), np.zeros(0)
        for iteration in range(settings.num_iteration):
            if noise is None:
                samples = self._perturb(rng, solution, sigma, num_samples)
            else:
                samples = self._perturb_with_curve(
                    rng, solution, curve, noise, sigma, num_samples
                )
            positions = np.concatenate([nominal, samples])

            rewards = evaluate_candidates(evaluate, positions, require_finite=False)
            if callback is not None:
                callback(iteration, rewards)

            finite = np.isfinite(rewards)
            if not np.any(finite):
                raise ValueError(f"The evaluator returned no finite reward: {rewards}.")
            candidates, scores = positions[finite], rewards[finite]
            if math.isfinite(self._params.beta):
                weights = np.exp(self._params.beta * (scores - scores.max()))
                solution = (weights / weights.sum()) @ candidates
            else:
                solution = candidates[int(np.argmax(scores))].copy()

        self.sampled_parameters = positions
        self.sampled_rewards = rewards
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
            and np.any(sigma > 1.0)
        ):
            raise ValueError("With clamp_parameters, sigma must be at most 1.")
        return np.tile(sigma, dimension // sigma.size)

    def _perturb(
        self,
        rng: np.random.Generator,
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

    def _perturb_with_curve(
        self,
        rng: np.random.Generator,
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
