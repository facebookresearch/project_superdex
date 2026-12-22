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

"""Particle swarm optimization (PSO) of MPC curve parameters."""

from __future__ import annotations

import dataclasses

import numpy as np

from .controller import (
    evaluate_candidates,
    Evaluator,
    IterationCallback,
    Optimizer,
    OptimizerSettings,
    SamplingGenerator,
)
from .curves import ParametricCurve


@dataclasses.dataclass(frozen=True)
class PSOParams:
    w: float = 0.8
    """Inertia weight."""
    c1: float = 0.2
    """Weight of the attraction to the particle's best position."""
    c2: float = 0.2
    """Weight of the attraction to the swarm's best position."""


def reflect_into_unit_interval(positions: np.ndarray) -> np.ndarray:
    """Folds positions into ``[0, 1]`` by repeated mirror reflection at 0 and 1."""
    folded = np.abs(positions)
    folded = folded - 2.0 * np.floor(folded / 2.0)
    return np.where(folded > 1.0, 2.0 - folded, folded)


class ParticleSwarmOptimizer(Optimizer):
    """
    Particle swarm optimization in ``[0, 1]^K``.

    Particle ``i`` starts at guess ``i % N`` (unclamped), or uniformly in ``[0, 1]^K``
    without guesses, with a velocity uniform in ``[-1, 1]^K``. The initial swarm is
    evaluated (each guess once, as particles sharing a guess share its reward), then
    every iteration updates each coordinate as::

        v = w v + r_p c1 (personal_best - x) + r_g c2 (global_best - x)
        x = reflect(x + v)

    with ``r_p, r_g ~ U[0, 1]`` drawn per coordinate and no velocity clamping. Bests are
    only replaced by strictly better rewards. There are ``num_iteration + 1``
    evaluations. `sampled_parameters` and `sampled_rewards` are the personal bests.
    Successes reported by the evaluator are ignored.
    """

    def __init__(self, params: PSOParams) -> None:
        super().__init__()
        self._params = params

    def _run(
        self,
        settings: OptimizerSettings,
        curve: ParametricCurve,
        evaluate: Evaluator,
        initial_guesses: np.ndarray | None,
        callback: IterationCallback | None,
        rng: SamplingGenerator,
    ) -> np.ndarray:
        dimension = curve.dimension
        guesses = self._split_initial_guesses(
            settings, initial_guesses, dimension, mandatory=False
        )
        population = settings.population

        # Draws are interleaved per coordinate: position (without guesses), velocity.
        if len(guesses) > 0:
            particle_guess = np.arange(population) % len(guesses)
            position = guesses[particle_guess]
            velocity = rng.uniform(-1.0, 1.0, (population, dimension))
            reward = evaluate_candidates(evaluate, guesses).rewards[particle_guess]
        else:
            draws = rng.random((population, dimension, 2))
            position = draws[..., 0]
            velocity = -1.0 + 2.0 * draws[..., 1]
            reward = evaluate_candidates(evaluate, position).rewards
        best_position, best_reward = position.copy(), reward.copy()
        if callback is not None:
            callback(0, reward)
        index = int(np.argmax(reward))
        global_position, global_reward = best_position[index].copy(), reward[index]

        for iteration in range(settings.num_iteration):
            draws = rng.random((population, dimension, 2))
            velocity = (
                self._params.w * velocity
                + draws[..., 0] * self._params.c1 * (best_position - position)
                + draws[..., 1] * self._params.c2 * (global_position - position)
            )
            position = reflect_into_unit_interval(position + velocity)

            reward = evaluate_candidates(evaluate, position).rewards
            if callback is not None:
                callback(iteration + 1, reward)
            improved = reward > best_reward
            best_position[improved] = position[improved]
            best_reward[improved] = reward[improved]
            index = int(np.argmax(reward))
            if reward[index] > global_reward:
                global_position, global_reward = position[index].copy(), reward[index]

        self.sampled_parameters = best_position
        self.sampled_rewards = best_reward
        return global_position
