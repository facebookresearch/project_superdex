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
Common stack of the model predictive controllers (MPC) of SuperDex Lab.

A controller drives a Gymnasium environment with a parametric curve ``u(t)`` whose
parameters conventionally use the normalized domain ``[0, 1]^K``; curves enforce that
domain only when input clamping is enabled. Every few control steps, an
optimizer (see ``pso.py`` and ``mppi.py``) searches for the parameters maximizing the sum of
environment rewards over the curve horizon. Candidates are rolled out in copies of the
environment living in spawned worker processes (a ``HybridVectorEnv``), each restored from
a snapshot of the live environment. Environments must therefore implement
``capture_snapshot``, ``restore_snapshot`` and ``get_control_timestep``, as ``MochiEnv``
does.

This module holds the optimizer protocol and the receding-horizon controller. The curves
are in ``curves.py`` and the rollout workers in ``rollout.py``.
"""

from __future__ import annotations

import abc
import collections
import concurrent.futures
import dataclasses
import logging
import math
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from typing import Literal, TypeAlias

import gymnasium as gym
import numpy as np

from .curves import create_curve, CurveParams, ParametricCurve
from .rollout import (
    curve_actions,
    Evaluation,
    rollout_steps,
    RolloutContext,
    RolloutEvaluator,
    RolloutScoring,
    SnapshotEnv,
)

logger: logging.Logger = logging.getLogger(__name__)


#######################################################################################
# Optimizers.
#######################################################################################


@dataclasses.dataclass(frozen=True)
class OptimizerSettings:
    """Settings shared by all optimizers. Rewards are maximized."""

    population: int = 64
    """Number of candidates evaluated per iteration."""
    num_iteration: int = 1
    """Number of optimization iterations, as defined by each optimizer: PSO evaluates
    its initial swarm, then performs ``num_iteration`` updates; MPPI evaluates
    ``num_iteration`` populations."""
    seed: int | None = 5489
    """Seed of the sampling generator, recreated at every optimization: every replan
    draws the same samples. These common random numbers are a well-known technique to
    remove the sampling noise from policy search: candidates, and replans, are compared
    on the same random draws, so that differences in reward come from the parameters.
    The cost is that the search only explores along those draws. None samples from a
    copy of NumPy's global legacy stream (``np.random``) taken when the optimization is
    launched, leaving the global stream untouched."""
    advance_seed: bool = False
    """If True, the controller's ``k``-th optimization since its last reset uses
    ``seed + k``, so that successive replans explore different samples. Requires an
    integer seed."""


SamplingGenerator: TypeAlias = np.random.Generator | np.random.RandomState
"""Random generator of the optimizers' sampling."""


def make_generator(seed: int | None) -> SamplingGenerator:
    """Sampling generator of the optimizers: a Mersenne twister seeded with ``seed``, the
    generator of the C++ `mochi_mpc` optimizers these port, or, for None, a copy of the
    global legacy stream."""
    if seed is not None:
        return np.random.Generator(np.random.MT19937(seed))
    generator = np.random.RandomState()
    generator.set_state(np.random.get_state())
    return generator


Evaluator = Callable[[np.ndarray], np.ndarray | Evaluation]
"""Maps ``(population, dimension)`` candidate parameters to ``(population,)`` rewards,
or to an `Evaluation` that also reports which candidates succeeded."""
IterationCallback = Callable[[int, np.ndarray], None]
"""Called with the iteration index and the candidate rewards after every evaluation, on
the optimizer thread. Every optimization numbers its first evaluation 0 (the initial
swarm for PSO, the first population for MPPI). MPPI reports raw candidate rewards,
which may include NaN or positive or negative infinity."""


def _rewards_of(result: np.ndarray | Evaluation) -> np.ndarray:
    return result.rewards if isinstance(result, Evaluation) else result


def evaluate_candidates(
    evaluate: Evaluator, positions: np.ndarray, *, require_finite: bool = True
) -> Evaluation:
    """Evaluation of the candidates (one per row), validating the evaluator's output."""
    result = evaluate(positions)
    rewards = np.asarray(_rewards_of(result), dtype=float)
    if rewards.shape != (len(positions),):
        raise ValueError(
            f"The evaluator returned rewards of shape {rewards.shape}, expected "
            f"({len(positions)},)."
        )
    if require_finite and not np.all(np.isfinite(rewards)):
        raise ValueError(f"The evaluator returned non-finite rewards: {rewards}.")
    successes = result.successes if isinstance(result, Evaluation) else None
    if successes is not None:
        successes = np.asarray(successes)
        if successes.dtype != np.bool_ or successes.shape != rewards.shape:
            raise ValueError(
                f"The evaluator returned successes of dtype {successes.dtype} and "
                f"shape {successes.shape}, expected booleans of shape "
                f"({len(positions)},)."
            )
    return Evaluation(rewards, successes)


_DEFAULT_HISTORY_WINDOW = 500


_HISTORY_COLUMNS = (
    "iterations",
    "seconds",
    "total_seconds",
    "reward_max",
    "reward_min",
)
"""Fields of `OptimizationHistory` recorded per iteration, in row order."""


@dataclasses.dataclass(frozen=True)
class OptimizationHistory:
    """What an optimizer recorded, one entry per iteration (evaluation of candidates).
    PSO also evaluates its initial swarm, so it records ``num_iteration + 1`` entries
    per optimization; MPPI records ``num_iteration``."""

    iterations: np.ndarray
    """Integer indices of the iterations in the window, counted over all
    optimizations."""
    seconds: np.ndarray
    """Wall-clock time [s] spent evaluating the candidates of each iteration."""
    total_seconds: np.ndarray
    """Running total of `seconds` over all optimizations."""
    reward_max: np.ndarray
    """Highest finite candidate reward of each iteration (NaN without one)."""
    reward_min: np.ndarray
    """Lowest finite candidate reward of each iteration (NaN without one)."""
    last_run_max: np.ndarray
    """Highest finite candidate reward of each iteration of the last completed
    optimization."""
    last_run_mean: np.ndarray
    """Mean finite candidate reward of each iteration of the last completed
    optimization."""
    last_run_min: np.ndarray
    """Lowest finite candidate reward of each iteration of the last completed
    optimization."""
    window_size: int = _DEFAULT_HISTORY_WINDOW
    """Capacity of the rolling history, even before it fills."""


class Optimizer(abc.ABC):
    """
    Derivative-free optimizer of curve parameters. Optimizations run on a background
    thread, so that `optimize_async` can overlap with the simulation of the live
    environment until `join`. Every evaluation of candidates is timed and recorded, and
    exposed through `history`.
    """

    HISTORY_WINDOW = _DEFAULT_HISTORY_WINDOW
    """Number of most recent iterations kept in the history."""
    USES_SUCCESSES = False
    """Whether the optimizer uses the successes the evaluator reports."""

    def __init__(self) -> None:
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._future: concurrent.futures.Future[np.ndarray] | None = None
        self._closed = False
        self._running = False
        self.sampled_parameters = np.zeros((0, 0))
        """Candidates retained by the last optimization, one per row."""
        self.sampled_rewards = np.zeros(0)
        """Rewards of `sampled_parameters`."""
        self.sampled_successes: np.ndarray | None = None
        """Success flags of `sampled_parameters`, when the evaluator reports them."""
        # Written on the optimization thread, read on the caller's thread.
        self._history_lock = threading.Lock()
        self._history_rows: collections.deque[tuple[float, ...]] = collections.deque(
            maxlen=self.HISTORY_WINDOW
        )
        self._num_iterations = 0
        self._total_seconds = 0.0
        self._last_run_stats = np.zeros((0, 3))

    def optimize(
        self,
        settings: OptimizerSettings,
        curve: ParametricCurve,
        evaluate: Evaluator,
        initial_guesses: np.ndarray | None,
        callback: IterationCallback | None = None,
    ) -> np.ndarray:
        """Runs an optimization and returns the best parameters found."""
        self.optimize_async(settings, curve, evaluate, initial_guesses, callback)
        return self.join()

    def optimize_async(
        self,
        settings: OptimizerSettings,
        curve: ParametricCurve,
        evaluate: Evaluator,
        initial_guesses: np.ndarray | None,
        callback: IterationCallback | None = None,
    ) -> None:
        """Starts an optimization in the background. ``curve`` defines the parameter
        space; it is copied, so the caller may keep modifying it. The sampling generator
        is created here, on the caller's thread."""
        if self._closed:
            raise RuntimeError("optimize_async called after close.")
        if self._running:
            raise RuntimeError(
                "optimize_async called while an optimization is in flight; call join "
                "first."
            )
        rng = make_generator(settings.seed)
        # Set before submitting: the run may start, and query it, before submit returns.
        self._running = True
        try:
            self._future = self._executor.submit(
                self._recorded_run,
                settings,
                curve.copy(),
                evaluate,
                initial_guesses,
                callback,
                rng,
            )
        except BaseException:
            self._running = False
            raise

    def join(self) -> np.ndarray:
        """Waits for the optimization in flight and returns its result, re-raising any
        error raised during the optimization."""
        future = self._future
        if future is None:
            raise RuntimeError("join called with no optimization in flight.")
        try:
            return future.result()
        finally:
            # An interrupted wait keeps the optimization tracked until it completes.
            if future.done():
                self._future = None
                self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def close(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=True)

    def check(self, settings: OptimizerSettings, curve: ParametricCurve) -> None:
        """Raises if ``settings`` cannot optimize ``curve``, before any rollout."""
        del curve
        if settings.population <= 0:
            raise ValueError("Population must be positive.")
        if settings.advance_seed and settings.seed is None:
            raise ValueError("advance_seed requires an integer seed.")

    def history(self) -> OptimizationHistory:
        """Snapshot of the recorded iterations; safe while an optimization runs."""
        with self._history_lock:
            rows = np.array(self._history_rows, dtype=float).reshape(
                -1, len(_HISTORY_COLUMNS)
            )
            last_run = self._last_run_stats
        columns = {name: rows[:, i] for i, name in enumerate(_HISTORY_COLUMNS)}
        columns["iterations"] = columns["iterations"].astype(np.int64)
        return OptimizationHistory(
            **columns,
            last_run_max=last_run[:, 0],
            last_run_mean=last_run[:, 1],
            last_run_min=last_run[:, 2],
            window_size=self.HISTORY_WINDOW,
        )

    def _recorded_run(
        self,
        settings: OptimizerSettings,
        curve: ParametricCurve,
        evaluate: Evaluator,
        initial_guesses: np.ndarray | None,
        callback: IterationCallback | None,
        rng: SamplingGenerator,
    ) -> np.ndarray:
        run_stats: list[tuple[float, float, float]] = []

        def timed_evaluate(parameters: np.ndarray) -> np.ndarray | Evaluation:
            start = time.perf_counter()
            rewards = evaluate(parameters)
            seconds = time.perf_counter() - start
            values = np.asarray(_rewards_of(rewards), dtype=float).ravel()
            finite = values[np.isfinite(values)]
            high, mean, low = (
                (finite.max(), finite.mean(), finite.min())
                if finite.size
                else (math.nan,) * 3
            )
            run_stats.append((high, mean, low))
            with self._history_lock:
                self._total_seconds += seconds
                self._history_rows.append(
                    (self._num_iterations, seconds, self._total_seconds, high, low)
                )
                self._num_iterations += 1
            return rewards

        result = self._run(
            settings, curve, timed_evaluate, initial_guesses, callback, rng
        )
        with self._history_lock:
            self._last_run_stats = np.array(run_stats, dtype=float).reshape(-1, 3)
        return result

    @staticmethod
    def _split_initial_guesses(
        settings: OptimizerSettings,
        initial_guesses: np.ndarray | None,
        dimension: int,
        mandatory: bool,
    ) -> np.ndarray:
        """Validates the initial guesses and returns them as a ``(N, dimension)``
        array."""
        if settings.population <= 0:
            raise ValueError("Population must be positive.")
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        guesses = (
            np.zeros(0)
            if initial_guesses is None
            else np.asarray(initial_guesses, dtype=float).ravel()
        )
        if guesses.size % dimension != 0:
            raise ValueError("initial guess size must be a multiple of dimension.")
        num_guesses = guesses.size // dimension
        if mandatory and num_guesses < 1:
            raise ValueError("initial guess must be provided.")
        if num_guesses > settings.population:
            raise ValueError("number of initial guesses must not exceed population.")
        return guesses.reshape(num_guesses, dimension)

    @abc.abstractmethod
    def _run(
        self,
        settings: OptimizerSettings,
        curve: ParametricCurve,
        evaluate: Evaluator,
        initial_guesses: np.ndarray | None,
        callback: IterationCallback | None,
        rng: SamplingGenerator,
    ) -> np.ndarray:
        """Runs the optimization with the sampling generator ``rng``; called on the
        background thread."""


#######################################################################################
# Receding-horizon controller.
#######################################################################################


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Optimization and replay schedule of an MPC controller."""

    mode: Literal["pre_optimize", "online"] = "online"
    """Optimize once in ``prepare`` and replay open-loop, or replan while acting."""
    replan_every: int = 1
    """Online: number of control steps between replans."""
    in_opt: bool = False
    """Online: pre-roll the committed control inside the optimization, instead of
    re-basing its result by the elapsed replan window when it is installed."""
    asynchronous: bool = True
    """Online: optimize in the background while the live environment steps, installing
    every result one replan window after its launch. If False, every replan optimizes
    from the current state and blocks until the result is installed."""
    warm_start: bool = True
    """Online: pass the current plan as the initial guess of every optimization."""
    initial_guess: float | tuple[float, ...] | None = 0.5
    """Initial plan of the first curve: a scalar for every parameter, a full vector, or
    None for zero parameters. It is the initial guess of the first optimization, except
    that None passes no guess to a pre_optimize optimization (an online warm start
    passes the zero plan). Curves created by a switch get theirs from the transfer."""
    reset_seed: int = 0
    """Seed of the rollout environments' first reset. Every rollout then restores a
    snapshot of the live environment, which overrides that state when the snapshot
    covers the random generator, as `MochiEnv` snapshots do."""


TransferFn = Callable[[ParametricCurve, ParametricCurve], None]


class ControllerConfigError(ValueError):
    """A curve and schedule incompatible with the live control time step."""


@dataclasses.dataclass(frozen=True)
class PlanResult:
    """An online optimization result, as it is installed."""

    step_count: int
    """Number of control steps applied before this plan."""
    parameters: np.ndarray
    """Installed curve parameters."""
    sampled_parameters: np.ndarray
    sampled_rewards: np.ndarray
    sampled_successes: np.ndarray | None
    """The optimizer's `sampled_parameters`, `sampled_rewards` and `sampled_successes`."""


PlanCallback = Callable[[PlanResult], int | None]
"""Called with every installed online plan, before the next optimization is launched.
Returns the number of control steps to commit the plan for (synchronous schedules only,
at most the number of rolled-out steps), or None for ``replan_every``. Asynchronous
schedules ignore a returned length, with a warning."""
GuessFn = Callable[[SnapshotEnv], np.ndarray]
"""Returns the initial guesses of an optimization from the live environment, which it
must leave in the state it found it."""


class MPCController:
    """
    Schedules optimization and applies the resulting curve to a live environment.

    Candidates are scored with the actions and rewards of the unwrapped environment, so
    the live environment must not have action wrappers; reward wrappers are ignored. If
    the rollout workers fail (see `RolloutEvaluator`), the error surfaces at the next
    replan boundary and the following replan spawns new workers.
    ``rollout_timeout`` bounds every call to the workers [s].
    """

    def __init__(
        self,
        env_fn: Callable[[], gym.Env],
        optimizer: Optimizer,
        curve_params: CurveParams,
        settings: OptimizerSettings,
        schedule: Schedule,
        *,
        num_envs: int = 8,
        num_envs_per_worker: int = 1,
        transfer_parameters: TransferFn | None = None,
        callback: IterationCallback | None = None,
        preoptimized_parameters: np.ndarray | None = None,
        guess_fn: GuessFn | None = None,
        plan_callback: PlanCallback | None = None,
        rollout_scoring: RolloutScoring | None = None,
        rollout_timeout: float | None = None,
    ) -> None:
        if schedule.mode not in ("pre_optimize", "online"):
            raise ValueError(f"Unknown schedule mode: {schedule.mode}.")
        if schedule.replan_every < 1:
            raise ValueError(
                f"replan_every must be >= 1 (got {schedule.replan_every})."
            )
        if preoptimized_parameters is not None and schedule.mode != "pre_optimize":
            raise ValueError(
                "preoptimized_parameters can only be used in pre_optimize mode."
            )
        if not schedule.asynchronous and schedule.in_opt:
            raise ValueError("in_opt only applies to asynchronous schedules.")
        if not schedule.asynchronous and schedule.mode != "online":
            raise ValueError("asynchronous only applies to online schedules.")
        if (
            rollout_scoring is not None
            and rollout_scoring.success_key is not None
            and not optimizer.USES_SUCCESSES
        ):
            raise ValueError(
                f"{type(optimizer).__name__} ignores successes, but a success_key "
                "would still stop its rollouts at the first one."
            )
        synchronous_online = schedule.mode == "online" and not schedule.asynchronous
        if guess_fn is not None and not synchronous_online:
            raise ValueError("guess_fn requires a synchronous online schedule.")
        if plan_callback is not None and schedule.mode != "online":
            raise ValueError("plan_callback requires an online schedule.")

        self._env_fn = env_fn
        self._optimizer = optimizer
        self._settings = settings
        self._num_optimizations = 0
        self._schedule = schedule
        self._num_envs = num_envs
        self._num_envs_per_worker = num_envs_per_worker
        self._rollout_timeout = rollout_timeout
        self._transfer_parameters = transfer_parameters
        self._callback = callback
        self._guess_fn = guess_fn
        self._plan_callback = plan_callback
        self._rollout_scoring = rollout_scoring or RolloutScoring()
        self._preoptimized_parameters = (
            None
            if preoptimized_parameters is None
            else np.array(preoptimized_parameters, dtype=float)
        )
        self._curve_params = curve_params
        self._curve: ParametricCurve = create_curve(curve_params)
        if schedule.initial_guess is not None:
            dimension = self._curve.dimension
            guess = np.asarray(schedule.initial_guess, dtype=float).ravel()
            if guess.size == 1:
                guess = np.full(dimension, guess.item())
            elif guess.size != dimension:
                raise ValueError(
                    f"initial_guess has {guess.size} values, expected {dimension}."
                )
            self._curve.set_parameters(guess)
        optimizer.check(settings, self._curve)
        self._initial_curve_params = curve_params
        self._initial_parameters = self._curve.parameters
        self._curves: dict[CurveParams, ParametricCurve] = {curve_params: self._curve}
        self._step_count = 0
        self._next_replan = 0
        # The applied curve is evaluated at its elapsed time rather than shifted every
        # step, since knot curves cannot shift exactly by a fraction of a sample.
        self._plan_step = 0
        self._time_step: float | None = None
        self._evaluator: RolloutEvaluator | None = None
        self._pending_rollout_seed: int | Sequence[int] | None = None
        self._prepared = False

    @property
    def curve(self) -> ParametricCurve:
        """The curve being applied; its time zero is `plan_step` control steps ago."""
        return self._curve

    @property
    def plan_step(self) -> int:
        """Number of control steps elapsed since the time zero of `curve`."""
        return self._plan_step

    def optimization_history(self) -> OptimizationHistory:
        """Snapshot of what the optimizer recorded; safe while it runs."""
        return self._optimizer.history()

    def set_curve_params(self, params: CurveParams) -> None:
        """Validate and queue an online curve switch for ``prepare()`` or ``act()``.

        If the control time step is not known yet, horizon checks are deferred.
        A deferred validation or transfer error cancels the switch and propagates.
        """
        if self._schedule.mode != "online":
            raise ValueError("Curves can only be switched in online mode.")
        if self._time_step is not None:
            self._check_replan_window(params)
        curve = self._curves.get(params)
        if curve is None:
            curve = create_curve(params)
        self._optimizer.check(self._settings, curve)
        if curve is not self._curve and self._transfer_parameters is None:
            raise NotImplementedError(
                "transfer_parameters must be provided when switching curves."
            )
        self._curves[params] = curve
        self._curve_params = params

    def prepare(self, env: gym.Env) -> None:
        """Binds the live time step and performs pre-optimization when requested."""
        wrapper = env
        while isinstance(wrapper, gym.Wrapper):
            if isinstance(wrapper, gym.ActionWrapper):
                raise ValueError(
                    "The live environment has action wrappers, but candidates are "
                    "rolled out with the actions of the unwrapped environment."
                )
            wrapper = wrapper.env
        time_step = float(env.unwrapped.get_control_timestep())
        if self._time_step is not None and not math.isclose(time_step, self._time_step):
            raise ValueError(
                "The controller was prepared for a different control time step."
            )
        if self._prepared:
            return

        self._time_step = time_step
        self._activate_curve()
        if self._schedule.mode == "pre_optimize":
            self._check_horizon(self._curve_params)
            if self._preoptimized_parameters is None:
                self._optimize_pre(env.unwrapped)
            else:
                self.curve.set_parameters(self._preoptimized_parameters)
        self._prepared = True

    def act(self, env: gym.Env, *, last: bool = False) -> np.ndarray:
        """Returns the action for the live state. Set ``last`` when the next replan
        window will not be used; at a boundary this skips launching its optimization."""
        self.prepare(env)
        self._activate_curve()
        if self._schedule.mode == "online" and self._step_count >= self._next_replan:
            self._replan(env.unwrapped, launch_next=not last)
        action = self.curve.apply_control(self._plan_step * self._control_time_step)
        self._plan_step += 1
        self._step_count += 1
        return action

    def reset(self, rollout_seed: int | Sequence[int] | None = None) -> None:
        """Drains online work and rewinds the plan. A pre-optimized plan is replayed as
        optimized; an online plan restarts from the initial curve and guess. A
        ``rollout_seed`` also resets the rollout environments with it (an int seeds
        environment ``i`` with ``rollout_seed + i``, a sequence gives one seed per
        environment), or seeds their creation if they do not exist yet."""
        self._drain()
        if self._schedule.mode == "online":
            self._curve_params = self._initial_curve_params
            self._curve = self._curves[self._initial_curve_params]
            self._curve.set_parameters(self._initial_parameters)
        self._step_count = 0
        self._next_replan = 0
        self._plan_step = 0
        self._num_optimizations = 0
        if rollout_seed is None:
            return
        if self._evaluator is None or self._evaluator.closed:
            self._pending_rollout_seed = rollout_seed
        else:
            self._evaluator.reset(rollout_seed)

    def close(self) -> None:
        try:
            self._drain()
        finally:
            # Shutting the optimizer down first waits for an optimization a Ctrl-C left
            # running, so the workers are never closed under it.
            try:
                self._optimizer.close()
            finally:
                if self._evaluator is not None:
                    self._evaluator.close()

    def __enter__(self) -> MPCController:
        return self

    def __exit__(self, *ignored: object) -> None:
        self.close()

    @property
    def _control_time_step(self) -> float:
        if self._time_step is None:
            raise RuntimeError("prepare must be called before using the controller.")
        return self._time_step

    def _check_horizon(self, params: CurveParams) -> int:
        num_steps = rollout_steps(params.horizon, self._control_time_step)
        if num_steps < 1:
            raise ControllerConfigError(
                f"curve.horizon ({params.horizon}) must cover at least one rollout "
                f"step at the control time step ({self._control_time_step})."
            )
        return num_steps

    def _check_replan_window(self, params: CurveParams) -> None:
        num_steps = self._check_horizon(params)
        if not self._schedule.asynchronous:
            # A synchronous plan is committed from its own start, for up to every
            # rolled-out step.
            if self._schedule.replan_every > num_steps:
                raise ControllerConfigError(
                    f"replan_every ({self._schedule.replan_every}) must not exceed the "
                    f"rolled-out steps of the horizon ({num_steps})."
                )
            return
        window = self._schedule.replan_every * self._control_time_step
        if window >= params.horizon:
            raise ControllerConfigError(
                "replan window (replan_every * control time step = "
                f"{window}) must be strictly less than the MPC horizon "
                f"({params.horizon})."
            )
        # Asynchronously without in_opt, a plan is applied one window after its launch,
        # for one more window, which must stay inside the rolled-out steps.
        if not self._schedule.in_opt and 2 * self._schedule.replan_every > num_steps:
            raise ControllerConfigError(
                f"Without in_opt, 2 * replan_every ({2 * self._schedule.replan_every}) "
                f"must not exceed the rolled-out steps of the horizon ({num_steps})."
            )

    def _activate_curve(self) -> None:
        params = self._curve_params
        try:
            if self._schedule.mode == "online":
                self._check_replan_window(params)
            curve = self._curves[params]
            if curve is self._curve:
                return
            if self._transfer_parameters is None:
                raise NotImplementedError(
                    "transfer_parameters must be provided when switching curves."
                )
            candidate = curve.copy()
            self._transfer_parameters(self._rebased_curve(self._plan_step), candidate)
            curve.set_parameters(candidate.parameters)
        except Exception:
            self._curve_params = self._curve.params
            raise
        self._drain()
        self._step_count = 0
        self._next_replan = 0
        self._plan_step = 0
        self._curve = curve

    def _rebased_curve(self, steps: int) -> ParametricCurve:
        """Copy of the applied curve whose time zero is ``steps`` steps later."""
        curve = self.curve.copy()
        if steps > 0:
            curve.shift_time_offset(steps * self._control_time_step)
        return curve

    def _replan(self, env: SnapshotEnv, launch_next: bool = True) -> None:
        if not self._schedule.asynchronous:
            self._launch(env, pre_roll=False)
            commit_steps = self._install()
            self._plan_step = 0
            self._next_replan = self._step_count + self._commit_steps(commit_steps)
            return
        # Nothing is in flight at the first step, or after a failed replan.
        fresh = self._step_count == 0 or not self._optimizer.is_running
        if fresh:
            self._launch(env, pre_roll=False)
        if self._install() is not None:
            warnings.warn(
                "plan_callback returned a commit length, which only synchronous "
                "schedules use; ignoring it.",
                stacklevel=3,
            )
        # A stale result was rolled out from its launch, `replan_every` steps ago.
        stale = not fresh and not self._schedule.in_opt
        self._plan_step = self._schedule.replan_every if stale else 0
        self._next_replan = self._step_count + self._schedule.replan_every
        if launch_next:
            self._launch(env, pre_roll=self._schedule.in_opt)

    def _install(self) -> int | None:
        """Installs the optimization result; returns the plan callback's commit length."""
        self.curve.set_parameters(self._optimizer.join())
        if self._plan_callback is None:
            return None
        optimizer = self._optimizer
        return self._plan_callback(
            PlanResult(
                step_count=self._step_count,
                parameters=self.curve.parameters,
                sampled_parameters=optimizer.sampled_parameters,
                sampled_rewards=optimizer.sampled_rewards,
                sampled_successes=optimizer.sampled_successes,
            )
        )

    def _commit_steps(self, requested: int | None) -> int:
        if requested is None:
            return self._schedule.replan_every
        limit = rollout_steps(self.curve.params.horizon, self._control_time_step)
        valid = isinstance(requested, (int, np.integer)) and not isinstance(
            requested, bool
        )
        if not valid or not 1 <= requested <= limit:
            raise ValueError(
                f"plan_callback returned {requested!r} commit steps; expected an "
                f"integer in [1, {limit}]."
            )
        return int(requested)

    def _launch(self, env: SnapshotEnv, pre_roll: bool) -> None:
        replan_every = self._schedule.replan_every
        pre_roll_actions = np.zeros((0, self.curve.target_dimension))
        if pre_roll:
            pre_roll_actions = curve_actions(
                self.curve,
                replan_every,
                self._control_time_step,
                start_step=self._plan_step,
            )
        rollout_curve = self._rebased_curve(
            self._plan_step + (replan_every if pre_roll else 0)
        )
        initial_guesses = None
        if self._guess_fn is not None:
            initial_guesses = np.asarray(self._guess_fn(env), dtype=float)
        elif self._schedule.warm_start:
            initial_guesses = rollout_curve.parameters
        self._load_evaluator(env, rollout_curve, pre_roll_actions)
        self._optimizer.optimize_async(
            self._next_settings(),
            rollout_curve,
            self._rollout_evaluator.evaluate,
            initial_guesses,
            self._callback,
        )

    def _next_settings(self) -> OptimizerSettings:
        settings = self._settings
        if settings.advance_seed and settings.seed is not None:
            settings = dataclasses.replace(
                settings, seed=settings.seed + self._num_optimizations
            )
        self._num_optimizations += 1
        return settings

    def _optimize_pre(self, env: SnapshotEnv) -> None:
        curve = self.curve
        self._load_evaluator(env, curve.copy(), np.zeros((0, curve.target_dimension)))
        initial_guesses = (
            None if self._schedule.initial_guess is None else curve.parameters
        )
        curve.set_parameters(
            self._optimizer.optimize(
                self._next_settings(),
                curve,
                self._rollout_evaluator.evaluate,
                initial_guesses,
                self._callback,
            )
        )

    def _load_evaluator(
        self,
        env: SnapshotEnv,
        curve: ParametricCurve,
        pre_roll_actions: np.ndarray,
    ) -> None:
        evaluator = self._rollout_evaluator
        evaluator.load(
            RolloutContext(
                snapshot=env.capture_snapshot(),
                curve=curve,
                num_steps=rollout_steps(curve.params.horizon, self._control_time_step),
                pre_roll_actions=pre_roll_actions,
                scoring=self._rollout_scoring,
            )
        )

    @property
    def _rollout_evaluator(self) -> RolloutEvaluator:
        if self._evaluator is not None and self._evaluator.closed:
            self._evaluator = None  # Failed workers are replaced.
        if self._evaluator is None:
            seed = self._pending_rollout_seed
            evaluator = RolloutEvaluator(
                self._env_fn,
                self._num_envs,
                self._num_envs_per_worker,
                seed=self._schedule.reset_seed if seed is None else seed,
                timeout=self._rollout_timeout,
            )
            self._pending_rollout_seed = None
            if not math.isclose(evaluator.time_step, self._control_time_step):
                evaluator.close()
                raise ValueError(
                    "The live environment and the rollout environments have different "
                    "control time steps."
                )
            self._evaluator = evaluator
        return self._evaluator

    def _drain(self) -> None:
        """Waits for, and discards, the optimization in flight. Its plan is no longer
        wanted, so an error it raised is logged instead of re-raised."""
        if self._optimizer.is_running:
            try:
                self._optimizer.join()
            except Exception:
                logger.warning("Discarded a failed optimization.", exc_info=True)
