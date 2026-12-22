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
Rollouts of the candidates of model predictive control (MPC) in worker environments.

Candidate curves are rolled out in copies of the environment living in spawned worker
processes (a ``HybridVectorEnv``), each restored from a snapshot of the live environment.
Environments must therefore implement ``capture_snapshot``, ``restore_snapshot`` and
``get_control_timestep``, as ``MochiEnv`` does.

Rollouts step the unwrapped environment: candidates are scored with its actions and
rewards, not those of the wrappers of the live environment.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
from gymnasium.vector import AutoresetMode
from gymnasium.vector.async_vector_env import AsyncState
from superdex.lab.gym.utils.vector import HybridVectorEnv

from .curves import ParametricCurve

logger: logging.Logger = logging.getLogger(__name__)


class SnapshotEnv(Protocol):
    """
    Protocol of the (unwrapped) environments controlled by MPC.

    - The snapshot must cover all the state that affects `step`, including its random
      generator, for rollouts to be deterministic (`MochiEnv` snapshots do).
    - Worker processes are spawned, so the environment factory must be picklable by
      reference: no lambdas or functions defined in a notebook.
    - Scripts creating controllers need an ``if __name__ == "__main__":`` guard.
    """

    def capture_snapshot(self) -> Any: ...

    def restore_snapshot(self, snapshot: Any) -> None: ...

    def get_control_timestep(self) -> float: ...


def rollout_steps(horizon: float, time_step: float) -> int:
    """Number of control steps rolled out to cover the horizon."""
    # Rounding first keeps a horizon that is a whole number of steps up to floating
    # point error (e.g. 0.07 / 0.01 = 7.000000000000001) from gaining a step.
    return math.ceil(round(horizon / time_step, 9))


def curve_actions(
    curve: ParametricCurve, num_steps: int, time_step: float, *, start_step: int = 0
) -> np.ndarray:
    """Actions of the curve at times ``(start_step + k) * time_step``."""
    return np.array(
        [curve.apply_control((start_step + k) * time_step) for k in range(num_steps)]
    )


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """Rewards of candidates and, when the evaluator reports them, their successes."""

    rewards: np.ndarray
    successes: np.ndarray | None = None
    """Per-candidate success flags, or None when the evaluator does not report them."""


@dataclasses.dataclass(frozen=True)
class RolloutScoring:
    """Optional success and termination handling of the rollouts; off by default."""

    success_key: str | None = None
    """Key of the step ``info`` flag marking success. A rollout stops at its first
    success and reports it, with its rewards summed up to that step: among successes,
    positive rewards favor late ones. The key must be in the ``info`` of the first
    step, so that a misspelled key raises. None reports no successes."""
    termination_penalty: float | None = None
    """Reward added for every remaining step when a rollout terminates or is truncated
    without success. None adds nothing."""


@dataclasses.dataclass(frozen=True)
class RolloutContext:
    """What every worker needs to evaluate the candidates of one optimization."""

    snapshot: Any
    """Snapshot of the live environment the rollouts start from."""
    curve: ParametricCurve
    """Curve template; candidate parameters are set on a copy."""
    num_steps: int
    pre_roll_actions: np.ndarray
    """Actions executed before every rollout, e.g. the committed control."""
    scoring: RolloutScoring = RolloutScoring()


class MPCRolloutWrapper(gym.Wrapper):
    """Worker-side wrapper evaluating candidates of the optimization: restores the
    solve snapshot, rolls out one candidate curve and returns the summed reward. The
    rollouts step the unwrapped environment, whose state the snapshot covers, so that
    stateful wrappers (e.g. step counters) cannot leak between candidates. Workers are
    only driven through `mpc_load` and `mpc_rollout`, so the wrapper hides the spaces
    and reset results of the environment, which may then use any spaces."""

    def __init__(self, env: gym.Env, slot: int) -> None:
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0.0, 0.0, (1,), np.float64)
        self.action_space = gym.spaces.Box(0.0, 0.0, (1,), np.float64)
        self._slot = slot
        self._context: RolloutContext | None = None
        self._curve: ParametricCurve | None = None
        self._start: Any = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self.env.reset(seed=seed, options=options)
        return np.zeros(1), {}

    def mpc_load(self, context: RolloutContext) -> None:
        """Loads the context of a new optimization, executing the pre-roll once."""
        unwrapped = self.env.unwrapped
        unwrapped.restore_snapshot(context.snapshot)
        self._start = context.snapshot
        for action in context.pre_roll_actions:
            _, _, terminated, truncated, _ = unwrapped.step(action)
            if terminated or truncated:
                self._start = None
                break
        else:
            if len(context.pre_roll_actions) > 0:
                self._start = unwrapped.capture_snapshot()
        self._context = context
        self._curve = context.curve.copy()

    def mpc_rollout(self, parameters: np.ndarray) -> tuple[float, bool | None] | None:
        """Rolls out the candidate of this slot in ``parameters`` (one row per slot)
        and returns its summed reward and success (None without a success key). Slots
        without a candidate return None.

        Without a ``termination_penalty``, a termination just stops the sum, so with
        negative rewards an early termination scores better, and a pre-roll ending the
        episode scores every candidate 0.
        """
        if self._slot >= len(parameters):
            return None
        context, curve = self._context, self._curve
        if context is None or curve is None:
            raise RuntimeError("mpc_load must be called before mpc_rollout.")
        success_key = context.scoring.success_key
        no_success = None if success_key is None else False
        if self._start is None:  # The pre-roll ended the episode.
            return 0.0, no_success
        curve.set_parameters(parameters[self._slot])
        unwrapped = self.env.unwrapped
        unwrapped.restore_snapshot(self._start)
        actions = curve_actions(
            curve, context.num_steps, unwrapped.get_control_timestep()
        )
        total = 0.0
        for step, action in enumerate(actions, start=1):
            _, reward, terminated, truncated, info = unwrapped.step(action)
            total += float(reward)
            if success_key is not None:
                if step == 1 and success_key not in info:
                    raise KeyError(
                        f"success_key {success_key!r} is not in the step info "
                        f"(keys: {sorted(info)})."
                    )
                if info.get(success_key, False):
                    return total, True
            if terminated or truncated:
                penalty = context.scoring.termination_penalty
                if penalty is not None:
                    total += (context.num_steps - step) * penalty
                break
        return total, no_success


def _make_rollout_env(env_fn: Callable[[], gym.Env], slot: int) -> gym.Env:
    return MPCRolloutWrapper(env_fn(), slot)


class RolloutEvaluator:
    """
    Evaluates candidate curves in ``num_envs`` copies of the environment, distributed
    over spawned worker processes (``num_envs_per_worker`` per process).

    If a worker raises, dies or exceeds ``timeout`` seconds, the workers are terminated
    and the evaluator is closed: the error is re-raised, and later calls fail.
    """

    def __init__(
        self,
        env_fn: Callable[[], gym.Env],
        num_envs: int,
        num_envs_per_worker: int = 1,
        seed: int | Sequence[int] = 0,
        timeout: float | None = None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive.")
        self.num_envs = num_envs
        self._timeout = timeout
        self._closed = False
        self._pending_context: RolloutContext | None = None
        self._vector_env = HybridVectorEnv(
            [
                functools.partial(_make_rollout_env, env_fn, slot)
                for slot in range(num_envs)
            ],
            num_envs_per_worker=num_envs_per_worker,
            autoreset_mode=AutoresetMode.DISABLED,
        )
        try:
            self.reset(seed)
            self.time_step: float = self._call("get_control_timestep")[0]
        except BaseException:
            self.close()
            raise

    def reset(self, seed: int | Sequence[int]) -> None:
        """Resets every rollout environment: an int seeds environment ``i`` with
        ``seed + i``, a sequence gives one seed per environment."""
        seeds = (
            [seed + i for i in range(self.num_envs)] if isinstance(seed, int) else seed
        )
        if len(seeds) != self.num_envs:
            raise ValueError(
                f"Expected {self.num_envs} rollout seeds, got {len(seeds)}."
            )
        size = self._vector_env.num_envs_per_worker
        # Group the global per-env seeds before calling the outer vector env directly
        # for its timed reset; sending a scalar would offset it at both levels.
        worker_seeds = [
            list(seeds[i : i + size]) for i in range(0, self.num_envs, size)
        ]
        with self._worker_operation("reset"):
            workers = self._vector_env.env
            workers.reset_async(seed=worker_seeds)
            workers.reset_wait(timeout=self._timeout)

    def load(self, context: RolloutContext) -> None:
        """Sets the context of a new optimization. It is sent to the workers by the next
        `evaluate`, so that asynchronous optimizations load it off the caller's thread.
        """
        self._pending_context = context

    def evaluate(self, parameters: np.ndarray) -> np.ndarray | Evaluation:
        """Returns the summed reward of every candidate (one per row), with their
        successes when the rollouts report them."""
        if self._pending_context is not None:
            self._call("mpc_load", self._pending_context)
            self._pending_context = None
        parameters = np.atleast_2d(np.asarray(parameters, dtype=float))
        rewards = np.empty(len(parameters))
        successes: list[bool | None] = []
        for start in range(0, len(parameters), self.num_envs):
            batch = parameters[start : start + self.num_envs]
            results = self._call("mpc_rollout", batch)[: len(batch)]
            rewards[start : start + len(batch)] = [reward for reward, _ in results]
            successes.extend(success for _, success in results)
        if all(success is None for success in successes):
            return rewards
        return Evaluation(rewards, np.array(successes, dtype=bool))

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._vector_env.close()

    def _call(self, name: str, *args: Any) -> tuple[Any, ...]:
        with self._worker_operation(name):
            workers = self._vector_env.env
            workers.call_async("call", name, *args)
            results = workers.call_wait(timeout=self._timeout)
        return tuple(result for worker in results for result in worker)

    @contextlib.contextmanager
    def _worker_operation(self, name: str) -> Iterator[None]:
        if self._closed:
            raise RuntimeError("The rollout workers are closed.")
        try:
            yield
        except BaseException as error:
            self._terminate()
            if not isinstance(error, Exception):
                raise
            raise RuntimeError(
                f"Rollout workers failed in {name} and were shut down."
            ) from error

    def _terminate(self) -> None:
        self._closed = True
        workers = self._vector_env.env
        for process in workers.processes:
            if process.is_alive():
                process.terminate()
        # Otherwise close waits for the failed call, and a dead worker's pipe raises.
        workers._state = AsyncState.DEFAULT
        try:
            self._vector_env.close(terminate=True)
        except Exception:
            logger.warning("Failed to close the rollout workers.", exc_info=True)
