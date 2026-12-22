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

"""Physics-free environment implementing the MPC snapshot protocol, and the fixtures
shared by the fast MPC tests."""

import functools
import math
import os
import time
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from apps.mpc.curves import create_curve, CurveParams, CurveType, ParametricCurve
from apps.mpc.rollout import curve_actions, rollout_steps


class PointMassEnv(gym.Env):
    """
    Point mass driven by velocity commands, rewarded for staying close to a target:
    ``x' = x + dt * u`` and ``reward = -||x' - target||^2``. Terminates after
    ``terminate_after`` steps and reports ``info["success"]`` from ``success_after``
    steps when set. Records the seed of its last reset.
    """

    metadata = {"render_modes": [None]}

    def __init__(
        self,
        dim: int = 2,
        control_frequency: int = 20,
        target: float = 0.25,
        terminate_after: int | None = None,
        success_after: int | None = None,
    ) -> None:
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float64)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (dim,), np.float64)
        self._action_box = self.action_space
        self._dt = 1.0 / control_frequency
        self._target = np.full(dim, target)
        self._terminate_after = terminate_after
        self._success_after = success_after
        self._x = np.zeros(dim)
        self._step_count = 0
        self.reset_seed: int | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.reset_seed = seed
        self._x = np.zeros_like(self._target)
        self._step_count = 0
        return self._x.copy(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(action, self._action_box.low, self._action_box.high)
        self._x = self._x + self._dt * action
        self._step_count += 1
        reward = -float(np.sum((self._x - self._target) ** 2))
        terminated = (
            self._terminate_after is not None
            and self._step_count >= self._terminate_after
        )
        success = (
            self._success_after is not None and self._step_count >= self._success_after
        )
        return self._x.copy(), reward, terminated, False, {"success": success}

    def get_reset_seed(self) -> int | None:
        return self.reset_seed

    def capture_snapshot(self) -> tuple[np.ndarray, int]:
        return self._x.copy(), self._step_count

    def restore_snapshot(self, snapshot: tuple[np.ndarray, int]) -> None:
        self._x = snapshot[0].copy()
        self._step_count = snapshot[1]

    def get_control_timestep(self) -> float:
        return self._dt

    @property
    def position(self) -> np.ndarray:
        return self._x.copy()


class FaultyPointMassEnv(PointMassEnv):
    """Point mass that raises, exits its process or hangs on `step` or a chosen reset."""

    def __init__(
        self,
        fault: Literal["raise", "exit", "hang"],
        *,
        fail_on_reset_seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._fault = fault
        self._fail_on_reset_seed = fail_on_reset_seed

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None and seed == self._fail_on_reset_seed:
            self._fail()
        return super().reset(seed=seed, options=options)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._fail_on_reset_seed is None:
            self._fail()
        return super().step(action)

    def _fail(self) -> None:
        if self._fault == "raise":
            raise FloatingPointError("invalid state")
        if self._fault == "exit":
            os._exit(1)
        time.sleep(10.0)


class DictSpacePointMassEnv(PointMassEnv):
    """`PointMassEnv` declaring dictionary spaces, which vector envs cannot batch."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.observation_space = gym.spaces.Dict({"x": self.observation_space})
        self.action_space = gym.spaces.Dict({"u": self.action_space})


########################################################################################

_DIM = 2
_DT = 0.05
_LIMITS = ((-1.0, 1.0, math.inf),) * _DIM
_BEZIER = CurveParams(type=CurveType.BEZIER_CURVE, control_limits=_LIMITS, horizon=0.5)


def _bezier(parameters: np.ndarray, params: CurveParams = _BEZIER) -> ParametricCurve:
    curve = create_curve(params)
    curve.set_parameters(parameters)
    return curve


def _reference_return(
    curve: ParametricCurve, pre_roll: np.ndarray, x: np.ndarray | None = None
) -> float:
    """Summed PointMassEnv reward of the curve, rolled out after the pre-roll."""
    env = PointMassEnv(dim=_DIM)
    env.reset()
    if x is not None:
        env.restore_snapshot((x, 0))
    for action in pre_roll:
        env.step(action)
    num_steps = rollout_steps(curve.params.horizon, _DT)
    return sum(env.step(a)[1] for a in curve_actions(curve, num_steps, _DT))


def _point_mass_fn(**kwargs: Any) -> functools.partial:
    return functools.partial(PointMassEnv, dim=_DIM, **kwargs)
