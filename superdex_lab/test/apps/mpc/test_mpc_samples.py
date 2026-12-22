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
Five-step smoke tests of the MPC samples, ported from the mochi_mpc sample tests
(``experimental/mpc/tests/test_mpc_samples.py``) to the registered environments. Each
sample runs with one rollout environment per worker process ("non_batched") and with
two per worker ("batched"). The sample configurations mirror the original samples in
test mode (small populations, one-second horizons).
"""

import dataclasses
import functools
import math
import unittest

import numpy as np
import superdex.physics as sdp
from apps.mpc.controller import MPCController, Optimizer, OptimizerSettings, Schedule
from apps.mpc.curves import create_curve, CurveParams, CurveType, transfer_by_refit
from apps.mpc.mppi import MPPIOptimizer, MPPIParams
from apps.mpc.pso import ParticleSwarmOptimizer, PSOParams
from superdex.lab.mpc.registration import make_mpc_env

########################################################################################

_NUM_STEPS = 5
_ONLINE_SETTINGS = OptimizerSettings(population=8, num_iteration=1)
_ONLINE_MPPI = MPPIParams(beta=math.inf, sigma=(0.1,))


@dataclasses.dataclass(frozen=True)
class _Sample:
    env_id: str
    curve_type: CurveType = CurveType.BEZIER_CURVE
    settings: OptimizerSettings = _ONLINE_SETTINGS
    mppi_params: MPPIParams = _ONLINE_MPPI
    pso: bool = False
    stride: int = 1
    in_opt_stride: bool = False
    variable_horizon: bool = False


# The original sample tracks joint targets with PD gains 1000/100, as AntGait does.
_ANT = "superdex_mpc/AntGait-v0"
_ALLEGRO = "superdex_gym/AllegroCubeRotate-v0"
_ALLEGRO_MPPI = dataclasses.replace(_ONLINE_MPPI, beta=20.0, include_nominal=True)

_SAMPLES: dict[str, _Sample] = {
    # Offline PSO over fixed-frequency sine waves (population 10, 5 iterations).
    "ArticulatedAntControlPSO": _Sample(
        _ANT,
        curve_type=CurveType.MULTI_SINE_WAVE_FIXED_FREQUENCY,
        settings=OptimizerSettings(population=10, num_iteration=5),
        pso=True,
    ),
    "ArticulatedAntControlMPPI": _Sample(_ANT),
    "ArticulatedAntControlLargeStrideMPPI": _Sample(_ANT, stride=3),
    "ArticulatedAntControlLargeStrideInOptMPPI": _Sample(
        _ANT, stride=3, in_opt_stride=True
    ),
    "ArticulatedAntControlVariableHorizonMPPI": _Sample(_ANT, variable_horizon=True),
    "CarControlMPPI": _Sample("superdex_gym/CarDrive-v0"),
    # The original sample rotated the cube about +-X and +-Y; the environment rotates it
    # about +Y, with one or four quarter-turn start cases.
    "AllegroInHandMPPI": _Sample(_ALLEGRO, mppi_params=_ALLEGRO_MPPI),
    "AllegroInHandLongEpisodeMPPI": _Sample(
        "superdex_gym/AllegroCubeRotateLongEpisode-v0",
        mppi_params=_ALLEGRO_MPPI,
    ),
}


def _optimizer(sample: _Sample) -> Optimizer:
    if sample.pso:
        return ParticleSwarmOptimizer(PSOParams())
    return MPPIOptimizer(sample.mppi_params)


def _schedule(sample: _Sample, curve_params: CurveParams) -> Schedule:
    if not sample.pso:
        return Schedule(
            replan_every=sample.stride,
            in_opt=sample.in_opt_stride,
        )
    # As in the original sample: a single guess drawn from np.random.seed(0).
    dimension = create_curve(curve_params).dimension
    guess = np.random.RandomState(0).uniform(-1.0, 1.0, dimension)
    return Schedule(mode="pre_optimize", initial_guess=tuple(guess.tolist()))


class MPCSamplesTest(unittest.TestCase):
    def tearDown(self) -> None:
        if sdp.is_initialized():
            sdp.shutdown()

    def test_sample(self) -> None:
        for case_name, sample, num_envs_per_worker in [
            (f"{name}_{mode}", sample, num_envs_per_worker)
            for name, sample in _SAMPLES.items()
            for mode, num_envs_per_worker in (("batched", 2), ("non_batched", 1))
        ]:
            with self.subTest(case_name):
                try:
                    env = make_mpc_env(sample.env_id)
                    self.addCleanup(env.close)
                    env.reset(seed=0)
                    curve_params = CurveParams.for_action_space(
                        sample.curve_type,
                        env.action_space,
                        horizon=1.0,
                        max_frequency=1.0,
                        n_wave=5,
                    )
                    controller = MPCController(
                        functools.partial(make_mpc_env, sample.env_id),
                        _optimizer(sample),
                        curve_params,
                        sample.settings,
                        _schedule(sample, curve_params),
                        num_envs=2,
                        num_envs_per_worker=num_envs_per_worker,
                        transfer_parameters=transfer_by_refit,
                    )
                    # Closed before the environment (cleanups run last-in first-out).
                    self.addCleanup(controller.close)
                    controller.prepare(env)

                    for step in range(_NUM_STEPS):
                        if sample.variable_horizon:
                            horizon = 0.5 if step % 2 else 1.0
                            controller.set_curve_params(
                                dataclasses.replace(curve_params, horizon=horizon)
                            )
                        action = controller.act(env)
                        self.assertTrue(
                            env.action_space.contains(action.astype(np.float32))
                        )
                        _, reward, terminated, truncated, _ = env.step(action)
                        self.assertTrue(np.isfinite(reward))
                        if terminated or truncated:
                            env.reset(seed=step + 1)
                            controller.reset()
                finally:
                    # Close envs before tearDown shuts physics down: closing an env
                    # after shutdown makes the next scene load crash.
                    self.doCleanups()
                    self.tearDown()
