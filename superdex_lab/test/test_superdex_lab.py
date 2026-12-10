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

from __future__ import annotations

import gc
import sys
import unittest
from unittest import mock

import superdex.lab.gym as gym_namespace
import superdex.physics as sdp
from superdex.lab.gym.envs.benchmarks.cartpole_env import CartPoleEnv, CartPoleEnvCfg


class SuperdexLabTest(unittest.TestCase):
    def tearDown(self) -> None:
        if sdp.is_initialized():
            sdp.shutdown()

    def test_canonical_namespace_exports_env_symbols(self) -> None:
        self.assertIs(gym_namespace.MochiEnv, gym_namespace.envs.MochiEnv)

    def test_failed_construction_has_no_unraisable_cleanup_errors(self) -> None:
        invalid_configs = (
            ({"control_frequency": 0}, "Control frequency must be positive"),
            ({"simulation_frequency": 0}, "Simulation frequency must be positive"),
            ({"control_frequency": 100}, "Simulation frequency must be greater"),
            ({"simulation_frequency": 51}, "integer multiple"),
            ({"reset_noise_scale": -1}, "Reset noise scale must not be negative"),
            ({"render_mode": "hologram"}, "Invalid render_mode"),
            ({"unknown_option": True}, "unexpected keyword argument"),
        )
        for options, message in invalid_configs:
            with self.subTest(options=options):
                gc.collect()
                with mock.patch.object(sys, "unraisablehook") as unraisable:
                    error_type = (
                        TypeError if "unknown_option" in options else ValueError
                    )
                    with self.assertRaisesRegex(error_type, message):
                        CartPoleEnv(options)
                    gc.collect()
                    unraisable.assert_not_called()

    def test_cart_pole_steps_once(self) -> None:
        with CartPoleEnv(CartPoleEnvCfg()) as env:
            reset_result = env.reset()
            step_result = env.step(env.action_space.sample())

        self.assertIsNotNone(reset_result.observation)
        self.assertIsNotNone(step_result.observation)
