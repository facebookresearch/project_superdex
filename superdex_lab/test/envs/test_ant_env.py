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

import unittest

import gymnasium as gym
import numpy as np
from superdex.lab.gym.registration import register_envs

_ANT_IDS = (
    "superdex_gym/Ant-v0",
    "superdex_gym/AntFullObservation-v0",
    "superdex_gym/AntNoContact-v0",
    "superdex_gym/AntRotationVector-v0",
)
_STEPS = 100


class AntEnvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_envs()

    def test_idle_ant_stays_healthy_after_reset_noise(self) -> None:
        """An ant that applies no force settles on its legs instead of terminating."""
        for env_id in _ANT_IDS:
            for seed in range(3):
                with self.subTest(env_id=env_id, seed=seed):
                    env = gym.make(env_id)
                    try:
                        env.reset(seed=seed)
                        action = np.zeros(
                            env.action_space.shape, env.action_space.dtype
                        )
                        for step in range(_STEPS):
                            _, _, terminated, truncated, info = env.step(action)
                            self.assertFalse(
                                terminated,
                                f"terminated after {step + 1} steps: {info.get('terminated_reason')}",
                            )
                            self.assertFalse(truncated)
                    finally:
                        env.close()
