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

"""Unit tests for SingleAgentHybridVectorEnvRunner (Python Gymnasium RLlib runner)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from gymnasium.wrappers.vector import DictInfoToList

try:
    from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
except ModuleNotFoundError as error:
    if error.name not in {"ray", "ray.rllib"}:
        raise
    raise unittest.SkipTest("Requires optional Ray/RLlib dependencies") from error

from apps.rllib.utils import register_envs
from apps.rllib.vector.single_agent_hybrid_env_runner import (
    SingleAgentHybridVectorEnvRunner,
)
from superdex.lab.gym.utils.vector import HybridVectorEnv


def _bare_runner(config: AlgorithmConfig) -> SingleAgentHybridVectorEnvRunner:
    """Create a runner instance wired only for ``make_env()`` without building a Torch RLModule."""
    runner = SingleAgentHybridVectorEnvRunner.__new__(SingleAgentHybridVectorEnvRunner)
    runner.config = config
    runner.env = None
    runner.num_envs = 0
    runner.worker_index = 0
    runner.num_workers = 0
    runner._callbacks = []
    runner.metrics = SimpleNamespace()
    runner._needs_initial_reset = False
    return runner


class SingleAgentHybridVectorEnvRunnerTest(unittest.TestCase):
    def test_make_env_validation_guards(self) -> None:
        # Missing env fails fast.
        missing_env_cfg = AlgorithmConfig().env_runners(
            num_envs_per_env_runner=2,
            num_cpus_per_env_runner=1,
        )
        with self.assertRaisesRegex(ValueError, "config.env"):
            _bare_runner(missing_env_cfg).make_env()

        # Non-positive worker count fails fast.
        zero_cpu_cfg = (
            AlgorithmConfig()
            .environment("superdex_gym/CartPole-v0")
            .env_runners(
                num_envs_per_env_runner=2,
                num_cpus_per_env_runner=0,
            )
        )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            _bare_runner(zero_cpu_cfg).make_env()

        # Fractional worker count fails fast.
        frac_cpu_cfg = (
            AlgorithmConfig()
            .environment("superdex_gym/CartPole-v0")
            .env_runners(
                num_envs_per_env_runner=2,
                num_cpus_per_env_runner=1.5,
            )
        )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            _bare_runner(frac_cpu_cfg).make_env()

        # Fail fast when num_envs is not divisible by num_cpus.
        for num_envs, num_cpus in ((3, 2), (2, 4)):
            with self.subTest(num_envs=num_envs, num_cpus=num_cpus):
                bad_div_cfg = (
                    AlgorithmConfig()
                    .environment("superdex_gym/CartPole-v0")
                    .env_runners(
                        num_envs_per_env_runner=num_envs,
                        num_cpus_per_env_runner=num_cpus,
                    )
                )
                with self.assertRaisesRegex(ValueError, "positive multiple"):
                    _bare_runner(bad_div_cfg).make_env()

    def test_make_env_builds_hybrid_vector_env_and_steps_cartpole(self) -> None:
        register_envs()
        cfg = (
            AlgorithmConfig()
            .environment("superdex_gym/CartPole-v0")
            .env_runners(
                env_runner_cls=SingleAgentHybridVectorEnvRunner,
                num_env_runners=0,
                num_envs_per_env_runner=4,
                num_cpus_per_env_runner=2,
            )
        )
        runner = _bare_runner(cfg)
        with mock.patch(
            "apps.rllib.vector.single_agent_hybrid_env_runner.make_callback"
        ) as make_cb:
            runner.make_env()
        try:
            self.assertEqual(runner.num_envs, 4)
            self.assertTrue(runner._needs_initial_reset)
            self.assertIsInstance(runner.env, DictInfoToList)
            self.assertIsInstance(runner.env.env, HybridVectorEnv)
            make_cb.assert_called_once()

            obs, infos = runner.env.reset(seed=7)
            self.assertEqual(obs.shape[0], 4)
            self.assertIsInstance(infos, list)
            self.assertEqual(len(infos), 4)

            actions = np.zeros(runner.env.action_space.shape, dtype=np.float32)
            next_obs, rewards, terminated, truncated, step_infos = runner.env.step(
                actions
            )
            self.assertEqual(next_obs.shape, obs.shape)
            self.assertEqual(rewards.shape, (4,))
            self.assertEqual(terminated.shape, (4,))
            self.assertEqual(truncated.shape, (4,))
            self.assertIsInstance(step_infos, list)
            self.assertEqual(len(step_infos), 4)
        finally:
            if runner.env is not None:
                runner.env.close()
