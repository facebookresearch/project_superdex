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
Single Agent Hybrid Vector Environment Runner for RLlib.

This module provides a specialized environment runner that extends RLlib's
SingleAgentEnvRunner to support hybrid vectorized environments, enabling efficient
parallel execution of environment instances with configurable worker distribution.
"""

import logging
from functools import partial

from gymnasium.wrappers.vector import DictInfoToList
from ray.rllib.callbacks.utils import make_callback
from ray.rllib.env.env_context import EnvContext
from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner
from ray.rllib.env.utils import _gym_env_creator
from ray.tune.registry import _global_registry, ENV_CREATOR
from superdex.lab.gym.utils.vector import HybridVectorEnv
from superdex.physics.utils.decorators import override_from


########################################################################################


class SingleAgentHybridVectorEnvRunner(SingleAgentEnvRunner):
    """
    A specialized RLlib environment runner that creates hybrid vectorized environments.

    This class extends SingleAgentEnvRunner to support hybrid vectorization, which allows
    for efficient parallel execution of environment instances distributed across multiple
    workers. The number of workers and environments per worker can be configured through
    the RLlib configuration.

    The hybrid vectorization approach combines the benefits of both synchronous and
    asynchronous vectorized environments by distributing environments across workers
    while maintaining synchronous collection within each worker.

    Configuration Requirements:
        - Must specify num_cpus_per_env_runner for hybrid vectorization workers.
        - The environment must be a valid Gymnasium environment or registered in Tune.

    Example:
        config = (
            PPOConfig()
            .env_runners(
                env_runner_cls=SingleAgentHybridVectorEnvRunner,
                num_env_runners=0,
                num_envs_per_env_runner=12,
                num_cpus_per_env_runner=4
            )
            .environment("CartPole-v1")
        )
    """

    @override_from(SingleAgentEnvRunner)
    def make_env(self):
        """
        Create and initialize a hybrid vectorized environment.

        This method overrides the parent's make_env to create a HybridVectorEnv that
        distributes environment instances across multiple workers for improved
        performance.

        Raises:
            ValueError: If no environment is specified in config
            ValueError: If num_cpus_per_env_runner is not configured or invalid
        """

        # Clean up existing environment to prevent resource leaks
        if self.env is not None:
            try:
                self.env.close()
            except Exception as e:
                logging.getLogger("ray.rllib").warning(
                    f"Tried closing the existing env, but failed with error: {e.args[0]}"
                )

        # Initialize environment context with worker metadata.
        # This context enriches environment configuration instances with information
        # about their position in the distributed setup.
        env_ctx = self.config.env_config
        if not isinstance(env_ctx, EnvContext):
            env_ctx = EnvContext(
                env_ctx,
                worker_index=self.worker_index,
                num_workers=self.num_workers,
                remote=self.config.remote_worker_envs,
            )

        # Validate that an environment has been specified.
        if not self.config.env:
            raise ValueError(
                "`config.env` is not provided! You should provide a valid environment "
                "to your config through `config.environment([env descriptor e.g. "
                "'CartPole-v1'])`."
            )

        # Extract hybrid worker configuration from num_cpus_per_env_runner.
        # This determines how many workers will be used for environment execution.
        raw_hybrid_workers = self.config.num_cpus_per_env_runner
        if raw_hybrid_workers is None:
            raise ValueError(
                "The number of workers for the hybrid vectorization is not specified "
                "in the config! You should provide a valid number of workers through "
                "`config.env_runners(num_cpus_per_env_runner=...)` with a positive "
                "integer value. E.g. config.env_runners(num_cpus_per_env_runner=32)."
            )
        if isinstance(raw_hybrid_workers, bool) or (
            isinstance(raw_hybrid_workers, float)
            and not raw_hybrid_workers.is_integer()
        ):
            raise ValueError(
                "The number of workers for the hybrid vectorization must be a "
                f"positive integer, got {raw_hybrid_workers!r}."
            )
        num_hybrid_workers = int(raw_hybrid_workers)
        if num_hybrid_workers <= 0:
            raise ValueError(
                "The number of workers for the hybrid vectorization must be positive."
            )

        num_envs = int(self.config.num_envs_per_env_runner)
        if num_envs < num_hybrid_workers or num_envs % num_hybrid_workers != 0:
            raise ValueError(
                f"`num_envs_per_env_runner` ({num_envs}) must be a positive multiple "
                f"of `num_cpus_per_env_runner` ({num_hybrid_workers}) so every hybrid "
                "worker owns an equal non-zero batch of environments."
            )

        # Create environment factory function based on environment type
        # Check if environment is registered in Ray Tune registry or use Gym creator
        if isinstance(self.config.env, str) and _global_registry.contains(
            ENV_CREATOR, self.config.env
        ):
            entry_point = partial(
                _global_registry.get(ENV_CREATOR, self.config.env),
                env_ctx,
            )
        else:
            entry_point = partial(
                _gym_env_creator, env_descriptor=self.config.env, env_context=env_ctx
            )

        # Create list of entry points for vectorized environment.
        # Each entry point will create one environment instance.
        num_envs_per_worker = num_envs // num_hybrid_workers
        entry_point = [entry_point] * num_envs

        # Instantiate the hybrid vectorized environment with specified worker count.
        # Note RLlib expects the info to be returned as a list for the vectorized
        # environment. Rely on the DictInfoToList wrapper for this.
        self.env = HybridVectorEnv(entry_point, num_envs_per_worker=num_envs_per_worker)
        self.env = DictInfoToList(self.env)

        # Store number of environments and validate configuration consistency.
        self.num_envs = self.env.num_envs
        assert self.num_envs == self.config.num_envs_per_env_runner

        # Mark that environments need initial reset before first sampling.
        self._needs_initial_reset = True

        # Trigger environment creation callbacks for any registered listeners.
        make_callback(
            "on_environment_created",
            callbacks_objects=self._callbacks,
            callbacks_functions=self.config.callbacks_on_environment_created,
            kwargs={
                "env_runner": self,
                "metrics_logger": self.metrics,
                "env": self.env.unwrapped,
                "env_context": env_ctx,
            },
        )
