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

"""Isolation and factory tests for the MPC Gymnasium namespace."""

from __future__ import annotations

import importlib
import importlib.util
import unittest

import gymnasium as gym
import superdex.lab.gym as superdex_gym
import superdex.lab.mpc as superdex_mpc
from superdex.lab.gym.envs.benchmarks.ant_env import AntEnvCfg
from superdex.lab.gym.registration import get_env_specs, register_envs
from superdex.lab.mpc import registration as mpc_registration
from superdex.lab.mpc.registration import (
    get_mpc_env_specs,
    make_mpc_env,
    register_mpc_envs,
)
from superdex.lab.rllib.recipe_manifest import load_recipes
from test.envs.registry_test_utils import restore_gym_registry, snapshot_gym_registry

_MPC_ENV_ID = "superdex_mpc/AntGait-v0"
_MPC_ALLEGRO_ENV_ID = "superdex_mpc/AllegroCubeRotateLongEpisode-v0"


class MPCRegistrationTest(unittest.TestCase):
    def setUp(self) -> None:
        registry_snapshot = snapshot_gym_registry()
        self.addCleanup(restore_gym_registry, registry_snapshot)

    def test_imports_do_not_register_mpc_namespace(self) -> None:
        gym.registry.clear()

        importlib.reload(superdex_gym)
        self.assertIn("superdex_gym/Ant-v0", gym.registry)
        self.assertNotIn(_MPC_ENV_ID, gym.registry)

        importlib.reload(mpc_registration)
        importlib.reload(superdex_mpc)
        self.assertNotIn(_MPC_ENV_ID, gym.registry)

    def test_registration_module_is_installed(self) -> None:
        self.assertIsNotNone(importlib.util.find_spec("superdex.lab.mpc.registration"))

    def test_rl_registration_registers_no_mpc_env(self) -> None:
        gym.registry.clear()

        register_envs()

        self.assertIn("superdex_gym/Ant-v0", gym.registry)
        self.assertEqual(
            [],
            [env_id for env_id in gym.registry if env_id.startswith("superdex_mpc/")],
        )

    def test_registration_is_idempotent_and_exact(self) -> None:
        gym.registry.clear()

        register_mpc_envs()
        first_spec = gym.spec(_MPC_ENV_ID)
        register_mpc_envs()

        self.assertIs(first_spec, gym.spec(_MPC_ENV_ID))
        self.assertEqual(
            (_MPC_ALLEGRO_ENV_ID, _MPC_ENV_ID),
            tuple(spec.id for spec in get_mpc_env_specs()),
        )
        self.assertEqual(
            "superdex.lab.gym.registration:make_superdex_env", first_spec.entry_point
        )
        expected_cfg = {
            "forward_reward_weight": 5.0,
            "healthy_reward": 1.0,
            "control_cost_weight": 0.0,
            "contact_cost_weight": 0.0,
            "upright_weight": 5.0,
            "heading_weight": 2.0,
            "lateral_weight": 0.5,
            "flip_up_y": 0.5,
            "fall_penalty": 1000.0,
            "terminate_when_unhealthy": True,
            "steps_per_episode": 1001,
            "joint_target_stiffness": 1000.0,
            "joint_target_damping": 100.0,
            "init_dist_from_ground": 0.7,
        }
        self.assertEqual(
            {
                "env_cls": "superdex.lab.gym.envs.benchmarks.ant_env:AntEnv",
                "cfg": expected_cfg,
                "_registered_cfg": expected_cfg,
            },
            first_spec.kwargs,
        )
        self.assertIsNot(first_spec.kwargs["cfg"], first_spec.kwargs["_registered_cfg"])

    def test_allegro_spec_is_the_long_episode_spec_with_mpc_options(self) -> None:
        gym.registry.clear()
        register_envs()
        register_mpc_envs()

        rl_spec = gym.spec("superdex_gym/AllegroCubeRotateLongEpisode-v0")
        mpc_spec = gym.spec(_MPC_ALLEGRO_ENV_ID)
        self.assertEqual(rl_spec.entry_point, mpc_spec.entry_point)
        self.assertEqual(rl_spec.kwargs["env_cls"], mpc_spec.kwargs["env_cls"])
        self.assertEqual(
            {
                **rl_spec.kwargs["cfg"],
                "reward_grasp_reg": -0.005,
                "reward_position": -10.0,
                "reward_drop": -3.0,
                "control_mode": "absolute",
                "joint_target_stiffness": 10.0,
                "grasp_reg_mode": "per_step",
                "position_mode": "per_step",
                "position_axes": "xz",
                "position_squared": True,
            },
            mpc_spec.kwargs["cfg"],
        )

    def test_factory_registers_in_calling_process_and_applies_overrides(self) -> None:
        gym.registry.clear()

        with make_mpc_env(
            _MPC_ENV_ID,
            render_mode=None,
            forward_reward_weight=7.0,
            upright_weight=8.0,
        ) as env:
            self.assertEqual(_MPC_ENV_ID, env.spec.id)
            self.assertEqual(7.0, env.unwrapped._forward_reward_weight)
            self.assertEqual(8.0, env.unwrapped._upright_weight)

    def test_ant_defaults_disable_mpc_shaping(self) -> None:
        cfg = AntEnvCfg()

        self.assertEqual(0.0, cfg.upright_weight)
        self.assertEqual(0.0, cfg.heading_weight)
        self.assertEqual(0.0, cfg.lateral_weight)
        self.assertIsNone(cfg.flip_up_y)
        self.assertEqual(0.0, cfg.fall_penalty)

    def test_registration_preserves_rl_registry_and_recipe_associations(self) -> None:
        gym.registry.clear()
        register_envs()
        public_specs = get_env_specs()
        recipes = load_recipes("train")

        register_mpc_envs()

        self.assertEqual(public_specs, get_env_specs())
        self.assertEqual(recipes, load_recipes("train"))
        self.assertNotIn(_MPC_ENV_ID, tuple(spec.id for spec in get_env_specs()))
        self.assertNotIn(
            _MPC_ALLEGRO_ENV_ID, tuple(spec.id for spec in get_env_specs())
        )
