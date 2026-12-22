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

"""Reward and termination tests specific to ``AntEnv``."""

from __future__ import annotations

import unittest
from unittest import mock

import gymnasium as gym
import numpy as np
import superdex.lab.gym  # noqa: F401 (registers the superdex_gym environments)
import superdex.physics as sdp
from superdex.lab.gym.envs.benchmarks.ant_env import AntEnv, AntEnvCfg
from superdex.lab.gym.utils import mochi_helpers
from superdex.lab.mpc.registration import make_mpc_env
from superdex.physics.utils.transformations import rotvec_to_mat

########################################################################################

_BASE_REWARD_KEYS = {"forward", "ctrl", "contact", "survive"}
_RL_STEP_INFO_KEYS = {
    "x_position",
    "z_position",
    "distance_from_origin",
    "x_velocity",
    "z_velocity",
    "is_healthy",
    "sqr_sum_of_contact_forces",
    "contact_forces_min",
    "contact_forces_max",
    "contact_forces_mean",
    "contact_torques_min",
    "contact_torques_max",
    "contact_torques_mean",
    "unclipped_contact_forces_min",
    "unclipped_contact_forces_max",
    "unclipped_contact_forces_mean",
    "unclipped_contact_torques_min",
    "unclipped_contact_torques_max",
    "unclipped_contact_torques_mean",
    "reward_forward",
    "reward_ctrl",
    "reward_contact",
    "reward_survive",
}
_ACTION = {"control": np.array([1.0, 2.0])}
_OBSERVATION = {}
_INFO = {
    "x_velocity": 2.0,
    "z_position": -3.0,
    "is_healthy": True,
    "sqr_sum_of_contact_forces": 3.0,
}
_ROTATION = np.diag([0.25, 0.6, 1.0])
_FLIPPED_ROTATION = np.diag([0.25, 0.4, 1.0])


def _make_uninitialized_env(cfg: AntEnvCfg) -> AntEnv:
    env = object.__new__(AntEnv)
    env._forward_reward_weight = cfg.forward_reward_weight
    env._control_cost_weight = cfg.control_cost_weight
    env._contact_cost_weight = cfg.contact_cost_weight
    env._healthy_reward = cfg.healthy_reward
    env._upright_weight = cfg.upright_weight
    env._heading_weight = cfg.heading_weight
    env._lateral_weight = cfg.lateral_weight
    env._flip_up_y = cfg.flip_up_y
    env._fall_penalty = cfg.fall_penalty
    env._joint_target_stiffness = cfg.joint_target_stiffness
    env._joint_targets_pending = False
    env._terminate_when_unhealthy = cfg.terminate_when_unhealthy
    env._step_count = 0
    env._steps_per_episode = cfg.steps_per_episode
    env._terminated = False
    env._truncated = False
    return env


class TestAntRewardOptions(unittest.TestCase):
    def test_defaults_preserve_reward_terms_and_stop_behavior(self) -> None:
        env = _make_uninitialized_env(AntEnvCfg())
        with mock.patch.object(
            env,
            "_torso_rotation",
            side_effect=AssertionError(
                "disabled shaping must not inspect torso rotation"
            ),
        ):
            terms = env._compute_reward_terms(_ACTION, _OBSERVATION, _INFO)
            self.assertEqual(
                {
                    "forward": 2.0,
                    "ctrl": -2.5,
                    "contact": -0.0015,
                    "survive": 1.0,
                },
                terms,
            )

            info = dict(_INFO, is_healthy=False)
            env._check_stop_criteria(_OBSERVATION, _ACTION, terms, info)

        self.assertTrue(env._terminated)
        self.assertFalse(env._truncated)
        self.assertEqual("Unhealthy", info["terminated_reason"])
        self.assertEqual(_BASE_REWARD_KEYS, set(terms))

    def test_shaping_terms_are_independently_enabled(self) -> None:
        cases = (
            ("upright_weight", 5.0, "upright", -2.0),
            ("heading_weight", 2.0, "heading", -1.5),
            ("lateral_weight", 0.5, "lateral", -1.5),
            ("fall_penalty", 1000.0, "fall", 0.0),
        )
        for field, value, term, expected in cases:
            with self.subTest(field=field):
                env = _make_uninitialized_env(AntEnvCfg(**{field: value}))
                with mock.patch.object(env, "_torso_rotation", return_value=_ROTATION):
                    terms = env._compute_reward_terms(_ACTION, _OBSERVATION, _INFO)

                self.assertEqual(_BASE_REWARD_KEYS | {term}, set(terms))
                self.assertEqual(expected, terms[term])

    def test_flip_termination_applies_fall_penalty(self) -> None:
        env = _make_uninitialized_env(
            AntEnvCfg(
                terminate_when_unhealthy=False,
                flip_up_y=0.5,
                fall_penalty=1000.0,
            )
        )
        reward = {"fall": 0.0}
        info = dict(_INFO)

        with mock.patch.object(env, "_torso_rotation", return_value=_FLIPPED_ROTATION):
            env._check_stop_criteria(_OBSERVATION, _ACTION, reward, info)

        self.assertTrue(env._terminated)
        self.assertEqual("Flipped", info["terminated_reason"])
        self.assertEqual(-1000.0, reward["fall"])

    def test_flipped_takes_precedence_over_unhealthy(self) -> None:
        env = _make_uninitialized_env(AntEnvCfg(flip_up_y=0.5))
        info = dict(_INFO, is_healthy=False)

        with mock.patch.object(env, "_torso_rotation", return_value=_FLIPPED_ROTATION):
            env._check_stop_criteria(_OBSERVATION, _ACTION, {}, info)

        self.assertTrue(env._terminated)
        self.assertEqual("Flipped", info["terminated_reason"])

    def test_unhealthy_termination_applies_fall_penalty(self) -> None:
        env = _make_uninitialized_env(AntEnvCfg(fall_penalty=1000.0))
        reward = {"fall": 0.0}
        info = dict(_INFO, is_healthy=False)

        env._check_stop_criteria(_OBSERVATION, _ACTION, reward, info)

        self.assertEqual("Unhealthy", info["terminated_reason"])
        self.assertEqual(-1000.0, reward["fall"])

    def test_truncation_does_not_apply_fall_penalty(self) -> None:
        env = _make_uninitialized_env(AntEnvCfg(fall_penalty=1000.0))
        env._step_count = env._steps_per_episode
        reward = {"fall": 0.0}

        env._check_stop_criteria(_OBSERVATION, _ACTION, reward, dict(_INFO))

        self.assertTrue(env._truncated)
        self.assertFalse(env._terminated)
        self.assertEqual(0.0, reward["fall"])


class TestAntCfgValidation(unittest.TestCase):
    def tearDown(self) -> None:
        if sdp.is_initialized():
            sdp.shutdown()

    def test_non_positive_joint_target_stiffness_is_rejected(self) -> None:
        for stiffness in (0.0, -1.0):
            with self.subTest(stiffness=stiffness):
                with self.assertRaisesRegex(ValueError, "joint_target_stiffness"):
                    AntEnv(AntEnvCfg(joint_target_stiffness=stiffness))

    def test_joint_targets_reject_non_finite_joint_limits(self) -> None:
        limits = np.tile([-np.inf, np.inf], (14, 1))
        with (
            mock.patch.object(
                mochi_helpers, "get_articulated_dof_limits", return_value=limits
            ),
            mock.patch.object(sdp, "destroy_scene", wraps=sdp.destroy_scene) as destroy,
            self.assertRaisesRegex(ValueError, "finite limits"),
        ):
            AntEnv(AntEnvCfg(joint_target_stiffness=1000.0, use_shared_scenes=False))
        destroy.assert_called_once()

    def test_controller_failure_destroys_the_scene_and_reraises(self) -> None:
        scene = mock.Mock()
        agent = mock.Mock()
        agent.get_articulated_shape_info.return_value.joint_types = [
            sdp.ArticulatedJointType.REVOLUTE
        ]
        agent.add_articulated_pose_controller.side_effect = RuntimeError("boom")

        with (
            mock.patch.object(
                mochi_helpers,
                "get_articulated_dof_limits",
                return_value=np.tile([-1.0, 1.0], (14, 1)),
            ),
            mock.patch.object(sdp, "destroy_scene") as destroy_scene,
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            AntEnv._add_joint_target_controller(
                scene, agent, AntEnvCfg(joint_target_stiffness=1000.0)
            )
        destroy_scene.assert_called_once_with(scene)


class TestAntActuation(unittest.TestCase):
    def test_default_actuation_applies_scaled_joint_forces(self) -> None:
        env = _make_uninitialized_env(AntEnvCfg())
        env._agent = mock.Mock()
        control = np.linspace(-1.0, 1.0, 8)

        env._apply_action({"control": control})

        dofs, forces = env._agent.set_external_forces_on_dofs.call_args.args
        np.testing.assert_array_equal(np.arange(6, 14), dofs)
        np.testing.assert_allclose(150.0 * control, forces)
        env._agent.reset_articulated_target_pose.assert_not_called()

    def test_joint_targets_map_controls_linearly_onto_joint_limits(self) -> None:
        env = _make_uninitialized_env(AntEnvCfg(joint_target_stiffness=1000.0))
        env._agent = mock.Mock()
        env._joint_targets_pending = True
        lower = np.full(8, -0.5)
        upper = np.full(8, 1.5)
        env._joint_target_limits = np.stack([lower, upper], axis=1)
        pose = np.arange(14, dtype=float)
        control = np.array([-1.0, 1.0, 0.0, 0.5, -1.0, 1.0, 0.0, -0.5])

        with mock.patch(
            "superdex.lab.gym.envs.benchmarks.ant_env.mochi_helpers."
            "get_articulated_pose",
            return_value=pose.copy(),
        ):
            env._apply_action({"control": control})

        (target,) = env._agent.reset_articulated_target_pose.call_args.args
        np.testing.assert_array_equal(pose[:6], target[:6])
        np.testing.assert_allclose(lower + (control + 1.0) * 1.0, target[6:])
        env._agent.set_external_forces_on_dofs.assert_not_called()

    def test_joint_targets_are_set_once_per_control_step(self) -> None:
        env = _make_uninitialized_env(AntEnvCfg(joint_target_stiffness=1000.0))
        env._agent = mock.Mock()
        env._joint_target_limits = np.stack([np.zeros(8), np.ones(8)], axis=1)
        env._joint_targets_pending = True

        with mock.patch(
            "superdex.lab.gym.envs.benchmarks.ant_env.mochi_helpers."
            "get_articulated_pose",
            return_value=np.zeros(14),
        ):
            for _ in range(5):
                env._apply_action({"control": np.zeros(8)})

        env._agent.reset_articulated_target_pose.assert_called_once()


class TestAntJointTargets(unittest.TestCase):
    """Joint-target actuation on real environments."""

    def tearDown(self) -> None:
        if sdp.is_initialized():
            sdp.shutdown()

    def test_registered_rl_env_step_info_keys_are_unchanged(self) -> None:
        with gym.make("superdex_gym/Ant-v0") as env:
            env.reset(seed=0)
            _, _, terminated, truncated, info = env.step(np.zeros(8, dtype=np.float32))

        self.assertFalse(terminated or truncated)
        self.assertEqual(_RL_STEP_INFO_KEYS, set(info))

    @staticmethod
    def _target_pose(env: gym.Env) -> np.ndarray:
        agent = env.unwrapped._agent
        target = sdp.DynamicArrayReal(agent.get_num_dofs())
        agent.get_articulated_target_pose(target)
        return np.array(target)

    def test_targets_start_at_the_pose_and_track_the_mapped_controls(self) -> None:
        with make_mpc_env("superdex_mpc/AntGait-v0") as env:
            env.reset(seed=0)
            agent = env.unwrapped._agent
            np.testing.assert_allclose(
                self._target_pose(env),
                mochi_helpers.get_articulated_pose(agent),
                atol=1e-5,
            )
            control = np.linspace(-1.0, 1.0, 8, dtype=np.float32)
            env.step(control)
            lower, upper = mochi_helpers.get_articulated_dof_limits(agent)[
                AntEnv.CONTROL_DOFS
            ].T
            np.testing.assert_allclose(
                self._target_pose(env)[AntEnv.CONTROL_DOFS],
                lower + (control + 1.0) * 0.5 * (upper - lower),
                atol=1e-5,
            )

    def test_force_and_joint_target_variants_do_not_share_scenes(self) -> None:
        with (
            gym.make("superdex_gym/Ant-v0") as force,
            make_mpc_env("superdex_mpc/AntGait-v0") as target,
            make_mpc_env("superdex_mpc/AntGait-v0", joint_target_stiffness=500.0) as k,
            make_mpc_env("superdex_mpc/AntGait-v0", joint_target_damping=50.0) as d,
        ):
            names = [env.unwrapped._scene_name for env in (force, target, k, d)]
        self.assertEqual(len(names), len(set(names)))

    def test_joint_targets_are_tracked(self) -> None:
        with make_mpc_env("superdex_mpc/AntGait-v0") as env:
            env.reset(seed=0)
            agent = env.unwrapped._agent
            initial = mochi_helpers.get_articulated_pose(agent)[AntEnv.CONTROL_DOFS]
            control = np.full(8, 0.5, dtype=np.float32)
            for _ in range(10):
                env.step(control)
            target = self._target_pose(env)[AntEnv.CONTROL_DOFS]
            final = mochi_helpers.get_articulated_pose(agent)[AntEnv.CONTROL_DOFS]
        self.assertLess(
            np.abs(final - target).max(), 0.5 * np.abs(initial - target).max()
        )

    def test_mpc_env_step_rewards_match_the_torso_pose(self) -> None:
        with make_mpc_env("superdex_mpc/AntGait-v0") as env:
            env.reset(seed=0)
            _, reward, terminated, _, info = env.step(np.zeros(8, dtype=np.float32))
            pose = mochi_helpers.get_articulated_pose(env.unwrapped._agent)

        rotation = rotvec_to_mat(pose[3:6])
        terms = {
            k.removeprefix("reward_"): v
            for k, v in info.items()
            if k.startswith("reward_")
        }
        self.assertFalse(terminated)
        self.assertEqual(
            _BASE_REWARD_KEYS | {"upright", "heading", "lateral", "fall"}, set(terms)
        )
        self.assertAlmostEqual(5.0 * (rotation[1, 1] - 1.0), terms["upright"], places=5)
        self.assertAlmostEqual(2.0 * (rotation[0, 0] - 1.0), terms["heading"], places=5)
        self.assertAlmostEqual(-0.5 * abs(pose[2]), terms["lateral"], places=5)
        self.assertEqual(0.0, terms["fall"])
        self.assertAlmostEqual(sum(terms.values()), reward, places=5)

    def test_mpc_env_step_flip_terminates_with_fall_penalty(self) -> None:
        # An unreachable threshold flags every step as flipped.
        with make_mpc_env("superdex_mpc/AntGait-v0", flip_up_y=1.01) as env:
            env.reset(seed=0)
            _, _, terminated, _, info = env.step(np.zeros(8, dtype=np.float32))

        self.assertTrue(terminated)
        self.assertEqual("Flipped", info["terminated_reason"])
        self.assertEqual(-1000.0, info["reward_fall"])
