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

"""Behavior tests specific to ``AllegroCubeRotateEnv``.

Instantiation and stepping are covered generically by ``test_envs``, and scene
sharing by ``test_scene_sharing``. This file holds the assertions that are specific to
this environment's reward, observation and configuration semantics, which no generated
test can express.
"""

import math
import unittest

import gymnasium as gym
import numpy as np
import superdex.physics as sdp
from superdex.lab.gym.envs.robots.allegro_cube_rotate_env import (
    AllegroCubeRotateEnv,
    AllegroCubeRotateEnvCfg,
)
from superdex.lab.gym.utils.registry import unwrap_mochi_env

########################################################################################

_ENV_ID = "superdex_gym/AllegroCubeRotate-v0"


class TestAllegroCubeRotate(unittest.TestCase):
    """Reward, observation and configuration semantics of the cube-rotation env."""

    def tearDown(self) -> None:
        # Force the Mochi context to be shut down after each test.
        if sdp.is_initialized():
            sdp.shutdown()

    def test_advancing_the_target_pays_nothing(self) -> None:
        # Crossing a quarter-turn target re-anchors to the nearest lattice pose and aims
        # at the next one. Both potentials are re-seeded from the cube's orientation at
        # the switch, so the advance itself must not pay out; seeding from anything else
        # hands the policy a whole quarter turn for free on the following step.
        #
        # The threshold is loose (but still below ROTATION_STEP / 2, so the fresh target
        # cannot retrigger it) because one control step still moves the cube. Gravity and
        # two-way collision are off so the forced orientation below is not immediately
        # undone by the hand pushing back on the cube, and the scene is not shared because
        # a shared scene restores this env's saved actor state before each step, which
        # would discard that forced orientation.
        cfg = {
            "rotation_advance_threshold": 0.7,
            "has_gravity": False,
            "two_way_collision": False,
            "use_shared_scenes": False,
        }
        env = gym.make(_ENV_ID, **cfg)
        mochi_env = unwrap_mochi_env(env)
        self.assertIsInstance(mochi_env, AllegroCubeRotateEnv)
        with env:
            env.reset()
            case_before = mochi_env._rotation_case

            # Place the cube exactly on its target orientation so the next step crosses
            # the advance threshold.
            transform = mochi_env._object_actor.get_center_of_mass_transform()
            mochi_env._object_actor.set_center_of_mass_transform(
                sdp.TransformRT(
                    rotation=mochi_env._target_quaternion,
                    translation=transform.translation,
                )
            )

            advance = env.step(env.action_space.sample())
            expected_case = (case_before + 1) % AllegroCubeRotateEnv.NUM_LATTICE_POSES
            # The info returned on the advancing step must already describe the new
            # target: _make_observation runs before the advance, so without a refresh the
            # agent would act once on a goal the env has already moved past.
            self.assertEqual(advance.info["rotation_case"], expected_case)
            self.assertGreater(
                advance.info["rotation_remaining"],
                cfg["rotation_advance_threshold"],
            )

            # The step after the advance sees the freshly seeded potential, so it can
            # only earn what the cube physically rotated in one control step.
            result = env.step(env.action_space.sample())
            self.assertLess(
                abs(result.info["reward_rotation"]),
                0.5 * AllegroCubeRotateEnv.ROTATION_STEP,
            )

    def test_defaults_keep_the_rl_action_bounds_and_reward_formulas(self) -> None:
        cfg = AllegroCubeRotateEnvCfg()
        self.assertEqual("incremental", cfg.control_mode)
        self.assertEqual(3.0, cfg.joint_target_stiffness)

        env = gym.make(_ENV_ID, use_shared_scenes=False)
        mochi_env = unwrap_mochi_env(env)
        self.assertIsInstance(mochi_env, AllegroCubeRotateEnv)
        with env:
            env.reset(seed=0)
            # The incremental bound, computed exactly as before the control options.
            bound = (
                np.ones(16, dtype=np.float32)
                * (5 * np.pi / 180)
                * (1.0 / cfg.simulation_frequency)
            )
            np.testing.assert_array_equal(env.action_space.low, -bound)
            np.testing.assert_array_equal(env.action_space.high, bound)

            # The telescoping terms over the cached 3-D distance, bit for bit.
            last = mochi_env.get_last_step()
            observation = {k: v.copy() for k, v in last.observation.items()}
            joint_pose = observation["agent_pose"][6:]
            grasp_distance = float(np.sum((joint_pose - mochi_env._grasp_pose) ** 2))
            mochi_env._prev_grasp_distance = 0.25
            mochi_env._position_distance = 0.3
            mochi_env._prev_position_distance = 0.1
            terms = mochi_env._compute_reward_terms({}, observation, dict(last.info))
            self.assertEqual(
                cfg.reward_grasp_reg * (grasp_distance - 0.25), terms["grasp_reg"]
            )
            self.assertEqual(cfg.reward_position * (0.3 - 0.1), terms["position"])

    def test_joint_target_stiffness_separates_shared_scenes(self) -> None:
        with (
            gym.make(_ENV_ID) as default,
            gym.make(_ENV_ID, joint_target_stiffness=10.0) as stiff,
            gym.make(_ENV_ID, joint_target_stiffness=np.float32(10)) as same,
        ):
            names = [unwrap_mochi_env(e)._scene_name for e in (default, stiff, same)]
        self.assertNotEqual(names[0], names[1])
        self.assertEqual(names[1], names[2])

    def test_absolute_control_uses_joint_limits_and_sets_targets(self) -> None:
        env = gym.make(
            _ENV_ID,
            control_mode="absolute",
            use_shared_scenes=False,
        )
        mochi_env = unwrap_mochi_env(env)
        self.assertIsInstance(mochi_env, AllegroCubeRotateEnv)
        with env:
            env.reset(seed=0)
            lower = mochi_env._dof_limits[6:, 0]
            upper = mochi_env._dof_limits[6:, 1]
            np.testing.assert_array_equal(env.action_space.low, lower)
            np.testing.assert_array_equal(env.action_space.high, upper)

            root_target = mochi_env._previous_target_pose[:6].copy()
            target = lower + 0.25 * (upper - lower)
            mochi_env._apply_action({"control": target})

            np.testing.assert_array_equal(
                mochi_env._previous_target_pose[:6], root_target
            )
            np.testing.assert_array_equal(mochi_env._previous_target_pose[6:], target)

    def test_snapshots_reject_different_control_or_reward_options(self) -> None:
        source = gym.make(
            _ENV_ID,
            control_mode="absolute",
            joint_target_stiffness=10.0,
            use_shared_scenes=False,
        )
        with source:
            source.reset(seed=0)
            snapshot = unwrap_mochi_env(source).capture_snapshot()

        cases = {
            "control_mode": {
                "control_mode": "incremental",
                "joint_target_stiffness": 10.0,
            },
            "joint_target_stiffness": {
                "control_mode": "absolute",
                "joint_target_stiffness": 3.0,
            },
            "grasp_reg_mode": {
                "control_mode": "absolute",
                "joint_target_stiffness": 10.0,
                "grasp_reg_mode": "per_step",
            },
        }
        for name, overrides in cases.items():
            with (
                self.subTest(name),
                gym.make(
                    _ENV_ID,
                    use_shared_scenes=False,
                    **overrides,
                ) as target,
            ):
                target.reset(seed=0)
                with self.assertRaisesRegex(ValueError, "different configuration"):
                    unwrap_mochi_env(target).restore_snapshot(snapshot)

    def test_per_step_reward_modes_penalize_absolute_cost(self) -> None:
        env = gym.make(
            _ENV_ID,
            reward_rotation=0.0,
            reward_grasp_reg=-2.0,
            grasp_reg_mode="per_step",
            reward_position=-3.0,
            position_mode="per_step",
            position_axes="xz",
            position_squared=True,
            reward_axis_deviation=0.0,
            use_shared_scenes=False,
        )
        mochi_env = unwrap_mochi_env(env)
        self.assertIsInstance(mochi_env, AllegroCubeRotateEnv)
        with env:
            env.reset(seed=0)
            last = mochi_env.get_last_step()
            observation = {key: value.copy() for key, value in last.observation.items()}
            # Offset in the observation dtype: a float32 grasp pose rounds g + 0.5 before
            # it reaches a float64 observation in double builds.
            agent_dtype = observation["agent_pose"].dtype
            observation["agent_pose"][6:] = (
                mochi_env._grasp_pose.astype(agent_dtype) + 0.5
            )
            initial_position = np.asarray(mochi_env._initial_object_translation)
            observation["object_pose"][0][:] = initial_position + [0.1, 0.5, 0.2]

            first = mochi_env._compute_reward_terms({}, observation, dict(last.info))
            second = mochi_env._compute_reward_terms({}, observation, dict(last.info))

            self.assertAlmostEqual(first["grasp_reg"], -8.0)
            self.assertAlmostEqual(first["position"], -0.15)
            self.assertEqual(first["grasp_reg"], second["grasp_reg"])
            self.assertEqual(first["position"], second["position"])

            mochi_env._grasp_reg_mode = "potential"
            mochi_env._position_mode = "potential"
            mochi_env._prev_grasp_distance = 0.0
            mochi_env._prev_position_distance = 0.0
            potential_first = mochi_env._compute_reward_terms(
                {}, observation, dict(last.info)
            )
            potential_second = mochi_env._compute_reward_terms(
                {}, observation, dict(last.info)
            )
            self.assertAlmostEqual(potential_first["grasp_reg"], -8.0)
            self.assertAlmostEqual(potential_first["position"], -0.15)
            self.assertEqual(potential_second["grasp_reg"], 0.0)
            self.assertEqual(potential_second["position"], 0.0)

    def test_position_cost_variants(self) -> None:
        offset = np.array([0.1, 0.5, 0.2])
        # ("xyz", False) is the RL default, which reuses the distance cached by the step.
        cases = {
            ("xyz", True): float(offset @ offset),
            ("xz", False): np.linalg.norm(offset[[0, 2]]),
            ("xz", True): float(offset[[0, 2]] @ offset[[0, 2]]),
        }
        for (axes, squared), cost in cases.items():
            env = gym.make(
                _ENV_ID,
                reward_rotation=0.0,
                reward_position=-1.0,
                position_mode="per_step",
                position_axes=axes,
                position_squared=squared,
                use_shared_scenes=False,
            )
            mochi_env = unwrap_mochi_env(env)
            with self.subTest(axes=axes, squared=squared), env:
                env.reset(seed=0)
                last = mochi_env.get_last_step()
                observation = {k: v.copy() for k, v in last.observation.items()}
                initial = np.asarray(mochi_env._initial_object_translation)
                observation["object_pose"][0][:] = initial + offset
                terms = mochi_env._compute_reward_terms(
                    {}, observation, dict(last.info)
                )
                self.assertAlmostEqual(terms["position"], -cost, places=5)

    def test_control_and_reward_options_are_validated(self) -> None:
        cases = {
            "grasp_reg_mode": "unknown",
            "position_mode": "unknown",
            "position_axes": "xy",
            "position_squared": "yes",
            "control_mode": "relative",
            "joint_target_stiffness": -1.0,
        }
        for option, value in cases.items():
            with self.subTest(option), self.assertRaisesRegex(ValueError, option):
                gym.make(_ENV_ID, **{option: value})
        for stiffness in (math.inf, "10", True, np.bool_(True)):
            with (
                self.subTest(stiffness=stiffness),
                self.assertRaisesRegex(ValueError, "joint_target_stiffness"),
            ):
                gym.make(_ENV_ID, joint_target_stiffness=stiffness)

    def test_contact_flags_are_mutually_exclusive(self) -> None:
        # The two contact observations report the same contact at different granularity,
        # so enabling both would double-count it in the observation.
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            gym.make(_ENV_ID, add_finger_contact=True, add_link_contact=True)

    def test_advance_threshold_must_stay_below_half_a_rotation_step(self) -> None:
        # A threshold at or above half a step can fire while the cube is still closer to
        # the pose it started from, in which case re-anchoring reinstalls the same target
        # and the advance retriggers on every subsequent step.
        with self.assertRaisesRegex(ValueError, "must stay below ROTATION_STEP"):
            gym.make(
                _ENV_ID,
                rotation_advance_threshold=0.5 * AllegroCubeRotateEnv.ROTATION_STEP,
            )

    def test_contact_observation_widths(self) -> None:
        # Each contact entry is a 3-D force, one per finger here, and the per-link
        # relative positions add 3-D per finger link. The declared widths are what RLlib
        # sizes its networks from, so a mismatch only surfaces deep inside training.
        cfg = {
            "add_finger_contact": True,
            "add_link_contact": False,
            "add_finger_object_relative_positions": True,
        }
        env = gym.make(_ENV_ID, **cfg)
        mochi_env = unwrap_mochi_env(env)
        self.assertIsInstance(mochi_env, AllegroCubeRotateEnv)
        with env:
            env.reset()
            structure = mochi_env.get_observation_space_structure()
            num_finger_links = len(mochi_env._finger_link_actors)

            self.assertEqual(structure["agent_finger_contact"].shape, (4 * 3,))
            self.assertNotIn("agent_link_contact", structure.spaces)
            self.assertEqual(
                structure["agent_finger_object_relative_positions"].shape,
                (3 * num_finger_links,),
            )
            self.assertEqual(structure["agent_rotation_remaining"].shape, (3,))


########################################################################################

if __name__ == "__main__":
    unittest.main()
