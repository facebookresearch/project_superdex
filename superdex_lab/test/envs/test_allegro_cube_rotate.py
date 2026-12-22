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

import unittest

import gymnasium as gym
import superdex.physics as sdp
from superdex.lab.gym.envs.robots.allegro_cube_rotate_env import AllegroCubeRotateEnv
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
