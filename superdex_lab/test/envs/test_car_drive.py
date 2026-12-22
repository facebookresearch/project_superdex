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

"""Behavior tests specific to ``CarDriveEnv``.

Instantiation, stepping and scene sharing are covered generically by ``test_envs`` and
``test_scene_sharing``. This file holds the action-mapping, reward and target-schedule
semantics CarDrive shares with the internal car-driving model-predictive-control task.
"""

import math
import unittest

import gymnasium as gym
import numpy as np
import superdex.physics as sdp
from superdex.lab.gym.envs.robots.car_drive_env import (
    CarDriveEnv,
    sample_annulus_target,
)
from superdex.lab.gym.utils.registry import unwrap_mochi_env

########################################################################################

_ENV_ID = "superdex_gym/CarDrive-v0"
_ZERO_ACTION = np.zeros(2, dtype=np.float32)


class TestCarDrive(unittest.TestCase):
    """Action mapping, reward and target-schedule semantics of the car env."""

    def tearDown(self) -> None:
        # Force the Mochi context to be shut down after each test.
        if sdp.is_initialized():
            sdp.shutdown()

    def _make_env(self) -> tuple[gym.Env, CarDriveEnv]:
        env = gym.make(_ENV_ID, use_shared_scenes=False)
        mochi_env = unwrap_mochi_env(env)
        self.assertIsInstance(mochi_env, CarDriveEnv)
        return env, mochi_env

    def test_steering_drives_both_steering_dofs(self) -> None:
        env, mochi_env = self._make_env()
        with env:
            env.reset(seed=0)
            env.step(np.array([0.3, 0.0], dtype=np.float32))

            target_pose = sdp.DynamicArrayReal(mochi_env._agent.get_num_dofs())
            mochi_env._agent.get_articulated_target_pose(target_pose)
            np.testing.assert_allclose(
                np.array(target_pose)[list(CarDriveEnv.STEERING_DOFS)],
                [0.3, 0.3],
                rtol=1e-6,
            )

    def test_thrust_moves_the_car(self) -> None:
        env, mochi_env = self._make_env()
        with env:
            env.reset(seed=0)
            start = mochi_env._car_xz.copy()
            for _ in range(40):
                env.step(np.array([0.0, CarDriveEnv.MAX_THRUST], dtype=np.float32))
            self.assertGreater(np.linalg.norm(mochi_env._car_xz - start), 0.05)

    def test_collision_penalty_only_on_check_steps_inside_the_zone(self) -> None:
        env, mochi_env = self._make_env()
        with env:
            env.reset(seed=0)
            stride = mochi_env._collision_check_stride
            action = {"control": _ZERO_ACTION}

            def collision_reward(step_count: int, in_zone: bool) -> float:
                mochi_env._step_count = step_count
                mochi_env._target_step = step_count
                observation, info = mochi_env._make_observation()
                info["in_collision_zone"] = in_zone
                return mochi_env._compute_reward_terms(action, observation, info)[
                    "collision"
                ]

            self.assertEqual(stride, 2)
            self.assertEqual(collision_reward(stride, True), -1.0)
            self.assertEqual(collision_reward(stride + 1, True), 0.0)
            self.assertEqual(collision_reward(stride, False), 0.0)

    def test_collision_zone_is_obstacle_radius_plus_car_half_diagonal(self) -> None:
        env, mochi_env = self._make_env()
        with env:
            _, info = env.reset(seed=0)
            self.assertAlmostEqual(
                mochi_env._obstacle_radius, CarDriveEnv.OBSTACLE_SCALE, delta=0.01
            )
            self.assertGreater(mochi_env._car_half_diagonal, 0.0)
            radius = mochi_env._obstacle_radius + mochi_env._car_half_diagonal
            self.assertAlmostEqual(mochi_env._collision_radius, radius)
            self.assertFalse(info["in_collision_zone"])
            self.assertGreaterEqual(
                math.dist(mochi_env._target_xz, mochi_env._obstacle_center_xz), radius
            )

            # Move the obstacle center just inside, then just outside, the zone.
            car_xz = mochi_env._car_xz.copy()
            for scale, inside in ((0.95, True), (1.05, False)):
                mochi_env._obstacle_center_xz = car_xz + [scale * radius, 0.0]
                _, info = mochi_env._make_observation()
                self.assertAlmostEqual(info["distance_to_obstacle"], scale * radius)
                self.assertEqual(info["in_collision_zone"], inside)

    def test_reaching_the_target_resamples_and_pays_no_progress(self) -> None:
        env, mochi_env = self._make_env()
        with env:
            env.reset(seed=0)
            # Put the target on the car so the next step counts as reached.
            mochi_env._target_xz = mochi_env._car_xz.copy()
            mochi_env._prev_distance_to_target = 0.0

            reached = env.step(_ZERO_ACTION)
            self.assertEqual(reached.info["targets_reached"], 1)
            self.assertGreaterEqual(
                reached.info["distance_to_target"], mochi_env._car_half_diagonal
            )

            # The progress potential was re-seeded against the new target, so the next
            # step earns only what the resting car moved.
            after = env.step(_ZERO_ACTION)
            self.assertLess(abs(after.info["reward_progress"]), 0.01)

    def test_target_expires_after_the_resample_interval(self) -> None:
        env, mochi_env = self._make_env()
        with env:
            env.reset(seed=0)
            interval = mochi_env._resample_interval_steps
            targets = [mochi_env._target_xz.copy()]
            for _ in range(interval + 1):
                env.step(_ZERO_ACTION)
                targets.append(mochi_env._target_xz.copy())

            changed = [
                step
                for step in range(1, len(targets))
                if not np.array_equal(targets[step], targets[step - 1])
            ]
            self.assertEqual(changed, [interval + 1])
            self.assertEqual(mochi_env._targets_reached, 0)

    def test_collision_check_interval_must_be_whole_control_periods(self) -> None:
        with self.assertRaisesRegex(ValueError, "whole number of control periods"):
            gym.make(_ENV_ID, control_frequency=25, simulation_frequency=100)


class TestSampleAnnulusTarget(unittest.TestCase):
    def test_samples_lie_in_annulus_away_from_car(self) -> None:
        center = np.array([2.5, 0.0])
        inner_radius = 0.8
        radius = 0.5
        car = np.array([3.5, 0.5])
        rng = np.random.default_rng(0)

        for _ in range(1000):
            target = sample_annulus_target(rng, center, inner_radius, radius, car)
            distance_to_center = math.dist(target, center)
            self.assertGreaterEqual(distance_to_center, inner_radius)
            self.assertLessEqual(distance_to_center, inner_radius + 2.0 * radius)
            self.assertGreaterEqual(math.dist(target, car), radius)

    def test_sampling_is_deterministic_for_a_seed(self) -> None:
        def sample(seed: int) -> np.ndarray:
            return sample_annulus_target(
                np.random.default_rng(seed),
                np.array([2.5, 0.0]),
                0.8,
                0.5,
                np.zeros(2),
            )

        np.testing.assert_array_equal(sample(42), sample(42))


########################################################################################

if __name__ == "__main__":
    unittest.main()
