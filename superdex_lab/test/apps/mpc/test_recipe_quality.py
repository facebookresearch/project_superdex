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

"""Task-quality checks of the MPPI recipes, shortened to 300 steps (15 s)."""

import unittest
from typing import Any
from unittest import mock

import gymnasium as gym
import superdex.physics as sdp
from apps.mpc import run_mpc

_STEPS = 300


class _CollisionCounter(gym.Wrapper):
    def __init__(self, env: gym.Env[Any, Any]) -> None:
        super().__init__(env)
        self.collision_steps = 0

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        result = super().step(action)
        self.collision_steps += int(bool(result[4].get("in_collision_zone", False)))
        return result


class RecipeQualityTest(unittest.TestCase):
    def tearDown(self) -> None:
        if sdp.is_initialized():
            sdp.shutdown()

    def _run(self, env_id: str) -> tuple[run_mpc.RunSummary, int]:
        counters: list[_CollisionCounter] = []
        replay = run_mpc._replay

        def counting_replay(env, *args, **kwargs):
            counter = _CollisionCounter(env)
            counters.append(counter)
            return replay(counter, *args, **kwargs)

        with mock.patch.object(run_mpc, "_replay", side_effect=counting_replay):
            summary = run_mpc.run(env_id, "mppi", steps=_STEPS, render_mode="none")
        return summary, counters[0].collision_steps

    # Measured at 300 steps: Ant x = 7.2 m, CarDrive 4 targets without collision.
    def test_ant_mppi_walks_forward(self) -> None:
        summary, _ = self._run("superdex_mpc/AntGait-v0")
        self.assertEqual(0, summary.terminations)
        self.assertGreater(summary.final_info["x_position"], 5.0)

    def test_car_drive_mppi_reaches_targets_without_collision(self) -> None:
        summary, collision_steps = self._run("superdex_gym/CarDrive-v0")
        self.assertGreaterEqual(summary.final_info["targets_reached"], 2)
        self.assertEqual(0, collision_steps)
