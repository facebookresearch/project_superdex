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

import numpy as np
import superdex.physics as sdp
from superdex.lab.gym.envs.robots.allegro_cube_rotate_env import (
    AllegroCubeRotateEnv,
    AllegroCubeRotateEnvCfg,
)


class NativeStepRejected(RuntimeError):
    pass


class ObservedAllegroEnv(AllegroCubeRotateEnv):
    def __init__(
        self,
        cfg: AllegroCubeRotateEnvCfg,
        reject_phase: str,
        reject_control_step: int,
    ) -> None:
        self.events = []
        self.reject_phase = reject_phase
        self.reject_control_step = reject_control_step
        self.control_steps = 0
        super().__init__(cfg)

    def _step_native_scene(self, time_step: float, phase: str) -> None:
        super()._step_native_scene(time_step, phase)
        stats = self._scene.get_solver_stats()
        self.events.append(
            {
                "phase": phase,
                "dt": time_step,
                "time": self._scene.get_total_simulation_time(),
                "convergence": stats.convergence_status.name,
                "residual": stats.residual_norm,
            }
        )
        if phase == "control":
            self.control_steps += 1
        if phase == self.reject_phase or (
            phase == "control" and self.control_steps == self.reject_control_step
        ):
            raise NativeStepRejected(phase)


class NativeStepObserverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AllegroCubeRotateEnvCfg(
            render_mode=None,
            num_worker_threads=0,
            use_shared_scenes=False,
        )

    def tearDown(self) -> None:
        if sdp.is_initialized():
            sdp.shutdown()

    def test_observer_sees_initialization_reset_and_every_control_substep(self) -> None:
        with ObservedAllegroEnv(self.cfg, "", -1) as env:
            env.reset(seed=0)
            env.step(np.zeros(16, dtype=np.float32))
            self.assertEqual(
                [event["phase"] for event in env.events],
                ["initialize", "reset"] + ["control"] * 5,
            )
            self.assertTrue(all(np.isfinite(event["residual"]) for event in env.events))
            self.assertEqual(env.get_step_count(), 1)
            self.assertAlmostEqual(env.events[-1]["time"], 0.05001, places=6)

    def test_middle_substep_rejection_stops_before_next_step_and_frame_increment(
        self,
    ) -> None:
        with ObservedAllegroEnv(self.cfg, "", 3) as env:
            env.reset(seed=0)
            initial_time = env._scene.get_total_simulation_time()
            with self.assertRaisesRegex(NativeStepRejected, "control"):
                env.step(np.zeros(16, dtype=np.float32))
            self.assertEqual(env.control_steps, 3)
            self.assertEqual(env.get_step_count(), 0)
            self.assertAlmostEqual(
                env._scene.get_total_simulation_time() - initial_time, 0.03, places=6
            )

    def test_initialization_rejection_happens_before_snapshot_restore(self) -> None:
        env = ObservedAllegroEnv.__new__(ObservedAllegroEnv)
        try:
            with self.assertRaisesRegex(NativeStepRejected, "initialize"):
                env.__init__(self.cfg, "initialize", -1)
            self.assertEqual([event["phase"] for event in env.events], ["initialize"])
            self.assertAlmostEqual(
                env._scene.get_total_simulation_time(), 1e-5, places=8
            )
            self.assertIsNone(env._last_observation)
        finally:
            env.close()

    def test_reset_rejection_prevents_initial_observation(self) -> None:
        with ObservedAllegroEnv(self.cfg, "reset", -1) as env:
            with self.assertRaisesRegex(NativeStepRejected, "reset"):
                env.reset(seed=0)
            self.assertIsNone(env._last_observation)
            self.assertEqual(env.get_step_count(), 0)
            self.assertEqual(
                [event["phase"] for event in env.events], ["initialize", "reset"]
            )

    def test_inherited_controller_accumulates_delta_on_each_native_substep(
        self,
    ) -> None:
        with ObservedAllegroEnv(self.cfg, "", -1) as env:
            env.reset(seed=0)
            before = env._previous_target_pose.copy()
            action = np.zeros(16, dtype=np.float32)
            action[0] = env.action_space.high[0] / 10
            env.step(action)
            expected = before.copy()
            expected[6:] += action * 5
            np.testing.assert_allclose(env._previous_target_pose, expected, atol=1e-7)
            self.assertEqual(env.get_step_count(), 1)
