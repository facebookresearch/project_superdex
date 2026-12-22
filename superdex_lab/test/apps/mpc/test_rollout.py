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

"""Tests of the MPC rollouts: curve actions, the worker-side rollout wrapper and the
evaluator over spawned worker processes."""

import functools
import multiprocessing
import unittest
from unittest import mock

import gymnasium as gym
import numpy as np
from apps.mpc.rollout import (
    curve_actions,
    Evaluation,
    MPCRolloutWrapper,
    rollout_steps,
    RolloutContext,
    RolloutEvaluator,
    RolloutScoring,
)
from test.apps.mpc.toy_env import (
    _bezier,
    _BEZIER,
    _DIM,
    _DT,
    _point_mass_fn,
    _reference_return,
    DictSpacePointMassEnv,
    FaultyPointMassEnv,
    PointMassEnv,
)

########################################################################################


class CurveActionsTest(unittest.TestCase):
    def test_rollout_steps_cover_the_horizon(self) -> None:
        self.assertEqual(rollout_steps(1.0, 0.05), 20)
        self.assertEqual(rollout_steps(1.0, 0.03), 34)
        self.assertEqual(rollout_steps(0.1, 0.1), 1)
        self.assertEqual(rollout_steps(0.07, 0.01), 7)

    def test_actions_sample_the_curve(self) -> None:
        curve = _bezier(np.linspace(0.0, 1.0, 8))
        actions = curve_actions(curve, 4, _DT)
        for k, action in enumerate(actions):
            np.testing.assert_array_equal(action, curve.apply_control(k * _DT))


class RolloutWrapperTest(unittest.TestCase):
    def _wrapper(self, slot: int = 0, **kwargs) -> MPCRolloutWrapper:
        wrapper = MPCRolloutWrapper(PointMassEnv(dim=_DIM, **kwargs), slot)
        wrapper.reset(seed=0)
        return wrapper

    def _context(
        self, x: np.ndarray, pre_roll: np.ndarray, **scoring: object
    ) -> RolloutContext:
        return RolloutContext(
            snapshot=(x, 0),
            curve=_bezier(np.full(8, 0.5)),
            num_steps=rollout_steps(_BEZIER.horizon, _DT),
            pre_roll_actions=pre_roll,
            scoring=RolloutScoring(**scoring),
        )

    def _reward(self, wrapper: MPCRolloutWrapper, parameters: np.ndarray) -> float:
        result = wrapper.mpc_rollout(parameters)
        self.assertIsNotNone(result)
        reward, success = result
        self.assertIsNone(success)
        return reward

    def test_rollout_returns_the_summed_reward_after_the_pre_roll(self) -> None:
        wrapper = self._wrapper()
        x = np.array([0.1, -0.2])
        pre_roll = np.array([[1.0, 1.0], [0.5, -1.0]])
        wrapper.mpc_load(self._context(x, pre_roll))
        parameters = np.linspace(0.0, 1.0, 8)
        expected = _reference_return(_bezier(parameters), pre_roll, x)
        # Repeated rollouts restore the post-pre-roll state every time.
        for _ in range(2):
            self.assertAlmostEqual(self._reward(wrapper, parameters[None]), expected)

    def test_slots_select_their_row_and_idle_without_one(self) -> None:
        wrapper = self._wrapper(slot=1)
        wrapper.mpc_load(self._context(np.zeros(_DIM), np.zeros((0, _DIM))))
        rows = np.stack([np.zeros(8), np.ones(8)])
        expected = _reference_return(_bezier(np.ones(8)), np.zeros((0, _DIM)))
        self.assertAlmostEqual(self._reward(wrapper, rows), expected)
        self.assertIsNone(wrapper.mpc_rollout(rows[:1]))

    def test_rollout_stops_at_termination(self) -> None:
        wrapper = self._wrapper(terminate_after=3)
        wrapper.mpc_load(self._context(np.zeros(_DIM), np.zeros((0, _DIM))))
        parameters = np.ones(8)
        self.assertAlmostEqual(
            self._reward(wrapper, parameters[None]), self._partial_return(3)
        )

    def test_pre_roll_ending_the_episode_scores_zero(self) -> None:
        wrapper = self._wrapper(terminate_after=1)
        wrapper.mpc_load(self._context(np.zeros(_DIM), np.ones((2, _DIM))))
        self.assertEqual(wrapper.mpc_rollout(np.ones((1, 8))), (0.0, None))
        wrapper.mpc_load(
            self._context(np.zeros(_DIM), np.ones((2, _DIM)), success_key="success")
        )
        self.assertEqual(wrapper.mpc_rollout(np.ones((1, 8))), (0.0, False))

    def _partial_return(self, steps: int) -> float:
        env = PointMassEnv(dim=_DIM)
        env.reset()
        actions = curve_actions(_bezier(np.ones(8)), steps, _DT)
        return sum(env.step(a)[1] for a in actions)

    def test_rollout_stops_at_success_without_penalty(self) -> None:
        wrapper = self._wrapper(success_after=4, terminate_after=4)
        wrapper.mpc_load(
            self._context(
                np.zeros(_DIM),
                np.zeros((0, _DIM)),
                success_key="success",
                termination_penalty=-1.0,
            )
        )
        self.assertEqual(
            wrapper.mpc_rollout(np.ones((1, 8))), (self._partial_return(4), True)
        )

    def test_success_stops_the_rollout_without_termination(self) -> None:
        wrapper = self._wrapper(success_after=2)
        wrapper.mpc_load(
            self._context(np.zeros(_DIM), np.zeros((0, _DIM)), success_key="success")
        )
        self.assertEqual(
            wrapper.mpc_rollout(np.ones((1, 8))), (self._partial_return(2), True)
        )

    def test_termination_without_success_adds_the_penalty_per_remaining_step(
        self,
    ) -> None:
        wrapper = self._wrapper(terminate_after=3)
        context = self._context(
            np.zeros(_DIM),
            np.zeros((0, _DIM)),
            success_key="success",
            termination_penalty=-1.0,
        )
        wrapper.mpc_load(context)
        remaining = context.num_steps - 3
        self.assertEqual(
            wrapper.mpc_rollout(np.ones((1, 8))),
            (self._partial_return(3) + remaining * -1.0, False),
        )

    def test_misspelled_success_key_raises_at_the_first_step(self) -> None:
        wrapper = self._wrapper()
        wrapper.mpc_load(
            self._context(np.zeros(_DIM), np.zeros((0, _DIM)), success_key="not_a_key")
        )
        with self.assertRaisesRegex(KeyError, "not_a_key"):
            wrapper.mpc_rollout(np.ones((1, 8)))

    def test_success_key_reports_failures_of_complete_rollouts(self) -> None:
        wrapper = self._wrapper()
        wrapper.mpc_load(
            self._context(np.zeros(_DIM), np.zeros((0, _DIM)), success_key="success")
        )
        expected = _reference_return(_bezier(np.ones(8)), np.zeros((0, _DIM)))
        reward, success = wrapper.mpc_rollout(np.ones((1, 8)))
        self.assertAlmostEqual(reward, expected)
        self.assertIs(success, False)

    def test_rollout_requires_a_context(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "mpc_load"):
            self._wrapper().mpc_rollout(np.ones((1, 8)))

    def test_wrapper_state_does_not_leak_between_rollouts(self) -> None:
        # A time limit shorter than two rollouts would truncate the later ones if the
        # rollouts stepped through the wrapper chain.
        env = gym.wrappers.TimeLimit(PointMassEnv(dim=_DIM), max_episode_steps=12)
        wrapper = MPCRolloutWrapper(env, 0)
        wrapper.reset(seed=0)
        wrapper.mpc_load(self._context(np.zeros(_DIM), np.zeros((0, _DIM))))
        parameters = np.ones((1, 8))
        expected = _reference_return(_bezier(parameters[0]), np.zeros((0, _DIM)))
        for _ in range(3):
            self.assertAlmostEqual(self._reward(wrapper, parameters), expected)


class RolloutEvaluatorTest(unittest.TestCase):
    def _context(self) -> RolloutContext:
        return RolloutContext(
            snapshot=(np.zeros(_DIM), 0),
            curve=_bezier(np.full(8, 0.5)),
            num_steps=rollout_steps(_BEZIER.horizon, _DT),
            pre_roll_actions=np.zeros((0, _DIM)),
        )

    def test_closes_workers_if_initialization_fails(self) -> None:
        vector_env = mock.Mock(num_envs_per_worker=1)
        workers = vector_env.env
        workers.processes = []
        workers.reset_wait.side_effect = RuntimeError("reset failed")
        with mock.patch(
            "apps.mpc.rollout.HybridVectorEnv",
            return_value=vector_env,
        ):
            with self.assertRaisesRegex(RuntimeError, "failed in reset") as raised:
                RolloutEvaluator(_point_mass_fn(), num_envs=1, timeout=2.0)
        self.assertEqual(str(raised.exception.__cause__), "reset failed")
        workers.reset_wait.assert_called_once_with(timeout=2.0)
        vector_env.close.assert_called_once_with(terminate=True)

    def test_evaluates_candidates_in_order_across_batches(self) -> None:
        candidates = np.random.default_rng(0).uniform(0.0, 1.0, (5, 8))
        expected = [
            _reference_return(_bezier(c), np.zeros((0, _DIM))) for c in candidates
        ]
        # The rewards do not depend on how the candidates are spread over the workers.
        for num_envs, num_envs_per_worker in ((1, 1), (2, 2), (3, 1), (3, 3)):
            evaluator = RolloutEvaluator(
                _point_mass_fn(),
                num_envs=num_envs,
                num_envs_per_worker=num_envs_per_worker,
            )
            try:
                self.assertEqual(evaluator.time_step, _DT)
                evaluator.load(self._context())
                np.testing.assert_allclose(evaluator.evaluate(candidates), expected)
            finally:
                evaluator.close()

    def test_worker_failures_shut_the_workers_down(self) -> None:
        for fault in ("raise", "exit", "hang"):
            with self.subTest(fault):
                evaluator = RolloutEvaluator(
                    functools.partial(FaultyPointMassEnv, fault, dim=_DIM),
                    num_envs=2,
                    timeout=5.0,
                )
                self.addCleanup(evaluator.close)
                evaluator.load(self._context())
                with self.assertRaisesRegex(RuntimeError, "failed in mpc_rollout"):
                    evaluator.evaluate(np.ones((2, 8)))
                self.assertTrue(evaluator.closed)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    evaluator.evaluate(np.ones((2, 8)))
                evaluator.close()

    def test_reset_failures_shut_the_workers_down(self) -> None:
        for fault in ("raise", "exit", "hang"):
            with self.subTest(fault=fault):
                evaluator = RolloutEvaluator(
                    functools.partial(
                        FaultyPointMassEnv, fault, fail_on_reset_seed=42, dim=_DIM
                    ),
                    num_envs=2,
                    timeout=5.0,
                )
                self.addCleanup(evaluator.close)
                workers = evaluator._vector_env.env.processes
                with self.assertRaisesRegex(RuntimeError, "failed in reset") as raised:
                    evaluator.reset(42)
                if fault == "hang":
                    self.assertIsInstance(
                        raised.exception.__cause__, multiprocessing.TimeoutError
                    )
                self.assertTrue(evaluator.closed)
                self.assertTrue(all(not process.is_alive() for process in workers))
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    evaluator.reset(0)

    def _load(self, evaluator: RolloutEvaluator, **scoring: object) -> None:
        evaluator.load(
            RolloutContext(
                snapshot=(np.zeros(_DIM), 0),
                curve=_bezier(np.full(8, 0.5)),
                num_steps=rollout_steps(_BEZIER.horizon, _DT),
                pre_roll_actions=np.zeros((0, _DIM)),
                scoring=RolloutScoring(**scoring),
            )
        )

    def test_reports_successes_with_a_success_key(self) -> None:
        evaluator = RolloutEvaluator(_point_mass_fn(success_after=2), num_envs=2)
        try:
            self._load(evaluator, success_key="success")
            evaluation = evaluator.evaluate(np.ones((3, 8)))
            self.assertIsInstance(evaluation, Evaluation)
            np.testing.assert_array_equal(evaluation.successes, [True, True, True])
            self._load(evaluator)
            self.assertIsInstance(evaluator.evaluate(np.ones((3, 8))), np.ndarray)
        finally:
            evaluator.close()

    def test_environments_may_use_any_spaces(self) -> None:
        evaluator = RolloutEvaluator(
            functools.partial(DictSpacePointMassEnv, dim=_DIM), num_envs=2
        )
        try:
            self._load(evaluator)
            candidates = np.random.default_rng(1).uniform(0.0, 1.0, (3, 8))
            expected = [
                _reference_return(_bezier(c), np.zeros((0, _DIM))) for c in candidates
            ]
            np.testing.assert_allclose(evaluator.evaluate(candidates), expected)
        finally:
            evaluator.close()

    def test_reset_seeds_every_environment(self) -> None:
        evaluator = RolloutEvaluator(
            _point_mass_fn(), num_envs=4, num_envs_per_worker=2, seed=7
        )
        try:
            vector_env = evaluator._vector_env
            self.assertEqual(list(vector_env.call("get_reset_seed")), [7, 8, 9, 10])
            evaluator.reset([3, 3, 3, 3])
            self.assertEqual(list(vector_env.call("get_reset_seed")), [3, 3, 3, 3])
            evaluator.reset(5)
            self.assertEqual(list(vector_env.call("get_reset_seed")), [5, 6, 7, 8])
        finally:
            evaluator.close()
