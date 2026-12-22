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
import numpy.testing as npt
import superdex_lab_py
from superdex.lab import (
    DRIVER_EXPERT,
    DRIVER_POLICY,
    DRIVER_SCRIPTED,
    FAILURE,
    NONFINITE,
    SUCCESS,
    TIME_LIMIT,
)
from superdex.lab.rollout.grid import Grid
from superdex.learning.common.records import Window, WindowBuilder


def episode(eid: int = 0, steps: int = 2, outcome: int = SUCCESS) -> dict:
    obs = np.arange((steps + 1) * 2, dtype=np.float32).reshape(steps + 1, 2)
    record = np.arange((steps + 1) * 3, dtype=np.float32).reshape(steps + 1, 3)
    return {
        "episode": eid,
        "policy_version": 0,
        "outcome": outcome,
        "failure": "",
        "steps": steps,
        "t0": 0,
        "observation": obs,
        "record": record,
        "action": np.zeros((steps, 1), np.float32),
        "policy_mean": np.zeros((steps, 1), np.float32),
        "expert": None,
        "driver": np.full(steps, DRIVER_POLICY, np.uint8),
        "transition_valid": np.ones(steps, bool),
        "reward": np.zeros(steps, np.float32),
    }


class WindowTest(unittest.TestCase):
    def test_native_driver_roles_are_preserved_without_teacher_labels(self) -> None:
        e = episode(steps=3)
        drivers = np.array([DRIVER_POLICY, DRIVER_EXPERT, DRIVER_SCRIPTED], np.uint8)
        e["driver"] = drivers
        e["policy_mean"] = None
        w = Window.from_episodes([e], ["a"], [3])
        np.testing.assert_array_equal(w["driver"], drivers)
        np.testing.assert_array_equal(w.policy_mask(), [True, False, False])
        self.assertNotIn("act.expert", w.arrays)
        self.assertNotIn("act.mean", w.arrays)

    def test_transitions_pair_true_successor_and_split_records(self) -> None:
        pieces = [episode(2, 3, TIME_LIMIT), episode(1, 2, FAILURE)]
        w = Window.from_episodes(pieces, ["a", "b"], [1, 2])
        np.testing.assert_array_equal(w["episode.id"], [1, 2])
        np.testing.assert_array_equal(
            w["obs.actor"], np.concatenate([p["observation"] for p in pieces[::-1]])
        )
        np.testing.assert_array_equal(
            w.now("obs.actor") + 2, w["obs.actor"][w.next_row]
        )
        np.testing.assert_array_equal(w["rec.a"][:, 0], w["rec.b"][:, 0] - 1)
        np.testing.assert_array_equal(w.terminated, [False, True, False, False, False])

    def test_nonfinite_episodes_are_masked(self) -> None:
        w = Window.from_episodes(
            [episode(0, outcome=NONFINITE), episode(1)], ["a"], [3]
        )
        np.testing.assert_array_equal(w.policy_mask(), [False, False, True, True])

    def test_optional_memory_columns_recorded_when_present(self) -> None:
        plain = episode(0, steps=2)
        plain["memory_prev"] = None
        plain["memory_next"] = None
        plain["parameter_generation"] = None
        w_plain = Window.from_episodes([plain], ["a"], [3])
        self.assertNotIn("mem.prev", w_plain.arrays)
        self.assertNotIn("mem.next", w_plain.arrays)
        self.assertNotIn("policy.parameter_generation", w_plain.arrays)

        stateful = episode(0, steps=2)
        stateful["critic"] = np.zeros((3, 0), np.float32)
        stateful["reward_terms"] = np.zeros((2, 0), np.float32)
        stateful["metrics"] = np.zeros((2, 0), np.float32)
        stateful["curriculum"] = np.zeros((0,), np.float32)
        stateful["advanced_seconds"] = 0.1
        stateful["memory_prev"] = np.array([[0.0, 1.0], [1.0, 1.0]], np.float32)
        stateful["memory_next"] = np.array([[1.0, 1.0], [2.0, 1.0]], np.float32)
        stateful["parameter_generation"] = np.array([0, 1], np.int64)
        w = Window.from_episodes([stateful], ["a"], [3])
        npt.assert_array_equal(w["mem.prev"], stateful["memory_prev"])
        npt.assert_array_equal(w["mem.next"], stateful["memory_next"])
        npt.assert_array_equal(
            w["policy.parameter_generation"], stateful["parameter_generation"]
        )

        for wide in (False, True):
            grid = Grid(
                steps=2,
                first_episode=0,
                observation=[("obs", 2)],
                envs=1,
                action_dim=1,
                critic_dim=0,
                terms=(0, 0, 0),
                max_steps=4,
                wide=wide,
            )
            builder = WindowBuilder(grid, ["a"], [3])
            builder.add(stateful)
            wb = builder.finish()
            npt.assert_array_equal(wb["mem.prev"], stateful["memory_prev"])
            npt.assert_array_equal(wb["mem.next"], stateful["memory_next"])
            npt.assert_array_equal(
                wb["policy.parameter_generation"], stateful["parameter_generation"]
            )

    def test_legacy_record_event_literal_without_optional_keys_is_valid(self) -> None:
        legacy: superdex_lab_py.RecordEvent = {
            "kind": "record",
            "episode": 0,
            "operation": 1,
            "policy_version": 0,
            "outcome": SUCCESS,
            "failure": "",
            "non_finite": "",
            "solver": {"steps": 1},
            "window": 0,
            "t0": 0,
            "steps": 1,
            "observation": np.zeros((2, 2), dtype=np.float32),
            "record": np.zeros((2, 3), dtype=np.float32),
            "critic": np.zeros((2, 0), dtype=np.float32),
            "action": np.zeros((1, 1), dtype=np.float32),
            "policy_mean": np.zeros((1, 1), dtype=np.float32),
            "expert": None,
            "driver": np.full(1, DRIVER_POLICY, dtype=np.uint8),
            "action_valid": np.ones(1, dtype=np.uint8),
            "state_valid": np.ones(2, dtype=np.uint8),
            "transition_valid": np.ones(1, dtype=np.uint8),
            "advance_seconds": np.ones(1, dtype=np.float64),
            "advanced_seconds": 1.0,
            "reward": np.zeros(1, dtype=np.float32),
            "reward_terms": np.zeros((1, 0), dtype=np.float32),
            "metrics": np.zeros((1, 0), dtype=np.float32),
            "curriculum": np.zeros(0, dtype=np.float32),
        }
        w = Window.from_episodes([legacy], ["a"], [3])
        self.assertNotIn("mem.prev", w.arrays)
        self.assertNotIn("mem.next", w.arrays)
        self.assertNotIn("policy.parameter_generation", w.arrays)

        # Mixed parameter_generation presence across pieces fails closed.
        with_gen = dict(legacy)
        with_gen["episode"] = 1
        with_gen["parameter_generation"] = np.array([7], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "parameter_generation"):
            Window.from_episodes([legacy, with_gen], ["a"], [3])
        grid = Grid(
            steps=2,
            first_episode=0,
            observation=[("obs", 2)],
            envs=2,
            action_dim=1,
            critic_dim=0,
            terms=(0, 0, 0),
            max_steps=4,
            wide=False,
        )
        builder = WindowBuilder(grid, ["a"], [3])
        builder.add(legacy)
        builder.add(with_gen)
        with self.assertRaisesRegex(ValueError, "parameter_generation"):
            builder.finish()
