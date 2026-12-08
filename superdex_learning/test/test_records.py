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
from superdex.lab import (
    DRIVER_EXPERT,
    DRIVER_POLICY,
    DRIVER_SCRIPTED,
    FAILURE,
    NONFINITE,
    SUCCESS,
    TIME_LIMIT,
)
from superdex.learning.common.records import Window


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
