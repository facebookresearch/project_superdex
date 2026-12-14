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

"""Smoke tests for ``superdex.lab.rollout`` (Grid, CurriculumTracker, Torch export)."""

from __future__ import annotations

import unittest

import numpy as np
import superdex.lab as sdl
from superdex.lab.rollout.curriculum import (
    CurriculumTracker,
    normalize_curriculum_globals,
)
from superdex.lab.rollout.grid import EVAL_FIRST, Grid, OUTCOME_NAMES, Piece
from superdex.lab.rollout.torch_export import build_mlp_policy, extract_mlp_layers
from torch import nn


class LabRolloutTest(unittest.TestCase):
    def test_grid_and_curriculum_work_without_superdex_learning(self) -> None:
        self.assertEqual(EVAL_FIRST, 1 << 60)
        self.assertIn(int(sdl.RUNNING), OUTCOME_NAMES)

        grid = Grid(2, 0, [("obs", 3)], envs=1, action_dim=2, terms=None)
        event = {
            "episode": 0,
            "t0": 0,
            "steps": 2,
            "outcome": int(sdl.RUNNING),
            "observation": np.zeros((3, 3), dtype=np.float32),
            "action": np.zeros((2, 2), dtype=np.float32),
            "reward": np.ones(2, dtype=np.float32),
            "transition_valid": np.ones(2, dtype=np.uint8),
            "advanced_seconds": 0.04,
            "policy_version": 0,
        }
        grid.add(event)
        grid.finish(2)
        self.assertEqual(len(grid.pieces), 1)
        self.assertIsInstance(grid.pieces[0], Piece)
        self.assertTrue(grid.taken.all())
        self.assertFalse(grid.has_nonfinite)

        self.assertEqual(
            normalize_curriculum_globals(("difficulty", "bonus"), ("difficulty",)),
            ("difficulty", ""),
        )
        self.assertTrue(callable(CurriculumTracker))

    def test_torch_policy_export(self) -> None:
        net = nn.Sequential(nn.Linear(3, 4), nn.ELU(), nn.Linear(4, 2))
        layers = extract_mlp_layers(net)
        self.assertEqual(len(layers), 2)
        policy = build_mlp_policy(
            net,
            inputs=[("obs", 3)],
            outputs=[("act", 2)],
            action_scale=(1.0, 1.0),
            action_offset=(0.0, 0.0),
        )
        self.assertIsInstance(policy, sdl.MlpPolicy)
