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
import torch
from superdex.learning.common.export import build_mlp_policy, extract_mlp_layers
from superdex.learning.common.grid import EVAL_FIRST
from superdex.learning.common.run import EVAL_FIRST as RUN_EVAL_FIRST
from torch import nn


class CommonExportTest(unittest.TestCase):
    def test_eval_first_is_shared(self) -> None:
        self.assertEqual(EVAL_FIRST, 1 << 60)
        self.assertEqual(RUN_EVAL_FIRST, EVAL_FIRST)

    def test_extract_mlp_layers_supports_tanh_identity_and_unflatten(self) -> None:
        net = nn.Sequential(
            nn.Linear(4, 8),
            nn.Tanh(),
            nn.Identity(),
            nn.Linear(8, 6),
            nn.Unflatten(-1, (3, 2)),
        )
        layers = extract_mlp_layers(net, allow_unflatten_tail=True)
        self.assertEqual([act for _, _, act in layers], ["tanh", "identity"])
        self.assertEqual(layers[0][0].shape, (8, 4))
        self.assertEqual(layers[1][0].shape, (6, 8))
        # Returned weights are owned copies, never aliasing live parameters.
        self.assertFalse(np.shares_memory(layers[0][0], net[0].weight.detach().numpy()))

    def test_rejects_unsupported_modules_and_invalid_params(self) -> None:
        with self.assertRaisesRegex(TypeError, "superdex_policy"):
            extract_mlp_layers(
                nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 2))
            )
        with self.assertRaisesRegex(TypeError, "alpha=1.0"):
            extract_mlp_layers(
                nn.Sequential(nn.Linear(4, 8), nn.ELU(alpha=0.5), nn.Linear(8, 2))
            )
        with self.assertRaisesRegex(TypeError, "final MLP layer"):
            extract_mlp_layers(nn.Sequential(nn.Linear(4, 2), nn.Tanh()))

        bad = nn.Sequential(nn.Linear(4, 2))
        with torch.no_grad():
            bad[0].weight[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            extract_mlp_layers(bad)

        good = nn.Sequential(nn.Linear(4, 2))
        with self.assertRaisesRegex(ValueError, "obs_std"):
            build_mlp_policy(
                good,
                [("obs", 4)],
                [("act", 2)],
                obs_mean=[0.0] * 4,
                obs_std=[1.0, 0.0, 1.0, 1.0],
            )
        policy = build_mlp_policy(
            good,
            [("obs", 4)],
            [("act", 2)],
            obs_mean=[0.0] * 4,
            obs_std=[1.0] * 4,
            action_scale=[0.5, 0.5],
            action_offset=[-0.1, 0.1],
            squash="tanh",
        )
        self.assertIsNotNone(policy)
