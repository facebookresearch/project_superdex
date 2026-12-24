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

import json
import os
import tempfile
import unittest

import numpy as np
import superdex.lab as sdl

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("Requires optional PyTorch dependency") from error

from superdex.lab import lab_schema
from superdex.lab.artifacts import export_mlp
from superdex.lab.artifacts.export_mlp import dense, group, write_policy
from superdex.lab.rollout.grid import EVAL_FIRST
from superdex.lab.rollout.torch_export import (
    _validate_obs_clip,
    build_mlp_policy,
    extract_mlp_layers,
)
from torch import nn


class TorchExportTest(unittest.TestCase):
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

    def test_eval_first_constant(self) -> None:
        self.assertEqual(EVAL_FIRST, 1 << 60)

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
            obs_clip=10.0,
            action_scale=[0.5, 0.5],
            action_offset=[-0.1, 0.1],
            squash="tanh",
        )
        self.assertIsNotNone(policy)
        for bad_clip in (
            -1.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            1e40,
            1e-50,
            10**400,
        ):
            with self.subTest(bad_clip=bad_clip):
                with self.assertRaisesRegex(ValueError, "obs_clip"):
                    build_mlp_policy(
                        good,
                        [("obs", 4)],
                        [("act", 2)],
                        obs_mean=[0.0] * 4,
                        obs_std=[1.0] * 4,
                        obs_clip=bad_clip,
                    )
        for bad_type in (
            True,
            False,
            np.bool_(True),
            "2.0",
            b"2.0",
            bytearray(b"2.0"),
            torch.tensor(2.0),
            np.array([2.0]),
            10**400,
        ):
            with self.subTest(bad_type=bad_type):
                with self.assertRaisesRegex(ValueError, "obs_clip"):
                    _validate_obs_clip(bad_type)

    def test_export_mlp_obs_clip_validation(self) -> None:
        g_pos = group(4, obs_mean=[0.0] * 4, obs_std=[1.0] * 4, obs_clip=5.0)
        self.assertEqual(g_pos["obsNorm"]["clip"], 5.0)
        g_zero = group(4, obs_mean=[0.0] * 4, obs_std=[1.0] * 4, obs_clip=0.0)
        self.assertNotIn("clip", g_zero["obsNorm"])
        bad_clips = (
            -1.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            1e40,
            1e-50,
            10**400,
            bytearray(b"2.0"),
        )
        for bad_clip in bad_clips:
            with self.subTest(bad_clip=bad_clip):
                with self.assertRaisesRegex(ValueError, "obs_clip"):
                    group(4, obs_mean=[0.0] * 4, obs_std=[1.0] * 4, obs_clip=bad_clip)
        for bad_value in (
            np.bool_(True),
            np.bool_(False),
            bytearray(b"2.0"),
            10**400,
        ):
            with self.subTest(bad_value=bad_value):
                with self.assertRaisesRegex(ValueError, "obs_clip"):
                    lab_schema.validate_obs_clip(bad_value)
                with self.assertRaisesRegex(ValueError, "obs_clip"):
                    export_mlp.validate_obs_clip(bad_value)

        layers = [
            dense(np.zeros((2, 4), dtype=np.float32), np.zeros(2, dtype=np.float32))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p_pos = os.path.join(tmp, "pos.superdex_policy")
            write_policy(
                p_pos,
                [{"name": "obs", "width": 4}],
                [{"name": "act", "width": 2}],
                layers,
                obs_mean=[0.0] * 4,
                obs_std=[1.0] * 4,
                obs_clip=10.0,
            )
            with open(p_pos, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["obsNorm"]["clip"], 10.0)

            p_zero = os.path.join(tmp, "zero.superdex_policy")
            write_policy(
                p_zero,
                [{"name": "obs", "width": 4}],
                [{"name": "act", "width": 2}],
                layers,
                obs_mean=[0.0] * 4,
                obs_std=[1.0] * 4,
                obs_clip=0.0,
            )
            with open(p_zero, encoding="utf-8") as f:
                self.assertNotIn("clip", json.load(f)["obsNorm"])

            for bad_clip in bad_clips:
                with self.subTest(bad_clip=bad_clip):
                    with self.assertRaisesRegex(ValueError, "obs_clip"):
                        write_policy(
                            os.path.join(tmp, "bad.superdex_policy"),
                            [{"name": "obs", "width": 4}],
                            [{"name": "act", "width": 2}],
                            layers,
                            obs_mean=[0.0] * 4,
                            obs_std=[1.0] * 4,
                            obs_clip=bad_clip,
                        )
