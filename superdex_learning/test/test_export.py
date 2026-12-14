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
from superdex.lab.rollout.grid import EVAL_FIRST
from superdex.learning.common.run import EVAL_FIRST as RUN_EVAL_FIRST
from superdex.learning.dagger.dagger_ppo import ExpertStd


class LearningExportTest(unittest.TestCase):
    def test_eval_first_is_shared(self) -> None:
        self.assertEqual(EVAL_FIRST, 1 << 60)
        self.assertEqual(RUN_EVAL_FIRST, EVAL_FIRST)

    def test_expert_std_validates_obs_norm_clip(self) -> None:
        base = {
            "inputs": [{"name": "obs", "width": 2}],
            "outputs": [{"name": "act", "width": 1}],
            "layers": [
                {
                    "weight": [[1.0, 0.0], [0.0, 1.0]],
                    "bias": [0.0, 0.0],
                    "activation": "identity",
                }
            ],
            "std": {"kind": "clampedStd", "min": 0.1, "max": 10.0},
        }
        with tempfile.TemporaryDirectory() as tmp:
            ok_path = os.path.join(tmp, "ok.superdex_policy")
            with open(ok_path, "w", encoding="utf-8") as f:
                json.dump({**base, "obsNorm": {"clip": 2.0}}, f)
            expert = ExpertStd(ok_path, [("obs", 2)])
            # obs=[0.0, 5.0] -> clipped to [0.0, 2.0] -> std channel reads 2.0.
            np.testing.assert_allclose(expert(np.array([[0.0, 5.0]])), [[2.0]])

            for bad_clip in (None, True, False, -1.0, 1e40, 1e-50, "2.0"):
                with self.subTest(bad_clip=bad_clip):
                    bad_path = os.path.join(tmp, "bad.superdex_policy")
                    with open(bad_path, "w", encoding="utf-8") as f:
                        json.dump({**base, "obsNorm": {"clip": bad_clip}}, f)
                    with self.assertRaises(ValueError):
                        ExpertStd(bad_path, [("obs", 2)])

            for raw_json_clip in ("NaN", "Infinity", "-Infinity"):
                with self.subTest(raw_json_clip=raw_json_clip):
                    bad_path = os.path.join(tmp, "bad_nonfinite.superdex_policy")
                    with open(bad_path, "w", encoding="utf-8") as f:
                        f.write(
                            json.dumps(base)[:-1]
                            + f', "obsNorm": {{"clip": {raw_json_clip}}}}}'
                        )
                    with self.assertRaises(ValueError):
                        ExpertStd(bad_path, [("obs", 2)])
