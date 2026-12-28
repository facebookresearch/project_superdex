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

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

import superdex.lab as sdl
import torch
from superdex.learning.common.policy_contract import (
    policy_contract_from_env_spec,
    PolicyContract,
)
from superdex.learning.common.records import Window
from superdex.learning.common.run import EnvSpec, Policy, RunConfig, Runner

from .test_trainer import asset

LAB = "tasks/wuji_reorient/wuji_reorient.superdex_lab"


class _ReplayAlg:
    """A policy contract, one weight and a rolling replay."""

    def __init__(self, spec: EnvSpec, *, window_size: int = 1) -> None:
        self.spec = spec
        self.window_size = window_size
        self.weight = torch.tensor([1.0, 2.0])
        self.replay_rows: list[int] = [10, 20]

    def policy(self, path: str, explore: bool) -> Policy:
        Path(path).write_text("{}", encoding="utf-8")
        return Policy(path)

    def learn(self, w: Window) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {"weight": self.weight.clone()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.weight = state["weight"].clone()

    def policy_contract(self) -> PolicyContract:
        return policy_contract_from_env_spec(self.spec, window_size=self.window_size)

    def save_replay(self, path: str, iteration: int) -> None:
        torch.save({"iter": iteration, "rows": list(self.replay_rows)}, path)

    def load_replay(self, path: str, iteration: int) -> bool:
        saved = torch.load(path, weights_only=True) if os.path.isfile(path) else {}
        if saved.get("iter") != iteration:
            return False
        self.replay_rows = list(saved["rows"])
        return True


class RunnerCheckpointTransactionTest(unittest.TestCase):
    def test_policy_contract_is_checked_before_a_restore(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            sdl.Collector(asset(LAB), 2, seed=0) as collector,
        ):
            spec = EnvSpec.of(collector)

            def runner(alg: _ReplayAlg) -> Runner:
                return Runner("cartpole", RunConfig(), collector, alg, 2, 2, tmp)

            src_alg = _ReplayAlg(spec)
            src_alg.weight = torch.tensor([7.0, 8.0])
            src_alg.replay_rows = list(range(15))
            ckpt = os.path.join(tmp, "model_3.pt")
            runner(src_alg).save(ckpt, 3)
            saved = torch.load(ckpt, weights_only=True)
            self.assertEqual(
                PolicyContract.from_dict(saved["infos"]["policy_contract"]),
                src_alg.policy_contract(),
            )

            null = copy.deepcopy(saved)
            null["infos"]["policy_contract"] = None
            bad_norm = copy.deepcopy(saved)
            bad_norm["infos"]["policy_contract"]["obs_normalization"] = "rms"
            for state, window_size, error in (
                (saved, 4, "PolicyContract mismatch"),
                (null, 1, "explicitly null"),
                (bad_norm, 1, "obs_normalization"),
            ):
                for eval_only in (False, True):
                    with self.subTest(error=error, eval_only=eval_only):
                        alg = _ReplayAlg(spec, window_size=window_size)
                        with self.assertRaisesRegex(ValueError, error):
                            runner(alg).load_saved(state, tmp, eval_only=eval_only)
                        torch.testing.assert_close(alg.weight, torch.tensor([1.0, 2.0]))
                        self.assertEqual(alg.replay_rows, [10, 20])

            # A checkpoint saved before contracts, or without infos, still loads.
            legacy = copy.deepcopy(saved)
            del legacy["infos"]["policy_contract"]
            for state in (legacy, {**legacy, "infos": None}, saved):
                alg = _ReplayAlg(spec)
                self.assertEqual(runner(alg).load_saved(state, eval_only=True), 3)
                torch.testing.assert_close(alg.weight, src_alg.weight)
                self.assertEqual(alg.replay_rows, [10, 20])
            alg = _ReplayAlg(spec)
            self.assertEqual(runner(alg).load_saved(saved, tmp), 3)
            self.assertEqual(alg.replay_rows, src_alg.replay_rows)
