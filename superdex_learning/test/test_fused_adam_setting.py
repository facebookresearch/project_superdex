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

"""The runner config's ``fused_adam``: true (the default) steps Adam with torch's fused kernel,
false steps torch's default Adam, and a resume keeps the run's kernel whichever one wrote the
checkpoint."""

import itertools
import unittest
from typing import Any

import numpy as np
import torch
from superdex.learning import trainer
from superdex.learning.common.run import EnvSpec
from superdex.learning.ppo.ppo import Ppo


def make_ppo(**settings: Any) -> Ppo:
    """A PPO on 8-unit MLPs, with the runner config's `settings` over its defaults."""
    values = {"actor.hidden_dims": [8], "critic.hidden_dims": [8], **settings}
    spec = EnvSpec([("x", 3)], [("a", 1)], [])
    return Ppo(spec, trainer.ppo_config(values), np.ones(1), 2)


def step(optimizer: torch.optim.Optimizer) -> None:
    """One optimizer step on random gradients."""
    for group in optimizer.param_groups:
        for p in group["params"]:
            p.grad = torch.randn_like(p)
    optimizer.step()


class FusedAdamSettingTest(unittest.TestCase):
    def test_the_setting_picks_the_kernel_and_a_non_finite_gradient_still_skips(
        self,
    ) -> None:
        for settings, fused in (
            ({}, True),
            ({"fused_adam": True}, True),
            ({"fused_adam": False}, False),
        ):
            with self.subTest(settings=settings):
                alg = make_ppo(**settings).alg
                (group,) = alg.optimizer.param_groups
                self.assertEqual(bool(group["fused"]), fused)
                for p in group["params"]:
                    p.grad = torch.full_like(p, float("nan"))
                alg.optimizer.step()
                self.assertEqual(alg.skipped_steps, 1)

    def test_a_resume_keeps_the_runs_kernel(self) -> None:
        for saved, resumed in itertools.product((True, False), repeat=2):
            with self.subTest(saved=saved, resumed=resumed):
                writer = make_ppo(fused_adam=saved)
                reader = make_ppo(fused_adam=resumed)
                for _ in range(3):
                    step(writer.alg.optimizer)
                reader.load_state_dict(writer.state_dict())
                optimizer = reader.alg.optimizer
                self.assertEqual(bool(optimizer.param_groups[0]["fused"]), resumed)
                step(optimizer)
                param = optimizer.param_groups[0]["params"][0]
                self.assertEqual(int(optimizer.state[param]["step"]), 4)
