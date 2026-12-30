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
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import superdex.lab as sdl
import torch
from superdex.learning.common.policy_contract import (
    policy_contract_from_env_spec,
    PolicyContract,
    ProvidesPolicyContract,
)
from superdex.learning.common.records import Window
from superdex.learning.common.run import (
    ChecksObsNormalization,
    EnvSpec,
    ImageSpec,
    Policy,
    RunConfig,
    Runner,
)
from superdex.learning.dagger.dagger_ppo import DaggerPpo, DaggerPpoConfig
from superdex.learning.ppo.ppo import default_config, ObsNormalizationMismatchError, Ppo
from torch import nn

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

    def test_ppo_actor_only_loads_actor_and_shared_encoder_leaving_critic_fresh(
        self,
    ) -> None:
        spec = EnvSpec([("obs", 4)], [("act", 2)], [])
        cfg = default_config()
        cfg["actor"]["hidden_dims"] = cfg["critic"]["hidden_dims"] = [8]
        cfg["actor"]["obs_normalization"] = True
        cfg["critic"]["obs_normalization"] = False

        torch.manual_seed(10)
        teacher = Ppo(spec, cfg, np.ones(2), num_envs=2)
        teacher.alg._raw_actor.shared_enc = teacher.alg._raw_critic.shared_enc = (
            nn.Linear(4, 4)
        )
        teacher_state = teacher.state_dict()

        # Give the student its own critic norm and fresh weights.
        student_cfg = copy.deepcopy(cfg)
        student_cfg["critic"]["obs_normalization"] = True
        torch.manual_seed(99)
        student = Ppo(spec, student_cfg, np.ones(2), num_envs=2)
        critic = student.alg._raw_critic
        critic_head_before = copy.deepcopy(critic.state_dict())
        student.alg._raw_actor.shared_enc = critic.shared_enc = nn.Linear(4, 4)

        student.load_actor_weights(
            {"actor_state_dict": teacher_state["actor_state_dict"]}
        )

        torch.testing.assert_close(
            student.alg._raw_actor.state_dict(), teacher_state["actor_state_dict"]
        )
        self.assertIs(student.alg._raw_actor.shared_enc, critic.shared_enc)
        after = critic.state_dict()
        torch.testing.assert_close(
            {key: after[key] for key in critic_head_before},
            critic_head_before,
            rtol=0,
            atol=0,
        )

        # Check the built contract fields and frame history.
        self.assertIsInstance(teacher, ChecksObsNormalization)
        contract = teacher.policy_contract()
        self.assertEqual(contract.obs_keys, ("obs",))
        self.assertEqual(contract.obs_widths, (4,))
        self.assertEqual(contract.action_dim, 2)
        self.assertEqual(contract.obs_normalization, "actor:empirical,critic:none")
        # PPO reads no recorded feature, so recording one more keeps old checkpoints valid.
        recorded = Ppo(replace(spec, record=[("diag", 3)]), cfg, np.ones(2), num_envs=2)
        contract.validate_compatible(recorded.policy_contract())
        hist_spec = EnvSpec(
            [("obs", 4)], [("act", 2)], [], images=[ImageSpec("cam", "c0", 16, 16, 4)]
        )
        hist_ppo = Ppo(hist_spec, cfg, np.ones(2), num_envs=2)
        hist_contract = hist_ppo.policy_contract()
        self.assertEqual(
            (hist_contract.window_size, hist_contract.temporal_horizon), (4, 4)
        )

    @staticmethod
    def _fill_module(module: nn.Module, param_val: float, buf_val: float) -> None:
        with torch.no_grad():
            for p in module.parameters():
                p.fill_(param_val)
            for b in module.buffers():
                if b.is_floating_point():
                    b.fill_(buf_val)

    def test_ppo_load_weights_rolls_back_on_failure(self) -> None:
        spec = EnvSpec([("obs", 4)], [("act", 2)], [])
        cfg = default_config()
        cfg["actor"]["hidden_dims"] = cfg["critic"]["hidden_dims"] = [8]
        cfg["actor"]["obs_normalization"] = cfg["critic"]["obs_normalization"] = True

        torch.manual_seed(10)
        teacher = Ppo(spec, cfg, np.ones(2), num_envs=2)
        self._fill_module(teacher.alg._raw_actor, 0.25, 1.5)
        self._fill_module(teacher.alg._raw_critic, 0.75, 2.5)
        teacher_state = teacher.state_dict()

        torch.manual_seed(99)
        student = Ppo(spec, cfg, np.ones(2), num_envs=2)
        self._fill_module(student.alg._raw_actor, -0.4, -1.2)
        self._fill_module(student.alg._raw_critic, -0.8, -2.2)
        actor_before = copy.deepcopy(student.alg._raw_actor.state_dict())
        critic_before = copy.deepcopy(student.alg._raw_critic.state_dict())

        bad_critic = dict(teacher_state["critic_state_dict"])
        bad_critic[next(reversed(bad_critic))] = torch.zeros(999)
        with self.assertRaises(RuntimeError):
            student.load_weights({**teacher_state, "critic_state_dict": bad_critic})
        torch.testing.assert_close(
            student.alg._raw_actor.state_dict(), actor_before, atol=0, rtol=0
        )
        torch.testing.assert_close(
            student.alg._raw_critic.state_dict(), critic_before, atol=0, rtol=0
        )

        # Actor-only failure (shape error or mid-load mutation) rolls back actor.
        bad_actor = dict(teacher_state["actor_state_dict"])
        bad_actor[next(reversed(bad_actor))] = torch.zeros(999)
        with self.assertRaises(RuntimeError):
            student.load_actor_weights({"actor_state_dict": bad_actor})
        torch.testing.assert_close(
            student.alg._raw_actor.state_dict(), actor_before, atol=0, rtol=0
        )

        def _fail_mid_load(*_a: Any, **_kw: Any) -> bool:
            with torch.no_grad():
                next(student.alg._raw_actor.parameters()).add_(10.0)
            raise RuntimeError("simulated mid-load failure")

        with mock.patch.object(student.alg, "load", side_effect=_fail_mid_load):
            with self.assertRaisesRegex(RuntimeError, "simulated mid-load failure"):
                student.load_actor_weights(teacher_state)
        torch.testing.assert_close(
            student.alg._raw_actor.state_dict(), actor_before, atol=0, rtol=0
        )

    def test_dagger_ppo_policy_contract_and_obs_normalization_delegation(self) -> None:
        cfg = default_config()
        cfg["actor"]["hidden_dims"] = cfg["critic"]["hidden_dims"] = [8]
        cfg["actor"]["obs_normalization"] = True
        cfg["critic"]["obs_normalization"] = False
        spec = EnvSpec([("qpos", 2), ("qvel", 2)], [("act", 2)], [])
        reordered = replace(spec, observation=[("qvel", 2), ("qpos", 2)])

        with (
            tempfile.TemporaryDirectory() as tmp,
            sdl.Collector(asset(LAB), 2, seed=0) as collector,
        ):
            teacher_path = str(Path(tmp) / "teacher.json")
            Path(teacher_path).write_text(
                json.dumps({"type": "blockLift", "params": {}}), encoding="utf-8"
            )

            def make_dagger(
                s: EnvSpec,
                agent_cfg: dict[str, Any] = cfg,
                ppo_class: type[Ppo] = Ppo,
            ) -> DaggerPpo:
                return DaggerPpo(
                    s,
                    DaggerPpoConfig(teacher_path),
                    copy.deepcopy(agent_cfg),
                    np.array([1.0, 2.0]),
                    num_envs=2,
                    ppo_class=ppo_class,
                )

            class _CustomPpo(Ppo):
                def policy_contract(self) -> PolicyContract:
                    return replace(super().policy_contract(), action_squash="tanh")

            src = make_dagger(spec)
            self.assertIsInstance(src, ProvidesPolicyContract)
            self.assertIsInstance(src, ChecksObsNormalization)
            self.assertEqual(src.policy_contract(), src.ppo.policy_contract())

            custom = make_dagger(spec, ppo_class=_CustomPpo)
            self.assertEqual(custom.policy_contract(), custom.ppo.policy_contract())
            self.assertEqual(custom.policy_contract().action_squash, "tanh")

            ckpt = os.path.join(tmp, "model_2.pt")
            Runner("dagger", RunConfig(), collector, src, 2, 2, tmp).save(ckpt, 2)
            saved = torch.load(ckpt, weights_only=True)
            self.assertEqual(
                PolicyContract.from_dict(saved["infos"]["policy_contract"]),
                src.policy_contract(),
            )

            # Equal-width reordered inputs share tensor shapes and must fail contract check.
            reordered_alg = make_dagger(reordered)
            before_reordered = copy.deepcopy(reordered_alg.alg._raw_actor.state_dict())
            with self.assertRaisesRegex(ValueError, "obs_keys"):
                Runner(
                    "dagger", RunConfig(), collector, reordered_alg, 2, 2, tmp
                ).load_saved(saved, tmp)
            torch.testing.assert_close(
                reordered_alg.alg._raw_actor.state_dict(),
                before_reordered,
                rtol=0,
                atol=0,
            )

            # Check obs norm mismatch via self.ppo.
            flipped_critic = copy.deepcopy(cfg)
            flipped_critic["critic"]["obs_normalization"] = True
            norm_alg = make_dagger(spec, agent_cfg=flipped_critic)
            norm_alg.check_obs_normalization(saved, "ckpt", actor_only=True)
            with self.assertRaisesRegex(
                ObsNormalizationMismatchError, "critic.obs_normalization"
            ):
                Runner(
                    "dagger", RunConfig(), collector, norm_alg, 2, 2, tmp
                ).load_saved(saved, tmp)
