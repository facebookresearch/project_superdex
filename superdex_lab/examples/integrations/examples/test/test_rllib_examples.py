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

"""End-to-end smoke tests for the RLlib 2.55 Reach PPO example."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch
from examples.integrations.examples.rllib_reach_ppo import (
    build_rllib_reach_ppo_config,
    main as rllib_main,
    run_rllib_reach_ppo,
)
from examples.integrations.labs import lab_path
from examples.integrations.rllib import (
    load_rllib_rl_module,
    NATIVE_CHECKPOINT_METADATA,
    NATIVE_POLICY_FILENAME,
    RLLIB_RL_MODULE_SUBPATH,
)
from ray.rllib.connectors.env_to_module import EnvToModulePipeline, MeanStdFilter
from ray.rllib.core import COMPONENT_ENV_TO_MODULE_CONNECTOR, DEFAULT_MODULE_ID


class RllibReachExampleTest(unittest.TestCase):
    def test_rllib_reach_ppo_single_runner_example(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_root = Path(tmp) / "ckpts"
            history = run_rllib_reach_ppo(
                iterations=3,
                num_runners=1,
                num_envs_per_runner=4,
                rollout_fragment_length=24,
                workers_per_runner=2,
                hidden_dims=(32, 32),
                num_epochs=2,
                minibatch_size=48,
                eval_every=3,
                eval_episodes=2,
                seed=5,
                checkpoint_dir=ckpt_root,
                checkpoint_every=3,
            )
            self.assertEqual(len(history), 3)
            self.assertEqual(history[-1]["total_decisions"], 3 * 4 * 24)
            for row in history:
                self.assertGreater(row["iter_dec_per_s"], 0.0)
                self.assertTrue(math.isfinite(row["total_loss"]))
            self.assertIn("eval/mean_return", history[-1])
            self.assertIn("eval/success_rate", history[-1])
            self.assertTrue(math.isfinite(history[-1]["eval/mean_return"]))

            ckpt_dir = ckpt_root / "checkpoint_000003"
            self.assertTrue(
                ckpt_dir.joinpath(*RLLIB_RL_MODULE_SUBPATH, DEFAULT_MODULE_ID).is_dir()
            )
            self.assertTrue((ckpt_dir / NATIVE_POLICY_FILENAME).is_file())
            meta = json.loads(
                (ckpt_dir / NATIVE_CHECKPOINT_METADATA).read_text(encoding="utf-8")
            )
            self.assertEqual(meta["runner_kind"], "native_collector")
            self.assertEqual(meta["metadata"]["iteration"], 3)
            restored = load_rllib_rl_module(ckpt_dir)
            self.assertIsNotNone(restored)

        rllib_main(
            [
                "--iterations",
                "1",
                "--num-runners",
                "1",
                "--num-envs-per-runner",
                "2",
                "--rollout-fragment-length",
                "16",
                "--workers-per-runner",
                "1",
                "--hidden-dims",
                "16",
                "--num-epochs",
                "1",
                "--minibatch-size",
                "16",
                "--eval-every",
                "1",
                "--eval-episodes",
                "1",
            ]
        )

    def test_rllib_reach_ppo_multi_runner_example(self) -> None:
        history = run_rllib_reach_ppo(
            iterations=2,
            num_runners=2,
            num_envs_per_runner=2,
            rollout_fragment_length=24,
            workers_per_runner=1,
            hidden_dims=(32, 32),
            num_epochs=2,
            minibatch_size=48,
            eval_every=2,
            eval_episodes=2,
            seed=9,
        )
        self.assertEqual(len(history), 2)
        self.assertEqual(history[-1]["total_decisions"], 2 * 2 * 2 * 24)
        for row in history:
            self.assertGreater(row["iter_dec_per_s"], 0.0)
            self.assertTrue(math.isfinite(row["total_loss"]))
        self.assertIn("eval/mean_return", history[-1])
        self.assertIn("eval/success_rate", history[-1])
        self.assertTrue(math.isfinite(history[-1]["eval/mean_return"]))

    def test_rllib_reach_ppo_obs_norm_single_and_multi_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_root = Path(tmp) / "obs_norm_ckpts"
            rllib_main(
                [
                    "--iterations",
                    "2",
                    "--num-runners",
                    "1",
                    "--num-envs-per-runner",
                    "2",
                    "--rollout-fragment-length",
                    "16",
                    "--workers-per-runner",
                    "1",
                    "--hidden-dims",
                    "16",
                    "--num-epochs",
                    "1",
                    "--minibatch-size",
                    "16",
                    "--eval-every",
                    "2",
                    "--eval-episodes",
                    "1",
                    "--obs-norm",
                    "--obs-clip",
                    "8.0",
                    "--checkpoint-dir",
                    str(ckpt_root),
                ]
            )
            ckpt_dir = ckpt_root / "checkpoint_000002"
            policy_json = json.loads(
                (ckpt_dir / NATIVE_POLICY_FILENAME).read_text(encoding="utf-8")
            )
            self.assertEqual(policy_json["obsNorm"]["clip"], 8.0)

            multi_ckpt_root = Path(tmp) / "obs_norm_multi_ckpts"
            history = run_rllib_reach_ppo(
                iterations=2,
                num_runners=2,
                num_envs_per_runner=2,
                rollout_fragment_length=16,
                workers_per_runner=1,
                hidden_dims=(16, 16),
                num_epochs=1,
                minibatch_size=32,
                eval_every=2,
                eval_episodes=2,
                obs_norm=True,
                obs_clip=10.0,
                seed=11,
                checkpoint_dir=multi_ckpt_root,
                checkpoint_every=2,
            )
            self.assertEqual(len(history), 2)
            for row in history:
                self.assertTrue(math.isfinite(row["total_loss"]))
            self.assertTrue(math.isfinite(history[-1]["eval/mean_return"]))

            multi_ckpt = multi_ckpt_root / "checkpoint_000002"
            multi_meta = json.loads(
                (multi_ckpt / NATIVE_CHECKPOINT_METADATA).read_text(encoding="utf-8")
            )
            self.assertTrue(multi_meta["obs_norm"])
            self.assertTrue(multi_meta["connectors_saved"])
            e2m_dir = multi_ckpt / "env_runner" / COMPONENT_ENV_TO_MODULE_CONNECTOR
            self.assertTrue(e2m_dir.is_dir())
            restored_e2m = EnvToModulePipeline.from_checkpoint(e2m_dir)
            restored_flts = [
                c for c in restored_e2m.connectors if isinstance(c, MeanStdFilter)
            ]
            self.assertEqual(len(restored_flts), 1)
            assert restored_flts[0]._filters is not None
            rs = restored_flts[0]._filters[None].running_stats
            self.assertGreaterEqual(rs.n, 2 * 2 * 16 * 2)
            multi_policy = json.loads(
                (multi_ckpt / NATIVE_POLICY_FILENAME).read_text(encoding="utf-8")
            )
            self.assertEqual(multi_policy["obsNorm"]["clip"], 10.0)

    def test_cuda_learner_respects_requested_device_index(self) -> None:
        cfg_gpu1 = build_rllib_reach_ppo_config(
            lab_path("reach_fr3_2f85"),
            num_envs_per_runner=2,
            rollout_fragment_length=4,
            workers_per_runner=1,
            device="cuda:1",
        )
        learner_cls_1: Any = cfg_gpu1.learner_class
        self.assertIsNotNone(learner_cls_1)
        self.assertEqual(learner_cls_1._target_device, torch.device("cuda:1"))
        cfg_gpu0 = build_rllib_reach_ppo_config(
            lab_path("reach_fr3_2f85"),
            num_envs_per_runner=2,
            rollout_fragment_length=4,
            workers_per_runner=1,
            device="cuda:0",
        )
        learner_cls_0: Any = cfg_gpu0.learner_class
        self.assertEqual(learner_cls_0._target_device, torch.device("cuda:0"))
        self.assertIsNot(learner_cls_1, learner_cls_0)
