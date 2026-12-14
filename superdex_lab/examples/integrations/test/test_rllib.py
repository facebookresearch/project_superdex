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

"""Single-runner, config-guard, custom-exporter, and multi-runner tests for NativeSingleAgentEnvRunner."""

from __future__ import annotations

import json
import math
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import gymnasium as gym
import numpy as np
import superdex_lab_py
import torch
from examples.integrations.labs import lab_path
from examples.integrations.obs_norm import (
    filter_outlier_rows,
    filter_outlier_slices,
    slices_moments,
)
from examples.integrations.rllib import (
    _reset_mean_std_filter_deltas,
    _score_pieces_closed_form,
    _snapshot_mean_std_filter,
    _update_mean_std_filter_batch,
    _update_mean_std_filter_slices,
    assert_single_policy_version,
    build_driver_connectors,
    build_native_ppo_config,
    export_rllib_ppo_module,
    extract_obs_norm_delta,
    FixBootstrapTerminateds,
    load_rllib_env_to_module,
    load_rllib_rl_module,
    merge_env_to_module_states,
    merge_obs_norm_deltas,
    NATIVE_CHECKPOINT_METADATA,
    NATIVE_POLICY_FILENAME,
    native_spaces_for_lab,
    NativePPOTorchLearner,
    NativeSingleAgentEnvRunner,
    pack_episodes_flat,
    RLLIB_RL_MODULE_SUBPATH,
    save_rllib_checkpoint,
    spec_for_lab,
    unpack_episodes_flat,
    write_rllib_ppo_policy,
)
from examples.integrations.sampler import (
    EpisodePiece,
    NativePolicy,
    RolloutBatch,
    RolloutSampler,
)
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.connectors.env_to_module import EnvToModulePipeline, MeanStdFilter
from ray.rllib.connectors.module_to_env import ModuleToEnvPipeline
from ray.rllib.core import (
    COMPONENT_ENV_TO_MODULE_CONNECTOR,
    COMPONENT_MODULE_TO_ENV_CONNECTOR,
    COMPONENT_RL_MODULE,
    DEFAULT_MODULE_ID,
)
from ray.rllib.core.columns import Columns
from ray.rllib.env.single_agent_episode import SingleAgentEpisode
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.models.torch.torch_distributions import TorchDiagGaussian
from ray.rllib.utils.metrics import WEIGHTS_SEQ_NO


def reach_lab_path() -> str:
    return lab_path("reach_fr3_2f85")


def wuji_lab_path() -> str:
    return lab_path("wuji_reorient")


def _ppo_config(
    lab: str,
    *,
    num_env_runners: int,
    num_envs_per_env_runner: int,
    rollout_fragment_length: int,
    free_log_std: bool = True,
    normalize_actions: bool = False,
    vf_share_layers: bool = False,
    extra_env_config: dict[str, Any] | None = None,
) -> PPOConfig:
    train_batch_size = (
        max(1, num_env_runners) * num_envs_per_env_runner * rollout_fragment_length
    )
    cfg = build_native_ppo_config(
        lab,
        num_env_runners=num_env_runners,
        num_envs_per_runner=num_envs_per_env_runner,
        rollout_fragment_length=rollout_fragment_length,
        workers_per_runner=1,
        hidden_dims=(32, 32),
        vf_share_layers=vf_share_layers,
        minibatch_size=max(16, train_batch_size // 2),
        num_epochs=2,
        lr=3e-4,
        seed=17,
    )
    if normalize_actions or extra_env_config:
        env_cfg = dict(cfg.env_config or {})
        if extra_env_config:
            env_cfg.update(extra_env_config)
        cfg = cfg.environment(
            normalize_actions=normalize_actions,
            env_config=env_cfg,
        )
    if not free_log_std:
        cfg = cfg.rl_module(
            model_config={
                "fcnet_hiddens": [32, 32],
                "fcnet_activation": "tanh",
                "vf_share_layers": vf_share_layers,
                "free_log_std": False,
            }
        )
    return cfg


def _runner_worker_loop(
    lab: str,
    worker_index: int,
    num_envs: int,
    cmd_q: Any,
    res_q: Any,
) -> None:
    """Child process owning one isolated NativeSingleAgentEnvRunner + C++ Collector."""
    cfg = _ppo_config(
        lab,
        num_env_runners=0,
        num_envs_per_env_runner=num_envs,
        rollout_fragment_length=30,
    )
    runner = NativeSingleAgentEnvRunner(config=cfg, worker_index=worker_index)
    try:
        while True:
            cmd, payload = cmd_q.get()
            if cmd == "stop":
                res_q.put(("stopped", None))
                return
            if cmd == "set_state":
                runner.set_state(payload)
                res_q.put(("ok", None))
            elif cmd == "sample":
                eps = runner.sample(num_timesteps=int(payload))
                runner.get_metrics()
                res_q.put(("episodes", eps))
    finally:
        runner.stop()


class RllibNativeEnvRunnerTest(unittest.TestCase):
    def test_exporter_config_guards_and_disjoint_complete_episode_ids(self) -> None:
        lab = reach_lab_path()
        cfg = _ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_env_runner=2,
            rollout_fragment_length=4,
            free_log_std=True,
        )
        runner = NativeSingleAgentEnvRunner(config=cfg)
        try:
            # Second concurrent local runner in the same process must fail fast.
            with self.assertRaisesRegex(RuntimeError, "Only one live"):
                NativeSingleAgentEnvRunner(config=cfg)

            assert runner.module is not None
            assert runner._sampler is not None
            policy = export_rllib_ppo_module(
                runner.module, runner._sampler.spec, explore=True, version=5
            )
            batch = runner._sampler.sample(policy, steps_per_stream=4)
            tr = batch.as_transitions()
            assert tr.policy_mean is not None
            with torch.no_grad():
                out = runner.module.forward_inference(
                    {Columns.OBS: torch.as_tensor(tr.obs)}
                )
                logits = out[Columns.ACTION_DIST_INPUTS]
                expected_mean = logits[:, : runner._sampler.spec.action_dim].numpy()
            np.testing.assert_allclose(
                tr.policy_mean, expected_mean, atol=1e-5, rtol=1e-5
            )

            # Random and eval runs must not attach ACTION_LOGP.
            rand_eps = runner.sample(
                num_timesteps=8, random_actions=True, force_reset=True
            )
            for ep in rand_eps:
                self.assertNotIn(Columns.ACTION_LOGP, ep.extra_model_outputs)

            # Mixing num_episodes and num_timesteps must use distinct IDs;
            # explore=True episodes must attach ACTION_LOGP.
            comp_eps = runner.sample(num_episodes=2, explore=True)
            self.assertEqual(len(comp_eps), 2)
            for ep in comp_eps:
                self.assertIn(Columns.ACTION_LOGP, ep.extra_model_outputs)
            step_eps = runner.sample(num_timesteps=120, explore=True)
            self.assertTrue(
                {e.id_ for e in comp_eps}.isdisjoint({e.id_ for e in step_eps})
            )

            eval_eps = runner.sample(num_episodes=1, explore=False)
            for ep in eval_eps:
                self.assertNotIn(Columns.ACTION_LOGP, ep.extra_model_outputs)
            self.assertTrue(
                {e.id_ for e in eval_eps}.isdisjoint({e.id_ for e in comp_eps})
            )

            # get_metrics() must clear the done-episode buffer.
            self.assertGreater(len(runner._done_episodes_for_metrics), 0)
            runner.get_metrics()
            self.assertEqual(len(runner._done_episodes_for_metrics), 0)

            # Check NONFINITE edge cases: partial eval skips bad pieces;
            # all-bad eval or train raises RuntimeError instead of returning [].
            obs_dim = runner._sampler.spec.observation_dim
            act_dim = runner._sampler.spec.action_dim
            good_eval_piece = EpisodePiece(
                stream=-1,
                episode=999_998,
                t0=0,
                steps=2,
                policy_version=0,
                window=0,
                outcome=superdex_lab_py.TIME_LIMIT,
                failure="",
                non_finite="",
                observation=np.zeros((3, obs_dim), dtype=np.float32),
                critic=np.zeros((3, 0), dtype=np.float32),
                action=np.zeros((2, act_dim), dtype=np.float32),
                policy_mean=np.zeros((2, act_dim), dtype=np.float32),
                driver=np.full(2, superdex_lab_py.DRIVER_POLICY, dtype=np.uint8),
                valid=np.ones(2, dtype=bool),
                reward=np.ones(2, dtype=np.float32),
                advanced_seconds=0.04,
                _raw_event={},
            )
            bad_eval_piece = EpisodePiece(
                stream=-1,
                episode=999_999,
                t0=0,
                steps=1,
                policy_version=0,
                window=0,
                outcome=superdex_lab_py.NONFINITE,
                failure="",
                non_finite="state",
                observation=np.zeros((2, obs_dim), dtype=np.float32),
                critic=np.zeros((2, 0), dtype=np.float32),
                action=np.zeros((1, act_dim), dtype=np.float32),
                policy_mean=np.zeros((1, act_dim), dtype=np.float32),
                driver=np.array([superdex_lab_py.DRIVER_POLICY], dtype=np.uint8),
                valid=np.array([False], dtype=bool),
                reward=np.zeros((1,), dtype=np.float32),
                advanced_seconds=0.02,
                _raw_event={},
            )
            with mock.patch.object(
                runner._sampler,
                "evaluate",
                return_value=(good_eval_piece, bad_eval_piece),
            ):
                partial_eval = runner.sample(num_episodes=2, explore=False)
            self.assertEqual(len(partial_eval), 1)
            self.assertEqual(len(partial_eval[0]), 2)
            self.assertEqual(runner._nonfinite_eval_episodes_skipped, 1)
            runner.get_metrics()

            with mock.patch.object(
                runner._sampler, "evaluate", return_value=(bad_eval_piece,)
            ):
                with self.assertRaisesRegex(RuntimeError, "0 valid episodes"):
                    runner.sample(num_episodes=1, explore=False)

            all_bad_batch = RolloutBatch(
                pieces=(bad_eval_piece,),
                num_streams=2,
                first_episode=0,
                policy_version=0,
                window=0,
                decisions=1,
                ragged=False,
                advanced_seconds=0.02,
                allocated_episode_highwater=1,
                obs_dim=obs_dim,
                action_dim=act_dim,
                critic_dim=0,
            )
            with mock.patch.object(
                runner._sampler, "sample", return_value=all_bad_batch
            ):
                with self.assertRaisesRegex(RuntimeError, "0 valid steps"):
                    runner.sample(num_timesteps=4, explore=True)
        finally:
            runner.stop()

        # Reject free_log_std=False early.
        bad_cfg = _ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_env_runner=1,
            rollout_fragment_length=4,
            free_log_std=False,
        )
        bad_runner = NativeSingleAgentEnvRunner(config=bad_cfg)
        try:
            assert bad_runner.module is not None
            assert bad_runner._sampler is not None
            with self.assertRaisesRegex(TypeError, "free_log_std"):
                export_rllib_ppo_module(bad_runner.module, bad_runner._sampler.spec)
        finally:
            bad_runner.stop()

        # Non-MeanStdFilter custom env_to_module, module_to_env, and lookback > 0 must fail fast.
        class _DummyConnector(ConnectorV2):
            def __call__(self, *, rl_module, batch, episodes, **kwargs):
                return batch

        conn_cfg = cfg.copy(copy_frozen=False).env_runners(
            env_to_module_connector=lambda env, spaces, device: _DummyConnector()
        )
        with self.assertRaisesRegex(ValueError, "env_to_module"):
            NativeSingleAgentEnvRunner(config=conn_cfg)

        m2e_cfg = cfg.copy(copy_frozen=False).env_runners(
            module_to_env_connector=lambda env, spaces, device: MeanStdFilter()
        )
        with self.assertRaisesRegex(ValueError, "module_to_env"):
            NativeSingleAgentEnvRunner(config=m2e_cfg)

        lb_cfg = cfg.copy(copy_frozen=False).env_runners(episode_lookback_horizon=1)
        with self.assertRaisesRegex(ValueError, "episode_lookback_horizon"):
            NativeSingleAgentEnvRunner(config=lb_cfg)

        # normalize_actions=True with a bounded Box action space must fail fast.
        obs_space, act_space = native_spaces_for_lab(lab)
        bounded_box = type(act_space)(
            low=-2.0, high=2.0, shape=act_space.shape, dtype=np.float32
        )
        norm_cfg = _ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_env_runner=1,
            rollout_fragment_length=4,
            normalize_actions=True,
        ).environment(observation_space=obs_space, action_space=bounded_box)
        with self.assertRaisesRegex(ValueError, "normalize_actions"):
            NativeSingleAgentEnvRunner(config=norm_cfg)

        # Reject custom policy_exporter hooks.
        hook_cfg = _ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_env_runner=1,
            rollout_fragment_length=4,
            extra_env_config={
                "policy_exporter": lambda m, s, e, v: export_rllib_ppo_module(
                    m, s, explore=e, version=v
                )
            },
        )
        with self.assertRaisesRegex(ValueError, "policy_exporter"):
            NativeSingleAgentEnvRunner(config=hook_cfg)

    def test_single_runner_episode_continuation_truncation_and_learner_update(
        self,
    ) -> None:
        lab = reach_lab_path()
        cfg = _ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_env_runner=2,
            rollout_fragment_length=30,
        )
        runner = NativeSingleAgentEnvRunner(config=cfg)
        try:
            learner = cfg.build_learner(spaces=runner.get_spaces())
            learner_state = learner.get_state(components=COMPONENT_RL_MODULE)
            runner.set_state(
                {
                    COMPONENT_RL_MODULE: learner_state[COMPONENT_RL_MODULE],
                    WEIGHTS_SEQ_NO: 1,
                }
            )

            eps1 = runner.sample(num_timesteps=60)
            runner.get_metrics()
            self.assertEqual(sum(len(e) for e in eps1), 60)
            self.assertEqual(len(eps1), 2)
            self.assertEqual(assert_single_policy_version(eps1, expected_version=1), 1)
            for ep in eps1:
                self.assertFalse(ep.is_done)
                self.assertEqual(ep.t_started, 0)
                self.assertEqual(len(ep), 30)
                self.assertIn(Columns.ACTION_LOGP, ep.extra_model_outputs)
            ids1 = {ep.id_: ep.get_observations(-1).copy() for ep in eps1}

            before_params = [
                p.detach().clone()
                for p in learner.module[DEFAULT_MODULE_ID].parameters()
            ]
            metrics1 = learner.update(episodes=eps1, num_epochs=2, minibatch_size=30)
            self.assertTrue(
                math.isfinite(float(metrics1[DEFAULT_MODULE_ID]["total_loss"]))
            )
            moved = any(
                not torch.allclose(b, p.detach())
                for b, p in zip(
                    before_params, learner.module[DEFAULT_MODULE_ID].parameters()
                )
            )
            self.assertTrue(moved)

            updated_state = learner.get_state(components=COMPONENT_RL_MODULE)
            runner.set_state(
                {
                    COMPONENT_RL_MODULE: updated_state[COMPONENT_RL_MODULE],
                    WEIGHTS_SEQ_NO: 2,
                }
            )
            eps2 = runner.sample(num_timesteps=60)
            runner.get_metrics()
            self.assertEqual(sum(len(e) for e in eps2), 60)
            self.assertEqual(assert_single_policy_version(eps2, expected_version=2), 2)
            continued = [e for e in eps2 if e.id_ in ids1]
            self.assertEqual(len(continued), 2)
            for ep in continued:
                self.assertEqual(ep.t_started, 30)
                self.assertTrue(ep.is_truncated)
                self.assertFalse(ep.is_terminated)
                np.testing.assert_array_equal(ep.get_observations(0), ids1[ep.id_])

            metrics2 = learner.update(episodes=eps2, num_epochs=2, minibatch_size=30)
            self.assertTrue(
                math.isfinite(float(metrics2[DEFAULT_MODULE_ID]["total_loss"]))
            )

            eval_eps = runner.sample(num_episodes=2, explore=False)
            self.assertEqual(len(eval_eps), 2)
            self.assertTrue(all(e.is_done for e in eval_eps))
        finally:
            runner.stop()

    def test_multi_runner_processes_offset_versions_and_learner_update(self) -> None:
        lab = reach_lab_path()
        ctx = multiprocessing.get_context("spawn")
        cfg = _ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_env_runner=2,
            rollout_fragment_length=30,
        )
        obs_space, act_space = native_spaces_for_lab(lab)
        learner = cfg.build_learner(
            spaces={
                DEFAULT_MODULE_ID: (obs_space, act_space),
            }
        )

        workers = []
        for idx in (1, 2):
            cmd_q = ctx.Queue()
            res_q = ctx.Queue()
            proc = ctx.Process(
                target=_runner_worker_loop, args=(lab, idx, 2, cmd_q, res_q)
            )
            proc.start()
            workers.append((proc, cmd_q, res_q))

        try:
            state_v1 = learner.get_state(components=COMPONENT_RL_MODULE)[
                COMPONENT_RL_MODULE
            ]
            workers[0][1].put(
                ("set_state", {COMPONENT_RL_MODULE: state_v1, WEIGHTS_SEQ_NO: 1})
            )
            self.assertEqual(workers[0][2].get(timeout=60), ("ok", None))

            for _, cmd_q, _ in workers:
                cmd_q.put(("sample", 60))
            _, eps_r1 = workers[0][2].get(timeout=60)
            _, eps_r2 = workers[1][2].get(timeout=60)

            self.assertTrue({e.id_ for e in eps_r1}.isdisjoint({e.id_ for e in eps_r2}))
            with self.assertRaisesRegex(ValueError, "mixes policy versions"):
                assert_single_policy_version(eps_r1 + eps_r2)

            for _, cmd_q, _ in workers:
                cmd_q.put(
                    ("set_state", {COMPONENT_RL_MODULE: state_v1, WEIGHTS_SEQ_NO: 2})
                )
            for _, _, res_q in workers:
                self.assertEqual(res_q.get(timeout=60), ("ok", None))

            for _, cmd_q, _ in workers:
                cmd_q.put(("sample", 60))
            _, eps_r1_w2 = workers[0][2].get(timeout=60)
            _, eps_r2_w2 = workers[1][2].get(timeout=60)
            combined = eps_r1_w2 + eps_r2_w2
            self.assertEqual(
                assert_single_policy_version(combined, expected_version=2), 2
            )
            self.assertTrue(any(e.is_truncated for e in combined))

            metrics = learner.update(episodes=combined, num_epochs=2, minibatch_size=40)
            self.assertTrue(
                math.isfinite(float(metrics[DEFAULT_MODULE_ID]["total_loss"]))
            )
        finally:
            for proc, cmd_q, res_q in workers:
                if proc.is_alive():
                    cmd_q.put(("stop", None))
                    try:
                        res_q.get(timeout=30)
                    except Exception:
                        proc.terminate()
                proc.join(timeout=30)
                self.assertEqual(proc.exitcode, 0)

        with RolloutSampler(lab, num_streams=1, workers=1, seed=0) as check:
            self.assertGreater(check.spec.observation_dim, 0)

    def test_closed_form_scoring_matches_ray_torch_diag_gaussian(self) -> None:
        rng = np.random.default_rng(17)
        act_dim = 6
        log_std = rng.uniform(-1.5, 0.5, size=(act_dim,)).astype(np.float32)
        pieces = []
        for ep in range(3):
            k = 4 + ep
            pieces.append(
                EpisodePiece(
                    stream=ep,
                    episode=ep,
                    t0=0,
                    steps=k,
                    policy_version=1,
                    window=0,
                    outcome=superdex_lab_py.RUNNING,
                    failure="",
                    non_finite="",
                    observation=np.zeros((k + 1, 3), dtype=np.float32),
                    critic=np.zeros((k + 1, 0), dtype=np.float32),
                    action=rng.standard_normal((k, act_dim)).astype(np.float32),
                    policy_mean=rng.standard_normal((k, act_dim)).astype(np.float32),
                    driver=np.full(k, superdex_lab_py.DRIVER_POLICY, dtype=np.uint8),
                    valid=np.ones(k, dtype=bool),
                    reward=np.zeros(k, dtype=np.float32),
                    advanced_seconds=0.02 * k,
                    _raw_event={},
                )
            )
        dist_inputs, logp = _score_pieces_closed_form(pieces, log_std)
        ray_dist = TorchDiagGaussian.from_logits(torch.as_tensor(dist_inputs))
        all_act = np.concatenate([p.action for p in pieces], axis=0)
        ray_logp = ray_dist.logp(torch.as_tensor(all_act)).numpy()
        np.testing.assert_allclose(logp, ray_logp, atol=1e-5, rtol=1e-5)

    def test_build_native_ppo_config_eval_guard_and_vf_share_layers(self) -> None:
        lab = reach_lab_path()
        with self.assertRaisesRegex(ValueError, "evaluation_num_env_runners >= 1"):
            build_native_ppo_config(
                lab,
                num_env_runners=0,
                num_envs_per_runner=2,
                rollout_fragment_length=4,
                workers_per_runner=1,
                evaluation_interval=1,
                evaluation_num_env_runners=0,
            )

        eval_cfg = build_native_ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_runner=2,
            rollout_fragment_length=4,
            workers_per_runner=1,
            track_curricula=True,
            auto_step_curricula=True,
            evaluation_interval=5,
        )
        self.assertEqual(eval_cfg.evaluation_num_env_runners, 1)
        self.assertEqual(eval_cfg.evaluation_interval, 5)
        self.assertTrue(eval_cfg.env_config["track_curricula"])
        self.assertTrue(eval_cfg.env_config["auto_step_curricula"])
        eval_runner_cfg = eval_cfg.get_evaluation_config_object()
        self.assertFalse(eval_runner_cfg.env_config["track_curricula"])
        self.assertFalse(eval_runner_cfg.env_config["auto_step_curricula"])
        self.assertEqual(eval_runner_cfg.env_config["lab_path"], lab)
        NativeSingleAgentEnvRunner._validate_config(eval_runner_cfg)

        # Shared encoder layers export and sample cleanly.
        shared_cfg = _ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_env_runner=2,
            rollout_fragment_length=4,
            vf_share_layers=True,
        )
        runner = NativeSingleAgentEnvRunner(config=shared_cfg)
        try:
            eps = runner.sample(num_timesteps=8)
            runner.get_metrics()
            self.assertEqual(sum(len(e) for e in eps), 8)
        finally:
            runner.stop()

    def test_checkpoint_and_superdex_policy_export_interop(self) -> None:
        lab = reach_lab_path()
        spec = spec_for_lab(lab)
        cfg = _ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_env_runner=2,
            rollout_fragment_length=4,
            vf_share_layers=True,
        )
        obs_space, act_space = native_spaces_for_lab(lab)
        learner = cfg.build_learner(spaces={DEFAULT_MODULE_ID: (obs_space, act_space)})
        module = learner.module[DEFAULT_MODULE_ID]

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "checkpoint_000001"
            save_rllib_checkpoint(
                learner,
                ckpt_dir,
                lab_path=lab,
                spec=spec,
                curriculum_state={"common_step_counter": 12, "curriculum": {}},
                metadata={"iteration": 1},
            )
            module_dir = ckpt_dir.joinpath(*RLLIB_RL_MODULE_SUBPATH, DEFAULT_MODULE_ID)
            self.assertTrue(module_dir.is_dir())
            policy_path = ckpt_dir / NATIVE_POLICY_FILENAME
            self.assertTrue(policy_path.is_file())
            meta = json.loads(
                (ckpt_dir / NATIVE_CHECKPOINT_METADATA).read_text(encoding="utf-8")
            )
            self.assertEqual(meta["runner_kind"], "native_collector")
            self.assertEqual(meta["superdex_policy"], NATIVE_POLICY_FILENAME)
            self.assertEqual(meta["curriculum_state"]["common_step_counter"], 12)
            self.assertEqual(meta["metadata"]["iteration"], 1)

            # Restored RLModule must match the saved outputs.
            restored = load_rllib_rl_module(ckpt_dir)
            sample_obs = torch.randn(5, spec.observation_dim, dtype=torch.float32)
            with torch.no_grad():
                orig_logits = module.forward_inference({Columns.OBS: sample_obs})[
                    Columns.ACTION_DIST_INPUTS
                ].numpy()
                restored_logits = restored.forward_inference({Columns.OBS: sample_obs})[
                    Columns.ACTION_DIST_INPUTS
                ].numpy()
            np.testing.assert_allclose(restored_logits, orig_logits, atol=1e-6)

            # Policy file must load in C++ and match the means.
            with RolloutSampler(lab, num_streams=2, workers=1, seed=3) as sampler:
                batch = sampler.sample(
                    NativePolicy(path=str(policy_path), version=1),
                    steps_per_stream=3,
                )
                tr = batch.as_transitions()
                assert tr.policy_mean is not None
                with torch.no_grad():
                    expected = module.forward_inference(
                        {Columns.OBS: torch.as_tensor(tr.obs)}
                    )[Columns.ACTION_DIST_INPUTS][:, : spec.action_dim].numpy()
                np.testing.assert_allclose(
                    tr.policy_mean, expected, atol=1e-5, rtol=1e-5
                )

            with self.assertRaisesRegex(ValueError, "provided together"):
                write_rllib_ppo_policy(
                    module,
                    spec,
                    Path(tmp) / "bad.superdex_policy",
                    obs_mean=np.zeros(spec.observation_dim, dtype=np.float64),
                )

    def test_curriculum_tracking_auto_step_and_state_roundtrip(self) -> None:
        lab = wuji_lab_path()

        # Config guards: auto_step_curricula requires track_curricula=True and single runner.
        bad_no_track = build_native_ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_runner=2,
            rollout_fragment_length=4,
            workers_per_runner=1,
            track_curricula=False,
            auto_step_curricula=True,
        )
        with self.assertRaisesRegex(ValueError, "track_curricula"):
            NativeSingleAgentEnvRunner(config=bad_no_track)

        for bad_num_env_runners, bad_num_runners in (
            (2, None),
            (1, None),
            (1, 1),
            (0, 2),
        ):
            with self.subTest(
                num_env_runners=bad_num_env_runners, num_runners=bad_num_runners
            ):
                with self.assertRaisesRegex(ValueError, "single runner"):
                    build_native_ppo_config(
                        lab,
                        num_env_runners=bad_num_env_runners,
                        num_runners=bad_num_runners,
                        num_envs_per_runner=2,
                        rollout_fragment_length=4,
                        workers_per_runner=1,
                        track_curricula=True,
                        auto_step_curricula=True,
                    )
        bad_multi = build_native_ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_runner=2,
            rollout_fragment_length=4,
            workers_per_runner=1,
            track_curricula=True,
            auto_step_curricula=True,
        ).env_runners(num_env_runners=2)
        with self.assertRaisesRegex(ValueError, "single runner"):
            NativeSingleAgentEnvRunner(config=bad_multi)

        # Single-runner auto-step advances wuji_reorient curricula.
        cfg = build_native_ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_runner=2,
            rollout_fragment_length=4,
            workers_per_runner=1,
            hidden_dims=(32, 32),
            track_curricula=True,
            auto_step_curricula=True,
        )
        runner = NativeSingleAgentEnvRunner(config=cfg)
        try:
            assert runner._sampler is not None
            self.assertGreater(len(runner._sampler.spec.curriculum_names), 0)
            eps = runner.sample(num_timesteps=8)
            runner.get_metrics()
            self.assertEqual(sum(len(e) for e in eps), 8)
            self.assertIsNotNone(runner.last_curriculum_sums)
            assert runner.last_curriculum_sums is not None
            self.assertEqual(
                runner.last_curriculum_sums.shape,
                (4, len(runner._sampler.spec.curriculum_names)),
            )
            self.assertEqual(runner.last_window_decisions, 8)
            self.assertTrue(runner.last_curriculum_metrics)
            state1 = runner.curriculum_state()
            self.assertEqual(state1["common_step_counter"], 4)

            # Stepping the same window twice must fail instead of double-counting.
            with self.assertRaisesRegex(RuntimeError, "already stepped"):
                runner.step_curricula()

            # A second window advances the clock and supports state round-trip.
            _ = runner.sample(num_timesteps=8)
            runner.get_metrics()
            self.assertEqual(runner.curriculum_state()["common_step_counter"], 8)

            # explore=False timestep sampling must NOT advance training curricula.
            _ = runner.sample(num_timesteps=8, explore=False)
            runner.get_metrics()
            self.assertEqual(runner.curriculum_state()["common_step_counter"], 8)

            # All-invalid aborted windows must NOT advance training curricula.
            obs_dim = runner._sampler.spec.observation_dim
            act_dim = runner._sampler.spec.action_dim
            bad_piece = EpisodePiece(
                stream=0,
                episode=999_999,
                t0=0,
                steps=1,
                policy_version=0,
                window=0,
                outcome=superdex_lab_py.NONFINITE,
                failure="",
                non_finite="state",
                observation=np.zeros((2, obs_dim), dtype=np.float32),
                critic=np.zeros((2, 0), dtype=np.float32),
                action=np.zeros((1, act_dim), dtype=np.float32),
                policy_mean=np.zeros((1, act_dim), dtype=np.float32),
                driver=np.array([superdex_lab_py.DRIVER_POLICY], dtype=np.uint8),
                valid=np.array([False], dtype=bool),
                reward=np.zeros((1,), dtype=np.float32),
                advanced_seconds=0.02,
                _raw_event={},
            )
            bad_batch = RolloutBatch(
                pieces=(bad_piece,),
                num_streams=2,
                first_episode=0,
                policy_version=0,
                window=0,
                decisions=1,
                ragged=False,
                advanced_seconds=0.02,
                allocated_episode_highwater=1,
                obs_dim=obs_dim,
                action_dim=act_dim,
                critic_dim=0,
                curriculum_sums=np.zeros(
                    (1, len(runner._sampler.spec.curriculum_names)), dtype=np.float64
                ),
            )
            with mock.patch.object(runner._sampler, "sample", return_value=bad_batch):
                with self.assertRaisesRegex(RuntimeError, "0 valid steps"):
                    runner.sample(num_timesteps=8, explore=True)
            self.assertEqual(runner.curriculum_state()["common_step_counter"], 8)

            # force_reset=True (rebuilding sampler via make_env) must preserve curriculum state.
            _ = runner.sample(num_timesteps=8, explore=False, force_reset=True)
            runner.get_metrics()
            self.assertEqual(runner.curriculum_state()["common_step_counter"], 8)

            runner.load_curriculum_state(state1)
            self.assertEqual(runner.curriculum_state()["common_step_counter"], 4)
            if runner._sampler.spec.global_names:
                g0 = runner._sampler.spec.global_names[0]
                runner.set_globals({g0: 0.25})
                self.assertAlmostEqual(
                    runner.curriculum_state()["curriculum"][g0], 0.25
                )
        finally:
            runner.stop()

    def test_obs_norm_mean_std_filter_parity_eval_freeze_and_checkpoint(self) -> None:
        lab = reach_lab_path()
        spec = spec_for_lab(lab)
        obs_clip = 5.0
        cfg = build_native_ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_runner=2,
            rollout_fragment_length=12,
            workers_per_runner=1,
            hidden_dims=(32, 32),
            num_epochs=2,
            minibatch_size=12,
            obs_norm=True,
            obs_clip=obs_clip,
            seed=23,
        )
        runner = NativeSingleAgentEnvRunner(config=cfg)
        try:
            learner = cfg.build_learner(spaces=runner.get_spaces())
            init_weights = learner.get_state(components=COMPONENT_RL_MODULE)[
                COMPONENT_RL_MODULE
            ]
            runner.set_state({COMPONENT_RL_MODULE: init_weights, WEIGHTS_SEQ_NO: 1})

            assert runner._obs_filter is not None
            assert runner._obs_filter._filters is not None
            self.assertEqual(runner._obs_filter._filters[None].running_stats.n, 0)

            # Window 1 starts with unit std, shares one obs buffer, and records 24 samples.
            eps1 = runner.sample(num_timesteps=24)
            runner.get_metrics()
            self.assertGreaterEqual(len(eps1), 2)
            obs0 = eps1[0].get_observations()
            obs1 = eps1[1].get_observations()
            self.assertIsNotNone(obs0.base)
            self.assertIs(obs0.base, obs1.base)
            self.assertEqual(runner._obs_filter._filters[None].running_stats.n, 24)
            for ep in eps1:
                obs_np = np.asarray(ep.get_observations(), dtype=np.float32)
                self.assertTrue(np.all(np.abs(obs_np) <= obs_clip + 1e-6))

            metrics1 = learner.update(episodes=eps1, num_epochs=2, minibatch_size=12)
            self.assertTrue(
                math.isfinite(float(metrics1[DEFAULT_MODULE_ID]["total_loss"]))
            )

            # Window 2 checks C++ MlpPolicy parity on normalized observations.
            updated_weights = learner.get_state(components=COMPONENT_RL_MODULE)[
                COMPONENT_RL_MODULE
            ]
            runner.set_state({COMPONENT_RL_MODULE: updated_weights, WEIGHTS_SEQ_NO: 2})
            eps2 = runner.sample(num_timesteps=24)
            runner.get_metrics()
            self.assertEqual(runner._obs_filter._filters[None].running_stats.n, 48)
            assert runner.module is not None
            for ep in eps2:
                obs_t = torch.as_tensor(
                    np.asarray(ep.get_observations()[:-1], dtype=np.float32)
                )
                self.assertTrue(
                    bool((obs_t.abs() <= obs_clip + 1e-6).all().item()),
                    "Normalized episode observations exceeded obs_clip.",
                )
                with torch.no_grad():
                    expected_di = runner.module.forward_exploration(
                        {Columns.OBS: obs_t}
                    )[Columns.ACTION_DIST_INPUTS].numpy()
                actual_di = np.asarray(
                    ep.get_extra_model_outputs(Columns.ACTION_DIST_INPUTS),
                    dtype=np.float32,
                )
                np.testing.assert_allclose(actual_di, expected_di, atol=1e-5, rtol=1e-5)

            # Eval must NOT mutate running stats.
            n_before_eval = runner._obs_filter._filters[None].running_stats.n
            eval_eps = runner.sample(num_episodes=2, explore=False)
            runner.get_metrics()
            self.assertEqual(len(eval_eps), 2)
            self.assertEqual(
                runner._obs_filter._filters[None].running_stats.n, n_before_eval
            )

            # Checkpoint with env_runner persists connectors AND bakes obsNorm.clip into .superdex_policy.
            snap = runner.obs_norm_snapshot()
            assert snap is not None
            obs_mean, obs_std, snap_clip = snap
            self.assertEqual(snap_clip, obs_clip)
            with tempfile.TemporaryDirectory() as tmp:
                ckpt_dir = Path(tmp) / "checkpoint_000002"
                save_rllib_checkpoint(
                    learner,
                    ckpt_dir,
                    lab_path=lab,
                    spec=spec,
                    env_runner=runner,
                )
                e2m_dir = ckpt_dir / "env_runner" / COMPONENT_ENV_TO_MODULE_CONNECTOR
                self.assertTrue(e2m_dir.is_dir())
                self.assertTrue(
                    (
                        ckpt_dir / "env_runner" / COMPONENT_MODULE_TO_ENV_CONNECTOR
                    ).is_dir()
                )
                restored_e2m = EnvToModulePipeline.from_checkpoint(e2m_dir)
                restored_flts = [
                    c for c in restored_e2m.connectors if isinstance(c, MeanStdFilter)
                ]
                self.assertEqual(len(restored_flts), 1)
                assert restored_flts[0]._filters is not None
                self.assertEqual(
                    restored_flts[0]._filters[None].running_stats.n, n_before_eval
                )
                policy_path = ckpt_dir / NATIVE_POLICY_FILENAME
                policy_json = json.loads(policy_path.read_text(encoding="utf-8"))
                self.assertEqual(policy_json["obsNorm"]["clip"], obs_clip)

                # Load policy in C++ and check parity with the learner.
                restored_module = load_rllib_rl_module(ckpt_dir)
                runner.stop()
                # Checkpointing after stop() or with env=None must keep obsNorm and connectors.
                runner.env = None
                post_stop_dir = Path(tmp) / "ckpt_after_stop"
                save_rllib_checkpoint(
                    learner,
                    post_stop_dir,
                    lab_path=lab,
                    env_runner=runner,
                )
                post_meta = json.loads(
                    (post_stop_dir / NATIVE_CHECKPOINT_METADATA).read_text(
                        encoding="utf-8"
                    )
                )
                self.assertTrue(post_meta["obs_norm"])
                self.assertTrue(post_meta["connectors_saved"])
                post_policy = json.loads(
                    (post_stop_dir / NATIVE_POLICY_FILENAME).read_text(encoding="utf-8")
                )
                self.assertEqual(post_policy["obsNorm"]["clip"], obs_clip)
                post_e2m = load_rllib_env_to_module(post_stop_dir)
                self.assertIsNotNone(post_e2m)
                assert post_e2m is not None
                post_flts = [
                    c for c in post_e2m.connectors if isinstance(c, MeanStdFilter)
                ]
                self.assertEqual(len(post_flts), 1)
                assert post_flts[0]._filters is not None
                self.assertEqual(
                    post_flts[0]._filters[None].running_stats.n, n_before_eval
                )

                with RolloutSampler(lab, num_streams=2, workers=1, seed=11) as sampler:
                    batch = sampler.sample(
                        NativePolicy(path=str(policy_path), version=1),
                        steps_per_stream=3,
                    )
                    tr = batch.as_transitions()
                    assert tr.policy_mean is not None
                    assert obs_mean is not None and obs_std is not None
                    norm_obs = (tr.obs - obs_mean.astype(np.float32)) / obs_std.astype(
                        np.float32
                    )
                    np.clip(norm_obs, -obs_clip, obs_clip, out=norm_obs)
                    with torch.no_grad():
                        expected = restored_module.forward_inference(
                            {Columns.OBS: torch.as_tensor(norm_obs)}
                        )[Columns.ACTION_DIST_INPUTS][:, : spec.action_dim].numpy()
                    np.testing.assert_allclose(
                        tr.policy_mean, expected, atol=1e-5, rtol=1e-5
                    )
        finally:
            runner.stop()

    def test_merge_env_to_module_states_exact_welford_no_double_counting(self) -> None:
        rng = np.random.default_rng(42)
        obs_space = native_spaces_for_lab(reach_lab_path())[0]
        act_space = native_spaces_for_lab(reach_lab_path())[1]
        dim = obs_space.shape[0]

        def _make_pipe() -> tuple[EnvToModulePipeline, MeanStdFilter]:
            flt = MeanStdFilter(clip_by_value=10.0)
            pipe = EnvToModulePipeline(
                input_observation_space=obs_space,
                input_action_space=act_space,
                connectors=[flt],
            )
            return pipe, flt

        driver_pipe, driver_flt = _make_pipe()
        w1_pipe, w1_flt = _make_pipe()
        w2_pipe, w2_flt = _make_pipe()

        # Two worker rounds must match exact combined mean and variance.
        all_seen: list[np.ndarray] = []
        for _ in range(2):
            b1 = rng.normal(loc=2.0, scale=3.5, size=(16, dim))
            b2 = rng.normal(loc=-1.0, scale=0.7, size=(20, dim))
            all_seen.extend([b1, b2])
            _update_mean_std_filter_batch(w1_flt, b1)
            _update_mean_std_filter_batch(w2_flt, b2)

            merged = merge_env_to_module_states(
                driver_pipe, [w1_pipe.get_state(), w2_pipe.get_state()]
            )
            w1_pipe.set_state(merged)
            w2_pipe.set_state(merged)
            # Clear worker deltas after state sync.
            _reset_mean_std_filter_deltas(w1_flt)
            _reset_mean_std_filter_deltas(w2_flt)

        combined = np.concatenate(all_seen, axis=0)
        assert driver_flt._filters is not None
        rs = driver_flt._filters[None].running_stats
        self.assertEqual(rs.n, combined.shape[0])
        np.testing.assert_allclose(rs.mean, combined.mean(axis=0), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(
            rs.std, combined.std(axis=0, ddof=1), atol=1e-4, rtol=1e-4
        )

        # Multi-runner save with full driver pipelines must support restore_policy() inference.
        cfg = build_native_ppo_config(
            reach_lab_path(),
            num_env_runners=0,
            num_envs_per_runner=2,
            rollout_fragment_length=4,
            workers_per_runner=1,
            hidden_dims=(16, 16),
            obs_norm=True,
            obs_clip=10.0,
        )
        full_e2m, full_m2e = build_driver_connectors(cfg, obs_space, act_space)
        full_e2m.set_state(driver_pipe.get_state())
        learner = cfg.build_learner(spaces={DEFAULT_MODULE_ID: (obs_space, act_space)})
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "multi_ckpt"
            save_rllib_checkpoint(
                learner,
                ckpt,
                lab_path=reach_lab_path(),
                env_to_module=full_e2m,
            )
            e2m_dir = ckpt / "env_runner" / COMPONENT_ENV_TO_MODULE_CONNECTOR
            m2e_dir = ckpt / "env_runner" / COMPONENT_MODULE_TO_ENV_CONNECTOR
            self.assertTrue(e2m_dir.is_dir())
            self.assertTrue(m2e_dir.is_dir())
            restored_e2m = EnvToModulePipeline.from_checkpoint(e2m_dir)
            restored_m2e = ModuleToEnvPipeline.from_checkpoint(m2e_dir)
            restored_mod = load_rllib_rl_module(ckpt)
            # Run the exact restore_policy() inference flow end-to-end.
            probe_obs = rng.normal(size=(dim,)).astype(np.float32)
            ep = SingleAgentEpisode(
                observations=[probe_obs],
                observation_space=obs_space,
                action_space=act_space,
            )
            shared_data: dict[str, Any] = {}
            to_mod = restored_e2m(
                rl_module=restored_mod,
                batch={},
                episodes=[ep],
                explore=False,
                shared_data=shared_data,
            )
            mod_out = restored_mod.forward_inference(to_mod)
            to_env = restored_m2e(
                rl_module=restored_mod,
                batch=mod_out,
                episodes=[ep],
                explore=False,
                shared_data=shared_data,
            )
            actions = to_env.pop(Columns.ACTIONS)
            self.assertEqual(len(actions), 1)
            self.assertTrue(np.all(np.isfinite(actions[0])))

    def test_obs_norm_synced_flags_cache_hit_live_checkpoint_and_nan_filtering(
        self,
    ) -> None:
        lab = reach_lab_path()
        obs_space, act_space = native_spaces_for_lab(lab)
        dim = obs_space.shape[0]

        # 1. _snapshot_mean_std_filter must honor synced flags from set_state(), not stale outer attrs.
        src_flt = MeanStdFilter(
            de_mean_to_zero=False, de_std_to_one=True, clip_by_value=3.5
        )
        src_pipe = EnvToModulePipeline(
            input_observation_space=obs_space,
            input_action_space=act_space,
            connectors=[src_flt],
        )
        rng = np.random.default_rng(7)
        _update_mean_std_filter_batch(
            src_flt, rng.normal(loc=4.0, scale=2.0, size=(20, dim))
        )

        dst_flt = MeanStdFilter(
            de_mean_to_zero=True, de_std_to_one=True, clip_by_value=10.0
        )
        dst_pipe = EnvToModulePipeline(
            input_observation_space=obs_space,
            input_action_space=act_space,
            connectors=[dst_flt],
        )
        dst_pipe.set_state(src_pipe.get_state())
        snap = _snapshot_mean_std_filter(dst_flt, dim, obs_space)
        self.assertEqual(snap.clip, 3.5)
        self.assertIsNotNone(snap.mean)
        assert snap.mean is not None
        np.testing.assert_array_equal(snap.mean, np.zeros(dim, dtype=np.float64))
        self.assertEqual(float(snap.obs_space.high[0]), 3.5)

        # 2. filter_outlier_rows drops NaN/Inf unconditionally in bounded chunks; slices_moments skips them.
        clean_rows = rng.normal(loc=1.0, scale=0.5, size=(12, dim)).astype(np.float32)
        nan_row = np.full((1, dim), np.nan, dtype=np.float32)
        inf_row = np.full((1, dim), np.inf, dtype=np.float32)
        outlier_row = np.full((1, dim), 100.0, dtype=np.float32)
        # 24 clean rows + 1 outlier (<= 5% of 25 finite rows) + 1 NaN + 1 Inf.
        clean_24 = np.concatenate([clean_rows, clean_rows], axis=0)
        mixed = np.concatenate([clean_24, outlier_row, nan_row, inf_row], axis=0)
        kept = filter_outlier_rows(
            mixed,
            np.ones(dim, dtype=np.float64),
            np.full(dim, 0.25, dtype=np.float64),
            count=100,
            eps=1e-6,
            outlier_sigma=5.0,
            chunk_rows=4,
        )
        self.assertEqual(kept.shape[0], 24)
        self.assertTrue(np.isfinite(kept).all())

        kept_no_sigma = filter_outlier_rows(
            np.concatenate([clean_rows, nan_row], axis=0),
            np.zeros(dim, dtype=np.float64),
            np.ones(dim, dtype=np.float64),
            count=0,
            eps=1e-6,
            outlier_sigma=0.0,
            chunk_rows=4,
        )
        self.assertEqual(kept_no_sigma.shape[0], 12)
        self.assertTrue(np.isfinite(kept_no_sigma).all())

        sn, sm, ss = slices_moments(
            [clean_rows[:5], np.concatenate([clean_rows[5:], nan_row])], chunk_rows=3
        )
        self.assertEqual(sn, 12)
        np.testing.assert_allclose(
            sm, clean_rows.astype(np.float64).mean(axis=0), atol=1e-6
        )
        np.testing.assert_allclose(
            ss,
            np.sum((clean_rows.astype(np.float64) - sm) ** 2, axis=0),
            atol=1e-5,
        )

        # 2b. Window-wide outlier filtering across short (< 20-step) slices drops an outlier
        # that would exceed 5% within its own slice (1/10 = 10%) but is <= 5% window-wide (1/40 = 2.5%).
        short_with_outlier = np.concatenate([clean_rows[:9], outlier_row], axis=0)
        other_pieces = [clean_rows[:10], clean_rows[:10], clean_rows[:10]]
        kept_slices = filter_outlier_slices(
            [short_with_outlier, *other_pieces],
            np.ones(dim, dtype=np.float64),
            np.full(dim, 0.25, dtype=np.float64),
            count=100,
            eps=1e-6,
            outlier_sigma=5.0,
            chunk_rows=4,
        )
        self.assertEqual(sum(s.shape[0] for s in kept_slices), 39)
        self.assertEqual(kept_slices[0].shape[0], 9)
        # Parity with _update_mean_std_filter_slices vs _update_mean_std_filter_batch.
        flt_slices = MeanStdFilter(clip_by_value=10.0)
        EnvToModulePipeline(
            input_observation_space=obs_space,
            input_action_space=act_space,
            connectors=[flt_slices],
        )
        flt_concat = MeanStdFilter(clip_by_value=10.0)
        EnvToModulePipeline(
            input_observation_space=obs_space,
            input_action_space=act_space,
            connectors=[flt_concat],
        )
        seed_rows = rng.normal(loc=1.0, scale=0.5, size=(40, dim)).astype(np.float32)
        _update_mean_std_filter_batch(flt_slices, seed_rows)
        _update_mean_std_filter_batch(flt_concat, seed_rows)
        all_window_slices = [short_with_outlier, *other_pieces]
        _update_mean_std_filter_slices(flt_slices, all_window_slices, outlier_sigma=5.0)
        _update_mean_std_filter_batch(
            flt_concat, np.concatenate(all_window_slices, axis=0), outlier_sigma=5.0
        )
        snap_s = _snapshot_mean_std_filter(flt_slices, dim, obs_space)
        snap_c = _snapshot_mean_std_filter(flt_concat, dim, obs_space)
        assert snap_s.mean is not None and snap_c.mean is not None
        assert snap_s.std is not None and snap_c.std is not None
        np.testing.assert_allclose(snap_s.mean, snap_c.mean, atol=1e-6)
        np.testing.assert_allclose(snap_s.std, snap_c.std, atol=1e-6)
        assert flt_slices._filters is not None
        self.assertEqual(flt_slices._filters[None].running_stats.n, 40 + 39)

        # 3. _policy_for_window cache hit skips _snapshot_mean_std_filter, and live save_rllib_checkpoint
        # works without `spec=` even when spec_for_lab cache is cold.
        cfg = build_native_ppo_config(
            lab,
            num_env_runners=0,
            num_envs_per_runner=2,
            rollout_fragment_length=4,
            workers_per_runner=1,
            hidden_dims=(16, 16),
            obs_norm=True,
            obs_clip=10.0,
        )
        runner = NativeSingleAgentEnvRunner(config=cfg)
        try:
            learner = cfg.build_learner(spaces=runner.get_spaces())
            with mock.patch(
                "examples.integrations.rllib._snapshot_mean_std_filter",
                wraps=_snapshot_mean_std_filter,
            ) as spy_snap:
                p1, _ = runner._policy_for_window(explore=True, random_actions=False)
                p2, _ = runner._policy_for_window(explore=True, random_actions=False)
                self.assertIs(p1, p2)
                self.assertEqual(spy_snap.call_count, 1)

            spec_for_lab.cache_clear()
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "live_ckpt"
                save_rllib_checkpoint(
                    learner,
                    ckpt,
                    lab_path=lab,
                    env_runner=runner,
                )
                self.assertTrue((ckpt / NATIVE_POLICY_FILENAME).is_file())
        finally:
            runner.stop()

    def test_flat_episode_ipc_and_raw_moment_merge(self) -> None:
        obs_space, act_space = native_spaces_for_lab(reach_lab_path())
        cfg = build_native_ppo_config(
            reach_lab_path(),
            num_env_runners=0,
            num_envs_per_runner=2,
            rollout_fragment_length=6,
            workers_per_runner=1,
            hidden_dims=(16, 16),
            obs_norm=True,
            obs_clip=10.0,
        )
        runner = NativeSingleAgentEnvRunner(config=cfg)
        try:
            train_eps = runner.sample(num_timesteps=12)
            runner.get_metrics()
            delta = extract_obs_norm_delta(runner)
            self.assertIsNotNone(delta)
            assert delta is not None
            self.assertEqual(delta[0], 12)

            packed_train = pack_episodes_flat(train_eps)
            unpacked_train = unpack_episodes_flat(
                packed_train, obs_space=obs_space, act_space=act_space
            )
            self.assertEqual(len(unpacked_train), len(train_eps))
            for orig, rebuilt in zip(train_eps, unpacked_train):
                self.assertEqual(rebuilt.id_, orig.id_)
                self.assertEqual(len(rebuilt), len(orig))
                self.assertEqual(rebuilt.t_started, orig.t_started)
                self.assertEqual(rebuilt.is_terminated, orig.is_terminated)
                self.assertEqual(rebuilt.is_truncated, orig.is_truncated)
                np.testing.assert_array_equal(
                    rebuilt.get_observations(), orig.get_observations()
                )
                np.testing.assert_array_equal(rebuilt.get_actions(), orig.get_actions())
                np.testing.assert_array_equal(rebuilt.get_rewards(), orig.get_rewards())
                np.testing.assert_array_equal(
                    rebuilt.get_extra_model_outputs(Columns.ACTION_LOGP),
                    orig.get_extra_model_outputs(Columns.ACTION_LOGP),
                )
                np.testing.assert_array_equal(
                    rebuilt.get_extra_model_outputs(WEIGHTS_SEQ_NO),
                    orig.get_extra_model_outputs(WEIGHTS_SEQ_NO),
                )
            if len(unpacked_train) >= 2:
                self.assertIs(
                    unpacked_train[0].get_observations().base,
                    unpacked_train[1].get_observations().base,
                )

            # Direct sample_flat() must skip worker SingleAgentEpisode creation and unpack cleanly.
            flat_direct = runner.sample_flat(num_timesteps=12)
            runner.get_metrics()
            direct_eps = unpack_episodes_flat(
                flat_direct, obs_space=obs_space, act_space=act_space
            )
            self.assertEqual(sum(len(e) for e in direct_eps), 12)
            if len(direct_eps) >= 2:
                self.assertIs(
                    direct_eps[0].get_observations().base,
                    direct_eps[1].get_observations().base,
                )

            # Keep eval outcome and metrics in sample_flat().
            flat_eval = runner.sample_flat(num_episodes=2, explore=False)
            runner.get_metrics()
            unpacked_eval = unpack_episodes_flat(
                flat_eval,
                obs_space=obs_space,
                act_space=act_space,
            )
            self.assertEqual(len(unpacked_eval), 2)
            for rebuilt in unpacked_eval:
                info = rebuilt.get_infos(-1)
                self.assertIn("outcome", info)
                self.assertIn("metrics", info)

            # Raw moment merge must match the worker's running stats exactly.
            driver_e2m, _ = build_driver_connectors(cfg, obs_space, act_space)
            merge_obs_norm_deltas(driver_e2m, [delta])
            self.assertEqual(
                driver_e2m.get_state()["MeanStdFilter"][None]["running_stats"][0][
                    "num_pushes"
                ],
                12,
            )
        finally:
            runner.stop()

    def test_native_ppo_learner_preserves_bootstrap_value_on_running_episodes(
        self,
    ) -> None:
        """NativePPOTorchLearner preserves V(s_T) on running chunks while zeroing terminals."""
        obs_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        def _make_ep(ep_id: str, *, terminated: bool) -> SingleAgentEpisode:
            ep = SingleAgentEpisode(
                id_=ep_id, observation_space=obs_space, action_space=act_space
            )
            ep.add_env_reset(observation=np.zeros(4, dtype=np.float32))
            for t in range(4):
                ep.add_env_step(
                    observation=np.full(4, float(t + 1), dtype=np.float32),
                    action=np.zeros(1, dtype=np.float32),
                    reward=1.0,
                    terminated=terminated and (t == 3),
                    truncated=False,
                    extra_model_outputs={
                        Columns.ACTION_DIST_INPUTS: np.zeros(2, dtype=np.float32),
                        Columns.ACTION_LOGP: np.float32(-0.9),
                    },
                )
            return ep.to_numpy()

        cfg = build_native_ppo_config(
            reach_lab_path(),
            num_envs_per_runner=2,
            rollout_fragment_length=4,
            workers_per_runner=1,
            hidden_dims=(16, 16),
            activation="elu",
            lr=1e-3,
            num_epochs=1,
            minibatch_size=8,
            gae_lambda=0.95,
            use_kl_loss=False,
            grad_clip=1.0,
            vf_clip_param=float("inf"),
            spaces=(obs_space, act_space),
        )
        learner = cfg.build_learner(
            env=None,
            spaces={
                "__env__": (obs_space, act_space),
                DEFAULT_MODULE_ID: (obs_space, act_space),
            },
        )
        self.assertIsInstance(learner, NativePPOTorchLearner)
        assert learner._learner_connector is not None
        self.assertTrue(
            any(
                isinstance(c, FixBootstrapTerminateds)
                for c in learner._learner_connector.connectors
            )
        )

        captured: dict[str, Any] = {}

        class _Capture(ConnectorV2):
            def __call__(
                self, *, rl_module: Any, batch: dict[str, Any], episodes: Any, **kw: Any
            ) -> dict[str, Any]:
                mb = batch[DEFAULT_MODULE_ID]
                captured["v"] = (
                    rl_module[DEFAULT_MODULE_ID]
                    .compute_values(mb)
                    .detach()
                    .cpu()
                    .numpy()
                )
                captured["vt"] = mb[Postprocessing.VALUE_TARGETS].detach().cpu().numpy()
                captured["term"] = mb[Columns.TERMINATEDS].detach().cpu().numpy()
                return batch

        learner._learner_connector.append(_Capture(obs_space, act_space))
        learner.update(
            episodes=[
                _make_ep("running", terminated=False),
                _make_ep("terminal", terminated=True),
            ],
            num_epochs=1,
            minibatch_size=8,
            shuffle_batch_per_epoch=True,
        )
        # Running piece (indices 0..4): keep V(s_4) in the step-3 target.
        self.assertFalse(bool(captured["term"][4]))
        self.assertAlmostEqual(
            float(captured["vt"][3]),
            1.0 + float(cfg.gamma) * float(captured["v"][4]),
            places=5,
        )
        # Ended piece (indices 5..9): drop V(s_9) so the step-8 target is 1.0.
        self.assertTrue(bool(captured["term"][9]))
        self.assertAlmostEqual(float(captured["vt"][8]), 1.0, places=5)

        # 2D padded batch where the extra step lands at column 0 of row 1.
        fixer = FixBootstrapTerminateds(obs_space, act_space)
        terms_2d = torch.tensor([[False, False], [True, False]])
        mask_2d = torch.tensor([[True, True], [False, False]])
        out_2d = fixer(
            rl_module=learner.module,
            batch={
                DEFAULT_MODULE_ID: {
                    Columns.TERMINATEDS: terms_2d,
                    Columns.LOSS_MASK: mask_2d,
                }
            },
            episodes=[],
        )
        self.assertFalse(bool(out_2d[DEFAULT_MODULE_ID][Columns.TERMINATEDS][1, 0]))
        out_np = fixer(
            rl_module=learner.module,
            batch={
                DEFAULT_MODULE_ID: {
                    Columns.TERMINATEDS: terms_2d.numpy(),
                    Columns.LOSS_MASK: mask_2d.numpy(),
                }
            },
            episodes=[],
        )
        self.assertFalse(bool(out_np[DEFAULT_MODULE_ID][Columns.TERMINATEDS][1, 0]))
