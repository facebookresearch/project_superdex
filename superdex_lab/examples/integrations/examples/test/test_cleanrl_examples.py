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

"""End-to-end smoke tests for the CleanRL-style PPO and SAC examples."""

from __future__ import annotations

import copy
import math
import unittest

import numpy as np
import torch
from examples.integrations.cleanrl import (
    DEFAULT_SAC_LOG_STD_MAX,
    DEFAULT_SAC_LOG_STD_MIN,
)
from examples.integrations.examples.cleanrl_ppo import (
    main as ppo_main,
    PpoAgent,
    PpoConfig,
    run_cleanrl_ppo,
)
from examples.integrations.examples.cleanrl_sac import (
    _GraphedSacStepper,
    _sac_step_body,
    main as sac_main,
    run_cleanrl_sac,
    sac_update,
    SacActor,
    SacQNet,
    TorchReplayBuffer,
)
from examples.integrations.examples.common import RunningMeanStd
from torch.distributions.normal import Normal


class CleanRlExamplesTest(unittest.TestCase):
    def test_cleanrl_ppo_example_runs_and_evaluates(self) -> None:
        history = run_cleanrl_ppo(
            iterations=3,
            num_envs=4,
            steps_per_env=24,
            workers=2,
            hidden_dims=(32, 32),
            eval_every=3,
            eval_episodes=2,
            seed=7,
            ppo_cfg=PpoConfig(update_epochs=2, num_minibatches=2),
        )
        self.assertEqual(len(history), 3)
        self.assertEqual(history[-1]["total_decisions"], 3 * 4 * 24)
        for row in history:
            self.assertGreater(row["iter_dec_per_s"], 0.0)
            self.assertTrue(math.isfinite(row["policy_loss"]))
            self.assertTrue(math.isfinite(row["value_loss"]))
        self.assertIn("eval/mean_return", history[-1])
        self.assertIn("eval/success_rate", history[-1])
        self.assertTrue(math.isfinite(history[-1]["eval/mean_return"]))

        norm_history = run_cleanrl_ppo(
            iterations=3,
            num_envs=4,
            steps_per_env=24,
            workers=2,
            hidden_dims=(32, 32),
            obs_norm=True,
            use_critic_obs=True,
            eval_every=3,
            eval_episodes=2,
            seed=7,
            ppo_cfg=PpoConfig(update_epochs=2, num_minibatches=2),
        )
        self.assertEqual(len(norm_history), 3)
        self.assertTrue(math.isfinite(norm_history[-1]["eval/mean_return"]))
        self.assertIn("eval_s", norm_history[-1])
        self.assertGreaterEqual(norm_history[-1]["iter_s"], norm_history[-1]["eval_s"])

        # With lr=0, ratio stays 1.0 (approx_kl == 0) across obs_norm updates.
        on_policy_history = run_cleanrl_ppo(
            iterations=2,
            num_envs=4,
            steps_per_env=16,
            workers=1,
            hidden_dims=(16, 16),
            obs_norm=True,
            lr=0.0,
            anneal_lr=False,
            eval_every=0,
            seed=7,
            ppo_cfg=PpoConfig(update_epochs=1, num_minibatches=1),
        )
        for row in on_policy_history:
            self.assertAlmostEqual(row["approx_kl"], 0.0, places=5)

        ppo_main(
            [
                "--iterations",
                "1",
                "--num-envs",
                "2",
                "--steps-per-env",
                "8",
                "--workers",
                "1",
                "--hidden-dims",
                "16",
                "--obs-norm",
                "--eval-every",
                "1",
                "--eval-episodes",
                "1",
            ]
        )

    def test_cleanrl_sac_example_runs_and_evaluates(self) -> None:
        history = run_cleanrl_sac(
            iterations=3,
            num_envs=4,
            steps_per_env=20,
            workers=2,
            hidden_dims=(32, 32),
            replay_capacity=500,
            learning_starts=64,
            batch_size=32,
            utd=0.1,
            eval_every=3,
            eval_episodes=2,
            seed=11,
        )
        self.assertEqual(len(history), 3)
        self.assertEqual(history[-1]["total_decisions"], 3 * 4 * 20)
        self.assertGreater(history[-1]["grad_steps"], 0.0)
        self.assertTrue(math.isfinite(history[-1]["qf_loss"]))
        self.assertTrue(math.isfinite(history[-1]["actor_loss"]))
        self.assertGreater(history[-1]["alpha"], 0.0)
        self.assertIn("eval/mean_return", history[-1])
        self.assertTrue(math.isfinite(history[-1]["eval/mean_return"]))

        sac_main(
            [
                "--iterations",
                "1",
                "--num-envs",
                "2",
                "--steps-per-env",
                "16",
                "--workers",
                "1",
                "--hidden-dims",
                "16",
                "--learning-starts",
                "16",
                "--batch-size",
                "16",
                "--utd",
                "0.1",
                "--eval-every",
                "1",
                "--eval-episodes",
                "1",
            ]
        )

    def test_normal_validate_args_false_matches_validated_normal(self) -> None:
        torch.manual_seed(19)
        obs = torch.randn(16, 8)
        action = torch.randn(16, 4)

        ppo_agent = PpoAgent(8, 4, hidden_dims=(16, 16))
        with torch.no_grad():
            ppo_agent.actor_logstd.copy_(torch.tensor([[-3.0, -0.5, 0.0, 1.5]]))
            _, logprob, entropy, value = ppo_agent.get_action_and_value(obs, action)
            mean = ppo_agent.actor_mean(obs)
            std = torch.exp(ppo_agent.actor_logstd.expand_as(mean))
            ref_dist = Normal(mean, std, validate_args=True)
            ref_logprob = ref_dist.log_prob(action).sum(-1)
            ref_entropy = ref_dist.entropy().sum(-1)
        self.assertTrue((std > 0.0).all())
        self.assertTrue(torch.isfinite(value).all())
        torch.testing.assert_close(logprob, ref_logprob, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(entropy, ref_entropy, atol=1e-6, rtol=1e-6)

        sac_actor = SacActor(8, 4, hidden_dims=(16, 16), action_scale=1.5)
        # Extreme finite inputs must stay strictly inside bounded positive stds.
        extreme_obs = torch.cat(
            [obs, torch.full((4, 8), 1e4), torch.full((4, 8), -1e4)]
        )
        with torch.no_grad():
            _, sac_log_std = sac_actor(extreme_obs)
            self.assertTrue((sac_log_std >= DEFAULT_SAC_LOG_STD_MIN - 1e-6).all())
            self.assertTrue((sac_log_std <= DEFAULT_SAC_LOG_STD_MAX + 1e-6).all())
            self.assertTrue((sac_log_std.exp() > 0.0).all())
            torch.manual_seed(123)
            act_fast, lp_fast, mean_fast = sac_actor.get_action(obs)
            torch.manual_seed(123)
            m_ref, ls_ref = sac_actor(obs)
            dist_ref = Normal(m_ref, ls_ref.exp(), validate_args=True)
            x_t = dist_ref.rsample()
            y_t = torch.tanh(x_t)
            act_ref = y_t * sac_actor.action_scale + sac_actor.action_bias
            lp_ref = (
                dist_ref.log_prob(x_t)
                - torch.log(sac_actor.action_scale * (1.0 - y_t.pow(2)) + 1e-6)
            ).sum(1, keepdim=True)
            mean_ref = (
                torch.tanh(m_ref) * sac_actor.action_scale + sac_actor.action_bias
            )
        self.assertTrue(torch.isfinite(act_fast).all())
        self.assertTrue(torch.isfinite(lp_fast).all())
        torch.testing.assert_close(act_fast, act_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(lp_fast, lp_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(mean_fast, mean_ref, atol=1e-6, rtol=1e-6)

        with torch.no_grad():
            eps = torch.randn(obs.shape[0], 4)
            act_n, lp_n, mean_n = sac_actor.get_action(obs, noise=eps)
            m_ref, ls_ref = sac_actor(obs)
            x_t = m_ref + ls_ref.exp() * eps
            y_t = torch.tanh(x_t)
            dist_ref = Normal(m_ref, ls_ref.exp(), validate_args=True)
            lp_n_ref = (
                dist_ref.log_prob(x_t)
                - torch.log(sac_actor.action_scale * (1.0 - y_t.pow(2)) + 1e-6)
            ).sum(1, keepdim=True)
        torch.testing.assert_close(
            act_n,
            y_t * sac_actor.action_scale + sac_actor.action_bias,
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(lp_n, lp_n_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(mean_n, mean_ref, atol=1e-6, rtol=1e-6)

    def test_cleanrl_sac_obs_norm_update_and_end_to_end(self) -> None:
        # Direct sac_update verification with RunningMeanStd on large-scale observations.
        torch.manual_seed(23)
        obs_dim, act_dim = 6, 3
        normalizer = RunningMeanStd(obs_dim, eps=1e-2)
        replay = TorchReplayBuffer(64, obs_dim, act_dim)
        rng = np.random.default_rng(23)
        raw_obs = (1000.0 + 50.0 * rng.standard_normal((32, obs_dim))).astype(
            np.float32
        )
        raw_next = (1000.0 + 50.0 * rng.standard_normal((32, obs_dim))).astype(
            np.float32
        )
        actions = rng.uniform(-1.0, 1.0, size=(32, act_dim)).astype(np.float32)
        rewards = rng.standard_normal(32).astype(np.float32)
        terminated = np.zeros(32, dtype=np.bool_)
        replay.add_batch(raw_obs, raw_next, actions, rewards, terminated)
        normalizer.update(torch.as_tensor(raw_obs))

        actor = SacActor(obs_dim, act_dim, hidden_dims=(16, 16))
        qf1 = SacQNet(obs_dim, act_dim, hidden_dims=(16, 16))
        qf2 = SacQNet(obs_dim, act_dim, hidden_dims=(16, 16))
        qf1_target = copy.deepcopy(qf1)
        qf2_target = copy.deepcopy(qf2)
        qf1_target_before = [p.detach().clone() for p in qf1_target.parameters()]
        actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
        q_opt = torch.optim.Adam(
            list(qf1.parameters()) + list(qf2.parameters()), lr=1e-3
        )
        log_alpha = torch.zeros(1, requires_grad=True)
        alpha_opt = torch.optim.Adam([log_alpha], lr=1e-3)
        qf_loss, actor_loss, cur_alpha = sac_update(
            actor,
            qf1,
            qf2,
            qf1_target,
            qf2_target,
            actor_opt,
            q_opt,
            replay,
            batch_size=16,
            obs_norm=normalizer,
            log_alpha=log_alpha,
            alpha_optimizer=alpha_opt,
            tau=0.05,
            actor_updates=1,
        )
        self.assertTrue(torch.isfinite(qf_loss))
        self.assertTrue(torch.isfinite(actor_loss))
        self.assertGreater(float(cur_alpha.item()), 0.0)
        self.assertTrue(
            any(
                not torch.equal(p_old, p_new)
                for p_old, p_new in zip(qf1_target_before, qf1_target.parameters())
            )
        )

        # End-to-end SAC run + CLI with --obs-norm.
        norm_history = run_cleanrl_sac(
            iterations=3,
            num_envs=4,
            steps_per_env=20,
            workers=2,
            hidden_dims=(32, 32),
            obs_norm=True,
            replay_capacity=500,
            learning_starts=64,
            batch_size=32,
            utd=0.1,
            eval_every=3,
            eval_episodes=2,
            seed=11,
        )
        self.assertEqual(len(norm_history), 3)
        self.assertEqual(norm_history[-1]["total_decisions"], 3 * 4 * 20)
        self.assertGreater(norm_history[-1]["grad_steps"], 0.0)
        self.assertTrue(math.isfinite(norm_history[-1]["qf_loss"]))
        self.assertTrue(math.isfinite(norm_history[-1]["actor_loss"]))
        self.assertGreater(norm_history[-1]["alpha"], 0.0)
        self.assertIn("eval/mean_return", norm_history[-1])
        self.assertIn("eval_s", norm_history[-1])
        self.assertGreaterEqual(norm_history[-1]["iter_s"], norm_history[-1]["eval_s"])

        sac_main(
            [
                "--iterations",
                "1",
                "--num-envs",
                "2",
                "--steps-per-env",
                "16",
                "--workers",
                "1",
                "--hidden-dims",
                "16",
                "--obs-norm",
                "--no-cuda-graphs",
                "--learning-starts",
                "16",
                "--batch-size",
                "16",
                "--utd",
                "0.1",
                "--eval-every",
                "1",
                "--eval-episodes",
                "1",
            ]
        )

    def test_sac_sample_into_and_validation_and_cuda_graph_parity(self) -> None:
        torch.manual_seed(31)
        obs_dim, act_dim = 6, 3
        replay = TorchReplayBuffer(64, obs_dim, act_dim)
        rng = np.random.default_rng(31)
        replay.add_batch(
            rng.standard_normal((32, obs_dim)).astype(np.float32),
            rng.standard_normal((32, obs_dim)).astype(np.float32),
            rng.uniform(-1.0, 1.0, size=(32, act_dim)).astype(np.float32),
            rng.standard_normal(32).astype(np.float32),
            np.zeros(32, dtype=np.bool_),
        )
        g1 = torch.Generator().manual_seed(77)
        g2 = torch.Generator().manual_seed(77)
        ref = replay.sample(16, generator=g1)
        out = tuple(torch.empty_like(t) for t in ref)
        replay.sample_into(out, generator=g2)
        for t_out, t_ref in zip(out, ref):
            torch.testing.assert_close(t_out, t_ref, atol=0.0, rtol=0.0)

        with self.assertRaises(ValueError):
            run_cleanrl_sac(iterations=1, device="cpu", cuda_graphs=True)
        with self.assertRaises(ValueError):
            run_cleanrl_sac(iterations=1, policy_frequency=0)

        if not torch.cuda.is_available():
            return
        dev = torch.device("cuda")
        try:
            torch.zeros(1, device=dev).add_(1.0)
            torch.cuda.synchronize(dev)
        except RuntimeError:
            # Unittest binaries without keep_gpu_sections strip CUDA kernels.
            return
        torch.manual_seed(41)
        gpu_replay = TorchReplayBuffer(64, obs_dim, act_dim, device=dev)
        gpu_replay.add_batch(
            rng.standard_normal((32, obs_dim)).astype(np.float32),
            rng.standard_normal((32, obs_dim)).astype(np.float32),
            rng.uniform(-1.0, 1.0, size=(32, act_dim)).astype(np.float32),
            rng.standard_normal(32).astype(np.float32),
            np.zeros(32, dtype=np.bool_),
        )
        norm_g = RunningMeanStd(obs_dim).to(dev)
        norm_g.update(gpu_replay.obs[:32])
        norm_e = copy.deepcopy(norm_g)

        actor_g = SacActor(obs_dim, act_dim, hidden_dims=(16, 16)).to(dev)
        q1_g = SacQNet(obs_dim, act_dim, hidden_dims=(16, 16)).to(dev)
        q2_g = SacQNet(obs_dim, act_dim, hidden_dims=(16, 16)).to(dev)
        q1t_g, q2t_g = copy.deepcopy(q1_g), copy.deepcopy(q2_g)
        log_a_g = torch.zeros(1, requires_grad=True, device=dev)

        actor_e = copy.deepcopy(actor_g)
        q1_e, q2_e = copy.deepcopy(q1_g), copy.deepcopy(q2_g)
        q1t_e, q2t_e = copy.deepcopy(q1t_g), copy.deepcopy(q2t_g)
        log_a_e = log_a_g.detach().clone().requires_grad_(True)

        a_opt_g = torch.optim.Adam(
            actor_g.parameters(), lr=3e-4, fused=True, capturable=True
        )
        q_opt_g = torch.optim.Adam(
            list(q1_g.parameters()) + list(q2_g.parameters()),
            lr=1e-3,
            fused=True,
            capturable=True,
        )
        al_opt_g = torch.optim.Adam([log_a_g], lr=1e-3, fused=True, capturable=True)

        a_opt_e = torch.optim.Adam(actor_e.parameters(), lr=3e-4, fused=True)
        q_opt_e = torch.optim.Adam(
            list(q1_e.parameters()) + list(q2_e.parameters()), lr=1e-3, fused=True
        )
        al_opt_e = torch.optim.Adam([log_a_e], lr=1e-3, fused=True)

        gen_g = torch.Generator(device=dev).manual_seed(99)
        sample_init = gpu_replay.sample(16, generator=gen_g)
        stepper = _GraphedSacStepper(
            sample_batch=sample_init,
            actor=actor_g,
            qf1=q1_g,
            qf2=q2_g,
            qf1_target=q1t_g,
            qf2_target=q2t_g,
            actor_optimizer=a_opt_g,
            q_optimizer=q_opt_g,
            obs_norm=norm_g,
            generator=gen_g,
            gamma=0.99,
            alpha=0.2,
            log_alpha=log_a_g,
            alpha_optimizer=al_opt_g,
            tau=0.005,
            policy_frequency=2,
            q_target_params=list(q1t_g.parameters()) + list(q2t_g.parameters()),
            q_params=list(q1_g.parameters()) + list(q2_g.parameters()),
        )
        # Warmup must leave initial weights identical to eager copy.
        for pg, pe in zip(actor_g.parameters(), actor_e.parameters()):
            torch.testing.assert_close(pg, pe, atol=0.0, rtol=0.0)

        # Replay 2 steps (critic-only then critic+actor) and match eager with same draws.
        gen_e = torch.Generator(device=dev)
        gen_e.set_state(gen_g.get_state())
        qt_e = list(q1t_e.parameters()) + list(q2t_e.parameters())
        qp_e = list(q1_e.parameters()) + list(q2_e.parameters())
        noise_e = torch.empty((5, 16, act_dim), dtype=torch.float32, device=dev)
        for with_actor in (False, True):
            qf_g, pi_g, al_g = stepper.step(gpu_replay, with_actor=with_actor)
            batch_e = gpu_replay.sample(16, generator=gen_e)
            noise_e.normal_(generator=gen_e)
            qf_e, pi_e, al_e = _sac_step_body(
                *batch_e,
                actor_e,
                q1_e,
                q2_e,
                q1t_e,
                q2t_e,
                a_opt_e,
                q_opt_e,
                obs_norm=norm_e,
                gamma=0.99,
                log_alpha=log_a_e,
                alpha_optimizer=al_opt_e,
                tau=0.005,
                actor_updates=2 if with_actor else 0,
                q_target_params=qt_e,
                q_params=qp_e,
                noise=noise_e,
                zero_grad_set_to_none=False,
            )
            torch.testing.assert_close(qf_g, qf_e, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(pi_g, pi_e, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(al_g, al_e, atol=1e-4, rtol=1e-4)
        for pg, pe in zip(actor_g.parameters(), actor_e.parameters()):
            torch.testing.assert_close(pg, pe, atol=1e-4, rtol=1e-4)
        for pg, pe in zip(q1_g.parameters(), q1_e.parameters()):
            torch.testing.assert_close(pg, pe, atol=1e-4, rtol=1e-4)
