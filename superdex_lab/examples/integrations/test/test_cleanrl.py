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

"""Parity, immutable behavior-policy invariance, nonfinite masking, and live Reach tests for CleanRL adapters."""

from __future__ import annotations

import copy
import math
import unittest
from typing import Any

import numpy as np
import superdex_lab_py
import torch
from examples.integrations.cleanrl import (
    CleanRlPpoAdapter,
    CleanRlPpoRollout,
    CleanRlSacAdapter,
    DEFAULT_SAC_LOG_STD_MAX,
    DEFAULT_SAC_LOG_STD_MIN,
)
from examples.integrations.labs import lab_path
from examples.integrations.sampler import NativePolicy, RolloutSampler, SamplerSpec
from superdex.lab.rollout.grid import Grid
from torch import nn
from torch.distributions.normal import Normal


def reach_lab_path() -> str:
    return lab_path("reach_fr3_2f85")


def _synthetic_spec(obs_dim: int = 5, act_dim: int = 3) -> SamplerSpec:
    return SamplerSpec(
        observation=(("obs", obs_dim),),
        action=(("act", act_dim),),
        critic=(),
        record=(),
        observation_signatures=("",),
        reward_names=(),
        metric_names=(),
        curriculum_names=(),
        global_names=(),
        global_defaults=(),
        max_steps=10,
        control_hz=50,
        physics_hz=500,
    )


class _TestPpoAgent(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = (16, 16),
        *,
        critic_obs_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.critic_obs_dim = obs_dim if critic_obs_dim is None else critic_obs_dim
        self.action_dim = action_dim
        self.critic: nn.Sequential = self._mlp(self.critic_obs_dim, 1, hidden_dims)
        self.actor_mean: nn.Sequential = self._mlp(obs_dim, action_dim, hidden_dims)
        self.actor_logstd: nn.Parameter = nn.Parameter(torch.zeros(1, action_dim))

    @staticmethod
    def _mlp(in_dim: int, out_dim: int, hidden: tuple[int, ...]) -> nn.Sequential:
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.Tanh())
            d = h
        layers.append(nn.Linear(d, out_dim))
        return nn.Sequential(*layers)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
        critic_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(x)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        probs = Normal(mean, std)
        if action is None:
            action = probs.sample()
        return (
            action,
            probs.log_prob(action).sum(-1),
            probs.entropy().sum(-1),
            self.critic(x if critic_x is None else critic_x),
        )


def _compute_gae(
    value_fn: Any, rollout: CleanRlPpoRollout, gamma: float = 0.99, lam: float = 0.95
) -> tuple[torch.Tensor, torch.Tensor]:
    t_steps = rollout.obs.shape[0]
    next_in = (
        rollout.next_obs if rollout.next_critic_obs is None else rollout.next_critic_obs
    )
    with torch.no_grad():
        next_val = value_fn(next_in).reshape(-1)
        adv = torch.zeros_like(rollout.rewards)
        last = torch.zeros_like(rollout.rewards[0])
        for t in reversed(range(t_steps)):
            nonterm = (
                1.0 - rollout.next_done
                if t == t_steps - 1
                else 1.0 - rollout.dones[t + 1]
            )
            next_v = next_val if t == t_steps - 1 else rollout.values[t + 1]
            delta = rollout.rewards[t] + gamma * next_v * nonterm - rollout.values[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        return adv, adv + rollout.values


def _piece_event(
    *,
    episode: int,
    t0: int,
    steps: int,
    outcome: int,
    policy_version: int,
    obs_dim: int,
    act_dim: int,
    rng: np.random.Generator,
    agent: _TestPpoAgent,
    valid_override: np.ndarray | None = None,
    obs_override: np.ndarray | None = None,
) -> dict[str, Any]:
    obs = (
        obs_override.astype(np.float32)
        if obs_override is not None
        else rng.standard_normal((steps + 1, obs_dim)).astype(np.float32)
    )
    with torch.no_grad():
        policy_mean = (
            agent.actor_mean(
                torch.as_tensor(
                    np.nan_to_num(obs[:-1], nan=0.0, posinf=0.0, neginf=0.0)
                )
            )
            .numpy()
            .astype(np.float32)
        )
    valid = (
        valid_override.astype(np.uint8)
        if valid_override is not None
        else np.ones(steps, dtype=np.uint8)
    )
    return {
        "kind": "record",
        "episode": episode,
        "t0": t0,
        "steps": steps,
        "policy_version": policy_version,
        "window": 0,
        "outcome": outcome,
        "failure": "",
        "non_finite": "state" if outcome == superdex_lab_py.NONFINITE else "",
        "observation": obs,
        "critic": np.zeros((steps + 1, 0), dtype=np.float32),
        "record": np.zeros((steps + 1, 0), dtype=np.float32),
        "action": rng.standard_normal((steps, act_dim)).astype(np.float32),
        "policy_mean": policy_mean,
        "expert": None,
        "driver": np.full(steps, superdex_lab_py.DRIVER_POLICY, dtype=np.uint8),
        "transition_valid": valid,
        "reward": rng.standard_normal(steps).astype(np.float32),
        "reward_terms": np.zeros((steps, 0), dtype=np.float32),
        "metrics": np.zeros((steps, 0), dtype=np.float32),
        "curriculum": np.zeros((0,), dtype=np.float32),
        "advanced_seconds": float(steps) * 0.02,
    }


def _build_grid(
    events: list[dict[str, Any]],
    *,
    num_streams: int,
    steps: int,
    obs_dim: int,
    act_dim: int,
    policy_version: int = 1,
    bootstrap_done_at_max_steps: bool = False,
) -> Grid:
    g = Grid(
        steps=steps,
        first_episode=0,
        observation=(("obs", obs_dim),),
        envs=num_streams,
        action_dim=act_dim,
        critic_dim=0,
        terms=None,
        max_steps=10,
        store_policy_mean=True,
        store_driver=True,
        store_terminal=True,
        bootstrap_done_at_max_steps=bootstrap_done_at_max_steps,
    )
    for ev in events:
        g.add(ev)
    g.finish(steps)
    g.policy_version = policy_version
    return g


class CleanRlPpoAdapterTest(unittest.TestCase):
    def test_rollout_parity_and_immutable_behavior_policy_after_mutation(self) -> None:
        obs_dim, act_dim, t_steps, n_envs = 5, 3, 6, 2
        gamma = 0.99
        torch.manual_seed(7)
        agent_stock = _TestPpoAgent(obs_dim, act_dim)
        agent_native = copy.deepcopy(agent_stock)
        spec = _synthetic_spec(obs_dim, act_dim)
        adapter = CleanRlPpoAdapter(spec, gamma=gamma)
        frozen_policy = adapter.freeze_actor(
            agent_native.actor_mean, agent_native.actor_logstd, version=1
        )

        rng = np.random.default_rng(123)
        e0 = _piece_event(
            episode=0,
            t0=0,
            steps=3,
            outcome=superdex_lab_py.FAILURE,
            policy_version=1,
            obs_dim=obs_dim,
            act_dim=act_dim,
            rng=rng,
            agent=agent_stock,
        )
        e2 = _piece_event(
            episode=2,
            t0=0,
            steps=3,
            outcome=superdex_lab_py.RUNNING,
            policy_version=1,
            obs_dim=obs_dim,
            act_dim=act_dim,
            rng=rng,
            agent=agent_stock,
        )
        e1 = _piece_event(
            episode=1,
            t0=0,
            steps=2,
            outcome=superdex_lab_py.TIME_LIMIT,
            policy_version=1,
            obs_dim=obs_dim,
            act_dim=act_dim,
            rng=rng,
            agent=agent_stock,
        )
        e3 = _piece_event(
            episode=3,
            t0=0,
            steps=4,
            outcome=superdex_lab_py.RUNNING,
            policy_version=1,
            obs_dim=obs_dim,
            act_dim=act_dim,
            rng=rng,
            agent=agent_stock,
        )
        batch = _build_grid(
            [e1, e0, e3, e2],
            num_streams=n_envs,
            steps=t_steps,
            obs_dim=obs_dim,
            act_dim=act_dim,
            policy_version=1,
        )

        step_obs = np.stack(
            [
                np.concatenate([e0["observation"][:3], e2["observation"][:3]], axis=0),
                np.concatenate([e1["observation"][:2], e3["observation"][:4]], axis=0),
            ],
            axis=1,
        )
        step_act = np.stack(
            [
                np.concatenate([e0["action"], e2["action"]], axis=0),
                np.concatenate([e1["action"], e3["action"]], axis=0),
            ],
            axis=1,
        )
        step_rew = np.stack(
            [
                np.concatenate([e0["reward"], e2["reward"]], axis=0),
                np.concatenate([e1["reward"], e3["reward"]], axis=0),
            ],
            axis=1,
        )
        step_done_after = np.zeros((t_steps, n_envs), dtype=np.float32)
        step_done_after[2, 0] = 1.0
        step_done_after[1, 1] = 1.0

        s_obs = torch.zeros((t_steps, n_envs, obs_dim))
        s_act = torch.zeros((t_steps, n_envs, act_dim))
        s_logp = torch.zeros((t_steps, n_envs))
        s_rew = torch.zeros((t_steps, n_envs))
        s_dones = torch.zeros((t_steps, n_envs))
        s_vals = torch.zeros((t_steps, n_envs))
        cur_done = torch.ones(n_envs)
        for t in range(t_steps):
            o_t = torch.as_tensor(step_obs[t])
            a_t = torch.as_tensor(step_act[t])
            s_obs[t] = o_t
            s_dones[t] = cur_done
            with torch.no_grad():
                _, lp_t, _, v_t = agent_stock.get_action_and_value(o_t, a_t)
            s_act[t] = a_t
            s_logp[t] = lp_t
            s_vals[t] = v_t.reshape(-1)
            r_t = torch.as_tensor(step_rew[t].copy())
            if t == 1:
                with torch.no_grad():
                    tv = agent_stock.get_value(
                        torch.as_tensor(e1["observation"][-1]).unsqueeze(0)
                    ).item()
                r_t[1] += gamma * tv
            s_rew[t] = r_t
            cur_done = torch.as_tensor(step_done_after[t])

        stock_rollout = CleanRlPpoRollout(
            obs=s_obs,
            actions=s_act,
            logprobs=s_logp,
            rewards=s_rew,
            dones=s_dones,
            values=s_vals,
            next_obs=torch.as_tensor(
                np.stack([e2["observation"][-1], e3["observation"][-1]], axis=0)
            ),
            next_done=cur_done,
            policy_version=1,
        )

        # Change actor weights and logstd after freeze; logprobs must still match the snapshot.
        with torch.no_grad():
            agent_native.actor_logstd.add_(math.log(2.0))
            for p in agent_native.actor_mean.parameters():
                p.zero_()

        native_rollout = adapter.batch_to_rollout(
            batch, agent_native.get_value, frozen_policy
        )
        torch.testing.assert_close(
            native_rollout.obs, stock_rollout.obs, atol=0, rtol=0
        )
        torch.testing.assert_close(
            native_rollout.logprobs, stock_rollout.logprobs, atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            native_rollout.values, stock_rollout.values, atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            native_rollout.rewards, stock_rollout.rewards, atol=1e-6, rtol=1e-5
        )
        adv_s, ret_s = _compute_gae(agent_stock.get_value, stock_rollout, gamma=gamma)
        adv_n, ret_n = _compute_gae(agent_native.get_value, native_rollout, gamma=gamma)
        torch.testing.assert_close(adv_n, adv_s, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(ret_n, ret_s, atol=1e-6, rtol=1e-5)

        # Passing a policy with mismatched version must fail fast.
        wrong_ver_policy = adapter.freeze_actor(
            agent_stock.actor_mean, agent_stock.actor_logstd, version=99
        )
        with self.assertRaisesRegex(ValueError, "policy_version"):
            adapter.batch_to_rollout(batch, agent_native.get_value, wrong_ver_policy)

    def test_nonfinite_transition_masked_by_default(self) -> None:
        obs_dim, act_dim = 5, 3
        torch.manual_seed(9)
        agent = _TestPpoAgent(obs_dim, act_dim, hidden_dims=(16,))
        adapter = CleanRlPpoAdapter(_synthetic_spec(obs_dim, act_dim))
        policy = adapter.freeze_actor(agent.actor_mean, agent.actor_logstd, version=1)
        rng = np.random.default_rng(9)
        bad_obs = rng.standard_normal((4, obs_dim)).astype(np.float32)
        bad_obs[2, :] = np.nan
        bad_ev = _piece_event(
            episode=0,
            t0=0,
            steps=3,
            outcome=superdex_lab_py.NONFINITE,
            policy_version=1,
            obs_dim=obs_dim,
            act_dim=act_dim,
            rng=rng,
            agent=agent,
            valid_override=np.array([1, 1, 0], dtype=np.uint8),
            obs_override=bad_obs,
        )
        good_ev = _piece_event(
            episode=1,
            t0=0,
            steps=3,
            outcome=superdex_lab_py.RUNNING,
            policy_version=1,
            obs_dim=obs_dim,
            act_dim=act_dim,
            rng=rng,
            agent=agent,
        )
        batch = _build_grid(
            [bad_ev, good_ev],
            num_streams=2,
            steps=3,
            obs_dim=obs_dim,
            act_dim=act_dim,
            policy_version=1,
        )
        rollout = adapter.batch_to_rollout(batch, agent.get_value, policy)
        self.assertEqual(rollout.nonfinite_count, 1)
        assert rollout.valid_mask is not None
        self.assertFalse(bool(rollout.valid_mask[2, 0]))
        self.assertEqual(float(rollout.rewards[2, 0].item()), 0.0)
        self.assertTrue(torch.isfinite(rollout.obs).all())
        self.assertTrue(torch.isfinite(rollout.logprobs).all())

        # Check that a bad step at t=1 does not leak into GAE at t=0.
        two_step = _piece_event(
            episode=0,
            t0=0,
            steps=2,
            outcome=superdex_lab_py.NONFINITE,
            policy_version=1,
            obs_dim=obs_dim,
            act_dim=act_dim,
            rng=rng,
            agent=agent,
            valid_override=np.array([1, 0], dtype=np.uint8),
        )
        two_step["reward"] = np.array([2.5, 99.0], dtype=np.float32)
        b2 = _build_grid(
            [two_step],
            num_streams=1,
            steps=2,
            obs_dim=obs_dim,
            act_dim=act_dim,
            policy_version=1,
        )
        # With V = 10.0, adv[0] must equal r0 - V0 = -7.5 (no leak from t=1).
        r2 = adapter.batch_to_rollout(
            b2, lambda x: torch.full((x.shape[0], 1), 10.0), policy
        )
        adv2, ret2 = _compute_gae(
            lambda x: torch.full((x.shape[0], 1), 10.0), r2, gamma=0.99, lam=0.95
        )
        self.assertAlmostEqual(float(adv2[0, 0].item()), 2.5 - 10.0, places=5)
        self.assertAlmostEqual(float(ret2[0, 0].item()), 2.5, places=5)

    def test_rejects_unversioned_tanh_scale_and_non_policy_driver(self) -> None:
        obs_dim, act_dim = 5, 3
        torch.manual_seed(11)
        agent = _TestPpoAgent(obs_dim, act_dim, hidden_dims=(8,))
        adapter = CleanRlPpoAdapter(_synthetic_spec(obs_dim, act_dim))
        p_auto = adapter.freeze_actor(agent.actor_mean, agent.actor_logstd)
        self.assertEqual(p_auto.version, 1)

        rng = np.random.default_rng(11)
        ev = _piece_event(
            episode=0,
            t0=0,
            steps=2,
            outcome=superdex_lab_py.RUNNING,
            policy_version=1,
            obs_dim=obs_dim,
            act_dim=act_dim,
            rng=rng,
            agent=agent,
        )
        batch = _build_grid(
            [ev],
            num_streams=1,
            steps=2,
            obs_dim=obs_dim,
            act_dim=act_dim,
            policy_version=1,
        )

        # Unversioned NativePolicy rejected.
        unversioned = NativePolicy(
            mlp=p_auto.mlp, action_std=p_auto.action_std, version=None
        )
        with self.assertRaisesRegex(ValueError, "explicit positive `version`"):
            adapter.batch_to_rollout(batch, agent.get_value, unversioned)

        # tanh_scale NativePolicy rejected.
        squashed = NativePolicy(
            mlp=p_auto.mlp,
            action_std=p_auto.action_std,
            tanh_scale=(1.0,) * act_dim,
            version=1,
        )
        with self.assertRaisesRegex(ValueError, "tanh_scale"):
            adapter.batch_to_rollout(batch, agent.get_value, squashed)

        # Finite non-policy-driven transition rejected.
        ev_expert = copy.deepcopy(ev)
        ev_expert["driver"] = np.array(
            [superdex_lab_py.DRIVER_POLICY, superdex_lab_py.DRIVER_EXPERT],
            dtype=np.uint8,
        )
        batch_expert = _build_grid(
            [ev_expert],
            num_streams=1,
            steps=2,
            obs_dim=obs_dim,
            act_dim=act_dim,
            policy_version=1,
        )
        with self.assertRaisesRegex(ValueError, "DRIVER_POLICY"):
            adapter.batch_to_rollout(batch_expert, agent.get_value, p_auto)

        # Reject reused explore versions, but allow eval (explore=False) to reuse them.
        with self.assertRaisesRegex(ValueError, "already issued"):
            adapter.freeze_actor(
                agent.actor_mean, agent.actor_logstd, explore=True, version=1
            )
        eval_snap = adapter.freeze_actor(
            agent.actor_mean, agent.actor_logstd, explore=False, version=1
        )
        self.assertEqual(eval_snap.action_std, ())

        # Editing the caller's action_scale array must not change the adapter's copy.
        caller_scale = np.array([2.0, 2.0, 2.0], dtype=np.float32)
        scaled_adapter = CleanRlPpoAdapter(
            _synthetic_spec(obs_dim, act_dim), action_scale=caller_scale
        )
        caller_scale[:] = 99.0
        np.testing.assert_array_equal(
            scaled_adapter.action_scale, np.array([2.0, 2.0, 2.0], dtype=np.float32)
        )
        with self.assertRaises(ValueError):
            scaled_adapter.action_scale[0] = 5.0

        # M-3: bootstrap_timeouts=True rejects a Grid built without store_terminal=True.
        g_no_term = Grid(
            steps=2,
            first_episode=0,
            observation=(("obs", obs_dim),),
            envs=1,
            action_dim=act_dim,
            critic_dim=0,
            terms=None,
            store_policy_mean=True,
            store_driver=True,
            store_terminal=False,
        )
        g_no_term.add(ev)
        g_no_term.finish(2)
        g_no_term.policy_version = 1
        with self.assertRaisesRegex(ValueError, "store_terminal=True"):
            adapter.batch_to_rollout(g_no_term, agent.get_value, p_auto)

        # M-5: NaN reward on a transition_valid=True row is sanitized to 0.0 and counted.
        ev_nan_rew = copy.deepcopy(ev)
        ev_nan_rew["reward"] = np.array([1.5, float("nan")], dtype=np.float32)
        g_nan_rew = _build_grid(
            [ev_nan_rew],
            num_streams=1,
            steps=2,
            obs_dim=obs_dim,
            act_dim=act_dim,
            policy_version=1,
        )
        r_nan = adapter.batch_to_rollout(g_nan_rew, agent.get_value, p_auto)
        self.assertEqual(r_nan.nonfinite_count, 0)
        self.assertEqual(r_nan.nonfinite_rewards, 1)
        self.assertTrue(torch.isfinite(r_nan.rewards).all())
        self.assertEqual(float(r_nan.rewards[1, 0].item()), 0.0)

    def test_live_reach_ppo_collection_with_asymmetric_critic(self) -> None:
        lab = reach_lab_path()
        torch.manual_seed(3)
        with RolloutSampler(lab, num_streams=4, workers=2, seed=5) as sampler:
            agent = _TestPpoAgent(
                sampler.spec.observation_dim,
                sampler.spec.action_dim,
                hidden_dims=(32, 32),
                critic_obs_dim=sampler.spec.critic_dim,
            )
            adapter = CleanRlPpoAdapter(sampler.spec, use_critic_obs=True)
            policy = adapter.freeze_actor(
                agent.actor_mean, agent.actor_logstd, version=1
            )
            grid = sampler.sample_grid(policy, steps_per_stream=24)
            rollout = adapter.batch_to_rollout(grid, agent.get_value, policy)
            self.assertEqual(rollout.obs.shape, (24, 4, sampler.spec.observation_dim))
            assert rollout.critic_obs is not None
            self.assertEqual(rollout.critic_obs.shape, (24, 4, sampler.spec.critic_dim))
            self.assertTrue(torch.isfinite(rollout.logprobs).all())


class CleanRlSacAdapterTest(unittest.TestCase):
    def test_live_reach_sac_export_parity_and_transitions(self) -> None:
        lab = reach_lab_path()
        torch.manual_seed(19)
        with RolloutSampler(lab, num_streams=4, workers=2, seed=11) as sampler:
            obs_dim = sampler.spec.observation_dim
            act_dim = sampler.spec.action_dim
            trunk = nn.Sequential(
                nn.Linear(obs_dim, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU()
            )
            fc_mean = nn.Linear(32, act_dim)
            fc_logstd = nn.Linear(32, act_dim)
            scale = torch.full((act_dim,), 0.8)
            bias = torch.full((act_dim,), -0.05)

            adapter = CleanRlSacAdapter(sampler.spec)
            policy = adapter.freeze_actor(
                trunk,
                fc_mean,
                fc_logstd,
                action_scale=scale,
                action_bias=bias,
                log_std_min=DEFAULT_SAC_LOG_STD_MIN,
                log_std_max=DEFAULT_SAC_LOG_STD_MAX,
                explore=True,
                version=1,
            )
            batch = sampler.sample(policy, steps_per_stream=30)
            tr = adapter.batch_to_transitions(batch)
            self.assertEqual(tr.size, 120)
            self.assertIsNone(tr.critic)
            self.assertIsNone(tr.episode)
            assert tr.policy_mean is not None
            with torch.no_grad():
                expected_mean = (
                    torch.tanh(fc_mean(trunk(torch.as_tensor(tr.obs)))) * scale + bias
                )
            np.testing.assert_allclose(
                tr.policy_mean, expected_mean.numpy(), atol=1e-5, rtol=1e-5
            )
            self.assertFalse((tr.terminated & tr.truncated).any())

    def test_freeze_actor_forwards_obs_norm_and_clip(self) -> None:
        torch.manual_seed(17)
        with RolloutSampler(
            reach_lab_path(), num_streams=2, workers=1, seed=17
        ) as sampler:
            obs_dim = sampler.spec.observation_dim
            act_dim = sampler.spec.action_dim
            obs_mean = torch.linspace(-0.2, 0.2, obs_dim)
            obs_std = torch.linspace(0.5, 1.5, obs_dim)
            obs_clip = 0.75

            ppo_actor = nn.Sequential(
                nn.Linear(obs_dim, 16), nn.Tanh(), nn.Linear(16, act_dim)
            )
            ppo_logstd = torch.full((act_dim,), -1.0)
            ppo_adapter = CleanRlPpoAdapter(sampler.spec)
            ppo_policy = ppo_adapter.freeze_actor(
                ppo_actor,
                ppo_logstd,
                obs_mean=obs_mean,
                obs_std=obs_std,
                obs_clip=obs_clip,
                explore=True,
                version=1,
            )
            grid = sampler.sample_grid(ppo_policy, steps_per_stream=6)
            assert grid.policy_mean is not None
            raw_obs = torch.as_tensor(grid.obs)
            norm_obs = ((raw_obs - obs_mean) / obs_std).clamp(-obs_clip, obs_clip)
            with torch.no_grad():
                expected_ppo = ppo_actor(norm_obs).numpy()
            np.testing.assert_allclose(
                grid.policy_mean, expected_ppo, atol=1e-5, rtol=1e-5
            )

            trunk = nn.Sequential(nn.Linear(obs_dim, 16), nn.ReLU())
            fc_mean = nn.Linear(16, act_dim)
            fc_logstd = nn.Linear(16, act_dim)
            sac_adapter = CleanRlSacAdapter(sampler.spec)
            sac_policy = sac_adapter.freeze_actor(
                trunk,
                fc_mean,
                fc_logstd,
                obs_mean=obs_mean,
                obs_std=obs_std,
                obs_clip=obs_clip,
                explore=True,
                version=1,
            )
            batch = sampler.sample(sac_policy, steps_per_stream=6)
            tr = sac_adapter.batch_to_transitions(batch)
            assert tr.policy_mean is not None
            tr_norm = ((torch.as_tensor(tr.obs) - obs_mean) / obs_std).clamp(
                -obs_clip, obs_clip
            )
            with torch.no_grad():
                expected_sac = torch.tanh(fc_mean(trunk(tr_norm))).numpy()
            np.testing.assert_allclose(
                tr.policy_mean, expected_sac, atol=1e-5, rtol=1e-5
            )
