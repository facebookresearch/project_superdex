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

"""Deterministic contract, sample_grid, recovery, exporter parity, and real-Collector tests for RolloutSampler."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import superdex_lab_py
import torch
from examples.integrations.export import export_torch_mlp
from examples.integrations.labs import lab_path
from examples.integrations.sampler import (
    assemble_rollout_batch,
    EpisodePiece,
    EVAL_FIRST,
    NativePolicy,
    RolloutSampler,
    SamplerSpec,
)
from torch import nn


def reach_lab_path() -> str:
    return lab_path("reach_fr3_2f85")


def _make_event(
    *,
    episode: int,
    t0: int,
    steps: int,
    outcome: int,
    policy_version: int,
    obs_dim: int = 4,
    critic_dim: int = 3,
    act_dim: int = 2,
    action_override: np.ndarray | None = None,
    valid_override: np.ndarray | None = None,
    policy_mean_override: np.ndarray | None = None,
    include_policy_mean: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed + episode * 100 + t0)
    obs = rng.standard_normal((steps + 1, obs_dim)).astype(np.float32)
    critic = rng.standard_normal((steps + 1, critic_dim)).astype(np.float32)
    action = (
        action_override.astype(np.float32)
        if action_override is not None
        else rng.standard_normal((steps, act_dim)).astype(np.float32)
    )
    if not include_policy_mean:
        policy_mean = None
    elif policy_mean_override is not None:
        policy_mean = policy_mean_override.astype(np.float32)
    else:
        policy_mean = (action * 0.5).astype(np.float32)
    valid = (
        valid_override.astype(np.uint8)
        if valid_override is not None
        else np.ones(steps, dtype=np.uint8)
    )
    reward = rng.standard_normal(steps).astype(np.float32)
    return {
        "kind": "record",
        "episode": episode,
        "t0": t0,
        "steps": steps,
        "policy_version": policy_version,
        "window": 0,
        "outcome": outcome,
        "failure": "fault" if outcome == superdex_lab_py.FAILURE else "",
        "non_finite": "state" if outcome == superdex_lab_py.NONFINITE else "",
        "observation": obs,
        "critic": critic,
        "record": np.zeros((steps + 1, 0), dtype=np.float32),
        "action": action,
        "policy_mean": policy_mean,
        "expert": None,
        "driver": np.full(steps, superdex_lab_py.DRIVER_POLICY, dtype=np.uint8),
        "transition_valid": valid,
        "reward": reward,
        "reward_terms": np.zeros((steps, 0), dtype=np.float32),
        "metrics": np.zeros((steps, 0), dtype=np.float32),
        "curriculum": np.zeros((0,), dtype=np.float32),
        "advanced_seconds": float(steps) * 0.02,
    }


def _complete(
    *,
    decisions: int,
    policy_version: int,
    status: str = "complete",
    window: int = 0,
) -> dict[str, Any]:
    return {
        "kind": "complete",
        "status": status,
        "policy_version": policy_version,
        "window": window,
        "decisions": decisions,
        "advanced_seconds": float(decisions) * 0.02,
        "allocated_training_episode_highwater": 10,
        "failure": "" if status == "complete" else "cancelled",
    }


class _FakeCollector:
    """Minimal scripted Collector double for testing sample_grid, timeout, closed, and recovery."""

    def __init__(
        self,
        pop_sequence: list[Any],
        *,
        closed_on_none: bool = False,
        critic_dim: int = 0,
        max_steps: int = 10,
    ) -> None:
        self.observation_names = ["obs"]
        self.observation_widths = [4]
        self.action_names = ["act"]
        self.action_widths = [2]
        self.critic_names = ["crit"] if critic_dim > 0 else []
        self.critic_widths = [critic_dim] if critic_dim > 0 else []
        self.record_names: list[str] = []
        self.record_widths: list[int] = []
        self.observation_signatures = [""]
        self.reward_names: list[str] = []
        self.metric_names: list[str] = []
        self.curriculum_names: list[str] = []
        self.global_defaults: list[float] = []
        self.max_steps = max_steps
        self.control_hz = 50
        self.physics_hz = 500
        self.closed = False
        self._closed_on_none = closed_on_none
        self._pops = list(pop_sequence)
        self.stopped = False

    def global_names(self) -> list[str]:
        return []

    def set_policy(self, *args: Any, **kwargs: Any) -> None:
        pass

    def open_stream(self, first_episode: int, envs: int) -> None:
        pass

    def start(self, first_episode: int, count: int) -> None:
        pass

    def start_window(self, steps_per_env: int, balance_from: int = 0) -> int:
        return 0

    def stop_window(self) -> bool:
        self.stopped = True
        return True

    def pop_event(self, timeout: float = 600.0) -> Any:
        if not self._pops:
            return None
        ev = self._pops.pop(0)
        if ev is None and self._closed_on_none:
            self.closed = True
        return ev

    def close(self) -> None:
        self.closed = True


class RolloutBatchContractTest(unittest.TestCase):
    def test_interleaved_streams_transitions_and_sample_grid_parity(self) -> None:
        out_of_range_act = np.array([[5.5, -4.2], [0.1, -0.2]], dtype=np.float32)
        e0 = _make_event(
            episode=0, t0=0, steps=3, outcome=superdex_lab_py.FAILURE, policy_version=3
        )
        e1 = _make_event(
            episode=1,
            t0=0,
            steps=2,
            outcome=superdex_lab_py.TIME_LIMIT,
            policy_version=3,
            action_override=out_of_range_act,
        )
        e2 = _make_event(
            episode=2, t0=0, steps=3, outcome=superdex_lab_py.RUNNING, policy_version=3
        )
        e3 = _make_event(
            episode=3, t0=0, steps=4, outcome=superdex_lab_py.RUNNING, policy_version=3
        )
        batch = assemble_rollout_batch(
            [e1, e0, e3, e2],
            _complete(decisions=12, policy_version=3),
            num_streams=2,
            first_episode=0,
            obs_dim=4,
            action_dim=2,
            critic_dim=3,
            expected_policy_version=3,
            expected_steps_per_stream=6,
            max_steps=3,
        )
        self.assertEqual(batch.decisions, 12)
        self.assertEqual([p.episode for p in batch.pieces], [0, 2, 1, 3])
        self.assertTrue(batch.all_valid)
        self.assertTrue(
            np.shares_memory(batch.pieces[0].observation, e0["observation"])
        )

        tr = batch.as_transitions()
        self.assertEqual(tr.size, 12)
        np.testing.assert_array_equal(tr.next_obs[2], e0["observation"][-1])
        self.assertFalse(np.allclose(tr.next_obs[2], e2["observation"][0]))
        self.assertTrue(tr.terminated[2])
        self.assertFalse(tr.truncated[2])
        np.testing.assert_array_equal(tr.next_obs[7], e1["observation"][-1])
        self.assertFalse(tr.terminated[7])
        self.assertTrue(tr.truncated[7])
        np.testing.assert_array_equal(tr.action[6], out_of_range_act[0])

        tr_min = batch.as_transitions(include_critic=False, include_metadata=False)
        self.assertIsNone(tr_min.critic)
        self.assertIsNone(tr_min.episode)
        self.assertEqual(tr_min.size, 12)

        # Check sample_grid() with bootstrap_done_at_max_steps False vs True.
        policy = NativePolicy(path="dummy.superdex_policy", version=3)
        fake_gym = _FakeCollector(
            [e1, e0, e3, e2, _complete(decisions=12, policy_version=3)],
            critic_dim=3,
            max_steps=3,
        )
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=2,
            workers=1,
            collector_factory=lambda *a, **kw: fake_gym,
        ) as sampler:
            grid = sampler.sample_grid(
                policy, steps_per_stream=6, bootstrap_done_at_max_steps=False
            )
            self.assertEqual(grid.policy_version, 3)
            self.assertFalse(grid.ragged)
            self.assertTrue(grid.taken.all())
            self.assertFalse(bool(grid.time_out[2, 0]))
            self.assertTrue(bool(grid.time_out[1, 1]))
            np.testing.assert_array_equal(
                grid.terminal_obs[(2, 0)], e0["observation"][-1]
            )
            np.testing.assert_array_equal(
                grid.terminal_critic[(2, 0)], e0["critic"][-1]
            )
            # terminal_obs is an owned copy, never pinning the input event buffer.
            self.assertFalse(
                np.shares_memory(grid.terminal_obs[(2, 0)], e0["observation"])
            )
            self.assertEqual(sampler._in_flight_events, [])
            self.assertEqual(sampler._in_flight_cursor_facts, [])

        fake_rsl = _FakeCollector(
            [e1, e0, e3, e2, _complete(decisions=12, policy_version=3)],
            critic_dim=3,
            max_steps=3,
        )
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=2,
            workers=1,
            collector_factory=lambda *a, **kw: fake_rsl,
        ) as sampler:
            grid_rsl = sampler.sample_grid(
                policy, steps_per_stream=6, bootstrap_done_at_max_steps=True
            )
            self.assertTrue(bool(grid_rsl.time_out[2, 0]))

    def test_sample_grid_abort_recovery_preserves_pre_timeout_cursor_facts(
        self,
    ) -> None:
        # Stream 0 sends a piece before a timeout; abort_window drains stream 1
        # and must advance both stream cursors.
        e0 = _make_event(
            episode=0,
            t0=0,
            steps=2,
            outcome=superdex_lab_py.RUNNING,
            policy_version=1,
            critic_dim=0,
        )
        e1 = _make_event(
            episode=1,
            t0=0,
            steps=2,
            outcome=superdex_lab_py.RUNNING,
            policy_version=1,
            critic_dim=0,
        )
        e0_next = _make_event(
            episode=0,
            t0=2,
            steps=2,
            outcome=superdex_lab_py.RUNNING,
            policy_version=2,
            critic_dim=0,
        )
        e1_next = _make_event(
            episode=1,
            t0=2,
            steps=2,
            outcome=superdex_lab_py.RUNNING,
            policy_version=2,
            critic_dim=0,
        )
        fake = _FakeCollector(
            [
                e0,
                None,  # timeout mid-drain after stream 0 already arrived
                e1,
                _complete(decisions=4, policy_version=1),
                e0_next,
                e1_next,
                _complete(decisions=4, policy_version=2),
            ]
        )
        p1 = NativePolicy(path="dummy.superdex_policy", version=1)
        p2 = NativePolicy(path="dummy.superdex_policy", version=2)
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=2,
            workers=1,
            collector_factory=lambda *a, **kw: fake,
        ) as sampler:
            with self.assertRaises(TimeoutError):
                sampler.sample_grid(p1, steps_per_stream=2, timeout_s=0.01)
            self.assertTrue(sampler.poisoned)
            # Only 4-scalar facts retained — zero raw event dicts!
            self.assertEqual(sampler._in_flight_events, [])
            self.assertEqual(len(sampler._in_flight_cursor_facts), 1)
            sampler.abort_window(timeout_s=1.0)
            self.assertFalse(sampler.poisoned)
            g2 = sampler.sample_grid(p2, steps_per_stream=2)
            self.assertEqual(int(g2.episode_step[0, 0]), 2)
            self.assertEqual(int(g2.episode_step[0, 1]), 2)

    def test_nonfinite_and_invalid_filters_are_independent_and_preserve_means(
        self,
    ) -> None:
        bad = _make_event(
            episode=0,
            t0=0,
            steps=3,
            outcome=superdex_lab_py.NONFINITE,
            policy_version=1,
            valid_override=np.array([1, 1, 0], dtype=np.uint8),
            include_policy_mean=False,
        )
        good = _make_event(
            episode=1, t0=0, steps=3, outcome=superdex_lab_py.RUNNING, policy_version=1
        )
        batch = assemble_rollout_batch(
            [bad, good],
            _complete(decisions=6, policy_version=1),
            num_streams=2,
            first_episode=0,
            obs_dim=4,
            action_dim=2,
            critic_dim=3,
            expected_policy_version=1,
            expected_steps_per_stream=3,
        )
        self.assertTrue(batch.has_nonfinite)
        self.assertEqual(batch.nonfinite_decisions, 1)
        # Defaults drop NONFINITE runs and bad steps.
        tr_default = batch.as_transitions()
        self.assertEqual(tr_default.size, 3)
        self.assertIsNotNone(tr_default.policy_mean)
        assert tr_default.episode is not None
        self.assertTrue((tr_default.episode == 1).all())

        # Keep valid steps that come before a bad last step.
        tr_inv = batch.as_transitions(
            drop_nonfinite_episodes=False, drop_invalid_transitions=True
        )
        self.assertEqual(tr_inv.size, 5)
        self.assertIsNone(tr_inv.policy_mean)  # bad piece has include_policy_mean=False
        # Filtered-empty batch keeps (0, action_dim) policy_mean when source pieces had means.
        only_good = assemble_rollout_batch(
            [good],
            _complete(decisions=3, policy_version=1),
            num_streams=1,
            first_episode=1,
            obs_dim=4,
            action_dim=2,
            critic_dim=3,
            expected_policy_version=1,
            expected_steps_per_stream=3,
        )
        good_expert = _make_event(
            episode=1, t0=0, steps=3, outcome=superdex_lab_py.RUNNING, policy_version=1
        )
        good_expert["driver"] = np.full(
            3, superdex_lab_py.DRIVER_EXPERT, dtype=np.uint8
        )
        expert_batch = assemble_rollout_batch(
            [good_expert],
            _complete(decisions=3, policy_version=1),
            num_streams=1,
            first_episode=1,
            obs_dim=4,
            action_dim=2,
            critic_dim=3,
            expected_policy_version=1,
            expected_steps_per_stream=3,
        )
        tr_empty = expert_batch.as_transitions(require_policy_driver=True)
        self.assertEqual(tr_empty.size, 0)
        assert tr_empty.policy_mean is not None
        self.assertEqual(tr_empty.policy_mean.shape, (0, 2))
        self.assertEqual(only_good.as_transitions().size, 3)

    def test_rejects_wrong_version_out_of_order_and_failed_complete(self) -> None:
        e0 = _make_event(
            episode=0, t0=0, steps=2, outcome=superdex_lab_py.SUCCESS, policy_version=1
        )
        e2 = _make_event(
            episode=2, t0=0, steps=2, outcome=superdex_lab_py.RUNNING, policy_version=1
        )
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            assemble_rollout_batch(
                [e2, e0],
                _complete(decisions=4, policy_version=1),
                num_streams=2,
                first_episode=0,
                obs_dim=4,
                action_dim=2,
                critic_dim=3,
                expected_policy_version=1,
                allow_ragged=True,
            )
        wrong_ver = _make_event(
            episode=0, t0=0, steps=2, outcome=superdex_lab_py.RUNNING, policy_version=99
        )
        with self.assertRaisesRegex(ValueError, "policy_version"):
            assemble_rollout_batch(
                [wrong_ver],
                _complete(decisions=2, policy_version=1),
                num_streams=1,
                first_episode=0,
                obs_dim=4,
                action_dim=2,
                critic_dim=3,
                expected_policy_version=1,
                expected_steps_per_stream=2,
            )
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            assemble_rollout_batch(
                [e0],
                _complete(decisions=2, policy_version=1, status="cancelled"),
                num_streams=1,
                first_episode=0,
                obs_dim=4,
                action_dim=2,
                critic_dim=3,
                expected_policy_version=1,
            )

    def test_poison_on_timeout_and_recovery_via_abort_window(self) -> None:
        e0 = _make_event(
            episode=0,
            t0=0,
            steps=2,
            outcome=superdex_lab_py.RUNNING,
            policy_version=1,
            critic_dim=0,
        )
        e0_next = _make_event(
            episode=0,
            t0=2,
            steps=2,
            outcome=superdex_lab_py.RUNNING,
            policy_version=2,
            critic_dim=0,
        )
        fake = _FakeCollector(
            [
                None,
                e0,
                _complete(decisions=2, policy_version=1),
                e0_next,
                _complete(decisions=2, policy_version=2),
            ]
        )
        policy = NativePolicy(path="dummy.superdex_policy")
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=1,
            workers=1,
            collector_factory=lambda *a, **kw: fake,
        ) as sampler:
            with self.assertRaises(TimeoutError):
                sampler.sample(policy, steps_per_stream=2, timeout_s=0.01)
            self.assertTrue(sampler.poisoned)
            with self.assertRaisesRegex(RuntimeError, "poisoned"):
                sampler.sample(policy, steps_per_stream=2)
            sampler.abort_window(timeout_s=1.0)
            self.assertFalse(sampler.poisoned)
            b2 = sampler.sample(policy, steps_per_stream=2)
            self.assertEqual(b2.pieces[0].t0, 2)

    def test_abort_window_after_post_complete_validation_error_and_eval_timeout(
        self,
    ) -> None:
        e0_short = _make_event(
            episode=0,
            t0=0,
            steps=1,
            outcome=superdex_lab_py.RUNNING,
            policy_version=1,
            critic_dim=0,
        )
        e0_next = _make_event(
            episode=0,
            t0=1,
            steps=2,
            outcome=superdex_lab_py.RUNNING,
            policy_version=2,
            critic_dim=0,
        )
        fake = _FakeCollector(
            [
                e0_short,
                _complete(decisions=1, policy_version=1),
                e0_next,
                _complete(decisions=2, policy_version=2),
            ]
        )
        policy = NativePolicy(path="dummy.superdex_policy")
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=1,
            workers=1,
            collector_factory=lambda *a, **kw: fake,
        ) as sampler:
            with self.assertRaisesRegex(ValueError, "expected 2"):
                sampler.sample(policy, steps_per_stream=2)
            self.assertTrue(sampler.poisoned)
            sampler.abort_window(timeout_s=0.01)
            self.assertFalse(sampler.poisoned)
            b2 = sampler.sample(policy, steps_per_stream=2)
            self.assertEqual(b2.pieces[0].t0, 1)

        eval_ev = _make_event(
            episode=EVAL_FIRST,
            t0=0,
            steps=3,
            outcome=superdex_lab_py.TIME_LIMIT,
            policy_version=1,
            critic_dim=0,
        )
        train_ev = _make_event(
            episode=0,
            t0=0,
            steps=2,
            outcome=superdex_lab_py.RUNNING,
            policy_version=2,
            critic_dim=0,
        )
        fake_eval = _FakeCollector(
            [
                None,
                eval_ev,
                _complete(decisions=3, policy_version=1),
                train_ev,
                _complete(decisions=2, policy_version=2),
            ]
        )
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=1,
            workers=1,
            collector_factory=lambda *a, **kw: fake_eval,
        ) as sampler:
            with self.assertRaisesRegex(ValueError, "EVAL_FIRST"):
                sampler.evaluate(policy, first_episode=1_000, count=1)
            with self.assertRaises(TimeoutError):
                sampler.evaluate(
                    policy, first_episode=EVAL_FIRST, count=1, timeout_s=0.01
                )
            sampler.abort_window(timeout_s=1.0)
            b = sampler.sample(policy, steps_per_stream=2)
            self.assertEqual(b.pieces[0].episode, 0)
            self.assertEqual(b.pieces[0].t0, 0)

        with self.assertRaisesRegex(ValueError, "EVAL_FIRST"):
            RolloutSampler(
                "unused.superdex_lab",
                num_streams=1,
                workers=1,
                first_episode=EVAL_FIRST,
                collector_factory=lambda *a, **kw: _FakeCollector([]),
            )

    def test_closed_collector_raises_runtime_error_not_timeout(self) -> None:
        fake = _FakeCollector([None], closed_on_none=True)
        policy = NativePolicy(path="dummy.superdex_policy")
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=1,
            workers=1,
            collector_factory=lambda *a, **kw: fake,
        ) as sampler:
            with self.assertRaisesRegex(RuntimeError, "closed unexpectedly"):
                sampler.sample(policy, steps_per_stream=2, timeout_s=1.0)

    def test_native_policy_validation(self) -> None:
        with self.assertRaises(ValueError):
            NativePolicy(path="a.superdex_policy", expert_fraction=1.5)
        with self.assertRaises(ValueError):
            NativePolicy(path="a.superdex_policy", teacher_episode_fraction=-0.1)


class ExportTorchMlpTest(unittest.TestCase):
    def _spec(self, obs_dim: int = 6, act_dim: int = 3) -> SamplerSpec:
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
            max_steps=50,
            control_hz=50,
            physics_hz=500,
        )

    def test_rejects_unsupported_modules_and_dim_mismatch(self) -> None:
        spec = self._spec(6, 3)
        with self.assertRaises(TypeError):
            export_torch_mlp(
                nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 3)), spec
            )
        with self.assertRaisesRegex(TypeError, "superdex_policy"):
            export_torch_mlp(
                nn.Sequential(nn.Linear(6, 8), nn.LayerNorm(8), nn.Linear(8, 3)), spec
            )
        with self.assertRaises(TypeError):
            export_torch_mlp(nn.LSTM(6, 3), spec)
        with self.assertRaises(ValueError):
            export_torch_mlp(nn.Sequential(nn.Linear(5, 3)), spec)
        with self.assertRaises(ValueError):
            export_torch_mlp(nn.Sequential(nn.Linear(6, 4)), spec)

        valid_net = nn.Sequential(nn.Linear(6, 3))
        with self.assertRaisesRegex(ValueError, "obs_std"):
            export_torch_mlp(
                valid_net,
                spec,
                obs_mean=[0.0] * 6,
                obs_std=[1.0, float("nan"), 1.0, 1.0, 1.0, 1.0],
            )
        with self.assertRaisesRegex(ValueError, "obs_std"):
            export_torch_mlp(
                valid_net,
                spec,
                obs_mean=[0.0] * 6,
                obs_std=[1.0, float("inf"), 1.0, 1.0, 1.0, 1.0],
            )
        with self.assertRaisesRegex(ValueError, "obs_mean"):
            export_torch_mlp(
                valid_net,
                spec,
                obs_mean=[float("nan")] + [0.0] * 5,
                obs_std=[1.0] * 6,
            )

        id_net = nn.Sequential(
            nn.Linear(6, 8), nn.ReLU(), nn.Identity(), nn.Linear(8, 3), nn.Identity()
        )
        exported = export_torch_mlp(id_net, spec)
        self.assertIsNotNone(exported.mlp)

    def test_exported_activations_match_pytorch_on_live_reach_collector(self) -> None:
        lab = reach_lab_path()
        with RolloutSampler(lab, num_streams=2, workers=2, seed=7) as sampler:
            obs_dim = sampler.spec.observation_dim
            act_dim = sampler.spec.action_dim
            for act_cls in (nn.Tanh, nn.ReLU, nn.ELU, nn.SiLU):
                torch.manual_seed(17)
                net = nn.Sequential(
                    nn.Linear(obs_dim, 16),
                    act_cls(),
                    nn.Linear(16, 16),
                    act_cls(),
                    nn.Linear(16, act_dim),
                )
                obs_mean = torch.linspace(-0.2, 0.2, obs_dim)
                obs_std = torch.linspace(0.5, 1.5, obs_dim)
                scale = np.full(act_dim, 0.6, dtype=np.float32)
                offset = np.full(act_dim, -0.05, dtype=np.float32)
                policy = export_torch_mlp(
                    net,
                    sampler.spec,
                    obs_mean=obs_mean,
                    obs_std=obs_std,
                    action_scale=scale,
                    action_offset=offset,
                    squash="tanh",
                    action_std=[0.1] * act_dim,
                    tanh_scale=scale,
                )
                frozen_state = {k: v.clone() for k, v in net.state_dict().items()}
                with torch.no_grad():
                    for p in net.parameters():
                        p.zero_()
                seen: list[EpisodePiece] = []
                batch = sampler.sample(policy, steps_per_stream=3, on_event=seen.append)
                self.assertEqual(len(seen), len(batch.pieces))
                net.load_state_dict(frozen_state)

                tr = batch.as_transitions()
                with torch.no_grad():
                    x = (torch.as_tensor(tr.obs) - obs_mean) / obs_std
                    expected = (
                        torch.as_tensor(offset)
                        + torch.as_tensor(scale) * torch.tanh(net(x))
                    ).numpy()
                assert tr.policy_mean is not None
                np.testing.assert_allclose(
                    tr.policy_mean, expected, atol=1e-5, rtol=1e-5
                )


class RealCollectorParityTest(unittest.TestCase):
    def test_rollout_sampler_matches_direct_collector_across_windows(self) -> None:
        lab = reach_lab_path()
        seed = 13
        streams = 2
        window_steps = 30

        with superdex_lab_py.Collector(lab, threads=2, seed=seed) as c:
            spec = SamplerSpec.of(c)
            torch.manual_seed(42)
            net = nn.Sequential(
                nn.Linear(spec.observation_dim, 16),
                nn.Tanh(),
                nn.Linear(16, spec.action_dim),
            )
            policy = export_torch_mlp(
                net, spec, action_std=[0.2] * spec.action_dim, version=1
            )
            c.set_policy(mlp=policy.mlp, action_std=list(policy.action_std), version=1)
            c.open_stream(0, streams)
            direct_records: list[list[dict[str, Any]]] = []
            for _ in range(2):
                c.start_window(window_steps)
                recs = []
                while True:
                    ev = c.pop_event(timeout=60.0)
                    assert ev is not None
                    if ev["kind"] == "complete":
                        self.assertEqual(ev["status"], "complete")
                        break
                    recs.append(ev)
                recs.sort(key=lambda r: (int(r["episode"]), int(r["t0"])))
                direct_records.append(recs)

        with RolloutSampler(lab, num_streams=streams, workers=2, seed=seed) as sampler:
            policy = export_torch_mlp(
                net, sampler.spec, action_std=[0.2] * sampler.spec.action_dim, version=1
            )
            b1 = sampler.sample(policy, steps_per_stream=window_steps)
            b2 = sampler.sample(policy, steps_per_stream=window_steps)

            for batch, ref_recs in zip((b1, b2), direct_records):
                pieces = sorted(batch.pieces, key=lambda p: (p.episode, p.t0))
                self.assertEqual(len(pieces), len(ref_recs))
                for piece, ref in zip(pieces, ref_recs):
                    self.assertEqual(piece.episode, int(ref["episode"]))
                    self.assertEqual(piece.t0, int(ref["t0"]))
                    self.assertEqual(piece.steps, int(ref["steps"]))
                    self.assertEqual(piece.outcome, int(ref["outcome"]))
                    np.testing.assert_array_equal(piece.observation, ref["observation"])
                    np.testing.assert_array_equal(piece.critic, ref["critic"])
                    np.testing.assert_array_equal(piece.action, ref["action"])
                    np.testing.assert_array_equal(piece.reward, ref["reward"])

        # Check that sample_grid() records mid-window terminal_obs on timeouts.
        with RolloutSampler(lab, num_streams=streams, workers=2, seed=seed) as sampler:
            policy = export_torch_mlp(
                net, sampler.spec, action_std=[0.2] * sampler.spec.action_dim, version=1
            )
            _ = sampler.sample_grid(policy, steps_per_stream=window_steps)
            grid2 = sampler.sample_grid(policy, steps_per_stream=window_steps)
            self.assertGreater(len(grid2.terminal_obs), 0)
            self.assertTrue(grid2.time_out.any())

            eval_policy = export_torch_mlp(net, sampler.spec, version=9)
            eval_pieces = sampler.evaluate(eval_policy, count=2)
            self.assertEqual(len(eval_pieces), 2)
            self.assertEqual(
                [p.episode for p in eval_pieces], [EVAL_FIRST, EVAL_FIRST + 1]
            )
            self.assertTrue(all(p.is_done for p in eval_pieces))

    def test_step_curricula_grid_and_batch_parity_and_state_roundtrip(self) -> None:
        class _CurriculumFakeCollector(_FakeCollector):
            def __init__(self, events: list[dict[str, Any] | None]) -> None:
                super().__init__(events)
                self.curriculum_names = ["gravity", "logged"]
                self.curriculum_globals = ["gravity_scale", ""]
                self.global_defaults = [0.2]
                self.pool_calls: list[tuple[list[float], list[float], int, int]] = []
                self.pushed: list[dict[str, float]] = []

            def global_names(self) -> list[str]:
                return ["gravity_scale"]

            def pool_curricula(
                self,
                values: list[float],
                step_sums: list[float],
                common_step: int,
                envs: int,
                previous_common_step: int,
            ) -> list[float]:
                self.pool_calls.append(
                    (list(values), list(step_sums), common_step, envs)
                )
                return [values[0] + 0.1, values[1] + 2.0]

            def set_globals(self, values: dict[str, float]) -> None:
                self.pushed.append(dict(values))

        def _make_window_events() -> list[dict[str, Any] | None]:
            e0 = _make_event(
                episode=0,
                t0=0,
                steps=2,
                outcome=superdex_lab_py.SUCCESS,
                policy_version=1,
                critic_dim=0,
            )
            e0["curriculum"] = np.array([1.5, 0.5], dtype=np.float32)
            e1 = _make_event(
                episode=2,
                t0=0,
                steps=1,
                outcome=superdex_lab_py.RUNNING,
                policy_version=1,
                critic_dim=0,
            )
            e2 = _make_event(
                episode=1,
                t0=0,
                steps=3,
                outcome=superdex_lab_py.TIME_LIMIT,
                policy_version=1,
                critic_dim=0,
            )
            e2["curriculum"] = np.array([0.25, 1.0], dtype=np.float32)
            return [e0, e1, e2, _complete(decisions=6, policy_version=1)]

        policy = NativePolicy(path="", version=1)

        # Grid path vs. RolloutBatch path must pass identical per-step sums to pool_curricula.
        fake_grid = _CurriculumFakeCollector(_make_window_events())
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=2,
            workers=1,
            track_curricula=True,
            collector_factory=lambda *a, **kw: fake_grid,
        ) as sampler:
            grid = sampler.sample_grid(policy, steps_per_stream=3)
            self.assertEqual(grid.curriculum.shape, (3, 2, 2))
            self.assertEqual(grid.term_rewards.shape[2], 0)
            metrics_grid = sampler.step_curricula(grid)
            saved_state = sampler.curriculum_state()

        fake_batch = _CurriculumFakeCollector(_make_window_events())
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=2,
            workers=1,
            track_curricula=True,
            collector_factory=lambda *a, **kw: fake_batch,
        ) as sampler:
            batch = sampler.sample(policy, steps_per_stream=3)
            self.assertIsNotNone(batch.curriculum_sums)
            metrics_batch = sampler.step_curricula(batch)
            sampler.load_curriculum_state(saved_state)

        self.assertEqual(fake_grid.pool_calls, fake_batch.pool_calls)
        self.assertEqual(
            fake_grid.pool_calls,
            [([0.2, 0.0], [0.0, 0.0, 1.5, 0.5, 0.25, 1.0], 3, 2)],
        )
        self.assertEqual(fake_grid.pushed, [{"gravity_scale": 0.30000000000000004}])
        self.assertEqual(metrics_grid, metrics_batch)
        self.assertEqual(saved_state["common_step_counter"], 3)

        # Opt-in off: warns at init and raises on step_curricula.
        fake_off = _CurriculumFakeCollector(_make_window_events())
        with self.assertLogs("examples.integrations.sampler", level="WARNING"):
            with RolloutSampler(
                "unused.superdex_lab",
                num_streams=2,
                workers=1,
                track_curricula=False,
                collector_factory=lambda *a, **kw: fake_off,
            ) as sampler:
                grid_off = sampler.sample_grid(policy, steps_per_stream=3)
                self.assertEqual(grid_off.curriculum.shape, (0, 0, 0))
                with self.assertRaisesRegex(RuntimeError, "track_curricula=True"):
                    sampler.step_curricula(grid_off)

        # Direct step_curricula_sums() works without building a synthetic RolloutBatch.
        fake_sums = _CurriculumFakeCollector(_make_window_events())
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=2,
            workers=1,
            track_curricula=True,
            collector_factory=lambda *a, **kw: fake_sums,
        ) as sampler:
            batch_s = sampler.sample(policy, steps_per_stream=3)
            m_sums = sampler.step_curricula_sums(
                batch_s.curriculum_sums, decisions=batch_s.decisions
            )
            self.assertEqual(m_sums, metrics_grid)
            self.assertEqual(fake_sums.pool_calls, fake_grid.pool_calls)

        # Multi-rank reduce_sums must pass explicit global decisions and total_envs.
        fake_multi = _CurriculumFakeCollector(_make_window_events())
        with RolloutSampler(
            "unused.superdex_lab",
            num_streams=2,
            workers=1,
            track_curricula=True,
            collector_factory=lambda *a, **kw: fake_multi,
        ) as sampler:
            grid_m = sampler.sample_grid(policy, steps_per_stream=3)
            with self.assertRaisesRegex(ValueError, "global `decisions`"):
                sampler.step_curricula(grid_m, reduce_sums=lambda x: x)
            sampler.step_curricula(
                grid_m, reduce_sums=lambda x: x * 2.0, decisions=12, total_envs=4
            )
            self.assertEqual(fake_multi.pool_calls[-1][2], 3)
            self.assertEqual(fake_multi.pool_calls[-1][3], 4)

    def test_lab_path_resolves_oss_assets_and_env(self) -> None:
        import os
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            oss_lab = os.path.join(
                tmp, "assets", "tasks", "reach", "reach_fr3_2f85.superdex_lab"
            )
            os.makedirs(os.path.dirname(oss_lab), exist_ok=True)
            with open(oss_lab, "w") as f:
                f.write("{}")
            subdir = os.path.join(tmp, "superdex_lab", "examples")
            os.makedirs(subdir, exist_ok=True)

            # Repo-root `assets/` layout (GitHub OSS ShipIt export).
            orig_cwd = os.getcwd()
            try:
                os.chdir(subdir)
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("SUPERDEX_ASSETS_PATH", None)
                    self.assertEqual(
                        os.path.realpath(lab_path("reach_fr3_2f85")),
                        os.path.realpath(oss_lab),
                    )
            finally:
                os.chdir(orig_cwd)

            # Explicit SUPERDEX_ASSETS_PATH override (both assets/ and parent dir).
            for env_val in (os.path.join(tmp, "assets"), tmp):
                with mock.patch.dict(os.environ, {"SUPERDEX_ASSETS_PATH": env_val}):
                    self.assertEqual(
                        os.path.realpath(lab_path("reach_fr3_2f85")),
                        os.path.realpath(oss_lab),
                    )
