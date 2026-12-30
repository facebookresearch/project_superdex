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
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np
import numpy.testing as npt
import superdex.lab as sdl
import superdex_lab_py
import torch
from rsl_rl.modules import EmpiricalNormalization
from superdex.lab import (
    DRIVER_EXPERT,
    DRIVER_POLICY,
    DRIVER_REPLAY,
    DRIVER_SCRIPTED,
    FAILURE,
    NONFINITE,
    RUNNING,
    SUCCESS,
    TIME_LIMIT,
)
from superdex.lab.rollout.grid import Grid, Piece
from superdex.learning.common.episodes import EpisodeLog
from superdex.learning.common.records import Window, WindowBuilder
from superdex.learning.common.run import EnvSpec, RunConfig, Runner, write_zero_policy
from superdex.learning.dagger.dagger_ppo import DaggerPpo
from superdex.learning.lab_files import read_lab
from superdex.learning.ppo.ppo import default_config, Ppo

from .test_trainer import asset, LAB, REACH, REACH_TEACHER


def episode(eid: int = 0, steps: int = 2, outcome: int = SUCCESS) -> dict:
    obs = np.arange((steps + 1) * 2, dtype=np.float32).reshape(steps + 1, 2)
    record = np.arange((steps + 1) * 3, dtype=np.float32).reshape(steps + 1, 3)
    return {
        "episode": eid,
        "policy_version": 0,
        "outcome": outcome,
        "failure": "",
        "steps": steps,
        "t0": 0,
        "observation": obs,
        "record": record,
        "action": np.zeros((steps, 1), np.float32),
        "policy_mean": np.zeros((steps, 1), np.float32),
        "expert": None,
        "driver": np.full(steps, DRIVER_POLICY, np.uint8),
        "transition_valid": np.ones(steps, bool),
        "reward": np.zeros(steps, np.float32),
    }


class WindowTest(unittest.TestCase):
    def test_native_driver_roles_are_preserved_without_teacher_labels(self) -> None:
        e = episode(steps=4)
        drivers = np.array(
            [DRIVER_POLICY, DRIVER_EXPERT, DRIVER_SCRIPTED, DRIVER_REPLAY], np.uint8
        )
        e["driver"] = drivers
        e["policy_mean"] = None
        w = Window.from_episodes([e], ["a"], [3])
        np.testing.assert_array_equal(w["driver"], drivers)
        np.testing.assert_array_equal(w.policy_mask(), [True, False, False, False])
        self.assertNotIn("act.expert", w.arrays)
        self.assertNotIn("act.mean", w.arrays)

    def test_transitions_pair_true_successor_and_split_records(self) -> None:
        pieces = [episode(2, 3, TIME_LIMIT), episode(1, 2, FAILURE)]
        w = Window.from_episodes(pieces, ["a", "b"], [1, 2])
        np.testing.assert_array_equal(w["episode.id"], [1, 2])
        np.testing.assert_array_equal(
            w["obs.actor"], np.concatenate([p["observation"] for p in pieces[::-1]])
        )
        np.testing.assert_array_equal(
            w.now("obs.actor") + 2, w["obs.actor"][w.next_row]
        )
        np.testing.assert_array_equal(w["rec.a"][:, 0], w["rec.b"][:, 0] - 1)
        np.testing.assert_array_equal(w.terminated, [False, True, False, False, False])

    def test_nonfinite_episodes_are_masked(self) -> None:
        w = Window.from_episodes(
            [episode(0, outcome=NONFINITE), episode(1)], ["a"], [3]
        )
        np.testing.assert_array_equal(w.policy_mask(), [False, False, True, True])

    def test_optional_memory_columns_recorded_when_present(self) -> None:
        plain = episode(0, steps=2)
        plain["memory_prev"] = None
        plain["memory_next"] = None
        plain["parameter_generation"] = None
        w_plain = Window.from_episodes([plain], ["a"], [3])
        self.assertNotIn("mem.prev", w_plain.arrays)
        self.assertNotIn("mem.next", w_plain.arrays)
        self.assertNotIn("policy.parameter_generation", w_plain.arrays)

        stateful = episode(0, steps=2)
        stateful["critic"] = np.zeros((3, 0), np.float32)
        stateful["reward_terms"] = np.zeros((2, 0), np.float32)
        stateful["metrics"] = np.zeros((2, 0), np.float32)
        stateful["curriculum"] = np.zeros((0,), np.float32)
        stateful["advanced_seconds"] = 0.1
        stateful["memory_prev"] = np.array([[0.0, 1.0], [1.0, 1.0]], np.float32)
        stateful["memory_next"] = np.array([[1.0, 1.0], [2.0, 1.0]], np.float32)
        stateful["parameter_generation"] = np.array([0, 1], np.int64)
        w = Window.from_episodes([stateful], ["a"], [3])
        npt.assert_array_equal(w["mem.prev"], stateful["memory_prev"])
        npt.assert_array_equal(w["mem.next"], stateful["memory_next"])
        npt.assert_array_equal(
            w["policy.parameter_generation"], stateful["parameter_generation"]
        )

        for wide in (False, True):
            grid = Grid(
                steps=2,
                first_episode=0,
                observation=[("obs", 2)],
                envs=1,
                action_dim=1,
                critic_dim=0,
                terms=(0, 0, 0),
                max_steps=4,
                wide=wide,
            )
            builder = WindowBuilder(grid, ["a"], [3])
            builder.add(stateful)
            wb = builder.finish()
            npt.assert_array_equal(wb["mem.prev"], stateful["memory_prev"])
            npt.assert_array_equal(wb["mem.next"], stateful["memory_next"])
            npt.assert_array_equal(
                wb["policy.parameter_generation"], stateful["parameter_generation"]
            )

    def test_legacy_record_event_literal_without_optional_keys_is_valid(self) -> None:
        legacy: superdex_lab_py.RecordEvent = {
            "kind": "record",
            "episode": 0,
            "operation": 1,
            "policy_version": 0,
            "outcome": SUCCESS,
            "failure": "",
            "non_finite": "",
            "solver": {"steps": 1},
            "window": 0,
            "t0": 0,
            "steps": 1,
            "observation": np.zeros((2, 2), dtype=np.float32),
            "record": np.zeros((2, 3), dtype=np.float32),
            "critic": np.zeros((2, 0), dtype=np.float32),
            "action": np.zeros((1, 1), dtype=np.float32),
            "policy_mean": np.zeros((1, 1), dtype=np.float32),
            "expert": None,
            "driver": np.full(1, DRIVER_POLICY, dtype=np.uint8),
            "action_valid": np.ones(1, dtype=np.uint8),
            "state_valid": np.ones(2, dtype=np.uint8),
            "transition_valid": np.ones(1, dtype=np.uint8),
            "advance_seconds": np.ones(1, dtype=np.float64),
            "advanced_seconds": 1.0,
            "reward": np.zeros(1, dtype=np.float32),
            "reward_terms": np.zeros((1, 0), dtype=np.float32),
            "metrics": np.zeros((1, 0), dtype=np.float32),
            "curriculum": np.zeros(0, dtype=np.float32),
        }
        w = Window.from_episodes([legacy], ["a"], [3])
        self.assertNotIn("mem.prev", w.arrays)
        self.assertNotIn("mem.next", w.arrays)
        self.assertNotIn("policy.parameter_generation", w.arrays)

        # Mixed parameter_generation presence across pieces fails closed.
        with_gen = dict(legacy)
        with_gen["episode"] = 1
        with_gen["parameter_generation"] = np.array([7], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "parameter_generation"):
            Window.from_episodes([legacy, with_gen], ["a"], [3])
        grid = Grid(
            steps=2,
            first_episode=0,
            observation=[("obs", 2)],
            envs=2,
            action_dim=1,
            critic_dim=0,
            terms=(0, 0, 0),
            max_steps=4,
            wide=False,
        )
        builder = WindowBuilder(grid, ["a"], [3])
        builder.add(legacy)
        with self.assertRaisesRegex(ValueError, "parameter_generation"):
            builder.add(with_gen)


class PpoReplayDriverTest(unittest.TestCase):
    def _build_mixed_window(
        self, step0_driver: int, *, store_driver: bool = True
    ) -> Window:
        grid = Grid(
            steps=4,
            first_episode=0,
            observation=[("obs", 2)],
            envs=2,
            action_dim=1,
            critic_dim=0,
            terms=(0, 0, 0),
            max_steps=8,
            wide=True,
            store_driver=store_driver,
        )
        builder = WindowBuilder(grid, ["a"], [3])
        for eid in range(2):
            ev = episode(eid=eid, steps=4, outcome=RUNNING)
            ev["observation"] = np.array(
                [
                    [999.0, 999.0],
                    [0.1 + eid, 0.2],
                    [0.3 + eid, 0.4],
                    [0.5 + eid, 0.6],
                    [0.7 + eid, 0.8],
                ],
                dtype=np.float32,
            )
            ev["action"] = np.array([[50.0], [0.1], [-0.1], [0.2]], dtype=np.float32)
            ev["reward"] = np.array([1000.0, 1.0, 1.0, 1.0], dtype=np.float32)
            ev["driver"] = np.array(
                [step0_driver, DRIVER_POLICY, DRIVER_POLICY, DRIVER_POLICY], np.uint8
            )
            ev["advanced_seconds"] = 0.04
            builder.add(ev)
        return builder.finish()

    def test_ppo_excludes_replay_steps_and_trains_on_subsequent_policy_steps(
        self,
    ) -> None:
        spec = EnvSpec([("obs", 2)], [("act", 1)], [])
        cfg = default_config()
        cfg["actor"]["hidden_dims"] = cfg["critic"]["hidden_dims"] = [8]
        cfg["actor"]["obs_normalization"] = cfg["critic"]["obs_normalization"] = True
        cfg["num_steps_per_env"] = 4
        cfg["algorithm"].update(
            gamma=0.9,
            lam=0.95,
            num_mini_batches=1,
            num_learning_epochs=1,
            schedule="fixed",
        )
        ppo = Ppo(spec, cfg, np.ones(1, dtype=np.float64), 2, device="cpu")
        actor_before = {
            k: v.detach().clone() for k, v in ppo.alg.actor.state_dict().items()
        }
        w = self._build_mixed_window(DRIVER_REPLAY)
        self.assertEqual(int((w["driver"] == DRIVER_REPLAY).sum()), 2)

        metrics = ppo.learn(w)
        self.assertEqual(ppo.alg.local_rows, 6)
        self.assertTrue(np.isfinite(metrics["Loss/surrogate"]))
        self.assertTrue(np.isfinite(metrics["Loss/value"]))
        # Replay sentinel [999.0] at step 0 is excluded from obs normalizer and training.
        norm = ppo.alg.actor.obs_normalizer
        assert isinstance(norm, EmpiricalNormalization)
        self.assertEqual(int(norm.count.item()), 6)
        self.assertLess(float(norm.mean.abs().max().item()), 10.0)
        self.assertTrue(
            any(
                not torch.equal(v, actor_before[k])
                for k, v in ppo.alg.actor.state_dict().items()
                if v.is_floating_point() and "obs_normalizer" not in k
            )
        )

        # Expert and scripted drivers are still rejected fail-closed.
        for bad_driver in (DRIVER_EXPERT, DRIVER_SCRIPTED):
            with self.assertRaisesRegex(ValueError, "expert or scripted"):
                ppo.learn(self._build_mixed_window(bad_driver))

        # Replay rows without Grid.driver provenance fail closed, while Runner wires store_driver=True for Ppo and DaggerPpo.
        self.assertTrue(Ppo.needs_grid_driver)
        dagger = object.__new__(DaggerPpo)
        dagger.ppo = ppo
        self.assertTrue(dagger.needs_grid_driver)
        with self.assertRaisesRegex(ValueError, "Grid.driver provenance"):
            ppo.learn(self._build_mixed_window(DRIVER_REPLAY, store_driver=False))
        fake_col = SimpleNamespace(
            max_steps=8,
            observation_names=["obs"],
            observation_widths=[2],
            action_names=["act"],
            action_widths=[1],
            record_names=["a"],
            record_widths=[3],
            critic_names=[],
            critic_widths=[],
            observation_signatures=[],
            images=[],
            reward_names=[],
            metric_names=[],
            curriculum_names=[],
            curriculum_globals=[],
            control_hz=50.0,
            global_names=lambda: [],
            global_defaults=[],
            globals=lambda: {},
            set_globals=lambda _v: None,
            set_policy=lambda *_a, **_k: None,
            open_stream=lambda *_a, **_k: None,
            start_window=lambda *_a, **_k: None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            runner = Runner(
                "unused",
                RunConfig(),
                cast(Any, fake_col),
                ppo,
                2,
                4,
                tmp,
            )
            runner_grid = runner._start_window(0)
            self.assertTrue(runner_grid.has_driver)
            self.assertIsNotNone(runner_grid.driver)
            builder = WindowBuilder(runner_grid, ["a"], [3])
            for eid in range(2):
                ev = episode(eid=eid, steps=4, outcome=RUNNING)
                ev["observation"] = np.full((5, 2), 0.25 + eid, dtype=np.float32)
                ev["action"] = np.full((4, 1), 0.1, dtype=np.float32)
                ev["reward"] = np.ones(4, dtype=np.float32)
                ev["driver"] = np.array(
                    [DRIVER_REPLAY, DRIVER_POLICY, DRIVER_POLICY, DRIVER_POLICY],
                    np.uint8,
                )
                ev["advanced_seconds"] = 0.04
                builder.add(ev)
            runner_w = builder.finish()
            runner_metrics = ppo.learn(runner_w)
            self.assertEqual(ppo.alg.local_rows, 6)
            self.assertTrue(np.isfinite(runner_metrics["Loss/surrogate"]))

    def test_ppo_all_replay_window_returns_empty_and_defers_warm_start(self) -> None:
        def _window_with_drivers(drivers: list[int]) -> Window:
            grid = Grid(
                steps=len(drivers),
                first_episode=0,
                observation=[("obs", 2)],
                envs=2,
                action_dim=1,
                critic_dim=0,
                terms=(0, 0, 0),
                max_steps=8,
                wide=True,
                store_driver=True,
            )
            builder = WindowBuilder(grid, ["a"], [3])
            for eid in range(2):
                ev = episode(eid=eid, steps=len(drivers), outcome=RUNNING)
                ev["observation"] = np.full(
                    (len(drivers) + 1, 2), 0.25 + eid, dtype=np.float32
                )
                ev["action"] = np.full((len(drivers), 1), 0.1, dtype=np.float32)
                ev["reward"] = np.ones(len(drivers), dtype=np.float32)
                ev["driver"] = np.array(drivers, np.uint8)
                ev["advanced_seconds"] = 0.04
                builder.add(ev)
            return builder.finish()

        spec = EnvSpec([("obs", 2)], [("act", 1)], [])
        all_replay = _window_with_drivers([DRIVER_REPLAY] * 4)
        all_policy = _window_with_drivers([DRIVER_POLICY] * 4)
        for use_warm in (False, True):
            cfg = default_config()
            cfg["actor"]["hidden_dims"] = cfg["critic"]["hidden_dims"] = [8]
            cfg["num_steps_per_env"] = 4
            cfg["algorithm"].update(
                gamma=0.9,
                lam=0.95,
                num_mini_batches=1,
                num_learning_epochs=1,
                schedule="fixed",
            )
            if use_warm:
                cfg["warm_start"] = {"reset_std": True}
            ppo = Ppo(spec, cfg, np.ones(1, dtype=np.float64), 2, device="cpu")
            before = {
                k: v.detach().clone() for k, v in ppo.alg.actor.state_dict().items()
            }
            self.assertEqual(ppo.learn(all_replay), {})
            self.assertEqual(ppo.alg.global_rows, 0)
            self.assertIsNone(ppo.start_iteration)
            for k, v in ppo.alg.actor.state_dict().items():
                self.assertTrue(torch.equal(v, before[k]))
                self.assertTrue(torch.isfinite(v).all())
            metrics = ppo.learn(all_policy)
            self.assertEqual(ppo.alg.local_rows, 8)
            self.assertTrue(np.isfinite(metrics["Loss/surrogate"]))
            self.assertTrue(np.isfinite(metrics["Loss/value"]))
            if use_warm:
                self.assertEqual(ppo.start_iteration, 0)
            for v in ppo.alg.actor.state_dict().values():
                self.assertTrue(torch.isfinite(v).all())


def _scatter_step_channel(
    w: Window, key: str, grid: Grid, *, fill: int | float = 0
) -> np.ndarray:
    """Scatter a sorted segmented step channel back onto `[T, N, ...]` grid order."""
    src = w[key]
    out = np.full((grid.steps, grid.envs, *src.shape[1:]), fill, dtype=src.dtype)
    order = sorted(
        range(len(grid.pieces)),
        key=lambda i: (grid.pieces[i].episode, grid.pieces[i].t0),
    )
    offset = 0
    for idx in order:
        p = grid.pieces[idx]
        out[p.start : p.start + p.steps, p.stream] = src[offset : offset + p.steps]
        offset += p.steps
    return out


def _unsort_state_channel(w: Window, key: str, grid: Grid) -> np.ndarray:
    """Reorder a sorted segmented state channel into `grid.pieces` arrival order."""
    src = w[key]
    order = sorted(
        range(len(grid.pieces)),
        key=lambda i: (grid.pieces[i].episode, grid.pieces[i].t0),
    )
    sorted_lens = [grid.pieces[i].steps + 1 for i in order]
    offsets = np.r_[0, np.cumsum(sorted_lens)]
    inv: dict[int, np.ndarray] = {}
    for pos, orig_idx in enumerate(order):
        inv[orig_idx] = src[int(offsets[pos]) : int(offsets[pos + 1])]
    if not order:
        return np.zeros((0, *src.shape[1:]), dtype=src.dtype)
    return np.concatenate([inv[i] for i in range(len(order))], axis=0)


def _rebuild_window_from_collected(w: Window) -> Window:
    grid = w.grid
    assert grid is not None
    order = sorted(
        range(len(grid.pieces)),
        key=lambda i: (grid.pieces[i].episode, grid.pieces[i].t0),
    )
    inv_versions = np.empty(len(grid.pieces), dtype=np.int64)
    for sorted_idx, orig_idx in enumerate(order):
        inv_versions[orig_idx] = int(w["episode.policy_version"][sorted_idx])
    rec_channels = {
        k[4:]: _unsort_state_channel(w, k, grid)
        for k in w.arrays
        if k.startswith("rec.")
    }
    drv = (
        grid.driver
        if grid.driver is not None
        else _scatter_step_channel(w, "driver", grid, fill=DRIVER_POLICY)
    )
    expert = (
        _scatter_step_channel(w, "act.expert", grid, fill=0.0)
        if "act.expert" in w.arrays
        else None
    )
    channels: dict[str, np.ndarray] = {"driver": drv}
    finals: dict[str, np.ndarray] = {"obs": grid.final_obs}
    if grid.critic_dim:
        channels["critic"] = grid.critic
        channels["next_critic"] = grid.next_critic
        finals["critic"] = grid.final_critic
    if grid.policy_mean is not None:
        channels["policy_mean"] = grid.policy_mean
    if grid.store_terms:
        channels["term_rewards"] = grid.term_rewards
        channels["metrics"] = grid.metrics
        channels["curriculum"] = grid.curriculum
    if expert is not None:
        channels["expert"] = expert
    terminals = None
    if grid.store_terminal:
        terminals = {
            k: (
                {"obs": obs_v, "critic": grid.terminal_critic[k]}
                if grid.critic_dim
                else {"obs": obs_v}
            )
            for k, obs_v in grid.terminal_obs.items()
        }
    return Window.from_arrays(
        grid.obs,
        grid.next_obs,
        grid.action,
        grid.reward,
        grid.outcome,
        grid.episode_step,
        grid.valid,
        grid.lengths,
        grid.pieces,
        channels=channels,
        finals=finals,
        terminals=terminals,
        first_episode=grid.first_episode,
        episode_stride=grid.episode_stride,
        max_steps=grid.max_steps,
        store_terminal=grid.store_terminal,
        sim_s=grid.sim_s,
        policy_version=grid.policy_version,
        ragged=grid.ragged,
        records=rec_channels or None,
        piece_policy_versions=inv_versions,
    )


class PairedWindowGridTest(unittest.TestCase):
    def _collect_cpp_window(
        self,
        collector: sdl.Collector,
        spec: EnvSpec,
        *,
        first_episode: int,
        envs: int,
        steps: int,
        version: int,
        ragged: bool = False,
        store_driver: bool = True,
        store_terminal: bool = True,
    ) -> Window:
        terms = (
            len(collector.reward_names),
            len(collector.metric_names),
            len(collector.curriculum_names),
        )
        grid = Grid(
            steps,
            first_episode,
            spec.observation,
            envs,
            spec.action_dim,
            sum(w for _, w in spec.critic),
            terms,
            collector.max_steps,
            store_policy_mean=True,
            store_driver=store_driver,
            store_terminal=store_terminal,
        )
        builder = WindowBuilder(grid, collector.record_names, collector.record_widths)
        collector.start_window(steps)
        stopped = False
        while True:
            ev = collector.pop_event(30.0)
            assert ev is not None
            if ev["kind"] != "record":
                break
            builder.add(ev)
            if ragged and not stopped:
                collector.stop_window()
                stopped = True
        self.assertEqual(ev["status"], "complete")
        grid.policy_version = version
        if ragged:
            grid.finish_ragged(int(ev["decisions"]))
        else:
            grid.finish(int(ev["decisions"]) // envs)
        return builder.finish()

    def test_round_trip_matches_real_cpp_collector_across_continuing_and_ragged_windows(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            lab_path = asset(LAB)
            lab_doc = read_lab(lab_path)
            lab_doc["episodeS"] = 0.25
            short_lab = os.path.join(d, "short.superdex_lab")
            with open(short_lab, "w", encoding="utf-8") as f:
                json.dump(lab_doc, f)
            with sdl.Collector(short_lab, 2, seed=3) as collector:
                spec = EnvSpec.of(collector)
                policy_path = write_zero_policy(
                    os.path.join(d, "zero.superdex_policy"), spec
                )
                envs, first_ep = 3, 100
                collector.open_stream(first_ep, envs)
                collector.set_policy(policy_path, version=1)
                steps = max(collector.max_steps + 2, 6)
                w1 = self._collect_cpp_window(
                    collector,
                    spec,
                    first_episode=first_ep,
                    envs=envs,
                    steps=steps,
                    version=1,
                )
                collector.set_policy(policy_path, version=2)
                w2 = self._collect_cpp_window(
                    collector,
                    spec,
                    first_episode=first_ep,
                    envs=envs,
                    steps=steps,
                    version=2,
                )
                collector.set_policy(policy_path, version=3)
                w3 = self._collect_cpp_window(
                    collector,
                    spec,
                    first_episode=first_ep,
                    envs=envs,
                    steps=steps,
                    version=3,
                    ragged=True,
                )

            self.assertTrue((w1.grid is not None) and bool(w1.grid.done.any()))
            self.assertTrue(bool((w2.t0 > 0).any()))
            self.assertTrue(w3.grid is not None and w3.grid.ragged)

            log_ref = EpisodeLog(envs=envs, episode_length_s=0.25)
            log_new = EpisodeLog(envs=envs, episode_length_s=0.25)
            for idx, collected in enumerate((w1, w2, w3)):
                rebuilt = _rebuild_window_from_collected(collected)
                self.assertIsInstance(rebuilt.grid, Grid)
                self.assertIs(rebuilt.telemetry, rebuilt.grid)
                self.assertEqual(rebuilt.primary_view, "grid")
                self.assertIn("obs.actor", rebuilt.arrays.pending)
                self.assertIn("act.exec", rebuilt.arrays.pending)
                self.assertIn("act.mean", rebuilt.arrays.pending)

                g_ref, g_new = collected.grid, rebuilt.grid
                assert g_ref is not None and g_new is not None
                self.assertEqual(g_new.pieces, g_ref.pieces)
                self.assertEqual(g_new.ragged, g_ref.ragged)
                self.assertEqual(g_new.has_nonfinite, g_ref.has_nonfinite)
                self.assertEqual(g_new.sim_s, g_ref.sim_s)
                self.assertEqual(g_new.policy_version, g_ref.policy_version)
                for attr in (
                    "obs",
                    "next_obs",
                    "final_obs",
                    "action",
                    "critic",
                    "next_critic",
                    "final_critic",
                    "reward",
                    "outcome",
                    "episode_step",
                    "valid",
                    "lengths",
                    "taken",
                    "done",
                    "time_out",
                    "invalid",
                    "policy_mean",
                    "driver",
                    "term_rewards",
                    "metrics",
                    "curriculum",
                ):
                    np.testing.assert_array_equal(
                        getattr(g_new, attr), getattr(g_ref, attr), err_msg=attr
                    )
                self.assertEqual(set(g_new.terminal_obs), set(g_ref.terminal_obs))
                for k in g_ref.terminal_obs:
                    np.testing.assert_array_equal(
                        g_new.terminal_obs[k], g_ref.terminal_obs[k]
                    )

                self.assertEqual(rebuilt.num_episodes, collected.num_episodes)
                self.assertEqual(rebuilt.num_steps, collected.num_steps)
                np.testing.assert_array_equal(rebuilt.lengths, collected.lengths)
                np.testing.assert_array_equal(rebuilt.t0, collected.t0)
                np.testing.assert_array_equal(rebuilt.row, collected.row)
                np.testing.assert_array_equal(rebuilt.next_row, collected.next_row)
                np.testing.assert_array_equal(rebuilt.outcome, collected.outcome)
                np.testing.assert_array_equal(rebuilt.terminated, collected.terminated)
                np.testing.assert_array_equal(rebuilt.reward, collected.reward)
                np.testing.assert_array_equal(
                    rebuilt.policy_mask(), collected.policy_mask()
                )
                for key in (
                    "episode.id",
                    "episode.t0",
                    "episode.steps",
                    "episode.outcome",
                    "episode.policy_version",
                    "valid.transition",
                    "reward",
                    "driver",
                    "obs.actor",
                    "act.exec",
                ):
                    np.testing.assert_array_equal(
                        rebuilt[key], collected[key], err_msg=f"w{idx}:{key}"
                    )
                if g_ref.critic_dim:
                    np.testing.assert_array_equal(
                        rebuilt["obs.critic"], collected["obs.critic"]
                    )

                log_ref.add(g_ref, {}, {}, g_ref.reward)
                log_new.add(g_new, {}, {}, g_new.reward)
                self.assertEqual(log_new.summary(), log_ref.summary())

                if int(g_ref.lengths.sum()) > 0:
                    for mode in ("current_state", "next_state"):
                        cfg = default_config()
                        cfg["num_steps_per_env"] = g_ref.steps
                        cfg["timeout_bootstrap"] = mode
                        cfg["actor"]["hidden_dims"] = cfg["critic"]["hidden_dims"] = [
                            16
                        ]
                        cfg["algorithm"]["num_learning_epochs"] = 1
                        cfg["algorithm"]["num_mini_batches"] = 1
                        torch.manual_seed(17)
                        ppo_ref = Ppo(
                            spec,
                            cfg,
                            np.ones(spec.action_dim, np.float32),
                            envs,
                            device="cpu",
                        )
                        torch.manual_seed(17)
                        ppo_new = Ppo(
                            spec,
                            cfg,
                            np.ones(spec.action_dim, np.float32),
                            envs,
                            device="cpu",
                        )
                        torch.manual_seed(99)
                        m_ref = ppo_ref.learn(collected, warm=False)
                        torch.manual_seed(99)
                        m_new = ppo_new.learn(rebuilt, warm=False)
                        self.assertAlmostEqual(
                            m_new["Loss/surrogate"], m_ref["Loss/surrogate"], places=6
                        )
                        self.assertAlmostEqual(
                            m_new["Loss/value"], m_ref["Loss/value"], places=6
                        )

    def test_mixed_driver_cpp_collector_round_trip_in_normal_storage_mode(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            teacher = os.path.join(d, "reach_teacher.json")
            with open(teacher, "w", encoding="utf-8") as f:
                json.dump(REACH_TEACHER, f)
            with sdl.Collector(asset(REACH), 2, seed=5) as collector:
                spec = EnvSpec.of(collector)
                policy_path = write_zero_policy(
                    os.path.join(d, "zero.superdex_policy"), spec
                )
                envs, steps = 6, 4
                collector.open_stream(0, envs)
                collector.set_policy(
                    policy_path,
                    version=1,
                    teacher_policy=teacher,
                    teacher_episode_fraction=0.5,
                )
                # Normal storage mode: store_driver=False, store_terminal=False.
                collected = self._collect_cpp_window(
                    collector,
                    spec,
                    first_episode=0,
                    envs=envs,
                    steps=steps,
                    version=1,
                    store_driver=False,
                    store_terminal=False,
                )

            g_ref = collected.grid
            assert g_ref is not None
            self.assertFalse(g_ref.store_driver)
            self.assertIsNone(g_ref.driver)
            self.assertTrue(bool((collected["driver"] == DRIVER_POLICY).any()))
            self.assertTrue(bool((collected["driver"] == DRIVER_EXPERT).any()))

            # Omitting driver fails unless all_policy=True is set.
            with self.assertRaisesRegex(ValueError, "requires driver"):
                Window.from_arrays(
                    g_ref.obs,
                    g_ref.next_obs,
                    g_ref.action,
                    g_ref.reward,
                    g_ref.outcome,
                    g_ref.episode_step,
                    g_ref.valid,
                    g_ref.lengths,
                    g_ref.pieces,
                    finals={"obs": g_ref.final_obs},
                )

            rebuilt = _rebuild_window_from_collected(collected)
            np.testing.assert_array_equal(rebuilt["driver"], collected["driver"])
            np.testing.assert_array_equal(
                rebuilt.policy_mask(), collected.policy_mask()
            )
            np.testing.assert_array_equal(
                rebuilt["act.expert"], collected["act.expert"]
            )
            np.testing.assert_array_equal(rebuilt.reward, collected.reward)
            np.testing.assert_array_equal(rebuilt["obs.actor"], collected["obs.actor"])
            # Mixed drivers fail when all_policy=True.
            with self.assertRaisesRegex(ValueError, "all_policy=True conflicts"):
                Window.from_arrays(
                    g_ref.obs,
                    g_ref.next_obs,
                    g_ref.action,
                    g_ref.reward,
                    g_ref.outcome,
                    g_ref.episode_step,
                    g_ref.valid,
                    g_ref.lengths,
                    g_ref.pieces,
                    channels={
                        "driver": _scatter_step_channel(
                            collected, "driver", g_ref, fill=DRIVER_POLICY
                        )
                    },
                    all_policy=True,
                )

    def test_paired_constructor_reorders_records_preserves_successors_gen_memory_and_cut(
        self,
    ) -> None:
        obs = np.array(
            [
                [[1.0, 2.0], [10.0, 20.0]],
                [[3.0, 4.0], [30.0, 40.0]],
                [[50.0, 60.0], [0.0, 0.0]],
            ],
            dtype=np.float32,
        )
        next_obs = np.array(
            [
                [[3.0, 4.0], [19.0, 29.0]],
                [[9.0, 8.0], [39.0, 49.0]],
                [[59.0, 69.0], [0.0, 0.0]],
            ],
            dtype=np.float32,
        )
        critic = obs * np.float32(-1.0)
        next_critic = next_obs * np.float32(-1.0)
        ego = np.arange(3 * 2 * 3 * 2 * 2, dtype=np.uint8).reshape(3, 2, 3, 2, 2)
        next_ego = (ego.astype(np.int32) + 100).astype(np.uint8)
        next_ego[0, 0] = ego[1, 0]
        feat = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
        next_feat = feat + np.float32(50.0)
        next_feat[0, 0] = feat[1, 0]

        reward = np.array([[1.25, -2.5], [3.75, 4.0], [5.5, 0.0]], dtype=np.float32)
        outcome = np.array(
            [[RUNNING, TIME_LIMIT], [SUCCESS, RUNNING], [RUNNING, RUNNING]],
            dtype=np.int64,
        )
        ep_step = np.array([[3, 6], [4, 0], [0, 0]], dtype=np.int64)
        valid = np.array([[True, True], [False, True], [True, False]], dtype=bool)
        lengths = np.array([3, 2], dtype=np.int64)
        action = np.array([[[0.1], [0.2]], [[0.3], [0.4]], [[0.5], [0.0]]], np.float32)
        expert = action + np.float32(1.0)
        driver = np.array(
            [
                [DRIVER_POLICY, DRIVER_EXPERT],
                [DRIVER_POLICY, DRIVER_SCRIPTED],
                [DRIVER_POLICY, DRIVER_POLICY],
            ],
            dtype=np.uint8,
        )
        # Pieces in arrival order: ep 12, ep 10, ep 14, ep 16.
        pieces = [
            Piece(stream=1, start=0, steps=1, outcome=TIME_LIMIT, episode=12, t0=6),
            Piece(stream=0, start=0, steps=2, outcome=SUCCESS, episode=10, t0=3),
            Piece(stream=0, start=2, steps=1, outcome=RUNNING, episode=14, t0=0),
            Piece(stream=1, start=1, steps=1, outcome=RUNNING, episode=16, t0=0),
        ]
        # Per-episode records aligned with `pieces` order.
        rec_time = np.array(
            [
                [120.0],
                [121.0],
                [100.0],
                [101.0],
                [102.0],
                [140.0],
                [141.0],
                [160.0],
                [161.0],
            ],
            dtype=np.float32,
        )
        # Per-step policy generations and memory states.
        param_gen = np.array([[10, 11], [12, 13], [14, 0]], dtype=np.int64)
        mem_prev = np.arange(3 * 2 * 2, dtype=np.float32).reshape(3, 2, 2)
        mem_next = mem_prev + np.float32(100.0)

        noise_scale = np.full((3, 2, 1), 0.5, dtype=np.float32)
        w = Window.from_arrays(
            obs,
            next_obs,
            action,
            reward,
            outcome,
            ep_step,
            valid,
            lengths,
            pieces,
            channels={
                "critic": critic,
                "next_critic": next_critic,
                "driver": driver,
                "policy_mean": action + np.float32(0.5),
                "image.ego": ego,
                "next_image.ego": next_ego,
                "image.feat": feat,
                "next_image.feat": next_feat,
                "expert": expert,
                "parameter_generation": param_gen,
                "memory_prev": mem_prev,
                "memory_next": mem_next,
                "noise_scale": noise_scale,
            },
            first_episode=10,
            episode_stride=2,
            max_steps=7,
            store_terminal=True,
            sim_s=1.25,
            policy_version=5,
            records={"time": rec_time},
        )
        self.assertIsInstance(w.grid, Grid)
        assert w.grid is not None
        self.assertTrue(w.grid.ragged)
        self.assertTrue(w.grid.has_nonfinite)
        # Extra channels stay lazy until first read and materialize exactly once.
        for lazy_col in (
            "noise_scale",
            "act.expert",
            "mem.prev",
            "mem.next",
            "policy.parameter_generation",
        ):
            self.assertIn(lazy_col, w.arrays.pending)
            self.assertEqual(w.arrays.materializations.get(lazy_col, 0), 0)
        np.testing.assert_array_equal(
            w["noise_scale"], np.full((5, 1), 0.5, dtype=np.float32)
        )
        self.assertEqual(w.arrays.materializations["noise_scale"], 1)
        _ = w["noise_scale"]
        self.assertEqual(w.arrays.materializations["noise_scale"], 1)
        np.testing.assert_array_equal(w["episode.id"], [10, 12, 14, 16])
        # policy_version and parameter_generation stay independent.
        np.testing.assert_array_equal(w["episode.policy_version"], [5, 5, 5, 5])
        np.testing.assert_array_equal(
            w["policy.parameter_generation"], [10, 12, 11, 14, 13]
        )
        expected_mem_prev = np.stack(
            [
                mem_prev[0, 0],
                mem_prev[1, 0],
                mem_prev[0, 1],
                mem_prev[2, 0],
                mem_prev[1, 1],
            ],
            axis=0,
        )
        np.testing.assert_array_equal(w["mem.prev"], expected_mem_prev)
        np.testing.assert_array_equal(
            w["mem.next"], expected_mem_prev + np.float32(100.0)
        )
        # Records sort with episodes into [10, 12, 14, 16].
        np.testing.assert_array_equal(
            w["rec.time"].reshape(-1),
            [100.0, 101.0, 102.0, 120.0, 121.0, 140.0, 141.0, 160.0, 161.0],
        )
        np.testing.assert_array_equal(w["reward"], [1.25, 3.75, -2.5, 5.5, 4.0])
        np.testing.assert_array_equal(w.reward, [1.25, 0.0, -2.5, 5.5, 4.0])
        np.testing.assert_array_equal(
            w["driver"],
            [
                DRIVER_POLICY,
                DRIVER_POLICY,
                DRIVER_EXPERT,
                DRIVER_POLICY,
                DRIVER_SCRIPTED,
            ],
        )
        np.testing.assert_array_equal(
            w.policy_mask(), [True, False, False, True, False]
        )
        np.testing.assert_array_equal(
            w["act.expert"].reshape(-1),
            np.array([1.1, 1.3, 1.2, 1.5, 1.4], np.float32),
        )

        # Pre-reset actor, critic, and image successors at resets.
        self.assertIn("obs.image.ego", w.arrays.pending)
        self.assertIn("obs.image.feat", w.arrays.pending)
        np.testing.assert_array_equal(w["obs.actor"][w.next_row[1]], [9.0, 8.0])
        np.testing.assert_array_equal(w["obs.critic"][w.next_row[1]], [-9.0, -8.0])
        np.testing.assert_array_equal(w["obs.image.ego"][w.next_row[1]], next_ego[1, 0])
        np.testing.assert_array_equal(
            w["obs.image.feat"][w.next_row[1]], next_feat[1, 0]
        )
        np.testing.assert_array_equal(w["obs.actor"][w.next_row[2]], [19.0, 29.0])
        np.testing.assert_array_equal(w["obs.image.ego"][w.next_row[2]], next_ego[0, 1])

        # Cutting twice trims ep 10 and drops 1-step ep 12, leaving no ended episodes for EpisodeLog.
        cut2 = w.grid.cut_last(np.array([True, True])).cut_last(np.array([True, True]))
        ep_log = EpisodeLog(envs=2, episode_length_s=1.0)
        ep_log.add(cut2, {}, {}, cut2.reward)
        self.assertEqual(ep_log.summary(), {})

    def test_independent_policy_version_generations_and_mem_prev_next_across_reset(
        self,
    ) -> None:
        obs = np.array([[[1.0, 2.0]], [[10.0, 20.0]]], dtype=np.float32)
        next_obs = np.array([[[3.0, 4.0]], [[11.0, 21.0]]], dtype=np.float32)
        mem_prev = np.array([[[0.5, 1.5]], [[0.0, 0.0]]], dtype=np.float32)
        mem_next = np.array([[[2.5, 3.5]], [[4.5, 5.5]]], dtype=np.float32)
        base_args = (
            obs,
            next_obs,
            np.zeros((2, 1, 1), np.float32),
            np.array([[1.0], [2.0]], np.float32),
            np.array([[TIME_LIMIT], [RUNNING]], np.int64),
            np.array([[4], [0]], np.int64),
            np.ones((2, 1), bool),
            np.array([2], np.int64),
            [
                Piece(stream=0, start=0, steps=1, outcome=TIME_LIMIT, episode=0, t0=4),
                Piece(stream=0, start=1, steps=1, outcome=RUNNING, episode=1, t0=0),
            ],
        )
        for gens in ([7, 7], [5, 6]):
            with self.subTest(gens=gens):
                w = Window.from_arrays(
                    *base_args,
                    channels={
                        "parameter_generation": np.array(
                            [[gens[0]], [gens[1]]], np.int64
                        ),
                        "memory_prev": mem_prev,
                        "memory_next": mem_next,
                    },
                    policy_version=5,
                    all_policy=True,
                )
                assert w.grid is not None
                self.assertEqual(w.grid.policy_version, 5)
                np.testing.assert_array_equal(w["episode.policy_version"], [5, 5])
                np.testing.assert_array_equal(w["policy.parameter_generation"], gens)
                np.testing.assert_array_equal(w["mem.prev"], [[0.5, 1.5], [0.0, 0.0]])
                np.testing.assert_array_equal(w["mem.next"], [[2.5, 3.5], [4.5, 5.5]])
                # Reset separates ep 0 pre-reset successor [3, 4] from ep 1 obs [10, 20].
                np.testing.assert_array_equal(w["obs.actor"][w.next_row[0]], [3.0, 4.0])
                np.testing.assert_array_equal(w.now("obs.actor")[1], [10.0, 20.0])

    def test_paired_constructor_fail_closed_on_contradictory_inputs(self) -> None:
        base = (
            np.zeros((2, 1, 2), np.float32),
            np.zeros((2, 1, 2), np.float32),
            np.zeros((2, 1, 1), np.float32),
            np.ones((2, 1), np.float32),
            np.array([[RUNNING], [SUCCESS]], np.int64),
            np.array([[0], [1]], np.int64),
            np.ones((2, 1), bool),
            np.array([2], np.int64),
            [Piece(stream=0, start=0, steps=2, outcome=SUCCESS, episode=0, t0=0)],
        )
        # Missing driver fails unless all_policy=True is passed.
        with self.assertRaisesRegex(ValueError, "requires driver"):
            Window.from_arrays(*base)
        w_ok = Window.from_arrays(*base, all_policy=True)
        np.testing.assert_array_equal(w_ok["driver"], [DRIVER_POLICY, DRIVER_POLICY])
        # Empty windows need no driver.
        empty = Window.from_arrays(
            np.zeros((0, 1, 2), np.float32),
            np.zeros((0, 1, 2), np.float32),
            np.zeros((0, 1, 1), np.float32),
            np.zeros((0, 1), np.float32),
            np.full((0, 1), RUNNING, np.int64),
            np.zeros((0, 1), np.int64),
            np.zeros((0, 1), bool),
            np.zeros(1, np.int64),
            [],
        )
        self.assertEqual(empty.num_steps, 0)
        self.assertEqual(empty["driver"].shape, (0,))

        # Reject version values outside signed int64 range.
        with self.assertRaisesRegex(ValueError, "overflows signed int64"):
            Window.from_arrays(
                *base,
                all_policy=True,
                piece_policy_versions=np.array([(1 << 64) - 1], dtype=np.uint64),
            )
        with self.assertRaisesRegex(ValueError, "overflows signed int64"):
            Window.from_arrays(*base, all_policy=True, piece_policy_versions=[1 << 63])
        # Reject half-specified, mismatched, or non-finite memory and expert rows.
        zeros_mem = np.zeros((2, 1, 2), np.float32)
        with self.assertRaisesRegex(ValueError, "mem.prev and mem.next"):
            Window.from_arrays(
                *base, all_policy=True, channels={"memory_prev": zeros_mem}
            )
        with self.assertRaisesRegex(ValueError, "mem.prev and mem.next"):
            Window.from_arrays(
                *base, all_policy=True, channels={"memory_next": zeros_mem}
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            Window.from_arrays(
                *base,
                all_policy=True,
                channels={
                    "memory_prev": zeros_mem,
                    "memory_next": np.zeros((2, 1, 3), np.float32),
                },
            )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            Window.from_arrays(
                *base,
                all_policy=True,
                channels={
                    "memory_prev": np.array([[[np.nan]], [[0.0]]], np.float32),
                    "memory_next": np.zeros((2, 1, 1), np.float32),
                },
            )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            Window.from_arrays(
                *base,
                all_policy=True,
                channels={
                    "memory_prev": np.zeros((2, 1, 1), np.float32),
                    "memory_next": np.array([[[np.inf]], [[0.0]]], np.float32),
                },
            )
        # Non-finite memory on taken-but-invalid rows fails; untaken padding is ignored.
        ragged_mem = (
            np.zeros((2, 2, 2), np.float32),
            np.zeros((2, 2, 2), np.float32),
            np.zeros((2, 2, 1), np.float32),
            np.ones((2, 2), np.float32),
            np.array([[RUNNING, RUNNING], [NONFINITE, RUNNING]], np.int64),
            np.array([[0, 0], [1, 0]], np.int64),
            np.array([[True, True], [False, False]], bool),
            np.array([2, 1], np.int64),
            [
                Piece(stream=0, start=0, steps=2, outcome=NONFINITE, episode=0, t0=0),
                Piece(stream=1, start=0, steps=1, outcome=RUNNING, episode=1, t0=0),
            ],
        )
        # Taken-but-invalid row (1, 0) with NaN/Inf in memory_prev or memory_next fails.
        bad_prev = np.zeros((2, 2, 1), np.float32)
        bad_prev[1, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            Window.from_arrays(
                *ragged_mem,
                all_policy=True,
                channels={
                    "memory_prev": bad_prev,
                    "memory_next": np.zeros((2, 2, 1), np.float32),
                },
            )
        bad_next = np.zeros((2, 2, 1), np.float32)
        bad_next[1, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            Window.from_arrays(
                *ragged_mem,
                all_policy=True,
                channels={
                    "memory_prev": np.zeros((2, 2, 1), np.float32),
                    "memory_next": bad_next,
                },
            )
        # Untaken padding row (1, 1) with NaN/Inf in memory_prev and memory_next is ignored.
        pad_prev = np.zeros((2, 2, 1), np.float32)
        pad_prev[1, 1, 0] = np.nan
        pad_next = np.zeros((2, 2, 1), np.float32)
        pad_next[1, 1, 0] = np.inf
        w_pad = Window.from_arrays(
            *ragged_mem,
            all_policy=True,
            channels={"memory_prev": pad_prev, "memory_next": pad_next},
        )
        self.assertTrue(bool(np.isfinite(w_pad["mem.prev"]).all()))
        self.assertTrue(bool(np.isfinite(w_pad["mem.next"]).all()))

    def test_from_arrays_attaches_act_exec_for_non_wide_grid(self) -> None:
        action = np.array([[[0.25]], [[0.75]]], dtype=np.float32)
        base = (
            np.zeros((2, 1, 2), np.float32),
            np.zeros((2, 1, 2), np.float32),
            action,
            np.ones((2, 1), np.float32),
            np.array([[RUNNING], [SUCCESS]], np.int64),
            np.array([[0], [1]], np.int64),
            np.ones((2, 1), bool),
            np.array([2], np.int64),
            [Piece(stream=0, start=0, steps=2, outcome=SUCCESS, episode=0, t0=0)],
        )
        non_wide = Grid.from_arrays(*base)
        non_wide.wide = False
        with mock.patch.object(Grid, "from_arrays", return_value=non_wide):
            w = Window.from_arrays(*base, all_policy=True)
        self.assertEqual(w.primary_view, "segmented")
        self.assertIn("act.exec", w.arrays)
        np.testing.assert_array_equal(w["act.exec"], [[0.25], [0.75]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            Window.from_arrays(
                *base,
                all_policy=True,
                channels={"expert": np.array([[[np.inf]], [[0.0]]], np.float32)},
            )
        with self.assertRaises(ValueError):
            Window.from_arrays(*base, all_policy=True, piece_policy_versions=[1, 2])
        with self.assertRaises(TypeError):
            Window.from_arrays(*base, all_policy=True, piece_policy_versions=[True])
        with self.assertRaises(ValueError):
            Window.from_arrays(
                *base, all_policy=True, piece_policy_versions=np.array([True])
            )
        with self.assertRaises(TypeError):
            Window.from_arrays(
                *base,
                all_policy=True,
                piece_policy_versions={0: 1},  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            Window.from_arrays(
                *base,
                all_policy=True,
                channels={"expert": np.zeros((2, 1, 2), np.float32)},
            )
        with self.assertRaises(ValueError):
            Window.from_arrays(
                *base,
                all_policy=True,
                records={"rec.dup": np.zeros((3, 1), np.float32)},
            )
        with self.assertRaises(ValueError):
            Window.from_arrays(
                *base, all_policy=True, records={"time": np.zeros((2, 1), np.float32)}
            )
        with self.assertRaises(ValueError):
            Window.from_arrays(
                *base, all_policy=True, records={"time": np.zeros((3, 1), np.float64)}
            )
        # Colliding reserved keys and canonical optional aliases fail closed in both directions.
        for bad_ch in (
            "reward",
            "act.exec",
            "obs.actor",
            "episode.id",
            "rec.time",
            "obs.image.ego",
            "mem.prev",
            "mem.next",
            "act.expert",
            "act.mean",
            "policy.parameter_generation",
        ):
            with self.subTest(bad_channel=bad_ch):
                with self.assertRaisesRegex(ValueError, "collides"):
                    Window.from_arrays(
                        *base,
                        all_policy=True,
                        channels={bad_ch: np.zeros((2, 1, 1), np.float32)},
                    )

    def test_optional_memory_pair_and_mixed_parameter_generation_fail_closed(
        self,
    ) -> None:
        ev0 = episode(eid=0, steps=2)
        ev1 = episode(eid=1, steps=2)
        for bad_key in ("memory_prev", "memory_next"):
            one_sided = {**ev0, bad_key: np.zeros((2, 3), np.float32)}
            with self.assertRaisesRegex(ValueError, "mem.prev and mem.next"):
                Window.from_episodes([one_sided], ["a"], [3])
            grid = Grid(
                steps=2,
                first_episode=0,
                observation=[("obs", 2)],
                envs=1,
                action_dim=1,
                critic_dim=0,
                terms=(0, 0, 0),
                max_steps=4,
                wide=False,
            )
            builder = WindowBuilder(grid, ["a"], [3])
            with self.assertRaisesRegex(ValueError, "mem.prev and mem.next"):
                builder.add({**one_sided, "advanced_seconds": 0.04})
            # Rejected add() must not mutate builder/grid state; valid retry finishes cleanly.
            self.assertEqual(len(builder.versions), 0)
            self.assertEqual(len(grid.pieces), 0)
            builder.add({**ev0, "advanced_seconds": 0.04})
            grid.finish(2)
            w_retry = builder.finish()
            self.assertEqual(len(w_retry.reward), 2)
            self.assertNotIn("mem.prev", w_retry.arrays)
            self.assertNotIn("mem.next", w_retry.arrays)

        # Mixed parameter_generation across pieces fails closed in both paths without mutating builder.
        with_gen = {**ev1, "parameter_generation": np.array([7, 7], dtype=np.int64)}
        with self.assertRaisesRegex(ValueError, "policy.parameter_generation"):
            Window.from_episodes([ev0, with_gen], ["a"], [3])
        grid2 = Grid(
            steps=2,
            first_episode=0,
            observation=[("obs", 2)],
            envs=2,
            action_dim=1,
            critic_dim=0,
            terms=(0, 0, 0),
            max_steps=4,
            wide=False,
        )
        builder2 = WindowBuilder(grid2, ["a"], [3])
        builder2.add({**ev0, "advanced_seconds": 0.04})
        with self.assertRaisesRegex(ValueError, "policy.parameter_generation"):
            builder2.add({**with_gen, "advanced_seconds": 0.04})
        self.assertEqual(len(builder2.versions), 1)
        self.assertEqual(len(grid2.pieces), 1)
        builder2.add({**ev1, "advanced_seconds": 0.04})
        grid2.finish(2)
        w_retry2 = builder2.finish()
        self.assertEqual(len(w_retry2.reward), 4)
        self.assertNotIn("policy.parameter_generation", w_retry2.arrays)

    def test_from_arrays_rejects_paired_optional_per_decision_channels_and_allows_modality_pairs(
        self,
    ) -> None:
        obs = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
        nxt = np.arange(10, 18, dtype=np.float32).reshape(2, 2, 2)
        act = np.zeros((2, 2, 1), np.float32)
        rew = np.zeros((2, 2), np.float32)
        out = np.full((2, 2), SUCCESS, np.int64)
        ep_step = np.zeros((2, 2), np.int64)
        valid = np.ones((2, 2), np.bool_)
        lengths = np.array([2, 2], np.int64)
        pieces = [
            Piece(stream=0, start=0, steps=1, outcome=SUCCESS, episode=0, t0=0),
            Piece(stream=0, start=1, steps=1, outcome=SUCCESS, episode=2, t0=0),
            Piece(stream=1, start=0, steps=1, outcome=SUCCESS, episode=1, t0=0),
            Piece(stream=1, start=1, steps=1, outcome=SUCCESS, episode=3, t0=0),
        ]
        # Reject next_* pairs on per-decision optional channels.
        for bad_ch in (
            {"expert": act, "next_expert": act},
            {
                "parameter_generation": np.ones((2, 2), np.int64),
                "next_parameter_generation": np.ones((2, 2), np.int64),
            },
        ):
            with self.assertRaisesRegex(ValueError, "cannot pair with next_"):
                Window.from_arrays(
                    obs,
                    nxt,
                    act,
                    rew,
                    out,
                    ep_step,
                    valid,
                    lengths,
                    pieces,
                    channels=bad_ch,
                    all_policy=True,
                )
        # Allow other paired modalities lazily.
        pn = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        pn_nxt = pn + 100.0
        w = Window.from_arrays(
            obs,
            nxt,
            act,
            rew,
            out,
            ep_step,
            valid,
            lengths,
            pieces,
            channels={"pointnet": pn, "next_pointnet": pn_nxt},
            all_policy=True,
        )
        self.assertIn("pointnet", w.arrays.pending)
        self.assertEqual(w["pointnet"].shape, (8, 3))
        np.testing.assert_array_equal(w["pointnet"][w.next_row[0]], pn_nxt[0, 0])

    def test_segmented_window_grid_materializes_successors_lazily(self) -> None:
        g = Grid(3, 0, [("o", 2)], 1, 1, critic_dim=2, wide=False)
        b = WindowBuilder(g, ["a"], [3])
        e0 = episode(eid=0, steps=1, outcome=TIME_LIMIT)
        e0["observation"] = np.array([[1.0, 2.0], [9.0, 10.0]], np.float32)
        e0["critic"] = np.array([[11.0, 12.0], [19.0, 20.0]], np.float32)
        e0["advanced_seconds"] = 0.1
        e1 = episode(eid=1, steps=2, outcome=RUNNING)
        e1["observation"] = np.array([[3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], np.float32)
        e1["critic"] = np.array([[13.0, 14.0], [15.0, 16.0], [17.0, 18.0]], np.float32)
        e1["advanced_seconds"] = 0.2
        b.add(e0)
        b.add(e1)
        g.finish(3)
        w = b.finish()
        mat = w.grid
        assert mat is not None
        self.assertIsNone(vars(mat)["_next_obs"])
        self.assertIsNone(vars(mat)["_next_critic"])
        np.testing.assert_array_equal(
            mat.gather_next(np.array([[True], [False], [True]])),
            [[9.0, 10.0], [7.0, 8.0]],
        )
        self.assertIsNone(vars(mat)["_next_obs"])
        np.testing.assert_array_equal(
            mat.next_obs[:, 0], [[9.0, 10.0], [5.0, 6.0], [7.0, 8.0]]
        )
        np.testing.assert_array_equal(
            mat.next_critic[:, 0], [[19.0, 20.0], [15.0, 16.0], [17.0, 18.0]]
        )
