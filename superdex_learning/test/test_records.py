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

import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import numpy.testing as npt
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
from superdex.lab.rollout.grid import Grid
from superdex.learning.common.records import Window, WindowBuilder
from superdex.learning.common.run import EnvSpec, RunConfig, Runner
from superdex.learning.dagger.dagger_ppo import DaggerPpo
from superdex.learning.ppo.ppo import default_config, Ppo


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
        builder.add(with_gen)
        with self.assertRaisesRegex(ValueError, "parameter_generation"):
            builder.finish()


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
