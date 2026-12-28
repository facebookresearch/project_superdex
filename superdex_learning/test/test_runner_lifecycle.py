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

"""Runner lifecycle hooks: `PreparesWindow`, `PendingUpdates` and ``save_final``."""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

import superdex.lab as sdl
import torch
from superdex.learning.common import run as run_module
from superdex.learning.common.records import Window
from superdex.learning.common.run import (
    EnvSpec,
    Policy,
    RunConfig,
    Runner,
    write_zero_policy,
)

from .test_trainer import asset, LAB


class LifecycleAlgorithm:
    """Records its updates, snapshots and saves in order."""

    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec
        self.iteration = -1
        self.events: list[tuple[str, int]] = []
        self.policy_follows: list[tuple[str, int]] = []

    def begin_iteration(self, iteration: int) -> None:
        self.iteration = iteration

    def policy(self, path: str, explore: bool) -> Policy:
        self.policy_follows = self.events[-1:]
        return Policy(write_zero_policy(path, self.spec))

    def learn(self, w: Window) -> dict[str, float]:
        self.events.append(("learn", self.iteration))
        return {"Train/mean_reward": 0.0}

    def prepare_snapshot(
        self, iteration: int, *, timeout_s: float | None = None
    ) -> None:
        self.events.append(("snapshot", iteration))

    def state_dict(self) -> dict[str, Any]:
        self.events.append(("state_dict", self.iteration))
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass


class TrackingRecipe:
    def __init__(self) -> None:
        self.order: list[tuple[str, int]] = []

    def prepare_window(self, iteration: int) -> None:
        self.order.append(("prepare_window", iteration))

    def globals(self) -> dict[str, float]:
        self.order.append(("globals", len(self.order)))
        return {}

    def observe(
        self, w: Window, steps: int, clock: int, world_size: int
    ) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any], clock: int) -> None:
        pass


class CountingRecipe(TrackingRecipe):
    """Keeps its windows' draws, which a resume must not repeat, and pushes their count."""

    def __init__(self) -> None:
        super().__init__()
        self.draws: list[int] = []

    def prepare_window(self, iteration: int) -> None:
        self.draws.append(iteration)

    def globals(self) -> dict[str, float]:
        return {"push_ramp": float(len(self.draws))}

    def state_dict(self) -> dict[str, Any]:
        return {"draws": self.draws}


class RunnerLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = self.enterContext(tempfile.TemporaryDirectory())
        self.collector = self.enterContext(sdl.Collector(asset(LAB), 1, seed=0))
        self.alg = LifecycleAlgorithm(EnvSpec.of(self.collector))
        self.runner = Runner("t", RunConfig(), self.collector, self.alg, 2, 2, self.dir)

    def test_unsaved_last_iteration_still_drains_before_export(self) -> None:
        self.runner.run(range(3), save_interval=10, save_final=False)
        self.assertEqual(
            self.alg.events,
            [
                ("learn", 0),
                ("snapshot", 0),
                ("state_dict", 0),
                ("learn", 1),
                ("learn", 2),
                ("snapshot", 2),
            ],
        )
        self.assertNotIn("model_2.pt", os.listdir(self.dir))
        self.assertEqual(self.alg.policy_follows, [("snapshot", 2)])

    def test_the_last_iteration_is_saved_once_by_default(self) -> None:
        self.runner.run(range(3), save_interval=10)
        self.assertEqual(
            self.alg.events[-3:], [("learn", 2), ("snapshot", 2), ("state_dict", 2)]
        )
        self.assertIn("model_2.pt", os.listdir(self.dir))


class FailedDrainTest(unittest.TestCase):
    def test_a_failed_drain_still_checkpoints_an_early_stop(self) -> None:
        # Preemption often takes the learner first: keep the progress already applied.
        for error, stop, iterations in (
            (ConnectionError("gone"), True, 3),
            (TimeoutError("gone"), True, 3),
            # A reply that failed to load may have changed some weights.
            (RuntimeError("gone"), True, 3),
            (ConnectionError("gone"), True, 1),
            (ConnectionError("gone"), False, 3),
        ):
            with (
                self.subTest(error=error, stop=stop, iterations=iterations),
                tempfile.TemporaryDirectory() as d,
                sdl.Collector(asset(LAB), 1, seed=0) as collector,
            ):
                alg = LifecycleAlgorithm(EnvSpec.of(collector))
                drain = alg.prepare_snapshot = mock.Mock(side_effect=error)
                runner = Runner("t", RunConfig(), collector, alg, 2, 2, d)
                args = range(iterations), 10, SimpleNamespace(requested=stop)
                early = stop and iterations > 1
                saved = early and isinstance(error, OSError)
                if saved:
                    with self.assertLogs(run_module.logger, "ERROR") as logs:
                        self.assertTrue(runner.run(*args))
                    self.assertIn("gone", "".join(logs.output))
                else:
                    with self.assertRaisesRegex(type(error), "gone"):
                        runner.run(*args)
                self.assertEqual("model_0.pt" in os.listdir(d), saved)
                limit = runner.stop_drain_timeout_s if early else None
                drain.assert_called_once_with(0, timeout_s=limit)


class PreparesWindowTest(unittest.TestCase):
    def test_prepare_window_runs_once_before_each_window_in_both_loops(self) -> None:
        for overlap in (False, True):
            with (
                self.subTest(overlap=overlap),
                tempfile.TemporaryDirectory() as d,
                sdl.Collector(asset(LAB), 1, seed=0) as collector,
            ):
                recipe = TrackingRecipe()
                alg = LifecycleAlgorithm(EnvSpec.of(collector))
                Runner(
                    "t",
                    RunConfig(),
                    collector,
                    alg,
                    2,
                    2,
                    d,
                    recipe=recipe,
                    overlap_update=overlap,
                ).run(range(2, 9, 3), save_interval=10)
                self.assertEqual(
                    [e for e in recipe.order if e[0] == "prepare_window"],
                    [("prepare_window", i) for i in (2, 5, 8)],
                )
                for i, event in enumerate(recipe.order):
                    if event[0] == "prepare_window":
                        self.assertEqual(recipe.order[i + 1][0], "globals")

    def test_overlapped_checkpoints_leave_out_the_next_windows_preparation(
        self,
    ) -> None:
        saved: dict[bool, list[Any]] = {}
        for overlap in (False, True):
            with (
                tempfile.TemporaryDirectory() as d,
                sdl.Collector(asset(LAB), 1, seed=0) as collector,
            ):
                recipe = CountingRecipe()
                runner = Runner(
                    "t",
                    RunConfig(),
                    collector,
                    LifecycleAlgorithm(EnvSpec.of(collector)),
                    2,
                    2,
                    d,
                    recipe=recipe,
                    overlap_update=overlap,
                )
                runner.run(range(3), save_interval=1)
                infos = [
                    torch.load(os.path.join(d, f"model_{i}.pt"))["infos"]
                    for i in range(3)
                ]
                saved[overlap] = [(i["recipe"], i["env_state"]) for i in infos]
        self.assertEqual(
            [state for state, _ in saved[True]],
            [{"draws": [0]}, {"draws": [0, 1]}, {"draws": [0, 1, 2]}],
        )
        self.assertEqual(saved[True], saved[False])
