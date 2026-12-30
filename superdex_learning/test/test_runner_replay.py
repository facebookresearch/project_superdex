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

import argparse
import os
import tempfile
import unittest
from collections.abc import Mapping
from datetime import timedelta
from functools import partial
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Barrier
from pathlib import Path
from typing import Any
from unittest import mock

import superdex.lab as sdl
import torch
import torch.distributed as dist
from superdex.learning import trainer
from superdex.learning.common.checkpoints import REPLAY, REPLAY_MANIFEST
from superdex.learning.common.records import Window
from superdex.learning.common.run import Policy, RunConfig, Runner

from .test_evaluation import run_two_ranks
from .test_trainer import asset

LAB = "tasks/wuji_reorient/wuji_reorient.superdex_lab"


class _ShardAlg:
    """One weight, and a replay in a file per checkpoint, or in the rolling file."""

    def __init__(self, *, rolling: bool = False) -> None:
        self.rolling = rolling
        self.weight = torch.tensor([1.0])
        self.rows: list[int] = [0]
        self.aborted: list[Any] = []

    def policy(self, path: str, explore: bool) -> Policy:
        Path(path).write_text("{}", encoding="utf-8")
        return Policy(path)

    def learn(self, w: Window) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {"weight": self.weight.clone()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.weight = state["weight"].clone()

    def save_replay(self, path: str, iteration: int) -> None:
        torch.save({"iter": iteration, "rows": self.rows}, path)

    def load_replay(self, path: str, iteration: int) -> bool:
        self.rows = torch.load(path, weights_only=True)["rows"]
        return True

    def prepare_replay_commit(
        self, directory: str, iteration: int
    ) -> dict[str, Any] | None:
        if self.rolling:
            return None
        folder, shard = Path(directory, "shards"), f"shard_{iteration}.pt"
        folder.mkdir(exist_ok=True)
        torch.save(self.rows, folder / shard)
        (folder / REPLAY_MANIFEST).write_text("{}", encoding="utf-8")
        return {"rel_path": "shards", "shards": [{"filename": shard}]}

    def stage_replay_restore(
        self, locator: Mapping[str, Any], directory: str, iteration: int
    ) -> list[int]:
        (shard,) = locator["shards"]
        path = os.path.join(directory, locator["rel_path"], shard["filename"])
        return torch.load(path, weights_only=True)

    def commit_replay_restore(self, staged: list[int]) -> None:
        self.rows = staged

    def abort_replay_restore(self, staged: list[int]) -> None:
        self.aborted.append(staged)


class _MeshAlg(_ShardAlg):
    """Loads its weights in a collective."""

    def __init__(self, *, broken: bool) -> None:
        super().__init__()
        self.broken = broken
        self.loads = 0

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.loads += 1
        dist.barrier()
        if self.broken:
            raise KeyError("weight")
        super().load_state_dict(state)


def _resume_rank(
    rank: int, port: int, ready: Barrier, results: Queue, root: str, broken: int | None
) -> None:
    ready.wait(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, 3, is_master=False)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    log_dir = os.path.join(root, "run")
    args = argparse.Namespace(
        log_dir=log_dir,
        sync_dir=os.path.join(root, "mirror"),
        resume_from=None,
        eval_only=False,
    )
    alg = _MeshAlg(broken=rank == broken)
    with sdl.Collector(asset(LAB), 2, seed=0) as collector:
        runner = Runner("cartpole", RunConfig(), collector, alg, 2, 2, log_dir, rank, 2)
        try:
            outcome = str(trainer._resume(runner, args, {}))
        except Exception as exc:
            outcome = f"{type(exc).__name__}: {exc}"
    state = (alg.weight.item(), alg.rows, alg.loads, len(alg.aborted))
    results.put((rank, (outcome, state)))


def _rank_args(root: str, broken: int | None, *args: Any) -> tuple[Any, ...]:
    return (*args, root, broken)


class RunnerReplayTest(unittest.TestCase):
    def test_a_two_rank_resume_restores_or_fails_on_both_ranks(self) -> None:
        fresh, failed = (1.0, [0], 0, 0), "RuntimeError: {} failed on rank(s) [{}]"
        for case, broken, errors, states in (
            ("whole", None, ("4", "4"), ((3.0, [3] * 5, 1, 0), (3.0, [0], 1, 0))),
            (
                "shard lost",
                None,
                ("FileNotFoundError", failed.format("fetching the checkpoint", 0)),
                (fresh, fresh),
            ),
            (
                "checkpoint torn",
                None,
                ("UnpicklingError", failed.format("reading the checkpoint", 0)),
                (fresh, fresh),
            ),
            (
                "shard torn",
                None,
                (
                    "UnpicklingError",
                    failed.format("reading the checkpoint's replay", 0),
                ),
                (fresh, fresh),
            ),
            (
                "weights refused",
                1,
                (failed.format("loading the checkpoint's weights", 1), "KeyError"),
                ((3.0, [0], 1, 1), (1.0, [0], 1, 0)),
            ),
        ):
            with self.subTest(case), tempfile.TemporaryDirectory() as root:
                mirror, run = Path(root, "mirror"), Path(root, "run")
                mirror.mkdir()
                run.mkdir()
                source = _ShardAlg()
                source.weight, source.rows = torch.tensor([3.0]), [3] * 5
                with sdl.Collector(asset(LAB), 2, seed=0) as collector:
                    Runner(
                        "cartpole", RunConfig(), collector, source, 2, 2, str(mirror)
                    ).save(str(mirror / "model_3.pt"), 3)
                shard = mirror / "shards" / "shard_3.pt"
                if case == "shard lost":
                    shard.unlink()
                elif case == "shard torn":
                    shard.write_bytes(b"torn")
                elif case == "checkpoint torn":
                    (run / "model_3.pt").write_bytes(b"torn")
                out = run_two_ranks(
                    _resume_rank, partial(_rank_args, root, broken), timeout_s=90.0
                )
                for rank in (0, 1):
                    outcome, state = out[rank]
                    self.assertTrue(outcome.startswith(errors[rank]), outcome)
                    self.assertEqual(state, states[rank])
                if case == "shard lost":
                    self.assertFalse((run / "model_3.pt").exists())

    def test_a_resume_restores_the_replay_its_checkpoint_names(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            sdl.Collector(asset(LAB), 2, seed=0) as collector,
        ):

            def runner(alg: _ShardAlg) -> Runner:
                return Runner("cartpole", RunConfig(), collector, alg, 2, 2, tmp)

            source = _ShardAlg()
            for iteration in (3, 4):
                source.weight = torch.tensor([float(iteration)])
                source.rows = [iteration] * 5
                runner(source).save(f"{tmp}/model_{iteration}.pt", iteration)
            self.assertFalse(os.path.exists(f"{tmp}/{REPLAY}"))
            saved = torch.load(f"{tmp}/model_3.pt", weights_only=True)
            self.assertEqual(
                saved["infos"]["replay_locator"],
                {"rel_path": "shards", "shards": [{"filename": "shard_3.pt"}]},
            )

            for directory, eval_only, rows in (
                (tmp, False, [3] * 5),
                (tmp, True, [0]),
                (None, False, [0]),
            ):
                with self.subTest(directory=directory, eval_only=eval_only):
                    alg = _ShardAlg()
                    resumed = runner(alg).load_saved(
                        saved, directory, eval_only=eval_only
                    )
                    self.assertEqual((resumed, alg.rows), (3, rows))
                    self.assertEqual(alg.weight.item(), 3.0)

            alg = _ShardAlg()
            with (
                mock.patch.object(alg, "load_state_dict", side_effect=KeyError("w")),
                self.assertRaises(KeyError),
            ):
                runner(alg).load_saved(saved, tmp)
            self.assertEqual((alg.rows, alg.aborted), ([0], [[3] * 5]))

            os.unlink(f"{tmp}/shards/shard_3.pt")
            alg = _ShardAlg()
            with self.assertRaises(FileNotFoundError):
                runner(alg).load_saved(saved, tmp)
            self.assertEqual((alg.weight.item(), alg.rows), (1.0, [0]))

            # Without a locator, the rolling file is written and read.
            rolling = _ShardAlg(rolling=True)
            rolling.rows = [7]
            runner(rolling).save(f"{tmp}/model_5.pt", 5)
            saved = torch.load(f"{tmp}/model_5.pt", weights_only=True)
            self.assertNotIn("replay_locator", saved["infos"])
            alg = _ShardAlg()
            runner(alg).load_saved(saved, tmp)
            self.assertEqual(alg.rows, [7])
