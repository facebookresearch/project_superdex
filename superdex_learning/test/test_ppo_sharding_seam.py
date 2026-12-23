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
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from superdex.learning.common.distributed import (
    global_moments,
    RowWeightedPPO,
    ShardingStrategy,
    sync_row_weighted_adaptive_kl,
    update_normalization,
)
from superdex.learning.common.run import CollectiveCheckpointing, EnvSpec, Runner
from superdex.learning.ppo.kl_penalty import KLPenaltyPPO
from superdex.learning.ppo.ppo import default_config, Ppo
from tensordict import TensorDict
from torch import nn


class _RecordingSharding:
    def __init__(
        self,
        *,
        collective: bool = True,
        fail_step: bool = False,
        fail_cleanup: bool = False,
    ) -> None:
        self.collective_group: Any = None
        self.collective = collective
        self.fail_step = fail_step
        self.fail_cleanup = fail_cleanup
        self.reduce_calls = 0
        self.step_calls = 0
        self.flush_calls = 0
        self.failed_calls = 0
        self.save_calls = 0
        self.load_calls = 0
        self.refresh_calls = 0
        self.view_entries = 0

    def reduce_and_clip(self, alg: Any) -> torch.Tensor:
        self.reduce_calls += 1
        return torch.zeros(2)

    def step_optimizer(self, alg: Any) -> torch.Tensor | None:
        self.step_calls += 1
        if self.fail_step:
            raise RuntimeError("primary step boom")
        alg.optimizer.step()
        alg.optimizer.zero_grad(set_to_none=True)
        return torch.tensor(True)

    def flush_skipped_steps(self, alg: Any) -> int:
        self.flush_calls += 1
        return int(alg.skipped_steps)

    def on_failed_step(self, alg: Any) -> None:
        self.failed_calls += 1
        if self.fail_cleanup:
            raise ValueError("secondary cleanup error")
        alg.optimizer.zero_grad(set_to_none=True)

    def full_state(self, alg: Any) -> dict[str, Any]:
        self.save_calls += 1
        return alg.save_unsharded()

    def load_state(
        self,
        alg: Any,
        state: dict[str, Any],
        load_cfg: dict[str, Any] | None = None,
        strict: bool = True,
    ) -> bool:
        self.load_calls += 1
        return alg.load_unsharded(state, load_cfg, strict=strict)

    def uses_collective_checkpoint(self) -> bool:
        return self.collective

    def refresh_replicas(self, *, force: bool = False) -> None:
        del force
        self.refresh_calls += 1

    @contextmanager
    def unsharded_actor_view(self, actor: nn.Module) -> Iterator[None]:
        del actor
        self.view_entries += 1
        yield


def _make_storage(obs: TensorDict) -> RolloutStorage:
    storage = RolloutStorage("rl", 4, 3, obs, [2], "cpu")
    for _ in range(3):
        tr = RolloutStorage.Transition()
        tr.observations = obs.clone()
        tr.actions = torch.zeros(4, 2)
        tr.values = torch.zeros(4, 1)
        tr.actions_log_prob = torch.zeros(4)
        tr.distribution_params = (torch.zeros(4, 2), torch.ones(4, 2) * 0.5)
        tr.rewards = torch.ones(4)
        tr.dones = torch.zeros(4)
        storage.add_transition(tr)
    return storage


def _make_alg(alg_cls: type[RowWeightedPPO]) -> tuple[RowWeightedPPO, TensorDict]:
    torch.manual_seed(5)
    obs = TensorDict.from_dict(
        {"actor": torch.randn(4, 6), "critic": torch.randn(4, 6)}, batch_size=[4]
    )
    actor = MLPModel(
        obs,
        {"actor": ["actor"]},
        "actor",
        2,
        hidden_dims=[8],
        distribution_cfg={
            "class_name": "rsl_rl.modules.GaussianDistribution",
            "init_std": 0.5,
        },
    )
    critic = MLPModel(obs, {"critic": ["critic"]}, "critic", 1, hidden_dims=[8])
    alg = alg_cls(
        actor,
        critic,
        _make_storage(obs),
        num_learning_epochs=1,
        num_mini_batches=2,
        schedule="fixed",
        use_fused_adam=False,
    )
    return alg, obs


class PpoShardingSeamTest(unittest.TestCase):
    def test_row_weighted_and_kl_penalty_delegate_to_sharding_strategy(self) -> None:
        kl_alg, kl_obs = _make_alg(KLPenaltyPPO)
        kl_strategy = _RecordingSharding()
        self.assertIsInstance(kl_strategy, ShardingStrategy)
        kl_alg.sharding = kl_strategy
        kl_alg.set_rows(12)
        kl_alg.compute_returns(kl_obs)
        losses = kl_alg.update()
        self.assertIn("surrogate", losses)
        self.assertEqual(kl_strategy.reduce_calls, 2)
        self.assertEqual(kl_strategy.step_calls, 2)
        self.assertEqual(kl_strategy.flush_calls, 1)
        self.assertEqual(kl_strategy.failed_calls, 0)
        saved = kl_alg.save()
        self.assertEqual(kl_strategy.save_calls, 1)
        kl_alg.load(saved, None, strict=True)
        self.assertEqual(kl_strategy.load_calls, 1)

        rw_alg, rw_obs = _make_alg(RowWeightedPPO)
        rw_strategy = _RecordingSharding()
        rw_alg.sharding = rw_strategy
        rw_alg.set_rows(12)
        rw_alg.compute_returns(rw_obs)
        rw_losses = rw_alg.update()
        self.assertIn("surrogate", rw_losses)
        self.assertEqual(rw_strategy.reduce_calls, 2)
        self.assertEqual(rw_strategy.step_calls, 2)
        self.assertEqual(rw_strategy.flush_calls, 1)
        rw_saved = rw_alg.save()
        self.assertEqual(rw_strategy.save_calls, 1)
        rw_alg.load(rw_saved, None, strict=True)
        self.assertEqual(rw_strategy.load_calls, 1)

    def test_failed_step_cleanup_runs_and_preserves_primary_error(self) -> None:
        for alg_cls in (RowWeightedPPO, KLPenaltyPPO):
            with self.subTest(alg_cls=alg_cls.__name__):
                alg, obs = _make_alg(alg_cls)
                strategy = _RecordingSharding(fail_step=True, fail_cleanup=True)
                alg.sharding = strategy
                alg.set_rows(12)
                alg.compute_returns(obs)
                with self.assertRaisesRegex(RuntimeError, "primary step boom"):
                    alg.update()
                self.assertEqual(strategy.failed_calls, 1)
                self.assertEqual(strategy.flush_calls, 1)

    def test_timed_all_reduce_uses_deferred_cuda_events_without_sync(self) -> None:
        alg, _ = _make_alg(RowWeightedPPO)
        recorded: list[str] = []

        class _FakeEvent:
            def __init__(self, *, enable_timing: bool = False) -> None:
                assert enable_timing

            def record(self) -> None:
                recorded.append("record")

            def synchronize(self) -> None:
                recorded.append("sync")

            def elapsed_time(self, _end: object) -> float:
                return 3.5

        fake_t = mock.MagicMock()
        fake_t.device = torch.device("cuda:0")
        grp = mock.MagicMock(name="dp_group")
        with (
            mock.patch.object(torch.cuda, "Event", _FakeEvent),
            mock.patch.object(
                torch.cuda, "synchronize", side_effect=AssertionError("no sync")
            ),
            mock.patch.object(dist, "all_reduce") as mock_ar,
        ):
            alg.timed_all_reduce(fake_t, group=grp)
        mock_ar.assert_called_once_with(fake_t, group=grp)
        self.assertEqual(recorded, ["record", "record"])
        self.assertEqual(alg.reduces, 1)
        self.assertEqual(len(alg._reduce_events), 1)
        self.assertAlmostEqual(alg.reduce_s, 0.0035, places=6)
        self.assertEqual(recorded, ["record", "record", "sync"])

    def test_timed_all_reduce_only_uses_radix_when_group_is_none(self) -> None:
        alg, _ = _make_alg(RowWeightedPPO)
        radix_calls: list[torch.Tensor] = []
        alg.radix_all_reduce = cast(Any, radix_calls.append)
        t = torch.ones(4)
        grp = mock.MagicMock(name="replica_group")
        with mock.patch.object(dist, "all_reduce") as mock_ar:
            alg.timed_all_reduce(t, group=grp)
            mock_ar.assert_called_once_with(t, group=grp)
            self.assertEqual(radix_calls, [])
            alg.timed_all_reduce(t)
            self.assertEqual(len(radix_calls), 1)
            mock_ar.assert_called_once()

    def test_record_reduce_timing_updates_public_counters(self) -> None:
        alg, _ = _make_alg(RowWeightedPPO)
        self.assertEqual(alg.reduces, 0)
        alg.record_reduce_timing(elapsed_s=0.25)
        self.assertEqual(alg.reduces, 1)
        self.assertAlmostEqual(alg.reduce_s, 0.25, places=6)

    def test_ppo_delegates_uses_collective_checkpoint_to_runner(self) -> None:
        spec = EnvSpec([("obs", 5)], [("act", 2)], [], [("crit", 5)])
        cfg = default_config()
        cfg["fused_adam"] = False
        cfg["actor"]["hidden_dims"] = [8]
        cfg["critic"]["hidden_dims"] = [8]
        ppo = Ppo(spec, cfg, np.ones(2, dtype=np.float32), num_envs=2, device="cpu")
        self.assertIsInstance(ppo, CollectiveCheckpointing)
        self.assertFalse(ppo.uses_collective_checkpoint())

        runner = Runner.__new__(Runner)
        runner.world_size = 2
        runner.algorithm = ppo
        self.assertFalse(runner._uses_collective_checkpoint())

        strategy = _RecordingSharding(collective=True)
        ppo.alg.sharding = strategy
        self.assertTrue(ppo.uses_collective_checkpoint())
        self.assertTrue(runner._uses_collective_checkpoint())

        state = ppo.state_dict()
        self.assertEqual(strategy.save_calls, 1)
        ppo.load_state_dict(state)
        self.assertEqual(strategy.load_calls, 1)
        self.assertEqual(strategy.refresh_calls, 1)
        ppo.load_weights(state)
        self.assertEqual(strategy.refresh_calls, 2)

        ppo.warm_start = mock.MagicMock(every_resume=False, bc_iterations=2)
        state_with_anchor = {
            **state,
            "warm_start": {
                "started_at": 0,
                "lr_target": 1e-3,
                "anchor": ppo.alg.actor.state_dict(),
            },
        }
        ppo.load_state_dict(state_with_anchor)
        self.assertEqual(strategy.view_entries, 1)

    def test_canonical_adaptive_kl_all_empty_update_and_kl_early_stop(self) -> None:
        alg, obs = _make_alg(RowWeightedPPO)
        strategy = _RecordingSharding()
        alg.sharding = strategy
        alg.set_rows(0)
        alg.compute_returns(obs)
        losses = alg.update()
        self.assertEqual(losses["surrogate"], 0.0)
        self.assertEqual(strategy.step_calls, 0)

        alg.schedule = "adaptive"
        alg.desired_kl = 0.01
        alg.learning_rate = 1e-3
        alg.optimizer.param_groups[0]["lr_ratio"] = 0.5
        kl = sync_row_weighted_adaptive_kl(alg, 0.4, 10)
        self.assertAlmostEqual(kl or 0.0, 0.04, places=6)
        self.assertAlmostEqual(alg.learning_rate, 1e-3 / 1.5, places=8)
        self.assertAlmostEqual(
            alg.optimizer.param_groups[0]["lr"], alg.learning_rate * 0.5, places=8
        )
        with self.assertRaisesRegex(ValueError, "row_count"):
            sync_row_weighted_adaptive_kl(alg, 0.0, -1)

        kl_alg, kl_obs = _make_alg(KLPenaltyPPO)
        assert isinstance(kl_alg, KLPenaltyPPO)
        kl_alg.kl_early_stop_threshold = 0.05
        self.assertFalse(kl_alg.sync_kl_early_stop(torch.tensor(0.5), 0))
        self.assertTrue(kl_alg.sync_kl_early_stop(torch.tensor(0.5), 1))
        self.assertFalse(kl_alg.sync_kl_early_stop(torch.tensor(0.01), 1))
        kl_alg.sharding = _RecordingSharding()
        kl_alg.set_rows(0)
        kl_alg.compute_returns(kl_obs)
        kl_zero = kl_alg.update()
        self.assertEqual(kl_zero["update_fraction"], 0.0)

    def test_strict_subgroup_isolates_dp_collectives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = str(Path(tmp) / "store")
            mp.spawn(
                _worker_strict_subgroup_dp,
                args=(4, store_path),
                nprocs=4,
                join=True,
            )

    def test_two_rank_sharded_adaptive_kl_active_and_empty_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = str(Path(tmp) / "store_kl")
            mp.spawn(
                _worker_active_empty_adaptive_kl,
                args=(2, store_path),
                nprocs=2,
                join=True,
            )

    def test_run_rsl_update_preserves_global_adv_normalization_without_local_renorm(
        self,
    ) -> None:
        alg, obs = _make_alg(RowWeightedPPO)
        alg.is_multi_gpu = True
        alg.normalize_advantage_per_mini_batch = True
        alg.set_rows = lambda _n: None  # type: ignore[method-assign]
        alg.compute_returns(obs)
        alg.storage.advantages.fill_(2.0)
        seen_flags: list[bool] = []
        seen_advs: list[torch.Tensor] = []

        def _fake_global_moments(
            x: torch.Tensor, distributed: bool, **kwargs: Any
        ) -> tuple[int, torch.Tensor, torch.Tensor]:
            del x, distributed, kwargs
            return (
                100,
                torch.tensor([10.0], dtype=torch.float64),
                torch.tensor([4.0], dtype=torch.float64),
            )

        orig_super_update = super(RowWeightedPPO, alg).update

        def _spy_super_update() -> dict[str, float]:
            seen_flags.append(bool(alg.normalize_advantage_per_mini_batch))
            for b in alg.storage.mini_batch_generator(alg.num_mini_batches, 1):
                assert b.advantages is not None
                seen_advs.append(b.advantages.detach().clone())
            alg.storage.clear()
            return {"value": 0.0, "surrogate": 0.0, "entropy": 0.0}

        del orig_super_update
        with (
            mock.patch(
                "superdex.learning.common.distributed.global_moments",
                side_effect=_fake_global_moments,
            ),
            mock.patch.object(
                PPO,
                "update",
                lambda _self: _spy_super_update(),
            ),
        ):
            alg.update()
        self.assertEqual(seen_flags, [False])
        self.assertTrue(alg.normalize_advantage_per_mini_batch)
        self.assertTrue(seen_advs)
        for adv in seen_advs:
            self.assertLess(float(adv.mean().item()), -3.5)

    def test_sharded_update_supports_warm_start_symmetry_hook(self) -> None:
        from superdex.learning.ppo.warm_start import hooked_update, WarmStart

        alg, obs = _make_alg(RowWeightedPPO)
        strategy = _RecordingSharding()
        alg.sharding = strategy
        alg.set_rows(12)
        alg.compute_returns(obs)
        anchor = copy.deepcopy(alg.actor).eval()
        with torch.no_grad():
            for p in alg.actor.parameters():
                p.add_(0.25)
        before = [p.detach().clone() for p in alg.actor.parameters()]
        warm_skip = WarmStart(
            kl_limit=1e-9, kl_iterations=2, lr_warmup_iterations=2, lr_warmup_start=0.5
        )
        _, metrics = hooked_update(warm_skip, alg, anchor, k=0, lr_target=1e-2)
        self.assertEqual(strategy.step_calls, 0)
        self.assertEqual(metrics["WarmStart/kl_skipped"], 2.0)
        self.assertAlmostEqual(metrics["WarmStart/lr"], 1e-2 * 0.625, places=6)
        for p, prev in zip(alg.actor.parameters(), before, strict=True):
            torch.testing.assert_close(p, prev)

        alg2, obs2 = _make_alg(RowWeightedPPO)
        strategy2 = _RecordingSharding()
        alg2.sharding = strategy2
        alg2.set_rows(12)
        alg2.compute_returns(obs2)
        anchor2 = copy.deepcopy(alg2.actor).eval()
        warm_bc = WarmStart(
            bc_coef=0.5, bc_iterations=2, lr_warmup_iterations=2, lr_warmup_start=0.5
        )
        losses, metrics2 = hooked_update(warm_bc, alg2, anchor2, k=0, lr_target=1e-2)
        self.assertIn("surrogate", losses)
        self.assertEqual(strategy2.step_calls, 2)
        self.assertAlmostEqual(metrics2["WarmStart/lr"], 1e-2 * 0.625, places=6)

    def test_start_loss_uses_sharding_subgroup_without_world_collective(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = str(Path(tmp) / "store_start_loss_sub")
            mp.spawn(
                _worker_start_loss_subgroup,
                args=(4, store_path),
                nprocs=4,
                join=True,
            )

    def test_two_rank_unsharded_kl_mean_over_ranks_active_and_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = str(Path(tmp) / "store_unsharded_kl")
            mp.spawn(
                _worker_unsharded_kl_active_and_none,
                args=(2, store_path),
                nprocs=2,
                join=True,
            )


def _worker_unsharded_kl_active_and_none(
    rank: int, world_size: int, store_path: str
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        alg, _ = _make_alg(KLPenaltyPPO)
        assert isinstance(alg, KLPenaltyPPO)
        alg.is_multi_gpu = True
        alg.gpu_world_size = 2
        alg.sharding = None
        alg.set_rows(12 if rank == 0 else 0)
        val = torch.tensor(0.25, dtype=torch.float32) if rank == 0 else None
        mean_kl = alg.mean_over_ranks(val)
        assert abs(mean_kl - 0.25) < 1e-6
    finally:
        dist.destroy_process_group()


def _worker_active_empty_adaptive_kl(
    rank: int, world_size: int, store_path: str
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        dp = dist.new_group(ranks=[0, 1])
        assert isinstance(dp, dist.ProcessGroup)
        alg, obs = _make_alg(RowWeightedPPO)
        alg.is_multi_gpu = True
        alg.gpu_world_size = 2
        alg.schedule = "adaptive"
        alg.desired_kl = 1e-6
        alg.learning_rate = 1e-3
        alg.num_learning_epochs = 2
        alg.num_mini_batches = 2
        alg.optimizer.param_groups[0]["lr_ratio"] = 0.5
        strat = _RecordingSharding()
        strat.collective_group = dp
        alg.sharding = strat
        alg.set_rows(12 if rank == 0 else 0)
        if rank == 0:
            alg.compute_returns(obs)
            for _ in range(alg.num_learning_epochs * alg.num_mini_batches):
                sync_row_weighted_adaptive_kl(alg, 1.2, 12, group=dp)
        else:
            global_moments(torch.empty((0, 1), dtype=torch.float64), True, group=dp)
            for _ in range(alg.num_learning_epochs * alg.num_mini_batches):
                sync_row_weighted_adaptive_kl(alg, 0.0, 0, group=dp)
        gathered: list[tuple[float, float]] = [(0.0, 0.0)] * 2
        dist.all_gather_object(
            gathered,
            (float(alg.learning_rate), float(alg.optimizer.param_groups[0]["lr"])),
            group=dp,
        )
        assert gathered[0] == gathered[1]
        assert gathered[0][0] < 1e-3
        assert abs(gathered[0][1] - gathered[0][0] * 0.5) < 1e-9
    finally:
        dist.destroy_process_group()


def _worker_strict_subgroup_dp(rank: int, world_size: int, store_path: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        g0 = dist.new_group(ranks=[0, 1])
        g1 = dist.new_group(ranks=[2, 3])
        sub = g0 if rank < 2 else g1
        assert isinstance(sub, dist.ProcessGroup)

        alg, _ = _make_alg(KLPenaltyPPO)
        assert isinstance(alg, KLPenaltyPPO)
        alg.is_multi_gpu = True
        alg.gpu_world_size = 2
        strat = _RecordingSharding()
        strat.collective_group = sub
        alg.sharding = strat

        local_rows = (
            (10 if rank == 0 else 20) if rank < 2 else (30 if rank == 2 else 50)
        )
        alg.set_rows(local_rows)
        assert alg.global_rows == (30 if rank < 2 else 80)

        x = torch.full((2, 2), 1.0 if rank < 2 else 9.0)
        cnt, mean, _ = global_moments(x, True, group=sub)
        assert cnt == 4
        torch.testing.assert_close(
            mean, torch.full((2,), 1.0 if rank < 2 else 9.0, dtype=torch.float64)
        )

        base_rows = torch.linspace(0.0, 2.0, 600).unsqueeze(1).expand(600, 5)
        if rank >= 2:
            base_rows = base_rows + 10.0
        obs_t = TensorDict(batch_size=[600])
        obs_t["obs"] = base_rows.clone()
        norm_actor = MLPModel(
            obs_t, {"actor": ["obs"]}, "actor", 2, obs_normalization=True
        )
        assert update_normalization(norm_actor, obs_t, True, 0.0, group=sub) == 0
        out_rows = base_rows.clone()
        if rank == 0:
            out_rows[-1] = 100.0
        obs_out = TensorDict(batch_size=[600])
        obs_out["obs"] = out_rows
        outliers = update_normalization(norm_actor, obs_out, True, 3.0, group=sub)
        assert outliers == (1 if rank < 2 else 0)

        kl_val = torch.tensor(0.1 if rank == 0 else (0.4 if rank == 1 else 2.0))
        mean_kl = alg.mean_over_ranks(kl_val)
        expected_kl = (0.1 * 10 + 0.4 * 20) / 30.0 if rank < 2 else 2.0
        assert abs(mean_kl - expected_kl) < 1e-6
        alg.kl_early_stop_threshold = 0.5
        assert alg.sync_kl_early_stop(kl_val, 1) is (rank >= 2)

        kl_alg, kl_obs = _make_alg(KLPenaltyPPO)
        assert isinstance(kl_alg, KLPenaltyPPO)
        kl_alg.is_multi_gpu = True
        kl_alg.gpu_world_size = 2
        kl_alg.normalize_advantage_per_mini_batch = True
        kl_alg.num_learning_epochs = 4
        kl_alg.num_mini_batches = 2
        kl_alg.kl_early_stop_threshold = 0.0 if rank < 2 else 10.0
        kl_strat = _RecordingSharding()
        kl_strat.collective_group = sub
        kl_alg.sharding = kl_strat
        kl_alg.set_rows(12)
        kl_alg.compute_returns(kl_obs)
        kl_losses = kl_alg.update()
        if rank < 2:
            assert kl_losses["update_fraction"] < 1.0
        else:
            assert kl_losses["update_fraction"] == 1.0
    finally:
        dist.destroy_process_group()


def _worker_start_loss_subgroup(rank: int, world_size: int, store_path: str) -> None:
    from superdex.learning.ppo.warm_start import hooked_update, WarmStart

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        sub0 = dist.new_group(ranks=[0, 1], backend="gloo")
        sub1 = dist.new_group(ranks=[2, 3], backend="gloo")
        if rank >= 2:
            assert isinstance(sub1, dist.ProcessGroup)
            dist.barrier(group=sub1)
            return
        alg, obs = _make_alg(RowWeightedPPO)
        alg.is_multi_gpu = True
        alg.gpu_world_size = 2
        alg.gpu_global_rank = rank
        strategy = _RecordingSharding()
        strategy.collective_group = sub0
        alg.sharding = strategy
        alg.set_rows(12)
        alg.compute_returns(obs)
        anchor = copy.deepcopy(alg.actor).eval()
        with torch.no_grad():
            for p in alg.actor.parameters():
                p.add_(0.25)
        warm = WarmStart(
            kl_limit=1e-9, kl_iterations=2, lr_warmup_iterations=2, lr_warmup_start=0.5
        )
        _, metrics = hooked_update(warm, alg, anchor, k=0, lr_target=1e-2)
        assert strategy.step_calls == 0
        assert metrics["WarmStart/kl_skipped"] == 2.0
    finally:
        dist.destroy_process_group()
