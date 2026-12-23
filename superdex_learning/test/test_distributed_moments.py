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

"""Unit tests for canonical ``collective_device``, ``chan_merge_moments``, and ``global_moments``."""

from __future__ import annotations

import socket
import unittest
from typing import Any, cast
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rsl_rl.modules import EmpiricalNormalization
from superdex.learning.common.distributed import (
    apply_batch_statistics,
    chan_merge_moments,
    collective_device,
    global_moments,
    reduce_moments,
    update_normalization,
)
from tensordict import TensorDict


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_worker(rank: int, world: int, port: int, out: Any) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    try:
        sub = dist.new_group([0, 1])
        assert sub is not None
        dev = collective_device(sub, "cpu")
        x = (
            torch.tensor([[1.0, 10.0], [3.0, 20.0]], dtype=torch.float32)
            if rank == 0
            else torch.zeros((0, 2), dtype=torch.float32)
        )
        c, m, v = global_moments(x, True, group=sub, device="cpu", check_finite=True)
        out[rank] = (str(dev), c, m.tolist(), v.tolist())
    finally:
        dist.destroy_process_group()


class DistributedMomentsTest(unittest.TestCase):
    def test_collective_device_validates_group_and_maps_backends(self) -> None:
        with self.assertRaises(RuntimeError):
            collective_device(cast(Any, object()), "cpu")
        fake_group = cast(Any, object())
        with (
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "get_rank", return_value=0),
        ):
            with mock.patch.object(dist, "get_backend", return_value="gloo"):
                self.assertEqual(
                    collective_device(fake_group, "cuda:0"), torch.device("cpu")
                )
            with mock.patch.object(dist, "get_backend", return_value="nccl"):
                self.assertEqual(
                    collective_device(fake_group, "cuda:1"), torch.device("cuda", 1)
                )
                with (
                    mock.patch.object(torch.cuda, "is_available", return_value=True),
                    mock.patch.object(torch.cuda, "current_device", return_value=0),
                ):
                    self.assertEqual(
                        collective_device(fake_group, None), torch.device("cuda", 0)
                    )
                with mock.patch.object(torch.cuda, "is_available", return_value=False):
                    with self.assertRaisesRegex(ValueError, "CUDA"):
                        collective_device(fake_group, None)
                with self.assertRaisesRegex(ValueError, "CUDA"):
                    collective_device(fake_group, "cpu")
            with self.assertRaisesRegex(ValueError, "explicit ProcessGroup"):
                collective_device(cast(Any, None), "cpu")
        with (
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "get_rank", return_value=-1),
        ):
            with self.assertRaisesRegex(ValueError, "not a member"):
                collective_device(fake_group, "cpu")

    def test_chan_merge_moments_and_reduce_moments_match_exact_population_stats(
        self,
    ) -> None:
        a = torch.tensor([[1.0, -2.0], [3.0, 4.0], [5.0, 10.0]], dtype=torch.float64)
        b = torch.tensor([[7.0, 0.0], [9.0, 6.0]], dtype=torch.float64)
        full = torch.cat([a, b], dim=0)
        mm, mv, mc = chan_merge_moments(
            a.mean(0),
            a.var(0, unbiased=False),
            len(a),
            b.mean(0),
            b.var(0, unbiased=False),
            len(b),
        )
        self.assertEqual(int(mc.item()), len(full))
        torch.testing.assert_close(mm, full.mean(0))
        torch.testing.assert_close(mv, full.var(0, unbiased=False))

        zm, zv, zc = chan_merge_moments(
            a.mean(0),
            a.var(0, unbiased=False),
            0,
            b.mean(0),
            b.var(0, unbiased=False),
            0,
        )
        self.assertEqual(int(zc.item()), 0)
        torch.testing.assert_close(zm, a.mean(0))
        torch.testing.assert_close(zv, a.var(0, unbiased=False))

        c, m, v = reduce_moments([a.float(), b.float()], 2, distributed=False)
        self.assertEqual(c, len(full))
        torch.testing.assert_close(m, full.mean(0))
        torch.testing.assert_close(v, full.var(0, unbiased=False))

        with self.assertRaisesRegex(ValueError, "non-finite"):
            reduce_moments(
                [torch.tensor([[1.0, float("nan")]])],
                2,
                distributed=False,
                check_finite=True,
            )
        with self.assertRaisesRegex(ValueError, "1-D"):
            global_moments(torch.tensor(1.0), False)

    def test_update_normalization_uses_chan_merge_and_group(self) -> None:
        norm = EmpiricalNormalization((2,), until=None)
        model = cast(
            Any,
            type(
                "_Model",
                (),
                {
                    "obs_normalization": True,
                    "obs_normalizer": norm,
                    "obs_groups": ["obs"],
                },
            )(),
        )
        x = torch.tensor([[2.0, 4.0], [4.0, 8.0]], dtype=torch.float32)
        obs = TensorDict(cast(Any, {"obs": x}), batch_size=[2])
        self.assertEqual(update_normalization(model, obs, False), 0)
        self.assertEqual(norm.count, 2)
        torch.testing.assert_close(norm._mean.squeeze(0), torch.tensor([3.0, 6.0]))
        apply_batch_statistics(
            norm,
            2,
            torch.tensor([5.0, 10.0], dtype=torch.float64),
            torch.zeros(2, dtype=torch.float64),
        )
        self.assertEqual(norm.count, 4)

    def test_two_rank_gloo_group_global_moments_with_empty_rank(self) -> None:
        port = _free_port()
        mgr = mp.get_context("spawn").Manager()
        out = mgr.dict()
        mp.spawn(_gloo_worker, args=(2, port, out), nprocs=2, join=True)
        self.assertEqual(out[0], out[1])
        dev, c, m, v = out[0]
        self.assertEqual(dev, "cpu")
        self.assertEqual(c, 2)
        self.assertEqual(m, [2.0, 15.0])
        self.assertEqual(v, [1.0, 25.0])

    def test_reduce_moments_empty_nccl_rank_uses_collective_device(self) -> None:
        fake_group = cast(Any, object())
        seen_devices: list[torch.device | str | None] = []

        def fake_collective_device(
            group: Any, device: torch.device | str | None = None
        ) -> torch.device:
            seen_devices.append(device)
            return torch.device("cpu")

        with (
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(dist, "get_rank", return_value=0),
            mock.patch.object(dist, "all_reduce") as mock_all_reduce,
            mock.patch(
                "superdex.learning.common.distributed.collective_device",
                side_effect=fake_collective_device,
            ),
        ):
            for batches in ([], [torch.zeros((0, 2), dtype=torch.float32)]):
                c, m, v = reduce_moments(batches, 2, distributed=True, group=fake_group)
                self.assertEqual(c, 0)
                torch.testing.assert_close(m, torch.zeros(2, dtype=torch.float64))
                torch.testing.assert_close(v, torch.zeros(2, dtype=torch.float64))
        self.assertEqual(seen_devices, [None, None])
        self.assertEqual(mock_all_reduce.call_count, 2)
