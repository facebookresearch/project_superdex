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

"""Unit tests for shared adapter example utilities."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from examples.integrations.examples.common import (
    default_minibatch_size,
    jsonl_writer,
    peak_rss_gb,
    RunningMeanStd,
)


class ExamplesCommonTest(unittest.TestCase):
    def test_peak_rss_and_default_minibatch_size(self) -> None:
        rss = peak_rss_gb()
        self.assertTrue(math.isfinite(rss) and rss > 0.0)
        self.assertEqual(default_minibatch_size(1024, None), 256)
        self.assertEqual(default_minibatch_size(64, None), 32)
        self.assertEqual(default_minibatch_size(16, None), 16)
        self.assertEqual(default_minibatch_size(1024, 128), 128)

    def test_jsonl_writer_noop_and_file_roundtrip(self) -> None:
        with jsonl_writer(None) as write_row:
            write_row({"iteration": 1.0})

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "metrics.jsonl"
            with jsonl_writer(out_path) as write_row:
                write_row({"iteration": 1.0, "loss": 0.25})
                write_row({"iteration": 2.0, "loss": 0.10})
            lines = [
                json.loads(line)
                for line in out_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0], {"iteration": 1.0, "loss": 0.25})
            self.assertEqual(lines[1], {"iteration": 2.0, "loss": 0.10})

    def test_running_mean_std_welford_clip_and_outliers(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            RunningMeanStd(0)
        for bad_eps in (0.0, -1e-2, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "eps"):
                RunningMeanStd(4, eps=bad_eps)
        for bad_clip in (-1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "non-negative finite"):
                RunningMeanStd(4, clip=bad_clip)
        for bad_sigma in (-1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "outlier_sigma"):
                RunningMeanStd(4, outlier_sigma=bad_sigma)

        rms = RunningMeanStd(3, eps=1e-2, clip=2.0)
        self.assertEqual(rms.export_clip, 2.0)
        x1 = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=torch.float32)
        x2 = torch.tensor([[5.0, 6.0, 7.0], [7.0, 8.0, 9.0]], dtype=torch.float32)
        rms.update(x1)
        # Checkpoint round-trip must preserve float64 Welford accumulators across resume.
        resumed = RunningMeanStd(3, eps=1e-2, clip=2.0)
        resumed.load_state_dict(rms.state_dict())
        rms.update(x2)
        resumed.update(x2)
        combined = torch.cat([x1, x2], dim=0).numpy()
        np.testing.assert_allclose(
            resumed.export_mean.numpy(), combined.mean(axis=0), atol=1e-5
        )
        np.testing.assert_allclose(
            resumed.export_std.numpy(), combined.std(axis=0) + 1e-2, atol=1e-5
        )
        np.testing.assert_allclose(
            rms.export_mean.numpy(), combined.mean(axis=0), atol=1e-5
        )
        np.testing.assert_allclose(
            rms.export_std.numpy(), combined.std(axis=0) + 1e-2, atol=1e-5
        )
        extreme = torch.tensor([[1000.0, -1000.0, 4.0]], dtype=torch.float32)
        normed = rms(extreme)
        self.assertAlmostEqual(float(normed[0, 0]), 2.0, places=5)
        self.assertAlmostEqual(float(normed[0, 1]), -2.0, places=5)

        rms_outlier = RunningMeanStd(2, eps=1e-2, outlier_sigma=3.0)
        self.assertIsNone(rms_outlier.export_clip)
        gen = torch.Generator().manual_seed(0)
        base = torch.randn(500, 2, generator=gen)
        rms_outlier.update(base)
        # Outlier guard drops rare spikes (<= 0.1% of a batch) rather than shifting mean.
        batch_with_spike = torch.cat(
            [
                torch.zeros(2000, 2, dtype=torch.float32),
                torch.tensor([[1e6, -1e6]], dtype=torch.float32),
            ],
            dim=0,
        )
        rms_outlier.update(batch_with_spike)
        self.assertEqual(int(rms_outlier.count.item()), 2500)
        self.assertLess(float(rms_outlier.export_mean.abs().max().item()), 0.5)

    def test_running_mean_std_filters_nonfinite_rows(self) -> None:
        rms = RunningMeanStd(3, eps=1e-2, outlier_sigma=3.0)
        all_bad = torch.tensor(
            [
                [float("nan"), 1.0, 2.0],
                [1.0, float("inf"), 2.0],
                [1.0, 2.0, float("-inf")],
            ],
            dtype=torch.float32,
        )
        rms.update(all_bad)
        self.assertEqual(int(rms.count.item()), 0)
        np.testing.assert_array_equal(rms.export_mean.numpy(), np.zeros(3))
        np.testing.assert_allclose(rms.export_std.numpy(), np.full(3, 1.01), atol=1e-6)

        good = torch.tensor(
            [[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0]], dtype=torch.float32
        )
        mixed = torch.cat([good, all_bad], dim=0)
        rms.update(mixed)
        self.assertEqual(int(rms.count.item()), 3)
        np.testing.assert_allclose(
            rms.export_mean.numpy(), good.numpy().mean(axis=0), atol=1e-5
        )
        np.testing.assert_allclose(
            rms.export_std.numpy(), good.numpy().std(axis=0) + 1e-2, atol=1e-5
        )
        self.assertTrue(torch.isfinite(rms._mean64).all())
        self.assertTrue(torch.isfinite(rms._m2).all())

        # Mixed non-finite + rare outlier spike after warmup: both must be dropped.
        gen = torch.Generator().manual_seed(3)
        rms.update(torch.randn(500, 3, generator=gen))
        count_before = int(rms.count.item())
        mixed_spike = torch.cat(
            [
                torch.zeros(100, 3, dtype=torch.float32),
                torch.tensor(
                    [[float("nan"), 0.0, 0.0], [1e6, -1e6, 1e6]], dtype=torch.float32
                ),
            ],
            dim=0,
        )
        rms.update(mixed_spike)
        self.assertEqual(int(rms.count.item()), count_before + 100)
        self.assertTrue(torch.isfinite(rms.export_mean).all())
        self.assertTrue(torch.isfinite(rms.export_std).all())
