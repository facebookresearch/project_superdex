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

"""Shared example utilities for SuperDex third-party RL adapter benchmarks."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import torch
from examples.integrations.obs_norm import OUTLIER_MAX_FRACTION
from torch import nn

if sys.platform != "win32":
    import resource


def peak_rss_gb() -> float:
    """Process peak RSS in GB (macOS reports bytes; Linux reports KiB)."""
    if sys.platform == "win32":
        return math.nan
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == "darwin" else 1024) / 1e9


def default_minibatch_size(train_batch: int, minibatch_size: int | None) -> int:
    if minibatch_size is not None:
        return minibatch_size
    return min(train_batch, max(32, train_batch // 4))


@contextmanager
def jsonl_writer(path: Path | None) -> Iterator[Callable[[Mapping[str, Any]], None]]:
    """Context manager yielding a ``write_row(dict)`` callback for optional JSONL logging."""
    if path is None:
        yield lambda _row: None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:

        def _write(row: Mapping[str, Any]) -> None:
            fh.write(json.dumps(dict(row)) + "\n")
            fh.flush()

        yield _write


class RunningMeanStd(nn.Module):
    """Online observation normalizer with on-device float64 Chan/Welford & outlier filtering."""

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-2,
        clip: float = 0.0,
        outlier_sigma: float = 0.0,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"`dim` must be positive, got {dim!r}.")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"`eps` must be positive finite, got {eps!r}.")
        if not math.isfinite(clip) or clip < 0.0:
            raise ValueError(f"`clip` must be non-negative finite, got {clip!r}.")
        if not math.isfinite(outlier_sigma) or outlier_sigma < 0.0:
            raise ValueError(
                f"`outlier_sigma` must be non-negative finite, got {outlier_sigma!r}."
            )
        self.eps = float(eps)
        self.clip = float(clip)
        self.outlier_sigma = float(outlier_sigma)
        self.register_buffer("_mean64", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("_m2", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("_mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("_var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("_std", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Update running moments in float64 on-device with zero GPU->CPU syncs."""
        flat = x.detach().to(device=self._mean.device).reshape(-1, self._mean.shape[0])
        if flat.shape[0] == 0:
            return
        x64 = flat.to(dtype=torch.float64)
        finite_mask = torch.isfinite(x64).all(dim=-1)
        safe_x = torch.where(finite_mask.unsqueeze(-1), x64, 0.0)

        keep_mask = finite_mask
        if self.outlier_sigma > 0.0:
            has_stats = self.count > 0
            old_var = torch.where(
                has_stats,
                (self._m2 / self.count.to(dtype=torch.float64).clamp(min=1.0)).clamp(
                    min=0.0
                ),
                1.0,
            )
            thresh = self.outlier_sigma * torch.sqrt(old_var + self.eps)
            is_outlier = finite_mask & ((safe_x - self._mean64).abs() > thresh).any(
                dim=-1
            )
            drop_outliers = has_stats & (
                is_outlier.sum().to(dtype=torch.float64)
                <= OUTLIER_MAX_FRACTION * finite_mask.sum().to(dtype=torch.float64)
            )
            keep_mask = torch.where(
                drop_outliers, finite_mask & ~is_outlier, finite_mask
            )

        bn = keep_mask.sum()
        bn_f = bn.to(dtype=torch.float64)
        bn_safe = bn_f.clamp(min=1.0)
        keep_f = keep_mask.to(dtype=torch.float64).unsqueeze(-1)
        b_mean = (safe_x * keep_f).sum(dim=0) / bn_safe
        diff = (safe_x - b_mean) * keep_f
        b_m2 = (diff * diff).sum(dim=0)

        n_old = self.count
        n_new = n_old + bn
        n_old_f = n_old.to(dtype=torch.float64)
        n_new_safe = n_new.to(dtype=torch.float64).clamp(min=1.0)
        delta = b_mean - self._mean64
        new_mean = self._mean64 + delta * (bn_f / n_new_safe)
        new_m2 = self._m2 + b_m2 + (delta * delta) * (n_old_f * bn_f / n_new_safe)
        new_var = (new_m2 / n_new_safe).clamp(min=0.0)

        has_batch = bn > 0
        self.count.copy_(torch.where(has_batch, n_new, n_old))
        self._mean64.copy_(torch.where(has_batch, new_mean, self._mean64))
        self._m2.copy_(torch.where(has_batch, new_m2, self._m2))
        self._mean.copy_(
            torch.where(has_batch, new_mean.to(dtype=torch.float32), self._mean)
        )
        self._var.copy_(
            torch.where(has_batch, new_var.to(dtype=torch.float32), self._var)
        )
        self._std.copy_(
            torch.where(
                has_batch, torch.sqrt(new_var).to(dtype=torch.float32), self._std
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self._mean) / (self._std + self.eps)
        if self.clip > 0.0:
            out = out.clamp(-self.clip, self.clip)
        return out

    @property
    def export_mean(self) -> torch.Tensor:
        return self._mean

    @property
    def export_std(self) -> torch.Tensor:
        return self._std + self.eps

    @property
    def export_clip(self) -> float | None:
        return self.clip if self.clip > 0.0 else None
