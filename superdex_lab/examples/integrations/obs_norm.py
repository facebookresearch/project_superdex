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

"""Shared observation-normalization moments and outlier filtering for third-party adapters.

Torch-free and Ray-free (NumPy only) so CleanRL, RLlib, and future framework adapters
share one Chan/Welford parallel merge, bounded-memory chunked moment pass, and optional
outlier-row guard matching ``superdex.learning.common.distributed.update_normalization``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

DEFAULT_CHUNK_ROWS: int = 4096
OUTLIER_MAX_FRACTION: float = 0.05


def merge_welford(
    n1: int,
    m1: NDArray[np.float64],
    s1: NDArray[np.float64],
    n2: int,
    m2: NDArray[np.float64],
    s2: NDArray[np.float64],
) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    """Parallel Chan/Welford merge over ``(count, mean, sum_sq_diff)``."""
    if n2 == 0:
        return n1, m1, s1
    if n1 == 0:
        return n2, m2.copy(), s2.copy()
    n_tot = n1 + n2
    n1_f = float(n1)
    n2_f = float(n2)
    n_f = float(n_tot)
    delta = m2 - m1
    new_m = m1 + delta * (n2_f / n_f)
    new_s = s1 + s2 + (delta * delta) * (n1_f * n2_f / n_f)
    return n_tot, new_m, new_s


def filter_outlier_slices(
    obs_slices: Sequence[NDArray[np.floating]],
    mean: NDArray[np.floating],
    var: NDArray[np.floating],
    *,
    count: int,
    eps: float,
    outlier_sigma: float,
    max_fraction: float = OUTLIER_MAX_FRACTION,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> list[NDArray[np.floating]]:
    """Drop non-finite rows unconditionally and extreme rows using one window-wide fraction check.

    Computes ``total_finite`` and ``total_far`` across all slices before applying ``max_fraction``
    so short episode pieces (< 20 steps) do not disable outlier filtering independently. Runs in
    bounded ``chunk_rows`` float64 slices so peak temporary memory stays O(chunk_rows * D).
    """
    check_outliers = outlier_sigma > 0.0 and count > 0
    mean64 = np.asarray(mean, dtype=np.float64) if check_outliers else None
    thresh64 = (
        outlier_sigma
        * np.sqrt(np.maximum(0.0, np.asarray(var, dtype=np.float64)) + eps)
        if check_outliers
        else None
    )

    per_slice: list[
        tuple[NDArray[np.floating], NDArray[np.bool_], NDArray[np.bool_] | None]
    ] = []
    total_finite = 0
    total_far = 0
    for obs in obs_slices:
        total_rows = int(obs.shape[0])
        if total_rows == 0:
            continue
        finite_mask = np.empty(total_rows, dtype=bool)
        far_mask = np.zeros(total_rows, dtype=bool) if check_outliers else None
        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            sub = np.array(obs[start:end], dtype=np.float64, copy=True)
            fin = np.isfinite(sub).all(axis=-1)
            finite_mask[start:end] = fin
            if far_mask is not None and mean64 is not None and thresh64 is not None:
                np.subtract(sub, mean64, out=sub)
                np.abs(sub, out=sub)
                far_mask[start:end] = fin & np.any(sub > thresh64, axis=-1)
        total_finite += int(finite_mask.sum())
        if far_mask is not None:
            total_far += int(far_mask.sum())
        per_slice.append((obs, finite_mask, far_mask))

    if total_finite == 0:
        return []
    drop_outliers = (
        check_outliers
        and total_far > 0
        and total_far <= max_fraction * float(total_finite)
    )
    out: list[NDArray[np.floating]] = []
    for obs, finite_mask, far_mask in per_slice:
        keep = (
            finite_mask & ~far_mask
            if drop_outliers and far_mask is not None
            else finite_mask
        )
        n_keep = int(keep.sum())
        if n_keep == 0:
            continue
        out.append(obs if n_keep == obs.shape[0] else obs[keep])
    return out


def filter_outlier_rows(
    obs: NDArray[np.floating],
    mean: NDArray[np.floating],
    var: NDArray[np.floating],
    *,
    count: int,
    eps: float,
    outlier_sigma: float,
    max_fraction: float = OUTLIER_MAX_FRACTION,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> NDArray[np.floating]:
    """Drop non-finite rows unconditionally and extreme rows beyond ``outlier_sigma`` stds.

    Runs in bounded ``chunk_rows`` float64 slices so peak temporary memory stays O(chunk_rows * D).
    """
    if obs.shape[0] == 0:
        return obs
    kept = filter_outlier_slices(
        (obs,),
        mean,
        var,
        count=count,
        eps=eps,
        outlier_sigma=outlier_sigma,
        max_fraction=max_fraction,
        chunk_rows=chunk_rows,
    )
    return kept[0] if kept else obs[:0]


def chunk_moments(
    obs_chunk: NDArray[np.floating],
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact Chan/Welford moments over finite rows of ``[B, D]`` in bounded fp64 chunks."""
    return slices_moments((obs_chunk,), chunk_rows=chunk_rows)


def slices_moments(
    obs_slices: Sequence[NDArray[np.floating]],
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact Chan/Welford moments across contiguous ``[k, D]`` slices without concatenating."""
    n_acc = 0
    m_acc: NDArray[np.float64] | None = None
    s_acc: NDArray[np.float64] | None = None
    dim: int | None = None
    for arr in obs_slices:
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D observation slice, got shape {arr.shape}.")
        dim = int(arr.shape[1])
        total_rows = int(arr.shape[0])
        for start in range(0, total_rows, chunk_rows):
            sub = np.asarray(arr[start : start + chunk_rows], dtype=np.float64)
            fin = np.isfinite(sub).all(axis=-1)
            if not bool(fin.all()):
                sub = sub[fin]
            bn = int(sub.shape[0])
            if bn == 0:
                continue
            bm = np.mean(sub, axis=0, dtype=np.float64)
            diff = sub - bm
            bs = np.sum(diff * diff, axis=0, dtype=np.float64)
            if m_acc is None or s_acc is None:
                n_acc, m_acc, s_acc = bn, bm, bs
            else:
                n_acc, m_acc, s_acc = merge_welford(n_acc, m_acc, s_acc, bn, bm, bs)
    if m_acc is None or s_acc is None:
        width = 0 if dim is None else dim
        return 0, np.zeros(width, dtype=np.float64), np.zeros(width, dtype=np.float64)
    return n_acc, m_acc, s_acc
