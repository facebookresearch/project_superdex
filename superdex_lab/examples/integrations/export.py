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

"""Thin adapter wrapper delegating Torch MLP export to ``superdex.lab.rollout.torch_export``."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from examples.integrations.sampler import NativePolicy, SamplerSpec
from numpy.typing import NDArray
from superdex.lab.rollout.torch_export import (
    build_mlp_policy,
    extract_mlp_layers as extract_mlp_layers,
)
from torch import nn

__all__ = ["export_torch_mlp", "extract_mlp_layers"]


def _to_float_tuple(
    values: Sequence[float] | NDArray[np.floating] | torch.Tensor,
) -> tuple[float, ...]:
    if isinstance(values, torch.Tensor):
        arr = values.detach().to(device="cpu", dtype=torch.float64).reshape(-1).numpy()
        return tuple(float(x) for x in arr)
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return tuple(float(x) for x in arr)


def export_torch_mlp(
    module_or_seq: nn.Module | Sequence[nn.Module],
    spec: SamplerSpec,
    *,
    obs_mean: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
    obs_std: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
    obs_clip: float | None = None,
    action_scale: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
    action_offset: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
    squash: str = "none",
    std_spec: tuple[str, float, float] | None = None,
    action_std: Sequence[float] | NDArray[np.floating] | torch.Tensor = (),
    sample: bool = False,
    tanh_scale: Sequence[float] | NDArray[np.floating] | torch.Tensor = (),
    version: int | None = None,
) -> NativePolicy:
    """Snapshot a PyTorch feed-forward MLP actor into a frozen ``NativePolicy``."""
    mlp = build_mlp_policy(
        module_or_seq,
        spec.observation,
        spec.action,
        obs_mean=obs_mean,
        obs_std=obs_std,
        obs_clip=obs_clip,
        action_scale=action_scale,
        action_offset=action_offset,
        squash=squash,
        std_spec=std_spec,
        input_signatures=spec.observation_signatures,
    )
    std_tuple = _to_float_tuple(action_std)
    if std_tuple:
        if len(std_tuple) != spec.action_dim:
            raise ValueError(
                f"action_std length {len(std_tuple)} != action_dim {spec.action_dim}."
            )
        if not np.isfinite(std_tuple).all() or any(v < 0.0 for v in std_tuple):
            raise ValueError("action_std must contain non-negative finite entries.")
    tanh_tuple = _to_float_tuple(tanh_scale)
    if tanh_tuple:
        if len(tanh_tuple) != spec.action_dim:
            raise ValueError(
                f"tanh_scale length {len(tanh_tuple)} != action_dim {spec.action_dim}."
            )
        if not np.isfinite(tanh_tuple).all() or any(v <= 0.0 for v in tanh_tuple):
            raise ValueError("tanh_scale must contain positive finite entries.")
    return NativePolicy(
        mlp=mlp,
        action_std=std_tuple,
        sample=sample,
        tanh_scale=tanh_tuple,
        version=version,
    )
