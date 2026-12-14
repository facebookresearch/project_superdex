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

"""Model-agnostic PyTorch MLP export to in-memory ``superdex.lab.MlpPolicy``.

Depends only on PyTorch, NumPy, and ``superdex.lab`` (no RSL-RL or third-party RL
frameworks). Both ``ppo/export.py`` and third-party adapters share this exporter.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence

import numpy as np
import superdex.lab as sdl
import torch
from numpy.typing import NDArray
from torch import nn

_ACTIVATIONS: dict[type[nn.Module], str] = {
    nn.ELU: "elu",
    nn.ReLU: "relu",
    nn.SiLU: "silu",
    nn.Tanh: "tanh",
}


def _validate_obs_clip(obs_clip: object) -> float:
    if obs_clip is None:
        return 0.0
    if isinstance(obs_clip, (bool, np.bool_)) or not isinstance(
        obs_clip, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"obs_clip must be a finite non-negative float32, got {obs_clip!r}."
        )
    val = float(obs_clip)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"obs_clip must be finite and non-negative, got {obs_clip!r}.")
    if val == 0.0:
        return 0.0
    try:
        val32 = struct.unpack("!f", struct.pack("!f", val))[0]
    except OverflowError as exc:
        raise ValueError(f"obs_clip exceeds float32 range, got {obs_clip!r}.") from exc
    if not math.isfinite(val32) or val32 == 0.0:
        raise ValueError(
            f"obs_clip must remain positive and finite in float32, got {obs_clip!r}."
        )
    return val


def _to_float_list(
    values: Sequence[float] | NDArray[np.floating] | torch.Tensor,
) -> list[float]:
    if isinstance(values, torch.Tensor):
        arr = values.detach().to(device="cpu", dtype=torch.float64).reshape(-1).numpy()
        return [float(x) for x in arr]
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return [float(x) for x in arr]


def _flatten_modules(
    module_or_seq: nn.Module | Sequence[nn.Module],
) -> list[nn.Module]:
    out: list[nn.Module] = []
    items = (
        list(module_or_seq)
        if isinstance(module_or_seq, Sequence)
        and not isinstance(module_or_seq, (str, bytes))
        else [module_or_seq]
    )
    for item in items:
        if isinstance(item, nn.Sequential):
            out.extend(_flatten_modules(list(item)))
        else:
            out.append(item)
    return out


def extract_mlp_layers(  # noqa: C901
    module_or_seq: nn.Module | Sequence[nn.Module],
    *,
    allow_unflatten_tail: bool = False,
    copy_weights: bool = True,
    check_finite: bool = True,
) -> list[tuple[NDArray[np.float32], list[float], str]]:
    """Extract ``(weight, bias, activation)`` dense layers from a PyTorch MLP.

    Returns owned C-contiguous weight copies by default (``copy_weights=True``);
    callers that immediately copy into a native policy (e.g. ``build_mlp_policy``)
    can pass ``copy_weights=False`` to avoid a redundant allocation.
    """
    modules = _flatten_modules(module_or_seq)
    if not modules:
        raise ValueError("Cannot export an empty module list.")
    if allow_unflatten_tail and isinstance(modules[-1], nn.Unflatten):
        modules.pop()
        if not modules:
            raise ValueError("MLP contains no nn.Linear layers.")

    linears: list[nn.Linear] = []
    activations: list[str] = []
    for mod in modules:
        if isinstance(mod, nn.Identity):
            continue
        if isinstance(mod, nn.Linear):
            if mod.bias is None:
                raise TypeError(
                    "superdex_lab MlpPolicy requires nn.Linear layers with bias."
                )
            linears.append(mod)
            activations.append("identity")
        elif type(mod) in _ACTIVATIONS:
            if not linears or activations[-1] != "identity":
                raise TypeError(
                    f"Activation {type(mod).__name__} must immediately follow an nn.Linear layer."
                )
            if isinstance(mod, nn.ELU) and mod.alpha != 1.0:
                raise TypeError(
                    f"superdex_lab ELU requires alpha=1.0, got alpha={mod.alpha}."
                )
            activations[-1] = _ACTIVATIONS[type(mod)]
        elif isinstance(mod, nn.LayerNorm):
            raise TypeError(
                "In-memory superdex_lab MlpPolicy supports dense layers only; "
                "export LayerNorm/residual/group networks via a `.superdex_policy` file "
                "(superdex.lab.artifacts.export_mlp.write_policy)."
            )
        else:
            raise TypeError(f"Unsupported MLP module {type(mod).__name__}: {mod!r}")

    if not linears:
        raise ValueError("MLP contains no nn.Linear layers.")
    if activations[-1] != "identity":
        raise TypeError("The final MLP layer must be linear (no trailing activation).")

    layers: list[tuple[NDArray[np.float32], list[float], str]] = []
    for linear, act in zip(linears, activations):
        w_np = linear.weight.detach().to(device="cpu", dtype=torch.float32).numpy()
        w = (
            np.array(w_np, dtype=np.float32, order="C", copy=True)
            if copy_weights
            else np.ascontiguousarray(w_np, dtype=np.float32)
        )
        b = linear.bias.detach().to(device="cpu", dtype=torch.float32).numpy()
        if check_finite and (not np.isfinite(w).all() or not np.isfinite(b).all()):
            raise ValueError("Cannot export non-finite MLP weights or biases.")
        layers.append((w, b.tolist(), act))
    return layers


def build_mlp_policy(  # noqa: C901
    module_or_seq: nn.Module | Sequence[nn.Module],
    inputs: Sequence[tuple[str, int]],
    outputs: Sequence[tuple[str, int]],
    *,
    obs_mean: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
    obs_std: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
    obs_clip: float | None = None,
    action_scale: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
    action_offset: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
    squash: str = "none",
    std_spec: tuple[str, float, float] | None = None,
    input_signatures: Sequence[str] = (),
    allow_unflatten_tail: bool = False,
    check_finite: bool = True,
) -> sdl.MlpPolicy:
    """Build an in-memory ``superdex.lab.MlpPolicy`` from any supported PyTorch MLP."""
    layers = extract_mlp_layers(
        module_or_seq,
        allow_unflatten_tail=allow_unflatten_tail,
        copy_weights=False,
        check_finite=check_finite,
    )
    obs_dim = sum(w for _, w in inputs)
    action_dim = sum(w for _, w in outputs)
    in_dim = int(layers[0][0].shape[1])
    out_dim = int(layers[-1][0].shape[0])
    if in_dim != obs_dim:
        raise ValueError(
            f"MLP input dim {in_dim} does not match observation dim {obs_dim}."
        )
    expected_out = action_dim * (2 if std_spec is not None else 1)
    if out_dim != expected_out:
        raise ValueError(
            f"MLP output dim {out_dim} does not match expected {expected_out} "
            f"(action_dim={action_dim}, std_spec={std_spec})."
        )
    if (obs_mean is None) != (obs_std is None):
        raise ValueError("`obs_mean` and `obs_std` must be provided together.")

    mean_list = _to_float_list(obs_mean) if obs_mean is not None else []
    std_list = _to_float_list(obs_std) if obs_std is not None else []
    if mean_list:
        if len(mean_list) != obs_dim:
            raise ValueError(
                f"obs_mean length {len(mean_list)} != observation dim {obs_dim}."
            )
        if not np.isfinite(mean_list).all():
            raise ValueError("obs_mean must contain finite entries.")
    if std_list:
        if len(std_list) != obs_dim:
            raise ValueError(
                f"obs_std length {len(std_list)} != observation dim {obs_dim}."
            )
        if not np.isfinite(std_list).all() or any(v <= 0.0 for v in std_list):
            raise ValueError("obs_std must contain positive finite entries.")
    clip_val = _validate_obs_clip(obs_clip)

    scale_list = _to_float_list(action_scale) if action_scale is not None else []
    offset_list = _to_float_list(action_offset) if action_offset is not None else []
    if scale_list:
        if len(scale_list) != action_dim:
            raise ValueError(
                f"action_scale length {len(scale_list)} != action_dim {action_dim}."
            )
        if not np.isfinite(scale_list).all():
            raise ValueError("action_scale must contain finite entries.")
    if offset_list:
        if len(offset_list) != action_dim:
            raise ValueError(
                f"action_offset length {len(offset_list)} != action_dim {action_dim}."
            )
        if not np.isfinite(offset_list).all():
            raise ValueError("action_offset must contain finite entries.")

    if squash not in ("none", "tanh"):
        raise ValueError(f"Unsupported squash {squash!r}; expected 'none' or 'tanh'.")
    if std_spec is not None:
        kind, lo, hi = std_spec
        if kind not in ("clampedStd", "tanhLogStd") or not (
            np.isfinite(lo) and np.isfinite(hi) and lo <= hi
        ):
            raise ValueError(f"Invalid std_spec {std_spec!r}.")

    return sdl.MlpPolicy(
        list(inputs),
        list(outputs),
        layers,
        mean_list,
        std_list,
        scale_list,
        offset=offset_list,
        squash=squash,
        std=std_spec,
        input_signatures=list(input_signatures),
        obs_clip=clip_val,
    )
