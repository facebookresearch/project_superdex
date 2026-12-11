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

"""Write MLP policies as `.superdex_policy` files, the JSON the lab runtime's `MlpPolicy` loads.

The action is ``offset + scale * squash(u)``, with u the network's mean output, or the mean plus a
standard deviation times noise for a sampling policy; see `mlp_policy.h` for the keys.
"""

import json
import math
import struct


def validate_obs_clip(obs_clip):
    """Validate optional symmetric observation clip in float32 (``None`` or ``0.0`` disables)."""
    if obs_clip is None:
        return None
    if isinstance(obs_clip, (bool, str, bytes)):
        raise ValueError(
            f"obs_clip must be a finite non-negative float32, got {obs_clip!r}"
        )
    try:
        val = float(obs_clip)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"obs_clip must be a finite non-negative float32, got {obs_clip!r}"
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"obs_clip must be finite and non-negative, got {obs_clip!r}")
    if val == 0.0:
        return None
    try:
        val32 = struct.unpack("!f", struct.pack("!f", val))[0]
    except OverflowError as exc:
        raise ValueError(f"obs_clip exceeds float32 range, got {obs_clip!r}") from exc
    if not math.isfinite(val32) or val32 == 0.0:
        raise ValueError(
            f"obs_clip must remain positive and finite in float32, got {obs_clip!r}"
        )
    return val


def dense(weight, bias, activation="identity"):
    """A dense layer from numpy arrays: `weight` [out, in] and `bias` [out]."""
    return {"weight": weight.tolist(), "bias": bias.tolist(), "activation": activation}


def layer_norm(weight, bias, eps):
    """A LayerNorm layer from numpy arrays: its `weight` and `bias` [width]."""
    return {
        "layerNorm": {
            "weight": weight.tolist(),
            "bias": bias.tolist(),
            "eps": float(eps),
        }
    }


def residual(layers):
    """A residual block: x plus its dense and LayerNorm `layers` of x."""
    return {"residual": list(layers)}


def group(width, layers=(), obs_mean=None, obs_std=None, scale=1.0, obs_clip=None):
    """An input group: `width` consecutive inputs, read as (x - obs_mean) / obs_std (optionally
    clamped to [-obs_clip, +obs_clip]) times `scale` and passed through `layers`."""
    out = {"width": int(width), "scale": float(scale), "layers": list(layers)}
    if (obs_mean is None) != (obs_std is None):
        raise ValueError("obs_mean and obs_std go together")
    obs_norm = {}
    if obs_mean is not None:
        obs_norm["mean"] = _floats(obs_mean)
        obs_norm["std"] = _floats(obs_std)
    clip = validate_obs_clip(obs_clip)
    if clip is not None:
        obs_norm["clip"] = clip
    if obs_norm:
        out["obsNorm"] = obs_norm
    return out


def write_policy(
    path,
    inputs,
    outputs,
    layers,
    obs_mean=None,
    obs_std=None,
    scale=None,
    offset=None,
    squash="none",
    std=None,
    groups=None,
    obs_clip=None,
):
    """Writes a policy file. `inputs` and `outputs` are {"name", "width"} features and `layers`
    dense, LayerNorm or residual layers. The network reads (obs - obs_mean) / obs_std (optionally
    clamped to [-obs_clip, +obs_clip] when `obs_clip` > 0), split into `groups` whose outputs
    `layers` read; `scale`, `offset` (per action) and `squash` map its mean to the action; `std`,
    {"kind", "min", "max"}, makes it a sampling policy."""
    policy = {"inputs": list(inputs), "outputs": list(outputs), "layers": list(layers)}
    if (obs_mean is None) != (obs_std is None):
        raise ValueError("obs_mean and obs_std go together")
    obs_norm = {}
    if obs_mean is not None:
        obs_norm["mean"] = _floats(obs_mean)
        obs_norm["std"] = _floats(obs_std)
    clip = validate_obs_clip(obs_clip)
    if clip is not None:
        obs_norm["clip"] = clip
    if obs_norm:
        policy["obsNorm"] = obs_norm
    if groups is not None:
        policy["groups"] = list(groups)
    action = {"squash": squash}
    if scale is not None:
        action["scale"] = _floats(scale)
    if offset is not None:
        action["offset"] = _floats(offset)
    policy["action"] = action
    if std is not None:
        policy["std"] = std
    with open(path, "w") as f:
        json.dump(policy, f, allow_nan=False)


def _floats(values):
    return [float(v) for v in values]
