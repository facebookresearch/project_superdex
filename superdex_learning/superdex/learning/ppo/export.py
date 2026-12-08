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

"""RSL-RL's Gaussian MLP actor as a `.superdex_policy` the Collector loads.

The file divides by RSL-RL's own normalization denominator, ``std + eps``, computed as the actor
computes it, and scales the actor's outputs to the env's physical action units.

A state-independent std (GaussianDistribution) stays out of the file: the Collector adds that noise.
A state-dependent one (HeteroscedasticGaussianDistribution, scalar std) is the file's
``clampedStd``: the network's second half of outputs, clamped to the distribution's range, and the
Collector samples from the policy.

An actor that is a `PolicyNetwork` writes its own network instead (input groups, LayerNorms,
residual blocks).

`actor_policy` makes an MLP actor's policy in memory, from the same float32 values: a file holds
each as the float64 that round-trips, which the loader parses back to the same float32.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import superdex.lab as sdl
import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import (
    EmpiricalNormalization,
    GaussianDistribution,
    HeteroscedasticGaussianDistribution,
)
from superdex.lab.artifacts.export_mlp import dense, write_policy
from superdex.learning.common.run import input_features
from torch import nn


@runtime_checkable
class PolicyNetwork(Protocol):
    """An actor whose network a policy file holds as input groups and layers of its own (see
    superdex_lab's mlp_policy.h and export_mlp.py), not as an RSL-RL MLP's dense layers."""

    def policy_network(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The policy file's groups and layers."""
        ...


_ACTIVATIONS: dict[type[nn.Module], str] = {
    nn.ELU: "elu",
    nn.ReLU: "relu",
    nn.SiLU: "silu",
    nn.Identity: "identity",
}


def actor_std(actor: MLPModel) -> torch.Tensor:
    """The Gaussian's std in the actor's (unscaled) action units: the state-independent std,
    clamped to the distribution's range as RSL-RL samples it, or a state-dependent std's mean over
    the actor's last batch."""
    dist = actor.distribution
    if isinstance(dist, HeteroscedasticGaussianDistribution):
        return dist.std.detach().reshape(-1, dist.output_dim).mean(0)
    if not isinstance(dist, GaussianDistribution):
        raise TypeError("only RSL-RL's state-independent GaussianDistribution exports")
    if dist.std_type == "scalar":
        return dist.std_param.detach().clamp(*dist.std_range)
    return dist.log_std_param.detach().clamp(*dist.log_std_range).exp()


def export_actor(
    actor: MLPModel,
    path: str,
    inputs: Sequence[tuple[str, int]],
    outputs: Sequence[tuple[str, int]],
    action_scale: np.ndarray,
    signatures: Sequence[str] = (),
) -> list[float]:
    """Writes the actor's mean to `path`, scaled by `action_scale` to the env's physical action
    units, and returns the matching physical Gaussian stds; with a state-dependent std, the file
    carries it and the result is empty. `signatures`: the inputs' signatures
    (EnvSpec.observation_signatures), which the file's inputs carry when they have one."""
    deviation = _std_range(actor)
    groups: list[dict[str, Any]] | None = None
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    if isinstance(actor, PolicyNetwork):
        groups, layers = actor.policy_network()
    else:
        arrays, mean, std = _mlp(actor)
        layers = [
            dense(w.astype(np.float64), b.astype(np.float64), a) for w, b, a in arrays
        ]
    scale = np.asarray(action_scale, np.float64)
    write_policy(
        path,
        input_features(inputs, signatures),
        [{"name": n, "width": w} for n, w in outputs],
        layers,
        None if mean is None else mean.astype(np.float64),
        None if std is None else std.astype(np.float64),
        scale=scale,
        std=(
            None
            if deviation is None
            else {"kind": "clampedStd", "min": deviation[0], "max": deviation[1]}
        ),
        groups=groups,
    )
    return _physical_std(actor, scale, deviation)


def actor_policy(
    actor: MLPModel,
    inputs: Sequence[tuple[str, int]],
    outputs: Sequence[tuple[str, int]],
    action_scale: np.ndarray,
    signatures: Sequence[str] = (),
) -> tuple[sdl.MlpPolicy, list[float]] | None:
    """The policy `export_actor` writes, made in memory, and the same stds; None for a
    `PolicyNetwork`, whose network only its file carries.
    `signatures`: the inputs' signatures, which its inputs carry as the file's do."""
    if isinstance(actor, PolicyNetwork):
        return None
    deviation = _std_range(actor)
    layers, mean, std = _mlp(actor)
    scale = np.asarray(action_scale, np.float64)
    policy = sdl.MlpPolicy(
        list(inputs),
        list(outputs),
        [(w, b.tolist(), a) for w, b, a in layers],
        [] if mean is None else mean.tolist(),
        [] if std is None else std.tolist(),
        scale.tolist(),
        std=None if deviation is None else ("clampedStd", *deviation),
        input_signatures=list(signatures),
    )
    return policy, _physical_std(actor, scale, deviation)


def _std_range(actor: MLPModel) -> tuple[float, float] | None:
    """A state-dependent std's range, which the policy carries; None for a state-independent std."""
    dist = actor.distribution
    if not isinstance(dist, HeteroscedasticGaussianDistribution):
        return None
    if dist.std_type != "scalar":
        raise TypeError("a state-dependent std exports with std_type scalar only")
    return dist.std_range[0], dist.std_range[1]


def _physical_std(
    actor: MLPModel, scale: np.ndarray, deviation: tuple[float, float] | None
) -> list[float]:
    if deviation is not None:
        return []
    return (actor_std(actor).double().cpu().numpy() * scale).tolist()


def _mlp(
    actor: MLPModel,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, str]], np.ndarray | None, np.ndarray | None
]:
    """An RSL-RL MLP actor's float32 dense layers (weight, bias, activation), and its
    normalization's mean and denominator (None without a normalizer)."""
    linears, activations = _layers(actor.mlp)
    layers = [
        (
            linear.weight.detach().cpu().numpy(),
            linear.bias.detach().cpu().numpy(),
            activation,
        )
        for linear, activation in zip(linears, activations)
    ]
    norm = actor.obs_normalizer
    if isinstance(norm, EmpiricalNormalization):
        return layers, norm.mean.cpu().numpy(), (norm.std + norm.eps).cpu().numpy()
    if not isinstance(norm, nn.Identity):
        raise TypeError(f"unsupported observation normalizer {type(norm).__name__}")
    return layers, None, None


def _layers(mlp: nn.Sequential) -> tuple[list[nn.Linear], list[str]]:
    """Linear layers and the activation after each: RSL-RL's Linear, act, ..., Linear, and the
    Unflatten of a distribution with several outputs per action dimension."""
    modules = list(mlp)
    if isinstance(modules[-1], nn.Unflatten):
        modules.pop()
    linears: list[nn.Linear] = []
    activations: list[str] = []
    for module in modules:
        if isinstance(module, nn.Linear):
            linears.append(module)
            activations.append("identity")
        elif type(module) in _ACTIVATIONS and linears and activations[-1] == "identity":
            if isinstance(module, nn.ELU) and module.alpha != 1.0:
                raise TypeError("the policy file's ELU has alpha 1")
            activations[-1] = _ACTIVATIONS[type(module)]
        else:
            raise TypeError(f"unsupported MLP module {module}")
    if type(modules[-1]) is not nn.Linear:
        raise TypeError("the actor's last layer must be linear")
    return linears, activations
