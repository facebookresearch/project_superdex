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

"""Thin, model-agnostic CleanRL-style PPO and SAC adapters over ``RolloutSampler``.

This module owns ONLY the boundary between a caller's PyTorch policy/learner and the
native C++ ``RolloutSampler``:
- Immutable actor export to ``NativePolicy`` (``CleanRlPpoAdapter.freeze_actor``,
  ``CleanRlSacAdapter.freeze_actor``).
- Rollout batch conversion:
  - ``CleanRlPpoAdapter.batch_to_rollout`` converts a non-ragged ``common.Grid`` (from
    ``RolloutSampler.sample_grid``; ragged ``--stop global_budget`` windows are not
    supported) into ``[T, N]`` PPO tensors, computing behavior ``logprobs`` strictly from
    the recorded C++ ``policy_mean`` and the immutable sampling ``policy.action_std``
    (never from a mutable learner parameter), running ``value_fn`` for values and
    mid-window timeout bootstrapping, and masking invalid/non-finite rows by default.
  - ``CleanRlSacAdapter.batch_to_transitions`` projects valid, policy-driven
    ``(obs, next_obs, action, reward, terminated)`` transitions for any caller-owned
    replay buffer (SB3, Torch, or custom).

Networks, optimizers, GAE/PPO loss loops, and replay buffers live in caller scripts /
examples rather than here so callers keep full ownership of their training code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from examples.integrations.export import export_torch_mlp
from examples.integrations.sampler import (
    NativePolicy,
    RolloutBatch,
    SamplerSpec,
    TransitionBatch,
)
from numpy.typing import NDArray
from superdex.lab.rollout.grid import Grid
from superdex_lab_py import DRIVER_POLICY
from torch import nn

DEFAULT_SAC_LOG_STD_MIN: float = -5.0
DEFAULT_SAC_LOG_STD_MAX: float = 2.0
_LOG_SQRT_2PI: float = 0.5 * math.log(2.0 * math.pi)


@dataclass
class CleanRlPpoRollout:
    """``[T, N, ...]`` rollout tensors ready for GAE and minibatch PPO updates.

    Notes:
    - On CPU with unit ``action_scale`` and no invalid rows, ``obs``, ``actions``,
      ``next_obs``, ``critic_obs``, ``next_critic_obs``, and ``valid_mask`` may share
      memory with the input ``Grid`` buffers; treat returned rollout tensors as read-only
      (do not normalize in-place).
    - Breaking GAE before an invalid transition sets ``dones[t + 1] = 1.0`` and zeroes
      ``values[invalid]`` so synthetic ``-V_{t+1}`` never leaks into the valid predecessor;
      this treats the boundary before an invalid successor as terminal (no bootstrap).
    """

    obs: torch.Tensor
    actions: torch.Tensor
    logprobs: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor
    next_obs: torch.Tensor
    next_done: torch.Tensor
    policy_version: int
    critic_obs: torch.Tensor | None = None
    next_critic_obs: torch.Tensor | None = None
    valid_mask: torch.Tensor | None = None
    nonfinite_count: int = 0
    nonfinite_rewards: int = 0


class CleanRlPpoAdapter:
    """Stateless, model-agnostic bridge from ``RolloutSampler`` windows to PPO tensors."""

    def __init__(
        self,
        spec: SamplerSpec,
        *,
        gamma: float = 0.99,
        action_scale: NDArray[np.floating] | None = None,
        device: str | torch.device = "cpu",
        bootstrap_timeouts: bool = True,
        reject_nonfinite: bool = False,
        use_critic_obs: bool = False,
    ) -> None:
        if use_critic_obs and spec.critic_dim == 0:
            raise ValueError(
                "`use_critic_obs=True` requested, but the lab defines no critic channel."
            )
        self.spec = spec
        self.gamma = gamma
        scale: NDArray[np.float32] = (
            np.ones(spec.action_dim, dtype=np.float32)
            if action_scale is None
            else np.array(action_scale, dtype=np.float32, copy=True)
        )
        if scale.shape != (spec.action_dim,):
            raise ValueError(
                f"action_scale shape {scale.shape} != {(spec.action_dim,)}."
            )
        if (not np.isfinite(scale).all()) or (scale <= 0.0).any():
            raise ValueError("action_scale must contain positive finite entries.")
        scale.setflags(write=False)
        self.action_scale: NDArray[np.float32] = scale
        self._unit_scale: bool = bool((scale == 1.0).all())
        self.device = torch.device(device)
        self.bootstrap_timeouts = bootstrap_timeouts
        self.reject_nonfinite = reject_nonfinite
        self.use_critic_obs = use_critic_obs
        self._next_version: int = 1
        self._issued_explore_versions: set[int] = set()

    def freeze_actor(
        self,
        actor_mean: nn.Module | Sequence[nn.Module],
        actor_logstd: torch.Tensor,
        *,
        obs_mean: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
        obs_std: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
        obs_clip: float | None = None,
        explore: bool = True,
        version: int | None = None,
    ) -> NativePolicy:
        """Snapshot an actor MLP and free ``actor_logstd`` tensor into an immutable ``NativePolicy``.

        Always assigns a positive provenance ``version`` (auto-incrementing if omitted).
        Exploration snapshots (``explore=True``) enforce unique versions per adapter so
        reusing an explicit label cannot silently pair a batch with a different ``action_std``;
        deterministic evaluation snapshots (``explore=False``) may reuse labels freely.
        """
        if version is None:
            resolved_version = self._next_version
            self._next_version += 1
        else:
            if version < 1:
                raise ValueError(f"`version` must be positive, got {version}.")
            if explore and version in self._issued_explore_versions:
                raise ValueError(
                    f"Exploration snapshot version {version} was already issued by this "
                    "adapter; omit `version` or pass a strictly new version for each "
                    "exploration policy."
                )
            resolved_version = version
            self._next_version = max(self._next_version, version + 1)

        if explore:
            self._issued_explore_versions.add(resolved_version)
            std = torch.exp(actor_logstd.detach().reshape(-1)).to(
                device="cpu", dtype=torch.float64
            ).numpy() * self.action_scale.astype(np.float64)
            action_std: tuple[float, ...] = tuple(float(v) for v in std)
        else:
            action_std = ()
        return export_torch_mlp(
            actor_mean,
            self.spec,
            obs_mean=obs_mean,
            obs_std=obs_std,
            obs_clip=obs_clip,
            action_scale=self.action_scale,
            action_std=action_std,
            version=resolved_version,
        )

    def batch_to_rollout(  # noqa: C901
        self,
        grid: Grid,
        value_fn: Callable[[torch.Tensor], torch.Tensor],
        policy: NativePolicy,
    ) -> CleanRlPpoRollout:
        """Convert a non-ragged ``common.Grid`` into ``[T, N]`` PPO tensors using ``policy``.

        Behavior ``logprobs`` are computed strictly from the C++ recorded ``policy_mean``
        and ``policy.action_std`` (divided by ``action_scale``) so mutating learner weights
        or ``actor_logstd`` after sampling can never corrupt the recorded behavior policy.
        Refuses ragged grids, unversioned snapshots, mismatched versions, non-Gaussian /
        squashed noise (``tanh_scale`` / ``sample=True``), and non-policy-driven rows.
        """
        if grid.ragged:
            raise ValueError("CleanRL PPO requires non-ragged [T, N] rollout windows.")
        if policy.version is None or policy.version < 1:
            raise ValueError(
                "Sampling `policy` must carry an explicit positive `version`; "
                "obtain it from `freeze_actor(...)` so snapshot provenance is verified."
            )
        if grid.policy_version != policy.version:
            raise ValueError(
                f"Grid policy_version {grid.policy_version} != sampling policy version "
                f"{policy.version}; pass the exact NativePolicy snapshot used to collect the grid."
            )
        if policy.tanh_scale or policy.sample:
            raise ValueError(
                "CleanRlPpoAdapter closed-form Gaussian logprobs do not support "
                "`tanh_scale` or stochastic `sample=True` native policies."
            )
        if policy.expert_fraction != 0.0 or policy.teacher_episode_fraction != 0.0:
            raise ValueError(
                "CleanRlPpoAdapter does not support expert/teacher mixing in on-policy PPO."
            )
        if len(policy.action_std) != self.spec.action_dim:
            raise ValueError(
                f"Sampling policy must carry per-dim exploration `action_std` of length "
                f"{self.spec.action_dim}, got {len(policy.action_std)}."
            )
        if any(s <= 0.0 or not np.isfinite(s) for s in policy.action_std):
            raise ValueError("Sampling policy `action_std` must be positive finite.")
        if self.reject_nonfinite and grid.has_nonfinite:
            raise ValueError(
                "Refusing rollout window containing non-finite transitions (reject_nonfinite=True)."
            )
        if grid.policy_mean is None:
            raise ValueError(
                "Grid has no recorded `policy_mean`; collect via RolloutSampler.sample_grid() "
                "or construct Grid(..., store_policy_mean=True)."
            )
        if grid.driver is None:
            raise ValueError(
                "Grid has no recorded `driver`; collect via RolloutSampler.sample_grid() "
                "or construct Grid(..., store_driver=True)."
            )
        if self.bootstrap_timeouts and not grid.store_terminal:
            raise ValueError(
                "bootstrap_timeouts=True requires `Grid(..., store_terminal=True)` "
                "(or collection via RolloutSampler.sample_grid())."
            )
        if ((grid.driver != DRIVER_POLICY) & grid.valid).any():
            raise ValueError(
                "Grid contains non-policy-driven transitions (driver != DRIVER_POLICY); "
                "cannot compute on-policy Gaussian behavior logprobs."
            )
        t_steps, n_envs = grid.steps, grid.envs

        invalid = ~grid.valid
        nonfinite_count = int((invalid & grid.taken).sum())
        episode_start = grid.taken & (grid.episode_step == 0)

        # Break GAE at done steps and before bad rows so bad rows do not leak into prior steps.
        effective_done = grid.done | invalid
        dones_np = np.zeros((t_steps, n_envs), dtype=np.float32)
        dones_np[0] = (episode_start[0] | invalid[0]).astype(np.float32)
        if t_steps > 1:
            dones_np[1:] = (effective_done[:-1] | invalid[1:]).astype(np.float32)
        next_done_np = effective_done[-1].astype(np.float32)

        obs_np = (
            np.nan_to_num(grid.obs, nan=0.0, posinf=0.0, neginf=0.0)
            if nonfinite_count
            else grid.obs
        )
        final_obs_np = (
            np.nan_to_num(grid.final_obs, nan=0.0, posinf=0.0, neginf=0.0)
            if nonfinite_count
            else grid.final_obs
        )
        act_np = grid.action if self._unit_scale else (grid.action / self.action_scale)
        if nonfinite_count:
            act_np = np.nan_to_num(act_np, nan=0.0, posinf=0.0, neginf=0.0)
        learner_actions_np = act_np.astype(np.float32, copy=False)
        nonfinite_rewards = int((~np.isfinite(grid.reward) & grid.taken).sum())
        if nonfinite_rewards:
            rewards_np = np.nan_to_num(
                grid.reward, nan=0.0, posinf=0.0, neginf=0.0
            ).astype(np.float32, copy=False)
        else:
            rewards_np = grid.reward.copy()
        if nonfinite_count:
            rewards_np[invalid] = 0.0

        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(
            learner_actions_np, dtype=torch.float32, device=self.device
        )
        rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(
            final_obs_np, dtype=torch.float32, device=self.device
        )

        critic_obs: torch.Tensor | None = None
        next_critic_obs: torch.Tensor | None = None
        if self.use_critic_obs:
            c_np = (
                np.nan_to_num(grid.critic, nan=0.0, posinf=0.0, neginf=0.0)
                if nonfinite_count
                else grid.critic
            )
            fc_np = (
                np.nan_to_num(grid.final_critic, nan=0.0, posinf=0.0, neginf=0.0)
                if nonfinite_count
                else grid.final_critic
            )
            critic_obs = torch.as_tensor(c_np, dtype=torch.float32, device=self.device)
            next_critic_obs = torch.as_tensor(
                fc_np, dtype=torch.float32, device=self.device
            )

        val_in = obs if critic_obs is None else critic_obs
        learner_std_f64 = np.asarray(
            policy.action_std, dtype=np.float64
        ) / self.action_scale.astype(np.float64)
        inv_std = torch.as_tensor(
            (1.0 / learner_std_f64).astype(np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        logprob_const = float(
            -np.log(learner_std_f64).sum() - self.spec.action_dim * _LOG_SQRT_2PI
        )

        with torch.no_grad():
            flat_val_in = val_in.reshape(t_steps * n_envs, -1)
            values = value_fn(flat_val_in).reshape(t_steps, n_envs)
            if nonfinite_count:
                values = values.masked_fill(
                    torch.as_tensor(invalid, dtype=torch.bool, device=self.device), 0.0
                )

            mean_np = (
                grid.policy_mean
                if self._unit_scale
                else (grid.policy_mean / self.action_scale)
            )
            if nonfinite_count:
                mean_np = np.nan_to_num(mean_np, nan=0.0, posinf=0.0, neginf=0.0)
            mean_t = torch.as_tensor(
                mean_np.astype(np.float32, copy=False),
                dtype=torch.float32,
                device=self.device,
            )
            z = (actions - mean_t) * inv_std
            logprobs = z.mul_(z).sum(-1).mul_(-0.5).add_(logprob_const)

            if self.bootstrap_timeouts and grid.terminal_obs:
                term_source = (
                    grid.terminal_critic if self.use_critic_obs else grid.terminal_obs
                )
                if term_source:
                    coords = np.fromiter(
                        term_source.keys(),
                        dtype=np.dtype((np.int64, 2)),
                        count=len(term_source),
                    )
                    time_out = grid.time_out
                    keep = (
                        time_out[coords[:, 0], coords[:, 1]]
                        & grid.valid[coords[:, 0], coords[:, 1]]
                    )
                    if keep.any():
                        kept_coords = coords[keep]
                        term_stack = np.stack(
                            [term_source[(int(r), int(c))] for r, c in kept_coords],
                            axis=0,
                        )
                        term_vals = value_fn(
                            torch.as_tensor(
                                term_stack, dtype=torch.float32, device=self.device
                            )
                        ).reshape(-1)
                        rows_t = torch.as_tensor(
                            kept_coords[:, 0], dtype=torch.long, device=self.device
                        )
                        cols_t = torch.as_tensor(
                            kept_coords[:, 1], dtype=torch.long, device=self.device
                        )
                        rewards.index_put_(
                            (rows_t, cols_t),
                            term_vals.to(dtype=rewards.dtype) * self.gamma,
                            accumulate=True,
                        )

        return CleanRlPpoRollout(
            obs=obs,
            actions=actions,
            logprobs=logprobs,
            rewards=rewards,
            dones=torch.as_tensor(dones_np, dtype=torch.float32, device=self.device),
            values=values,
            next_obs=next_obs,
            next_done=torch.as_tensor(
                next_done_np, dtype=torch.float32, device=self.device
            ),
            policy_version=grid.policy_version,
            critic_obs=critic_obs,
            next_critic_obs=next_critic_obs,
            valid_mask=torch.as_tensor(
                grid.valid, dtype=torch.bool, device=self.device
            ),
            nonfinite_count=nonfinite_count,
            nonfinite_rewards=nonfinite_rewards,
        )


class CleanRlSacAdapter:
    """Thin, model-agnostic bridge from ``RolloutSampler`` windows to SAC transitions."""

    def __init__(self, spec: SamplerSpec) -> None:
        self.spec = spec

    def freeze_actor(
        self,
        trunk: nn.Module | Sequence[nn.Module],
        fc_mean: nn.Linear,
        fc_logstd: nn.Linear,
        *,
        obs_mean: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
        obs_std: Sequence[float] | NDArray[np.floating] | torch.Tensor | None = None,
        obs_clip: float | None = None,
        action_scale: Sequence[float]
        | NDArray[np.floating]
        | torch.Tensor
        | None = None,
        action_bias: Sequence[float]
        | NDArray[np.floating]
        | torch.Tensor
        | None = None,
        log_std_min: float = DEFAULT_SAC_LOG_STD_MIN,
        log_std_max: float = DEFAULT_SAC_LOG_STD_MAX,
        explore: bool = True,
        version: int | None = None,
    ) -> NativePolicy:
        """Export any squashed-Gaussian SAC actor to ``MlpPolicy`` with native ``tanhLogStd``."""
        trunk_modules = list(trunk) if isinstance(trunk, Sequence) else [trunk]
        if explore:
            in_features = fc_mean.in_features
            out_features = self.spec.action_dim * 2
            head = nn.Linear(in_features, out_features, bias=True)
            with torch.no_grad():
                head.weight.copy_(
                    torch.cat(
                        [fc_mean.weight.detach(), fc_logstd.weight.detach()], dim=0
                    ).cpu()
                )
                head.bias.copy_(
                    torch.cat(
                        [fc_mean.bias.detach(), fc_logstd.bias.detach()], dim=0
                    ).cpu()
                )
            std_spec: tuple[str, float, float] | None = (
                "tanhLogStd",
                log_std_min,
                log_std_max,
            )
            modules: list[nn.Module] = [*trunk_modules, head]
        else:
            std_spec = None
            modules = [*trunk_modules, fc_mean]

        return export_torch_mlp(
            modules,
            self.spec,
            obs_mean=obs_mean,
            obs_std=obs_std,
            obs_clip=obs_clip,
            action_scale=action_scale,
            action_offset=action_bias,
            squash="tanh",
            std_spec=std_spec,
            sample=explore,
            version=version,
        )

    def batch_to_transitions(
        self,
        batch: RolloutBatch,
        *,
        include_critic: bool = False,
        include_metadata: bool = False,
    ) -> TransitionBatch:
        """Extract valid, policy-driven transitions with genuine post-step successors."""
        return batch.as_transitions(
            drop_nonfinite_episodes=True,
            drop_invalid_transitions=True,
            require_policy_driver=True,
            include_critic=include_critic,
            include_metadata=include_metadata,
        )
