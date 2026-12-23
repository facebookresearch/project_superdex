# Portions Copyright (c) Meta Platforms, Inc. and affiliates.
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

# The PPO losses, the update loop and the optimizer step are adapted from PPO.update in RSL-RL
# (https://github.com/leggedrobotics/rsl_rl, rsl-rl-lib 5.4.2, rsl_rl/algorithms/ppo.py), licensed
# under the BSD 3-Clause License (superdex_learning/thirdparty_licenses/rsl_rl/LICENSE).
# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION. All rights reserved.
# Modified by Meta Platforms, Inc. and affiliates.

"""PPO with KL controls, as an RSL-RL algorithm class a ``.superdex_learn`` names
(``algorithm.class_name``: ``superdex.learning.ppo.kl_penalty.KLPenaltyPPO``)."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from superdex.learning.common.distributed import (
    collective_device,
    global_moments,
    RowWeightedPPO,
)
from torch import nn


class KLPenaltyPPO(RowWeightedPPO):
    """RSL-RL's PPO with KL controls: a KL penalty in the loss, and an early stop of the update once
    the policy has moved too far from the one that acted.

    The KL is the sample estimate on the taken actions, ``mean(r - 1 - log r)`` with ``r`` the
    probability ratio. Before each minibatch's step after the first, if its KL, averaged over the
    ranks by their rows, exceeds ``kl_early_stop_threshold``, the rest of the update (every
    remaining epoch) is skipped. The learning rate stays fixed. Recurrent models, RND and symmetry
    are not supported.
    """

    def __init__(
        self,
        *args: Any,
        kl_coeff: float = 0.0,
        kl_early_stop_threshold: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.rnd or self.symmetry:
            raise ValueError("KLPenaltyPPO supports neither RND nor symmetry")
        if self.actor.is_recurrent or self.critic.is_recurrent:
            raise ValueError("KLPenaltyPPO does not support recurrent models")
        if self.schedule == "adaptive":
            raise ValueError(
                'KLPenaltyPPO keeps a fixed learning rate (schedule "fixed")'
            )
        self.kl_coeff = kl_coeff
        self.kl_early_stop_threshold = kl_early_stop_threshold

    def mean_over_ranks(self, value: torch.Tensor | None, *, group: dist.ProcessGroup | None = None) -> float:  # fmt: skip
        """This rank's `value`, averaged over `group`'s ranks by their local rows."""
        if not self.is_multi_gpu:
            return 0.0 if value is None else float(value.detach())
        assert self.global_rows > 0, "call set_rows before update"
        g = self._dp_group() if group is None else group
        active_g = g if g is not None else dist.group.WORLD
        assert active_g is not None
        dev = collective_device(
            active_g, self.device if value is None else value.device
        )
        if g is None and self.sharding is None:
            dt = torch.float32 if value is None else value.dtype
            w = (
                torch.zeros((), dtype=dt, device=dev)
                if self.local_rows == 0 or value is None
                else value.detach().to(dev) * (self.local_rows / self.global_rows)
            )
            dist.all_reduce(w)
            return float(w)
        rows = float(self.local_rows) if value is not None else 0.0
        val = 0.0 if rows <= 0.0 or value is None else float(value.detach().item())
        stats = torch.tensor([val * rows, rows], dtype=torch.float64, device=dev)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=g)
        s = stats.cpu()
        return float((s[0] / s[1].clamp(min=1.0)).item())

    def sync_kl_early_stop(
        self,
        kl: torch.Tensor | None,
        updates: int,
        *,
        group: dist.ProcessGroup | None = None,
    ) -> bool:
        """Synchronize the KL early-stop decision across active and empty ranks."""
        if self.kl_early_stop_threshold is None or updates <= 0:
            return False
        return self.mean_over_ranks(kl, group=group) > self.kl_early_stop_threshold

    _in_sharded_update: bool = False

    def update(self) -> dict[str, float]:
        """RSL-RL's update with the KL penalty and early stop: the mean losses over the steps
        taken, and the fraction of the planned steps taken."""
        if self.sharding is not None:
            self._in_sharded_update = True
            try:
                return self._update_loop()
            except BaseException:
                self._cleanup_failed_sharded_step()
                raise
            finally:
                self._in_sharded_update = False
                self.sharding.flush_skipped_steps(self)
        return self._update_loop()

    def _update_loop(self) -> dict[str, float]:
        totals = dict.fromkeys(("value", "surrogate", "entropy", "kl"), 0.0)
        planned = self.num_learning_epochs * self.num_mini_batches
        if self.sharding is not None and self.global_rows == 0:
            self.storage.clear()
            return {**totals, "update_fraction": 0.0}
        updates = 0
        group = self._dp_group()
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )
        for batch in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    count, mean, var = global_moments(
                        batch.advantages.reshape(-1, 1), self.is_multi_gpu, group=group
                    )
                    std = float(var * count / max(count - 1, 1)) ** 0.5
                    batch.advantages = (batch.advantages - float(mean)) / (std + 1e-8)
            self.actor(batch.observations, stochastic_output=True)
            log_ratio = self.actor.get_output_log_prob(batch.actions) - torch.squeeze(
                batch.old_actions_log_prob
            )
            ratio = torch.exp(log_ratio)
            kl = ((ratio - 1.0) - log_ratio).mean()
            if self.sync_kl_early_stop(kl, updates, group=group):
                break
            entropy = self.actor.output_entropy.mean()
            surrogate, value_loss = self.ppo_losses(batch, ratio)
            self.step(
                surrogate
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy
                + self.kl_coeff * kl
            )
            updates += 1
            for name, value in (
                ("value", value_loss),
                ("surrogate", surrogate),
                ("entropy", entropy),
                ("kl", kl),
            ):
                totals[name] += value.item()
        self.storage.clear()
        losses = {name: total / max(updates, 1) for name, total in totals.items()}
        losses["update_fraction"] = updates / planned
        return losses

    def step(self, loss: torch.Tensor) -> None:
        """An optimizer step on `loss`, as RSL-RL's PPO takes it: gradients reduced over the
        ranks, then clipped."""
        if self.sharding is not None:
            if self._in_sharded_update:
                self._apply_sharded_step(loss)
                return
            try:
                self._apply_sharded_step(loss)
            except BaseException:
                self._cleanup_failed_sharded_step()
                raise
            return
        self.optimizer.zero_grad()
        loss.backward()
        if self.is_multi_gpu:
            self.reduce_parameters()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.optimizer.step()
