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
from rsl_rl.storage import RolloutStorage
from superdex.learning.common.distributed import global_moments, RowWeightedPPO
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

    def mean_over_ranks(self, value: torch.Tensor) -> float:
        """This rank's `value`, averaged over the ranks by their rows (see set_rows)."""
        if not self.is_multi_gpu:
            return float(value.detach())
        assert self.global_rows > 0, "call set_rows before update"
        weighted = (
            torch.zeros((), dtype=value.dtype, device=value.device)
            if self.local_rows == 0
            else value.detach() * (self.local_rows / self.global_rows)
        )
        dist.all_reduce(weighted)
        return float(weighted)

    def update(self) -> dict[str, float]:
        """RSL-RL's update with the KL penalty and early stop: the mean losses over the steps
        taken, and the fraction of the planned steps taken."""
        totals = dict.fromkeys(("value", "surrogate", "entropy", "kl"), 0.0)
        planned = self.num_learning_epochs * self.num_mini_batches
        updates = 0
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )
        for batch in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    count, mean, var = global_moments(
                        batch.advantages.reshape(-1, 1), self.is_multi_gpu
                    )
                    std = float(var * count / max(count - 1, 1)) ** 0.5
                    batch.advantages = (batch.advantages - float(mean)) / (std + 1e-8)
            self.actor(batch.observations, stochastic_output=True)
            log_ratio = self.actor.get_output_log_prob(batch.actions) - torch.squeeze(
                batch.old_actions_log_prob
            )
            ratio = torch.exp(log_ratio)
            kl = ((ratio - 1.0) - log_ratio).mean()
            if (
                self.kl_early_stop_threshold is not None
                and updates > 0
                and self.mean_over_ranks(kl) > self.kl_early_stop_threshold
            ):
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

    def ppo_losses(
        self, batch: RolloutStorage.Batch, ratio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A minibatch's clipped surrogate and value losses, as RSL-RL's PPO has them."""
        values = self.critic(batch.observations)
        advantages = torch.squeeze(batch.advantages)
        surrogate = torch.max(
            -advantages * ratio,
            -advantages
            * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param),
        ).mean()
        if not self.use_clipped_value_loss:
            return surrogate, (batch.returns - values).pow(2).mean()
        clipped = batch.values + (values - batch.values).clamp(
            -self.clip_param, self.clip_param
        )
        value_loss = torch.max(
            (values - batch.returns).pow(2), (clipped - batch.returns).pow(2)
        ).mean()
        return surrogate, value_loss

    def step(self, loss: torch.Tensor) -> None:
        """An optimizer step on `loss`, as RSL-RL's PPO takes it: gradients reduced over the
        ranks, then clipped."""
        self.optimizer.zero_grad()
        loss.backward()
        if self.is_multi_gpu:
            self.reduce_parameters()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.optimizer.step()
