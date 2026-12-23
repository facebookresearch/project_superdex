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

"""Steps for PPO started from a trained actor: a DAgger hand-off, a resumed run, a warm start. An
update far from where its actor was trained can blow up at once (the std leaves its clamp, the KL
runs to 1e3 and beyond). Opt in with the runner config's ``warm_start`` section (a learn file's, or
``--set warm_start.<key>=<value>``); at the first PPO update of a process (dagger_ppo: its first PPO
update, the hand-off or after a resume), as ``Ppo.learn`` runs it (`warm`):

- ``reset_std``: the std becomes state-independent at the actor's mean std per action over that
  window's states, kept 0.1% inside the clamp's range (at a bound the clamp passes no gradient): a
  state-dependent std head gets zero weights and that bias (as RSL-RL initialises the head), a
  scalar or log std that value. A head clamped at its floor gets no gradient, so its raw output can
  lie anywhere below the floor and swing past it at the first step.
- ``reset_adam``: the actor's parameters lose their Adam state (moments and step count); the
  critic's stays.
- ``learning_rate`` (above 0): the learning rate from then on (an adaptive schedule then moves it).
  A dagger_ppo critic warm-up keeps the actor still, so the KL stays near 0 and that schedule ramps
  the rate to its 1e-2 ceiling before the first actor update.
- ``bc_iterations``, ``bc_coef``: for the first `bc_iterations` updates (k = 0, 1, ...), each
  mini-batch's loss adds bc_coef * (1 - k / bc_iterations) times the squared error of the actor's
  mean to the starting actor's (a frozen copy taken at the first update, in action units).
- ``kl_limit``, ``kl_iterations``: for the first `kl_iterations` updates, an optimizer step whose
  mini-batch's KL from the window's policy exceeds `kl_limit` is skipped; the update goes on.
  The BC anchor and the KL limit run inside RSL-RL's PPO update, through its symmetry extension's
  hooks: PPO refuses them with an algorithm class that has its own ``update`` (e.g. KLPenaltyPPO)
  or with symmetry configured.
- ``lr_warmup_iterations`` (N), ``lr_warmup_start`` (s, in [0, 1]): for the first N updates, the
  learning rate ramps from s times its target to the target, per optimizer step: the m-th of the
  update's M (epochs times mini-batches) takes target * (s + (1 - s) * (k + m / M) / N), over an
  adaptive schedule's rate. At update N the rate is the target, and an adaptive schedule moves it
  from there. The target is `learning_rate` when above 0, else the rate PPO had at the start. With
  `reset_adam`, Adam's first steps move every parameter by about the rate, whatever its gradient's
  size, so a ramp from near 0 keeps them small while the moments fill.

The checkpoint records that the warm start happened (``warm_start``: the iteration it started at,
the learning rate's target and the BC anchor's copy while the anchor lasts), so a resumed run (a
scheduler's retry) does not start it again: it keeps the std, the Adam state and the anchor it had,
and its BC, KL and learning rate schedules go on from k = iteration - started at. A checkpoint
without that record (a run from before, a trained actor) starts it at its first update.
``every_resume`` starts it again at each process's first update instead. Without the section PPO
and its checkpoints are unchanged.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from rsl_rl.modules import HeteroscedasticGaussianDistribution
from superdex.learning.common.distributed import collective_device
from torch import nn


@dataclass(frozen=True)
class WarmStart:
    reset_std: bool = False
    reset_adam: bool = False
    learning_rate: float = 0.0
    bc_iterations: int = 0
    bc_coef: float = 1.0
    kl_limit: float = 0.0
    kl_iterations: int = 1
    lr_warmup_iterations: int = 0
    lr_warmup_start: float = 0.0
    every_resume: bool = False

    def __post_init__(self) -> None:
        if (
            min(self.learning_rate, self.bc_coef, self.kl_limit) < 0
            or min(self.bc_iterations, self.kl_iterations, self.lr_warmup_iterations)
            < 0
        ):
            raise ValueError("warm_start's settings are not negative")
        if not 0.0 <= self.lr_warmup_start <= 1.0:
            raise ValueError("warm_start's lr_warmup_start is in [0, 1]")

    @staticmethod
    def parse(cfg: dict[str, Any] | None) -> WarmStart | None:
        return None if cfg is None else WarmStart(**cfg)

    @property
    def hooks_update(self) -> bool:
        """Whether some updates take a term inside RSL-RL's PPO update."""
        return self.bc_iterations > 0 or self.kl_limit > 0


class StartLoss:
    """The warm start's terms in RSL-RL's PPO update, through its symmetry extension's hooks: the
    one place PPO.update adds a loss term before the backward pass and the ranks' gradient
    reduction. It augments nothing; its loss is the BC anchor (the actor's mean against `anchor`'s,
    times `coef`), and with `kl_limit` it marks a mini-batch whose KL from the window's policy is
    over it, whose optimizer step is then skipped."""

    use_data_augmentation = False
    use_mirror_loss = True
    mirror_loss_coeff = 1.0

    def __init__(
        self, anchor: nn.Module | None, coef: float, kl_limit: float, alg: Any
    ) -> None:
        self.anchor, self.coef, self.kl_limit, self.alg = anchor, coef, kl_limit, alg
        self.skip = False
        self.skipped = 0
        self.kl_max = 0.0

    def augment_batch(self, batch: Any, original_batch_size: int) -> None:
        return None

    def compute_loss(
        self, actor: nn.Module, batch: Any, original_batch_size: int
    ) -> torch.Tensor:
        n = original_batch_size
        mean, std = (p[:n] for p in actor.output_distribution_params)
        if self.kl_limit > 0:
            with torch.no_grad():
                if self.alg.is_multi_gpu:
                    sharding = getattr(self.alg, "sharding", None)
                    group = None if sharding is None else sharding.collective_group
                    dev = collective_device(group, mean.device) if group is not None else mean.device  # fmt: skip
                    global_rows = getattr(self.alg, "global_rows", 0)
                    if global_rows > 0:
                        local_rows = getattr(self.alg, "local_rows", 0)
                        if local_rows == 0 or n == 0:
                            weighted = torch.zeros((), dtype=torch.float64, device=dev)
                        else:
                            kl_local = torch.mean(actor.get_kl_divergence(batch.old_distribution_params, (mean, std)))  # fmt: skip
                            weighted = (kl_local.detach().double() * (local_rows / global_rows)).to(dev)  # fmt: skip
                        torch.distributed.all_reduce(weighted, group=group)
                        kl = weighted.to(device=mean.device, dtype=mean.dtype)
                    else:
                        kl = torch.mean(actor.get_kl_divergence(batch.old_distribution_params, (mean, std))).to(dev)  # fmt: skip
                        torch.distributed.all_reduce(kl, group=group)
                        ws = torch.distributed.get_world_size(group) if group is not None else self.alg.gpu_world_size  # fmt: skip
                        kl = (kl / ws).to(mean.device)
                else:
                    kl = (
                        torch.zeros((), dtype=mean.dtype, device=mean.device)
                        if n == 0
                        else torch.mean(
                            actor.get_kl_divergence(
                                batch.old_distribution_params, (mean, std)
                            )
                        )
                    )
            self.kl_max = max(self.kl_max, float(kl))
            self.skip = bool(kl > self.kl_limit)
        if self.anchor is None or self.coef <= 0:
            return mean.sum() * 0.0
        with torch.no_grad():
            target = self.anchor(batch.observations[:n])
        return self.coef * (mean - target).pow(2).mean()


def std_head(actor: nn.Module) -> nn.Linear:
    """A state-dependent std's head: the actor's last linear layer, whose outputs are the mean's
    then the std's; refuses a model whose last layer is not that."""
    linears = [m for m in actor.mlp.modules() if isinstance(m, nn.Linear)]
    width = 2 * actor.distribution.output_dim
    if not linears or linears[-1].out_features != width:
        raise ValueError(
            f"warm_start's reset_std needs the actor's last linear layer to output mean and std "
            f"({width} values)"
        )
    return linears[-1]


def check(warm: WarmStart, alg: Any) -> None:
    """Refuses, when PPO is built rather than at its first update (for dagger_ppo, hours later at
    the hand-off), an algorithm the warm start cannot take: with BC or the KL limit, one with
    RSL-RL's symmetry extension (their terms take its hooks); with `reset_std`, a state-dependent
    std whose last linear layer is not its mean-and-std head."""
    if warm.hooks_update and alg.symmetry is not None:
        raise ValueError(
            "warm_start's bc_iterations and kl_limit take RSL-RL's symmetry hooks: "
            "configure no symmetry with them"
        )
    actor = alg.actor
    if warm.reset_std and isinstance(
        actor.distribution, HeteroscedasticGaussianDistribution
    ):
        std_head(actor)


def reset_std(actor: nn.Module, obs: Any, distributed: bool = False) -> torch.Tensor:
    """Makes `actor`'s std state-independent at its mean over observations `obs` (an RSL-RL
    observation TensorDict of rows; `distributed`: over every rank's rows, so the ranks' actors
    stay equal); returns that std per action."""
    dist = actor.distribution
    head = (
        std_head(actor)
        if isinstance(dist, HeteroscedasticGaussianDistribution)
        else None
    )
    with torch.no_grad():
        actor(obs, stochastic_output=True)
        mean = actor.output_std.mean(dim=0)
        if distributed:
            total = actor.output_std.sum(dim=0)
            rows = torch.tensor(float(actor.output_std.shape[0]), device=total.device)
            torch.distributed.all_reduce(total)
            torch.distributed.all_reduce(rows)
            mean = total / rows
        # Just inside the clamp's range: at a bound, torch.clamp passes no gradient, so a head reset
        # onto its floor would never learn again.
        low, high = dist.std_range
        std = mean.clamp(low * (1 + 1e-3), high * (1 - 1e-3))
        value = std if dist.std_type == "scalar" else torch.log(std)
        if head is not None:
            head.weight[dist.output_dim :].zero_()
            head.bias[dist.output_dim :].copy_(value)
        elif dist.std_type == "scalar":
            dist.std_param.copy_(value)
        else:
            dist.log_std_param.copy_(value)
    return std


def start(
    warm: WarmStart, alg: Any, obs: Any
) -> tuple[nn.Module | None, dict[str, float]]:
    """The first update's one-time steps on `alg` (`obs`: the window's valid rows): the std, the
    actor's Adam state, the learning rate. Returns the starting actor's frozen copy (with a BC
    anchor) and metrics."""
    metrics: dict[str, float] = {"WarmStart/started": 1.0}
    if warm.reset_std:
        metrics["WarmStart/std"] = float(
            reset_std(alg.actor, obs, alg.is_multi_gpu).mean()
        )
    if warm.reset_adam:
        for p in alg.actor.parameters():
            alg.optimizer.state.pop(p, None)
    if warm.learning_rate > 0:
        set_learning_rate(alg, warm.learning_rate)
    metrics["WarmStart/lr"] = float(alg.learning_rate)
    anchor = None
    if warm.bc_iterations > 0:
        anchor = copy.deepcopy(alg.actor).eval()
        for p in anchor.parameters():
            p.requires_grad_(False)
    return anchor, metrics


def set_learning_rate(alg: Any, rate: float) -> None:
    alg.learning_rate = rate
    for group in alg.optimizer.param_groups:
        group["lr"] = rate


def lr_warmup_hook(
    warm: WarmStart, alg: Any, k: int, lr_target: float
) -> Callable[[], None] | None:
    """Return a per-step LR warmup callback for update `k`, or None once warmup ends."""
    warmup = warm.lr_warmup_iterations
    if warmup <= 0:
        return None
    if k == warmup:
        set_learning_rate(alg, lr_target)
        return None
    if k > warmup:
        return None
    steps = max(1, int(alg.num_learning_epochs) * int(alg.num_mini_batches))
    s, taken = warm.lr_warmup_start, 0

    def _ramp_step() -> None:
        nonlocal taken
        progress = (k + taken / steps) / warmup
        set_learning_rate(alg, lr_target * (s + (1.0 - s) * progress))
        taken += 1

    return _ramp_step


def _run_hooked_update(
    alg: Any, hook: Any, ramp_step: Any, warm_step: Any, orig_step: Any
) -> dict[str, float]:
    symmetry = alg.symmetry
    if hook is not None:
        alg.symmetry = hook
    if getattr(alg, "sharding", None) is not None:
        try:
            with alg.sharded_pre_step(ramp_step):
                return alg.update()
        finally:
            alg.symmetry = symmetry
    alg.optimizer.step = warm_step
    try:
        return alg.update()
    finally:
        alg.symmetry, alg.optimizer.step = symmetry, orig_step


def hooked_update(
    warm: WarmStart, alg: Any, anchor: nn.Module | None, k: int, lr_target: float
) -> tuple[dict[str, float], dict[str, float]]:
    """RSL-RL's PPO update on `alg` as the k-th update after the start, with the BC anchor, the KL
    limit and the learning rate's warm-up to `lr_target` while their updates last; returns its
    losses and the warm start's metrics."""
    coef = 0.0
    if anchor is not None and k < warm.bc_iterations:
        coef = warm.bc_coef * (1.0 - k / warm.bc_iterations)
    kl_limit = warm.kl_limit if k < warm.kl_iterations else 0.0
    ramp_step = lr_warmup_hook(warm, alg, k, lr_target)
    if coef <= 0 and kl_limit <= 0 and ramp_step is None:
        return alg.update(), {}
    hook = None
    if coef > 0 or kl_limit > 0:
        hook = StartLoss(anchor if coef > 0 else None, coef, kl_limit, alg)
    step = alg.optimizer.step

    def warm_step(*a: Any, **kw: Any) -> Any:
        if ramp_step is not None:
            ramp_step()
        if hook is not None and hook.skip:
            hook.skipped += 1
            alg.optimizer.zero_grad()
            return None
        return step(*a, **kw)

    # The BC anchor and the KL limit take RSL-RL's symmetry hooks (check() refuses a configured
    # symmetry with them); a learning-rate ramp alone keeps the run's own symmetry.
    losses = _run_hooked_update(alg, hook, ramp_step, warm_step, step)
    if hook is not None:
        losses.pop("symmetry", None)
    metrics = {"WarmStart/lr": float(alg.learning_rate)}
    if hook is not None:
        metrics |= {
            "WarmStart/bc_coef": coef,
            "WarmStart/kl_skipped": float(hook.skipped),
            "WarmStart/kl_max": hook.kl_max,
        }
    return losses, metrics
