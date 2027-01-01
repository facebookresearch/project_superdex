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

# apply_batch_statistics is adapted from EmpiricalNormalization.update in RSL-RL
# (https://github.com/leggedrobotics/rsl_rl, rsl-rl-lib 5.4.2, rsl_rl/modules/normalization.py),
# licensed under the BSD 3-Clause License (superdex_learning/thirdparty_licenses/rsl_rl/LICENSE).
# That update comes from EmpiricalNormalization.experience in PFRL (https://github.com/pfnet/pfrl,
# pfrl/nn/empirical_normalization.py), licensed under the MIT License
# (superdex_learning/thirdparty_licenses/pfrl/LICENSE).
# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2020 Preferred Networks, Inc.
# Modified by Meta Platforms, Inc. and affiliates.

"""Data-parallel PPO over ranks that collect unequal numbers of decisions.

RSL-RL sums gradients over ranks and divides by the world size, which weighs every rank equally.
Scaling each rank's gradients by ``local_rows * world / global_rows`` first makes the result the
row-weighted mean ``sum_r (rows_r / rows) * grad_r``: every decision weighs the same, wherever it
was collected. Advantages normalize with global statistics, and the observation normalizers take
one update per window from every rank's rows, so every rank exports the same policy. RSL-RL's
adaptive learning rate still averages each rank's minibatch KL with equal weights.

Every rank clips the reduced gradients by rank 0's norms, as RSL-RL takes rank 0's learning rate:
a CPU norm's last bits depend on the rank's torch threads.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, cast, Protocol, runtime_checkable

import torch
import torch.distributed as dist
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.storage import RolloutStorage
from superdex.learning.common.allreduce import RadixAllReduce
from superdex.learning.common.profiler_scope import superdex_profiler_scope
from superdex.learning.common.timings import shared
from tensordict import TensorDict

logger: logging.Logger = logging.getLogger(__name__)


@runtime_checkable
class ShardingStrategy(Protocol):
    """Collaborator owning sharded grad reduction, clipping, stepping, and checkpoints."""

    @property
    def collective_group(self) -> dist.ProcessGroup | None: ...
    def reduce_and_clip(self, alg: Any) -> torch.Tensor: ...
    def step_optimizer(self, alg: Any) -> torch.Tensor | None: ...
    def flush_skipped_steps(self, alg: Any) -> int: ...
    def on_failed_step(self, alg: Any) -> None: ...
    def full_state(self, alg: Any) -> dict[str, Any]: ...
    def load_state(
        self,
        alg: Any,
        state: dict[str, Any],
        load_cfg: dict[str, Any] | None = None,
        strict: bool = True,
    ) -> bool: ...
    def uses_collective_checkpoint(self) -> bool: ...


def _adjust_adaptive_lr(alg: Any, kl_mean: float, desired_kl: float) -> None:
    lr = float(alg.learning_rate)
    if kl_mean > desired_kl * 2.0:
        alg.learning_rate = max(1e-5, lr / 1.5)
    elif 0.0 < kl_mean < desired_kl / 2.0:
        alg.learning_rate = min(1e-2, lr * 1.5)


def sync_row_weighted_adaptive_kl(alg: Any, kl_sum: float, row_count: int, *, group: dist.ProcessGroup | None = None) -> float | None:  # fmt: skip
    desired_kl = getattr(alg, "desired_kl", None)
    if desired_kl is None or getattr(alg, "schedule", None) != "adaptive":
        return None
    if row_count < 0:
        raise ValueError(f"row_count must be >= 0, got {row_count}")
    distributed = bool(getattr(alg, "is_multi_gpu", False)) and dist.is_initialized()
    sharding = getattr(alg, "sharding", None)
    sg = group if group is not None else getattr(sharding, "collective_group", None)
    active_group = _resolve_moments_group(sg) if distributed else None
    dev = collective_device(active_group, alg.device) if active_group is not None else torch.device(alg.device)  # fmt: skip
    f64 = torch.float64
    with torch.inference_mode():
        stats = torch.tensor([float(kl_sum), float(row_count)], dtype=f64, device=dev)
        if active_group is not None:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=active_group)
        kl_mean = float((stats[0] / stats[1].clamp(min=1.0)).item())
        root = int(dist.get_process_group_ranks(active_group)[0]) if active_group is not None else 0  # fmt: skip
        if (dist.get_rank() if active_group is not None else 0) == root:
            _adjust_adaptive_lr(alg, kl_mean, float(desired_kl))
        if active_group is not None:
            lr_t = torch.tensor(float(alg.learning_rate), dtype=f64, device=dev)
            dist.broadcast(lr_t, src=root, group=active_group)
            alg.learning_rate = float(lr_t.item())
        for pg in alg.optimizer.param_groups:
            pg["lr"] = float(alg.learning_rate) * float(pg.get("lr_ratio", 1.0))
        return kl_mean


OUTLIER_MAX_FRACTION: float = 1e-3
"""The largest share of a window's rows the normalizers' outlier guard leaves out (see
update_normalization): more rows that far out is the distribution moving, which the normalizers
follow."""


def fused_adam(adam: torch.optim.Adam) -> torch.optim.Adam:
    """`adam`, not yet stepped, as torch's fused Adam with the same parameter groups and
    settings."""
    fused = {"foreach": None, "fused": True}
    return torch.optim.Adam(
        [{**group, **fused} for group in adam.param_groups],
        **{**adam.defaults, **fused},
    )


def keep_kernel(adam: torch.optim.Adam) -> None:
    """Makes a resume keep `adam`'s kernel, its ``foreach`` and ``fused``: torch takes every group
    setting from the checkpoint, so before it reads one, each of its groups takes the run's kernel
    (and torch casts ``step`` for that kernel)."""
    kernel = {key: adam.defaults[key] for key in ("foreach", "fused")}

    def checkpoint_with_kernel(
        _: torch.optim.Optimizer, state_dict: dict[str, Any]
    ) -> dict[str, Any]:
        groups = [{**group, **kernel} for group in state_dict["param_groups"]]
        return {**state_dict, "param_groups": groups}

    adam.register_load_state_dict_pre_hook(checkpoint_with_kernel)


class RowWeightedPPO(PPO):
    """RSL-RL's PPO, unchanged on one rank, except that an optimizer step whose gradients are not
    all finite is skipped (and counted in `skipped_steps`) instead of writing NaNs into the
    parameters, and that Adam steps with torch's fused kernel (`fused_adam`) unless
    `use_fused_adam` is false. The gradients are reduced over the ranks before the step, so every
    rank skips the same steps."""

    local_rows: int = 0
    global_rows: int = 0
    skipped_steps: int = 0
    clip_norm: float = 0.0
    radix_all_reduce: RadixAllReduce | None = None
    """When set, it sums the gradients over ranks instead of Gloo's ring ``all_reduce``."""
    reduces: int = 0
    """The gradient all-reduces so far (see `reduce_s`)."""
    _reduce_total_s: float = 0.0
    sharding: ShardingStrategy | None = None
    _pre_step: Callable[[], None] | None = None

    def __init__(self, *args: Any, use_fused_adam: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Each CUDA all-reduce's (start, end) events, read by `reduce_s`.
        self._reduce_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.clip_norm = self.max_grad_norm
        if self.is_multi_gpu:
            # reduce_parameters clips; RSL-RL's own clip then multiplies by exactly 1.
            self.max_grad_norm = math.inf
        if type(self.optimizer) is torch.optim.Adam:
            if use_fused_adam:
                self.optimizer = fused_adam(self.optimizer)
            keep_kernel(self.optimizer)
        self._wrap_optimizer_step(self.optimizer)

    def _wrap_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        step = optimizer.step

        @superdex_profiler_scope("optimizer_step")
        def finite_step(*a: Any, **k: Any) -> Any:
            grads = [
                p.grad
                for g in optimizer.param_groups
                for p in g["params"]
                if p.grad is not None
            ]
            if all_finite(grads):
                return step(*a, **k)
            self.skipped_steps += 1
            optimizer.zero_grad()
            return None

        optimizer.step = finite_step

    def _dp_group(self) -> dist.ProcessGroup | None:
        return self.sharding.collective_group if self.sharding is not None else None

    def validate_scale(self, scale: Any) -> None:
        del scale

    def learned_window(self, w: Any) -> Any:
        return w

    def prepare_window(self, w: Any, iteration: int) -> None:
        del w, iteration

    def uses_collective_checkpoint(self) -> bool:
        return False

    def set_rows(
        self, local_rows: int, *, group: dist.ProcessGroup | None = None
    ) -> None:
        self.local_rows = self.global_rows = local_rows
        if self.is_multi_gpu:
            g = _resolve_moments_group(self._dp_group() if group is None else group)
            dev = collective_device(g, self.device)
            rows = torch.tensor([local_rows], dtype=torch.float64, device=dev)
            with shared().phase("set_rows"):
                dist.all_reduce(rows, group=g)
            self.global_rows = int(rows.cpu().item())

    def compute_returns(
        self, obs: TensorDict, keep: torch.Tensor | None = None
    ) -> None:
        """RSL-RL's returns over the storage's [T, N] rows; with `keep` ([T, N]), only those rows
        then stay. Advantages normalize over every rank's rows."""
        super().compute_returns(obs)
        st = self.storage
        if keep is not None:
            keep_rows(st, keep)
        if self.normalize_advantage_per_mini_batch or (
            keep is None and not self.is_multi_gpu
        ):
            return
        advantages = st.returns - st.values
        count, mean, var = global_moments(
            advantages.reshape(-1, 1), self.is_multi_gpu, group=self._dp_group()
        )
        std = float(var * count / max(count - 1, 1)) ** 0.5
        st.advantages = (advantages - float(mean)) / (std + 1e-8)

    @property
    def reduce_s(self) -> float:
        """Seconds in the gradient all-reduces so far, from the end of the backward pass on the
        device; reading it waits for the last one."""
        for start, end in self._reduce_events:
            end.synchronize()
            self._reduce_total_s += start.elapsed_time(end) / 1000.0
        self._reduce_events.clear()
        return self._reduce_total_s

    def record_reduce_timing(self, *, elapsed_s: float | None = None, events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None) -> None:  # fmt: skip
        if events is not None:
            self._reduce_events.append(events)
        elif elapsed_s is not None:
            self._reduce_total_s += float(elapsed_s)
        self.reduces += 1

    def save_unsharded(self) -> dict[str, Any]:
        return super().save()

    def load_unsharded(self, loaded_dict: dict[str, Any], load_cfg: dict[str, Any] | None = None, strict: bool = True) -> bool:  # fmt: skip
        return super().load(loaded_dict, load_cfg, strict)

    def save(self) -> dict[str, Any]:
        return self.sharding.full_state(self) if self.sharding is not None else self.save_unsharded()  # fmt: skip

    def load(self, loaded_dict: dict[str, Any], load_cfg: dict[str, Any] | None = None, strict: bool = True) -> bool:  # fmt: skip
        return self.sharding.load_state(self, loaded_dict, load_cfg, strict) if self.sharding is not None else self.load_unsharded(loaded_dict, load_cfg, strict)  # fmt: skip

    def timed_all_reduce(self, flat: torch.Tensor, *, group: dist.ProcessGroup | None = None) -> None:  # fmt: skip
        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if flat.device.type == "cuda" else None  # fmt: skip
        if events is not None:
            events[0].record()
        t0 = time.perf_counter()
        with shared().phase("all_reduce"):
            self.radix_all_reduce(flat) if (group is None and self.radix_all_reduce is not None) else dist.all_reduce(flat, group=group)  # fmt: skip
        if events is not None:
            events[1].record()
            self.record_reduce_timing(events=events)
        else:
            self.record_reduce_timing(elapsed_s=time.perf_counter() - t0)

    def reduce_parameters(self) -> None:
        """RSL-RL's mean of every rank's gradients, the actor's and critic's first scaled by this
        rank's row weight, with RSL-RL's arithmetic but a few kernels: one concatenation scaled
        at once, the all-reduce (`radix_all_reduce`'s when set), and one copy back to the
        gradients; then the actor's and critic's clip by rank 0's norms. Phase ``grad_sync``."""
        if self.sharding is not None:
            self.sharding.reduce_and_clip(self)
            return
        assert self.global_rows > 0, "call set_rows before update"
        with shared().phase("grad_sync"):
            self._reduce_parameters()

    def _reduce_parameters(self) -> None:
        weight = self.local_rows * self.gpu_world_size / self.global_rows
        weighted = [
            p.grad
            for model in (self.actor, self.critic)
            for p in model.parameters()
            if p.grad is not None
        ]
        grads = weighted + [
            p.grad
            for p in (self.rnd.parameters() if self.rnd else [])
            if p.grad is not None
        ]
        flat = torch.cat([g.view(-1) for g in grads])
        flat[: sum(g.numel() for g in weighted)].mul_(weight)
        self.timed_all_reduce(flat)
        flat /= self.gpu_world_size
        parts = flat.split([g.numel() for g in grads])
        torch._foreach_copy_(grads, [part.view_as(g) for part, g in zip(parts, grads)])
        models = (self.actor, self.critic)
        norms = torch.stack(
            [
                torch.nn.utils.get_total_norm(
                    [p.grad for p in m.parameters() if p.grad is not None]
                ).cpu()
                for m in models
            ]
        )
        with shared().phase("norm_broadcast"):
            dist.broadcast(norms, src=0)
        for model, norm in zip(models, norms):
            torch.nn.utils.clip_grads_with_norm_(
                model.parameters(), self.clip_norm, norm
            )

    def _cleanup_failed_sharded_step(self) -> None:
        if self.sharding is not None:
            try:
                self.sharding.on_failed_step(self)
            except Exception:
                logger.exception("Sharding failed-step cleanup raised; keeping error")

    @contextmanager
    def sharded_pre_step(self, hook: Callable[[], None] | None) -> Iterator[None]:
        prev, self._pre_step = self._pre_step, hook
        try:
            yield
        finally:
            self._pre_step = prev

    def _apply_sharded_step(self, loss: torch.Tensor) -> None:
        assert self.sharding is not None
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self._pre_step is not None:
            self._pre_step()
        if self.symmetry is not None and getattr(self.symmetry, "skip", False):
            cast(Any, self.symmetry).skipped += 1
            self.optimizer.zero_grad(set_to_none=True)
            return
        self.sharding.reduce_and_clip(self)
        self.sharding.step_optimizer(self)

    def ppo_losses(self, batch: Any, ratio: torch.Tensor, *, values: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """A minibatch's clipped surrogate and value losses, shared by RowWeightedPPO and KLPenaltyPPO."""
        values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]) if values is None else values  # fmt: skip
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

    def _run_rsl_update(self) -> dict[str, float]:
        if not (self.normalize_advantage_per_mini_batch and self.is_multi_gpu):
            return super().update()
        st = self.storage
        orig_gen, orig_rec = st.mini_batch_generator, st.recurrent_mini_batch_generator

        def wrap(fn: Any) -> Any:
            def wrapped(*a: Any, **k: Any) -> Any:
                for batch in fn(*a, **k):
                    with torch.no_grad():
                        count, mean, var = global_moments(
                            batch.advantages.reshape(-1, 1),
                            True,
                            group=self._dp_group(),
                        )
                        std = float(var * count / max(count - 1, 1)) ** 0.5
                        batch.advantages = (batch.advantages - float(mean)) / (
                            std + 1e-8
                        )
                    yield batch

            return wrapped

        self.normalize_advantage_per_mini_batch = False
        st.mini_batch_generator = wrap(orig_gen)
        st.recurrent_mini_batch_generator = wrap(orig_rec)
        try:
            return super().update()
        finally:
            self.normalize_advantage_per_mini_batch = True
            st.mini_batch_generator = orig_gen
            st.recurrent_mini_batch_generator = orig_rec

    def _sharded_update(self) -> dict[str, float]:
        """Native sharded minibatch loop using shared `ppo_losses` and `sharding` with zero monkeypatches."""
        assert self.sharding is not None
        if self.rnd:
            raise ValueError("sharded RowWeightedPPO.update() does not support RND")
        totals = {"value": 0.0, "surrogate": 0.0, "entropy": 0.0, **({"symmetry": 0.0} if self.symmetry else {})}  # fmt: skip
        group, st, updates = self._dp_group(), self.storage, 0
        make_gen = st.recurrent_mini_batch_generator if (self.actor.is_recurrent or self.critic.is_recurrent) else st.mini_batch_generator  # fmt: skip
        for batch in make_gen(self.num_mini_batches, self.num_learning_epochs):
            assert batch.advantages is not None and batch.actions is not None and batch.old_actions_log_prob is not None  # fmt: skip
            orig_bs = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    count, mean, var = global_moments(batch.advantages.reshape(-1, 1), self.is_multi_gpu, group=group)  # fmt: skip
                    std = float(var * count / max(count - 1, 1)) ** 0.5
                    batch.advantages = (batch.advantages - float(mean)) / (std + 1e-8)
            if self.symmetry:
                self.symmetry.augment_batch(batch, orig_bs)
            self.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)  # fmt: skip
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            dist_params = tuple(p[:orig_bs] for p in self.actor.output_distribution_params)  # fmt: skip
            entropy = self.actor.output_entropy[:orig_bs].mean()
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    assert batch.old_distribution_params is not None
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, dist_params)  # fmt: skip
                    kl_sum, kl_rows = float(kl.sum().item()), int(kl.numel())
                sync_row_weighted_adaptive_kl(self, kl_sum, kl_rows, group=group)
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # fmt: skip
            surrogate, value_loss = self.ppo_losses(batch, ratio)
            loss = surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy  # fmt: skip
            if self.symmetry:
                sym_loss = self.symmetry.compute_loss(self.actor, batch, orig_bs)
                if self.symmetry.use_mirror_loss:
                    loss = loss + self.symmetry.mirror_loss_coeff * sym_loss
                totals["symmetry"] += float(sym_loss.item())
            self._apply_sharded_step(loss)
            totals["value"] += float(value_loss.item())
            totals["surrogate"] += float(surrogate.item())
            totals["entropy"] += float(entropy.item())
            updates += 1
        st.clear()
        return {k: v / max(updates, 1) for k, v in totals.items()}

    def update(self) -> dict[str, float]:
        """RSL-RL's update, delegating grad sync, clipping, stepping, cleanup, and
        skipped-step flush natively to `sharding` when set (no monkeypatches)."""
        if self.sharding is None:
            return self._run_rsl_update()
        if self.global_rows == 0:
            self.storage.clear()
            return {"value": 0.0, "surrogate": 0.0, "entropy": 0.0, **{k: 0.0 for k, on in (("rnd", self.rnd), ("symmetry", self.symmetry)) if on}}  # fmt: skip
        sharding = self.sharding
        try:
            return self._sharded_update()
        except BaseException:
            self._cleanup_failed_sharded_step()
            raise
        finally:
            sharding.flush_skipped_steps(self)


def all_finite(tensors: list[torch.Tensor]) -> bool:
    """Whether every element of `tensors` is finite, from one fused reduction (one device sync
    on a GPU): their largest magnitude, NaN when one is NaN, is finite exactly when they all are."""
    return bool(torch.nn.utils.get_total_norm(tensors, math.inf).isfinite())


def keep_rows(storage: RolloutStorage, keep: torch.Tensor) -> None:
    """Keeps the storage's `keep` [T, N] rows, as one env of that many transitions: RSL-RL's
    minibatches shuffle flat rows, so only the rows have to stay together."""
    flat = keep.reshape(-1)

    def rows(x: torch.Tensor) -> torch.Tensor:
        return x.flatten(0, 1)[flat].unsqueeze(1)

    storage.observations = storage.observations.flatten(0, 1)[flat].unsqueeze(1)
    for name in (
        "rewards",
        "actions",
        "dones",
        "values",
        "actions_log_prob",
        "returns",
        "advantages",
    ):
        setattr(storage, name, rows(getattr(storage, name)))
    assert storage.distribution_params is not None
    storage.distribution_params = tuple(rows(p) for p in storage.distribution_params)
    storage.num_transitions_per_env, storage.num_envs = int(flat.sum()), 1


def _validate_group(group: dist.ProcessGroup | int) -> dist.ProcessGroup:
    """Verify calling-rank membership in ``group`` and return it."""
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed process group is not initialized")
    if group is None:
        raise ValueError("collective_device requires an explicit ProcessGroup")
    non_member = getattr(dist, "GroupMember", None)
    bad = "calling rank is not a member of the specified process group"
    if isinstance(group, int) or (
        non_member is not None and group == non_member.NON_GROUP_MEMBER
    ):
        raise ValueError(bad)
    try:
        rank = dist.get_rank(group)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(bad) from exc
    if rank < 0:
        raise ValueError(bad)
    return group


def collective_device(
    group: dist.ProcessGroup | int, device: torch.device | str | None = None
) -> torch.device:
    """Return the tensor device required for collectives on explicit ``group``."""
    valid_group = _validate_group(group)
    try:
        backend = str(dist.get_backend(valid_group)).lower()
    except (RuntimeError, ValueError, TypeError) as exc:
        raise ValueError("unable to determine distributed backend for group") from exc
    backends = {
        part.split(":")[-1].strip() for part in backend.split(",") if part.strip()
    }
    if "gloo" in backends:
        return torch.device("cpu")
    if "nccl" in backends:
        if device is None:
            if torch.cuda.is_available():
                return torch.device("cuda", torch.cuda.current_device())
            raise ValueError("NCCL process group requires an active CUDA device")
        target = torch.device(device)
        if target.type == "cuda":
            if target.index is None and torch.cuda.is_available():
                return torch.device("cuda", torch.cuda.current_device())
            return target
        raise ValueError(
            f"NCCL process group requires a CUDA rank device, got {target!s}"
        )
    return torch.device("cpu") if device is None else torch.device(device)


def chan_merge_moments(
    mean_a: torch.Tensor,
    var_a: torch.Tensor,
    count_a: torch.Tensor | float | int,
    mean_b: torch.Tensor,
    var_b: torch.Tensor,
    count_b: torch.Tensor | float | int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge two populations' ``(mean, population_var, count)`` via Chan's formula in float64."""
    ma = mean_a.to(dtype=torch.float64)
    va = var_a.to(device=ma.device, dtype=torch.float64)
    na = torch.as_tensor(count_a, device=ma.device, dtype=torch.float64)
    mb = mean_b.to(device=ma.device, dtype=torch.float64)
    vb = var_b.to(device=ma.device, dtype=torch.float64)
    nb = torch.as_tensor(count_b, device=ma.device, dtype=torch.float64)
    total = na + nb
    safe_total = torch.where(total > 0.0, total, torch.ones_like(total))
    delta = mb - ma
    merged_mean = ma + delta * (nb / safe_total)
    m2 = va * na + vb * nb + delta.square() * (na * nb / safe_total)
    merged_var = (m2 / safe_total).clamp_min(0.0)
    has_data = total > 0.0
    return (
        torch.where(has_data, merged_mean, ma),
        torch.where(has_data, merged_var, va),
        total,
    )


def _resolve_moments_group(
    group: dist.ProcessGroup | int | None,
) -> dist.ProcessGroup:
    if group is not None:
        return _validate_group(group)
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed process group is not initialized")
    world = dist.group.WORLD
    if world is None:
        raise RuntimeError("default WORLD process group is unavailable")
    return world


_MOMENT_CHUNK_ROWS: int = 4096


def reduce_moments(
    batches: Sequence[torch.Tensor],
    dim: int,
    *,
    distributed: bool,
    group: dist.ProcessGroup | int | None = None,
    device: torch.device | str | None = None,
    check_finite: bool = False,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Reduce ``batches`` into global ``(count, mean, population_var)`` in float64 on CPU."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"dim must be a positive int, got {dim!r}")
    active_group: dist.ProcessGroup | None = None
    if distributed:
        active_group = _resolve_moments_group(group)
        rank_dev = (
            device
            if device is not None
            else next((b.device for b in batches if b.device.type == "cuda"), None)
        )
        comm_device = collective_device(active_group, rank_dev)
    else:
        comm_device = torch.device("cpu")
    sums = torch.zeros(2 * dim + 1, dtype=torch.float64, device=comm_device)
    for batch in batches:
        if batch.ndim < 1 or int(batch.shape[-1]) != dim:
            raise ValueError(
                f"batch trailing dim must be {dim}, got {tuple(batch.shape)}"
            )
        rows = batch.reshape(-1, dim)
        n_rows = int(rows.shape[0])
        if n_rows == 0:
            continue
        b_sum = torch.zeros(dim, dtype=torch.float64, device=rows.device)
        b_sq = torch.zeros(dim, dtype=torch.float64, device=rows.device)
        for start in range(0, n_rows, _MOMENT_CHUNK_ROWS):
            chunk = rows[start : start + _MOMENT_CHUNK_ROWS].to(dtype=torch.float64)
            b_sum.add_(chunk.sum(0))
            b_sq.add_(chunk.square().sum(0))
        sums[: 2 * dim].add_(torch.cat([b_sum, b_sq]).to(device=comm_device))
        sums[2 * dim].add_(float(n_rows))
    if distributed:
        with shared().phase("global_moments"):
            dist.all_reduce(sums, op=dist.ReduceOp.SUM, group=active_group)
    sums_cpu = sums.cpu()
    if check_finite and not bool(torch.isfinite(sums_cpu).all().item()):
        raise ValueError("moment reduction input contains non-finite values")
    count = int(sums_cpu[2 * dim].item())
    if count <= 0:
        z = torch.zeros(dim, dtype=torch.float64)
        return 0, z, z.clone()
    mean = sums_cpu[:dim] / count
    return count, mean, (sums_cpu[dim : 2 * dim] / count - mean.square()).clamp_min(0.0)


def global_moments(
    x: torch.Tensor,
    distributed: bool,
    *,
    group: dist.ProcessGroup | int | None = None,
    device: torch.device | str | None = None,
    check_finite: bool = False,
    dim: int | None = None,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Row count, mean and biased variance of the rows of ``x`` on every rank, in float64 on CPU."""
    if x.ndim == 0:
        raise ValueError("global_moments requires at least a 1-D tensor")
    shaped = x.unsqueeze(-1) if x.ndim == 1 else x
    d = int(shaped.shape[-1]) if dim is None else dim
    return reduce_moments(
        (shaped,),
        d,
        distributed=distributed,
        group=group,
        device=device,
        check_finite=check_finite,
    )


def update_normalization(
    model: MLPModel,
    obs: TensorDict | None,
    distributed: bool,
    outlier_sigma: float = 0.0,
    *,
    group: dist.ProcessGroup | int | None = None,
) -> int:
    """``model.update_normalization`` from the rows of `obs` on every rank, identical on every
    rank and a no-op when `obs` is None or empty. With `outlier_sigma` (0: off), once the
    normalizer has statistics, a row with an input it normalizes farther than `outlier_sigma`
    running standard deviations from the running mean stays out, unless more than
    OUTLIER_MAX_FRACTION of every rank's rows are that far out: a few physically impossible rows (a
    simulation blow-up no ``stateBounds`` ended) then cannot rescale an input, while a distribution
    that moves still moves it. Returns the rows left out on every rank."""
    if obs is None or not model.obs_normalization:
        return 0
    norm = model.obs_normalizer
    assert isinstance(norm, EmpiricalNormalization)
    dim = int(norm._mean.shape[-1])
    x = torch.cat([obs[obs_group] for obs_group in model.obs_groups], dim=-1)
    far = outlier_rows(norm, x, outlier_sigma)
    active_group = _resolve_moments_group(group) if distributed else None
    rank_dev = x.device if x.device.type == "cuda" else None
    dev = (
        collective_device(active_group, rank_dev)
        if active_group is not None
        else torch.device("cpu")
    )
    counts = torch.tensor(
        [float(far.sum()), float(len(x))], dtype=torch.float64, device=dev
    )
    if active_group is not None:
        with shared().phase("outlier_counts"):
            dist.all_reduce(counts, group=active_group)
    counts = counts.cpu()
    outliers = int(counts[0].item())
    if outliers > OUTLIER_MAX_FRACTION * counts[1].item():
        outliers = 0
    if outliers:
        x = x[~far]
    count, mean, var = global_moments(
        x, distributed, group=active_group, device=rank_dev, dim=dim
    )
    apply_batch_statistics(norm, count, mean, var)
    return outliers


def outlier_rows(
    norm: EmpiricalNormalization, x: torch.Tensor, sigma: float
) -> torch.Tensor:
    """Which rows of `x` have an input `norm` normalizes farther than `sigma` of its standard
    deviations from its mean; none while it has no statistics or `sigma` is 0."""
    if sigma <= 0.0 or int(norm.count) == 0:
        return torch.zeros(len(x), dtype=torch.bool, device=x.device)
    far = (x - norm._mean).abs() > sigma * torch.sqrt(norm._var + norm.eps)
    normalized = getattr(norm, "normalized", None)
    if isinstance(normalized, torch.Tensor):
        far &= normalized
    return far.any(dim=-1)


@torch.no_grad()
def apply_batch_statistics(
    norm: EmpiricalNormalization, count: int, mean: torch.Tensor, var: torch.Tensor
) -> None:
    """EmpiricalNormalization.update for a batch given by its row count, mean and biased
    variance. It writes the normalizer's private buffers, so it follows RSL-RL's update."""
    if not norm.training or count == 0:
        return
    if norm.until is not None and norm.count >= norm.until:
        return
    merged_mean, merged_var, _ = chan_merge_moments(
        norm._mean.squeeze(0), norm._var.squeeze(0), norm.count, mean, var, count
    )
    norm.count += count
    norm._mean.copy_(merged_mean.to(norm._mean).unsqueeze(0))
    norm._var.copy_(merged_var.to(norm._var).unsqueeze(0))
    # In place, so a buffer updated under inference mode still loads a state dict later.
    norm._std.copy_(torch.sqrt(norm._var))


def gather(values: list[float], world_size: int) -> list[list[float]]:
    """Every rank's `values`, by rank."""
    if world_size == 1:
        return [values]
    local = torch.tensor(values, dtype=torch.float64)
    out = [torch.zeros_like(local) for _ in range(world_size)]
    with shared().phase("gather"):
        dist.all_gather(out, local)
    return [o.tolist() for o in out]
