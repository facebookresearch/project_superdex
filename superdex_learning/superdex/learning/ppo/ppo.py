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

"""RSL-RL's PPO on a window: the window's [T, N] grid fills RSL-RL's RolloutStorage, and its own
``compute_returns`` and ``update`` run unchanged. A learn file may name another RowWeightedPPO
class (e.g. ppo/kl_penalty.py's KLPenaltyPPO) and other RSL-RL models.

RSL-RL semantics kept: ``dones`` end every episode; a time limit also bootstraps ``gamma * V(s_t)``
into its last reward, as ``PPO.process_env_step`` does with ``time_outs`` (the runner config's
``timeout_bootstrap``, ``"current_state"``; ``"next_state"`` bootstraps ``gamma * V(s_{t+1})`` from
the episode's genuine pre-reset successor instead, see `TimeoutBootstrap`); the observation
normalizers learn every step's next observation (the next episode's first after a done) before the
returns and the update, as ``process_env_step`` does, in one batch (the same statistics as one
update per step), and under ``"next_state"`` the critic's normalizer also learns the mid-window
time-limit successors ``s_{t+1}`` it bootstraps from. The difference: the policy, its normalizers included, is frozen for the window,
so the stored values, log-probs and distribution parameters are the policy's that acted, where
RSL-RL's normalizers move at every step of its rollout. A decision the engine marks invalid (a
non-finite transition) still enters the update, with its non-finite observations zeroed, reward 0
and done.

In a ragged window (a global budget's stop) a stream that ended before the window's last row is
cut at its last decision: that decision, if its episode still runs, bootstraps
``gamma * V(final successor)`` and ends, as at the window's end, and the rows past it leave the
storage before the update.

The critic reads the env's critic channel when it has one, else the actor's observation.

A runner config may set ``timeout_bootstrap`` (`TimeoutBootstrap`), and may add a
``std_schedule`` (ppo/std_schedule.py) and a ``warm_start``
(ppo/warm_start.py) section; without them PPO and its checkpoints are RSL-RL's. A trainer may run a
subclass of `Ppo` (the trainer's ``Training.ppo``), e.g. one that also reports on its updates.

The runner config's ``fused_adam`` (a bool, default true) has RowWeightedPPO step Adam with torch's
fused kernel; false keeps RSL-RL's default Adam.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from enum import StrEnum
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
import torch.distributed as dist
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable
from superdex.lab import DRIVER_POLICY, DRIVER_REPLAY, MlpPolicy, TIME_LIMIT
from superdex.lab.rollout.grid import Grid
from superdex.learning.common.allreduce import RadixAllReduce
from superdex.learning.common.distributed import (
    collective_device,
    RowWeightedPPO,
    update_normalization,
)
from superdex.learning.common.policy_contract import (
    policy_contract_from_env_spec,
    PolicyContract,
)
from superdex.learning.common.profiler_scope import superdex_profiler_scope
from superdex.learning.common.records import Window
from superdex.learning.common.run import EnvSpec, Policy
from superdex.learning.common.timings import shared
from superdex.learning.ppo.export import actor_policy, actor_std, export_actor
from superdex.learning.ppo.std_schedule import StdSchedule
from superdex.learning.ppo.warm_start import check, hooked_update, start, WarmStart
from tensordict import TensorDict
from torch import nn
from torch.distributed.tensor import DTensor

logger: logging.Logger = logging.getLogger(__name__)


class TimeoutBootstrap(StrEnum):
    """The runner config's ``timeout_bootstrap``: what a time-limited episode's last reward
    bootstraps. ``default_config`` sets ``"current_state"``. A decision cut before an invalid one
    bootstraps ``gamma * V(s_t)`` in either mode."""

    CURRENT_STATE = "current_state"
    """``gamma * V(s_t)``, the last decision's own state: RSL-RL's ``PPO.process_env_step``, as
    mjlab and Isaac Lab train (including terminal outcomes on ``max_steps``)."""
    NEXT_STATE = "next_state"
    """``gamma * V(s_{t+1})``, the episode's genuine pre-reset successor (only true ``TIME_LIMIT``
    truncations bootstrap; genuine terminal outcomes on ``max_steps`` do not)."""


def timeout_bootstrap(value: Any) -> TimeoutBootstrap:
    """`value`, a runner config's ``timeout_bootstrap``, as a `TimeoutBootstrap`; anything else is
    refused."""
    try:
        return TimeoutBootstrap(value)
    except ValueError:
        raise ValueError(
            f"timeout_bootstrap must be one of {[str(m) for m in TimeoutBootstrap]}, "
            f"got {value!r}"
        ) from None


def default_config() -> dict[str, Any]:
    """RSL-RL's runner config for PPO without a ``.superdex_learn``: mjlab's PPO with MLP actor and
    critic, as mjlab's PPO runner config builds it, except the hidden sizes; the actor's and the
    critic's observations are not normalized (``obs_normalization`` off, as in mjlab)."""
    return {
        "num_steps_per_env": 24,
        "max_iterations": 1500,
        "save_interval": 50,
        "timeout_bootstrap": str(TimeoutBootstrap.CURRENT_STATE),
        "fused_adam": True,
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "actor": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": {
                "class_name": "rsl_rl.modules.GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": False,
        },
        "algorithm": {
            "class_name": "rsl_rl.algorithms.PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.005,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 1.0e-3,
            "max_grad_norm": 1.0,
            "normalize_advantage_per_mini_batch": False,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "optimizer": "adam",
            "rnd_cfg": None,
            "schedule": "adaptive",
            "share_cnn_encoders": False,
            "symmetry_cfg": None,
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
    }


class ObsNormalizationMismatchError(ValueError):
    """A checkpoint's actor or critic has an observation normalizer and the run's config sets
    that model's ``obs_normalization`` false, or the reverse."""


def check_obs_normalization(
    state: Mapping[str, Any], normalized: dict[str, bool], source: str
) -> None:
    """Raises ObsNormalizationMismatchError when a model's normalizer in checkpoint `state` does
    not match `normalized`, the run's ``<model>.obs_normalization``."""
    for name, configured in normalized.items():
        keys = state.get(f"{name}_state_dict", {})
        saved = any(key.startswith("obs_normalizer.") for key in keys)
        if saved != configured:
            want = "true" if saved else "false"
            raise ObsNormalizationMismatchError(
                f"the {name} of {source} {'has an' if saved else 'has no'} observation normalizer"
                f" but this run sets {name}.obs_normalization {str(configured).lower()}:"
                f" set {name}.obs_normalization {want} in the --learn file, or pass"
                f" --set {name}.obs_normalization={want}"
            )


@runtime_checkable
class _ReplicaRefreshingSharding(Protocol):
    def refresh_replicas(self, *, force: bool = False) -> None: ...

    def unsharded_actor_view(
        self, actor: torch.nn.Module
    ) -> AbstractContextManager[None]: ...


def _snapshot_local_shards(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: (v.to_local() if isinstance(v, DTensor) else v).detach().to("cpu", copy=True)
        for k, v in module.state_dict().items()
    }


def _restore_local_shards(module: nn.Module, snap: Mapping[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, v in module.state_dict().items():
            dst = v.to_local() if isinstance(v, DTensor) else v
            dst.copy_(snap[k])


def _all_ranks_ok(
    ok: bool,
    group: dist.ProcessGroup | None,
    device: torch.device | str,
) -> bool:
    if group is None or not dist.is_available() or not dist.is_initialized():
        return ok
    flag = torch.tensor(
        1 if ok else 0,
        dtype=torch.int64,
        device=collective_device(group, device),
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _rollback_local_shards(
    snapshots: Sequence[tuple[nn.Module, Mapping[str, torch.Tensor]]],
    refresher: _ReplicaRefreshingSharding | None,
    group: dist.ProcessGroup | None,
    device: torch.device | str,
) -> None:
    restore_ok = True
    try:
        for module, snap in snapshots:
            _restore_local_shards(module, snap)
    except Exception:
        restore_ok = False
        logger.exception("failed to restore local shards during rollback")
    if _all_ranks_ok(restore_ok, group, device) and refresher is not None:
        try:
            refresher.refresh_replicas(force=True)
        except Exception:
            logger.exception("failed to refresh replicas during rollback")


class PostLearnObserver(Protocol):
    """Hook run around a PPO update, returning extra metrics to log."""

    def on_initial(self, ppo: Ppo) -> None: ...
    def before_learn(self, ppo: Ppo) -> None: ...
    def after_learn(self, ppo: Ppo) -> dict[str, Any]: ...


class Ppo:
    rollout_view: str = "grid"
    needs_grid_policy_mean: bool = False
    needs_grid_driver: bool = True

    def __init__(
        self,
        spec: EnvSpec,
        agent_cfg: dict[str, Any],
        scale: np.ndarray,
        num_envs: int,
        rank: int = 0,
        world_size: int = 1,
        device: str = "cpu",
        grad_all_reduce: str = "gloo",
    ) -> None:
        """RSL-RL's PPO as OnPolicyRunner builds it from `agent_cfg`, row-weighted over ranks: the
        config's algorithm when it is a RowWeightedPPO (e.g. KLPenaltyPPO), else RowWeightedPPO;
        `grad_all_reduce` (`radices`) sums its gradients over ranks. The config's
        ``timeout_bootstrap`` (absent: ``"current_state"``, as `default_config`), its ``fused_adam``
        (absent: true) and its sections ``std_schedule`` and ``warm_start`` are PPO's own (see the
        module's docstring)."""
        self.spec, self.scale, self.device = spec, scale, device
        self.world_size = world_size
        self.gamma = float(agent_cfg["algorithm"]["gamma"])
        cfg = copy.deepcopy(agent_cfg)
        self.timeout_bootstrap = timeout_bootstrap(
            cfg.pop("timeout_bootstrap", TimeoutBootstrap.CURRENT_STATE)
        )
        fused = cfg.pop("fused_adam", True)
        if not isinstance(fused, bool):
            raise ValueError(f"fused_adam must be true or false, got {fused!r}")
        cfg["algorithm"]["use_fused_adam"] = fused
        self.std_schedule = StdSchedule.parse(cfg.pop("std_schedule", None))
        self.warm_start = WarmStart.parse(cfg.pop("warm_start", None))
        self.iteration = 0
        self.start_iteration: int | None = None
        self.anchor: torch.nn.Module | None = None
        self.lr_target = 0.0
        self.observers: list[PostLearnObserver] = []
        self.normalized: dict[str, bool] = {
            name: bool(cfg[name].get("obs_normalization", False))
            for name in ("actor", "critic")
        }
        # The normalizers' outlier guard (update_normalization), beside obs_normalization: off at 0.
        self.outlier_sigma: dict[str, float] = {
            name: float(cfg[name].pop("obs_outlier_sigma", 0.0))
            for name in ("actor", "critic")
        }
        if any(not sigma >= 0.0 for sigma in self.outlier_sigma.values()):
            raise ValueError("obs_outlier_sigma must not be negative")
        algorithm = resolve_callable(cfg["algorithm"]["class_name"])
        if not (isinstance(algorithm, type) and issubclass(algorithm, RowWeightedPPO)):
            algorithm = RowWeightedPPO
        cfg["algorithm"]["class_name"] = algorithm
        cfg["multi_gpu"] = None
        if world_size > 1:
            cfg["multi_gpu"] = {"global_rank": rank, "world_size": world_size}
        example = self.groups(
            *(
                np.zeros((num_envs, sum(w for _, w in f)), np.float32)
                for f in (spec.observation, spec.critic)
            )
        )
        env = SimpleNamespace(num_envs=num_envs, num_actions=spec.action_dim)
        alg = RowWeightedPPO.construct_algorithm(example, env, cfg, device)
        assert isinstance(alg, RowWeightedPPO)
        if world_size > 1:
            alg.broadcast_parameters()
            if grad_all_reduce != "gloo":
                alg.radix_all_reduce = RadixAllReduce(radices(grad_all_reduce))
        alg.train_mode()
        self.alg = alg
        if (
            self.warm_start
            and self.warm_start.hooks_update
            and type(alg).update is not RowWeightedPPO.update
        ):
            raise ValueError(
                "warm_start's bc_iterations and kl_limit need RSL-RL's PPO update, and "
                f"{type(alg).__name__} has its own"
            )
        if self.warm_start:
            check(self.warm_start, alg)
        alg.validate_scale(self.scale)
        if self.std_schedule:
            self.std_schedule.attach(alg.actor.distribution)

    def check_overlap_update(self) -> None:
        """Ppo copies each window before updating, so updates can overlap collection."""

    def begin_iteration(self, iteration: int) -> None:
        """Sets the scheduled std (see StdSchedule) for the iteration's window and update."""
        self.iteration = iteration
        if self.std_schedule:
            self.std_schedule.apply(self.alg.actor.distribution, iteration)

    def groups(
        self, obs: np.ndarray, crit: np.ndarray, *, final: bool = False
    ) -> TensorDict:
        """RSL-RL's observation groups of rows of observations and critic rows, with non-finite
        values zeroed: the engine marks those decisions invalid. `final`: the rows are a window's
        final successors, the bootstrap's."""
        obs, crit = (
            np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) for x in (obs, crit)
        )
        actor = torch.as_tensor(obs)
        critic = torch.as_tensor(crit) if self.spec.critic else actor
        groups = TensorDict(
            {"actor": actor, "critic": critic}, batch_size=obs.shape[:-1]
        )
        return groups.to(self.device)

    def timeout_bootstrap_groups(
        self, grid: Grid, mask: np.ndarray
    ) -> TensorDict | None:
        """Observation groups for timeout bootstraps (`V(s_{t+1})`) at ``mask`` (``[T, N]``
        bool), or None for `V(s_t)` under ``timeout_bootstrap`` ``"current_state"``."""
        if self.timeout_bootstrap is TimeoutBootstrap.CURRENT_STATE:
            return None
        return self.groups(grid.gather_next(mask), grid.gather_next(mask, critic=True))

    def policy(self, path: str, explore: bool) -> Policy:
        std = export_actor(
            self.alg.actor,
            path,
            self.spec.observation,
            self.spec.action,
            self.scale,
            self.spec.observation_signatures,
        )
        return collector_policy(std, explore, path=path)

    def acting_policy(self) -> Policy | None:
        """The training windows' policy, `policy(path, explore=True)`'s, in memory without a
        file; None, so that the runner calls `policy`, when a subclass overrides `policy` or the
        actor writes its own network (export.PolicyNetwork). Call it between updates: the policy
        copies the actor's arrays, which on a CPU learner are its parameters."""
        if type(self).policy is not Ppo.policy:
            return None
        made = actor_policy(
            self.alg.actor,
            self.spec.observation,
            self.spec.action,
            self.scale,
            self.spec.observation_signatures,
        )
        if made is None:
            return None
        mlp, std = made
        return collector_policy(std, True, mlp=mlp)

    @staticmethod
    def validate_training_policy(policy: Policy) -> None:
        """Check the behavior policy before the runner starts collecting a PPO window."""
        if policy.bind is not None:
            raise ValueError(
                "PPO cannot validate an opaque Policy.bind hook; override "
                "validate_training_policy when using Policy.bind"
            )
        spec = policy.to_spec()
        if spec.teacher.episode_fraction != 0.0:
            raise ValueError("PPO does not support nonzero teacher_episode_fraction")
        if spec.teacher.expert_fraction != 0.0:
            raise ValueError("PPO does not support nonzero expert_fraction")
        if spec.exploration.tanh_scale or spec.exploration.tanh_offset:
            raise ValueError(
                "PPO does not support Collector pre-tanh noise (tanh_scale/tanh_offset)"
            )

    def add_observer(self, observer: PostLearnObserver) -> None:
        observer.on_initial(self)
        self.observers.append(observer)

    def _notify_initial(self) -> None:
        for observer in self.observers:
            observer.on_initial(self)

    def _after_fill_storage(self) -> None:
        """Optional hook run after ``fill_storage`` and before normalizer collectives."""

    def _prepare_learn(self, w: Window) -> None:
        self.alg.prepare_window(w, self.iteration)
        for observer in self.observers:
            observer.before_learn(self)

    def _finish_learn(self, metrics: dict[str, Any]) -> dict[str, Any]:
        for observer in self.observers:
            metrics.update(observer.after_learn(self))
        return metrics

    def learn(self, w: Window, warm: bool = True) -> dict[str, Any]:
        """One PPO update from a window, after the normalizers learn its next observations; with
        `warm` and a warm start (see warm_start.py), its steps at this process's first such update
        and the updates after it."""
        return self._learn_filtered(self.alg.learned_window(w), warm=warm)

    def _learn_filtered(self, w: Window, *, warm: bool) -> dict[str, Any]:
        """Update from the retained decisions after any learner-specific grid cuts."""
        self._prepare_learn(w)
        alg, grid = self.alg, w.grid
        assert grid is not None
        T, N = grid.steps, grid.envs
        invalid = grid.invalid | _grid_replay_mask(w, grid)
        obs = self.groups(grid.obs, grid.critic)
        actions = np.nan_to_num(
            grid.action / self.scale, nan=0.0, posinf=0.0, neginf=0.0
        )
        if alg.storage.num_transitions_per_env != T or alg.storage.num_envs != N:
            alg.storage = RolloutStorage(
                "rl", N, T, obs[0], [self.spec.action_dim], self.device
            )
        raw_taken = getattr(grid, "taken", None)
        taken = (
            raw_taken
            if isinstance(raw_taken, np.ndarray)
            else np.arange(T)[:, None] < grid.lengths
        )
        keep = taken & ~invalid
        alg.set_rows(int(keep.sum()))
        if alg.global_rows == 0:
            return self._finish_learn({})
        started: dict[str, float] = {}
        if warm and self.warm_start is not None and self.start_iteration is None:
            rows = self._tensor(np.flatnonzero(keep.reshape(-1)))
            self.anchor, started = start(self.warm_start, alg, obs.reshape(T * N)[rows])
            self.start_iteration = self.iteration
            self.lr_target = alg.learning_rate
        timings = shared()
        with torch.inference_mode(), timings.phase("fill_storage"):
            final = self.groups(grid.final_obs, grid.final_critic, final=True)
            dones_cut, cut_preds = cut_invalid_predecessors(grid.done, invalid, taken)
            time_limit_mask = (grid.outcome == TIME_LIMIT) & ~invalid & ~cut_preds
            next_obs = (
                self.timeout_bootstrap_groups(grid, time_limit_mask)
                if time_limit_mask.any()
                else None
            )
            rewards, dones = cut_streams(
                alg,
                final,
                grid.lengths,
                self._tensor(grid.reward),
                self._tensor(dones_cut),
                self.gamma,
            )
            collected = fill_storage(
                alg,
                obs,
                self._tensor(actions.astype(np.float32)),
                rewards,
                dones,
                self._tensor(
                    bootstrap_time_outs(
                        self.timeout_bootstrap,
                        grid,
                        invalid,
                        cut_preds,
                        time_limit_mask,
                    )
                ),
                self.gamma,
                next_obs=next_obs,
                use_next_obs=None
                if next_obs is None
                else self._tensor(time_limit_mask),
            )
            self._after_fill_storage()
            seen, critic_seen = normalizer_observations(
                alg,
                obs,
                final,
                next_obs=next_obs,
                lengths=grid.lengths,
                taken=taken,
                invalid=invalid,
                time_limit_mask=time_limit_mask,
                device=self.device,
            )
        with torch.inference_mode(), timings.phase("normalizers"):
            distributed = self.world_size > 1
            dp_group = alg.sharding.collective_group if alg.sharding else None
            outliers = {
                name: update_normalization(
                    model,
                    batch,
                    distributed,
                    self.outlier_sigma[name],
                    group=dp_group,
                )
                for name, model, batch in (
                    ("actor", alg.actor, seen),
                    ("critic", alg.critic, critic_seen),
                )
            }
            del seen, critic_seen
        with torch.inference_mode(), timings.phase("returns"):
            alg.compute_returns(final, None if keep.all() else self._tensor(keep))
        skipped, reduce_s, reduces = alg.skipped_steps, alg.reduce_s, alg.reduces
        update_started = time.perf_counter()
        hooked: dict[str, float] = {}
        with timings.phase("minibatches"):
            if (
                warm
                and self.warm_start is not None
                and self.start_iteration is not None
            ):
                losses, hooked = hooked_update(
                    self.warm_start,
                    alg,
                    self.anchor,
                    self.iteration - self.start_iteration,
                    self.lr_target,
                )
            else:
                losses = alg.update()
        update_s = time.perf_counter() - update_started
        metrics: dict[str, Any] = {
            **started,
            **hooked,
            **{f"Loss/{k}": v for k, v in losses.items()},
            "Perf/update_s": update_s,
            "Perf/allreduce_s": alg.reduce_s - reduce_s,
            "Perf/allreduces": float(alg.reduces - reduces),
            "Loss/skipped_steps": alg.skipped_steps - skipped,
            "Loss/learning_rate": alg.learning_rate,
            "Policy/mean_std": float(actor_std(alg.actor).mean()),
            **self._policy_stats(obs, actions, collected, taken & ~invalid),
            **{
                f"Train/obs_outliers/{k}": float(v)
                for k, v in outliers.items()
                if self.outlier_sigma[k] > 0.0
            },
        }
        return self._finish_learn(metrics)

    def _policy_stats(
        self,
        obs: TensorDict,
        actions: np.ndarray,
        collected: tuple[torch.Tensor, torch.Tensor],
        rows: np.ndarray,
    ) -> dict[str, float]:
        """This rank's window, over its taken valid decisions: the mean KL from the policy that
        collected it to the updated one, the share of sampled action values beyond +-1 (what
        clipActions 1 clips), and the mean magnitudes of the policy's mean and sampled actions."""
        if not rows.any():
            return {}
        alg = self.alg
        T, N = obs.batch_size
        with torch.inference_mode():
            alg.actor(obs.reshape(T * N), stochastic_output=True)
            updated = tuple(
                p.reshape(T, N, -1) for p in alg.actor.output_distribution_params
            )
            kl = alg.actor.get_kl_divergence(collected, updated)
        keep = self._tensor(rows)
        taken = np.abs(actions[rows])
        return {
            "Policy/approx_kl": float(kl.reshape(T, N, -1).sum(-1)[keep].mean()),
            "Policy/action_beyond_1": float((taken > 1.0).mean()),
            "Policy/mean_abs_mean": float(collected[0][keep].abs().mean()),
            "Policy/mean_abs_action": float(taken.mean()),
        }

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, device=self.device)

    def uses_collective_checkpoint(self) -> bool:
        """Whether ``state_dict()`` runs collectives across all ranks."""
        sharding = self.alg.sharding
        return (
            sharding is not None and bool(sharding.uses_collective_checkpoint())
        ) or self.alg.uses_collective_checkpoint() is True

    @contextmanager
    def _unsharded_actor_view(self) -> Iterator[None]:
        sharding = self.alg.sharding
        if isinstance(sharding, _ReplicaRefreshingSharding):
            with sharding.unsharded_actor_view(self.alg.actor):
                yield
            return
        yield

    def prepare_policy_export(self) -> None:
        """Collectively refresh sharded acting replicas on all ranks before export."""
        sharding = self.alg.sharding
        if isinstance(sharding, _ReplicaRefreshingSharding):
            sharding.refresh_replicas()

    def save_policy(self, stem: str) -> str:
        """Export the deterministic policy, unsharding actor replicas when sharded."""
        tmp = f"{stem}.superdex_policy.tmp"
        path = f"{stem}.superdex_policy"
        with self._unsharded_actor_view():
            self.policy(tmp, False)
        os.replace(tmp, path)
        return path

    def state_dict(self) -> dict[str, Any]:
        """RSL-RL's checkpoint layout, as ``OnPolicyRunner.save`` writes it; after a warm start, with
        its record (see warm_start.py)."""
        state = self.alg.save()
        if self.start_iteration is not None:
            state["warm_start"] = {
                "started_at": self.start_iteration,
                "lr_target": self.lr_target,
                "anchor": None if self.anchor is None else self.anchor.state_dict(),
            }
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        state = dict(state)
        record = state.pop("warm_start", None)
        check_obs_normalization(state, self.normalized, "the resumed checkpoint")
        self.alg.load(state, None, strict=True)
        sharding = self.alg.sharding
        if isinstance(sharding, _ReplicaRefreshingSharding):
            sharding.refresh_replicas(force=True)
        if (
            record is not None
            and self.warm_start is not None
            and not self.warm_start.every_resume
        ):
            self.start_iteration = int(record["started_at"])
            self.lr_target = float(record.get("lr_target", self.alg.learning_rate))
            if record["anchor"] is not None and self.warm_start.bc_iterations > 0:
                with self._unsharded_actor_view():
                    self.anchor = copy.deepcopy(self.alg.actor).eval()
                self.anchor.load_state_dict(record["anchor"])
                for p in self.anchor.parameters():
                    p.requires_grad_(False)
        self._notify_initial()

    def policy_contract(self) -> PolicyContract:
        actor = "empirical" if self.normalized["actor"] else "none"
        critic = "empirical" if self.normalized["critic"] else "none"
        transforms = tuple(f"scale:{float(s):.12g}" for s in self.scale.tolist())
        horizon = max((int(img.history) for img in self.spec.images), default=1)
        return policy_contract_from_env_spec(
            replace(self.spec, record=[]),
            window_size=horizon,
            obs_normalization=actor
            if actor == critic
            else f"actor:{actor},critic:{critic}",
            action_transforms=transforms,
            temporal_horizon=horizon,
        )

    def check_obs_normalization(
        self, state: Mapping[str, Any], source: str, *, actor_only: bool = False
    ) -> None:
        norm = {"actor": self.normalized["actor"]} if actor_only else self.normalized
        check_obs_normalization(state, norm, source)

    def _sync_group(self) -> dist.ProcessGroup | None:
        sharding = self.alg.sharding
        if sharding is not None and sharding.collective_group is not None:
            return sharding.collective_group
        if self.world_size > 1 and dist.is_initialized():
            return dist.group.WORLD
        return None

    def _snapshot_targets(
        self,
        targets: Sequence[nn.Module],
        group: dist.ProcessGroup | None,
    ) -> list[tuple[nn.Module, dict[str, torch.Tensor]]]:
        snapshots: list[tuple[nn.Module, dict[str, torch.Tensor]]] = []
        error: Exception | None = None
        try:
            snapshots = [(m, _snapshot_local_shards(m)) for m in targets]
        except Exception as exc:
            error = exc
        if not _all_ranks_ok(error is None, group, self.device):
            if error is not None:
                raise error
            raise RuntimeError("peer rank failed during checkpoint snapshot")
        return snapshots

    def _load_with_rollback(self, state: dict[str, Any], *, actor_only: bool) -> None:
        targets = (
            (self.alg._raw_actor,)
            if actor_only
            else (self.alg._raw_actor, self.alg._raw_critic)
        )
        group = self._sync_group()
        sharding = self.alg.sharding
        refresher = (
            sharding if isinstance(sharding, _ReplicaRefreshingSharding) else None
        )
        snapshots = self._snapshot_targets(targets, group)
        error: Exception | None = None
        try:
            # A sharding strategy's extra modules, not snapshotted, keep this run's weights.
            selected = {"actor": True, "critic": not actor_only, "extra": False}
            self.alg.load(state, selected, strict=True)
        except Exception as exc:
            error = exc
        if _all_ranks_ok(error is None, group, self.device):
            if refresher is None:
                return
            try:
                refresher.refresh_replicas(force=True)
            except Exception as exc:
                error = exc
            if _all_ranks_ok(error is None, group, self.device):
                return
        _rollback_local_shards(snapshots, refresher, group, self.device)
        if error is not None:
            raise error
        raise RuntimeError("peer rank failed during checkpoint load")

    def load_weights(self, state: dict[str, Any]) -> None:
        """A checkpoint's actor and critic, their normalizers included, with this run's optimizer:
        a fresh run from trained networks (the trainer's --init_weights)."""
        self.check_obs_normalization(state, "the --init_weights checkpoint")
        self._load_with_rollback(dict(state), actor_only=False)
        self._notify_initial()

    def load_actor_weights(self, state: dict[str, Any]) -> None:
        """Initialize the actor and its shared encoder without loading the critic head."""
        if "actor_state_dict" not in state:
            raise ValueError("actor_only checkpoint is missing 'actor_state_dict'")
        self.check_obs_normalization(
            state, "the --init_actor_only checkpoint", actor_only=True
        )
        self._load_with_rollback(
            {"actor_state_dict": state["actor_state_dict"]}, actor_only=True
        )
        self._notify_initial()


def collector_policy(
    std: list[float], explore: bool, path: str = "", mlp: MlpPolicy | None = None
) -> Policy:
    """The Collector's policy of an actor whose physical std is `std`: exploring adds that
    noise, or, for an empty `std` (a state-dependent std in the policy), samples the policy's."""
    return Policy(
        path, action_std=std if explore else [], sample=explore and not std, mlp=mlp
    )


def radices(grad_all_reduce: str) -> list[int] | None:
    """The radices of ``radix[:AxB...]``; none (the default for the world size) for ``radix``."""
    kind, _, spec = grad_all_reduce.partition(":")
    if kind != "radix":
        raise ValueError(f"unknown --grad_all_reduce {grad_all_reduce!r}")
    return [int(r) for r in spec.split("x")] if spec else None


def last_decisions(
    lengths: np.ndarray, steps: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """The (row, stream) of the last decision of each stream that ended before the window's last
    row."""
    short = np.flatnonzero((lengths > 0) & (lengths < steps))
    return (
        torch.as_tensor(lengths[short] - 1, device=device),
        torch.as_tensor(short, device=device),
    )


def cut_streams(
    alg: RowWeightedPPO,
    final: TensorDict,
    lengths: np.ndarray,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, N] `rewards` and `dones` with each stream that ended before the window's last row cut at
    its last decision: if its episode still runs, that decision bootstraps
    ``gamma * V(final successor)`` into its reward, and it ends, so the returns never look past
    it."""
    rows, cols = last_decisions(lengths, rewards.shape[0], rewards.device)
    if len(cols) == 0:
        return rewards, dones
    rewards, dones = rewards.clone(), dones.clone()
    running = ~dones[rows, cols]
    value = alg.critic(final).reshape(-1)[cols]
    rewards[rows, cols] += gamma * value * running
    dones[rows, cols] = True
    return rewards, dones


def bootstrap_time_outs(
    mode: TimeoutBootstrap,
    grid: Grid,
    invalid: np.ndarray,
    cut_preds: np.ndarray,
    time_limit_mask: np.ndarray,
) -> np.ndarray:
    """Decisions whose last reward bootstraps: under ``CURRENT_STATE``, RSL-RL/mjlab's
    `grid.time_out` (which includes terminal outcomes on the last allowed step) plus `cut_preds`;
    under ``NEXT_STATE``, only true ``TIME_LIMIT`` truncations plus `cut_preds`, so genuine
    terminal outcomes on ``max_steps`` do not bootstrap."""
    if mode is TimeoutBootstrap.NEXT_STATE:
        return time_limit_mask | cut_preds
    return (grid.time_out & ~invalid) | cut_preds


def critic_normalizer_obs(
    seen: TensorDict,
    next_obs: TensorDict | None,
    mask: np.ndarray,
    groups: Sequence[str],
) -> TensorDict:
    """`seen` plus the `mask` (`[K]` bool) genuine pre-reset successors from `next_obs` (`[K]`)
    for `groups` (the critic's observation groups): under ``timeout_bootstrap="next_state"``,
    mid-window time-limit cuts bootstrap from ``V(s_{t+1})`` while `seen` holds the next episode's
    reset state ``obs[t + 1]``. Returns `seen` unchanged when `next_obs` is None or `mask` is
    empty."""
    if next_obs is None or not mask.any():
        return seen
    device = seen.device if seen.device is not None else seen[groups[0]].device
    idx = (
        None
        if bool(mask.all())
        else torch.as_tensor(np.flatnonzero(mask), dtype=torch.long, device=device)
    )
    extra_rows = len(mask) if idx is None else len(idx)
    return TensorDict(
        {
            group: torch.cat(
                [
                    seen[group],
                    next_obs[group] if idx is None else next_obs[group][idx],
                ],
                dim=0,
            )
            for group in groups
        },
        batch_size=[seen.batch_size[0] + extra_rows],
        device=device,
    )


def _gather_next_group(
    src_obs: torch.Tensor,
    src_final: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    flat_idx: torch.Tensor | None,
) -> torch.Tensor:
    shifted = torch.cat([src_obs[1:], src_final.unsqueeze(0)], dim=0)
    shifted[rows, cols] = src_final[cols]
    flat = shifted.flatten(0, 1)
    return flat if flat_idx is None else flat[flat_idx]


def normalizer_observations(
    alg: RowWeightedPPO,
    obs: TensorDict,
    final: TensorDict,
    *,
    next_obs: TensorDict | None,
    lengths: np.ndarray,
    taken: np.ndarray,
    invalid: np.ndarray,
    time_limit_mask: np.ndarray,
    device: torch.device | str,
) -> tuple[TensorDict | None, TensorDict | None]:
    """Build next-observation batches only for groups read by enabled normalizers."""
    actor, critic = alg.actor, alg.critic
    keys = tuple(
        dict.fromkeys(
            g for m in (actor, critic) if m.obs_normalization for g in m.obs_groups
        )
    )
    if not keys:
        return None, None
    T, N = obs.batch_size
    next_invalid = np.zeros((T, N), bool)
    if T > 1:
        next_invalid[:-1] = invalid[1:]
    next_invalid[np.maximum(lengths - 1, 0), np.arange(N)] = False
    keep_mask = taken & ~invalid & ~next_invalid
    flat_idx = (
        None
        if bool(keep_mask.all())
        else torch.as_tensor(
            np.flatnonzero(keep_mask.reshape(-1)), dtype=torch.long, device=device
        )
    )
    rows, cols = last_decisions(lengths, T, device)
    seen_data = {
        key: _gather_next_group(obs[key], final[key], rows, cols, flat_idx)
        for key in keys
    }
    seen = TensorDict(
        seen_data, batch_size=[int(seen_data[keys[0]].shape[0])], device=device
    )
    actor_seen = seen if actor.obs_normalization else None
    if not critic.obs_normalization:
        return actor_seen, None
    mid_window_tl = taken & time_limit_mask & (np.arange(T)[:, None] + 1 < lengths)
    return actor_seen, critic_normalizer_obs(
        seen, next_obs, mid_window_tl[time_limit_mask], critic.obs_groups
    )


def _grid_replay_mask(w: Window, grid: Grid) -> np.ndarray:
    """Validate PPO drivers and return a ``[T, N]`` mask of ``DRIVER_REPLAY`` rows."""
    driver = w["driver"]
    if ((driver != DRIVER_POLICY) & (driver != DRIVER_REPLAY)).any():
        raise ValueError("PPO refuses expert or scripted decisions")
    if not (driver == DRIVER_REPLAY).any():
        return np.zeros((grid.steps, grid.envs), dtype=bool)
    if grid.driver is None:
        raise ValueError("PPO replay exclusion requires Grid.driver provenance")
    return grid.driver == DRIVER_REPLAY


def cut_invalid_predecessors(
    done: np.ndarray, invalid: np.ndarray, taken: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Marks invalid rows and any non-terminal valid row immediately preceding a taken invalid
    row as done so GAE never propagates an excluded row's value into its predecessor. Returns
    `(dones, cut_predecessors)` where `cut_predecessors` identifies those newly cut valid rows so
    callers can bootstrap them from `V(s_t)` without reading the invalid successor."""
    dones = done | invalid
    cut_preds = np.zeros_like(done, dtype=bool)
    if dones.shape[0] > 1:
        cut_preds[:-1] = ~done[:-1] & ~invalid[:-1] & taken[1:] & invalid[1:]
        dones[:-1] |= cut_preds[:-1]
    return dones, cut_preds


@superdex_profiler_scope("fill_storage")
def fill_storage(
    alg: RowWeightedPPO,
    obs: TensorDict,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    time_outs: torch.Tensor,
    gamma: float,
    next_obs: TensorDict | None = None,
    use_next_obs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adds a [T, N] window to RSL-RL's storage: values and log-probs of the recorded raw actions
    under the current actor and critic, and ``gamma * V(s_{t+1})`` bootstrapped into time-out
    rewards from each bootstrapped decision's genuine pre-reset successor `next_obs` (a 1D `[K]`
    TensorDict aligned with `time_outs & use_next_obs`, or `time_outs` when `use_next_obs` is
    omitted; falling back to `V(s_t)` otherwise). Returns the actor's [T, N, A] distribution
    parameters (mean, std) the log-probs come from."""
    T, N = obs.batch_size
    flat = obs.reshape(T * N)
    alg.actor(flat, stochastic_output=True)
    log_prob = alg.actor.get_output_log_prob(actions.reshape(T * N, -1)).reshape(T, N)
    mean, std = (p.reshape(T, N, -1) for p in alg.actor.output_distribution_params)
    values = alg.critic(flat).reshape(T, N, 1)
    if time_outs.any():
        if next_obs is not None:
            from_next = (
                time_outs if use_next_obs is None else (time_outs & use_next_obs)
            )
            from_curr = time_outs & ~from_next
            if from_next.any():
                timeout_mask = from_next.reshape(T * N)
                next_values = torch.zeros(
                    T * N, dtype=rewards.dtype, device=rewards.device
                )
                next_values[timeout_mask] = (
                    alg.critic(next_obs).reshape(-1).to(rewards.dtype)
                )
                rewards = rewards + gamma * next_values.reshape(T, N)
            if from_curr.any():
                rewards = rewards + gamma * values[..., 0] * from_curr
        else:
            rewards = rewards + gamma * values[..., 0] * time_outs
    for t in range(T):
        transition = RolloutStorage.Transition()
        transition.observations = obs[t]
        transition.actions = actions[t]
        transition.values = values[t]
        transition.actions_log_prob = log_prob[t]
        transition.distribution_params = (mean[t], std[t])
        transition.rewards = rewards[t]
        transition.dones = dones[t]
        alg.storage.add_transition(transition)
    return mean, std
