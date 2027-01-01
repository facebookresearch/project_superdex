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

# The optimizer step in _learn_dagger is adapted from PPO.update in RSL-RL
# (https://github.com/leggedrobotics/rsl_rl, rsl-rl-lib 5.4.2, rsl_rl/algorithms/ppo.py), licensed
# under the BSD 3-Clause License (superdex_learning/thirdparty_licenses/rsl_rl/LICENSE).
# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION. All rights reserved.
# Modified by Meta Platforms, Inc. and affiliates.

"""DAgger into PPO: one RSL-RL actor-critic, the PPO learn file's, through three phases.

- DAgger, iterations [0, dagger_iterations): windows mix the student and the teacher (a scripted
  policy file the lab's runtime loads, driving a share `beta` of the decisions). The actor's mean
  learns the teacher's labels, and with `experts` given its state-dependent std learns, per action,
  the larger of the experts' stds in that state; the critic learns the windows' returns (RSL-RL's
  GAE targets, its value loss) at the same time.
- Critic warm-up, the next `critic_warmup` iterations: PPO on the student's own windows with the
  actor frozen (its parameters and normalizer stay as DAgger left them), so the critic settles on
  the student's returns before the actor moves.
- PPO from then on: RSL-RL's PPO (ppo.Ppo), unchanged, from the distilled actor and its std.

A runner config's ``warm_start`` (ppo/warm_start.py) takes its steps at the hand-off, the first PPO
update, or at the first PPO update after a resume; the critic warm-up's updates are not its
(``Ppo.learn(w, warm=False)``). The PPO is `ppo_class`'s: a trainer's own Ppo subclass (the
trainer's ``Training.ppo``) runs the critic warm-up's and the PPO phase's updates.

The phase follows the iteration (Runner.collect calls begin_iteration), so a resumed run picks its
phase up from the checkpoint's iteration; checkpoints keep RSL-RL's layout.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np
import torch
from rsl_rl.storage import RolloutStorage
from superdex.lab import DRIVER_EXPERT, NONFINITE, TIME_LIMIT
from superdex.lab.artifacts.export_mlp import validate_obs_clip
from superdex.learning.common.distributed import update_normalization
from superdex.learning.common.policy_contract import PolicyContract
from superdex.learning.common.records import Window
from superdex.learning.common.run import EnvSpec, Policy, TeacherSpec
from superdex.learning.lab_files import find_up
from superdex.learning.ppo.ppo import (
    bootstrap_time_outs,
    cut_invalid_predecessors,
    cut_streams,
    fill_storage,
    normalizer_observations,
    Ppo,
)
from torch import nn


@dataclass
class DaggerPpoConfig:
    """`teacher_policy`: the scripted teacher's policy file; `experts`: the .superdex_policy files
    whose std heads set the student's std targets (empty: the std head learns nothing in DAgger);
    both are file paths, found as find_up finds them (`local_files`), so a teacher that names its
    experts by file name keeps them beside it. A trainer may pass DaggerPpo other `files`, e.g.
    one that also fetches them from remote storage; `beta`: the teacher's share of the decisions
    in DAgger; `bc_epochs` and `bc_mini_batches`: the DAgger update's passes over a window;
    `std_loss_coef`: the std target's weight against the mean's (both squared errors in the actor's
    action units)."""

    teacher_policy: str
    experts: list[str] = field(default_factory=list)
    dagger_iterations: int = 1000
    critic_warmup: int = 50
    beta: float = 0.5
    bc_epochs: int = 4
    bc_mini_batches: int = 32
    std_loss_coef: float = 1.0

    def __post_init__(self) -> None:
        if not self.teacher_policy:
            raise ValueError("dagger_ppo needs a teacher_policy")
        if not 0 <= self.beta <= 1:
            raise ValueError("dagger_ppo's beta is in [0, 1]")
        if min(self.dagger_iterations, self.critic_warmup) < 0:
            raise ValueError("dagger_ppo's phase lengths are not negative")
        if self.bc_epochs < 1 or self.bc_mini_batches < 1 or self.std_loss_coef < 0:
            raise ValueError("dagger_ppo's update settings are invalid")


_ACTIVATIONS = {
    "identity": lambda x: x,
    "elu": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))),
    "relu": lambda x: np.maximum(x, 0),
    "tanh": np.tanh,
    # x * sigmoid(x), with the sigmoid as 0.5 * (1 + tanh(x / 2)) so no exp overflows.
    "silu": lambda x: 0.5 * x * (1.0 + np.tanh(0.5 * x)),
}


class ExpertStd:
    """A .superdex_policy file's state-dependent std (its `std`, a clamped second half of the last
    layer's outputs), in physical action units, on rows of an env's observation. Each input names
    an env observation of its width and signature (`signatures`, EnvSpec.observation_signatures;
    absent: none), so an expert trained under other feature options is refused."""

    def __init__(
        self,
        path: str,
        observation: Sequence[tuple[str, int]],
        signatures: Sequence[str] = (),
    ) -> None:
        with open(path, encoding="utf-8") as f:
            policy = json.load(f)
        std = policy.get("std")
        if not std or std.get("kind") != "clampedStd":
            raise ValueError(f"{path} carries no clamped state-dependent std")
        self.low, self.high = float(std["min"]), float(std["max"])
        offsets, offset = {}, 0
        for i, (name, width) in enumerate(observation):
            signature = signatures[i] if i < len(signatures) else ""
            offsets[name] = (offset, int(width), signature)
            offset += int(width)
        self.columns = []
        for feature in policy["inputs"]:
            name, width = feature["name"], int(feature["width"])
            if offsets.get(name, (0, -1, ""))[1] != width:
                raise ValueError(
                    f"{path}: the env has no observation {name} of width {width}"
                )
            env, own = offsets[name][2], feature.get("signature", "")
            if env != own:
                raise ValueError(
                    f"{path}: observation {name} reads {own or 'the default options'} in the "
                    f"policy but {env or 'the default options'} in the env"
                )
            start = offsets[name][0]
            self.columns.extend(range(start, start + width))
        norm = policy.get("obsNorm") or {}
        if ("mean" in norm) != ("std" in norm):
            raise ValueError(f"{path}: obsNorm must specify both mean and std together")
        self.mean = np.asarray(norm["mean"], np.float64) if "mean" in norm else None
        self.scale = np.asarray(norm["std"], np.float64) if "std" in norm else None
        if "clip" in norm:
            raw_clip = norm["clip"]
            if raw_clip is None:
                raise ValueError(
                    f"{path}: obsNorm.clip must be a finite non-negative number, got None"
                )
            try:
                validated_clip = validate_obs_clip(raw_clip)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            self.clip = 0.0 if validated_clip is None else validated_clip
        else:
            self.clip = 0.0
        self.layers = [
            (
                np.asarray(layer["weight"], np.float64),
                np.asarray(layer["bias"], np.float64),
                _ACTIVATIONS[layer.get("activation", "identity")],
            )
            for layer in policy["layers"]
        ]
        self.actions = int(sum(o["width"] for o in policy["outputs"]))
        self.action_scale = np.asarray(
            policy.get("action", {}).get("scale", np.ones(self.actions)), np.float64
        )

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = obs[..., self.columns].astype(np.float64)
        if self.mean is not None and self.scale is not None:
            x = (x - self.mean) / self.scale
        if self.clip > 0.0:
            x = np.clip(x, -self.clip, self.clip)
        for weight, bias, activation in self.layers:
            x = activation(x @ weight.T + bias)
        std = np.clip(x[..., self.actions : 2 * self.actions], self.low, self.high)
        return std * np.abs(self.action_scale)


def teacher_experts(teacher: str) -> list[str]:
    """The real paths of the experts a teacher's JSON names (``params.experts``; an empty entry is
    no expert), as the runtime's scripted policies resolve them: an absolute path as it is, a
    relative one under the teacher's directory."""
    with open(teacher, encoding="utf-8") as f:
        spec = json.load(f)
    params = spec.get("params") if isinstance(spec, dict) else None
    named = params.get("experts", []) if isinstance(params, dict) else []
    directory = os.path.dirname(teacher)
    return [os.path.realpath(os.path.join(directory, p)) for p in named if p]


def local_files(paths: Sequence[str]) -> list[str]:
    """The experts' and the teacher's paths (the teacher last), each found as find_up finds it (as
    given if it exists, else under the nearest ancestor of the working directory that has it).
    When the teacher names experts (`teacher_experts`), each of them must exist and each expert
    given here, whose std head sets a std target, must be one of them."""
    *experts, teacher = [find_up(path) for path in paths]
    named = teacher_experts(teacher)
    missing = [p for p in named if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{teacher} names experts that do not exist: {missing}")
    stray = [p for p in experts if named and os.path.realpath(p) not in named]
    if stray:
        raise ValueError(
            f"dagger_ppo's experts must be ones its teacher {teacher} names: {stray}"
        )
    return [*experts, teacher]


def fill_missing_grads(alg: Any) -> None:
    """Gives every trainable actor and critic parameter without a gradient a zero one, so that every
    rank reduces the same gradients (RSL-RL's reduce_parameters concatenates those it finds) when a
    rank's mini-batch had no rows for the actor's or the critic's loss."""
    for model in (alg.actor, alg.critic):
        for p in model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)


class DaggerPpo:
    rollout_view: str = "grid"

    def __init__(
        self,
        spec: EnvSpec,
        cfg: DaggerPpoConfig,
        agent_cfg: dict[str, Any],
        scale: np.ndarray,
        num_envs: int,
        rank: int = 0,
        world_size: int = 1,
        device: str = "cpu",
        ppo_class: type[Ppo] = Ppo,
        files: Callable[[Sequence[str]], list[str]] = local_files,
    ) -> None:
        """`ppo_class`: the PPO of the PPO phase and the critic warm-up (a trainer's own Ppo
        subclass); `files`: the experts' and the teacher's local paths, in that order, from the
        config's (see DaggerPpoConfig)."""
        self.cfg, self.spec, self.scale = cfg, spec, np.asarray(scale, np.float64)
        self.ppo = ppo_class(spec, agent_cfg, scale, num_envs, rank, world_size, device)
        self.world_size = world_size
        paths = files([*cfg.experts, cfg.teacher_policy])
        self.teacher = paths[-1]
        self.experts = [
            ExpertStd(p, spec.observation, spec.observation_signatures)
            for p in paths[:-1]
        ]
        self.iteration = 0

    @property
    def alg(self) -> Any:
        return self.ppo.alg

    @property
    def needs_grid_driver(self) -> bool:
        return bool(getattr(self.ppo, "needs_grid_driver", False))

    def phase(self, iteration: int | None = None) -> str:
        i = self.iteration if iteration is None else iteration
        if i < self.cfg.dagger_iterations:
            return "dagger"
        if i < self.cfg.dagger_iterations + self.cfg.critic_warmup:
            return "critic_warmup"
        return "ppo"

    def begin_iteration(self, iteration: int) -> None:
        self.iteration = iteration
        self.ppo.begin_iteration(iteration)

    def _validate_student(self, policy: Policy) -> None:
        validate = getattr(self.ppo, "validate_training_policy", None)
        if validate is not None:
            validate(policy)
        else:
            Ppo.validate_training_policy(policy)

    def validate_training_policy(self, policy: Policy) -> None:
        """Delegate policy validation to the wrapped PPO, allowing DAgger teacher mixing."""
        if self.phase() != "dagger":
            self._validate_student(policy)
            return
        if policy.bind is not None:
            raise ValueError(
                "DaggerPpo cannot validate a Policy that uses a custom bind hook"
            )
        spec = policy.to_spec()
        if spec.teacher.episode_fraction != 0.0:
            raise ValueError(
                "DaggerPpo does not support nonzero teacher episode_fraction"
            )
        if (
            spec.teacher.policy_path != self.teacher
            or spec.teacher.expert_fraction != self.cfg.beta
        ):
            raise ValueError(
                "DaggerPpo teacher settings conflict with configured DAgger mixing"
            )
        self._validate_student(
            Policy(spec=replace(spec, teacher=TeacherSpec()), prepare=policy.prepare)
        )

    def policy(self, path: str, explore: bool) -> Policy:
        student = self.ppo.policy(path, explore)
        if not explore or self.phase() != "dagger":
            return student
        if student.bind is not None:
            raise ValueError(
                "DaggerPpo cannot wrap a student Policy that uses a custom bind hook"
            )
        student_spec = student.to_spec()
        if (
            student_spec.teacher.policy_path
            or student_spec.teacher.expert_fraction != 0.0
            or student_spec.teacher.episode_fraction != 0.0
        ):
            raise ValueError(
                "DaggerPpo cannot wrap a student Policy that already sets teacher mixing"
            )
        return Policy(
            spec=replace(
                student_spec,
                teacher=TeacherSpec(
                    policy_path=self.teacher,
                    expert_fraction=self.cfg.beta,
                ),
            ),
            prepare=student.prepare,
        )

    def learn(self, w: Window) -> dict[str, Any]:
        phase = self.phase()
        if phase == "dagger":
            metrics = self._learn_dagger(w)
        elif phase == "critic_warmup":
            metrics = self._learn_critic_only(w)
        else:
            metrics = self.ppo.learn(w)
        return {
            **metrics,
            "DaggerPpo/phase": float(("dagger", "critic_warmup", "ppo").index(phase)),
        }

    def _learn_critic_only(self, w: Window) -> dict[str, float]:
        """PPO's update with the actor frozen: no gradient reaches its parameters (Adam leaves
        them and its own state alone) and its normalizer keeps DAgger's statistics."""
        actor = self.alg.actor
        params = list(actor.parameters())
        buffers = {k: v.detach().clone() for k, v in actor.state_dict().items()}
        flags = [p.requires_grad for p in params]
        for p in params:
            p.requires_grad_(False)
        try:
            metrics = self.ppo.learn(w, warm=False)
        finally:
            for p, flag in zip(params, flags):
                p.requires_grad_(flag)
            actor.load_state_dict(buffers)
        return metrics

    def _labels(self, w: Window) -> tuple[np.ndarray, np.ndarray]:
        """The teacher's labels on the window's [T, N] grid, in the actor's action units, and where
        a label is (valid decisions of finite episodes)."""
        grid = w.grid
        assert grid is not None
        T, N = grid.steps, grid.envs
        labels = np.zeros((T, N, self.spec.action_dim), np.float32)
        labeled = np.zeros((T, N), bool)
        if "act.expert" not in w.arrays:
            raise ValueError("dagger_ppo's DAgger windows carry no teacher labels")
        where = {(p.episode, p.t0): (p.stream, p.start) for p in grid.pieces}
        keep = w["valid.transition"] & (w.outcome != NONFINITE)
        expert = np.asarray(w["act.expert"], np.float64) / self.scale
        episodes, t0s = w["episode.id"], w.t0
        for i in np.flatnonzero(keep):
            e = w.step_episode[i]
            stream, start = where[(int(episodes[e]), int(t0s[e]))]
            row = start + int(w.step_index[i])
            if row < T:
                labels[row, stream] = expert[i]
                labeled[row, stream] = True
        return labels, labeled & ~grid.invalid & (np.arange(T)[:, None] < grid.lengths)

    @staticmethod
    def _teacher_share(w: Window) -> float:
        return float((w["driver"] == DRIVER_EXPERT).mean())

    def _learn_dagger(self, w: Window) -> dict[str, Any]:
        """The actor learns the teacher's mean (and the experts' larger std), the critic the
        window's returns: one optimizer step per mini-batch over `bc_epochs` passes."""
        ppo, alg = self.ppo, self.alg
        w = alg.learned_window(w)
        grid = w.grid
        assert grid is not None
        for observer in ppo.observers:
            observer.before_learn(ppo)
        T, N = grid.steps, grid.envs
        labels, labeled = self._labels(w)
        obs = ppo.groups(grid.obs, grid.critic)
        actions = np.nan_to_num(
            grid.action / self.scale, nan=0.0, posinf=0.0, neginf=0.0
        )
        invalid = grid.invalid
        taken = grid.taken
        if alg.storage.num_transitions_per_env != T or alg.storage.num_envs != N:
            alg.storage = RolloutStorage(
                "rl", N, T, obs[0], [self.spec.action_dim], ppo.device
            )
        with torch.inference_mode():
            final = ppo.groups(grid.final_obs, grid.final_critic, final=True)
            dones_cut, cut_preds = cut_invalid_predecessors(grid.done, invalid, taken)
            time_limit_mask = (grid.outcome == TIME_LIMIT) & ~invalid & ~cut_preds
            next_obs = (
                ppo.timeout_bootstrap_groups(grid, time_limit_mask)
                if time_limit_mask.any()
                else None
            )
            rewards, dones = cut_streams(
                alg,
                final,
                grid.lengths,
                ppo._tensor(grid.reward),
                ppo._tensor(dones_cut),
                ppo.gamma,
            )
            fill_storage(
                alg,
                obs,
                ppo._tensor(actions.astype(np.float32)),
                rewards,
                dones,
                ppo._tensor(
                    bootstrap_time_outs(
                        ppo.timeout_bootstrap, grid, invalid, cut_preds, time_limit_mask
                    )
                ),
                ppo.gamma,
                next_obs=next_obs,
                use_next_obs=None if next_obs is None else ppo._tensor(time_limit_mask),
            )
            seen, critic_seen = normalizer_observations(
                alg,
                obs,
                final,
                next_obs=next_obs,
                lengths=grid.lengths,
                taken=taken,
                invalid=invalid,
                time_limit_mask=time_limit_mask,
                device=ppo.device,
            )
            update_normalization(alg.actor, seen, self.world_size > 1)
            update_normalization(alg.critic, critic_seen, self.world_size > 1)
            del seen, critic_seen
            alg.set_rows(int((taken & ~invalid).sum()))
            alg.compute_returns(final)
            returns = alg.storage.returns.reshape(T * N).clone()
        std_targets = None
        if self.experts:
            physical = np.maximum.reduce([e(grid.obs) for e in self.experts])
            std_targets = torch.as_tensor(
                (physical / np.abs(self.scale)).reshape(T * N, -1),
                dtype=torch.float32,
                device=ppo.device,
            )
        flat = obs.reshape(T * N)
        target = torch.as_tensor(labels.reshape(T * N, -1), device=ppo.device)
        rows_bc = torch.as_tensor(
            np.flatnonzero(labeled.reshape(-1)), device=ppo.device
        )
        rows_value = torch.as_tensor(
            np.flatnonzero((taken & ~invalid).reshape(-1)), device=ppo.device
        )
        totals = {"mean": 0.0, "std": 0.0, "value": 0.0}
        steps = 0
        generator = torch.Generator().manual_seed(self.iteration)
        for _ in range(self.cfg.bc_epochs):
            bc = rows_bc[torch.randperm(len(rows_bc), generator=generator)]
            value = rows_value[torch.randperm(len(rows_value), generator=generator)]
            for b, v in zip(
                bc.tensor_split(self.cfg.bc_mini_batches),
                value.tensor_split(self.cfg.bc_mini_batches),
            ):
                loss = torch.zeros((), device=ppo.device)
                if len(b):
                    alg.actor(flat[b], stochastic_output=True)
                    mean, std = alg.actor.output_distribution_params
                    mean_loss = (mean - target[b]).pow(2).mean()
                    loss = loss + mean_loss
                    totals["mean"] += float(mean_loss.detach())
                    if std_targets is not None:
                        std_loss = (std - std_targets[b]).pow(2).mean()
                        loss = loss + self.cfg.std_loss_coef * std_loss
                        totals["std"] += float(std_loss.detach())
                if len(v):
                    values = alg.critic(flat[v]).reshape(-1)
                    value_loss = (returns[v] - values).pow(2).mean()
                    loss = loss + alg.value_loss_coef * value_loss
                    totals["value"] += float(value_loss.detach())
                alg.optimizer.zero_grad()
                if loss.requires_grad:
                    loss.backward()
                fill_missing_grads(alg)
                if alg.is_multi_gpu:
                    alg.reduce_parameters()
                nn.utils.clip_grad_norm_(alg.actor.parameters(), alg.max_grad_norm)
                nn.utils.clip_grad_norm_(alg.critic.parameters(), alg.max_grad_norm)
                alg.optimizer.step()
                steps += 1
        alg.storage.clear()
        metrics: dict[str, Any] = {
            "Loss/bc_mean": totals["mean"] / max(steps, 1),
            "Loss/bc_std": totals["std"] / max(steps, 1),
            "Loss/value": totals["value"] / max(steps, 1),
            "DaggerPpo/teacher_share": self._teacher_share(w),
            "DaggerPpo/labeled": float(labeled.sum()),
        }
        return ppo._finish_learn(metrics)

    def policy_contract(self) -> PolicyContract:
        return self.ppo.policy_contract()

    def check_obs_normalization(
        self, state: Mapping[str, Any], source: str, *, actor_only: bool = False
    ) -> None:
        self.ppo.check_obs_normalization(state, source, actor_only=actor_only)

    def state_dict(self) -> dict[str, Any]:
        return self.ppo.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.ppo.load_state_dict(state)
