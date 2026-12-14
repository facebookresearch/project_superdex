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

"""CleanRL-style continuous-action SAC example on ``reach_fr3_2f85.superdex_lab``.

Run::

    buck2 run @fbcode//mode/opt \\
      //arvr/projects/superdex/superdex_lab/examples/integrations/examples:cleanrl_reach_sac \\
      -- --iterations 30 --num-envs 16 --steps-per-env 16 --workers 4

This is a self-contained CleanRL-style recipe: the squashed-Gaussian actor, twin Q
networks, on-device PyTorch replay ring buffer, entropy-alpha autotuning, and update
loop live directly in this script (unlike upstream CleanRL 1.2.0, which uses SB3's
replay buffer and per-step random warmup, this script demonstrates window-batched UTD
collection through ``RolloutSampler`` + ``CleanRlSacAdapter``).
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from examples.integrations.cleanrl import (
    CleanRlSacAdapter,
    DEFAULT_SAC_LOG_STD_MAX,
    DEFAULT_SAC_LOG_STD_MIN,
)
from examples.integrations.examples.cleanrl_reach_ppo import (
    DEFAULT_LAB,
    evaluate_reach_policy,
)
from examples.integrations.examples.common import (
    jsonl_writer,
    peak_rss_gb,
    RunningMeanStd,
)
from examples.integrations.labs import lab_path
from examples.integrations.sampler import RolloutSampler
from numpy.typing import NDArray
from torch import nn
from torch.distributions.normal import Normal

logger: logging.Logger = logging.getLogger(__name__)


class SacActor(nn.Module):
    """CleanRL-style squashed-Gaussian SAC actor."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        *,
        hidden_dims: tuple[int, ...] = (64, 64),
        action_scale: float = 1.0,
        action_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        layers: list[nn.Module] = []
        dim = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(dim, h))
            layers.append(nn.ReLU())
            dim = h
        self.trunk: nn.Sequential = nn.Sequential(*layers)
        self.fc_mean: nn.Linear = nn.Linear(dim, action_dim)
        self.fc_logstd: nn.Linear = nn.Linear(dim, action_dim)
        self.register_buffer(
            "action_scale", torch.full((action_dim,), float(action_scale))
        )
        self.register_buffer(
            "action_bias", torch.full((action_dim,), float(action_bias))
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        mean = self.fc_mean(h)
        log_std = torch.tanh(self.fc_logstd(h))
        log_std = DEFAULT_SAC_LOG_STD_MIN + 0.5 * (
            DEFAULT_SAC_LOG_STD_MAX - DEFAULT_SAC_LOG_STD_MIN
        ) * (log_std + 1.0)
        return mean, log_std

    def get_action(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self(x)
        normal = Normal(mean, log_std.exp(), validate_args=False)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t) - torch.log(
            self.action_scale * (1.0 - y_t.pow(2)) + 1e-6
        )
        log_prob = log_prob.sum(1, keepdim=True)
        mean_action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean_action


class SacQNet(nn.Module):
    """CleanRL-style soft Q-network."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = (64, 64),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dim = obs_dim + action_dim
        for h in hidden_dims:
            layers.append(nn.Linear(dim, h))
            layers.append(nn.ReLU())
            dim = h
        layers.append(nn.Linear(dim, 1))
        self.net: nn.Sequential = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=1))


class TorchReplayBuffer:
    """Preallocated on-device PyTorch ring buffer using on-device index sampling."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.capacity = capacity
        self.device = torch.device(device)
        self.obs: torch.Tensor = torch.zeros(
            (capacity, obs_dim), dtype=torch.float32, device=self.device
        )
        self.next_obs: torch.Tensor = torch.zeros(
            (capacity, obs_dim), dtype=torch.float32, device=self.device
        )
        self.actions: torch.Tensor = torch.zeros(
            (capacity, action_dim), dtype=torch.float32, device=self.device
        )
        self.rewards: torch.Tensor = torch.zeros(
            (capacity, 1), dtype=torch.float32, device=self.device
        )
        self.terminated: torch.Tensor = torch.zeros(
            (capacity, 1), dtype=torch.float32, device=self.device
        )
        self.pos: int = 0
        self.size: int = 0

    def add_batch(
        self,
        obs: NDArray[np.float32],
        next_obs: NDArray[np.float32],
        actions: NDArray[np.float32],
        rewards: NDArray[np.float32],
        terminated: NDArray[np.bool_],
    ) -> int:
        count = int(rewards.shape[0])
        if count == 0:
            return 0
        if count >= self.capacity:
            obs = obs[-self.capacity :]
            next_obs = next_obs[-self.capacity :]
            actions = actions[-self.capacity :]
            rewards = rewards[-self.capacity :]
            terminated = terminated[-self.capacity :]
            count = self.capacity

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rew_t = torch.as_tensor(
            rewards, dtype=torch.float32, device=self.device
        ).unsqueeze(1)
        term_t = torch.as_tensor(
            terminated, dtype=torch.float32, device=self.device
        ).unsqueeze(1)

        end = self.pos + count
        if end <= self.capacity:
            sl = slice(self.pos, end)
            self.obs[sl] = obs_t
            self.next_obs[sl] = next_obs_t
            self.actions[sl] = act_t
            self.rewards[sl] = rew_t
            self.terminated[sl] = term_t
        else:
            first = self.capacity - self.pos
            second = count - first
            self.obs[self.pos :] = obs_t[:first]
            self.next_obs[self.pos :] = next_obs_t[:first]
            self.actions[self.pos :] = act_t[:first]
            self.rewards[self.pos :] = rew_t[:first]
            self.terminated[self.pos :] = term_t[:first]
            self.obs[:second] = obs_t[first:]
            self.next_obs[:second] = next_obs_t[first:]
            self.actions[:second] = act_t[first:]
            self.rewards[:second] = rew_t[first:]
            self.terminated[:second] = term_t[first:]
        self.pos = (self.pos + count) % self.capacity
        self.size = min(self.size + count, self.capacity)
        return count

    def sample(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(
            0, self.size, (batch_size,), device=self.device, generator=generator
        )
        return (
            self.obs.index_select(0, idx),
            self.next_obs.index_select(0, idx),
            self.actions.index_select(0, idx),
            self.rewards.index_select(0, idx),
            self.terminated.index_select(0, idx),
        )


def sac_update(
    actor: SacActor,
    qf1: SacQNet,
    qf2: SacQNet,
    qf1_target: SacQNet,
    qf2_target: SacQNet,
    actor_optimizer: torch.optim.Optimizer,
    q_optimizer: torch.optim.Optimizer,
    replay: TorchReplayBuffer,
    *,
    batch_size: int,
    obs_norm: RunningMeanStd | None = None,
    generator: torch.Generator | None = None,
    gamma: float = 0.99,
    alpha: float = 0.2,
    log_alpha: torch.Tensor | None = None,
    alpha_optimizer: torch.optim.Optimizer | None = None,
    target_entropy: float | None = None,
    tau: float = 0.005,
    actor_updates: int = 1,
    target_param_pairs: tuple[
        tuple[list[torch.Tensor], list[torch.Tensor]],
        tuple[list[torch.Tensor], list[torch.Tensor]],
    ]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One SAC critic step + ``actor_updates`` actor/alpha steps; returns device scalars."""
    obs, next_obs, actions, rewards, terminated = replay.sample(
        batch_size, generator=generator
    )
    if obs_norm is not None:
        obs = obs_norm(obs)
        next_obs = obs_norm(next_obs)
    alpha_t = (
        log_alpha.detach().exp()
        if log_alpha is not None
        else torch.tensor(alpha, dtype=torch.float32, device=obs.device)
    )

    with torch.no_grad():
        next_actions, next_log_pi, _ = actor.get_action(next_obs)
        min_qf_next = (
            torch.min(
                qf1_target(next_obs, next_actions), qf2_target(next_obs, next_actions)
            )
            - alpha_t * next_log_pi
        )
        next_q_value = rewards + (1.0 - terminated) * gamma * min_qf_next

    qf_loss = F.mse_loss(qf1(obs, actions), next_q_value) + F.mse_loss(
        qf2(obs, actions), next_q_value
    )
    q_optimizer.zero_grad(set_to_none=True)
    qf_loss.backward()
    q_optimizer.step()

    actor_loss_t = qf_loss.new_zeros(())
    for _ in range(actor_updates):
        pi, log_pi, _ = actor.get_action(obs)
        min_qf_pi = torch.min(qf1(obs, pi), qf2(obs, pi))
        actor_loss = (alpha_t * log_pi - min_qf_pi).mean()
        actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_optimizer.step()
        actor_loss_t = actor_loss.detach()

        if log_alpha is not None and alpha_optimizer is not None:
            ent_target = (
                -float(actor.action_dim) if target_entropy is None else target_entropy
            )
            with torch.no_grad():
                _, log_pi_alpha, _ = actor.get_action(obs)
            alpha_loss = (-log_alpha.exp() * (log_pi_alpha + ent_target)).mean()
            alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            alpha_optimizer.step()
            alpha_t = log_alpha.detach().exp()

    with torch.no_grad():
        if target_param_pairs is not None:
            (qf1_t_params, qf1_params), (qf2_t_params, qf2_params) = target_param_pairs
        else:
            qf1_t_params, qf1_params = (
                list(qf1_target.parameters()),
                list(qf1.parameters()),
            )
            qf2_t_params, qf2_params = (
                list(qf2_target.parameters()),
                list(qf2.parameters()),
            )
        torch._foreach_lerp_(qf1_t_params, qf1_params, tau)
        torch._foreach_lerp_(qf2_t_params, qf2_params, tau)

    return qf_loss.detach(), actor_loss_t, alpha_t.reshape(())


def run_cleanrl_reach_sac(  # noqa: C901
    *,
    lab: str = DEFAULT_LAB,
    iterations: int = 20,
    num_envs: int = 16,
    steps_per_env: int = 16,
    workers: int = 4,
    hidden_dims: tuple[int, ...] = (64, 64),
    obs_norm: bool = False,
    replay_capacity: int = 100_000,
    learning_starts: int = 256,
    batch_size: int = 128,
    utd: float = 0.25,
    policy_frequency: int = 2,
    actor_lr: float = 3e-4,
    q_lr: float = 1e-3,
    gamma: float = 0.99,
    alpha: float = 0.2,
    autotune: bool = True,
    tau: float = 0.005,
    action_scale: float = 1.0,
    seed: int = 0,
    device: str = "cpu",
    eval_every: int = 10,
    eval_episodes: int = 8,
    log_jsonl: str | None = None,
) -> list[dict[str, float]]:
    """Train a CleanRL-style continuous SAC agent on Reach via ``RolloutSampler``."""
    resolved_lab = lab_path(lab)
    torch.manual_seed(seed)
    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    history: list[dict[str, float]] = []
    total_decisions = 0
    grad_steps = 0
    credit = 0.0

    with jsonl_writer(Path(log_jsonl) if log_jsonl else None) as write_row:
        with RolloutSampler(
            resolved_lab, num_streams=num_envs, workers=workers, seed=seed
        ) as sampler:
            obs_dim = sampler.spec.observation_dim
            act_dim = sampler.spec.action_dim

            normalizer: RunningMeanStd | None = (
                RunningMeanStd(obs_dim).to(dev) if obs_norm else None
            )
            actor = SacActor(
                obs_dim,
                act_dim,
                hidden_dims=hidden_dims,
                action_scale=action_scale,
            ).to(dev)
            qf1 = SacQNet(obs_dim, act_dim, hidden_dims=hidden_dims).to(dev)
            qf2 = SacQNet(obs_dim, act_dim, hidden_dims=hidden_dims).to(dev)
            qf1_target = copy.deepcopy(qf1)
            qf2_target = copy.deepcopy(qf2)
            actor_opt = torch.optim.Adam(actor.parameters(), lr=actor_lr)
            q_opt = torch.optim.Adam(
                list(qf1.parameters()) + list(qf2.parameters()), lr=q_lr
            )
            log_alpha = (
                torch.zeros(1, requires_grad=True, device=dev) if autotune else None
            )
            alpha_opt = (
                torch.optim.Adam([log_alpha], lr=q_lr)
                if log_alpha is not None
                else None
            )
            replay = TorchReplayBuffer(replay_capacity, obs_dim, act_dim, device=dev)
            adapter = CleanRlSacAdapter(sampler.spec)

            for iteration in range(1, iterations + 1):
                iter_t0 = time.perf_counter()
                t0 = time.perf_counter()
                obs_mean = normalizer.export_mean if normalizer is not None else None
                obs_std = normalizer.export_std if normalizer is not None else None
                obs_clip = normalizer.export_clip if normalizer is not None else None
                policy = adapter.freeze_actor(
                    actor.trunk,
                    actor.fc_mean,
                    actor.fc_logstd,
                    obs_mean=obs_mean,
                    obs_std=obs_std,
                    obs_clip=obs_clip,
                    action_scale=actor.action_scale,
                    action_bias=actor.action_bias,
                    explore=True,
                    version=iteration,
                )
                batch = sampler.sample(policy, steps_per_stream=steps_per_env)
                collect_s = time.perf_counter() - t0

                t_learn = time.perf_counter()
                tr = adapter.batch_to_transitions(batch)
                added = replay.add_batch(
                    tr.obs, tr.next_obs, tr.action, tr.reward, tr.terminated
                )
                if normalizer is not None and added > 0:
                    normalizer.update(
                        torch.as_tensor(tr.obs, dtype=torch.float32, device=dev)
                    )
                total_decisions += batch.decisions

                last_qf = torch.zeros((), device=dev)
                last_pi = torch.zeros((), device=dev)
                last_alpha = (
                    log_alpha.detach().exp().reshape(())
                    if log_alpha is not None
                    else torch.tensor(alpha, dtype=torch.float32, device=dev)
                )
                target_param_pairs = (
                    (list(qf1_target.parameters()), list(qf1.parameters())),
                    (list(qf2_target.parameters()), list(qf2.parameters())),
                )
                updates_this_iter = 0
                if replay.size >= max(learning_starts, batch_size):
                    credit += utd * added
                    num_updates = int(credit)
                    credit -= num_updates
                    for _ in range(num_updates):
                        grad_steps += 1
                        trigger_actor = grad_steps % policy_frequency == 0
                        qf_t, pi_t, a_t = sac_update(
                            actor,
                            qf1,
                            qf2,
                            qf1_target,
                            qf2_target,
                            actor_opt,
                            q_opt,
                            replay,
                            batch_size=batch_size,
                            obs_norm=normalizer,
                            generator=gen,
                            gamma=gamma,
                            alpha=alpha,
                            log_alpha=log_alpha,
                            alpha_optimizer=alpha_opt,
                            tau=tau,
                            actor_updates=policy_frequency if trigger_actor else 0,
                            target_param_pairs=target_param_pairs,
                        )
                        last_qf = qf_t
                        last_alpha = a_t
                        if trigger_actor:
                            last_pi = pi_t
                        updates_this_iter += 1
                qf_loss, actor_loss, cur_alpha = (
                    torch.stack([last_qf, last_pi, last_alpha]).cpu().tolist()
                )
                # Stop learn timer after host readback so GPU work is included.
                learn_s = time.perf_counter() - t_learn

                eval_metrics: dict[str, float] = {}
                eval_s = 0.0
                if eval_every > 0 and (
                    iteration % eval_every == 0 or iteration == iterations
                ):
                    t_eval = time.perf_counter()
                    eval_mean = (
                        normalizer.export_mean if normalizer is not None else None
                    )
                    eval_std = normalizer.export_std if normalizer is not None else None
                    eval_clip = (
                        normalizer.export_clip if normalizer is not None else None
                    )
                    eval_policy = adapter.freeze_actor(
                        actor.trunk,
                        actor.fc_mean,
                        actor.fc_logstd,
                        obs_mean=eval_mean,
                        obs_std=eval_std,
                        obs_clip=eval_clip,
                        action_scale=actor.action_scale,
                        action_bias=actor.action_bias,
                        explore=False,
                        version=iteration,
                    )
                    eval_metrics = evaluate_reach_policy(
                        sampler, eval_policy, eval_episodes
                    )
                    eval_s = time.perf_counter() - t_eval

                iter_s = time.perf_counter() - iter_t0
                row: dict[str, float] = {
                    "iteration": float(iteration),
                    "total_decisions": float(total_decisions),
                    "replay_size": float(replay.size),
                    "grad_steps": float(grad_steps),
                    "updates_this_iter": float(updates_this_iter),
                    "iter_s": iter_s,
                    "iter_dec_per_s": batch.decisions / max(iter_s, 1e-9),
                    "collect_s": collect_s,
                    "learn_s": learn_s,
                    "eval_s": eval_s,
                    "collect_dec_per_s": batch.decisions / max(collect_s, 1e-9),
                    "max_rss_gb": peak_rss_gb(),
                    "qf_loss": float(qf_loss),
                    "actor_loss": float(actor_loss),
                    "alpha": float(cur_alpha),
                    **eval_metrics,
                }
                history.append(row)
                write_row(row)
                eval_str = (
                    f" | eval_ret={row['eval/mean_return']:.2f}"
                    f" succ={row['eval/success_rate']:.2%}"
                    if "eval/mean_return" in row
                    else ""
                )
                logger.info(
                    "CleanRL-style SAC iter=%d/%d dec=%d replay=%d grad=%d | %.0f iter_dec/s | qf=%.4f pi=%.4f%s",
                    iteration,
                    iterations,
                    total_decisions,
                    replay.size,
                    grad_steps,
                    row["iter_dec_per_s"],
                    row["qf_loss"],
                    row["actor_loss"],
                    eval_str,
                )
    return history


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CleanRL-style continuous-action SAC on SuperDex Reach via RolloutSampler."
    )
    parser.add_argument(
        "--lab",
        type=str,
        default=DEFAULT_LAB,
        help="Registered lab short name (e.g. reach_fr3_2f85) or .superdex_lab path.",
    )
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps-per-env", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hidden-dims", type=str, default="64,64")
    parser.add_argument(
        "--obs-norm",
        action="store_true",
        help="Enable online running observation normalization (exported into native MlpPolicy).",
    )
    parser.add_argument("--replay-capacity", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--utd", type=float, default=0.25)
    parser.add_argument("--policy-frequency", type=int, default=2)
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--q-lr", type=float, default=1e-3)
    parser.add_argument("--action-scale", type=float, default=1.0)
    parser.add_argument(
        "--no-autotune",
        action="store_true",
        help="Disable SAC entropy alpha autotuning and use a fixed alpha=0.2.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--log-jsonl", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parse_args(argv)
    hidden_dims = tuple(int(x) for x in args.hidden_dims.split(",") if x.strip())
    run_cleanrl_reach_sac(
        lab=args.lab,
        iterations=args.iterations,
        num_envs=args.num_envs,
        steps_per_env=args.steps_per_env,
        workers=args.workers,
        hidden_dims=hidden_dims,
        obs_norm=args.obs_norm,
        replay_capacity=args.replay_capacity,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        utd=args.utd,
        policy_frequency=args.policy_frequency,
        actor_lr=args.actor_lr,
        q_lr=args.q_lr,
        action_scale=args.action_scale,
        autotune=not args.no_autotune,
        seed=args.seed,
        device=args.device,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        log_jsonl=args.log_jsonl,
    )
