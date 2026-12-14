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

"""CleanRL-style continuous-action PPO example on ``reach_fr3_2f85.superdex_lab``.

Run::

    buck2 run @fbcode//mode/opt \\
      //arvr/projects/superdex/superdex_lab/examples/integrations/examples:cleanrl_reach_ppo \\
      -- --iterations 30 --num-envs 32 --workers 8

This is a self-contained CleanRL-style recipe: the actor-critic network, GAE, clipped
PPO update, and optimizer live directly in this script (unlike upstream CleanRL 1.2.0,
this script omits Gymnasium ``VecNormalize`` wrappers and uses ``RolloutSampler`` +
``CleanRlPpoAdapter`` for native C++ inference and stepping).
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import superdex_lab_py
import torch
from examples.integrations.cleanrl import CleanRlPpoAdapter, CleanRlPpoRollout
from examples.integrations.examples.common import (
    jsonl_writer,
    peak_rss_gb,
    RunningMeanStd,
)
from examples.integrations.labs import lab_path
from examples.integrations.sampler import EVAL_FIRST, NativePolicy, RolloutSampler
from torch import nn
from torch.distributions.normal import Normal

logger: logging.Logger = logging.getLogger(__name__)

DEFAULT_LAB: str = "reach_fr3_2f85"
_SQRT2: float = math.sqrt(2.0)

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "elu": nn.ELU,
    "relu": nn.ReLU,
}


def _layer_init(
    layer: nn.Linear, std: float = _SQRT2, bias_const: float = 0.0
) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


@dataclass(frozen=True)
class PpoConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    update_epochs: int = 4
    num_minibatches: int = 4


class PpoAgent(nn.Module):
    """CleanRL-style MLP actor-critic with free ``actor_logstd`` and optional obs norm."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = (64, 64),
        *,
        critic_obs_dim: int | None = None,
        activation: str = "tanh",
        obs_norm: bool = False,
    ) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {activation!r}; expected one of {sorted(_ACTIVATIONS)}."
            )
        self.obs_dim = obs_dim
        self.critic_obs_dim = obs_dim if critic_obs_dim is None else critic_obs_dim
        self.action_dim = action_dim
        act_cls = _ACTIVATIONS[activation]
        self.obs_norm: RunningMeanStd | None = (
            RunningMeanStd(obs_dim) if obs_norm else None
        )
        self.critic_obs_norm: RunningMeanStd | None = (
            RunningMeanStd(self.critic_obs_dim)
            if obs_norm and critic_obs_dim is not None
            else None
        )
        self.critic: nn.Sequential = self._build_mlp(
            self.critic_obs_dim, 1, hidden_dims, act_cls=act_cls, out_std=1.0
        )
        self.actor_mean: nn.Sequential = self._build_mlp(
            obs_dim, action_dim, hidden_dims, act_cls=act_cls, out_std=0.01
        )
        self.actor_logstd: nn.Parameter = nn.Parameter(torch.zeros(1, action_dim))

    @staticmethod
    def _build_mlp(
        in_dim: int,
        out_dim: int,
        hidden_dims: tuple[int, ...],
        *,
        act_cls: type[nn.Module],
        out_std: float,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        dim = in_dim
        for h in hidden_dims:
            layers.append(_layer_init(nn.Linear(dim, h)))
            layers.append(act_cls())
            dim = h
        layers.append(_layer_init(nn.Linear(dim, out_dim), std=out_std))
        return nn.Sequential(*layers)

    def _norm_actor(self, x: torch.Tensor) -> torch.Tensor:
        return self.obs_norm(x) if self.obs_norm is not None else x

    def _norm_critic(self, x: torch.Tensor) -> torch.Tensor:
        if self.critic_obs_norm is not None:
            return self.critic_obs_norm(x)
        if self.obs_norm is not None:
            return self.obs_norm(x)
        return x

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self._norm_critic(x))

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
        critic_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean = self.actor_mean(self._norm_actor(x))
        action_std = torch.exp(self.actor_logstd.expand_as(action_mean))
        probs = Normal(action_mean, action_std, validate_args=False)
        if action is None:
            action = probs.sample()
        val_in = x if critic_x is None else critic_x
        return (
            action,
            probs.log_prob(action).sum(-1),
            probs.entropy().sum(-1),
            self.critic(self._norm_critic(val_in)),
        )


def compute_gae(
    agent: PpoAgent, rollout: CleanRlPpoRollout, cfg: PpoConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    num_steps = rollout.obs.shape[0]
    next_val_in = (
        rollout.next_obs if rollout.next_critic_obs is None else rollout.next_critic_obs
    )
    with torch.no_grad():
        next_value = agent.get_value(next_val_in).reshape(-1)
        advantages = torch.zeros_like(rollout.rewards)
        lastgaelam = torch.zeros_like(rollout.rewards[0])
        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                nextnonterminal = 1.0 - rollout.next_done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - rollout.dones[t + 1]
                nextvalues = rollout.values[t + 1]
            delta = (
                rollout.rewards[t]
                + cfg.gamma * nextvalues * nextnonterminal
                - rollout.values[t]
            )
            lastgaelam = (
                delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
            )
            advantages[t] = lastgaelam
        returns = advantages + rollout.values
    return advantages, returns


def ppo_update(  # noqa: C901
    agent: PpoAgent,
    optimizer: torch.optim.Optimizer,
    rollout: CleanRlPpoRollout,
    cfg: PpoConfig,
) -> dict[str, float]:
    """Run clipped PPO epochs with deferred scalar extraction (no per-minibatch GPU sync)."""
    advantages, returns = compute_gae(agent, rollout, cfg)
    device = rollout.obs.device

    b_obs = rollout.obs.reshape((-1, agent.obs_dim))
    b_critic = (
        None
        if rollout.critic_obs is None
        else rollout.critic_obs.reshape((-1, agent.critic_obs_dim))
    )
    b_logprobs = rollout.logprobs.reshape(-1)
    b_actions = rollout.actions.reshape((-1, agent.action_dim))
    b_advantages = advantages.reshape(-1)
    b_returns = returns.reshape(-1)
    b_values = rollout.values.reshape(-1)

    if rollout.valid_mask is not None and not bool(rollout.valid_mask.all()):
        valid_inds = torch.nonzero(
            rollout.valid_mask.reshape(-1), as_tuple=False
        ).reshape(-1)
    else:
        valid_inds = torch.arange(b_obs.shape[0], device=device)

    batch_size = int(valid_inds.numel())
    if batch_size == 0:
        return {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "nonfinite_decisions": float(rollout.nonfinite_count),
        }

    num_minibatches = max(1, min(cfg.num_minibatches, batch_size))
    last_pg = torch.zeros((), device=device)
    last_vf = torch.zeros((), device=device)
    last_ent = torch.zeros((), device=device)
    last_kl = torch.zeros((), device=device)

    for _ in range(cfg.update_epochs):
        perm = valid_inds[torch.randperm(batch_size, device=device)]
        for mb_inds in torch.tensor_split(perm, num_minibatches):
            mb_critic = None if b_critic is None else b_critic[mb_inds]
            _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                b_obs[mb_inds], b_actions[mb_inds], critic_x=mb_critic
            )
            logratio = newlogprob - b_logprobs[mb_inds]
            ratio = logratio.exp()

            with torch.no_grad():
                last_kl = ((ratio - 1.0) - logratio).mean()

            mb_advantages = b_advantages[mb_inds]
            if cfg.norm_adv and mb_advantages.numel() > 1:
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                    mb_advantages.std() + 1e-8
                )

            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(
                ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef
            )
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            newvalue = newvalue.view(-1)
            if cfg.clip_vloss:
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                )
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
            else:
                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

            entropy_loss = entropy.mean()
            loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

            last_pg = pg_loss.detach()
            last_vf = v_loss.detach()
            last_ent = entropy_loss.detach()

    # Single host transfer at the end of all epochs rather than 4 syncs per minibatch.
    stats = torch.stack([last_pg, last_vf, last_ent, last_kl]).cpu().tolist()
    return {
        "policy_loss": float(stats[0]),
        "value_loss": float(stats[1]),
        "entropy": float(stats[2]),
        "approx_kl": float(stats[3]),
        "nonfinite_decisions": float(rollout.nonfinite_count),
    }


def evaluate_reach_policy(
    sampler: RolloutSampler,
    policy: NativePolicy,
    eval_episodes: int,
    *,
    first_episode: int = EVAL_FIRST,
) -> dict[str, float]:
    """Run deterministic isolated evaluation episodes and summarize return/success."""
    pieces = sampler.evaluate(policy, first_episode=first_episode, count=eval_episodes)
    returns = [float(p.reward.sum()) for p in pieces]
    lengths = [float(p.steps) for p in pieces]
    outcome_successes = [float(p.outcome == superdex_lab_py.SUCCESS) for p in pieces]
    out: dict[str, float] = {
        "eval/mean_return": float(np.mean(returns)),
        "eval/mean_length": float(np.mean(lengths)),
        "eval/success_rate": float(np.mean(outcome_successes)),
    }
    metric_names = sampler.spec.metric_names
    if "reach/episode_success" in metric_names:
        col = metric_names.index("reach/episode_success")
        reach_successes = [float(p.metrics[:, col].max() > 0.5) for p in pieces]
        out["eval/reach_success_rate"] = float(np.mean(reach_successes))
    return out


def run_cleanrl_reach_ppo(  # noqa: C901
    *,
    lab: str = DEFAULT_LAB,
    iterations: int = 20,
    num_envs: int = 16,
    steps_per_env: int = 24,
    workers: int = 4,
    hidden_dims: tuple[int, ...] = (64, 64),
    activation: str = "tanh",
    obs_norm: bool = False,
    lr: float = 3e-4,
    anneal_lr: bool = True,
    use_critic_obs: bool = False,
    seed: int = 0,
    device: str = "cpu",
    eval_every: int = 10,
    eval_episodes: int = 8,
    ppo_cfg: PpoConfig | None = None,
    log_jsonl: str | None = None,
) -> list[dict[str, float]]:
    """Train a synchronous CleanRL-style continuous PPO agent on Reach via ``RolloutSampler``."""
    resolved_lab = lab_path(lab)
    cfg = ppo_cfg or PpoConfig()

    torch.manual_seed(seed)
    np.random.seed(seed)

    history: list[dict[str, float]] = []
    total_decisions = 0
    with jsonl_writer(Path(log_jsonl) if log_jsonl else None) as write_row:
        with RolloutSampler(
            resolved_lab, num_streams=num_envs, workers=workers, seed=seed
        ) as sampler:
            critic_dim = sampler.spec.critic_dim if use_critic_obs else None
            agent = PpoAgent(
                sampler.spec.observation_dim,
                sampler.spec.action_dim,
                hidden_dims=hidden_dims,
                critic_obs_dim=critic_dim,
                activation=activation,
                obs_norm=obs_norm,
            ).to(device)
            optimizer = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
            adapter = CleanRlPpoAdapter(
                sampler.spec,
                gamma=cfg.gamma,
                device=device,
                use_critic_obs=use_critic_obs,
            )

            for iteration in range(1, iterations + 1):
                iter_t0 = time.perf_counter()
                if anneal_lr and iterations > 1:
                    frac = 1.0 - (iteration - 1) / float(iterations)
                    optimizer.param_groups[0]["lr"] = frac * lr

                t0 = time.perf_counter()
                obs_mean = (
                    agent.obs_norm.export_mean if agent.obs_norm is not None else None
                )
                obs_std = (
                    agent.obs_norm.export_std if agent.obs_norm is not None else None
                )
                obs_clip = (
                    agent.obs_norm.export_clip if agent.obs_norm is not None else None
                )
                policy = adapter.freeze_actor(
                    agent.actor_mean,
                    agent.actor_logstd,
                    obs_mean=obs_mean,
                    obs_std=obs_std,
                    obs_clip=obs_clip,
                    explore=True,
                    version=iteration,
                )
                grid = sampler.sample_grid(policy, steps_per_stream=steps_per_env)
                collect_s = time.perf_counter() - t0

                t_learn = time.perf_counter()
                rollout = adapter.batch_to_rollout(grid, agent.get_value, policy)
                losses = ppo_update(agent, optimizer, rollout, cfg)
                learn_s = time.perf_counter() - t_learn

                eval_metrics: dict[str, float] = {}
                eval_s = 0.0
                if eval_every > 0 and (
                    iteration % eval_every == 0 or iteration == iterations
                ):
                    t_eval = time.perf_counter()
                    eval_mean = (
                        agent.obs_norm.export_mean
                        if agent.obs_norm is not None
                        else None
                    )
                    eval_std = (
                        agent.obs_norm.export_std
                        if agent.obs_norm is not None
                        else None
                    )
                    eval_clip = (
                        agent.obs_norm.export_clip
                        if agent.obs_norm is not None
                        else None
                    )
                    eval_policy = adapter.freeze_actor(
                        agent.actor_mean,
                        agent.actor_logstd,
                        obs_mean=eval_mean,
                        obs_std=eval_std,
                        obs_clip=eval_clip,
                        explore=False,
                        version=iteration,
                    )
                    eval_metrics = evaluate_reach_policy(
                        sampler, eval_policy, eval_episodes
                    )
                    eval_s = time.perf_counter() - t_eval

                # Update stats after PPO update so rollout and update share one snapshot.
                if agent.obs_norm is not None:
                    mask = rollout.valid_mask
                    if mask is not None and not bool(mask.all()):
                        flat_mask = mask.reshape(-1)
                        agent.obs_norm.update(
                            rollout.obs.reshape(-1, agent.obs_dim)[flat_mask]
                        )
                        if (
                            agent.critic_obs_norm is not None
                            and rollout.critic_obs is not None
                        ):
                            agent.critic_obs_norm.update(
                                rollout.critic_obs.reshape(-1, agent.critic_obs_dim)[
                                    flat_mask
                                ]
                            )
                    else:
                        agent.obs_norm.update(rollout.obs)
                        if (
                            agent.critic_obs_norm is not None
                            and rollout.critic_obs is not None
                        ):
                            agent.critic_obs_norm.update(rollout.critic_obs)

                iter_s = time.perf_counter() - iter_t0
                window_decisions = int(grid.lengths.sum())
                total_decisions += window_decisions
                row: dict[str, float] = {
                    "iteration": float(iteration),
                    "total_decisions": float(total_decisions),
                    "iter_s": iter_s,
                    "iter_dec_per_s": window_decisions / max(iter_s, 1e-9),
                    "collect_s": collect_s,
                    "learn_s": learn_s,
                    "eval_s": eval_s,
                    "collect_dec_per_s": window_decisions / max(collect_s, 1e-9),
                    "max_rss_gb": peak_rss_gb(),
                    **losses,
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
                    "CleanRL-style PPO iter=%d/%d dec=%d | %.0f iter_dec/s | pg=%.4f vf=%.4f kl=%.4f%s",
                    iteration,
                    iterations,
                    total_decisions,
                    row["iter_dec_per_s"],
                    row["policy_loss"],
                    row["value_loss"],
                    row["approx_kl"],
                    eval_str,
                )
    return history


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CleanRL-style continuous-action PPO on SuperDex Reach via RolloutSampler."
    )
    parser.add_argument(
        "--lab",
        type=str,
        default=DEFAULT_LAB,
        help="Registered lab short name (e.g. reach_fr3_2f85) or .superdex_lab path.",
    )
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps-per-env", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--hidden-dims",
        type=str,
        default="64,64",
        help="Comma-separated MLP hidden widths.",
    )
    parser.add_argument(
        "--activation",
        type=str,
        default="tanh",
        choices=sorted(_ACTIVATIONS),
        help="MLP hidden activation (default: tanh).",
    )
    parser.add_argument(
        "--obs-norm",
        action="store_true",
        help="Enable online running observation normalization (exported into native MlpPolicy).",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-anneal-lr", action="store_true")
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument(
        "--use-critic-obs",
        action="store_true",
        help="Feed the lab's asymmetric privileged critic observation channel to the value net.",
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
    run_cleanrl_reach_ppo(
        lab=args.lab,
        iterations=args.iterations,
        num_envs=args.num_envs,
        steps_per_env=args.steps_per_env,
        workers=args.workers,
        hidden_dims=hidden_dims,
        activation=args.activation,
        obs_norm=args.obs_norm,
        lr=args.lr,
        anneal_lr=not args.no_anneal_lr,
        use_critic_obs=args.use_critic_obs,
        seed=args.seed,
        device=args.device,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        ppo_cfg=PpoConfig(
            update_epochs=args.update_epochs,
            num_minibatches=args.num_minibatches,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
        ),
        log_jsonl=args.log_jsonl,
    )
