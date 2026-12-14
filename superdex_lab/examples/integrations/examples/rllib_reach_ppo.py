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

"""RLlib 2.55 PPO example on ``reach_fr3_2f85.superdex_lab`` via ``NativeSingleAgentEnvRunner``.

Run (single runner)::

    buck2 run @fbcode//mode/opt \\
      //arvr/projects/superdex/superdex_lab/examples/integrations/examples:rllib_reach_ppo \\
      -- --iterations 20 --num-runners 1 --num-envs-per-runner 16 --workers-per-runner 4

Run (multi-runner, one isolated C++ ``Collector`` per worker process)::

    buck2 run @fbcode//mode/opt \\
      //arvr/projects/superdex/superdex_lab/examples/integrations/examples:rllib_reach_ppo \\
      -- --iterations 20 --num-runners 2 --num-envs-per-runner 8 --workers-per-runner 2

Exercises RLlib's new API stack (``PPOConfig``, ``NativeSingleAgentEnvRunner``,
``SingleAgentEpisode``, ``PPOTorchLearner``, and ``WEIGHTS_SEQ_NO`` version verification)
directly without relying on a local Ray GCS daemon (``fbsource//third-party/pypi/ray``
2.55.1 cp314 Buck link-trees unpack ``gcs_server`` / ``raylet`` with mode ``0644``).
When running ``PPOConfig.build_algo()`` in an environment with executable Ray binaries,
set ``evaluation_num_env_runners >= 1`` (preserving one live ``Collector`` per process),
``episode_lookback_horizon=0``, and ``normalize_actions=False`` for bounded action spaces.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import queue
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import superdex_lab_py
import torch
from examples.integrations.examples.common import (
    default_minibatch_size,
    jsonl_writer,
    peak_rss_gb,
)
from examples.integrations.labs import lab_path
from examples.integrations.rllib import (
    _flatten_connectors,
    _snapshot_mean_std_filter,
    assert_single_policy_version,
    build_driver_connectors,
    build_native_ppo_config,
    extract_obs_norm_delta,
    local_cuda_ppo_learner_cls,
    merge_obs_norm_deltas,
    native_spaces_for_lab,
    NativeSingleAgentEnvRunner,
    save_rllib_checkpoint,
    spec_for_lab,
    unpack_episodes_flat,
)
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.connectors.env_to_module import EnvToModulePipeline, MeanStdFilter
from ray.rllib.core import (
    COMPONENT_ENV_TO_MODULE_CONNECTOR,
    COMPONENT_RL_MODULE,
    DEFAULT_MODULE_ID,
)
from ray.rllib.env.single_agent_episode import SingleAgentEpisode
from ray.rllib.utils.metrics import WEIGHTS_SEQ_NO

logger: logging.Logger = logging.getLogger(__name__)

DEFAULT_LAB: str = "reach_fr3_2f85"


def build_rllib_reach_ppo_config(
    lab_path: str,
    *,
    num_envs_per_runner: int = 16,
    rollout_fragment_length: int = 24,
    workers_per_runner: int = 4,
    hidden_dims: tuple[int, ...] = (64, 64),
    activation: str = "tanh",
    lr: float = 3e-4,
    num_epochs: int = 4,
    minibatch_size: int | None = None,
    clip_param: float = 0.2,
    entropy_coeff: float = 0.0,
    vf_loss_coeff: float = 0.5,
    gae_lambda: float = 0.95,
    use_kl_loss: bool = False,
    grad_clip: float | None = 1.0,
    vf_clip_param: float = float("inf"),
    device: str = "cpu",
    seed: int = 0,
    num_runners: int = 1,
    obs_norm: bool = False,
    obs_clip: float = 10.0,
    spaces: tuple[Any, Any] | None = None,
) -> PPOConfig:
    """Build an RLlib 2.55 ``PPOConfig`` wired to ``NativeSingleAgentEnvRunner``."""
    cfg = build_native_ppo_config(
        lab_path,
        num_envs_per_runner=num_envs_per_runner,
        rollout_fragment_length=rollout_fragment_length,
        workers_per_runner=workers_per_runner,
        num_env_runners=0,
        num_runners=max(1, num_runners),
        hidden_dims=hidden_dims,
        activation=activation,
        lr=lr,
        num_epochs=num_epochs,
        minibatch_size=minibatch_size,
        gae_lambda=gae_lambda,
        use_kl_loss=use_kl_loss,
        grad_clip=grad_clip,
        vf_clip_param=vf_clip_param,
        seed=seed,
        obs_norm=obs_norm,
        obs_clip=obs_clip,
        spaces=spaces,
    ).training(
        clip_param=clip_param,
        entropy_coeff=entropy_coeff,
        vf_loss_coeff=vf_loss_coeff,
    )
    try:
        resolved_device = torch.device(device)
    except RuntimeError as exc:
        raise ValueError(
            f"Unsupported --device {device!r}; expected 'cpu' or 'cuda[:index]'."
        ) from exc
    if resolved_device.type == "cuda":
        cfg = cfg.learners(
            learner_class=local_cuda_ppo_learner_cls(str(resolved_device))
        )
    elif resolved_device.type != "cpu":
        raise ValueError(
            f"Unsupported --device {device!r}; expected 'cpu' or 'cuda[:index]'."
        )
    return cfg


def _summarize_eval_episodes(
    episodes: Sequence[SingleAgentEpisode],
) -> dict[str, float]:
    returns = [float(ep.get_return()) for ep in episodes]
    lengths = [float(len(ep)) for ep in episodes]
    outcome_successes: list[float] = []
    reach_successes: list[float] = []
    for ep in episodes:
        info = ep.get_infos(-1) if len(ep) > 0 else {}
        metrics = info.get("metrics", {}) if isinstance(info, dict) else {}
        if isinstance(info, dict) and "outcome" in info:
            outcome_successes.append(
                float(int(info["outcome"]) == superdex_lab_py.SUCCESS)
            )
        if "reach/episode_success_max" in metrics:
            reach_successes.append(float(metrics["reach/episode_success_max"] > 0.5))
    out: dict[str, float] = {
        "eval/mean_return": float(np.mean(returns)),
        "eval/mean_length": float(np.mean(lengths)),
    }
    if outcome_successes:
        out["eval/success_rate"] = float(np.mean(outcome_successes))
    elif reach_successes:
        out["eval/success_rate"] = float(np.mean(reach_successes))
    if reach_successes:
        out["eval/reach_success_rate"] = float(np.mean(reach_successes))
    return out


def _extract_learner_losses(metrics: dict[str, Any]) -> dict[str, float]:
    mod = metrics[DEFAULT_MODULE_ID]
    out: dict[str, float] = {"total_loss": float(mod["total_loss"])}
    for key in ("policy_loss", "vf_loss", "entropy"):
        if key in mod:
            out[key] = float(mod[key])
    return out


def _multi_runner_worker(
    lab_path: str,
    worker_index: int,
    num_envs_per_runner: int,
    rollout_fragment_length: int,
    workers_per_runner: int,
    hidden_dims: tuple[int, ...],
    activation: str,
    lr: float,
    num_epochs: int,
    seed: int,
    obs_norm: bool,
    obs_clip: float,
    spaces: tuple[Any, Any],
    cmd_q: Any,
    res_q: Any,
) -> None:
    runner: NativeSingleAgentEnvRunner | None = None
    try:
        cfg = build_rllib_reach_ppo_config(
            lab_path,
            num_envs_per_runner=num_envs_per_runner,
            rollout_fragment_length=rollout_fragment_length,
            workers_per_runner=workers_per_runner,
            hidden_dims=hidden_dims,
            activation=activation,
            lr=lr,
            num_epochs=num_epochs,
            seed=seed,
            obs_norm=obs_norm,
            obs_clip=obs_clip,
            spaces=spaces,
        )
        runner = NativeSingleAgentEnvRunner(config=cfg, worker_index=worker_index)
        while True:
            cmd, payload = cmd_q.get()
            if cmd == "stop":
                res_q.put(("stopped", None))
                return
            if cmd == "set_state":
                runner.set_state(payload)
                res_q.put(("ok", None))
            elif cmd == "sample":
                flat_eps = runner.sample_flat(num_timesteps=int(payload))
                runner.get_metrics()
                delta = extract_obs_norm_delta(runner) if obs_norm else None
                res_q.put(("episodes", (flat_eps, delta, peak_rss_gb())))
            elif cmd == "eval":
                flat_eval = runner.sample_flat(num_episodes=int(payload), explore=False)
                runner.get_metrics()
                res_q.put(("eval", flat_eval))
    except BaseException as exc:
        res_q.put(("error", f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        if runner is not None:
            runner.stop()


def _recv_worker(res_q: Any, worker_idx: int, *, timeout: float = 120.0) -> Any:
    tag, payload = res_q.get(timeout=timeout)
    if tag == "error":
        raise RuntimeError(f"RLlib runner worker {worker_idx} failed: {payload}")
    return payload


def _run_iteration(
    *,
    iteration: int,
    iterations: int,
    total_decisions: int,
    learner: Any,
    sample_fn: Callable[[], list[SingleAgentEpisode]],
    sync_fn: Callable[[dict[str, Any]], None],
    eval_fn: Callable[[], list[SingleAgentEpisode]],
    rss_fn: Callable[[], float],
    num_epochs: int,
    minibatch_size: int,
    eval_every: int,
) -> tuple[dict[str, float], int]:
    iter_t0 = time.perf_counter()
    t0 = time.perf_counter()
    episodes = sample_fn()
    collect_s = time.perf_counter() - t0

    assert_single_policy_version(episodes, expected_version=iteration)
    steps = sum(len(ep) for ep in episodes)
    total_decisions += steps

    t_learn = time.perf_counter()
    metrics = learner.update(
        episodes=episodes,
        num_epochs=num_epochs,
        minibatch_size=minibatch_size,
        shuffle_batch_per_epoch=True,
    )
    learner_device = getattr(learner, "_device", None)
    if (
        isinstance(learner_device, torch.device)
        and learner_device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_initialized()
    ):
        torch.cuda.synchronize(learner_device)
    learn_s = time.perf_counter() - t_learn

    # Push new weights before eval so eval tests the updated policy.
    t_sync = time.perf_counter()
    updated_weights = learner.get_state(components=COMPONENT_RL_MODULE)[
        COMPONENT_RL_MODULE
    ]
    sync_fn({COMPONENT_RL_MODULE: updated_weights, WEIGHTS_SEQ_NO: iteration + 1})
    sync_s = time.perf_counter() - t_sync

    eval_metrics: dict[str, float] = {}
    eval_s = 0.0
    if eval_every > 0 and (iteration % eval_every == 0 or iteration == iterations):
        t_eval = time.perf_counter()
        eval_metrics = _summarize_eval_episodes(eval_fn())
        eval_s = time.perf_counter() - t_eval
    iter_s = time.perf_counter() - iter_t0

    row: dict[str, float] = {
        "iteration": float(iteration),
        "total_decisions": float(total_decisions),
        "iter_s": iter_s,
        "iter_dec_per_s": steps / max(iter_s, 1e-9),
        "collect_s": collect_s,
        "learn_s": learn_s,
        "sync_s": sync_s,
        "eval_s": eval_s,
        "max_rss_gb": rss_fn(),
        **_extract_learner_losses(metrics),
        **eval_metrics,
    }
    _log_row(iteration, iterations, row)
    return row, total_decisions


def _maybe_save_checkpoint(
    *,
    learner: Any,
    checkpoint_dir: Path | None,
    checkpoint_every: int,
    iteration: int,
    iterations: int,
    total_decisions: int,
    resolved_lab: str,
    spec: Any,
    env_runner: Any = None,
    env_to_module: Any = None,
    module_to_env: Any = None,
    obs_norm_tuple: tuple[Any, Any, float] | None = None,
) -> None:
    if checkpoint_dir is None:
        return
    should_save = (
        checkpoint_every > 0 and iteration % checkpoint_every == 0
    ) or iteration == iterations
    if not should_save:
        return
    ckpt_path = checkpoint_dir / f"checkpoint_{iteration:06d}"
    obs_mean, obs_std, obs_clip = (
        obs_norm_tuple if obs_norm_tuple is not None else (None, None, 0.0)
    )
    save_rllib_checkpoint(
        learner,
        ckpt_path,
        lab_path=resolved_lab,
        spec=spec,
        env_runner=env_runner,
        env_to_module=env_to_module,
        module_to_env=module_to_env,
        obs_mean=obs_mean,
        obs_std=obs_std,
        obs_clip=obs_clip,
        metadata={
            "iteration": iteration,
            "total_decisions": total_decisions,
        },
    )


def _run_single_runner(
    cfg: PPOConfig,
    *,
    resolved_lab: str,
    spec: Any,
    iterations: int,
    timesteps_per_runner: int,
    num_epochs: int,
    minibatch_size: int,
    eval_every: int,
    eval_episodes: int,
    checkpoint_dir: Path | None = None,
    checkpoint_every: int = 0,
    write_row: Callable[[Mapping[str, Any]], None] | None = None,
) -> list[dict[str, float]]:
    history: list[dict[str, float]] = []
    total_decisions = 0
    runner = NativeSingleAgentEnvRunner(config=cfg)

    def _sample() -> list[SingleAgentEpisode]:
        eps = runner.sample(num_timesteps=timesteps_per_runner)
        runner.get_metrics()
        return eps

    def _eval() -> list[SingleAgentEpisode]:
        eps = runner.sample(num_episodes=eval_episodes, explore=False)
        runner.get_metrics()
        return eps

    try:
        learner = cfg.build_learner(spaces=runner.get_spaces())
        init_weights = learner.get_state(components=COMPONENT_RL_MODULE)[
            COMPONENT_RL_MODULE
        ]
        runner.set_state({COMPONENT_RL_MODULE: init_weights, WEIGHTS_SEQ_NO: 1})
        for iteration in range(1, iterations + 1):
            row, total_decisions = _run_iteration(
                iteration=iteration,
                iterations=iterations,
                total_decisions=total_decisions,
                learner=learner,
                sample_fn=_sample,
                sync_fn=runner.set_state,
                eval_fn=_eval,
                rss_fn=peak_rss_gb,
                num_epochs=num_epochs,
                minibatch_size=minibatch_size,
                eval_every=eval_every,
            )
            _maybe_save_checkpoint(
                learner=learner,
                checkpoint_dir=checkpoint_dir,
                checkpoint_every=checkpoint_every,
                iteration=iteration,
                iterations=iterations,
                total_decisions=total_decisions,
                resolved_lab=resolved_lab,
                spec=spec,
                env_runner=runner,
            )
            history.append(row)
            if write_row is not None:
                write_row(row)
    finally:
        runner.stop()
    return history


def _spawn_workers(
    lab_path: str,
    *,
    spaces: tuple[Any, Any],
    num_runners: int,
    num_envs_per_runner: int,
    rollout_fragment_length: int,
    workers_per_runner: int,
    hidden_dims: tuple[int, ...],
    activation: str,
    lr: float,
    num_epochs: int,
    seed: int,
    obs_norm: bool,
    obs_clip: float,
) -> list[tuple[Any, Any, Any]]:
    ctx = multiprocessing.get_context("spawn")
    workers: list[tuple[Any, Any, Any]] = []
    for idx in range(1, num_runners + 1):
        cmd_q = ctx.Queue()
        res_q = ctx.Queue()
        proc = ctx.Process(
            target=_multi_runner_worker,
            args=(
                lab_path,
                idx,
                num_envs_per_runner,
                rollout_fragment_length,
                workers_per_runner,
                hidden_dims,
                activation,
                lr,
                num_epochs,
                seed,
                obs_norm,
                obs_clip,
                spaces,
                cmd_q,
                res_q,
            ),
            daemon=True,
        )
        proc.start()
        workers.append((proc, cmd_q, res_q))
    return workers


def _shutdown_workers(workers: list[tuple[Any, Any, Any]]) -> None:
    for idx, (proc, cmd_q, res_q) in enumerate(workers, start=1):
        if proc.is_alive():
            try:
                cmd_q.put(("stop", None), timeout=5)
                res_q.get(timeout=15)
            except (queue.Empty, queue.Full, EOFError, OSError) as exc:
                logger.warning(
                    "Worker %d failed clean shutdown (%s); terminating.", idx, exc
                )
                proc.terminate()
        proc.join(timeout=15)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)


def _run_multi_runner(  # noqa: C901
    lab_path: str,
    cfg: PPOConfig,
    *,
    spec: Any,
    spaces: tuple[Any, Any],
    num_runners: int,
    iterations: int,
    num_envs_per_runner: int,
    rollout_fragment_length: int,
    workers_per_runner: int,
    hidden_dims: tuple[int, ...],
    activation: str,
    lr: float,
    num_epochs: int,
    minibatch_size: int,
    seed: int,
    obs_norm: bool,
    obs_clip: float,
    eval_every: int,
    eval_episodes: int,
    checkpoint_dir: Path | None = None,
    checkpoint_every: int = 0,
    write_row: Callable[[Mapping[str, Any]], None] | None = None,
) -> list[dict[str, float]]:
    obs_space, act_space = spaces
    driver_e2m: EnvToModulePipeline | None = None
    driver_m2e: Any = None
    driver_flt: MeanStdFilter | None = None
    learner_obs_space = obs_space
    if obs_norm:
        driver_e2m, driver_m2e = build_driver_connectors(cfg, obs_space, act_space)
        filters = [
            c for c in _flatten_connectors(driver_e2m) if isinstance(c, MeanStdFilter)
        ]
        driver_flt = filters[0]
        learner_obs_space = gym.spaces.Box(
            low=-float(obs_clip),
            high=float(obs_clip),
            shape=obs_space.shape,
            dtype=obs_space.dtype,
        )
    learner = cfg.build_learner(
        spaces={DEFAULT_MODULE_ID: (learner_obs_space, act_space)}
    )
    workers: list[tuple[Any, Any, Any]] = []
    history: list[dict[str, float]] = []
    total_decisions = 0
    timesteps_per_runner = num_envs_per_runner * rollout_fragment_length
    merged_e2m_state: dict[str, Any] | None = None
    worker_rss_gb: list[float] = [0.0] * num_runners

    def _broadcast_state(msg: dict[str, Any]) -> None:
        payload = dict(msg)
        if merged_e2m_state is not None:
            payload[COMPONENT_ENV_TO_MODULE_CONNECTOR] = merged_e2m_state
        for _, cmd_q, _ in workers:
            cmd_q.put(("set_state", payload))
        for idx, (_, _, res_q) in enumerate(workers, start=1):
            _recv_worker(res_q, idx)

    def _sample_all() -> list[SingleAgentEpisode]:
        nonlocal merged_e2m_state
        for _, cmd_q, _ in workers:
            cmd_q.put(("sample", timesteps_per_runner))
        episodes: list[SingleAgentEpisode] = []
        deltas: list[tuple[int, Any, Any]] = []
        for idx, (_, _, res_q) in enumerate(workers, start=1):
            packed_eps, delta, w_rss = _recv_worker(res_q, idx)
            worker_rss_gb[idx - 1] = max(worker_rss_gb[idx - 1], float(w_rss))
            episodes.extend(
                unpack_episodes_flat(
                    packed_eps, obs_space=learner_obs_space, act_space=act_space
                )
            )
            if delta is not None:
                deltas.append(delta)
        if driver_e2m is not None and deltas:
            merged_e2m_state = merge_obs_norm_deltas(driver_e2m, deltas)
        return episodes

    def _eval_first() -> list[SingleAgentEpisode]:
        workers[0][1].put(("eval", eval_episodes))
        packed_eval = _recv_worker(workers[0][2], 1)
        return unpack_episodes_flat(
            packed_eval, obs_space=learner_obs_space, act_space=act_space
        )

    def _total_rss_gb() -> float:
        return peak_rss_gb() + sum(worker_rss_gb)

    try:
        workers = _spawn_workers(
            lab_path,
            spaces=spaces,
            num_runners=num_runners,
            num_envs_per_runner=num_envs_per_runner,
            rollout_fragment_length=rollout_fragment_length,
            workers_per_runner=workers_per_runner,
            hidden_dims=hidden_dims,
            activation=activation,
            lr=lr,
            num_epochs=num_epochs,
            seed=seed,
            obs_norm=obs_norm,
            obs_clip=obs_clip,
        )
        init_weights = learner.get_state(components=COMPONENT_RL_MODULE)[
            COMPONENT_RL_MODULE
        ]
        _broadcast_state({COMPONENT_RL_MODULE: init_weights, WEIGHTS_SEQ_NO: 1})
        for iteration in range(1, iterations + 1):
            row, total_decisions = _run_iteration(
                iteration=iteration,
                iterations=iterations,
                total_decisions=total_decisions,
                learner=learner,
                sample_fn=_sample_all,
                sync_fn=_broadcast_state,
                eval_fn=_eval_first,
                rss_fn=_total_rss_gb,
                num_epochs=num_epochs,
                minibatch_size=minibatch_size,
                eval_every=eval_every,
            )
            obs_norm_tuple = None
            if driver_flt is not None:
                snap = _snapshot_mean_std_filter(
                    driver_flt, spec.observation_dim, obs_space
                )
                obs_norm_tuple = (snap.mean, snap.std, snap.clip)
            _maybe_save_checkpoint(
                learner=learner,
                checkpoint_dir=checkpoint_dir,
                checkpoint_every=checkpoint_every,
                iteration=iteration,
                iterations=iterations,
                total_decisions=total_decisions,
                resolved_lab=lab_path,
                spec=spec,
                env_to_module=driver_e2m,
                module_to_env=driver_m2e,
                obs_norm_tuple=obs_norm_tuple,
            )
            history.append(row)
            if write_row is not None:
                write_row(row)
    finally:
        _shutdown_workers(workers)
    return history


def _log_row(iteration: int, iterations: int, row: dict[str, float]) -> None:
    eval_str = ""
    if "eval/mean_return" in row:
        succ_str = (
            f" succ={row['eval/success_rate']:.2%}"
            if "eval/success_rate" in row
            else ""
        )
        eval_str = f" | eval_ret={row['eval/mean_return']:.2f}{succ_str}"
    logger.info(
        "RLlib PPO iter=%d/%d dec=%d | %.0f iter_dec/s | total_loss=%.4f%s",
        iteration,
        iterations,
        int(row["total_decisions"]),
        row["iter_dec_per_s"],
        row["total_loss"],
        eval_str,
    )


def run_rllib_reach_ppo(
    *,
    lab: str = DEFAULT_LAB,
    iterations: int = 10,
    num_runners: int = 1,
    num_envs_per_runner: int = 16,
    rollout_fragment_length: int = 24,
    workers_per_runner: int = 4,
    hidden_dims: tuple[int, ...] = (64, 64),
    activation: str = "tanh",
    lr: float = 3e-4,
    num_epochs: int = 4,
    minibatch_size: int | None = None,
    clip_param: float = 0.2,
    entropy_coeff: float = 0.0,
    vf_loss_coeff: float = 0.5,
    gae_lambda: float = 0.95,
    use_kl_loss: bool = False,
    grad_clip: float | None = 1.0,
    vf_clip_param: float = float("inf"),
    device: str = "cpu",
    seed: int = 0,
    eval_every: int = 5,
    eval_episodes: int = 4,
    obs_norm: bool = False,
    obs_clip: float = 10.0,
    checkpoint_dir: str | Path | None = None,
    checkpoint_every: int = 0,
    log_jsonl: str | None = None,
) -> list[dict[str, float]]:
    """Train RLlib 2.55 PPO on Reach using one or more ``NativeSingleAgentEnvRunner``s."""
    if num_runners < 1:
        raise ValueError("`num_runners` must be at least 1.")
    # Seed torch/numpy directly (Ray 2.55's debugging(seed=...) fails on CUDA '13.3.0').
    torch.manual_seed(seed)
    np.random.seed(seed)
    resolved_lab = lab_path(lab)
    spec = spec_for_lab(resolved_lab)
    spaces = native_spaces_for_lab(resolved_lab)
    train_batch = num_runners * num_envs_per_runner * rollout_fragment_length
    mb_size = default_minibatch_size(train_batch, minibatch_size)
    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    cfg = build_rllib_reach_ppo_config(
        resolved_lab,
        num_envs_per_runner=num_envs_per_runner,
        rollout_fragment_length=rollout_fragment_length,
        workers_per_runner=workers_per_runner,
        hidden_dims=hidden_dims,
        activation=activation,
        lr=lr,
        num_epochs=num_epochs,
        minibatch_size=mb_size,
        clip_param=clip_param,
        entropy_coeff=entropy_coeff,
        vf_loss_coeff=vf_loss_coeff,
        gae_lambda=gae_lambda,
        use_kl_loss=use_kl_loss,
        grad_clip=grad_clip,
        vf_clip_param=vf_clip_param,
        device=device,
        seed=seed,
        num_runners=num_runners,
        obs_norm=obs_norm,
        obs_clip=obs_clip,
        spaces=spaces,
    )
    with jsonl_writer(Path(log_jsonl) if log_jsonl else None) as write_row:
        if num_runners == 1:
            return _run_single_runner(
                cfg,
                resolved_lab=resolved_lab,
                spec=spec,
                iterations=iterations,
                timesteps_per_runner=num_envs_per_runner * rollout_fragment_length,
                num_epochs=num_epochs,
                minibatch_size=mb_size,
                eval_every=eval_every,
                eval_episodes=eval_episodes,
                checkpoint_dir=ckpt_path,
                checkpoint_every=checkpoint_every,
                write_row=write_row,
            )
        return _run_multi_runner(
            resolved_lab,
            cfg,
            spec=spec,
            spaces=spaces,
            num_runners=num_runners,
            iterations=iterations,
            num_envs_per_runner=num_envs_per_runner,
            rollout_fragment_length=rollout_fragment_length,
            workers_per_runner=workers_per_runner,
            hidden_dims=hidden_dims,
            activation=activation,
            lr=lr,
            num_epochs=num_epochs,
            minibatch_size=mb_size,
            seed=seed,
            obs_norm=obs_norm,
            obs_clip=obs_clip,
            eval_every=eval_every,
            eval_episodes=eval_episodes,
            checkpoint_dir=ckpt_path,
            checkpoint_every=checkpoint_every,
            write_row=write_row,
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RLlib 2.55 PPO on SuperDex Reach via NativeSingleAgentEnvRunner."
    )
    parser.add_argument(
        "--lab",
        type=str,
        default=DEFAULT_LAB,
        help="Registered lab short name (e.g. reach_fr3_2f85) or .superdex_lab path.",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--num-runners", type=int, default=1)
    parser.add_argument("--num-envs-per-runner", type=int, default=16)
    parser.add_argument("--rollout-fragment-length", type=int, default=24)
    parser.add_argument("--workers-per-runner", type=int, default=4)
    parser.add_argument("--hidden-dims", type=str, default="64,64")
    parser.add_argument("--activation", type=str, default="tanh")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--clip-param", type=float, default=0.2)
    parser.add_argument("--entropy-coeff", type=float, default=0.0)
    parser.add_argument("--vf-loss-coeff", type=float, default=0.5)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--use-kl-loss", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--vf-clip-param", type=float, default=float("inf"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument(
        "--obs-norm",
        action="store_true",
        help="Enable RLlib MeanStdFilter observation normalization fused into C++ MlpPolicy.",
    )
    parser.add_argument(
        "--obs-clip",
        type=float,
        default=10.0,
        help="Symmetric clip value [-obs_clip, +obs_clip] when --obs-norm is set (default: 10.0).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for RLlib-standard checkpoints + policy.superdex_policy.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Save a checkpoint every N iterations (final iteration always saved when --checkpoint-dir is set).",
    )
    parser.add_argument("--log-jsonl", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parse_args(argv)
    hidden_dims = tuple(int(x) for x in args.hidden_dims.split(",") if x.strip())
    run_rllib_reach_ppo(
        lab=args.lab,
        iterations=args.iterations,
        num_runners=args.num_runners,
        num_envs_per_runner=args.num_envs_per_runner,
        rollout_fragment_length=args.rollout_fragment_length,
        workers_per_runner=args.workers_per_runner,
        hidden_dims=hidden_dims,
        activation=args.activation,
        lr=args.lr,
        num_epochs=args.num_epochs,
        minibatch_size=args.minibatch_size,
        clip_param=args.clip_param,
        entropy_coeff=args.entropy_coeff,
        vf_loss_coeff=args.vf_loss_coeff,
        gae_lambda=args.gae_lambda,
        use_kl_loss=args.use_kl_loss,
        grad_clip=args.grad_clip,
        vf_clip_param=args.vf_clip_param,
        device=args.device,
        seed=args.seed,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        obs_norm=args.obs_norm,
        obs_clip=args.obs_clip,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every=args.checkpoint_every,
        log_jsonl=args.log_jsonl,
    )
