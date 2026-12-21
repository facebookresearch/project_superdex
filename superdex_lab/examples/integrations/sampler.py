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

"""General-purpose rollout sampler over the C++ ``Collector``.

Unifies ``[T, N]`` on-policy grid assembly directly onto ``superdex.lab.rollout.grid.Grid``
(via ``sample_grid()`` / ``finish_grid()``) while keeping piece-native ``RolloutBatch`` and
flat ``TransitionBatch`` projections for trajectory-native (RLlib) and off-policy (SAC)
learners:

- ``sample_grid()`` / ``finish_grid()``: drains incrementally into ``common.Grid``
  (overlapping assembly with C++ stepping, retaining only 4-scalar cursor facts per event
  so every ``EpisodeRecord`` capsule is freed immediately as soon as ``Grid.place()``
  returns, and storing explicit 1D copies of mid-window ``terminal_obs`` /
  ``terminal_critic``).
- ``sample()`` / ``finish_window()`` -> ``RolloutBatch``:
  - ``batch.pieces``: native episode fragments (e.g. RLlib ``SingleAgentEpisode``).
  - ``batch.as_transitions()``: flat ``(obs, next_obs, ...)`` arrays with genuine
    post-step successors for off-policy replay buffers (SAC, TD3, DAgger).

This module depends only on the standard library, NumPy, ``superdex_lab_py``, and
``superdex_lab:rollout_data``—no Torch, CleanRL, Ray, SB3, or RSL-RL imports belong here.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import superdex_lab_py
from numpy.typing import NDArray
from superdex.lab.rollout.curriculum import (
    CurriculumTracker,
    normalize_curriculum_globals,
)
from superdex.lab.rollout.grid import EVAL_FIRST as EVAL_FIRST, Grid
from superdex_lab_py import (
    DRIVER_POLICY,
    FAILURE,
    NONFINITE,
    RUNNING,
    SUCCESS,
    TIME_LIMIT,
)

DEFAULT_EVENT_TIMEOUT_S: float = 600.0
TERMINAL_OUTCOMES: tuple[int, int] = (SUCCESS, FAILURE)

logger: logging.Logger = logging.getLogger(__name__)

# Per-event cursor fields: (episode, t0, outcome, steps).
_CursorFact = tuple[int, int, int, int]


def _parse_resolved_lab(collector: Any) -> dict[str, Any]:
    resolved = getattr(collector, "resolved_lab", None)
    if not isinstance(resolved, str) or not resolved:
        return {}
    try:
        parsed = json.loads(resolved)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _extract_clip_actions(collector: Any) -> float | None:
    clip = _parse_resolved_lab(collector).get("clipActions")
    return float(clip) if clip is not None else None


def _extract_random_initial_step(collector: Any) -> bool:
    return bool(_parse_resolved_lab(collector).get("randomInitialStep", False))


@dataclass(frozen=True)
class SamplerSpec:
    """Static environment metadata cached from a ``Collector``."""

    observation: tuple[tuple[str, int], ...]
    action: tuple[tuple[str, int], ...]
    critic: tuple[tuple[str, int], ...]
    record: tuple[tuple[str, int], ...]
    observation_signatures: tuple[str, ...]
    reward_names: tuple[str, ...]
    metric_names: tuple[str, ...]
    curriculum_names: tuple[str, ...]
    global_names: tuple[str, ...]
    global_defaults: tuple[float, ...]
    max_steps: int
    control_hz: int
    physics_hz: int
    clip_actions: float | None = None
    curriculum_globals: tuple[str, ...] = ()
    random_initial_step: bool = False

    @classmethod
    def of(cls, collector: Any) -> SamplerSpec:
        curriculum_names = tuple(collector.curriculum_names)
        raw_globals = normalize_curriculum_globals(
            curriculum_names, getattr(collector, "curriculum_globals", ())
        )
        return cls(
            observation=tuple(
                zip(collector.observation_names, collector.observation_widths)
            ),
            action=tuple(zip(collector.action_names, collector.action_widths)),
            critic=tuple(zip(collector.critic_names, collector.critic_widths)),
            record=tuple(zip(collector.record_names, collector.record_widths)),
            observation_signatures=tuple(collector.observation_signatures),
            reward_names=tuple(collector.reward_names),
            metric_names=tuple(collector.metric_names),
            curriculum_names=curriculum_names,
            curriculum_globals=raw_globals,
            global_names=tuple(collector.global_names()),
            global_defaults=tuple(float(v) for v in collector.global_defaults),
            max_steps=int(collector.max_steps),
            control_hz=int(collector.control_hz),
            physics_hz=int(collector.physics_hz),
            clip_actions=_extract_clip_actions(collector),
            random_initial_step=_extract_random_initial_step(collector),
        )

    @property
    def observation_dim(self) -> int:
        return sum(w for _, w in self.observation)

    @property
    def action_dim(self) -> int:
        return sum(w for _, w in self.action)

    @property
    def critic_dim(self) -> int:
        return sum(w for _, w in self.critic)

    @property
    def record_dim(self) -> int:
        return sum(w for _, w in self.record)


@dataclass(frozen=True)
class NativePolicy:
    """Algorithm-agnostic policy handle installed into ``Collector.set_policy``."""

    mlp: superdex_lab_py.MlpPolicy | None = None
    path: str | None = None
    batched: Any = None
    action_std: tuple[float, ...] = ()
    sample: bool = False
    tanh_scale: tuple[float, ...] = ()
    teacher_policy: str | None = None
    expert_fraction: float = 0.0
    teacher_episode_fraction: float = 0.0
    version: int | None = None

    def __post_init__(self) -> None:
        sources = sum(x is not None for x in (self.mlp, self.path, self.batched))
        if sources > 1:
            raise ValueError("Specify at most one of `mlp`, `path`, or `batched`.")
        if sources == 0 and self.teacher_policy is None:
            raise ValueError("Specify `mlp`, `path`, `batched`, or `teacher_policy`.")
        if self.sample and self.action_std:
            raise ValueError(
                "Cannot combine stochastic policy `sample=True` with `action_std`."
            )
        if self.tanh_scale and not self.action_std:
            raise ValueError("`tanh_scale` requires `action_std`.")
        if not (0.0 <= self.expert_fraction <= 1.0):
            raise ValueError(
                f"`expert_fraction` must be in [0, 1], got {self.expert_fraction}."
            )
        if not (0.0 <= self.teacher_episode_fraction <= 1.0):
            raise ValueError(
                f"`teacher_episode_fraction` must be in [0, 1], got {self.teacher_episode_fraction}."
            )
        if self.version is not None and self.version < 0:
            raise ValueError("`version` must be non-negative.")


@dataclass
class EpisodePiece:
    """One episode segment delivered by ``Collector`` (``steps`` decisions, ``steps + 1`` states).

    Hot-path arrays are zero-copy views over the capsule-owned ``Collector`` buffers; the
    underlying ``EpisodeRecord`` capsule stays alive until the ``EpisodePiece`` is released.
    """

    stream: int
    episode: int
    t0: int
    steps: int
    policy_version: int
    window: int
    outcome: int
    failure: str
    non_finite: str
    observation: NDArray[np.float32]
    critic: NDArray[np.float32]
    action: NDArray[np.float32]
    policy_mean: NDArray[np.float32] | None
    driver: NDArray[np.uint8]
    valid: NDArray[np.bool_]
    reward: NDArray[np.float32]
    advanced_seconds: float
    _raw_event: Mapping[str, Any] = field(repr=False)
    _lazy_cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def record(self) -> NDArray[np.float32]:
        if "record" not in self._lazy_cache:
            raw = self._raw_event.get("record")
            self._lazy_cache["record"] = (
                np.zeros((self.steps + 1, 0), dtype=np.float32)
                if raw is None
                else np.asarray(raw, dtype=np.float32)
            )
        return self._lazy_cache["record"]

    @property
    def expert(self) -> NDArray[np.float32] | None:
        if "expert" not in self._lazy_cache:
            raw = self._raw_event.get("expert")
            self._lazy_cache["expert"] = (
                None if raw is None else np.asarray(raw, dtype=np.float32)
            )
        return self._lazy_cache["expert"]

    @property
    def metrics(self) -> NDArray[np.float32]:
        if "metrics" not in self._lazy_cache:
            raw = self._raw_event.get("metrics")
            self._lazy_cache["metrics"] = (
                np.zeros((self.steps, 0), dtype=np.float32)
                if raw is None
                else np.asarray(raw, dtype=np.float32)
            )
        return self._lazy_cache["metrics"]

    @property
    def is_done(self) -> bool:
        return self.outcome != RUNNING

    @property
    def is_terminated(self) -> bool:
        return self.outcome in TERMINAL_OUTCOMES

    @property
    def is_truncated(self) -> bool:
        return self.outcome == TIME_LIMIT

    @property
    def is_nonfinite(self) -> bool:
        return self.outcome == NONFINITE

    @property
    def terminal_obs(self) -> NDArray[np.float32]:
        return self.observation[-1]

    @property
    def terminal_critic(self) -> NDArray[np.float32]:
        return self.critic[-1]


@dataclass(frozen=True)
class TransitionBatch:
    """Flat transitions with genuine post-step successors, suited for off-policy replay buffers."""

    obs: NDArray[np.float32]
    next_obs: NDArray[np.float32]
    critic: NDArray[np.float32] | None
    next_critic: NDArray[np.float32] | None
    action: NDArray[np.float32]
    policy_mean: NDArray[np.float32] | None
    reward: NDArray[np.float32]
    outcome: NDArray[np.int64] | None
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]
    valid: NDArray[np.bool_]
    driver: NDArray[np.uint8] | None
    episode: NDArray[np.int64] | None
    episode_step: NDArray[np.int64] | None
    stream: NDArray[np.int64] | None
    policy_version: NDArray[np.int64] | None

    @property
    def size(self) -> int:
        return int(self.reward.shape[0])


@dataclass(frozen=True)
class RolloutBatch:
    """Validated window of native episode pieces with flat transition projection."""

    pieces: tuple[EpisodePiece, ...]
    num_streams: int
    first_episode: int
    policy_version: int
    window: int
    decisions: int
    ragged: bool
    advanced_seconds: float
    allocated_episode_highwater: int
    obs_dim: int
    action_dim: int
    critic_dim: int
    max_steps: int = 0
    curriculum_sums: NDArray[np.float64] | None = None

    @property
    def all_valid(self) -> bool:
        return all(bool(p.valid.all()) for p in self.pieces)

    @property
    def has_nonfinite(self) -> bool:
        return any(p.is_nonfinite or not bool(p.valid.all()) for p in self.pieces)

    @property
    def nonfinite_decisions(self) -> int:
        return sum(int((~p.valid).sum()) for p in self.pieces)

    def as_transitions(  # noqa: C901
        self,
        *,
        drop_nonfinite_episodes: bool = True,
        drop_invalid_transitions: bool = True,
        require_policy_driver: bool = False,
        include_critic: bool = True,
        include_metadata: bool = True,
    ) -> TransitionBatch:
        """Project pieces into flat ``(s_t, a_t, r_t, s_{t+1})`` transitions.

        ``next_obs`` is always the genuine post-step successor ``piece.observation[t + 1]``,
        never an autoreset observation. Safe by default for off-policy learners
        (``drop_nonfinite_episodes=True``, ``drop_invalid_transitions=True``).
        """
        non_empty = [p for p in self.pieces if p.steps > 0]
        selected: list[tuple[EpisodePiece, NDArray[np.bool_] | None]] = []
        for piece in non_empty:
            if drop_nonfinite_episodes and piece.is_nonfinite:
                continue
            mask: NDArray[np.bool_] | None = None
            if drop_invalid_transitions and not bool(piece.valid.all()):
                mask = piece.valid.copy()
            if require_policy_driver:
                pol_mask = piece.driver == DRIVER_POLICY
                if not bool(pol_mask.all()):
                    mask = pol_mask if mask is None else (mask & pol_mask)
            if mask is not None and not bool(mask.any()):
                continue
            selected.append((piece, mask))

        # Keep policy_mean as an array even if all pieces are filtered out.
        has_means = (
            all(p.policy_mean is not None for p, _ in selected)
            if selected
            else (bool(non_empty) and all(p.policy_mean is not None for p in non_empty))
        )
        if not selected:
            return TransitionBatch(
                obs=np.zeros((0, self.obs_dim), dtype=np.float32),
                next_obs=np.zeros((0, self.obs_dim), dtype=np.float32),
                critic=(
                    np.zeros((0, self.critic_dim), dtype=np.float32)
                    if include_critic
                    else None
                ),
                next_critic=(
                    np.zeros((0, self.critic_dim), dtype=np.float32)
                    if include_critic
                    else None
                ),
                action=np.zeros((0, self.action_dim), dtype=np.float32),
                policy_mean=(
                    np.zeros((0, self.action_dim), dtype=np.float32)
                    if has_means
                    else None
                ),
                reward=np.zeros((0,), dtype=np.float32),
                outcome=np.zeros((0,), dtype=np.int64) if include_metadata else None,
                terminated=np.zeros((0,), dtype=bool),
                truncated=np.zeros((0,), dtype=bool),
                valid=np.zeros((0,), dtype=bool),
                driver=np.zeros((0,), dtype=np.uint8) if include_metadata else None,
                episode=np.zeros((0,), dtype=np.int64) if include_metadata else None,
                episode_step=(
                    np.zeros((0,), dtype=np.int64) if include_metadata else None
                ),
                stream=np.zeros((0,), dtype=np.int64) if include_metadata else None,
                policy_version=(
                    np.zeros((0,), dtype=np.int64) if include_metadata else None
                ),
            )

        counts = [p.steps if m is None else int(m.sum()) for p, m in selected]
        total = sum(counts)
        obs = np.empty((total, self.obs_dim), dtype=np.float32)
        next_obs = np.empty((total, self.obs_dim), dtype=np.float32)
        critic = (
            np.empty((total, self.critic_dim), dtype=np.float32)
            if include_critic
            else None
        )
        next_critic = (
            np.empty((total, self.critic_dim), dtype=np.float32)
            if include_critic
            else None
        )
        action = np.empty((total, self.action_dim), dtype=np.float32)
        policy_mean = (
            np.empty((total, self.action_dim), dtype=np.float32) if has_means else None
        )
        reward = np.empty(total, dtype=np.float32)
        terminated = np.zeros(total, dtype=bool)
        truncated = np.zeros(total, dtype=bool)
        valid = np.empty(total, dtype=bool)

        outcome = np.full(total, RUNNING, dtype=np.int64) if include_metadata else None
        driver = np.empty(total, dtype=np.uint8) if include_metadata else None
        episode_step = np.empty(total, dtype=np.int64) if include_metadata else None

        offset = 0
        for (piece, mask), n in zip(selected, counts):
            k = piece.steps
            dst = slice(offset, offset + n)
            if mask is None:
                obs[dst] = piece.observation[:-1]
                next_obs[dst] = piece.observation[1:]
                if critic is not None and next_critic is not None:
                    critic[dst] = piece.critic[:-1]
                    next_critic[dst] = piece.critic[1:]
                action[dst] = piece.action
                if policy_mean is not None:
                    assert piece.policy_mean is not None
                    policy_mean[dst] = piece.policy_mean
                reward[dst] = piece.reward
                valid[dst] = piece.valid
                if piece.is_terminated:
                    terminated[offset + n - 1] = True
                elif piece.is_truncated:
                    truncated[offset + n - 1] = True
                if (
                    outcome is not None
                    and driver is not None
                    and episode_step is not None
                ):
                    if piece.outcome != RUNNING:
                        outcome[offset + n - 1] = piece.outcome
                    driver[dst] = piece.driver
                    episode_step[dst] = np.arange(
                        piece.t0, piece.t0 + k, dtype=np.int64
                    )
            else:
                obs[dst] = piece.observation[:-1][mask]
                next_obs[dst] = piece.observation[1:][mask]
                if critic is not None and next_critic is not None:
                    critic[dst] = piece.critic[:-1][mask]
                    next_critic[dst] = piece.critic[1:][mask]
                action[dst] = piece.action[mask]
                if policy_mean is not None:
                    assert piece.policy_mean is not None
                    policy_mean[dst] = piece.policy_mean[mask]
                reward[dst] = piece.reward[mask]
                valid[dst] = piece.valid[mask]
                if bool(mask[-1]):
                    if piece.is_terminated:
                        terminated[offset + n - 1] = True
                    elif piece.is_truncated:
                        truncated[offset + n - 1] = True
                    if outcome is not None and piece.outcome != RUNNING:
                        outcome[offset + n - 1] = piece.outcome
                if driver is not None and episode_step is not None:
                    driver[dst] = piece.driver[mask]
                    episode_step[dst] = np.arange(
                        piece.t0, piece.t0 + k, dtype=np.int64
                    )[mask]
            offset += n

        if include_metadata:
            counts_arr = np.asarray(counts, dtype=np.int64)
            episode = np.repeat(
                np.fromiter(
                    (p.episode for p, _ in selected),
                    dtype=np.int64,
                    count=len(selected),
                ),
                counts_arr,
            )
            stream = np.repeat(
                np.fromiter(
                    (p.stream for p, _ in selected), dtype=np.int64, count=len(selected)
                ),
                counts_arr,
            )
            policy_version = np.repeat(
                np.fromiter(
                    (p.policy_version for p, _ in selected),
                    dtype=np.int64,
                    count=len(selected),
                ),
                counts_arr,
            )
        else:
            episode = None
            stream = None
            policy_version = None

        return TransitionBatch(
            obs=obs,
            next_obs=next_obs,
            critic=critic,
            next_critic=next_critic,
            action=action,
            policy_mean=policy_mean,
            reward=reward,
            outcome=outcome,
            terminated=terminated,
            truncated=truncated,
            valid=valid,
            driver=driver,
            episode=episode,
            episode_step=episode_step,
            stream=stream,
            policy_version=policy_version,
        )


def _piece_from_event(
    event: Mapping[str, Any],
    *,
    stream: int,
    obs_dim: int,
    action_dim: int,
    critic_dim: int,
) -> EpisodePiece:
    steps = int(event["steps"])
    if steps < 0:
        raise ValueError(f"Negative steps {steps} in Collector record event.")
    obs = np.asarray(event["observation"], dtype=np.float32)
    if obs.shape != (steps + 1, obs_dim):
        raise ValueError(
            f"Observation shape {obs.shape} does not match expected {(steps + 1, obs_dim)}."
        )
    raw_critic = event.get("critic")
    critic = (
        np.zeros((steps + 1, critic_dim), dtype=np.float32)
        if raw_critic is None
        else np.asarray(raw_critic, dtype=np.float32)
    )
    if critic.shape != (steps + 1, critic_dim):
        raise ValueError(
            f"Critic shape {critic.shape} does not match expected {(steps + 1, critic_dim)}."
        )
    action = np.asarray(event["action"], dtype=np.float32)
    if action.shape != (steps, action_dim):
        raise ValueError(
            f"Action shape {action.shape} does not match expected {(steps, action_dim)}."
        )
    raw_mean = event.get("policy_mean")
    policy_mean = None if raw_mean is None else np.asarray(raw_mean, dtype=np.float32)
    if policy_mean is not None and policy_mean.shape != (steps, action_dim):
        raise ValueError(
            f"policy_mean shape {policy_mean.shape} does not match expected {(steps, action_dim)}."
        )
    raw_driver = event.get("driver")
    driver = (
        np.full(steps, DRIVER_POLICY, dtype=np.uint8)
        if raw_driver is None
        else np.asarray(raw_driver, dtype=np.uint8)
    )
    if driver.shape != (steps,):
        raise ValueError(
            f"driver shape {driver.shape} does not match expected {(steps,)}."
        )
    valid = np.asarray(event["transition_valid"], dtype=bool)
    if valid.shape != (steps,):
        raise ValueError(
            f"transition_valid shape {valid.shape} does not match expected {(steps,)}."
        )
    reward = np.asarray(event["reward"], dtype=np.float32)
    if reward.shape != (steps,):
        raise ValueError(
            f"reward shape {reward.shape} does not match expected {(steps,)}."
        )
    return EpisodePiece(
        stream=stream,
        episode=int(event["episode"]),
        t0=int(event["t0"]),
        steps=steps,
        policy_version=int(event["policy_version"]),
        window=int(event.get("window", -1)),
        outcome=int(event["outcome"]),
        failure=str(event.get("failure", "")),
        non_finite=str(event.get("non_finite", "")),
        observation=obs,
        critic=critic,
        action=action,
        policy_mean=policy_mean,
        driver=driver,
        valid=valid,
        reward=reward,
        advanced_seconds=float(event.get("advanced_seconds", 0.0)),
        _raw_event=event,
    )


@dataclass
class _StreamCursor:
    expected_episode: int
    expected_t0: int | None


def _event_cursor_fact(event: Mapping[str, Any]) -> _CursorFact:
    return (
        int(event["episode"]),
        int(event["t0"]),
        int(event["outcome"]),
        int(event["steps"]),
    )


def _validate_stream_pieces(
    stream: int,
    pieces_s: Sequence[EpisodePiece],
    *,
    num_streams: int,
    cursor: _StreamCursor | None,
) -> tuple[int, _StreamCursor | None]:
    prev_episode = -1
    prev_outcome = RUNNING
    steps = 0
    for idx, piece in enumerate(pieces_s):
        if idx == 0:
            if cursor is not None:
                if piece.episode != cursor.expected_episode:
                    raise ValueError(
                        f"Stream {stream} expected episode {cursor.expected_episode}, "
                        f"got {piece.episode}."
                    )
                if cursor.expected_t0 is None:
                    if piece.t0 < 0:
                        raise ValueError(
                            f"Stream {stream} episode {piece.episode} expected "
                            f"non-negative t0, got t0={piece.t0}."
                        )
                elif piece.t0 != cursor.expected_t0:
                    raise ValueError(
                        f"Stream {stream} episode {piece.episode} expected "
                        f"t0={cursor.expected_t0}, got t0={piece.t0}."
                    )
        else:
            expected_next_ep = prev_episode + num_streams
            if piece.episode != expected_next_ep:
                raise ValueError(
                    f"Stream {stream} delivered out-of-order episode {piece.episode}; "
                    f"expected {expected_next_ep}."
                )
            if prev_outcome == RUNNING:
                raise ValueError(
                    f"Stream {stream} emitted another piece in the same window "
                    f"after RUNNING episode {prev_episode}."
                )
            if piece.t0 != 0:
                raise ValueError(
                    f"Stream {stream} new episode {piece.episode} started at "
                    f"t0={piece.t0}, expected 0."
                )
        prev_episode = piece.episode
        prev_outcome = piece.outcome
        steps += piece.steps

    next_cursor = cursor
    if pieces_s and cursor is not None:
        last = pieces_s[-1]
        next_cursor = (
            _StreamCursor(last.episode + num_streams, 0)
            if last.is_done
            else _StreamCursor(last.episode, last.t0 + last.steps)
        )
    return steps, next_cursor


def _group_events_by_stream(
    events: Sequence[Mapping[str, Any]],
    *,
    num_streams: int,
    first_episode: int,
    obs_dim: int,
    action_dim: int,
    critic_dim: int,
    expected_policy_version: int,
) -> tuple[list[list[EpisodePiece]], int]:
    per_stream: list[list[EpisodePiece]] = [[] for _ in range(num_streams)]
    total_decisions = 0
    for event in events:
        ep = int(event["episode"])
        offset = ep - first_episode
        if offset < 0:
            raise ValueError(
                f"Episode {ep} precedes configured first_episode {first_episode}."
            )
        stream = offset % num_streams
        piece = _piece_from_event(
            event,
            stream=stream,
            obs_dim=obs_dim,
            action_dim=action_dim,
            critic_dim=critic_dim,
        )
        if piece.policy_version != expected_policy_version:
            raise ValueError(
                f"Piece episode={piece.episode} policy_version {piece.policy_version} "
                f"!= expected {expected_policy_version}."
            )
        per_stream[stream].append(piece)
        total_decisions += piece.steps
    return per_stream, total_decisions


def _advance_cursors_best_effort(
    facts: Sequence[_CursorFact],
    cursors: list[_StreamCursor],
    *,
    num_streams: int,
    first_episode: int,
) -> None:
    """Update stream cursors from 4-scalar cursor facts after an aborted/rejected window."""
    latest_per_stream: list[_CursorFact | None] = [None] * num_streams
    for fact in facts:
        ep, t0, _, _ = fact
        offset = ep - first_episode
        if offset < 0:
            continue
        s = offset % num_streams
        cur = latest_per_stream[s]
        if cur is None or (ep, t0) > (cur[0], cur[1]):
            latest_per_stream[s] = fact
    for s, fact in enumerate(latest_per_stream):
        if fact is None:
            continue
        ep, t0, outcome, steps = fact
        if outcome != RUNNING:
            cursors[s] = _StreamCursor(ep + num_streams, 0)
        else:
            cursors[s] = _StreamCursor(ep, t0 + steps)


def _accumulate_curriculum_sums(
    per_stream: Sequence[Sequence[EpisodePiece]],
    *,
    curriculum_dim: int,
    stream_steps: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Sum per-step curriculum contributions across streams to match ``Grid.curriculum.sum(axis=1)``."""
    max_t = int(stream_steps.max()) if len(per_stream) > 0 else 0
    sums = np.zeros((max_t, curriculum_dim), dtype=np.float64)
    for pieces in per_stream:
        cursor = 0
        for piece in pieces:
            if piece.steps > 0 and piece.outcome != RUNNING:
                raw = piece._raw_event.get("curriculum")
                if raw is None:
                    raise ValueError(
                        f"Episode {piece.episode} omitted curriculum array for curriculum_dim={curriculum_dim}."
                    )
                arr = np.asarray(raw, dtype=np.float64)
                if arr.shape != (curriculum_dim,):
                    raise ValueError(
                        f"Episode {piece.episode} curriculum shape {arr.shape} != {(curriculum_dim,)}."
                    )
                sums[cursor + piece.steps - 1] += arr
            cursor += piece.steps
    return sums


def assemble_rollout_batch(
    events: Sequence[Mapping[str, Any]],
    complete: Mapping[str, Any],
    *,
    num_streams: int,
    first_episode: int,
    obs_dim: int,
    action_dim: int,
    critic_dim: int,
    expected_policy_version: int,
    expected_steps_per_stream: int | None = None,
    allow_ragged: bool = False,
    stream_cursors: list[_StreamCursor] | None = None,
    max_steps: int = 0,
    curriculum_dim: int = 0,
) -> RolloutBatch:
    """Validate drained record/complete events and build a piece-native ``RolloutBatch``."""
    status = str(complete.get("status", ""))
    if status != "complete":
        raise RuntimeError(
            f"Collector window ended with status={status!r}: {complete.get('failure', '')}"
        )
    complete_version = int(complete["policy_version"])
    if complete_version != expected_policy_version:
        raise ValueError(
            f"Window complete policy_version {complete_version} != expected {expected_policy_version}."
        )

    per_stream, total_decisions = _group_events_by_stream(
        events,
        num_streams=num_streams,
        first_episode=first_episode,
        obs_dim=obs_dim,
        action_dim=action_dim,
        critic_dim=critic_dim,
        expected_policy_version=expected_policy_version,
    )
    reported_decisions = int(complete["decisions"])
    if total_decisions != reported_decisions:
        raise ValueError(
            f"Delivered decisions {total_decisions} != Complete.decisions {reported_decisions}."
        )

    cursors = (
        [_StreamCursor(c.expected_episode, c.expected_t0) for c in stream_cursors]
        if stream_cursors is not None
        else None
    )
    ordered_pieces: list[EpisodePiece] = []
    stream_steps = np.zeros(num_streams, dtype=np.int64)
    for s in range(num_streams):
        steps_s, next_cursor = _validate_stream_pieces(
            s,
            per_stream[s],
            num_streams=num_streams,
            cursor=None if cursors is None else cursors[s],
        )
        stream_steps[s] = steps_s
        if cursors is not None and next_cursor is not None:
            cursors[s] = next_cursor
        ordered_pieces.extend(per_stream[s])

    if not allow_ragged:
        if expected_steps_per_stream is None:
            if num_streams > 0 and not (stream_steps == stream_steps[0]).all():
                raise ValueError(
                    f"Non-ragged window has unequal stream counts: {stream_steps.tolist()}."
                )
        elif not (stream_steps == expected_steps_per_stream).all():
            raise ValueError(
                f"Streams received {stream_steps.tolist()} decisions; "
                f"expected {expected_steps_per_stream} per stream."
            )

    if stream_cursors is not None and cursors is not None:
        stream_cursors[:] = cursors

    curriculum_sums = (
        _accumulate_curriculum_sums(
            per_stream,
            curriculum_dim=curriculum_dim,
            stream_steps=stream_steps,
        )
        if curriculum_dim > 0
        else None
    )

    return RolloutBatch(
        pieces=tuple(ordered_pieces),
        num_streams=num_streams,
        first_episode=first_episode,
        policy_version=complete_version,
        window=int(complete.get("window", -1)),
        decisions=reported_decisions,
        ragged=allow_ragged,
        advanced_seconds=float(complete.get("advanced_seconds", 0.0)),
        allocated_episode_highwater=int(
            complete.get("allocated_training_episode_highwater", -1)
        ),
        obs_dim=obs_dim,
        action_dim=action_dim,
        critic_dim=critic_dim,
        max_steps=max_steps,
        curriculum_sums=curriculum_sums,
    )


class RolloutSampler:
    """Owns one C++ ``Collector`` and produces validated ``common.Grid`` or ``RolloutBatch`` windows."""

    def __init__(
        self,
        lab_path: str,
        *,
        num_streams: int,
        workers: int,
        seed: int = 0,
        first_episode: int = 0,
        record: Sequence[str] | None = None,
        variant: str = "train",
        cameras: bool = False,
        track_curricula: bool = False,
        event_timeout_s: float = DEFAULT_EVENT_TIMEOUT_S,
        collector_factory: Callable[..., Any] | None = None,
    ) -> None:
        if num_streams < 1:
            raise ValueError("`num_streams` must be at least 1.")
        if workers < 1:
            raise ValueError("`workers` must be at least 1.")
        if first_episode < 0 or first_episode >= EVAL_FIRST:
            raise ValueError(
                f"Training `first_episode` must be in [0, EVAL_FIRST={EVAL_FIRST}), "
                f"got {first_episode}."
            )

        factory = collector_factory or superdex_lab_py.Collector
        ctor_kwargs: dict[str, Any] = {
            "threads": workers,
            "seed": seed,
            "record": list(record) if record is not None else None,
            "variant": variant,
        }
        if cameras:
            ctor_kwargs["cameras"] = True
        self._collector: Any = factory(lab_path, **ctor_kwargs)
        self.spec: SamplerSpec = SamplerSpec.of(self._collector)
        self.num_streams: int = num_streams
        self.first_episode: int = first_episode
        self.event_timeout_s: float = event_timeout_s
        self._track_curricula: bool = track_curricula
        self._curriculum_tracker: CurriculumTracker = CurriculumTracker(
            self._collector, total_envs=num_streams
        )
        if self.spec.curriculum_names and not track_curricula:
            logger.warning(
                "Lab declares curricula %s, but track_curricula=False; globals will stay "
                "at defaults unless track_curricula=True is passed.",
                self.spec.curriculum_names,
            )
        self._stream_open: bool = False
        self._closed: bool = False
        self._poisoned: bool = False
        self._unrecoverable: bool = False
        self._next_version: int = 1
        self._in_flight_version: int | None = None
        self._in_flight_steps: int | None = None
        self._in_flight_ragged: bool = False
        self._in_flight_mode: str | None = None
        self._needs_drain: bool = False
        self._in_flight_events: list[Mapping[str, Any]] = []
        self._in_flight_cursor_facts: list[_CursorFact] = []
        initial_t0: int | None = None if self.spec.random_initial_step else 0
        self._cursors: list[_StreamCursor] = [
            _StreamCursor(first_episode + s, initial_t0) for s in range(num_streams)
        ]

    @property
    def closed(self) -> bool:
        return self._closed

    def is_initial_stream_episode(self, episode: int, t0: int) -> bool:
        """True if ``(episode, t0)`` is a valid random-initial-step stream start."""
        return (
            self.spec.random_initial_step
            and self.first_episode <= episode < self.first_episode + self.num_streams
            and t0 > 0
        )

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    def __enter__(self) -> RolloutSampler:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            try:
                self._collector.close()
            finally:
                self._closed = True
                self._poisoned = False
                self._unrecoverable = False
                self._in_flight_version = None
                self._in_flight_steps = None
                self._in_flight_ragged = False
                self._in_flight_mode = None
                self._needs_drain = False
                self._in_flight_events.clear()
                self._in_flight_cursor_facts.clear()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("RolloutSampler is closed.")

    def _require_healthy(self) -> None:
        self._require_open()
        if self._poisoned:
            raise RuntimeError(
                "RolloutSampler is poisoned after a failed or timed-out window; "
                "call abort_window() to recover or close() and rebuild."
            )

    def _clear_in_flight(self) -> None:
        self._in_flight_version = None
        self._in_flight_steps = None
        self._in_flight_ragged = False
        self._in_flight_mode = None
        self._in_flight_events = []
        self._in_flight_cursor_facts = []

    def _install_policy(self, policy: NativePolicy) -> int:
        version = policy.version if policy.version is not None else self._next_version
        self._next_version = max(self._next_version, version + 1)
        kwargs: dict[str, Any] = {
            "action_std": list(policy.action_std),
            "expert_fraction": policy.expert_fraction,
            "version": version,
            "sample": policy.sample,
            "teacher_policy": policy.teacher_policy,
            "mlp": policy.mlp,
            "tanh_scale": list(policy.tanh_scale),
        }
        if policy.batched is not None:
            kwargs["batched"] = policy.batched
        if policy.teacher_episode_fraction != 0.0:
            kwargs["teacher_episode_fraction"] = policy.teacher_episode_fraction
        self._collector.set_policy(policy.path, **kwargs)
        return version

    def set_globals(self, values: Mapping[str, float]) -> None:
        """Push global parameter values (e.g. curricula) before the next window."""
        self._require_healthy()
        if self._in_flight_version is not None:
            raise RuntimeError("Cannot call set_globals while a window is in flight.")
        parsed = {str(k): float(v) for k, v in values.items()}
        self._collector.set_globals(parsed)
        self._curriculum_tracker.curriculum.update(parsed)

    def pool_curricula(
        self,
        values: Sequence[float],
        step_sums: Sequence[float],
        common_step: int,
        envs: int,
        previous_common_step: int,
    ) -> list[float]:
        """Pool curriculum contributions using the common clock before and after the window."""
        self._require_healthy()
        return list(
            self._collector.pool_curricula(
                list(values), list(step_sums), common_step, envs, previous_common_step
            )
        )

    def step_curricula_sums(
        self,
        sums: NDArray[np.floating] | None,
        *,
        decisions: int,
        total_envs: int | None = None,
        reduce_sums: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    ) -> dict[str, float]:
        """Pool pre-accumulated ``[T, C]`` curriculum sums and push updated globals."""
        self._require_healthy()
        if self._in_flight_version is not None:
            raise RuntimeError(
                "Cannot call step_curricula while a window is in flight."
            )
        if reduce_sums is not None and total_envs is None:
            raise ValueError(
                "Passing `reduce_sums` requires explicit global `decisions` and "
                "`total_envs` so all ranks share one decision clock."
            )
        if not self._curriculum_tracker.has_curricula:
            return self._curriculum_tracker.step(
                None, decisions=decisions, total_envs=total_envs
            )
        if not self._track_curricula:
            raise RuntimeError(
                "step_curricula() requires RolloutSampler(..., track_curricula=True) on curriculum labs."
            )
        return self._curriculum_tracker.step(
            sums,
            decisions=decisions,
            total_envs=total_envs,
            reduce_sums=reduce_sums,
        )

    def step_curricula(
        self,
        source: Grid | RolloutBatch,
        *,
        reduce_sums: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
        total_envs: int | None = None,
        decisions: int | None = None,
    ) -> dict[str, float]:
        """Pool curriculum contributions from ``source`` (``Grid`` or ``RolloutBatch``) and push globals."""
        if reduce_sums is not None and (decisions is None or total_envs is None):
            raise ValueError(
                "Passing `reduce_sums` requires explicit global `decisions` and "
                "`total_envs` so all ranks share one decision clock."
            )
        if isinstance(source, Grid):
            n_dec = int(source.lengths.sum()) if decisions is None else decisions
            if not self._curriculum_tracker.has_curricula:
                return self.step_curricula_sums(
                    None, decisions=n_dec, total_envs=total_envs
                )
            if not self._track_curricula:
                raise RuntimeError(
                    "step_curricula() requires RolloutSampler(..., track_curricula=True) on curriculum labs."
                )
            if source.curriculum.shape[2] != len(self.spec.curriculum_names):
                raise ValueError(
                    f"Grid has curriculum width {source.curriculum.shape[2]}, "
                    f"expected {len(self.spec.curriculum_names)}."
                )
            sums: NDArray[np.float64] | None = source.curriculum.sum(
                axis=1, dtype=np.float64
            )
        else:
            n_dec = source.decisions if decisions is None else decisions
            if not self._curriculum_tracker.has_curricula:
                return self.step_curricula_sums(
                    None, decisions=n_dec, total_envs=total_envs
                )
            if not self._track_curricula:
                raise RuntimeError(
                    "step_curricula() requires RolloutSampler(..., track_curricula=True) on curriculum labs."
                )
            if source.curriculum_sums is None:
                raise ValueError(
                    "RolloutBatch has no curriculum_sums; collect with track_curricula=True."
                )
            sums = source.curriculum_sums
        return self.step_curricula_sums(
            sums,
            decisions=n_dec,
            total_envs=total_envs,
            reduce_sums=reduce_sums,
        )

    def curriculum_state(self) -> dict[str, Any]:
        """Return checkpointable ``{common_step_counter, curriculum}`` state matching ``Runner``."""
        return self._curriculum_tracker.state_dict()

    def load_curriculum_state(
        self, state: Mapping[str, Any], *, total_envs: int | None = None
    ) -> None:
        """Restore curriculum state and push declared globals to the Collector."""
        self._require_healthy()
        if self._in_flight_version is not None:
            raise RuntimeError(
                "Cannot call load_curriculum_state while a window is in flight."
            )
        self._curriculum_tracker.load_state_dict(
            state, push=True, total_envs=total_envs
        )

    def start_window(
        self,
        policy: NativePolicy,
        steps_per_stream: int,
        *,
        balance_from: int = 0,
    ) -> int:
        """Install ``policy`` and start an asynchronous rollout window; returns policy version."""
        self._require_healthy()
        if steps_per_stream < 1:
            raise ValueError("`steps_per_stream` must be at least 1.")
        if self._in_flight_version is not None:
            raise RuntimeError("A rollout window is already in flight.")
        version = self._install_policy(policy)
        if not self._stream_open:
            self._collector.open_stream(self.first_episode, self.num_streams)
            self._stream_open = True
        self._collector.start_window(steps_per_stream, balance_from=balance_from)
        self._in_flight_version = version
        self._in_flight_steps = steps_per_stream
        self._in_flight_ragged = balance_from > 0
        self._in_flight_mode = "train"
        self._needs_drain = True
        self._in_flight_events = []
        self._in_flight_cursor_facts = []
        return version

    def stop_window(self) -> bool:
        """Request early ragged completion of the currently running window."""
        self._require_open()
        stopped = bool(self._collector.stop_window())
        if stopped:
            self._in_flight_ragged = True
        return stopped

    def abort_window(self, *, timeout_s: float = 30.0) -> None:
        """Stop and drain any in-flight or poisoned window, resyncing training stream cursors."""
        self._require_open()
        if self._unrecoverable or self._collector.closed:
            self.close()
            raise RuntimeError(
                "Underlying Collector failed or closed; RolloutSampler cannot recover."
            )
        if not self._needs_drain:
            self._clear_in_flight()
            self._poisoned = False
            return
        mode = self._in_flight_mode
        stop_exc: Exception | None = None
        if mode in ("train", "grid"):
            try:
                self._collector.stop_window()
            except Exception as exc:
                stop_exc = exc
                logger.warning(
                    "Collector.stop_window() raised during abort_window: %s", exc
                )
        try:
            _, complete = self._drain(timeout_s, collect_raw=False)
        except BaseException as drain_exc:
            self._poisoned = True
            if stop_exc is not None:
                raise drain_exc from stop_exc
            raise
        if complete.get("status") == "complete":
            if mode in ("train", "grid"):
                facts = list(self._in_flight_cursor_facts)
                if self._in_flight_events:
                    facts.extend(_event_cursor_fact(e) for e in self._in_flight_events)
                _advance_cursors_best_effort(
                    facts,
                    self._cursors,
                    num_streams=self.num_streams,
                    first_episode=self.first_episode,
                )
            self._clear_in_flight()
            self._poisoned = False
        else:
            self._unrecoverable = True
            self.close()
            raise RuntimeError(
                f"Collector ended with status={complete.get('status')!r} during abort_window; closed sampler."
            )

    def finish_grid(  # noqa: C901
        self,
        *,
        timeout_s: float | None = None,
        bootstrap_done_at_max_steps: bool = False,
    ) -> Grid:
        """Drain the in-flight window incrementally into a ``common.Grid``.

        Assembles arrays inside ``_drain()`` while retaining only 4-scalar cursor facts
        per event so every ``EpisodeRecord`` capsule is freed immediately as soon as
        ``Grid.place()`` returns. Refuses ragged windows (non-ragged PPO contract).
        """
        self._require_healthy()
        if self._in_flight_version is None or self._in_flight_steps is None:
            raise RuntimeError("No rollout window is in flight.")
        if self._in_flight_ragged:
            raise ValueError("finish_grid() does not support ragged windows.")

        expected_version = self._in_flight_version
        expected_steps = self._in_flight_steps
        effective_timeout = self.event_timeout_s if timeout_s is None else timeout_s
        self._in_flight_mode = "grid"

        curriculum_terms = (
            (0, 0, len(self.spec.curriculum_names))
            if self._track_curricula and self.spec.curriculum_names
            else None
        )
        grid = Grid(
            steps=expected_steps,
            first_episode=self.first_episode,
            observation=self.spec.observation,
            envs=self.num_streams,
            action_dim=self.spec.action_dim,
            critic_dim=self.spec.critic_dim,
            terms=curriculum_terms,
            max_steps=self.spec.max_steps,
            store_policy_mean=True,
            store_driver=True,
            store_terminal=True,
            bootstrap_done_at_max_steps=bootstrap_done_at_max_steps,
        )
        pending_cursors = [
            _StreamCursor(c.expected_episode, c.expected_t0) for c in self._cursors
        ]
        total_decisions = 0

        def _place_event(event: Mapping[str, Any]) -> None:
            nonlocal total_decisions
            ep = int(event["episode"])
            t0 = int(event["t0"])
            k = int(event["steps"])
            outcome = int(event["outcome"])
            ver = int(event["policy_version"])
            if ver != expected_version:
                raise ValueError(
                    f"Piece episode={ep} policy_version {ver} != expected {expected_version}."
                )
            offset = ep - self.first_episode
            if offset < 0:
                raise ValueError(
                    f"Episode {ep} precedes configured first_episode {self.first_episode}."
                )
            s = offset % self.num_streams
            cur = pending_cursors[s]
            if ep != cur.expected_episode:
                raise ValueError(
                    f"Stream {s} expected episode {cur.expected_episode}, got {ep}."
                )
            if cur.expected_t0 is None:
                if t0 < 0:
                    raise ValueError(
                        f"Stream {s} episode {ep} expected non-negative t0, got t0={t0}."
                    )
            elif t0 != cur.expected_t0:
                raise ValueError(
                    f"Stream {s} episode {ep} expected t0={cur.expected_t0}, got t0={t0}."
                )
            grid.place(s, event)
            pending_cursors[s] = (
                _StreamCursor(ep + self.num_streams, 0)
                if outcome != RUNNING
                else _StreamCursor(ep, t0 + k)
            )
            total_decisions += k

        complete: Mapping[str, Any] | None = None
        try:
            _, complete = self._drain(
                effective_timeout,
                on_raw_event=_place_event,
                collect_raw=False,
            )
            status = str(complete.get("status", ""))
            if status != "complete":
                raise RuntimeError(
                    f"Collector window ended with status={status!r}: {complete.get('failure', '')}"
                )
            complete_version = int(complete["policy_version"])
            if complete_version != expected_version:
                raise ValueError(
                    f"Window complete policy_version {complete_version} != expected {expected_version}."
                )
            reported_decisions = int(complete["decisions"])
            if total_decisions != reported_decisions:
                raise ValueError(
                    f"Delivered decisions {total_decisions} != Complete.decisions {reported_decisions}."
                )
            grid.finish(expected_steps)
            grid.policy_version = complete_version
        except BaseException:
            if complete is not None:
                if complete.get("status") == "complete":
                    _advance_cursors_best_effort(
                        self._in_flight_cursor_facts,
                        self._cursors,
                        num_streams=self.num_streams,
                        first_episode=self.first_episode,
                    )
                    self._clear_in_flight()
                else:
                    self._unrecoverable = True
            self._poisoned = True
            raise

        self._cursors[:] = pending_cursors
        self._clear_in_flight()
        return grid

    def sample_grid(
        self,
        policy: NativePolicy,
        steps_per_stream: int,
        *,
        timeout_s: float | None = None,
        bootstrap_done_at_max_steps: bool = False,
    ) -> Grid:
        """Blocking convenience wrapper: install ``policy``, run ``T`` steps/stream, return ``Grid``."""
        self.start_window(policy, steps_per_stream)
        return self.finish_grid(
            timeout_s=timeout_s,
            bootstrap_done_at_max_steps=bootstrap_done_at_max_steps,
        )

    def finish_window(
        self,
        *,
        timeout_s: float | None = None,
        allow_ragged: bool | None = None,
        on_event: Callable[[EpisodePiece], None] | None = None,
    ) -> RolloutBatch:
        """Drain the in-flight window to its terminal ``Complete`` event and validate it."""
        self._require_healthy()
        if self._in_flight_version is None:
            raise RuntimeError("No rollout window is in flight.")
        expected_version = self._in_flight_version
        expected_steps = self._in_flight_steps
        ragged = self._in_flight_ragged if allow_ragged is None else allow_ragged
        effective_timeout = self.event_timeout_s if timeout_s is None else timeout_s

        events: list[Mapping[str, Any]] = []
        complete: Mapping[str, Any] | None = None
        try:
            events, complete = self._drain(
                effective_timeout, on_event=on_event, collect_raw=True
            )
            batch = assemble_rollout_batch(
                events,
                complete,
                num_streams=self.num_streams,
                first_episode=self.first_episode,
                obs_dim=self.spec.observation_dim,
                action_dim=self.spec.action_dim,
                critic_dim=self.spec.critic_dim,
                expected_policy_version=expected_version,
                expected_steps_per_stream=None if ragged else expected_steps,
                allow_ragged=ragged,
                stream_cursors=self._cursors,
                max_steps=self.spec.max_steps,
                curriculum_dim=(
                    len(self.spec.curriculum_names) if self._track_curricula else 0
                ),
            )
        except BaseException:
            if complete is not None:
                if complete.get("status") == "complete":
                    facts = [_event_cursor_fact(e) for e in events]
                    _advance_cursors_best_effort(
                        facts,
                        self._cursors,
                        num_streams=self.num_streams,
                        first_episode=self.first_episode,
                    )
                    self._clear_in_flight()
                else:
                    self._unrecoverable = True
            self._poisoned = True
            raise

        self._clear_in_flight()
        return batch

    def sample(
        self,
        policy: NativePolicy,
        steps_per_stream: int,
        *,
        timeout_s: float | None = None,
        on_event: Callable[[EpisodePiece], None] | None = None,
    ) -> RolloutBatch:
        """Blocking convenience wrapper: install ``policy``, run ``T`` steps/stream, return batch."""
        self.start_window(policy, steps_per_stream)
        return self.finish_window(
            timeout_s=timeout_s, allow_ragged=False, on_event=on_event
        )

    def evaluate(
        self,
        policy: NativePolicy,
        first_episode: int = EVAL_FIRST,
        count: int = 1,
        *,
        timeout_s: float | None = None,
    ) -> tuple[EpisodePiece, ...]:
        """Run isolated finite evaluation episodes ``[first_episode, first_episode + count)``."""
        self._require_healthy()
        if count < 1:
            raise ValueError("`count` must be at least 1.")
        if first_episode < EVAL_FIRST:
            raise ValueError(
                f"Evaluation `first_episode` must be >= EVAL_FIRST ({EVAL_FIRST}) "
                f"to avoid colliding with training streams, got {first_episode}."
            )
        if self._in_flight_version is not None:
            raise RuntimeError("Cannot evaluate while a training window is in flight.")
        version = self._install_policy(policy)
        self._collector.start(first_episode, count)
        self._in_flight_mode = "eval"
        self._needs_drain = True
        self._in_flight_events = []
        self._in_flight_cursor_facts = []
        try:
            events, complete = self._drain(
                self.event_timeout_s if timeout_s is None else timeout_s,
                collect_raw=True,
            )
        except BaseException:
            self._poisoned = True
            raise
        self._clear_in_flight()
        if complete.get("status") != "complete":
            self._unrecoverable = True
            self._poisoned = True
            raise RuntimeError(
                f"Evaluation ended with status={complete.get('status')!r}: {complete.get('failure', '')}"
            )
        if int(complete["policy_version"]) != version:
            raise ValueError(
                f"Evaluation policy_version {complete['policy_version']} != expected {version}."
            )
        pieces = [
            _piece_from_event(
                e,
                stream=-1,
                obs_dim=self.spec.observation_dim,
                action_dim=self.spec.action_dim,
                critic_dim=self.spec.critic_dim,
            )
            for e in events
        ]
        pieces.sort(key=lambda p: (p.episode, p.t0))
        return tuple(pieces)

    def _drain(
        self,
        timeout_s: float,
        *,
        on_event: Callable[[EpisodePiece], None] | None = None,
        on_raw_event: Callable[[Mapping[str, Any]], None] | None = None,
        collect_raw: bool = True,
    ) -> tuple[list[Mapping[str, Any]], Mapping[str, Any]]:
        events = self._in_flight_events
        cursor_facts = self._in_flight_cursor_facts
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                if getattr(self._collector, "closed", False):
                    raise RuntimeError(
                        "Collector closed unexpectedly before completing window."
                    )
                raise TimeoutError(
                    f"Collector window did not complete within {timeout_s:.1f}s."
                )
            event = self._collector.pop_event(timeout=remaining)
            if event is None:
                if getattr(self._collector, "closed", False):
                    raise RuntimeError(
                        "Collector closed unexpectedly before completing window."
                    )
                raise TimeoutError(
                    f"Collector window did not complete within {timeout_s:.1f}s."
                )
            if event["kind"] == "complete":
                self._needs_drain = False
                return events, event
            if collect_raw:
                events.append(event)
            else:
                cursor_facts.append(_event_cursor_fact(event))
            if on_raw_event is not None:
                on_raw_event(event)
            if on_event is not None:
                ep = int(event["episode"])
                stream = (
                    (ep - self.first_episode) % self.num_streams
                    if ep >= self.first_episode
                    else -1
                )
                on_event(
                    _piece_from_event(
                        event,
                        stream=stream,
                        obs_dim=self.spec.observation_dim,
                        action_dim=self.spec.action_dim,
                        critic_dim=self.spec.critic_dim,
                    )
                )
