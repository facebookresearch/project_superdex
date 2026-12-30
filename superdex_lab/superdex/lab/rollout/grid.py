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

"""A Collector window as a ``[T, N]`` grid: ``T`` decisions of each of ``N`` streams.

``open_stream(first, N)`` allocates stream s the episodes first+s, first+s+N, ..., and a window
gives every stream the same number of decisions, as one or more episode pieces in order (a global
budget's stop ends each stream where it was instead: a ragged window, whose rows past a stream's
end are invalid). A piece has T' decisions and T'+1 genuine states: its last row is the final
successor even when the episode ended, so ``final_obs`` is never a reset state.

The grid carries transitions (``obs`` rows, post-reset after a done, ``done``, ``time_out``,
``reward``) plus optional C++ terms (``term_rewards``, ``metrics``, ``curriculum``) and optional
per-decision ``policy_mean``, ``driver``, and mid-window ``terminal_obs``/``terminal_critic``
copies (each opt-in so callers that do not read them pay zero allocation and zero capsule retention).

The grid and the episode pieces (records.Window, for off-policy learners) treat two cases
differently, both defensibly:
- a non-finite episode: the grid drops only its last decision (``invalid``), the pieces drop the
  whole episode;
- a success or failure on the last allowed decision: with ``bootstrap_done_at_max_steps=True``
  (RSL-RL / mjlab default) the grid bootstraps it as a time-out (``time_out``); with
  ``bootstrap_done_at_max_steps=False`` (Gymnasium / CleanRL convention) only ``TIME_LIMIT`` sets
  ``time_out``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from superdex.lab import (
    DRIVER_EXPERT,
    DRIVER_POLICY,
    DRIVER_SCRIPTED,
    FAILURE,
    NONFINITE,
    RUNNING,
    SUCCESS,
    TIME_LIMIT,
)

EVAL_FIRST: int = 1 << 60
"""The first evaluation episode ID, past every rank's training IDs."""

OUTCOME_NAMES: dict[int, str] = {
    RUNNING: "running",
    SUCCESS: "success",
    TIME_LIMIT: "time_limit",
    NONFINITE: "nonfinite",
    FAILURE: "failure",
}

_VALID_OUTCOMES: tuple[int, ...] = tuple(OUTCOME_NAMES)
_VALID_DRIVERS: tuple[int, ...] = (DRIVER_POLICY, DRIVER_EXPERT, DRIVER_SCRIPTED)
_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1


def check_int(
    name: str,
    val: Any,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be int, got {type(val).__name__}")
    out = int(val)
    if out < _INT64_MIN or out > _INT64_MAX:
        raise ValueError(f"{name} value {out} overflows signed int64")
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {out}")
    return out


def _check_finite(name: str, arr: np.ndarray, mask: np.ndarray) -> None:
    if np.issubdtype(arr.dtype, np.floating) and bool(mask.any()):
        if not bool(np.isfinite(arr[mask]).all()):
            raise ValueError(f"{name} contains non-finite value on valid transition")


def _check_arr(
    name: str, val: Any, dtype: Any, spec: tuple[int, ...] | int
) -> np.ndarray:
    if not isinstance(val, np.ndarray) or val.dtype != np.dtype(dtype):
        raise ValueError(f"{name} must be {np.dtype(dtype)} ndarray")
    bad = val.ndim != spec if isinstance(spec, int) else val.shape != spec
    if bad:
        raise ValueError(f"{name} shape {val.shape} invalid")
    return val


_CORE_PER_DECISION: tuple[str, ...] = (
    "obs",
    "action",
    "critic",
    "outcome",
    "episode_step",
    "valid",
    "reward",
)
_TERM_PER_DECISION: tuple[str, ...] = (
    "term_rewards",
    "metrics",
    "curriculum",
)
_OPTIONAL_PER_DECISION: tuple[str, ...] = (
    "policy_mean",
    "driver",
)


@dataclass(frozen=True)
class _ChannelSlot:
    """Declarative mapping from a built-in channel key to its ``Grid`` attribute contract."""

    dtype: Any
    ndim: int
    sequence: bool = False
    dim_attr: str = ""
    flags: tuple[str, ...] = ()
    group: tuple[str, ...] = ()
    match_shape_attr: str = ""
    valid_values: tuple[int, ...] = ()
    finite_mask: str = "valid"


_BUILTIN_CHANNELS: dict[str, _ChannelSlot] = {
    "critic": _ChannelSlot(np.float32, 3, sequence=True, dim_attr="critic_dim"),
    "policy_mean": _ChannelSlot(
        np.float32,
        3,
        flags=("_store_policy_mean", "has_policy_mean"),
        match_shape_attr="action",
    ),
    "driver": _ChannelSlot(
        np.uint8,
        2,
        flags=("_store_driver", "has_driver"),
        valid_values=_VALID_DRIVERS,
        finite_mask="",
    ),
    **{
        k: _ChannelSlot(
            np.float32,
            3,
            flags=("_store_terms",),
            group=_TERM_PER_DECISION,
            finite_mask="",
        )
        for k in _TERM_PER_DECISION
    },
}


@dataclass(frozen=True)
class Piece:
    stream: int
    start: int
    steps: int
    outcome: int
    failure: str = ""
    episode: int = 0
    t0: int = 0
    non_finite: str = ""
    """For a non-finite ending, which value was not finite: ``action[i]``, ``targets: ...`` or
    ``state: ...``."""
    solver: Mapping[str, Any] | None = None
    """For an ended episode, its solver stats (the record's ``solver``, TaskEpisodeResult::solver:
    capped Newton steps and their residuals); None before the end."""


class Grid:
    """One window's decisions by time and stream, filled event by event as the Collector delivers
    them, so assembly overlaps collection. With a critic channel (``critic_dim`` > 0), ``critic``
    holds each decision's critic row and ``final_critic`` each stream's last successor's.
    """

    def __init__(
        self,
        steps: int,
        first_episode: int,
        observation: Sequence[tuple[str, int]],
        envs: int,
        action_dim: int,
        critic_dim: int = 0,
        terms: tuple[int, int, int] | None = None,
        max_steps: int = 0,
        *,
        wide: bool = True,
        store_policy_mean: bool = False,
        store_driver: bool = False,
        store_terminal: bool = False,
        bootstrap_done_at_max_steps: bool = True,
        episode_stride: int = 1,
    ) -> None:
        """``terms``: ``(rewards, metrics, curricula)`` widths, or ``None`` to skip allocating and
        writing term arrays. ``max_steps``: the decisions an episode may take (0: unknown).
        ``wide=False`` collects scalar telemetry without actor, critic or action buffers.
        ``store_policy_mean``, ``store_driver``, and ``store_terminal`` are opt-in so callers that
        do not read them pay zero memory and zero capsule retention.
        """
        self.steps, self.envs, self.first_episode = steps, envs, first_episode
        if episode_stride < 1:
            raise ValueError("episode_stride must be positive")
        self.episode_stride = episode_stride
        self.max_steps = max_steps
        self.wide = wide
        self.observation_dim = sum(w for _, w in observation)
        self.action_dim = action_dim
        self._bootstrap_done_at_max_steps = bootstrap_done_at_max_steps
        obs_dim = self.observation_dim if wide else 0
        shape = (steps, envs)
        self.obs = np.zeros((*shape, obs_dim), np.float32)
        self._next_obs: np.ndarray | None = None
        self._reset_next_obs: dict[tuple[int, int], np.ndarray] = {}
        self.final_obs = np.zeros((envs, obs_dim), np.float32)
        """Each stream's last decision's successor observation; the returns bootstrap from it."""
        self.action = np.zeros((*shape, action_dim if wide else 0), np.float32)
        self.critic_dim = critic_dim
        self.critic = np.zeros((*shape, critic_dim if wide else 0), np.float32)
        self._next_critic: np.ndarray | None = None
        self._reset_next_critic: dict[tuple[int, int], np.ndarray] = {}
        self.final_critic = np.zeros((envs, critic_dim if wide else 0), np.float32)

        self._store_terms = terms is not None
        if terms is not None:
            rewards, metrics, curricula = terms
            self.term_rewards = np.zeros((*shape, rewards), np.float32)
            """[T, N, K] each C++ reward term's weight * value * dt."""
            self.metrics = np.zeros((*shape, metrics), np.float32)
            """[T, N, M] each C++ metric term's value."""
            self.curriculum = np.zeros((*shape, curricula), np.float32)
            """[T, N, C] each curriculum's contribution at the decision that ended its episode."""
        else:
            self.term_rewards = np.zeros((0, 0, 0), np.float32)
            self.metrics = np.zeros((0, 0, 0), np.float32)
            self.curriculum = np.zeros((0, 0, 0), np.float32)

        self._store_policy_mean = store_policy_mean
        self.policy_mean: np.ndarray | None = (
            np.zeros((*shape, action_dim), np.float32) if store_policy_mean else None
        )
        self.has_policy_mean: bool = store_policy_mean

        self._store_driver = store_driver
        self.driver: np.ndarray | None = (
            np.full(shape, DRIVER_POLICY, np.uint8) if store_driver else None
        )
        self.has_driver: bool = store_driver

        self._store_terminal = store_terminal
        self.terminal_obs: dict[tuple[int, int], np.ndarray] = {}
        self.terminal_critic: dict[tuple[int, int], np.ndarray] = {}
        self.channels: dict[str, np.ndarray] = {}
        self.finals: dict[str, np.ndarray] = {}

        self.outcome = np.full(shape, RUNNING, np.int64)
        self.episode_step = np.zeros(shape, np.int64)
        self.valid = np.zeros(shape, bool)
        self.sim_s = 0.0
        """Simulated seconds the window advanced, over all streams."""
        self.reward = np.zeros(shape, np.float32)
        """The task's reward of each decision, the sum of its reward terms; the runner zeroes it
        for invalid decisions."""
        self.pieces: list[Piece] = []
        self.policy_version: int = -1
        self.ragged: bool = False
        self._taken: np.ndarray | None = None
        self._cursor = np.zeros(envs, np.int64)
        self._last_episode = np.full(envs, -1, np.int64)
        self._last_outcome = np.full(envs, RUNNING, np.int64)

    def _place_optional(
        self,
        stream: int,
        start: int,
        k: int,
        outcome: int,
        event: Mapping[str, Any],
    ) -> None:
        rows = slice(start, start + k)
        if self._store_terms:
            if self.term_rewards.shape[2]:
                self.term_rewards[rows, stream] = event["reward_terms"]
            if self.metrics.shape[2]:
                self.metrics[rows, stream] = event["metrics"]
            if self.curriculum.shape[2] and outcome != RUNNING:
                self.curriculum[start + k - 1, stream] = event["curriculum"]
        if self._store_policy_mean:
            raw_mean = event.get("policy_mean")
            if raw_mean is None:
                self.has_policy_mean = False
            else:
                assert self.policy_mean is not None
                self.policy_mean[rows, stream] = raw_mean
        if self._store_driver:
            raw_driver = event.get("driver")
            if raw_driver is None:
                self.has_driver = False
            else:
                driver_arr = np.asarray(raw_driver, np.uint8)
                if driver_arr.shape != (k,):
                    raise ValueError(
                        f"driver shape {driver_arr.shape} does not match expected {(k,)}"
                    )
                assert self.driver is not None
                self.driver[rows, stream] = driver_arr
        if self._store_terminal and outcome != RUNNING:
            key = (start + k - 1, stream)
            # Explicit 1D copies so no Collector EpisodeRecord capsule is retained.
            self.terminal_obs[key] = np.array(
                event["observation"][-1], dtype=np.float32, copy=True
            )
            if self.critic_dim:
                self.terminal_critic[key] = np.array(
                    event["critic"][-1], dtype=np.float32, copy=True
                )

    def _place_states(
        self, stream: int, start: int, k: int, outcome: int, event: Mapping[str, Any]
    ) -> None:
        rows, obs = slice(start, start + k), event["observation"]
        self.obs[rows, stream], self.action[rows, stream] = obs[:k], event["action"]
        if k == 0:
            return
        self._next_obs, self.final_obs[stream] = None, obs[-1]
        rkey = self.reset_key(stream, start, k, outcome)
        if rkey is not None:
            self._reset_next_obs[rkey] = np.array(obs[-1], dtype=np.float32, copy=True)
        if self.critic_dim:
            crit = event["critic"]
            self._next_critic = None
            self.critic[rows, stream], self.final_critic[stream] = crit[:k], crit[-1]
            if rkey is not None:
                self._reset_next_critic[rkey] = np.array(
                    crit[-1], dtype=np.float32, copy=True
                )

    def place(self, stream: int, event: Mapping[str, Any]) -> None:
        """Places one record event onto an already-resolved stream.

        Enforces the within-window bounds and continuation invariant (no second piece in the same
        window after a ``RUNNING`` piece) so both ``add()`` and external cursor validators share
        one implementation.
        """
        episode, t0, k = int(event["episode"]), int(event["t0"]), int(event["steps"])
        outcome = int(event["outcome"])
        start = int(self._cursor[stream])
        if start + k > self.steps:
            raise ValueError(f"stream {stream} has more than {self.steps} decisions")
        if start > 0 and self._last_outcome[stream] == RUNNING:
            raise ValueError(f"stream {stream} continued a piece within one window")

        rows = slice(start, start + k)
        if self.wide:
            self._place_states(stream, start, k, outcome, event)
        if k > 0:
            self.outcome[start + k - 1, stream] = outcome
            self.reward[rows, stream] = event["reward"]
            self._place_optional(stream, start, k, outcome, event)
        self.episode_step[rows, stream] = np.arange(t0, t0 + k)
        self.valid[rows, stream] = np.asarray(event["transition_valid"], bool)
        self.sim_s += float(event["advanced_seconds"])
        self.pieces.append(
            Piece(
                stream,
                start,
                k,
                outcome,
                str(event.get("failure", "")),
                episode,
                t0,
                str(event.get("non_finite", "")),
                event.get("solver") if outcome != RUNNING else None,
            )
        )
        self._cursor[stream] = start + k
        self._last_episode[stream] = episode
        self._last_outcome[stream] = outcome

    def add(self, event: Mapping[str, Any]) -> None:
        """Places one record event using the grid's built-in stream resolver."""
        stream = self._stream(int(event["episode"]), int(event["steps"]))
        self.place(stream, event)

    def _stream(self, episode: int, steps: int) -> int:
        """The stream of a piece, checked to follow that stream's previous piece."""
        offset = episode - self.first_episode
        if offset < 0:
            raise ValueError(f"episode {episode} precedes the stream's first")
        index, remainder = divmod(offset, self.episode_stride)
        if remainder:
            raise ValueError(f"episode {episode} was not assigned to this rank")
        s = index % self.envs
        start = int(self._cursor[s])
        if start + steps > self.steps:
            raise ValueError(f"stream {s} has more than {self.steps} decisions")
        if episode < self._last_episode[s]:
            raise ValueError(f"stream {s} delivered episodes out of order")
        if start > 0 and (
            episode == self._last_episode[s] or self._last_outcome[s] == RUNNING
        ):
            raise ValueError(f"stream {s} continued a piece within one window")
        return s

    def _validate_policy_mean(self) -> None:
        if self._store_policy_mean and not self.has_policy_mean:
            raise ValueError(
                "Grid requested store_policy_mean=True, but Collector delivered pieces without policy_mean."
            )
        if self._store_driver and not self.has_driver:
            raise ValueError(
                "Grid requested store_driver=True, but Collector delivered pieces without driver."
            )

    def finish(self, rounds: int) -> None:
        """Checks every stream got exactly `rounds` decisions and keeps only those."""
        if not 0 < rounds <= self.steps or not (self._cursor == rounds).all():
            short = np.flatnonzero(self._cursor != rounds).tolist()
            raise ValueError(f"streams {short} did not get {rounds} decisions")
        self._validate_policy_mean()
        self.ragged = False
        self._keep(rounds)

    def finish_ragged(self, decisions: int) -> None:
        """Checks the streams got `decisions` in all and keeps the rows up to the longest stream's,
        for a ragged window: a shorter stream's rows past its end stay invalid."""
        if int(self._cursor.sum()) != decisions:
            raise ValueError(
                f"streams got {int(self._cursor.sum())} decisions, not {decisions}"
            )
        self._validate_policy_mean()
        self.ragged = True
        self._keep(max(int(self._cursor.max()), 1))

    def _keep(self, rounds: int) -> None:
        if rounds < self.steps:
            names = list(_CORE_PER_DECISION)
            if self._store_terms:
                names.extend(_TERM_PER_DECISION)
            for name in _OPTIONAL_PER_DECISION:
                if getattr(self, name) is not None:
                    names.append(name)
            for name in names:
                setattr(self, name, getattr(self, name)[:rounds].copy())
            self._next_obs = None
            self._next_critic = None
            limit = rounds - 1
            self._reset_next_obs = {
                k: v for k, v in self._reset_next_obs.items() if k[0] < limit
            }
            self._reset_next_critic = {
                k: v for k, v in self._reset_next_critic.items() if k[0] < limit
            }
            if self.channels:
                self.channels = {k: v[:rounds].copy() for k, v in self.channels.items()}
        self.steps = rounds
        self._taken = np.arange(rounds)[:, None] < self._cursor

    def cut_last(self, streams: np.ndarray) -> Grid:
        """A copy whose `streams` (a mask over the streams) each end a decision earlier: that last
        decision becomes the stream's final successor (or, when cutting across an episode reset,
        the retained terminal's pre-reset successor) and is left invalid."""
        mask = np.asarray(streams)
        if mask.dtype != np.bool_ or mask.shape != (self.envs,):
            raise ValueError(f"streams mask must be bool ({self.envs},)")
        cols = np.flatnonzero(mask)
        if cols.size > 0 and bool((self._cursor[cols] <= 0).any()):
            empty = cols[self._cursor[cols] <= 0].tolist()
            raise ValueError(f"cannot cut_last on zero-length stream(s): {empty}")
        cut = copy.copy(self)
        lengths = self._cursor.copy()
        rows = lengths[cols] - 1
        cut.valid = self.valid.copy()
        cut.valid[rows, cols] = False
        cut.outcome = self.outcome.copy()
        cut.outcome[rows, cols] = RUNNING
        cut.episode_step = self.episode_step.copy()
        cut.episode_step[rows, cols] = 0
        cut.final_obs = self.final_obs.copy()
        cut.final_obs[cols] = self.obs[rows, cols]
        cut.final_critic = self.final_critic.copy()
        cut.final_critic[cols] = self.critic[rows, cols]
        cut._last_episode = self._last_episode.copy()
        cut._last_outcome = self._last_outcome.copy()
        if self.finals:
            cut.finals = {k: v.copy() for k, v in self.finals.items()}
            for name in cut.finals:
                if name in self.channels:
                    cut.finals[name][cols] = self.channels[name][rows, cols]
        if cols.size > 0:
            cut._slice_pieces(self, cols, rows)
        else:
            cut.pieces = list(self.pieces)
        lengths[cols] -= 1
        cut._reset_next_obs = {
            k: v for k, v in self._reset_next_obs.items() if k[0] < int(lengths[k[1]])
        }
        cut._reset_next_critic = {
            k: v
            for k, v in self._reset_next_critic.items()
            if k[0] < int(lengths[k[1]])
        }
        cut._next_obs = None
        cut._next_critic = None
        if self._store_terminal:
            cut.terminal_obs = dict(self.terminal_obs)
            cut.terminal_critic = dict(self.terminal_critic)
            for r, c in zip(rows.tolist(), cols.tolist()):
                cut.terminal_obs.pop((r, c), None)
                cut.terminal_critic.pop((r, c), None)
        cut._cursor = lengths
        if cut.envs > 0 and not bool((lengths == cut.steps).all()):
            cut.ragged = True
        if self._taken is not None:
            cut._taken = np.arange(cut.steps)[:, None] < lengths
        return cut

    @classmethod
    def from_arrays(
        cls,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        outcome: np.ndarray,
        episode_step: np.ndarray,
        valid: np.ndarray,
        lengths: np.ndarray,
        pieces: Sequence[Piece],
        *,
        channels: Mapping[str, np.ndarray] | None = None,
        finals: Mapping[str, np.ndarray] | None = None,
        terminals: Mapping[tuple[int, int], Mapping[str, np.ndarray]] | None = None,
        first_episode: int = 0,
        episode_stride: int = 1,
        max_steps: int = 0,
        sim_s: float = 0.0,
        policy_version: int = -1,
        ragged: bool | None = None,
        store_terminal: bool = False,
        bootstrap_done_at_max_steps: bool = True,
        check_stream_routing: bool = True,
    ) -> Grid:
        """Build a validated ``Grid`` from core ``[T, N, ...]`` arrays and a generic ``channels`` map."""
        first_ep = check_int("first_episode", first_episode, 0)
        stride = check_int("episode_stride", episode_stride, 1)
        max_st = check_int("max_steps", max_steps, 0)
        ver = check_int("policy_version", policy_version)
        if isinstance(sim_s, bool) or not isinstance(sim_s, (int, float)):
            raise TypeError("sim_s must be a finite number")
        sim_val = float(sim_s)
        if not math.isfinite(sim_val) or sim_val < 0.0:
            raise ValueError(f"invalid sim_s {sim_s!r}")
        flags = (
            store_terminal,
            bootstrap_done_at_max_steps,
            check_stream_routing,
            *(() if ragged is None else (ragged,)),
        )
        if any(not isinstance(f, bool) for f in flags):
            raise TypeError("Grid.from_arrays flags must be bool")
        obs = _check_arr("obs", obs, np.float32, 3)
        steps, envs, obs_dim = obs.shape
        next_obs = _check_arr("next_obs", next_obs, np.float32, obs.shape)
        act = _check_arr("action", action, np.float32, 3)
        if act.shape[:2] != (steps, envs):
            raise ValueError(f"action shape {act.shape} != ({steps}, {envs}, A)")
        rew = _check_arr("reward", reward, np.float32, (steps, envs))
        out = _check_arr("outcome", outcome, np.int64, (steps, envs))
        ep_step = _check_arr("episode_step", episode_step, np.int64, (steps, envs))
        valid = _check_arr("valid", valid, np.bool_, (steps, envs))
        lengths = _check_arr("lengths", lengths, np.int64, (envs,))
        if bool((lengths < 0).any() or (lengths > steps).any()):
            raise ValueError(f"lengths {lengths.tolist()} out of [0, {steps}]")
        uniform = bool(envs == 0 or (steps > 0 and (lengths == steps).all()))
        if ragged is False and not uniform:
            raise ValueError("ragged=False requires steps > 0 and full streams")
        taken = np.arange(steps, dtype=np.int64)[:, None] < lengths[None, :]
        if bool(valid[~taken].any()) or bool((out[~taken] != RUNNING).any()):
            raise ValueError("untaken rows must have valid=False and outcome=RUNNING")
        if not bool(np.isin(out, _VALID_OUTCOMES).all()):
            raise ValueError("outcome contains unknown outcome code")
        if bool(((out == NONFINITE) & valid).any()):
            raise ValueError("NONFINITE transition cannot have valid=True")
        for name, arr in (("action", act), ("reward", rew)):
            _check_finite(name, arr, valid)
        g = cls(0, first_ep, [("obs", obs_dim)], 0, act.shape[2], episode_stride=stride)
        g.steps, g.envs, g.max_steps = steps, envs, max_st
        g.sim_s, g.policy_version = sim_val, ver
        g._bootstrap_done_at_max_steps = bootstrap_done_at_max_steps
        g.ragged = (not uniform) if ragged is None else ragged
        g.action, g.reward = act.copy(), rew.copy()
        g.outcome, g.episode_step, g.valid = out.copy(), ep_step.copy(), valid.copy()
        g._taken, g._cursor = taken, lengths.copy()
        g._load_pieces(pieces, check_stream_routing)
        fn = dict(finals) if finals is not None else {}
        obs_c, nxt_obs, fin_obs = g._load_sequence_channel(
            "obs", obs, next_obs, fn.pop("obs", None)
        )
        nxt_obs.setflags(write=False)
        g.set_states(obs_c, fin_obs, g._extract_resets(nxt_obs), critic=False)
        g._next_obs = nxt_obs
        g._load_channels(channels, fn, taken)
        g._load_terminals(terminals, store_terminal)
        return g

    def reset_key(
        self, stream: int, start: int, steps: int, outcome: int
    ) -> tuple[int, int] | None:
        """Return ``(row, stream)`` if a piece resets mid-window, else ``None``."""
        end = start + steps
        return (
            (end - 1, stream)
            if steps > 0 and outcome != RUNNING and end < self.steps
            else None
        )

    def _extract_resets(self, nxt: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
        return {
            rkey: nxt[rkey].copy()
            for p in self.pieces
            if (rkey := self.reset_key(p.stream, p.start, p.steps, p.outcome))
            is not None
        }

    def _restore_cut_final(self, src: Grid, c: int, r: int, prev: Piece | None) -> None:
        if prev is None:
            self._last_episode[c], self._last_outcome[c] = -1, RUNNING
            self.final_obs[c], self.final_critic[c] = 0.0, 0.0
            for name in src.finals:
                self.finals[name][c] = 0
            return
        self._last_episode[c], self._last_outcome[c] = prev.episode, prev.outcome
        if src.wide:
            self.final_obs[c] = src.next_at(r - 1, c)
            if src.critic_dim:
                self.final_critic[c] = src.next_at(r - 1, c, critic=True)
        for name in src.finals:
            nxt = src.channels.get(f"next_{name}")
            if nxt is not None:
                self.finals[name][c] = nxt[r - 1, c]

    def _slice_pieces(self, src: Grid, cols: np.ndarray, rows: np.ndarray) -> None:
        """Update pieces and reset-boundary/zero-length finals in one O(P + |cols|) pass."""
        last_idx, prev_idx = {}, {}
        for i, p in enumerate(src.pieces):
            if p.stream in last_idx:
                prev_idx[p.stream] = last_idx[p.stream]
            last_idx[p.stream] = i
        repl: dict[int, Piece | None] = {}
        for c, r in zip(cols.tolist(), rows.tolist()):
            idx = last_idx.get(c)
            p = src.pieces[idx] if idx is not None else None
            if p is not None and p.start + p.steps != r + 1:
                idx, p = None, None
            if p is None or idx is None:
                if r == 0:
                    self._restore_cut_final(src, c, r, None)
                continue
            if p.steps > 1:
                repl[idx] = Piece(p.stream, p.start, p.steps - 1, RUNNING, "", p.episode, p.t0)  # fmt: skip
                self._last_episode[c], self._last_outcome[c] = p.episode, RUNNING
            else:
                repl[idx] = None
                self._restore_cut_final(src, c, r, None if r == 0 else src.pieces[prev_idx[c]])  # fmt: skip
        self.pieces = [rep for i, p in enumerate(src.pieces) if (rep := repl.get(i, p)) is not None] if repl else list(src.pieces)  # fmt: skip

    def _load_pieces(self, raw_pieces: Sequence[Piece], route: bool) -> None:
        cur = np.zeros(self.envs, np.int64)
        last_ep, last_out = np.full(self.envs, -1, np.int64), np.full(self.envs, RUNNING, np.int64)  # fmt: skip
        seen: set[int] = set()
        pieces: list[Piece] = []
        for p in raw_pieces:
            if not isinstance(p, Piece):
                raise TypeError(f"piece must be Piece, got {type(p).__name__}")
            s = check_int("piece.stream", p.stream, 0)
            start = check_int("piece.start", p.start, 0)
            k = check_int("piece.steps", p.steps, 1)
            out = check_int("piece.outcome", p.outcome)
            ep = check_int("piece.episode", p.episode, self.first_episode)
            t0 = check_int("piece.t0", p.t0, 0)
            idx, rem = divmod(ep - self.first_episode, self.episode_stride)
            if s >= self.envs or out not in OUTCOME_NAMES or rem != 0 or (route and idx % self.envs != s):  # fmt: skip
                raise ValueError(f"invalid piece stream={s} episode={ep} outcome={out}")
            if ep in seen or (int(cur[s]) > 0 and (int(last_out[s]) == RUNNING or ep <= int(last_ep[s]))):  # fmt: skip
                raise ValueError(f"stream {s} invalid piece order or episode {ep}")
            seen.add(ep)
            if start != int(cur[s]) or start + k > int(self._cursor[s]):
                raise ValueError(f"piece ({start}, +{k}) does not tile stream {s}")
            mid_bad = k > 1 and bool((self.outcome[start : start + k - 1, s] != RUNNING).any())  # fmt: skip
            if mid_bad or int(self.outcome[start + k - 1, s]) != out:
                raise ValueError(f"piece outcome disagrees with grid on stream {s}")
            if not np.array_equal(self.episode_step[start : start + k, s], np.arange(t0, t0 + k)):  # fmt: skip
                raise ValueError(f"episode_step disagrees with piece t0={t0} on stream {s}")  # fmt: skip
            cur[s], last_ep[s], last_out[s] = start + k, ep, out
            pieces.append(p)
        if not np.array_equal(cur, self._cursor):
            raise ValueError(f"pieces covered {cur.tolist()} != {self._cursor.tolist()}")  # fmt: skip
        self.pieces, self._last_episode, self._last_outcome = pieces, last_ep, last_out

    def _load_sequence_channel(self, name: str, cur: np.ndarray, nxt: np.ndarray, fin: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        eq_nan = bool(np.issubdtype(nxt.dtype, np.floating))
        for p in self.pieces:
            if p.steps > 1 and not np.array_equal(nxt[p.start : p.start + p.steps - 1, p.stream], cur[p.start + 1 : p.start + p.steps, p.stream], equal_nan=eq_nan):  # fmt: skip
                raise ValueError(f"{name} mid-piece discontinuity on stream {p.stream}")
        active, fshape = np.flatnonzero(self._cursor > 0), (self.envs, *nxt.shape[2:])
        if fin is None:
            out = np.zeros(fshape, dtype=nxt.dtype)
            if active.size > 0:
                out[active] = nxt[self._cursor[active] - 1, active]
            seq = (cur.copy(), nxt.copy(), out)
        else:
            checked = _check_arr(f"final_{name}", fin, nxt.dtype, fshape)
            for s in active:
                if not np.array_equal(checked[s], nxt[int(self._cursor[s]) - 1, s], equal_nan=eq_nan):  # fmt: skip
                    raise ValueError(f"final_{name}[{int(s)}] disagrees with last successor")  # fmt: skip
            seq = (cur.copy(), nxt.copy(), checked.copy())
        _check_finite(name, seq[0], self.valid)
        _check_finite(f"next_{name}", seq[1], self.valid)
        return seq

    def _load_channels(
        self,
        channels: Mapping[str, np.ndarray] | None,
        finals: dict[str, np.ndarray],
        taken: np.ndarray,
    ) -> None:
        ch: dict[str, np.ndarray] = {}
        for k, v in (channels or {}).items():
            if not (isinstance(k, str) and k and isinstance(v, np.ndarray)):
                raise ValueError(f"invalid channel {k!r}")
            if v.ndim < 2 or v.shape[:2] != (self.steps, self.envs):
                raise ValueError(f"channel {k!r} shape {v.shape} != ({self.steps}, {self.envs}, ...)")  # fmt: skip
            ch[k] = v
        self.critic = np.zeros((self.steps, self.envs, 0), np.float32)
        self._next_critic, self._reset_next_critic = None, {}
        self.final_critic = np.zeros((self.envs, 0), np.float32)
        self._load_sequence_channels(ch, finals)
        if finals:
            raise ValueError(f"unknown finals keys: {sorted(finals)}")
        for k, arr in ch.items():
            slot = _BUILTIN_CHANNELS.get(k)
            if slot is None:
                _check_finite(k, arr, self.valid)
                self.channels[k] = arr.copy()
                continue
            if slot.group and not all(m in ch for m in slot.group):
                raise ValueError(f"channel group {slot.group} must all be set")
            spec = getattr(self, slot.match_shape_attr).shape if slot.match_shape_attr else slot.ndim  # fmt: skip
            checked = _check_arr(k, arr, slot.dtype, spec)
            if slot.valid_values and not bool(np.isin(checked[taken], slot.valid_values).all()):  # fmt: skip
                raise ValueError(f"{k} contains unknown value")
            if slot.finite_mask:
                _check_finite(k, checked, getattr(self, slot.finite_mask))
            setattr(self, k, checked.copy())
            for flag in slot.flags:
                setattr(self, flag, True)

    def _load_sequence_channels(
        self, ch: dict[str, np.ndarray], finals: dict[str, np.ndarray]
    ) -> None:
        for k in ch:
            if k.startswith("next_") and k[5:] not in ch:
                raise ValueError(f"channel {k!r} requires matching {k[5:]!r}")
            slot = _BUILTIN_CHANNELS.get(k)
            if slot is not None and slot.sequence and f"next_{k}" not in ch:
                raise ValueError(f"channel {k!r} requires matching 'next_{k}'")
        for name in sorted(k for k in ch if f"next_{k}" in ch):
            slot = _BUILTIN_CHANNELS.get(name)
            if slot is not None and not slot.sequence:
                raise ValueError(
                    f"{name!r} is a built-in per-decision channel and cannot be paired with 'next_{name}'"
                )
            raw, nxt_raw = ch.pop(name), ch.pop(f"next_{name}")
            if slot is not None:
                raw = _check_arr(name, raw, slot.dtype, slot.ndim)
            nxt = _check_arr(f"next_{name}", nxt_raw, raw.dtype, raw.shape)
            cur_c, nxt_c, fin_c = self._load_sequence_channel(name, raw, nxt, finals.pop(name, None))  # fmt: skip
            if slot is not None:
                if name != "critic":
                    raise ValueError(f"unsupported built-in sequence channel {name!r}")
                nxt_c.setflags(write=False)
                self.set_states(cur_c, fin_c, self._extract_resets(nxt_c), critic=True)
                self._next_critic = nxt_c
                self.critic_dim = cur_c.shape[2]
            else:
                self.channels[name], self.channels[f"next_{name}"], self.finals[name] = cur_c, nxt_c, fin_c  # fmt: skip

    def _load_terminals(
        self,
        terminals: Mapping[tuple[int, int], Mapping[str, np.ndarray]] | None,
        store_terminal: bool,
    ) -> None:
        if not (store_terminal or terminals is not None):
            return
        self._store_terminal = True
        keys = {(p.start + p.steps - 1, p.stream) for p in self.pieces if p.outcome != RUNNING}  # fmt: skip
        if terminals is None:
            self.terminal_obs = {k: self.next_at(k[0], k[1]).copy() for k in keys}
            if self.critic_dim:
                self.terminal_critic = {
                    k: self.next_at(k[0], k[1], critic=True).copy() for k in keys
                }
            return
        if set(terminals) != keys:
            raise ValueError(f"terminals keys {sorted(terminals)} != {sorted(keys)}")
        allowed = {"obs", "critic"} if self.critic_dim else {"obs"}
        for k, entry in terminals.items():
            if not isinstance(entry, Mapping) or set(entry) != allowed:
                raise ValueError(f"terminals[{k}] keys must be {sorted(allowed)}")
            to = _check_arr("terminal_obs", entry["obs"], np.float32, (self.observation_dim,)).copy()  # fmt: skip
            if not np.array_equal(to, self.next_at(k[0], k[1]), equal_nan=True):
                raise ValueError("terminal_obs disagrees with pre-reset successor")
            self.terminal_obs[k] = to
            if self.critic_dim:
                tc = _check_arr("terminal_critic", entry["critic"], np.float32, (self.critic_dim,)).copy()  # fmt: skip
                if not np.array_equal(
                    tc, self.next_at(k[0], k[1], critic=True), equal_nan=True
                ):
                    raise ValueError("terminal_critic disagrees with pre-reset successor")  # fmt: skip
                self.terminal_critic[k] = tc

    def set_states(
        self,
        rows: np.ndarray,
        final: np.ndarray,
        resets: Mapping[tuple[int, int], np.ndarray],
        *,
        critic: bool = False,
    ) -> None:
        """Install wide ``obs`` or ``critic`` rows, stream finals, and sparse reset successors."""
        rmap = dict(resets)
        if critic:
            self.critic, self.final_critic = rows, final
            self._next_critic, self._reset_next_critic = None, rmap
        else:
            self.obs, self.final_obs = rows, final
            self._next_obs, self._reset_next_obs = None, rmap

    def _next_channel(
        self, critic: bool
    ) -> tuple[
        np.ndarray | None,
        np.ndarray,
        np.ndarray,
        dict[tuple[int, int], np.ndarray],
    ]:
        if critic:
            return (
                self._next_critic,
                self.critic,
                self.final_critic,
                self._reset_next_critic,
            )
        return self._next_obs, self.obs, self.final_obs, self._reset_next_obs

    def _resolve_next(
        self, critic: bool, rows: np.ndarray, cols: np.ndarray
    ) -> np.ndarray:
        cached, src, final, resets = self._next_channel(critic)
        if cached is not None:
            return cached[rows, cols]
        out = np.zeros((len(rows), src.shape[2]), np.float32)
        if out.size == 0:
            return out
        lengths = self._cursor[cols]
        taken = rows < lengths
        at_end = taken & (rows == lengths - 1)
        mid = taken & ~at_end
        out[mid] = src[rows[mid] + 1, cols[mid]]
        out[at_end] = final[cols[at_end]]
        if resets:
            if len(rows) == 1:
                if (
                    bool(taken[0])
                    and (val := resets.get((int(rows[0]), int(cols[0])))) is not None
                ):
                    out[0] = val
            else:
                keys = np.array(list(resets), dtype=np.intp).reshape(-1, 2)
                rr, rc, rv = keys[:, 0], keys[:, 1], np.stack(list(resets.values()))
                pos = np.full((self.steps, self.envs), -1, dtype=np.intp)
                pos[rows, cols] = np.arange(len(rows), dtype=np.intp)
                hit = pos[rr, rc]
                matched = (rr < self._cursor[rc]) & (hit >= 0)
                if bool(matched.any()):
                    out[hit[matched]] = rv[matched]
        return out

    def _dense_next(self, critic: bool) -> np.ndarray:
        cached, src, _, _ = self._next_channel(critic)
        if cached is not None:
            return cached
        rows, cols = np.indices((self.steps, self.envs), dtype=np.intp)
        out = self._resolve_next(critic, rows.ravel(), cols.ravel()).reshape(
            self.steps, self.envs, src.shape[2]
        )
        out.setflags(write=False)
        if critic:
            self._next_critic = out
        else:
            self._next_obs = out
        return out

    @property
    def next_obs(self) -> np.ndarray:
        """Each step's pre-reset next observation, built on first read."""
        return self._dense_next(False)

    @property
    def next_critic(self) -> np.ndarray:
        """Each step's pre-reset next critic row, built on first read."""
        return self._dense_next(True)

    def gather_next(self, mask: np.ndarray, *, critic: bool = False) -> np.ndarray:
        """Return pre-reset successor rows at ``mask`` without building ``next_*``."""
        rows, cols = np.nonzero(np.asarray(mask, dtype=bool))
        return self._resolve_next(critic, rows, cols)

    def next_at(self, row: int, stream: int, *, critic: bool = False) -> np.ndarray:
        """Return one taken step's pre-reset successor row without materializing ``next_*``."""
        return self._resolve_next(
            critic, np.array([row], dtype=np.intp), np.array([stream], dtype=np.intp)
        )[0]

    @property
    def lengths(self) -> np.ndarray:
        """Each stream's decisions: ``steps`` once finished, but in a ragged window."""
        return self._cursor

    @property
    def taken(self) -> np.ndarray:
        """Boolean ``[T, N]`` mask of rows each stream actually took."""
        if self._taken is not None:
            return self._taken
        return np.arange(self.steps)[:, None] < self._cursor

    @property
    def done(self) -> np.ndarray:
        """Decisions that ended their episode, as RSL-RL's dones."""
        return self.outcome != RUNNING

    @property
    def time_out(self) -> np.ndarray:
        """Decisions that ended their episode at its time limit.

        When ``bootstrap_done_at_max_steps=True`` (RSL-RL / mjlab convention), also marks a
        failure or success on the last allowed decision (``episode_step + 1 >= max_steps``).
        """
        time_out = self.outcome == TIME_LIMIT
        if self._bootstrap_done_at_max_steps and self.max_steps > 0:
            time_out |= self.done & (self.episode_step + 1 >= self.max_steps)
        return time_out

    @property
    def invalid(self) -> np.ndarray:
        """Decisions RSL-RL cannot learn from: invalid transitions, among them a non-finite
        episode's last decision."""
        return ~self.valid

    @property
    def store_terms(self) -> bool:
        return self._store_terms

    @property
    def store_policy_mean(self) -> bool:
        return self._store_policy_mean

    @property
    def store_driver(self) -> bool:
        return self._store_driver

    @property
    def store_terminal(self) -> bool:
        return self._store_terminal

    @property
    def has_nonfinite(self) -> bool:
        """True if any taken row is invalid or any row ended with ``NONFINITE``."""
        return bool(
            (~self.valid & self.taken).any() or (self.outcome == NONFINITE).any()
        )
