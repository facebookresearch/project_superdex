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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from superdex.lab import DRIVER_POLICY, FAILURE, NONFINITE, RUNNING, SUCCESS, TIME_LIMIT

EVAL_FIRST: int = 1 << 60
"""The first evaluation episode ID, past every rank's training IDs."""

OUTCOME_NAMES: dict[int, str] = {
    RUNNING: "running",
    SUCCESS: "success",
    TIME_LIMIT: "time_limit",
    NONFINITE: "nonfinite",
    FAILURE: "failure",
}


_CORE_PER_DECISION: tuple[str, ...] = (
    "obs",
    "next_obs",
    "action",
    "critic",
    "next_critic",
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
        self.next_obs = np.zeros((*shape, obs_dim), np.float32)
        """Each decision's genuine pre-reset successor observation (even after episode end)."""
        self.final_obs = np.zeros((envs, obs_dim), np.float32)
        """Each stream's last decision's successor observation; the returns bootstrap from it."""
        self.action = np.zeros((*shape, action_dim if wide else 0), np.float32)
        self.critic_dim = critic_dim
        self.critic = np.zeros((*shape, critic_dim if wide else 0), np.float32)
        self.next_critic = np.zeros((*shape, critic_dim if wide else 0), np.float32)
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
            self.obs[rows, stream] = event["observation"][:k]
            self.action[rows, stream] = event["action"]
        if k > 0:
            if self.wide:
                self.next_obs[rows, stream] = event["observation"][1:]
                self.final_obs[stream] = event["observation"][-1]
            self.outcome[start + k - 1, stream] = outcome
            if self.wide and self.critic_dim:
                self.critic[rows, stream] = event["critic"][:k]
                self.next_critic[rows, stream] = event["critic"][1:]
                self.final_critic[stream] = event["critic"][-1]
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
        self.steps = rounds
        self._taken = np.arange(rounds)[:, None] < self._cursor

    def cut_last(self, streams: np.ndarray) -> Grid:
        """A copy whose `streams` (a mask over the streams) each end a decision earlier: that last
        decision becomes the stream's final successor (its observation and critic row) and is
        left invalid, so an update bootstraps from it and does not learn it."""
        cut = copy.copy(self)
        lengths = self._cursor.copy()
        rows, cols = lengths[streams] - 1, np.flatnonzero(streams)
        cut.valid = self.valid.copy()
        cut.valid[rows, cols] = False
        cut.final_obs = self.final_obs.copy()
        cut.final_obs[cols] = self.obs[rows, cols]
        cut.final_critic = self.final_critic.copy()
        cut.final_critic[cols] = self.critic[rows, cols]
        if self._store_terminal:
            cut.terminal_obs = dict(self.terminal_obs)
            cut.terminal_critic = dict(self.terminal_critic)
            for r, c in zip(rows, cols):
                cut.terminal_obs.pop((int(r), int(c)), None)
                cut.terminal_critic.pop((int(r), int(c)), None)
        lengths[cols] -= 1
        cut._cursor = lengths
        if self._taken is not None:
            cut._taken = np.arange(cut.steps)[:, None] < lengths
        return cut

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
