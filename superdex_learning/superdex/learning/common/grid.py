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

"""A Collector window as RSL-RL's [T, N] grid: T decisions of each of N streams.

``open_stream(first, N)`` allocates stream s the episodes first+s, first+s+N, ..., and a window
gives every stream the same number of decisions, as one or more episode pieces in order (a global
budget's stop ends each stream where it was instead: a ragged window, whose rows past a stream's
end are invalid). A piece has T' decisions and T'+1 genuine states: its last row is the final
successor even when the episode ended, so ``final_obs`` is never a reset state.

The grid carries RSL-RL's transitions (``obs`` rows, post-reset after a done, ``done``,
``time_out``, ``reward``) with the env's C++ terms: ``reward``, ``term_rewards``, ``metrics`` and
``curriculum``.

The grid and the episode pieces (records.Window, for off-policy learners) treat two cases
differently, both defensibly:
- a non-finite episode: the grid drops only its last decision (``invalid``), the pieces drop the
  whole episode;
- a success or failure on the last allowed decision: the grid bootstraps it as a time-out
  (``time_out``), the pieces treat it as terminal.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from superdex.lab import FAILURE, NONFINITE, RUNNING, SUCCESS, TIME_LIMIT

OUTCOME_NAMES: dict[int, str] = {
    RUNNING: "running",
    SUCCESS: "success",
    TIME_LIMIT: "time_limit",
    NONFINITE: "nonfinite",
    FAILURE: "failure",
}


_PER_DECISION: tuple[str, ...] = (
    "obs",
    "next_obs",
    "action",
    "critic",
    "next_critic",
    "outcome",
    "episode_step",
    "valid",
    "reward",
    "term_rewards",
    "metrics",
    "curriculum",
)
"""Grid's [T, N, ...] arrays."""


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
        terms: tuple[int, int, int] = (0, 0, 0),
        max_steps: int = 0,
        *,
        wide: bool = True,
    ) -> None:
        """`terms`: the env's reward terms, metrics and curricula. `max_steps`: the decisions an
        episode may take (0: unknown; only a time-limit outcome is then a time-out).
        ``wide=False`` collects scalar telemetry without actor, critic or action buffers."""
        self.steps, self.envs, self.first_episode = steps, envs, first_episode
        self.max_steps = max_steps
        self.wide = wide
        self.observation_dim = sum(w for _, w in observation)
        self.action_dim = action_dim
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
        rewards, metrics, curricula = terms
        self.term_rewards = np.zeros((*shape, rewards), np.float32)
        """[T, N, K] each C++ reward term's weight * value * dt."""
        self.metrics = np.zeros((*shape, metrics), np.float32)
        """[T, N, M] each C++ metric term's value."""
        self.curriculum = np.zeros((*shape, curricula), np.float32)
        """[T, N, C] each curriculum's contribution at the decision that ended its episode."""
        self.outcome = np.full(shape, RUNNING, np.int64)
        self.episode_step = np.zeros(shape, np.int64)
        self.valid = np.zeros(shape, bool)
        self.sim_s = 0.0
        """Simulated seconds the window advanced, over all streams."""
        self.reward = np.zeros(shape, np.float32)
        """The task's reward of each decision, the sum of its reward terms; the runner zeroes it
        for invalid decisions."""
        self.pieces: list[Piece] = []
        self._cursor = np.zeros(envs, np.int64)
        self._last_episode = np.full(envs, -1, np.int64)
        self._last_outcome = np.full(envs, RUNNING, np.int64)

    def add(self, event: Mapping[str, Any]) -> None:
        """Places one record event."""
        episode, t0, k = int(event["episode"]), int(event["t0"]), int(event["steps"])
        s = self._stream(episode, t0, k)
        start = int(self._cursor[s])
        rows = slice(start, start + k)
        if self.wide:
            self.obs[rows, s] = event["observation"][:k]
            self.action[rows, s] = event["action"]
        if k > 0:
            if self.wide:
                self.next_obs[rows, s] = event["observation"][1:]
                self.final_obs[s] = event["observation"][-1]
            self.outcome[start + k - 1, s] = int(event["outcome"])
            if self.wide and self.critic_dim:
                self.critic[rows, s] = event["critic"][:k]
                self.next_critic[rows, s] = event["critic"][1:]
                self.final_critic[s] = event["critic"][-1]
            self.reward[rows, s] = event["reward"]
            self.term_rewards[rows, s] = event["reward_terms"]
            self.metrics[rows, s] = event["metrics"]
            if int(event["outcome"]) != RUNNING:
                self.curriculum[start + k - 1, s] = event["curriculum"]
        self.episode_step[rows, s] = np.arange(t0, t0 + k)
        self.valid[rows, s] = np.asarray(event["transition_valid"], bool)
        self.sim_s += float(event["advanced_seconds"])
        self.pieces.append(
            Piece(
                s,
                start,
                k,
                int(event["outcome"]),
                str(event.get("failure", "")),
                episode,
                t0,
                str(event.get("non_finite", "")),
                event.get("solver") if int(event["outcome"]) != RUNNING else None,
            )
        )
        self._cursor[s] = start + k
        self._last_episode[s] = episode
        self._last_outcome[s] = int(event["outcome"])

    def _stream(self, episode: int, t0: int, steps: int) -> int:
        """The stream of a piece, checked to follow that stream's previous piece."""
        offset = episode - self.first_episode
        if offset < 0:
            raise ValueError(f"episode {episode} precedes the stream's first")
        s = offset % self.envs
        start = int(self._cursor[s])
        if start + steps > self.steps:
            raise ValueError(f"stream {s} has more than {self.steps} decisions")
        if start > 0 and (t0 != 0 or self._last_outcome[s] == RUNNING):
            raise ValueError(f"stream {s} continued a piece within one window")
        if episode < self._last_episode[s]:
            raise ValueError(f"stream {s} delivered episodes out of order")
        return s

    def finish(self, rounds: int) -> None:
        """Checks every stream got exactly `rounds` decisions and keeps only those."""
        if not 0 < rounds <= self.steps or not (self._cursor == rounds).all():
            short = np.flatnonzero(self._cursor != rounds).tolist()
            raise ValueError(f"streams {short} did not get {rounds} decisions")
        self._keep(rounds)

    def finish_ragged(self, decisions: int) -> None:
        """Checks the streams got `decisions` in all and keeps the rows up to the longest stream's,
        for a ragged window: a shorter stream's rows past its end stay invalid."""
        if int(self._cursor.sum()) != decisions:
            raise ValueError(
                f"streams got {int(self._cursor.sum())} decisions, not {decisions}"
            )
        self._keep(max(int(self._cursor.max()), 1))

    def _keep(self, rounds: int) -> None:
        if rounds < self.steps:
            for name in _PER_DECISION:
                setattr(self, name, getattr(self, name)[:rounds].copy())
        self.steps = rounds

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
        lengths[cols] -= 1
        cut._cursor = lengths
        return cut

    @property
    def lengths(self) -> np.ndarray:
        """Each stream's decisions: ``steps`` once finished, but in a ragged window."""
        return self._cursor

    @property
    def done(self) -> np.ndarray:
        """Decisions that ended their episode, as RSL-RL's dones."""
        return self.outcome != RUNNING

    @property
    def time_out(self) -> np.ndarray:
        """Decisions that ended their episode at its time limit, as RSL-RL's time-outs: also a
        failure or success on the last allowed decision, which mjlab reports as both terminated
        and timed out (RSL-RL then bootstraps it)."""
        time_out = self.outcome == TIME_LIMIT
        if self.max_steps > 0:
            time_out |= self.done & (self.episode_step + 1 >= self.max_steps)
        return time_out

    @property
    def invalid(self) -> np.ndarray:
        """Decisions RSL-RL cannot learn from: invalid transitions, among them a non-finite
        episode's last decision."""
        return ~self.valid
