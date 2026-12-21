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

"""Episode logs across windows, as mjlab's RSL-RL vec env and RSL-RL's logger report them."""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
from superdex.lab import CAPPED_RESIDUAL_EDGES, RUNNING
from superdex.lab.rollout.grid import Grid, OUTCOME_NAMES

HISTORY = 100

TERMINATIONS: dict[str, str] = {
    "success": "success",
    "time_limit": "time_out",
    "nonfinite": "nan_guard",
}
"""Episode_Termination/<term> of each outcome but failure, whose term is the failure reason."""


def non_finite_source(non_finite: str, failure: str = "") -> str:
    """What went non-finite in an episode the runtime ended as non-finite: "action", "targets",
    "state", "effect" or "termination", from the engine's description (``action[3]``,
    ``state: <actor> ...``), or its failure reason (the source) when it gave no description."""
    source = non_finite.split("[", 1)[0].split(":", 1)[0].strip()
    return source or failure or "unknown"


# Logs whose summary is their max over the recent ended episodes, not their mean.
MAX_LOGS: frozenset[str] = frozenset({"Solver/max_capped_residual"})


def decade_labels() -> list[str]:
    """The ``Solver/capped_residual/*`` log names of the residual decades (CAPPED_RESIDUAL_EDGES):
    ``lt_1e-06``, then each decade by its lower edge, ``ge_1e-06`` ... ``ge_1000``."""
    return ["lt_%g" % CAPPED_RESIDUAL_EDGES[0]] + [
        "ge_%g" % e for e in CAPPED_RESIDUAL_EDGES
    ]


def decade_logs(solver: Mapping[str, Any]) -> dict[str, float]:
    """An ended episode's capped steps by residual decade, and those of non-finite residual; none for
    a record without them (an older binary)."""
    counts = solver.get("capped_by_residual_decade")
    if counts is None:
        return {}
    logs = {
        f"Solver/capped_residual/{label}": float(count)
        for label, count in zip(decade_labels(), counts, strict=True)
    }
    logs["Solver/capped_residual/non_finite"] = float(
        solver["capped_residual_non_finite"]
    )
    return logs


def solver_logs(solver: Mapping[str, Any]) -> dict[str, float]:
    """An ended episode's ``Solver/*`` logs from its record's solver stats (TaskEpisodeResult::solver):
    its capped and severe Newton steps, whether it had any, and the largest capped residual
    (the physics solver's combined RMS over islands and stages), which the summary reduces by max
    (``Solver/max_capped_residual``) and by mean (``Solver/mean_max_capped_residual``)."""
    capped, severe = int(solver["capped_steps"]), int(solver["severe_steps"])
    return {
        "Solver/capped_steps": float(capped),
        "Solver/severe_steps": float(severe),
        "Solver/capped_episode": float(capped > 0),
        "Solver/severe_episode": float(severe > 0),
        "Solver/max_capped_residual": float(solver["max_capped_residual"]),
        "Solver/mean_max_capped_residual": float(solver["max_capped_residual"]),
        **decade_logs(solver),
    }


def lab_failure_terminations(
    lab: Mapping[str, Any],
) -> tuple[list[str], frozenset[str]]:
    """A resolved lab's (``Collector.resolved_lab``) failure terminations, its own and those its
    env bound (e.g. an arm's ``arm_fault``), but not the ones with ``success`` or ``timeOut``,
    which log as ``success`` and ``time_out``; and those of them that read a fault output: a
    feature ``<component>.fault`` of a controller or action filter, not of a command."""
    commands = {command.get("name") for command in lab.get("commands", [])}
    names: list[str] = []
    faults: set[str] = set()
    for term in lab.get("terminations", []):
        if term.get("success") or term.get("timeOut"):
            continue
        names.append(term["name"])
        component, _, output = str(term.get("feature", "")).rpartition(".")
        if output == "fault" and component.split(".")[0] not in commands:
            faults.add(term["name"])
    return names, frozenset(faults)


def termination(outcome: str, failure: str) -> str:
    """The Episode_Termination term of an episode that ended with `outcome` (an OUTCOME_NAMES
    value) and the engine's failure reason: the failing criterion or termination's name."""
    if outcome == "failure":
        return failure or "failure"
    return TERMINATIONS[outcome]


class EpisodeLog:
    """Each stream's live episode sums; when an episode ends, its logs join the last
    ``HISTORY`` reports of each key, as mjlab's vec env averages them:
    ``Episode_Reward/<term>`` (the episode's sum per second of the time limit),
    ``Episode_Termination/<term>`` flags and reduced metrics. ``Train/mean_reward`` and
    ``Train/mean_episode_length`` average RSL-RL's last 100 episode returns and lengths.

    An episode's termination term is its failure reason, or its outcome's (``termination``). An
    episode the runtime ended as non-finite also flags what went non-finite,
    ``Episode_NonFinite/<action|targets|state|effect|termination>``. A term or source first seen after some episodes
    ended counts as 0 for them. `expect` names terms to log from the first ended episode."""

    def __init__(self, envs: int, episode_length_s: float) -> None:
        self._envs = envs
        self._episode_length_s = episode_length_s
        self._terminations: list[str] = []
        self._faults: frozenset[str] = frozenset()
        self._non_finite: list[str] = []
        self._ended = 0
        self._sums: dict[str, np.ndarray] = {}
        self._last: dict[str, np.ndarray] = {}
        self._max: dict[str, np.ndarray] = {}
        self._min: dict[str, np.ndarray] = {}
        self._total = np.zeros(envs)
        self._length = np.zeros(envs, np.int64)
        self._history: dict[str, deque[float]] = {}

    def add(
        self,
        grid: Grid,
        terms: Mapping[str, np.ndarray],
        metrics: Mapping[str, tuple[np.ndarray, str]],
        reward: np.ndarray,
    ) -> None:
        """Adds a window: each reward term's [T, N] rewards, each metric's log key to its [T, N]
        values and reduction ("mean", "last", "max", "min" or "sum"), and the [T, N] reward. As
        superdex_lab's Min reduce, "min" skips each NaN value; an episode of NaN values only logs
        inf."""
        steps = {**terms, **{k: v for k, (v, _) in metrics.items()}}
        reduce = {k: r for k, (_, r) in metrics.items()}
        for key in steps:
            self._sums.setdefault(key, np.zeros(self._envs))
            self._last.setdefault(key, np.zeros(self._envs))
            self._max.setdefault(key, np.full(self._envs, -np.inf))
            self._min.setdefault(key, np.full(self._envs, np.inf))
        # A piece covering the entire window is its stream's only piece. Accumulate
        # these streams together, but still emit their endings in the usual order.
        full = np.array(
            [p.stream for p in grid.pieces if p.steps == grid.steps], dtype=np.intp
        )
        if full.size:
            self._add_full_streams(full, steps, reward)
        # By end time, then stream: the logs do not depend on the order events arrived in.
        for p in sorted(grid.pieces, key=lambda p: (p.start + p.steps, p.stream)):
            s = p.stream
            if p.steps != grid.steps:
                rows = slice(p.start, p.start + p.steps)
                for key, values in steps.items():
                    self._sums[key][s] += float(values[rows, s].sum())
                    self._last[key][s] = float(values[p.start + p.steps - 1, s])
                    self._max[key][s] = max(
                        self._max[key][s], float(values[rows, s].max())
                    )
                    self._min[key][s] = np.fmin(
                        self._min[key][s], np.fmin.reduce(values[rows, s])
                    )
                self._total[s] += float(reward[rows, s].sum())
                self._length[s] += p.steps
            if p.outcome != RUNNING:
                self._end(
                    s,
                    OUTCOME_NAMES[p.outcome],
                    p.failure,
                    p.non_finite,
                    terms,
                    reduce,
                    p.solver,
                )

    def _add_full_streams(
        self,
        streams: np.ndarray,
        steps: Mapping[str, np.ndarray],
        reward: np.ndarray,
    ) -> None:
        # Reduce contiguous time rows to retain NumPy's per-piece pairwise sum.
        for key, values in steps.items():
            rows = values.T[streams]
            self._sums[key][streams] += rows.sum(axis=1)
            self._last[key][streams] = rows[:, -1]
            previous = self._max[key][streams]
            maximum = rows.max(axis=1)
            self._max[key][streams] = np.where(maximum > previous, maximum, previous)
            self._min[key][streams] = np.fmin(
                self._min[key][streams], np.fmin.reduce(rows, axis=1)
            )
        self._total[streams] += reward.T[streams].sum(axis=1)
        self._length[streams] += len(reward)

    def _end(
        self,
        s: int,
        outcome: str,
        failure: str,
        non_finite: str,
        terms: Mapping[str, np.ndarray],
        reduce: Mapping[str, str],
        solver: Mapping[str, Any] | None = None,
    ) -> None:
        logs = {
            f"Episode_Reward/{name}": self._sums[name][s] / self._episode_length_s
            for name in terms
        }
        reason = termination(outcome, failure)
        self._flag("Episode_Termination", self._terminations, reason, logs)
        if self._faults:
            logs["Episode_Fault/any"] = float(reason in self._faults)
        if outcome == "nonfinite":
            source = non_finite_source(non_finite, failure)
            self._flag("Episode_NonFinite", self._non_finite, source, logs)
        else:
            for name in self._non_finite:
                logs[f"Episode_NonFinite/{name}"] = 0.0
        for key, how in reduce.items():
            logs[key] = {
                "mean": self._sums[key][s] / max(int(self._length[s]), 1),
                "last": self._last[key][s],
                "max": self._max[key][s],
                "min": self._min[key][s],
                "sum": self._sums[key][s],
            }[how]
        if solver is not None:
            logs.update(solver_logs(solver))
        logs["Train/mean_reward"] = self._total[s]
        logs["Train/mean_episode_length"] = float(self._length[s])
        for key, value in logs.items():
            self._history.setdefault(key, deque(maxlen=HISTORY)).append(float(value))
        self._ended += 1
        for table in (self._sums, self._last):
            for values in table.values():
                values[s] = 0.0
        for values in self._max.values():
            values[s] = -np.inf
        for values in self._min.values():
            values[s] = np.inf
        self._total[s] = 0.0
        self._length[s] = 0

    def expect(self, terminations: Sequence[str], faults: Collection[str] = ()) -> None:
        """Logs each of `terminations` (e.g. `lab_failure_terminations`) as
        ``Episode_Termination/<name>`` from the first ended episode, 0 until an episode ends
        there, so a missing key means that the lab has no such termination, not that it has not
        fired yet; and, when `faults` names some of them, ``Episode_Fault/any``, the share of the
        ended episodes whose term is one of `faults`. Episodes that ended before count 0."""
        for name in terminations:
            if name not in self._terminations:
                self._terminations.append(name)
                self._zeros(f"Episode_Termination/{name}")
        self._faults = frozenset(faults)
        if self._faults:
            self._zeros("Episode_Fault/any")

    def _zeros(self, key: str) -> None:
        """Counts 0 for `key` over the episodes that already ended (none: it starts with the
        next one)."""
        if self._ended and key not in self._history:
            self._history[key] = deque(
                [0.0] * min(self._ended, HISTORY), maxlen=HISTORY
            )

    def _flag(
        self, prefix: str, names: list[str], name: str, logs: dict[str, float]
    ) -> None:
        """Flags `name` among `names` as ``<prefix>/<name>`` logs; a name first seen now counts as
        0 for the episodes that ended before."""
        if name not in names:
            names.append(name)
            self._history[f"{prefix}/{name}"] = deque(
                [0.0] * min(self._ended, HISTORY), maxlen=HISTORY
            )
        for other in names:
            logs[f"{prefix}/{other}"] = float(name == other)

    def summary(self) -> dict[str, float]:
        """Each log's mean over the recent ended episodes; the keys of MAX_LOGS, their max."""
        return {
            key: float(np.max(values) if key in MAX_LOGS else np.mean(values))
            for key, values in self._history.items()
        }
