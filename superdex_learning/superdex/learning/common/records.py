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

"""A window's episode pieces: T decisions and T+1 states each, not a replay buffer.

A non-finite episode is dropped whole here, while PPO's grid (grid.Grid) drops only its last
decision. A success or failure on an episode's last allowed decision is terminal here, while PPO
bootstraps it as a time-out.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from superdex.lab import DRIVER_POLICY, FAILURE, NONFINITE, SUCCESS
from superdex.lab.rollout.grid import Grid, Piece


@dataclass
class Column:
    """One segmented channel, or a grid channel plus each piece's genuine successor."""

    rows: Sequence[np.ndarray]
    grid_rows: np.ndarray | None = None
    pieces: Sequence[Piece] = ()

    def materialize(self) -> np.ndarray:
        if self.grid_rows is None:
            return np.concatenate(self.rows)
        states = bool(self.rows)
        size = sum(p.steps + states for p in self.pieces)
        out = np.empty((size, *self.grid_rows.shape[2:]), self.grid_rows.dtype)
        offset = 0
        for i, p in enumerate(self.pieces):
            out[offset : offset + p.steps] = self.grid_rows[
                p.start : p.start + p.steps, p.stream
            ]
            offset += p.steps
            if states:
                out[offset] = self.rows[i]
                offset += 1
        return out


class LazyArrays(MutableMapping[str, np.ndarray]):
    """Named arrays whose secondary channels allocate once, only when read."""

    def __init__(self, values: Mapping[str, np.ndarray]) -> None:
        self.loaded = dict(values)
        self.pending: dict[str, Column] = {}
        self.materializations: dict[str, int] = {}

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self.loaded:
            column = self.pending[name]
            self.loaded[name] = column.materialize()
            del self.pending[name]
            self.materializations[name] = self.materializations.get(name, 0) + 1
        return self.loaded[name]

    def __setitem__(self, name: str, value: np.ndarray) -> None:
        self.pending.pop(name, None)
        self.loaded[name] = value

    def __delitem__(self, name: str) -> None:
        if name in self.pending:
            del self.pending[name]
        else:
            del self.loaded[name]

    def __contains__(self, name: object) -> bool:
        return name in self.loaded or name in self.pending

    def __iter__(self) -> Iterator[str]:
        return iter((*self.loaded, *self.pending))

    def __len__(self) -> int:
        return len(self.loaded) + len(self.pending)


class Window:
    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self.arrays = arrays if isinstance(arrays, LazyArrays) else LazyArrays(arrays)
        self.lengths = np.asarray(arrays["episode.steps"], np.int64)
        self.num_episodes = len(self.lengths)
        self.num_steps = int(self.lengths.sum())
        self.arrays["valid.transition"] = np.asarray(arrays["valid.transition"], bool)
        step_start = np.r_[0, np.cumsum(self.lengths)]
        self.step_episode = np.repeat(np.arange(self.num_episodes), self.lengths)
        self.step_index = np.arange(self.num_steps) - step_start[self.step_episode]
        self.t0 = np.asarray(arrays["episode.t0"])
        self.row = np.arange(self.num_steps) + self.step_episode
        self.next_row = self.row + 1
        self.outcome = np.asarray(arrays["episode.outcome"])[self.step_episode]
        last = self.step_index == self.lengths[self.step_episode] - 1
        self.terminated = last & np.isin(self.outcome, (SUCCESS, FAILURE))
        self.reward = np.where(self["valid.transition"], arrays["reward"], 0.0).astype(
            np.float32
        )
        """The task's reward of each decision; zero for an invalid one."""
        self.telemetry: Grid | None = None
        """Scalar decision telemetry and piece boundaries; no wide secondary arrays required."""
        self.primary_view = "segmented"

    @property
    def grid(self) -> Grid | None:
        """The same decisions by time and stream, materialized on explicit access."""
        grid = self.telemetry
        if grid is not None and not grid.wide:
            self._grid_states(grid, "obs.actor", "obs", "final_obs")
            if grid.critic_dim:
                self._grid_states(grid, "obs.critic", "critic", "final_critic")
            grid.action = np.zeros((grid.steps, grid.envs, grid.action_dim), np.float32)
            offset = 0
            for p in sorted(grid.pieces, key=lambda p: (p.episode, p.t0)):
                grid.action[p.start : p.start + p.steps, p.stream] = self["act.exec"][
                    offset : offset + p.steps
                ]
                offset += p.steps
            grid.wide = True
        return grid

    @grid.setter
    def grid(self, grid: Grid | None) -> None:
        self.telemetry = grid

    def _grid_states(self, grid: Grid, key: str, name: str, final: str) -> None:
        source = self[key]
        rows = np.zeros((grid.steps, grid.envs, source.shape[1]), np.float32)
        next_rows = np.zeros_like(rows)
        successors = np.zeros((grid.envs, source.shape[1]), np.float32)
        offset = 0
        for p in sorted(grid.pieces, key=lambda p: (p.episode, p.t0)):
            dest = slice(p.start, p.start + p.steps)
            rows[dest, p.stream] = source[offset : offset + p.steps]
            next_rows[dest, p.stream] = source[offset + 1 : offset + p.steps + 1]
            if p.steps:
                successors[p.stream] = source[offset + p.steps]
            offset += p.steps + 1
        setattr(grid, name, rows)
        setattr(grid, f"next_{name}", next_rows)
        setattr(grid, final, successors)

    @classmethod
    def from_episodes(
        cls,
        episodes: Sequence[Mapping],
        record_names: Sequence[str],
        record_widths: Sequence[int],
        *,
        include_policy_mean: bool = True,
        obs_dim: int = 0,
        action_dim: int = 0,
        include_expert: bool = False,
    ) -> Window:
        if not episodes:
            rec_dim = sum(record_widths)
            arrays: dict[str, np.ndarray] = {
                "episode.id": np.zeros(0, np.int64),
                "episode.t0": np.zeros(0, np.int64),
                "episode.steps": np.zeros(0, np.int64),
                "episode.outcome": np.zeros(0, np.int64),
                "episode.policy_version": np.zeros(0, np.int64),
                "obs.actor": np.zeros((0, obs_dim), np.float32),
                "act.exec": np.zeros((0, action_dim), np.float32),
                "driver": np.zeros(0, np.uint8),
                "valid.transition": np.zeros(0, bool),
                "reward": np.zeros(0, np.float32),
            }
            if include_policy_mean:
                arrays["act.mean"] = np.zeros((0, action_dim), np.float32)
            if include_expert:
                arrays["act.expert"] = np.zeros((0, action_dim), np.float32)
            arrays.update(
                split(
                    np.zeros((0, rec_dim), np.float32),
                    "rec.",
                    record_names,
                    record_widths,
                )
            )
            return cls(arrays)
        pieces = sorted(episodes, key=lambda e: (e["episode"], e["t0"]))
        arrays = {
            f"episode.{name}": np.asarray([e[key] for e in pieces], np.int64)
            for name, key in (
                ("id", "episode"),
                ("t0", "t0"),
                ("steps", "steps"),
                ("outcome", "outcome"),
                ("policy_version", "policy_version"),
            )
        }
        for key, name in (
            ("observation", "obs.actor"),
            ("action", "act.exec"),
            ("driver", "driver"),
            ("transition_valid", "valid.transition"),
            ("reward", "reward"),
        ):
            arrays[name] = np.concatenate([e[key] for e in pieces])
        for key, name in _optional_channels(include_policy_mean):
            present = sum(e.get(key) is not None for e in pieces)
            _check_strict_optional(name, present, len(pieces))
            if present == len(pieces):
                arrays[name] = np.concatenate([e[key] for e in pieces])
        records = np.concatenate([e["record"] for e in pieces])
        arrays.update(split(records, "rec.", record_names, record_widths))
        return cls(arrays)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    def now(self, name: str) -> np.ndarray:
        return self.arrays[name][self.row]

    def policy_mask(self) -> np.ndarray:
        """The policy's valid decisions, without those of non-finite episodes. A valid transition
        has a finite action and finite states before and after it."""
        return (
            (self["driver"] == DRIVER_POLICY)
            & (self.outcome != NONFINITE)
            & self["valid.transition"]
        )


class WindowBuilder:
    """Collects one primary view without retaining native event dictionaries."""

    def __init__(
        self, grid: Grid, record_names: Sequence[str], record_widths: Sequence[int]
    ) -> None:
        self.grid = grid
        self.record_names, self.record_widths = record_names, record_widths
        self.columns: dict[str, list[np.ndarray]] = {}
        self.versions: list[int] = []
        self.optional: set[str] = set(_OPTIONAL_NAMES)

    def add(self, event: Mapping[str, Any]) -> None:
        self.grid.add(event)
        self.versions.append(int(event["policy_version"]))
        for key, name in (
            ("observation", "obs.actor"),
            ("critic", "obs.critic"),
            ("action", "act.exec"),
            ("record", "record"),
            ("driver", "driver"),
            *_OPTIONAL_CHANNELS,
        ):
            value = event.get(key)
            if value is None:
                self.optional.discard(name)
                continue
            if self.grid.wide and name == "act.exec":
                continue
            if self.grid.wide and name == "act.mean" and self.grid.store_policy_mean:
                self.optional.discard(name)
                continue
            if self.grid.wide:
                value = (
                    value[-1].copy()
                    if name in ("obs.actor", "obs.critic")
                    else value.copy()
                )
            self.columns.setdefault(name, []).append(value)

    def finish(self) -> Window:
        order = sorted(
            range(len(self.grid.pieces)),
            key=lambda i: (self.grid.pieces[i].episode, self.grid.pieces[i].t0),
        )
        pieces = [self.grid.pieces[i] for i in order]
        arrays = LazyArrays(
            {
                f"episode.{name}": np.asarray(
                    [getattr(p, key) for p in pieces], np.int64
                )
                for name, key in (
                    ("id", "episode"),
                    ("t0", "t0"),
                    ("steps", "steps"),
                    ("outcome", "outcome"),
                )
            }
        )
        arrays["episode.policy_version"] = np.asarray(
            [self.versions[i] for i in order], np.int64
        )
        self._take_columns(arrays, order, pieces)
        records = arrays.pop("record")
        arrays.update(split(records, "rec.", self.record_names, self.record_widths))
        for name, source in (
            ("valid.transition", self.grid.valid),
            ("reward", self.grid.reward),
        ):
            arrays.pending[name] = Column([], source[..., None], pieces)
            arrays[name] = arrays[name].reshape(-1)
        if self.grid.wide:
            arrays.pending["act.exec"] = Column([], self.grid.action, pieces)
        primary = {"obs.actor", "obs.critic", "act.exec"}
        for name in list(arrays.pending):
            if not self.grid.wide or name not in primary:
                arrays[name]
        w = Window(arrays)
        w.telemetry = self.grid
        w.primary_view = "grid" if self.grid.wide else "segmented"
        return w

    def _take_columns(
        self, arrays: LazyArrays, order: Sequence[int], pieces: Sequence[Piece]
    ) -> None:
        """Moves channel sources to the window, releasing the builder's ownership."""
        for name in list(self.columns):
            values = self.columns.pop(name)
            if name in _OPTIONAL_NAMES and name not in self.optional:
                _check_strict_optional(name, len(values), len(pieces))
                continue
            rows = [values[i] for i in order]
            if self.grid.wide and name in ("obs.actor", "obs.critic"):
                source = self.grid.obs if name == "obs.actor" else self.grid.critic
                arrays.pending[name] = Column(rows, source, pieces)
            else:
                arrays.pending[name] = Column(rows)


_OPTIONAL_CHANNELS: tuple[tuple[str, str], ...] = (
    ("policy_mean", "act.mean"),
    ("expert", "act.expert"),
    ("memory_prev", "mem.prev"),
    ("memory_next", "mem.next"),
    ("parameter_generation", "policy.parameter_generation"),
)
_OPTIONAL_NAMES: frozenset[str] = frozenset(name for _, name in _OPTIONAL_CHANNELS)
_STRICT_OPTIONAL_NAMES: frozenset[str] = frozenset({"policy.parameter_generation"})


def _optional_channels(include_policy_mean: bool = True) -> tuple[tuple[str, str], ...]:
    if include_policy_mean:
        return _OPTIONAL_CHANNELS
    return tuple(pair for pair in _OPTIONAL_CHANNELS if pair[1] != "act.mean")


def _check_strict_optional(name: str, present: int, total: int) -> None:
    if name in _STRICT_OPTIONAL_NAMES and 0 < present < total:
        raise ValueError(
            f"mixed {name} presence across episode pieces ({present}/{total})"
        )


def split(
    rows: np.ndarray, prefix: str, names: Sequence[str], widths: Sequence[int]
) -> dict[str, np.ndarray]:
    out, offset = {}, 0
    for name, width in zip(names, widths):
        out[prefix + name] = rows[:, offset : offset + width]
        offset += width
    return out
