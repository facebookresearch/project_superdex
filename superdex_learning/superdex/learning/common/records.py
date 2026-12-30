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

from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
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
            self._grid_states(grid, "obs.actor", critic=False)
            if grid.critic_dim:
                self._grid_states(grid, "obs.critic", critic=True)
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

    def _grid_states(self, grid: Grid, key: str, *, critic: bool) -> None:
        source = self[key]
        rows = np.zeros((grid.steps, grid.envs, source.shape[1]), np.float32)
        successors = np.zeros((grid.envs, source.shape[1]), np.float32)
        resets: dict[tuple[int, int], np.ndarray] = {}
        offset = 0
        for p in sorted(grid.pieces, key=lambda p: (p.episode, p.t0)):
            dest = slice(p.start, p.start + p.steps)
            rows[dest, p.stream] = source[offset : offset + p.steps]
            if p.steps:
                succ = source[offset + p.steps]
                successors[p.stream] = succ
                if (
                    rkey := grid.reset_key(p.stream, p.start, p.steps, p.outcome)
                ) is not None:
                    resets[rkey] = succ.copy()
            offset += p.steps + 1
        grid.set_states(rows, successors, resets, critic=critic)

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
                arrays[_OPTIONAL_CHANNEL_NAMES["policy_mean"]] = np.zeros(
                    (0, action_dim), np.float32
                )
            if include_expert:
                arrays[_OPTIONAL_CHANNEL_NAMES["expert"]] = np.zeros(
                    (0, action_dim), np.float32
                )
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
        present_all: dict[str, bool] = {}
        for key, name in _optional_channels(include_policy_mean):
            present = sum(e.get(key) is not None for e in pieces)
            _check_strict_optional(name, present, len(pieces))
            present_all[name] = present == len(pieces)
        for e in pieces:
            _check_paired_optional(
                {name: e.get(key) is not None for key, name in _OPTIONAL_CHANNELS}
            )
        _check_paired_optional(present_all)
        for key, name in _optional_channels(include_policy_mean):
            if present_all[name]:
                arrays[name] = np.concatenate([e[key] for e in pieces])
        records = np.concatenate([e["record"] for e in pieces])
        arrays.update(split(records, "rec.", record_names, record_widths))
        return cls(arrays)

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
        all_policy: bool = False,
        records: Mapping[str, np.ndarray] | None = None,
        piece_policy_versions: Sequence[int] | np.ndarray | None = None,
        **grid_kwargs: Any,
    ) -> Window:
        """Build a validated paired ``Window`` and ``Grid`` from core arrays and a generic ``channels`` map.

        ``records`` and ``piece_policy_versions`` align with ``pieces`` (each piece owns
        ``p.steps + 1`` state rows in each ``records`` array) and are reordered into canonical
        ``(episode, t0)`` order. Nonempty windows require a ``driver`` channel or ``all_policy=True``.
        """
        if not isinstance(all_policy, bool):
            raise TypeError(f"all_policy must be bool, got {type(all_policy).__name__}")
        grid = Grid.from_arrays(
            obs,
            next_obs,
            action,
            reward,
            outcome,
            episode_step,
            valid,
            lengths,
            pieces,
            channels=channels,
            finals=finals,
            terminals=terminals,
            **grid_kwargs,
        )
        order, ordered = _ordered_pieces(grid)
        versions = _resolve_piece_versions(
            piece_policy_versions, order, len(grid.pieces), grid.policy_version
        )
        arrays = _init_grid_arrays(grid, ordered, versions)
        _attach_grid_channels(arrays, grid, ordered, include_exec=True)
        total_steps = sum(p.steps for p in ordered)
        if grid.driver is not None:
            drv = _gather_1d(grid.driver, ordered)
            if all_policy and not bool((drv == DRIVER_POLICY).all()):
                raise ValueError("all_policy=True conflicts with non-policy drivers")
            arrays["driver"] = drv
        elif total_steps == 0:
            arrays["driver"] = np.zeros(0, np.uint8)
        elif all_policy:
            arrays["driver"] = np.full(total_steps, DRIVER_POLICY, np.uint8)
        else:
            raise ValueError(
                "nonempty Window.from_arrays requires driver or explicit all_policy=True"
            )
        if records is not None:
            _attach_records(arrays, grid, order, records)
        arrays.pending["obs.actor"] = Column(
            _piece_tails(ordered, grid.next_at),
            grid.obs,
            ordered,
        )
        if grid.critic_dim:
            arrays.pending["obs.critic"] = Column(
                _piece_tails(ordered, lambda r, s: grid.next_at(r, s, critic=True)),
                grid.critic,
                ordered,
            )
        if grid.policy_mean is not None:
            arrays.pending[_OPTIONAL_CHANNEL_NAMES["policy_mean"]] = Column(
                [], grid.policy_mean, ordered
            )
        _attach_extra_channels(arrays, grid, ordered)
        return _finalize_window(cls, arrays, grid)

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
        present = {name: event.get(key) is not None for key, name in _OPTIONAL_CHANNELS}
        _check_paired_optional(present)
        total = len(self.versions) + 1
        for name in _STRICT_OPTIONAL_NAMES:
            _check_strict_optional(
                name, len(self.columns.get(name, ())) + int(present[name]), total
            )
        self.grid.add(event)
        self.versions.append(int(event["policy_version"]))
        policy_mean_col = _OPTIONAL_CHANNEL_NAMES["policy_mean"]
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
            if (
                self.grid.wide
                and name == policy_mean_col
                and self.grid.store_policy_mean
            ):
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
        order, pieces = _ordered_pieces(self.grid)
        versions = np.asarray([self.versions[i] for i in order], np.int64)
        arrays = _init_grid_arrays(self.grid, pieces, versions)
        self._take_columns(arrays, order, pieces)
        records = arrays.pop("record")
        arrays.update(split(records, "rec.", self.record_names, self.record_widths))
        _attach_grid_channels(arrays, self.grid, pieces)
        primary = {"obs.actor", "obs.critic", "act.exec"}
        for name in list(arrays.pending):
            if not self.grid.wide or name not in primary:
                arrays[name]
        return _finalize_window(Window, arrays, self.grid)

    def _take_columns(
        self, arrays: LazyArrays, order: Sequence[int], pieces: Sequence[Piece]
    ) -> None:
        """Moves channel sources to the window, releasing the builder's ownership."""
        _check_paired_optional(
            {
                name: name in self.optional
                and len(self.columns.get(name, ())) == len(pieces)
                for name in _OPTIONAL_NAMES
            }
        )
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
_OPTIONAL_CHANNEL_NAMES: Mapping[str, str] = dict(_OPTIONAL_CHANNELS)
_OPTIONAL_NAMES: frozenset[str] = frozenset(_OPTIONAL_CHANNEL_NAMES.values())
_STRICT_OPTIONAL_NAMES: frozenset[str] = frozenset(
    {_OPTIONAL_CHANNEL_NAMES["parameter_generation"]}
)
_PAIRED_OPTIONAL_NAMES: tuple[tuple[str, str], ...] = (
    (_OPTIONAL_CHANNEL_NAMES["memory_prev"], _OPTIONAL_CHANNEL_NAMES["memory_next"]),
)


def _optional_channels(include_policy_mean: bool = True) -> tuple[tuple[str, str], ...]:
    if include_policy_mean:
        return _OPTIONAL_CHANNELS
    pm = _OPTIONAL_CHANNEL_NAMES["policy_mean"]
    return tuple(pair for pair in _OPTIONAL_CHANNELS if pair[1] != pm)


def _check_strict_optional(name: str, present: int, total: int) -> None:
    if name in _STRICT_OPTIONAL_NAMES and 0 < present < total:
        raise ValueError(
            f"mixed {name} presence across episode pieces ({present}/{total})"
        )


def _check_paired_optional(present: Mapping[str, bool]) -> None:
    for a, b in _PAIRED_OPTIONAL_NAMES:
        if present.get(a, False) != present.get(b, False):
            raise ValueError(f"{a} and {b} must both be present or both absent")


def _ordered_pieces(grid: Grid) -> tuple[list[int], list[Piece]]:
    order = sorted(
        range(len(grid.pieces)),
        key=lambda i: (grid.pieces[i].episode, grid.pieces[i].t0),
    )
    return order, [grid.pieces[i] for i in order]


def _init_grid_arrays(
    grid: Grid, pieces: Sequence[Piece], versions: np.ndarray
) -> LazyArrays:
    ep_cols = (
        ("id", "episode"),
        ("t0", "t0"),
        ("steps", "steps"),
        ("outcome", "outcome"),
    )
    vals = {
        f"episode.{n}": np.asarray([getattr(p, k) for p in pieces], np.int64)
        for n, k in ep_cols
    }
    vals["episode.policy_version"] = versions
    return LazyArrays(vals)


def _gather_1d(source: np.ndarray, pieces: Sequence[Piece]) -> np.ndarray:
    return Column([], source[..., None], pieces).materialize().reshape(-1)


def _attach_grid_channels(
    arrays: LazyArrays,
    grid: Grid,
    pieces: Sequence[Piece],
    *,
    include_exec: bool | None = None,
) -> None:
    for name, source in (("valid.transition", grid.valid), ("reward", grid.reward)):
        arrays.pending[name] = Column([], source[..., None], pieces)
        arrays[name] = arrays[name].reshape(-1)
    if grid.wide if include_exec is None else include_exec:
        arrays.pending["act.exec"] = Column([], grid.action, pieces)


def _finalize_window(cls: type[Window], arrays: LazyArrays, grid: Grid) -> Window:
    w = cls(arrays)
    w.telemetry = grid
    w.primary_view = "grid" if grid.wide else "segmented"
    return w


def _resolve_piece_versions(
    raw: Sequence[int] | np.ndarray | None,
    order: Sequence[int],
    count: int,
    default_version: int,
) -> np.ndarray:
    if raw is None:
        return np.full(count, default_version, np.int64)
    i64 = np.iinfo(np.int64)
    if isinstance(raw, np.ndarray):
        if raw.shape != (count,) or raw.dtype.kind not in ("i", "u"):
            raise ValueError(f"piece_policy_versions must be int array ({count},)")
        if raw.dtype.kind == "u" and raw.size > 0 and int(raw.max()) > i64.max:
            raise ValueError("piece_policy_versions overflows signed int64")
        return raw[list(order)].astype(np.int64, copy=True)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TypeError("piece_policy_versions must be a sequence of ints")
    if len(raw) != count:
        raise ValueError(f"piece_policy_versions length {len(raw)} != {count}")
    out: list[int] = []
    for idx in order:
        v = raw[idx]
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise TypeError("piece_policy_versions entries must be int")
        iv = int(v)
        if iv < i64.min or iv > i64.max:
            raise ValueError(f"piece_policy_versions[{idx}] overflows signed int64")
        out.append(iv)
    return np.asarray(out, np.int64)


def _attach_records(
    arrays: LazyArrays,
    grid: Grid,
    order: Sequence[int],
    records: Mapping[str, np.ndarray],
) -> None:
    lens = [p.steps + 1 for p in grid.pieces]
    total_states = sum(lens)
    offsets = np.r_[0, np.cumsum(lens)]
    identity = list(order) == list(range(len(order)))
    for name, arr in records.items():
        ok_k = isinstance(name, str) and bool(name) and not name.startswith("rec.")
        ok_v = isinstance(arr, np.ndarray) and arr.dtype == np.float32
        if not (ok_k and ok_v and arr.ndim == 2 and arr.shape[0] == total_states):
            raise ValueError(f"invalid record channel {name!r}")
        if identity or not order:
            arrays[f"rec.{name}"] = arr.copy()
        else:
            slices = [arr[int(offsets[i]) : int(offsets[i + 1])] for i in order]
            arrays[f"rec.{name}"] = np.concatenate(slices, axis=0)


_RESERVED_WINDOW_NAMES: frozenset[str] = frozenset(
    {
        "obs.actor",
        "obs.critic",
        "act.exec",
        "driver",
        "reward",
        "valid.transition",
    }
)
_RESERVED_WINDOW_PREFIXES: tuple[str, ...] = ("episode.", "obs.image.", "rec.")


def _attach_extra_channels(  # noqa: C901
    arrays: LazyArrays, grid: Grid, ordered: Sequence[Piece]
) -> None:
    """Lazily register generic ``grid.channels`` into window channels without collisions."""
    ch = grid.channels
    paired = grid.finals.keys()
    if bad := sorted(paired & _OPTIONAL_CHANNEL_NAMES.keys()):
        raise ValueError(
            f"per-decision optional channel(s) cannot pair with next_*: {bad}"
        )
    next_keys = {f"next_{k}" for k in paired}
    keys = [k for k in ch if k not in next_keys]
    for key in keys:
        if (
            key in _OPTIONAL_NAMES
            or key in _RESERVED_WINDOW_NAMES
            or key.startswith(_RESERVED_WINDOW_PREFIXES)
        ):
            raise ValueError(f"channel {key!r} collides with reserved name")
        if key.startswith("image.") and (not key[6:] or key not in paired):
            raise ValueError(
                f"image channel {key!r} requires non-empty name and next_{key}"
            )
    _check_paired_optional({name: key in ch for key, name in _OPTIONAL_CHANNELS})
    if "memory_prev" in ch:
        mp, mn = ch["memory_prev"], ch["memory_next"]
        if mp.dtype != np.float32 or mn.dtype != np.float32 or mp.ndim != 3:
            raise ValueError(
                f"memory_prev/memory_next must be float32 ({grid.steps}, {grid.envs}, M)"
            )
        if mp.shape != mn.shape:
            raise ValueError(f"memory_prev shape {mp.shape} != memory_next {mn.shape}")
        if bool(grid.taken.any()) and not (
            bool(np.isfinite(mp[grid.taken]).all())
            and bool(np.isfinite(mn[grid.taken]).all())
        ):
            raise ValueError(
                "memory_prev/memory_next contains non-finite value on taken transition"
            )
    if "expert" in ch and (
        ch["expert"].dtype != np.float32 or ch["expert"].shape != grid.action.shape
    ):
        raise ValueError(f"expert must be float32 {grid.action.shape}")
    if "parameter_generation" in ch and (
        ch["parameter_generation"].dtype != np.int64
        or ch["parameter_generation"].ndim != 2
    ):
        raise ValueError(
            f"parameter_generation must be int64 {(grid.steps, grid.envs)}"
        )
    for key in keys:
        arr = ch[key]
        col_name = (
            f"obs.{key}"
            if key.startswith("image.")
            else _OPTIONAL_CHANNEL_NAMES.get(key, key)
        )
        if key in arrays or col_name in arrays:
            raise ValueError(
                f"channel {key!r} (-> {col_name!r}) collides with existing channel"
            )
        if key in paired:
            nxt = ch[f"next_{key}"]
            arrays.pending[col_name] = Column(
                _piece_tails(ordered, lambda r, s, nxt=nxt: nxt[r, s]),
                arr,
                ordered,
            )
        else:
            arrays.pending[col_name] = Column([], arr, ordered)


def _piece_tails(
    ordered: Sequence[Piece], lookup: Callable[[int, int], np.ndarray]
) -> list[np.ndarray]:
    return [lookup(p.start + p.steps - 1, p.stream).copy() for p in ordered]


def split(
    rows: np.ndarray, prefix: str, names: Sequence[str], widths: Sequence[int]
) -> dict[str, np.ndarray]:
    out, offset = {}, 0
    for name, width in zip(names, widths):
        out[prefix + name] = rows[:, offset : offset + width]
        offset += width
    return out
