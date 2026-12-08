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

from collections.abc import Mapping, Sequence

import numpy as np
from superdex.lab import DRIVER_POLICY, FAILURE, NONFINITE, SUCCESS
from superdex.learning.common.grid import Grid


class Window:
    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self.arrays = dict(arrays)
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
        self.grid: Grid | None = None
        """The same decisions by time and stream, set by the runner."""

    @classmethod
    def from_episodes(
        cls,
        episodes: Sequence[Mapping],
        record_names: Sequence[str],
        record_widths: Sequence[int],
    ) -> Window:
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
        for key, name in (("policy_mean", "act.mean"), ("expert", "act.expert")):
            if all(e.get(key) is not None for e in pieces):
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


def split(
    rows: np.ndarray, prefix: str, names: Sequence[str], widths: Sequence[int]
) -> dict[str, np.ndarray]:
    out, offset = {}, 0
    for name, width in zip(names, widths):
        out[prefix + name] = rows[:, offset : offset + width]
        offset += width
    return out
