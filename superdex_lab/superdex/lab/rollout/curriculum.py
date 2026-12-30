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

"""Shared Torch-free curriculum pooling and global-parameter tracking.

Used by both ``Runner`` (multi-rank ``superdex-train``) and ``RolloutSampler``
(single- or multi-runner third-party loops) so both share one curriculum clock,
pooling rule, undeclared-global guard, and checkpoint state format.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from superdex.lab.rollout.grid import check_int

logger: logging.Logger = logging.getLogger(__name__)


def normalize_curriculum_globals(
    curriculum_names: Sequence[str],
    raw_globals: Sequence[str],
) -> tuple[str, ...]:
    """Pad ``curriculum_globals`` with empty strings to match ``curriculum_names``."""
    padded = tuple(raw_globals)
    if len(padded) < len(curriculum_names):
        padded = padded + ("",) * (len(curriculum_names) - len(padded))
    return padded


class CurriculumTracker:
    """Owns the curriculum clock, C++ pooling, global pushing, and checkpoint state for one Collector."""

    def __init__(
        self,
        collector: Any,
        *,
        total_envs: int,
        log: logging.Logger | None = None,
    ) -> None:
        if total_envs < 1:
            raise ValueError(f"`total_envs` must be at least 1, got {total_envs}.")
        self._collector: Any = collector
        self._log: logging.Logger = log or logger
        self.total_envs: int = int(total_envs)
        self.curriculum_names: tuple[str, ...] = tuple(collector.curriculum_names)
        self.curriculum_globals: tuple[str, ...] = normalize_curriculum_globals(
            self.curriculum_names, getattr(collector, "curriculum_globals", ())
        )
        self.declared_globals: frozenset[str] = frozenset(collector.global_names())
        self.logged_only: frozenset[str] = frozenset(
            name
            for name, glob in zip(self.curriculum_names, self.curriculum_globals)
            if not glob
        )
        self.curriculum: dict[str, float] = {
            str(name): float(val)
            for name, val in zip(collector.global_names(), collector.global_defaults)
        }
        self._decisions_all: int = 0
        self._base_step_counter: int = 0
        self._decisions_since_base: int = 0
        self._last_pooled_step: int = 0
        self.warned_undeclared: bool = False

    @property
    def has_curricula(self) -> bool:
        return bool(self.curriculum_names)

    @property
    def keys(self) -> list[str]:
        return [
            glob or name
            for name, glob in zip(self.curriculum_names, self.curriculum_globals)
        ]

    @property
    def decisions_all(self) -> int:
        return self._decisions_all

    @decisions_all.setter
    def decisions_all(self, value: int) -> None:
        v = int(value)
        self._decisions_all = v
        self._base_step_counter = 0
        self._decisions_since_base = v
        self._last_pooled_step = self.common_step_counter

    @property
    def common_step_counter(self) -> int:
        """Decisions per env so far across all ranks/runners."""
        return self._base_step_counter + self._decisions_since_base // self.total_envs

    def advance(self, decisions: int) -> None:
        """Advance the decision clock by ``decisions`` without pooling yet."""
        if decisions < 0:
            raise ValueError(f"`decisions` must be non-negative, got {decisions}.")
        self._decisions_all += int(decisions)
        self._decisions_since_base += int(decisions)

    def metrics(self) -> dict[str, float]:
        return {f"Curriculum/{name}": val for name, val in self.curriculum.items()}

    def pool(
        self,
        sums: NDArray[np.floating],
        *,
        common_step_counter: int | None = None,
        total_envs: int | None = None,
        reduce_sums: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    ) -> None:
        """Pool ``[T, C]`` per-step curriculum sums in C++ and update ``self.curriculum``."""
        if not self.curriculum_names:
            return
        arr = np.asarray(sums, dtype=np.float64)
        expected_c = len(self.curriculum_names)
        if arr.ndim != 2 or arr.shape[1] != expected_c:
            raise ValueError(
                f"curriculum sums shape {arr.shape} does not match expected (T, {expected_c})."
            )
        if reduce_sums is not None:
            arr = np.asarray(reduce_sums(arr), dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != expected_c:
                raise ValueError(
                    f"reduced curriculum sums shape {arr.shape} != (T, {expected_c})."
                )
        keys = self.keys
        step_counter = (
            self.common_step_counter
            if common_step_counter is None
            else int(common_step_counter)
        )
        envs = self.total_envs if total_envs is None else int(total_envs)
        values = self._collector.pool_curricula(
            [self.curriculum.get(k, 0.0) for k in keys],
            arr.ravel().tolist(),
            step_counter,
            envs,
            previous_common_step=self._last_pooled_step,
        )
        self.curriculum.update(zip(keys, (float(v) for v in values)))
        self._last_pooled_step = step_counter

    def push_globals(self) -> dict[str, float]:
        """Push declared curriculum globals to the bound collector."""
        undeclared = sorted(
            set(self.curriculum) - self.declared_globals - self.logged_only
        )
        if undeclared and not self.warned_undeclared:
            self._log.warning(
                "the envs declare no globals %s: kept in checkpoints, not pushed",
                undeclared,
            )
            self.warned_undeclared = True
        pushed = {
            name: val
            for name, val in self.curriculum.items()
            if name in self.declared_globals
        }
        if pushed:
            self._collector.set_globals(pushed)
        return pushed

    def step(
        self,
        sums: NDArray[np.floating] | None,
        *,
        decisions: int,
        total_envs: int | None = None,
        reduce_sums: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    ) -> dict[str, float]:
        """Advance the decision clock, pool ``sums``, push globals, and return log metrics."""
        if decisions < 0:
            raise ValueError(f"`decisions` must be non-negative, got {decisions}.")
        next_envs = self.total_envs
        next_base = self._base_step_counter
        next_since_base = self._decisions_since_base
        if total_envs is not None:
            if total_envs < 1:
                raise ValueError(f"`total_envs` must be at least 1, got {total_envs}.")
            next_envs = int(total_envs)
            if next_envs != self.total_envs:
                next_base = self.common_step_counter
                next_since_base = 0
        next_since_base += int(decisions)
        next_counter = next_base + next_since_base // next_envs

        if self.curriculum_names:
            if sums is None:
                raise ValueError(
                    "Curriculum sums are required when the lab declares curricula."
                )
            self.pool(
                sums,
                common_step_counter=next_counter,
                total_envs=next_envs,
                reduce_sums=reduce_sums,
            )

        self.total_envs = next_envs
        self._base_step_counter = next_base
        self._decisions_since_base = next_since_base
        self._decisions_all += int(decisions)
        if self.curriculum_names:
            self.push_globals()
        return self.metrics()

    def state_dict(self) -> dict[str, Any]:
        return {
            "common_step_counter": self.common_step_counter,
            "decisions_all": self.decisions_all,
            "total_envs": self.total_envs,
            "decisions_since_base": self._decisions_since_base % self.total_envs,
            "last_pooled_step": self._last_pooled_step,
            "curriculum": dict(self.curriculum),
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        push: bool = True,
        total_envs: int | None = None,
    ) -> None:
        envs = (
            self.total_envs
            if total_envs is None
            else check_int("total_envs", total_envs, 1)
        )
        counter = check_int(
            "common_step_counter", state.get("common_step_counter", 0), 0
        )
        saved_envs = check_int("total_envs", state.get("total_envs", envs), 1)
        remainder = check_int(
            "decisions_since_base",
            state.get("decisions_since_base", 0),
            0,
            saved_envs - 1,
        )
        decisions = check_int(
            "decisions_all",
            state.get("decisions_all", counter * saved_envs + remainder),
            remainder,
        )
        previous = check_int(
            "last_pooled_step", state.get("last_pooled_step", counter), 0
        )
        self.total_envs = envs
        self._base_step_counter = counter
        self._last_pooled_step = previous
        self._decisions_since_base = remainder if envs == saved_envs else 0
        self._decisions_all = decisions
        saved = state.get("curriculum", {})
        if isinstance(saved, Mapping):
            self.curriculum.update({str(k): float(v) for k, v in saved.items()})
        if push and self.curriculum:
            self.push_globals()
