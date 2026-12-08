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

"""A schedule for PPO's state-independent action std: s(i) = start (end / start)^(t / N) at
iteration i, with t = min(max(i - begin, 0), N): `start` until iteration `begin`, then an exponential
to `end` over N = `iterations` and `end` after. Opt in with the runner config's ``std_schedule``
{"start", "end", "iterations", "mode", "begin"}:

- mode "fixed": the std is s(i), without a gradient.
- mode "cap": the std stays learned, clamped to at most s(i).
- mode "floor": the std stays learned, clamped to at least s(i); state-dependent std heads too
  (HeteroscedasticGaussianDistribution). Lowering a trained actor's floor at once lets its std fall
  to wherever the head's raw output sat below the old floor; annealing it, e.g. 0.2 to 0.05 over N
  iterations from `begin`, moves the floor a little each iteration.

It is a function of the iteration alone, so a resumed run takes the std it would have had.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from rsl_rl.modules import GaussianDistribution, HeteroscedasticGaussianDistribution


@dataclass(frozen=True)
class StdSchedule:
    start: float
    end: float
    iterations: int
    mode: str = "fixed"
    begin: int = 0

    def __post_init__(self) -> None:
        if not (self.start > 0 and self.end > 0 and self.iterations > 0):
            raise ValueError("std_schedule needs start > 0, end > 0 and iterations > 0")
        if self.begin < 0:
            raise ValueError("std_schedule's begin is >= 0")
        if self.mode not in ("fixed", "cap", "floor"):
            raise ValueError("std_schedule's mode is fixed, cap or floor")

    @staticmethod
    def parse(cfg: dict[str, Any] | None) -> StdSchedule | None:
        return None if cfg is None else StdSchedule(**cfg)

    def value(self, iteration: int) -> float:
        frac = min(max(iteration - self.begin, 0), self.iterations) / self.iterations
        return self.start * (self.end / self.start) ** frac

    def attach(self, dist: object) -> None:
        """Checks that `dist` has a std the schedule can set, within its std_range (a cap never
        raises the configured ceiling, a floor never lowers the configured floor): mode floor takes
        any Gaussian std, the others a state-independent one; with mode fixed, takes the std out of
        the gradient."""
        if not isinstance(dist, GaussianDistribution) or (
            self.mode != "floor"
            and isinstance(dist, HeteroscedasticGaussianDistribution)
        ):
            raise TypeError("std_schedule needs a state-independent Gaussian std")
        low, high = dist.std_range
        if not all(low <= v <= high for v in (self.start, self.end)):
            raise ValueError(
                "std_schedule's values must lie in the distribution's std_range"
            )
        if self.mode == "fixed":
            _param(dist).requires_grad_(False)

    def apply(self, dist: GaussianDistribution, iteration: int) -> None:
        """Sets `dist`'s std (fixed), upper clamp (cap) or lower clamp (floor) to the schedule's value
        at `iteration`."""
        s = self.value(iteration)
        if self.mode == "floor":
            dist.std_range[0] = s
            dist.log_std_range[0] = math.log(s)
            return
        if self.mode == "cap":
            dist.std_range[1] = s
            dist.log_std_range[1] = math.log(s)
            return
        with torch.no_grad():
            _param(dist).fill_(s if dist.std_type == "scalar" else math.log(s))


def _param(dist: GaussianDistribution) -> torch.nn.Parameter:
    return dist.std_param if dist.std_type == "scalar" else dist.log_std_param
