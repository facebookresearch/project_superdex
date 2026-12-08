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

"""The success rate of a fixed evaluation, with its Wilson 95% interval."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from superdex.lab import SUCCESS


def wilson(
    successes: int, count: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if count < 1 or not 0 <= successes <= count:
        raise ValueError("invalid full-outcome evaluation denominator")
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = (
        z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def success_rate(pieces: Sequence[Mapping]) -> tuple[float, float, float]:
    """The share of episodes that ended in SUCCESS, and its interval's bounds."""
    successes = sum(p["outcome"] == SUCCESS for p in pieces)
    return (successes / len(pieces), *wilson(successes, len(pieces)))
