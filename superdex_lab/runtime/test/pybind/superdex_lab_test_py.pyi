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

"""Test-only bindings: one term on one env and one curriculum's pooling, for parity tests."""

from collections.abc import Sequence

class Error(RuntimeError): ...

class TermHarness:
    """One C++ term on one env whose features a test supplies by name, in `features` order."""
    def __init__(
        self,
        kind: str,
        params: str,
        features: Sequence[tuple[str, int]],
        control_dt: float = 0.05,
        curriculum: bool = False,
    ) -> None: ...
    def evaluate(
        self, features: Sequence[Sequence[float]], steps: int = 1, outcome: int = ...
    ) -> float: ...
    def reset(self) -> None: ...
    @property
    def state(self) -> list[float]: ...
    @state.setter
    def state(self, value: Sequence[float]) -> None: ...

def pool_curricula(
    kind: str,
    params: str,
    value: float,
    step_sums: Sequence[float],
    common_step: int,
    envs: int,
    previous_common_step: int,
) -> float: ...
