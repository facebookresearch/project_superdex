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

"""A sum all-reduce of one flat tensor in a few message steps, over Gloo's point-to-point messages.

Gloo's ``all_reduce`` is a ring of about 4 x world sequential messages, each costing a round trip
(Gloo sends a buffer only once its receiver has posted it), so across hosts it is latency-bound.
Here a reduce-scatter then an all-gather walk the digits of the rank in mixed radix (`radices`,
whose product is the world size): in each step a rank exchanges one part of the tensor with every
other rank of its digit's group at once. That is 2 x len(radices) steps with every receive posted
up front, while each rank still sends and receives the minimum, (1 - 1/world) of the tensor per
phase. Each element is summed by one rank in a fixed order, then copied to the others: every rank
gets the same bits, which differ from the ring's only by the order of the summation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.distributed as dist

# One step of the reduce-scatter: this rank's digit, the boundaries of the step's parts and the
# rank (in the group) holding each digit of this rank's digit group.
_Step = tuple[int, list[int], list[int]]


def default_radices(world: int) -> list[int]:
    """Two factors of `world` as close as possible, or `world` itself when it is small or
    prime."""
    if world <= 8:
        return [world]
    low = max(d for d in range(1, math.isqrt(world) + 1) if world % d == 0)
    return [world] if low == 1 else [low, world // low]


class RadixAllReduce:
    """In-place sum over the ranks of `group` (default: the world) of a contiguous 1-D tensor; a
    CUDA tensor goes through pinned host memory, as in Gloo's own CUDA all-reduce."""

    def __init__(
        self,
        radices: Sequence[int] | None = None,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        group = group or dist.group.WORLD
        if group is None:
            raise RuntimeError("RadixAllReduce needs an initialized process group")
        self.group: dist.ProcessGroup = group
        self.rank, self.world = group.rank(), group.size()
        self.radices: list[int] = (
            list(radices) if radices else default_radices(self.world)
        )
        if math.prod(self.radices) != self.world or min(self.radices) < 1:
            raise ValueError(
                f"radices {self.radices} do not multiply to the world size {self.world}"
            )
        self._plans: dict[int, tuple[list[_Step], int]] = {}
        self._buffers: dict[tuple[int, torch.dtype, bool], torch.Tensor] = {}

    def __call__(self, tensor: torch.Tensor) -> None:
        if tensor.dim() != 1 or not tensor.is_contiguous():
            raise ValueError("RadixAllReduce takes a contiguous 1-D tensor")
        if self.world == 1 or tensor.numel() == 0:
            return
        host = tensor
        if tensor.device.type != "cpu":
            host = self._buffer(tensor.numel(), tensor.dtype, pinned=True)
            host.copy_(tensor)
        self._reduce(host)
        if host is not tensor:
            tensor.copy_(host, non_blocking=True)

    def _buffer(self, numel: int, dtype: torch.dtype, pinned: bool) -> torch.Tensor:
        key = (numel, dtype, pinned)
        if key not in self._buffers:
            self._buffers[key] = torch.empty(numel, dtype=dtype, pin_memory=pinned)
        return self._buffers[key]

    def _plan(self, numel: int) -> tuple[list[_Step], int]:
        """The steps for a tensor of `numel` elements, and the elements the reduce-scatter
        receives."""
        if numel not in self._plans:
            steps, received, lo, hi, stride = [], 0, 0, numel, self.world
            for radix in self.radices:
                stride //= radix
                digit = self.rank // stride % radix
                bounds = [lo + (hi - lo) * q // radix for q in range(radix + 1)]
                peers = [self.rank + (q - digit) * stride for q in range(radix)]
                steps.append((digit, bounds, peers))
                lo, hi = bounds[digit], bounds[digit + 1]
                received += (radix - 1) * (hi - lo)
            self._plans[numel] = steps, received
        return self._plans[numel]

    def _reduce(self, x: torch.Tensor) -> None:
        steps, received = self._plan(x.numel())
        scratch = self._buffer(received, x.dtype, pinned=False)
        reduced, gathered = self._post_receives(x, steps, scratch)
        m, sends = len(steps), []
        for tag, (digit, bounds, peers) in enumerate(steps):
            sends += [
                self.group.send([x[bounds[q] : bounds[q + 1]]], peer, tag)
                for q, peer in enumerate(peers)
                if q != digit and bounds[q + 1] > bounds[q]
            ]
            kept = x[bounds[digit] : bounds[digit + 1]]
            for part, work in reduced[tag]:
                work.wait()
                kept.add_(part)
        for tag in reversed(range(m)):
            digit, bounds, peers = steps[tag]
            own = x[bounds[digit] : bounds[digit + 1]]
            if own.numel():
                sends += [
                    self.group.send([own], peer, m + tag)
                    for q, peer in enumerate(peers)
                    if q != digit
                ]
            for work in gathered[tag]:
                work.wait()
        for work in sends:
            work.wait()

    def _post_receives(
        self, x: torch.Tensor, steps: list[_Step], scratch: torch.Tensor
    ) -> tuple[list[list[tuple[torch.Tensor, dist.Work]]], list[list[dist.Work]]]:
        """Every receive, posted before the first send so that every send finds its receiver
        ready: by step, the reduce-scatter's (each with its part of `scratch`) and the
        all-gather's, which land in place, as a rank has sent each part it receives back."""
        m, reduced, offset = len(steps), [], 0
        for tag, (digit, bounds, peers) in enumerate(steps):
            size = bounds[digit + 1] - bounds[digit]
            posted = []
            for q, peer in enumerate(peers):
                if q != digit and size:
                    part = scratch[offset : offset + size]
                    offset += size
                    posted.append((part, self.group.recv([part], peer, tag)))
            reduced.append(posted)
        gathered = [
            [
                self.group.recv([x[bounds[q] : bounds[q + 1]]], peer, m + tag)
                for q, peer in enumerate(peers)
                if q != digit and bounds[q + 1] > bounds[q]
            ]
            for tag, (digit, bounds, peers) in enumerate(steps)
        ]
        return reduced, gathered
