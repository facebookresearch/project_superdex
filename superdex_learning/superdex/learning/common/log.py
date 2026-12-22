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

"""Metrics to log.jsonl and TensorBoard (and an optional sink, e.g. W&B); a resumed run appends to
both."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Mapping

from tensorboardX.event_file_writer import EventsWriter
from tensorboardX.proto.event_pb2 import Event
from tensorboardX.summary import scalar as scalar_summary


Sink = Callable[[Mapping[str, float], int], None]
"""Where `RunLog` also sends each entry's scalars, with its step."""


class RunLog:
    def __init__(self, directory: str, sink: Sink | None = None) -> None:
        """`sink` gets each entry's TensorBoard scalars with its step."""
        self._jsonl = open(os.path.join(directory, "log.jsonl"), "a", encoding="utf-8")
        # We flush every step, so write directly rather than starting a multiprocessing queue
        # and a resource tracker for TensorBoard's background thread.
        logdir = os.path.join(directory, "tensorboard")
        os.makedirs(logdir, exist_ok=True)
        self._tensorboard = EventsWriter(os.path.join(logdir, "events"))
        self._sink = sink

    def write(self, entry: dict, step: int) -> None:
        finite = {
            k: None if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in entry.items()
        }
        self._jsonl.write(json.dumps(finite, allow_nan=False) + "\n")
        self._jsonl.flush()
        scalars = {
            tag: scalar
            for tag, scalar in entry.items()
            if isinstance(scalar, (int, float)) and math.isfinite(scalar)
        }
        wall_time = time.time()
        for tag, scalar in scalars.items():
            self._tensorboard.write_event(
                Event(
                    wall_time=wall_time, step=step, summary=scalar_summary(tag, scalar)
                )
            )
        self._tensorboard.flush()
        if self._sink is not None:
            self._sink(scalars, step)

    def mark(self, entry: dict) -> None:
        """An event row, e.g. a resume's marker: to ``log.jsonl`` only, not to TensorBoard or the
        sink, whose steps it would repeat."""
        self._jsonl.write(json.dumps(entry, allow_nan=False) + "\n")
        self._jsonl.flush()

    def close(self) -> None:
        self._tensorboard.close()
        self._jsonl.close()
