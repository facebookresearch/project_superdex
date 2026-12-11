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

import json
import types
import unittest
from typing import Any

from superdex.learning.common.run import Runner


def scores(summary: dict[str, Any]) -> dict[str, float]:
    collector = types.SimpleNamespace(eval_summary=lambda: (json.dumps(summary), []))
    runner = types.SimpleNamespace(collector=collector)
    return Runner._eval_scores(runner)  # pyrefly: ignore[bad-argument-type]


class EvalScoresTest(unittest.TestCase):
    def test_metric_means_and_metric_success(self) -> None:
        out = scores(
            {
                "episodes": 4,
                "successRate": 0.75,
                "successSource": "metric:reorient/successes",
                "metrics": {"reorient/successes": 2.5, "object_dropped": 0.25},
            }
        )
        self.assertEqual(
            out,
            {
                "eval/reorient/successes": 2.5,
                "eval/object_dropped": 0.25,
                "eval/success_metric_rate": 0.75,
            },
        )

    def test_no_success_metric_gives_no_rate_key(self) -> None:
        out = scores({"episodes": 4, "successRate": 0.0, "metrics": {"lifted": 0.5}})
        self.assertEqual(out, {"eval/lifted": 0.5})

    def test_non_finite_means_are_left_out(self) -> None:
        out = scores(
            {
                "episodes": 4,
                "successRate": 0.0,
                "metrics": {"a": float("nan"), "b": float("inf"), "c": 1.5, "d": None},
            }
        )
        self.assertEqual(out, {"eval/c": 1.5})

    def test_scorer_refusing_a_non_finite_mean_gives_no_keys(self) -> None:
        def refuse() -> tuple[str, list[str]]:
            raise OverflowError("json: !finite")

        runner = types.SimpleNamespace(
            collector=types.SimpleNamespace(eval_summary=refuse)
        )
        self.assertEqual(
            Runner._eval_scores(runner),  # pyrefly: ignore[bad-argument-type]
            {},
        )

    def test_no_metrics_gives_no_keys(self) -> None:
        self.assertEqual(scores({"episodes": 4, "successRate": 0.0}), {})
