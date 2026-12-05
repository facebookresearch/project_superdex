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

"""Writes a pose-reaching train goal pool that oversamples the goals whose joints lie near a joint
limit, from superdex_pose_pools' files for one robot. Standard library only.

A train goal pool holds TCP poses only. Each train goal is a row of the source pool (every sampled
configuration, its joints included) that is valid and in the workspace, in the same order, so a
walk over the source recovers each goal's joints; the valid in-workspace rows it passes over must be
the eval tasks' goals or starts. A goal is near a limit when some joint lies within ``--within`` of its range from
either end. The output repeats each near goal's row ``--near-copies`` times and each other goal's
``--far-copies`` times, so a uniform draw over it picks a near goal with probability
s = n M / (n M + f (N - M)) for M near goals of N. That is a mix of uniform draws over all goals and
a share p = (s - M/N) / (1 - M/N) of draws over the near goals alone, which the header records. The
eval goals are never read into the output.

    python3 near_limit_goals.py \\
        --source source.pose_pool --goals goals.pose_pool \\
        --eval-tasks eval_tasks.pose_pool --limits '[[-2.7437, 2.7437], ...]' \\
        --out goals_nearlimit10.pose_pool

Prints one JSON line: the header's near-limit summary and the file's FNV-1a hash, which a lab's
``poolFnv1a64`` names.
"""

from __future__ import annotations

import argparse
import json
import struct
from collections.abc import Sequence
from dataclasses import dataclass

FORMAT = "superdex_pose_pool/1"
POSE = 7
"""A goal's columns: x y z qx qy qz qw."""


@dataclass
class Pool:
    header: dict[str, object]
    columns: int
    data: bytes
    """The rows, float32 little endian."""
    fnv1a64: str
    """The file's FNV-1a hash, which a lab's poolFnv1a64 names."""

    @property
    def rows(self) -> int:
        return len(self.data) // (4 * self.columns)

    def row(self, i: int) -> tuple[float, ...]:
        size = 4 * self.columns
        return struct.unpack_from(f"<{self.columns}f", self.data, i * size)

    def row_bytes(self, i: int) -> bytes:
        size = 4 * self.columns
        return self.data[i * size : (i + 1) * size]


def fnv1a64(data: bytes) -> str:
    h = 14695981039346656037
    for byte in data:
        h = ((h ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def read_pool(path: str) -> Pool:
    with open(path, "rb") as f:
        raw = f.read()
    newline = raw.index(b"\n")
    header = json.loads(raw[:newline])
    columns, rows = int(header["columns"]), int(header["rows"])
    data = raw[newline + 1 :]
    if header.get("format") != FORMAT or len(data) != 4 * columns * rows:
        raise ValueError(f"{path} is not a {FORMAT} file of {rows} x {columns} float32")
    return Pool(header, columns, data, fnv1a64(raw))


def encode_pool(header: dict[str, object], columns: int, data: bytes) -> bytes:
    """A pool file's bytes, as the C++ WritePosePool writes them (picojson's sorted keys)."""
    header = {
        **header,
        "format": FORMAT,
        "columns": columns,
        "rows": len(data) // (4 * columns),
    }
    return (
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        + b"\n"
        + data
    )


def limit_gap(joints: Sequence[float], limits: Sequence[Sequence[float]]) -> float:
    """The joints' closest approach to a limit, as a share of that joint's range."""
    return min(min(q - lo, hi - q) / (hi - lo) for q, (lo, hi) in zip(joints, limits))


def goal_joints(
    source: Pool, goals: Pool, joints: int
) -> tuple[list[tuple[float, ...]], list[int]]:
    """Each train goal's joints, and the source rows of the valid in-workspace configurations that
    are not train goals (the eval tasks' goals and starts)."""
    found: list[tuple[float, ...]] = []
    skipped: list[int] = []
    for i in range(source.rows):
        row = source.row(i)
        scene, self_collision, in_workspace = row[joints + POSE :]
        if scene or self_collision or not in_workspace:
            continue
        if len(found) < goals.rows and row[joints : joints + POSE] == goals.row(
            len(found)
        ):
            found.append(row[:joints])
        else:
            skipped.append(i)
    if len(found) != goals.rows:
        raise ValueError(
            f"matched {len(found)} of the {goals.rows} train goals to source rows"
        )
    return found, skipped


def build(
    source: Pool,
    goals: Pool,
    eval_tasks: Pool,
    limits: Sequence[Sequence[float]],
    within: float,
    near_copies: int,
    far_copies: int,
) -> tuple[dict[str, object], bytes]:
    """The oversampled pool's header and rows."""
    joints = len(limits)
    if source.columns != joints + POSE + 3 or goals.columns != POSE:
        raise ValueError(
            f"expected a {joints + 10}-column source and a {POSE}-column goal pool"
        )
    if eval_tasks.columns != 2 * joints + POSE:
        raise ValueError(f"expected {2 * joints + POSE}-column eval tasks")
    if not (0 < within < 0.5) or near_copies < 1 or far_copies < 1:
        raise ValueError("within must be in (0, 0.5) and the copies at least 1")
    if any(not lo < hi for lo, hi in limits):
        raise ValueError("each limit must be [low, high] with low < high")
    # The limits must be the bounds the source drew from: every joint within them, and the
    # extremes of the draws at them.
    for j, (lo, hi) in enumerate(limits):
        values = [source.row(i)[j] for i in range(source.rows)]
        tolerance = 1e-3 * (hi - lo)
        if min(values) < lo - 1e-6 or max(values) > hi + 1e-6:
            raise ValueError(
                f"joint {j}: source joints outside the limits [{lo}, {hi}]"
            )
        if min(values) > lo + tolerance or max(values) < hi - tolerance:
            raise ValueError(
                f"joint {j}: the source's draws do not reach the limits [{lo}, {hi}]"
            )
    found, skipped = goal_joints(source, goals, joints)
    eval_goals = {eval_tasks.row(t)[joints + POSE :] for t in range(eval_tasks.rows)}
    eval_starts = {eval_tasks.row(t)[:joints] for t in range(eval_tasks.rows)}
    eval_poses = {
        eval_tasks.row(t)[joints : joints + POSE] for t in range(eval_tasks.rows)
    }
    in_eval = eval_goals | eval_starts
    if any(source.row(i)[:joints] not in in_eval for i in skipped):
        raise ValueError(
            "a valid in-workspace source row is neither a train goal nor in an eval task"
        )
    if any(q in in_eval for q in found) or any(
        goals.row(g) in eval_poses for g in range(goals.rows)
    ):
        raise ValueError("a train goal is an eval task's configuration")
    near = [limit_gap(q, limits) < within for q in found]
    out = bytearray()
    for g, is_near in enumerate(near):
        out += goals.row_bytes(g) * (near_copies if is_near else far_copies)
    count = sum(near)
    uniform = count / goals.rows
    share = (
        near_copies * count / (near_copies * count + far_copies * (goals.rows - count))
    )
    header = {
        k: v for k, v in goals.header.items() if k not in ("format", "columns", "rows")
    }
    header["content"] = (
        f"train goal TCP poses (x y z qx qy qz qw); a goal with a joint within {within:.0%} of "
        f"its range from a limit repeats {near_copies} times, the others {far_copies}"
    )
    header["nearLimit"] = {
        "within": within,
        "limits": [list(map(float, lim)) for lim in limits],
        "nearCopies": near_copies,
        "farCopies": far_copies,
        "goals": goals.rows,
        "nearGoals": count,
        "nearShareUniform": round(uniform, 6),
        "nearShareOfDraws": round(share, 6),
        "drawsFromNearGoalsAlone": round((share - uniform) / (1 - uniform), 6),
        "goalsFnv1a64": goals.fnv1a64,
        "evalRowsSkipped": len(skipped),
    }
    return header, bytes(out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--source", required=True, help="superdex_pose_pools' S_source.pose_pool"
    )
    parser.add_argument(
        "--goals", required=True, help="its S_goals.pose_pool (train goals)"
    )
    parser.add_argument(
        "--eval-tasks", required=True, help="its S_eval_tasks.pose_pool"
    )
    parser.add_argument(
        "--limits",
        required=True,
        help="the arm's joint limits the source drew from, JSON [[low, high], ...]",
    )
    parser.add_argument(
        "--within", type=float, default=0.10, help="share of a joint's range"
    )
    parser.add_argument("--near-copies", type=int, default=3)
    parser.add_argument("--far-copies", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    header, data = build(
        read_pool(args.source),
        read_pool(args.goals),
        read_pool(args.eval_tasks),
        json.loads(args.limits),
        args.within,
        args.near_copies,
        args.far_copies,
    )
    encoded = encode_pool(header, POSE, data)
    with open(args.out, "wb") as f:
        f.write(encoded)
    print(
        json.dumps(
            {
                **header["nearLimit"],
                "rows": len(data) // (4 * POSE),
                "fnv1a64": fnv1a64(encoded),
            }
        )
    )


if __name__ == "__main__":
    main()
