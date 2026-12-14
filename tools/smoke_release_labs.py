#!/usr/bin/env python3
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

# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///

"""Train every release lab for two iterations with `superdex-train`.

    python3 tools/smoke_release_labs.py --wheelhouse wheelhouse

The release labs are the lines of `superdex_lab/release_labs.txt`: a lab file and, optionally, the
learn file it trains with, relative to `assets/`. Each trains for `--iterations` iterations on
`--num-envs` envs and `--threads` threads, within `--timeout` seconds, with the `superdex-train`
of this interpreter's environment, or, with `--wheelhouse`, of a new virtual environment that
installs the wheelhouse's superdex-physics, superdex-robotics, superdex-lab and superdex-learning
first, by path, so that no index's release of the same name replaces them. Their other
requirements come from the package index; Torch from `--torch-index-url` when it is given, e.g. PyTorch's CPU
index, which keeps GPU libraries out of the download.

A lab passes when its run exits 0, logs every iteration with finite losses and no nonfinite
episodes, and writes its final policy. One line per lab: PASS or FAIL, the run's wall seconds,
and the last iteration's env steps per hour, over the whole iteration (collection and update) and
over collection alone. The runs stay in `--log-dir`. Exit status 1 when any lab fails.

A learn file named `<name>.dagger_ppo.superdex_learn` trains with `superdex-train dagger_ppo`. The
release ships no DAgger experts: when its teacher's experts are missing, the lab trains with PPO on
the learn file without its section `dagger`, and its line says so.

A lab whose pose pools are missing trains on small ones, which superdex-lab's `superdex_pose_pools`
builds into its run's folder with the command README.md in the pools' folder gives and a few draws
(`SMALL_POSE_POOLS`); pools that are there are used as they are.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import venv
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

# The wheels installed with --wheelhouse, by path: pip takes these files, never an index's
# release of the same name and version, or a later one.
WHEELS = ("superdex_physics", "superdex_robotics", "superdex_lab", "superdex_learning")

# A lab whose pose pools are missing trains on small ones that the command README.md in their
# folder gives builds with these draws added.
SMALL_POSE_POOLS = ("--n", "1000", "--goals", "64", "--starts", "64", "--eval", "16")


@dataclass(frozen=True)
class ReleaseLab:
    lab: str
    learn: str | None

    @property
    def algorithm(self) -> str:
        """`superdex-train`'s algorithm: `dagger_ppo` for a `*.dagger_ppo.superdex_learn`, else
        `ppo`."""
        if self.learn and Path(self.learn).name.endswith(".dagger_ppo.superdex_learn"):
            return "dagger_ppo"
        return "ppo"


@dataclass
class Result:
    lab: str
    passed: bool = False
    seconds: float = 0.0
    env_steps_per_hour: float = 0.0
    collect_env_steps_per_hour: float = 0.0
    problems: list[str] = field(default_factory=list)
    log: str = ""  # superdex-train's output, once it ran
    note: str = ""  # what the run left out, e.g. DAgger without its experts


def read_release_labs(path: Path) -> list[ReleaseLab]:
    """The file's `<lab> [<learn>]` lines; blank lines and # comments are skipped."""

    labs, stems = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        names = line.split()
        if not names or names[0].startswith("#"):
            continue
        if len(names) > 2:
            raise SystemExit(
                f"{path}:{number}: expected `<lab> [<learn>]`, got {line!r}"
            )
        # The stem names the lab's log and run directory.
        stem = Path(names[0]).name.split(".")[0]
        if not stem or stem in stems:
            raise SystemExit(
                f"{path}:{number}: {names[0]} needs a file name of its own"
            )
        stems.add(stem)
        labs.append(ReleaseLab(names[0], names[1] if len(names) > 1 else None))
    if not labs:
        raise SystemExit(f"{path} lists no labs")
    return labs


def repository() -> Path:
    return Path(__file__).resolve().parent.parent


def create_environment(
    directory: Path, wheelhouse: Path, torch_index_url: str | None
) -> Path:
    """A new virtual environment with the wheelhouse's superdex wheels (`WHEELS`); returns its
    interpreter."""

    venv.EnvBuilder(with_pip=True, clear=True).create(directory)
    python = next(
        candidate
        for candidate in (
            directory / "bin" / "python",
            directory / "Scripts" / "python.exe",
        )
        if candidate.exists()
    )
    wheels = []
    for name in WHEELS:
        found = sorted(wheelhouse.glob(f"{name}-*.whl"))
        if len(found) != 1:
            raise SystemExit(
                f"expected one {name} wheel in {wheelhouse}; found {len(found)}"
            )
        wheels.append(str(found[0]))
    pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
    if torch_index_url:
        _run([*pip, "torch", "--index-url", torch_index_url])
    _run([*pip, "--find-links", str(wheelhouse), *wheels])
    return python


def fnv1a64(path: Path) -> str:
    """The file's FNV-1a 64 hash, as a lab names a pose pool's."""
    value = 0xCBF29CE484222325
    for byte in path.read_bytes():
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def pose_pools_command(folder: Path) -> list[str]:
    """The superdex_pose_pools command README.md in `folder` gives, split at spaces; empty when it
    gives none."""
    readme = folder / "README.md"
    command = ""
    for line in (
        readme.read_text(encoding="utf-8").splitlines() if readme.is_file() else []
    ):
        if not command and not line.startswith("superdex_pose_pools "):
            continue
        command += line.removesuffix("\\") + " "
        if not line.endswith("\\"):
            break
    return command.split()


def _pose_pool_specs(lab: dict) -> list[dict]:
    outputs = lab.get("outputs", {})
    if not isinstance(outputs, dict):
        raise ValueError("outputs must be an object")
    specs = []
    for key in ("events", "commands"):
        if key in lab and key in outputs:
            raise ValueError(f"{key} is set both flat and in outputs")
        entries = outputs.get(key, lab.get(key, []))
        if not isinstance(entries, list):
            raise ValueError(f"{key} must be a list")
        specs.extend(entries)
    return specs


def lab_with_small_pose_pools(  # noqa: C901
    lab: Path, out: Path, builder: str | None, root: Path
) -> Path:
    """`lab`, or, when pose pools it names are missing, a copy of it in `out` that reads small ones
    built there (see SMALL_POSE_POOLS) with their hashes: its starts pools and its goal banks'
    files. `builder` is the superdex_pose_pools command and `root` the repository its README.md
    paths are relative to."""
    data = json.loads(lab.read_text(encoding="utf-8"))
    built: set[Path] = set()

    def small(folder: Path, name: str) -> Path:
        if folder not in built:
            built.add(folder)
            command = pose_pools_command(folder)
            if len(command) < 3 or builder is None:
                raise RuntimeError(f"cannot build the pose pools of {folder}")
            out.mkdir(parents=True, exist_ok=True)
            _run(
                [
                    builder,
                    str(root / command[1]),
                    str(out),
                    *command[3:],
                    *SMALL_POSE_POOLS,
                ]
            )
        return out / name

    changed = False
    for spec in _pose_pool_specs(data):
        params = spec.get("params", {})
        pool = params.get("pool")
        if isinstance(pool, str) and not (lab.parent / pool).exists():
            path = small((lab.parent / pool).parent, Path(pool).name)
            params["pool"], params["poolFnv1a64"] = str(path), fnv1a64(path)
            changed = True
        banks_file = params.get("goalBanks")
        if not isinstance(banks_file, str):
            continue
        banks_path = lab.parent / banks_file
        banks = json.loads(banks_path.read_text(encoding="utf-8"))
        rewritten = False
        for bank in banks.get("banks", {}).values():
            for key in ("goals", "goalJoints", "evalTasks"):
                name = bank.get(key)
                if not isinstance(name, str):
                    continue
                original = banks_path.parent / name
                if original.exists():
                    # The copy lives elsewhere: it names the pools that are there by their path.
                    bank[key] = str(original.resolve())
                else:
                    bank[f"{key}Fnv1a64"] = fnv1a64(small(banks_path.parent, name))
                    rewritten = True
        if rewritten:
            copy = out / banks_path.name
            copy.write_text(json.dumps(banks, indent=2) + "\n", encoding="utf-8")
            params["goalBanks"] = str(copy)
            changed = True
    if not changed:
        return lab
    # Its other relative paths still resolve against the original's folder.
    data["directory"] = str(lab.parent)
    copy = out / lab.name
    copy.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return copy


def missing_experts(learn: Path) -> list[str]:
    """The experts a dagger_ppo learn file's teacher names that are not beside the teacher. The
    release ships the teacher, so a learn file naming no teacher, or one that is not there, is an
    error rather than a missing expert."""

    dagger = json.loads(learn.read_text(encoding="utf-8")).get("dagger", {})
    if not dagger.get("teacher_policy"):
        raise ValueError(f"{learn} names no dagger.teacher_policy")
    teacher = learn.parent / dagger["teacher_policy"]
    if not teacher.is_file():
        raise ValueError(f"{learn} names a teacher that is not there: {teacher}")
    named = json.loads(teacher.read_text(encoding="utf-8")).get("params", {})
    return [
        name
        for name in named.get("experts", [])
        if name and not (teacher.parent / name).is_file()
    ]


def without_dagger(learn: Path, out: Path) -> Path:
    """A copy of `learn` in `out` without its section `dagger`: its PPO settings."""

    data = json.loads(learn.read_text(encoding="utf-8"))
    data.pop("dagger", None)
    copy = out / learn.name.replace(".dagger_ppo.", ".ppo.")
    copy.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return copy


def _run(command: list[str]) -> None:
    print(f"[smoke_release_labs] $ {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)


def train_command(
    trainer: Path, lab: ReleaseLab, run_dir: Path, args: argparse.Namespace
) -> list[str]:
    command = [str(trainer)]
    if lab.algorithm != "ppo":
        command.append(lab.algorithm)
    command += ["--lab", str(args.assets / lab.lab)]
    if lab.learn:
        command += ["--learn", str(args.assets / lab.learn)]
    return command + [
        "--log_dir",
        str(run_dir),
        "--iterations",
        str(args.iterations),
        "--num_envs",
        str(args.num_envs),
        "--threads",
        str(args.threads),
    ]


def read_rows(log: Path, result: Result) -> list[dict[str, object]]:
    """The log's rows. A line that is not a JSON object (a run killed mid-write) is one of
    `result`'s problems, not an error."""

    rows = []
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        if not isinstance(row, dict):
            result.problems.append(f"log.jsonl line {number} is not a JSON object")
            continue
        rows.append(row)
    return rows


def judge_run(run_dir: Path, iterations: int, result: Result) -> None:
    """Adds to `result` what the run's log and checkpoints show: its problems, and the last
    iteration's env steps per hour."""

    rows = read_rows(run_dir / "log.jsonl", result)
    if len(rows) != iterations:
        result.problems.append(f"log.jsonl has {len(rows)} of {iterations} iterations")
    for index, row in enumerate(rows):
        losses = {key: value for key, value in row.items() if key.startswith("Loss/")}
        if not losses:
            result.problems.append(f"iteration {index} logged no losses")
        for key, value in losses.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                result.problems.append(f"iteration {index}: {key} = {value}")
        for key, value in row.items():
            if key.startswith("train/nonfinite") and value != 0:
                result.problems.append(f"iteration {index}: {key} = {value}")
    if not (run_dir / f"model_{iterations - 1}.superdex_policy").exists():
        result.problems.append(f"no model_{iterations - 1}.superdex_policy")
    if rows:
        last = rows[-1]
        try:
            result.env_steps_per_hour = 3600.0 * last["env_steps"] / last["iteration_s"]
            result.collect_env_steps_per_hour = (
                3600.0 * last["env_steps"] / last["collect_s"]
            )
        except (KeyError, TypeError, ZeroDivisionError):
            result.problems.append(
                "the last iteration logged no env_steps, iteration_s or collect_s"
            )


def smoke(
    trainer: Path, pose_pools: str | None, lab: ReleaseLab, args: argparse.Namespace
) -> Result:
    result = Result(lab.lab)
    stem = Path(lab.lab).name.split(".")[0]
    # A run directory with a checkpoint resumes, so every smoke starts in a new one.
    run_dir = Path(tempfile.mkdtemp(prefix=f"{stem}.", dir=args.log_dir))
    output = run_dir / "superdex_train.log"
    started = time.monotonic()
    try:
        lab_file = lab_with_small_pose_pools(
            args.assets / lab.lab,
            run_dir / "pose_pools",
            pose_pools,
            args.assets.parent,
        )
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        result.problems.append(f"pose pools: {error}")
        return result
    learn = lab.learn
    if lab.algorithm == "dagger_ppo":
        try:
            missing = missing_experts(args.assets / lab.learn)
            if missing:
                learn = str(without_dagger(args.assets / lab.learn, run_dir))
                result.note = f"PPO only: the release ships no DAgger experts ({len(missing)} missing)"
        except (OSError, ValueError) as error:
            result.problems.append(f"dagger: {error}")
            return result
    result.log = str(output)
    with output.open("w", encoding="utf-8") as stream:
        try:
            completed = subprocess.run(
                train_command(trainer, ReleaseLab(str(lab_file), learn), run_dir, args),
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
            if completed.returncode != 0:
                result.problems.append(f"superdex-train exited {completed.returncode}")
        except subprocess.TimeoutExpired:
            result.problems.append(f"superdex-train ran past {args.timeout} s")
    result.seconds = time.monotonic() - started
    judge_run(run_dir, args.iterations, result)
    result.passed = not result.problems
    return result


def report(result: Result, args: argparse.Namespace) -> None:
    status = "PASS" if result.passed else "FAIL"
    print(
        f"{status} {result.lab}: {result.seconds:.1f} s, "
        f"{result.env_steps_per_hour / 1e6:.2f}M env steps/h "
        f"(collection {result.collect_env_steps_per_hour / 1e6:.2f}M/h), "
        f"{args.num_envs} envs x {args.threads} threads",
        flush=True,
    )
    if result.note:
        print(f"    {result.note}", flush=True)
    for problem in result.problems:
        print(f"    {problem}", flush=True)
    if not result.passed and result.log:
        lines = (
            Path(result.log).read_text(encoding="utf-8", errors="replace").splitlines()
        )
        print("\n".join(f"    | {line}" for line in lines[-30:]), flush=True)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--labs", type=Path, default=repository() / "superdex_lab" / "release_labs.txt"
    )
    parser.add_argument("--assets", type=Path, default=repository() / "assets")
    parser.add_argument(
        "--wheelhouse",
        type=Path,
        help="Install the superdex wheels from here into a new environment.",
    )
    parser.add_argument(
        "--torch-index-url", help="The index to install Torch from first."
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        help="Where the runs, their output and the environment go. Default: a new temp dir.",
    )
    parser.add_argument(
        "--json-out", type=Path, help="Also write the results here as JSON."
    )
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--timeout", type=float, default=600.0, help="Seconds per lab.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    labs = read_release_labs(args.labs)
    args.assets = args.assets.resolve()
    args.log_dir = (
        args.log_dir or Path(tempfile.mkdtemp(prefix="superdex-release-labs-"))
    ).resolve()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[smoke_release_labs] {len(labs)} labs; runs in {args.log_dir}", flush=True)
    if args.wheelhouse:
        python = create_environment(
            args.log_dir / "venv", args.wheelhouse.resolve(), args.torch_index_url
        )
        scripts = python.parent
    else:
        scripts = Path(sysconfig.get_path("scripts"))
    trainer = shutil.which("superdex-train", path=str(scripts))
    if trainer is None:
        raise SystemExit(f"no superdex-train in {scripts}")
    pose_pools = shutil.which("superdex_pose_pools", path=str(scripts))
    results = []
    for lab in labs:
        results.append(smoke(Path(trainer), pose_pools, lab, args))
        report(results[-1], args)
    if args.json_out:
        args.json_out.write_text(
            json.dumps([asdict(r) for r in results], indent=2) + "\n", encoding="utf-8"
        )
    failed = sum(not result.passed for result in results)
    print(
        f"[smoke_release_labs] {len(results) - failed} of {len(results)} labs pass",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
