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

"""Train a SuperDex Lab task with PPO (RSL-RL's) on the C++ Collector.

    superdex-train [ppo|dagger_ppo] --lab LAB.superdex_lab [--learn LEARN.superdex_learn] \
        --log_dir DIR

``--lab`` names the task's ``.superdex_lab``: data on disk, read at run time, so a task edit needs
no rebuild. Rewards, metrics and curricula are the lab's C++ terms.

``--learn`` names a ``.superdex_learn``: PPO's settings for the task, RSL-RL's runner config as a
JSON object (see ``ppo.default_config``), plus run options (``RunConfig``: ``record``,
``action_scale``, ``eval_every``, ``eval_episodes``, ``initial_eval``, ``eval_envs``, ``record_every``,
``record_episodes``, ``record_seconds``, ``record_bundle``, ``record_video``); without it the
defaults apply. ``record_every`` N > 0 records every N-th checkpoint in a low-priority process
beside the run (common/record_worker.py: ``superdex_record_episodes --viz`` into
``<log_dir>/records/<it>/``, a replay bundle with ``record_bundle``, an mp4 with ``record_video``);
training does not wait for it, and a requested tool that is not found fails the run at startup.
``num_steps_per_env`` (each window's decisions per env), ``save_interval`` and ``timeout_bootstrap`` (``ppo.TimeoutBootstrap``: ``"current_state"``, RSL-RL's, or
``"next_state"``) are the runner config's. Its sections ``std_schedule`` (ppo/std_schedule.py)
and ``warm_start`` (ppo/warm_start.py: steps that steady PPO started from a trained actor) are
PPO's own. ``--set KEY=VALUE`` (values parse
as JSON, else text) sets any of these by dotted key over the file's, e.g.
``algorithm.learning_rate``.

``dagger_ppo`` trains PPO's actor-critic by DAgger from a scripted teacher policy, then by PPO
(dagger/dagger_ppo.py): its own settings are the learn file's section ``dagger``
(``DaggerPpoConfig``, e.g. ``dagger.teacher_policy``), the rest PPO's.

One process per rank. Under ``torchrun`` every rank runs its own Collector over ``--num_envs`` envs
with disjoint episode IDs and seeds, and the ranks all-reduce row-weighted gradients over Gloo;
``--rank_cores`` pins each rank to its own CPUs (Linux), so one host emulates hosts of different
sizes. Every rank writes the run's lab to ``--log_dir``'s ``params/`` (its paths absolute,
lab_files.read_lab) and runs it. Rank 0 writes there too ``params/agent.yaml``,
``params/agent.json``, ``params/args.yaml``, the learn file as it was,
``params/engine_defaults.json``, and the config its collector runs with the run's provenance
(``resolved.superdex_lab``, ``run.json``); checkpoints every ``save_interval`` iterations, at the end
and on SIGTERM:
``model_<it>.pt`` (RSL-RL's layout) with ``model_<it>.json`` (its env state) and
``model_<it>.superdex_policy`` (the policy, for ``superdex_eval --policy``); ``tensorboard/`` and
``log.jsonl`` with one JSON object per iteration: the slowest rank's ``collect_s``, ``learn_s`` and
``iteration_s``, all ranks' ``env_steps`` and ``sim_s``, ``realtime_x`` (sim_s per collect_s), the
``rank_*`` lists, ``suppressed_logs`` (the C++ runtime warnings ``--log_repeats`` kept from
printing, all ranks'), then the algorithm's and the task's log keys (rank 0's).

``--iterations`` is the run's length, by default the learn file's ``max_iterations`` (or --set's); a
run with neither is refused. ``params/run.json`` records it and its source (``cli`` or
``learn_file``).

``--collector_event_timeout_s`` (default 600) fails the run with a TimeoutError when a window waits
that long, by the wall clock, for its next Collector event; a run paused longer (SIGSTOP) fails
when it resumes. ``params/run.json`` records it.

Diagnostics for stuck and slow runs (common/hang.py), none of which changes what a run computes:
every log line names its rank (``[rank r/W]``); a phase of an iteration (collect, update, the
ranks' gather, evaluation, checkpoint) without progress for ``--hang_dump_s`` (default 600, 0 for
never) dumps every Python thread's stack to stderr once and the run goes on, as does the Collector
event timeout before it fails the run, and ``kill -USR1`` at any time; ``log.jsonl`` names the
slowest collect's rank (``straggler_rank``) and its time over the median rank's
(``straggler_x``), and rank 0 logs a warning at 2x or more; stdout and stderr are line-buffered.

Runs survive preemption. ``--iterations`` counts the whole run: a run whose ``--log_dir`` (or else
``--sync_dir``) has a checkpoint resumes from the latest one and runs the iterations left; without
one it starts from ``--resume_from`` (a checkpoint or a run directory), if given. SIGTERM, or a
scheduler's notice of a graceful preemption (``Training.preemption_notice``), ends the run after
the iteration in flight with a checkpoint and exit status 143, so a scheduler retries it.
``--sync_dir`` mirrors ``--log_dir`` to another directory every ``--sync_interval_s`` and at exit.

A trainer with more (its own PPO class, other algorithms, run options and recipes, run-directory
storage, short lab names, a log sink, a preemption notice, keys of its own in the run file)
subclasses ``Training`` and passes it to ``parse_args`` and ``train``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import (
    AbstractContextManager,
    contextmanager,
    ExitStack,
    nullcontext,
    suppress,
)
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import timedelta
from functools import partial
from types import FrameType, TracebackType, UnionType
from typing import Any, get_args, get_origin, get_type_hints, Union

import numpy as np
import superdex.lab as sdl
import torch
import torch.distributed as dist
import yaml
from superdex.learning.common import record_worker
from superdex.learning.common.budget import GlobalBudget
from superdex.learning.common.checkpoints import (
    fetch,
    is_remote,
    latest_checkpoint,
    Mirror,
    restore,
    resume_count,
    synced,
    trim_log,
)
from superdex.learning.common.distributed import gather
from superdex.learning.common.episodes import lab_failure_terminations
from superdex.learning.common.hang import (
    call_bounded,
    dump_stacks_on_sigusr1,
    HANG_DUMP_S,
    line_buffered_output,
    tag_rank_logs,
)
from superdex.learning.common.log import Sink
from superdex.learning.common.run import (
    Algorithm,
    CheckpointIoHook,
    close_algorithm,
    EnvSpec,
    EVENT_TIMEOUT_S,
    PolicyCaptureHook,
    rank_log,
    Recipe,
    RunConfig,
    Runner,
    StopReason,
)
from superdex.learning.dagger.dagger_ppo import DaggerPpo, DaggerPpoConfig
from superdex.learning.lab_files import (
    copy_lab,
    copy_learn,
    lab_name,
    lab_path,
    read_lab,
    read_learn,
    success_source,
    write_run_lab,
)
from superdex.learning.ppo.ppo import default_config, Ppo, radices, timeout_bootstrap

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSetup:
    """A rank's run beyond PPO's own: the recipe (run.Recipe), what writes the run's lab
    (`write_lab(lab, directory)`, returning its path), the extra record features, and whether the
    ranks are collectors of one learner process instead of Gloo ranks."""

    recipe: Recipe | None = None
    write_lab: Callable[[str, str], str] = copy_lab
    record: list[str] = field(default_factory=list)
    learner: bool = False
    cameras: bool = False
    eval_envs: int | None = None
    """Override the Collector's configured evaluation pool; None uses the run settings."""


class Training:
    """The trainer's choices: PPO and DAgger into PPO, labs by path, run directories on the file
    system. A trainer with more overrides these."""

    program: str = "superdex.learning.trainer"
    """The program a run's provenance names."""
    algorithms: tuple[str, ...] = ("ppo", "dagger_ppo")
    ranked: tuple[str, ...] = ("ppo", "dagger_ppo")
    """The algorithms that run on several Gloo ranks; their windows stop by a global budget there
    by default."""
    config: type[RunConfig] = RunConfig
    """The run options (a ``.superdex_learn``'s or ``--set``'s that are not the algorithm's)."""
    ppo: type[Ppo] = Ppo
    """The PPO of ``ppo`` runs and of ``dagger_ppo``'s PPO updates: `Ppo` or a subclass, e.g. one
    that also reports on each update."""
    final_sync_timeout_s: float = 30.0
    """How long a preempted run's final sync may take before the run exits for its requeue."""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add launcher options not shared with the public trainer."""

    def init_process_group(
        self,
        args: argparse.Namespace,
        device: str,
        rank: int,
        world_size: int,
        timeout: timedelta | None,
    ) -> dict[str, object]:
        dist.init_process_group(
            backend="gloo", rank=rank, world_size=world_size, timeout=timeout
        )
        return {}

    def lab_names(self) -> Mapping[str, str]:
        """Short names for labs on the command line, by their paths."""
        return {}

    def lab_path(self, lab: str) -> str:
        return lab_path(lab, self.lab_names())

    def mirrors(self) -> Mapping[str, Mirror]:
        """Run-directory storage beyond the file system, by URL prefix (checkpoints.Mirror)."""
        return {}

    def checkpoint_hook(self) -> CheckpointIoHook | None:
        """What observes the run's checkpoint saves and resumes, asked for after `setup`."""
        return None

    def capture_hook(self) -> PolicyCaptureHook | None:
        """What captures detached policies at scheduled evaluation boundaries, after `setup`."""
        return None

    def split_settings(
        self, values: dict[str, Any], algorithm: str
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """`values` as the run options (`config`'s), the runner config and the algorithm's own
        settings (dagger_ppo: its section `dagger`)."""
        run, rest = run_options(values, self.config)
        dagger = pop_section(rest, "dagger") if algorithm == "dagger_ppo" else None
        return run, ppo_config(rest), dagger or {}

    def setup(
        self,
        args: argparse.Namespace,
        run_cfg: RunConfig,
        values: dict[str, Any],
        labs: list[str],
        lab_index: int,
    ) -> RunSetup:
        """This rank's run beyond the algorithm (see RunSetup), before any rank starts."""
        return RunSetup(record=list(run_cfg.record))

    def prepare_collector(
        self,
        setup: RunSetup,
        collector: sdl.Collector,
        run_cfg: RunConfig,
        args: argparse.Namespace,
        spec: EnvSpec,
        agent_cfg: dict[str, Any],
        *,
        lab_index: int,
        rank: int,
        world_size: int,
        threads: int,
    ) -> RunSetup:
        """Finish the setup for algorithms that need the Collector's layout at construction."""
        return setup

    def make_algorithm(
        self,
        args: argparse.Namespace,
        scale: np.ndarray,
        spec: EnvSpec,
        agent_cfg: dict[str, Any],
        values: dict[str, Any],
        rank: int,
        world_size: int,
        device: str,
        setup: RunSetup,
        collectors: int,
    ) -> Algorithm:
        """The run's algorithm: `ppo`, or for dagger_ppo DaggerPpo over it from `values` (its
        section `dagger`)."""
        if args.algorithm == "dagger_ppo":
            return DaggerPpo(
                spec,
                build(DaggerPpoConfig, values, args.seed, device),
                agent_cfg,
                scale,
                args.num_envs,
                rank,
                world_size,
                device,
                ppo_class=self.ppo,
            )
        return self.ppo(
            spec,
            agent_cfg,
            scale,
            args.num_envs,
            rank,
            world_size,
            device,
            args.grad_all_reduce,
        )

    def revision(self, flag: str | None) -> tuple[str | None, str | None]:
        """The revision the run's code came from and where it was read: ``flag``, --revision."""
        return (flag, "flag") if flag else (None, None)

    def provenance(self, run_cfg: RunConfig) -> dict[str, Any]:
        """Keys the run file (params/run.json) records beyond the trainer's own. Rank 0 calls it
        once, before training starts; its values must be JSON, and a key the trainer writes
        itself is refused."""
        return {}

    def log_sink(
        self,
        args: argparse.Namespace,
        lab: str,
        agent_cfg: dict[str, Any],
        values: dict[str, Any],
        run_cfg: RunConfig,
    ) -> AbstractContextManager[Sink | None]:
        """Rank 0's other destination for the logged scalars (`RunLog`'s `sink`), open while the
        iterations run; none by default."""
        return nullcontext()

    def preemption_notice(self) -> str:
        """The file whose appearance asks the run to stop as SIGTERM does (a scheduler's notice
        of a graceful preemption, see `Preemption`); empty for none."""
        return ""


def parse_args(
    argv: Sequence[str] | None = None, training: Training | None = None
) -> argparse.Namespace:
    training = training or Training()
    names = sorted(training.lab_names())
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "algorithm", nargs="?", choices=training.algorithms, default="ppo"
    )
    parser.add_argument(
        "--lab",
        required=True,
        help="A .superdex_lab, a .superdex_labs pool (each rank's envs spread over its labs)"
        + (f", or one of {names}" if names else "")
        + "; several, comma-separated, give rank r the r-th modulo their count (labs of one "
        "spec, e.g. one per task variant); a lab named k times gets k ranks' share of the envs.",
    )
    parser.add_argument(
        "--learn",
        help="A .superdex_learn: the algorithm's settings for the task; default: its defaults.",
    )
    parser.add_argument("--log_dir", required=True)
    parser.add_argument(
        "--resume_from",
        metavar="CHECKPOINT|RUN_DIR",
        help="Without a checkpoint of its own, start from this checkpoint, or a run "
        "directory's latest.",
    )
    parser.add_argument(
        "--init_weights",
        metavar="CHECKPOINT|RUN_DIR",
        help="PPO, without a checkpoint of its own: start a fresh run (iteration 0, its own "
        "optimizer, curriculum and recipe) from this checkpoint's actor and critic, their "
        "normalizers included, or a run directory's latest.",
    )
    parser.add_argument(
        "--dr_values",
        metavar="DR.json",
        help="A robotics DREpisodeList file: episode e takes its entry's DR values, startup "
        "values (such as a task object's size) included, instead of drawing them; an env is "
        "built for each episode whose startup values differ. Training needs "
        "logical_training_streams and eval_every 0 (the in-run evaluation's episodes would read "
        "the same list); score checkpoints with superdex_eval --dr-values.",
    )
    parser.add_argument(
        "--dr_values_cycle",
        action="store_true",
        help="With --dr_values: episode e takes the entry of index e mod the list's size, so N "
        "entries indexed 0..N-1 serve every episode (one per row of a pool the lab reads in "
        "episode order).",
    )
    parser.add_argument(
        "--sync_dir",
        help="Mirror --log_dir here, and resume from its latest checkpoint when --log_dir has "
        "none.",
    )
    parser.add_argument("--sync_interval_s", type=float, default=60.0)
    parser.add_argument(
        "--num_envs",
        default="64",
        help="Envs per rank. PPO's batch is ranks x num_envs x num_steps_per_env decisions, "
        "with gradients all-reduced over ranks. Comma-separated: one count per --lab, rank r "
        "taking the r-th modulo their count.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="Collector and torch threads per rank (default 8, but torch then keeps "
        "OMP_NUM_THREADS when it is set; -1: the host's CPUs shared by its ranks); "
        "--rank_cores sets them instead.",
    )
    parser.add_argument(
        "--torch_threads",
        type=int,
        help="Torch's threads per rank when they differ from the collector's (--threads).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        help="Iterations (windows) of the whole run; a resumed run runs those left. Default: the "
        "learn file's max_iterations (or --set's); a run with neither is refused.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Base random seed (default: %(default)s). For repeatable rollouts use --stop quota "
        "and keep the run configuration and rank layout fixed; the seed alone does not "
        "guarantee a bitwise-identical training run.",
    )
    parser.add_argument(
        "--revision",
        help="The revision the run's code was built from, as the launcher knows it; written to "
        "params/run.json.",
    )
    parser.add_argument(
        "--set",
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="Settings over the learn file's by dotted key, e.g. "
        "--set algorithm.learning_rate=3e-4.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device of the update (default: cpu); collection stays on the CPU. "
        "CPU and CUDA updates are not bitwise interchangeable, and a seed does not force "
        "deterministic CUDA kernels.",
    )
    parser.add_argument(
        "--grad_all_reduce",
        default="gloo",
        metavar="gloo|radix[:AxB...]",
        help="How PPO sums gradients over ranks: gloo (default), Gloo's ring all_reduce; "
        "radix, a reduce-scatter and all-gather over Gloo messages in mixed radix "
        "(common/allreduce.py), 2 x len(radices) message steps instead of ~4 x ranks; "
        "radices multiply to the ranks, e.g. radix:4x6 for 24, default two factors near the "
        "square root. Keep the reducer and radices fixed for bitwise comparisons: changing "
        "the summation order can change rounding even at the same seed.",
    )
    parser.add_argument(
        "--rank_cores",
        default="",
        help="Each rank's CPUs, ';'-separated in taskset -c notation, e.g. '0-7;8-15' for two "
        "ranks; each rank runs as many threads as it has CPUs (Linux).",
    )
    parser.add_argument(
        "--dist_timeout_s",
        type=int,
        default=0,
        help="Seconds a collective or the process group's rendezvous waits for the other ranks "
        "before failing (0: torch's default, 30 minutes for Gloo).",
    )
    parser.add_argument(
        "--stop",
        choices=("quota", "global_budget"),
        help="quota: every env takes num_steps_per_env per window; global_budget: windows stop "
        "once all ranks together took num_steps_per_env x their envs, each env where it is, so "
        "fast ranks and envs take more. That timing-dependent split can change the first "
        "update at the same seed; use quota to remove it. "
        f"Default: global_budget for {', '.join(training.ranked)} on several ranks, else quota.",
    )
    parser.add_argument(
        "--overlap_update",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="PPO, off by default. It changes learning: each "
        "update runs on a thread of its own while the Collector collects the next window with the "
        "policy before that update, so each window but the first is learned one update after the "
        "policy that collected it, its log-probs and values re-scored by the current actor and "
        "critic. Curricula, evaluations and checkpoints are as without it. --no-overlap_update "
        "turns off an --overlap_update before it, such as one a launcher passes.",
    )
    parser.add_argument(
        "--background_logging",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Off by default; it changes no log value. Adds each window to the episode log and "
        "writes the rank logs and rank 0's log rows on a thread of their own, off the "
        "iteration's critical path, instead of on the main thread. It can help a run whose "
        "collection sets the pace and cost one whose learner does (common/run.py).",
    )
    parser.add_argument(
        "--log_repeats",
        type=log_repeats,
        default=10,
        metavar="N",
        help="Each C++ runtime warning site (source file and line) prints its first N warnings "
        "and counts the rest: each iteration every rank logs its counts by site, and "
        "log.jsonl's suppressed_logs their total. 0 prints every warning. Logging only: the "
        "rollouts are the same for every N.",
    )
    parser.add_argument(
        "--collector_event_timeout_s",
        type=float,
        default=EVENT_TIMEOUT_S,
        help="A window that waits this long (wall clock, so a paused process counts too) for its "
        "next Collector event fails the run with a TimeoutError. Default: %(default)s.",
    )
    parser.add_argument(
        "--hang_dump_s",
        type=float,
        default=HANG_DUMP_S,
        help="A phase of an iteration without progress this long dumps every Python thread's "
        "stack to stderr, once; the run goes on. 0 for never. Default: %(default)s.",
    )
    parser.add_argument(
        "--variant",
        help='Run the lab\'s variant of this name (its "variants" entry over the lab, as '
        "C++ LoadLabFile applies it), e.g. eval for --eval_only.",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Train nothing: evaluate the run's checkpoint (its latest, else --resume_from's) on "
        "the run option eval_episodes' fixed episodes, scored as superdex_eval scores them, and "
        "write eval.json to --log_dir (eval_zero.json with --eval_zero; _<variant> before .json "
        "with --variant): superdex_eval's summary and rows, each row with its return. One rank.",
    )
    parser.add_argument(
        "--eval_zero",
        action="store_true",
        help="With --eval_only, act with zero actions instead of the checkpoint's policy: the "
        "same episodes' baseline.",
    )
    training.add_arguments(parser)
    return parser.parse_args(argv)


def log_repeats(text: str) -> int:
    repeats = int(text)
    if repeats < 0:
        raise argparse.ArgumentTypeError("0 or more")
    return repeats


def check_args(  # noqa: C901
    args: argparse.Namespace,
    agent_cfg: dict[str, Any],
    world_size: int,
    training: Training | None = None,
    learner: bool = False,
) -> None:
    """Refuses flags that do not fit each other or the world size, before any rank starts, after
    filling in --stop's default. `learner`: the ranks are collectors of a learner process."""
    training = training or Training()
    if args.rank_cores:
        if not hasattr(os, "sched_setaffinity"):
            raise ValueError(
                "--rank_cores needs os.sched_setaffinity, which only Linux has"
            )
        if args.threads is not None:
            raise ValueError("--rank_cores sets each rank's threads; drop --threads")
        cpus = args.rank_cores.split(";")
        if len(cpus) != world_size:
            raise ValueError(
                f"--rank_cores needs one CPU list for each of {world_size} ranks"
            )
        for text in cpus:
            cpu_list(text)
    if world_size > 1 and args.device.startswith("cuda:"):
        raise ValueError(
            "with several ranks, --device cuda gives each rank its LOCAL_RANK GPU"
        )
    if getattr(args, "eval_zero", False) and not getattr(args, "eval_only", False):
        raise ValueError("--eval_zero is an --eval_only option")
    if getattr(args, "eval_only", False) and world_size > 1:
        raise ValueError("--eval_only runs on one rank")
    if world_size > 1 and args.algorithm not in training.ranked and not learner:
        raise ValueError(
            f"{args.algorithm} runs on one rank, or with a learner process"
        )
    if args.grad_all_reduce != "gloo":
        if args.algorithm != "ppo":
            raise ValueError("--grad_all_reduce is PPO's")
        sizes = radices(args.grad_all_reduce)
        if sizes is not None and (min(sizes) < 1 or math.prod(sizes) != world_size):
            raise ValueError(
                f"--grad_all_reduce radices {sizes} must multiply to the {world_size} ranks"
            )
    if not args.collector_event_timeout_s > 0:
        raise ValueError("--collector_event_timeout_s must be positive")
    if not args.hang_dump_s >= 0:
        raise ValueError("--hang_dump_s must not be negative")
    if args.overlap_update and args.algorithm != "ppo":
        raise ValueError("--overlap_update is PPO's: its storage re-scores each window")
    if args.init_weights and (args.algorithm != "ppo" or args.resume_from):
        raise ValueError("--init_weights starts a PPO run, without --resume_from")
    if args.stop is None:
        several = world_size > 1 and not learner and args.algorithm in training.ranked
        args.stop = "global_budget" if several else "quota"
    if learner and args.stop != "quota":
        raise ValueError("collectors of a learner process need --stop quota")
    num_envs = min(rank_num_envs(args.num_envs, r) for r in range(world_size))
    if learner and world_size > 1:
        if read_lab(training.lab_path(args.lab.split(",")[0])).get("curricula"):
            raise ValueError(
                "a learner process runs one collector when the lab has curricula: "
                "each collector would pool them over its own envs only"
            )
    counts = {
        "--num_envs": num_envs,
        "--threads": 1 if args.threads is None else args.threads,
        "num_steps_per_env": int(agent_cfg["num_steps_per_env"]),
        "save_interval": int(agent_cfg["save_interval"]),
    }
    if args.iterations is not None:
        counts["--iterations"] = args.iterations
    for name, count in counts.items():
        if count < 1:
            raise ValueError(f"{name} must be at least 1")


def resume_checkpoint(
    args: argparse.Namespace,
    mirrors: Mapping[str, Mirror],
    dest: str,
    resume_dest: str | None = None,
) -> tuple[str | None, str | None]:
    """The checkpoint a run starts from, with where it came from (the flag's value): the latest of
    --log_dir, else the latest of --sync_dir (copied to `dest` with its log), else
    --resume_from's; (None, None) for a fresh run."""
    source, fetch_replay = args.log_dir, not args.eval_only
    checkpoint = latest_checkpoint(args.log_dir)
    if checkpoint is None and args.sync_dir:
        source = args.sync_dir
        checkpoint = restore(args.sync_dir, dest, mirrors, fetch_replay=fetch_replay)
    if checkpoint is not None:
        logger.info("resuming the run from its checkpoint %s", checkpoint)
    elif args.resume_from:
        source = args.resume_from
        checkpoint = fetch(
            args.resume_from,
            mirrors,
            fetch_replay=fetch_replay,
            dest=dest if args.eval_only else resume_dest,
        )
        logger.info("starting from %s", checkpoint)
    return checkpoint, source if checkpoint is not None else None


class Preemption:
    """While entered, a preemption asks the run to checkpoint and stop after the iteration in
    flight: SIGTERM, or a scheduler's notice of a graceful preemption, the file `notice` names
    (`Training.preemption_notice`), for a scheduler that sends no signal; the run polls the file
    after each iteration."""

    EXIT_STATUS: int = 128 + signal.SIGTERM

    def __init__(self, notice: str = "") -> None:
        self._signalled = False
        self._noticed = False
        self._notice = notice
        self._previous: Any = None

    @property
    def requested(self) -> bool:
        if not self._noticed and self._notice and os.path.exists(self._notice):
            logger.warning(
                "preemption notice: checkpointing after this iteration, then stopping"
            )
            self._noticed = True
        return self._signalled or self._noticed

    def __enter__(self) -> Preemption:
        self._previous = signal.signal(signal.SIGTERM, self._handle)
        return self

    def __exit__(self, *exc: object) -> None:
        signal.signal(signal.SIGTERM, self._previous)

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        # No logging or flushing: either can wait on a lock the interrupted thread holds.
        self._signalled = True


_MISSING: object = object()


def union_members(hint: Any) -> tuple[Any, ...]:
    """Return the member types of a union annotation, or ``(hint,)`` otherwise."""
    return get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)


def _allows_none(cls: Any, name: str) -> bool:
    try:
        hint = get_type_hints(cls).get(name)
    except (NameError, TypeError):
        return False
    return type(None) in union_members(hint)


def merge_dotted(base: Any, dotted: Mapping[str, Any], label: str) -> dict[str, Any]:
    """Merge dotted overrides onto a mapping copy, rejecting parent/child or non-mapping clashes."""
    if not isinstance(base, Mapping):
        raise ValueError(f"{label} must be an object, got {base!r}")
    leaves: set[tuple[str, ...]] = set()
    parents: set[tuple[str, ...]] = set()
    for key in dotted:
        parts = tuple(key.split("."))
        if parts in parents:
            raise ValueError(f"{label}.{key} is set both as a value and by dotted keys")
        for i in range(1, len(parts)):
            prefix = parts[:i]
            if prefix in leaves:
                joined = ".".join(prefix)
                raise ValueError(
                    f"{label}.{joined} is set both as a value and by dotted keys"
                )
            parents.add(prefix)
        leaves.add(parts)
    out = dict(base)
    for key, value in dotted.items():
        segs = key.split(".")
        cur = out
        for i, part in enumerate(segs[:-1]):
            existing = cur.get(part, _MISSING)
            if existing is _MISSING:
                nxt: dict[str, Any] = {}
            elif isinstance(existing, Mapping):
                nxt = dict(existing)
            else:
                full = ".".join(segs[: i + 1])
                raise ValueError(f"{label}.{full} must be an object, got {existing!r}")
            cur[part] = nxt
            cur = nxt
        cur[segs[-1]] = value
    return out


def build(
    cls: Any,
    values: dict[str, Any],
    seed: int | None = None,
    device: str | None = None,
) -> Any:
    """`cls` from `values`, with `seed` and `device` in every config that has them."""
    known = {f.name: f for f in fields(cls)}
    kwargs: dict[str, Any] = {
        k: v
        for k, v in (("seed", seed), ("device", device))
        if k in known and v is not None
    }
    nested: dict[str, dict[str, Any]] = {}
    for key, value in values.items():
        name, _, rest = key.partition(".")
        factory = known[name].default_factory if name in known else None
        if name not in known or (
            rest and not is_dataclass(factory) and factory is not dict
        ):
            raise ValueError(f"{cls.__name__} has no field {key!r}")
        if rest:
            nested.setdefault(name, {})[rest] = value
        else:
            kwargs[name] = value
    for name, f in known.items():
        factory = f.default_factory
        if factory is dict:
            if name in nested:
                base = kwargs[name] if name in kwargs else {}
                kwargs[name] = merge_dotted(
                    base, nested[name], f"{cls.__name__}.{name}"
                )
            continue
        if not (isinstance(factory, type) and is_dataclass(factory)):
            continue
        if name in kwargs:
            if name in nested:
                raise ValueError(
                    f"{cls.__name__}.{name} is set directly and by dotted keys; keep one of them"
                )
            direct = kwargs[name]
            if isinstance(direct, factory) or (
                direct is None and _allows_none(cls, name)
            ):
                continue
            if isinstance(direct, dict):
                label = f"{cls.__name__}.{name}."
                flat_direct = _flatten_prefixed(direct, label)
                resolved = _build_optional_configs(
                    flat_direct, factory, label_prefix=label
                )
                kwargs[name] = build(factory, resolved, seed, device)
                continue
            raise ValueError(f"{cls.__name__}.{name} must be an object, got {direct!r}")
        kwargs[name] = build(factory, nested.get(name, {}), seed, device)
    return cls(**kwargs)


def _flatten_prefixed(values: dict[str, Any], label_prefix: str) -> dict[str, Any]:
    """Flatten `values` with full-path duplicate errors, returning keys relative to `values`."""
    return {k[len(label_prefix) :]: v for k, v in flatten(values, label_prefix).items()}


def flatten(values: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """`values` by dotted key: nested objects become their keys, e.g. {"core": {"lr": 1}} is
    {"core.lr": 1}; an empty object stays a value."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, dict) and value:
            for nested_key, nested_value in flatten(value, f"{prefix}{key}.").items():
                if nested_key in out:
                    raise ValueError(
                        f"duplicate setting {nested_key!r}; keep one of them"
                    )
                out[nested_key] = nested_value
        else:
            full = f"{prefix}{key}"
            if full in out:
                raise ValueError(f"duplicate setting {full!r}; keep one of them")
            out[full] = value
    return out


def settings(learn: str | None, assignments: Sequence[str]) -> dict[str, Any]:
    """The learn file's settings by dotted key (none without one), --set's over them."""
    values = flatten(read_learn(learn)) if learn else {}
    for assignment in assignments:
        key, separator, text = assignment.partition("=")
        if not separator:
            raise ValueError(f"Expected KEY=VALUE, got {assignment!r}.")
        try:
            values[key] = json.loads(text)
        except json.JSONDecodeError:
            values[key] = text
    return values


def run_iterations(
    flag: int | None, values: dict[str, Any], assignments: Sequence[str]
) -> tuple[int, str]:
    """The run's iterations and their source: --iterations ("cli"), else the settings'
    max_iterations, the learn file's ("learn_file") or --set's ("cli"). A run with neither is
    refused, so that no run takes a length it was not given."""
    if flag is not None:
        return flag, "cli"
    if "max_iterations" not in values:
        raise ValueError(
            "the run has no length: pass --iterations, or set max_iterations in the learn file"
        )
    assigned = any(a.partition("=")[0] == "max_iterations" for a in assignments)
    return int(values["max_iterations"]), "cli" if assigned else "learn_file"


def _optional_configs(cls: type[Any]) -> dict[str, type[Any]]:
    """`cls`'s init fields typed ``SomeConfig | None`` (a dataclass, else None), by name."""
    init_fields = {
        f.name
        for f in fields(cls)
        if f.init
        and not (
            isinstance(f.default_factory, type) and is_dataclass(f.default_factory)
        )
    }
    out: dict[str, type[Any]] = {}
    for name, hint in get_type_hints(cls).items():
        if name not in init_fields:
            continue
        args = get_args(hint)
        if get_origin(hint) not in (Union, UnionType) or type(None) not in args:
            continue
        rest = [a for a in args if a is not type(None)]
        if (
            len(rest) == 1
            and get_origin(rest[0]) is None
            and isinstance(rest[0], type)
            and is_dataclass(rest[0])
        ):
            out[name] = rest[0]
    return out


def _build_optional_field(
    key: str, cls: type[Any], out: dict[str, Any], *, label: str = ""
) -> None:
    """Resolve one optional dataclass sub-config `key` of type `cls` in `out`."""
    name = label or key
    parts = {
        k[len(key) + 1 :]: out.pop(k) for k in list(out) if k.startswith(f"{key}.")
    }
    if key not in out and not parts:
        return
    whole = out.pop(key, {})
    if whole is None or isinstance(whole, cls):
        if parts:
            raise ValueError(
                f"{name} is set to {whole!r} and its keys are set too; keep one of them"
            )
        out[key] = whole
        return
    if not isinstance(whole, dict):
        raise ValueError(f"{name} must be an object, got {whole!r}")
    flat_whole = _flatten_prefixed(whole, f"{name}.")
    overlap = sorted(set(flat_whole) & set(parts))
    if overlap:
        joined = ", ".join(f"{name}.{k}" for k in overlap)
        raise ValueError(
            f"{joined} set in both {name} and dotted keys; keep one of them"
        )
    merged = _build_optional_configs(
        {**flat_whole, **parts}, cls, label_prefix=f"{name}."
    )
    out[key] = build(cls, merged)


def _expand_section_mapping(
    key: str,
    factory: type[Any],
    out: dict[str, Any],
    *,
    label: str,
    allows_none: bool = False,
) -> bool:
    """Resolve a direct value at `key` for a `default_factory` section; returns True to recurse."""
    if key not in out:
        return True
    whole = out[key]
    if isinstance(whole, factory) or (whole is None and allows_none):
        if any(k.startswith(f"{key}.") for k in out):
            raise ValueError(
                f"{label} is set to {whole!r} and its keys are set too; keep one of them"
            )
        return False
    if not isinstance(whole, dict):
        raise ValueError(f"{label} must be an object, got {whole!r}")
    out.pop(key)
    flat_whole = _flatten_prefixed(whole, f"{label}.")
    overlap = sorted(k for k in flat_whole if f"{key}.{k}" in out)
    if overlap:
        joined = ", ".join(f"{label}.{k}" for k in overlap)
        raise ValueError(
            f"{joined} set in both {label} and dotted keys; keep one of them"
        )
    for sub_key, sub_value in flat_whole.items():
        out[f"{key}.{sub_key}"] = sub_value
    return True


def _build_optional_configs(
    run: dict[str, Any],
    config: type[Any],
    prefix: str = "",
    *,
    label_prefix: str = "",
) -> dict[str, Any]:
    """`run` with each optional dataclass sub-config of `config` built from its keys."""
    out = dict(run)
    for name, cls in _optional_configs(config).items():
        _build_optional_field(
            f"{prefix}{name}", cls, out, label=f"{label_prefix}{name}"
        )
    for section in fields(config):
        factory = section.default_factory
        if isinstance(factory, type) and is_dataclass(factory):
            section_key = f"{prefix}{section.name}"
            section_label = f"{label_prefix}{section.name}"
            if _expand_section_mapping(
                section_key,
                factory,
                out,
                label=section_label,
                allows_none=_allows_none(config, section.name),
            ):
                out = _build_optional_configs(
                    out,
                    factory,
                    f"{section_key}.",
                    label_prefix=f"{section_label}.",
                )
    return out


def run_options(
    values: dict[str, Any], config: type[RunConfig]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """`values` as the run options (`config`'s fields, with optional dataclass sub-configs
    built) and the rest."""
    run_fields = {f.name for f in fields(config)}
    run, rest = {}, {}
    for key, value in values.items():
        (run if key.partition(".")[0] in run_fields else rest)[key] = value
    return _build_optional_configs(run, config), rest


def ppo_config(values: dict[str, Any]) -> dict[str, Any]:
    """RSL-RL's runner config: `values` by dotted key over `default_config()`, with its sections
    ``std_schedule`` and ``warm_start`` (PPO's own) taken whole. An unknown ``timeout_bootstrap``
    is refused here, before any rank starts or writes params."""
    kept = {name: pop_section(values, name) for name in ("std_schedule", "warm_start")}
    cfg = _apply(default_config(), values)
    cfg.update({name: section for name, section in kept.items() if section is not None})
    timeout_bootstrap(cfg["timeout_bootstrap"])
    return cfg


def pop_section(values: dict[str, Any], name: str) -> dict[str, Any] | None:
    """Removes section `name` from `values`, whole (`name`, an object) or by dotted key
    (`name.key`), and returns it; None when `values` has neither."""
    whole = values.pop(name, None)
    parts = {
        k.partition(".")[2]: values.pop(k)
        for k in list(values)
        if k.startswith(name + ".")
    }
    if whole is None and not parts:
        return None
    return {**(whole or {}), **parts}


def action_scale(widths: Sequence[Sequence[float]], action_dim: int) -> np.ndarray:
    """(width, scale) per action feature from the actor's outputs to the env's units; none: 1."""
    if not widths:
        return np.ones(action_dim)
    scale = np.concatenate([np.full(int(w), s, np.float64) for w, s in widths])
    if len(scale) != action_dim:
        raise ValueError(f"action_scale covers {len(scale)} of {action_dim} actions")
    return scale


def rank_num_envs(num_envs: str | int, rank: int) -> int:
    """This rank's envs from `--num_envs` (one count, or one per --lab, cycling with ranks)."""
    counts = [int(c) for c in str(num_envs).split(",")]
    return counts[rank % len(counts)]


def train(args: argparse.Namespace, training: Training | None = None) -> None:  # noqa: C901
    begin = time.time()
    training = training or Training()
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    tag_rank_logs(rank, world_size)
    line_buffered_output()
    dump_stacks_on_sigusr1()
    envs_by_rank = [rank_num_envs(args.num_envs, r) for r in range(world_size)]
    envs_all = sum(envs_by_rank)
    args.num_envs = envs_by_rank[rank]
    if args.threads == -1:
        local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        args.threads = max(1, cpu_count() // local_ranks)
    all_values = settings(args.learn, args.set)
    args.iterations, iterations_source = run_iterations(
        args.iterations, all_values, args.set
    )
    logger.info("--iterations %d (%s)", args.iterations, iterations_source)
    run_values, agent_cfg, values = training.split_settings(all_values, args.algorithm)
    agent_cfg["max_iterations"] = args.iterations
    if args.algorithm in ("ppo", "dagger_ppo"):
        logger.info(
            "obs_normalization: actor %s, critic %s; timeout_bootstrap: %s",
            agent_cfg["actor"]["obs_normalization"],
            agent_cfg["critic"]["obs_normalization"],
            agent_cfg["timeout_bootstrap"],
        )
    run_cfg = build(training.config, run_values, args.seed, args.device)
    labs = args.lab.split(",")
    if not args.eval_only and run_cfg.logical_training_streams and len(labs) != 1:
        raise ValueError(
            "logical_training_streams requires one --lab entry (a lab or a lab pool)"
        )
    if args.dr_values_cycle and not args.dr_values:
        raise ValueError("--dr_values_cycle needs --dr_values")
    if args.dr_values and not args.eval_only:
        if not run_cfg.logical_training_streams:
            raise ValueError(
                "--dr_values needs logical_training_streams: an env is built for an episode's "
                "startup values only on a logical training stream"
            )
        if run_cfg.eval_every or run_cfg.initial_eval:
            raise ValueError(
                "--dr_values needs eval_every 0 and initial_eval false: the in-run evaluation "
                "would read the training list; score checkpoints with superdex_eval --dr-values"
            )
    lab_index = rank % len(labs)
    setup = training.setup(args, run_cfg, values, labs, lab_index)
    _check_remote_episode_ids(run_cfg, setup.learner, world_size)
    check_args(args, agent_cfg, world_size, training, setup.learner)
    logger.info("--stop %s", args.stop)
    sdl.limit_log_repeats(args.log_repeats)
    logger.info("--log_repeats %d", args.log_repeats)
    threads = args.threads or 8
    if args.rank_cores:
        cpus = cpu_list(args.rank_cores.split(";")[rank])
        os.sched_setaffinity(0, cpus)
        threads = len(cpus)
    set_torch_threads(threads, args.threads is not None or bool(args.rank_cores))
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    log_omp_wait_policy()
    torch.manual_seed(args.seed + rank)
    collectors = 1
    if setup.learner:  # the ranks are collectors of the learner process, without Gloo
        collectors, world_size = world_size, 1
    device = args.device
    if device == "cuda" and world_size > 1:
        local = int(os.environ.get("LOCAL_RANK", "0"))
        device = f"cuda:{local % torch.cuda.device_count()}"
        torch.cuda.set_device(device)
    group: dict[str, object] = {}
    if world_size > 1 and not dist.is_initialized():
        timeout = (
            timedelta(seconds=args.dist_timeout_s) if args.dist_timeout_s else None
        )
        group = training.init_process_group(args, device, rank, world_size, timeout)
    close_timed_out = False
    scratch = ExitStack()
    try:
        # After every check of the arguments; every rank writes its policy there.
        os.makedirs(args.log_dir, exist_ok=True)
        params = os.path.join(
            args.log_dir, f"{_eval_stem(args)}_params" if args.eval_only else "params"
        )
        lab = write_run_lab(
            training.lab_path(labs[lab_index]),
            setup.write_lab,
            _lab_params_dir(params, len(labs), lab_index),
        )
        if rank == 0 and not args.eval_only:
            _write_params(args, agent_cfg)
        if rank == 0:
            _write_engine_defaults(lab, params, args.variant)
        steps = int(agent_cfg["num_steps_per_env"])
        budget = None
        if args.stop == "global_budget":
            # num_steps_per_env for each env of every rank, whatever each rank's --num_envs.
            decisions = steps * envs_all
            # A rank takes at least as many decisions as it has envs and PPO minibatches.
            mini_batches = agent_cfg.get("algorithm", {}).get("num_mini_batches", 0)
            floor = max(args.num_envs, int(mini_batches))
            budget = GlobalBudget(
                _shared_store(rank, world_size), decisions, min_local=floor
            )
        started = time.time()
        with sdl.Collector(
            lab,
            threads,
            seed=args.seed if run_cfg.logical_training_streams else args.seed + rank,
            record=setup.record or None,
            cameras=setup.cameras,
            dr_values=args.dr_values or "",
            dr_values_cycle=args.dr_values_cycle,
            **_variant(args.variant),
        ) as collector:
            if rank == 0 and not args.eval_only:
                _write_run(
                    collector,
                    args,
                    world_size,
                    iterations_source,
                    training,
                    {
                        **training.provenance(run_cfg),
                        "logical_training_streams": run_cfg.logical_training_streams,
                        "num_envs_per_rank": envs_by_rank,
                    },
                )
            built = time.time()
            spec = EnvSpec.of(collector)
            # A lab named several times (more ranks for it) is one lab to evaluations.
            unique_labs = list(dict.fromkeys(labs))
            eval_lab_index = unique_labs.index(labs[lab_index])
            setup = training.prepare_collector(
                setup,
                collector,
                run_cfg,
                args,
                spec,
                agent_cfg,
                lab_index=eval_lab_index,
                rank=rank,
                world_size=world_size,
                threads=threads,
            )
            algorithm = training.make_algorithm(
                args,
                action_scale(run_cfg.action_scale, spec.action_dim),
                spec,
                agent_cfg,
                values,
                rank,
                world_size,
                device,
                setup,
                collectors,
            )
            try:
                runner = Runner(
                    lab_name(lab),
                    run_cfg,
                    collector,
                    algorithm,
                    args.num_envs,
                    steps,
                    args.log_dir,
                    rank,
                    world_size,
                    budget,
                    setup.recipe,
                    args.overlap_update,
                    args.collector_event_timeout_s,
                    args.hang_dump_s,
                    eval_envs=setup.eval_envs,
                )
            except BaseException:
                try:
                    close_algorithm(
                        algorithm,
                        reason=StopReason.FAILED,
                        timeout_s=Runner.close_timeout_s,
                    )
                except Exception as close_err:
                    close_timed_out = isinstance(close_err, TimeoutError)
                    logger.exception("closing the algorithm failed too")
                raise
            # The algorithm closes on every exit, a run's own at its end (Runner.run).
            failing = False
            rank_zero_first: _RankZeroFirst | None = None
            try:
                preemption: Preemption | None = None
                stop_limit_s = training.final_sync_timeout_s + STOP_SYNC_SLACK_S
                sync_order = _RankZeroFirst(
                    rank,
                    world_size,
                    lambda: PEER_SYNC_WAIT_S,
                    stop_limit_s=stop_limit_s,
                    preempted=lambda: (
                        runner.stop_requested
                        or (preemption is not None and preemption.requested)
                    ),
                )
                rank_zero_first = sync_order
                runner.lab_index = eval_lab_index
                runner.background_logging = args.background_logging
                runner.checkpoint_hook = training.checkpoint_hook()
                runner.capture_hook = training.capture_hook()
                if args.dist_timeout_s:
                    runner.eval_setup_timeout_s = args.dist_timeout_s
                runner.lab_names = _lab_labels(
                    [training.lab_path(n) for n in unique_labs]
                )
                runner.episodes.expect(
                    *lab_failure_terminations(json.loads(collector.resolved_lab))
                )
                runner.success_sources = [
                    success_source(training.lab_path(n)) for n in unique_labs
                ]
                if rank == 0 and not any(runner.success_sources):
                    logger.info(
                        "eval/success_reset is not logged: no episode of %s can succeed "
                        "(no successMetric, success termination or task success criteria)",
                        ", ".join(unique_labs),
                    )
                mirrors = training.mirrors()
                if world_size > 1:
                    rank_log(
                        args.log_dir,
                        rank,
                        {
                            "event": "start",
                            "time": time.time(),
                            "setup_s": started - begin,
                            "collector_s": built - started,
                            "algorithm_s": time.time() - built,
                            **group,
                        },
                    )
                first = _resume(runner, args, mirrors, scratch)
                if first == 0 and args.init_weights:
                    _init_weights(runner, args.init_weights, mirrors)
                if args.eval_only:
                    _evaluate(runner, args, first)
                    return
                sync_late = threading.Event()
                stopped = False
                with ExitStack() as stop_guard, ExitStack() as resources:

                    def enter_mirror(active_preemption: Preemption) -> None:
                        resources.enter_context(
                            _run_mirror(
                                synced(
                                    args.log_dir,
                                    args.sync_dir,
                                    args.sync_interval_s,
                                    mirrors,
                                ),
                                lambda: (
                                    runner.stop_requested
                                    or active_preemption.requested
                                    or sync_order.peer_preempted()
                                ),
                                training.final_sync_timeout_s,
                                sync_late.set,
                                on_sync_start=sync_order.begin_final_sync,
                            )
                        )

                    if first >= args.iterations:
                        logger.info("the run's %d iterations are done", args.iterations)
                        with runner.agree("the final sync setup"):
                            active_preemption = stop_guard.enter_context(
                                Preemption(training.preemption_notice())
                            )
                            preemption = active_preemption
                        with runner.agree("the final sync"), sync_order:
                            # The attempt that finished them may have run out of time to sync.
                            if (
                                rank == 0
                                and args.sync_dir
                                and runner.resume_source == args.log_dir
                            ):
                                enter_mirror(active_preemption)
                                resources.pop_all().close()
                    else:
                        # A failed sink must not vote with a peer that has begun the run.
                        with runner.agree("run setup"):
                            active_preemption = stop_guard.enter_context(
                                Preemption(training.preemption_notice())
                            )
                            preemption = active_preemption
                            if rank == 0 and args.sync_dir:
                                enter_mirror(active_preemption)
                            resources.enter_context(
                                _recordings(
                                    args,
                                    lab,
                                    run_cfg,
                                    training,
                                    active_preemption,
                                    rank,
                                    preempted=lambda: runner.preempted,
                                )
                            )
                            sink = None
                            if rank == 0:
                                sink = resources.enter_context(
                                    training.log_sink(
                                        args, lab, agent_cfg, values, run_cfg
                                    )
                                )
                        stopped = runner.run(
                            range(first, args.iterations),
                            int(agent_cfg["save_interval"]),
                            active_preemption,
                            sink,
                        )
                        # Only a finished run votes: a failed one's peers may be in another collective.
                        with runner.agree("the run"), sync_order:
                            resources.pop_all().close()
                    # A finished run whose mirror is incomplete needs its requeue too.
                    late = gather([float(sync_late.is_set())], world_size)
                if stopped or any(row[0] for row in late):
                    raise SystemExit(Preemption.EXIT_STATUS)
            except (Exception, KeyboardInterrupt):
                failing = True
                if rank_zero_first is not None:
                    rank_zero_first.release()
                raise
            finally:
                try:
                    runner.close(StopReason.FAILED if failing else None)
                except BaseException as error:  # noqa: B036 -- keep the first error
                    if not failing:
                        raise
                    close_timed_out = close_timed_out or isinstance(error, TimeoutError)
                    logger.exception("closing the run failed too")
                finally:
                    close_timed_out = close_timed_out or runner.close_timed_out
    finally:
        try:
            scratch.close()
        except OSError:
            logger.warning("cleaning up scratch dir failed", exc_info=True)
        if dist.is_initialized() and not close_timed_out:
            dist.destroy_process_group()


PEER_SYNC_WAIT_S: float = 1800.0
"""How long the other ranks wait for rank 0's final sync, which has no limit of its own."""
STOP_SYNC_SLACK_S: float = 30.0
"""How much longer than a preempted run's bounded final sync they wait for it."""


class _RankZeroFirst:
    """While entered, the other ranks end the block only once rank 0 has, or `limit_s()` seconds
    later. They wait on the group's store: rank 0's final sync can outlast a collective
    (``--dist_timeout_s``). If a peer sees preemption while waiting, it records it on the store so
    rank 0 bounds its mirror and waiting peers tighten their limit. If rank 0 still hangs, the
    vote that follows times out."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        limit_s: Callable[[], float],
        *,
        stop_limit_s: float = PEER_SYNC_WAIT_S,
        preempted: Callable[[], bool] = lambda: False,
    ) -> None:
        self._rank = rank
        self._limit_s = limit_s
        self._stop_limit_s = stop_limit_s
        self._preempted = preempted
        self._store = _shared_store(rank, world_size) if world_size > 1 else None
        self._key = ""
        self._stop_key = ""
        self._sync_key = ""
        if self._store is not None:
            run = self._store.add(f"rank_zero_first/runs/{rank}", 1)
            self._key = f"rank_zero_first/{run}"
            self._stop_key = f"rank_zero_first/{run}/stop"
            self._sync_key = f"rank_zero_first/{run}/sync"

    def __enter__(self) -> None:
        pass

    def __exit__(self, *exc: object) -> None:
        if self._store is None:
            return
        if self._rank == 0:
            self._store.set(self._key, "1")
            return
        notified = False
        tightened = False
        deadline = time.monotonic() + self._limit_s()
        while True:
            if not notified and self._preempted():
                notified = True
                with suppress(RuntimeError):
                    self._store.set(self._stop_key, "1")
            if (
                not tightened
                and (notified or self.peer_preempted())
                and self._in_final_sync()
            ):
                tightened = True
                deadline = min(deadline, time.monotonic() + self._stop_limit_s)
            if self._store.check([self._key]) or time.monotonic() >= deadline:
                return
            time.sleep(_SYNC_POLL_S)

    def begin_final_sync(self) -> None:
        """Rank 0 has finished earlier teardown (e.g. recordings) and begun its final mirror."""
        with suppress(RuntimeError):
            if self._store is not None and self._rank == 0:
                self._store.set(self._sync_key, "1")

    def _in_final_sync(self) -> bool:
        if self._store is None:
            return False
        with suppress(RuntimeError):
            return self._store.check([self._sync_key])
        return False

    def peer_preempted(self) -> bool:
        """Whether another rank observed preemption while waiting for rank 0."""
        if self._store is None:
            return False
        with suppress(RuntimeError):
            return self._store.check([self._stop_key])
        return False

    def release(self) -> None:
        """Rank 0 failed and will not reach the block: the others need not wait for it."""
        # The store may be gone too: keep the failure being raised.
        with suppress(RuntimeError):
            if self._store is not None and self._rank == 0:
                self._store.set(self._key, "1")


_SYNC_POLL_S: float = 0.05


def _close_until_preempted(
    close: Callable[[], object],
    preempted: Callable[[], bool],
    timeout_s: float,
) -> bool:
    """Runs `close` on a daemon thread until it finishes, or at most `timeout_s` after
    `preempted()` becomes true. Re-raises `close`'s error."""
    err: list[BaseException] = []

    def target() -> None:
        try:
            close()
        except BaseException as exc:  # noqa: B036 -- raised on the caller's thread
            err.append(exc)

    thread = threading.Thread(target=target, name="final_sync_watch", daemon=True)
    thread.start()
    while thread.is_alive():
        if preempted():
            thread.join(max(timeout_s, 0.0))
            if thread.is_alive():
                return False
            break
        thread.join(_SYNC_POLL_S)
    if err:
        raise err[0]
    return True


@contextmanager
def _run_mirror(
    sync: AbstractContextManager[None],
    preempted: Callable[[], bool],
    timeout_s: float,
    on_timeout: Callable[[], None],
    *,
    on_sync_start: Callable[[], None] = lambda: None,
) -> Iterator[None]:
    """Bound the final sync on preemption even if a later resource failed to close or preemption
    arrives during a normal final sync."""
    with ExitStack() as mirror:
        mirror.enter_context(sync)
        body_exc: tuple[
            type[BaseException] | None, BaseException | None, TracebackType | None
        ] = (None, None, None)
        try:
            yield
        except BaseException:
            body_exc = sys.exc_info()
            raise
        finally:
            on_sync_start()
            # The error ending the run, if any: a failed sync must not replace it.
            close = partial(mirror.pop_all().__exit__, *body_exc)
            if preempted():
                done, _ = call_bounded(close, timeout_s, name="final_sync")
            else:
                done = _close_until_preempted(close, preempted, timeout_s)
            if not done:
                on_timeout()
                logger.warning(
                    "the final sync took over %.0fs: exiting for the requeue",
                    timeout_s,
                )


@contextmanager
def _recordings(
    args: argparse.Namespace,
    lab: str,
    run_cfg: RunConfig,
    training: Training,
    preemption: Preemption,
    rank: int,
    preempted: Callable[[], bool] | None = None,
) -> Iterator[None]:
    """Rank 0's record worker (common/record_worker.py) while the iterations run, when the run
    option ``record_every`` asks for one; other ranks start none. A requested tool that is not
    found fails the run here, before its first iteration. A run that ends normally gives the worker
    up to ``record_worker.STOP_S`` to finish, before the final sync; a stopped or failed run ends it
    at once."""
    job = None
    if rank == 0 and run_cfg.record_every:
        job = record_worker.job_for(
            args.log_dir,
            lab,
            run_cfg.record_every,
            run_cfg.record_episodes,
            run_cfg.record_seconds,
            run_cfg.record_bundle,
            run_cfg.record_video,
            training.revision(args.revision)[0] or "",
        )
    worker = record_worker.Worker(job) if job is not None else None
    finished = False
    try:
        yield
        finished = not preemption.requested and not (
            preempted is not None and preempted()
        )
    finally:
        if worker is not None:
            worker.stop(record_worker.STOP_S if finished else 0.0)


def _lab_labels(paths: Sequence[str]) -> list[str]:
    names = [lab_name(path) for path in paths]
    if len(set(names)) < len(names):
        return [f"{name}@{index}" for index, name in enumerate(names)]
    return names


def _lab_params_dir(params: str, labs: int, lab_index: int) -> str:
    """Keep distinct authored entries from overwriting the same staged basename."""
    return params if labs == 1 else os.path.join(params, "labs", str(lab_index))


def _check_remote_episode_ids(
    cfg: RunConfig, remote_learner: bool, world_size: int
) -> None:
    if cfg.logical_training_streams and remote_learner and world_size > 1:
        raise ValueError(
            "logical_training_streams does not support multiple remote SAC collectors"
        )


def load_checkpoint(path: str) -> dict[str, Any]:
    """A checkpoint's state, on the CPU. Only tensors, containers and numbers load
    (``weights_only``), so reading a checkpoint never runs code it carries."""
    return torch.load(path, weights_only=True, map_location="cpu")


def _resume(
    runner: Runner,
    args: argparse.Namespace,
    mirrors: Mapping[str, Mirror],
    scratch: ExitStack | None = None,
) -> int:
    """Restores rank 0's checkpoint (see resume_checkpoint) on every rank; returns the first
    iteration to run."""
    checkpoint, source = None, None
    with runner.agree("fetching the checkpoint"):
        if runner.rank == 0:
            dest, resume_dest = args.log_dir, None
            if args.eval_only:
                # Without its replay, a checkpoint in --log_dir would spoil a later training run.
                tmp = tempfile.TemporaryDirectory(
                    prefix="eval_", ignore_cleanup_errors=True
                )
                dest = scratch.enter_context(tmp) if scratch is not None else tmp.name
            elif args.resume_from and is_remote(args.resume_from, mirrors):
                tmp = tempfile.TemporaryDirectory(
                    prefix="resume_", ignore_cleanup_errors=True
                )
                resume_dest = (
                    scratch.enter_context(tmp) if scratch is not None else tmp.name
                )
            checkpoint, source = resume_checkpoint(args, mirrors, dest, resume_dest)
    hook = runner.checkpoint_hook
    tracked: AbstractContextManager[list[int]] = (
        nullcontext([])
        if hook is None or checkpoint is None
        else hook.track_checkpoint_load(checkpoint)
    )
    with tracked as loaded:
        saved, directory = None, None
        with runner.agree("reading the checkpoint"):
            if checkpoint is not None:
                saved = load_checkpoint(checkpoint)
                directory = os.path.dirname(checkpoint)
        if runner.world_size > 1:
            box = [saved]
            dist.broadcast_object_list(box, src=0)
            saved = box[0]
        if saved is None:
            return 0
        iteration = runner.load_saved(saved, directory, eval_only=args.eval_only)
        loaded.append(iteration)
    if runner.rank == 0 and not args.eval_only:
        trim_log(args.log_dir, iteration)
        runner.link = resume_count(args.log_dir) + 1
        runner.resume_source = source or ""
    logger.info(
        "resumed at iteration %d, common step counter %d",
        iteration,
        runner.common_step_counter,
    )
    return iteration + 1


def _init_weights(runner: Runner, source: str, mirrors: Mapping[str, Mirror]) -> None:
    """--init_weights: rank 0's copy of a checkpoint's actor and critic, on every rank."""
    weights = None
    with runner.agree("loading initial weights"):
        if runner.rank == 0:
            saved = load_checkpoint(fetch(source, mirrors))
            weights = {k: saved[k] for k in ("actor_state_dict", "critic_state_dict")}
    if runner.world_size > 1:
        box = [weights]
        dist.broadcast_object_list(box, src=0)
        weights = box[0]
    assert isinstance(runner.algorithm, Ppo) and weights is not None
    runner.algorithm.load_weights(weights)
    logger.info("a fresh run from the actor and critic of %s", source)


def _apply(cfg: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """`cfg` with `values` set by dotted key; a key `cfg` lacks is refused, unless `values` gives
    that key's section a class other than the one `cfg` names (`<section>.class_name`): the section
    is then that class's settings, e.g. a distribution's `std_range`."""
    renamed = set()
    for key, value in values.items():
        section, _, leaf = key.rpartition(".")
        if leaf != "class_name":
            continue
        default = cfg
        for name in section.split("."):
            default = default.get(name) if isinstance(default, dict) else None
        named = default.get("class_name") if isinstance(default, dict) else None
        if named is not None and named != value:
            renamed.add(section)
    for key, value in values.items():
        *parents, leaf = key.split(".")
        parent = cfg
        for depth, name in enumerate(parents):
            # A renamed section's own settings may nest (a CNN's `cnn_cfg`, say).
            if isinstance(parent, dict) and name not in parent:
                if _in_renamed(parents[: depth + 1], renamed):
                    parent[name] = {}
            parent = parent.get(name) if isinstance(parent, dict) else None
        if not isinstance(parent, dict) or (
            leaf not in parent and not _in_renamed(parents, renamed)
        ):
            raise ValueError(f"the runner config has no {key!r}")
        parent[leaf] = value
    return cfg


def _in_renamed(path: Sequence[str], renamed: set[str]) -> bool:
    """Whether `path` is a renamed section or lies inside one."""
    return any(".".join(path[:n]) in renamed for n in range(1, len(path) + 1))


def _write_params(args: argparse.Namespace, agent_cfg: dict[str, Any]) -> None:
    """The runner config (where RSL-RL play tools look for it, and as JSON), the run's flags, and
    the learn file."""
    params = os.path.join(args.log_dir, "params")
    if args.learn:
        copy_learn(args.learn, params)
    for name, values in (("agent", agent_cfg), ("args", vars(args))):
        with open(os.path.join(params, f"{name}.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(values, f)
    with open(os.path.join(params, "agent.json"), "w", encoding="utf-8") as f:
        json.dump(agent_cfg, f, indent=2, sort_keys=True)


def _write_engine_defaults(lab: str, params: str, variant: str | None = None) -> None:
    """params/engine_defaults.json: the lab's engine values with its DR at nominal
    (superdex.lab.engine_defaults), from an env built and destroyed before the run's Collector,
    as a process runs one engine at a time."""
    text = sdl.engine_defaults(lab, **_variant(variant))
    with open(os.path.join(params, "engine_defaults.json"), "w", encoding="utf-8") as f:
        f.write(text)


def _write_run(
    collector: sdl.Collector,
    args: argparse.Namespace,
    world_size: int,
    iterations_source: str,
    training: Training | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """The config rank 0's collector runs and the run file beside today's params files:
    params/resolved.superdex_lab and params/run.json (see WriteRunConfig). The run seed is
    --seed. When `logical_training_streams` is set all collectors use that run seed; otherwise
    rank r's collector draws with seed + r. Training starts every global at its default."""
    training = training or Training()
    resolved = json.loads(collector.resolved_lab)
    revision, source = training.revision(args.revision)
    provenance = {
        "program": training.program,
        "argv": sys.argv,
        "variant": "train",
        "revision": revision,
        "revision_source": source,
        "seed": args.seed,
        "ranks": world_size,
        "num_envs": args.num_envs,
        "algorithm": args.algorithm,
        "learn": args.learn,
        "iterations": args.iterations,
        "iterations_source": iterations_source,
        "log_repeats": args.log_repeats,
        "collector_event_timeout_s": args.collector_event_timeout_s,
        "hang_dump_s": args.hang_dump_s,
        "globals": {g["name"]: g["default"] for g in resolved.get("globals", [])},
    }
    clash = sorted(set(extra or {}) & set(provenance))
    if clash:
        raise ValueError(
            f"Training.provenance() returns the run file's own keys: {', '.join(clash)}"
        )
    provenance.update(extra or {})
    collector.write_run_config(
        os.path.join(args.log_dir, "params", ""), json.dumps(provenance)
    )
    run_path = os.path.join(args.log_dir, "params", "run.json")
    if os.path.exists(run_path):
        with open(run_path, encoding="utf-8") as f:
            vs = json.load(f).get("valueStatus", {})
        if vs.get("summary"):
            logger.warning("%s", vs["summary"])


def _variant(variant: str | None) -> dict[str, str]:
    """--variant as the Collector's and engine_defaults' `variant` argument (none: the lab as
    written, their default)."""
    return {"variant": variant} if variant else {}


def _eval_stem(args: argparse.Namespace) -> str:
    """--eval_only's file stem in --log_dir: eval, eval_zero with --eval_zero, then _<variant>,
    so a policy's, the zero baseline's and each variant's evaluations sit side by side."""
    zero = "_zero" if args.eval_zero else ""
    variant = f"_{args.variant}" if args.variant else ""
    return f"eval{zero}{variant}"


def _evaluate(runner: Runner, args: argparse.Namespace, first: int) -> None:
    """--eval_only: the checkpoint's (or, with --eval_zero, zero actions') evaluation episodes
    into --log_dir's `<_eval_stem>.json`."""
    if first == 0 and not args.eval_zero:
        raise ValueError(
            "--eval_only needs a checkpoint: --resume_from or one in --log_dir"
        )
    result = runner.evaluate_episodes(zero=args.eval_zero)
    result.update(iteration=first - 1, variant=args.variant, lab=args.lab)
    path = os.path.join(args.log_dir, f"{_eval_stem(args)}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2, allow_nan=True)
    summary = result["summary"]
    low, high = summary["successWilson95"]
    logger.info(
        "evaluation of %d episodes: success %.3f [%.3f, %.3f], metrics %s (%s)",
        summary["episodes"],
        summary["successRate"],
        low,
        high,
        json.dumps(summary.get("metrics", {})),
        path,
    )


def log_omp_wait_policy() -> None:
    """Logs the OpenMP wait policy the run's threads have, which torch read when it loaded:
    ``OMP_WAIT_POLICY`` as the environment had it (entry.py sets PASSIVE for a GPU run), else
    OpenMP's default."""
    policy = os.environ.get("OMP_WAIT_POLICY")
    logger.info(
        "OMP_WAIT_POLICY %s",
        policy if policy is not None else "unset (OpenMP's default)",
    )


def set_torch_threads(threads: int, explicit: bool) -> None:
    """Sets torch's threads to `threads`, unless OMP_NUM_THREADS set them (a job's one-thread
    environment) and no flag did (`explicit`)."""
    if explicit or "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(threads)


def cpu_list(text: str) -> set[int]:
    """CPUs in taskset -c notation: '0-3,8' is {0, 1, 2, 3, 8}."""
    cpus = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def cpu_count() -> int:
    """The CPUs this process may run on."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _shared_store(rank: int, world_size: int) -> dist.Store:
    """A store every rank reaches: the process group's own (one rank: a local TCPStore), wherever
    rank 0 runs (torchrun's c10d rendezvous need not put it at MASTER_ADDR)."""
    if world_size > 1:
        return dist.distributed_c10d._get_default_store()
    return dist.TCPStore("localhost", 0, 1, is_master=True, wait_for_workers=False)


def main(argv: Sequence[str] | None = None, training: Training | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    training = training or Training()
    train(parse_args(argv, training), training)


if __name__ == "__main__":
    main()
