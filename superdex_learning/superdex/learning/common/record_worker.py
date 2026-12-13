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

"""Recordings of a run's checkpoints, off the training path (run options ``record_every`` ...).

A low-priority child process of rank 0 (nice 19, one thread) watches the run's log directory for
new checkpoints (``model_<it>.pt``, which the trainer writes last, so its presence means the
checkpoint is whole). It takes the newest one it has not seen (older ones are skipped, so it never
falls behind) and, for every ``record_every``-th checkpoint it takes, records ``record_episodes`` episodes of
``model_<it>.superdex_policy`` in the lab's play variant with the globals at their eval values
(``superdex_record_episodes --viz``: superdex_recorder ``.rrd`` files with the goal and controller
layers) into ``<log_dir>/records/<it>/``. With ``record_bundle`` it also turns them into a replay
bundle (``superdex_replay_export``, ``superdex.replay.bundle/0``) and with ``record_video`` into an
mp4 (``rrd_video``). Each checkpoint's result, or failure, is a line in
``<log_dir>/records/results.jsonl``. Training never waits for it. The cadence counts the
checkpoints the worker takes, so when a recording outlasts the save interval the worker skips the
checkpoints saved meanwhile and the recorded iterations depend on timing; ``skipped`` in each result
says how many it passed over.

Each tool runs in its own process group. When the worker is stopped (SIGTERM) it kills the group of
the tool in flight, so no recorder or renderer outlives the run (except one whose SIGTERM lands in
the instant between its start and the worker noting it, which then runs to its own end).

The tools are found as ``SUPERDEX_RECORD_EPISODES``, ``SUPERDEX_REPLAY_EXPORT`` and ``RRD_VIDEO``
(a command, e.g. ``python -m rrd_video``) name them, else on ``PATH`` (the Lab CMake build's
``superdex_record_episodes`` and ``superdex_replay_export``; ``rrd_video`` as
``python -m rrd_video`` when the module imports). The worker searches nowhere else: a package or
launcher that ships the tools beside the trainer must export ``SUPERDEX_RECORD_EPISODES`` (and
``RRD_VIDEO`` for videos, ``SUPERDEX_REPLAY_EXPORT`` for bundles). A requested tool that is not
found fails the run at startup, before its first iteration, with a message naming the variable.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import logging
import multiprocessing
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, IO

logger: logging.Logger = logging.getLogger(__name__)

RECORDS = "records"
RESULTS = os.path.join(RECORDS, "results.jsonl")
CHECKPOINT = re.compile(r"model_(\d+)\.pt$")
POLL_S = 10.0
PARENT_POLL_S = 1.0
STOP_S = 120.0
RECORD_TIMEOUT_S = 900
EXPORT_TIMEOUT_S = 900
RENDER_TIMEOUT_S = 3600
VIDEO_WORKERS = 1
ONE_THREAD: dict[str, str] = dict.fromkeys(
    ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1"
)


@dataclass
class Job:
    """What the worker needs to record a run's checkpoints."""

    log_dir: str
    lab: str
    """The run's lab file (its ``params/`` copy)."""
    recorder: list[str]
    """The ``superdex_record_episodes`` command."""
    every: int = 1
    """Record every ``every``-th checkpoint the worker sees (1: each)."""
    episodes: int = 1
    seconds: float = 0.0
    """The recorded episodes' length cap; 0: the lab's."""
    exporter: list[str] | None = None
    """The ``superdex_replay_export`` command; None: no replay bundle."""
    renderer: list[str] | None = None
    """The ``rrd_video`` command; None: no video."""
    revision: str = ""
    """The run's revision, for the recordings' run file."""
    video_workers: int = VIDEO_WORKERS
    """Worker count passed to ``rrd_video render --workers``."""
    seen: int | None = None
    """Highest iteration already recorded in ``results.jsonl`` at startup (None: read from
    `log_dir` when `run` starts)."""


def command(env_name: str, executable: str) -> list[str] | None:
    """The tool `env_name` names (a non-empty command line; unset or empty falls back
    to `executable` on PATH), else None."""
    named = os.environ.get(env_name, "")
    if named:
        try:
            parts = shlex.split(named)
        except ValueError as e:
            raise ValueError(f"{env_name}: {e}") from e
        if not parts:
            raise ValueError(f"{env_name} is blank (whitespace only)")
        resolved = shutil.which(parts[0])
        if resolved is None:
            raise FileNotFoundError(f"{env_name}: executable {parts[0]!r} not found")
        return [resolved, *parts[1:]]
    found = shutil.which(executable)
    return [found] if found else None


def renderer_command() -> list[str] | None:
    """``RRD_VIDEO``'s command, else ``rrd_video`` on PATH, else ``python -m rrd_video``."""
    found = command("RRD_VIDEO", "rrd_video")
    if found:
        return found
    if importlib.util.find_spec("rrd_video") is not None:
        return [sys.executable, "-m", "rrd_video"]
    return None


def checkpoints(log_dir: str) -> list[int]:
    """The iterations of the whole checkpoints in `log_dir`, ascending."""
    try:
        names = os.listdir(log_dir)
    except FileNotFoundError:
        return []
    return sorted(int(m.group(1)) for n in names if (m := CHECKPOINT.match(n)))


def recorded_iteration(log_dir: str) -> int:
    """The highest checkpoint iteration already written to ``records/results.jsonl``,
    or -1 when none has been recorded."""
    highest = -1
    try:
        with open(
            os.path.join(log_dir, RESULTS), encoding="utf-8", errors="replace"
        ) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    it = row.get("iteration")
                    if (
                        isinstance(it, int)
                        and not isinstance(it, bool)
                        and it > highest
                    ):
                        highest = it
    except OSError:
        pass
    return highest


_tool: subprocess.Popen[bytes] | None = None
"""The tool in flight in the worker process, for `_on_sigterm`."""


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    """Kills `process`'s group. It does not wait, so a signal handler may call it."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


class _ParentGone(BaseException):
    """Raised inside `_run` when the parent trainer process dies while a tool is running."""


def _parent_gone() -> bool:
    parent = multiprocessing.parent_process()
    return parent is not None and not parent.is_alive()


def _drain(stream: IO[bytes], chunks: list[bytes]) -> None:
    try:
        while chunk := stream.read(65536):
            chunks.append(chunk)
    finally:
        stream.close()


def _decode(chunks: list[bytes]) -> str:
    return b"".join(chunks).decode("utf-8", errors="replace")


def _start_reader(stream: IO[bytes], chunks: list[bytes]) -> threading.Thread:
    reader = threading.Thread(target=_drain, args=(stream, chunks), daemon=True)
    reader.start()
    return reader


def _cleanup_on_abort(
    process: subprocess.Popen[bytes],
    readers: tuple[threading.Thread | None, ...],
) -> None:
    """Kills and reaps `process` once if still alive, clears `_tool`, and joins or closes
    its pipes."""
    global _tool
    if process.returncode is None:
        _kill_group(process)
        if _tool is process:
            _tool = None
        process.wait()
    elif _tool is process:
        _tool = None
    for stream, reader in zip((process.stdout, process.stderr), readers):
        if reader is not None:
            reader.join(1.0)
        elif stream is not None:
            stream.close()


def _join_readers(
    readers: tuple[threading.Thread, ...],
    timeout_s: float = 5.0,
) -> None:
    """Joins pipe reader threads up to `timeout_s` while polling parent liveness."""
    end = time.monotonic() + timeout_s
    for reader in readers:
        while reader.is_alive():
            if _parent_gone():
                raise _ParentGone
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            reader.join(timeout=min(PARENT_POLL_S, remaining))


def _wait_process(process: subprocess.Popen[bytes], deadline: float) -> bool:
    """Waits for `process` while polling parent liveness and `deadline`.
    Uses `os.waitid(..., WNOWAIT)` when available so the PID stays unreaped until
    `_run` kills the group. Returns True on exit, False on timeout."""
    use_waitid = hasattr(os, "waitid") and hasattr(os, "WNOWAIT")
    while True:
        if _parent_gone():
            raise _ParentGone
        if (
            use_waitid
            and os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
            is not None
        ):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if use_waitid:
            time.sleep(min(0.05, PARENT_POLL_S, remaining))
        else:
            try:
                process.wait(timeout=min(PARENT_POLL_S, remaining))
                return True
            except subprocess.TimeoutExpired:
                pass


def _run(argv: list[str], timeout_s: float) -> str:
    """Runs a tool in its own process group; its stdout. Raises CalledProcessError on a nonzero
    exit, TimeoutExpired (the group killed) after `timeout_s`, and _ParentGone (the group killed)
    if the parent trainer process dies while the tool is running."""
    global _tool
    deadline = time.monotonic() + timeout_s
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    t_out: threading.Thread | None = None
    t_err: threading.Thread | None = None
    timed_out = False
    process = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        _tool = process
        assert process.stdout is not None and process.stderr is not None
        t_out = _start_reader(process.stdout, out_chunks)
        t_err = _start_reader(process.stderr, err_chunks)
        timed_out = not _wait_process(process, deadline)
        # Kill the group while the PID is still unreaped, then clear _tool and reap.
        if process.returncode is None:
            _kill_group(process)
            _tool = None
            process.wait()
        else:
            _tool = None
        _join_readers((t_out, t_err), 1.0 if timed_out else 5.0)
    except BaseException:
        _cleanup_on_abort(process, (t_out, t_err))
        raise
    out = _decode(out_chunks)
    err = _decode(err_chunks)
    if timed_out:
        raise subprocess.TimeoutExpired(argv, timeout_s, output=out, stderr=err)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, argv, out, err)
    return out


def _on_sigterm(signum: int, frame: object) -> None:
    # Only kill here: waiting could block on a lock the interrupted frame holds. `_run` reaps the
    # tool as SystemExit unwinds through it.
    if _tool is not None:
        _kill_group(_tool)
    raise SystemExit(0)


def _record(job: Job, it: int, rec: str) -> list[str]:
    """Records checkpoint `it`'s episodes into `rec`; their ``.rrd`` files."""
    shutil.rmtree(rec, ignore_errors=True)  # a recording an interrupted worker left
    argv = job.recorder + [
        "--lab",
        job.lab,
        "--policy",
        os.path.join(job.log_dir, f"model_{it}.superdex_policy"),
        "--out",
        rec,
        "--variant",
        "play",
        "--globals",
        "eval",
        "--episodes",
        str(job.episodes),
        "--all",
        "--threads",
        "1",
        "--viz",
    ]
    if job.seconds > 0:
        argv += ["--seconds", str(job.seconds)]
    if job.revision:
        argv += ["--revision", job.revision]
    _run(argv, RECORD_TIMEOUT_S)
    rrds = sorted(glob.glob(os.path.join(rec, "*.rrd")))
    if not rrds:
        raise ValueError(f"no .rrd in {rec}")
    return rrds


def _video(job: Job, rrd: str, out: str) -> str:
    """Renders `rrd` to an mp4 in `out`; its path."""
    assert job.renderer is not None
    _run(
        job.renderer
        + ["render", rrd, "--out", out, "--mp4", "--workers", str(job.video_workers)],
        RENDER_TIMEOUT_S,
    )
    stem = os.path.basename(rrd).removesuffix(".rrd")
    manifest = os.path.join(out, f"{stem}.video.json")
    if not os.path.isfile(manifest):
        raise ValueError(f"rrd_video exited 0 without {manifest}")
    with open(manifest) as f:
        return os.path.join(out, json.load(f)["video"]["files"]["mp4"])


def record(job: Job, it: int) -> dict[str, Any]:
    """Records checkpoint `it` (and its bundle and video, if asked); the result line (``error``
    set on failure)."""
    out = os.path.join(job.log_dir, RECORDS, str(it))
    started = time.perf_counter()
    row: dict[str, Any] = {"iteration": it}
    try:
        os.makedirs(out, exist_ok=True)
        rrds = _record(job, it, os.path.join(out, "rec"))
        row["recordings"] = rrds
        if job.exporter is not None:
            bundle = os.path.join(out, "bundle")
            _run(job.exporter + ["--out", bundle] + rrds, EXPORT_TIMEOUT_S)
            row["bundle"] = bundle
        if job.renderer is not None:
            row["video"] = _video(job, rrds[0], out)
    except Exception as e:  # any failure is this checkpoint's row; the worker goes on
        stderr = getattr(e, "stderr", "") or ""
        row["error"] = f"{type(e).__name__}: {e} {stderr[-500:]}".strip()
    row["total_s"] = round(time.perf_counter() - started, 3)
    return row


def _append_result(path: str, row: dict[str, Any]) -> None:
    """Appends `row` as a JSON line, starting on a fresh line if a prior torn write left no
    trailing newline."""
    with open(path, "a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(row) + "\n").encode("utf-8"))


def run(job: Job, stop: Any, nice: int = 19) -> None:
    """The worker's loop: record the newest unseen checkpoint when due; once `stop` is set, look
    once more, so that a checkpoint saved just before the stop is still recorded. It also ends
    when the trainer is gone (for example killed with SIGKILL, so that `stop` is never set)."""
    signal.signal(signal.SIGTERM, _on_sigterm)
    # Ctrl-C reaches the whole foreground group: the trainer then stops the worker (and its tool)
    # through `Worker.stop`, so the worker itself ignores it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.nice(nice)
    os.environ.update(ONE_THREAD)
    results = os.path.join(job.log_dir, RESULTS)
    os.makedirs(os.path.dirname(results), exist_ok=True)
    seen = recorded_iteration(job.log_dir) if job.seen is None else job.seen
    count, stopping = 0, False
    while True:
        if _parent_gone():
            logger.warning("record worker: the trainer is gone; stopping")
            return
        newer = [it for it in checkpoints(job.log_dir) if it > seen]
        if newer:
            seen = newer[-1]
            count += 1
            if (count - 1) % job.every == 0:
                try:
                    row = record(job, seen)
                except _ParentGone:
                    logger.warning("record worker: the trainer is gone; stopping")
                    return
                row["skipped"] = len(newer) - 1
                try:
                    _append_result(results, row)
                except OSError:
                    logger.warning(
                        "record worker could not write %s", results, exc_info=True
                    )
            continue
        if stopping:
            return
        stopping = stop.wait(POLL_S)


class Worker:
    """The low-priority child process; `stop` lets it finish its recordings up to the newest
    checkpoint, for at most `timeout_s` (0: not at all), then ends it and the tool in flight."""

    def __init__(self, job: Job) -> None:
        context = multiprocessing.get_context("spawn")
        self._stop = context.Event()
        self._process = context.Process(
            target=run, args=(job, self._stop), name="record_worker", daemon=True
        )
        self._process.start()
        logger.info(
            "record worker pid %d records every %d checkpoint(s) into %s",
            self._process.pid,
            job.every,
            os.path.join(job.log_dir, RECORDS),
        )

    def stop(self, timeout_s: float = STOP_S) -> None:
        if self._process.exitcode not in (None, 0):
            logger.warning(
                "record worker ended early (exit code %s); later checkpoints were not recorded",
                self._process.exitcode,
            )
        self._stop.set()
        self._process.join(timeout_s)
        if self._process.is_alive():
            if timeout_s:
                logger.warning(
                    "record worker still recording after %.0f s; stopping it", timeout_s
                )
            self._process.terminate()
            self._process.join(STOP_S)


def job_for(
    log_dir: str,
    lab: str,
    every: int,
    episodes: int,
    seconds: float,
    bundle: bool,
    video: bool,
    revision: str = "",
) -> Job:
    """The run's job. Raises FileNotFoundError, naming the variable to set, when a requested tool
    is not found: the recorder always, the exporter with `bundle`, the renderer with `video`."""
    recorder = command("SUPERDEX_RECORD_EPISODES", "superdex_record_episodes")
    exporter = (
        command("SUPERDEX_REPLAY_EXPORT", "superdex_replay_export") if bundle else None
    )
    renderer = renderer_command() if video else None
    missing = [
        f"{option}: {tool} (set {variable}, or put it on PATH)"
        for option, wanted, found, tool, variable in (
            (
                "record_every",
                True,
                recorder,
                "superdex_record_episodes",
                "SUPERDEX_RECORD_EPISODES",
            ),
            (
                "record_bundle",
                bundle,
                exporter,
                "superdex_replay_export",
                "SUPERDEX_REPLAY_EXPORT",
            ),
            ("record_video", video, renderer, "rrd_video", "RRD_VIDEO"),
        )
        if wanted and found is None
    ]
    if missing:
        raise FileNotFoundError("recording tools not found: " + "; ".join(missing))
    assert recorder is not None
    return Job(
        log_dir=log_dir,
        lab=lab,
        recorder=recorder,
        every=every,
        episodes=episodes,
        seconds=seconds,
        exporter=exporter,
        renderer=renderer,
        revision=revision,
        seen=recorded_iteration(log_dir),
    )
