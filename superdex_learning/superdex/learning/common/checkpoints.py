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

"""A run directory's checkpoints and its copy elsewhere.

A checkpoint is ``model_<iteration>.pt`` (written last, atomically, so its presence means the
checkpoint is whole) with ``model_<iteration>.json`` (its ``env_state``) and
``model_<iteration>.superdex_policy`` (the actor). An algorithm that keeps its replay out of its
checkpoints keeps it in one rolling ``replay.pt`` beside them, which each checkpoint replaces.
``synced`` mirrors the run directory to another directory every ``interval_s`` and once more on
exit; ``restore`` brings a mirror's latest checkpoint, the replay and ``log.jsonl`` back into a
fresh run directory, as after a scheduler's retry.

A mirror elsewhere than the file system (a blob store) is a `Mirror` a trainer passes by URL
prefix (`mirrors`).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import re
import shutil
import threading
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Protocol

logger: logging.Logger = logging.getLogger(__name__)

CHECKPOINT_RE: re.Pattern[str] = re.compile(r"model_(\d+)\.pt")
LOG = "log.jsonl"
REPLAY = "replay.pt"
_PARTIAL_SUFFIXES = (".tmp", ".part")


class Mirror(Protocol):
    """Run directories in storage other than the file system, by URL (see `restore`, `fetch` and
    `synced`)."""

    def restore(self, url: str, log_dir: str) -> str | None:
        """`restore` for a mirror at `url`."""
        ...

    def fetch(self, url: str) -> str:
        """`fetch` for a checkpoint or a run directory at `url`."""
        ...

    def synced(
        self, log_dir: str, url: str, interval_s: float
    ) -> AbstractContextManager[object]:
        """`synced` for a mirror at `url`."""
        ...


def _remote(path: str, mirrors: Mapping[str, Mirror] | None) -> Mirror | None:
    """The mirror of `mirrors` (by URL prefix) that `path` names, if any."""
    for prefix, mirror in (mirrors or {}).items():
        if path.startswith(prefix):
            return mirror
    return None


def latest_iteration(names: list[str]) -> int | None:
    """The highest iteration of the ``model_<iteration>.pt`` among file `names`, if any."""
    iterations = [int(m.group(1)) for n in names if (m := CHECKPOINT_RE.fullmatch(n))]
    return max(iterations, default=None)


def latest_checkpoint(directory: str) -> str | None:
    """The highest-iteration ``model_<iteration>.pt`` in `directory`, if any."""
    if not os.path.isdir(directory):
        return None
    iteration = latest_iteration(os.listdir(directory))
    if iteration is None:
        return None
    return os.path.join(directory, f"model_{iteration}.pt")


def checkpoint_files(iteration: int) -> tuple[str, ...]:
    """A checkpoint's files, the ``.pt`` last."""
    return (
        f"model_{iteration}.json",
        f"model_{iteration}.superdex_policy",
        f"model_{iteration}.pt",
    )


def trim_log(log_dir: str, iteration: int) -> None:
    """Drops the rows of ``log.jsonl`` after `iteration`, which a resume from it repeats."""
    path = os.path.join(log_dir, LOG)
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        rows = [line for line in f if line.strip()]
    kept = [line for line in rows if json.loads(line).get("iteration", -1) <= iteration]
    if len(kept) != len(rows):
        with open(path + ".part", "w", encoding="utf-8") as f:
            f.writelines(kept)
        os.replace(path + ".part", path)


def resume_count(log_dir: str) -> int:
    """How many resume markers (rows with ``"event": "resume"``) ``log.jsonl`` holds."""
    path = os.path.join(log_dir, LOG)
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(
            json.loads(line).get("event") == "resume" for line in f if line.strip()
        )


def restore(
    mirror: str, log_dir: str, mirrors: Mapping[str, Mirror] | None = None
) -> str | None:
    """Copies the latest checkpoint of `mirror` (a local directory, or a URL of `mirrors`), the
    replay and ``log.jsonl`` into `log_dir`; returns the local checkpoint, or None when it has
    none."""
    os.makedirs(log_dir, exist_ok=True)
    remote = _remote(mirror, mirrors)
    if remote is not None:
        return remote.restore(mirror, log_dir)
    iteration = latest_iteration(os.listdir(mirror)) if os.path.isdir(mirror) else None
    if iteration is None:
        return None
    for name in (*checkpoint_files(iteration), REPLAY, LOG):
        if os.path.exists(os.path.join(mirror, name)):
            copy_file(os.path.join(mirror, name), os.path.join(log_dir, name))
    return os.path.join(log_dir, f"model_{iteration}.pt")


def fetch(source: str, mirrors: Mapping[str, Mirror] | None = None) -> str:
    """The checkpoint `source` names, local: a ``.pt`` file, or a run directory's latest; one at a
    URL of `mirrors` is copied first. Raises FileNotFoundError when there is none."""
    remote = _remote(source, mirrors)
    if remote is not None:
        return remote.fetch(source)
    if os.path.isdir(source):
        checkpoint = latest_checkpoint(source)
    else:
        checkpoint = source if os.path.isfile(source) else None
    if checkpoint is None:
        raise FileNotFoundError(f"no checkpoint in {source}")
    return checkpoint


def copy_file(source: str, destination: str) -> None:
    """Copies a file so that readers of `destination` see the old or the new file, whole."""
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copy2(source, destination + ".part")
    os.replace(destination + ".part", destination)


class LocalSyncer:
    """Copies the files of `local_dir` that changed since their last copy into `mirror`, every
    `interval_s` in the background and once more on exit; partial files are skipped and
    ``model_<N>.pt`` markers copy strictly after all non-marker files succeed (a non-marker file
    that vanishes before its copy fails the sync, which the next round retries)."""

    def __init__(self, local_dir: str, mirror: str, interval_s: float) -> None:
        self._local_dir = pathlib.Path(local_dir)
        self._mirror = pathlib.Path(mirror)
        self._interval_s = interval_s
        self._copied: dict[pathlib.Path, tuple[int, int, int, int]] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> LocalSyncer:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()
        try:
            self.sync()
        except OSError:
            if exc is None:
                raise
            # Keep the body's exception; the mirror is incomplete either way.
            logger.warning("final sync to %s failed", self._mirror, exc_info=True)

    def sync(self) -> None:
        others: list[tuple[pathlib.Path, pathlib.Path]] = []
        markers: list[tuple[int, pathlib.Path, pathlib.Path]] = []
        for path in sorted(self._local_dir.rglob("*")):
            if not path.is_file() or path.name.endswith(_PARTIAL_SUFFIXES):
                continue
            rel = path.relative_to(self._local_dir)
            m = CHECKPOINT_RE.fullmatch(rel.name) if len(rel.parts) == 1 else None
            if m is not None:
                markers.append((int(m.group(1)), path, rel))
            else:
                others.append((path, rel))
        # A file gone before its copy may be a marker's companion: no marker until the next sync.
        if missing := [str(rel) for path, rel in others if not self._copy(path, rel)]:
            raise FileNotFoundError(
                f"{', '.join(missing)} vanished before its copy; markers wait for the next sync"
            )
        for _, path, rel in sorted(markers, key=lambda marker: marker[0]):
            self._copy(path, rel)  # a marker pruned meanwhile is skipped

    def _copy(self, path: pathlib.Path, rel: pathlib.Path) -> bool:
        """Copies `path` to the mirror unless unchanged since its last copy; False if it is gone."""
        try:
            st = path.stat()
            gen = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
            if self._copied.get(path) != gen:
                copy_file(str(path), str(self._mirror / rel))
                self._copied[path] = gen
        except FileNotFoundError:
            return False
        return True

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            try:
                self.sync()
            except OSError:
                # A transient failure must not end training; the next round retries.
                logger.warning(
                    "sync to %s failed; retrying", self._mirror, exc_info=True
                )


@contextlib.contextmanager
def synced(
    log_dir: str,
    mirror: str | None,
    interval_s: float,
    mirrors: Mapping[str, Mirror] | None = None,
) -> Iterator[None]:
    """Mirrors `log_dir` to `mirror` (none, a local directory or a URL of `mirrors`) while the body
    runs, and once more when it ends, however it ends."""
    remote = None if mirror is None else _remote(mirror, mirrors)
    if mirror is None:
        yield
    elif remote is not None:
        with remote.synced(log_dir, mirror, interval_s):
            yield
    else:
        with LocalSyncer(log_dir, mirror, interval_s):
            yield
