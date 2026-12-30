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
import posixpath
import re
import shutil
import threading
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Protocol

import torch

logger: logging.Logger = logging.getLogger(__name__)

CHECKPOINT_RE: re.Pattern[str] = re.compile(r"model_(\d+)\.pt")
LOG = "log.jsonl"
REPLAY = "replay.pt"
REPLAY_MANIFEST = "manifest.json"
_PARTIAL_RE: re.Pattern[str] = re.compile(r"\.(tmp|part(\.\d+\.\d+(\.bak)?)?)$")
"""Files still being written, which syncers skip until they are renamed into place."""


def is_partial_file(name: str) -> bool:
    """Whether `name` is an in-progress atomic write skipped by syncers."""
    return _PARTIAL_RE.search(name) is not None


class Mirror(Protocol):
    """Run directories in storage other than the file system, by URL (see `restore`, `fetch` and
    `synced`)."""

    def restore(
        self, url: str, log_dir: str, *, fetch_replay: bool = True
    ) -> str | None:
        """`restore` for a mirror at `url`."""
        ...

    def fetch(
        self, url: str, *, fetch_replay: bool = False, dest: str | None = None
    ) -> str:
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


def is_remote(path: str, mirrors: Mapping[str, Mirror] | None) -> bool:
    """Whether `path` names a mirror of `mirrors` (by URL prefix)."""
    return _remote(path, mirrors) is not None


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


class SymlinkPathError(ValueError):
    """Raised when a replay locator resolves through a symlink."""


def has_symlink(root: str | os.PathLike[str], path: str | os.PathLike[str]) -> bool:
    """Whether any component from `root` (exclusive) through `path` (inclusive) is a symlink."""
    root_path = pathlib.Path(root)
    target = pathlib.Path(path)
    rel = (
        target.relative_to(root_path)
        if target.is_absolute() or target.is_relative_to(root_path)
        else target
    )
    cur = root_path
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _is_safe_name(part: str) -> bool:
    return (
        part not in ("", ".", "..")
        and "/" not in part
        and "\\" not in part
        and "\x00" not in part
    )


def companion_iteration(name: str) -> int | None:
    """Iteration of a ``model_<iteration>.<suffix>`` companion file (excluding ``.pt``), or None."""
    stem, dot, suffix = name.partition(".")
    if not dot or not suffix or suffix == "pt" or "\n" in suffix:
        return None
    match = CHECKPOINT_RE.fullmatch(f"{stem}.pt")
    return int(match.group(1)) if match is not None else None


def _is_checkpoint_prefix(name: str) -> bool:
    stem, dot, _ = name.partition(".")
    return bool(dot and CHECKPOINT_RE.fullmatch(f"{stem}.pt"))


def replay_locator_files(locator: object, *roots: str) -> tuple[str, list[str]]:
    """Validates `locator` (``{"rel_path": folder, "shards": [{"filename": name}]}``) against
    `roots` with no directory creation; returns ``(folder, names)`` including ``manifest.json``
    when non-empty, or ``("", [])`` when absent or external."""
    match locator:
        case None:
            return "", []
        case {"rel_path": str(folder), "shards": list() as shards} if all(
            isinstance(s, dict) and isinstance(s.get("filename"), str) for s in shards
        ):
            names = [s["filename"] for s in shards]
        case {"root_uri": str(), **rest} if "rel_path" not in rest:
            return "", []  # The replay is kept outside the run.
        case bad:
            raise ValueError(f"malformed replay locator: {bad!r:.200}")
    names += [REPLAY_MANIFEST] if names else []
    parts = folder.split("/")
    ok = len({*names}) == len(names) and all(map(_is_safe_name, [*parts, *names]))
    ok = ok and not any(map(is_partial_file, names))
    if ok:
        top = parts[0]
        ok = top not in {REPLAY, LOG} and not _is_checkpoint_prefix(top)
        if ok and any(
            has_symlink(base, posixpath.join(folder, name))
            for base in {os.path.realpath(root) for root in roots}
            for name in (names or [""])
        ):
            raise SymlinkPathError(f"unsafe replay locator: {folder!r}, {names}")
    if not ok:
        raise ValueError(f"unsafe replay locator: {folder!r}, {names}")
    return folder, names


def replay_files(checkpoint: str | os.PathLike[str], log_dir: str) -> list[str]:
    """The replay files that `checkpoint`'s locator (``{"rel_path": folder, "shards":
    [{"filename": name}]}``) names, relative to `log_dir`. Pure validation with no directory
    creation; symlinks under the run or destination directory are rejected. An empty replay
    returns no files, not even a manifest."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    locator = (saved.get("infos") or {}).get("replay_locator")
    if locator is None:
        locator = saved.get("replay_locator")
    folder, names = replay_locator_files(
        locator, log_dir, os.path.dirname(os.path.abspath(checkpoint))
    )
    return [posixpath.join(folder, name) for name in names]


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
    mirror: str,
    log_dir: str,
    mirrors: Mapping[str, Mirror] | None = None,
    *,
    fetch_replay: bool = True,
) -> str | None:
    """Copies the latest checkpoint of `mirror` (a local directory, or a URL of `mirrors`),
    ``log.jsonl`` and, if `fetch_replay`, the replay into `log_dir`, the ``.pt`` last; returns the
    local checkpoint, or None when it has none."""
    os.makedirs(log_dir, exist_ok=True)
    remote = _remote(mirror, mirrors)
    if remote is not None:
        return remote.restore(mirror, log_dir, fetch_replay=fetch_replay)
    iteration = latest_iteration(os.listdir(mirror)) if os.path.isdir(mirror) else None
    if iteration is None:
        return None
    *companions, marker = checkpoint_files(iteration)
    shards: list[str] = []
    if fetch_replay:
        companions.append(REPLAY)
        shards = replay_files(os.path.join(mirror, marker), log_dir)
    found = [n for n in (*companions, LOG) if os.path.exists(os.path.join(mirror, n))]
    # The marker goes last: a retry takes a directory that has one as whole.
    for name in (*shards, *found, marker):
        copy_file(os.path.join(mirror, name), os.path.join(log_dir, name))
    return os.path.join(log_dir, f"model_{iteration}.pt")


def fetch(
    source: str,
    mirrors: Mapping[str, Mirror] | None = None,
    *,
    fetch_replay: bool = False,
    dest: str | None = None,
) -> str:
    """The checkpoint `source` names, local: a ``.pt`` file, or a run directory's latest; one at a
    URL of `mirrors` is copied first (into `dest` when given), with its replay if `fetch_replay`.
    `dest` applies only to remote mirror downloads; local paths are returned in place. Raises
    FileNotFoundError when there is none."""
    remote = _remote(source, mirrors)
    if remote is not None:
        return remote.fetch(source, fetch_replay=fetch_replay, dest=dest)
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
    part = destination + ".part"
    try:
        shutil.copy2(source, part)
        os.replace(part, destination)
    except BaseException:
        if os.path.lexists(part):
            os.unlink(part)
        raise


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
            if not path.is_file() or is_partial_file(path.name):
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
