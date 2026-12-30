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

"""Portable stdlib helpers for exclusive atomic local file writes."""

from __future__ import annotations

import contextlib
import io
import os
import secrets
from collections.abc import Callable
from typing import Any, BinaryIO

import torch


def fsync_file(path: str | os.PathLike[str], flags: int = os.O_RDONLY) -> None:
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(directory: str | os.PathLike[str]) -> None:
    fsync_file(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))


def remove_part_quietly(part: str | os.PathLike[str]) -> None:
    with contextlib.suppress(OSError):
        os.remove(part)


def create_exclusive_part(
    path: str | os.PathLike[str], *, create_dirs: bool = True
) -> tuple[int, str]:
    """Open an exclusive umask-respecting sibling ``.part`` file beside `path`."""
    target = os.fspath(path)
    if create_dirs:
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    for _ in range(16):
        cand = f"{target}.{secrets.token_hex(6)}.part"
        with contextlib.suppress(FileExistsError):
            return os.open(cand, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666), cand
    raise FileExistsError(f"could not create unique staging file for {target}")


def atomic_write_stream(
    path: str | os.PathLike[str],
    write_fn: Callable[[BinaryIO], None],
    *,
    mode: int | None = None,
    sync_dir: bool = True,
    create_dirs: bool = False,
) -> None:
    target = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(target))
    missing: list[str] = []
    if create_dirs:
        cur = os.path.abspath(parent)
        while cur and not os.path.exists(cur):
            missing.append(cur)
            nxt = os.path.dirname(cur)
            if nxt == cur:
                break
            cur = nxt
        os.makedirs(parent, exist_ok=True)
    fd, part = create_exclusive_part(target, create_dirs=False)
    f: BinaryIO | None = None
    try:
        with (f := os.fdopen(fd, "wb")):
            if mode is not None:
                os.fchmod(f.fileno(), mode)
            write_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, target)
    except BaseException:
        if f is None:
            os.close(fd)
        remove_part_quietly(part)
        raise
    if sync_dir:
        for created in reversed(missing):
            fsync_dir(os.path.dirname(created))
        fsync_dir(parent)


def cpu_snapshot(obj: Any) -> Any:
    """Deep-copy ``obj`` while offloading any ``torch.Tensor`` leaves to CPU."""
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return torch.load(buf, map_location="cpu", weights_only=False)
