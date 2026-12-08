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

"""Tasks are data on disk: a task's ``.superdex_lab`` (what the C++ runtime runs) and, per learning
algorithm, a ``.superdex_learn`` (that algorithm's settings for the task, in its own config schema),
beside the task's assets. The trainer takes labs by path; a trainer may add short names for them
(`lab_path`'s `names`).

Standard library only: importing this module loads no torch and no Python Mochi.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping
from typing import Any

POOL_SUFFIX = ".superdex_labs"


def find_up(path: str) -> str:
    """`path` if it exists, else `path` under the nearest ancestor of the working directory."""
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.abspath(path)
    directory = os.getcwd()
    while directory != os.path.dirname(directory):
        directory = os.path.dirname(directory)
        if os.path.exists(os.path.join(directory, path)):
            return os.path.join(directory, path)
    raise FileNotFoundError(f"no {path} here or in a parent directory")


def lab_path(lab: str, names: Mapping[str, str] | None = None) -> str:
    """The absolute path of a lab: a ``.superdex_lab`` path, a ``.superdex_labs`` pool path (see
    `pool_labs`) or a name of `names` (a trainer's short names for labs, by their paths), each found
    up from the working directory (`find_up`)."""
    if names and lab in names:
        return find_up(names[lab])
    if not lab.endswith((".superdex_lab", POOL_SUFFIX)):
        if names:
            raise ValueError(
                f"{lab!r} is neither a .superdex_lab, a {POOL_SUFFIX} pool nor one of "
                f"{sorted(names)}"
            )
        raise ValueError(f"{lab!r} is neither a .superdex_lab nor a {POOL_SUFFIX} pool")
    return find_up(lab)


def lab_name(lab: str) -> str:
    """A lab's name: its file name without the extension."""
    return os.path.basename(lab).removesuffix(".superdex_lab").removesuffix(POOL_SUFFIX)


def pool_labs(pool: str) -> list[str]:
    """The labs a ``.superdex_labs`` pool file names, as the collector reads it: one lab path per
    line, relative to the pool file unless absolute; blank lines and ``#`` lines skipped. A
    collector of a pool builds its k-th env from the (k mod n)-th lab, so its envs run several
    tasks of one spec (e.g. one tool each)."""
    directory = os.path.dirname(pool)
    with open(pool, encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    labs = [
        os.path.normpath(os.path.join(directory, line))
        for line in lines
        if line and not line.startswith("#")
    ]
    if not labs:
        raise ValueError(f"{pool} names no lab")
    return labs


def write_run_lab(lab: str, write: Callable[[str, str], str], directory: str) -> str:
    """`write(lab, directory)` (e.g. `copy_lab`) for a lab, or for each lab of a pool, into
    ``directory/<pool name>/``, and a pool file of the written labs in `directory`; returns the path
    to run."""
    if not lab.endswith(POOL_SUFFIX):
        return write(lab, directory)
    members = os.path.join(directory, lab_name(lab))
    written = [write(member, members) for member in pool_labs(lab)]
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, os.path.basename(lab))
    temporary = f"{path}.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as f:
        f.write("".join(f"{member}\n" for member in written))
    os.replace(temporary, path)
    return path


def read_lab(lab: str) -> dict[str, Any]:
    """The lab file `lab` as C++'s LoadLabFile reads it: its "base" lab's keys under its own (each
    key replaced whole), its "directory" set (the folder its relative paths resolve against: its own
    "directory", relative to `lab`'s folder, else that folder), and its paths absolute: the scene,
    task and robots registry paths each relative to the file that names them (the lab's to its
    directory), and the slots' controller models, the action filters' collision geometry and the
    shared IK's spec relative to the directory, the base's too. Component params' files stay
    relative to "directory", so a copy of the lab written elsewhere still finds them."""

    def read(path: str, directory: str) -> dict[str, Any]:
        with open(path, encoding="utf-8") as f:
            values = json.load(f)
        for key in ("scene", "task", "robots"):
            if key in values:
                values[key] = os.path.normpath(os.path.join(directory, values[key]))
        return values

    with open(lab, encoding="utf-8") as f:
        named = json.load(f).get("directory", ".")
    if not isinstance(named, str) or not named:
        raise ValueError(f"{lab}: directory must be a directory's path")
    directory = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(lab)), named)
    )
    values = read(lab, directory)
    base = values.pop("base", None)
    if base is not None:
        base_path = os.path.normpath(os.path.join(directory, base))
        merged = read(base_path, os.path.dirname(base_path))
        if "base" in merged:
            raise ValueError(f"{lab}: its base {base} names a base itself")
        if "directory" in merged:
            raise ValueError(f"{lab}: its base {base} sets directory")
        merged.update(values)
        values = merged
    values["directory"] = directory
    fields = [(slot, "controllerModel") for slot in values.get("slots", {}).values()]
    fields += [(f, "collisionGeometry") for f in values.get("actionFilters", [])]
    shared = values.get("sharedIk")
    if isinstance(shared, dict) and isinstance(shared.get("spec"), str):
        fields.append((shared, "spec"))
    for entry, key in fields:
        if entry.get(key):
            entry[key] = os.path.normpath(os.path.join(directory, entry[key]))
    return values


def write_lab_file(data: dict[str, Any], directory: str, name: str) -> str:
    """Writes lab JSON `data` as `directory`/`name`, atomically, as several ranks may write the
    same file; returns its path."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    temporary = f"{path}.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)
    return path


def copy_lab(lab: str, directory: str) -> str:
    """Copies the lab file `lab` into `directory` as `read_lab` reads it (its base merged in, its
    paths absolute or relative to its "directory"), so that the copy runs from there on its own;
    returns the copy's path."""
    return write_lab_file(read_lab(lab), directory, os.path.basename(lab))


def read_learn(path: str) -> dict[str, Any]:
    """A ``.superdex_learn`` file: a JSON object of an algorithm's settings."""
    with open(find_up(path), encoding="utf-8") as f:
        values = json.load(f)
    if not isinstance(values, dict):
        raise ValueError(f"{path}: a .superdex_learn holds a JSON object")
    return values


def copy_learn(path: str, directory: str) -> str:
    """Copies the learn file `path` into `directory` as it is; returns the copy's path."""
    os.makedirs(directory, exist_ok=True)
    return shutil.copy(find_up(path), directory)
