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

Standard library only: importing this module loads no torch and no native runtime.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping
from typing import Any

from superdex.lab.lab_schema import read_lab_file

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
    line, relative to the pool file unless absolute; blank lines and ``#`` lines skipped. The
    collector picks a lab by training stream index or evaluation episode ID modulo the pool size."""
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
    ``directory/<pool name>/<member index>/``, and a pool file of the written labs in
    `directory`; returns the path to run."""
    if not lab.endswith(POOL_SUFFIX):
        return write(lab, directory)
    members = os.path.join(directory, lab_name(lab))
    written = [
        os.path.abspath(write(source, os.path.join(members, str(index))))
        for index, source in enumerate(pool_labs(lab))
    ]
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, os.path.basename(lab))
    temporary = f"{path}.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as f:
        f.write("".join(f"{member}\n" for member in written))
    os.replace(temporary, path)
    return path


def _resolve_declared_paths(values: dict[str, Any], directory: str) -> dict[str, Any]:
    for key in ("scene", "task", "robots"):
        if key in values and isinstance(values[key], str) and values[key]:
            values[key] = os.path.normpath(os.path.join(directory, values[key]))
    for slot in values.get("slots", {}).values():
        source = slot.get("linkGroupsFrom")
        if (
            isinstance(source, dict)
            and isinstance(source.get("robots"), str)
            and source["robots"]
        ):
            source["robots"] = os.path.normpath(
                os.path.join(directory, source["robots"])
            )
    prefabs = values.get("taskSpawnablePrefabs", [])  # by name, or a list of them
    if isinstance(prefabs, dict):
        paths = [(prefabs, name) for name in prefabs]
    else:
        paths = [(prefab, "path") for prefab in prefabs if isinstance(prefab, dict)]
    for prefab, key in paths:
        if prefab.get(key):
            prefab[key] = os.path.normpath(os.path.join(directory, prefab[key]))
    return values


def fill_in_shared_base(path: str, base: dict[str, Any]) -> dict[str, Any]:
    """Task base `base`, read from `path`, with the part it shares with other tasks, the file its own
    ``base`` names. As in the native loader, its keys replace that file's, each whole, a name in one
    of its lists stands for that file's entry of the name (a DR entry's key), and it has each of that
    file's lists itself."""
    if "base" not in base:
        return base
    shared_path = os.path.normpath(os.path.join(os.path.dirname(path), base["base"]))
    shared = _resolve_declared_paths(
        read_lab_file(shared_path), os.path.dirname(shared_path)
    )
    if shared.keys() & {"base", "embodimentBase", "controlBase"}:
        raise ValueError(f"{path}: its shared base {shared_path} names a base itself")

    def named(key: str, name: str) -> dict[str, Any]:
        called = "key" if key == "dr" else "name"
        entries = [entry for entry in shared.get(key, ()) if isinstance(entry, dict)]
        found = [entry for entry in entries if name and entry.get(called) == name]
        if len(found) != 1:
            problem = "has more than once" if found else "doesn't have"
            raise ValueError(
                f"{path}: {key} names '{name}', which {shared_path} {problem}"
            )
        return found[0]

    filled = {**shared, **base}
    del filled["base"]
    for key, value in base.items():
        if isinstance(value, list):
            filled[key] = [named(key, e) if isinstance(e, str) else e for e in value]
    for key, value in shared.items():
        if isinstance(value, list) and key not in base:
            raise ValueError(
                f"{path}: needs its own {key}, [] for none, as {shared_path} has some"
            )
    return filled


def read_lab(lab: str) -> dict[str, Any]:
    """Resolve a sectioned or flat lab: flatten each file, merge whole keys, and resolve paths.

    The scene, task, and robots registry (including ``linkGroupsFrom``) are relative to the
    file that names them (the lab uses its ``directory`` override, if set). The slots' controller
    models, action filters' collision geometry, and shared IK spec are relative to the lab's
    directory. Component paths keep using that directory when the lab is copied elsewhere.
    """
    own = read_lab_file(lab)
    return _read_single_base_lab(lab, own, _lab_directory(lab, own))


def _lab_directory(lab: str, own: Mapping[str, Any]) -> str:
    named = own.get("directory", ".")
    if not isinstance(named, str) or not named:
        raise ValueError(f"{lab}: directory must be a directory's path")
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(lab)), named))


def _read_single_base_lab(
    lab: str, own: dict[str, Any], directory: str
) -> dict[str, Any]:
    values = _resolve_declared_paths(own, directory)
    base = values.pop("base", None)
    if base is not None:
        base_path = os.path.normpath(os.path.join(directory, base))
        merged = _resolve_declared_paths(
            read_lab_file(base_path), os.path.dirname(base_path)
        )
        if "embodimentBase" in values or "controlBase" in values:
            merged = fill_in_shared_base(base_path, merged)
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
    for slot, choice in values.get("slots", {}).items():
        if "linkGroupsFrom" not in choice:
            continue
        if values.get("robots"):
            raise ValueError(
                f"slots.{slot}.linkGroupsFrom: the lab's robots registry gives the link groups"
            )
        _expand_link_groups_from(choice, directory, f"slots.{slot}")
    return values


def success_source(lab: str) -> str:
    """How an evaluation of lab `lab` (a path) decides that an episode succeeded, as superdex_eval
    does: "metric" when the lab names a ``successMetric`` (the episode's value above 0.5), else
    "outcome" when an episode can end in the Success outcome (a termination with ``success``, or
    success criteria in the lab's task file), else "" (no episode can succeed). A pool is "metric"
    when all its labs are, "" when none of them can succeed, else "outcome"."""
    if lab.endswith(POOL_SUFFIX):
        sources = {success_source(member) for member in pool_labs(lab)}
        if len(sources) == 1:
            return sources.pop()
        return "outcome"
    values = read_lab(lab)
    if values.get("successMetric"):
        return "metric"
    if any(term.get("success") for term in values.get("terminations", [])):
        return "outcome"
    criteria = values.get("criteria")
    success_obj = criteria.get("success") if isinstance(criteria, dict) else None
    success_items: list[Any] = (
        list(success_obj.get("criteria") or []) if isinstance(success_obj, dict) else []
    )
    success_prereqs: list[Any] = (
        list(success_obj.get("prerequisiteCriteria") or [])
        if isinstance(success_obj, dict)
        else []
    )
    for override in values.get("labOverrides") or ():
        if not isinstance(override, dict) or not override.get("enabled", True):
            continue
        at = str(override.get("at", ""))
        op = str(override.get("op", "Set")).lower()
        if at == "criteria/success/criteria":
            if op == "remove":
                success_items = []
            elif isinstance(override.get("value"), list):
                success_items = list(override["value"])
        elif at == "criteria/success/prerequisiteCriteria":
            if op == "remove":
                success_prereqs = []
            elif isinstance(override.get("value"), list):
                success_prereqs = list(override["value"])
        elif at == "criteria/success":
            if op == "remove":
                success_items = []
                success_prereqs = []
            elif isinstance(override.get("value"), dict):
                ov_val = override["value"]
                if "criteria" in ov_val:
                    success_items = list(ov_val.get("criteria") or [])
                if "prerequisiteCriteria" in ov_val:
                    success_prereqs = list(ov_val.get("prerequisiteCriteria") or [])
        elif at.startswith("criteria/success/criteria/"):
            target_key = at[len("criteria/success/criteria/") :].split("/", 1)[0]
            if op == "insert":
                success_items.append(override.get("value") or {"name": target_key})
            elif op == "remove":
                success_items = [
                    item
                    for item in success_items
                    if not (
                        isinstance(item, dict)
                        and (
                            item.get("name") == target_key
                            or any(
                                isinstance(v, dict) and v.get("name") == target_key
                                for v in item.values()
                            )
                        )
                    )
                ]
    if success_items or success_prereqs:
        return "outcome"
    task = values.get("task")
    if not task:
        return ""
    with open(task, encoding="utf-8") as f:
        success = json.load(f).get("terminationCriteria", {}).get("success", {})
    return (
        "outcome"
        if (success.get("criteria") or success.get("prerequisiteCriteria"))
        else ""
    )


def _expand_link_groups_from(slot: dict[str, Any], directory: str, at: str) -> None:
    source = slot.pop("linkGroupsFrom")
    if (
        not isinstance(source, dict)
        or source.keys() != {"robots", "endEffector"}
        or not all(isinstance(v, str) and v for v in source.values())
    ):
        raise ValueError(
            f'{at}.linkGroupsFrom must be {{"robots": <path>, "endEffector": <name>}}'
        )
    path = os.path.normpath(os.path.join(directory, source["robots"]))
    with open(path, encoding="utf-8") as f:
        registry = json.load(f)
    effector = next(
        (
            e
            for e in registry.get("endEffectors", [])
            if e["name"] == source["endEffector"]
        ),
        None,
    )
    if effector is None:
        raise ValueError(
            f"{at}.linkGroupsFrom: {path} has no end effector {source['endEffector']}"
        )
    groups: dict[str, Any] = dict(effector.get("linkGroups", {}))
    if effector.get("fingers"):
        groups["fingers"] = {
            name: {"tipLink": [finger.get("tip", "")], **finger.get("linkGroups", {})}
            for name, finger in effector["fingers"].items()
        }
    own = slot.get("linkGroups", {})
    if not isinstance(own, dict):
        raise ValueError(f"{at}.linkGroups must be an object")
    for name, value in own.items():
        group_at = f"{at}.linkGroups.{name}"
        if name == "fingers":
            _add_finger_groups(groups.get("fingers"), value, group_at)
        elif name in groups:
            raise ValueError(f"{group_at}: the end effector already gives this group")
        else:
            groups[name] = value
    slot["linkGroups"] = groups


def _add_finger_groups(fingers: Any, own: Any, at: str) -> None:
    if not isinstance(own, dict):
        raise ValueError(f"{at} must be an object")
    if not isinstance(fingers, dict):
        raise ValueError(f"{at}: the end effector has no fingers")
    for name, own_groups in own.items():
        if name not in fingers:
            raise ValueError(f"{at}.{name}: the end effector has no such finger")
        if not isinstance(own_groups, dict):
            raise ValueError(f"{at}.{name} must be an object")
        for group, links in own_groups.items():
            if group in fingers[name]:
                raise ValueError(
                    f"{at}.{name}.{group}: the end effector already gives this group"
                )
            fingers[name][group] = links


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
    """Copy a lab for a run, keeping multi-axis composition for the native loader."""
    own = read_lab_file(lab)
    source_dir = _lab_directory(lab, own)
    if "embodimentBase" in own or "controlBase" in own:
        own["directory"] = source_dir
        values = own
    else:
        values = _read_single_base_lab(lab, own, source_dir)
    return write_lab_file(values, directory, os.path.basename(lab))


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
