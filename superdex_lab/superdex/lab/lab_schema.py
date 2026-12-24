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


"""Standard-library-only authoring schema for native .superdex_lab files.

Shared by standalone asset generators and packaged learning tools; no simulation or ML imports.
"""

from __future__ import annotations

import json
import math
import struct
from typing import Any


def validate_obs_clip(obs_clip: object) -> float | None:
    """Validate optional symmetric observation clip in float32 (``None`` or ``0.0`` disables)."""
    if obs_clip is None:
        return None
    if isinstance(obs_clip, (bool, str, bytes, bytearray)) or type(
        obs_clip
    ).__name__ in ("bool", "bool_"):
        raise ValueError(
            f"obs_clip must be a finite non-negative float32, got {obs_clip!r}"
        )
    try:
        val = float(obs_clip)  # pyrefly: ignore[bad-argument-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"obs_clip must be a finite non-negative float32, got {obs_clip!r}"
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"obs_clip must be finite and non-negative, got {obs_clip!r}")
    if val == 0.0:
        return None
    try:
        val32 = struct.unpack("!f", struct.pack("!f", val))[0]
    except OverflowError as exc:
        raise ValueError(f"obs_clip exceeds float32 range, got {obs_clip!r}") from exc
    if not math.isfinite(val32) or val32 == 0.0:
        raise ValueError(
            f"obs_clip must remain positive and finite in float32, got {obs_clip!r}"
        )
    return val


def _unique_lab_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f'an object sets "{key}" twice')
        values[key] = value
    return values


LAB_SECTIONS: dict[str, tuple[str, ...]] = {
    "embodiment": ("slots", "robots", "heldBots", "sensorConfig", "sceneOverrides"),
    "control": (
        "controlHz",
        "actions",
        "clipActions",
        "actionHoldProbability",
        "legacyParity",
        "actionFilters",
        "sharedIk",
        "faultPolicy",
        "actionInterface",
    ),
    "integration": (
        "physicsHz",
        "integrationMethod",
        "newtonRelStepTol",
        "newtonMaxIter",
        "lineSearchType",
        "lineSearchMaxIter",
        "contactPairs",
        "elastoPlasticFriction",
        "basePhysicsProfile",
        "penaltySmoothingHalfDistance",
        "penaltyThresholdDefault",
        "physicsProfile",
        "implicitNormalForceForDissipation",
        "fittedContactFrictionHessian",
        "contactDamping",
        "deskLoad",
    ),
    "reset": (
        "episodeS",
        "maxSteps",
        "randomInitialStep",
        "settleSteps",
        "resetSettleSteps",
        "dr",
        "dropStartupDr",
        "resetValidity",
        "resetDepenetration",
        "station",
        "basePose",
        "poseClasses",
        "seed",
        "taskSpawnablePrefabs",
        "objects",
    ),
    "outputs": (
        "observations",
        "critic",
        "measurements",
        "jointGroups",
        "images",
        "records",
        "events",
        "commands",
        "terminations",
        "criteria",
        "taskCriteriaAt",
        "stateBounds",
        "appliedDefaults",
        "senseTiming",
        "globals",
        "rewards",
        "metrics",
        "curricula",
        "successMetric",
        "objectFrames",
        "entities",
    ),
}
"""Authoring ownership, matching the typed sections in ``superdex_lab/lab_authoring.h``."""

LAB_ROOT_KEYS = (
    "metadata",
    "scene",
    "task",
    "directory",
    "base",
    "embodimentBase",
    "controlBase",
    "slotMap",
    "dropDr",
    "labOverrides",
    "collisionPolicy",
    "dynamicObstacles",
    "variants",
    "verification",
)
VARIANT_KEYS = (
    "randomInitialStep",
    "episodeS",
    "dropNoise",
    "dropStartupDr",
    "dropEvents",
    "physicsHz",
    "integrationMethod",
    "newtonRelStepTol",
    "actuatorMode",
    "dr",
)
VARIANT_SECTION_KEYS = {
    "embodiment": ("actuatorMode",),
    "outputs": ("dropNoise", "dropEvents"),
}


def _flatten_lab_sections(
    data: dict[str, Any], at: str, variant: bool
) -> dict[str, Any]:
    values = dict(data)
    for section, keys in LAB_SECTIONS.items():
        if section not in values:
            continue
        entries = values.pop(section)
        path = f"{at}{section}"
        if not isinstance(entries, dict):
            raise ValueError(f"{path} must be an object")
        for key, value in entries.items():
            if key not in keys and not (
                variant and key in VARIANT_SECTION_KEYS.get(section, ())
            ):
                raise ValueError(f"unknown or wrong-section key '{path}.{key}'")
            if variant and key not in VARIANT_KEYS:
                raise ValueError(f"unsupported variant key '{path}.{key}'")
            if key in values:
                raise ValueError(f"{at}{key} is set both flat and in {path}")
            values[key] = value
    known = (
        VARIANT_KEYS
        if variant
        else (*LAB_ROOT_KEYS, *(key for keys in LAB_SECTIONS.values() for key in keys))
    )
    for key in values:
        if key not in known:
            raise ValueError(f"unknown key '{at}{key}'")
    return values


def flatten_lab(data: dict[str, Any]) -> dict[str, Any]:
    """Flatten authoring sections without defaults, merging, path expansion or variant application."""
    if not isinstance(data, dict):
        raise ValueError("a .superdex_lab holds a JSON object")
    values = _flatten_lab_sections(data, "", False)
    if "variants" in values:
        variants = values["variants"]
        if not isinstance(variants, dict):
            raise ValueError("variants must be an object")
        flattened = {}
        for name, entry in variants.items():
            if not isinstance(entry, dict):
                raise ValueError(f"variants.{name} must be an object")
            flattened[name] = _flatten_lab_sections(entry, f"variants.{name}.", True)
        values["variants"] = flattened
    return values


def read_lab_file(path: str) -> dict[str, Any]:
    """Read a single authored or legacy flat lab, without resolving paths or merging its base."""
    try:
        with open(path, encoding="utf-8") as f:
            return flatten_lab(json.load(f, object_pairs_hook=_unique_lab_keys))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _author_lab_sections(data: dict[str, Any], variant: bool) -> dict[str, Any]:
    values = dict(data)
    for section, keys in LAB_SECTIONS.items():
        owned = (*keys, *VARIANT_SECTION_KEYS.get(section, ())) if variant else keys
        entries = {key: values.pop(key) for key in owned if key in values}
        if entries:
            values[section] = entries
    return values


def author_lab(data: dict[str, Any]) -> dict[str, Any]:
    """Group a flat lab into typed authoring sections; native resolved dumps remain flat."""
    values = flatten_lab(data)
    if "variants" in values:
        values["variants"] = {
            name: _author_lab_sections(entry, True)
            for name, entry in values["variants"].items()
        }
    return _author_lab_sections(values, False)
