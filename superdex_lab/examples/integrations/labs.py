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

"""Public `.superdex_lab` path resolver for third-party RL integration examples.

Standard library only: no Torch, no RL libraries, and no internal assets.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

ASSET_ROOTS: tuple[str, ...] = (
    "assets",
    "arvr/projects/superdex/assets",
)

PUBLIC_LABS: dict[str, str] = {
    "g1_velocity_flat": "tasks/g1_velocity_flat/g1_velocity_flat.superdex_lab",
    "lift_fr3_2f85": "tasks/lift/lift_fr3_2f85.superdex_lab",
    "reach_fr3": "tasks/reach/reach_fr3.superdex_lab",
    "reach_fr3_2f85": "tasks/reach/reach_fr3_2f85.superdex_lab",
    "reach_fr3_wuji": "tasks/reach/reach_fr3_wuji.superdex_lab",
    "reach_tianji_wuji": "tasks/reach/reach_tianji_wuji.superdex_lab",
    "wuji_reorient": "tasks/wuji_reorient/wuji_reorient.superdex_lab",
    "wuji_walk": "tasks/wuji_walk/wuji_walk_im.superdex_lab",
    "yam_lift_cube": "tasks/yam_lift_cube/yam_lift_cube.superdex_lab",
}


def find_up(path: str) -> str:
    """Return ``path`` if it exists, else locate it under the nearest ancestor directory."""
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.abspath(path)
    directory = os.getcwd()
    while directory != os.path.dirname(directory):
        directory = os.path.dirname(directory)
        candidate = os.path.join(directory, path)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"no {path} here or in a parent directory")


def _resolve_asset_rel(rel: str) -> str:
    assets_env = os.environ.get("SUPERDEX_ASSETS_PATH")
    if assets_env:
        for base in (assets_env, os.path.join(assets_env, "assets")):
            candidate = os.path.join(base, rel)
            if os.path.exists(candidate):
                return os.path.abspath(candidate)
    tried: list[str] = []
    for root in ASSET_ROOTS:
        candidate = f"{root}/{rel}"
        tried.append(candidate)
        try:
            return find_up(candidate)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        f"no {rel} under SUPERDEX_ASSETS_PATH or {', '.join(tried)} here or in a parent directory"
    )


def lab_path(lab: str, names: Mapping[str, str] | None = None) -> str:
    """Resolve a public short name (e.g. ``reach_fr3_2f85``) or explicit ``.superdex_lab`` path."""
    if names is not None:
        if lab in names:
            return find_up(names[lab])
        return find_up(lab)
    if lab in PUBLIC_LABS:
        return _resolve_asset_rel(PUBLIC_LABS[lab])
    return find_up(lab)
