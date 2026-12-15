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

"""A render-only room around a recording, as superdex_replay_export draws it.

The scene table (superdex_web/replay/README.md, "Scenes") names the room a lab is drawn in and,
for a staged lab, where: the room floor, the room's origin and props such as a table, in the lab's
world turned Z up. The video draws the room's models and props as static Asset3D entities under
/world/render_scene.<name>/, and leaves out the recorded bodies the staging hides (a lab table a
prop replaces). Only staged labs get a room here: an unstaged lab's room stands on the replay's
ground, which only the exporter computes. Nothing is simulated or recorded: the .rrd is unchanged.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr  # @manual
from rrd_video.recording import read_chunks

SCENE_TABLE = Path("assets/prefabs/r3_lab_dressing/render_scenes.json")
# The table for labs that stay internal, read only when it is there and SCENE_TABLE does not stage
# the lab, as superdex_replay_export's kInternalSceneTable. Its paths are relative to it.
INTERNAL_SCENE_TABLE = Path("assets/tasks/internal/render_scenes.json")
ENTITY_ROOT = "/world/render_scene."
LAB_PROPERTY = "lab"
# The view's background around a room, which has no ceiling: its walls' dark grey.
ROOM_BACKGROUND = (38, 40, 44)
GRAVITY_PROPERTY = "scene.gravity"

# glTF is Y up; the room is placed Z up: a quarter turn about +X, as the replay viewers apply.
_Z_UP_FROM_GLTF = np.array([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])


@dataclass(frozen=True)
class Model:
    """One model file drawn at one or more poses in the recording's world."""

    file: str
    translations: list[list[float]]
    quaternions: list[list[float]]  # xyzw
    scales: list[list[float]]


@dataclass(frozen=True)
class Plan:
    """The room a recording is drawn in, or why none is."""

    name: str | None = None
    models: list[Model] = field(default_factory=list)
    hidden: list[str] = field(default_factory=list)  # entity paths the video leaves out
    note: str = ""


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def _qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    p = _qmul(_qmul(q, np.array([v[0], v[1], v[2], 0.0])), q * [-1, -1, -1, 1])
    return p[:3]


def up_axis(gravity: list[float] | None) -> np.ndarray:
    """The world axis against gravity (+Z, -Y, ...), as superdex_replay_export's UpAxis."""
    if gravity is None or math.hypot(*gravity) < 1e-6:
        return np.array([0.0, 0.0, 1.0])
    axis = int(np.argmax(np.abs(gravity)))
    up = np.zeros(3)
    up[axis] = -1.0 if gravity[axis] > 0 else 1.0
    return up


def rotation_to_z_up(up: np.ndarray) -> np.ndarray:
    """The rotation (xyzw) taking `up` to +Z, as superdex_replay_export's RotationToZUp."""
    if up[2] > 0:
        return np.array([0.0, 0.0, 0.0, 1.0])
    if up[2] < 0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    half = math.sqrt(0.5)
    return np.array([up[1] * half, -up[0] * half, 0.0, half])


def is_lab(lab: str, table_lab: str) -> bool:
    """The recording's lab path (from anywhere) is the table's path under assets/."""
    path = Path(lab).as_posix()
    while "/./" in path:
        path = path.replace("/./", "/")
    return bool(table_lab) and (path == table_lab or path.endswith("/" + table_lab))


def find_root(properties: dict[str, str], cwd: Path | None = None) -> Path:
    """The SuperDex folder whose assets/ holds the scene table: above the recorded lab file (as
    the recorder was given it, from `cwd` when relative), else the one this tool sits in
    (superdex_recorder/tools/rrd_video/..), which a packaged binary does not have."""
    lab = Path(properties.get(LAB_PROPERTY, ""))
    if lab.parts:
        start = lab if lab.is_absolute() else (cwd or Path.cwd()) / lab
        for folder in start.parents:
            if (folder / SCENE_TABLE).is_file():
                return folder
    return Path(__file__).resolve().parents[3]


def _entry(table: dict[str, Any], lab: str, scene: str) -> dict[str, Any] | None:
    """The table's entry staging `lab` in `scene` ("auto": any), or None."""
    return next(
        (
            e
            for e in table.get("labs", [])
            if lab
            and is_lab(lab, e.get("lab", ""))
            and scene in ("auto", e.get("scene"))
        ),
        None,
    )


def plan_for(
    properties: dict[str, str], entity_paths: list[str], root: Path, scene: str = "auto"
) -> Plan:
    """The room `scene` ("auto": the lab's, from the table; "none") for a recording."""
    if scene == "none":
        return Plan(note="scene none")
    table_path = root / SCENE_TABLE
    lab = properties.get(LAB_PROPERTY, "")
    if not table_path.is_file():
        return Plan(note=f"no scene table at {table_path}")

    table = json.loads(table_path.read_text())
    entry = _entry(table, lab, scene)
    internal_path = root / INTERNAL_SCENE_TABLE
    if entry is None and internal_path.is_file():
        internal = json.loads(internal_path.read_text())
        if (internal_entry := _entry(internal, lab, scene)) is not None:
            table_path, table, entry = internal_path, internal, internal_entry
    if entry is None:
        return Plan(note=f"lab {lab or '(none)'} is not in the scene table")
    name = entry["scene"]
    if entry.get("floorZ") is None or len(entry.get("roomOrigin", [])) != 2:
        return Plan(note=f"lab {lab} is not staged: its room needs the replay's ground")
    spec = next((s for s in table.get("scenes", []) if s.get("name") == name), None)
    if spec is None:
        return Plan(note=f"scene {name} is not in {table_path}")
    prefab_path = (table_path.parent / spec["prefab"]).resolve()
    prefab = json.loads(prefab_path.read_text())

    gravity = (
        json.loads(properties[GRAVITY_PROPERTY])
        if GRAVITY_PROPERTY in properties
        else None
    )
    world_from_stage = rotation_to_z_up(up_axis(gravity)) * [-1, -1, -1, 1]
    floor = float(entry["floorZ"]) + float(spec.get("floorAboveGround", 0.001))
    origin = np.array([entry["roomOrigin"][0], entry["roomOrigin"][1], floor])

    placed: dict[str, list[tuple[np.ndarray, np.ndarray, list[float]]]] = {}

    def place(file: Path, t: np.ndarray, q: list[float], scale: list[float]) -> None:
        tw = _qrot(world_from_stage, t)
        qw = _qmul(_qmul(world_from_stage, np.asarray(q, float)), _Z_UP_FROM_GLTF)
        placed.setdefault(str(file), []).append((tw, qw, scale))

    for prop in entry.get("props", []):
        s = float(prop.get("scale", 1.0))
        place(
            (table_path.parent / prop["model"]).resolve(),
            np.asarray(prop["translation"], float),
            prop["rotation"],
            [s, s, s],
        )
    for actor in prefab.get("actors", {}).get("articulated", []):
        links = actor.get("links", [])
        joints = actor.get("joints", [])
        if not (
            len(links) == 1
            and len(joints) == 1
            and joints[0].get("type") == "Hard"
            and links[0].get("colliderType") == "None"
            and links[0].get("renderModel")
        ):
            return Plan(
                note=f"scene {name}: {actor.get('name')} does not only draw: no room"
            )
        place(
            (prefab_path.parent / links[0]["renderModel"]).resolve(),
            origin + np.asarray(actor["translation"], float),
            actor["rotation"],
            list(links[0].get("renderModelScale") or [1.0, 1.0, 1.0]),
        )
    models = [
        Model(
            file=f,
            translations=[p[0].tolist() for p in poses],
            quaternions=[p[1].tolist() for p in poses],
            scales=[list(map(float, p[2])) for p in poses],
        )
        for f, poses in placed.items()
    ]
    prefixes = ["/world/" + h for h in entry.get("hide", []) if h]
    hidden = sorted(p for p in entity_paths if any(p.startswith(x) for x in prefixes))
    return Plan(
        name=name,
        models=models,
        hidden=hidden,
        note=f"scene {name}: {sum(len(m.translations) for m in models)} render-only models",
    )


def chunks(plan: Plan, application_id: str, work_dir: Path) -> list[Any]:
    """The plan's models as static chunks (Asset3D with InstancePoses3D), one entity per file."""
    if not plan.models:
        return []
    with tempfile.TemporaryDirectory(dir=work_dir) as scratch:
        path = Path(scratch) / "scene.rrd"
        rec = rr.RecordingStream(application_id, recording_id="render_scene")
        rec.save(path)
        for i, model in enumerate(plan.models):
            entity = f"{ENTITY_ROOT}{plan.name}/{i}_{Path(model.file).stem}"
            rec.log(entity, rr.Asset3D(path=model.file), static=True)
            rec.log(
                entity,
                rr.InstancePoses3D(
                    translations=model.translations,
                    quaternions=[rr.Quaternion(xyzw=q) for q in model.quaternions],
                    scales=model.scales,
                ),
                static=True,
            )
        rec.flush()
        rec.disconnect()
        return read_chunks(path)
