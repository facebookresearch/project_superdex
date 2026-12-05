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

"""Turns a superdex_clip recording into a single-file meshcat clip.

    make_clip REC_DIR OUT.html --viewer VIEWER.html --title TITLE [--checkpoint TEXT]
        [--bot [NAME=]BOT.superdex_bot]... [--collision] [--ghost REGEX | --no-ghost] [--robot-camera] [--note NOTE.html]
        [--color REGEX=#RRGGBB]...

VIEWER.html is any clip this tool made (or a meshcat dist/index.html export): the page reuses its
viewer bundle. Each marker is a green ball; the note is computed from the recording. Every actor
whose render model superdex_clip recorded (meta.json's "renderModel": robot links, task objects and
scene props alike) is drawn with it (one object per material, in its base color; see visual.py)
instead of its collision surface; --collision draws collision surfaces instead. --bot draws a
bot's links with that bot file's models (for recordings made before the render models were
recorded); NAME=BOT applies BOT's models to the scene bot NAME's links alone, for scenes of several
robots. The credit line names the actors left with a collision surface. Of those, the ones drawn as
task objects (not a table, scene prop or hand link) are drawn in one neutral light grey, matte, and
not by name (a cube is not red; see with_neutral_objects); --color still sets an actor's color, and
--collision keeps the colors by name. OUT.json gets the clip's facts.

A recording with the markers' full poses (superdex_clip's marker_poses.bin) draws each marker as a
small ball with its axes (x red, y green, z blue), and the tracked object (the actors the first
tracked pose names, e.g. "cube") a second time, transparent, at the first marker's pose: the goal
ghost (see default_ghost; --no-ghost leaves it out). A goal on the object itself (orientation only)
puts the ghost and the goal's axes beside the object instead, as cube2x2's clipkit does (see
offset_goal). With a ghost the camera frames the object, its ghost and the markers (object_camera;
--robot-camera frames the robot as without one). --ghost REGEX ghosts the actors whose names
match REGEX instead (e.g. an end effector's links): each ghost keeps its actor's pose relative to
the first tracked pose, so the copy shows where the tracked frame (e.g. the TCP) should be. --note
replaces the computed note with an HTML file's.
"""

import argparse
import base64
import gzip
import html
import json
import re
import uuid
from pathlib import Path

import numpy as np

from . import meshcat_page, visual


def viewer_js(source: Path) -> str:
    text = source.read_text(encoding="utf-8")
    match = re.search(r'id="viewer-js">([^<]+)<', text)
    if match:
        return gzip.decompress(base64.b64decode(match.group(1))).decode()
    return meshcat_page.viewer_js(text)


def rotation(q: np.ndarray) -> np.ndarray:
    return meshcat_page._rotation(np.concatenate([[0.0, 0.0, 0.0], q]))


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton products of [..., (x, y, z, w)] quaternions."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        -1,
    )


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    zero = np.zeros(v.shape[:-1] + (1,), v.dtype)
    conj = q * np.array([-1, -1, -1, 1], q.dtype)
    return quat_multiply(quat_multiply(q, np.concatenate([v, zero], -1)), conj)[..., :3]


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Poses a * b, each [..., 7] (x y z qx qy qz qw)."""
    return np.concatenate(
        [
            a[..., :3] + quat_rotate(a[..., 3:], b[..., :3]),
            quat_multiply(a[..., 3:], b[..., 3:]),
        ],
        -1,
    )


def inverse(a: np.ndarray) -> np.ndarray:
    conj = a[..., 3:] * np.array([-1, -1, -1, 1], a.dtype)
    return np.concatenate([-quat_rotate(conj, a[..., :3]), conj], -1)


def with_ghosts(
    arrays: dict,
    meta: dict,
    pattern: str,
    goal: np.ndarray | None = None,
    opacity_value: float = 0.3,
) -> tuple[dict, dict]:
    """The recording with a transparent copy of each actor matching `pattern`, carried with the
    first tracked pose onto `goal` (default: the first marker's poses)."""
    if goal is None:
        goal = meta["marker_poses"][:, 0]
    tracked = meta["tracked_poses"][:, 0]
    carry = compose(goal, inverse(tracked))
    out, names = dict(arrays), list(meta["actors"])
    opacity = dict(meta.get("opacity", {}))
    colors = dict(meta.get("colors", {}))
    matte = list(meta.get("matte", []))
    for i, name in enumerate(meta["actors"]):
        if not re.search(pattern, name):
            continue
        j = len(names)
        ghost = f"ghost/{name}"
        names.append(ghost)
        out[f"a{j}_positions"] = arrays[f"a{i}_positions"]
        out[f"a{j}_triangles"] = arrays[f"a{i}_triangles"]
        out[f"a{j}_poses"] = compose(carry, arrays[f"a{i}_poses"]).astype(np.float32)
        opacity[ghost] = opacity_value
        if name in colors:
            colors[ghost] = colors[name]
        if name in matte:
            matte.append(ghost)
    return out, {
        **meta,
        "actors": names,
        "opacity": opacity,
        "colors": colors,
        "matte": matte,
    }


def load(rec: Path) -> tuple[dict, dict]:
    meta = json.loads((rec / "meta.json").read_text(encoding="utf-8"))
    names = [a["name"] for a in meta["actors"]]
    frames = int(meta["frames"])
    poses = np.fromfile(rec / "poses.bin", np.float32).reshape(frames, len(names), 7)
    markers = np.fromfile(rec / "markers.bin", np.float32).reshape(
        frames, len(meta["markers"]), 3
    )
    arrays = {}
    for i in range(len(names)):
        raw = (rec / f"mesh_{i}.bin").read_bytes()
        nodes, _ = np.frombuffer(raw[:8], np.int32)
        positions = np.frombuffer(raw[8 : 8 + nodes * 12], np.float32).reshape(-1, 3)
        triangles = np.frombuffer(raw[8 + nodes * 12 :], np.int32).reshape(-1, 3)
        arrays[f"a{i}_positions"] = positions
        arrays[f"a{i}_triangles"] = triangles.astype(np.uint32)
        arrays[f"a{i}_poses"] = poses[:, i]
    identity = np.tile(np.array([0, 0, 0, 1], np.float32), (frames, 1))
    extra = {}
    kind = "reach"
    if (rec / "marker_poses.bin").exists():
        kind = "goal_pose"
        extra["marker_poses"] = np.fromfile(
            rec / "marker_poses.bin", np.float32
        ).reshape(frames, len(meta["markers"]), 7)
        extra["tracked_poses"] = np.fromfile(
            rec / "tracked_poses.bin", np.float32
        ).reshape(frames, len(meta["tracked"]), 7)
    for m in range(markers.shape[1]):
        arrays[f"marker_m{m}"] = (
            extra["marker_poses"][:, m]
            if extra
            else np.concatenate([markers[:, m], identity], axis=1)
        )
    fps = float(meta.get("fps", float(meta["controlHz"]) / float(meta["stride"])))
    models = [visual.recorded(a) for a in meta["actors"]]
    return arrays, {
        **meta,
        **extra,
        "fps": fps,
        "actors": names,
        "kind": kind,
        "recorded_models": models,
    }


def with_visuals(
    arrays: dict, meta: dict, bots: list[str], recorded: bool
) -> tuple[dict, dict]:
    """The recording with each actor that has a render model drawn as its materials' parts, each a
    pseudo-actor on the actor's poses: a --bot's model for that bot's links, else (with `recorded`)
    the model superdex_clip recorded for the actor. meta["collision"] names the actors left with
    their collision surface. An actor recorded only for its render model (an empty mesh) is left out
    when it gets no model."""
    models = {}
    for bot in bots:
        owner, _, path = bot.rpartition("=")
        models[owner] = visual.links(path)
    out = {k: v for k, v in arrays.items() if k.startswith("marker_")}
    names, colors, collision = [], {}, []
    for i, name in enumerate(meta["actors"]):
        owner, _, link = name.rpartition("/")
        model = models.get(owner, models.get("", {})).get(link)
        if model is None and recorded:
            model = meta["recorded_models"][i]
        pieces = visual.parts(model) if model else []
        if not pieces and not len(arrays[f"a{i}_positions"]):
            continue
        if not pieces:
            collision.append(name)
            pieces = [(arrays[f"a{i}_positions"], arrays[f"a{i}_triangles"], None)]
        for k, (positions, triangles, rgb) in enumerate(pieces):
            j = len(names)
            part = name if rgb is None else f"{name}#m{k}"
            if rgb is not None:
                colors[part] = visual.srgb_hex(rgb)
            names.append(part)
            out[f"a{j}_positions"] = np.asarray(positions, np.float32)
            out[f"a{j}_triangles"] = np.asarray(triangles, np.uint32)
            out[f"a{j}_poses"] = arrays[f"a{i}_poses"]
    return out, {**meta, "actors": names, "colors": colors, "collision": collision}


def without_empty(arrays: dict, meta: dict) -> tuple[dict, dict]:
    """The recording without the actors whose mesh is empty (recorded only for a render model)."""
    out = {k: v for k, v in arrays.items() if not re.match(r"a\d+_", k)}
    names = []
    for i, name in enumerate(meta["actors"]):
        if not len(arrays[f"a{i}_positions"]):
            continue
        j = len(names)
        names.append(name)
        for key in ("positions", "triangles", "poses"):
            out[f"a{j}_{key}"] = arrays[f"a{i}_{key}"]
    return out, {**meta, "actors": names}


NEUTRAL_OBJECT = 0xD5D9DF  # light grey, meshcat_page.actor_color's default


def with_neutral_objects(meta: dict) -> dict:
    """The recording with each actor left with its collision surface (meta["collision"]) that
    meshcat_page.actor_color draws as a task object (a cube's red, or its default grey; not a table,
    scene prop or hand link) in NEUTRAL_OBJECT, matte (meta["matte"]), unless meta["colors"] has
    a color for it."""
    colors, matte = dict(meta.get("colors", {})), list(meta.get("matte", []))
    for name in meta["collision"]:
        if name in colors or meshcat_page.actor_color(name) not in (
            0xD1453B,
            NEUTRAL_OBJECT,
        ):
            continue
        colors[name] = NEUTRAL_OBJECT
        matte.append(name)
    return {**meta, "colors": colors, "matte": matte}


def default_ghost(meta: dict) -> str | None:
    """The actors drawn again, transparent, at the goal when no --ghost is given: the tracked object's
    (the actors named by the first tracked pose, or under it), for a goal_pose recording whose
    first marker is not that object itself. None when no actor fits (e.g. a tracked TCP)."""
    if meta["kind"] != "goal_pose" or not meta["tracked"] or not meta["markers"]:
        return None
    if meta["markers"][0] == meta["tracked"][0]:
        return None
    pattern = rf"^{re.escape(meta['tracked'][0])}(/|#|$)"
    return pattern if any(re.search(pattern, n) for n in meta["actors"]) else None


GOAL_OFFSET = 0.11  # m: clipkit's (cube2x2) goal-cube height above the cube's start
GHOST_OPACITY = 0.3


def offset_goal(arrays: dict, meta: dict, pattern: str) -> np.ndarray | None:
    """Where the default ghost goes when the goal sits on the object (an orientation-only goal, whose
    position follows the object's on at least 75% of the frames, so a ghost at the goal itself would
    hide inside the object): the goal's orientation, held
    at the object's start moved GOAL_OFFSET m (more for an object over 8 cm, to keep a 3 cm gap) against
    gravity, as clipkit draws a reorientation goal; below instead when the robot is above the object
    (a palm-down hand). None when the goal is away from the object (the ghost goes at the goal)."""
    goal, tracked = meta["marker_poses"][:, 0], meta["tracked_poses"][:, 0]
    ghosted = [i for i, n in enumerate(meta["actors"]) if re.search(pattern, n)]
    points = np.concatenate([arrays[f"a{i}_positions"] for i in ghosted])
    size = float(np.ptp(points, axis=0).max())
    # An orientation goal follows the object nearly all the time; a pose goal has a place of its
    # own, even one the object reaches and holds for part of the clip.
    on_object = np.linalg.norm(goal[:, :3] - tracked[:, :3], axis=1) <= 0.1 * size
    if np.mean(on_object) < 0.75:
        return None
    up = -np.asarray(meta["gravity"], np.float64)
    up /= np.linalg.norm(up)
    start = tracked[0, :3].astype(np.float64)
    near = []
    for i, name in enumerate(meta["actors"]):
        if i in ghosted or name.startswith("scene/") or name.startswith("ghost/"):
            continue
        pose = arrays[f"a{i}_poses"][0]
        world = arrays[f"a{i}_positions"] @ rotation(pose[3:]).T + pose[:3]
        near.append(world[np.linalg.norm(world - start, axis=1) < 0.15])
    near = np.concatenate(near) if near else np.empty((0, 3))
    if len(near) and float((near.mean(0) - start) @ up) > 0:
        up = -up
    out = goal.copy()
    out[:, :3] = (start + max(GOAL_OFFSET, size + 0.03) * up).astype(np.float32)
    return out


def object_camera(arrays: dict, meta: dict, pattern: str) -> list:
    """Frames the ghosted object and its ghost at the first frame and the markers over the clip,
    padded by 12% of the largest extent, as clipkit frames a cube and its goal: on an arm lab the
    object fills the frame instead of the whole robot."""
    points = [v[:, :3] for k, v in arrays.items() if k.startswith("marker_")]
    for i, name in enumerate(meta["actors"]):
        if re.search(pattern, name.removeprefix("ghost/")):
            pose = arrays[f"a{i}_poses"][0]
            points.append(arrays[f"a{i}_positions"] @ rotation(pose[3:]).T + pose[:3])
    stacked = np.concatenate(points)
    low, high = stacked.min(0), stacked.max(0)
    pad = 0.12 * float((high - low).max())
    low, high = low - pad, high + pad
    corners = np.array(
        [[(low, high)[(k >> a) & 1][a] for a in range(3)] for k in range(8)]
    )
    return meshcat_page._camera(corners, meta)


def collision_note(collision: list[str]) -> str:
    """The actors drawn with their collision surface, by top-level name (a link count for a bot)."""
    groups: dict[str, int] = {}
    for name in collision:
        top = name.split("/", 1)[0]
        groups[top] = groups.get(top, 0) + 1
    return ", ".join(
        top if n == 1 else f"{top} ({n} links)" for top, n in sorted(groups.items())
    )


def with_pose_visuals(
    rec: Path, arrays: dict, meta: dict, bot: str
) -> tuple[dict, dict]:
    """The recording plus each `--pose` link of BOT's that has a render model (a link with no
    collision surface, such as a humanoid's body links, is not among the recorded actors), its
    materials' parts as pseudo-actors on the link's recorded world poses."""
    frames = int(meta["frames"])
    names = meta.get("extraPoses", [])
    extra = np.fromfile(rec / "extra_poses.bin", np.float32).reshape(
        frames, len(names), 7
    )
    models = visual.links(bot)
    out, actors, colors = (
        dict(arrays),
        list(meta["actors"]),
        dict(meta.get("colors", {})),
    )
    drawn = 0
    for p, name in enumerate(names):
        model = models.get(name)
        if model is None:
            continue
        drawn += 1
        for k, (positions, triangles, rgb) in enumerate(visual.parts(model)):
            j = len(actors)
            part = f"visual/{name}#m{k}"
            actors.append(part)
            colors[part] = visual.srgb_hex(rgb)
            out[f"a{j}_positions"] = np.asarray(positions, np.float32)
            out[f"a{j}_triangles"] = np.asarray(triangles, np.uint32)
            out[f"a{j}_poses"] = extra[:, p]
    if drawn == 0:
        raise SystemExit(
            f"--pose-visuals: no recorded --pose names a link of {bot} with a model"
        )
    return out, {**meta, "actors": actors, "colors": colors, "pose_visuals": drawn}


def wuji_layer(rec: Path, arrays: dict, meta: dict, offset: float) -> np.ndarray:
    """The Wuji reorientation layer, as the Python reorient clips drew it: the cube with one color
    per face (+X red, -X cyan, +Y green, -Y magenta, +Z blue, -Z yellow) and a translucent goal
    cube (0.8x, the same face colors) at the goal orientation, held `offset` m from the cube's
    start against gravity. Needs a recording made with `--pose cube --pose goal.pose --scalar
    goal.in_success_window`. Returns the per-frame success window (1 while a reached goal is held
    before the next goal is drawn)."""
    frames = int(meta["frames"])
    names, scalars = meta["extraPoses"], meta["scalars"]
    extra = np.fromfile(rec / "extra_poses.bin", np.float32).reshape(
        frames, len(names), 7
    )
    values = np.fromfile(rec / "scalars.bin", np.float32).reshape(frames, len(scalars))
    cube = extra[:, names.index("cube")]
    goal = extra[:, names.index("goal.pose")].copy()
    up = -np.asarray(meta["gravity"], np.float64)
    up /= np.linalg.norm(up)
    goal[:, :3] = (cube[0, :3] + offset * up).astype(np.float32)
    for key in [k for k in arrays if k.startswith("marker_")]:
        del arrays[key]
    arrays["marker_cube_faces"] = cube
    arrays["marker_goal_cube"] = goal
    index = next(
        i
        for i, a in enumerate(meta["actors"])
        if a.split("#")[0].lower().startswith("cube")
    )
    meta["cube_size"] = float(np.ptp(arrays[f"a{index}_positions"], axis=0).max())
    meta["goal_cube_scale"], meta["goal_cube_opacity"] = 0.8, 0.45
    return values[:, scalars.index("goal.in_success_window")]


def pulse(cmds: list, window: np.ndarray) -> None:
    """Grows the goal cube 15% while a reached goal is held, so a reached goal reads at a glance."""
    scale = np.where(window[:, None] > 0.5, 1.15, 1.0).astype(np.float32).repeat(3, 1)
    for cmd in cmds:
        for anim in cmd.get("animations", []):
            if anim["path"].endswith("/goal_cube"):
                times = np.arange(len(window), dtype=np.float32)
                anim["clip"]["tracks"].append(
                    {
                        "name": ".scale",
                        "type": "vector3",
                        "times": meshcat_page.f32(times),
                        "values": meshcat_page.f32(scale.ravel()),
                    }
                )


def note(meta: dict, checkpoint: str) -> str:
    eps = meta["episodes"]
    dt = 1.0 / float(meta["controlHz"])
    within = f"{100 * meta['within']:g} cm"
    failures = sum(bool(e["failure"]) for e in eps)
    largest = "largest " if len(meta["tracked"]) > 1 else ""
    run = (
        f"<p>{html.escape(checkpoint)}, deterministic · {meta['variant']} variant, seed "
        f"{int(meta['seed'])}, episodes 0–{len(eps) - 1}</p>"
    )
    balls = (
        "<p>Green balls: "
        + ", ".join(html.escape(m) for m in meta["markers"])
        + ".</p>"
        if meta["markers"]
        else ""
    )
    failed = f' · <span class="bad">{failures} failed</span>' if failures else ""
    if not meta["tracked"]:
        return (
            run
            + f"<p>No tracked pose recorded, so no distance to a goal{failed}.</p>"
            + balls
        )
    reached = sum(e["firstWithinStep"] >= 0 for e in eps)
    errors = ", ".join(f"{1000 * e['finalError']:.1f}" for e in eps)
    first = ", ".join(
        f"{dt * e['firstWithinStep']:.2f}" if e["firstWithinStep"] >= 0 else "-"
        for e in eps
    )
    pairs = ", ".join(
        f"{html.escape(t)} to {html.escape(m)}"
        for t, m in zip(meta["tracked"], meta["markers"])
    )
    return (
        run + f'<p><span class="ok">{reached}/{len(eps)} within {within}</span> '
        f"({pairs}) · "
        f"first within {within} at {first} s · {largest}final distance {errors} mm"
        + failed
        + "</p>"
        + balls
    )


def camera(arrays: dict, meta: dict) -> list:
    """Frames the robot, the markers and the part of the table they use (the page's own camera
    frames the robot alone, and a table's few surface points fall to its percentiles)."""
    marks = [v[:, :3] for k, v in arrays.items() if k.startswith("marker_")]
    robot, extents = [], list(marks)
    for i, name in enumerate(meta["actors"]):
        if "floor" in name or "ground" in name:
            continue
        pose = arrays[f"a{i}_poses"][0]
        world = arrays[f"a{i}_positions"] @ rotation(pose[3:]).T + pose[:3]
        if "table" in name:
            # Its top only: the block below the tabletop would push the camera away.
            world = world[world[:, 2] >= world[:, 2].max() - 0.1]
        (extents if "table" in name else robot).append(world)
    trimmed = np.percentile(np.concatenate(robot), [1, 99], axis=0)
    markers = np.concatenate(marks) if marks else trimmed
    near_low = np.minimum(trimmed[0], markers.min(0))[:2] - 0.1
    near_high = np.maximum(trimmed[1], markers.max(0))[:2] + 0.1
    extents = [np.clip(e, [*near_low, -np.inf], [*near_high, np.inf]) for e in extents]
    extents.append(trimmed)
    stacked = np.concatenate(extents)
    low, high = stacked.min(0), stacked.max(0)
    corners = np.array(
        [[(low, high)[(k >> a) & 1][a] for a in range(3)] for k in range(8)]
    )
    return meshcat_page._camera(corners, meta)


def _yaw_quat(yaw: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2), np.cos(yaw / 2)], -1
    )


def _arrow_track(
    path: str, origin: np.ndarray, quat: np.ndarray, scale: np.ndarray, fps: float
) -> dict:
    anim = meshcat_page.track(path, np.concatenate([origin, quat], 1), fps)
    anim["clip"]["tracks"].append(
        {
            "name": ".scale",
            "type": "vector3",
            "times": meshcat_page.f32(np.arange(len(scale), dtype=np.float32)),
            "values": meshcat_page.f32(scale.astype(np.float32).ravel()),
        }
    )
    return anim


def _grid(low: np.ndarray, high: np.ndarray, spacing: float) -> dict:
    """A ground grid of lines `spacing` m apart over [low, high] (x, y), as a three.js
    LineSegments object."""
    xs = np.arange(np.floor(low[0] / spacing), np.ceil(high[0] / spacing) + 1) * spacing
    ys = np.arange(np.floor(low[1] / spacing), np.ceil(high[1] / spacing) + 1) * spacing
    segments = [[x, ys[0], 0.002, x, ys[-1], 0.002] for x in xs]
    segments += [[xs[0], y, 0.002, xs[-1], y, 0.002] for y in ys]
    geometry, material = str(uuid.uuid4()), str(uuid.uuid4())
    return {
        "metadata": {"type": "Object", "version": 4.5},
        "geometries": [
            {
                "uuid": geometry,
                "type": "BufferGeometry",
                "data": {
                    "attributes": {
                        "position": {
                            "itemSize": 3,
                            "type": "Float32Array",
                            "array": meshcat_page.f32(np.asarray(segments).ravel()),
                            "normalized": False,
                        }
                    }
                },
            }
        ],
        "materials": [
            {"uuid": material, "type": "LineBasicMaterial", "color": 0x8C96A3}
        ],
        "object": {
            "uuid": str(uuid.uuid4()),
            "type": "LineSegments",
            "geometry": geometry,
            "material": material,
        },
    }


def locomotion_layer(
    rec: Path, arrays: dict, meta: dict, cmds: list, base: str, speed: float
) -> list:
    """A walking robot's layer: the camera follows the base (the world moves under a fixed camera,
    in x and y), a ground grid every 0.5 m, and arrows above the base for the commanded base
    velocity (blue: x, y in the base's heading; purple, vertical: yaw rate) and the measured one
    (orange; light orange for the yaw rate, both from the base's recorded poses). The commands are
    the recording's `--scalar <command>[0..2]` (vx, vy, wz in base axes): the first output recorded
    as [0], [1] and [2] that is not a contact's `found`, in any order among the other scalars. With
    `--pose` foot sites (names ending in `_foot`) and `--scalar <contact>.found[i]`, a green disc
    under each foot marks its ground contact. Animations play at `speed` x real time."""
    fps = float(meta["fps"])
    index = next(i for i, name in enumerate(meta["actors"]) if base in name)
    poses = arrays[f"a{index}_poses"].astype(np.float64)
    frames = len(poses)
    names = meta.get("scalars", [])
    values = np.fromfile(rec / "scalars.bin", np.float32).reshape(frames, len(names))
    outputs = dict.fromkeys(n.rsplit("[", 1)[0] for n in names if n.endswith("]"))
    command_names = next(
        (
            [f"{output}[{i}]" for i in range(3)]
            for output in outputs
            if not output.endswith(".found")
            and all(f"{output}[{i}]" in names for i in range(3))
        ),
        None,
    )
    if command_names is None:
        raise ValueError(
            f"--locomotion needs the recording's --scalar <command>[0..2]; scalars: {names}"
        )
    command = np.stack([values[:, names.index(n)] for n in command_names], 1)
    q = poses[:, 3:7]
    forward = quat_rotate(q, np.tile([1.0, 0.0, 0.0], (frames, 1)))
    yaw = np.arctan2(forward[:, 1], forward[:, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    cmd_world = np.stack(
        [c * command[:, 0] - s * command[:, 1], s * command[:, 0] + c * command[:, 1]],
        1,
    )
    kernel = np.ones(5) / 5.0
    velocity = np.gradient(poses[:, :2], axis=0) * fps
    velocity = np.stack(
        [np.convolve(velocity[:, k], kernel, "same") for k in range(2)], 1
    )
    yaw_rate = np.convolve(np.gradient(np.unwrap(yaw)) * fps, kernel, "same")
    origin = poses[:, :3] + np.array([0.0, 0.0, 0.55])
    out = []
    shaft_p, shaft_t = meshcat_page.box((0.5, 0.012, 0.012))
    shaft_p[:, 0] += 0.5
    post_p, post_t = meshcat_page.box((0.012, 0.012, 0.5))
    post_p[:, 2] += 0.5
    scale = 0.6  # m of arrow per m/s or rad/s
    for name, vec, color, lift in (
        ("cmd_vel", cmd_world, 0x2F6FED, 0.0),
        ("act_vel", velocity, 0xF08C2E, 0.04),
    ):
        length = np.maximum(np.linalg.norm(vec, axis=1) * scale, 1e-3)
        quat = _yaw_quat(np.arctan2(vec[:, 1], vec[:, 0]))
        path = f"/meshcat/world/{name}"
        o = origin + np.array([0.0, 0.0, lift])
        out.append(
            {"type": "set_object", "path": path,
             "object": meshcat_page.mesh_object(shaft_p, shaft_t, color)}
        )  # fmt: skip
        sc = np.stack([length, np.ones(frames), np.ones(frames)], 1)
        cmds_anim = _arrow_track(path, o, quat, sc, fps * speed)
        out.append(("anim", cmds_anim))
        tip_p, tip_t = meshcat_page.sphere(0.035)
        tip = o.copy()
        tip[:, :2] += np.stack([np.cos(np.arctan2(vec[:, 1], vec[:, 0])),
                                np.sin(np.arctan2(vec[:, 1], vec[:, 0]))], 1) * length[:, None]  # fmt: skip
        out.append(
            {"type": "set_object", "path": f"{path}_tip",
             "object": meshcat_page.mesh_object(tip_p, tip_t, color)}
        )  # fmt: skip
        identity = np.tile([0.0, 0.0, 0.0, 1.0], (frames, 1))
        out.append(
            (
                "anim",
                meshcat_page.track(
                    f"{path}_tip", np.concatenate([tip, identity], 1), fps * speed
                ),
            )
        )
    for name, rate, color, dx in (
        ("cmd_yaw", command[:, 2], 0x8250DF, -0.06),
        ("act_yaw", yaw_rate, 0xF5B971, 0.06),
    ):
        path = f"/meshcat/world/{name}"
        out.append(
            {"type": "set_object", "path": path,
             "object": meshcat_page.mesh_object(post_p, post_t, color)}
        )  # fmt: skip
        o = origin + np.stack(
            [dx * np.ones(frames), np.zeros(frames), np.zeros(frames)], 1
        )
        height = np.where(np.abs(rate) * scale < 1e-3, 1e-3, rate * scale)
        sc = np.stack([np.ones(frames), np.ones(frames), height], 1)
        out.append(
            (
                "anim",
                _arrow_track(
                    path, o, np.tile([0.0, 0.0, 0.0, 1.0], (frames, 1)), sc, fps * speed
                ),
            )
        )
    # Contact dots: a disc on the ground under each foot site while its contact is found, from
    # the recording's `--pose <site>` and `--scalar <contact>.found[i]` (e.g. foot_contact's).
    found = [n for n in names if n.endswith("]") and ".found[" in n]
    sites = [n for n in meta.get("extraPoses", []) if n.endswith("_foot")]
    if found and len(sites) == len(found):
        extra = np.fromfile(rec / "extra_poses.bin", np.float32).reshape(
            frames, len(meta["extraPoses"]), 7
        )
        disc_p, disc_t = meshcat_page.box((0.11, 0.05, 0.002))
        for k, (site, flag) in enumerate(zip(sorted(sites), sorted(found))):
            path = f"/meshcat/world/contact{k}"
            out.append(
                {"type": "set_object", "path": path,
                 "object": meshcat_page.mesh_object(disc_p, disc_t, 0x1A7F37, 0.8)}
            )  # fmt: skip
            pose = extra[:, meta["extraPoses"].index(site)].astype(np.float64)
            at = pose[:, :3].copy()
            at[:, 2] = 0.003
            fwd = quat_rotate(pose[:, 3:7], np.tile([1.0, 0.0, 0.0], (frames, 1)))
            quat = _yaw_quat(np.arctan2(fwd[:, 1], fwd[:, 0]))
            on = values[:, names.index(flag)] > 0.5
            sc = np.where(on[:, None], 1.0, 1e-3) * np.ones((frames, 3))
            out.append(("anim", _arrow_track(path, at, quat, sc, fps * speed)))
    # Follow: the world moves by -(base x, y) under the fixed camera; the grid moves with it.
    low, high = poses[:, :2].min(0) - 4.0, poses[:, :2].max(0) + 4.0
    out.append(
        {
            "type": "set_object",
            "path": "/meshcat/world/grid",
            "object": _grid(low, high, 0.5),
        }
    )
    follow = np.concatenate(
        [
            -poses[:, :2],
            np.zeros((frames, 1)),
            np.tile([0.0, 0.0, 0.0, 1.0], (frames, 1)),
        ],
        1,
    )
    out.append(("anim", meshcat_page.track("/meshcat/world", follow, fps * speed)))
    # Every other animation plays at `speed`; the layer's join them.
    commands = [c for c in out if not isinstance(c, tuple)]
    extra = [a for kind, a in (c for c in out if isinstance(c, tuple))]
    for cmd in cmds:
        for anim in cmd.get("animations", []):
            anim["clip"]["fps"] = fps * speed
        if cmd.get("type") == "set_animation":
            cmd["animations"].extend(extra)
    # Camera: a fixed view of the origin, where the base stays.
    center = np.array([0.0, 0.0, 0.75])
    corners = np.array([center + 0.6 * np.array(d) for d in
                        [(-1, -1, -0.7), (1, 1, 0.7), (-1, 1, 0.7), (1, -1, -0.7)]])  # fmt: skip
    return commands, meshcat_page._camera(corners, meta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("rec", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--viewer", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--checkpoint", default="policy")
    parser.add_argument("--bot", action="append", default=[])
    parser.add_argument("--view", type=float, nargs=3, default=[0.45, -1.0, 0.5])
    parser.add_argument(
        "--focus",
        default=None,
        metavar="ACTOR",
        help="frame a cube of --focus-size m around the first actor whose name contains ACTOR "
        "(its first-frame position, raised by --focus-up m) instead of the robot",
    )
    parser.add_argument("--focus-size", type=float, default=0.3)
    parser.add_argument("--focus-up", type=float, default=0.05)
    parser.add_argument(
        "--wuji-goal",
        type=float,
        default=None,
        metavar="OFFSET",
        help="draw the Wuji reorientation layer, the goal cube OFFSET m above the cube's start",
    )
    parser.add_argument(
        "--ghost",
        help="draw the actors matching this regex again, transparent, at the first marker "
        "(default: the tracked object's actors, see default_ghost)",
    )
    parser.add_argument(
        "--no-ghost", action="store_true", help="draw no goal ghost by default"
    )
    parser.add_argument(
        "--robot-camera",
        action="store_true",
        help="frame the robot and the markers even when a ghost is drawn (default: the ghosted "
        "object, its ghost and the markers, see object_camera)",
    )
    parser.add_argument(
        "--collision",
        action="store_true",
        help="draw the actors without a --bot model with their collision surfaces, ignoring "
        "the render models superdex_clip recorded",
    )
    parser.add_argument("--note", type=Path)
    parser.add_argument(
        "--color",
        action="append",
        default=[],
        metavar="REGEX=#RRGGBB",
        help="draw the actors whose names match REGEX in this color (repeatable), e.g. a task object's real color",
    )
    parser.add_argument(
        "--locomotion",
        metavar="BASE",
        help="a walking robot's layer (see locomotion_layer) on the first actor whose name "
        "contains BASE (e.g. /pelvis): base-following camera, ground grid, velocity arrows",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0, help="playback speed (0.5: half)"
    )
    parser.add_argument(
        "--pose-visuals",
        metavar="BOT",
        help="draw BOT's render models on the recording's --pose links (links without a "
        "collision surface); fails when none matches",
    )
    args = parser.parse_args()
    arrays, meta = load(args.rec)
    recorded = not args.collision and any(meta["recorded_models"])
    if args.bot or recorded:
        arrays, meta = with_visuals(arrays, meta, args.bot, recorded)
    else:
        arrays, meta = without_empty(arrays, meta)
        meta["collision"] = list(meta["actors"])
    if not args.collision:
        meta = with_neutral_objects(meta)
    if args.pose_visuals:
        arrays, meta = with_pose_visuals(args.rec, arrays, meta, args.pose_visuals)
    window = (
        None
        if args.wuji_goal is None
        else wuji_layer(args.rec, arrays, meta, args.wuji_goal)
    )
    ghost, ghost_offset = args.ghost, None
    if ghost is None and not args.no_ghost and window is None:
        ghost = default_ghost(meta)
    if ghost:
        if meta["kind"] != "goal_pose" or 0 in (
            meta["marker_poses"].shape[1],
            meta["tracked_poses"].shape[1],
        ):
            parser.error(
                "--ghost needs a goal_pose recording with a marker and a tracked actor"
            )
        moved = None
        if args.ghost is None:
            moved = offset_goal(arrays, meta, ghost)
            if moved is not None:
                arrays["marker_m0"] = moved  # the goal's axes go with the ghost
        arrays, meta = with_ghosts(arrays, meta, ghost, moved, GHOST_OPACITY)
        ghost_offset = (
            None
            if moved is None
            else [float(v) for v in moved[0, :3] - meta["tracked_poses"][0, 0, :3]]
        )
    for spec in args.color:
        pattern, _, hex_color = spec.rpartition("=")
        if not pattern or not re.fullmatch(r"#[0-9a-fA-F]{6}", hex_color):
            parser.error(f"--color takes REGEX=#RRGGBB, got {spec!r}")
        colors = dict(meta.get("colors", {}))
        for name in meta["actors"]:
            if re.search(pattern, name):
                colors[name] = int(hex_color[1:], 16)
        meta["colors"] = colors
    meta["view_direction"] = args.view
    cmds = meshcat_page.commands(arrays, meta)
    assert cmds[-2]["type"] == "set_target"
    if args.focus:
        index = next(i for i, name in enumerate(meta["actors"]) if args.focus in name)
        center = arrays[f"a{index}_poses"][0][:3] + np.array([0.0, 0.0, args.focus_up])
        half = 0.5 * args.focus_size
        corners = np.array(
            [
                [center[a] + (-half, half)[(k >> a) & 1] for a in range(3)]
                for k in range(8)
            ]
        )
        cmds = cmds[:-2] + meshcat_page._camera(corners, meta)
    elif ghost and not args.robot_camera and not args.locomotion:
        cmds = cmds[:-2] + object_camera(arrays, meta, ghost)
    elif not args.locomotion:
        cmds = cmds[:-2] + camera(arrays, meta)
    if window is not None:
        pulse(cmds, window)
    if args.locomotion:
        layer, view = locomotion_layer(
            args.rec, arrays, meta, cmds, args.locomotion, args.speed
        )
        at = next(i for i, c in enumerate(cmds) if c.get("type") == "set_animation")
        cmds = cmds[:at] + layer + cmds[at:-2] + view
    elif args.speed != 1.0:
        for cmd in cmds:
            for anim in cmd.get("animations", []):
                anim["clip"]["fps"] = float(meta["fps"]) * args.speed
    visuals = args.bot or recorded or args.pose_visuals
    collision = meta["collision"]
    credit = "C++ SuperDex Lab · Mochi rollout · " + (
        "visual meshes (decimated)" if visuals else "collision surfaces"
    )
    if visuals and collision:
        credit += " · collision surfaces: " + collision_note(collision)
    args.out.write_text(
        meshcat_page.page(
            viewer_js(args.viewer),
            cmds,
            args.title,
            args.note.read_text(encoding="utf-8")
            if args.note
            else note(meta, args.checkpoint)
            + (
                ""
                if not ghost
                else "<p>Transparent copy: the goal pose.</p>"
                if ghost_offset is None
                else "<p>Transparent copy: the goal orientation, drawn beside the object.</p>"
            )
            if window is None
            else (
                f"<p>{html.escape(args.checkpoint)}, deterministic · {meta['variant']} variant, seed "
                f"{int(meta['seed'])}</p><p>Solid cube: the object. Translucent cube: the goal orientation; it "
                "grows while a reached goal is held and turns when the next goal is drawn.</p>"
            ),
            credit,
        ),
        encoding="utf-8",
    )
    facts = {
        "title": args.title,
        "checkpoint": args.checkpoint,
        "bytes": args.out.stat().st_size,
        "seed": meta["seed"],
        "variant": meta["variant"],
        "tracked": meta["tracked"],
        "markers": meta["markers"],
        "episodes": meta["episodes"],
        "visuals": "recorded"
        if recorded
        else "bots"
        if args.bot
        else "pose-visuals"
        if args.pose_visuals
        else "collision",
        "collision": collision,
        "neutral": [n for n in meta.get("matte", []) if not n.startswith("ghost/")],
        "ghost": ghost,
        "ghost_offset": ghost_offset,
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(facts, indent=1), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: facts[k] for k in ("title", "bytes", "visuals", "neutral", "ghost")}
        )
    )


if __name__ == "__main__":
    main()
