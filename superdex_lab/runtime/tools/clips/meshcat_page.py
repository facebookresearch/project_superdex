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

"""Single-file meshcat animations of recorded actors and markers (make_clip.py's page).

The page is the meshcat viewer bundle (from a meshcat ``dist/index.html`` export) plus
msgpack-encoded ``set_object`` / ``set_transform`` / ``set_animation`` commands. Meshes
are decimated by vertex clustering and drawn flat-shaded, so they carry no normals. The
viewer and the commands are gzip-packed and unpacked in the browser.
"""

from __future__ import annotations

import base64
import gzip
import html
import math
import struct
import uuid
from typing import Any

import numpy as np

# --------------------------------------------------------------------------------------
# msgpack (the subset meshcat reads)
# --------------------------------------------------------------------------------------


class Ext:
    def __init__(self, code: int, data: bytes) -> None:
        self.code, self.data = code, data


def f32(array: np.ndarray) -> Ext:
    return Ext(0x17, np.ascontiguousarray(array, "<f4").tobytes())


def u32(array: np.ndarray) -> Ext:
    return Ext(0x16, np.ascontiguousarray(array, "<u4").tobytes())


def packb(value: Any) -> bytes:
    out = bytearray()
    _pack(value, out)
    return bytes(out)


def _pack(o: Any, out: bytearray) -> None:  # noqa: C901
    if o is None:
        out.append(0xC0)
    elif o is True:
        out.append(0xC3)
    elif o is False:
        out.append(0xC2)
    elif isinstance(o, int):
        if 0 <= o < 128:
            out.append(o)
        elif 0 <= o < 2**32:
            out += b"\xce" + struct.pack(">I", o)
        else:
            out += b"\xd3" + struct.pack(">q", o)
    elif isinstance(o, float):
        out += b"\xcb" + struct.pack(">d", o)
    elif isinstance(o, str):
        b = o.encode()
        out += (
            (b"\xdb" + struct.pack(">I", len(b)))
            if len(b) >= 32
            else bytes([0xA0 | len(b)])
        )
        out += b
    elif isinstance(o, Ext):
        out += b"\xc9" + struct.pack(">I", len(o.data)) + bytes([o.code]) + o.data
    elif isinstance(o, (list, tuple)):
        out += b"\xdd" + struct.pack(">I", len(o))
        for v in o:
            _pack(v, out)
    elif isinstance(o, dict):
        out += b"\xdf" + struct.pack(">I", len(o))
        for k, v in o.items():
            _pack(k, out)
            _pack(v, out)
    else:
        raise TypeError(type(o))


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------


def decimate(
    positions: np.ndarray, triangles: np.ndarray, cell: float
) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering: vertices in one grid cell merge at their mean; triangles that
    collapse are dropped."""
    keys = np.floor(positions / cell).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    count = int(inverse.max()) + 1
    merged = np.zeros((count, 3))
    np.add.at(merged, inverse, positions)
    merged /= np.bincount(inverse, minlength=count)[:, None]
    tris = inverse[triangles]
    keep = (
        (tris[:, 0] != tris[:, 1])
        & (tris[:, 1] != tris[:, 2])
        & (tris[:, 0] != tris[:, 2])
    )
    tris = tris[keep]
    tris = np.unique(tris, axis=0)
    return merged.astype(np.float32), tris.astype(np.uint32)


def cell_size(positions: np.ndarray) -> float:
    diagonal = float(np.linalg.norm(positions.max(0) - positions.min(0)))
    return min(max(diagonal / 45.0, 0.0008), 0.006)


def box(half: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = half
    p = np.array(
        [[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], np.float32
    )
    faces = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    t = [[a, b, c] for a, b, c, d in faces] + [[a, c, d] for a, b, c, d in faces]
    return p, np.array(t, np.uint32)


def sphere(radius: float, n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    points, tris = [], []
    for i in range(n + 1):
        theta = math.pi * i / n
        for j in range(2 * n):
            phi = math.pi * j / n
            points.append(
                [
                    radius * math.sin(theta) * math.cos(phi),
                    radius * math.sin(theta) * math.sin(phi),
                    radius * math.cos(theta),
                ]
            )
    for i in range(n):
        for j in range(2 * n):
            a, b = i * 2 * n + j, i * 2 * n + (j + 1) % (2 * n)
            c, d = a + 2 * n, b + 2 * n
            tris += [[a, c, b], [b, c, d]]
    return np.array(points, np.float32), np.array(tris, np.uint32)


def colored_cube(half: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One flat color per face: +X, -X, +Y, -Y, +Z, -Z."""
    face_colors = [
        (230, 40, 40),
        (40, 200, 220),
        (40, 190, 60),
        (220, 60, 200),
        (40, 80, 230),
        (240, 210, 40),
    ]
    positions, colors, tris = [], [], []
    for face, (axis, sign) in enumerate((a, s) for a in range(3) for s in (1.0, -1.0)):
        u, v = [i for i in range(3) if i != axis]
        base = len(positions)
        corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        if sign < 0:
            corners = corners[::-1]
        if axis == 1:
            corners = corners[::-1]
        for a, b in corners:
            corner = [0.0, 0.0, 0.0]
            corner[axis], corner[u], corner[v] = sign * half, a * half, b * half
            positions.append(corner)
        colors += [[c / 255 for c in face_colors[face]]] * 4
        tris += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    return (
        np.array(positions, np.float32),
        np.array(tris, np.uint32),
        np.array(colors, np.float32),
    )


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


MATTE_EMISSIVE = 0x2B2E31


def mesh_object(
    positions: np.ndarray,
    triangles: np.ndarray,
    color: int,
    opacity: float = 1.0,
    colors: np.ndarray | None = None,
    matte: bool = False,
) -> dict[str, Any]:
    """A flat-shaded Phong mesh; `matte` takes away the highlight and lifts the faces turned from
    the light (no specular, a faint emissive), for a soft look."""
    geometry, material = str(uuid.uuid4()), str(uuid.uuid4())
    attributes: dict[str, Any] = {
        "position": {
            "itemSize": 3,
            "type": "Float32Array",
            "array": f32(positions.ravel()),
            "normalized": False,
        }
    }
    mat: dict[str, Any] = {
        "uuid": material,
        "type": "MeshPhongMaterial",
        "color": color,
        "flatShading": True,
        "shininess": 20,
        "side": 2,
    }
    if matte:
        mat.update(specular=0x000000, emissive=MATTE_EMISSIVE)
    if colors is not None:
        attributes["color"] = {
            "itemSize": 3,
            "type": "Float32Array",
            "array": f32(colors.ravel()),
            "normalized": False,
        }
        mat["vertexColors"] = True
        mat["color"] = 0xFFFFFF
    if opacity < 1.0:
        mat.update(opacity=opacity, transparent=True, depthWrite=False)
    return {
        "metadata": {"type": "Object", "version": 4.5},
        "geometries": [
            {
                "uuid": geometry,
                "type": "BufferGeometry",
                "data": {
                    "attributes": attributes,
                    "index": {
                        "itemSize": 1,
                        "type": "Uint32Array",
                        "array": u32(triangles.ravel()),
                    },
                },
            }
        ],
        "materials": [mat],
        "object": {
            "uuid": str(uuid.uuid4()),
            "type": "Mesh",
            "geometry": geometry,
            "material": material,
        },
    }


def matrix(pose: np.ndarray) -> Ext:
    x, y, z, qx, qy, qz, qw = (float(v) for v in pose)
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]
    m[:3, 3] = [x, y, z]
    return f32(m.T.ravel())


def track(path: str, poses: np.ndarray, fps: float) -> dict[str, Any]:
    times = np.arange(len(poses), dtype=np.float32)
    quats = poses[:, 3:7].copy()
    # Keep consecutive quaternions in one hemisphere so the interpolation takes the short way.
    for i in range(1, len(quats)):
        if float(np.dot(quats[i], quats[i - 1])) < 0:
            quats[i] = -quats[i]
    return {
        "path": path,
        "clip": {
            "fps": fps,
            "name": "default",
            "tracks": [
                {
                    "name": ".position",
                    "type": "vector3",
                    "times": f32(times),
                    "values": f32(poses[:, :3].ravel()),
                },
                {
                    "name": ".quaternion",
                    "type": "quaternion",
                    "times": f32(times),
                    "values": f32(quats.ravel()),
                },
            ],
        },
    }


def actor_color(name: str) -> int:
    lower = name.lower()
    if "table" in lower:
        return 0xC9A97A
    if lower.startswith("cube"):
        return 0xD1453B
    if lower.startswith("mod bot") or lower.startswith("scene/"):
        return 0x8C96A3
    hand = (
        "finger",
        "thumb",
        "pinky",
        "palm",
        "wrist",
        "2f_85",
        "das",
        "dg5f",
        "knuckle",
        "jaw",
        "pad",
        "nail",
        "distal",
        "proximal",
        "middle",
        "rl_dg",
        "ll_dg",
    )
    if any(token in lower.rsplit("/", 1)[-1] for token in hand):
        return 0x4A5563
    return 0xD5D9DF


def commands(rec: dict[str, np.ndarray], meta: dict[str, Any]) -> list[dict[str, Any]]:
    fps = float(meta["fps"])
    out: list[dict[str, Any]] = [
        {
            "type": "set_property",
            "path": "/Axes",
            "property": "visible",
            "value": False,
        },
        {
            "type": "set_property",
            "path": "/Grid",
            "property": "visible",
            "value": False,
        },
        {
            "type": "set_property",
            "path": "/Background/<object>",
            "property": "top_color",
            "value": [0.96, 0.98, 0.99],
        },
        {
            "type": "set_property",
            "path": "/Background/<object>",
            "property": "bottom_color",
            "value": [0.86, 0.9, 0.93],
        },
        # Meshcat is Z-up; Mochi worlds are Y-up, bot scenes Z-up: turn "up" (against
        # gravity) onto meshcat's Z.
        {
            "type": "set_transform",
            "path": "/meshcat/world",
            "matrix": matrix(np.concatenate([[0.0, 0.0, 0.0], _up_quat(meta)])),
        },
    ]
    animations = []
    points = []
    matte = set(meta.get("matte", []))
    for index, name in enumerate(meta["actors"]):
        positions = rec[f"a{index}_positions"]
        triangles = rec[f"a{index}_triangles"]
        poses = rec[f"a{index}_poses"]
        positions, triangles = decimate(positions, triangles, cell_size(positions))
        path = f"/meshcat/world/a{index}"
        color = meta.get("colors", {}).get(name, actor_color(name))
        opacity = meta.get("opacity", {}).get(name, 1.0)
        out.append(
            {
                "type": "set_object",
                "path": path,
                "object": mesh_object(
                    positions, triangles, color, opacity, matte=name in matte
                ),
            }
        )
        out.append({"type": "set_transform", "path": path, "matrix": matrix(poses[0])})
        if np.ptp(poses, axis=0).max() > 1e-6:
            animations.append(track(path, poses, fps))
        # Frame the robot and the objects it handles, not the furniture.
        if color not in (0xC9A97A, 0x8C96A3):
            rotation = _rotation(poses[0])
            points.append(positions @ rotation.T + poses[0][:3])
    frames = len(rec["a0_poses"])
    for key in sorted(k for k in rec if k.startswith("marker_")):
        marker = key.removeprefix("marker_")
        poses = rec[key]
        if len(poses) < frames:
            poses = np.concatenate(
                [np.repeat(poses[:1], frames - len(poses), 0), poses]
            )
        path = f"/meshcat/world/{marker}"
        out += _marker_objects(path, marker, meta)
        out.append({"type": "set_transform", "path": path, "matrix": matrix(poses[0])})
        animations.append(track(path, poses, fps))
        points.append(poses[:, :3])
    out.append(
        {
            "type": "set_animation",
            "animations": animations,
            "options": {
                "play": True,
                "loopMode": 2201,
                "repetitions": 1000000,
                "clampWhenFinished": False,
            },
        }
    )
    out += _camera(np.concatenate(points), meta)
    return out


def _marker_objects(
    path: str, marker: str, meta: dict[str, Any]
) -> list[dict[str, Any]]:
    if marker in ("goal_cube", "cube_faces"):
        half = (
            0.5
            * float(meta.get("cube_size", 0.05))
            * (
                1.02
                if marker == "cube_faces"
                else float(meta.get("goal_cube_scale", 1.0))
            )
        )
        p, t, c = colored_cube(half)
        opacity = (
            float(meta.get("goal_cube_opacity", 0.55)) if marker == "goal_cube" else 1.0
        )
        return [
            {
                "type": "set_object",
                "path": path,
                "object": mesh_object(p, t, 0xFFFFFF, opacity, c),
            }
        ]
    radius = {"tcp_reach": 0.02, "goal_pose": 0.006}.get(meta["kind"], 0.025)
    p, t = sphere(radius)
    objs = [
        {
            "type": "set_object",
            "path": f"{path}/ball",
            "object": mesh_object(p, t, 0x2DA44E, 0.45),
        }
    ]
    if meta["kind"] in ("tcp_reach", "goal_pose"):
        # The goal's axes: x red, y green, z blue.
        for axis, color in enumerate((0xE5534B, 0x2DA44E, 0x2F81F7)):
            half = [0.003, 0.003, 0.003]
            half[axis] = 0.035
            bp, bt = box((half[0], half[1], half[2]))
            bp[:, axis] += 0.035
            objs.append(
                {
                    "type": "set_object",
                    "path": f"{path}/axis{axis}",
                    "object": mesh_object(bp, bt, color),
                }
            )
    return objs


def _up_quat(meta: dict[str, Any]) -> np.ndarray:
    """(x, y, z, w) of the rotation taking the world's up onto +Z."""
    up = -np.asarray(meta.get("gravity", [0.0, -9.8, 0.0]), np.float64)
    up /= np.linalg.norm(up)
    axis = np.cross(up, [0.0, 0.0, 1.0])
    s, c = float(np.linalg.norm(axis)), float(up[2])
    if s < 1e-9:
        return (
            np.array([0.0, 0.0, 0.0, 1.0]) if c > 0 else np.array([1.0, 0.0, 0.0, 0.0])
        )
    angle = math.atan2(s, c)
    return np.concatenate([axis / s * math.sin(angle / 2), [math.cos(angle / 2)]])


def _rotation(pose: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = (float(v) for v in pose[3:7])
    return np.array(
        [
            [
                1 - 2 * (qy * qy + qz * qz),
                2 * (qx * qy - qz * qw),
                2 * (qx * qz + qy * qw),
            ],
            [
                2 * (qx * qy + qz * qw),
                1 - 2 * (qx * qx + qz * qz),
                2 * (qy * qz - qx * qw),
            ],
            [
                2 * (qx * qz - qy * qw),
                2 * (qy * qz + qx * qw),
                1 - 2 * (qx * qx + qy * qy),
            ],
        ]
    )


def _camera(points: np.ndarray, meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Look at the robot's workspace from the front-right, a little above. The view
    direction is in meshcat's Z-up frame; the camera takes three.js's Y-up coordinates."""
    world = _rotation(np.concatenate([[0.0, 0.0, 0.0], _up_quat(meta)]))
    points = points @ world.T
    low, high = np.percentile(points, 2, axis=0), np.percentile(points, 98, axis=0)
    center = 0.5 * (low + high)
    size = float(np.linalg.norm(high - low))
    direction = np.asarray(meta.get("view_direction", [1.0, -0.9, 0.55]), np.float64)
    direction /= np.linalg.norm(direction)
    position = center + 1.0 * size * direction

    def three(p: np.ndarray) -> list[float]:
        return [float(p[0]), float(p[2]), float(-p[1])]

    return [
        {"type": "set_target", "value": three(center)},
        {
            "type": "set_property",
            "path": "/Cameras/default/rotated/<object>",
            "property": "position",
            "value": three(position),
        },
    ]


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------

_CSS = """
html,body{margin:0;width:100%;height:100%;overflow:hidden;font-family:Inter,ui-sans-serif,system-ui,sans-serif}
#meshcat-pane{width:100vw;height:100vh;overflow:hidden}
#status-message{display:none}
#clip-note{position:fixed;z-index:30;top:12px;left:12px;max-width:min(420px,calc(100vw - 80px));padding:9px 11px;border:1px solid rgba(24,33,41,.22);border-radius:9px;background:rgba(255,255,255,.91);color:#182129;box-shadow:0 4px 18px rgba(24,33,41,.12);pointer-events:none}
#clip-note strong{display:block;margin-bottom:4px;font-size:13px}#clip-note p{margin:3px 0 0;color:#4b5963;font-size:11px;line-height:1.38}
#clip-note .ok{color:#1a7f37;font-weight:600}#clip-note .bad{color:#cf222e;font-weight:600}
#clip-credit{position:fixed;z-index:30;right:10px;bottom:8px;color:rgba(24,33,41,.62);font-size:9px;pointer-events:none}
@media(max-width:600px){#clip-note,#clip-credit{display:none}}
"""

_LOADER = """
async function gunzip(id) {
  const b64 = document.getElementById(id).textContent.trim();
  const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
(async () => {
  const script = document.createElement('script');
  script.textContent = new TextDecoder().decode(await gunzip('viewer-js'));
  document.head.appendChild(script);
  const viewer = globalThis.viewer = new MeshCat.Viewer(document.getElementById('meshcat-pane'));
  const data = await gunzip('commands');
  const view = new DataView(data.buffer);
  for (let offset = 0; offset < data.length;) {
    const size = view.getUint32(offset, true);
    viewer.handle_command_bytearray(data.slice(offset + 4, offset + 4 + size));
    offset += 4 + size;
  }
  let tries = 0;
  const play = () => {
    const animator = viewer.animator;
    if (animator?.actions?.length) { animator.actions.forEach(a => a.play()); animator.seek(0); return; }
    if (++tries < 600) requestAnimationFrame(play);
  };
  requestAnimationFrame(play);
})();
"""


def viewer_js(template: str) -> str:
    """The meshcat viewer bundle of a meshcat ``dist/index.html`` export."""
    start = template.index('<script type="text/javascript">') + len(
        '<script type="text/javascript">'
    )
    return template[start : template.index("</script>", start)]


def _gz64(data: bytes) -> str:
    return base64.b64encode(gzip.compress(data, 9, mtime=0)).decode()


def page(
    js: str, cmds: list[dict[str, Any]], title: str, note_html: str, credit: str
) -> str:
    """The viewer and the commands ride gzip-packed and are unpacked in the browser."""
    blob = b"".join(struct.pack("<I", len(m)) + m for m in (packb(c) for c in cmds))
    return f"""<!DOCTYPE html>
<!-- The viewer is the meshcat-dev/meshcat dist/index.html bundle, gzip-packed. -->
<html>
<head>
<meta charset=utf-8>
<title>{html.escape(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<div id="clip-note"><strong>{html.escape(title)}</strong>{note_html}</div>
<div id="clip-credit">{html.escape(credit)}</div>
<div id="meshcat-pane"></div>
<script type="application/octet-stream" id="viewer-js">{_gz64(js.encode())}</script>
<script type="application/octet-stream" id="commands">{_gz64(blob)}</script>
<script>{_LOADER}</script>
</body>
</html>
"""
