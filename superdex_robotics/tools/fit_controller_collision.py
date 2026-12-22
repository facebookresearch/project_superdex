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

"""Deterministic offline generator for `*.golden_collision.json` documents.

Fits link-local sphere/capsule primitives from a *.superdex_bot file's collision (.mochi.h5 or
surface mesh) and render (.glb/.obj/.dae/.stl) meshes, enforces render-mesh protrusion bounds, and
records canonical xxh3_64 sourceMeshHash provenance matching C++ ComputeLinkSourceMeshHash.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import trimesh
import xxhash
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from superdex_robotics import bots

SCHEMA_VERSION = "golden_collision/1"
GENERATOR_VERSION = "superdex_fit_controller_collision/1.0"
DEFAULT_METHOD = "min_volume_capsules"
DEFAULT_QUALITY = "default"
DEFAULT_MAX_PRIMITIVES: dict[str, int] = {
    "fixed": 1,
    "arm": 3,
    "palm": 3,
    "finger": 1,
    "mount": 1,
}
DEFAULT_VOLUME_GAIN = 0.85
QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "default": {
        "maxPrimitivesPerLink": dict(DEFAULT_MAX_PRIMITIVES),
        "volumeGainThreshold": DEFAULT_VOLUME_GAIN,
    },
    "coarse": {
        "maxPrimitivesPerLink": dict.fromkeys(DEFAULT_MAX_PRIMITIVES, 1),
    },
}
_VALID_QUALITIES = frozenset(QUALITY_PRESETS)
DEFAULT_RENDER_TOL_M = 0.005
RESOLUTION = 1e-6
DECIMALS = 6
_TRANSFORM_DECIMALS = 9
_VALID_SELF_EXCLUSION_MODES = frozenset({"pairs", "all"})
_Y_UP_TO_LINK = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_VALID_GROUPS = frozenset(
    {"fixed", "arm", "palm", "finger", "mount", "scene", "stand", "dynamic"}
)
_VALID_METHODS = frozenset({"min_volume_capsules", "spheres", "manual"})
_VALID_OVERRIDE_METHODS = _VALID_METHODS | {"none"}


@dataclass(frozen=True)
class Primitive:
    """A sphere (start == end) or capsule in link-local coordinates."""

    start: np.ndarray
    end: np.ndarray
    radius: float

    @property
    def is_sphere(self) -> bool:
        return bool(np.array_equal(self.start, self.end))

    @property
    def shape(self) -> str:
        return "sphere" if self.is_sphere else "capsule"

    @property
    def volume(self) -> float:
        length = float(np.linalg.norm(self.end - self.start))
        return (
            math.pi * self.radius**2 * length + (4.0 / 3.0) * math.pi * self.radius**3
        )


@dataclass
class ResolvedLink:
    """One flattened link from a *.superdex_bot with resolved mesh paths and transforms."""

    name: str
    parent_name: str | None
    joint_type: str
    shape_path: Path | None
    render_path: Path | None
    link_from_shape: np.ndarray
    link_from_render: np.ndarray
    transform_record: dict[str, list[float]]
    parent_from_link: np.ndarray
    parent_link_from_joint: np.ndarray
    parent_joint_from_link: np.ndarray


def _clean_float(val: float) -> float:
    f = float(val)
    return 0.0 if f == 0.0 else f


def _clean_rounded(val: float, decimals: int) -> float:
    return _clean_float(round(float(val), decimals))


def _clean_vec3(vec: np.ndarray) -> list[float]:
    return [_clean_float(vec[0]), _clean_float(vec[1]), _clean_float(vec[2])]


def compute_link_source_mesh_hash(
    shape_path: Path | None, render_path: Path | None
) -> str:
    """Canonical XXH3_64bits over length-prefixed collision + render mesh bytes.

    Framing matches C++ superdex::robotics::ComputeLinkSourceMeshHash byte-for-byte:
      uint64_le(len(shape_bytes)) || shape_bytes || uint64_le(len(render_bytes)) || render_bytes
    """
    shape_bytes = shape_path.read_bytes() if shape_path is not None else b""
    render_bytes = render_path.read_bytes() if render_path is not None else b""
    hasher = xxhash.xxh3_64()
    hasher.update(struct.pack("<Q", len(shape_bytes)))
    if shape_bytes:
        hasher.update(shape_bytes)
    hasher.update(struct.pack("<Q", len(render_bytes)))
    if render_bytes:
        hasher.update(render_bytes)
    return hasher.hexdigest()


def _find_superdex_root(path: Path) -> Path | None:
    resolved = path.resolve()
    search = [resolved] if resolved.is_dir() else list(resolved.parents)
    for directory in search:
        if (directory / ".superdex_root").exists():
            return directory
    return None


def _unresolve_bot_path(bot_path: Path) -> str:
    resolved = bot_path.resolve()
    root = _find_superdex_root(resolved)
    if root is not None:
        try:
            rel = resolved.relative_to(root).as_posix()
            return f"//{rel}"
        except ValueError:
            pass
    return resolved.name


def _matmul_4x4(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Explicit elementwise 4x4 float64 product (avoids BLAS cross-mode drift)."""
    return (
        a[:, 0:1] * b[0:1, :]
        + a[:, 1:2] * b[1:2, :]
        + a[:, 2:3] * b[2:3, :]
        + a[:, 3:4] * b[3:4, :]
    )


def _link_transform(
    scale_raw: Any,
    rot_raw: Any,
    trans_raw: Any,
    is_gltf_render: bool,
) -> np.ndarray:
    scale = np.broadcast_to(np.asarray(scale_raw, dtype=np.float64), (3,))
    mat = np.eye(4, dtype=np.float64)
    rot = Rotation.from_quat(np.asarray(rot_raw, dtype=np.float64)).as_matrix()
    mat[:3, :3] = rot * scale[None, :]
    mat[:3, 3] = np.asarray(trans_raw, dtype=np.float64)
    if is_gltf_render:
        mat = _matmul_4x4(mat, _Y_UP_TO_LINK)
    return mat


def _extract_link_transform_record(link: bots.BotLinkPrefab) -> dict[str, list[float]]:
    """Extract canonical non-identity raw shape/render transforms for provenance.linkTransforms."""
    record: dict[str, list[float]] = {}
    name = str(link.name)
    specs = (
        ("shape", link.shape_scale, link.shape_rotation, link.shape_translation),
        (
            "renderModel",
            link.render_model_scale,
            link.render_model_rotation,
            link.render_model_translation,
        ),
    )
    for key, scale_raw, rot_in, trans_in in specs:
        scale = np.broadcast_to(np.asarray(scale_raw, dtype=np.float64), (3,))
        if not np.all(np.isfinite(scale)):
            raise ValueError(f"Link '{name}' has non-finite {key}Scale")
        if float(np.max(np.abs(scale - 1.0))) > 1e-12:
            record[f"{key}Scale"] = [
                _clean_rounded(v, _TRANSFORM_DECIMALS) for v in scale
            ]

        rot_raw = np.asarray(rot_in, dtype=np.float64)
        if rot_raw.shape != (4,) or not np.all(np.isfinite(rot_raw)):
            raise ValueError(f"Link '{name}' has invalid {key}Rotation")
        norm = float(np.linalg.norm(rot_raw))
        if norm <= 1e-12:
            raise ValueError(f"Link '{name}' has zero-norm {key}Rotation")
        rot = rot_raw / norm
        first_nonzero = next((float(v) for v in rot if abs(float(v)) > 1e-12), 1.0)
        if rot[3] < -1e-12 or (abs(rot[3]) <= 1e-12 and first_nonzero < 0.0):
            rot = -rot
        if float(np.max(np.abs(rot - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-12:
            record[f"{key}Rotation"] = [
                _clean_rounded(v, _TRANSFORM_DECIMALS) for v in rot
            ]

        trans = np.asarray(trans_in, dtype=np.float64)
        if trans.shape != (3,) or not np.all(np.isfinite(trans)):
            raise ValueError(f"Link '{name}' has invalid {key}Translation")
        if float(np.max(np.abs(trans))) > 1e-12:
            record[f"{key}Translation"] = [
                _clean_rounded(v, _TRANSFORM_DECIMALS) for v in trans
            ]
    return record


def _transform_rt_se3(tf: Any) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat(
        np.asarray(tf.rotation, dtype=np.float64)
    ).as_matrix()
    mat[:3, 3] = np.asarray(tf.translation, dtype=np.float64)
    return mat


def _serialize_se3_record(mat: np.ndarray) -> dict[str, list[float]]:
    """Serialize a 4x4 SE(3) matrix as canonical translation [x,y,z] + unit quat [x,y,z,w]."""
    trans = [_clean_rounded(v, _TRANSFORM_DECIMALS) for v in mat[:3, 3]]
    rot_raw = Rotation.from_matrix(mat[:3, :3]).as_quat()
    rot = rot_raw / float(np.linalg.norm(rot_raw))
    first_nonzero = next((float(v) for v in rot if abs(float(v)) > 1e-12), 1.0)
    if rot[3] < -1e-12 or (abs(rot[3]) <= 1e-12 and first_nonzero < 0.0):
        rot = -rot
    quat = [_clean_rounded(v, _TRANSFORM_DECIMALS) for v in rot]
    return {"translation": trans, "rotation": quat}


def load_bot_links(bot_path: Path) -> list[ResolvedLink]:
    """Compose a *.superdex_bot via C++ ComposeBot and convert its links to ResolvedLink records."""
    resolved_path = bot_path.resolve()
    prefab, _results = bots.compose_bot(str(resolved_path))
    scale = float(prefab.scale)
    if not math.isfinite(scale) or abs(scale - 1.0) > 1e-9:
        raise ValueError(
            f"Bot '{resolved_path}' has scale={scale} != 1; "
            "controller collision fitting only supports scale == 1"
        )
    num_links = len(prefab.links)
    num_joints = len(prefab.joints)
    links: list[ResolvedLink] = []
    for idx in range(num_links):
        link = prefab.links[idx]
        parent_idx = int(link.parent_link)
        parent_name = (
            str(prefab.links[parent_idx].name) if 0 <= parent_idx < num_links else None
        )
        joint = prefab.joints[idx] if idx < num_joints else None
        joint_type = joint.type.name.capitalize() if joint is not None else "Hard"
        p_from_j = (
            _transform_rt_se3(joint.parent_link_from_joint)
            if joint is not None
            else np.eye(4, dtype=np.float64)
        )
        j_from_l = _transform_rt_se3(link.parent_joint_from_link)
        shape_path = Path(str(link.shape_file)).resolve() if link.shape_file else None
        render_path = (
            Path(str(link.render_model_file)).resolve()
            if link.render_model_file
            else None
        )
        is_gltf = render_path is not None and render_path.suffix.lower() in {
            ".glb",
            ".gltf",
        }
        links.append(
            ResolvedLink(
                name=str(link.name),
                parent_name=parent_name,
                joint_type=joint_type,
                shape_path=shape_path,
                render_path=render_path,
                link_from_shape=_link_transform(
                    link.shape_scale,
                    link.shape_rotation,
                    link.shape_translation,
                    is_gltf_render=False,
                ),
                link_from_render=_link_transform(
                    link.render_model_scale,
                    link.render_model_rotation,
                    link.render_model_translation,
                    is_gltf_render=is_gltf,
                ),
                transform_record=_extract_link_transform_record(link),
                parent_from_link=_matmul_4x4(p_from_j, j_from_l),
                parent_link_from_joint=p_from_j,
                parent_joint_from_link=j_from_l,
            )
        )
    return links


load_golden_bot_links = load_bot_links


def _apply_transform(vertices: np.ndarray, mat: np.ndarray) -> np.ndarray:
    if len(vertices) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    r = mat[:3, :3]
    t = mat[:3, 3]
    return (
        vertices[:, 0:1] * r[:, 0]
        + vertices[:, 1:2] * r[:, 1]
        + vertices[:, 2:3] * r[:, 2]
        + t
    )


def _extract_trimesh_geometry(path: Path) -> tuple[np.ndarray, np.ndarray]:
    loaded = trimesh.load(str(path))
    meshes: list[trimesh.Trimesh]
    if isinstance(loaded, trimesh.Scene):
        meshes = [m for m in loaded.dump() if isinstance(m, trimesh.Trimesh)]
    elif isinstance(loaded, trimesh.Trimesh):
        meshes = [loaded]
    else:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    offset = 0
    for mesh in meshes:
        if len(mesh.vertices) == 0:
            continue
        v = np.asarray(mesh.vertices, dtype=np.float64)
        verts_list.append(v)
        if len(mesh.faces) > 0:
            faces_list.append(np.asarray(mesh.faces, dtype=np.int64) + offset)
        offset += len(v)
    if not verts_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    verts = np.concatenate(verts_list, axis=0)
    faces = (
        np.concatenate(faces_list, axis=0)
        if faces_list
        else np.zeros((0, 3), dtype=np.int64)
    )
    return verts, faces


def load_collision_mesh(
    path: Path, link_from_shape: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Read a collision mesh (.mochi.h5 or standard mesh) in link-local coordinates."""
    if path.suffix.lower() == ".h5":
        with h5py.File(path, "r") as handle:
            vertices = np.asarray(handle["mesh/coordinates"][()], dtype=np.float64)
            cells = np.asarray(handle["mesh/connectivity"][()], dtype=np.int64)
        vertices = _apply_transform(vertices, link_from_shape)
        if cells.ndim != 2 or len(cells) == 0:
            return vertices, np.zeros((0, 3), dtype=np.int64)
        if cells.shape[1] == 3:
            return vertices, cells
        faces = np.concatenate(
            [
                cells[:, [0, 2, 1]],
                cells[:, [0, 1, 3]],
                cells[:, [0, 3, 2]],
                cells[:, [1, 2, 3]],
            ],
            axis=0,
        )
        _, inverse, counts = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        return vertices, faces[counts[inverse.ravel()] == 1]

    vertices, faces = _extract_trimesh_geometry(path)
    return _apply_transform(vertices, link_from_shape), faces


def load_render_vertices(path: Path, link_from_render: np.ndarray) -> np.ndarray:
    """Read all render-mesh vertices (.glb/.obj/.dae/.stl) in link-local coordinates."""
    vertices, _ = _extract_trimesh_geometry(path)
    return _apply_transform(vertices, link_from_render)


def segment_distances(
    points: np.ndarray, start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    """Euclidean distance from each point in (N, 3) to the line segment [start, end]."""
    ax = float(end[0]) - float(start[0])
    ay = float(end[1]) - float(start[1])
    az = float(end[2]) - float(start[2])
    length_sq = ax * ax + ay * ay + az * az
    dx = points[:, 0] - float(start[0])
    dy = points[:, 1] - float(start[1])
    dz = points[:, 2] - float(start[2])
    if length_sq == 0.0:
        return np.sqrt(dx * dx + dy * dy + dz * dz)
    t = np.clip((dx * ax + dy * ay + dz * az) / length_sq, 0.0, 1.0)
    rx = dx - t * ax
    ry = dy - t * ay
    rz = dz - t * az
    return np.sqrt(rx * rx + ry * ry + rz * rz)


def capsule_volume(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    radius = float(segment_distances(points, start, end).max())
    ax = float(end[0]) - float(start[0])
    ay = float(end[1]) - float(start[1])
    az = float(end[2]) - float(start[2])
    length = math.sqrt(ax * ax + ay * ay + az * az)
    return math.pi * radius**2 * length + (4.0 / 3.0) * math.pi * radius**3


def _exact_mean_3d(points: np.ndarray) -> np.ndarray:
    """Bit-deterministic float64 column mean via math.fsum (independent of SIMD/BLAS order)."""
    n = float(len(points))
    return np.array(
        [
            math.fsum(points[:, 0].tolist()) / n,
            math.fsum(points[:, 1].tolist()) / n,
            math.fsum(points[:, 2].tolist()) / n,
        ],
        dtype=np.float64,
    )


def _principal_axis_3d(points: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Bit-deterministic principal axis of (N, 3) points via pure-Python 3x3 Jacobi eigensolver.

    Avoids LAPACK dgesdd/BLAS variance across build configurations on near-symmetric meshes.
    """
    if (
        points.size == 0
        or not np.all(np.isfinite(points))
        or not np.all(np.isfinite(center))
    ):
        raise ValueError("mesh vertices and center must be non-empty and finite")
    dx = (points[:, 0] - float(center[0])).tolist()
    dy = (points[:, 1] - float(center[1])).tolist()
    dz = (points[:, 2] - float(center[2])).tolist()
    cxx = math.fsum(x * x for x in dx)
    cxy = math.fsum(x * y for x, y in zip(dx, dy))
    cxz = math.fsum(x * z for x, z in zip(dx, dz))
    cyy = math.fsum(y * y for y in dy)
    cyz = math.fsum(y * z for y, z in zip(dy, dz))
    czz = math.fsum(z * z for z in dz)

    a = [[cxx, cxy, cxz], [cxy, cyy, cyz], [cxz, cyz, czz]]
    v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for _ in range(30):
        max_off = 0.0
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[p][q]
            if abs(apq) > max_off:
                max_off = abs(apq)
            if abs(apq) <= 1e-30:
                continue
            tau = (a[q][q] - a[p][p]) / (2.0 * apq)
            t = (
                1.0 / (tau + math.hypot(1.0, tau))
                if tau >= 0.0
                else -1.0 / (-tau + math.hypot(1.0, tau))
            )
            c = 1.0 / math.hypot(1.0, t)
            s = t * c
            app, aqq = a[p][p], a[q][q]
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = a[q][p] = 0.0
            r = 3 - p - q
            arp, arq = a[r][p], a[r][q]
            a[r][p] = a[p][r] = c * arp - s * arq
            a[r][q] = a[q][r] = s * arp + c * arq
            for row in range(3):
                vrp, vrq = v[row][p], v[row][q]
                v[row][p] = c * vrp - s * vrq
                v[row][q] = s * vrp + c * vrq
        if max_off <= 1e-30:
            break
    best_col = max(range(3), key=lambda col: (a[col][col], -col))
    return _canonical_unit_axis(
        np.array([v[0][best_col], v[1][best_col], v[2][best_col]], dtype=np.float64)
    )


def _solve_small_linear(mat: list[list[float]], rhs: list[float]) -> list[float]:
    """Pure-Python float64 Gaussian elimination with partial pivoting for 2x2/3x3 systems."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) <= 1e-18:
            return [0.0] * n
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / diag
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]
    sol = [0.0] * n
    for r in range(n - 1, -1, -1):
        acc = aug[r][n] - math.fsum(aug[r][c] * sol[c] for c in range(r + 1, n))
        sol[r] = acc / aug[r][r]
    return sol


def _canonical_unit_axis(vec: np.ndarray) -> np.ndarray:
    norm = math.sqrt(float(vec[0]) ** 2 + float(vec[1]) ** 2 + float(vec[2]) ** 2)
    if norm <= 1e-15:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    unit = vec / norm
    idx = int(np.argmax(np.abs(unit)))
    if unit[idx] < 0.0:
        unit = -unit
    return unit


def _canonical_endpoints(
    start: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if tuple(start.tolist()) > tuple(end.tolist()):
        return end.copy(), start.copy()
    return start.copy(), end.copy()


def fit_capsule(points: np.ndarray) -> Primitive:
    """Minimum-volume enclosing capsule via deterministic principal-axis Nelder-Mead."""
    if len(points) == 0:
        raise ValueError("fit_capsule requires at least one point")
    center = _exact_mean_3d(points)
    if len(points) == 1:
        return Primitive(center.copy(), center.copy(), 0.0)
    axis = _principal_axis_3d(points, center)
    t = (
        (points[:, 0] - float(center[0])) * float(axis[0])
        + (points[:, 1] - float(center[1])) * float(axis[1])
        + (points[:, 2] - float(center[2])) * float(axis[2])
    )
    low, high = float(t.min()), float(t.max())
    span = high - low

    best = None
    for shrink in (0.0, 0.25, 0.45):
        x0 = np.concatenate(
            [
                center + (low + shrink * span) * axis,
                center + (high - shrink * span) * axis,
            ]
        )
        result = minimize(
            lambda x: capsule_volume(points, x[:3], x[3:]),
            x0,
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 6000, "maxfev": 6000},
        )
        if best is None or result.fun < best.fun:
            best = result
    if best is None:
        raise RuntimeError("Capsule fitting produced no candidate")
    start, end = _canonical_endpoints(best.x[:3], best.x[3:])
    return Primitive(start, end, float(segment_distances(points, start, end).max()))


def _ball(support: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Smallest sphere passing through 1..4 support points (pure float64, no LAPACK)."""
    if len(support) == 1:
        return support[0], 0.0
    if len(support) == 2:
        center = (support[0] + support[1]) / 2.0
        d = support[0] - center
        return center, math.sqrt(float(d[0]) ** 2 + float(d[1]) ** 2 + float(d[2]) ** 2)
    origin = support[0]
    rows = [(p - origin).tolist() for p in support[1:]]
    if len(support) == 3:
        r0, r1 = rows[0], rows[1]
        g00 = r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]
        g01 = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2]
        g11 = r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]
        w = _solve_small_linear(
            [[2.0 * g00, 2.0 * g01], [2.0 * g01, 2.0 * g11]], [g00, g11]
        )
        center = np.array(
            [float(origin[i]) + w[0] * r0[i] + w[1] * r1[i] for i in range(3)],
            dtype=np.float64,
        )
    else:
        mat = [[2.0 * rows[i][j] for j in range(3)] for i in range(3)]
        rhs = [rows[i][0] ** 2 + rows[i][1] ** 2 + rows[i][2] ** 2 for i in range(3)]
        delta = _solve_small_linear(mat, rhs)
        center = np.array(
            [float(origin[i]) + delta[i] for i in range(3)], dtype=np.float64
        )
    d = support[0] - center
    return center, math.sqrt(float(d[0]) ** 2 + float(d[1]) ** 2 + float(d[2]) ** 2)


def min_sphere(points: np.ndarray, seed: int = 0) -> Primitive:
    """Minimum enclosing sphere via deterministic move-to-front Welzl algorithm."""
    if len(points) == 1:
        return Primitive(points[0].copy(), points[0].copy(), 0.0)
    order = np.random.default_rng(seed).permutation(len(points))
    ordered = [points[i] for i in order]
    tol = 1e-12

    def outside(index: int, center: np.ndarray, radius: float) -> bool:
        return float(np.linalg.norm(ordered[index] - center)) > radius + tol

    center, radius = ordered[0], 0.0
    for i in range(1, len(ordered)):
        if not outside(i, center, radius):
            continue
        center, radius = _ball([ordered[i]])
        for j in range(i):
            if not outside(j, center, radius):
                continue
            center, radius = _ball([ordered[i], ordered[j]])
            for k in range(j):
                if not outside(k, center, radius):
                    continue
                center, radius = _ball([ordered[i], ordered[j], ordered[k]])
                for m in range(k):
                    if outside(m, center, radius):
                        center, radius = _ball(
                            [ordered[i], ordered[j], ordered[k], ordered[m]]
                        )
    radius = float(np.linalg.norm(points - center, axis=1).max())
    return Primitive(center.copy(), center.copy(), radius)


def _hull_points_and_volume(points: np.ndarray) -> tuple[np.ndarray, float]:
    if len(points) < 4:
        return np.unique(points, axis=0), 0.0
    try:
        hull = ConvexHull(points)
        return np.unique(points[hull.vertices], axis=0), float(hull.volume)
    except QhullError:
        return np.unique(points, axis=0), 0.0


def rounded(
    primitive: Primitive, points: np.ndarray, padding: float = 0.0
) -> Primitive:
    """Round endpoints to 1e-6 m and ceiling-round radius so coverage of points is exact."""
    start = np.round(primitive.start / RESOLUTION) * RESOLUTION
    end = np.round(primitive.end / RESOLUTION) * RESOLUTION
    start = np.where(start == 0.0, 0.0, np.round(start, DECIMALS))
    end = np.where(end == 0.0, 0.0, np.round(end, DECIMALS))
    start, end = _canonical_endpoints(start, end)
    needed = float(segment_distances(points, start, end).max()) + padding
    min_radius = RESOLUTION
    target = max(needed, min_radius)
    radius = round(math.ceil(target / RESOLUTION) * RESOLUTION, DECIMALS)
    if radius < needed:
        radius = round(radius + RESOLUTION, DECIMALS)
    return Primitive(start, end, _clean_float(radius))


def max_excess(points: np.ndarray, primitives: list[Primitive]) -> float:
    """Maximum signed distance of points outside every primitive (<= 0 means fully enclosed)."""
    if len(points) == 0 or not primitives:
        return 0.0
    gaps = np.stack(
        [segment_distances(points, p.start, p.end) - p.radius for p in primitives]
    )
    return float(gaps.min(axis=0).max())


def _worst_point(
    points: np.ndarray, primitives: list[Primitive]
) -> tuple[float, np.ndarray]:
    gaps = np.stack(
        [segment_distances(points, p.start, p.end) - p.radius for p in primitives]
    )
    min_gaps = gaps.min(axis=0)
    worst_idx = int(np.argmax(min_gaps))
    return float(min_gaps[worst_idx]), points[worst_idx]


def _deterministic_init_centroids(centroids: np.ndarray, k: int) -> np.ndarray:
    """Deterministic farthest-point centroid seed matrix for Lloyd k-means."""
    unique = np.unique(centroids, axis=0)
    if len(unique) <= k:
        return unique.astype(np.float64)
    center = _exact_mean_3d(unique)
    axis = _principal_axis_3d(unique, center)
    proj = (
        (unique[:, 0] - float(center[0])) * float(axis[0])
        + (unique[:, 1] - float(center[1])) * float(axis[1])
        + (unique[:, 2] - float(center[2])) * float(axis[2])
    )
    first_idx = int(np.argmin(proj))
    chosen = [first_idx]
    d0 = unique - unique[first_idx]
    min_dist_sq = d0[:, 0] ** 2 + d0[:, 1] ** 2 + d0[:, 2] ** 2
    for _ in range(1, k):
        next_idx = int(np.argmax(min_dist_sq))
        chosen.append(next_idx)
        dn = unique - unique[next_idx]
        dist_sq = dn[:, 0] ** 2 + dn[:, 1] ** 2 + dn[:, 2] ** 2
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)
    return unique[chosen].astype(np.float64)


def _deterministic_kmeans(
    data: np.ndarray, init: np.ndarray, iters: int = 20
) -> np.ndarray:
    """Bit-deterministic float64 Lloyd k-means (no scipy/BLAS cdist variance)."""
    centers = init.astype(np.float64, copy=True)
    k = len(centers)
    labels = np.zeros(len(data), dtype=np.int64)
    for _ in range(iters):
        dists = np.empty((k, len(data)), dtype=np.float64)
        for ci in range(k):
            dx = data[:, 0] - float(centers[ci, 0])
            dy = data[:, 1] - float(centers[ci, 1])
            dz = data[:, 2] - float(centers[ci, 2])
            dists[ci] = dx * dx + dy * dy + dz * dz
        new_labels = np.argmin(dists, axis=0)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                centers[ci] = _exact_mean_3d(data[mask])
    return labels


def _clusters(vertices: np.ndarray, triangles: np.ndarray, k: int) -> list[np.ndarray]:
    if k <= 1:
        return [np.arange(len(vertices), dtype=np.int64)]
    if len(triangles) > 0:
        tri_pts = vertices[triangles]
        centroids = (tri_pts[:, 0, :] + tri_pts[:, 1, :] + tri_pts[:, 2, :]) / 3.0
        init = _deterministic_init_centroids(centroids, k)
        if len(init) <= 1:
            return [np.arange(len(vertices), dtype=np.int64)]
        labels = _deterministic_kmeans(centroids, init, iters=20)
        return [
            np.unique(triangles[labels == i])
            for i in range(len(init))
            if np.any(labels == i)
        ]
    init = _deterministic_init_centroids(vertices, k)
    if len(init) <= 1:
        return [np.arange(len(vertices), dtype=np.int64)]
    labels = _deterministic_kmeans(vertices, init, iters=20)
    return [np.where(labels == i)[0] for i in range(len(init)) if np.any(labels == i)]


def _enclose(kind: str, points: np.ndarray) -> Primitive:
    hull, _ = _hull_points_and_volume(points)
    if kind == "sphere":
        return min_sphere(hull, seed=0)
    capsule = fit_capsule(hull)
    if kind == "capsule_only":
        return capsule
    sphere = min_sphere(hull, seed=0)
    return sphere if sphere.volume < capsule.volume else capsule


def _split(
    vertices: np.ndarray,
    triangles: np.ndarray,
    kind: str,
    counts: range,
    gain: float,
) -> tuple[list[np.ndarray], list[Primitive]]:
    best_parts: list[np.ndarray] = []
    best_prims: list[Primitive] = []
    best_volume = math.inf
    for k in counts:
        cluster_indices = _clusters(vertices, triangles, k)
        parts = [vertices[idx] for idx in cluster_indices]
        prims = [_enclose(kind, part) for part in parts]
        volume = sum(p.volume for p in prims)
        threshold = (gain if best_parts else 1.0) * best_volume
        if volume < threshold:
            best_parts, best_prims, best_volume = parts, prims, volume
    return best_parts, best_prims


def _infer_link_group(link: ResolvedLink, fixed_links: set[str]) -> str:
    lower = link.name.lower()
    if any(tok in lower for tok in ("mount", "flange", "adapter", "camera")):
        return "mount"
    if link.name in fixed_links:
        return "fixed"
    if any(
        tok in lower
        for tok in (
            "finger",
            "thumb",
            "index",
            "middle",
            "ring",
            "pinky",
            "distal",
            "proximal",
            "tip",
        )
    ):
        return "finger"
    if "palm" in lower or "wrist" in lower:
        return "palm"
    return "arm"


def _compute_fixed_links(links: list[ResolvedLink]) -> set[str]:
    by_name = {item.name: item for item in links}
    fixed: set[str] = set()
    for item in links:
        cur: ResolvedLink | None = item
        is_fixed = True
        while cur is not None:
            if cur.joint_type != "Hard":
                is_fixed = False
                break
            cur = by_name.get(cur.parent_name) if cur.parent_name is not None else None
        if is_fixed:
            fixed.add(item.name)
    return fixed


def _default_self_exclusions(
    links: list[ResolvedLink],
    body_links: set[str],
    merged_links: dict[str, str] | None = None,
) -> list[list[str]]:
    remap = merged_links or {}
    seen: set[tuple[str, str]] = set()
    exclusions: list[list[str]] = []
    for item in links:
        if item.parent_name is None:
            continue
        parent_eff = remap.get(item.parent_name, item.parent_name)
        child_eff = remap.get(item.name, item.name)
        if (
            child_eff in body_links
            and parent_eff in body_links
            and child_eff != parent_eff
        ):
            key = (
                (parent_eff, child_eff)
                if parent_eff <= child_eff
                else (child_eff, parent_eff)
            )
            if key not in seen:
                seen.add(key)
                exclusions.append([parent_eff, child_eff])
    return exclusions
