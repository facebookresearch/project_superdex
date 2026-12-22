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

import argparse
import difflib
import json
import logging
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

logger: logging.Logger = logging.getLogger(__name__)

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
MAX_RENDER_PROTRUSION_TOL_M = 0.005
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


def _validate_link_overrides(raw_overrides: dict[str, Any]) -> dict[str, Any]:
    validated: dict[str, Any] = {}
    for link_name, ov in raw_overrides.items():
        if not isinstance(ov, dict):
            raise ValueError(f"linkOverrides.{link_name} must be an object")
        ov_method = ov.get("method")
        if ov_method is not None:
            ov_method_str = str(ov_method)
            if ov_method_str not in _VALID_OVERRIDE_METHODS:
                raise ValueError(
                    f"Invalid override method '{ov_method_str}' for link '{link_name}'"
                )
            if ov_method_str == "none":
                reason = ov.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError(
                        f"Link override for '{link_name}' with method 'none' "
                        "requires a non-empty 'reason'"
                    )
        validated[str(link_name)] = dict(ov)
    return validated


def _parse_recipe_max_prims(
    raw: dict[str, Any], quality: str, preset: dict[str, Any]
) -> dict[str, int]:
    raw_max_prims = raw.get("maxPrimitivesPerLink", {})
    if (
        quality != DEFAULT_QUALITY
        and raw_max_prims
        and set(preset["maxPrimitivesPerLink"]).issubset(raw_max_prims)
    ):
        raise ValueError(
            f"recipe sets quality='{quality}' alongside a full maxPrimitivesPerLink map "
            "that shadows the preset; remove maxPrimitivesPerLink or list only group overrides"
        )
    max_prims = dict(preset["maxPrimitivesPerLink"])
    for grp, cnt in raw_max_prims.items():
        if grp not in _VALID_GROUPS:
            raise ValueError(f"Invalid group '{grp}' in maxPrimitivesPerLink")
        if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 1:
            raise ValueError(
                f"maxPrimitivesPerLink.{grp} must be a positive integer, got {cnt!r}"
            )
        max_prims[str(grp)] = cnt
    return max_prims


def _read_recipe_docs(
    recipe_path: Path | None, existing_out: Path | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    if recipe_path is not None:
        doc = json.loads(recipe_path.read_text())
        if not isinstance(doc, dict):
            raise ValueError(
                f"Recipe file '{recipe_path}' must contain a JSON object, got {type(doc).__name__}"
            )
        inner = doc.get("recipe", doc)
        if not isinstance(inner, dict):
            raise ValueError(
                f"Recipe file '{recipe_path}' field 'recipe' must be a JSON object, "
                f"got {type(inner).__name__}"
            )
        return doc, inner
    if existing_out is not None and existing_out.is_file():
        doc = json.loads(existing_out.read_text())
        if isinstance(doc, dict):
            inner = doc.get("recipe", {})
            return doc, inner if isinstance(inner, dict) else {}
    return {}, {}


def _extract_existing_body_links(top_doc: dict[str, Any]) -> set[str] | None:
    bodies = top_doc.get("bodies")
    if not isinstance(bodies, list):
        return None
    return {
        str(b["link"])
        for b in bodies
        if isinstance(b, dict) and isinstance(b.get("link"), str)
    }


def _parse_self_exclusions(raw: dict[str, Any]) -> list[list[str]]:
    raw_self_exclusions = raw.get("selfExclusions", [])
    if not isinstance(raw_self_exclusions, list):
        raise ValueError("recipe.selfExclusions must be a list of [linkA, linkB] pairs")
    self_exclusions: list[list[str]] = []
    for pair in raw_self_exclusions:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not isinstance(pair[0], str)
            or not isinstance(pair[1], str)
            or not pair[0].strip()
            or not pair[1].strip()
        ):
            raise ValueError(
                f"Each selfExclusions entry must be a 2-element [linkA, linkB] list, got {pair!r}"
            )
        if pair[0] == pair[1]:
            raise ValueError(
                f"selfExclusions entry cannot pair link '{pair[0]}' with itself"
            )
        self_exclusions.append([pair[0], pair[1]])
    return self_exclusions


def _parse_finite_nonneg(
    raw_val: Any, name: str, max_val: float | None = None
) -> float:
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        raise ValueError(f"recipe.{name} must be a number, got {raw_val!r}")
    val = float(raw_val)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"recipe.{name} must be finite and >= 0, got {raw_val!r}")
    if max_val is not None and val > max_val + 1e-12:
        raise ValueError(
            f"recipe.{name}={val!r} must be finite and in [0, {max_val}] m "
            "(hard 5 mm render-protrusion cap)"
        )
    return val


def _load_recipe(recipe_path: Path | None, existing_out: Path | None) -> dict[str, Any]:
    top_doc, raw = _read_recipe_docs(recipe_path, existing_out)

    quality = str(raw.get("quality", DEFAULT_QUALITY))
    if quality not in _VALID_QUALITIES:
        raise ValueError(
            f"Unsupported recipe quality '{quality}'; expected 'default' or 'coarse'"
        )
    preset = QUALITY_PRESETS[quality]

    method = str(raw.get("method", DEFAULT_METHOD))
    if method not in _VALID_METHODS:
        raise ValueError(f"Unsupported recipe method '{method}'")

    max_prims = _parse_recipe_max_prims(raw, quality, preset)
    has_explicit_gain = "volumeGainThreshold" in raw
    gain = _parse_finite_nonneg(
        raw["volumeGainThreshold"]
        if has_explicit_gain
        else preset.get("volumeGainThreshold", DEFAULT_VOLUME_GAIN),
        "volumeGainThreshold",
    )
    tol = _parse_finite_nonneg(
        raw.get("renderProtrusionTolM", DEFAULT_RENDER_TOL_M),
        "renderProtrusionTolM",
        MAX_RENDER_PROTRUSION_TOL_M,
    )
    merge_fixed_raw = raw.get("mergeFixedLinks", False)
    if not isinstance(merge_fixed_raw, bool):
        raise ValueError("recipe.mergeFixedLinks must be a boolean")
    self_exclusion_mode = str(
        raw.get("selfExclusionMode") or top_doc.get("selfExclusionMode") or "pairs"
    )
    if self_exclusion_mode not in _VALID_SELF_EXCLUSION_MODES:
        raise ValueError(
            f"Unsupported selfExclusionMode '{self_exclusion_mode}'; expected 'pairs' or 'all'"
        )
    curated_raw = raw.get("selfExclusionsCurated")
    if curated_raw is not None and not isinstance(curated_raw, bool):
        raise ValueError("recipe.selfExclusionsCurated must be a boolean")
    return {
        "quality": quality,
        "method": method,
        "maxPrimitivesPerLink": max_prims,
        "volumeGainThreshold": gain,
        "renderProtrusionTolM": tol,
        "mergeFixedLinks": merge_fixed_raw,
        "linkGroups": {str(k): str(v) for k, v in raw.get("linkGroups", {}).items()},
        "linkOverrides": _validate_link_overrides(dict(raw.get("linkOverrides", {}))),
        "selfExclusionMode": self_exclusion_mode,
        "selfExclusions": _parse_self_exclusions(raw),
        "selfExclusionsCurated": curated_raw,
        "exclusionReasons": raw.get("exclusionReasons"),
        "_has_explicit_exclusions": "selfExclusions" in raw,
        "_from_existing_out": recipe_path is None
        and existing_out is not None
        and existing_out.is_file(),
        "_existing_body_links": _extract_existing_body_links(top_doc),
        "_has_explicit_quality": "quality" in raw,
        "_has_explicit_gain": has_explicit_gain,
        "_has_explicit_merge_fixed": "mergeFixedLinks" in raw,
    }


def _fit_link_auto(
    vertices: np.ndarray,
    triangles: np.ndarray,
    render_verts: np.ndarray,
    group: str,
    method: str,
    max_prims: int,
    gain: float,
    render_tol: float,
    split_override: int | None,
) -> tuple[list[Primitive], dict[str, Any]]:
    if split_override is not None:
        kind = "sphere" if method == "spheres" else "capsule_only"
        parts, prims = _split(
            vertices, triangles, kind, range(split_override, split_override + 1), 1.0
        )
    elif method == "spheres":
        parts, prims = _split(
            vertices, triangles, "sphere", range(1, max_prims + 1), gain
        )
    elif group == "finger":
        parts, prims = _split(
            vertices, triangles, "capsule", range(1, max_prims + 1), gain
        )
    else:
        kinds = ("sphere", "capsule") if group == "palm" else ("capsule", "sphere")
        counts = range(1, max_prims + 1)
        options = [_split(vertices, triangles, kind, counts, gain) for kind in kinds]
        parts, prims = min(options, key=lambda opt: sum(p.volume for p in opt[1]))

    written = [rounded(p, part) for p, part in zip(prims, parts)]
    base_radii = [w.radius for w in written]

    has_render = len(render_verts) > 0
    before_protrusion: float | None = None
    worst_vertex_before: list[float] | None = None
    grown = False
    if has_render:
        before_val, worst_v = _worst_point(render_verts, written)
        before_protrusion = before_val
        worst_vertex_before = _clean_vec3(worst_v)
        work_parts = [part.copy() for part in parts]
        for _ in range(4):
            cur_excess = max_excess(render_verts, written)
            if cur_excess <= render_tol:
                break
            grown = True
            gaps = np.stack(
                [
                    segment_distances(render_verts, w.start, w.end) - w.radius
                    for w in written
                ]
            )
            owner = gaps.argmin(axis=0)
            outside = gaps.min(axis=0) > 0.0
            work_parts = [
                np.concatenate([part, render_verts[outside & (owner == i)]], axis=0)
                if np.any(outside & (owner == i))
                else part
                for i, part in enumerate(work_parts)
            ]
            written = [rounded(p, part) for p, part in zip(prims, work_parts)]

    after_protrusion: float | None = None
    worst_vertex_after: list[float] | None = None
    if has_render:
        after_val, worst_v_after = _worst_point(render_verts, written)
        after_protrusion = after_val
        worst_vertex_after = _clean_vec3(worst_v_after)
        if after_protrusion > render_tol + 1e-9:
            raise RuntimeError(
                f"Render protrusion {after_protrusion:.6f} m exceeds tolerance {render_tol:.6f} m"
            )

    collision_excess = max_excess(vertices, written)
    if not written or collision_excess > 1e-9:
        raise ValueError(
            f"Auto-fitted primitives fail collision enclosure: "
            f"max excess {collision_excess:.6f} m > 0"
        )

    _, mesh_vol = _hull_points_and_volume(vertices)
    prim_vol = sum(w.volume for w in written)
    inflation = max((w.radius - r0 for w, r0 in zip(written, base_radii)), default=0.0)
    metrics: dict[str, Any] = {
        "primitive_count": len(written),
        "primitive_types": [w.shape for w in written],
        "collision_max_excess_m": _clean_float(collision_excess),
        "render_protrusion_before_m": (
            _clean_float(before_protrusion) if before_protrusion is not None else None
        ),
        "render_protrusion_after_m": (
            _clean_float(after_protrusion) if after_protrusion is not None else None
        ),
        "worst_render_vertex_link_frame": (
            worst_vertex_after
            if worst_vertex_after is not None
            else worst_vertex_before
        ),
        "grown": grown,
        "inflation_m": _clean_float(max(0.0, inflation)),
        "primitive_volume_m3": _clean_float(prim_vol),
        "mesh_volume_m3": _clean_float(mesh_vol),
        "volume_ratio": _clean_float(prim_vol / mesh_vol) if mesh_vol > 0.0 else None,
    }
    return written, metrics


def _manual_primitives_from_override(
    link_name: str, group: str, override: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[Primitive]]:
    bodies: list[dict[str, Any]] = []
    prims: list[Primitive] = []
    for idx, raw in enumerate(override.get("primitives", [])):
        shape = str(raw["shape"])
        name = str(
            raw.get("name") or f"{link_name}_{'s' if shape == 'sphere' else 'c'}{idx}"
        )
        raw_link = raw.get("link")
        if raw_link is not None and str(raw_link) != link_name:
            raise ValueError(
                f"Manual primitive '{name}' under link '{link_name}' cannot claim link '{raw_link}'"
            )
        raw_radius = raw["radius"]
        if isinstance(raw_radius, bool) or not isinstance(raw_radius, (int, float)):
            raise ValueError(
                f"Manual primitive '{name}' radius must be a finite number"
            )
        radius_f = float(raw_radius)
        if not math.isfinite(radius_f) or radius_f <= 0.0:
            raise ValueError(
                f"Manual primitive '{name}' requires finite positive radius"
            )
        radius = _clean_float(radius_f)
        entry: dict[str, Any] = {
            "name": name,
            "link": link_name,
            "group": str(raw.get("group") or group),
            "shape": shape,
            "radius": radius,
        }
        if shape == "sphere":
            center = np.asarray(raw["center"], dtype=np.float64)
            if center.shape != (3,) or not np.all(np.isfinite(center)):
                raise ValueError(
                    f"Manual primitive '{name}' center must be a finite 3-vector"
                )
            entry["center"] = _clean_vec3(center)
            prims.append(Primitive(center, center, radius))
        elif shape == "capsule":
            p0 = np.asarray(raw["p0"], dtype=np.float64)
            p1 = np.asarray(raw["p1"], dtype=np.float64)
            if (
                p0.shape != (3,)
                or p1.shape != (3,)
                or not np.all(np.isfinite(p0))
                or not np.all(np.isfinite(p1))
            ):
                raise ValueError(
                    f"Manual primitive '{name}' p0/p1 must be finite 3-vectors"
                )
            entry["p0"] = _clean_vec3(p0)
            entry["p1"] = _clean_vec3(p1)
            prims.append(Primitive(p0, p1, radius))
        else:
            raise ValueError(
                f"Manual primitive '{name}' has unsupported shape '{shape}'"
            )
        bodies.append(entry)
    return bodies, prims


def _serialize_primitive_body(
    link_name: str, group: str, index: int, prim: Primitive
) -> dict[str, Any]:
    if prim.is_sphere:
        return {
            "name": f"{link_name}_s{index}",
            "link": link_name,
            "group": group,
            "shape": "sphere",
            "center": _clean_vec3(prim.start),
            "radius": _clean_float(prim.radius),
        }
    return {
        "name": f"{link_name}_c{index}",
        "link": link_name,
        "group": group,
        "shape": "capsule",
        "p0": _clean_vec3(prim.start),
        "p1": _clean_vec3(prim.end),
        "radius": _clean_float(prim.radius),
    }


@dataclass
class _AutoLinkData:
    link: ResolvedLink
    group: str
    method: str
    override: dict[str, Any]
    col_verts: np.ndarray
    col_tris: np.ndarray
    ren_verts: np.ndarray


def _compute_fixed_merge_islands(
    links: list[ResolvedLink],
    link_groups: dict[str, str],
    auto_data: dict[str, _AutoLinkData],
    blocked_links: set[str],
) -> tuple[dict[str, list[tuple[str, np.ndarray]]], dict[str, dict[str, Any]]]:
    """Group same-group Hard-joint-connected auto-fit links under their island root."""
    by_name = {item.name: item for item in links}
    islands: dict[str, list[tuple[str, np.ndarray]]] = {}
    merged_links: dict[str, dict[str, Any]] = {}
    for link in links:
        if link.name not in auto_data:
            continue
        group = link_groups[link.name]
        cur = link
        acc = np.eye(4, dtype=np.float64)
        best_root = link.name
        best_tf = acc.copy()
        while cur.joint_type == "Hard" and cur.parent_name is not None:
            parent = by_name.get(cur.parent_name)
            if parent is None:
                break
            if link_groups.get(parent.name) != group or parent.name in blocked_links:
                break
            acc = cur.parent_from_link @ acc
            cur = parent
            if cur.name in auto_data:
                best_root = cur.name
                best_tf = acc.copy()
        islands.setdefault(best_root, []).append((link.name, best_tf))
        if best_root != link.name:
            child_ov = auto_data[link.name].override
            if child_ov.get("method") is not None or child_ov.get("split") is not None:
                raise ValueError(
                    f"Link '{link.name}' would be merged into '{best_root}' by "
                    "mergeFixedLinks, but has its own linkOverrides "
                    f"({sorted(child_ov.keys())}); remove the child override or "
                    f"move it to '{best_root}'"
                )
            merged_links[link.name] = {
                "parent": best_root,
                "parentFromChild": _serialize_se3_record(best_tf),
            }
    return islands, dict(sorted(merged_links.items()))


def _estimate_island_unmerged_primitives(
    members: list[_AutoLinkData],
    recipe: dict[str, Any],
    render_tol: float,
) -> int:
    total = 0
    for item in members:
        max_k = int(recipe["maxPrimitivesPerLink"].get(item.group, 1))
        split_ov = (
            int(item.override["split"])
            if item.override.get("split") is not None
            else None
        )
        if split_ov == 1 or (split_ov is None and max_k <= 1):
            total += 1
            continue
        prims, _ = _fit_link_auto(
            item.col_verts,
            item.col_tris,
            item.ren_verts,
            group=item.group,
            method=item.method,
            max_prims=max_k,
            gain=float(recipe["volumeGainThreshold"]),
            render_tol=render_tol,
            split_override=split_ov,
        )
        total += len(prims)
    return total


def _merge_island_meshes(
    members: list[tuple[_AutoLinkData, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    col_parts: list[np.ndarray] = []
    tri_parts: list[np.ndarray] = []
    ren_parts: list[np.ndarray] = []
    offset = 0
    for item, root_from_link in members:
        verts = _apply_transform(item.col_verts, root_from_link)
        col_parts.append(verts)
        if len(item.col_tris) > 0:
            tri_parts.append(item.col_tris + offset)
        offset += len(verts)
        if len(item.ren_verts) > 0:
            ren_parts.append(_apply_transform(item.ren_verts, root_from_link))
    col_verts = np.concatenate(col_parts, axis=0)
    col_tris = (
        np.concatenate(tri_parts, axis=0)
        if tri_parts
        else np.zeros((0, 3), dtype=np.int64)
    )
    ren_verts = (
        np.concatenate(ren_parts, axis=0)
        if ren_parts
        else np.zeros((0, 3), dtype=np.float64)
    )
    return col_verts, col_tris, ren_verts


def _classify_bot_links(
    links: list[ResolvedLink],
    recipe: dict[str, Any],
    fixed_links: set[str],
) -> tuple[
    dict[str, str],
    dict[str, _AutoLinkData],
    dict[str, tuple[ResolvedLink, str, dict[str, Any]]],
    set[str],
    dict[str, str],
    dict[str, str],
    dict[str, str],
    dict[str, dict[str, list[float]]],
]:
    all_link_groups: dict[str, str] = {}
    resolved_groups: dict[str, str] = {}
    source_mesh_hashes: dict[str, str] = {}
    link_transforms: dict[str, dict[str, list[float]]] = {}
    omitted_links: dict[str, str] = {}
    auto_data: dict[str, _AutoLinkData] = {}
    blocked_from_merge: set[str] = set()
    manual_by_name: dict[str, tuple[ResolvedLink, str, dict[str, Any]]] = {}

    for link in links:
        group = recipe["linkGroups"].get(
            link.name, _infer_link_group(link, fixed_links)
        )
        if group not in _VALID_GROUPS:
            raise ValueError(
                f"Invalid collision group '{group}' for link '{link.name}'"
            )
        all_link_groups[link.name] = group

        override = recipe["linkOverrides"].get(link.name, {})
        link_method = str(override.get("method") or recipe["method"])
        if link_method not in _VALID_OVERRIDE_METHODS:
            raise ValueError(
                f"Invalid override method '{link_method}' for link '{link.name}'"
            )

        if link_method == "none":
            omitted_links[link.name] = str(override["reason"])
            resolved_groups[link.name] = group
            blocked_from_merge.add(link.name)
            if link.shape_path is not None:
                source_mesh_hashes[link.name] = (
                    f"xxh3_64:{compute_link_source_mesh_hash(link.shape_path, link.render_path)}"
                )
                link_transforms[link.name] = dict(link.transform_record)
            continue

        if link_method == "manual":
            if not override.get("primitives"):
                raise ValueError(
                    f"linkOverrides['{link.name}'] with method='manual' requires non-empty "
                    "'primitives' (use method='none' with a 'reason' to omit a link)"
                )
            blocked_from_merge.add(link.name)
            manual_by_name[link.name] = (link, group, override)
            continue

        if link.shape_path is None:
            continue
        col_verts, col_tris = load_collision_mesh(link.shape_path, link.link_from_shape)
        if len(col_verts) == 0:
            raise ValueError(
                f"Link '{link.name}' collision shape '{link.shape_path}' yielded zero "
                "vertices; use linkOverrides method='none' with an explicit reason to omit"
            )
        ren_verts = (
            load_render_vertices(link.render_path, link.link_from_render)
            if link.render_path is not None
            else np.zeros((0, 3), dtype=np.float64)
        )
        auto_data[link.name] = _AutoLinkData(
            link=link,
            group=group,
            method=link_method,
            override=override,
            col_verts=col_verts,
            col_tris=col_tris,
            ren_verts=ren_verts,
        )

    return (
        all_link_groups,
        auto_data,
        manual_by_name,
        blocked_from_merge,
        omitted_links,
        resolved_groups,
        source_mesh_hashes,
        link_transforms,
    )


def _fit_manual_link_body(
    link: ResolvedLink,
    group: str,
    override: dict[str, Any],
    render_tol: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    manual_bodies, manual_prims = _manual_primitives_from_override(
        link.name, group, override
    )
    col_verts = (
        load_collision_mesh(link.shape_path, link.link_from_shape)[0]
        if link.shape_path is not None
        else np.zeros((0, 3), dtype=np.float64)
    )
    ren_verts = (
        load_render_vertices(link.render_path, link.link_from_render)
        if link.render_path is not None
        else np.zeros((0, 3), dtype=np.float64)
    )
    col_excess = max_excess(col_verts, manual_prims) if len(col_verts) > 0 else 0.0
    if col_excess > 1e-9:
        raise RuntimeError(
            f"Manual primitives on link '{link.name}' fail collision enclosure: "
            f"max excess {col_excess:.6f} m > 0"
        )
    ren_after, worst_ren = (
        _worst_point(ren_verts, manual_prims) if len(ren_verts) > 0 else (None, None)
    )
    if ren_after is not None and ren_after > render_tol + 1e-9:
        raise RuntimeError(
            f"Manual primitives on link '{link.name}' render protrusion "
            f"{ren_after:.6f} m exceeds tolerance {render_tol:.6f} m"
        )
    mesh_hash = (
        f"xxh3_64:{compute_link_source_mesh_hash(link.shape_path, link.render_path)}"
    )
    _, mesh_vol = _hull_points_and_volume(col_verts)
    prim_vol = sum(p.volume for p in manual_prims)
    metric = {
        "link": link.name,
        "group": group,
        "primitive_count": len(manual_prims),
        "primitive_types": [p.shape for p in manual_prims],
        "collision_max_excess_m": _clean_float(col_excess),
        "render_protrusion_before_m": (
            _clean_float(ren_after) if ren_after is not None else None
        ),
        "render_protrusion_after_m": (
            _clean_float(ren_after) if ren_after is not None else None
        ),
        "worst_render_vertex_link_frame": (
            _clean_vec3(worst_ren) if worst_ren is not None else None
        ),
        "grown": False,
        "inflation_m": 0.0,
        "primitive_volume_m3": _clean_float(prim_vol),
        "mesh_volume_m3": _clean_float(mesh_vol),
        "volume_ratio": (_clean_float(prim_vol / mesh_vol) if mesh_vol > 0.0 else None),
    }
    return manual_bodies, metric, mesh_hash


def _fit_auto_island_body(
    link_name: str,
    root_item: _AutoLinkData,
    members: list[tuple[_AutoLinkData, np.ndarray]],
    recipe: dict[str, Any],
    render_tol: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(members) == 1:
        col_verts, col_tris, ren_verts = (
            root_item.col_verts,
            root_item.col_tris,
            root_item.ren_verts,
        )
    else:
        col_verts, col_tris, ren_verts = _merge_island_meshes(members)
    max_k = int(recipe["maxPrimitivesPerLink"].get(root_item.group, 1))
    split_raw = root_item.override.get("split")
    if split_raw is not None:
        if (
            isinstance(split_raw, bool)
            or not isinstance(split_raw, int)
            or split_raw < 1
        ):
            raise ValueError(
                f"linkOverrides.{link_name}.split must be a positive integer, got {split_raw!r}"
            )
        split_override: int | None = split_raw
    else:
        split_override = None
    written_prims, link_metrics = _fit_link_auto(
        col_verts,
        col_tris,
        ren_verts,
        group=root_item.group,
        method=root_item.method,
        max_prims=max_k,
        gain=float(recipe["volumeGainThreshold"]),
        render_tol=render_tol,
        split_override=split_override,
    )
    island_bodies = [
        _serialize_primitive_body(link_name, root_item.group, idx, prim)
        for idx, prim in enumerate(written_prims)
    ]
    metric_entry: dict[str, Any] = {
        "link": link_name,
        "group": root_item.group,
        **link_metrics,
    }
    if len(members) > 1:
        merged_children = sorted(
            m.link.name for m, _ in members if m.link.name != link_name
        )
        unmerged_prims = _estimate_island_unmerged_primitives(
            [m for m, _ in members], recipe, render_tol
        )
        metric_entry["merged_children"] = merged_children
        metric_entry["saved_primitives"] = max(0, unmerged_prims - len(written_prims))
    return island_bodies, metric_entry


def _resolve_self_exclusions(
    links: list[ResolvedLink],
    recipe: dict[str, Any],
    body_links: set[str],
    all_fit_links: set[str],
    merged_parents: dict[str, str],
) -> list[list[str]]:
    if str(recipe["selfExclusionMode"]) == "all":
        return []
    current_defaults = _default_self_exclusions(links, body_links, merged_parents)
    current_default_set = {tuple(sorted(pair)) for pair in current_defaults}
    unmerged_default_set = {
        tuple(sorted(pair))
        for pair in _default_self_exclusions(links, all_fit_links, {})
    }
    existing_exclusions = {tuple(sorted(pair)) for pair in recipe["selfExclusions"]}
    prev_body_links = recipe.get("_existing_body_links")
    candidate_default_sets = [current_default_set, unmerged_default_set]
    if prev_body_links:
        candidate_default_sets.append(
            {
                tuple(sorted(pair))
                for pair in _default_self_exclusions(links, prev_body_links, {})
            }
        )
        candidate_default_sets.append(
            {
                tuple(sorted(pair))
                for pair in _default_self_exclusions(
                    links, prev_body_links, merged_parents
                )
            }
        )
    # If a link was removed, also recognize existing defaults restricted to the surviving links.
    pruned_existing_set = {
        pair
        for pair in existing_exclusions
        if pair[0] in body_links and pair[1] in body_links
    }
    # Explicit generated-vs-curated policy derived from actual parent-link topology (never guessing
    # from mesh-local transforms):
    # - selfExclusionsCurated == False: always regenerate adjacency from current parent links.
    # - selfExclusionsCurated == True or explicit --recipe or exclusionReasons: preserve curated
    #   exclusions (including curated []) across mesh-only edits.
    # - Unmarked existing sidecar: regenerate when exclusions match auto defaults (or pruned defaults
    #   after link addition/removal); preserve pure hand-trimmed subsets of current defaults (incl.
    #   []); refuse ambiguous non-adjacent pairs (e.g. stale pairs after reparenting A->B->C to
    #   A->{B,C}) so callers pass an explicit --recipe or selfExclusionsCurated flag.
    curated_flag = recipe.get("selfExclusionsCurated")
    if not recipe["_has_explicit_exclusions"] or curated_flag is False:
        recipe["_resolved_curated"] = False
        return current_defaults
    if (
        recipe["_from_existing_out"]
        and curated_flag is None
        and recipe["exclusionReasons"] is None
    ):
        is_round_tripped_defaults = existing_exclusions in candidate_default_sets or (
            prev_body_links is not None
            and prev_body_links != body_links
            and pruned_existing_set == current_default_set
        )
        if is_round_tripped_defaults:
            recipe["_resolved_curated"] = False
            return current_defaults
        non_adjacent = sorted(existing_exclusions - current_default_set)
        if non_adjacent:
            raise ValueError(
                f"Ambiguous legacy selfExclusions in existing output: pair {list(non_adjacent[0])} "
                "is not parent-child adjacent in the current link topology and "
                "recipe.selfExclusionsCurated is unset; pass --recipe or set "
                "recipe.selfExclusionsCurated explicitly"
            )
    recipe["_resolved_curated"] = True
    cleaned: list[list[str]] = []
    for pair in recipe["selfExclusions"]:
        if pair[0] == pair[1]:
            raise ValueError(
                f"selfExclusions entry cannot pair link '{pair[0]}' with itself"
            )
        for side in pair:
            if side in merged_parents:
                raise ValueError(
                    f"selfExclusions references link '{side}' which was merged "
                    f"into '{merged_parents[side]}' by mergeFixedLinks"
                )
            if side not in body_links:
                raise ValueError(
                    f"selfExclusions references unknown link '{side}' "
                    "(not present in fitted body links)"
                )
        cleaned.append(pair)
    return cleaned


def _build_output_recipe(
    recipe: dict[str, Any],
    render_tol: float,
    resolved_groups: dict[str, str],
    self_exclusions: list[list[str]],
) -> dict[str, Any]:
    self_exclusion_mode = str(recipe["selfExclusionMode"])
    out_recipe: dict[str, Any] = {
        "method": recipe["method"],
        "renderProtrusionTolM": render_tol,
        "linkGroups": resolved_groups,
        "selfExclusions": self_exclusions,
    }
    if recipe["quality"] == DEFAULT_QUALITY:
        out_recipe["maxPrimitivesPerLink"] = recipe["maxPrimitivesPerLink"]
    else:
        preset_mp = QUALITY_PRESETS[recipe["quality"]]["maxPrimitivesPerLink"]
        mp_overrides = {
            k: v
            for k, v in recipe["maxPrimitivesPerLink"].items()
            if preset_mp.get(k) != v
        }
        if mp_overrides:
            out_recipe["maxPrimitivesPerLink"] = mp_overrides
    if recipe["quality"] != DEFAULT_QUALITY or recipe["_has_explicit_quality"]:
        out_recipe["quality"] = recipe["quality"]
    if recipe["quality"] != "coarse" or recipe["_has_explicit_gain"]:
        out_recipe["volumeGainThreshold"] = recipe["volumeGainThreshold"]
    if recipe["mergeFixedLinks"] or recipe["_has_explicit_merge_fixed"]:
        out_recipe["mergeFixedLinks"] = recipe["mergeFixedLinks"]
    if self_exclusion_mode != "pairs":
        out_recipe["selfExclusionMode"] = self_exclusion_mode
    return out_recipe


def fit_golden_bot_collision(  # noqa: C901
    bot_path: Path,
    recipe_path: Path | None = None,
    existing_out: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit deterministic golden_collision/1 document and per-link metrics for bot_path."""
    links = load_golden_bot_links(bot_path)
    recipe = _load_recipe(recipe_path, existing_out)
    fixed_links = _compute_fixed_links(links)
    render_tol = float(recipe["renderProtrusionTolM"])

    (
        all_link_groups,
        auto_data,
        manual_by_name,
        blocked_from_merge,
        omitted_links,
        resolved_groups,
        source_mesh_hashes,
        link_transforms,
    ) = _classify_bot_links(links, recipe, fixed_links)

    if recipe["mergeFixedLinks"]:
        islands, merged_links = _compute_fixed_merge_islands(
            links, all_link_groups, auto_data, blocked_from_merge
        )
    else:
        islands = {name: [(name, np.eye(4, dtype=np.float64))] for name in auto_data}
        merged_links = {}

    bodies: list[dict[str, Any]] = []
    metrics_list: list[dict[str, Any]] = []
    body_links: set[str] = set()

    for link in links:
        if link.name in manual_by_name:
            _, group, override = manual_by_name[link.name]
            resolved_groups[link.name] = group
            manual_bodies, metric, mesh_hash = _fit_manual_link_body(
                link, group, override, render_tol
            )
            bodies.extend(manual_bodies)
            body_links.add(link.name)
            source_mesh_hashes[link.name] = mesh_hash
            link_transforms[link.name] = dict(link.transform_record)
            metrics_list.append(metric)
            continue

        island_entries = islands.get(link.name)
        if not island_entries:
            continue
        root_item = auto_data[link.name]
        members = [(auto_data[name], tf) for name, tf in island_entries]
        island_bodies, metric_entry = _fit_auto_island_body(
            link.name, root_item, members, recipe, render_tol
        )
        bodies.extend(island_bodies)
        body_links.add(link.name)
        for member_item, _ in members:
            mlink = member_item.link
            resolved_groups[mlink.name] = member_item.group
            source_mesh_hashes[mlink.name] = (
                f"xxh3_64:{compute_link_source_mesh_hash(mlink.shape_path, mlink.render_path)}"
            )
            link_transforms[mlink.name] = dict(mlink.transform_record)
        metrics_list.append(metric_entry)

    merged_parents = {
        child: str(info["parent"]) for child, info in merged_links.items()
    }
    self_exclusion_mode = str(recipe["selfExclusionMode"])
    self_exclusions = _resolve_self_exclusions(
        links, recipe, body_links, set(auto_data) | set(manual_by_name), merged_parents
    )
    out_recipe = _build_output_recipe(
        recipe, render_tol, resolved_groups, self_exclusions
    )
    if recipe.get("_resolved_curated") and recipe["exclusionReasons"] is None:
        out_recipe["selfExclusionsCurated"] = True
    if recipe["linkOverrides"]:
        out_recipe["linkOverrides"] = recipe["linkOverrides"]
    if recipe["exclusionReasons"] is not None:
        out_recipe["exclusionReasons"] = recipe["exclusionReasons"]

    golden_bot_ref = _unresolve_bot_path(bot_path)
    document: dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION,
        "goldenBot": golden_bot_ref,
        "recipe": out_recipe,
        "provenance": {
            "generatorVersion": GENERATOR_VERSION,
            "goldenBot": golden_bot_ref,
            "linkTransforms": link_transforms,
            "sourceMeshHash": source_mesh_hashes,
        },
        "bodies": bodies,
    }
    if merged_links:
        document["mergedLinks"] = merged_links
    if omitted_links:
        document["omittedLinks"] = dict(sorted(omitted_links.items()))
    if self_exclusion_mode != "pairs":
        document["selfExclusionMode"] = self_exclusion_mode
        document["selfExclusions"] = []
    for metric in metrics_list:
        col_ex = metric.get("collision_max_excess_m")
        if col_ex is not None and float(col_ex) > 1e-9:
            raise RuntimeError(
                f"Link '{metric['link']}' violates collision enclosure: "
                f"collision_max_excess_m={col_ex} > 0"
            )
        ren_after = metric.get("render_protrusion_after_m")
        if (
            ren_after is not None
            and float(ren_after) > MAX_RENDER_PROTRUSION_TOL_M + 1e-9
        ):
            raise RuntimeError(
                f"Link '{metric['link']}' violates hard {MAX_RENDER_PROTRUSION_TOL_M} m "
                f"render-protrusion cap: render_protrusion_after_m={ren_after}"
            )
    return document, metrics_list


def _json_diffs_within_tol(
    actual: Any, expected: Any, tol: float, path: str = "$"
) -> list[str]:
    """Compare two JSON-decoded structures: keys/strings/bools exact, numbers within tol."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return (
            []
            if type(actual) is type(expected) and actual == expected
            else [f"{path}: {actual!r} != {expected!r}"]
        )
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        a_f, e_f = float(actual), float(expected)
        ok = math.isfinite(a_f) and math.isfinite(e_f) and abs(a_f - e_f) <= tol
        return (
            []
            if ok
            else [
                f"{path}: {a_f!r} != {e_f!r} (diff={abs(a_f - e_f):.3e} > tol={tol:.3e})"
            ]
        )
    if type(actual) is not type(expected):
        return [f"{path}: type {type(actual).__name__} != {type(expected).__name__}"]
    if isinstance(actual, dict):
        a_keys, e_keys = set(actual.keys()), set(expected.keys())
        diffs = [f"{path}.{k}: missing key" for k in sorted(e_keys - a_keys)]
        diffs += [f"{path}.{k}: unexpected key" for k in sorted(a_keys - e_keys)]
        for k in sorted(a_keys & e_keys):
            diffs.extend(
                _json_diffs_within_tol(actual[k], expected[k], tol, f"{path}.{k}")
            )
        return diffs
    if isinstance(actual, list):
        if len(actual) != len(expected):
            return [f"{path}: length {len(actual)} != {len(expected)}"]
        return [
            d
            for idx, (a_i, e_i) in enumerate(zip(actual, expected))
            for d in _json_diffs_within_tol(a_i, e_i, tol, f"{path}[{idx}]")
        ]
    return [] if actual == expected else [f"{path}: {actual!r} != {expected!r}"]


def _default_output_path(bot_path: Path) -> Path:
    name = bot_path.name
    if name.endswith(".superdex_bot"):
        return bot_path.with_name(
            name[: -len(".superdex_bot")] + ".golden_collision.json"
        )
    return bot_path.with_suffix(".golden_collision.json")


fit_bot_collision = fit_golden_bot_collision


def serialize_golden_collision(document: dict[str, Any]) -> str:
    return json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n"


def run_cli(argv: list[str] | None = None) -> int:  # noqa: C901
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Deterministically fit sibling *.golden_collision.json from a *.superdex_bot."
    )
    parser.add_argument(
        "bot",
        type=Path,
        help="Path to the input *.superdex_bot file.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output *.golden_collision.json path (default: sibling of bot).",
    )
    parser.add_argument(
        "--recipe",
        type=Path,
        default=None,
        help="Optional JSON file containing a recipe (or golden_collision document with recipe).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the existing output file matches the deterministic fit; exit non-zero if stale.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.0,
        help="Numeric tolerance for --check comparison (0.0 requires byte-identical JSON; e.g. 2e-6).",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=None,
        help="Optional JSON path to write per-link collision/render fit metrics.",
    )
    args = parser.parse_args(argv)

    if not math.isfinite(args.tol) or args.tol < 0.0:
        logger.error("--tol must be finite and non-negative, got %r", args.tol)
        return 2
    if args.tol != 0.0 and not args.check:
        logger.error("--tol may only be passed with --check")
        return 2

    if args.check and args.metrics_out is not None:
        logger.error(
            "--metrics-out cannot be combined with --check (check mode must not write)"
        )
        return 2

    bot_path: Path = args.bot
    if not bot_path.is_file():
        logger.error("Bot file not found: %s", bot_path)
        return 2
    out_path: Path = (
        args.out if args.out is not None else _default_output_path(bot_path)
    )

    def _same_file_or_path(a: Path, b: Path) -> bool:
        if a.resolve() == b.resolve():
            return True
        if a.exists() and b.exists():
            try:
                return a.samefile(b)
            except OSError:
                return False
        return False

    input_paths = [bot_path]
    if args.recipe is not None:
        input_paths.append(args.recipe)
    for label, candidate in (("--out", out_path), ("--metrics-out", args.metrics_out)):
        if candidate is not None and any(
            _same_file_or_path(candidate, inp) for inp in input_paths
        ):
            logger.error("%s (%s) must not alias an input file", label, candidate)
            return 2
    if args.metrics_out is not None and _same_file_or_path(args.metrics_out, out_path):
        logger.error(
            "--metrics-out (%s) must not alias --out (%s)", args.metrics_out, out_path
        )
        return 2

    document, metrics = fit_golden_bot_collision(
        bot_path,
        recipe_path=args.recipe,
        existing_out=out_path if out_path.is_file() else None,
    )
    # Resolve ONLY the top-level bot's own explicitly declared controllerCollision sidecar (if any);
    # never exempt attached sub-bots' collision sidecars, --recipe, or any other JSON dependency.
    own_declared_sidecar: Path | None = None
    try:
        top_bot_doc = json.loads(bot_path.read_text(encoding="utf-8"))
    except Exception:
        top_bot_doc = None
    if isinstance(top_bot_doc, dict):
        own_col_ref = top_bot_doc.get("controllerCollision")
        if isinstance(own_col_ref, str) and own_col_ref.strip():
            own_superdex_root = _find_superdex_root(bot_path)
            if own_col_ref.startswith("//") and own_superdex_root is not None:
                own_declared_sidecar = (own_superdex_root / own_col_ref[2:]).resolve()
            else:
                own_declared_sidecar = (
                    bot_path.resolve().parent / own_col_ref
                ).resolve()

    # Protect every actual resolved bot dependency (native collect_bot_files graph + actual link
    # collision/render meshes + recipe) against overwrite by --out or --metrics-out. Preserve only
    # the top-level bot's own explicitly declared controllerCollision target on round-trip writes.
    resolved_deps: list[Path] = list(input_paths)
    try:
        for dep_str in bots.collect_bot_files(str(bot_path.resolve())):
            if dep_str:
                resolved_deps.append(Path(dep_str))
    except Exception:
        # First-time generation before own_declared_sidecar exists on disk: walk bot base/attach
        # references directly alongside actual resolved link mesh paths below.
        superdex_root = _find_superdex_root(bot_path)
        seen_bots: set[Path] = set()
        queue: list[Path] = [bot_path.resolve()]
        while queue:
            cur = queue.pop()
            if cur in seen_bots or not cur.is_file():
                continue
            seen_bots.add(cur)
            resolved_deps.append(cur)
            try:
                cur_doc = json.loads(cur.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(cur_doc, dict):
                refs: list[str] = []
                for key in ("base", "controllerCollision"):
                    val = cur_doc.get(key)
                    if isinstance(val, str) and val:
                        refs.append(val)
                for mod in cur_doc.get("modifications") or []:
                    if isinstance(mod, dict):
                        for body in mod.values():
                            if isinstance(body, dict) and isinstance(
                                body.get("path"), str
                            ):
                                refs.append(body["path"])
                for ref in refs:
                    if ref.startswith("//") and superdex_root is not None:
                        target = (superdex_root / ref[2:]).resolve()
                    else:
                        target = (cur.parent / ref).resolve()
                    if target.suffix == ".superdex_bot":
                        queue.append(target)
                    elif target.is_file():
                        resolved_deps.append(target)
    for rlink in load_bot_links(bot_path):
        if rlink.shape_path is not None:
            resolved_deps.append(rlink.shape_path)
        if rlink.render_path is not None:
            resolved_deps.append(rlink.render_path)
    if not args.check:
        for label, candidate in (
            ("--out", out_path),
            ("--metrics-out", args.metrics_out),
        ):
            if candidate is None:
                continue
            if candidate.is_symlink():
                logger.error(
                    "%s (%s) must not be a symlink in write mode", label, candidate
                )
                return 2
            if candidate.exists() and candidate.stat().st_nlink > 1:
                logger.error(
                    "%s (%s) must not be a hardlinked alias (st_nlink > 1) in write mode",
                    label,
                    candidate,
                )
                return 2
    # Authorize exemption ONLY on exact resolved path identity for the top-level bot's own declared
    # controllerCollision target, requiring any existing writable file to match document["goldenBot"]
    # (never via samefile); keep samefile strictly for protection below.
    out_resolved = out_path.resolve()
    owns_output = out_resolved == own_declared_sidecar
    if owns_output and not args.check and out_path.is_file():
        try:
            prior = json.loads(out_path.read_text())
        except (OSError, ValueError):
            prior = None
        owns_output = (
            isinstance(prior, dict) and prior.get("goldenBot") == document["goldenBot"]
        )
    out_protected_deps = [
        dep
        for dep in resolved_deps
        if not (owns_output and dep.resolve() == out_resolved)
    ]
    if any(_same_file_or_path(out_path, dep) for dep in out_protected_deps):
        logger.error(
            "--out (%s) must not alias any resolved input dependency", out_path
        )
        return 2
    if args.metrics_out is not None and any(
        _same_file_or_path(args.metrics_out, dep) for dep in (*resolved_deps, out_path)
    ):
        logger.error(
            "--metrics-out (%s) must not alias --out or any resolved input dependency",
            args.metrics_out,
        )
        return 2
    serialized = serialize_golden_collision(document)
    serialized_bytes = serialized.encode("utf-8")

    merged_map: dict[str, dict[str, Any]] = document.get("mergedLinks", {})
    omitted_map: dict[str, str] = document.get("omittedLinks", {})
    saved_primitives = sum(int(m.get("saved_primitives", 0)) for m in metrics)

    def _write_metrics() -> None:
        if args.metrics_out is None:
            return
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_payload: dict[str, Any] = {
            "goldenBot": document["goldenBot"],
            "links": metrics,
        }
        if merged_map:
            metrics_payload["merge_summary"] = {
                "merged_links": len(merged_map),
                "saved_primitives": saved_primitives,
                "merged_map": merged_map,
            }
        if omitted_map:
            metrics_payload["omitted_links"] = omitted_map
        args.metrics_out.write_text(
            json.dumps(metrics_payload, sort_keys=True, indent=2, allow_nan=False)
            + "\n"
        )

    def _log_merge_and_omissions() -> None:
        if merged_map:
            logger.info(
                "  mergeFixedLinks: merged %d links -> saved %d primitives",
                len(merged_map),
                saved_primitives,
            )
        for omitted_link, reason in sorted(omitted_map.items()):
            logger.info("  omitted link '%s': %s", omitted_link, reason)

    if args.check:
        if not out_path.is_file():
            logger.error("Missing collision file: %s", out_path)
            return 1
        existing_bytes = out_path.read_bytes()
        if args.tol == 0.0:
            if existing_bytes != serialized_bytes:
                existing = existing_bytes.decode("utf-8", errors="replace")
                diff = "".join(
                    difflib.unified_diff(
                        existing.splitlines(keepends=True),
                        serialized.splitlines(keepends=True),
                        fromfile=str(out_path),
                        tofile=f"{out_path} (expected)",
                    )
                )
                logger.error("Stale collision file %s:\n%s", out_path, diff[:4000])
                return 1
        else:
            existing = existing_bytes.decode("utf-8")
            existing_doc = json.loads(existing)
            semantic_errors: list[str] = []
            if isinstance(existing_doc, dict) and isinstance(
                existing_doc.get("bodies"), list
            ):
                for b_idx, body in enumerate(existing_doc["bodies"]):
                    if not isinstance(body, dict):
                        semantic_errors.append(f"$.bodies[{b_idx}]: not an object")
                        continue
                    rad = body.get("radius")
                    if rad is not None and (
                        isinstance(rad, bool)
                        or not isinstance(rad, (int, float))
                        or not math.isfinite(float(rad))
                        or float(rad) <= 0.0
                    ):
                        semantic_errors.append(
                            f"$.bodies[{b_idx}].radius must be finite and > 0, got {rad!r}"
                        )
                    he = body.get("halfExtents")
                    if he is not None and (
                        not isinstance(he, list)
                        or len(he) != 3
                        or any(
                            isinstance(x, bool)
                            or not isinstance(x, (int, float))
                            or not math.isfinite(float(x))
                            or float(x) <= 0.0
                            for x in he
                        )
                    ):
                        semantic_errors.append(
                            f"$.bodies[{b_idx}].halfExtents must be 3 finite positive numbers"
                        )
            diffs = semantic_errors + _json_diffs_within_tol(
                existing_doc, json.loads(serialized), args.tol
            )
            if diffs:
                logger.error(
                    "Stale collision file %s (tol=%.3e):\n%s",
                    out_path,
                    args.tol,
                    "\n".join(diffs[:50]),
                )
                return 1
        logger.info(
            "OK: %s is up to date (%d bodies)", out_path, len(document["bodies"])
        )
        _log_merge_and_omissions()
        return 0

    _write_metrics()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(serialized_bytes)
    logger.info(
        "Wrote %s (%d bodies across %d links)",
        out_path,
        len(document["bodies"]),
        len(metrics),
    )
    _log_merge_and_omissions()
    return 0


def main(argv: list[str] | None = None) -> None:
    raise SystemExit(run_cli(argv))


if __name__ == "__main__":
    main()
