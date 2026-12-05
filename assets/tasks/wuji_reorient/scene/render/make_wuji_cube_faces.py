#!/usr/bin/env python3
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

"""Writes wuji_cube_faces.glb: a unit cube (1 x 1 x 1, centred) with one colour per face and dark chamfered edges,
so the Wuji reorientation cube's orientation reads in viewers and clips. The prefab scales it to the cube's 54 mm.

Face colours are those of the clip tool's Wuji goal cube (meshcat_page.colored_cube):
+X red, -X cyan, +Y green, -Y magenta, +Z blue, -Z yellow. Plain base colours (no textures), so tools that read
base colours only draw them. Written in glTF's Y-up axes: a Mochi (Z-up) point (x, y, z) is glTF (x, z, -y).

Usage: python3 make_wuji_cube_faces.py OUT.glb   (needs numpy and trimesh)
"""

import sys

import numpy as np
import trimesh

CHAMFER = 0.06  # of the edge length: 3.2 mm on the 54 mm cube
FACES = {  # (axis, sign): sRGB
    (0, 1): (230, 40, 40),
    (0, -1): (40, 200, 220),
    (1, 1): (40, 190, 60),
    (1, -1): (220, 60, 200),
    (2, 1): (40, 80, 230),
    (2, -1): (240, 210, 40),
}
EDGE = (38, 40, 44)


def linear(srgb):
    c = np.asarray(srgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def main(out):
    h, i = 0.5, 0.5 - CHAMFER
    pts = []
    for ax in range(3):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    p = [sx * i, sy * i, sz * i]
                    p[ax] = (sx, sy, sz)[ax] * h
                    pts.append(p)
    hull = trimesh.convex.convex_hull(np.array(pts))
    normals = hull.face_normals
    groups = {}
    for f, n in enumerate(normals):
        ax = int(np.argmax(np.abs(n)))
        key = (ax, int(np.sign(n[ax]))) if abs(n[ax]) > 0.999 else "edge"
        groups.setdefault(key, []).append(f)
    scene = trimesh.Scene()
    to_gltf = np.array(
        [[1, 0, 0], [0, 0, 1], [0, -1, 0]], float
    )  # Mochi (x, y, z) -> glTF (x, z, -y)
    for key, faces in sorted(groups.items(), key=lambda kv: str(kv[0])):
        sub = hull.submesh([faces], append=True)
        sub.vertices = sub.vertices @ to_gltf.T
        rgb = EDGE if key == "edge" else FACES[key]
        name = (
            "edge"
            if key == "edge"
            else f"face_{'xyz'[key[0]]}{'+' if key[1] > 0 else '-'}"
        )
        sub.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name=name,
                baseColorFactor=[*linear(rgb), 1.0],
                metallicFactor=0.0,
                roughnessFactor=0.6,
            )
        )
        scene.add_geometry(sub, node_name=name, geom_name=name)
    data = scene.export(file_type="glb")
    with open(out, "wb") as fh:
        fh.write(data)
    print(
        f"wrote {out}: {len(groups)} materials, {len(hull.faces)} triangles, {len(data)} bytes"
    )


if __name__ == "__main__":
    main(sys.argv[1])
