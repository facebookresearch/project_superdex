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

"""The visual meshes (`renderModel` GLBs) for the meshcat clips.

recorded(actor) reads the render model superdex_clip recorded for an actor of its meta.json.
links(bot_file) resolves a .superdex_bot (its `base`, AttachBot, AttachLink and ReplaceLink
modifications) to {link name: Model or None}. parts(model) loads its GLB as
[(positions, triangles, rgb)] per material, in the link's frame: like the engine, it converts
glTF's Y-up to Z-up ((x, -z, y), checked against the collision meshes), then applies the link's
renderModelScale, renderModelRotation and renderModelTranslation. A part's colour is its material's
baseColorFactor times the mean texel of its baseColorTexture (sRGB decoded to linear), either one
alone when the other is missing or unreadable (with a warning); the page draws one colour per part, not the texture.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import struct
import urllib.parse
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

logger: logging.Logger = logging.getLogger(__name__)

# `//` paths are relative to the folder of the nearest `.superdex_root` above the file (the bots root for a
# bot under assets/bots, the tasks root for a task's scene). `@tag/` paths are relative to a tag's folder,
# which that `.superdex_root` names (as task bots and scenes write them, e.g. `@bots`). Both as the engine
# resolves them (superdex_robotics file_utils ResolveBotPath).
_ROOT_MARKER = ".superdex_root"
_COMPONENTS = {
    5120: (np.int8, 1),
    5121: (np.uint8, 1),
    5122: (np.int16, 2),
    5123: (np.uint16, 2),
    5125: (np.uint32, 4),
    5126: (np.float32, 4),
}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _root_folder(owner: str) -> str:
    folder = os.path.dirname(os.path.abspath(owner))
    while not os.path.isfile(os.path.join(folder, _ROOT_MARKER)):
        if folder == os.path.dirname(folder):
            raise FileNotFoundError(f"no {_ROOT_MARKER} above {owner}")
        folder = os.path.dirname(folder)
    return folder


def _tag_folder(owner: str, tag: str) -> str:
    folder = _root_folder(owner)
    text = Path(folder, _ROOT_MARKER).read_text(encoding="utf-8")
    tags = json.loads(text) if text.strip() else {}
    if tag not in tags:
        raise KeyError(f"{tag} is not a tag of {os.path.join(folder, _ROOT_MARKER)}")
    return os.path.normpath(os.path.join(folder, tags[tag]))


def _resolve(owner: str, path: str) -> str:
    if path.startswith("@"):
        tag, _, rest = path.partition("/")
        return os.path.join(_tag_folder(owner, tag), rest)
    if path.startswith("//"):
        return os.path.join(_root_folder(owner), path[2:])
    return os.path.normpath(os.path.join(os.path.dirname(owner), path))


class Model(NamedTuple):
    glb: str
    rotation: tuple[float, float, float, float]
    translation: tuple[float, float, float]
    scale: tuple[float, float, float]


def _model(owner: str, link: dict) -> Model | None:
    model = link.get("renderModel")
    if not model:
        return None
    return Model(
        _resolve(owner, model),
        tuple(link.get("renderModelRotation", (0.0, 0.0, 0.0, 1.0))),
        tuple(link.get("renderModelTranslation", (0.0, 0.0, 0.0))),
        tuple(link.get("renderModelScale", (1.0, 1.0, 1.0))),
    )


def recorded(actor: dict) -> Model | None:
    """The render model superdex_clip recorded for a meta.json actor (its "renderModel": the file and
    the model's rotation, translation and scale in the actor's frame), or None."""
    model = actor.get("renderModel")
    if not model:
        return None
    return Model(
        model["file"],
        tuple(model["rotation"]),
        tuple(model["translation"]),
        tuple(model["scale"]),
    )


def links(bot: str) -> dict[str, Model | None]:
    spec = json.loads(Path(bot).read_text(encoding="utf-8"))
    out: dict[str, Model | None] = (
        links(_resolve(bot, spec["base"])) if "base" in spec else {}
    )
    for link in spec.get("links", []):
        out[link["name"]] = _model(bot, link)
    for modification in spec.get("modifications", []):
        for kind, value in modification.items():
            if not value.get("enabled", True):
                continue
            if kind == "AttachBot":
                out.update(links(_resolve(bot, value["path"])))
            elif kind in ("AttachLink", "ReplaceLink"):
                out[value["link"]["name"]] = _model(bot, value["link"])
    return out


def _rotation(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], np.float64).reshape(4, 4).T
    m = np.eye(4)
    if "scale" in node:
        m = np.diag([*node["scale"], 1.0]) @ m
    if "rotation" in node:
        rot = np.eye(4)
        rot[:3, :3] = _rotation(node["rotation"])
        m = rot @ m
    if "translation" in node:
        t = np.eye(4)
        t[:3, 3] = node["translation"]
        m = t @ m
    return m


def parts(  # noqa: C901
    model: Model,
) -> list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]]:
    data = Path(model.glb).read_bytes()
    length = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20 : 20 + length])
    offset = 20 + length
    binary = data[
        offset + 8 : offset + 8 + struct.unpack("<I", data[offset : offset + 4])[0]
    ]

    def accessor(index: int) -> np.ndarray:
        a = gltf["accessors"][index]
        view = gltf["bufferViews"][a["bufferView"]]
        dtype, size = _COMPONENTS[a["componentType"]]
        width = _WIDTH[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride", size * width)
        if stride == size * width:
            return np.frombuffer(binary, dtype, a["count"] * width, start).reshape(
                a["count"], width
            )
        rows = [
            np.frombuffer(binary, dtype, width, start + i * stride)
            for i in range(a["count"])
        ]
        return np.stack(rows)

    groups: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def visit(index: int, parent: np.ndarray) -> None:
        node = gltf["nodes"][index]
        world = parent @ _matrix(node)
        if "mesh" in node:
            for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
                if primitive.get("mode", 4) != 4:
                    continue
                positions = accessor(primitive["attributes"]["POSITION"]).astype(
                    np.float64
                )
                positions = positions @ world[:3, :3].T + world[:3, 3]
                if "indices" in primitive:
                    triangles = (
                        accessor(primitive["indices"]).reshape(-1, 3).astype(np.int64)
                    )
                else:
                    triangles = np.arange(len(positions)).reshape(-1, 3)
                groups.setdefault(primitive.get("material", -1), []).append(
                    (positions, triangles)
                )
        for child in node.get("children", []):
            visit(child, world)

    scene = gltf["scenes"][gltf.get("scene", 0)]
    for root in scene["nodes"]:
        visit(root, np.eye(4))
    out = []
    for material, pieces in groups.items():
        positions, triangles, base = [], [], 0
        for p, t in pieces:
            positions.append(p)
            triangles.append(t + base)
            base += len(p)
        p = np.concatenate(positions)
        zup = np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1) * np.asarray(model.scale)
        link = (
            zup @ _rotation(model.rotation).T + np.asarray(model.translation)
        ).astype(np.float32)
        rgb = (
            _base_color(gltf, binary, Path(model.glb), material)
            if material >= 0
            else None
        )
        out.append((link, np.concatenate(triangles), rgb or (0.84, 0.85, 0.87)))
    return out


def _base_color(
    gltf: dict, binary: bytes, glb: Path, material: int
) -> tuple[float, float, float] | None:
    pbr = gltf["materials"][material].get("pbrMetallicRoughness", {})
    factor = pbr.get("baseColorFactor")
    texture = pbr.get("baseColorTexture")
    texel = (
        _mean_texel(gltf, binary, glb, texture["index"])
        if texture is not None
        else None
    )
    if factor is None and texel is None:
        return None
    rgb = np.asarray(factor[:3] if factor is not None else (1.0, 1.0, 1.0), np.float64)
    if texel is not None:
        rgb = rgb * texel
    return tuple(float(c) for c in rgb)


def _mean_texel(
    gltf: dict, binary: bytes, glb: Path, texture: int
) -> np.ndarray | None:
    """The mean linear RGB of a texture's image (embedded, a data URI, or a file beside the GLB),
    decoded at <=256 px; None, with a warning naming the image, for one that cannot be read, and
    for a texture with no core `source` (an extension's image format)."""
    if "source" not in gltf["textures"][texture]:
        return None
    image = gltf["images"][gltf["textures"][texture]["source"]]
    uri = image.get("uri", "")
    try:
        if "bufferView" in image:
            view = gltf["bufferViews"][image["bufferView"]]
            start = view.get("byteOffset", 0)
            source = io.BytesIO(binary[start : start + view["byteLength"]])
        elif uri.startswith("data:"):
            source = io.BytesIO(base64.b64decode(uri.partition(",")[2]))
        else:
            source = glb.parent / urllib.parse.unquote(uri)
        with Image.open(source) as opened:
            opened.draft("RGB", (256, 256))
            pixels = opened.convert("RGB")
            pixels.thumbnail((256, 256))
            srgb = np.asarray(pixels, np.float64).reshape(-1, 3) / 255.0
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        logger.warning(
            "%s: texture %d unreadable (%s), colouring its parts without it",
            glb,
            texture,
            error,
        )
        return None
    linear = np.where(
        srgb <= 0.04045, srgb / 12.92, np.power((srgb + 0.055) / 1.055, 2.4)
    )
    return linear.mean(axis=0)


def srgb_hex(rgb: tuple[float, float, float]) -> int:
    """glTF base colors are linear; three.js MeshPhongMaterial colors are sRGB hex."""

    def encode(c: float) -> int:
        c = min(max(c, 0.0), 1.0)
        s = 12.92 * c if c <= 0.0031308 else 1.055 * math.pow(c, 1 / 2.4) - 0.055
        return int(round(255 * s))

    r, g, b = (encode(c) for c in rgb)
    return (r << 16) | (g << 8) | b
