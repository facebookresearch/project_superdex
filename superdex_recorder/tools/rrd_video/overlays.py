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

"""See-through copies of a robot's hands, where its policy or its plan sends them.

superdex_record_episodes writes such a copy as an overlay: the poses of its links, and the recorded
body they copy (superdex_recorder's WriteOverlay), without a mesh. The video draws it with the
body's own meshes in its layer's color, and names the colors in a legend. The body itself is grey
then: Rerun's own color per link would hide the copies'. The colors and words are the web viewer's
(superdex_web/src/overlay_style.h).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
import rerun.chunk as rr_chunk  # @manual
from PIL import Image, ImageDraw, ImageFont

BODY = "superdex.render.body"
LINK = "superdex.render.overlay_link"
MESH_PREFIX = "Mesh3D:"
ALBEDO = "Mesh3D:albedo_factor"
ALPHA = 110
REAL_HAND = (196, 198, 202)


@dataclass(frozen=True)
class Style:
    text: str
    rgb: tuple[int, int, int]


STYLES: dict[str, Style] = {
    "/lab/commanded": Style("commanded", (26, 217, 64)),
    "/lab/plan": Style("planned", (26, 89, 255)),
}
# The two on REAL_HAND. Either can be on top where they are the same: the color between.
BOTH = Style("both the same", (81, 168, 172))


def layer_of(path: str) -> str | None:
    """The layer of STYLES an entity belongs to."""
    return next((x for x in STYLES if path == x or path.startswith(x + "/")), None)


def _text(batch: pa.RecordBatch, component: str) -> str | None:
    if component not in batch.schema.names:
        return None
    return str(batch.column(component)[0].as_py()[0])


def _excluded(path: str, excludes: Sequence[str]) -> bool:
    """Whether a pattern leaves `path` out of the view: itself, or with all below it."""
    return any(
        path == x or (x.endswith("/**") and f"{path}/".startswith(x[:-2]))
        for x in excludes
    )


def draw(
    statics: Sequence[Any], posed: set[str], excludes: Sequence[str] = ()
) -> tuple[list[Any], list[Style]]:
    """`statics` with the copies' meshes at the copies' links and the links they copy in grey, and
    what the colors mean. Leaves out copies without a pose (`posed` has the entities with one) and
    those that `excludes` leaves out of the view."""
    batches = [(c.entity_path, c.to_record_batch()) for c in statics]
    links = [p for p, batch in batches if LINK in batch.schema.names]
    copies: dict[str, list[str]] = {}  # by the link that they copy
    for path, batch in batches:
        body = _text(batch, BODY)
        if body is None or layer_of(path) is None or path not in posed:
            continue
        body = "/" + body.strip("/")
        for copy in [path, *(x for x in links if x.startswith(path + "/"))]:
            if copy in posed and not _excluded(copy, excludes):
                copies.setdefault(body + copy[len(path) :], []).append(copy)
    chunks, layers = [], set()
    for chunk, (path, batch) in zip(statics, batches):
        if path not in copies or ALBEDO not in batch.schema.names:
            chunks.append(chunk)
            continue
        chunks.append(_recolored(batch, path, (*REAL_HAND, 255)))
        mesh = batch.select(
            [
                f.name
                for f in batch.schema
                if f.name.startswith(MESH_PREFIX) or _is_id(f)
            ]
        )
        for copy in copies[path]:
            layer = layer_of(copy) or ""
            layers.add(layer)
            chunks.append(_recolored(mesh, copy, (*STYLES[layer].rgb, ALPHA)))
    legend = [style for layer, style in STYLES.items() if layer in layers]
    return chunks, legend + [BOTH] if len(legend) == len(STYLES) else legend


def _is_id(field: pa.Field) -> bool:
    return (field.metadata or {}).get(b"rerun:kind") != b"data"


def _recolored(
    batch: pa.RecordBatch, path: str, rgba: tuple[int, int, int, int]
) -> Any:
    """`batch` at entity `path`, with its mesh in one color."""
    index = batch.schema.get_field_index(ALBEDO)
    field = batch.schema.field(index)
    value = [int.from_bytes(bytes(rgba), "big")]
    color = pa.array([value] * batch.num_rows, type=field.type)
    (chunk,) = rr_chunk.Chunk.from_record_batch(batch.set_column(index, field, color))
    return chunk.with_entity_path(path)


def draw_legend(image: Image.Image, styles: Sequence[Style]) -> None:
    """The styles in one row in the image's lower left corner, smaller where it is narrow."""
    if not styles:
        return
    draw = ImageDraw.Draw(image)

    def row(size: int) -> tuple[Any, list[float], float]:
        font = ImageFont.load_default(size)
        widths = [draw.textlength(s.text, font=font) for s in styles]
        return font, widths, sum(widths) + (2.5 * len(widths) + 1) * size

    size = max(11, image.height // 36)
    while size > 6 and row(size)[2] > image.width - size:
        size -= 1
    font, widths, right = row(size)
    pad = size // 2
    top = image.height - 3 * size
    draw.rounded_rectangle(
        (pad, top, right, top + 2 * size), radius=pad, fill=(22, 23, 26)
    )
    x = 2.0 * pad
    for style, width in zip(styles, widths):
        y = top + pad
        draw.rectangle((x, y, x + size, y + size), fill=style.rgb)
        x += size + pad
        draw.text((x, y + size / 2), style.text, fill="white", font=font, anchor="lm")
        x += width + size
