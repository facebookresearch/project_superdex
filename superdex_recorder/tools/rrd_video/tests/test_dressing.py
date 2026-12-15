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

from __future__ import annotations

import argparse
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from rrd_video import cli, dressing
from rrd_video.recording import Recording
from rrd_video.tests import synthetic_recordings as synthetic

LAB = "tasks/a/a.superdex_lab"
H = math.sqrt(0.5)
RX90 = [H, 0.0, 0.0, H]  # glTF Y up -> Z up


def one_triangle_glb() -> bytes:
    """A binary glTF holding one triangle."""
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    data = positions.tobytes()
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(data)}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0],
            }
        ],
    }
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    return (
        struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(data))
        + struct.pack("<II", len(text), 0x4E4F534A)
        + text
        + struct.pack("<II", len(data), 0x004E4942)
        + data
    )


def make_root(root: Path) -> None:
    """A SuperDex folder with a scene table: lab `LAB` staged in room "room", with a table prop
    that replaces the recorded bodies "table*", and lab b unstaged."""
    table_dir = root / dressing.SCENE_TABLE.parent
    table_dir.mkdir(parents=True)
    (table_dir / "box.glb").write_bytes(one_triangle_glb())
    prefab = {
        "actors": {
            "articulated": [
                {
                    "name": "shell",
                    "translation": [1.0, 0.0, 0.0],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "joints": [{"type": "Hard"}],
                    "links": [
                        {
                            "name": "shell",
                            "colliderType": "None",
                            "renderModel": "box.glb",
                        }
                    ],
                }
            ]
        }
    }
    (table_dir / "room.superdex_prefab").write_text(json.dumps(prefab))
    table = {
        "scenes": [
            {
                "name": "room",
                "prefab": "room.superdex_prefab",
                "floorAboveGround": 0.001,
            }
        ],
        "labs": [
            {
                "lab": LAB,
                "scene": "room",
                "floorZ": -0.5,
                "roomOrigin": [0.2, 0.3],
                "props": [
                    {
                        "name": "table",
                        "model": "box.glb",
                        "translation": [0.0, 0.0, -0.5],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                        "scale": 2.0,
                    }
                ],
                "hide": ["table"],
            },
            {"lab": "tasks/b/b.superdex_lab", "scene": "room"},
        ],
    }
    (root / dressing.SCENE_TABLE).write_text(json.dumps(table))
    (root / "assets" / LAB).parent.mkdir(parents=True)
    (root / "assets" / LAB).write_text("{}")


def properties(root: Path, gravity: list[float]) -> dict[str, str]:
    return {"lab": str(root / "assets" / LAB), "scene.gravity": json.dumps(gravity)}


def poses(plan: dressing.Plan) -> list[tuple[list[float], list[float], list[float]]]:
    """Every instance of the plan, rounded, in order."""
    return [
        (
            [round(x, 6) for x in t],
            [round(x, 6) for x in q],
            [round(x, 6) for x in s],
        )
        for m in plan.models
        for t, q, s in zip(m.translations, m.quaternions, m.scales)
    ]


class DressingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_root(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_staged_z_up_lab_places_its_props_and_room(self) -> None:
        plan = dressing.plan_for(
            properties(self.root, [0, 0, -9.81]),
            ["/world/table.top", "/world/cube"],
            self.root,
        )
        h = round(H, 6)
        expected = [
            ([0.0, 0.0, -0.5], [h, 0.0, 0.0, h], [2.0, 2.0, 2.0]),  # the table prop
            ([1.2, 0.3, -0.499], [h, 0.0, 0.0, h], [1.0, 1.0, 1.0]),  # the shell
        ]
        self.assertEqual(plan.name, "room")
        self.assertEqual(poses(plan), expected)
        self.assertEqual(plan.hidden, ["/world/table.top"])

    def test_y_up_lab_gets_the_room_in_its_recorded_frame(self) -> None:
        plan = dressing.plan_for(properties(self.root, [0, -9.81, 0]), [], self.root)
        # The stage's Z up is the recording's +Y: stage (x, y, z) is recorded (x, z, -y), and the
        # quarter turn that stands a glTF up cancels the one back into the recording.
        expected_shell = ([1.2, -0.499, -0.3], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
        self.assertEqual(poses(plan)[1], expected_shell)

    def test_unstaged_unknown_or_none_draws_no_room(self) -> None:
        unstaged = {"lab": str(self.root / "assets/tasks/b/b.superdex_lab")}
        unknown = {"lab": str(self.root / "assets/tasks/c/c.superdex_lab")}
        for props, scene in ((unstaged, "auto"), (unknown, "auto"), (unstaged, "none")):
            plan = dressing.plan_for(props, [], self.root, scene)
            self.assertIsNone(plan.name, plan.note)
            self.assertEqual(plan.models, [])

    def test_a_lab_the_public_table_does_not_stage_uses_the_internal_table(
        self,
    ) -> None:
        internal_lab = "tasks/internal/c/c.superdex_lab"
        props = {"lab": str(self.root / "assets" / internal_lab)}
        self.assertIsNone(dressing.plan_for(props, [], self.root).name)
        table = {
            "scenes": [
                {
                    "name": "room",
                    "prefab": "../../prefabs/r3_lab_dressing/room.superdex_prefab",
                }
            ],
            "labs": [
                {
                    "lab": internal_lab,
                    "scene": "room",
                    "floorZ": -0.5,
                    "roomOrigin": [0.0, 0.0],
                    "props": [
                        {
                            "name": "table",
                            "model": "../../prefabs/r3_lab_dressing/box.glb",
                            "translation": [0.0, 0.0, -0.5],
                            "rotation": [0.0, 0.0, 0.0, 1.0],
                        }
                    ],
                }
            ],
        }
        path = self.root / dressing.INTERNAL_SCENE_TABLE
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(table))
        plan = dressing.plan_for(props, [], self.root)
        self.assertEqual(plan.name, "room", plan.note)
        self.assertEqual(len(poses(plan)), 2)  # the table prop and the shell
        # A lab the public table stages keeps its public entry.
        self.assertEqual(
            len(
                poses(
                    dressing.plan_for(
                        properties(self.root, [0, 0, -9.81]), [], self.root
                    )
                )
            ),
            2,
        )

    def test_scene_lab_stages_a_local_copy_as_the_tables_lab(self) -> None:
        recording = Recording(
            synthetic.write(self.root / "episode.rrd", synthetic.sliding_box_scene())
        )
        recording.properties["lab"] = "/somewhere/local/copy.superdex_lab"
        args = argparse.Namespace(superdex_root=self.root, scene="auto", scene_lab=None)
        self.assertIsNone(cli._scene(args, recording).name)
        args.scene_lab = LAB
        self.assertEqual(cli._scene(args, recording).name, "room")

    def test_root_is_found_above_a_relative_lab_path(self) -> None:
        found = dressing.find_root({"lab": f"assets/{LAB}"}, cwd=self.root)
        self.assertEqual(found, self.root)

    def test_room_is_static_models_under_world_drawn_in_every_frame(self) -> None:
        plan = dressing.plan_for(properties(self.root, [0, 0, -9.81]), [], self.root)
        chunks = dressing.chunks(plan, "superdex", self.root)
        recording = Recording(
            synthetic.write(self.root / "episode.rrd", synthetic.sliding_box_scene())
        )
        recording.add_statics(chunks)
        drawn = {c.entity_path for c in recording.chunks_at(0)}
        self.assertTrue(all(c.is_static for c in chunks))
        self.assertIn("/world/render_scene.room/0_box", drawn)
