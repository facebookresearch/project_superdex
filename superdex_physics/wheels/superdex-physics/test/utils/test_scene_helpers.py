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

import importlib.metadata
import importlib.util
import json
import os
import pathlib
import shutil
import tempfile
import unittest
from unittest.mock import patch

import superdex.physics as sdp
from superdex.physics.paths import get_assets_root
from superdex.physics.utils.scene_helpers import (
    apply_asset_snapshot,
    clear_asset_snapshot,
    create_scene_from_prefab,
    load_bot_scene_prefab,
    load_bot_task_prefab,
)

CHILD_PREFAB_JSON = """{
    "actors": {
        "rigid": [{
            "name": "ChildActor",
            "shape": "duck/duck_coarse.mochi.h5"
        }]
    }
}"""

PARENT_PREFAB_JSON = """{
    "actors": {
        "rigid": [{
            "name": "ParentActor",
            "shape": "cube/cube_mesh.mochi.json"
        }]
    },
    "prefabs": [{
        "name": "child",
        "path": "./child.mochi_scene"
    }]
}"""


class CreateSceneFromPrefabTest(unittest.TestCase):
    def setUp(self) -> None:
        sdp.initialize(0)
        self._temp_dir = tempfile.mkdtemp(prefix="mochi_scene_helpers_test_")
        assets_root = get_assets_root()
        for shape_dir in ("duck", "cube"):
            os.symlink(
                os.path.join(str(assets_root), shape_dir),
                os.path.join(self._temp_dir, shape_dir),
            )
        child_path = os.path.join(self._temp_dir, "child.mochi_scene")
        with open(child_path, "w") as f:
            f.write(CHILD_PREFAB_JSON)
        self._parent_path = os.path.join(self._temp_dir, "parent.mochi_scene")
        with open(self._parent_path, "w") as f:
            f.write(PARENT_PREFAB_JSON)

    def tearDown(self) -> None:
        shutil.rmtree(self._temp_dir, ignore_errors=True)
        sdp.shutdown()

    def _create_and_verify(
        self,
        prefab,
        expected_names=("ParentActor", "child/ChildActor"),
        **kwargs,
    ) -> sdp.Scene:
        kwargs.setdefault("root_dir", self._temp_dir)
        scene = create_scene_from_prefab(prefab, **kwargs)
        self.assertIsNotNone(scene)
        self.assertIsInstance(scene, sdp.Scene)
        self.assertEqual(len(expected_names), scene.get_num_actors())
        names: list[str] = []
        scene.for_each_actor(lambda a: names.append(a.get_name()))
        for name in expected_names:
            self.assertIn(name, names)
        return scene

    def test_create_from_file_path(self) -> None:
        # Relative path resolved against root_dir
        scene = self._create_and_verify("parent.mochi_scene")
        sdp.destroy_scene(scene)

        # Absolute path used as-is
        scene = self._create_and_verify(self._parent_path)
        sdp.destroy_scene(scene)

        # No root_dir — falls back to the assets root
        with patch(
            "superdex.physics.utils.scene_helpers.get_assets_root",
            return_value=pathlib.Path(self._temp_dir),
        ):
            scene = self._create_and_verify("parent.mochi_scene", root_dir="")
            sdp.destroy_scene(scene)

        # Custom scene_name
        scene = self._create_and_verify("parent.mochi_scene", scene_name="my_scene")
        sdp.destroy_scene(scene)

        # Custom PrefabParams
        params = sdp.prefab.PrefabParams()
        params.name = "custom"
        scene = self._create_and_verify(
            "parent.mochi_scene",
            expected_names=("custom/ParentActor", "custom/child/ChildActor"),
            params=params,
        )
        sdp.destroy_scene(scene)

    def test_create_from_scene_prefab(self) -> None:
        # Fully loaded ScenePrefab
        prefab = sdp.prefab.load_from_file(self._parent_path, self._temp_dir)
        scene = self._create_and_verify(prefab)
        sdp.destroy_scene(scene)

        # Shallow loaded ScenePrefab (ensure_fully_loaded called internally)
        prefab = sdp.prefab.shallow_load_from_file(self._parent_path)
        scene = self._create_and_verify(prefab)
        sdp.destroy_scene(scene)


def _has_robotics() -> bool:
    if importlib.util.find_spec("superdex.robotics") is not None:
        return True
    # A wheel with metadata but no importable package is broken, not absent.
    try:
        importlib.metadata.distribution("superdex-robotics")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


requires_robotics = unittest.skipUnless(
    _has_robotics(),
    "Requires the optional superdex-robotics package",
)


@requires_robotics
class LoadBotTaskPrefabTest(unittest.TestCase):
    """Tests for `load_bot_task_prefab` — parse-only, no Mochi init or scene build."""

    def setUp(self) -> None:
        self._temp_dir = tempfile.mkdtemp(prefix="mochi_load_bot_task_prefab_test_")

    def tearDown(self) -> None:
        shutil.rmtree(self._temp_dir, ignore_errors=True)

    def _write(self, filename: str, payload: dict) -> str:
        path = os.path.join(self._temp_dir, filename)
        with open(path, "w") as f:
            f.write(json.dumps(payload))
        return path

    def test_spawns_round_trip(self) -> None:
        path = self._write(
            "two_spawns.superdex_task",
            {
                "metadata": {"name": "Tiny Task", "version": "1.0"},
                "resetState": [
                    {
                        "name": "Foam",
                        "prefabName": "Foam",
                        "translation": [0.0, 0.0, 0.05],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                    },
                    {
                        "name": "m8_knob",
                        "prefabName": "M8_Knob",
                        "parent": "Foam",
                        "translation": [0.1, 0.2, 0.25],
                        "rotation": [0.7071068, 0.0, 0.0, 0.7071068],
                    },
                ],
            },
        )

        params = load_bot_task_prefab(path)

        self.assertEqual(str(params.metadata.name), "Tiny Task")
        self.assertEqual(len(params.reset_state), 2)

        self.assertEqual(str(params.reset_state[0].name), "Foam")
        self.assertEqual(str(params.reset_state[0].prefab_name), "Foam")
        self.assertTrue(str(params.reset_state[0].parent) in ("", "task_root"))
        self.assertAlmostEqual(
            params.reset_state[0].parent_from_spawn.translation[2], 0.05, places=5
        )

        self.assertEqual(str(params.reset_state[1].name), "m8_knob")
        self.assertEqual(str(params.reset_state[1].prefab_name), "M8_Knob")
        self.assertEqual(str(params.reset_state[1].parent), "Foam")
        self.assertAlmostEqual(
            params.reset_state[1].parent_from_spawn.translation[0], 0.1, places=5
        )
        self.assertAlmostEqual(
            params.reset_state[1].parent_from_spawn.rotation[0], 0.7071068, places=5
        )
        self.assertAlmostEqual(
            params.reset_state[1].parent_from_spawn.rotation[3], 0.7071068, places=5
        )

    def test_empty_name_raises(self) -> None:
        path = self._write(
            "empty_name.superdex_task",
            {"resetState": [{"name": "", "prefabName": "Foam"}]},
        )
        with self.assertRaises(sdp.Error):  # pyre-ignore[16]
            load_bot_task_prefab(path)

    def test_task_root_name_raises(self) -> None:
        path = self._write(
            "task_root_name.superdex_task",
            {"resetState": [{"name": "task_root", "prefabName": "Foam"}]},
        )
        with self.assertRaises(sdp.Error):  # pyre-ignore[16]
            load_bot_task_prefab(path)

    def test_duplicate_name_raises(self) -> None:
        path = self._write(
            "duplicate_name.superdex_task",
            {
                "resetState": [
                    {"name": "obj", "prefabName": "Foam"},
                    {"name": "obj", "prefabName": "M8_Knob"},
                ]
            },
        )
        with self.assertRaises(sdp.Error):  # pyre-ignore[16]
            load_bot_task_prefab(path)


@requires_robotics
class AssetSnapshotTest(unittest.TestCase):
    """Tests for `apply_asset_snapshot` / `clear_asset_snapshot`: loading a scene or task under a
    snapshot reads the pinned copies, and loading without one reads the tips."""

    def setUp(self) -> None:
        self._root = pathlib.Path(tempfile.mkdtemp(prefix="mochi_asset_snapshot_test_"))
        (self._root / ".superdex_root").write_text("")
        # Each file has a tip and a pinned version ("-2" before the extension) whose contents say
        # which copy they are.
        for tag, suffix in (("tip", ""), ("pinned", "-2")):
            self._write(
                f"scenes/s{suffix}.superdex_scene",
                {
                    "scene": {
                        "spawnablePrefabs": [
                            {"name": f"box_{tag}", "path": "box.mochi_prefab"}
                        ]
                    }
                },
            )
            self._write(
                f"tasks/t{suffix}.superdex_task",
                {"resetState": [{"name": f"spawn_{tag}", "prefabName": "box"}]},
            )
            self._write(f"scenes/box{suffix}.mochi_prefab", {})
        self._snapshot = self._write(
            "s.superdex_scene_snapshot",
            {
                "formatVersion": 1,
                "scene": "//scenes/s.superdex_scene",
                "createdAt": 1792520967,
                "sourceRevision": "abc123",
                "files": {
                    "//scenes/s.superdex_scene": "//scenes/s-2.superdex_scene",
                    "//scenes/box.mochi_prefab": "//scenes/box-2.mochi_prefab",
                    "//tasks/t.superdex_task": "//tasks/t-2.superdex_task",
                },
            },
        )

    def tearDown(self) -> None:
        clear_asset_snapshot()
        shutil.rmtree(self._root, ignore_errors=True)

    def _write(self, relative: str, payload: dict) -> str:
        path = self._root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
        return str(path)

    def _loaded_tags(self, scene_path: str) -> tuple[str, str]:
        scene = load_bot_scene_prefab(scene_path)
        task = load_bot_task_prefab(str(self._root / "tasks/t.superdex_task"))
        return str(scene.scene.spawnable_prefabs[0].name), str(task.reset_state[0].name)

    def test_without_a_snapshot_tips_load(self) -> None:
        self.assertEqual(
            self._loaded_tags(str(self._root / "scenes/s.superdex_scene")),
            ("box_tip", "spawn_tip"),
        )

    def test_with_a_snapshot_pinned_versions_load(self) -> None:
        scene_path = apply_asset_snapshot(self._snapshot, str(self._root))
        self.assertEqual(
            pathlib.Path(scene_path).resolve(),
            (self._root / "scenes/s.superdex_scene").resolve(),
        )
        self.assertEqual(self._loaded_tags(scene_path), ("box_pinned", "spawn_pinned"))

    def test_clearing_the_snapshot_loads_tips_again(self) -> None:
        scene_path = apply_asset_snapshot(self._snapshot, str(self._root))
        clear_asset_snapshot()
        self.assertEqual(self._loaded_tags(scene_path), ("box_tip", "spawn_tip"))
