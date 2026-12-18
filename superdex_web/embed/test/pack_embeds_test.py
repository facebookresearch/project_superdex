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

"""pack_embeds.py on a small assets folder of its own: scenes, a site's settings and variants,
built-in scenes, replays, labs, packs, credits, the public gate and reproducible output."""

import argparse
import gzip
import json
import os
import re
import struct
import tempfile
import unittest
from unittest import mock

from arvr.projects.superdex.superdex_web.embed import pack_embeds

_CC_BY = "Attribution 4.0 International\n\nThe license text.\n"
_CC0 = "Creative Commons Legal Code\n\nCC0 1.0 Universal\n"
_PAVILION = "backgrounds/research_pavilion/render/research_pavilion.glb"
_STAND = "prefabs/box/tuning/stand.superdex_tuner"
_PUSH = "prefabs/box/tuning/push.superdex_tuner"
_CAMERA = {"target": [0, 0, 0.1], "yaw": 30, "pitch": 20, "distance": 0.5}


def _write(root: str, path: str, content: object) -> None:
    file = os.path.join(root, path)
    os.makedirs(os.path.dirname(file), exist_ok=True)
    data = content if isinstance(content, (str, bytes)) else json.dumps(content)
    with open(file, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)


def _tuner() -> dict[str, object]:
    return {"prefab": "./../box.superdex_prefab", "loads": [], "run": {"dt": 0.005}}


def _unpack(data: bytes) -> dict[str, bytes]:
    raw = gzip.decompress(data)
    (header_size,) = struct.unpack("<I", raw[:4])
    header = json.loads(raw[4 : 4 + header_size])
    start = 4 + header_size
    return {
        path: raw[start + offset : start + offset + size]
        for path, offset, size in header["files"]
    }


def _replay(folder: str, source: str, model: bytes = b"glb") -> None:
    """A replay bundle of two episodes of three samples: a box drawn with the render model `model`
    exported from `source`, a floor that is not drawn, a lid drawn as its collision mesh and a soft
    pad drawn as its recorded surface; the box and the lid carry their collision meshes, and the
    box a skinned one.
    """
    _write(folder, "assets/0123456789abcdef.glb", model)
    _write(folder, "assets/1111111111111111.f32", b"box mesh")
    _write(folder, "assets/2222222222222222.skin", b"glove")
    _write(folder, "assets/fedcba9876543210.f32", b"mesh")
    _write(folder, "assets/3333333333333333.surface", b"surface")
    box = {"tier": "model", "asset": "assets/0123456789abcdef.glb", "source": source}
    mesh = {"tier": "mesh"}
    floor = {"tier": "frame"}
    manifest = {
        "format": "superdex.replay.bundle/0",
        "duration": 2.5,
        "episodes": [
            {"name": "a", "start": 0, "duration": 1, "firstSample": 0, "numSamples": 3},
            {
                "name": "b",
                "start": 1.5,
                "duration": 1,
                "firstSample": 3,
                "numSamples": 3,
            },
        ],
        "numSamples": 6,
        "numTracks": 1,
        "bodies": [
            {
                "id": "box",
                "track": 0,
                "visual": box,
                "collision": "assets/1111111111111111.f32",
                "collisionSkin": {"asset": "assets/2222222222222222.skin", "bones": []},
            },
            {"id": "floor", "static": True, "visual": floor},
            {
                "id": "lid",
                "static": True,
                "visual": mesh,
                "collision": "assets/fedcba9876543210.f32",
            },
            {
                "id": "pad",
                "static": True,
                "visual": {
                    "tier": "Surface",
                    "asset": "assets/3333333333333333.surface",
                },
            },
        ],
    }
    _write(folder, "manifest.json", manifest)
    _write(folder, "times.f64", struct.pack("<6d", 0, 0.5, 1, 0, 0.5, 1))
    _write(folder, "poses.f32", struct.pack("<42f", *range(42)))


class PackEmbedsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.assets = os.path.join(self.root, "assets")
        self.ibl = os.path.join(self.root, "ibl")
        self.site = os.path.join(self.root, "site")
        _write(self.ibl, "studio_small_08_1k.hdr", b"hdr")
        _write(self.ibl, "LICENSE", _CC0)
        _write(self.assets, ".superdex_root", "")
        box = "prefabs/box/"
        _write(self.assets, box + "LICENSE", _CC_BY)
        _write(self.assets, box + "README.md", "# Box Prefab\n\nA box.\n")
        _write(
            self.assets,
            box + "box.superdex_prefab",
            {"actors": {"rigid": [{"render": "./render/box.glb"}]}},
        )
        _write(self.assets, box + "render/box.glb", b"glb")
        _write(self.assets, box + "unused.glb", b"not referenced")
        _write(self.assets, _STAND, _tuner())
        _write(self.assets, _PUSH, _tuner())
        _write(self.assets, box + "internal/secret.glb", b"secret")
        _write(
            self.assets,
            box + "tuning/secret.superdex_prefab",
            {"actors": {"rigid": [{"render": "./../internal/secret.glb"}]}},
        )
        _write(self.site, "posters/stand.webp", b"webp")
        _write(self.root, "outside.webp", b"webp")
        self.runtime = os.path.join(self.root, "runtime")
        _write(self.runtime, "superdex_viewer.js", "var createSuperDexViewer;")
        _write(self.runtime, "superdex_viewer.wasm", b"\0asm")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _settings(self, settings: dict[str, object]) -> None:
        _write(self.site, "scenes.json", settings)

    def _pack(
        self,
        *scenes: str,
        public: bool = False,
        built_in: dict[str, dict[str, object]] | None = None,
    ) -> tuple[dict[str, object], dict[str, bytes]]:
        packer = pack_embeds.Packer(
            self.assets, public, self.ibl, built_in=built_in, site=self.site
        )
        for scene in scenes:
            packer.add(scene)
        return packer.files(self.runtime, None, None)

    def test_a_tuner_file_brings_the_files_it_references(self) -> None:
        index, files = self._pack(_STAND)
        stand = index["scenes"][_STAND]
        self.assertEqual(stand["title"], "Box")
        self.assertNotIn("view", stand)
        box = _unpack(files[index["packs"]["prefabs/box"]["file"]])
        self.assertEqual(
            sorted(box),
            [
                "/assets/prefabs/box/box.superdex_prefab",
                "/assets/prefabs/box/render/box.glb",
                "/assets/" + _STAND,
            ],
        )
        base = _unpack(files[index["packs"]["base"]["file"]])
        self.assertEqual(
            sorted(base),
            ["/assets/.superdex_root", "/assets/ibl/studio_small_08_1k.hdr"],
        )

    def test_files_share_only_the_pavilion_render_asset(self) -> None:
        _write(self.assets, _PAVILION, b"pavilion")
        _write(
            self.assets,
            "backgrounds/research_pavilion/internal/source.blend",
            b"private",
        )
        index, files = self._pack(_STAND, _PUSH, public=True)
        stand, push = index["scenes"][_STAND], index["scenes"][_PUSH]
        key = stand["background"]
        self.assertEqual(key, push["background"])
        self.assertIn(key, stand["packs"])
        self.assertIn(key, push["packs"])
        self.assertNotIn(key, index["base"])
        self.assertEqual(
            {"/assets/" + _PAVILION: b"pavilion"},
            _unpack(files[index["packs"][key]["file"]]),
        )

    def test_a_site_can_disable_the_background_for_one_variant(self) -> None:
        _write(self.assets, _PAVILION, b"pavilion")
        self._settings(
            {_STAND: {"variants": [_PUSH]}, _PUSH: {"label": "push", "scene": "none"}}
        )
        index, _ = self._pack(_STAND)
        stand, push = index["scenes"][_STAND], index["scenes"][_PUSH]
        self.assertNotIn("background", push)
        self.assertNotIn(stand["background"], push["packs"])

    def test_custom_backdrops_are_checked_asset_paths(self) -> None:
        path = "backgrounds/stage/render/stage.glb"
        _write(self.assets, path, b"stage")
        self._settings({_STAND: {"scene": path}})
        index, files = self._pack(_STAND, public=True)
        entry = index["scenes"][_STAND]
        self.assertEqual(entry["backdrop"], "/assets/" + path)
        self.assertEqual(entry["backdropAnchor"], "origin")
        pack = index["packs"][entry["background"]]
        self.assertEqual(_unpack(files[pack["file"]]), {entry["backdrop"]: b"stage"})
        private = "backgrounds/internal/stage.glb"
        _write(self.assets, private, b"private")
        for room in ("pavillion", "r3_lab", "../stage.glb", private):
            self._settings({_STAND: {"scene": room}})
            with self.subTest(room=room), self.assertRaises(SystemExit):
                self._pack(_STAND, public=True)

    def test_only_an_explicit_selection_gets_the_open_floor(self) -> None:
        large = _PAVILION.replace("pavilion.glb", "pavilion_large.glb")
        _write(self.assets, _PAVILION, b"pavilion")
        _write(self.assets, large, b"floor")
        self._settings({_PUSH: {"scene": "research_pavilion_large"}})
        index, _ = self._pack(_STAND, _PUSH)
        stand, push = index["scenes"][_STAND], index["scenes"][_PUSH]
        self.assertEqual(stand["backdrop"], "/assets/" + _PAVILION)
        self.assertEqual(push["backdrop"], "/assets/" + large)
        self.assertEqual(stand["backdropAnchor"], "scene")
        self.assertEqual(push["backdropAnchor"], "origin")
        self.assertNotIn(stand["background"], push["packs"])
        self.assertNotIn(push["background"], stand["packs"])

    def test_a_file_scene_can_set_its_physics_rate(self) -> None:
        self._settings({_STAND: {"rate": 240}})
        index, _ = self._pack(_STAND)
        self.assertEqual(index["scenes"][_STAND]["view"]["rate"], 240)
        for rate in (30, "240", True):
            self._settings({_STAND: {"rate": rate}})
            with self.subTest(rate=rate), self.assertRaisesRegex(SystemExit, "rate"):
                self._pack(_STAND)

    def test_a_missing_explicit_pavilion_is_an_error(self) -> None:
        self._settings({_STAND: {"scene": "research_pavilion"}})
        with self.assertRaisesRegex(SystemExit, "missing background"):
            self._pack(_STAND)

    def test_the_site_settings_bring_variants_a_poster_and_a_camera(self) -> None:
        self._settings(
            {
                _STAND: {
                    "label": "stand",
                    "alt": "A box on the ground.",
                    "poster": "./posters/stand.webp",
                    "camera": _CAMERA,
                    "loop": True,
                    "variants": [_PUSH],
                },
                _PUSH: {"label": "push", "variants": [_STAND]},
            }
        )
        index, files = self._pack(_STAND)
        stand = index["scenes"][_STAND]
        self.assertEqual(
            stand["view"],
            {
                "label": "stand",
                "alt": "A box on the ground.",
                "loop": True,
                "variants": [{"label": "push", "src": _PUSH}],
            },
        )
        self.assertEqual(stand["camera"], _CAMERA)
        self.assertEqual(files[stand["poster"]], b"webp")
        push = index["scenes"][_PUSH]
        self.assertEqual(push["view"]["variants"], [{"label": "stand", "src": _STAND}])
        self.assertNotIn("camera", push)

    def test_a_variant_needs_settings_with_a_label(self) -> None:
        self._settings({_STAND: {"variants": [_PUSH]}})
        with self.assertRaises(SystemExit):
            self._pack(_STAND)

    def test_a_poster_must_be_in_the_site(self) -> None:
        self._settings({_STAND: {"poster": "./../outside.webp"}})
        with self.assertRaises(SystemExit):
            self._pack(_STAND)

    def test_a_scene_must_be_in_the_assets(self) -> None:
        _write(self.root, "other/.superdex_root", "")
        _write(self.root, "other/box.superdex_prefab", {"actors": {}})
        for scene in [
            os.path.join(self.root, "other/box.superdex_prefab"),
            "../other/box.superdex_prefab",
        ]:
            with self.assertRaises(SystemExit):
                self._pack(scene)

    def test_unknown_settings_are_refused(self) -> None:
        self._settings({_STAND: {"lable": "typo"}})
        with self.assertRaises(SystemExit):
            self._pack(_STAND)

    def test_settings_are_for_files_only(self) -> None:
        demo = {"demo": {"title": "Demo", "files": ["prefabs/box/render"]}}
        self._settings({"demo": {"label": "demo"}})
        with self.assertRaises(SystemExit):
            self._pack("demo", built_in=demo)

    def test_a_built_in_scene_brings_its_files(self) -> None:
        demo = {"demo": {"title": "Demo", "files": ["prefabs/box/render"]}}
        index, files = self._pack("demo", built_in=demo)
        self.assertEqual(
            index["scenes"]["demo"],
            {"title": "Demo", "builtIn": True, "packs": ["prefabs/box"]},
        )
        box = _unpack(files[index["packs"]["prefabs/box"]["file"]])
        self.assertEqual(sorted(box), ["/assets/prefabs/box/render/box.glb"])

    def test_a_built_in_scene_brings_the_files_its_bot_files_reference(self) -> None:
        hand = "bots/hand/"
        _write(self.assets, hand + "LICENSE", _CC_BY)
        _write(
            self.assets,
            hand + "hand.superdex_bot",
            {
                "links": [
                    {"renderModel": "render/palm.glb", "shape": "collision/palm.h5"}
                ]
            },
        )
        _write(self.assets, hand + "render/palm.glb", b"glb")
        _write(self.assets, hand + "collision/palm.h5", b"h5")
        _write(self.assets, hand + "unused.glb", b"not referenced")
        robot = "bots/robot/"
        _write(self.assets, robot + "LICENSE", _CC_BY)
        _write(
            self.assets,
            robot + "retarget.superdex_ik",
            {
                "inputBot": "../hand/hand.superdex_bot",
                "outputBot": "robot.superdex_bot",
            },
        )
        _write(self.assets, robot + "robot.superdex_bot", {"links": []})
        built_in = {
            "hands": {"title": "Hands", "files": [robot + "retarget.superdex_ik"]}
        }
        index, files = self._pack("hands", built_in=built_in)
        self.assertTrue(index["scenes"]["hands"]["builtIn"])
        self.assertEqual(
            sorted(_unpack(files[index["packs"]["bots/hand"]["file"]])),
            [
                "/assets/bots/hand/collision/palm.h5",
                "/assets/bots/hand/hand.superdex_bot",
                "/assets/bots/hand/render/palm.glb",
            ],
        )

    def test_paths_from_the_assets_root_bring_their_files(self) -> None:
        # Mochi's allegro.mochi_prefab names its meshes as "allegro/mesh_000.mochi.h5": from the
        # folder of Mochi's assets' .superdex_root, not its own.
        assets = os.environ["MOCHI_ASSETS"]
        with open(os.path.join(assets, "allegro/allegro.mochi_prefab")) as f:
            meshes = set(re.findall(r'"(?:\./|allegro/)([^"/]+\.mochi\.h5)"', f.read()))
        self.assertTrue(meshes)
        packer = pack_embeds.Packer(assets, False, self.ibl)
        packer.add("allegro/allegro.mochi_prefab")
        index, files = packer.files(self.runtime, None, None)
        allegro = _unpack(files[index["packs"]["allegro"]["file"]])
        self.assertEqual(
            {path for path in allegro if path.endswith(".mochi.h5")},
            {"/assets/allegro/" + mesh for mesh in meshes},
        )
        base = _unpack(files[index["packs"]["base"]["file"]])
        self.assertIn("/assets/.superdex_root", base)

    def test_a_tuner_files_assets_root_resolves_its_prefabs_paths(self) -> None:
        # From prefabs/, not the assets' .superdex_root; the actor's name and type are no files.
        cup = "prefabs/cup/"
        _write(self.assets, cup + "LICENSE", _CC_BY)
        _write(
            self.assets,
            cup + "cup.mochi_prefab",
            {
                "actors": {
                    "rigid": [{"name": "cup", "type": "Mesh", "shape": "cup/cup.h5"}]
                }
            },
        )
        _write(self.assets, cup + "cup.h5", b"h5")
        _write(
            self.assets,
            cup + "tuning/drop.superdex_tuner",
            {"assetsRoot": "../..", "prefab": "cup/cup.mochi_prefab"},
        )
        index, files = self._pack(cup + "tuning/drop.superdex_tuner")
        self.assertEqual(
            sorted(_unpack(files[index["packs"]["prefabs/cup"]["file"]])),
            [
                "/assets/prefabs/cup/cup.h5",
                "/assets/prefabs/cup/cup.mochi_prefab",
                "/assets/prefabs/cup/tuning/drop.superdex_tuner",
            ],
        )
        # The viewer reads only the assets folder.
        _write(
            self.assets,
            cup + "tuning/outside.superdex_tuner",
            {"assetsRoot": "../../../..", "prefab": "cup/cup.mochi_prefab"},
        )
        with self.assertRaises(SystemExit):
            self._pack(cup + "tuning/outside.superdex_tuner")

    def test_a_nested_prefab_resolves_from_the_root_of_the_prefab_nesting_it(
        self,
    ) -> None:
        # From props/, the table's root, not props/leg/, the leg's nearest. The marker goes in the
        # base pack, even from a folder with a LICENSE.
        _write(self.assets, "scenes/.superdex_root", "")
        _write(
            self.assets,
            "scenes/set.superdex_tuner",
            {"prefab": "./../props/table/table.mochi_prefab"},
        )
        _write(self.assets, "props/.superdex_root", "")
        _write(self.assets, "props/LICENSE", _CC_BY)
        _write(
            self.assets,
            "props/table/table.mochi_prefab",
            {"prefabs": [{"path": "leg/leg.mochi_prefab"}]},
        )
        _write(self.assets, "props/leg/.superdex_root", "")
        _write(
            self.assets,
            "props/leg/leg.mochi_prefab",
            {"actors": {"rigid": [{"shape": "leg/leg.h5"}]}},
        )
        _write(self.assets, "props/leg/leg.h5", b"h5")
        index, files = self._pack("scenes/set.superdex_tuner")
        self.assertEqual(
            sorted(_unpack(files[index["packs"]["props"]["file"]])),
            [
                "/assets/props/leg/leg.h5",
                "/assets/props/leg/leg.mochi_prefab",
                "/assets/props/table/table.mochi_prefab",
            ],
        )
        base = _unpack(files[index["packs"]["base"]["file"]])
        self.assertIn("/assets/props/.superdex_root", base)

    def test_a_superdex_scene_loads_its_prefabs_from_their_roots(self) -> None:
        # As superdex_robotics loads them: its base scene from the folder of the scene's
        # .superdex_root, its spawnable prefabs from their own folders.
        _write(self.assets, "scenes/.superdex_root", "")
        _write(self.assets, "scenes/LICENSE", _CC_BY)
        _write(self.assets, "scenes/kitchen/.superdex_root", "")
        _write(
            self.assets,
            "scenes/kitchen/kitchen.mochi_scene",
            {"actors": {"rigid": [{"shape": "kitchen/table.h5"}]}},
        )
        _write(self.assets, "scenes/kitchen/table.h5", b"h5")
        _write(
            self.assets,
            "scenes/props/cup.mochi_prefab",
            {"actors": {"rigid": [{"shape": "cup.h5"}]}},
        )
        _write(self.assets, "scenes/props/cup.h5", b"h5")
        _write(
            self.assets,
            "scenes/cook/cook.superdex_scene",
            {
                "scene": {
                    "baseScene": "//kitchen/kitchen.mochi_scene",
                    "spawnablePrefabs": [
                        {"name": "cup", "path": "//props/cup.mochi_prefab"}
                    ],
                }
            },
        )
        index, files = self._pack("scenes/cook/cook.superdex_scene")
        self.assertEqual(
            sorted(_unpack(files[index["packs"]["scenes"]["file"]])),
            [
                "/assets/scenes/cook/cook.superdex_scene",
                "/assets/scenes/kitchen/kitchen.mochi_scene",
                "/assets/scenes/kitchen/table.h5",
                "/assets/scenes/props/cup.h5",
                "/assets/scenes/props/cup.mochi_prefab",
            ],
        )

    def test_a_prefab_in_no_folder_with_a_superdex_root_resolves_from_its_own(
        self,
    ) -> None:
        # As the viewer resolves it, with no $SUPERDEX_ASSETS_PATH.
        os.remove(os.path.join(self.assets, ".superdex_root"))
        _write(self.assets, "scenes/.superdex_root", "")
        _write(
            self.assets,
            "scenes/drop.superdex_tuner",
            {"prefab": "./../props/cup/cup.mochi_prefab"},
        )
        _write(self.assets, "props/cup/LICENSE", _CC_BY)
        _write(
            self.assets,
            "props/cup/cup.mochi_prefab",
            {"actors": {"rigid": [{"shape": "cup.h5"}]}},
        )
        _write(self.assets, "props/cup/cup.h5", b"h5")
        index, files = self._pack("scenes/drop.superdex_tuner")
        self.assertEqual(
            sorted(_unpack(files[index["packs"]["props/cup"]["file"]])),
            ["/assets/props/cup/cup.h5", "/assets/props/cup/cup.mochi_prefab"],
        )

    def test_packs_carry_the_credits_of_their_folder(self) -> None:
        index, _ = self._pack(_STAND)
        credits = index["packs"]["prefabs/box"]["credits"]
        self.assertEqual(credits["title"], "Box Prefab")
        self.assertEqual(credits["license"], "CC BY 4.0")
        self.assertEqual([n["name"] for n in credits["notices"]], ["LICENSE"])
        self.assertEqual(index["packs"]["base"]["credits"]["license"], "CC0 1.0")

    def test_an_assembly_without_a_license_packs_in_the_folder_of_its_readme(
        self,
    ) -> None:
        assembly = "bots/arm_hand/right/"
        _write(self.assets, "bots/arm_hand/README.md", "# Arm With Hand\n")
        _write(self.assets, assembly + "arm_hand.superdex_bot", {"name": "arm_hand"})
        _write(
            self.assets,
            assembly + "tuning/wave.superdex_tuner",
            {"scene": "./wave.superdex_scene"},
        )
        _write(
            self.assets,
            assembly + "tuning/wave.superdex_scene",
            {
                "bots": [
                    {
                        "name": "arm_hand",
                        "path": "//" + assembly + "arm_hand.superdex_bot",
                    }
                ]
            },
        )
        index, _ = self._pack(assembly + "tuning/wave.superdex_tuner")
        self.assertEqual(
            index["scenes"][assembly + "tuning/wave.superdex_tuner"]["title"],
            "Arm With Hand",
        )
        self.assertEqual(
            index["packs"]["bots/arm_hand"]["credits"]["license"], "see source"
        )

    def test_a_public_bundle_refuses_internal_files(self) -> None:
        scene = "prefabs/box/tuning/secret.superdex_prefab"
        self._pack(scene)
        with self.assertRaises(SystemExit):
            self._pack(scene, public=True)

    def test_a_superdex_scene_brings_its_bots_and_their_sensors_files(self) -> None:
        # The sensor names its weights from its own folder, as superdex_robotics resolves them.
        hand = "bots/hand/"
        _write(self.assets, "bots/.superdex_root", "")
        _write(self.assets, hand + "LICENSE", _CC_BY)
        _write(
            self.assets,
            hand + "hand.superdex_bot",
            {
                "name": "hand",
                "links": [
                    {
                        "sensors": [
                            {
                                "type": "SENSOR_SEED_V1_MLP",
                                "name": "tip",
                                "params": "tip.superdex_sensor",
                            }
                        ]
                    }
                ],
            },
        )
        _write(
            self.assets,
            hand + "tip.superdex_sensor",
            {"weightsPath": "models/tip.json"},
        )
        _write(self.assets, hand + "models/tip.json", "{}")
        _write(
            self.assets,
            hand + "tuning/wave.superdex_scene",
            {"bots": [{"name": "hand", "path": "//hand/hand.superdex_bot"}]},
        )
        index, files = self._pack(hand + "tuning/wave.superdex_scene")
        self.assertEqual(
            sorted(_unpack(files[index["packs"]["bots/hand"]["file"]])),
            [
                "/assets/bots/hand/hand.superdex_bot",
                "/assets/bots/hand/models/tip.json",
                "/assets/bots/hand/tip.superdex_sensor",
                "/assets/bots/hand/tuning/wave.superdex_scene",
            ],
        )

    def test_a_scene_must_be_a_file_the_runtime_loads(self) -> None:
        with self.assertRaises(SystemExit):
            self._pack("prefabs/box/render/box.glb")

    def test_a_bundle_never_overwrites_the_assets_or_the_site(self) -> None:
        packer = pack_embeds.Packer(self.assets, False, self.ibl, site=self.site)
        packer.add(_STAND)
        for out in [
            self.root,
            os.path.join(self.assets, "prefabs"),
            os.path.join(self.site, "bundle"),
        ]:
            args = argparse.Namespace(
                runtime=self.runtime,
                runtime_url=None,
                notices=None,
                bin_url=None,
                out=out,
            )
            with self.assertRaises(SystemExit):
                pack_embeds._write_bundle(args, packer)
        self.assertTrue(os.path.isfile(os.path.join(self.assets, _STAND)))

    def test_markup_in_a_page_bundle_cannot_end_its_script(self) -> None:
        notice = "<!--<script> -->\n</script>\n"
        _write(self.assets, "prefabs/box/NOTICE", notice)
        _write(self.site, "page.html", '<script src="superdex-embed.js"></script>\n')
        out = os.path.join(self.root, "page.html")
        packer = pack_embeds.Packer(self.assets, False, self.ibl, site=self.site)
        packer.add(_STAND)
        args = argparse.Namespace(
            runtime=self.runtime,
            notices=None,
            page=os.path.join(self.site, "page.html"),
            out=out,
        )
        _write(self.root, "superdex-embed.js", "// The embed script.\n")
        script = os.path.join(self.root, "superdex-embed.js")
        with mock.patch.object(pack_embeds, "_SCRIPT", script):
            pack_embeds._write_page(args, packer)
        with open(out) as f:
            page = f.read()
        bundle = page.split("window.SUPERDEX_BUNDLE = ", 1)[1].split(";</script>", 1)[0]
        self.assertNotIn("<", bundle)
        credits = json.loads(bundle)["index"]["packs"]["prefabs/box"]["credits"]
        self.assertIn(notice, [n["text"] for n in credits["notices"]])

    def test_a_bot_scene_tuner_brings_its_scene_bots_and_controllers(self) -> None:
        # The scene names its bot from the .superdex_root of bots/, or through the tag of test/'s.
        _write(self.assets, "bots/.superdex_root", "")
        _write(self.assets, "bots/arm/LICENSE", _CC_BY)
        _write(
            self.assets,
            "bots/arm/arm.superdex_bot",
            {"name": "arm", "links": [{"renderModelFile": "render/arm.glb"}]},
        )
        _write(self.assets, "bots/arm/render/arm.glb", b"glb")
        _write(self.assets, "test/.superdex_root", {"@bots": "../bots"})
        for bot, folder in (("//arm", "bots/arm/tuning"), ("@bots/arm", "test/arm")):
            _write(
                self.assets,
                folder + "/circle.superdex_scene",
                {
                    "bots": [
                        {
                            "name": "arm",
                            "path": bot + "/arm.superdex_bot",
                            "controllers": [
                                {
                                    "type": "BASIC_OSC_PD",
                                    "name": "osc",
                                    "params": "./controllers/osc.superdex_controller",
                                }
                            ],
                        }
                    ]
                },
            )
            _write(
                self.assets,
                folder + "/controllers/osc.superdex_controller",
                {"Kp_p": 900},
            )
            _write(
                self.assets,
                folder + "/circle.superdex_tuner",
                {"scene": "./circle.superdex_scene"},
            )
        index, files = self._pack("bots/arm/tuning/circle.superdex_tuner")
        arm = _unpack(files[index["packs"]["bots/arm"]["file"]])
        self.assertEqual(
            sorted(arm),
            [
                "/assets/bots/arm/arm.superdex_bot",
                "/assets/bots/arm/render/arm.glb",
                "/assets/bots/arm/tuning/circle.superdex_scene",
                "/assets/bots/arm/tuning/circle.superdex_tuner",
                "/assets/bots/arm/tuning/controllers/osc.superdex_controller",
            ],
        )
        base = _unpack(files[index["packs"]["base"]["file"]])
        self.assertIn("/assets/bots/.superdex_root", base)
        index, files = self._pack("test/arm/circle.superdex_tuner")
        self.assertIn(
            "bots/arm", index["scenes"]["test/arm/circle.superdex_tuner"]["packs"]
        )
        base = _unpack(files[index["packs"]["base"]["file"]])
        self.assertIn("/assets/bots/.superdex_root", base)
        self.assertIn("/assets/test/.superdex_root", base)
        # SuperDex scenes are public.
        self._pack("bots/arm/tuning/circle.superdex_tuner", public=True)

    def _pack_replays(
        self,
        replays: dict[str, str],
        public: bool = False,
        scenes: tuple[str, ...] = (),
    ) -> tuple[dict[str, object], dict[str, bytes]]:
        packer = pack_embeds.Packer(
            self.assets, public, self.ibl, site=self.site, replays=replays
        )
        for scene in scenes:
            packer.add(scene)
        for name in replays:
            packer.add("replay/" + name)
        return packer.files(self.runtime, None, None)

    def _shipped_manifest(
        self, index: dict[str, object], files: dict[str, bytes], name: str
    ) -> dict[str, object]:
        own = _unpack(files[index["packs"]["replay/" + name]["file"]])
        return json.loads(own[f"/assets/replay/{name}/manifest.json"])

    def test_replays_of_one_robot_share_its_asset_files(self) -> None:
        # The sources are relative to the SuperDex folder, the assets folder's parent.
        source = "assets/prefabs/box/render/box.glb"
        for name in ("lift", "push"):
            _replay(os.path.join(self.root, name), source)
        # A file an older export left in the folder.
        _write(os.path.join(self.root, "lift"), "markers.f32", b"stale")
        replays = {name: os.path.join(self.root, name) for name in ("lift", "push")}
        index, files = self._pack_replays(replays, scenes=(_STAND,))
        # The tuner scene and both replays draw the one asset file.
        box = _unpack(files[index["packs"]["prefabs/box"]["file"]])
        self.assertEqual(
            sorted(box),
            [
                "/assets/prefabs/box/box.superdex_prefab",
                "/assets/prefabs/box/render/box.glb",
                "/assets/" + _STAND,
            ],
        )
        lift = index["scenes"]["replay/lift"]
        self.assertEqual(lift["packs"], ["base", "prefabs/box", "replay/lift"])
        self.assertEqual(lift["replay"], "/assets/replay/lift/manifest.json")
        self.assertEqual((lift["title"], lift["duration"]), ("lift", 2.5))
        manifest = self._shipped_manifest(index, files, "lift")
        self.assertEqual(
            manifest["bodies"][0]["visual"]["asset"], "../../prefabs/box/render/box.glb"
        )
        own = _unpack(files[index["packs"]["replay/lift"]["file"]])
        # Only the files the bundle uses.
        self.assertEqual(
            sorted(own),
            [
                "/assets/replay/lift/assets/1111111111111111.f32",
                "/assets/replay/lift/assets/2222222222222222.skin",
                "/assets/replay/lift/assets/3333333333333333.surface",
                "/assets/replay/lift/assets/fedcba9876543210.f32",
                "/assets/replay/lift/manifest.json",
                "/assets/replay/lift/poses.f32",
                "/assets/replay/lift/times.f64",
            ],
        )
        with open(os.path.join(self.root, "lift/poses.f32"), "rb") as f:
            self.assertEqual(own["/assets/replay/lift/poses.f32"], f.read())
        # A collision mesh is no asset file: it stays beside the manifest.
        self.assertEqual(
            manifest["bodies"][2]["collision"], "assets/fedcba9876543210.f32"
        )
        self.assertEqual(
            own["/assets/replay/lift/assets/fedcba9876543210.f32"], b"mesh"
        )

    def test_a_model_that_changed_since_the_export_ships_with_its_replay(self) -> None:
        _replay(
            os.path.join(self.root, "lift"),
            "assets/prefabs/box/render/box.glb",
            model=b"older glb",
        )
        index, files = self._pack_replays({"lift": os.path.join(self.root, "lift")})
        self.assertNotIn("prefabs/box", index["scenes"]["replay/lift"]["packs"])
        own = _unpack(files[index["packs"]["replay/lift"]["file"]])
        self.assertEqual(
            own["/assets/replay/lift/assets/0123456789abcdef.glb"], b"older glb"
        )

    def test_replays_keep_their_exported_staging_without_a_pavilion_pack(self) -> None:
        _write(self.assets, _PAVILION, b"pavilion")
        folder = os.path.join(self.root, "lift")
        _replay(folder, "assets/prefabs/box/render/box.glb")
        self._settings({"replay/lift": {"scene": "none"}})
        index, _ = self._pack_replays({"lift": folder})
        replay = index["scenes"]["replay/lift"]
        self.assertNotIn("background", replay)
        self.assertEqual("none", replay["view"]["scene"])

    def test_a_public_bundle_refuses_replays(self) -> None:
        _replay(os.path.join(self.root, "lift"), "assets/prefabs/box/render/box.glb")
        with self.assertRaises(SystemExit):
            self._pack_replays({"lift": os.path.join(self.root, "lift")}, public=True)

    def _pack_lab(
        self,
        files: list[str],
        policy: str = "",
        public: bool = False,
        **options: object,
    ) -> tuple[dict[str, object], dict[str, bytes]]:
        """Packs the lab tasks/lift/lift.superdex_lab with a policy (by default one beside its
        spec, outside the assets), its env reading `files`."""
        _write(self.root, "lift.files", "\n".join(files) + "\n")
        if not policy:
            policy = os.path.join(self.root, "model_9999.superdex_policy")
            _write(self.root, "model_9999.superdex_policy", "{}")
        spec = {
            "lab": "tasks/lift/lift.superdex_lab",
            "variant": "play",
            "policy": os.path.relpath(policy, self.root),
            "files": "lift.files",
            "source": "run lift_s1, model_9999",
            **options,
        }
        _write(self.root, "lift.json", spec)
        packer = pack_embeds.Packer(
            self.assets, public, self.ibl, labs=[os.path.join(self.root, "lift.json")]
        )
        packer.add("tasks/lift/lift.superdex_lab")
        return packer.files(self.runtime, None, None)

    def _lab_files(self, *names: str) -> list[str]:
        _write(self.assets, "tasks/lift/LICENSE", _CC_BY)
        _write(self.assets, "tasks/lift/lift.superdex_lab", "{}")
        return [os.path.join(self.assets, "tasks/lift/lift.superdex_lab")] + [
            os.path.join(self.assets, name) for name in names
        ]

    def test_lab_playback_settings(self) -> None:
        files = self._lab_files(".superdex_root")
        settings = {
            "physicsRates": [200, 100],
            "failureHoldS": {"drop": 2},
            "recordContacts": True,
        }
        index, _ = self._pack_lab(files, **settings)
        lab = index["scenes"]["tasks/lift/lift.superdex_lab"]["lab"]
        self.assertEqual({key: lab[key] for key in settings}, settings)
        for key, value in [
            ("physicsRates", [False]),
            ("failureHoldS", {"drop": -1}),
            ("recordContacts", "false"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, key):
                self._pack_lab(files, **{key: value})

    def test_a_lab_brings_the_files_its_env_reads_and_its_policy(self) -> None:
        index, packed = self._pack_lab(self._lab_files(".superdex_root"))
        policy_pack = "policy/tasks/lift/lift.superdex_lab"
        lift = index["scenes"]["tasks/lift/lift.superdex_lab"]
        self.assertEqual(
            lift["lab"],
            {
                "policy": "/assets/policies/tasks/lift/lift.superdex_policy",
                "variant": "play",
            },
        )
        self.assertEqual(lift["packs"], ["base", policy_pack, "tasks/lift"])
        self.assertEqual(
            sorted(_unpack(packed[index["packs"]["tasks/lift"]["file"]])),
            ["/assets/tasks/lift/lift.superdex_lab"],
        )
        self.assertIn(
            "/assets/.superdex_root", _unpack(packed[index["packs"]["base"]["file"]])
        )
        self.assertEqual(
            _unpack(packed[index["packs"][policy_pack]["file"]]),
            {"/assets/policies/tasks/lift/lift.superdex_policy": b"{}"},
        )
        self.assertEqual(
            index["packs"][policy_pack]["credits"]["title"],
            "Policy: run lift_s1, model_9999",
        )

    def _packed_files(
        self, index: dict[str, object], packed: dict[str, bytes]
    ) -> set[str]:
        lift = index["scenes"]["tasks/lift/lift.superdex_lab"]
        return {
            name
            for key in lift["packs"]
            for name in _unpack(packed[index["packs"][key]["file"]])
        }

    def test_labs_use_the_default_backdrop_unless_overridden(self) -> None:
        _write(self.assets, _PAVILION, b"pavilion")
        files = self._lab_files()
        index, packed = self._pack_lab(files)
        self.assertIn("/assets/" + _PAVILION, self._packed_files(index, packed))
        lab = "tasks/lift/lift.superdex_lab"
        self.assertEqual(index["scenes"][lab]["backdropAnchor"], "scene")
        spec = os.path.join(self.root, "lift.json")
        packer = pack_embeds.Packer(
            self.assets, False, self.ibl, labs=[spec], scene="none"
        )
        packer.add(lab)
        self.assertNotIn("background", packer.scenes[lab])

    def test_a_labs_files_must_be_its_lab_and_files_in_the_assets(self) -> None:
        files = self._lab_files()
        for listed in (files + [os.path.join(self.root, "outside.webp")], files[1:]):
            with self.subTest(listed=listed), self.assertRaises(SystemExit):
                self._pack_lab(listed)

    def test_a_lab_spec_names_its_lab_variant_policy_files_and_source(self) -> None:
        files = self._lab_files()
        self._pack_lab(files)
        spec = os.path.join(self.root, "lift.json")
        for key, value in (
            ("source", " "),
            ("variant", None),
            ("lab", "../lift.superdex_lab"),
        ):
            with open(spec, encoding="utf-8") as f:
                broken = json.load(f)
            if value is None:
                del broken[key]
            else:
                broken[key] = value
            _write(self.root, "broken.json", broken)
            with self.subTest(key=key), self.assertRaises(SystemExit):
                pack_embeds.Packer(
                    self.assets,
                    False,
                    self.ibl,
                    labs=[os.path.join(self.root, "broken.json")],
                )

    def test_a_public_bundle_takes_the_policy_its_lab_spec_names(self) -> None:
        files = self._lab_files()
        index, _ = self._pack_lab(files, public=True)
        credits = index["packs"]["policy/tasks/lift/lift.superdex_lab"]["credits"]
        self.assertEqual(credits["title"], "Policy: run lift_s1, model_9999")
        private = os.path.join(self.root, "internal", "lift.superdex_policy")
        _write(self.root, "internal/lift.superdex_policy", "{}")
        with self.assertRaisesRegex(SystemExit, "cannot go in a public bundle"):
            self._pack_lab(files, private, public=True)
        # A harmless name that links to a private file.
        _write(self.assets, "tasks/internal/model.superdex_policy", "{}")
        link = os.path.join(self.root, "latest.superdex_policy")
        os.symlink(
            os.path.join(self.assets, "tasks/internal/model.superdex_policy"), link
        )
        with self.assertRaisesRegex(SystemExit, "cannot go in a public bundle"):
            self._pack_lab(files, link, public=True)
        for name, allowed in (
            ("tasks/lift/policies/lift.superdex_policy", True),
            ("tasks/internal/lift.superdex_policy", False),
        ):
            _write(self.assets, name, "{}")
            policy = os.path.join(self.assets, name)
            with self.subTest(name=name):
                if allowed:
                    index, _ = self._pack_lab(files, policy, public=True)
                    # With its folder's license.
                    credits = index["packs"]["policy/tasks/lift/lift.superdex_lab"][
                        "credits"
                    ]
                    self.assertEqual(credits["license"], "CC BY 4.0")
                else:
                    with self.assertRaises(SystemExit):
                        self._pack_lab(files, policy, public=True)

    def test_the_output_is_reproducible(self) -> None:
        self._settings({_STAND: {"label": "stand", "poster": "./posters/stand.webp"}})
        first = self._pack(_STAND)
        second = self._pack(_STAND)
        self.assertEqual(first, second)
        self.assertTrue(
            all(name.endswith((".js", ".bin", ".webp")) for name in first[1])
        )

    def test_a_bin_url_names_the_bin_files_by_their_url(self) -> None:
        self._settings({_STAND: {"label": "stand", "poster": "./posters/stand.webp"}})
        cdn = "https://cdn.example.com/serve/?entry=stand/v1/"
        packer = pack_embeds.Packer(self.assets, False, self.ibl, site=self.site)
        packer.add(_STAND)
        index, files = packer.files(self.runtime, None, None, cdn)
        runtime = index["runtime"]
        packs = index["packs"]
        poster = index["scenes"][_STAND]["poster"]
        assert isinstance(runtime, dict) and isinstance(packs, dict)
        named = [runtime["wasm"]] + [entry["file"] for entry in packs.values()]
        # The .bin files go by their URL on the CDN, written under the names it follows.
        for url in named:
            self.assertTrue(url.startswith(cdn))
            self.assertTrue(url.endswith(".bin"))
            self.assertIn(url[len(cdn) :], files)
        # The other files stay relative to the index.
        self.assertIn(runtime["js"], files)
        self.assertIn(poster, files)
        self.assertEqual(
            sorted(name for name in files if name.endswith(".bin")),
            sorted(url[len(cdn) :] for url in named),
        )
