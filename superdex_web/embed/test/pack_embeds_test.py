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
built-in scenes, packs, credits, the public gate and reproducible output."""

import argparse
import gzip
import json
import os
import struct
import tempfile
import unittest
from unittest import mock

from arvr.projects.superdex.superdex_web.embed import pack_embeds

_CC_BY = "Attribution 4.0 International\n\nThe license text.\n"
_CC0 = "Creative Commons Legal Code\n\nCC0 1.0 Universal\n"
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

    def test_a_bundle_never_overwrites_the_assets_or_the_site(self) -> None:
        packer = pack_embeds.Packer(self.assets, False, self.ibl, site=self.site)
        packer.add(_STAND)
        for out in [
            self.root,
            os.path.join(self.assets, "prefabs"),
            os.path.join(self.site, "bundle"),
        ]:
            args = argparse.Namespace(
                runtime=self.runtime, runtime_url=None, notices=None, out=out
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

    def test_the_output_is_reproducible(self) -> None:
        self._settings({_STAND: {"label": "stand", "poster": "./posters/stand.webp"}})
        first = self._pack(_STAND)
        second = self._pack(_STAND)
        self.assertEqual(first, second)
        self.assertTrue(
            all(name.endswith((".js", ".bin", ".webp")) for name in first[1])
        )
