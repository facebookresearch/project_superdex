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

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from arvr.projects.superdex.superdex_robotics.tools import (
    fit_controller_collision as fitter,
)

_BOX_OBJ = (
    "v -0.02 -0.02 0\nv 0.02 -0.02 0\nv 0.02 0.02 0\nv -0.02 0.02 0\n"
    "v -0.02 -0.02 0.2\nv 0.02 -0.02 0.2\nv 0.02 0.02 0.2\nv -0.02 0.02 0.2\n"
    "f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\n"
    "f 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n"
)


def _write_bot(
    root: Path,
    name: str = "synth.superdex_bot",
    root_joint: str = "Hard",
    scale: float = 1.0,
    col: str | None = None,
    single: bool = False,
) -> Path:
    (root / "mesh.obj").write_text(_BOX_OBJ)
    b: dict[str, Any] = {"name": "mount_base" if single else "base"}
    b.update({"parentLink": -1, "shape": "mesh.obj"})
    links = [b]
    joints: list[dict[str, Any]] = [{"name": "root_joint", "type": root_joint}]
    if not single:
        b["shapeTranslation"] = [0.0, 0.0, 0.01]
        links.append({"name": "link1", "parentLink": 0, "shape": "mesh.obj"})
        joints.append({"name": "j1", "type": "Revolute", "axis": [0, 0, 1]})
    bot: dict[str, Any] = {"name": "synth", "scale": scale, "links": links}
    bot["joints"] = joints
    if col is not None:
        bot["controllerCollision"] = col
    path = root / name
    path.write_text(json.dumps(bot))
    return path


def discover_bots_with_controller_collision(assets_root: Path) -> list[Path]:
    """Glob checked-in .superdex_bot files under bots/ declaring controllerCollision."""
    bots_dir = assets_root / "bots"
    if not bots_dir.is_dir():
        return []
    discovered: list[Path] = []
    for bot_path in sorted(bots_dir.rglob("*.superdex_bot")):
        doc = json.loads(bot_path.read_text())
        if isinstance(doc, dict):
            col = doc.get("controllerCollision")
            if isinstance(col, str) and bool(col.strip()):
                discovered.append(bot_path)
    return discovered


class FitControllerCollisionTest(unittest.TestCase):
    def test_check_tol_shrink_manual_free_root_and_self_exclusion_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bot = _write_bot(root)
            out = root / "synth.golden_collision.json"
            self.assertEqual(fitter.run_cli([str(bot), "--out", str(out)]), 0)
            doc = json.loads(out.read_text())
            self.assertEqual(doc["provenance"]["goldenBot"], "synth.superdex_bot")
            self.assertNotIn("goldenBotHash", doc["provenance"])
            self.assertEqual(
                doc["provenance"]["linkTransforms"]["base"],
                {"shapeTranslation": [0.0, 0.0, 0.01]},
            )
            self.assertEqual(
                fitter.run_cli(
                    [str(bot), "--out", str(out), "--check", "--tol", "2e-6"]
                ),
                0,
            )

            doc["bodies"][0]["radius"] = round(doc["bodies"][0]["radius"] - 0.01, 6)
            out.write_text(fitter.serialize_golden_collision(doc))
            self.assertNotEqual(
                fitter.run_cli(
                    [str(bot), "--out", str(out), "--check", "--tol", "2e-6"]
                ),
                0,
            )

            bad_recipe = root / "bad_manual.json"
            bad_recipe.write_text(
                json.dumps(
                    {
                        "linkOverrides": {
                            "link1": {
                                "method": "manual",
                                "primitives": [
                                    {
                                        "shape": "sphere",
                                        "center": [0, 0, 0.1],
                                        "radius": 0.005,
                                    }
                                ],
                            }
                        }
                    }
                )
            )
            with self.assertRaises(RuntimeError):
                fitter.fit_golden_bot_collision(bot, recipe_path=bad_recipe)

            free_bot = _write_bot(root, name="free.superdex_bot", root_joint="Free")
            self.assertEqual(
                fitter._compute_fixed_links(fitter.load_golden_bot_links(free_bot)),
                set(),
            )
            self.assertEqual(
                fitter._compute_fixed_links(fitter.load_golden_bot_links(bot)), {"base"}
            )

            all_recipe = root / "all_mode.json"
            all_recipe.write_text(
                json.dumps(
                    {
                        "selfExclusionMode": "all",
                        "exclusionReasons": {"hand": "dexterous"},
                    }
                )
            )
            all_doc, _ = fitter.fit_golden_bot_collision(bot, recipe_path=all_recipe)
            self.assertEqual(all_doc["selfExclusionMode"], "all")
            self.assertEqual(all_doc["selfExclusions"], [])
            self.assertEqual(
                all_doc["recipe"]["exclusionReasons"], {"hand": "dexterous"}
            )

            with self.assertRaises(ValueError):
                fitter.fit_golden_bot_collision(
                    _write_bot(root, name="scaled.superdex_bot", scale=1.5)
                )

    def test_auto_fit_enforces_collision_enclosure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bot = _write_bot(root)
            _, metrics = fitter.fit_golden_bot_collision(bot)
            self.assertTrue(metrics)
            for link_metric in metrics:
                self.assertLessEqual(link_metric["collision_max_excess_m"], 0.0)

            orig_rounded = fitter.rounded

            def _shrunk_rounded(
                prim: fitter.Primitive, points: Any, padding: float = 0.0
            ) -> fitter.Primitive:
                res = orig_rounded(prim, points, padding)
                return fitter.Primitive(res.start, res.end, res.radius * 0.5)

            with mock.patch.object(fitter, "rounded", side_effect=_shrunk_rounded):
                with self.assertRaisesRegex(ValueError, "collision enclosure"):
                    fitter.fit_golden_bot_collision(bot)

    def test_single_link_bracket_and_discover_golden_bots_glob(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".superdex_root").write_text("{}")
            d = root / "bots/internal/golden/bots"
            d.mkdir(parents=True)
            m = "fr3v2_wuji_mount_right.superdex_bot"
            mount = _write_bot(d, m, col="m.golden_collision.json", single=True)
            _write_bot(d, "a.superdex_bot", col="a.golden_collision.json")
            _write_bot(d, "none.superdex_bot")
            _write_bot(d, "empty.superdex_bot", col="")
            discover = discover_bots_with_controller_collision
            got = discover(root)
            self.assertEqual([p.name for p in got], ["a.superdex_bot", m])
            self.assertEqual(discover(root / "missing"), [])
            cli = fitter.run_cli
            for p in got:
                self.assertEqual(cli([str(p)]), 0)
                self.assertEqual(cli([str(p), "--check", "--tol", "2e-6"]), 0)
            col, metrics = fitter.fit_golden_bot_collision(mount)
            bodies = [(b["link"], b["group"]) for b in col["bodies"]]
            self.assertEqual(bodies, [("mount_base", "mount")])
            self.assertEqual(col["recipe"]["selfExclusions"], [])
            self.assertIn("mount_base", col["provenance"]["sourceMeshHash"])
            self.assertTrue(col["provenance"]["goldenBot"].endswith(m))
            self.assertLessEqual(metrics[0]["collision_max_excess_m"], 0.0)

    def test_coarse_preset_merge_fixed_links_and_link_omission(self) -> None:
        l_shape = (
            "v 0 0 0\nv 0.14 0 0\nv 0.14 0.03 0\nv 0 0.03 0\n"
            "v 0 0 0.03\nv 0.14 0 0.03\nv 0.14 0.03 0.03\nv 0 0.03 0.03\n"
            "v 0 0.03 0\nv 0.03 0.03 0\nv 0.03 0.14 0\nv 0 0.14 0\n"
            "v 0 0.03 0.03\nv 0.03 0.03 0.03\nv 0.03 0.14 0.03\nv 0 0.14 0.03\n"
            "f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\n"
            "f 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n"
            "f 9 10 11\nf 9 11 12\nf 13 14 15\nf 13 15 16\nf 9 10 14\nf 9 14 13\n"
            "f 10 11 15\nf 10 15 14\nf 11 12 16\nf 11 16 15\nf 12 9 13\nf 12 13 16\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "box.obj").write_text(_BOX_OBJ)
            (root / "lshape.obj").write_text(l_shape)
            bot_doc = {
                "name": "batch_j_synth",
                "scale": 1.0,
                "links": [
                    {"name": "base", "parentLink": -1, "shape": "box.obj"},
                    {"name": "arm_a", "parentLink": 0, "shape": "lshape.obj"},
                    {
                        "name": "arm_a_cover",
                        "parentLink": 1,
                        "shape": "box.obj",
                        "shapeTranslation": [0.0, 0.0, 0.02],
                    },
                    {"name": "palm_on_arm", "parentLink": 1, "shape": "box.obj"},
                    {"name": "arm_b", "parentLink": 1, "shape": "box.obj"},
                ],
                "joints": [
                    {"name": "j0", "type": "Hard"},
                    {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]},
                    {
                        "name": "j_cover",
                        "type": "Hard",
                        "parentLinkFromJoint": {"translation": [0.05, 0.0, 0.0]},
                    },
                    {"name": "j_palm", "type": "Hard"},
                    {"name": "j2", "type": "Revolute", "axis": [0, 1, 0]},
                ],
            }
            bot = root / "batch_j.superdex_bot"
            bot.write_text(json.dumps(bot_doc))

            # 1. Coarse preset: maxPrimitivesPerLink all 1, no volumeGainThreshold,
            #    explicit override wins, colEx <= 0 still enforced.
            coarse_recipe = root / "coarse.json"
            coarse_recipe.write_text(json.dumps({"quality": "coarse"}))
            coarse_doc, coarse_metrics = fitter.fit_golden_bot_collision(
                bot, recipe_path=coarse_recipe
            )
            self.assertEqual(coarse_doc["recipe"]["quality"], "coarse")
            self.assertNotIn("volumeGainThreshold", coarse_doc["recipe"])
            self.assertNotIn("maxPrimitivesPerLink", coarse_doc["recipe"])
            self.assertEqual(
                sum(1 for b in coarse_doc["bodies"] if b["link"] == "arm_a"), 1
            )
            self.assertTrue(
                all(m["collision_max_excess_m"] <= 0.0 for m in coarse_metrics)
            )

            override_recipe = root / "coarse_override.json"
            override_recipe.write_text(
                json.dumps(
                    {
                        "quality": "coarse",
                        "maxPrimitivesPerLink": {"arm": 3},
                    }
                )
            )
            ov_doc, _ = fitter.fit_golden_bot_collision(
                bot, recipe_path=override_recipe
            )
            self.assertEqual(ov_doc["recipe"]["maxPrimitivesPerLink"], {"arm": 3})
            self.assertGreaterEqual(
                sum(1 for b in ov_doc["bodies"] if b["link"] == "arm_a"), 2
            )

            # 2. mergeFixedLinks: merges same-group Hard child (arm_a_cover -> arm_a),
            #    never merges across different group (palm_on_arm) or Revolute (arm_b),
            #    keeps sourceMeshHash + linkTransforms, passes --check, records savings.
            merge_recipe = root / "merge.json"
            merge_recipe.write_text(
                json.dumps({"quality": "coarse", "mergeFixedLinks": True})
            )
            merge_out = root / "merged.golden_collision.json"
            merge_metrics_out = root / "merged_metrics.json"
            self.assertEqual(
                fitter.run_cli(
                    [
                        str(bot),
                        "--recipe",
                        str(merge_recipe),
                        "--out",
                        str(merge_out),
                        "--metrics-out",
                        str(merge_metrics_out),
                    ]
                ),
                0,
            )
            merged_doc = json.loads(merge_out.read_text())
            self.assertEqual(set(merged_doc["mergedLinks"].keys()), {"arm_a_cover"})
            merged_entry = merged_doc["mergedLinks"]["arm_a_cover"]
            self.assertEqual(merged_entry["parent"], "arm_a")
            for got, exp in zip(
                merged_entry["parentFromChild"]["translation"], [0.05, 0.0, 0.0]
            ):
                self.assertAlmostEqual(got, exp, places=7)
            for got, exp in zip(
                merged_entry["parentFromChild"]["rotation"], [0.0, 0.0, 0.0, 1.0]
            ):
                self.assertAlmostEqual(got, exp, places=7)
            body_links = {b["link"] for b in merged_doc["bodies"]}
            self.assertNotIn("arm_a_cover", body_links)
            self.assertIn("arm_a", body_links)
            self.assertIn("palm_on_arm", body_links)
            self.assertIn("arm_b", body_links)
            self.assertIn("arm_a_cover", merged_doc["provenance"]["sourceMeshHash"])
            self.assertEqual(
                merged_doc["provenance"]["linkTransforms"]["arm_a_cover"],
                {"shapeTranslation": [0.0, 0.0, 0.02]},
            )
            # Verify moved arm_a_cover vertices (shapeTranslation + Hard joint offset)
            # are strictly enclosed (max_excess <= 0) by arm_a's merged primitives.
            arm_a_prims = [
                fitter.Primitive(
                    fitter.np.asarray(
                        b["center"] if b["shape"] == "sphere" else b["p0"],
                        dtype=fitter.np.float64,
                    ),
                    fitter.np.asarray(
                        b["center"] if b["shape"] == "sphere" else b["p1"],
                        dtype=fitter.np.float64,
                    ),
                    float(b["radius"]),
                )
                for b in merged_doc["bodies"]
                if b["link"] == "arm_a"
            ]
            cover_verts, _ = fitter.load_collision_mesh(
                root / "box.obj", fitter.np.eye(4, dtype=fitter.np.float64)
            )
            moved_cover_verts = cover_verts + fitter.np.array([0.05, 0.0, 0.02])
            self.assertLessEqual(
                fitter.max_excess(moved_cover_verts, arm_a_prims), 1e-9
            )

            # Refusal checks: overridden merged child, selfExclusions naming merged child,
            # full maxPrimitivesPerLink shadowing coarse preset, and blank/missing omission reason.
            for idx, (bad_recipe, regex) in enumerate(
                (
                    (
                        {
                            "quality": "coarse",
                            "mergeFixedLinks": True,
                            "linkOverrides": {"arm_a_cover": {"split": 2}},
                        },
                        "arm_a_cover.*arm_a",
                    ),
                    (
                        {
                            "quality": "coarse",
                            "mergeFixedLinks": True,
                            "linkOverrides": {"arm_a_cover": {"method": "spheres"}},
                        },
                        "arm_a_cover.*arm_a",
                    ),
                    (
                        {
                            "quality": "coarse",
                            "mergeFixedLinks": True,
                            "selfExclusions": [["arm_a_cover", "arm_b"]],
                        },
                        "arm_a_cover.*arm_a",
                    ),
                    (
                        {
                            "quality": "coarse",
                            "maxPrimitivesPerLink": dict(fitter.DEFAULT_MAX_PRIMITIVES),
                        },
                        "shadows the preset",
                    ),
                    ({"linkOverrides": {"arm_b": {"method": "none"}}}, "reason"),
                    (
                        {"linkOverrides": {"arm_b": {"method": "none", "reason": ""}}},
                        "reason",
                    ),
                    (
                        {
                            "linkOverrides": {
                                "arm_b": {"method": "none", "reason": "   "}
                            }
                        },
                        "reason",
                    ),
                )
            ):
                bad_path = root / f"bad_recipe_{idx}.json"
                bad_path.write_text(json.dumps(bad_recipe))
                with (
                    self.subTest(bad_recipe=idx),
                    self.assertRaisesRegex(ValueError, regex),
                ):
                    fitter.fit_golden_bot_collision(bot, recipe_path=bad_path)

            self.assertEqual(
                fitter.run_cli(
                    [str(bot), "--out", str(merge_out), "--check", "--tol", "2e-6"]
                ),
                0,
            )
            m_json = json.loads(merge_metrics_out.read_text())
            self.assertEqual(m_json["merge_summary"]["merged_links"], 1)
            self.assertEqual(m_json["merge_summary"]["saved_primitives"], 1)

            # 3. Asset-level link omission: valid reason emits 0 bodies, records omittedLinks, passes --check.
            omit_recipe = root / "omit.json"
            omit_recipe.write_text(
                json.dumps(
                    {
                        "linkOverrides": {
                            "palm_on_arm": {
                                "method": "none",
                                "reason": "non-contacting rear cover",
                            }
                        }
                    }
                )
            )
            omit_out = root / "omitted.golden_collision.json"
            self.assertEqual(
                fitter.run_cli(
                    [str(bot), "--recipe", str(omit_recipe), "--out", str(omit_out)]
                ),
                0,
            )
            omit_doc = json.loads(omit_out.read_text())
            self.assertEqual(
                omit_doc["omittedLinks"],
                {"palm_on_arm": "non-contacting rear cover"},
            )
            self.assertNotIn("palm_on_arm", {b["link"] for b in omit_doc["bodies"]})
            self.assertEqual(
                fitter.run_cli(
                    [str(bot), "--out", str(omit_out), "--check", "--tol", "2e-6"]
                ),
                0,
            )

    def test_superdex_mod_bot_attach_remove_rename_and_scoped_replace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".superdex_root").write_text("{}")
            (root / "mesh_a.obj").write_text(_BOX_OBJ)
            (root / "mesh_b.obj").write_text(_BOX_OBJ.replace("0.2", "0.3"))
            (root / "torso.superdex_bot").write_text(
                json.dumps(
                    {
                        "name": "torso",
                        "joints": [{"name": "world", "type": "Hard"}],
                        "links": [
                            {
                                "name": "torso_base",
                                "parentLink": -1,
                                "shape": "mesh_a.obj",
                            }
                        ],
                    }
                )
            )
            (root / "arm.superdex_bot").write_text(
                json.dumps(
                    {
                        "name": "arm",
                        "joints": [
                            {"name": "world", "type": "Hard"},
                            {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]},
                            {"name": "j_drop", "type": "Hard"},
                        ],
                        "links": [
                            {"name": "base", "parentLink": -1, "shape": "mesh_a.obj"},
                            {"name": "l1", "parentLink": 0, "shape": "mesh_a.obj"},
                            {"name": "drop_me", "parentLink": 1, "shape": "mesh_a.obj"},
                        ],
                    }
                )
            )
            (root / "arm_alt.superdex_bot").write_text(
                json.dumps(
                    {
                        "name": "arm_alt",
                        "base": "arm.superdex_bot",
                        "modifications": [
                            {
                                "ReplaceLink": {
                                    "linkToReplace": "l1",
                                    "link": {"name": "l1", "shape": "mesh_b.obj"},
                                }
                            }
                        ],
                    }
                )
            )
            combo = root / "bimanual.superdex_bot"
            combo.write_text(
                json.dumps(
                    {
                        "name": "bimanual",
                        "base": "torso.superdex_bot",
                        "modifications": [
                            {
                                "AttachBot": {
                                    "name": "left_arm",
                                    "parentLinkName": "torso_base",
                                    "prefix": "L_",
                                    "path": "arm.superdex_bot",
                                    "joint": {"name": "mL", "type": "Hard"},
                                }
                            },
                            {
                                "AttachBot": {
                                    "name": "right_arm",
                                    "parentLinkName": "torso_base",
                                    "prefix": "R_",
                                    "path": "arm.superdex_bot",
                                    "joint": {"name": "mR", "type": "Hard"},
                                }
                            },
                            {"RemoveLink": {"link": "L_drop_me"}},
                            {
                                "RenameLinks": {
                                    "renames": [{"from": "L_l1", "to": "L_forearm"}]
                                }
                            },
                            {
                                "Override": {
                                    "entries": [
                                        {
                                            "replace": "arm.superdex_bot",
                                            "with": "arm_alt.superdex_bot",
                                            "scope": "right_arm",
                                        }
                                    ]
                                }
                            },
                        ],
                    }
                )
            )
            doc, metrics = fitter.fit_bot_collision(combo)
            link_names = {b["link"] for b in doc["bodies"]}
            self.assertIn("L_forearm", link_names)
            self.assertNotIn("L_drop_me", link_names)
            self.assertIn("R_l1", link_names)
            # Scoped replace gave R_l1 mesh_b.obj (distinct sourceMeshHash from L_forearm's mesh_a.obj).
            hashes = doc["provenance"]["sourceMeshHash"]
            self.assertNotEqual(hashes["L_forearm"], hashes["R_l1"])
            self.assertTrue(metrics)

    def test_real_master_bots_byte_identical_across_modes(self) -> None:
        """Fit real near-symmetric master bots and pin exact SHA-256 across arvr & fbcode modes."""
        assets_env = os.environ.get("MOCHI_ASSETS_PATH")
        self.assertTrue(
            bool(assets_env),
            "MOCHI_ASSETS_PATH must be set via test_assets on test_fit_controller_collision",
        )
        assert assets_env is not None
        assets_root = Path(assets_env)
        expected_sha256 = {
            "bots/arms/fr3_v2/fr3_v2.superdex_bot": (
                "29ee001e553532e69d0a489abd5c914d93cf8bda39ec1d543bcfce3433170750"
            ),
            "bots/arms/tianji_m6/right/Marvin_M6_S_R_CCS_696_V40.superdex_bot": (
                "1948a303a81aa87d831b1b0a16f6d5327f4c67fa4b39c925d2ec1bb329ab195e"
            ),
            "bots/hands/wuji_hand2_2/right/wuji_hand2_2_right.superdex_bot": (
                "fbba3c41fd23c76f7c23491da61768fa657cea17ec55f18e255121ec8fa3307d"
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for rel, expected_digest in expected_sha256.items():
                bot_path = assets_root / rel
                self.assertTrue(
                    bot_path.is_file(), f"Missing real master bot: {bot_path}"
                )
                out_path = tmp_dir / (bot_path.stem + ".golden_collision.json")
                with self.subTest(bot=rel):
                    self.assertEqual(
                        fitter.run_cli([str(bot_path), "--out", str(out_path)]), 0
                    )
                    actual_digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
                    self.assertEqual(actual_digest, expected_digest)
                    self.assertEqual(
                        fitter.run_cli(
                            [
                                str(bot_path),
                                "--out",
                                str(out_path),
                                "--check",
                                "--tol",
                                "0.0",
                            ]
                        ),
                        0,
                    )

    def test_checked_in_golden_collision_assets_match_fitter(self) -> None:
        assets_env = os.environ.get("MOCHI_ASSETS_PATH")
        self.assertTrue(
            bool(assets_env),
            "MOCHI_ASSETS_PATH must be set via test_assets on test_fit_controller_collision",
        )
        assert assets_env is not None
        assets_root = Path(assets_env)
        discovered = discover_bots_with_controller_collision(assets_root)
        if (assets_root / "bots/internal/golden/bots").is_dir():
            self.assertGreater(
                len(discovered),
                0,
                "Expected non-empty golden collision asset discovery under assets/bots/internal/golden/bots",
            )
        for bot_path in discovered:
            rel = str(bot_path.relative_to(assets_root))
            with self.subTest(bot=rel):
                self.assertEqual(
                    fitter.run_cli([str(bot_path), "--check", "--tol", "0.0"]),
                    0,
                    f"Checked-in collision asset out of sync with fitter for {rel}",
                )

    def test_unknown_remove_or_replace_link_and_empty_manual_primitives_raise(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "box.obj").write_text(_BOX_OBJ)
            (tmp_dir / "empty.obj").write_text("# empty mesh\n")
            base_bot = tmp_dir / "base.superdex_bot"
            base_bot.write_text(
                json.dumps(
                    {
                        "name": "base",
                        "links": [
                            {"name": "root", "parentLink": -1, "shape": "box.obj"}
                        ],
                        "joints": [{"name": "world", "type": "Hard"}],
                    }
                )
            )
            for tag, mod, expected_msg in (
                (
                    "bad_remove",
                    {"RemoveLink": {"link": "nonexistent_link"}},
                    "no link named 'nonexistent_link'",
                ),
                (
                    "bad_replace",
                    {
                        "ReplaceLinkWithBot": {
                            "linkToReplace": "nonexistent_link",
                            "path": "base.superdex_bot",
                        }
                    },
                    "Link to replace not found",
                ),
                (
                    "bad_replace_root",
                    {
                        "ReplaceLinkWithBot": {
                            "linkToReplace": "root",
                            "path": "base.superdex_bot",
                        }
                    },
                    "Cannot replace root link",
                ),
            ):
                p = tmp_dir / f"{tag}.superdex_bot"
                p.write_text(
                    json.dumps(
                        {
                            "name": tag,
                            "base": "base.superdex_bot",
                            "modifications": [mod],
                        }
                    )
                )
                with (
                    self.subTest(mod=tag),
                    self.assertRaisesRegex((ValueError, RuntimeError), expected_msg),
                ):
                    fitter.load_bot_links(p)

            recipe_path = tmp_dir / "bad_manual.json"
            recipe_path.write_text(
                json.dumps(
                    {"linkOverrides": {"root": {"method": "manual", "primitives": []}}}
                )
            )
            with self.assertRaises(ValueError):
                fitter.fit_golden_bot_collision(base_bot, recipe_path=recipe_path)

            empty_bot = tmp_dir / "empty_bot.superdex_bot"
            empty_bot.write_text(
                json.dumps(
                    {
                        "name": "empty_bot",
                        "links": [
                            {"name": "root", "parentLink": -1, "shape": "empty.obj"}
                        ],
                        "joints": [{"name": "world", "type": "Hard"}],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "zero vertices"):
                fitter.fit_golden_bot_collision(empty_bot)

            # Round-tripping default selfExclusions from existing output allows enabling mergeFixedLinks.
            two_link_bot = tmp_dir / "two_link.superdex_bot"
            two_link_bot.write_text(
                json.dumps(
                    {
                        "name": "two_link",
                        "links": [
                            {"name": "link0", "parentLink": -1, "shape": "box.obj"},
                            {"name": "link1", "parentLink": 0, "shape": "box.obj"},
                        ],
                        "joints": [
                            {"name": "world", "type": "Hard"},
                            {"name": "fixed01", "type": "Hard"},
                        ],
                    }
                )
            )
            out_path = tmp_dir / "two_link.golden_collision.json"
            doc1, _ = fitter.fit_golden_bot_collision(two_link_bot)
            doc1["recipe"]["mergeFixedLinks"] = True
            out_path.write_text(json.dumps(doc1, indent=2) + "\n")
            doc2, _ = fitter.fit_golden_bot_collision(
                two_link_bot, existing_out=out_path
            )
            self.assertEqual(len(doc2["bodies"]), 1)
            self.assertEqual(doc2["recipe"]["selfExclusions"], [])

    def test_self_exclusions_preserve_hand_trimmed_and_regenerate_on_new_link(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".superdex_root").write_text("", encoding="utf-8")
            (root / "box.obj").write_text(_BOX_OBJ, encoding="utf-8")
            bot_path = root / "arm.superdex_bot"
            out_path = root / "arm_col.json"

            def write_chain(path: Path, specs: list[tuple[str, str, float]]) -> None:
                joints = [{"name": "world", "type": "Hard"}] + [
                    {
                        "name": f"j{i}",
                        "type": jtype,
                        **({"axis": [0, 0, 1]} if jtype == "Revolute" else {}),
                    }
                    for i, (_, jtype, _) in enumerate(specs[1:], 1)
                ]
                links = [
                    {
                        "name": name,
                        "parentLink": i - 1,
                        "mass": mass,
                        "shape": "./box.obj",
                    }
                    for i, (name, _, mass) in enumerate(specs)
                ]
                path.write_text(
                    json.dumps({"name": path.stem, "joints": joints, "links": links}),
                    encoding="utf-8",
                )

            def pairs(doc: dict[str, Any]) -> set[tuple[str, ...]]:
                return {tuple(sorted(p)) for p in doc["recipe"]["selfExclusions"]}

            chain3 = [(f"l{i}", "Revolute", 1.0) for i in range(3)]
            chain4 = [(f"l{i}", "Revolute", 1.0) for i in range(4)]

            # 1) Initial 3-link fit -> default adjacent [l0,l1], [l1,l2].
            write_chain(bot_path, chain3)
            doc1, _ = fitter.fit_golden_bot_collision(bot_path, None, None)
            out_path.write_text(json.dumps(doc1, indent=2) + "\n", encoding="utf-8")
            self.assertEqual(pairs(doc1), {("l0", "l1"), ("l1", "l2")})

            # 2) Bot gains l3 -> regenerates defaults to include (l2, l3).
            write_chain(bot_path, chain4)
            doc2, _ = fitter.fit_golden_bot_collision(bot_path, None, out_path)
            self.assertEqual(pairs(doc2), {("l0", "l1"), ("l1", "l2"), ("l2", "l3")})

            # 3) Author hand-trims selfExclusions to [] -> preserved on re-fit.
            trimmed = {**doc1, "recipe": {**doc1["recipe"], "selfExclusions": []}}
            out_path.write_text(json.dumps(trimmed, indent=2) + "\n", encoding="utf-8")
            write_chain(bot_path, chain3)
            doc3, _ = fitter.fit_golden_bot_collision(bot_path, None, out_path)
            self.assertEqual(doc3["recipe"]["selfExclusions"], [])

            # 4) Bot loses l3 (4 -> 3) -> stale exclusion pair pruned.
            out_path.write_text(json.dumps(doc2, indent=2) + "\n", encoding="utf-8")
            doc4, _ = fitter.fit_golden_bot_collision(bot_path, None, out_path)
            self.assertEqual(pairs(doc4), {("l0", "l1"), ("l1", "l2")})

            # 5) Explicit selfExclusions naming missing link -> refused.
            bad_recipe = root / "bad_excl.json"
            bad_recipe.write_text(
                json.dumps({"selfExclusions": [["l0", "ghost_link"]]})
            )
            with self.assertRaisesRegex(ValueError, "unknown link 'ghost_link'"):
                fitter.fit_golden_bot_collision(bot_path, recipe_path=bad_recipe)

            # 6) mergeFixedLinks: true round-trip regeneration stays deterministic.
            merged_bot = root / "arm_fixed.superdex_bot"
            write_chain(
                merged_bot,
                [
                    ("l0", "Hard", 1.0),
                    ("l1", "Revolute", 1.0),
                    ("l1_fix", "Hard", 0.2),
                    ("l2", "Revolute", 1.0),
                ],
            )
            merged_recipe = root / "merged_recipe.json"
            merged_recipe.write_text(json.dumps({"mergeFixedLinks": True}))
            merged_out = root / "arm_fixed.golden_collision.json"
            m1, _ = fitter.fit_golden_bot_collision(
                merged_bot, recipe_path=merged_recipe
            )
            merged_out.write_text(json.dumps(m1, indent=2) + "\n", encoding="utf-8")
            m2, _ = fitter.fit_golden_bot_collision(merged_bot, None, merged_out)
            self.assertEqual(
                m1["recipe"]["selfExclusions"], m2["recipe"]["selfExclusions"]
            )
            self.assertEqual(pairs(m2), {("l0", "l1"), ("l1", "l2")})

    def test_loose_or_invalid_render_protrusion_tolerance_recipe_is_refused(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".superdex_root").write_text("{}")
            bot = _write_bot(root, "arm.superdex_bot", single=True)
            out_path = root / "arm.golden_collision.json"
            doc, _ = fitter.fit_golden_bot_collision(bot)
            for bad_tol in (0.05, -0.001, float("nan"), float("inf")):
                recipe_path = root / "bad_recipe.json"
                recipe_path.write_text(json.dumps({"renderProtrusionTolM": bad_tol}))
                with self.assertRaisesRegex(ValueError, "renderProtrusionTolM"):
                    fitter.fit_golden_bot_collision(bot, recipe_path=recipe_path)
            # An existing output carrying a loosened 0.05 m recipe must also be refused on --check.
            loose_doc = dict(doc)
            loose_doc["recipe"] = dict(doc["recipe"], renderProtrusionTolM=0.05)
            out_path.write_text(json.dumps(loose_doc, indent=2) + "\n")
            with self.assertRaisesRegex(ValueError, "renderProtrusionTolM"):
                fitter.fit_golden_bot_collision(bot, None, out_path)
            with self.assertRaisesRegex(ValueError, "renderProtrusionTolM"):
                fitter.run_cli(
                    [str(bot), "--out", str(out_path), "--check", "--tol", "0.0"]
                )

    def test_non_dict_recipe_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_list = Path(tmp) / "bad_list.json"
            bad_list.write_text("[1, 2, 3]\n")
            with self.assertRaisesRegex(ValueError, "must contain a JSON object"):
                fitter._read_recipe_docs(bad_list, None)
            bad_inner = Path(tmp) / "bad_inner.json"
            bad_inner.write_text('{"recipe": [1, 2]}\n')
            with self.assertRaisesRegex(
                ValueError, "field 'recipe' must be a JSON object"
            ):
                fitter._read_recipe_docs(bad_inner, None)

    def test_refuses_overwriting_attached_subbot_collision_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".superdex_root").write_text("{}")
            sidecar = root / "arm.golden_collision.json"
            arm = _write_bot(root, "arm.superdex_bot", col=sidecar.name)
            base = _write_bot(root, "torso.superdex_bot", single=True)
            combo = root / "combo.superdex_bot"
            own = root / "combo.golden_collision.json"
            recipe = root / "recipe.json"
            recipe.write_text("{}")
            attachment = {
                "name": "left_arm",
                "parentLinkName": "mount_base",
                "path": arm.name,
                "prefix": "L_",
                "joint": {"name": "mL", "type": "Hard"},
            }
            doc: dict[str, Any] = {
                "name": "combined",
                "base": base.name,
                "modifications": [{"AttachBot": attachment}],
            }
            combo.write_text(json.dumps(doc))
            self.assertEqual(fitter.run_cli([str(arm), "--out", str(sidecar)]), 0)
            original = sidecar.read_bytes()

            def fit(dest: Path, expected: int) -> None:
                args = [str(combo), "--recipe", str(recipe), "--out", str(dest)]
                self.assertEqual(fitter.run_cli(args), expected)
                self.assertEqual(sidecar.read_bytes(), original)

            fit(sidecar, 2)
            doc["controllerCollision"] = own.name
            combo.write_text(json.dumps(doc))
            fit(own, 0)
            fit(own, 0)
            for link in (os.link, os.symlink):
                own.unlink()
                link(sidecar, own)
                with self.subTest(link=link.__name__):
                    fit(own, 2)
                    fit(sidecar, 2)
