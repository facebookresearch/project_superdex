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

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from superdex.lab import generate_fleet_dr as fleet


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data))
    return path


def _minimal_bot(name: str, abstract: list[str] | None = None) -> dict:
    doc = {
        "name": name,
        "joints": [
            {"name": "world", "type": "Hard"},
            {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]},
        ],
        "links": [
            {"name": "base", "parentLink": -1, "mass": 1.0},
            {"name": "arm", "parentLink": 0, "mass": 0.5},
        ],
    }
    if abstract is not None:
        doc["abstract"] = abstract
    return doc


class GenerateFleetDrTest(unittest.TestCase):
    def test_generates_deterministic_fleet_dr_and_enforces_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".superdex_root").write_text("{}")

            (root / "arm_golden.superdex_bot").write_text(
                json.dumps(
                    {
                        "name": "arm_golden",
                        "abstract": [
                            "joints/j1/friction/viscous",
                            "joints/j1/inertia",
                        ],
                        "joints": [
                            {"name": "world", "type": "Hard"},
                            {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]},
                        ],
                        "links": [
                            {"name": "base", "parentLink": -1},
                            {"name": "arm", "parentLink": 0},
                        ],
                    }
                )
            )
            (root / "station_golden.superdex_scene").write_text(
                json.dumps(
                    {
                        "abstract": ["bots/left_arm/encoderZeroOffsets/j1/value"],
                        "bots": [
                            {
                                "name": "left_arm",
                                "path": "arm_golden.superdex_bot",
                                "parentFromBot": {
                                    "translation": [0.0, 0.0, 0.5],
                                    "rotation": [0.0, 0.0, 0.0, 1.0],
                                },
                                "encoderZeroOffsets": [{"joint": "j1", "value": 0.0}],
                            }
                        ],
                    }
                )
            )
            for serial, visc, arm_i, tx, enc in (
                ("adp6", 0.4, 0.11, 0.0, 0.01),
                ("adp7", 0.8, 0.15, 0.02, -0.01),
            ):
                (root / f"arm_{serial}.superdex_bot").write_text(
                    json.dumps(
                        {
                            "name": f"arm_{serial}",
                            "base": "arm_golden.superdex_bot",
                            "modifications": [
                                {
                                    "Override": {
                                        "entries": [
                                            {
                                                "at": "joints/j1/friction/viscous",
                                                "value": visc,
                                            },
                                            {"at": "joints/j1/inertia", "value": arm_i},
                                        ]
                                    }
                                }
                            ],
                        }
                    )
                )
                (root / f"station_{serial}.superdex_scene").write_text(
                    json.dumps(
                        {
                            "base": "station_golden.superdex_scene",
                            "overrides": [
                                {
                                    "replace": "arm_golden.superdex_bot",
                                    "with": f"arm_{serial}.superdex_bot",
                                    "scope": "left_arm",
                                },
                                {
                                    "at": "bots/left_arm/parentFromBot",
                                    "value": {"translation": [tx, 0.0, 0.5]},
                                },
                                {
                                    "at": "bots/left_arm/encoderZeroOffsets/j1/value",
                                    "value": enc,
                                },
                            ],
                        }
                    )
                )

            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "stations": {
                            "adp6": "station_adp6.superdex_scene",
                            "adp7": "station_adp7.superdex_scene",
                        }
                    }
                )
            )

            out = root / "fleet_dr.superdex_lab"
            self.assertEqual(
                fleet.run_cli(["--manifest", str(manifest), "--out", str(out)]), 0
            )
            doc = json.loads(out.read_text())
            prov = json.loads(fleet.provenance_path_for(out).read_text())
            self.assertEqual(set(doc.keys()), {"dr", "events"})
            self.assertEqual(prov["serials"], ["adp6", "adp7"])

            ev_by_name = {e["name"]: e for e in doc["events"]}
            self.assertEqual(
                ev_by_name["dr/fleet/left_arm/root_position"]["params"]["distribution"],
                ["uniform_box", [-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]],
            )
            self.assertEqual(
                ev_by_name["dr/fleet/left_arm/joint/j1/friction_viscous"]["params"][
                    "field"
                ],
                "joint_friction.viscous",
            )
            self.assertEqual(
                ev_by_name["dr/fleet/left_arm/joint/j1/friction_viscous"]["params"][
                    "distribution"
                ],
                ["uniform", 0.4, 0.8],
            )
            self.assertEqual(
                ev_by_name["dr/fleet/left_arm/joint/j1/inertia"]["params"]["field"],
                "joint.armature",
            )
            self.assertEqual(
                ev_by_name["dr/fleet/left_arm/joint/j1/inertia"]["params"][
                    "distribution"
                ],
                ["uniform", 0.11, 0.15],
            )
            self.assertEqual(len(doc["dr"]), 1)
            self.assertEqual(doc["dr"][0]["key"], "dr/robot/joint_encoder_offset")
            self.assertEqual(doc["dr"][0]["target"], "bot/left_arm/joints/j1")
            self.assertEqual(doc["dr"][0]["distribution"], ["uniform", -0.01, 0.01])

            # --check passes on up-to-date fragment + provenance, fails immediately on drift.
            self.assertEqual(
                fleet.run_cli(
                    ["--manifest", str(manifest), "--out", str(out), "--check"]
                ),
                0,
            )
            drifted = json.loads((root / "arm_adp7.superdex_bot").read_text())
            drifted["modifications"][0]["Override"]["entries"][0]["value"] = 0.95
            (root / "arm_adp7.superdex_bot").write_text(json.dumps(drifted))
            self.assertNotEqual(
                fleet.run_cli(
                    ["--manifest", str(manifest), "--out", str(out), "--check"]
                ),
                0,
            )

    def test_apply_json_path_list_leaf_remove_and_unique_external_input_hashes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".superdex_root").write_text("{}")
            (root / "arm_golden.superdex_bot").write_text(
                json.dumps(
                    {
                        "name": "arm_golden",
                        "abstract": ["joints/j1/inertia"],
                        "joints": [
                            {"name": "world", "type": "Hard"},
                            {
                                "name": "j1",
                                "type": "Revolute",
                                "axis": [0, 0, 1],
                                "inertia": 0.1,
                            },
                        ],
                        "links": [
                            {"name": "base", "parentLink": -1, "mass": 1.0},
                            {"name": "arm", "parentLink": 0, "mass": 0.5},
                        ],
                    }
                )
            )
            (root / "station_golden.superdex_scene").write_text(
                json.dumps(
                    {
                        "abstract": ["bots/left_arm/encoderZeroOffsets/j2/value"],
                        "bots": [
                            {
                                "name": "left_arm",
                                "path": "arm_golden.superdex_bot",
                                "overrides": [
                                    {"at": "joints/j1/inertia", "value": 0.1}
                                ],
                                "parentFromBot": {
                                    "translation": [0.0, 0.0, 0.0],
                                    "rotation": [0.0, 0.0, 0.0, 1.0],
                                },
                                "encoderZeroOffsets": [
                                    {"joint": "j1", "value": 0.05},
                                    {"joint": "j2", "value": 0.01},
                                ],
                            }
                        ],
                    }
                )
            )

            # Two scenes in separate dirs sharing the exact basename "station.superdex_scene":
            # s1 keeps j1=0.05, s2 removes j1 via a list-leaf Remove override and shifts j2.
            s1_dir = root / "s1"
            s2_dir = root / "s2"
            s1_dir.mkdir()
            s2_dir.mkdir()
            s1_scene = s1_dir / "station.superdex_scene"
            s2_scene = s2_dir / "station.superdex_scene"
            s1_scene.write_text(
                json.dumps(
                    {
                        "base": "//station_golden.superdex_scene",
                        "overrides": [
                            {
                                "at": "bots/left_arm/encoderZeroOffsets/j2/value",
                                "value": 0.02,
                            }
                        ],
                    }
                )
            )
            s2_scene.write_text(
                json.dumps(
                    {
                        "base": "//station_golden.superdex_scene",
                        "overrides": [
                            {
                                "at": "bots/left_arm/encoderZeroOffsets/j1",
                                "op": "Remove",
                            },
                            {
                                "at": "bots/left_arm/encoderZeroOffsets/j2/value",
                                "value": 0.04,
                            },
                        ],
                    }
                )
            )

            out = root / "fleet_dr.superdex_lab"
            self.assertEqual(
                fleet.run_cli(
                    [
                        "--scenes",
                        str(s1_scene),
                        str(s2_scene),
                        "--out",
                        str(out),
                    ]
                ),
                0,
            )
            doc = json.loads(out.read_text())
            # j1 was removed from s2 (so s2 has implicit 0.0 vs s1=0.05 -> [0.0, 0.05]);
            # j2 has [0.02, 0.04].
            dr_by_target = {
                entry["target"]: entry["distribution"] for entry in doc.get("dr", [])
            }
            self.assertEqual(
                dr_by_target,
                {
                    "bot/left_arm/joints/j1": ["uniform", 0.0, 0.05],
                    "bot/left_arm/joints/j2": ["uniform", 0.02, 0.04],
                },
            )

            prov = json.loads(fleet.provenance_path_for(out).read_text())
            scene_keys = [
                k for k in prov["inputHashes"] if k.endswith("station.superdex_scene")
            ]
            self.assertEqual(len(scene_keys), 2, prov["inputHashes"])

            # Editing s2's scene file must fail --check even when both files share the same basename.
            s2_doc = json.loads(s2_scene.read_text())
            s2_doc["metadata"] = {"note": "edited"}
            s2_scene.write_text(json.dumps(s2_doc))
            self.assertNotEqual(
                fleet.run_cli(
                    [
                        "--scenes",
                        str(s1_scene),
                        str(s2_scene),
                        "--out",
                        str(out),
                        "--check",
                    ]
                ),
                0,
            )

    def test_honors_replace_with_renames_removals_globs_and_declared_abstract_only(
        self,
    ) -> None:
        """Fleet DR uses C++ ComposeBot + LoadBotScenePrefabFromFile + declared_abstract_paths."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".superdex_root").write_text("{}")

            # Leaf arm with globbed abstract viscous friction on j1 & j2, plus contact friction on
            # pad_keep and pad_drop. Note friction/coulomb is NOT declared abstract, so varying it
            # across serials must NOT emit DR.
            (root / "arm_golden.superdex_bot").write_text(
                json.dumps(
                    {
                        "name": "arm_golden",
                        "abstract": [
                            "joints/j*/friction/viscous",
                            "links/pad_*/contact/coulombFrictionCoefficient",
                        ],
                        "joints": [
                            {"name": "world", "type": "Hard"},
                            {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]},
                            {"name": "j2", "type": "Revolute", "axis": [0, 1, 0]},
                            {"name": "j_drop", "type": "Hard"},
                        ],
                        "links": [
                            {"name": "base", "parentLink": -1, "mass": 1.0},
                            {"name": "pad_keep", "parentLink": 0, "mass": 0.5},
                            {"name": "tip", "parentLink": 1, "mass": 0.3},
                            {"name": "pad_drop", "parentLink": 2, "mass": 0.1},
                        ],
                    }
                )
            )
            # Combo bot renames pad_keep -> palm_renamed and removes pad_drop via RemoveLink.
            (root / "combo_golden.superdex_bot").write_text(
                json.dumps(
                    {
                        "name": "combo_golden",
                        "base": "arm_golden.superdex_bot",
                        "modifications": [
                            {
                                "RenameLinks": {
                                    "renames": [
                                        {"from": "pad_keep", "to": "palm_renamed"}
                                    ]
                                }
                            },
                            {"RemoveLink": {"link": "pad_drop"}},
                        ],
                    }
                )
            )
            (root / "station_golden.superdex_scene").write_text(
                json.dumps(
                    {
                        "bots": [
                            {
                                "name": "robot",
                                "path": "combo_golden.superdex_bot",
                            }
                        ]
                    }
                )
            )

            for serial, visc, cf, non_abs_coulomb in (
                ("u1", 0.25, 0.4, 0.1),
                ("u2", 0.75, 0.9, 0.6),
            ):
                # Serial arm uses globbed Override entries + varies non-abstract coulomb friction.
                (root / f"arm_{serial}.superdex_bot").write_text(
                    json.dumps(
                        {
                            "name": f"arm_{serial}",
                            "base": "arm_golden.superdex_bot",
                            "modifications": [
                                {
                                    "Override": {
                                        "entries": [
                                            {
                                                "at": "joints/j*/friction/viscous",
                                                "value": visc,
                                            },
                                            {
                                                "at": "joints/j1/friction/coulomb",
                                                "value": non_abs_coulomb,
                                            },
                                            {
                                                "at": "links/pad_*/contact/coulombFrictionCoefficient",
                                                "value": cf,
                                            },
                                        ]
                                    }
                                }
                            ],
                        }
                    )
                )
                # Serial combo replaces arm_golden with arm_<serial> via replace/with.
                (root / f"combo_{serial}.superdex_bot").write_text(
                    json.dumps(
                        {
                            "name": f"combo_{serial}",
                            "base": "combo_golden.superdex_bot",
                            "modifications": [
                                {
                                    "Override": {
                                        "entries": [
                                            {
                                                "replace": "arm_golden.superdex_bot",
                                                "with": f"arm_{serial}.superdex_bot",
                                            }
                                        ]
                                    }
                                }
                            ],
                        }
                    )
                )
                (root / f"station_{serial}.superdex_scene").write_text(
                    json.dumps(
                        {
                            "base": "station_golden.superdex_scene",
                            "overrides": [
                                {
                                    "replace": "combo_golden.superdex_bot",
                                    "with": f"combo_{serial}.superdex_bot",
                                    "scope": "robot",
                                }
                            ],
                        }
                    )
                )

            lab_doc, _prov = fleet.generate_fleet_dr(
                [
                    ("u1", root / "station_u1.superdex_scene"),
                    ("u2", root / "station_u2.superdex_scene"),
                ],
                anchor_dir=root,
            )
            ev_by_name = {e["name"]: e for e in lab_doc.get("events", [])}
            self.assertEqual(
                set(ev_by_name.keys()),
                {
                    "dr/fleet/robot/joint/j1/friction_viscous",
                    "dr/fleet/robot/joint/j2/friction_viscous",
                    "dr/fleet/robot/link/palm_renamed/contact_coulombFrictionCoefficient",
                },
            )
            self.assertEqual(
                ev_by_name["dr/fleet/robot/joint/j1/friction_viscous"]["params"][
                    "distribution"
                ],
                ["uniform", 0.25, 0.75],
            )
            self.assertEqual(
                ev_by_name["dr/fleet/robot/joint/j2/friction_viscous"]["params"][
                    "distribution"
                ],
                ["uniform", 0.25, 0.75],
            )
            self.assertEqual(
                ev_by_name[
                    "dr/fleet/robot/link/palm_renamed/contact_coulombFrictionCoefficient"
                ]["params"]["distribution"],
                ["uniform", 0.4, 0.9],
            )

    def test_rejects_unmapped_abstract_subpaths_and_missing_elements(self) -> None:
        """Unmapped joint/link abstract subpaths and missing joints/links all raise ValueError."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".superdex_root").write_text("{}")
            # 1) Unmapped joint & link abstract subpaths fail loudly through real C++ ComposeBotEntry.
            for tag, subpath, val, expected in (
                (
                    "joint",
                    "joints/j1/limitDamping",
                    1.0,
                    "Unmapped declared abstract joint",
                ),
                (
                    "link",
                    "links/arm/contact/normalViscousDampingCoefficient",
                    0.05,
                    "Unmapped declared abstract link",
                ),
            ):
                with self.subTest(tag=tag):
                    bot_file = f"arm_unmapped_{tag}.superdex_bot"
                    _write_json(root / bot_file, _minimal_bot(f"arm_{tag}", [subpath]))
                    scene_path = _write_json(
                        root / f"s_{tag}.superdex_scene",
                        {
                            "bots": [
                                {
                                    "name": "robot",
                                    "path": bot_file,
                                    "overrides": [{"at": subpath, "value": val}],
                                }
                            ]
                        },
                    )
                    with self.assertRaisesRegex(ValueError, expected):
                        fleet.generate_fleet_dr(
                            [("s1", scene_path)],
                            anchor_dir=root,
                            allow_single_serial=True,
                        )

            # 2) Missing joint or missing link named in declared_abstract_paths raises ValueError.
            _write_json(root / "arm_ok.superdex_bot", _minimal_bot("arm_ok"))
            scene_ok = _write_json(
                root / "s_ok.superdex_scene",
                {"bots": [{"name": "robot", "path": "arm_ok.superdex_bot"}]},
            )
            real_prefab, _ = fleet.bots.compose_bot(
                str((root / "arm_ok.superdex_bot").resolve())
            )
            for bad_path, expected_regex in (
                ("joints/ghost_joint/friction/viscous", "missing joint 'ghost_joint'"),
                (
                    "links/ghost_link/contact/coulombFrictionCoefficient",
                    "missing link 'ghost_link'",
                ),
            ):
                fake_results = SimpleNamespace(declared_abstract_paths=[bad_path])
                with (
                    self.subTest(bad_path=bad_path),
                    mock.patch.object(
                        fleet.bots,
                        "compose_bot_entry",
                        return_value=(real_prefab, fake_results),
                    ),
                    self.assertRaisesRegex(ValueError, expected_regex),
                ):
                    fleet.generate_fleet_dr(
                        [("s1", scene_ok)],
                        anchor_dir=root,
                        allow_single_serial=True,
                    )

    def test_bot_entry_overrides_replace_with_and_allow_single_serial(self) -> None:
        """BotEntry::overrides binds fitted leaves directly; --allow-single-serial emits placeholder."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".superdex_root").write_text("{}")
            _write_json(
                root / "leaf_golden.superdex_bot",
                _minimal_bot("leaf_golden", ["joints/j1/friction/viscous"]),
            )
            _write_json(
                root / "combo_golden.superdex_bot",
                {"name": "combo_golden", "base": "leaf_golden.superdex_bot"},
            )
            _write_json(
                root / "station_golden.superdex_scene",
                {
                    "abstract": ["bots/robot/overrides"],
                    "bots": [{"name": "robot", "path": "combo_golden.superdex_bot"}],
                },
            )
            for serial, visc in (("u1", 0.3), ("u2", 0.9)):
                _write_json(
                    root / f"leaf_{serial}.superdex_bot",
                    {
                        "name": f"leaf_{serial}",
                        "base": "leaf_golden.superdex_bot",
                        "modifications": [
                            {
                                "Override": {
                                    "entries": [
                                        {
                                            "at": "joints/j1/friction/viscous",
                                            "value": visc,
                                        }
                                    ]
                                }
                            }
                        ],
                    },
                )
                _write_json(
                    root / f"station_{serial}.superdex_scene",
                    {
                        "base": "station_golden.superdex_scene",
                        "overrides": [
                            {
                                "at": "bots/robot/overrides",
                                "value": [
                                    {
                                        "replace": "leaf_golden.superdex_bot",
                                        "with": f"leaf_{serial}.superdex_bot",
                                    }
                                ],
                            }
                        ],
                    },
                )

            # N=2 through BotEntry::overrides replace/with produces exact [0.3, 0.9] spread
            # and tracks leaf_u1/leaf_u2 in provenance inputHashes.
            s_u1, s_u2 = (
                root / "station_u1.superdex_scene",
                root / "station_u2.superdex_scene",
            )
            doc2, prov2 = fleet.generate_fleet_dr(
                [("u1", s_u1), ("u2", s_u2)], anchor_dir=root
            )
            self.assertEqual(
                doc2["events"][0]["params"]["distribution"], ["uniform", 0.3, 0.9]
            )
            self.assertIn("leaf_u1.superdex_bot", prov2["inputHashes"])
            self.assertIn("leaf_u2.superdex_bot", prov2["inputHashes"])
            self.assertNotIn("singleSerialPlaceholder", prov2)

            # Single serial fails without --allow-single-serial, succeeds with it + --check.
            with self.assertRaisesRegex(ValueError, "at least 2 serial scenes"):
                fleet.generate_fleet_dr([("u1", s_u1)], anchor_dir=root)
            out1 = root / "single_fleet_dr.superdex_lab"
            cli_args = [
                "--scenes",
                str(s_u1),
                "--out",
                str(out1),
                "--allow-single-serial",
            ]
            self.assertEqual(fleet.run_cli(cli_args), 0)
            prov1 = json.loads(fleet.provenance_path_for(out1).read_text())
            self.assertTrue(prov1["singleSerialPlaceholder"])
            self.assertIn("N >= 2", prov1["note"])
            self.assertIn("leaf_u1.superdex_bot", prov1["inputHashes"])
            self.assertEqual(fleet.run_cli([*cli_args, "--check"]), 0)

    def test_partially_missing_abstract_joint_param_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".superdex_root").write_text("")
            arm = _minimal_bot("arm")
            arm["links"][1]["name"] = "l1"
            _write_json(root / "golden2.superdex_bot", arm)

            def station(name: str, bot: str) -> Path:
                return _write_json(
                    root / f"{name}.superdex_scene",
                    {
                        "metadata": {"name": name},
                        "bots": [{"name": "arm", "path": f"{bot}.superdex_bot"}],
                    },
                )

            s2 = station("s2", "golden2")
            for suffix, field, value in (
                ("", "joints/j1/inertia", 0.02),
                ("_link", "links/l1/contact/coulombFrictionCoefficient", 0.7),
                ("_stiff", "joints/j1/limitStiffness", 1000.0),
            ):
                with self.subTest(field=field):
                    golden = f"golden{suffix}1.superdex_bot"
                    _write_json(root / golden, {**arm, "abstract": [field]})
                    fit = f"fit{suffix}1"
                    entry = {"at": field, "value": value}
                    _write_json(
                        root / f"{fit}.superdex_bot",
                        {
                            "name": f"arm{suffix}_s1",
                            "base": golden,
                            "modifications": [{"Override": {"entries": [entry]}}],
                        },
                    )
                    s1 = station(f"s1{suffix}", fit)
                    with self.assertRaisesRegex(ValueError, r"present on 1/2 serials"):
                        fleet.generate_fleet_dr(
                            [("s1", s1), ("s2", s2)], anchor_dir=root
                        )

    def test_bot_missing_from_one_serial_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".superdex_root").write_text("", encoding="utf-8")
            _write_json(root / "arm.superdex_bot", _minimal_bot("arm"))
            s1 = _write_json(
                root / "s1.superdex_scene",
                {
                    "metadata": {"name": "s1"},
                    "bots": [
                        {"name": "left", "path": "arm.superdex_bot"},
                        {"name": "right", "path": "arm.superdex_bot"},
                    ],
                },
            )
            s2 = _write_json(
                root / "s2.superdex_scene",
                {
                    "metadata": {"name": "s2"},
                    "bots": [{"name": "left", "path": "arm.superdex_bot"}],
                },
            )
            with self.assertRaisesRegex(ValueError, r"present on 1/2 serials"):
                fleet.generate_fleet_dr([("s1", s1), ("s2", s2)], anchor_dir=root)

    def test_committed_t5_and_t3_single_serial_fleet_dr_pass_check(self) -> None:
        """Real committed T5 (adp6) & T3 (t3_adp) single-serial placeholders stay in sync."""
        assets_env = os.environ.get("MOCHI_ASSETS_PATH")
        self.assertTrue(
            bool(assets_env),
            "MOCHI_ASSETS_PATH must be set via test_assets on test_generate_fleet_dr",
        )
        assert assets_env is not None
        stations_root = Path(assets_env) / "bots" / "internal" / "stations"
        if not stations_root.is_dir():
            # OSS / external builds exclude internal/ stations.
            return
        for family, scene_name in (
            ("T5", "adp6.superdex_scene"),
            ("T3", "t3_adp.superdex_scene"),
        ):
            station_dir = stations_root / family
            scene_path = station_dir / scene_name
            out_path = station_dir / "fleet_dr.superdex_lab"
            with self.subTest(family=family):
                self.assertEqual(
                    fleet.run_cli(
                        [
                            "--scenes",
                            str(scene_path),
                            "--out",
                            str(out_path),
                            "--allow-single-serial",
                            "--check",
                        ]
                    ),
                    0,
                    f"Committed {family} fleet DR placeholder out of sync; re-run "
                    "superdex_generate_fleet_dr --allow-single-serial",
                )
                prov = json.loads(fleet.provenance_path_for(out_path).read_text())
                self.assertTrue(prov.get("singleSerialPlaceholder"))
                self.assertIn("N >= 2", prov.get("note", ""))
