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
import math
import os
import tempfile
import unittest
from pathlib import Path

from apps.mpc.curves import BezierCurve, create_curve, CurveParams, CurveType
from superdex.lab.mpc.recipe_manifest import (
    algorithm_of,
    BEZIER_MAX_KNOTS,
    BEZIER_MIN_KNOTS,
    CURVE_TYPES,
    load_recipe_manifest,
    load_recipes,
    parse_recipe,
    PIECEWISE_MIN_KNOTS,
    PSORecipe,
    PUBLIC_RECIPE_MANIFEST,
    recipe_names,
    resolve_config,
    select_recipe,
    UniformGuessRecipe,
)

_ENV_ID = "superdex_mpc/AntGait-v0"
_EXPECTED_ASSOCIATIONS = (
    (_ENV_ID, "pso"),
    (_ENV_ID, "pso_offline"),
)


def _public_config(algorithm: str) -> dict[str, object]:
    manifest = json.loads(PUBLIC_RECIPE_MANIFEST.read_text(encoding="utf-8"))
    relative = manifest[_ENV_ID]["recipes"][algorithm]
    return json.loads(
        (PUBLIC_RECIPE_MANIFEST.parent / relative).read_text(encoding="utf-8")
    )


def _parse(algorithm: str, config: dict[str, object]):
    return parse_recipe(
        _ENV_ID,
        "ant_gait",
        algorithm,
        resolve_config(algorithm, config),
    )


def _write_manifest(directory: Path, relative_path: str) -> Path:
    manifest = directory / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                _ENV_ID: {
                    "slug": "ant_gait",
                    "recipes": {"pso": relative_path},
                }
            }
        ),
        encoding="utf-8",
    )
    return manifest


class RecipeManifestTest(unittest.TestCase):
    def test_public_associations_match_frozen_baseline(self) -> None:
        self.assertEqual(("pso", "pso_offline"), recipe_names())
        actual = tuple(
            sorted(
                (env_id, name)
                for name in recipe_names()
                for env_id in load_recipes(name)
            )
        )
        self.assertEqual(_EXPECTED_ASSOCIATIONS, actual)
        pso = load_recipes("pso")[_ENV_ID]
        self.assertIsInstance(pso.optimizer, PSORecipe)
        self.assertEqual("online", pso.schedule.mode)
        self.assertEqual(math.inf, pso.curve.clamp_alpha)
        self.assertEqual(64, pso.optimizer.population)
        self.assertEqual(0.5, pso.schedule.initial_guess)
        self.assertEqual(1000, pso.run.steps)
        offline = load_recipes("pso_offline")[_ENV_ID]
        for recipe in (pso, offline):
            self.assertEqual("multi_sine_wave_fixed_frequency", recipe.curve.type)

    def test_ant_offline_pso_recipe_pre_optimizes_an_open_loop_sine_gait(self) -> None:
        offline = load_recipes("pso_offline")[_ENV_ID]
        self.assertEqual("ant_gait", offline.slug)
        self.assertEqual("pso_offline", offline.name)
        self.assertEqual("pso", offline.algorithm)
        self.assertIsInstance(offline.optimizer, PSORecipe)
        self.assertEqual("pre_optimize", offline.schedule.mode)
        self.assertFalse(offline.schedule.restart_every_horizon)
        self.assertEqual("multi_sine_wave_fixed_frequency", offline.curve.type)
        self.assertEqual(20.0, offline.curve.horizon)
        self.assertEqual(300, offline.optimizer.population)
        self.assertEqual(100, offline.optimizer.num_iteration)
        self.assertEqual(
            UniformGuessRecipe(low=-1.0, high=1.0, seed=0),
            offline.schedule.initial_guess,
        )

    def test_recipe_names_select_their_algorithm(self) -> None:
        for name, algorithm in (
            ("pso", "pso"),
            ("pso_offline", "pso"),
        ):
            with self.subTest(name):
                self.assertEqual(algorithm, algorithm_of(name))

    def test_invalid_recipe_names_are_rejected(self) -> None:
        for name in (
            "cem",
            "offline_pso",
            "PSO",
            "pso-offline",
            "",
        ):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "Invalid MPC recipe name"):
                    algorithm_of(name)

    def test_curve_rules_mirror_the_curves(self) -> None:
        self.assertEqual({t.name.lower() for t in CurveType}, set(CURVE_TYPES))
        self.assertEqual(BEZIER_MIN_KNOTS, BezierCurve.MIN_ORDER + 1)
        self.assertEqual(BEZIER_MAX_KNOTS, BezierCurve.MAX_ORDER + 1)
        limits = ((0.0, 1.0, math.inf),)
        with self.assertRaises(ValueError):
            create_curve(
                CurveParams(
                    type=CurveType.PIECEWISE_LINEAR,
                    control_limits=limits,
                    number_of_knots=PIECEWISE_MIN_KNOTS - 1,
                )
            )
        create_curve(
            CurveParams(
                type=CurveType.PIECEWISE_LINEAR,
                control_limits=limits,
                number_of_knots=PIECEWISE_MIN_KNOTS,
            )
        )

    def test_recipes_never_contain_environment_configuration(self) -> None:
        self.assertNotIn("env_config", _public_config("pso"))

    def test_rejects_unknown_fields(self) -> None:
        for name, section, field in (
            ("top_level", "env_config", None),
            ("curve", "curve", "unknown"),
            ("optimizer", "optimizer", "unknown"),
            ("schedule", "schedule", "unknown"),
            ("rollout", "rollout", "unknown"),
            ("run", "run", "unknown"),
        ):
            with self.subTest(name):
                config = _public_config("pso")
                if field is None:
                    config[section] = {}
                else:
                    config[section][field] = 1
                with self.assertRaisesRegex(ValueError, "Unknown"):
                    _parse("pso", config)

    def test_rejects_invalid_values(self) -> None:
        for name, algorithm, update, message in (
            ("curve_type", "pso", {"curve": {"type": "spline"}}, "Unknown curve.type"),
            ("mode", "pso", {"schedule": {"mode": "offline"}}, "schedule.mode"),
            (
                "guess_type",
                "pso",
                {"schedule": {"mode": "pre_optimize", "initial_guess": {"type": "x"}}},
                "must be 'uniform'",
            ),
            (
                "guess_bounds",
                "pso",
                {
                    "schedule": {
                        "mode": "pre_optimize",
                        "initial_guess": {"type": "uniform", "low": 1.0, "high": 0.0},
                    }
                },
                "below high",
            ),
            (
                "empty_guess_vector",
                "pso",
                {"schedule": {"initial_guess": []}},
                "must not be empty",
            ),
            ("divergent_inertia", "pso", {"optimizer": {"w": 1.0}}, "less than 1"),
        ):
            with self.subTest(name):
                config = _public_config(algorithm)
                for section, fields in update.items():
                    if section == "schedule" and fields.get("mode") == "pre_optimize":
                        config[section] = {"mode": "pre_optimize"}
                    config[section].update(fields)
                with self.assertRaisesRegex(ValueError, message):
                    _parse(algorithm, config)

    def test_select_recipe_rejects_missing_and_malformed_recipes(self) -> None:
        with self.assertRaisesRegex(ValueError, "No 'pso' MPC recipe is registered"):
            select_recipe("superdex_gym/CarDrive-v0", "pso")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recipe.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(TypeError, "must contain a JSON object"):
                select_recipe(_ENV_ID, "pso", recipe_file=path)

    def test_schedule_defaults_depend_on_the_mode(self) -> None:
        online = _parse("pso", _public_config("pso")).schedule
        self.assertTrue(online.warm_start)
        self.assertEqual(0.5, online.initial_guess)
        config = _public_config("pso")
        config["schedule"] = {"mode": "pre_optimize"}
        offline = _parse("pso", config).schedule
        self.assertFalse(offline.warm_start)
        self.assertFalse(offline.restart_every_horizon)
        self.assertEqual(
            (1, 0),
            (offline.replan_every, offline.reset_seed),
        )

    def test_rejects_boolean_numeric_values(self) -> None:
        for name, section, field in (
            ("population", "optimizer", "population"),
            ("iterations", "optimizer", "num_iteration"),
            ("horizon", "curve", "horizon"),
            ("steps", "run", "steps"),
        ):
            with self.subTest(name):
                config = _public_config("pso")
                config[section][field] = True
                with self.assertRaisesRegex(TypeError, "must be"):
                    _parse("pso", config)

    def test_rejects_non_finite_numbers_except_inf_literals(self) -> None:
        config = _public_config("pso")
        config["curve"]["horizon"] = math.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            _parse("pso", config)
        config = _public_config("pso")
        config["curve"]["clamp_alpha"] = math.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            _parse("pso", config)

    def test_rejects_indivisible_rollout_worker_sizing(self) -> None:
        config = _public_config("pso")
        config["rollout"] = {"num_envs": 3, "num_envs_per_worker": 2}
        with self.assertRaisesRegex(ValueError, "must be divisible"):
            _parse("pso", config)

    def test_rejects_fields_from_other_optimizer(self) -> None:
        pso = _public_config("pso")
        pso["optimizer"]["beta"] = "inf"
        with self.assertRaisesRegex(ValueError, "beta"):
            _parse("pso", pso)

    def test_rejects_invalid_curve_specific_knot_counts(self) -> None:
        pso = _public_config("pso")
        pso["curve"].update({"type": "bezier_curve", "number_of_knots": 2})
        with self.assertRaisesRegex(ValueError, r"\[3, 9\]"):
            _parse("pso", pso)
        pso = _public_config("pso")
        pso["curve"].update({"type": "piecewise_linear", "number_of_knots": 1})
        with self.assertRaisesRegex(ValueError, ">= 2"):
            _parse("pso", pso)

    def test_rejects_negative_seeds(self) -> None:
        for name, section, field in (
            ("optimizer", "optimizer", "seed"),
            ("reset", "schedule", "reset_seed"),
        ):
            with self.subTest(name):
                config = _public_config("pso")
                config[section][field] = -1
                with self.assertRaisesRegex(ValueError, ">= 0"):
                    _parse("pso", config)

    def test_invalid_uniform_guess_seed(self) -> None:
        config = _public_config("pso")
        config["schedule"] = {
            "mode": "pre_optimize",
            "initial_guess": {
                "type": "uniform",
                "low": -1.0,
                "high": 1.0,
                "seed": 2**32,
            },
            "restart_every_horizon": False,
            "reset_seed": 0,
        }
        with self.assertRaisesRegex(ValueError, "<="):
            _parse("pso", config)

    def test_initial_guess_vector_is_strictly_parsed(self) -> None:
        config = _public_config("pso")
        config["schedule"]["initial_guess"] = [0.25, 0.75]
        self.assertEqual((0.25, 0.75), _parse("pso", config).schedule.initial_guess)

        config["schedule"]["initial_guess"] = [0.25, "x"]
        with self.assertRaisesRegex(TypeError, r"initial_guess\[1\]"):
            _parse("pso", config)

    def test_uniform_initial_guess_is_accepted_online(self) -> None:
        config = _public_config("pso")
        config["schedule"]["initial_guess"] = {
            "type": "uniform",
            "low": -1.0,
            "high": 1.0,
            "seed": 0,
        }
        self.assertEqual(
            UniformGuessRecipe(low=-1.0, high=1.0, seed=0),
            _parse("pso", config).schedule.initial_guess,
        )

    def test_override_precedence_and_type_validation(self) -> None:
        recipe = select_recipe(
            _ENV_ID,
            "pso",
            overrides=("run.steps=7", "run.steps=8", "rollout.num_envs=3"),
            steps=9,
            num_envs=4,
        )
        self.assertEqual(9, recipe.run.steps)
        self.assertEqual(4, recipe.rollout.num_envs)
        with self.assertRaisesRegex(TypeError, "population"):
            select_recipe(
                _ENV_ID,
                "pso",
                overrides=("optimizer.population=true",),
            )
        with self.assertRaisesRegex(ValueError, "SECTION.FIELD=JSON"):
            select_recipe(_ENV_ID, "pso", overrides=("optimizer=1",))

    def test_mode_specific_fields_are_rejected(self) -> None:
        pso = _public_config("pso")
        pso["schedule"]["restart_every_horizon"] = True
        with self.assertRaisesRegex(ValueError, "restart_every_horizon"):
            _parse("pso", pso)

    def test_mode_override_points_to_recipe_files(self) -> None:
        with self.assertRaisesRegex(ValueError, "in_opt.*--recipe-file"):
            select_recipe(_ENV_ID, "pso", overrides=('schedule.mode="pre_optimize"',))

    def test_manifest_inherits_path_escape_protection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = _write_manifest(Path(temporary), "../pso.json")
            with self.assertRaisesRegex(ValueError, "must stay below"):
                load_recipe_manifest(manifest, "pso")

    def test_manifest_inherits_symlink_escape_protection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_root = root / "manifest"
            manifest_root.mkdir()
            outside = root / "pso.json"
            outside.write_text(json.dumps(_public_config("pso")), encoding="utf-8")
            link = manifest_root / "pso.json"
            try:
                link.symlink_to(outside)
            except OSError as error:
                if os.name == "nt" and getattr(error, "winerror", None) == 1314:
                    self.skipTest("Windows symbolic-link privilege is unavailable.")
                raise
            manifest = _write_manifest(manifest_root, "pso.json")
            with self.assertRaisesRegex(ValueError, "must stay below"):
                load_recipe_manifest(manifest, "pso")

    def test_manifest_inherits_duplicate_protection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            roots = (Path(temporary) / "first", Path(temporary) / "second")
            manifests = []
            for root in roots:
                root.mkdir()
                (root / "pso.json").write_text(
                    json.dumps(_public_config("pso")), encoding="utf-8"
                )
                manifests.append(_write_manifest(root, "pso.json"))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_recipes("pso", tuple(manifests))

    def test_custom_recipe_uses_code_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "custom.json"
            path.write_text(
                json.dumps(
                    {
                        "description": "custom",
                        "schedule": {"mode": "online"},
                    }
                ),
                encoding="utf-8",
            )
            recipe = select_recipe(_ENV_ID, "pso", recipe_file=path)
        self.assertEqual(64, recipe.optimizer.population)
        self.assertEqual(400, recipe.run.steps)
        self.assertEqual("bezier_curve", recipe.curve.type)
