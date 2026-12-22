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
    MPPIRecipe,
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
_ALLEGRO_ENV_ID = "superdex_mpc/AllegroCubeRotateLongEpisode-v0"
_CAR_ENV_ID = "superdex_gym/CarDrive-v0"
_EXPECTED_ASSOCIATIONS = (
    (_CAR_ENV_ID, "mppi"),
    (_ALLEGRO_ENV_ID, "mppi"),
    (_ENV_ID, "mppi"),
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
        self.assertEqual(("mppi", "pso", "pso_offline"), recipe_names())
        actual = tuple(
            sorted(
                (env_id, name)
                for name in recipe_names()
                for env_id in load_recipes(name)
            )
        )
        self.assertEqual(_EXPECTED_ASSOCIATIONS, actual)
        pso = load_recipes("pso")[_ENV_ID]
        mppi = load_recipes("mppi")[_ENV_ID]
        self.assertIsInstance(pso.optimizer, PSORecipe)
        self.assertIsInstance(mppi.optimizer, MPPIRecipe)
        self.assertEqual("online", pso.schedule.mode)
        self.assertEqual("online", mppi.schedule.mode)
        self.assertEqual(math.inf, pso.curve.clamp_alpha)
        self.assertEqual(math.inf, mppi.optimizer.beta)
        allegro = load_recipes("mppi")[_ALLEGRO_ENV_ID]
        self.assertEqual(64, len(allegro.schedule.initial_guess))
        self.assertEqual(1.5, allegro.curve.horizon)
        self.assertEqual(35.0, allegro.optimizer.beta)
        self.assertTrue(allegro.optimizer.advance_seed)
        self.assertEqual(64, allegro.optimizer.population)
        self.assertEqual(1, allegro.optimizer.num_iteration)
        self.assertEqual(16, allegro.rollout.num_envs)
        self.assertEqual(64, pso.optimizer.population)
        self.assertEqual(64, mppi.optimizer.population)
        self.assertEqual(0.5, pso.schedule.initial_guess)
        self.assertEqual(1000, pso.run.steps)
        self.assertEqual(1000, mppi.run.steps)
        offline = load_recipes("pso_offline")[_ENV_ID]
        for recipe in (pso, mppi, offline):
            self.assertEqual("multi_sine_wave_fixed_frequency", recipe.curve.type)

    def test_car_drive_recipe_is_online_mppi(self) -> None:
        car = load_recipes("mppi")[_CAR_ENV_ID]
        self.assertEqual("car_drive", car.slug)
        self.assertIsInstance(car.optimizer, MPPIRecipe)
        self.assertEqual("online", car.schedule.mode)
        self.assertEqual(2.0, car.curve.horizon)
        self.assertEqual(5, car.curve.number_of_knots)
        self.assertEqual((0.4,), car.optimizer.sigma)
        self.assertEqual(1000, car.run.steps)
        self.assertNotIn(_CAR_ENV_ID, load_recipes("pso"))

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
            ("mppi", "mppi"),
            ("pso_offline", "pso"),
            ("mppi_long_horizon", "mppi"),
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
        for algorithm in ("pso", "mppi"):
            self.assertNotIn("env_config", _public_config(algorithm))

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
            (
                "mppi_nominal_only",
                "mppi",
                {"optimizer": {"population": 1}},
                "at least 2 with include_nominal",
            ),
            (
                "mppi_rejection_sigma",
                "mppi",
                {"optimizer": {"sigma": [1.5]}},
                "at most 1 with clamp_parameters",
            ),
            (
                "online_mppi_without_warm_start",
                "mppi",
                {"schedule": {"warm_start": False}},
                "Online MPPI requires",
            ),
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
            select_recipe(_CAR_ENV_ID, "pso")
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

    def test_mppi_sine_curves_require_infinite_beta(self) -> None:
        for curve_type in ("multi_sine_wave", "multi_sine_wave_fixed_frequency"):
            with self.subTest(curve_type=curve_type):
                config = _public_config("mppi")
                config["curve"]["type"] = curve_type
                config["optimizer"]["beta"] = 10.0
                with self.assertRaisesRegex(ValueError, 'optimizer.beta="inf"'):
                    _parse("mppi", config)
                config["optimizer"]["beta"] = "inf"
                optimizer = _parse("mppi", config).optimizer
                self.assertIsInstance(optimizer, MPPIRecipe)
                self.assertEqual(math.inf, optimizer.beta)

    def test_optimizer_advance_seed_defaults_to_false_and_can_be_enabled(self) -> None:
        for algorithm in ("pso", "mppi"):
            with self.subTest(algorithm=algorithm):
                config = _public_config(algorithm)
                config["optimizer"].pop("advance_seed", None)
                self.assertFalse(_parse(algorithm, config).optimizer.advance_seed)
                config["optimizer"]["advance_seed"] = True
                self.assertTrue(_parse(algorithm, config).optimizer.advance_seed)

    def test_rejects_empty_mppi_sigma(self) -> None:
        config = _public_config("mppi")
        config["optimizer"]["sigma"] = []
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            _parse("mppi", config)

    def test_rejects_non_zero_centered_noise_curve(self) -> None:
        config = _public_config("mppi")
        config["optimizer"]["noise_curve"] = {"type": "multi_sine_wave_fixed_frequency"}
        with self.assertRaisesRegex(ValueError, "zero-centered"):
            _parse("mppi", config)

    def test_rejects_clamped_noise_curve(self) -> None:
        config = _public_config("mppi")
        config["optimizer"]["noise_curve"] = {
            "type": "bezier_curve",
            "use_input_clamping": True,
        }
        with self.assertRaisesRegex(ValueError, "must be false"):
            _parse("mppi", config)

    def test_rejects_noise_curve_horizon(self) -> None:
        config = _public_config("mppi")
        config["optimizer"]["noise_curve"] = {"type": "bezier_curve", "horizon": 0.5}
        with self.assertRaisesRegex(ValueError, "inherited from curve.horizon"):
            _parse("mppi", config)

    def test_noise_curve_inherits_the_primary_curve_shape(self) -> None:
        config = _public_config("mppi")
        config["curve"].update(
            {"type": "bezier_curve", "horizon": 1.5, "number_of_knots": 5}
        )
        config["optimizer"]["noise_curve"] = {"type": "bezier_curve"}
        noise_curve = _parse("mppi", config).optimizer.noise_curve
        self.assertIsNotNone(noise_curve)
        self.assertEqual(1.5, noise_curve.horizon)
        self.assertEqual(5, noise_curve.number_of_knots)

    def test_rejects_noise_for_non_additive_primary_curve(self) -> None:
        config = _public_config("mppi")
        config["curve"]["type"] = "multi_sine_wave"
        config["optimizer"]["noise_curve"] = {"type": "bezier_curve"}
        with self.assertRaisesRegex(ValueError, "does not support"):
            _parse("mppi", config)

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
        mppi = _public_config("mppi")
        mppi["optimizer"]["w"] = 0.8
        with self.assertRaisesRegex(ValueError, r"Unknown optimizer field\(s\): w\."):
            _parse("mppi", mppi)

    def test_rejects_invalid_curve_specific_knot_counts(self) -> None:
        mppi = _public_config("mppi")
        mppi["curve"].update({"type": "bezier_curve", "number_of_knots": 2})
        with self.assertRaisesRegex(ValueError, r"\[3, 9\]"):
            _parse("mppi", mppi)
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

    def test_new_fields_default_off(self) -> None:
        recipe = _parse("mppi", _public_config("mppi"))
        self.assertEqual(0.0, recipe.optimizer.ou_beta)
        self.assertTrue(recipe.schedule.asynchronous)
        self.assertIsNone(recipe.rollout.success_key)
        self.assertIsNone(recipe.rollout.termination_penalty)

    def test_new_fields_are_parsed(self) -> None:
        config = _public_config("mppi")
        config["curve"].update({"type": "piecewise_constant", "number_of_knots": 3})
        config["optimizer"].update({"seed": 7, "ou_beta": 0.85})
        config["schedule"]["asynchronous"] = False
        config["rollout"].update({"success_key": "success", "termination_penalty": -1})
        recipe = _parse("mppi", config)
        self.assertEqual(7, recipe.optimizer.seed)
        self.assertEqual(0.85, recipe.optimizer.ou_beta)
        self.assertFalse(recipe.schedule.asynchronous)
        self.assertEqual("success", recipe.rollout.success_key)
        self.assertEqual(-1.0, recipe.rollout.termination_penalty)

    def test_new_fields_are_validated(self) -> None:
        cases = (
            ("optimizer", {"ou_beta": 1.5}, ValueError, "ou_beta"),
            ("optimizer", {"ou_beta": 0.5}, ValueError, "does not support"),
            (
                "optimizer",
                {"ou_beta": 0.5, "noise_curve": {"type": "bezier_curve"}},
                ValueError,
                "noise_curve",
            ),
            ("schedule", {"asynchronous": False, "in_opt": True}, ValueError, "in_opt"),
            ("schedule", {"asynchronous": 1}, TypeError, "asynchronous"),
            ("rollout", {"success_key": 1}, TypeError, "success_key"),
            ("rollout", {"termination_penalty": "x"}, TypeError, "termination"),
            ("optimizer", {"seed": None}, TypeError, "optimizer.seed"),
        )
        for section, values, error, message in cases:
            with self.subTest(values=values):
                config = _public_config("mppi")
                config[section].update(values)
                with self.assertRaisesRegex(error, message):
                    _parse("mppi", config)

    def test_pso_rejects_a_success_key(self) -> None:
        config = _public_config("pso")
        config["rollout"]["success_key"] = "success"
        with self.assertRaisesRegex(ValueError, "only used by MPPI"):
            _parse("pso", config)

    def test_mppi_requires_an_initial_guess(self) -> None:
        for mode in (
            "online",
            "pre_optimize",
        ):
            with self.subTest(mode):
                config = _public_config("mppi")
                config["schedule"] = {"mode": mode, "initial_guess": None}
                with self.assertRaisesRegex(
                    ValueError, "non-null schedule.initial_guess"
                ):
                    _parse("mppi", config)

    def test_pre_optimize_mppi_accepts_the_default_guess(self) -> None:
        config = _public_config("mppi")
        config["schedule"] = {"mode": "pre_optimize"}
        recipe = _parse("mppi", config)
        self.assertEqual("pre_optimize", recipe.schedule.mode)
        self.assertEqual(0.5, recipe.schedule.initial_guess)

    def test_mode_specific_fields_are_rejected(self) -> None:
        for algorithm in ("pso", "mppi"):
            config = _public_config(algorithm)
            config["schedule"]["restart_every_horizon"] = True
            with self.assertRaisesRegex(ValueError, "restart_every_horizon"):
                _parse(algorithm, config)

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

    def test_custom_mppi_recipe_defaults_to_predictive_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "custom.json"
            path.write_text(
                json.dumps({"description": "custom", "schedule": {"mode": "online"}}),
                encoding="utf-8",
            )
            recipe = select_recipe(_ENV_ID, "mppi", recipe_file=path)
        self.assertIsInstance(recipe.optimizer, MPPIRecipe)
        self.assertEqual(math.inf, recipe.optimizer.beta)
        self.assertEqual((0.1,), recipe.optimizer.sigma)
        self.assertTrue(recipe.optimizer.include_nominal)
        self.assertTrue(recipe.optimizer.clamp_parameters)
        self.assertIsNone(recipe.optimizer.noise_curve)
