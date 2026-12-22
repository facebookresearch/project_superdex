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

import contextlib
import dataclasses
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gymnasium as gym
import numpy as np
from apps.mpc import run_mpc
from apps.mpc.curves import create_curve
from apps.mpc.mppi import MPPIOptimizer
from apps.mpc.pso import ParticleSwarmOptimizer
from superdex.lab.mpc.recipe_manifest import (
    ALGORITHMS,
    load_recipes,
    MPCRecipe,
    UniformGuessRecipe,
)
from test.apps.mpc.toy_env import PointMassEnv

_ENV_ID = "superdex_mpc/AntGait-v0"
_HISTORY = object()


class _FakeEnv:
    def __init__(
        self,
        events: list[object],
        outcomes: list[tuple[float, bool, bool, dict[str, object]]] | None = None,
    ) -> None:
        self.events = events
        self.outcomes = outcomes or [(1.0, False, False, {})]
        self.action_space = gym.spaces.Box(
            low=np.array([-1.0]), high=np.array([1.0]), dtype=np.float64
        )
        self.unwrapped = self
        self.index = 0
        self.viewer: object | None = None

    def get_control_timestep(self) -> float:
        return 0.5

    def get_renderer(self) -> object | None:
        return self.viewer

    def user_requested_close(self) -> bool:
        return self.viewer is not None and self.viewer.user_requested_close()

    def reset(self, *, seed: int | None = None):
        self.events.append(("reset", seed))
        return np.zeros(1), {}

    def step(self, action: np.ndarray):
        self.events.append(("step", tuple(action)))
        reward, terminated, truncated, info = self.outcomes[
            min(self.index, len(self.outcomes) - 1)
        ]
        self.index += 1
        return np.zeros(1), reward, terminated, truncated, info

    def close(self) -> None:
        self.events.append("close")


class _FakeController:
    def __init__(self, events: list[object], parameters: np.ndarray) -> None:
        self.events = events
        self.curve = SimpleNamespace(parameters=parameters)
        self.last_flags: list[bool] = []
        self.optimization_history = lambda: _HISTORY

    def prepare(self, env: _FakeEnv) -> None:
        self.events.append("prepare")

    def act(self, env: _FakeEnv, *, last: bool = False) -> np.ndarray:
        self.last_flags.append(last)
        self.events.append("act")
        return np.zeros(1)

    def reset(self) -> None:
        self.events.append("controller_reset")

    def __enter__(self):
        self.events.append("controller_enter")
        return self

    def __exit__(self, *ignored: object) -> None:
        self.events.append("controller_exit")


class RunMPCTest(unittest.TestCase):
    def test_list_mode_does_not_create_environment_or_workers(self) -> None:
        output = io.StringIO()
        with (
            mock.patch.object(
                run_mpc,
                "_list_rows",
                return_value=((_ENV_ID, "pso", "description"),),
            ),
            mock.patch.object(run_mpc, "make_mpc_env") as make_env,
            mock.patch.object(run_mpc, "_build_controller") as build_controller,
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(0, run_mpc.main(["--list"]))
        self.assertEqual(f"{_ENV_ID}\tpso\tdescription\n", output.getvalue())
        make_env.assert_not_called()
        build_controller.assert_not_called()

    def test_cli_forwards_all_flags(self) -> None:
        recipe = Path("recipe.json")
        params = Path("params.json")
        with mock.patch.object(run_mpc, "run") as run:
            self.assertEqual(
                0,
                run_mpc.main(
                    [
                        "--env",
                        _ENV_ID,
                        "--algorithm",
                        "pso",
                        "--recipe-file",
                        str(recipe),
                        "--set",
                        "run.steps=3",
                        "--set",
                        "run.steps=4",
                        "--steps",
                        "5",
                        "--params-file",
                        str(params),
                        "--num-envs",
                        "6",
                        "--render-mode",
                        "none",
                        "--log-info",
                        "rotation_case",
                        "--log-info",
                        "is_success",
                    ]
                ),
            )
        run.assert_called_once_with(
            _ENV_ID,
            "pso",
            recipe_file=recipe,
            overrides=["run.steps=3", "run.steps=4"],
            steps=5,
            params_file=params,
            num_envs=6,
            render_mode="none",
            log_info=["rotation_case", "is_success"],
        )

    def test_cli_selects_named_recipes(self) -> None:
        with mock.patch.object(run_mpc, "run") as run:
            run_mpc.main(["--env", _ENV_ID, "--recipe", "pso_offline"])
        self.assertEqual((_ENV_ID, "pso_offline"), run.call_args.args)

    def test_cli_rejects_both_algorithm_and_recipe(self) -> None:
        with (
            mock.patch.object(run_mpc, "run") as run,
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            run_mpc.main(
                ["--env", _ENV_ID, "--algorithm", "pso", "--recipe", "pso_offline"]
            )
        run.assert_not_called()

    def test_invalid_override_fails_before_environment_creation(self) -> None:
        with (
            mock.patch.object(run_mpc, "make_mpc_env") as make_env,
            self.assertRaisesRegex(ValueError, "Unknown optimizer field"),
        ):
            run_mpc.run(
                _ENV_ID,
                "pso",
                overrides=("optimizer.beta=1",),
                render_mode="none",
            )
        make_env.assert_not_called()

    def test_successful_parameter_load_does_not_call_rollout_factory(self) -> None:
        events: list[object] = []
        env = _FakeEnv(events)
        recipe = load_recipes("pso")[_ENV_ID]
        recipe = dataclasses.replace(
            recipe,
            schedule=dataclasses.replace(recipe.schedule, mode="pre_optimize"),
            run=dataclasses.replace(recipe.run, steps=1),
        )
        curve_params = run_mpc._curve_params(recipe.curve, env.action_space)
        parameters = np.full(create_curve(curve_params).dimension, 0.25)
        controller = _FakeController(events, parameters)

        def build_controller(*args, **kwargs):
            np.testing.assert_array_equal(parameters, args[4])
            return controller

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "params.json"
            path.write_text(
                json.dumps(
                    {
                        **run_mpc._plan_metadata(_ENV_ID, "pso", recipe),
                        "params": parameters.tolist(),
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    run_mpc, "make_mpc_env", return_value=env
                ) as make_env,
                mock.patch.object(run_mpc, "select_recipe", return_value=recipe),
                mock.patch.object(
                    run_mpc, "_build_controller", side_effect=build_controller
                ),
            ):
                summary = run_mpc.run(
                    _ENV_ID,
                    "pso",
                    steps=1,
                    params_file=path,
                    render_mode="none",
                )
        self.assertEqual(1.0, summary.total_return)
        self.assertEqual(1, make_env.call_count)

    def _pre_optimize_recipe(self) -> MPCRecipe:
        recipe = load_recipes("pso")[_ENV_ID]
        return dataclasses.replace(
            recipe,
            schedule=dataclasses.replace(recipe.schedule, mode="pre_optimize"),
            run=dataclasses.replace(recipe.run, steps=1),
        )

    def _run_with_params_file(
        self, path: Path, recipe: MPCRecipe | None = None
    ) -> list[object]:
        """Runs a pre-optimize recipe whose controller has a known plan, and returns
        the preoptimized parameters handed to the controller factory."""
        events: list[object] = []
        env = _FakeEnv(events)
        recipe = recipe if recipe is not None else self._pre_optimize_recipe()
        curve = create_curve(run_mpc._curve_params(recipe.curve, env.action_space))
        curve.set_parameters(np.full(curve.dimension, 0.3))
        controller = _FakeController(events, curve.parameters)
        controller.curve = curve
        preoptimized: list[object] = []

        def build_controller(*args, **kwargs):
            preoptimized.append(args[4])
            return controller

        with (
            mock.patch.object(run_mpc, "make_mpc_env", return_value=env),
            mock.patch.object(run_mpc, "select_recipe", return_value=recipe),
            mock.patch.object(
                run_mpc, "_build_controller", side_effect=build_controller
            ),
        ):
            run_mpc.run(_ENV_ID, "pso", params_file=path, render_mode="none")
        return preoptimized

    def test_missing_parameter_file_is_written_after_optimizing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nested" / "params.json"
            self.assertEqual([None], self._run_with_params_file(path))
            saved = json.loads(
                path.read_text(encoding="utf-8"),
                parse_constant=lambda token: self.fail(f"Invalid JSON: {token}"),
            )
        self.assertEqual(_ENV_ID, saved.pop("env_id"))
        self.assertEqual("pso", saved.pop("recipe"))
        recipe = self._pre_optimize_recipe()
        self.assertEqual(
            {**dataclasses.asdict(recipe.curve), "clamp_alpha": "inf"},
            saved.pop("curve"),
        )
        self.assertEqual(dataclasses.asdict(recipe.optimizer), saved.pop("optimizer"))
        self.assertEqual(dataclasses.asdict(recipe.schedule), saved.pop("schedule"))
        np.testing.assert_array_equal(
            np.full(len(saved["params"]), 0.3), saved.pop("params")
        )
        self.assertEqual({}, saved)

    def test_saved_plan_rejects_changed_optimizer_and_schedule_but_not_run(
        self,
    ) -> None:
        recipe = self._pre_optimize_recipe()
        dimension = create_curve(
            run_mpc._curve_params(recipe.curve, _FakeEnv([]).action_space)
        ).dimension
        recipe = dataclasses.replace(
            recipe,
            schedule=dataclasses.replace(
                recipe.schedule, initial_guess=(0.2,) * dimension
            ),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "params.json"
            self.assertEqual([None], self._run_with_params_file(path, recipe))
            contents = path.read_text(encoding="utf-8")
            longer_run = dataclasses.replace(
                recipe, run=dataclasses.replace(recipe.run, steps=2)
            )
            (params,) = self._run_with_params_file(path, longer_run)
            np.testing.assert_array_equal(params, np.full(dimension, 0.3))
            for section, overrides in (
                ("schedule", {"reset_seed": 7}),
                ("schedule", {"initial_guess": (0.4,) * dimension}),
                ("optimizer", {"seed": 7}),
                ("optimizer", {"population": 32}),
            ):
                with self.subTest(section=section, overrides=overrides):
                    updated = dataclasses.replace(getattr(recipe, section), **overrides)
                    changed = dataclasses.replace(recipe, **{section: updated})
                    with self.assertRaisesRegex(run_mpc.RecipeError, f"{section} is"):
                        self._run_with_params_file(path, changed)
                    self.assertEqual(contents, path.read_text(encoding="utf-8"))

    def test_unusable_parameter_file_is_rejected_and_kept(self) -> None:
        recipe = self._pre_optimize_recipe()
        dimension = create_curve(
            run_mpc._curve_params(recipe.curve, _FakeEnv([]).action_space)
        ).dimension
        metadata = run_mpc._plan_metadata(_ENV_ID, "pso", recipe)
        valid = [0.5] * dimension
        cases = {
            "not_json": "{",
            "params_only": json.dumps({"params": valid}),
            "extra_key": json.dumps({**metadata, "params": valid, "other": 1}),
            "other_recipe": json.dumps(
                {**metadata, "recipe": "pso_offline", "params": valid}
            ),
            "wrong_size": json.dumps({**metadata, "params": [0.5]}),
            "not_finite": json.dumps({**metadata, "params": [math.nan] + valid[1:]}),
        }
        for name, contents in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "params.json"
                path.write_text(contents, encoding="utf-8")
                with self.assertRaisesRegex(run_mpc.RecipeError, "Cannot use"):
                    self._run_with_params_file(path)
                self.assertEqual(contents, path.read_text(encoding="utf-8"))

    def test_cli_reports_recipe_errors_as_usage_errors(self) -> None:
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            run_mpc.main(
                ["--env", _ENV_ID, "--recipe", "pso", "--set", "optimizer.beta=1"]
            )
        self.assertEqual(2, raised.exception.code)
        self.assertIn("Unknown optimizer field", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_cli_reports_unavailable_human_viewer_as_usage_error(self) -> None:
        stderr = io.StringIO()
        with (
            mock.patch.object(run_mpc, "MOCHI_RENDERER_VIEWER_AVAILABLE", False),
            mock.patch.object(run_mpc, "make_mpc_env") as make_env,
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            run_mpc.main(
                ["--env", _ENV_ID, "--recipe", "pso", "--render-mode", "human"]
            )
        self.assertEqual(2, raised.exception.code)
        self.assertIn("--render-mode human is unavailable", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        make_env.assert_not_called()

    def test_cli_reports_curve_and_schedule_validation_as_usage_errors(self) -> None:
        for name, override, message in (
            ("pso", "curve.horizon=0.01", "replan window"),
            ("pso", "curve.horizon=1e-12", "at least one rollout step"),
            ("pso_offline", "curve.horizon=1e-12", "at least one rollout step"),
            ("pso", "schedule.initial_guess=[0.2,0.3]", "initial_guess has 2 values"),
        ):
            with self.subTest(name=name, override=override):
                events: list[object] = []
                stderr = io.StringIO()
                with (
                    mock.patch.object(
                        run_mpc, "make_mpc_env", return_value=_FakeEnv(events)
                    ),
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as raised,
                ):
                    run_mpc.main(
                        [
                            "--env",
                            _ENV_ID,
                            "--recipe",
                            name,
                            "--set",
                            override,
                            "--render-mode",
                            "none",
                        ]
                    )
                self.assertEqual(2, raised.exception.code)
                self.assertIn(message, stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())
                self.assertEqual([("reset", 0), "close"], events)

    def test_parameter_file_requires_a_pre_optimize_recipe(self) -> None:
        with (
            mock.patch.object(run_mpc, "make_mpc_env") as make_env,
            self.assertRaisesRegex(ValueError, "only valid for pre_optimize"),
        ):
            run_mpc.run(
                _ENV_ID, "pso", params_file=Path("params.json"), render_mode="none"
            )
        make_env.assert_not_called()

    def _run_steps(
        self, viewer: object | None, steps: int
    ) -> tuple[list[object], run_mpc.RunSummary]:
        events: list[object] = []
        env = _FakeEnv(events)
        env.viewer = viewer
        recipe = load_recipes("mppi")[_ENV_ID]
        recipe = dataclasses.replace(
            recipe, run=dataclasses.replace(recipe.run, steps=steps)
        )
        with (
            mock.patch.object(run_mpc, "make_mpc_env", return_value=env),
            mock.patch.object(run_mpc, "select_recipe", return_value=recipe),
            mock.patch.object(
                run_mpc,
                "_build_controller",
                return_value=_FakeController(events, np.zeros(1)),
            ),
            mock.patch.object(
                run_mpc.plot,
                "plot_history",
                side_effect=lambda v, h: events.append(("plot", v, h)),
            ),
        ):
            summary = run_mpc.run(_ENV_ID, "mppi", render_mode="none")
        return events, summary

    def test_optimizer_plots_after_prepare_and_every_step_with_a_viewer(self) -> None:
        viewer = SimpleNamespace(user_requested_close=lambda: False)
        events, _ = self._run_steps(viewer, steps=2)
        plots = [e for e in events if isinstance(e, tuple) and e[0] == "plot"]
        self.assertEqual([("plot", viewer, _HISTORY)] * 3, plots)
        self.assertEqual(
            ("plot", viewer, _HISTORY), events[events.index("prepare") + 1]
        )

    def test_closing_the_viewer_stops_the_replay(self) -> None:
        steps_until_close = iter([False, True])
        viewer = SimpleNamespace(user_requested_close=lambda: next(steps_until_close))
        events, summary = self._run_steps(viewer, steps=5)
        self.assertEqual(2, sum(e == "act" for e in events))
        self.assertEqual(2.0, summary.total_return)  # The closing step is counted.
        self.assertEqual(["controller_exit", "close"], events[-2:])

    def test_optimizer_is_not_plotted_without_a_viewer(self) -> None:
        events, _ = self._run_steps(None, steps=2)
        self.assertFalse(any(isinstance(e, tuple) and e[0] == "plot" for e in events))

    def test_factory_dispatch_is_explicit(self) -> None:
        action_space = gym.spaces.Box(
            low=np.array([-1.0]), high=np.array([1.0]), dtype=np.float64
        )
        self.assertEqual({"pso", "mppi"}, set(run_mpc._OPTIMIZER_FACTORIES))
        self.assertEqual(set(ALGORITHMS), set(run_mpc._OPTIMIZER_FACTORIES))
        self.assertIsInstance(
            run_mpc._OPTIMIZER_FACTORIES["pso"](
                load_recipes("pso")[_ENV_ID], action_space
            ),
            ParticleSwarmOptimizer,
        )
        self.assertIsInstance(
            run_mpc._OPTIMIZER_FACTORIES["mppi"](
                load_recipes("mppi")[_ENV_ID], action_space
            ),
            MPPIOptimizer,
        )

    def test_controller_uses_the_recipe_advance_seed_setting(self) -> None:
        env = _FakeEnv([])
        recipe = load_recipes("mppi")[_ENV_ID]
        recipe = dataclasses.replace(
            recipe, optimizer=dataclasses.replace(recipe.optimizer, advance_seed=True)
        )
        curve_params = run_mpc._curve_params(recipe.curve, env.action_space)
        with mock.patch.object(run_mpc, "MPCController") as controller:
            run_mpc._build_controller(recipe, env, lambda: env, curve_params, None)
        controller.assert_called_once()
        _, optimizer, _, settings, _ = controller.call_args.args
        self.addCleanup(optimizer.close)
        self.assertTrue(settings.advance_seed)

    def test_uniform_guess_matches_legacy_random_state(self) -> None:
        recipe = load_recipes("pso")[_ENV_ID]
        recipe = dataclasses.replace(
            recipe,
            schedule=dataclasses.replace(
                recipe.schedule,
                mode="pre_optimize",
                initial_guess=UniformGuessRecipe(low=-1.0, high=1.0, seed=0),
            ),
        )
        actual = run_mpc._initial_guess(recipe, 7)
        expected = np.random.RandomState(0).uniform(-1.0, 1.0, 7)
        np.testing.assert_array_equal(expected, actual)

    def test_vector_guess_is_passed_through(self) -> None:
        recipe = load_recipes("pso")[_ENV_ID]
        parameters = (0.1, 0.2, 0.3)
        recipe = dataclasses.replace(
            recipe,
            schedule=dataclasses.replace(recipe.schedule, initial_guess=parameters),
        )
        self.assertEqual(parameters, run_mpc._initial_guess(recipe, len(parameters)))

    def test_replay_marks_the_window_that_has_no_successor(self) -> None:
        base = load_recipes("pso")[_ENV_ID]
        self.assertEqual(2, base.schedule.replan_every)
        for steps, flags in (
            (3, [False, True, True]),
            (4, [False, False, True, True]),
            (5, [False, False, False, True, True]),
        ):
            with self.subTest(steps=steps):
                recipe = dataclasses.replace(
                    base, run=dataclasses.replace(base.run, steps=steps)
                )
                controller = _FakeController([], np.zeros(1))
                run_mpc._replay(_FakeEnv([]), controller, recipe)
                self.assertEqual(flags, controller.last_flags)

    def test_generic_replay_logs_returns_and_terminations(self) -> None:
        events: list[object] = []
        env = _FakeEnv(
            events,
            outcomes=[
                (1.0, False, False, {}),
                (2.0, True, False, {"terminated_reason": "done"}),
                (3.0, False, True, {}),
            ],
        )
        controller = _FakeController(events, np.zeros(1))
        base = load_recipes("pso")[_ENV_ID]
        recipe = dataclasses.replace(
            base,
            curve=dataclasses.replace(base.curve, horizon=1.0),
            run=dataclasses.replace(base.run, steps=3),
        )
        with self.assertLogs(run_mpc.logger, level="INFO") as logs:
            summary = run_mpc._replay(env, controller, recipe)
        self.assertEqual(6.0, summary.total_return)
        self.assertEqual((3.0,), summary.horizon_returns)
        self.assertEqual(1, summary.terminations)
        self.assertEqual(1, summary.truncations)
        self.assertEqual({}, summary.final_info)
        output = "\n".join(logs.output)
        self.assertIn("interval return=3.00", output)
        self.assertIn("Return over the optimized horizon: 3.00", output)
        self.assertIn("Terminations: 1; truncations: 1", output)
        self.assertNotIn("torso", output.lower())
        self.assertNotIn("height", output.lower())

    def test_replay_logs_the_requested_info_keys(self) -> None:
        events: list[object] = []
        env = _FakeEnv(
            events,
            outcomes=[
                (1.0, False, False, {"rotation_case": 3}),
                (2.0, False, False, {"rotation_case": 0}),
            ],
        )
        base = load_recipes("pso")[_ENV_ID]
        recipe = dataclasses.replace(base, run=dataclasses.replace(base.run, steps=2))
        with (
            mock.patch.object(env, "get_control_timestep", return_value=1.0),
            self.assertLogs(run_mpc.logger, level="INFO") as logs,
        ):
            run_mpc._replay(
                env,
                _FakeController(events, np.zeros(1)),
                recipe,
                log_info=("rotation_case", "missing"),
            )
        first, second = [o for o in logs.output if "interval return" in o]
        self.assertTrue(first.endswith("cumulative return=1.00 rotation_case=3"), first)
        self.assertTrue(
            second.endswith("cumulative return=3.00 rotation_case=0"), second
        )
        (warning,) = [r for r in logs.records if r.levelname == "WARNING"]
        self.assertIn("--log-info key 'missing'", warning.getMessage())

    def test_horizon_restart_is_measured_from_the_last_episode_reset(self) -> None:
        events: list[object] = []
        env = _FakeEnv(
            events,
            outcomes=[
                (1.0, True, False, {}),
                (2.0, False, False, {}),
                (3.0, False, False, {}),
                (4.0, False, False, {}),
            ],
        )
        controller = _FakeController(events, np.zeros(1))
        base = load_recipes("pso")[_ENV_ID]
        recipe = dataclasses.replace(
            base,
            curve=dataclasses.replace(base.curve, horizon=1.5),
            schedule=dataclasses.replace(
                base.schedule,
                mode="pre_optimize",
                restart_every_horizon=True,
            ),
            run=dataclasses.replace(base.run, steps=4),
        )

        summary = run_mpc._replay(env, controller, recipe)

        self.assertEqual((9.0,), summary.horizon_returns)
        self.assertEqual(1, summary.terminations)
        self.assertEqual(2, events.count("controller_reset"))

    def test_every_horizon_is_measured_without_a_reset(self) -> None:
        events: list[object] = []
        env = _FakeEnv(events)
        controller = _FakeController(events, np.zeros(1))
        base = load_recipes("pso")[_ENV_ID]
        recipe = dataclasses.replace(
            base,
            curve=dataclasses.replace(base.curve, horizon=1.0),
            run=dataclasses.replace(base.run, steps=5),
        )

        summary = run_mpc._replay(env, controller, recipe)

        self.assertEqual((2.0, 2.0), summary.horizon_returns)
        self.assertEqual(0, events.count("controller_reset"))

    def test_optimizer_callback_best_restarts_with_each_optimization(self) -> None:
        callback = run_mpc._optimizer_callback("pso")
        with self.assertLogs(run_mpc.logger, level="INFO") as logs:
            callback(0, np.array([1.0, 5.0]))
            callback(1, np.array([3.0]))
            callback(0, np.array([2.0]))
        self.assertEqual(
            [
                "PSO Iteration=0 Globally Best=5.0",
                "PSO Iteration=1 Globally Best=5.0",
                "PSO Iteration=0 Globally Best=2.0",
            ],
            [record.getMessage() for record in logs.records],
        )
        callback = run_mpc._optimizer_callback("mppi")
        with self.assertLogs(run_mpc.logger, level="INFO") as logs:
            callback(0, np.array([1.0, 5.0]))
            callback(1, np.array([3.0, np.nan]))
            callback(0, np.array([2.0]))
        self.assertEqual(
            [
                "MPPI Iteration=0 Globally Best=5.0",
                "MPPI Iteration=1 Globally Best=5.0",
                "MPPI Iteration=0 Globally Best=2.0",
            ],
            [record.getMessage() for record in logs.records],
        )

    def test_render_resolution(self) -> None:
        def patched(
            binary: bool, interactive: bool, platform: str = "win32", display: str = ""
        ) -> contextlib.ExitStack:
            stack = contextlib.ExitStack()
            stack.enter_context(
                mock.patch.object(run_mpc, "MOCHI_RENDERER_VIEWER_AVAILABLE", binary)
            )
            stack.enter_context(
                mock.patch.object(
                    run_mpc, "is_interactive_viewer_available", lambda: interactive
                )
            )
            stack.enter_context(mock.patch.object(run_mpc.sys, "platform", platform))
            environ = {k: v for k, v in os.environ.items() if "DISPLAY" not in k}
            if display:
                environ["DISPLAY"] = display
            stack.enter_context(mock.patch.dict(os.environ, environ, clear=True))
            return stack

        for platform, display in (("win32", ""), ("linux", ":0")):
            with patched(True, True, platform, display):
                self.assertEqual("human", run_mpc._resolve_render_mode("auto"))
                self.assertEqual("human", run_mpc._resolve_render_mode("human"))
        for binary, interactive, platform, reason in (
            (False, True, "win32", "mochi_viewer_app"),
            (True, False, "win32", "only available in Meta-internal"),
            (True, True, "linux", "no display"),
        ):
            with patched(binary, interactive, platform):
                with self.assertWarnsRegex(UserWarning, reason):
                    self.assertIsNone(run_mpc._resolve_render_mode("auto"))
                with self.assertRaisesRegex(run_mpc.RecipeError, "--render-mode human"):
                    run_mpc._resolve_render_mode("human")
        self.assertIsNone(run_mpc._resolve_render_mode("none"))
        with self.assertRaisesRegex(ValueError, "Unknown render mode"):
            run_mpc._resolve_render_mode("rgb_array")

    def test_auto_falls_back_when_the_viewer_fails_to_start(self) -> None:
        env = object()
        failure = run_mpc.InteractiveViewerStartupError(
            "mochi_viewer_app exited with code 127"
        )
        with mock.patch.object(
            run_mpc, "make_mpc_env", side_effect=[failure, env]
        ) as make_env:
            with self.assertWarnsRegex(UserWarning, "failed to start"):
                self.assertIs(env, run_mpc._make_live_env(_ENV_ID, "human", "auto"))
        self.assertIsNone(make_env.call_args.kwargs["render_mode"])
        with (
            mock.patch.object(run_mpc, "make_mpc_env", side_effect=failure),
            self.assertRaises(RuntimeError),
        ):
            run_mpc._make_live_env(_ENV_ID, "human", "human")

    def test_auto_propagates_unrelated_environment_error(self) -> None:
        with mock.patch.object(
            run_mpc, "make_mpc_env", side_effect=RuntimeError("environment failed")
        ) as make_env:
            with self.assertRaisesRegex(RuntimeError, "environment failed"):
                run_mpc._make_live_env(_ENV_ID, "human", "auto")
        make_env.assert_called_once_with(_ENV_ID, render_mode="human")

    def test_plain_environments_have_no_viewer(self) -> None:
        env = PointMassEnv()
        controller = mock.Mock()
        run_mpc._plot_optimizer(env, controller)
        controller.optimization_history.assert_not_called()
        self.assertFalse(run_mpc._user_requested_close(env))
