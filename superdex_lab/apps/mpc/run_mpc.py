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

"""Run recipe-driven model-predictive control on registered environments."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import logging
import math
import os
import pathlib
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from superdex.lab.gym.envs.mochi_env import InteractiveViewerStartupError
from superdex.lab.gym.viewer import is_interactive_viewer_available
from superdex.lab.mpc.recipe_manifest import (
    CurveRecipe,
    load_recipes,
    MPCRecipe,
    MPPIRecipe,
    PSORecipe,
    PUBLIC_RECIPE_MANIFEST,
    recipe_names,
    select_recipe,
    UniformGuessRecipe,
)
from superdex.lab.mpc.registration import make_mpc_env
from superdex.physics.viewer.mochi_renderer import MOCHI_RENDERER_VIEWER_AVAILABLE

from . import plot
from .controller import (
    ControllerConfigError,
    MPCController,
    Optimizer,
    OptimizerSettings,
    Schedule,
)
from .curves import create_curve, CurveParams, CurveType, ParametricCurve
from .mppi import MPPIOptimizer, MPPIParams
from .pso import ParticleSwarmOptimizer, PSOParams
from .rollout import rollout_steps, RolloutScoring

logger: logging.Logger = logging.getLogger(__name__)


class RecipeError(ValueError):
    """An invalid recipe, override or parameter file, reported as a usage error."""


@dataclasses.dataclass(frozen=True)
class RunSummary:
    """Generic replay results."""

    total_return: float
    horizon_returns: tuple[float, ...]
    terminations: int
    truncations: int
    final_info: Mapping[str, Any]


def _curve_params(recipe: CurveRecipe, action_space: gym.Space[Any]) -> CurveParams:
    if not isinstance(action_space, gym.spaces.Box):
        raise TypeError("MPC recipes require a continuous Box action space.")
    return CurveParams.for_action_space(
        CurveType[recipe.type.upper()],
        action_space,
        alpha=recipe.clamp_alpha,
        horizon=recipe.horizon,
        number_of_knots=recipe.number_of_knots,
        max_frequency=recipe.max_frequency,
        n_wave=recipe.n_wave,
        use_input_clamping=recipe.use_input_clamping,
    )


def _make_pso(recipe: MPCRecipe, action_space: gym.Space[Any]) -> Optimizer:
    del action_space
    params = recipe.optimizer
    if not isinstance(params, PSORecipe):
        raise TypeError("PSO factory received a non-PSO recipe.")
    return ParticleSwarmOptimizer(PSOParams(w=params.w, c1=params.c1, c2=params.c2))


def _make_mppi(recipe: MPCRecipe, action_space: gym.Space[Any]) -> Optimizer:
    params = recipe.optimizer
    if not isinstance(params, MPPIRecipe):
        raise TypeError("MPPI factory received a non-MPPI recipe.")
    noise_curve = (
        None
        if params.noise_curve is None
        else _curve_params(params.noise_curve, action_space)
    )
    return MPPIOptimizer(
        MPPIParams(
            beta=params.beta,
            sigma=params.sigma,
            include_nominal=params.include_nominal,
            clamp_parameters=params.clamp_parameters,
            noise_curve=noise_curve,
            ou_beta=params.ou_beta,
        )
    )


_OPTIMIZER_FACTORIES: dict[str, Callable[[MPCRecipe, gym.Space[Any]], Optimizer]] = {
    "pso": _make_pso,
    "mppi": _make_mppi,
}


def _resolve_render_mode(requested: str) -> str | None:
    if requested not in {"auto", "human", "none"}:
        raise ValueError(
            f"Unknown render mode {requested!r}; expected 'auto', 'human', or 'none'."
        )
    if requested == "none":
        return None
    # Human rendering needs the mochi_viewer binary and the interactive window, which
    # only internal builds ship, and a display.
    if not is_interactive_viewer_available():
        reason = "the interactive viewer is only available in Meta-internal builds"
    elif not MOCHI_RENDERER_VIEWER_AVAILABLE:
        reason = "mochi_viewer_app was not found; build it or set its path env var"
    elif sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        reason = "no display was found (DISPLAY and WAYLAND_DISPLAY are unset)"
    else:
        return "human"
    if requested == "auto":
        warnings.warn(f"{reason}. Falling back to render mode none.", stacklevel=2)
        return None
    raise RecipeError(
        f"--render-mode human is unavailable: {reason}. Rerun with --render-mode "
        "none for headless use."
    )


def _optimizer_callback(algorithm: str) -> Callable[[int, np.ndarray], None]:
    best = -math.inf
    label = algorithm.upper()

    def callback(iteration: int, rewards: np.ndarray) -> None:
        nonlocal best
        # Iteration 0 starts a new optimization, whose rewards are not comparable to
        # earlier ones (different start state and horizon).
        if iteration == 0:
            best = -math.inf
        finite = rewards[np.isfinite(rewards)]
        if finite.size > 0:
            best = max(best, float(np.max(finite)))
        logger.info("%s Iteration=%d Globally Best=%s", label, iteration, best)

    return callback


def _initial_guess(
    recipe: MPCRecipe, dimension: int
) -> float | tuple[float, ...] | None:
    initial_guess = recipe.schedule.initial_guess
    if isinstance(initial_guess, UniformGuessRecipe):
        # Legacy RandomState reproduces the original sample's np.random.seed(0) guess.
        return tuple(
            np.random.RandomState(initial_guess.seed)
            .uniform(initial_guess.low, initial_guess.high, dimension)
            .tolist()
        )
    return initial_guess


def _schedule(recipe: MPCRecipe, dimension: int) -> Schedule:
    return Schedule(
        mode=recipe.schedule.mode,
        replan_every=recipe.schedule.replan_every,
        in_opt=recipe.schedule.in_opt,
        asynchronous=recipe.schedule.asynchronous,
        warm_start=recipe.schedule.warm_start,
        initial_guess=_initial_guess(recipe, dimension),
        reset_seed=recipe.schedule.reset_seed,
    )


def _plan_value(value: Any) -> Any:
    """Represent resolved recipe values the same way before and after JSON decoding."""
    if isinstance(value, dict):
        return {key: _plan_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plan_value(item) for item in value]
    if isinstance(value, float) and value == math.inf:
        return "inf"
    return value


def _plan_metadata(env_id: str, recipe_name: str, recipe: MPCRecipe) -> dict[str, Any]:
    return {
        "env_id": env_id,
        "recipe": recipe_name,
        "curve": _plan_value(dataclasses.asdict(recipe.curve)),
        "optimizer": _plan_value(dataclasses.asdict(recipe.optimizer)),
        "schedule": _plan_value(dataclasses.asdict(recipe.schedule)),
    }


def _load_parameters(
    path: pathlib.Path, metadata: Mapping[str, Any], curve_params: CurveParams
) -> np.ndarray | None:
    """Loads a saved plan, or returns None when the file does not exist. A file that
    cannot be used raises rather than being overwritten."""
    if not path.is_file():
        logger.info(
            "Parameter file %s does not exist; optimizing before saving it.", path
        )
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or set(payload) != {*metadata, "params"}:
            raise ValueError(
                f"expected the keys {sorted({*metadata, 'params'})}, as written by "
                "--params-file"
            )
        for key, value in metadata.items():
            if payload[key] != value:
                raise ValueError(
                    f"{key} is {payload[key]!r}, but this run uses {value!r}"
                )
        values = np.asarray(payload["params"], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("the parameters are not all finite")
        curve = create_curve(curve_params)
        curve.set_parameters(values)
    except (OSError, TypeError, ValueError) as error:
        raise RecipeError(
            f"Cannot use parameter file {path}: {error}. Delete it or choose another "
            "--params-file."
        ) from error
    logger.info("Loaded optimized parameters from %s.", path)
    return curve.parameters


def _save_parameters(
    path: pathlib.Path, metadata: Mapping[str, Any], curve: ParametricCurve
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**metadata, "params": curve.parameters.tolist()}
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    logger.info("Saved optimized parameters to %s.", path)


def _build_controller(
    recipe: MPCRecipe,
    env: gym.Env[Any, Any],
    env_fn: Callable[[], gym.Env[Any, Any]],
    curve_params: CurveParams,
    preoptimized_parameters: np.ndarray | None,
) -> MPCController:
    optimizer_recipe = recipe.optimizer
    settings = OptimizerSettings(
        population=optimizer_recipe.population,
        num_iteration=optimizer_recipe.num_iteration,
        seed=optimizer_recipe.seed,
        advance_seed=optimizer_recipe.advance_seed,
    )
    dimension = create_curve(curve_params).dimension
    return MPCController(
        env_fn,
        _OPTIMIZER_FACTORIES[recipe.algorithm](recipe, env.action_space),
        curve_params,
        settings,
        _schedule(recipe, dimension),
        num_envs=recipe.rollout.num_envs,
        num_envs_per_worker=recipe.rollout.num_envs_per_worker,
        callback=_optimizer_callback(recipe.algorithm),
        preoptimized_parameters=preoptimized_parameters,
        rollout_scoring=RolloutScoring(
            success_key=recipe.rollout.success_key,
            termination_penalty=recipe.rollout.termination_penalty,
        ),
    )


def _plot_optimizer(env: gym.Env[Any, Any], controller: MPCController) -> None:
    """Updates the optimizer plots when the live environment is shown in a viewer."""
    get_renderer = getattr(env.unwrapped, "get_renderer", None)
    viewer = None if get_renderer is None else get_renderer()
    if viewer is not None:
        plot.plot_history(viewer, controller.optimization_history())


def _user_requested_close(env: gym.Env[Any, Any]) -> bool:
    requested = getattr(env.unwrapped, "user_requested_close", None)
    return requested is not None and bool(requested())


def _make_live_env(
    env_id: str, render_mode: str | None, requested: str
) -> gym.Env[Any, Any]:
    try:
        return make_mpc_env(env_id, render_mode=render_mode)
    except InteractiveViewerStartupError as error:
        # `auto` falls back only when the viewer itself cannot start.
        if render_mode is None or requested != "auto":
            raise
        warnings.warn(
            f"The viewer failed to start ({error}). Falling back to render mode none.",
            stacklevel=2,
        )
        return make_mpc_env(env_id, render_mode=None)


def _replay(
    env: gym.Env[Any, Any],
    controller: MPCController,
    recipe: MPCRecipe,
    log_info: Sequence[str] = (),
) -> RunSummary:
    time_step = float(env.unwrapped.get_control_timestep())
    horizon_steps = rollout_steps(recipe.curve.horizon, time_step)
    steps_per_second = max(1, round(1.0 / time_step))
    total_return = 0.0
    interval_return = 0.0
    horizon_return = 0.0
    horizon_returns: list[float] = []
    terminations = 0
    truncations = 0
    final_info: Mapping[str, Any] = {}
    warned_info_keys: set[str] = set()
    steps_since_reset = 0
    for step in range(recipe.run.steps):
        action = controller.act(
            env, last=recipe.run.steps - step <= recipe.schedule.replan_every
        )
        _, reward, terminated, truncated, info = env.step(action)
        reward_value = float(reward)
        total_return += reward_value
        interval_return += reward_value
        horizon_return += reward_value
        final_info = info
        for key in log_info:
            if key not in info and key not in warned_info_keys:
                logger.warning("--log-info key %r is missing from step info.", key)
                warned_info_keys.add(key)
        elapsed = (step + 1) * time_step
        steps_since_reset += 1
        if (step + 1) % steps_per_second == 0:
            logger.info(
                "t=%.1fs interval return=%.2f cumulative return=%.2f%s",
                elapsed,
                interval_return,
                total_return,
                "".join(f" {key}={info[key]}" for key in log_info if key in info),
            )
            interval_return = 0.0
        horizon_boundary = steps_since_reset % horizon_steps == 0
        if horizon_boundary:
            horizon_returns.append(horizon_return)
            logger.info("Return over the optimized horizon: %.2f", horizon_return)
            horizon_return = 0.0
        if terminated:
            terminations += 1
        if truncated:
            truncations += 1
        if terminated or truncated:
            reason = info.get("terminated_reason")
            logger.info(
                "Episode ended at t=%.1fs (terminated=%s, truncated=%s%s).",
                elapsed,
                terminated,
                truncated,
                "" if reason is None else f", reason={reason}",
            )
        if _user_requested_close(env):
            logger.info("Viewer closed at t=%.1fs; stopping.", elapsed)
            break
        _plot_optimizer(env, controller)
        restart = horizon_boundary and recipe.schedule.restart_every_horizon
        if restart:
            logger.info("Restarting the plan at t=%.1fs.", elapsed)
        if restart or terminated or truncated:
            env.reset(seed=recipe.schedule.reset_seed)
            controller.reset()
            steps_since_reset = 0
            horizon_return = 0.0
    logger.info("Replay return: %.2f", total_return)
    logger.info("Terminations: %d; truncations: %d", terminations, truncations)
    return RunSummary(
        total_return=total_return,
        horizon_returns=tuple(horizon_returns),
        terminations=terminations,
        truncations=truncations,
        final_info=final_info,
    )


def run(
    env_id: str,
    recipe_name: str,
    *,
    recipe_file: pathlib.Path | None = None,
    overrides: Sequence[str] = (),
    steps: int | None = None,
    params_file: pathlib.Path | None = None,
    num_envs: int | None = None,
    render_mode: str = "auto",
    log_info: Sequence[str] = (),
    manifest_paths: tuple[pathlib.Path, ...] = (PUBLIC_RECIPE_MANIFEST,),
) -> RunSummary:
    """Resolve the recipe named ``recipe_name`` (e.g. ``pso`` or ``pso_offline``; for a
    custom ``recipe_file``, its algorithm), optimize as needed, and replay it in one live
    environment, logging the ``log_info`` keys of the step info every second. Invalid
    recipes, overrides and parameter files raise `RecipeError`."""
    try:
        recipe = select_recipe(
            env_id,
            recipe_name,
            recipe_file=recipe_file,
            overrides=tuple(overrides),
            steps=steps,
            num_envs=num_envs,
            manifest_paths=manifest_paths,
        )
    except (OSError, TypeError, ValueError) as error:
        raise RecipeError(str(error)) from error
    if params_file is not None and recipe.schedule.mode != "pre_optimize":
        raise RecipeError("--params-file is only valid for pre_optimize recipes.")
    effective_render_mode = _resolve_render_mode(render_mode)
    env_fn = functools.partial(make_mpc_env, env_id, render_mode=None)
    env = _make_live_env(env_id, effective_render_mode, render_mode)
    try:
        env.reset(seed=recipe.schedule.reset_seed)
        curve_params = _curve_params(recipe.curve, env.action_space)
        metadata = _plan_metadata(env_id, recipe_name, recipe)
        preoptimized = (
            None
            if params_file is None
            else _load_parameters(params_file, metadata, curve_params)
        )
        try:
            controller = _build_controller(
                recipe, env, env_fn, curve_params, preoptimized
            )
        except (TypeError, ValueError) as error:
            raise RecipeError(str(error)) from error
        with controller:
            try:
                controller.prepare(env)
            except ControllerConfigError as error:
                raise RecipeError(str(error)) from error
            _plot_optimizer(env, controller)
            if params_file is not None and preoptimized is None:
                _save_parameters(params_file, metadata, controller.curve)
            return _replay(env, controller, recipe, log_info)
    finally:
        env.close()


def _list_rows(
    manifest_paths: tuple[pathlib.Path, ...],
) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for name in recipe_names(manifest_paths):
        rows.extend(
            (env_id, name, recipe.description)
            for env_id, recipe in load_recipes(name, manifest_paths).items()
        )
    return tuple(sorted(rows))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", help="Registered env id (see --list).")
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument(
        "--algorithm",
        choices=tuple(_OPTIMIZER_FACTORIES),
        help="Run the env's default recipe of this algorithm (same as --recipe).",
    )
    selector.add_argument(
        "--recipe",
        help="Run a named recipe of the env, e.g. pso, pso_offline or mppi (--list).",
    )
    parser.add_argument(
        "--recipe-file",
        type=pathlib.Path,
        help="Run this recipe JSON instead of a packaged one; --recipe names its algorithm.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.FIELD=JSON",
        help=(
            "Override one recipe field with a JSON value, e.g. "
            "optimizer.population=128; repeatable, applied in order, before "
            "--steps/--num-envs. It cannot change schedule.mode; use --recipe-file "
            "for that."
        ),
    )
    parser.add_argument(
        "--steps", type=int, help="Number of control steps (overrides run.steps)."
    )
    parser.add_argument(
        "--params-file",
        type=pathlib.Path,
        help="pre_optimize only: load the plan from this file, or optimize and save it.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        help="Number of rollout envs (overrides rollout.num_envs).",
    )
    parser.add_argument(
        "--render-mode",
        choices=("auto", "human", "none"),
        default="auto",
        help="auto shows the viewer when this build supports it.",
    )
    parser.add_argument(
        "--log-info",
        action="append",
        default=[],
        metavar="KEY",
        help=(
            "Also log this key of the step info every second, e.g. rotation_case; "
            "repeatable."
        ),
    )
    parser.add_argument(
        "--list", action="store_true", help="List the envs and their recipes."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.list:
        for env_id, recipe_name, description in _list_rows((PUBLIC_RECIPE_MANIFEST,)):
            sys.stdout.write(f"{env_id}\t{recipe_name}\t{description}\n")
        return 0
    recipe_name = args.recipe or args.algorithm
    if args.env is None or recipe_name is None:
        parser.error(
            "--env and one of --algorithm/--recipe are required unless --list is used"
        )
    try:
        run(
            args.env,
            recipe_name,
            recipe_file=args.recipe_file,
            overrides=args.overrides,
            steps=args.steps,
            params_file=args.params_file,
            num_envs=args.num_envs,
            render_mode=args.render_mode,
            log_info=args.log_info,
        )
    except RecipeError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
