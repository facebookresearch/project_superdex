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

"""Strict recipe loading for model-predictive-control applications."""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

from superdex.lab.rllib.recipe_manifest import (
    load_recipe_manifest as _load_recipe_manifest,
    load_recipes as _load_recipes,
)

PUBLIC_RECIPE_MANIFEST = Path(__file__).with_name("recipes") / "manifest.json"
ALGORITHMS = ("pso",)
_RECIPE_NAME = re.compile(r"(?P<algorithm>[a-z]+)(_[a-z0-9]+)*")


@dataclass(frozen=True)
class CurveRecipe:
    """Recipe values used to construct a curve for a live action space."""

    type: str
    horizon: float
    number_of_knots: int
    max_frequency: float
    n_wave: int
    use_input_clamping: bool
    clamp_alpha: float


@dataclass(frozen=True)
class UniformGuessRecipe:
    """One deterministic uniform initial guess."""

    low: float
    high: float
    seed: int


InitialGuessRecipe: TypeAlias = float | tuple[float, ...] | UniformGuessRecipe | None
"""A scalar for every parameter, a full vector, one uniform random guess, or None."""


@dataclass(frozen=True)
class ScheduleRecipe:
    """Validated optimization and replay scheduling values."""

    mode: Literal["pre_optimize", "online"]
    replan_every: int
    in_opt: bool
    warm_start: bool
    initial_guess: InitialGuessRecipe
    restart_every_horizon: bool
    reset_seed: int


@dataclass(frozen=True)
class RolloutRecipe:
    """Rollout-worker sizing."""

    num_envs: int
    num_envs_per_worker: int


@dataclass(frozen=True)
class RunRecipe:
    """Live replay settings."""

    steps: int


@dataclass(frozen=True)
class PSORecipe:
    """Particle-swarm optimizer values."""

    population: int
    num_iteration: int
    seed: int
    w: float
    c1: float
    c2: float


OptimizerRecipe: TypeAlias = PSORecipe


@dataclass(frozen=True)
class MPCRecipe:
    """A validated MPC recipe selected by environment and algorithm."""

    env_id: str
    slug: str
    name: str
    algorithm: str
    description: str
    curve: CurveRecipe
    optimizer: OptimizerRecipe
    schedule: ScheduleRecipe
    rollout: RolloutRecipe
    run: RunRecipe


# Mirror the curve classes of apps/mpc/curves.py; test_recipe_manifest checks them.
BEZIER_MIN_KNOTS = 3
BEZIER_MAX_KNOTS = 9
PIECEWISE_MIN_KNOTS = 2
CURVE_TYPES = frozenset(
    {
        "multi_sine_wave",
        "multi_sine_wave_fixed_frequency",
        "bezier_curve",
        "piecewise_linear",
        "piecewise_constant",
    }
)
_TOP_LEVEL_FIELDS = frozenset(
    {"description", "curve", "optimizer", "schedule", "rollout", "run"}
)
_CURVE_FIELDS = frozenset(
    {
        "type",
        "horizon",
        "number_of_knots",
        "max_frequency",
        "n_wave",
        "use_input_clamping",
        "clamp_alpha",
    }
)
_COMMON_OPTIMIZER_FIELDS = frozenset({"population", "num_iteration", "seed"})
_PSO_FIELDS = _COMMON_OPTIMIZER_FIELDS | {"w", "c1", "c2"}
_COMMON_SCHEDULE_FIELDS = frozenset({"mode", "initial_guess", "reset_seed"})
_PRE_OPTIMIZE_FIELDS = _COMMON_SCHEDULE_FIELDS | {"restart_every_horizon"}
_ONLINE_FIELDS = _COMMON_SCHEDULE_FIELDS | {"replan_every", "in_opt", "warm_start"}
_SCHEDULE_DEFAULTS: dict[str, Any] = {
    "initial_guess": 0.5,
    "restart_every_horizon": False,
    "reset_seed": 0,
}
_MODE_SCHEDULE_DEFAULTS: dict[str, dict[str, Any]] = {
    "online": {"replan_every": 1, "in_opt": False, "warm_start": True},
    "pre_optimize": {"replan_every": 1, "in_opt": False, "warm_start": False},
}
"""Schedule defaults; fields a mode does not accept keep these values."""


def algorithm_of(recipe: str) -> str:
    """Algorithm of a recipe name: ``<algorithm>`` or ``<algorithm>_<variant>``, e.g.
    ``pso`` or ``pso_offline``."""
    match = _RECIPE_NAME.fullmatch(recipe)
    if match is None or match["algorithm"] not in ALGORITHMS:
        raise ValueError(
            f"Invalid MPC recipe name {recipe!r}; expected <algorithm> or "
            f"<algorithm>_<variant> with an algorithm in {ALGORITHMS}."
        )
    return match["algorithm"]


def recipe_names(
    manifest_paths: tuple[Path, ...] = (PUBLIC_RECIPE_MANIFEST,),
) -> tuple[str, ...]:
    """Sorted names of all recipes declared in the manifests."""
    names: set[str] = set()
    for manifest_path in manifest_paths:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise TypeError(f"Recipe manifest {manifest_path} must be a JSON object.")
        for record in manifest.values():
            recipes = record.get("recipes") if isinstance(record, dict) else None
            if not isinstance(recipes, dict):
                raise TypeError(
                    f"Recipe manifest {manifest_path} entries need a 'recipes' object."
                )
            names.update(recipes)
    for name in names:
        algorithm_of(name)
    return tuple(sorted(names))


def _defaults() -> dict[str, Any]:
    # Recipe defaults follow the MPC samples.
    optimizer: dict[str, Any] = {
        "population": 64,
        "num_iteration": 1,
        "seed": 5489,
        "w": 0.8,
        "c1": 0.2,
        "c2": 0.2,
    }
    return {
        "description": "",
        "curve": {
            "type": "bezier_curve",
            "horizon": 1.0,
            "number_of_knots": 4,
            "max_frequency": 1.0,
            "n_wave": 5,
            "use_input_clamping": False,
            "clamp_alpha": "inf",
        },
        "optimizer": optimizer,
        "schedule": {"mode": "online"},
        "rollout": {"num_envs": 8, "num_envs_per_worker": 1},
        "run": {"steps": 400},
    }


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_config(
    recipe: str,
    config: dict[str, Any],
    overrides: tuple[str, ...] = (),
    *,
    steps: int | None = None,
    num_envs: int | None = None,
) -> dict[str, Any]:
    """Apply defaults, recipe values, ordered ``SECTION.FIELD=JSON`` overrides, and flags."""
    if not isinstance(config, dict):
        raise TypeError("MPC recipe must contain a JSON object.")
    algorithm_of(recipe)
    resolved = _merge(_defaults(), config)
    for override in overrides:
        path, separator, raw_value = override.partition("=")
        parts = path.split(".")
        if not separator or len(parts) != 2 or not all(parts):
            raise ValueError(
                f"Invalid override {override!r}; expected SECTION.FIELD=JSON."
            )
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON value in override {override!r}: {error.msg}."
            ) from error
        section, field = parts
        target = resolved.setdefault(section, {})
        if not isinstance(target, dict):
            raise TypeError(f"Override section {section!r} is not an object.")
        target[field] = value
    if steps is not None:
        resolved["run"]["steps"] = steps
    if num_envs is not None:
        resolved["rollout"]["num_envs"] = num_envs
    return resolved


def _object(value: object, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be an object.")
    return value


def _reject_unknown(
    config: dict[str, Any], allowed: frozenset[str], location: str
) -> None:
    unknown = sorted(config.keys() - allowed)
    if unknown:
        raise ValueError(f"Unknown {location} field(s): {', '.join(unknown)}.")


def _string(value: object, location: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{location} must be a string.")
    return value


def _boolean(value: object, location: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{location} must be a boolean.")
    return value


def _integer(
    value: object,
    location: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{location} must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{location} must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{location} must be <= {maximum}.")
    return value


def _number(
    value: object,
    location: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
    allow_infinity_literal: bool = False,
) -> float:
    if allow_infinity_literal and value == "inf":
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        suffix = ' or the literal string "inf"' if allow_infinity_literal else ""
        raise TypeError(f"{location} must be a number{suffix}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{location} must be finite.")
    if strictly_positive and result <= 0.0:
        raise ValueError(f"{location} must be positive.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{location} must be >= {minimum}.")
    return result


def _parse_curve(value: object, location: str = "curve") -> CurveRecipe:
    config = _object(value, location)
    _reject_unknown(config, _CURVE_FIELDS, location)
    curve_type = _string(config["type"], f"{location}.type")
    if curve_type not in CURVE_TYPES:
        raise ValueError(f"Unknown {location}.type {curve_type!r}.")
    number_of_knots = _integer(
        config["number_of_knots"], f"{location}.number_of_knots", minimum=1
    )
    if curve_type == "bezier_curve" and not (
        BEZIER_MIN_KNOTS <= number_of_knots <= BEZIER_MAX_KNOTS
    ):
        raise ValueError(
            f"{location}.number_of_knots must be in [{BEZIER_MIN_KNOTS}, "
            f"{BEZIER_MAX_KNOTS}] for Bezier curves."
        )
    if (
        curve_type in {"piecewise_linear", "piecewise_constant"}
        and number_of_knots < PIECEWISE_MIN_KNOTS
    ):
        raise ValueError(
            f"{location}.number_of_knots must be >= {PIECEWISE_MIN_KNOTS} for piecewise "
            "curves."
        )
    n_wave = _integer(config["n_wave"], f"{location}.n_wave", minimum=1)
    return CurveRecipe(
        type=curve_type,
        horizon=_number(
            config["horizon"], f"{location}.horizon", strictly_positive=True
        ),
        number_of_knots=number_of_knots,
        max_frequency=_number(
            config["max_frequency"], f"{location}.max_frequency", minimum=0.0
        ),
        n_wave=n_wave,
        use_input_clamping=_boolean(
            config["use_input_clamping"], f"{location}.use_input_clamping"
        ),
        clamp_alpha=_number(
            config["clamp_alpha"],
            f"{location}.clamp_alpha",
            minimum=0.0,
            allow_infinity_literal=True,
        ),
    )


def _parse_initial_guess(value: object) -> InitialGuessRecipe:
    if value is None:
        return None
    if isinstance(value, list):
        if not value:
            raise ValueError("schedule.initial_guess must not be empty.")
        return tuple(
            _number(item, f"schedule.initial_guess[{index}]")
            for index, item in enumerate(value)
        )
    if not isinstance(value, dict):
        return _number(value, "schedule.initial_guess")
    config = value
    _reject_unknown(
        config, frozenset({"type", "low", "high", "seed"}), "schedule.initial_guess"
    )
    if config.get("type") != "uniform":
        raise ValueError("schedule.initial_guess.type must be 'uniform'.")
    low = _number(config.get("low"), "schedule.initial_guess.low")
    high = _number(config.get("high"), "schedule.initial_guess.high")
    if low >= high:
        raise ValueError("schedule.initial_guess.low must be below high.")
    return UniformGuessRecipe(
        low=low,
        high=high,
        seed=_integer(
            config.get("seed"),
            "schedule.initial_guess.seed",
            minimum=0,
            maximum=2**32 - 1,
        ),
    )


def _inertia_weight(value: object) -> float:
    # With w >= 1 the particle velocities do not decay, so the swarm diverges.
    w = _number(value, "optimizer.w", minimum=0.0)
    if w >= 1.0:
        raise ValueError(f"optimizer.w must be less than 1, got {w}.")
    return w


def _parse_schedule(value: object) -> ScheduleRecipe:
    config = _object(value, "schedule")
    mode = _string(config.get("mode"), "schedule.mode")
    try:
        if mode == "pre_optimize":
            _reject_unknown(config, _PRE_OPTIMIZE_FIELDS, "schedule")
        elif mode == "online":
            _reject_unknown(config, _ONLINE_FIELDS, "schedule")
        else:
            raise ValueError("schedule.mode must be 'pre_optimize' or 'online'.")
    except ValueError as error:
        # The other mode's fields remain when an override switches schedule.mode.
        raise ValueError(
            f"{error} To change schedule.mode, use a recipe file (--recipe-file)."
        ) from None
    config = {**_SCHEDULE_DEFAULTS, **_MODE_SCHEDULE_DEFAULTS[mode], **config}
    return ScheduleRecipe(
        mode=mode,
        replan_every=_integer(
            config["replan_every"], "schedule.replan_every", minimum=1
        ),
        in_opt=_boolean(config["in_opt"], "schedule.in_opt"),
        warm_start=_boolean(config["warm_start"], "schedule.warm_start"),
        initial_guess=_parse_initial_guess(config["initial_guess"]),
        restart_every_horizon=_boolean(
            config["restart_every_horizon"], "schedule.restart_every_horizon"
        ),
        reset_seed=_integer(config["reset_seed"], "schedule.reset_seed", minimum=0),
    )


def _parse_optimizer(value: object) -> OptimizerRecipe:
    config = _object(value, "optimizer")
    _reject_unknown(config, _PSO_FIELDS, "optimizer")
    common = {
        "population": _integer(config["population"], "optimizer.population", minimum=1),
        "num_iteration": _integer(
            config["num_iteration"], "optimizer.num_iteration", minimum=0
        ),
        "seed": _integer(config["seed"], "optimizer.seed", minimum=0),
    }
    return PSORecipe(
        **common,
        w=_inertia_weight(config["w"]),
        c1=_number(config["c1"], "optimizer.c1", minimum=0.0),
        c2=_number(config["c2"], "optimizer.c2", minimum=0.0),
    )


def parse_recipe(
    env_id: str,
    slug: str,
    recipe: str,
    config: dict[str, Any],
) -> MPCRecipe:
    """Strictly parse one fully resolved recipe named ``recipe``."""
    algorithm = algorithm_of(recipe)
    _reject_unknown(config, _TOP_LEVEL_FIELDS, "recipe")
    description = _string(config["description"], "description")
    rollout = _object(config["rollout"], "rollout")
    _reject_unknown(rollout, frozenset({"num_envs", "num_envs_per_worker"}), "rollout")
    run = _object(config["run"], "run")
    _reject_unknown(run, frozenset({"steps"}), "run")
    curve = _parse_curve(config["curve"])
    optimizer = _parse_optimizer(config["optimizer"])
    num_envs = _integer(rollout["num_envs"], "rollout.num_envs", minimum=1)
    num_envs_per_worker = _integer(
        rollout["num_envs_per_worker"],
        "rollout.num_envs_per_worker",
        minimum=1,
    )
    if num_envs % num_envs_per_worker != 0:
        raise ValueError(
            "rollout.num_envs must be divisible by rollout.num_envs_per_worker."
        )
    return MPCRecipe(
        env_id=env_id,
        slug=slug,
        name=recipe,
        algorithm=algorithm,
        description=description,
        curve=curve,
        optimizer=optimizer,
        schedule=_parse_schedule(config["schedule"]),
        rollout=RolloutRecipe(
            num_envs=num_envs,
            num_envs_per_worker=num_envs_per_worker,
        ),
        run=RunRecipe(steps=_integer(run["steps"], "run.steps", minimum=0)),
    )


def _parse_entries(recipe: str, raw: dict[str, Any]) -> dict[str, MPCRecipe]:
    return {
        env_id: parse_recipe(
            env_id, entry.slug, recipe, resolve_config(recipe, entry.config)
        )
        for env_id, entry in raw.items()
    }


def load_recipe_manifest(manifest_path: Path, recipe: str) -> dict[str, MPCRecipe]:
    """Load and strictly parse one manifest's recipes named ``recipe``."""
    return _parse_entries(recipe, _load_recipe_manifest(manifest_path, recipe))


def load_recipes(
    recipe: str,
    manifest_paths: tuple[Path, ...] = (PUBLIC_RECIPE_MANIFEST,),
) -> dict[str, MPCRecipe]:
    """Load disjoint manifests and strictly parse the recipes named ``recipe``."""
    return _parse_entries(recipe, _load_recipes(recipe, manifest_paths))


def select_recipe(
    env_id: str,
    recipe: str,
    *,
    recipe_file: Path | None = None,
    overrides: tuple[str, ...] = (),
    steps: int | None = None,
    num_envs: int | None = None,
    manifest_paths: tuple[Path, ...] = (PUBLIC_RECIPE_MANIFEST,),
) -> MPCRecipe:
    """Resolve the built-in recipe named ``recipe``, or a custom ``recipe_file`` whose
    algorithm is given by ``recipe``, with documented CLI precedence."""
    algorithm_of(recipe)
    if recipe_file is None:
        recipes = _load_recipes(recipe, manifest_paths)
        try:
            raw = recipes[env_id]
        except KeyError as error:
            raise ValueError(
                f"No {recipe!r} MPC recipe is registered for {env_id!r}."
            ) from error
        slug = raw.slug
        config = raw.config
    else:
        with recipe_file.open(encoding="utf-8") as handle:
            config = json.load(handle)
        if not isinstance(config, dict):
            raise TypeError(f"Recipe {recipe_file} must contain a JSON object.")
        slug = recipe_file.stem
    resolved = resolve_config(
        recipe,
        config,
        overrides,
        steps=steps,
        num_envs=num_envs,
    )
    return parse_recipe(env_id, slug, recipe, resolved)
