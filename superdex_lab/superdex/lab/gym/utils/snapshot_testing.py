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

"""
Conformance tests verifying that :meth:`MochiEnv.capture_snapshot` captures the complete
state of an environment, i.e. that restoring a snapshot into another environment makes it
indistinguishable from the original one.

Mix :class:`SnapshotConformanceMixin` into a ``unittest.TestCase`` and set ``make_env``::

    class CarDriveSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
        make_env = staticmethod(partial(make_registered_env, "superdex_gym/CarDrive-v0"))
        probe_steps = (0, 1, 99, 110)

Three independent checks are combined, since none is sufficient alone:

- Black-box replay: a snapshot restored into a *dirty* environment (different seed,
  different actions) must reproduce the original trajectory bit for bit.
- White-box attribute diff: right after restoring, every Python-side attribute of the
  restored environment must equal the original one. This catches latent state that only
  matters after the replay window, and names the missing attribute.
- Mutation self-test: dropping any key of the task state must be detected, proving the
  two checks above are sensitive to every captured attribute.

Snapshots are taken at ``probe_steps``, which should straddle the events of the
environment (target resampling, goal switches, terminations...).
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import functools
import logging
import pickle
import types
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, TYPE_CHECKING
from unittest import mock

import gymnasium as gym
import numpy as np
import superdex.physics as sdp
from gymnasium import spaces
from gymnasium.error import ClosedEnvironmentError
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
from superdex.lab.gym.envs.mochi_env import EnvSnapshot, MochiEnv
from superdex.lab.gym.utils import mochi_helpers

if TYPE_CHECKING:
    import unittest

    _TestCaseBase = unittest.TestCase
else:
    _TestCaseBase = object

#######################################################################################


def make_registered_env(env_id: str, **kwargs: Any) -> gym.Env:
    """Picklable factory for the built-in SuperDex environments. Importing this module
    registers them, so the factory also works in spawned processes; environments
    registered elsewhere need a factory that registers them before `gym.make`."""
    return gym.make(env_id, **kwargs)


#######################################################################################
# Flattened view of the Python-side state of an environment.
#######################################################################################

BASE_EXCLUDED_ATTRS: frozenset[str] = frozenset(
    {
        "_agent",
        "_episode",
        "_initial_state_snapshot",
        "_is_closed",
        "_profiler",
        "_render_scene_dirty",
        "_renderer",
        "_scene",
        "_scene_cleanup_callbacks",
        "_scene_manager",
        "_scene_name",
        "_snapshot_cfg",
        "_snapshot_config_values",
        "_state_snapshot",
    }
)
"""Attributes of :class:`MochiEnv` that are resources or bookkeeping, not state."""

_LEAF_TYPES = (type(None), bool, int, float, complex, str, bytes, np.generic, enum.Enum)
_IGNORED_TYPES = (
    spaces.Space,
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    functools.partial,
    logging.Logger,
    type,
)


def flatten_env_state(
    env: gym.Env, excluded_attrs: Iterable[str] = ()
) -> dict[str, Any]:
    """
    Returns a flattened, comparable view of the Python-side state of the unwrapped
    environment: every attribute, recursing into containers and plain objects. Wrappers
    are not part of snapshots, so they are excluded. Native resources without a value
    view (scenes, actors, state handles) are skipped.
    """
    excluded = BASE_EXCLUDED_ATTRS | set(excluded_attrs)
    state: dict[str, Any] = {}
    for name, value in vars(env.unwrapped).items():
        if name not in excluded:
            _flatten(value, name, state, set())
    return state


def _flatten(value: Any, path: str, out: dict[str, Any], visiting: set[int]) -> None:
    leaf = _leaf_value(value)
    if leaf is not _NOT_A_LEAF:
        out[path] = leaf
    elif not isinstance(value, _IGNORED_TYPES) and id(value) not in visiting:
        visiting.add(id(value))
        for suffix, item in _children(value):
            _flatten(item, path + suffix, out, visiting)
        visiting.discard(id(value))


_NOT_A_LEAF = object()


def _leaf_value(value: Any) -> Any:
    if isinstance(value, _LEAF_TYPES):
        return value
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, (set, frozenset)):
        return sorted(repr(item) for item in value)
    if not isinstance(value, (Mapping, list, tuple)) and hasattr(value, "__array__"):
        return np.asarray(value)
    return _NOT_A_LEAF


def _children(value: Any) -> Iterable[tuple[str, Any]]:
    """Children of a composite value. Native handles without an array or attribute view
    (scenes, actors, state handles) have none."""
    if isinstance(value, np.random.Generator):
        value = value.bit_generator.state
    if isinstance(value, Mapping):
        return ((f"[{key!r}]", item) for key, item in value.items())
    if isinstance(value, (list, tuple, collections.deque)):
        return ((f"[{index}]", item) for index, item in enumerate(value))
    if hasattr(value, "__dict__"):
        return ((f".{name}", item) for name, item in vars(value).items())
    return ()


def diff_env_states(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Returns one message per path whose value differs between two flattened states."""
    messages = []
    for path in sorted(expected.keys() | actual.keys()):
        if path not in actual:
            messages.append(f"{path}: missing from the restored environment")
        elif path not in expected:
            messages.append(f"{path}: missing from the original environment")
        elif not _values_equal(expected[path], actual[path]):
            messages.append(
                f"{path}: expected {expected[path]!r}, got {actual[path]!r}"
            )
    return messages


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        equal_nan = a.dtype.kind in "fc" and b.dtype.kind in "fc"
        return bool(np.array_equal(a, b, equal_nan=equal_nan))
    if _is_nan(a) and _is_nan(b):
        return True
    return bool(a == b)


def _is_nan(value: Any) -> bool:
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _scrambled(value: Any) -> Any | None:
    """Returns a value of the same type that differs from ``value``, or None if the type
    cannot be scrambled generically."""
    if isinstance(value, (bool, np.bool_)):
        return not value
    if isinstance(value, (int, np.integer)):
        return value + 7
    if isinstance(value, (float, np.floating)):
        return value + 0.125 if np.isfinite(value) else 0.125
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        return ~value if value.dtype.kind == "b" else value + value.dtype.type(1)
    if hasattr(value, "__array__"):
        try:
            return type(value)(*(np.asarray(value, dtype=float) + 0.125).tolist())
        except TypeError:
            return None
    return None


#######################################################################################
# Trajectory recording.
#######################################################################################


@dataclasses.dataclass(frozen=True)
class StepRecord:
    """Everything observable from one environment step, plus the resulting physics."""

    observation: np.ndarray
    reward: float
    reward_terms: dict[str, float]
    terminated: bool
    truncated: bool
    physics: np.ndarray


@dataclasses.dataclass(frozen=True)
class _Probe:
    snapshot: EnvSnapshot
    state: dict[str, Any]
    physics: np.ndarray


@dataclasses.dataclass(frozen=True)
class _Trajectory:
    actions: list[np.ndarray]
    records: list[StepRecord]
    probes: dict[int, _Probe]


def _unwrap(env: gym.Env) -> MochiEnv:
    unwrapped = env.unwrapped
    if not isinstance(unwrapped, MochiEnv):
        raise TypeError(f"Expected a MochiEnv, got {type(unwrapped).__name__}.")
    return unwrapped


def physics_state(env: gym.Env) -> np.ndarray:
    """
    Returns a scene-independent view of the physics state of the environment: the scene
    time, the center-of-mass transform and velocities of every dynamic rigid actor
    (including articulation links), and the pose, velocities and controller target of
    every articulated actor. Unlike the snapshot bytes, which are raw component memory
    including padding, this view can be compared across scenes and processes.
    """
    unwrapped = _unwrap(env)
    scene = unwrapped._scene
    if unwrapped._state_snapshot is not None:
        scene.restore_state(handle=unwrapped._state_snapshot, release_immediately=False)
    values = [np.array([scene.get_total_simulation_time()])]
    for actor in mochi_helpers.get_actors(scene):
        if actor.get_type() == sdp.ActorType.ARTICULATED:
            values += [
                mochi_helpers.get_articulated_pose(actor),
                mochi_helpers.get_articulated_joint_velocities(actor),
            ]
            if actor.has_articulated_pose_controller():
                target_pose = sdp.DynamicArrayReal(actor.get_num_dofs())
                actor.get_articulated_target_pose(target_pose)
                values.append(np.array(target_pose))
        elif actor.get_type() == sdp.ActorType.RIGID and not actor.is_static():
            transform = actor.get_center_of_mass_transform()
            values += [
                np.asarray(transform.translation),
                np.asarray(transform.rotation),
                np.asarray(actor.get_linear_velocity()),
                np.asarray(actor.get_angular_velocity()),
            ]
    return np.concatenate([np.ravel(value) for value in values])


def step_and_record(env: gym.Env, action: np.ndarray) -> StepRecord:
    """Steps the environment and records the outcome, including the physics state."""
    observation, reward, terminated, truncated, info = env.step(action)
    return _step_record(
        env.observation_space.dtype,
        observation,
        reward,
        terminated,
        truncated,
        info,
        physics_state(env),
    )


def _step_record(
    dtype: np.dtype,
    observation: Any,
    reward: Any,
    terminated: Any,
    truncated: Any,
    info: Mapping[str, Any],
    physics: np.ndarray,
) -> StepRecord:
    return StepRecord(
        observation=np.asarray(observation, dtype=dtype),
        reward=float(reward),
        reward_terms={
            key: float(value)
            for key, value in info.items()
            if key.startswith("reward_")
        },
        terminated=bool(terminated),
        truncated=bool(truncated),
        physics=physics,
    )


def _scalars_close(a: float, b: float, atol: float) -> bool:
    """Whether two scalars match within ``atol``; NaN only matches NaN."""
    return bool(np.isclose(a, b, rtol=0.0, atol=atol, equal_nan=True))


def diff_step_records(
    expected: StepRecord, actual: StepRecord, atol: float = 0.0
) -> list[str]:
    """Returns one message per field that differs between two step records."""
    messages = []
    if expected.observation.shape != actual.observation.shape:
        messages.append(
            f"observation shape: expected {expected.observation.shape}, got "
            f"{actual.observation.shape}"
        )
    elif not np.allclose(
        expected.observation, actual.observation, rtol=0.0, atol=atol, equal_nan=True
    ):
        error = np.nanmax(np.abs(expected.observation - actual.observation))
        messages.append(f"observation differs (max abs error {error})")
    if not _scalars_close(expected.reward, actual.reward, atol):
        messages.append(f"reward: expected {expected.reward}, got {actual.reward}")
    for key in sorted(expected.reward_terms.keys() | actual.reward_terms.keys()):
        a, b = expected.reward_terms.get(key), actual.reward_terms.get(key)
        if a is None or b is None or not _scalars_close(a, b, atol):
            messages.append(f"{key}: expected {a}, got {b}")
    if expected.terminated != actual.terminated:
        messages.append(f"terminated: expected {expected.terminated}")
    if expected.truncated != actual.truncated:
        messages.append(f"truncated: expected {expected.truncated}")
    if expected.physics.shape != actual.physics.shape or not np.allclose(
        expected.physics, actual.physics, rtol=0.0, atol=atol, equal_nan=True
    ):
        messages.append("physics state differs")
    return messages


#######################################################################################
# Conformance test mixin.
#######################################################################################


class BaseSnapshotConformanceMixin(_TestCaseBase):
    """
    Standard snapshot conformance tests applicable to both shared-scene and
    unshared-scene :class:`MochiEnv` subclasses. For environments using scene
    sharing, mix :class:`SnapshotConformanceMixin` to also verify shared-scene
    isolation.
    """

    make_env: Callable[[], gym.Env]
    """Picklable factory of the environment under test (see `make_registered_env`).
    Tests of configuration variants need a `functools.partial` whose keywords are
    configuration fields, and are skipped otherwise."""
    probe_steps: Sequence[int] = (0, 1, 25)
    """Steps at which snapshots are taken. Should straddle the environment events."""
    replay_steps: int = 20
    """Number of steps replayed after restoring each snapshot."""
    dirty_steps: int = 13
    """Number of random steps taken by the target environment before restoring."""
    seed: int = 0
    """Seed of the original trajectory."""
    excluded_attrs: frozenset[str] = frozenset()
    """Additional attributes that are not state (on top of `BASE_EXCLUDED_ATTRS`)."""
    atol: float = 0.0
    """Absolute tolerance on replayed observations, rewards and physics. Zero means
    bit-exact."""
    _cached_snapshot_trajectory: _Trajectory | None = None

    def action_policy(self, env: gym.Env, rng: np.random.Generator) -> np.ndarray:
        """Action taken at every step. Override to force environment events."""
        space = env.action_space
        return rng.uniform(space.low, space.high).astype(space.dtype)

    def setUp(self) -> None:
        super().setUp()
        # Registered first so that it runs after every environment is closed.
        self.addCleanup(_shutdown_physics)

    ####################################################################################
    # Tests
    ####################################################################################

    def test_determinism_baseline(self) -> None:
        """Identical seeds and actions must give identical trajectories, otherwise the
        replay tests below cannot tell missing state from nondeterminism."""
        reference = self._trajectory()
        other = self._record_trajectory()
        for step, (expected, actual) in enumerate(
            zip(reference.records, other.records)
        ):
            messages = diff_step_records(expected, actual)
            self.assertFalse(messages, f"Step {step} is not deterministic: {messages}")
        for step, probe in reference.probes.items():
            messages = diff_env_states(probe.state, other.probes[step].state)
            self.assertFalse(messages, f"Step {step} is not deterministic: {messages}")

    def test_attribute_completeness(self) -> None:
        """Right after restoring into a dirty environment, every attribute matches."""
        trajectory = self._trajectory()
        env = self._make()
        failures = []
        for step, probe in trajectory.probes.items():
            self._dirty(env, step)
            _unwrap(env).restore_snapshot(probe.snapshot)
            messages = diff_env_states(
                probe.state, flatten_env_state(env, self.excluded_attrs)
            )
            failures += [f"step {step}: {message}" for message in messages]
        self.assertFalse(failures, "State not restored:\n" + "\n".join(failures))

    def test_cross_env_replay_exact(self) -> None:
        """A dirty environment restored from a snapshot replays the trajectory."""
        trajectory = self._trajectory()
        env = self._make()
        for step, probe in trajectory.probes.items():
            self._dirty(env, step)
            _unwrap(env).restore_snapshot(probe.snapshot)
            self._assert_replays(env, trajectory, step)

    def test_same_env_rewind(self) -> None:
        """Restoring a snapshot into the environment that captured it rewinds it."""
        trajectory = self._trajectory()
        step = max(trajectory.probes)
        env = self._make()
        env.reset(seed=self.seed)
        for action in trajectory.actions[:step]:
            env.step(action)
        snapshot = _unwrap(env).capture_snapshot()
        window = self._window(trajectory, step)
        first = [step_and_record(env, action) for action in window]
        _unwrap(env).restore_snapshot(snapshot)
        second = [step_and_record(env, action) for action in window]
        for offset, (expected, actual) in enumerate(zip(first, second)):
            messages = diff_step_records(expected, actual, self.atol)
            self.assertFalse(messages, f"Step {step + offset}: {messages}")

    def test_restore_does_not_step(self) -> None:
        """Restoring leaves the scene exactly in the captured physics state."""
        trajectory = self._trajectory()
        env = self._make()
        for step, probe in trajectory.probes.items():
            self._dirty(env, step)
            _unwrap(env).restore_snapshot(probe.snapshot)
            # Not the snapshot bytes: they include padding, which differs across scenes.
            np.testing.assert_array_equal(
                physics_state(env),
                probe.physics,
                f"Restoring the step {step} snapshot changed the physics state.",
            )

    def test_pickle_spawn_replay(self) -> None:
        """A pickled snapshot restored in a spawned worker replays the trajectory."""
        trajectory = self._trajectory()
        step = max(trajectory.probes)
        snapshot = pickle.loads(pickle.dumps(trajectory.probes[step].snapshot))
        # Physics states are read back from the worker's snapshots through a local env.
        decoder = self._make()
        decoder.reset(seed=self.seed)
        vector_env = AsyncVectorEnv(
            [self.make_env], context="spawn", autoreset_mode=AutoresetMode.DISABLED
        )
        try:
            vector_env.reset(seed=self.seed + 1000)
            vector_env.call("restore_snapshot", snapshot)
            for offset, action in enumerate(self._window(trajectory, step)):
                observation, reward, terminated, truncated, info = vector_env.step(
                    action[None]
                )
                decoder_env = _unwrap(decoder)
                decoder_env.restore_snapshot(vector_env.call("capture_snapshot")[0])
                actual = _step_record(
                    vector_env.single_observation_space.dtype,
                    observation[0],
                    reward[0],
                    terminated[0],
                    truncated[0],
                    {key: value[0] for key, value in info.items()},
                    physics_state(decoder),
                )
                messages = diff_step_records(
                    trajectory.records[step + offset], actual, self.atol
                )
                self.assertFalse(messages, f"Step {step + offset}: {messages}")
        finally:
            vector_env.close()

    def test_snapshots_require_a_reset_and_an_open_environment(self) -> None:
        env = self._make()
        with self.assertRaisesRegex(RuntimeError, "reset"):
            _unwrap(env).capture_snapshot()
        env.reset(seed=self.seed)
        snapshot = _unwrap(env).capture_snapshot()
        with self.assertRaisesRegex(RuntimeError, "reset"):
            _unwrap(self._make()).restore_snapshot(snapshot)
        env.close()
        with self.assertRaises(ClosedEnvironmentError):
            _unwrap(env).capture_snapshot()
        with self.assertRaises(ClosedEnvironmentError):
            _unwrap(env).restore_snapshot(snapshot)

    def test_incompatible_snapshot_raises(self) -> None:
        trajectory = self._trajectory()
        snapshot = trajectory.probes[min(trajectory.probes)].snapshot
        env = self._make()
        env.reset(seed=self.seed)
        with self.assertRaisesRegex(ValueError, "cannot be restored"):
            _unwrap(env).restore_snapshot(
                dataclasses.replace(snapshot, env_type="other.Env")
            )
        with self.assertRaisesRegex(ValueError, "version"):
            _unwrap(env).restore_snapshot(
                dataclasses.replace(snapshot, version=snapshot.version + 1)
            )
        with self.assertRaisesRegex(ValueError, "different configuration"):
            _unwrap(env).restore_snapshot(
                dataclasses.replace(
                    snapshot, fingerprint={**snapshot.fingerprint, "extra": 0}
                )
            )
        # The physics only reproduce at the worker-thread count of the capture.
        threads = sdp.get_num_threads() + 1
        with (
            mock.patch.object(sdp, "get_num_threads", return_value=threads),
            self.assertRaisesRegex(ValueError, "different configuration"),
        ):
            _unwrap(env).restore_snapshot(snapshot)
        other = self._make_variant(
            steps_per_episode=_unwrap(env)._steps_per_episode + 1
        )
        other.reset(seed=self.seed)
        with self.assertRaisesRegex(ValueError, "different configuration"):
            _unwrap(other).restore_snapshot(snapshot)

    def test_ignored_configuration_differences_restore(self) -> None:
        """Fields in `_SNAPSHOT_IGNORED_CFG_FIELDS` do not block a restore."""
        trajectory = self._trajectory()
        step = max(trajectory.probes)
        env = self._make()
        use_shared_scenes = _unwrap(env)._scene_manager is None
        other = self._make_variant(use_shared_scenes=use_shared_scenes, profile=True)
        self._dirty(other, step)
        _unwrap(other).restore_snapshot(trajectory.probes[step].snapshot)
        self._assert_replays(other, trajectory, step)

    def test_terminal_snapshot_restores_episode_end(self) -> None:
        """Snapshots taken after the episode ended restore each end flag."""
        env = self._make()
        env.reset(seed=self.seed)
        unwrapped = _unwrap(env)
        for flags in ((True, False), (False, True)):
            unwrapped._terminated, unwrapped._truncated = flags
            snapshot = unwrapped.capture_snapshot()
            self._dirty(env, 0)
            unwrapped.restore_snapshot(snapshot)
            self.assertEqual(flags, (unwrapped._terminated, unwrapped._truncated))

    def test_hook_sensitivity(self) -> None:
        """Dropping any key of the task state must be detected by the checks above,
        otherwise those checks would pass vacuously for that attribute."""
        trajectory = self._trajectory()
        step = max(trajectory.probes)
        probe = trajectory.probes[step]
        env = self._make()
        undetected = [
            key
            for key in probe.snapshot.task_state
            if not self._is_drop_detected(env, trajectory, step, key)
        ]
        self.assertFalse(
            undetected,
            f"Dropping task state keys {undetected} goes undetected. Add probe steps "
            "that exercise them, or remove them if they are not state.",
        )

    ####################################################################################
    # Helpers
    ####################################################################################

    def _make(self) -> gym.Env:
        env = self.make_env()
        self.addCleanup(env.close)
        return env

    def _make_variant(self, **overrides: Any) -> gym.Env:
        """The environment under test with configuration overrides; `make_env` must be
        a `functools.partial` whose keywords are configuration fields."""
        factory = self.make_env
        if not isinstance(factory, functools.partial):
            self.skipTest(
                "make_env is not a functools.partial of configuration keywords."
            )
        env = factory.func(*factory.args, **{**factory.keywords, **overrides})
        self.addCleanup(env.close)
        return env

    def _dirty(self, env: gym.Env, step: int) -> None:
        """Brings the environment to a state unrelated to the original trajectory."""
        seed = self.seed + 1000 + step
        rng = np.random.default_rng(seed)
        env.reset(seed=seed)
        for _ in range(self.dirty_steps):
            _, _, terminated, truncated, _ = env.step(self.action_policy(env, rng))
            if terminated or truncated:
                break

    def _window(self, trajectory: _Trajectory, step: int) -> list[np.ndarray]:
        return trajectory.actions[step : step + self.replay_steps]

    def _assert_replays(self, env: gym.Env, trajectory: _Trajectory, step: int) -> None:
        for offset, action in enumerate(self._window(trajectory, step)):
            messages = diff_step_records(
                trajectory.records[step + offset],
                step_and_record(env, action),
                self.atol,
            )
            self.assertFalse(
                messages,
                f"Replay from step {step} diverged at {step + offset}: {messages}",
            )

    def _is_drop_detected(
        self, env: gym.Env, trajectory: _Trajectory, step: int, key: str
    ) -> bool:
        probe = trajectory.probes[step]
        self._dirty(env, step)
        unwrapped = _unwrap(env)
        # Differs from the captured value, so that only restoring it can bring it back.
        scrambled = _scrambled(probe.snapshot.task_state[key])
        if scrambled is not None and hasattr(unwrapped, key):
            setattr(unwrapped, key, scrambled)
        task_state = {k: v for k, v in probe.snapshot.task_state.items() if k != key}
        try:
            unwrapped.restore_snapshot(
                dataclasses.replace(probe.snapshot, task_state=task_state)
            )
        except Exception:
            return True
        messages = diff_env_states(
            probe.state, flatten_env_state(env, self.excluded_attrs)
        )
        if any(_path_root(message) == key for message in messages):
            return True
        for offset, action in enumerate(self._window(trajectory, step)):
            if diff_step_records(
                trajectory.records[step + offset],
                step_and_record(env, action),
                self.atol,
            ):
                return True
        return False

    def _trajectory(self) -> _Trajectory:
        """The original trajectory, recorded once per test class."""
        cls = type(self)
        cached = cls.__dict__.get("_cached_snapshot_trajectory")
        if cached is None:
            cached = self._record_trajectory()
            cls._cached_snapshot_trajectory = cached
        return cached

    def _record_trajectory(self) -> _Trajectory:
        probe_steps = set(self.probe_steps)
        num_steps = max(probe_steps) + self.replay_steps
        env = self._make()
        rng = np.random.default_rng(self.seed)
        env.reset(seed=self.seed)
        actions, records, probes = [], [], {}
        for step in range(num_steps):
            if step in probe_steps:
                probes[step] = _Probe(
                    snapshot=_unwrap(env).capture_snapshot(),
                    state=flatten_env_state(env, self.excluded_attrs),
                    physics=physics_state(env),
                )
            action = self.action_policy(env, rng)
            actions.append(action)
            records.append(step_and_record(env, action))
            if records[-1].terminated or records[-1].truncated:
                break
        missing = sorted(probe_steps - probes.keys())
        if missing:
            self.fail(
                f"The trajectory ended at step {len(records)}, before probe steps "
                f"{missing}."
            )
        env.close()
        return _Trajectory(actions=actions, records=records, probes=probes)


class SnapshotConformanceMixin(BaseSnapshotConformanceMixin):
    """
    Standard test suite for the snapshot of a :class:`MochiEnv` subclass. Mix into a
    ``unittest.TestCase`` and configure through the class attributes on
    :class:`BaseSnapshotConformanceMixin`.
    """

    def test_shared_scene_isolation(self) -> None:
        """Restoring an environment does not disturb a sibling sharing its scene."""
        env = self._make()
        if _unwrap(env)._scene_manager is None:
            self.skipTest("The environment does not use scene sharing.")
        sibling = self._make()
        reference = self._make()
        rng = np.random.default_rng(self.seed + 1)
        sibling_actions = [
            self.action_policy(sibling, rng) for _ in range(self.replay_steps)
        ]
        env_action = self.action_policy(env, rng)

        env.reset(seed=self.seed)
        expected_physics = physics_state(env)
        sibling.reset(seed=self.seed + 1)
        # The sibling now owns the shared scene; the capture must still see env's state.
        snapshot = _unwrap(env).capture_snapshot()
        decoder = self._make()
        decoder.reset(seed=self.seed)
        _unwrap(decoder).restore_snapshot(snapshot)
        np.testing.assert_array_equal(
            physics_state(decoder),
            expected_physics,
            "Captured the sibling's state instead of the environment's.",
        )
        interleaved = []
        for action in sibling_actions:
            interleaved.append(step_and_record(sibling, action))
            _unwrap(env).restore_snapshot(snapshot)
            env.step(env_action)

        reference.reset(seed=self.seed + 1)
        for step, action in enumerate(sibling_actions):
            messages = diff_step_records(
                step_and_record(reference, action), interleaved[step], self.atol
            )
            self.assertFalse(messages, f"Sibling disturbed at step {step}: {messages}")


def _path_root(message: str) -> str:
    """Top-level attribute name of a `diff_env_states` message."""
    path = message.split(":", maxsplit=1)[0]
    for separator in ".[":
        path = path.split(separator, maxsplit=1)[0]
    return path


def _shutdown_physics() -> None:
    if sdp.is_initialized():
        sdp.shutdown()
