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

"""Snapshot conformance of the environments used by model predictive control."""

import dataclasses
import math
import os
import pickle
import sys
import unittest
from functools import partial
from typing import Any
from unittest import mock

import gymnasium as gym
import numpy as np
from gymnasium.vector import AsyncVectorEnv
from superdex.lab.gym.envs.benchmarks.cartpole_env import CartPoleEnv, CartPoleEnvCfg
from superdex.lab.gym.registration import get_env_specs
from superdex.lab.gym.utils.snapshot_testing import (
    BaseSnapshotConformanceMixin,
    diff_step_records,
    make_registered_env,
    SnapshotConformanceMixin,
    StepRecord,
)
from superdex.lab.mpc.registration import make_mpc_env
from superdex.physics.utils.configclasses import configclass

########################################################################################


class CarDriveSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(partial(make_registered_env, "superdex_gym/CarDrive-v0"))
    # The target expires after 100 steps: probe 99 replays across the resample, and at
    # probe 110 the original has resampled while the dirty environment has not.
    probe_steps = (0, 1, 60, 99, 110)
    replay_steps = 12


class CarDriveUnsharedSnapshotTest(BaseSnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(
        partial(
            make_registered_env, "superdex_gym/CarDrive-v0", use_shared_scenes=False
        )
    )
    probe_steps = (0, 1, 99)
    replay_steps = 12


class AntSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(partial(make_registered_env, "superdex_gym/Ant-v0"))
    # The Ant leaves its healthy height range at step 2, so the probes replay across
    # that termination.
    probe_steps = (0, 1)
    replay_steps = 5


class AntGaitSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(partial(make_mpc_env, "superdex_mpc/AntGait-v0"))
    probe_steps = (0, 1, 20)


class AllegroCubeRotateMPCSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    # Absolute control and per-step costs, as MPC rollouts restore them. Random
    # absolute targets drop the cube at step 16, so the replays cross that drop.
    make_env = staticmethod(
        partial(make_mpc_env, "superdex_mpc/AllegroCubeRotateLongEpisode-v0")
    )
    probe_steps = (0, 1, 10)
    replay_steps = 15


class AntNoTerminationSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(
        partial(
            make_registered_env,
            "superdex_gym/Ant-v0",
            terminate_when_unhealthy=False,
        )
    )
    probe_steps = (0, 1, 30)
    replay_steps = 15


class AntNoContactSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(
        partial(make_registered_env, "superdex_gym/AntNoContact-v0")
    )
    probe_steps = (0, 1)
    replay_steps = 5


class CartPoleSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(partial(make_registered_env, "superdex_gym/CartPole-v0"))
    # The pole falls within the first steps, so the probes replay across termination.
    probe_steps = (0, 1, 3)
    replay_steps = 5


class CartPoleActuateOnPoleSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(
        partial(make_registered_env, "superdex_gym/CartPoleActuateOnPole-v0")
    )
    # The pole falls at step 3, so the probes replay across termination.
    probe_steps = (0, 1, 2)
    replay_steps = 5


class HalfCheetahSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(partial(make_registered_env, "superdex_gym/HalfCheetah-v0"))
    probe_steps = (0, 1, 20)
    replay_steps = 10


class AllegroCubeRotateSnapshotTest(SnapshotConformanceMixin, unittest.TestCase):
    make_env = staticmethod(
        partial(make_registered_env, "superdex_gym/AllegroCubeRotate-v0")
    )
    probe_steps = (0, 1, 20)
    replay_steps = 15


class AllegroCubeRotateLongEpisodeSnapshotTest(
    SnapshotConformanceMixin, unittest.TestCase
):
    # Four rotation cases, so the original and dirty environments chase different
    # targets, and quarter-turn advancing enabled.
    make_env = staticmethod(
        partial(make_registered_env, "superdex_gym/AllegroCubeRotateLongEpisode-v0")
    )
    probe_steps = (0, 1, 20)
    replay_steps = 15


########################################################################################


class ConformanceCoverageTest(unittest.TestCase):
    def test_every_registered_environment_class_is_covered(self) -> None:
        covered = set()
        for test in vars(sys.modules[__name__]).values():
            if isinstance(test, type) and issubclass(test, SnapshotConformanceMixin):
                if test is SnapshotConformanceMixin:
                    continue
                env_id = test.make_env.args[0]
                # Other namespaces are registered by their own factories.
                if env_id.startswith("superdex_gym/"):
                    covered.add(gym.spec(env_id).kwargs["env_cls"])
        registered = {spec.kwargs["env_cls"] for spec in get_env_specs()}
        self.assertEqual(set(), registered - covered)


class _ScriptCartPoleEnv(CartPoleEnv):
    pass


class _ReprOnly:
    """A configuration value compared by identity, with a stable repr."""

    def __repr__(self) -> str:
        return "ReprOnly()"


class _NoRepr:
    pass


@configclass
class _ExtraValueCartPoleEnvCfg(CartPoleEnvCfg):
    extra: Any = None


class _UnknownIgnoredFieldCartPoleEnv(CartPoleEnv):
    _SNAPSHOT_IGNORED_CFG_FIELDS = CartPoleEnv._SNAPSHOT_IGNORED_CFG_FIELDS | {
        "no_such_field"
    }


class _HashSeedCartPoleEnv(CartPoleEnv):
    def hash_seed_probe(self) -> int:
        return hash("snapshot fingerprint")


def _make_hash_seed_env() -> _HashSeedCartPoleEnv:
    extra = {
        "set": {1, "red", "blue", "green", "yellow", "orange", "purple"},
        "frozenset": frozenset({"apple", "banana", "cherry", "date", "pear", "plum"}),
    }
    return _HashSeedCartPoleEnv(
        _ExtraValueCartPoleEnvCfg(use_shared_scenes=False, extra=extra)
    )


def _reward(value: int, *, scale: int = 1) -> int:
    return value * scale


def _another_reward(value: int, *, scale: int = 1) -> int:
    return -value * scale


class SnapshotIdentityTest(unittest.TestCase):
    def _make_env(self, extra: Any) -> CartPoleEnv:
        env = CartPoleEnv(
            _ExtraValueCartPoleEnvCfg(use_shared_scenes=False, extra=extra)
        )
        self.addCleanup(env.close)
        env.reset(seed=0)
        return env

    def test_launching_script_classes_match_across_processes(self) -> None:
        env = _ScriptCartPoleEnv(CartPoleEnvCfg(use_shared_scenes=False))
        self.addCleanup(env.close)
        env_types = []
        # Spawned workers import the launching script as `__mp_main__`.
        for module in ("__main__", "__mp_main__"):
            with mock.patch.object(_ScriptCartPoleEnv, "__module__", module):
                env_types.append(env._snapshot_env_type())
        self.assertEqual(["__main__._ScriptCartPoleEnv"] * 2, env_types)

    def test_unknown_ignored_configuration_fields_are_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "no_such_field"):
            _UnknownIgnoredFieldCartPoleEnv(CartPoleEnvCfg(use_shared_scenes=False))

    def test_fingerprint_survives_pickling(self) -> None:
        for extra in (_ReprOnly(), math.nan, np.float64(math.nan), np.arange(3)):
            with self.subTest(extra=extra):
                env = CartPoleEnv(
                    _ExtraValueCartPoleEnvCfg(use_shared_scenes=False, extra=extra)
                )
                self.addCleanup(env.close)
                env.reset(seed=0)
                snapshot = pickle.loads(pickle.dumps(env.capture_snapshot()))
                env.restore_snapshot(snapshot)

    def test_restore_matches_sets_across_spawned_workers(self) -> None:
        env = _make_hash_seed_env()
        self.addCleanup(env.close)
        env.reset(seed=0)
        snapshot = env.capture_snapshot()
        probe_hashes = []
        for hash_seed in ("1", "2"):
            with mock.patch.dict(os.environ, {"PYTHONHASHSEED": hash_seed}):
                worker = AsyncVectorEnv([_make_hash_seed_env], context="spawn")
            try:
                worker.reset(seed=1)
                worker.call("restore_snapshot", snapshot)
                probe_hashes.append(worker.call("hash_seed_probe")[0])
                self.assertEqual(
                    snapshot.fingerprint,
                    worker.call("capture_snapshot")[0].fingerprint,
                )
            finally:
                worker.close()
        self.assertNotEqual(probe_hashes[0], probe_hashes[1])

    def test_snapshot_rejects_different_set_members(self) -> None:
        snapshot = self._make_env({"red", "blue"}).capture_snapshot()
        with self.assertRaisesRegex(ValueError, "different configuration"):
            self._make_env({"red", "green"}).restore_snapshot(snapshot)

    def test_snapshot_ignores_function_identity_but_not_presence(self) -> None:
        snapshot = self._make_env(_reward).capture_snapshot()
        target = self._make_env(_another_reward)
        target.restore_snapshot(snapshot)
        self.assertEqual(snapshot.fingerprint, target.capture_snapshot().fingerprint)
        with self.assertRaisesRegex(ValueError, "different configuration"):
            self._make_env(None).restore_snapshot(snapshot)

    def test_snapshot_compares_partial_bound_arguments(self) -> None:
        snapshot = self._make_env(partial(_reward, 2, scale=3)).capture_snapshot()
        target = self._make_env(partial(_another_reward, 2, scale=3))
        target.restore_snapshot(snapshot)
        self.assertEqual(snapshot.fingerprint, target.capture_snapshot().fingerprint)
        for bound in (partial(_reward, 5, scale=3), partial(_reward, 2, scale=5)):
            with self.subTest(bound=bound):
                with self.assertRaisesRegex(ValueError, "different configuration"):
                    self._make_env(bound).restore_snapshot(snapshot)

    def test_configuration_without_a_stable_repr_only_blocks_snapshots(self) -> None:
        env = self._make_env(_NoRepr())
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        observation, reward, _, _, _ = env.step(action)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertTrue(math.isfinite(reward))

        snapshot = self._make_env(_ReprOnly()).capture_snapshot()
        with self.assertRaisesRegex(TypeError, "field 'extra'.*no stable repr"):
            env.capture_snapshot()
        with self.assertRaisesRegex(TypeError, "field 'extra'.*no stable repr"):
            env.restore_snapshot(snapshot)


class DiffStepRecordsTest(unittest.TestCase):
    def test_nan_rewards_only_match_nan(self) -> None:
        record = StepRecord(
            observation=np.zeros(1),
            reward=0.0,
            reward_terms={"progress": 0.0},
            terminated=False,
            truncated=False,
            physics=np.zeros(1),
        )
        nan = dataclasses.replace(
            record, reward=math.nan, reward_terms={"progress": math.nan}
        )
        self.assertEqual(2, len(diff_step_records(record, nan)))
        self.assertEqual(2, len(diff_step_records(nan, record)))
        self.assertEqual([], diff_step_records(nan, nan))


if __name__ == "__main__":
    unittest.main()
