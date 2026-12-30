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

"""PPO and DAgger skip disabled normalizer work and gather only normalized groups."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
from superdex.lab import DRIVER_POLICY, RUNNING, TIME_LIMIT
from superdex.lab.rollout.grid import Grid
from superdex.learning.common.distributed import update_normalization
from superdex.learning.common.records import Window
from superdex.learning.common.run import EnvSpec
from superdex.learning.dagger.dagger_ppo import DaggerPpo, DaggerPpoConfig
from superdex.learning.ppo.ppo import (
    critic_normalizer_obs,
    default_config,
    normalizer_observations,
    Ppo,
)
from tensordict import TensorDict

T, N, OBS, ACT = 5, 3, 2, 1
SPEC = EnvSpec([("x", OBS)], [("a", ACT)], [], critic=[("c", OBS)])


class ImagePpo(Ppo):
    """A `Ppo` whose groups include a camera image that no normalizer reads."""

    def groups(
        self, obs: np.ndarray, crit: np.ndarray, *, final: bool = False
    ) -> TensorDict:
        groups = super().groups(obs, crit, final=final)
        groups["front"] = torch.ones((*obs.shape[:-1], 3, 4, 4), dtype=torch.uint8)
        return groups


def _piece(episode: int, steps: int, outcome: int = RUNNING) -> dict[str, Any]:
    rng = np.random.default_rng(episode)
    return {
        "episode": episode,
        "t0": 0,
        "steps": steps,
        "outcome": outcome,
        "policy_version": 0,
        "observation": rng.normal(size=(steps + 1, OBS)).astype(np.float32),
        "critic": rng.normal(size=(steps + 1, OBS)).astype(np.float32),
        "action": np.zeros((steps, ACT), np.float32),
        "expert": np.zeros((steps, ACT), np.float32),
        "driver": np.full(steps, DRIVER_POLICY, np.uint8),
        "transition_valid": np.ones(steps, bool),
        "reward": np.zeros(steps, np.float32),
        "reward_terms": np.zeros((steps, 0), np.float32),
        "metrics": np.zeros((steps, 0), np.float32),
        "curriculum": np.zeros(0, np.float32),
        "record": np.zeros((steps + 1, 0), np.float32),
        "advanced_seconds": 0.0,
    }


def _ragged_window() -> tuple[Window, dict[str, np.ndarray]]:
    cut, invalid, short = _piece(0, 2, TIME_LIMIT), _piece(1, T), _piece(2, 3)
    after_cut = _piece(N, T - 2)
    invalid["transition_valid"][2] = False
    pieces = [cut, invalid, short, after_cut]
    grid = Grid(T, 0, SPEC.observation, N, ACT, critic_dim=OBS)
    for p in pieces:
        grid.add(p)
    grid.finish_ragged(2 * T + 3)
    w = Window.from_episodes(pieces, [], [])
    w.grid = grid
    rows = {}
    for group, key in (("actor", "observation"), ("critic", "critic")):
        a, b, c, d = (p[key] for p in (cut, invalid, short, after_cut))
        order = [a[1], b[1], c[1], d[0], c[2], d[1], c[3], d[2], b[4], d[3], b[5]]
        rows[group] = np.stack(order)
    rows["critic"] = np.concatenate([rows["critic"], cut["critic"][-1:]])
    return w, rows


class NormalizerObservationsTest(unittest.TestCase):
    def _run_learner(
        self, dagger: bool, actor: bool, critic: bool
    ) -> dict[str, TensorDict | None]:
        cfg = default_config()
        cfg["num_steps_per_env"] = T
        cfg["timeout_bootstrap"] = "next_state"
        cfg["algorithm"].update(num_mini_batches=1, num_learning_epochs=1)
        for name, normalized in (("actor", actor), ("critic", critic)):
            cfg[name].update(hidden_dims=[4], obs_normalization=normalized)
        w, _ = _ragged_window()
        got: dict[str, TensorDict | None] = {}

        if dagger:
            with tempfile.TemporaryDirectory() as directory:
                teacher = Path(directory) / "teacher.json"
                teacher.write_text(json.dumps({"type": "blockLift", "params": {}}))
                learner: Any = DaggerPpo(
                    SPEC,
                    DaggerPpoConfig(str(teacher), bc_epochs=1, bc_mini_batches=1),
                    cfg,
                    np.ones(ACT),
                    N,
                    ppo_class=ImagePpo,
                )
            learner.begin_iteration(0)
            alg = learner.ppo.alg
            module = "superdex.learning.dagger.dagger_ppo"
        else:
            learner = ImagePpo(SPEC, cfg, np.ones(ACT), N)
            alg = learner.alg
            module = "superdex.learning.ppo.ppo"

        def record(
            model: Any, obs: TensorDict | None, *args: Any, **kwargs: Any
        ) -> int:
            name = "actor" if model is alg.actor else "critic"
            got[name] = obs
            return update_normalization(model, obs, *args, **kwargs)

        with mock.patch(f"{module}.update_normalization", side_effect=record):
            learner.learn(w)
        return got

    def test_ppo_and_dagger_skip_normalizer_work_and_gather_only_read_groups(
        self,
    ) -> None:
        _, rows = _ragged_window()
        for dagger, actor, critic in itertools.product((False, True), repeat=3):
            with self.subTest(dagger=dagger, actor=actor, critic=critic):
                learned = self._run_learner(dagger, actor, critic)
                enabled = ({"actor"} if actor else set()) | (
                    {"critic"} if critic else set()
                )
                for name in ("actor", "critic"):
                    batch = learned[name]
                    if name not in enabled:
                        self.assertIsNone(batch)
                        continue
                    self.assertIsNotNone(batch)
                    if batch is None:
                        continue
                    self.assertNotIn("front", batch.keys())
                    other = "critic" if name == "actor" else "actor"
                    if other not in enabled:
                        self.assertNotIn(other, batch.keys())
                    np.testing.assert_array_equal(batch[name].numpy(), rows[name])

    def test_disabled_normalizers_return_none_pair(self) -> None:
        cfg = default_config()
        for name in ("actor", "critic"):
            cfg[name].update(hidden_dims=[4], obs_normalization=False)
        learner = ImagePpo(SPEC, cfg, np.ones(ACT), N)
        zeros = np.zeros((T, N), dtype=bool)
        self.assertEqual(
            normalizer_observations(
                learner.alg,
                TensorDict({}, batch_size=[T, N]),
                TensorDict({}, batch_size=[N]),
                next_obs=None,
                lengths=np.zeros(N, dtype=np.int64),
                taken=zeros,
                invalid=zeros,
                time_limit_mask=zeros,
                device="cpu",
            ),
            (None, None),
        )
        self.assertEqual(update_normalization(learner.alg.actor, None, False), 0)

    def test_critic_normalizer_obs_skips_unnormalized_keys_on_next_obs(self) -> None:
        seen = TensorDict({"critic": torch.zeros(3, OBS)}, batch_size=[3], device="cpu")
        next_obs = TensorDict(
            {
                "critic": torch.arange(3 * OBS, dtype=torch.float32).reshape(3, OBS),
                "front": torch.ones((3, 3, 4, 4), dtype=torch.uint8),
            },
            batch_size=[3],
            device="cpu",
        )
        mask = np.array([False, True, False], dtype=bool)
        out = critic_normalizer_obs(seen, next_obs, mask, ("critic",))
        self.assertIn("critic", out.keys())
        self.assertNotIn("front", out.keys())
        self.assertEqual(out.batch_size, torch.Size([4]))
        torch.testing.assert_close(out["critic"][3], next_obs["critic"][1])

        out_all = critic_normalizer_obs(
            seen, next_obs, np.ones(3, dtype=bool), ("critic",)
        )
        self.assertIn("critic", out_all.keys())
        self.assertNotIn("front", out_all.keys())
        self.assertEqual(out_all.batch_size, torch.Size([6]))
        torch.testing.assert_close(out_all["critic"][3:], next_obs["critic"])
