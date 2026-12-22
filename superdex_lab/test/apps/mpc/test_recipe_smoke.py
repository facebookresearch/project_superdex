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

import unittest

import numpy as np
import superdex.physics as sdp
from apps.mpc.run_mpc import run
from superdex.lab.mpc.recipe_manifest import load_recipes, recipe_names


def _recipe_cases() -> tuple[tuple[str, str, str], ...]:
    return tuple(
        (f"{recipe.slug}_{name}", env_id, name)
        for name in recipe_names()
        for env_id, recipe in load_recipes(name).items()
    )


class RecipeSmokeTest(unittest.TestCase):
    def tearDown(self) -> None:
        if sdp.is_initialized():
            sdp.shutdown()

    def test_recipe(self) -> None:
        for name, env_id, recipe_name in _recipe_cases():
            with self.subTest(name):
                try:
                    summary = run(
                        env_id,
                        recipe_name,
                        overrides=(
                            "optimizer.population=2",
                            "optimizer.num_iteration=1",
                        ),
                        steps=5,
                        num_envs=2,
                        render_mode="none",
                    )
                    self.assertTrue(np.isfinite(summary.total_return))
                finally:
                    self.doCleanups()
                    self.tearDown()
