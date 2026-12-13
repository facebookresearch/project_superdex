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

import importlib
import os
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

# Set by the Buck test target, where the native extensions are always built. Outside Buck
# they may be absent, and the smoke test skips rather than passing vacuously.
_REQUIRE_NATIVE_ENV_VAR = "SUPERDEX_REQUIRE_NATIVE"


def _is_missing_native_module(error: ImportError) -> bool:
    return (
        error.__class__.__name__ == "NativeModuleNotFoundError"
        and error.__class__.__module__ == "superdex.physics.loader"
    )


def _import_superdex_physics_modules() -> tuple[
    ModuleType, ModuleType, ModuleType, ModuleType, ModuleType
]:
    try:
        physics = importlib.import_module("superdex.physics")
        debugger = importlib.import_module("superdex.physics.debugger")
        mesh = importlib.import_module("superdex.physics.mesh")
        rerun = importlib.import_module("superdex.physics.rerun")
        viewer = importlib.import_module("superdex.physics.viewer")
    except ImportError as error:
        if _is_missing_native_module(error) and not os.environ.get(
            _REQUIRE_NATIVE_ENV_VAR
        ):
            raise unittest.SkipTest(
                f"SuperDex physics smoke test requires built native modules: {error}"
            ) from error
        raise

    return physics, debugger, mesh, rerun, viewer


class SuperdexPhysicsImportTest(unittest.TestCase):
    def test_import_smoke(self) -> None:
        physics, debugger, mesh, rerun, viewer = _import_superdex_physics_modules()

        self.assertTrue(hasattr(physics, "Actor"))
        self.assertTrue(hasattr(mesh, "remesh_surface"))
        self.assertTrue(hasattr(rerun, "RerunLogger"))
        self.assertTrue(hasattr(viewer, "Viewer"))
        self.assertTrue(hasattr(debugger, "attach"))

    def test_lazy_submodules_are_available_from_physics(self) -> None:
        physics, debugger, mesh, rerun, viewer = _import_superdex_physics_modules()

        for name, module in (
            ("debugger", debugger),
            ("mesh", mesh),
            ("rerun", rerun),
            ("viewer", viewer),
        ):
            with self.subTest(name=name), patch.object(physics, name, module):
                qualified_name = f"superdex.physics.{name}"
                delattr(physics, name)
                del sys.modules[qualified_name]
                try:
                    loaded = getattr(physics, name)
                    self.assertEqual(loaded.__name__, qualified_name)
                    self.assertIs(sys.modules[qualified_name], loaded)
                    self.assertIs(physics.__dict__[name], loaded)
                finally:
                    sys.modules[qualified_name] = module
