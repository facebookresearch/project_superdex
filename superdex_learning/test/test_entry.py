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

import ast
import inspect
import os
import unittest
from unittest import mock

from superdex.learning import entry, trainer


class EntryTest(unittest.TestCase):
    def test_a_gpu_run_gets_a_passive_wait_policy(self) -> None:
        for device in ("cuda", "cuda:1"):
            environ: dict[str, str] = {}
            entry.set_omp_wait_policy(device, environ)
            self.assertEqual(environ, {"OMP_WAIT_POLICY": "PASSIVE"})

    def test_a_policy_the_environment_sets_is_kept(self) -> None:
        environ = {"OMP_WAIT_POLICY": "ACTIVE"}
        entry.set_omp_wait_policy("cuda", environ)
        self.assertEqual(environ, {"OMP_WAIT_POLICY": "ACTIVE"})

    def test_a_cpu_run_keeps_openmps_default(self) -> None:
        for device in (None, "cpu"):
            environ: dict[str, str] = {}
            entry.set_omp_wait_policy(device, environ)
            self.assertEqual(environ, {})

    def test_the_last_device_flag_before_a_separator_counts(self) -> None:
        self.assertIsNone(entry.device_flag(["--lab", "x"]))
        self.assertEqual(entry.device_flag(["--device", "cuda"]), "cuda")
        self.assertEqual(entry.device_flag(["--device=cuda:0"]), "cuda:0")
        self.assertEqual(
            entry.device_flag(["--device", "cuda", "--device", "cpu"]), "cpu"
        )
        self.assertEqual(
            entry.device_flag(["--device", "cpu", "--", "--device", "cuda"]), "cpu"
        )
        self.assertIsNone(entry.device_flag(["--device"]))

    def test_main_sets_the_policy_then_runs_the_trainer(self) -> None:
        seen = []
        argv = ["--lab", "x", "--device", "cuda"]
        with (
            mock.patch.dict(os.environ, clear=True),
            mock.patch.object(
                trainer,
                "main",
                lambda a: seen.append((a, os.environ.get("OMP_WAIT_POLICY"))),
            ),
        ):
            entry.main(argv)
        self.assertEqual(seen, [(argv, "PASSIVE")])

    def test_the_entry_module_loads_the_standard_library_only(self) -> None:
        # torch reads OMP_WAIT_POLICY once, when it loads, so the module must not import it (or
        # the trainer, which does) before main sets the environment.
        tree = ast.parse(inspect.getsource(entry))
        modules = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.add(node.module or "")
        self.assertEqual(modules, {"__future__", "os", "sys", "collections.abc"})
