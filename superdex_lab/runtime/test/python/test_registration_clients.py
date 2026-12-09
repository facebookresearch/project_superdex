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

"""The shipped clients expose the same registry as the native canonical probe."""

from __future__ import annotations

import json
import os
import subprocess
import unittest

import superdex_lab_py


def run_names(variable: str, *args: str) -> dict:
    result = subprocess.run(
        [os.environ[variable], *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(result.stdout)


class RegistrationClientsTest(unittest.TestCase):
    def test_each_native_client_exposes_the_canonical_registry(self) -> None:
        canonical = run_names("SUPERDEX_REGISTRATION_PROBE")
        for variable in (
            "SUPERDEX_EVAL",
            "SUPERDEX_CLIP",
            "SUPERDEX_LAB_CLI",
            "SUPERDEX_RECORD_EPISODES",
        ):
            with self.subTest(client=variable):
                self.assertEqual(run_names(variable, "--list-kinds"), canonical)

    def test_real_python_binding_exposes_the_canonical_registry(self) -> None:
        canonical = run_names("SUPERDEX_REGISTRATION_PROBE")
        self.assertEqual(json.loads(superdex_lab_py.list_kinds()), canonical)
        self.assertEqual(json.loads(superdex_lab_py.list_kinds()), canonical)

    def test_representative_authored_kinds_are_available_without_a_lab(self) -> None:
        canonical = run_names("SUPERDEX_REGISTRATION_PROBE")
        self.assertIn("feature", canonical["terms"])
        self.assertIn("position_command", canonical["components"])
        self.assertIn("reachDls", canonical["scripted_policies"])
        self.assertIn("reorient_success_curriculum", canonical["curricula"])
        self.assertGreater(canonical["controller_registrars"], 0)
        for category in ("components", "terms", "curricula", "scripted_policies"):
            names = canonical[category]
            self.assertEqual(len(names), len(set(names)), category)
