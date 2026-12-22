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

import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from . import check_artifacts


def _source() -> Path:
    return Path(os.environ["SUPERDEX_LAB_SOURCE"])


def _members(project: Path) -> dict[str, bytes]:
    members = dict.fromkeys(check_artifacts.package_data_paths(project), b"fixture\n")
    members.update(dict.fromkeys(check_artifacts.INSTALLED_FILES, b"fixture\n"))
    members["superdex/lab/_native/superdex_lab_py.abi3.so"] = b"fixture\n"
    return members


def _write_wheel(
    root: Path,
    project: Path,
    version: str = "1.0.0",
    *,
    dist_info: str | None = None,
    skip: str | None = None,
) -> Path:
    wheel = root / f"superdex_lab-{version}-cp312-abi3-manylinux_2_28_x86_64.whl"
    metadata = (
        f"Metadata-Version: 2.4\nName: superdex-lab\nVersion: {version}\n\n"
    ).encode()
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in _members(project).items():
            if name != skip:
                archive.writestr(name, content)
        archive.writestr(
            f"{dist_info or f'superdex_lab-{version}.dist-info'}/METADATA", metadata
        )
    return wheel


class PackagingTest(unittest.TestCase):
    def test_package_data_parser_derives_existing_concrete_paths(self) -> None:
        project = _source()
        package_data = check_artifacts.package_data_paths(project)

        self.assertTrue(package_data)
        self.assertEqual(tuple(sorted(package_data)), package_data)
        for member in package_data:
            self.assertTrue((project / member).is_file(), member)

    def test_package_data_parser_applies_excludes_and_rejects_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            data = project / "superdex" / "lab" / "data"
            (data / "internal").mkdir(parents=True)
            (data / "one.json").write_text("{}")
            (data / "two.json").write_text("{}")
            (data / "internal" / "three.json").write_text("{}")
            (project / "pyproject.toml").write_text(
                '[tool.scikit-build]\nwheel.packages = ["superdex"]\n'
                'wheel.exclude = ["**/internal/**"]\n'
            )
            self.assertEqual(
                (
                    "superdex/lab/data/one.json",
                    "superdex/lab/data/two.json",
                ),
                check_artifacts.package_data_paths(project),
            )
            (project / "pyproject.toml").write_text(
                '[tool.scikit-build]\nwheel.packages = ["../secret"]\n'
            )
            with self.assertRaisesRegex(ValueError, "unsafe package directory"):
                check_artifacts.package_data_paths(project)

    def test_matching_wheel_satisfies_the_public_contract(self) -> None:
        project = _source()
        with tempfile.TemporaryDirectory() as temporary:
            wheel = _write_wheel(Path(temporary), project)
            check_artifacts.check_wheel(wheel, project)

    def test_wheel_contract_rejects_internal_and_undeclared_data(self) -> None:
        project = _source()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wheel = _write_wheel(root, project)
            with zipfile.ZipFile(wheel, "a") as archive:
                archive.writestr("superdex/lab/example/internal/marker.py", b"fixture")
            with self.assertRaisesRegex(ValueError, "internal paths"):
                check_artifacts.check_wheel(wheel, project)

            for version, filename in (
                ("1.0.1", "extra.json"),
                ("1.0.2", "extra_test.json"),
            ):
                wheel = _write_wheel(root, project, version)
                with zipfile.ZipFile(wheel, "a") as archive:
                    archive.writestr(
                        f"superdex/lab/gym/envs/benchmarks/{filename}", b"{}"
                    )
                with self.assertRaisesRegex(ValueError, "package data inventory"):
                    check_artifacts.check_wheel(wheel, project)

    def test_wheel_contract_requires_the_module_and_the_tools(self) -> None:
        project = _source()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for missing in (
                "superdex/lab/_native/superdex_lab_py.abi3.so",
                *check_artifacts.INSTALLED_FILES,
            ):
                with self.subTest(missing=missing):
                    wheel = _write_wheel(root, project, skip=missing)
                    with self.assertRaisesRegex(ValueError, "missing"):
                        check_artifacts.check_wheel(wheel, project)

    def test_wheel_contract_rejects_duplicate_wheel_members(self) -> None:
        project = _source()
        with tempfile.TemporaryDirectory() as temporary:
            wheel = _write_wheel(Path(temporary), project)
            duplicate = check_artifacts.package_data_paths(project)[0]
            with zipfile.ZipFile(wheel, "a") as archive:
                archive.writestr(duplicate, b"duplicate")
            with self.assertRaisesRegex(ValueError, "duplicate members"):
                check_artifacts.check_wheel(wheel, project)

    def test_wheel_contract_rejects_undeclared_recipe_json(self) -> None:
        project = _source()
        package_data = check_artifacts.package_data_paths(project)
        for recipe_kind in ("rllib", "mpc"):
            with self.subTest(recipe_kind=recipe_kind):
                declared_recipe = next(
                    Path(path)
                    for path in package_data
                    if f"/{recipe_kind}/recipes/" in path and path.endswith(".json")
                )
                undeclared_recipe = (
                    declared_recipe.parent / "undeclared.json"
                ).as_posix()
                with tempfile.TemporaryDirectory() as temporary:
                    wheel = _write_wheel(Path(temporary), project)
                    with zipfile.ZipFile(wheel, "a") as archive:
                        archive.writestr(undeclared_recipe, b"{}")
                    with self.assertRaisesRegex(ValueError, "package data inventory"):
                        check_artifacts.check_wheel(wheel, project)

    def test_wheel_contract_rejects_misplaced_metadata(self) -> None:
        project = _source()
        with tempfile.TemporaryDirectory() as temporary:
            wheel = _write_wheel(
                Path(temporary), project, dist_info="wrong-1.0.0.dist-info"
            )
            with self.assertRaisesRegex(ValueError, "METADATA is outside"):
                check_artifacts.check_wheel(wheel, project)

    def test_install_uses_gymnasium_then_exact_wheel_without_dependencies(self) -> None:
        project = _source()
        wheel = Path("superdex_lab-1.0.0-cp312-abi3-manylinux_2_28_x86_64.whl")
        python = Path("venv") / "bin" / "python"
        with (
            mock.patch.object(check_artifacts, "_venv_python", return_value=python),
            mock.patch.object(check_artifacts.subprocess, "run") as run,
        ):
            check_artifacts.check_install(wheel, project)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual("gymnasium>=1.1.1", commands[0][-1])
        self.assertEqual(["install", "--no-deps"], commands[1][-3:-1])
        self.assertEqual(str(wheel.resolve()), commands[1][-1])
        self.assertEqual([str(python), "-I", "-P", "-c"], commands[2][:4])
        for member in check_artifacts.package_data_paths(project):
            if check_artifacts._is_relevant_data(member):
                self.assertIn(member, commands[2][-1])

    def test_probe_derives_installed_registries_without_concrete_values(self) -> None:
        probe = check_artifacts._probe_source(
            check_artifacts.package_data_paths(_source())
        )
        self.assertIn("spec_from_file_location", probe)
        self.assertIn("superdex/lab/gym/registration.py", probe)
        self.assertIn("registration.register_envs()", probe)
        self.assertIn("registration.get_env_specs()", probe)
        self.assertIn('env_spec.namespace == "superdex_gym"', probe)
        self.assertIn("installed_superdex_lab_recipe_manifest", probe)
        self.assertIn("recipe_manifest.PUBLIC_RECIPE_MANIFEST", probe)
        self.assertIn("superdex/lab/mpc/recipes/manifest.json", probe)
        self.assertIn("json.loads", probe)
        self.assertIn("recipe_manifest.load_recipe_manifest", probe)
        self.assertIn('recipe_manifest.load_recipes("train")', probe)
        self.assertIn("actual_train == expected_train", probe)
        self.assertIn("actual_recipe_json == expected_recipe_json", probe)
        self.assertIn("actual_selected == expected_selected", probe)
        self.assertNotIn("import superdex.lab", probe)
        self.assertNotIn("from superdex.lab.rllib", probe)
        self.assertNotRegex(probe, r"superdex_gym/[A-Za-z0-9_-]+-v[0-9]+")
        for symbol in (
            "PUBLIC_ENV_IDS",
            "PUBLIC_JSON",
            "PUBLIC_RECIPE_JSON",
            "PUBLIC_RECIPE_SLUGS",
            "_SDIST_ONLY",
            "_REQUIRED",
        ):
            self.assertFalse(hasattr(check_artifacts, symbol), symbol)
