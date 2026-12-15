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

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from superdex.lab.rllib.recipe_manifest import load_recipe_manifest


def _write_manifest(
    directory: Path,
    *,
    slug: str,
    relative_path: str | None = None,
) -> Path:
    record: dict[str, object] = {"slug": slug}
    if relative_path is not None:
        record["recipes"] = {"train": relative_path}
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(
        json.dumps({"superdex_gym/Test-v0": record}), encoding="utf-8"
    )
    return manifest_path


@unittest.skipUnless(sys.platform == "win32", "Requires Windows directory junctions")
class RecipeManifestWindowsTest(unittest.TestCase):
    def test_manifest_rejects_directory_junction_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_directory = root / "manifest"
            outside_directory = root / "outside"
            manifest_directory.mkdir()
            outside_directory.mkdir()
            (outside_directory / "train.json").write_text("{}", encoding="utf-8")
            junction = manifest_directory / "linked"
            result = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(junction), str(outside_directory)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                0,
                result.returncode,
                f"junction creation failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )
            try:
                manifest_path = _write_manifest(
                    manifest_directory,
                    slug="test",
                    relative_path="linked/train.json",
                )
                with self.assertRaisesRegex(ValueError, "must stay below"):
                    load_recipe_manifest(manifest_path, "train")
            finally:
                if junction.exists():
                    junction.rmdir()
