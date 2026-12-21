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

"""superdex_profiler_scope is a no-op that never raises off Linux or without the profiler's library."""

import ctypes
import importlib
import sys
import unittest
from types import ModuleType
from unittest import mock

from superdex.learning.common import profiler_scope


class ProfilerScopeTest(unittest.TestCase):
    def tearDown(self) -> None:
        importlib.reload(profiler_scope)

    def load(self, platform: str, pydll: mock.Mock) -> ModuleType:
        with (
            mock.patch.object(sys, "platform", platform),
            mock.patch.object(ctypes, "PyDLL", pydll),
        ):
            return importlib.reload(profiler_scope)

    def check_off(self, ps: ModuleType) -> None:
        @ps.superdex_profiler_scope("test/doubled")
        def doubled(x: int) -> int:
            return 2 * x

        self.assertEqual(ps._recording[0], 0)
        self.assertEqual(doubled(21), 42)
        with self.assertRaises(KeyError), ps.superdex_profiler_scope("test/with"):
            raise KeyError("application")

    def test_windows(self) -> None:
        # Python 3.12+ on Windows: ctypes.PyDLL(None) raises TypeError.
        pydll = mock.Mock(
            side_effect=TypeError("expected str, bytes or os.PathLike object")
        )
        self.check_off(self.load("win32", pydll))
        pydll.assert_not_called()

    def test_linux_without_the_library(self) -> None:
        self.check_off(self.load("linux", mock.Mock(side_effect=OSError("no symbols"))))

    def test_linux_with_part_of_the_library(self) -> None:
        lib = mock.Mock(
            spec=["superdex_profiler_intern"]
        )  # in_dll raises TypeError on it
        self.check_off(self.load("linux", mock.Mock(return_value=lib)))
