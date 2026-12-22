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

    def test_recorded_caches_nonzero_ids_and_retries_zero_intern(self) -> None:
        flag = ctypes.c_int(1)
        gen = ctypes.c_uint32(1)
        intern = mock.Mock(side_effect=[0, 7])
        begin = mock.Mock(return_value=101)
        end = mock.Mock()
        with (
            mock.patch.object(
                profiler_scope, "_recording", memoryview(flag).cast("B").cast("i")
            ),
            mock.patch.object(profiler_scope, "_api", (gen, intern, begin, end)),
            mock.patch.dict(profiler_scope._ids, {}, clear=True),
        ):
            # A 0 return from intern (e.g. attach/detach race) must not be cached.
            with profiler_scope.superdex_profiler_scope("step"):
                pass
            self.assertNotIn("step", profiler_scope._ids)
            begin.assert_not_called()
            end.assert_not_called()

            # The next entry in the same session retries intern and caches the nonzero id.
            with profiler_scope.superdex_profiler_scope("step"):
                pass
            with profiler_scope.superdex_profiler_scope("step"):
                pass
            self.assertEqual(intern.call_count, 2)
            self.assertEqual(profiler_scope._ids["step"], (1, 7))
            self.assertEqual(begin.call_count, 2)
            end.assert_called_with(7, 101, 0)
            self.assertEqual(end.call_count, 2)

    def test_recorded_reuse_resets_timestamp_and_never_raises(self) -> None:
        flag = ctypes.c_int(1)
        gen = ctypes.c_uint32(1)
        intern = mock.Mock(side_effect=[3, 0])
        begin = mock.Mock(return_value=55)
        end = mock.Mock()
        with (
            mock.patch.object(
                profiler_scope, "_recording", memoryview(flag).cast("B").cast("i")
            ),
            mock.patch.object(profiler_scope, "_api", (gen, intern, begin, end)),
            mock.patch.dict(profiler_scope._ids, {}, clear=True),
        ):
            scope = profiler_scope.superdex_profiler_scope("reuse")
            with scope:
                pass
            self.assertEqual(end.call_count, 1)
            # Reusing the same _Recorded instance in a new session where intern returns 0
            # must not replay the stale timestamp on exit.
            gen.value = 2
            with scope:
                pass
            self.assertEqual(end.call_count, 1)

            # Encoding failures and ABI exceptions never raise into application code.
            with (
                self.assertRaises(RuntimeError),
                profiler_scope.superdex_profiler_scope("\ud800"),
            ):
                raise RuntimeError("app error")
            end.side_effect = OSError("abi boom")
            gen.value = 3
            intern.side_effect = [9]
            with profiler_scope.superdex_profiler_scope("exit_err"):
                pass
