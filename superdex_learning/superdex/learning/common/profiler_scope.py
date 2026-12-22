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

"""SuperDex Profiler scopes, meant to stay in the code for good, one line per site:

    @superdex_profiler_scope("collect")
    def collect(self, it): ...

    with superdex_profiler_scope("checkpoint"):
        ...

Under `superdex_profiler record`, which loads the profiler's scope library (libsuperdex_profiler.so)
into the process, each scope is recorded; otherwise it is a flag test, and without the library (or
off Linux) it does nothing. The C++ side is superdex_profiler/scope.h. Never raises into the
application.
"""

import ctypes
import functools
import sys
from typing import Any, Callable, cast, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

_OFF = memoryview(bytes(4)).cast("i")


def _look_up() -> tuple[memoryview, Any]:
    """The library's recording flag and scope functions, or a constant 0 and None.

    The library exists only on Linux: elsewhere `ctypes.PyDLL(None)` is not this process's symbols
    (Windows raises TypeError), so nothing is looked up. Any failure of the lookup, a missing
    library or part of its C ABI included, leaves scopes off.
    """
    if not sys.platform.startswith("linux"):
        return _OFF, None
    try:
        return _bind(ctypes.PyDLL(None))
    except (OSError, ValueError, AttributeError, TypeError):
        return _OFF, None


def _bind(lib: Any) -> tuple[memoryview, Any]:
    """The flag and functions from lib, this process's symbols (the preloaded library's included)."""
    recording = ctypes.c_int.in_dll(lib, "superdex_profiler_active_flag")
    gen = ctypes.c_uint32.in_dll(lib, "superdex_profiler_session_gen")
    intern = lib.superdex_profiler_intern
    begin = lib.superdex_profiler_begin_at
    end = lib.superdex_profiler_end_at
    intern.argtypes, intern.restype = (ctypes.c_char_p,), ctypes.c_uint32
    begin.argtypes = (
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint32,
    )
    begin.restype = ctypes.c_uint64
    end.argtypes, end.restype = (
        (ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64),
        None,
    )
    return memoryview(recording).cast("B").cast("i"), (gen, intern, begin, end)


_recording, _api = _look_up()
# name -> (session, id): ids are per recording session.
_ids: dict[str, tuple[int, int]] = {}


class _Named:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, fn: F) -> F:
        """As a decorator: the scope covers each call of fn."""
        name = self.name

        @functools.wraps(fn)
        def scoped(*args: Any, **kwargs: Any) -> Any:
            if not _recording[0]:
                return fn(*args, **kwargs)
            with superdex_profiler_scope(name):
                return fn(*args, **kwargs)

        return cast(F, scoped)


class _Idle(_Named):
    """A scope while nothing records: shared per name, does nothing."""

    __slots__ = ()

    def __enter__(self) -> "_Idle":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class _Recorded(_Named):
    """A scope while the profiler records: one per use (scopes nest, threads overlap)."""

    __slots__ = ("_id", "_t")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._id = 0
        self._t = 0

    def __enter__(self) -> "_Recorded":
        self._id = 0
        self._t = 0
        try:
            gen, intern, begin, _ = _api
            session = gen.value
            known = _ids.get(self.name)
            if known is None or known[0] != session:
                scope_id = intern(self.name.encode())
                if scope_id:
                    _ids[self.name] = (session, scope_id)
            else:
                scope_id = known[1]
            self._id = scope_id
            if scope_id:
                self._t = begin(scope_id, 0, 0, 0)
        except Exception:
            self._id = 0
            self._t = 0
        return self

    def __exit__(self, *exc: object) -> bool:
        t = self._t
        self._t = 0
        if t:
            try:
                _api[3](self._id, t, 0)
            except Exception:
                pass
        return False


_idle: dict[str, _Idle] = {}


def superdex_profiler_scope(name: str) -> _Idle | _Recorded:
    """A named scope: a context manager, or a decorator for a whole function."""
    if _recording[0]:
        return _Recorded(name)
    idle = _idle.get(name)
    if idle is None:
        idle = _idle[name] = _Idle(name)
    return idle
