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

"""SuperDex Lab: the C++ lab runtime for learning and Gymnasium environments.

The runtime's names (task envs built from lab files, the collector, policies) are those of its
native module, `superdex_lab_py`, loaded on first use. The subpackages load on first use too:
`gym` (the Gymnasium environments), `artifacts` (policy files), `clips` (meshcat clips of recorded
episodes) and `tools` (goal pools).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

_NATIVE_MODULE = "superdex_lab_py"
_SUBPACKAGES = ("artifacts", "clips", "gym", "lab_schema", "tools")


def _import_native() -> ModuleType:
    """The runtime module.

    Buck links the module and its Mochi into the binary, so it imports as is: superdex.physics
    would load a second Mochi, Python's. A wheel's module links the physics and robotics libraries
    that superdex-physics and superdex-robotics install; superdex.robotics loads them first, so the
    process holds one copy of each, and superdex.physics' loader finds the module in `_native/`, as
    it finds superdex.robotics'. Lab is single precision only.
    """
    if not (Path(__file__).resolve().parent / "_native").is_dir():
        return importlib.import_module(_NATIVE_MODULE)
    loader = importlib.import_module("superdex.physics.loader")
    if loader.USE_DOUBLE_PRECISION:
        raise ImportError(
            "SuperDex Lab is single precision only; set SUPERDEX_PRECISION=fp32."
        )
    importlib.import_module("superdex.robotics")
    payload = loader.NativePayload(
        subpackage="lab", distribution="superdex-lab", fp64_package="superdex_lab_fp64"
    )
    return loader.import_module(_NATIVE_MODULE, payload=payload)


def __getattr__(name: str) -> object:
    if name in _SUBPACKAGES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    native = _import_native()
    public = {
        key: value for key, value in vars(native).items() if not key.startswith("_")
    }
    globals().update(public)
    if name not in public:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return public[name]


__all__ = list(_SUBPACKAGES)

if TYPE_CHECKING:
    # The module's stub: a wheel installs it beside the module, in _native/; Buck at the top level.
    try:
        from ._native.superdex_lab_py import *  # noqa: F401,F403
    except ImportError:
        from superdex_lab_py import *  # noqa: F401,F403
