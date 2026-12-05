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

# superdex_lab_py: the collector and policies for Python trainers. It binds no Mochi type, so it
# shares no nanobind domain with the Mochi modules, and its import name is the same in every
# build.
#
# It links the shared physics and robotics libraries (in the superdex-lab wheel, the ones the
# superdex-physics and superdex-robotics wheels ship), so only a shared build has it.
if (NOT MOCHI_BUILD_SHARED)
    message(WARNING "[SuperDex Lab] superdex_lab_py is not built: it needs a shared build "
        "(MOCHI_BUILD_SHARED).")
    return()
endif ()

if (SKBUILD_SABI_VERSION)
    nanobind_add_module(superdex_lab_py STABLE_ABI superdex_lab_pybind.cpp)
else ()
    nanobind_add_module(superdex_lab_py superdex_lab_pybind.cpp)
endif ()
superdex_lab_set_options(superdex_lab_py)
target_include_directories(superdex_lab_py PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(superdex_lab_py PRIVATE
    superdex_lab_eval
    superdex_lab_pose_pools_cli superdex_lab_runtime superdex_lab_standard_kinds
)
mochi_set_pybind_rpath(superdex_lab_py)

# On Linux, export only the module's init function, so the static libraries linked into the
# module cannot interpose on, or be interposed by, other copies of them in the process. Windows
# exports only what is marked for export; macOS has no such list here, so the static libraries'
# default-visibility symbols stay exported there.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(superdex_lab_py PRIVATE
        "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/superdex_lab_py.ver")
    set_property(TARGET superdex_lab_py APPEND PROPERTY
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/superdex_lab_py.ver")
endif ()

set_target_properties(superdex_lab_py PROPERTIES PREFIX "")
if (WIN32)
    set_target_properties(superdex_lab_py PROPERTIES SUFFIX ".pyd")
elseif (NOT SKBUILD_SABI_VERSION)
    set_target_properties(superdex_lab_py PROPERTIES SUFFIX ".so")
endif ()

install(TARGETS superdex_lab_py DESTINATION . COMPONENT superdex_lab_py)
install(FILES superdex_lab_py.pyi DESTINATION . COMPONENT superdex_lab_py)
