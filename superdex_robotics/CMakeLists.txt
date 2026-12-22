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

# The robotics tests want the SuperDex assets root containing bots/ and test/.
# Mochi's own assets/ is the wrong root for this target.
set(MOCHI_TEST_ASSETS_DIR "${PROJECT_SOURCE_DIR}/assets")

# The robot control core behind the inverse-dynamics actuators and the joint- and task-space
# controllers. Its tests need no HDF5.
if (SUPERDEX_BUILD_CONTROL)
    add_subdirectory(control)
endif ()

# Most robotics tests load bot geometry from HDF5, so the no-HDF5 configuration
# validates the library build while the full configuration builds and runs its tests.
set(_superdex_robotics_build_tests "${MOCHI_BUILD_TESTS}")
if (NOT MOCHI_USE_HDF5)
    set(MOCHI_BUILD_TESTS OFF)
endif ()
mochi_add_library(superdex_robotics)
if (TARGET superdex_robotics_test)
    # compose_all_bots_test recomputes HashBotFile.
    target_link_libraries(superdex_robotics_test PRIVATE xxhash)
endif ()
set(MOCHI_BUILD_TESTS "${_superdex_robotics_build_tests}")
unset(_superdex_robotics_build_tests)

target_link_libraries(superdex_robotics
    PUBLIC
    mochi_core
    mochi_physics
    superdex_physics
    PRIVATE
    xxhash
    miniz
    tinyxml2
)

# Header-only provenance stamp helper (<superdex/control/robot_urdf_stamp.h>) is used by
# robot_urdf.cpp and urdf_import_utils.cpp even when SUPERDEX_BUILD_CONTROL=OFF (e.g. Unreal).
target_include_directories(superdex_robotics
    PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/control/include"
)

if (SUPERDEX_BUILD_CONTROL)
    target_link_libraries(superdex_robotics PRIVATE superdex_control)
    # The tests build robot models of their own, and superdex_robotics does not export
    # superdex_control.
    if (TARGET superdex_robotics_test)
        target_link_libraries(superdex_robotics_test PRIVATE superdex_control)
    endif ()
else ()
    # Without superdex_control there are no V3 controllers: neither compiled nor registered.
    set_source_files_properties(
        src/control_lowering.cpp
        src/controllers/controller_osc_v3.cpp
        src/controllers/joint_space_ik_controller.cpp
        PROPERTIES HEADER_FILE_ONLY ON
    )
    target_compile_definitions(superdex_robotics PRIVATE SUPERDEX_ROBOTICS_WITHOUT_CONTROL=1)
endif ()

if (MOCHI_BUILD_SHARED)
    target_compile_definitions(superdex_robotics
        PUBLIC "MOCHI_PHYSICS_DYNAMICALLY_LINKED=1"
        PRIVATE "MOCHI_PHYSICS_EXPORTS=1"
    )
else ()
    target_compile_definitions(superdex_robotics
        PUBLIC "MOCHI_PHYSICS_DYNAMICALLY_LINKED=0"
    )
endif ()

# The bots pybind extension (mochi.bots) lives here (superdex_robotics/pybind), co-located
# with the bots C++ library it binds. It is added when building with pybind; the EXISTS
# guard keeps a standalone superdex_robotics build robust if the pybind/ dir is absent.
if (MOCHI_USE_PYBIND AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/pybind")
    if (NOT SUPERDEX_BUILD_CONTROL)
        message(FATAL_ERROR "[superdex_robotics] The Python bindings bind the V3 controllers: "
            "they need SUPERDEX_BUILD_CONTROL=ON (or MOCHI_USE_PYBIND=OFF).")
    endif ()
    add_subdirectory(pybind)
endif()
