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

# SuperDex Lab: the C++ runtime, the lab controllers, the lift, pose, reach, reorient and
# dexterous-hand task families, the apps, the superdex_lab_py module and the tests. Every library is
# static. The source lists name their files and include nothing under internal/.

# Lab code shares Eigen types with superdex_robotics and superdex_control, so it compiles with
# Mochi's options: the ISA they select sets Eigen's alignment. Position independent in a shared
# build, as Mochi's static libraries are, because superdex_lab_py links them.
function(superdex_lab_set_options target)
    mochi_set_compiler_options(${target})
    mochi_set_output_directories(${target})
    target_compile_definitions(${target} PRIVATE MOCHI_USE_REFLECTION=1)
    if (MOCHI_BUILD_SHARED)
        set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif ()
    # Pinocchio's URDF parser recurses once per link, and in a Debug build its frames outgrow
    # Windows' 1 MB stack: executables reserve Linux's 8 MB.
    get_target_property(type ${target} TYPE)
    if (WIN32 AND type STREQUAL "EXECUTABLE")
        target_link_options(${target} PRIVATE "LINKER:/STACK:8388608")
    endif ()
endfunction()

# superdex_pose_pools writes doubles with std::to_chars, which macOS's libc++ has from 13.3.
if (APPLE AND CMAKE_OSX_DEPLOYMENT_TARGET AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 13.3)
    message(FATAL_ERROR "SuperDex Lab needs macOS 13.3 or newer, not CMAKE_OSX_DEPLOYMENT_TARGET "
        "${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif ()

function(superdex_lab_add_library target)
    add_library(${target} STATIC ${ARGN})
    superdex_lab_set_options(${target})
endfunction()

add_subdirectory(controllers)
add_subdirectory(runtime)
add_subdirectory(tasks)
