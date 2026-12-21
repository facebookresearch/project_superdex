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

cmake_policy(VERSION 3.25)
cmake_minimum_required(VERSION 3.25)

# Apple's linker rescans static archives, so a library repeated on the link line is redundant and
# is diagnosed as a duplicate-libraries warning. CMP0156 NEW de-duplicates link-line entries, so
# only one copy of each library is passed and the warning goes away as a consequence.
if (POLICY CMP0156)
    cmake_policy(SET CMP0156 NEW)
endif ()

# Select default compiler. Must come before "project(superdex)"
include("${CMAKE_CURRENT_LIST_DIR}/superdex_physics/cmake/compiler.cmake")

#-----------------------------------------------------------------------------
# Root Project Setup
#-----------------------------------------------------------------------------

project(superdex)

# Include build-wide settings that must be applied by the top level project.
include("superdex_physics/cmake/root_project_setup.cmake")

#-----------------------------------------------------------------------------
# SuperDex Settings
#-----------------------------------------------------------------------------

include("cmake/settings.cmake")

#-----------------------------------------------------------------------------
# Derived Settings
#-----------------------------------------------------------------------------

if (MOCHI_INTERNAL)
    message(FATAL_ERROR "[Superdex] Internal builds are not supported with CMake.")
endif ()
set(MOCHI_INTERNAL OFF CACHE BOOL "Only external builds are supported with CMake." FORCE)

# Checked before SUPERDEX_BUILD_ALL turns the others on, so the error names the option that was set.
if (EMSCRIPTEN)
    foreach (_superdex_option IN ITEMS SUPERDEX_BUILD_ALL SUPERDEX_BUILD_STUDIO SUPERDEX_BUILD_LAB
             SUPERDEX_BUILD_RECORDER SUPERDEX_BUILD_CONTROL SUPERDEX_PHYSICS_BUILD_ALL)
        if (${_superdex_option})
            message(FATAL_ERROR "[SuperDex] ${_superdex_option} is not supported in WebAssembly builds.")
        endif ()
    endforeach ()
    unset(_superdex_option)
endif ()

if (SUPERDEX_BUILD_ALL)
    set(SUPERDEX_BUILD_ROBOTICS ON CACHE BOOL "" FORCE)
    set(SUPERDEX_BUILD_ASSET_TUNER ON CACHE BOOL "" FORCE)
    set(SUPERDEX_BUILD_STUDIO ON CACHE BOOL "" FORCE)
    set(SUPERDEX_PHYSICS_BUILD_ALL ON CACHE BOOL "" FORCE)
    # Natively, superdex_web is part of everything on Linux only, as in Buck. It builds elsewhere too,
    # with SUPERDEX_BUILD_WEB.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(SUPERDEX_BUILD_WEB ON CACHE BOOL "" FORCE)
    endif ()
endif ()

if (SUPERDEX_BUILD_WEB)
    # Its scenes are tuner files and prefabs; in WebAssembly builds the browser runtime draws them
    # with mochi_renderer.
    set(SUPERDEX_BUILD_ASSET_TUNER ON CACHE BOOL "" FORCE)
    if (EMSCRIPTEN)
        set(MOCHI_BUILD_RENDERER ON CACHE BOOL "" FORCE)
    endif ()
endif ()

# Lab needs the recorder, which downloads the Rerun SDK at configure time, so an "all" build
# without the recorder leaves Lab out rather than turning the recorder back on.
set(_superdex_build_lab "${SUPERDEX_BUILD_LAB}")
if (SUPERDEX_BUILD_ALL AND SUPERDEX_BUILD_RECORDER)
    set(_superdex_build_lab ON)
endif ()
if (_superdex_build_lab)
    set(SUPERDEX_BUILD_ROBOTICS ON CACHE BOOL "" FORCE)
    set(SUPERDEX_BUILD_RECORDER ON CACHE BOOL "" FORCE)
    # Lab's runtime drives the V3 controllers and superdex_control's QPs.
    set(SUPERDEX_BUILD_CONTROL ON CACHE BOOL "" FORCE)
endif ()

if (SUPERDEX_BUILD_STUDIO)
    # Needed to build the studio: it links all five.
    set(SUPERDEX_BUILD_ROBOTICS ON CACHE BOOL "" FORCE)
    set(SUPERDEX_BUILD_ASSET_TUNER ON CACHE BOOL "" FORCE)
    set(MOCHI_BUILD_RENDERER ON CACHE BOOL "" FORCE)
    set(MOCHI_BUILD_MESH_LIB ON CACHE BOOL "" FORCE)
    set(MOCHI_BUILD_IMGUIOS ON CACHE BOOL "" FORCE)

    # Needed to use the studio, not to build it. On by default, but no FORCE: the wheels ship the
    # mesh helper and the debugger as separate distributions and have to be able to decline them.
    #
    # These run before Mochi's own `option()` calls, so they create the cache entries unless `-D`
    # already did, which is what makes the override work.
    set(MOCHI_BUILD_DEBUGGER ON CACHE BOOL "")
    set(MOCHI_BUILD_MESH_CLI ON CACHE BOOL "")

    # superdex_studio uses tinyfiledialog directly.
    set(MOCHI_USE_TINYFILEDIALOG ON CACHE BOOL "" FORCE)
endif ()

#-----------------------------------------------------------------------------
# Testing
#-----------------------------------------------------------------------------

# CTest only writes a testfile at the build root when testing is enabled here,
# in the top-level source directory. Mochi enabling it for its own subtree is
# not enough: without this, `ctest` from a Superdex build root finds nothing.
if (MOCHI_BUILD_TESTS OR SUPERDEX_BUILD_ALL)
    enable_testing()
endif ()

#-----------------------------------------------------------------------------
# Superdex Projects
#-----------------------------------------------------------------------------

# Always add superdex_physics
add_subdirectory(superdex_physics)

# Header-only profiler scopes (superdex_profiler/scope.h)
add_subdirectory(superdex_profiler)

if (SUPERDEX_BUILD_ASSET_TUNER)
    # The tuner drives bot controllers.
    set(SUPERDEX_BUILD_ROBOTICS ON CACHE BOOL "" FORCE)
endif ()

if (SUPERDEX_BUILD_ROBOTICS)
    add_subdirectory(superdex_robotics)
endif ()

if (SUPERDEX_BUILD_RECORDER)
    add_subdirectory(superdex_recorder)
endif ()

if (SUPERDEX_BUILD_ASSET_TUNER)
    add_subdirectory(superdex_asset_tuner)
endif ()

if (_superdex_build_lab)
    add_subdirectory(superdex_lab)
endif ()

if (SUPERDEX_BUILD_STUDIO)
    add_subdirectory(superdex_studio)
endif ()

if (SUPERDEX_BUILD_WEB)
    add_subdirectory(superdex_web)
endif ()
