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

include_guard(GLOBAL)

#-----------------------------------------------------------------------------
# SuperDex Projects to Build
#-----------------------------------------------------------------------------

# WebAssembly builds (emcmake) build superdex_web, SuperDex scenes in web pages, without the recorder
# or superdex_control, as in Buck: the Rerun SDK, Pinocchio and Boost do not build for WebAssembly.
# Native builds of superdex_web build its scenes, their benchmark and their tests.
if (EMSCRIPTEN)
    set(_superdex_native_default OFF)
    set(_superdex_web_default ON)
else ()
    set(_superdex_native_default ON)
    set(_superdex_web_default OFF)
endif ()

option(SUPERDEX_BUILD_ROBOTICS "Build the superdex_robotics subproject" ON)
# superdex_control downloads Pinocchio, urdfdom, console_bridge and the Boost headers at configure
# time. The Unreal plugins turn it off until they build superdex_control too; then the option goes.
option(SUPERDEX_BUILD_CONTROL "Build superdex_control, the robot control core of superdex_robotics" ${_superdex_native_default})
option(SUPERDEX_BUILD_ASSET_TUNER "Build the superdex_asset_tuner library and command line tool" OFF)

# The recorder downloads the Rerun C++ SDK and LZ4 at configure time, and the SDK's Arrow build
# downloads Arrow and xsimd. Turn it off for builds that cannot reach GitHub.
option(SUPERDEX_BUILD_RECORDER "Build the SuperDex episode recorder (also lets superdex_asset_tuner write sim.rrd and Studio play back IK recordings)" ${_superdex_native_default})
option(SUPERDEX_BUILD_STUDIO "Build the superdex_studio application" OFF)
# Lab links robotics and the recorder, so it turns both on.
option(SUPERDEX_BUILD_LAB "Build SuperDex Lab: its C++ runtime, apps, tests and the superdex_lab_py module (turns on robotics, superdex_control and the recorder)" OFF)
option(SUPERDEX_BUILD_WEB "Build superdex_web, SuperDex scenes in web pages" ${_superdex_web_default})
unset(_superdex_native_default)
unset(_superdex_web_default)

option(SUPERDEX_BUILD_ALL "Build all SuperDex CMake targets (the recorder, and Lab with it, follow SUPERDEX_BUILD_RECORDER)" OFF)
