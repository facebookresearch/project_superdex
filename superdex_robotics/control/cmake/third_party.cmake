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

# superdex_control's third-party sources for the SuperDex build. Pinocchio and its URDF parser's
# dependencies are taken from the directory their cache variables name when that holds the source,
# and otherwise downloaded at the pinned release; they are built from explicit file lists, never by
# their own CMake projects. OSQP, Ruckig and nlohmann-json are embedded in third_party/.

include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# Sets `var` to a source directory holding `marker`: the one `var` names, or the release at `url`.
function(superdex_control_find_source var marker name url sha256)
  if(NOT EXISTS "${${var}}/${marker}")
    message(STATUS "[superdex_control] Downloading ${url}")
    FetchContent_Declare(
      ${name} URL "${url}" URL_HASH "SHA256=${sha256}" SOURCE_SUBDIR do-not-configure
    )
    FetchContent_MakeAvailable(${name})
    set(${var} "${${name}_SOURCE_DIR}" PARENT_SCOPE)
  endif()
endfunction()

# The standalone build finds Eigen, Pinocchio and nlohmann-json installed.
if(SUPERDEX_CONTROL_STANDALONE)
  return()
endif()

if(NOT TARGET Eigen3::Eigen)
  message(FATAL_ERROR "[superdex_control] Requires Mochi's Eigen (MOCHI_USE_EIGEN=ON).")
endif()
# Evaluated at generation time, so options added to mochi_core later count too.
set(SUPERDEX_CONTROL_MOCHI_OPTIONS "$<TARGET_PROPERTY:mochi_core,INTERFACE_COMPILE_OPTIONS>")

set(_pinocchio_version 3.5.0)
set(SUPERDEX_CONTROL_PINOCCHIO_SOURCE_DIR "" CACHE PATH "Pinocchio ${_pinocchio_version} source")
set(SUPERDEX_CONTROL_URDFDOM_SOURCE_DIR "" CACHE PATH "urdfdom 5.0.0 source")
set(SUPERDEX_CONTROL_URDFDOM_HEADERS_SOURCE_DIR "" CACHE PATH "urdfdom_headers 1.1.2 source")
set(SUPERDEX_CONTROL_CONSOLE_BRIDGE_SOURCE_DIR "" CACHE PATH "console_bridge 1.0.2 source")
set(SUPERDEX_CONTROL_NLOHMANN_JSON_INCLUDE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json/include"
    CACHE PATH "nlohmann-json 3.12.0 single-header include directory"
)

# Boost 1.77 headers, shared with Mochi's mesh helper (the same download).
if(NOT TARGET Boost::headers)
  superdex_control_find_source(
    MOCHI_BOOST_SOURCE_DIR boost/version.hpp boost
    https://archives.boost.io/release/1.77.0/source/boost_1_77_0.tar.gz
    5347464af5b14ac54bb945dc68f1dd7c56f0dad7262816b956138fc53bcc0131
  )
  add_library(boost_headers INTERFACE)
  add_library(Boost::headers ALIAS boost_headers)
  target_include_directories(boost_headers SYSTEM INTERFACE "${MOCHI_BOOST_SOURCE_DIR}")
endif()

# A project that already provides nlohmann-json or Pinocchio keeps its own.
if(NOT TARGET nlohmann_json::nlohmann_json)
  if(NOT EXISTS "${SUPERDEX_CONTROL_NLOHMANN_JSON_INCLUDE_DIR}/nlohmann/json.hpp")
    message(FATAL_ERROR
      "[superdex_control] No nlohmann/json.hpp in '${SUPERDEX_CONTROL_NLOHMANN_JSON_INCLUDE_DIR}'."
    )
  endif()
  add_library(superdex_control_nlohmann_json INTERFACE)
  add_library(nlohmann_json::nlohmann_json ALIAS superdex_control_nlohmann_json)
  target_include_directories(
    superdex_control_nlohmann_json SYSTEM INTERFACE "${SUPERDEX_CONTROL_NLOHMANN_JSON_INCLUDE_DIR}"
  )
endif()
if(TARGET pinocchio::pinocchio)
  unset(_pinocchio_version)
  return()
endif()

# Pinocchio, header-only but for its URDF parser, which needs urdfdom 5.0.0 (with
# urdfdom_headers 1.1.2, console_bridge 1.0.2 and Mochi's TinyXML-2). The parser is built here
# into one static library.
superdex_control_find_source(
  SUPERDEX_CONTROL_PINOCCHIO_SOURCE_DIR include/pinocchio/fwd.hpp superdex_control_pinocchio
  https://github.com/stack-of-tasks/pinocchio/archive/refs/tags/v${_pinocchio_version}.tar.gz
  d183bc33d7efec676aa0652d6a9420842961af3f5b1305c82b3a820a2ab8b63d
)
superdex_control_find_source(
  SUPERDEX_CONTROL_URDFDOM_SOURCE_DIR urdf_parser/src/model.cpp superdex_control_urdfdom
  https://github.com/ros/urdfdom/archive/refs/tags/5.0.0.tar.gz
  31ce32c68312df5c344c5b5a5d4337ca5068aa405634bd2c5ec43be4486b831b
)
superdex_control_find_source(
  SUPERDEX_CONTROL_URDFDOM_HEADERS_SOURCE_DIR include/urdf_model/model.h
  superdex_control_urdfdom_headers
  https://github.com/ros/urdfdom_headers/archive/refs/tags/1.1.2.tar.gz
  7602e37c6715fbf4cec3f0ded1e860157796423dc79da062a0e5ccb1226dc8e6
)
superdex_control_find_source(
  SUPERDEX_CONTROL_CONSOLE_BRIDGE_SOURCE_DIR src/console.cpp superdex_control_console_bridge
  https://github.com/ros/console_bridge/archive/refs/tags/1.0.2.tar.gz
  303a619c01a9e14a3c82eb9762b8a428ef5311a6d46353872ab9a904358be4a4
)

# The headers Pinocchio's and console_bridge's CMake generate. Everything is linked statically and
# Pinocchio instantiates no templates ahead of time, so the symbol export macros are empty. They
# come before the Pinocchio include directory, so every copy of Pinocchio uses them.
set(_generated "${CMAKE_CURRENT_BINARY_DIR}/pinocchio_generated")
string(REPLACE "." ";" _parts "${_pinocchio_version}")
list(GET _parts 0 major)
list(GET _parts 1 minor)
list(GET _parts 2 patch)
set(_config [=[
#pragma once
#define @prefix@_VERSION "@_pinocchio_version@"
#define @prefix@_MAJOR_VERSION @major@
#define @prefix@_MINOR_VERSION @minor@
#define @prefix@_PATCH_VERSION @patch@
#define @prefix@_VERSION_AT_LEAST(major, minor, patch) \
  ((major) < @major@ || \
   ((major) == @major@ && ((minor) < @minor@ || ((minor) == @minor@ && (patch) <= @patch@))))
#define @prefix@_VERSION_AT_MOST(major, minor, patch) \
  ((major) > @major@ || \
   ((major) == @major@ && ((minor) > @minor@ || ((minor) == @minor@ && (patch) >= @patch@))))
#define @prefix@_DLLAPI
#define @prefix@_LOCAL
#define @prefix@_EXPLICIT_INSTANTIATION_DECLARATION_DLLAPI
#define @prefix@_EXPLICIT_INSTANTIATION_DEFINITION_DLLAPI
]=])
set(prefix PINOCCHIO)
file(CONFIGURE OUTPUT "${_generated}/pinocchio/config.hpp" CONTENT "${_config}" @ONLY)
set(prefix PINOCCHIO_PARSERS)
file(CONFIGURE OUTPUT "${_generated}/pinocchio/parsers/config.hpp" CONTENT "${_config}" @ONLY)
file(CONFIGURE OUTPUT "${_generated}/pinocchio/deprecated.hpp" CONTENT [=[
#pragma once
#define PINOCCHIO_DEPRECATED [[deprecated]]
#define PINOCCHIO_DEPRECATED_MESSAGE(message) [[deprecated(#message)]]
#define PINOCCHIO_DEPRECATED_HEADER(message)
]=])
file(CONFIGURE OUTPUT "${_generated}/pinocchio/warning.hpp" CONTENT [=[
#pragma once
#define PINOCCHIO_WARN(message) ("WARNING: " message)
]=])
file(CONFIGURE OUTPUT "${_generated}/console_bridge_export.h" CONTENT [=[
#pragma once
#define CONSOLE_BRIDGE_DLLAPI
]=])

set(_urdfdom "${SUPERDEX_CONTROL_URDFDOM_SOURCE_DIR}/urdf_parser")
add_library(
  superdex_control_pinocchio STATIC
  ${SUPERDEX_CONTROL_PINOCCHIO_SOURCE_DIR}/src/parsers/urdf/model.cpp
  ${SUPERDEX_CONTROL_PINOCCHIO_SOURCE_DIR}/src/parsers/urdf/utils.cpp
  ${_urdfdom}/src/joint.cpp
  ${_urdfdom}/src/link.cpp
  ${_urdfdom}/src/model.cpp
  ${_urdfdom}/src/pose.cpp
  ${_urdfdom}/src/twist.cpp
  ${_urdfdom}/src/urdf_model_state.cpp
  ${_urdfdom}/src/urdf_sensor.cpp
  ${_urdfdom}/src/world.cpp
  ${SUPERDEX_CONTROL_CONSOLE_BRIDGE_SOURCE_DIR}/src/console.cpp
)
add_library(pinocchio::pinocchio ALIAS superdex_control_pinocchio)
target_include_directories(
  superdex_control_pinocchio SYSTEM
  PUBLIC
    "${_generated}"
    "${SUPERDEX_CONTROL_PINOCCHIO_SOURCE_DIR}/include"
    "${SUPERDEX_CONTROL_URDFDOM_HEADERS_SOURCE_DIR}/include"
  PRIVATE "${_urdfdom}/include" "${SUPERDEX_CONTROL_CONSOLE_BRIDGE_SOURCE_DIR}/include"
)
target_compile_definitions(
  superdex_control_pinocchio
  PUBLIC
    PINOCCHIO_WITH_URDFDOM
    PINOCCHIO_URDFDOM_TYPEDEF_SHARED_PTR
    PINOCCHIO_URDFDOM_USE_STD_SHARED_PTR
    # Boost 1.77 derives boost::hash from std::unary_function, which newer libc++ removes.
    BOOST_NO_CXX98_FUNCTION_BASE=1
    # Boost 1.77's Asio, which Pinocchio's serialization includes, detects std::invoke_result only
    # on MSVC and otherwise uses std::result_of, which libc++ removes in C++20 (Xcode 26).
    BOOST_ASIO_HAS_STD_INVOKE_RESULT=1
  PRIVATE URDFDOM_STATIC CONSOLE_BRIDGE_STATIC_DEFINE
)
if(MSVC)
  # Pinocchio includes windows.h, and Boost's headers would ask the linker for compiled Boost
  # libraries this build does not need.
  target_compile_definitions(superdex_control_pinocchio PUBLIC NOMINMAX BOOST_ALL_NO_LIB)
endif()
target_link_libraries(
  superdex_control_pinocchio PUBLIC Eigen3::Eigen Boost::headers PRIVATE tinyxml2
)
set_target_properties(
  superdex_control_pinocchio
  PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON
)
# The parser builds the models superdex_control uses, so it shares the library's options.
target_compile_options(superdex_control_pinocchio PUBLIC ${SUPERDEX_CONTROL_MOCHI_OPTIONS})
mochi_set_hidden_symbol_visibility(superdex_control_pinocchio)
mochi_target_ignore_all_warnings(superdex_control_pinocchio)

unset(_generated)
unset(_config)
unset(_parts)
unset(major)
unset(minor)
unset(patch)
unset(prefix)
unset(_urdfdom)
unset(_pinocchio_version)
