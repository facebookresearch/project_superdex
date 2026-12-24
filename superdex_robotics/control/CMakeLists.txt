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

# Built on its own (as colcon builds it for ROS 2), the library uses the Eigen, Pinocchio and
# nlohmann-json installed on the system and installs itself. Inside the SuperDex build, Pinocchio
# and its URDF parser are pinned releases built here (cmake/third_party.cmake), and the library is
# compiled like the Mochi libraries that include its headers. Both builds compile the OSQP and
# Ruckig embedded in third_party/.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.16)
  project(superdex_control LANGUAGES C CXX)
  set(SUPERDEX_CONTROL_STANDALONE ON)
else()
  set(SUPERDEX_CONTROL_STANDALONE OFF)
endif()

# The embedded OSQP and Ruckig sources; another copy can be named here or in the environment.
include("${CMAKE_CURRENT_LIST_DIR}/cmake/paths.fb.cmake" OPTIONAL)
set(SUPERDEX_CONTROL_OSQP_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/third_party/osqp"
    CACHE PATH "OSQP 0.6.2 source, with QDLDL 0.1.5 in lin_sys/direct/qdldl/qdldl_sources"
)
# Ruckig is built from its sources, not taken from the ROS package, so simulation and hardware run
# the same trajectory generator.
set(SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/third_party/ruckig"
    CACHE PATH "Ruckig 0.19.4 source"
)
foreach(name IN ITEMS OSQP RUCKIG)
  if(DEFINED ENV{SUPERDEX_CONTROL_${name}_SOURCE_DIR})
    set(SUPERDEX_CONTROL_${name}_SOURCE_DIR "$ENV{SUPERDEX_CONTROL_${name}_SOURCE_DIR}")
  endif()
endforeach()
if(NOT EXISTS "${SUPERDEX_CONTROL_OSQP_SOURCE_DIR}/src/osqp.c")
  message(FATAL_ERROR "[superdex_control] No OSQP in '${SUPERDEX_CONTROL_OSQP_SOURCE_DIR}'.")
endif()
if(NOT EXISTS "${SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR}/include/ruckig/ruckig.hpp")
  message(FATAL_ERROR "[superdex_control] No Ruckig in '${SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR}'.")
endif()

if(SUPERDEX_CONTROL_STANDALONE)
  find_package(Eigen3 REQUIRED)
  find_package(pinocchio REQUIRED)
  find_package(nlohmann_json REQUIRED)
endif()
include("${CMAKE_CURRENT_LIST_DIR}/cmake/third_party.cmake")

# OSQP is compiled from an explicit file list with hidden symbols and embedded in this library. Its
# own CMake is not used because it generates its configuration headers inside the source tree; the
# embedded copy carries them (osqp_configure.h, version.h, qdldl_types.h).
set(OSQP_DIR "${SUPERDEX_CONTROL_OSQP_SOURCE_DIR}")
set(QDLDL_DIR "${OSQP_DIR}/lin_sys/direct/qdldl/qdldl_sources")
add_library(
  superdex_control_osqp OBJECT
  ${OSQP_DIR}/lin_sys/direct/pardiso/pardiso_interface.c
  ${OSQP_DIR}/lin_sys/direct/pardiso/pardiso_loader.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/SuiteSparse_config.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_1.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_2.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_aat.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_control.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_defaults.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_info.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_order.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_post_tree.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_postorder.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_preprocess.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/amd/src/amd_valid.c
  ${OSQP_DIR}/lin_sys/direct/qdldl/qdldl_interface.c
  ${QDLDL_DIR}/src/qdldl.c
  ${OSQP_DIR}/lin_sys/lib_handler.c
  ${OSQP_DIR}/src/auxil.c
  ${OSQP_DIR}/src/cs.c
  ${OSQP_DIR}/src/ctrlc.c
  ${OSQP_DIR}/src/error.c
  ${OSQP_DIR}/src/kkt.c
  ${OSQP_DIR}/src/lin_alg.c
  ${OSQP_DIR}/src/lin_sys.c
  ${OSQP_DIR}/src/osqp.c
  ${OSQP_DIR}/src/polish.c
  ${OSQP_DIR}/src/proj.c
  ${OSQP_DIR}/src/scaling.c
  ${OSQP_DIR}/src/util.c
)
target_include_directories(
  superdex_control_osqp
  PUBLIC ${OSQP_DIR}/include
  PRIVATE
    ${OSQP_DIR}/lin_sys
    ${OSQP_DIR}/lin_sys/direct/qdldl
    ${OSQP_DIR}/lin_sys/direct/qdldl/amd/include
    ${QDLDL_DIR}/include
    ${OSQP_DIR}/lin_sys/direct/pardiso
)
target_compile_definitions(
  superdex_control_osqp
  PUBLIC OSQP_DISABLE_CTRLC OSQP_DISABLE_PROFILING
  PRIVATE OSQP_VERSION="0.0.0"
)
set_target_properties(
  superdex_control_osqp
  PROPERTIES C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON
)
# The embedded copy renames the MKL Pardiso thread-count function but its declaration in
# lin_sys/direct/pardiso/pardiso_interface.c keeps the old name, so the one call is implicitly
# declared, which newer compilers reject. The call is never reached: this library uses QDLDL.
target_compile_options(
  superdex_control_osqp PRIVATE $<$<NOT:$<C_COMPILER_ID:MSVC>>:-Wno-implicit-function-declaration>
)

# Ruckig's Community Version, without the Pro cloud client (it needs a network service).
file(GLOB SUPERDEX_CONTROL_RUCKIG_SOURCES "${SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR}/src/ruckig/*.cpp")
list(FILTER SUPERDEX_CONTROL_RUCKIG_SOURCES EXCLUDE REGEX "/cloud_client\\.cpp$")
add_library(superdex_control_ruckig OBJECT ${SUPERDEX_CONTROL_RUCKIG_SOURCES})
target_include_directories(superdex_control_ruckig PUBLIC ${SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR}/include)
if(MSVC)
  # Ruckig uses M_PI.
  target_compile_definitions(superdex_control_ruckig PUBLIC _USE_MATH_DEFINES)
endif()
set_target_properties(
  superdex_control_ruckig
  PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON
)

add_library(
  superdex_control STATIC
  $<TARGET_OBJECTS:superdex_control_ruckig>
  $<TARGET_OBJECTS:superdex_control_osqp>
  src/acceleration_qp.cpp
  src/collision_geometry.cpp
  src/collision_pairs.cpp
  src/controller_base.cpp
  src/controller_log.cpp
  src/controller_qp.cpp
  src/controller_setup.cpp
  src/controller_spec.cpp
  src/dense_qp.cpp
  src/diff_ik.cpp
  src/golden_collision.cpp
  src/ik_reference.cpp
  src/jerk_diff_ik.cpp
  src/joint_qp.cpp
  src/joint_space_controller.cpp
  src/joint_trajectory_filter.cpp
  src/osc_qp_controller.cpp
  src/pose_trajectory_filter.cpp
  src/qp_capture.cpp
  src/robot_description.cpp
  src/robot_model.cpp
  src/robot_types.cpp
  src/ruckig_planner.cpp
  src/shared_reference.cpp
  src/shared_reference_ik.cpp
  src/status.cpp
  src/trajectory_id.cpp
)
add_library(superdex::control ALIAS superdex_control)
# Adds this build's extension controllers (see src/extension_controllers.h), if it has any.
include("${CMAKE_CURRENT_LIST_DIR}/internal/extension_controllers.cmake" OPTIONAL)
# Linux only (POSIX shared memory).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(superdex_control PRIVATE src/shared_memory_region.cpp)
endif()

set_target_properties(
  superdex_control
  PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    EXPORT_NAME control
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(
  superdex_control
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(
  superdex_control
  PUBLIC Eigen3::Eigen pinocchio::pinocchio ${CMAKE_DL_LIBS}
  PRIVATE
    $<BUILD_INTERFACE:superdex_control_osqp>
    $<BUILD_INTERFACE:superdex_control_ruckig>
    $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>
)

if(SUPERDEX_CONTROL_STANDALONE)
  option(SUPERDEX_CONTROL_BUILD_TESTS "Build the unit tests" OFF)
  if(SUPERDEX_CONTROL_BUILD_TESTS)
    find_package(GTest REQUIRED)
    enable_testing()
  endif()
  set(SUPERDEX_CONTROL_GTEST_MAIN GTest::gtest_main)
else()
  # superdex_robotics compiles these headers and shares their Eigen and Pinocchio types, so they
  # take the ISA, floating-point and struct-packing options Mochi's libraries pass on (Eigen's
  # alignment follows the ISA). Hidden symbols keep this copy of Pinocchio and the solvers out of
  # the superdex_robotics ABI.
  target_compile_options(superdex_control PUBLIC ${SUPERDEX_CONTROL_MOCHI_OPTIONS})
  mochi_set_hidden_symbol_visibility(superdex_control)
  mochi_set_hidden_symbol_visibility(superdex_control_ruckig)
  mochi_target_ignore_all_warnings(superdex_control_osqp)
  mochi_target_ignore_all_warnings(superdex_control_ruckig)
  set(SUPERDEX_CONTROL_BUILD_TESTS "${MOCHI_BUILD_TESTS}")
  set(SUPERDEX_CONTROL_GTEST_MAIN gtest_main)
endif()
if(SUPERDEX_CONTROL_BUILD_TESTS)
  file(GLOB SUPERDEX_CONTROL_TEST_SOURCES CONFIGURE_DEPENDS test/*.cpp)
  add_executable(superdex_control_test ${SUPERDEX_CONTROL_TEST_SOURCES})
  set_target_properties(superdex_control_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_link_libraries(superdex_control_test PRIVATE superdex_control ${SUPERDEX_CONTROL_GTEST_MAIN})
  # The OSQP cross-checks call the embedded OSQP directly.
  target_include_directories(superdex_control_test PRIVATE ${OSQP_DIR}/include)
  target_compile_definitions(superdex_control_test PRIVATE OSQP_DISABLE_CTRLC OSQP_DISABLE_PROFILING)
  add_test(NAME superdex_control_test COMMAND superdex_control_test)
  if(NOT SUPERDEX_CONTROL_STANDALONE)
    mochi_set_output_directories(superdex_control_test)
  endif()
endif()

# The tools and the installed package are for the standalone build.
if(NOT SUPERDEX_CONTROL_STANDALONE)
  return()
endif()

add_executable(superdex_qp_replay tools/qp_replay.cpp)
set_target_properties(superdex_qp_replay PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_link_libraries(superdex_qp_replay PRIVATE superdex_control)

# Linux only (perf_event_open, glibc's malloc): replays a recorded run and times every update.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(superdex_collision_bench tools/collision_bench.cpp)
  set_target_properties(superdex_collision_bench PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_link_libraries(superdex_collision_bench PRIVATE superdex_control)
endif()

include(GNUInstallDirs)
install(
  TARGETS superdex_control
  EXPORT superdex_control_targets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(TARGETS superdex_qp_replay RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(
  EXPORT superdex_control_targets
  FILE superdex_controlTargets.cmake
  NAMESPACE superdex::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/superdex_control
)
install(FILES cmake/superdex_controlConfig.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/superdex_control)
