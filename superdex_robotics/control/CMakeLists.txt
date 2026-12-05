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

cmake_minimum_required(VERSION 3.16)
project(superdex_control LANGUAGES C CXX)

find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)
find_package(nlohmann_json REQUIRED)

# OSQP is compiled from its sources with a fixed file list, configuration header and flags, with
# hidden symbols, and embedded in this library. Its own CMake is not used because it regenerates
# osqp_configure.h inside the source tree.
set(SUPERDEX_CONTROL_OSQP_SOURCE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../libraries/avatar/ThirdParty/osqp"
    CACHE PATH "OSQP source directory")
if(DEFINED ENV{SUPERDEX_CONTROL_OSQP_SOURCE_DIR})
  set(SUPERDEX_CONTROL_OSQP_SOURCE_DIR "$ENV{SUPERDEX_CONTROL_OSQP_SOURCE_DIR}")
endif()
set(OSQP_DIR "${SUPERDEX_CONTROL_OSQP_SOURCE_DIR}")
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
  ${OSQP_DIR}/lin_sys/direct/qdldl/qdldl_sources/src/qdldl.c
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
    ${OSQP_DIR}/lin_sys/direct/qdldl/qdldl_sources/include
    ${OSQP_DIR}/lin_sys/direct/pardiso
)
target_compile_definitions(
  superdex_control_osqp
  PUBLIC OSQP_DISABLE_CTRLC OSQP_DISABLE_PROFILING
  PRIVATE OSQP_VERSION="0.0.0" ENABLE_MKL_PARDISO=0
)
set_target_properties(
  superdex_control_osqp
  PROPERTIES C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON
)

# Ruckig is built from its sources, not taken from the ROS package, so simulation and hardware run
# the same trajectory generator.
set(SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../third-party/ruckig/ruckig"
    CACHE PATH "Ruckig source directory")
if(DEFINED ENV{SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR})
  set(SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR "$ENV{SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR}")
endif()
file(GLOB SUPERDEX_CONTROL_RUCKIG_SOURCES "${SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR}/src/ruckig/*.cpp")
add_library(superdex_control_ruckig OBJECT ${SUPERDEX_CONTROL_RUCKIG_SOURCES})
target_include_directories(superdex_control_ruckig PUBLIC ${SUPERDEX_CONTROL_RUCKIG_SOURCE_DIR}/include)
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
  src/ik_reference.cpp
  src/jerk_diff_ik.cpp
  src/joint_qp.cpp
  src/joint_space_controller.cpp
  src/joint_trajectory_filter.cpp
  src/osc_qp_controller.cpp
  src/pose_trajectory_filter.cpp
  src/qp_capture.cpp
  src/robot_model.cpp
  src/robot_types.cpp
  src/ruckig_planner.cpp
  src/shared_reference.cpp
  src/shared_reference_ik.cpp
  src/status.cpp
  src/trajectory_id.cpp
)
add_library(superdex::control ALIAS superdex_control)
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

add_executable(superdex_qp_replay tools/qp_replay.cpp)
set_target_properties(superdex_qp_replay PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_link_libraries(superdex_qp_replay PRIVATE superdex_control)

# Linux only (perf_event_open, glibc's malloc): replays a recorded run and times every update.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(superdex_collision_bench tools/collision_bench.cpp)
  set_target_properties(superdex_collision_bench PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_link_libraries(superdex_collision_bench PRIVATE superdex_control)
endif()

option(SUPERDEX_CONTROL_BUILD_TESTS "Build the unit tests" OFF)
if(SUPERDEX_CONTROL_BUILD_TESTS)
  find_package(GTest REQUIRED)
  file(GLOB SUPERDEX_CONTROL_TEST_SOURCES CONFIGURE_DEPENDS test/*.cpp)
  add_executable(superdex_control_test ${SUPERDEX_CONTROL_TEST_SOURCES})
  set_target_properties(superdex_control_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_link_libraries(superdex_control_test PRIVATE superdex_control GTest::gtest_main)
  # The OSQP cross-checks call the embedded OSQP directly.
  target_include_directories(superdex_control_test PRIVATE ${OSQP_DIR}/include)
  target_compile_definitions(superdex_control_test PRIVATE OSQP_DISABLE_CTRLC OSQP_DISABLE_PROFILING)
  enable_testing()
  add_test(NAME superdex_control_test COMMAND superdex_control_test)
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
