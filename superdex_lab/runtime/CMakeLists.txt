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

#-----------------------------------------------------------------------------
# Libraries
#-----------------------------------------------------------------------------

# The portable core: policies, math and sensors. It depends on no robotics, recorder or task code.
superdex_lab_add_library(superdex_lab_core
    src/policy/mlp_policy.cpp
    src/pose_features.cpp
)
target_include_directories(superdex_lab_core PUBLIC include PRIVATE src)
target_link_libraries(superdex_lab_core PUBLIC mochi_core mochi_physics)

# The env built from Studio scene, task and lab files, its restores of recorded frames, the kind
# registry and the collector.
superdex_lab_add_library(superdex_lab_runtime
    src/action_manager.cpp
    src/actions/action_slice.cpp
    src/clip_recording.cpp
    src/collector.cpp
    src/component.cpp
    src/component_runner.cpp
    src/composed_lab.cpp
    src/dr/apply.cpp
    src/dr/fields.cpp
    src/dr/inertia.cpp
    src/engine_settings.cpp
    src/feature_reading.cpp
    src/feature_terms.cpp
    src/finite_state.cpp
    src/lab_kinds.cpp
    src/log_repeats.cpp
    src/official_names.cpp
    src/params.cpp
    src/policy_check.cpp
    src/reset_sampler.cpp
    src/robot_control.cpp
    src/robot_setup.cpp
    src/robots.cpp
    src/run_config.cpp
    src/scripted_policy.cpp
    src/shared_arm_ik.cpp
    src/task_env.cpp
    src/task_env_actions.cpp
    src/task_env_components.cpp
    src/task_env_config.cpp
    src/task_env_features.cpp
    src/task_env_reset.cpp
    src/task_env_targets.cpp
    src/task_env_terms.cpp
    src/task_features.cpp
    src/terminations.cpp
    src/terms.cpp
)
target_include_directories(superdex_lab_runtime PUBLIC include PRIVATE src)
target_link_libraries(superdex_lab_runtime
    PUBLIC superdex_lab_core superdex_lab_controllers superdex_robotics
    PRIVATE superdex_control superdex_recorder_banks superdex_profiler_scope xxhash
)

# superdex_eval's flags, run and rows, and the DR-values loading the policy tools share.
superdex_lab_add_library(superdex_lab_eval
    src/eval_runner.cpp
    src/util/flags.cpp
)
target_include_directories(superdex_lab_eval PUBLIC include PRIVATE src)
target_link_libraries(superdex_lab_eval PUBLIC superdex_lab_runtime)

# The kinds every Lab binary registers (RegisterStandardKinds): the core kinds, the task families'
# kinds and the lab controllers.
superdex_lab_add_library(superdex_lab_standard_kinds src/standard_kinds.cpp)
target_include_directories(superdex_lab_standard_kinds PUBLIC include)
target_link_libraries(superdex_lab_standard_kinds
    PUBLIC superdex_lab_runtime
    PRIVATE
        picojson
        superdex_lab_cube2x2
        superdex_lab_dexhand
        superdex_lab_lift
        superdex_lab_locomotion
        superdex_lab_pose
        superdex_lab_reach
        superdex_lab_reorient
)

#-----------------------------------------------------------------------------
# Allocator
#-----------------------------------------------------------------------------

# mimalloc's operator new and delete for the apps, which allocate on many simulation threads at
# once, as in the Buck build: src/mimalloc_new_delete.cpp over a static mimalloc 3.2.8.
# Executables only, never a library or the Python module, so a process has one allocator for C++
# objects. Off in Windows shared builds: there each DLL keeps the C runtime's operator new, and the
# executable's delete would free a DLL's objects.
option(SUPERDEX_LAB_USE_MIMALLOC "Link mimalloc's operator new and delete into the Lab apps" ON)
if (SUPERDEX_LAB_USE_MIMALLOC AND NOT (WIN32 AND MOCHI_BUILD_SHARED))
    include(FetchContent)
    FetchContent_Declare(
        superdex_lab_mimalloc
        URL https://github.com/microsoft/mimalloc/archive/v3.2.8.tar.gz
        URL_HASH SHA256=68163666575518c213a6593850099adce3863b340ca2751103dbd1f253664e05
    )
    # The static library only: malloc and free stay the C runtime's.
    set(MI_OVERRIDE OFF)
    set(MI_BUILD_SHARED OFF)
    set(MI_BUILD_OBJECT OFF)
    set(MI_BUILD_TESTS OFF)
    FetchContent_MakeAvailable(superdex_lab_mimalloc)

    # An object library, so its operator new and delete are linked whether or not anything
    # references them first.
    add_library(superdex_lab_allocator OBJECT src/mimalloc_new_delete.cpp)
    superdex_lab_set_options(superdex_lab_allocator)
    target_compile_definitions(superdex_lab_allocator PUBLIC SUPERDEX_LAB_USE_MIMALLOC=1)
    target_link_libraries(superdex_lab_allocator PUBLIC mimalloc-static)
endif ()

#-----------------------------------------------------------------------------
# Apps
#-----------------------------------------------------------------------------

function(superdex_lab_add_app target)
    add_executable(${target} apps/${target}.cpp)
    superdex_lab_set_options(${target})
    mochi_set_long_path_aware(${target})
    target_include_directories(${target} PRIVATE src)
    target_link_libraries(${target} PRIVATE superdex_lab_eval superdex_lab_standard_kinds ${ARGN})
    if (TARGET superdex_lab_allocator)
        target_link_libraries(${target} PRIVATE superdex_lab_allocator)
    endif ()
endfunction()

# Scores a policy file's episodes through the collector and writes a row per episode.
superdex_lab_add_app(superdex_eval)
# Collects and steps a lab file's envs and dumps frame-bank frames, without Python.
superdex_lab_add_app(superdex_lab_cli superdex_recorder)
# Records a policy file's episodes as superdex_recorder episodes.
superdex_lab_add_app(superdex_record_episodes superdex_recorder)
# Records a policy's episodes of a lab in ClipRecording's format, with per-episode results.
superdex_lab_add_app(superdex_clip superdex_recorder)

#-----------------------------------------------------------------------------
# Python module
#-----------------------------------------------------------------------------

if (MOCHI_USE_PYBIND)
    add_subdirectory(pybind)
endif ()

# The Python tools of the superdex.lab package, which the superdex-lab wheel installs into
# site-packages (scikit-build-core's platlib): writing .superdex_policy files from trained weights
# (superdex.lab.artifacts) and near-limit goal pools (superdex.lab.tools).
if (DEFINED SKBUILD_PLATLIB_DIR)
    set(_superdex_lab_package "${SKBUILD_PLATLIB_DIR}/superdex/lab")
    install(FILES tools/export_mlp.py
        DESTINATION "${_superdex_lab_package}/artifacts"
        COMPONENT superdex_lab_py
    )
    install(FILES tools/near_limit_goals.py
        DESTINATION "${_superdex_lab_package}/tools"
        COMPONENT superdex_lab_py
    )
endif ()

#-----------------------------------------------------------------------------
# Tests
#-----------------------------------------------------------------------------

# One executable for the runtime's, the controllers' and the task families' tests of public behavior
# on public assets; the tests under test/internal/ directories are not built.
if (MOCHI_BUILD_TESTS)
    add_executable(superdex_lab_test
        test/action_filters_test.cpp
        test/action_slice_test.cpp
        test/bank_encoder_offsets_test.cpp
        test/collector_batched_test.cpp
        test/collector_env_test.cpp
        test/component_test.cpp
        test/controller_model_cache_test.cpp
        test/domain_randomization_apply_test.cpp
        test/engine_settings_test.cpp
        test/fake_batched_policy.cpp
        test/finite_state_test.cpp
        test/kind_names_test.cpp
        test/lab_kinds_test.cpp
        test/log_repeats_test.cpp
        test/mlp_policy_test.cpp
        test/official_names_test.cpp
        test/params_test.cpp
        test/pose_test.cpp
        test/prefab_dr_test.cpp
        test/prefab_selection_test.cpp
        test/register_standard_kinds_test.cpp
        test/release_labs_test.cpp
        test/reset_sampler_test.cpp
        test/rotation_6d_test.cpp
        test/task_env_config_test.cpp
        test/task_features_test.cpp
        test/task_files_test.cpp
        test/tcp_pose_increment_test.cpp
        test/terminations_test.cpp
        test/terms_test.cpp
        ../controllers/test/inverse_dynamics_joint_actuator_test.cpp
        ../controllers/test/joint_actuator_test.cpp
        ../controllers/test/lab_joint_pd_test.cpp
        ../tasks/cube_planner/test/cube_goal_track_test.cpp
        ../tasks/cube_planner/test/cube_planner_test.cpp
        ../tasks/dexhand/test/dexhand_dexpbt_test.cpp
        ../tasks/lift/test/position_command_test.cpp
        ../tasks/locomotion/test/com_offset_test.cpp
        ../tasks/locomotion/test/feet_test.cpp
        ../tasks/locomotion/test/g1_stand_test.cpp
        ../tasks/locomotion/test/push_robot_test.cpp
        ../tasks/locomotion/test/self_contact_test.cpp
        ../tasks/locomotion/test/twist_command_test.cpp
        ../tasks/pose/test/pose_command_test.cpp
        ../tasks/pose/test/pose_terms_test.cpp
        ../tasks/pose/test/pose_trajectory_test.cpp
    )
    superdex_lab_set_options(superdex_lab_test)
    mochi_set_long_path_aware(superdex_lab_test)
    target_include_directories(superdex_lab_test PRIVATE
        src test ../tasks/locomotion/src ../tasks/pose/src
    )
    target_link_libraries(superdex_lab_test PRIVATE
        superdex_lab_eval
        superdex_lab_standard_kinds
        superdex_lab_cube_planner
        superdex_lab_dexhand
        superdex_lab_lift
        superdex_lab_locomotion
        superdex_lab_pose
        superdex_lab_reach
        superdex_lab_reorient
        superdex_control
        superdex_recorder
        gtest_main
    )
    add_test(
        NAME superdex_lab_test
        COMMAND superdex_lab_test
        WORKING_DIRECTORY "$<TARGET_FILE_DIR:superdex_lab_test>"
    )
    # The SuperDex assets, as for the robotics tests.
    set_tests_properties(superdex_lab_test PROPERTIES
        ENVIRONMENT "MOCHI_ASSETS_PATH=${PROJECT_SOURCE_DIR}/assets/")

    if (TARGET superdex_lab_py AND TARGET Python::Interpreter)
        add_executable(superdex_lab_kinds_probe test/kinds_probe.cpp)
        superdex_lab_set_options(superdex_lab_kinds_probe)
        target_link_libraries(superdex_lab_kinds_probe PRIVATE superdex_lab_standard_kinds)
        add_test(
            NAME superdex_lab_registration_clients_test
            COMMAND ${CMAKE_COMMAND} -E env
                --modify "PYTHONPATH=path_list_prepend:$<TARGET_FILE_DIR:superdex_lab_py>"
                "SUPERDEX_CLIP=$<TARGET_FILE:superdex_clip>"
                "SUPERDEX_EVAL=$<TARGET_FILE:superdex_eval>"
                "SUPERDEX_LAB_CLI=$<TARGET_FILE:superdex_lab_cli>"
                "SUPERDEX_RECORD_EPISODES=$<TARGET_FILE:superdex_record_episodes>"
                "SUPERDEX_REGISTRATION_PROBE=$<TARGET_FILE:superdex_lab_kinds_probe>"
                "$<TARGET_FILE:Python::Interpreter>"
                "${CMAKE_CURRENT_SOURCE_DIR}/test/python/test_registration_clients.py"
        )
    endif ()

    if (TARGET superdex_lab_allocator)
        add_executable(superdex_lab_allocator_test test/mimalloc_new_delete_test.cpp)
        superdex_lab_set_options(superdex_lab_allocator_test)
        target_link_libraries(superdex_lab_allocator_test PRIVATE superdex_lab_allocator gtest_main)
        add_test(NAME superdex_lab_allocator_test COMMAND superdex_lab_allocator_test)
    endif ()
endif ()
