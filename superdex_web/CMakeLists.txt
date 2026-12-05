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

# SuperDex scenes in web pages (see README.md): the scenes, their benchmark and their tests.

#-----------------------------------------------------------------------------
# Scenes without rendering, and the Mochi context they share
#-----------------------------------------------------------------------------

add_library(superdex_web_scenes STATIC
    src/hand_motion.cpp
    src/proxy_hands.cpp
    src/tuner_scene.cpp
)
target_include_directories(superdex_web_scenes PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(superdex_web_scenes
    PUBLIC
        mochi_physics
        superdex_asset_tuner_static
        superdex_robotics
)
target_compile_definitions(superdex_web_scenes PRIVATE MOCHI_USE_REFLECTION=1)
mochi_set_compiler_options(superdex_web_scenes)
mochi_set_output_directories(superdex_web_scenes)

#-----------------------------------------------------------------------------
# The examples' scenes, without rendering
#-----------------------------------------------------------------------------

add_library(superdex_web_examples STATIC examples/proxy_hands/hand_scenes.cpp)
target_include_directories(superdex_web_examples PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/examples/proxy_hands")
target_link_libraries(superdex_web_examples PUBLIC superdex_web_scenes)
target_compile_definitions(superdex_web_examples PRIVATE MOCHI_USE_REFLECTION=1)
mochi_set_compiler_options(superdex_web_examples)
mochi_set_output_directories(superdex_web_examples)

#-----------------------------------------------------------------------------
# Tests: natively, and in WebAssembly builds under node
#-----------------------------------------------------------------------------

if (MOCHI_BUILD_TESTS)
    set(MOCHI_TEST_ASSETS_DIR "${PROJECT_SOURCE_DIR}/assets")
    mochi_add_test_executable(superdex_web_test "${CMAKE_CURRENT_SOURCE_DIR}/test")
    target_link_libraries(superdex_web_test PRIVATE superdex_web_examples superdex_web_scenes picojson)
    # The test site's scene settings and posters.
    set_property(TEST superdex_web_test APPEND PROPERTY
        ENVIRONMENT "SUPERDEX_WEB_SITE=${CMAKE_CURRENT_SOURCE_DIR}")
endif ()

#-----------------------------------------------------------------------------
# scene_bench: steps a tuner file or prefab without rendering and reports its speed
#-----------------------------------------------------------------------------

add_executable(scene_bench src/scene_bench.cpp)
target_link_libraries(scene_bench PRIVATE superdex_web_scenes)
mochi_set_compiler_options(scene_bench)
mochi_set_output_directories(scene_bench)
mochi_set_node_program(scene_bench)
