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

# SuperDex scenes in web pages (see README.md). Natively this builds the scenes, their benchmark and
# their tests; WebAssembly builds (emcmake) also build the browser runtime.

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
# Replay bundles: recorded episodes for playback (replay/README.md)
#-----------------------------------------------------------------------------

add_subdirectory(replay)

#-----------------------------------------------------------------------------
# What scenes draw with and the lighting preset, for the browser runtime and native hosts
#-----------------------------------------------------------------------------

if (TARGET mochi_renderer)
    add_library(superdex_web_render STATIC
        src/lighting.cpp
        src/render_context.cpp
    )
    target_include_directories(superdex_web_render PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(superdex_web_render
        PUBLIC
            mochi_renderer
            picojson
            superdex_web_scenes
    )
    target_compile_definitions(superdex_web_render PRIVATE MOCHI_USE_REFLECTION=1)
    mochi_set_compiler_options(superdex_web_render)
    mochi_set_output_directories(superdex_web_render)
endif ()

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

if (NOT EMSCRIPTEN)
    return ()
endif ()

#-----------------------------------------------------------------------------
# WebAssembly
#-----------------------------------------------------------------------------

# The Emscripten release Meta's Buck build uses, and the oldest this build supports.
set(_superdex_web_emscripten_minimum 4.0.19)
if (EMSCRIPTEN_VERSION VERSION_LESS _superdex_web_emscripten_minimum)
    message(FATAL_ERROR "[SuperDex] superdex_web needs Emscripten ${_superdex_web_emscripten_minimum} or newer, "
        "not ${EMSCRIPTEN_VERSION}: emsdk install ${_superdex_web_emscripten_minimum}")
endif ()
unset(_superdex_web_emscripten_minimum)

# Links are fast by default: -O1 skips Binaryen's optimizer. `full` links with -O3 for pages others
# use: a .wasm 30% smaller (12% gzipped), with about the same physics speed in Chrome, for a link about
# three times as long. The flag comes last on the link line, after the build type's own -O flag, so it
# wins.
set(SUPERDEX_WEB_WASM_LINK "fast" CACHE STRING "WebAssembly link optimization: fast (-O1) or full (-O3)")
set_property(CACHE SUPERDEX_WEB_WASM_LINK PROPERTY STRINGS fast full)
if (SUPERDEX_WEB_WASM_LINK STREQUAL "fast")
    set(_superdex_web_link_opt -O1)
elseif (SUPERDEX_WEB_WASM_LINK STREQUAL "full")
    set(_superdex_web_link_opt -O3)
else ()
    message(FATAL_ERROR "[SuperDex] SUPERDEX_WEB_WASM_LINK must be fast or full, not ${SUPERDEX_WEB_WASM_LINK}.")
endif ()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/web_link_flags.cmake")

# The same benchmark, linked as the browser runtime is, for node 22: node scene_bench_node.js <file>
# [duration in s].
add_executable(scene_bench_node src/scene_bench.cpp)
target_link_libraries(scene_bench_node PRIVATE superdex_web_scenes)
target_link_options(scene_bench_node PRIVATE
    ${SUPERDEX_WEB_LINKER_FLAGS} ${SUPERDEX_WEB_NODE_LINKER_FLAGS} ${_superdex_web_link_opt})
mochi_set_output_directories(scene_bench_node)

# The browser runtime: a createSuperDexViewer module factory and its .wasm, for a page's main thread
# or a worker.
add_executable(superdex_viewer
    examples/built_in_scenes.cpp
    src/tuner_view.cpp
    src/viewer.cpp
    src/viewer_main.cpp
)
target_include_directories(superdex_viewer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/examples"
    "${CMAKE_CURRENT_SOURCE_DIR}/examples/proxy_hands"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(superdex_viewer PRIVATE superdex_web_examples superdex_web_render superdex_web_scenes)
target_link_options(superdex_viewer PRIVATE
    ${SUPERDEX_WEB_LINKER_FLAGS} ${SUPERDEX_WEB_VIEWER_LINKER_FLAGS} ${_superdex_web_link_opt})
mochi_set_output_directories(superdex_viewer)

unset(_superdex_web_link_opt)
