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

# Replay bundles (see README.md): their format, reading and sampling, for the browser runtime too, and
# the exporter that writes them from recorded episodes, natively where the recorder is built.

add_library(superdex_replay_bundle STATIC bundle.cpp scene_table.cpp)
target_include_directories(superdex_replay_bundle
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(superdex_replay_bundle PUBLIC mochi_core PRIVATE picojson)
target_compile_definitions(superdex_replay_bundle PRIVATE MOCHI_USE_REFLECTION=1)
mochi_set_compiler_options(superdex_replay_bundle)
mochi_set_output_directories(superdex_replay_bundle)

if (TARGET superdex_recorder_reader)
    add_library(superdex_replay_exporter STATIC exporter.cpp)
    target_include_directories(superdex_replay_exporter
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(superdex_replay_exporter
        PUBLIC superdex_replay_bundle
        PRIVATE superdex_recorder_reader xxhash picojson
    )
    target_compile_definitions(superdex_replay_exporter PRIVATE MOCHI_USE_REFLECTION=1)
    mochi_set_compiler_options(superdex_replay_exporter)
    mochi_set_output_directories(superdex_replay_exporter)

    add_executable(superdex_replay_export export_main.cpp)
    target_link_libraries(superdex_replay_export PRIVATE superdex_replay_exporter)
    mochi_set_compiler_options(superdex_replay_export)
    mochi_set_output_directories(superdex_replay_export)
endif ()

if (MOCHI_BUILD_TESTS)
    add_executable(superdex_replay_bundle_test test/bundle_test.cpp test/main.cpp)
    target_link_libraries(superdex_replay_bundle_test PRIVATE superdex_replay_bundle gtest)
    mochi_set_compiler_options(superdex_replay_bundle_test)
    mochi_set_output_directories(superdex_replay_bundle_test)
    mochi_set_node_program(superdex_replay_bundle_test)
    add_test(NAME superdex_replay_bundle_test COMMAND superdex_replay_bundle_test)

    if (TARGET superdex_replay_exporter)
        add_executable(superdex_replay_exporter_test test/exporter_test.cpp test/main.cpp)
        # The test records its episodes with the recorder.
        target_link_libraries(superdex_replay_exporter_test
            PRIVATE superdex_replay_exporter superdex_recorder_core gtest
        )
        mochi_set_compiler_options(superdex_replay_exporter_test)
        mochi_set_output_directories(superdex_replay_exporter_test)
        add_test(NAME superdex_replay_exporter_test COMMAND superdex_replay_exporter_test)
    endif ()
endif ()
