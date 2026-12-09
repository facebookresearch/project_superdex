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

# Replay bundles (see README.md): their format, reading and sampling, for the browser runtime too.

add_library(superdex_replay_bundle STATIC bundle.cpp)
target_include_directories(superdex_replay_bundle
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(superdex_replay_bundle PUBLIC mochi_core PRIVATE picojson)
target_compile_definitions(superdex_replay_bundle PRIVATE MOCHI_USE_REFLECTION=1)
mochi_set_compiler_options(superdex_replay_bundle)
mochi_set_output_directories(superdex_replay_bundle)

if (MOCHI_BUILD_TESTS)
    add_executable(superdex_replay_bundle_test test/bundle_test.cpp test/main.cpp)
    target_link_libraries(superdex_replay_bundle_test PRIVATE superdex_replay_bundle gtest)
    mochi_set_compiler_options(superdex_replay_bundle_test)
    mochi_set_output_directories(superdex_replay_bundle_test)
    mochi_set_node_program(superdex_replay_bundle_test)
    add_test(NAME superdex_replay_bundle_test COMMAND superdex_replay_bundle_test)
endif ()
