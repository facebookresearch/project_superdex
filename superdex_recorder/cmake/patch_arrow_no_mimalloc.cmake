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

# Builds Arrow without its mimalloc allocator, which the Rerun SDK turns on. Arrow would otherwise
# bundle a static mimalloc into everything that links the recorder, and a binary that links its
# own mimalloc (SuperDex Lab's apps) would carry two with the same symbols. Arrow then allocates
# with the system allocator.
set(options "${ARROW_SOURCE_DIR}/cpp/cmake_modules/DefineOptions.cmake")
file(READ "${options}" contents)
set(anchor [=[define_option(ARROW_MIMALLOC "Build the Arrow mimalloc-based allocator" OFF)]=])
set(patched "${anchor}\n  set(ARROW_MIMALLOC OFF CACHE BOOL \"\" FORCE)")

string(FIND "${contents}" "${patched}" patched_position)
if(NOT patched_position EQUAL -1)
    return()
endif()

string(FIND "${contents}" "${anchor}" anchor_position)
if(anchor_position EQUAL -1)
    message(FATAL_ERROR "Arrow's mimalloc option has changed; update the mimalloc patch.")
endif()

string(REPLACE "${anchor}" "${patched}" contents "${contents}")
file(WRITE "${options}" "${contents}")
