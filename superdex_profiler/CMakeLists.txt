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

# superdex_profiler/scope.h: profiler scopes, header-only. The profiler is not open source, so
# CMake builds leave the scopes out (Buck builds keep them).
add_library(superdex_profiler_scope INTERFACE)
target_include_directories(superdex_profiler_scope INTERFACE include)
target_compile_definitions(superdex_profiler_scope INTERFACE SUPERDEX_PROFILER_DISABLE_SCOPES)
