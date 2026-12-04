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

# Builds Arrow's Debug configuration at Arrow's release warning level. Arrow 18 defaults a Debug
# build to BUILD_WARNING_LEVEL=CHECKIN, which turns warnings into errors, and Clang 20 and newer
# warn about the literal operators in Arrow's vendored date.h (-Wdeprecated-literal-operator), so a
# Debug build of the recorder fails. The Rerun SDK gives no way to pass Arrow options.
set(setup_cxx_flags "${ARROW_SOURCE_DIR}/cpp/cmake_modules/SetupCxxFlags.cmake")
file(READ "${setup_cxx_flags}" contents)
set(original [=[    set(BUILD_WARNING_LEVEL CHECKIN)]=])
set(patched [=[    set(BUILD_WARNING_LEVEL PRODUCTION)]=])

string(FIND "${contents}" "${original}" original_position)
if(original_position EQUAL -1)
    string(FIND "${contents}" "${patched}" patched_position)
    if(NOT patched_position EQUAL -1)
        return()
    endif()
    message(FATAL_ERROR "Arrow's default warning level has changed; update the warning level patch.")
endif()

string(REPLACE "${original}" "${patched}" contents "${contents}")
file(WRITE "${setup_cxx_flags}" "${contents}")
