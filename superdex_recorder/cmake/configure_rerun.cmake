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

if(_superdex_original_rerun_project_include)
    include("${_superdex_original_rerun_project_include}")
endif()

function(_superdex_add_arrow_patch name script)
    ExternalProject_Add_Step(arrow_cpp ${name}
        COMMAND "${CMAKE_COMMAND}" "-DARROW_SOURCE_DIR=<SOURCE_DIR>"
            -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${script}"
        DEPENDS "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${script}"
        DEPENDEES patch
        DEPENDERS configure
    )
endfunction()

function(_superdex_add_arrow_patches)
    if(NOT TARGET arrow_cpp)
        return()
    endif()
    _superdex_add_arrow_patch(superdex_no_mimalloc_patch patch_arrow_no_mimalloc.cmake)
    _superdex_add_arrow_patch(superdex_warning_level_patch patch_arrow_warning_level.cmake)
    # Without mimalloc, Arrow bundles no static library: there is no bundled-dependencies archive.
    # Nothing links one. Rerun's install rules still copy it, so an empty file stands in, and the
    # installed package config links nothing in its place.
    if(TARGET arrow_targetBundledDeps)
        set_property(TARGET rerun_arrow_target PROPERTY INTERFACE_LINK_LIBRARIES "")
        get_target_property(bundled arrow_targetBundledDeps IMPORTED_LOCATION)
        ExternalProject_Add_Step(arrow_cpp superdex_no_bundled_dependencies
            COMMAND "${CMAKE_COMMAND}" -E touch "${bundled}"
            DEPENDEES install
        )
        set(config "${CMAKE_CURRENT_BINARY_DIR}/rerun_sdkConfig.cmake")
        set(link "target_link_libraries(rerun_arrow_target INTERFACE arrow_targetBundledDeps)")
        file(READ "${config}" text)
        string(FIND "${text}" "${link}" at)
        if(at EQUAL -1)
            message(FATAL_ERROR "Rerun's package config has changed; update the bundled-dependencies patch.")
        endif()
        string(REPLACE "${link}" "" text "${text}")
        file(WRITE "${config}" "${text}")
    endif()
endfunction()

cmake_language(DEFER CALL _superdex_add_arrow_patches)
