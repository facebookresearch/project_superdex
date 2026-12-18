/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// LoadLabScene for builds without SuperDex Lab, such as the CMake WebAssembly build.

#include "lab_scene.h"

namespace superdex::web {

std::unique_ptr<TunerScene> LoadLabScene(
    std::string const& /*lab*/,
    std::string const& /*policy*/,
    std::string const& /*variant*/,
    std::string& outError,
    std::string const& /*room*/,
    LabPlayback const& /*playback*/) {
  outError = "this build has no SuperDex Lab";
  return nullptr;
}

} // namespace superdex::web
