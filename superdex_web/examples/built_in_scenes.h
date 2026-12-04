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

#pragma once

#include "viewer.h"

#include <memory>
#include <string>
#include <string_view>

namespace superdex::web {

/* @brief Whether @p name is a scene the runtime builds in from the examples: a proxy hand scene
 * (examples/proxy_hands). */
[[nodiscard]] bool IsBuiltInScene(std::string_view name);

/* @brief Built-in scene @p name with its assets under @p assetsRoot, or null with @p outError set.
 */
std::unique_ptr<ViewerScene>
CreateBuiltInScene(std::string_view name, std::string const& assetsRoot, std::string& outError);

} // namespace superdex::web
