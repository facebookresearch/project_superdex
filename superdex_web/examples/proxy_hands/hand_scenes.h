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

#include "orbit_camera.h"
#include "tuner_scene.h"

#include <optional>
#include <string>
#include <string_view>

namespace superdex::web {

/* @brief A built-in proxy hand scene: a prefab at the workbench and the hands that follow a
 * scripted tracked hand there. */
struct HandScene {
  /* @brief Absolute path of the prefab. */
  std::string prefab;
  TunerSceneOptions options;
  OrbitCamera camera;
};

/* @brief The built-in proxy hand scene @p name, with its assets under @p assetsRoot: "hands_press",
 * "hands_cylinder", "hands_pinch", "hands_robots_press" or "hands_robots"; nothing for another
 * name. */
[[nodiscard]] std::optional<HandScene> GetHandScene(
    std::string_view name,
    std::string const& assetsRoot);

} // namespace superdex::web
