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

#include "built_in_scenes.h"
#include "hand_scenes.h"
#include "views.h"

namespace superdex::web {

bool IsBuiltInScene(std::string_view name) {
  return GetHandScene(name, "").has_value();
}

std::unique_ptr<ViewerScene>
CreateBuiltInScene(std::string_view name, std::string const& assetsRoot, std::string& outError) {
  auto hands = GetHandScene(name, assetsRoot);
  if (!hands) {
    outError = "no scene is built in as " + std::string(name);
    return nullptr;
  }
  TunerViewOptions options;
  options.path = hands->prefab;
  options.scene = hands->options;
  options.loop = true;
  options.camera = hands->camera;
  return CreateTunerView(options, outError);
}

} // namespace superdex::web
