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

// The scenes "load" commands make (see viewer.h): a built-in scene, a tuner file or prefab, a
// replay bundle or a SuperDex Lab file played by its policy (see CreateViewerScene in views.h). The
// host writes the assets under /assets first (see embed/superdex-embed.js).

#include "built_in_scenes.h"
#include "lab_scene.h"
#include "replay_scene.h"
#include "views.h"

#include <mochi_core/mochi_init.h>

#include <picojson/picojson.h>

#include <memory>
#include <string>
#include <utility>

namespace superdex::web {

namespace {

constexpr char const* kAssetsRoot = "/assets";

std::unique_ptr<ViewerScene> CreateTunerViewFromJson(std::string_view json, std::string& outError) {
  picojson::value root;
  std::string error;
  picojson::parse(root, json.begin(), json.end(), &error);
  if (!error.empty() || !root.is<picojson::object>()) {
    outError = "the scene is not a JSON object: " + error;
    return nullptr;
  }
  picojson::object const& fields = root.get<picojson::object>();
  auto const field = [&](char const* name) -> picojson::value const* {
    auto const it = fields.find(name);
    return it == fields.end() ? nullptr : &it->second;
  };
  if (auto const* replay = field("replay"); replay != nullptr && replay->is<std::string>()) {
    auto const* sceneOption = field("scene");
    std::unique_ptr<ReplayScene> scene = ReplayScene::Load(
        replay->get<std::string>(),
        outError,
        sceneOption != nullptr && sceneOption->is<std::string>() ? sceneOption->get<std::string>()
                                                                 : std::string{"auto"});
    if (scene != nullptr) {
      auto const* loop = field("loop");
      scene->SetLoop(
          loop == nullptr || !loop->is<bool>() || loop->get<bool>(),
          [](std::string const& event) { PostEvent(event); });
    }
    return scene;
  }
  TunerViewOptions options;
  if (auto const* file = field("file"); file != nullptr && file->is<std::string>()) {
    options.path = file->get<std::string>();
  }
  if (auto const* rate = field("rate");
      rate != nullptr && rate->is<double>() && rate->get<double>() > 0.0) {
    options.scene.timeStep = 1.0 / rate->get<double>();
  }
  if (auto const* loop = field("loop"); loop != nullptr && loop->is<bool>()) {
    options.loop = loop->get<bool>();
  }
  if (auto const* overrides = field("overrides");
      overrides != nullptr && overrides->is<picojson::array>()) {
    for (picojson::value const& entry : overrides->get<picojson::array>()) {
      if (entry.is<picojson::array>() && entry.get<picojson::array>().size() == 2) {
        picojson::value const& value = entry.get<picojson::array>()[1];
        options.scene.prefabOverrides.emplace_back(
            entry.get<picojson::array>()[0].to_str(),
            value.is<std::string>() ? value.get<std::string>() : value.serialize());
      }
    }
  }
  if (auto const* camera = field("camera"); camera != nullptr && camera->is<picojson::object>()) {
    OrbitCamera orbit;
    ApplyCameraArgs(camera->get<picojson::object>(), orbit);
    options.camera = orbit;
  }
  if (auto const* lab = field("lab"); lab != nullptr && lab->is<std::string>()) {
    auto const text = [&](char const* name, char const* fallback) {
      auto const* value = field(name);
      return value != nullptr && value->is<std::string>() ? value->get<std::string>() : fallback;
    };
    options.path = lab->get<std::string>();
    options.collisionStandIns = true;
    std::unique_ptr<TunerScene> scene = LoadLabScene(
        options.path,
        text("policy", ""),
        text("variant", "train"),
        outError,
        text("scene", "auto"));
    return scene != nullptr ? CreateTunerView(std::move(scene), options) : nullptr;
  }
  return CreateTunerView(options, outError);
}

} // namespace

std::unique_ptr<ViewerScene> CreateViewerScene(std::string_view scene, std::string& outError) {
  if (IsBuiltInScene(scene)) {
    return CreateBuiltInScene(scene, kAssetsRoot, outError);
  }
  if (scene.starts_with("{")) {
    return CreateTunerViewFromJson(scene, outError);
  }
  TunerViewOptions options;
  options.path = std::string(scene);
  return CreateTunerView(options, outError);
}

} // namespace superdex::web

int main() {
  mochi::Initialize();
  return superdex::web::RunViewer() ? 0 : 1;
}
