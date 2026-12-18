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
//
// A tuner file, prefab or lab can also simulate in an instance of its own, in a worker that draws
// nothing (Module.simulationOnly), for the view in the instance that draws (see scene_stream.h).
// The host carries the bytes between them:
//   - superdex_sim_load(json) -> json loads the scene there from the JSON a "load" takes and hands
//     its description and first frames to Module.onDescription(description, frames), keeping the
//     scene it had if this one fails to load; superdex_sim_advance(until, budget) simulates toward
//     a time on the frames' clock for up to a budget [ms] of wall time and hands the frames to
//     Module.onFrames(bytes); superdex_sim_input() applies the view's input the host left in
//     Module.streamBytes.
//   - The instance that draws loads {..., "stream": true} with the description in
//     Module.streamBytes, and superdex_stream_frames() adds the frames there. Its view asks for
//     frames with Module.onStreamUntil(time) and sends its inputs to Module.onStreamInput(bytes).

#include "built_in_scenes.h"
#include "lab_scene.h"
#include "replay_scene.h"
#include "scene_stream.h"
#include "views.h"

#include <mochi_core/mochi_init.h>

#include <picojson/picojson.h>

#include <emscripten.h>

#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace superdex::web {

namespace {

constexpr char const* kAssetsRoot = "/assets";

// The fields of a scene's JSON object, or false with @p outError set.
bool ParseScene(std::string_view json, picojson::object& outFields, std::string& outError) {
  picojson::value root;
  std::string error;
  picojson::parse(root, json.begin(), json.end(), &error);
  if (!error.empty() || !root.is<picojson::object>()) {
    outError = "the scene is not a JSON object: " + error;
    return false;
  }
  outFields = root.get<picojson::object>();
  return true;
}

picojson::value const* Field(picojson::object const& fields, char const* name) {
  auto const it = fields.find(name);
  return it == fields.end() ? nullptr : &it->second;
}

std::string Text(picojson::object const& fields, char const* name, char const* fallback) {
  picojson::value const* value = Field(fields, name);
  return value != nullptr && value->is<std::string>() ? value->get<std::string>() : fallback;
}

// The options of a scene's JSON that is a tuner file, prefab or lab.
TunerViewOptions ParseViewOptions(picojson::object const& fields) {
  TunerViewOptions options;
  options.path = Text(fields, "file", "");
  options.backdrop = Text(fields, "backdrop", "");
  if (Text(fields, "backdropAnchor", "") == "scene") {
    options.backdropAnchor = TunerViewOptions::BackdropAnchor::Scene;
  }
  if (auto const* rate = Field(fields, "rate");
      rate != nullptr && rate->is<double>() && rate->get<double>() > 0.0) {
    options.scene.timeStep = 1.0 / rate->get<double>();
  }
  if (auto const* loop = Field(fields, "loop"); loop != nullptr && loop->is<bool>()) {
    options.loop = loop->get<bool>();
  }
  if (auto const* overrides = Field(fields, "overrides");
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
  if (auto const* camera = Field(fields, "camera");
      camera != nullptr && camera->is<picojson::object>()) {
    OrbitCamera orbit;
    ApplyCameraArgs(camera->get<picojson::object>(), orbit);
    options.camera = orbit;
  }
  if (auto const* lab = Field(fields, "lab"); lab != nullptr && lab->is<std::string>()) {
    options.path = lab->get<std::string>();
    options.collisionStandIns = true;
    auto const flag = [&fields](char const* name) {
      auto const* value = Field(fields, name);
      return value != nullptr && value->is<bool>() && value->get<bool>();
    };
    options.contacts = flag("recordContacts");
    options.selfContacts = flag("selfContacts");
  }
  return options;
}

// The simulation of a tuner file, prefab or lab, as a scene's JSON names it with @p options.
std::unique_ptr<SceneSimulation> LoadSceneSimulation(
    picojson::object const& fields,
    TunerViewOptions const& options,
    std::string& outError) {
  if (Text(fields, "lab", "").empty()) {
    return LoadSimulation(options, outError);
  }
  LabPlayback playback;
  if (auto const* rate = Field(fields, "physicsHz"); rate && rate->is<double>()) {
    double const hz = rate->get<double>();
    if (!(hz >= 1 && hz <= 10'000) || hz != static_cast<int>(hz)) {
      outError = "physicsHz must be an integer from 1 to 10000";
      return nullptr;
    }
    playback.physicsHz = static_cast<int>(hz);
  }
  if (auto const* holds = Field(fields, "failureHoldS"); holds && holds->is<picojson::object>()) {
    for (auto const& [failure, seconds] : holds->get<picojson::object>()) {
      if (!seconds.is<double>() || !(seconds.get<double>() > 0 && seconds.get<double>() <= 60)) {
        outError = "failureHoldS maps failure names to seconds in (0, 60]";
        return nullptr;
      }
      playback.failureHoldS.emplace(failure, seconds.get<double>());
    }
  }
  std::unique_ptr<TunerScene> scene = LoadLabScene(
      options.path,
      Text(fields, "policy", ""),
      Text(fields, "variant", "train"),
      outError,
      Text(fields, "scene", "auto"),
      playback);
  if (scene && options.contacts) {
    mochi::Error error;
    scene->RecordContacts(error, options.selfContacts);
    if (!error.IsOK()) {
      outError = error.ToString();
      return nullptr;
    }
  }
  return scene != nullptr ? CreateSimulation(std::move(scene), {}) : nullptr;
}

// The bytes the host left in Module.streamBytes.
std::vector<uint8_t> TakeStreamBytes() {
  int const size = EM_ASM_INT({ return Module['streamBytes'] ? Module['streamBytes'].length : 0; });
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  EM_ASM(
      {
        if ($1 > 0)
          HEAPU8.set(Module['streamBytes'], $0);
        Module['streamBytes'] = null;
      },
      bytes.data(),
      size);
  return bytes;
}

// Hands a copy of @p bytes to the host's Module[@p callback], if it has one.
void HandOver(char const* callback, std::vector<uint8_t> const& bytes) {
  EM_ASM(
      {
        var f = Module[UTF8ToString($0)];
        if (f)
          f(HEAPU8.slice($1, $1 + $2));
      },
      callback,
      bytes.data(),
      static_cast<int>(bytes.size()));
}

// A streamed scene's view, whose frames superdex_stream_frames adds while it lives.
class HostedStream;
HostedStream* g_stream = nullptr;

class HostedStream final : public StreamSource {
 public:
  explicit HostedStream(SceneDescription description)
      : StreamSource(
            std::move(description),
            [](double until) {
              EM_ASM(
                  {
                    if (Module['onStreamUntil'])
                      Module['onStreamUntil']($0);
                  },
                  until);
            },
            [](std::vector<uint8_t> const& input) { HandOver("onStreamInput", input); }) {
    g_stream = this;
  }

  ~HostedStream() override {
    if (g_stream == this) {
      g_stream = nullptr;
    }
  }

  HostedStream(HostedStream const&) = delete;
  HostedStream& operator=(HostedStream const&) = delete;
};

// A view of the scene simulated elsewhere whose description the host left in Module.streamBytes.
std::unique_ptr<ViewerScene> CreateStreamedView(
    TunerViewOptions const& options,
    std::string& outError) {
  SceneDescription description;
  if (!ReadDescription(mochi::MakeConstSpan(TakeStreamBytes()), description)) {
    outError = "the host left no scene description to stream";
    return nullptr;
  }
  return CreateTunerView(std::make_unique<HostedStream>(std::move(description)), options);
}

std::unique_ptr<ViewerScene> CreateTunerViewFromJson(std::string_view json, std::string& outError) {
  picojson::object fields;
  if (!ParseScene(json, fields, outError)) {
    return nullptr;
  }
  if (auto const* replay = Field(fields, "replay");
      replay != nullptr && replay->is<std::string>()) {
    std::unique_ptr<ReplayScene> scene =
        ReplayScene::Load(replay->get<std::string>(), outError, Text(fields, "scene", "auto"));
    if (scene != nullptr) {
      auto const* loop = Field(fields, "loop");
      scene->SetLoop(
          loop == nullptr || !loop->is<bool>() || loop->get<bool>(),
          [](std::string const& event) { PostEvent(event); });
    }
    return scene;
  }
  TunerViewOptions const options = ParseViewOptions(fields);
  if (auto const* stream = Field(fields, "stream");
      stream != nullptr && stream->is<bool>() && stream->get<bool>()) {
    return CreateStreamedView(options, outError);
  }
  std::unique_ptr<SceneSimulation> simulation = LoadSceneSimulation(fields, options, outError);
  return simulation != nullptr ? CreateTunerView(CreateLocalSource(std::move(simulation)), options)
                               : nullptr;
}

// The scene this instance simulates for another's view (see superdex_sim_load), and the frames it
// recorded since it last handed them over.
std::unique_ptr<SceneSimulation> g_simulation;
FrameQueue g_outgoing;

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

// The entry points of the scene simulated for another instance's view, and of that view (see the
// top of this file).
extern "C" {

EMSCRIPTEN_KEEPALIVE char const* superdex_sim_load(char const* json) {
  using namespace superdex::web;
  static std::string s_result; // valid until the next load
  std::string error;
  picojson::object fields;
  std::unique_ptr<SceneSimulation> simulation;
  if (ParseScene(json, fields, error)) {
    simulation = LoadSceneSimulation(fields, ParseViewOptions(fields), error);
  }
  picojson::object result{{"ok", picojson::value(simulation != nullptr)}};
  if (simulation == nullptr) {
    result["error"] = picojson::value(error);
  } else {
    g_simulation = std::move(simulation);
    g_outgoing = {};
    g_simulation->SetFrameSink([](SceneFrame&& frame) { g_outgoing.Push(std::move(frame)); });
    std::vector<uint8_t> const description = WriteDescription(g_simulation->GetDescription());
    std::vector<uint8_t> const frames = WriteFrames(g_outgoing.Take());
    EM_ASM(
        {
          if (Module['onDescription'])
            Module['onDescription'](HEAPU8.slice($0, $0 + $1), HEAPU8.slice($2, $2 + $3));
        },
        description.data(),
        static_cast<int>(description.size()),
        frames.data(),
        static_cast<int>(frames.size()));
  }
  s_result = picojson::value(result).serialize();
  return s_result.c_str();
}

EMSCRIPTEN_KEEPALIVE double superdex_sim_advance(double until, double budgetMs) {
  using namespace superdex::web;
  if (g_simulation == nullptr) {
    return 0.0;
  }
  double const start = emscripten_get_now();
  while (g_simulation->GetTime() + 1e-9 < until && emscripten_get_now() - start < budgetMs) {
    g_simulation->Step();
  }
  if (g_outgoing.GetSize() > 0) {
    HandOver("onFrames", WriteFrames(g_outgoing.Take()));
  }
  return g_simulation->GetTime();
}

// The frame an input records goes out at once, for a view that waits for no step, such as a
// paused one.
EMSCRIPTEN_KEEPALIVE void superdex_sim_input() {
  using namespace superdex::web;
  std::vector<uint8_t> const bytes = TakeStreamBytes();
  SceneInput input;
  if (g_simulation == nullptr || !ReadInput(mochi::MakeConstSpan(bytes), input)) {
    return;
  }
  g_simulation->Apply(input);
  HandOver("onFrames", WriteFrames(g_outgoing.Take()));
}

EMSCRIPTEN_KEEPALIVE void superdex_stream_frames() {
  using namespace superdex::web;
  std::vector<uint8_t> const bytes = TakeStreamBytes();
  if (g_stream != nullptr && !g_stream->PushFrames(mochi::MakeConstSpan(bytes))) {
    std::printf("[viewer] frames that do not fit the scene\n");
  }
}

} // extern "C"

int main() {
  mochi::Initialize();
  // An instance that only simulates draws nothing: it has no canvas.
  if (EM_ASM_INT({ return Module['simulationOnly'] ? 1 : 0; }) != 0) {
    return 0;
  }
  return superdex::web::RunViewer() ? 0 : 1;
}
