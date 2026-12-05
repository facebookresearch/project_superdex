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

#include <superdex_lab/clip_recording.h>

#include <superdex_robotics/scene/bot_scene.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace superdex::lab {
namespace {

template <typename T>
void Write(std::ofstream& out, T const* data, std::size_t count) {
  out.write(reinterpret_cast<char const*>(data), static_cast<std::streamsize>(count * sizeof(T)));
}

/* `actor`'s surface node positions in its own frame, as superdex_clip writes them. */
std::vector<float> LocalSurface(mochi::Actor& actor) {
  (void)actor.RegisterQueryAndCompute(mochi::QueryType::SurfaceNodePositions, mochi::ErrorAssert{});
  mochi::Span<mochi::real const> const local =
      actor.GetSurfaceMeshNodePositionsLocal(mochi::ErrorAssert{});
  return {local.begin(), local.end()};
}

picojson::value Numbers(std::initializer_list<double> values) {
  picojson::array out;
  for (double const value : values) {
    out.emplace_back(value);
  }
  return picojson::value{out};
}

picojson::value RenderModelJson(robotics::ActorRenderModel const& model) {
  mochi::Vec4r const q = model.actorFromModel.GetRotation().data;
  mochi::Real3 const t = model.actorFromModel.GetTranslation();
  picojson::object out;
  out["file"] = picojson::value{std::string{model.file.c_str()}};
  out["rotation"] = Numbers({q[0], q[1], q[2], q[3]});
  out["translation"] = Numbers({t[0], t[1], t[2]});
  out["scale"] = Numbers({model.scale[0], model.scale[1], model.scale[2]});
  return picojson::value{out};
}

bool HasSurface(mochi::Actor& actor) {
  return !actor.GetSurfaceMesh().IsEmpty();
}

/* The actors a clip records, in the scene's order: those with a surface, and those without one that
 * `renderOnly` names. */
std::vector<mochi::Actor*> RecordedActors(
    mochi::Scene& scene,
    std::vector<std::string> const& renderOnly) {
  std::vector<mochi::Actor*> actors;
  scene.ForEachActor([&actors, &renderOnly](mochi::Actor* actor) {
    if (actor->GetType() == mochi::ActorType::Articulated) {
      return;
    }
    if (HasSurface(*actor) ||
        std::find(renderOnly.begin(), renderOnly.end(), actor->GetName()) != renderOnly.end()) {
      actors.push_back(actor);
    }
  });
  return actors;
}

/* The actors of `bots`' scene without a surface that `bots` draws a render model for (e.g. a bot's
 * shapeless mount link). */
std::vector<std::string> RenderOnlyActors(robotics::BotScene const& bots) {
  std::vector<std::string> names;
  bots.GetScene()->ForEachActor([&bots, &names](mochi::Actor* actor) {
    if (actor->GetType() != mochi::ActorType::Articulated && !HasSurface(*actor) &&
        bots.FindRenderModel(actor->GetHandle()) != nullptr) {
      names.emplace_back(actor->GetName());
    }
  });
  return names;
}

std::vector<float> RecordedSurface(mochi::Actor& actor) {
  return HasSurface(actor) ? LocalSurface(actor) : std::vector<float>{};
}

} // namespace

ClipRecording::ClipRecording(mochi::Scene& scene, std::filesystem::path out)
    : ClipRecording(scene, std::move(out), {}) {}

ClipRecording::ClipRecording(
    mochi::Scene& scene,
    std::filesystem::path out,
    std::vector<std::string> renderOnly)
    : _out{std::move(out)},
      _renderOnly{std::move(renderOnly)},
      _actors{RecordedActors(scene, _renderOnly)} {
  std::filesystem::create_directories(_out);
  for (std::size_t i = 0; i < _actors.size(); ++i) {
    mochi::Actor* const actor = _actors[i];
    std::vector<float> const& positions = _written.emplace_back(RecordedSurface(*actor));
    mochi::MeshDataView const mesh = actor->GetSurfaceMesh();
    std::vector<int32_t> const triangles(mesh.connectivity.begin(), mesh.connectivity.end());
    int32_t const counts[2] = {
        static_cast<int32_t>(positions.size() / 3), static_cast<int32_t>(triangles.size() / 3)};
    std::ofstream file{_out / ("mesh_" + std::to_string(i) + ".bin"), std::ios::binary};
    Write(file, counts, 2);
    Write(file, positions.data(), positions.size());
    Write(file, triangles.data(), triangles.size());
    picojson::object meta;
    _names.emplace_back(actor->GetName());
    meta["name"] = picojson::value{_names.back()};
    meta["static"] = picojson::value{actor->IsStatic()};
    meta["nodesPerElement"] = picojson::value{static_cast<double>(mesh.nodesPerElement)};
    _actorMeta.emplace_back(meta);
  }
  _poses.open(_out / "poses.bin", std::ios::binary);
  _markers.open(_out / "markers.bin", std::ios::binary);
}

ClipRecording::ClipRecording(robotics::BotScene const& bots, std::filesystem::path out)
    : ClipRecording(*bots.GetScene(), std::move(out), RenderOnlyActors(bots)) {
  for (std::size_t i = 0; i < _actors.size(); ++i) {
    if (robotics::ActorRenderModel const* const model =
            bots.FindRenderModel(_actors[i]->GetHandle())) {
      _actorMeta[i].get<picojson::object>()["renderModel"] = RenderModelJson(*model);
    }
  }
}

bool ClipRecording::Rebind(mochi::Scene& scene) {
  std::vector<mochi::Actor*> actors = RecordedActors(scene, _renderOnly);
  if (actors.size() != _names.size()) {
    return false;
  }
  for (std::size_t i = 0; i < actors.size(); ++i) {
    if (actors[i]->GetName() != _names[i]) {
      return false;
    }
  }
  for (std::size_t i = 0; i < actors.size(); ++i) {
    if (RecordedSurface(*actors[i]) != _written[i] &&
        std::find(_staleMeshes.begin(), _staleMeshes.end(), _names[i]) == _staleMeshes.end()) {
      _staleMeshes.push_back(_names[i]);
    }
  }
  _actors = std::move(actors);
  return true;
}

void ClipRecording::Capture(std::vector<mochi::Real3> const& markers) {
  for (mochi::Actor* const actor : _actors) {
    mochi::TransformRT const xform = actor->GetRootTransform();
    mochi::Real3 const t = xform.GetTranslation();
    mochi::Vec4r const q = xform.GetRotation().data;
    float const pose[7] = {
        static_cast<float>(t[0]),
        static_cast<float>(t[1]),
        static_cast<float>(t[2]),
        static_cast<float>(q[0]),
        static_cast<float>(q[1]),
        static_cast<float>(q[2]),
        static_cast<float>(q[3])};
    Write(_poses, pose, 7);
  }
  for (mochi::Real3 const& p : markers) {
    float const position[3] = {
        static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])};
    Write(_markers, position, 3);
  }
  ++_frames;
}

void ClipRecording::Finish(picojson::object meta) {
  _poses.close();
  _markers.close();
  meta["actors"] = picojson::value{_actorMeta};
  meta["frames"] = picojson::value{static_cast<double>(_frames)};
  std::ofstream{_out / "meta.json"} << picojson::value{meta}.serialize(true);
}

std::string ResolveClipPoses(
    std::function<bool(std::string const&)> const& knows,
    std::vector<std::string>& markers,
    std::vector<std::string>& tracked,
    std::vector<std::string> const& extra) {
  if (markers.empty() && knows("goal.target")) {
    markers.emplace_back("goal.target");
  }
  if (tracked.empty() && !markers.empty() && knows("arm.tcp")) {
    tracked.emplace_back("arm.tcp");
  }
  std::array<std::vector<std::string> const*, 3> const lists{&markers, &tracked, &extra};
  for (std::vector<std::string> const* names : lists) {
    for (std::string const& name : *names) {
      if (!knows(name)) {
        return "the lab has no pose '" + name + "'";
      }
    }
  }
  return tracked.size() > markers.size() ? "each --tracked pose needs a --marker in its place"
                                         : std::string{};
}

std::string ResolveClipScalar(
    std::string const& name,
    std::function<std::optional<std::size_t>(std::string const&)> const& width,
    ClipScalar& scalar) {
  std::string const prefix = "--scalar " + name + ": ";
  std::size_t const open = name.find('[');
  scalar = {.output = name.substr(0, open)};
  if (open != std::string::npos) {
    std::string_view const digits = std::string_view{name}.substr(open + 1);
    if (digits.size() < 2 || digits.back() != ']' ||
        !std::all_of(
            digits.begin(), digits.end() - 1, [](char c) { return c >= '0' && c <= '9'; })) {
      return prefix + "[i] must be a decimal index ending the name, and fit a size_t";
    }
    if (std::from_chars(digits.data(), digits.data() + digits.size() - 1, scalar.index).ec !=
        std::errc{}) {
      return prefix + "[i] must be a decimal index ending the name, and fit a size_t";
    }
  }
  std::optional<std::size_t> const values = width(scalar.output);
  if (!values) {
    return prefix + "the lab has no component output '" + scalar.output + "'";
  }
  if (scalar.index >= *values) {
    return prefix + "index beyond the output's " + std::to_string(*values) + " values";
  }
  if (open == std::string::npos && *values > 1) {
    return prefix + "the output has " + std::to_string(*values) + " values; name one as " + name +
        "[i]";
  }
  return {};
}

std::pair<std::string, std::string> DefaultGoalPoses(
    std::vector<CommandSpec> const& commands,
    std::function<bool(std::string const&)> const& knows) {
  for (CommandSpec const& command : commands) {
    picojson::value parsed;
    picojson::value const& params = parsed;
    std::string problem;
    picojson::parse(parsed, command.params.begin(), command.params.end(), &problem);
    if (!command.enabled || !problem.empty() || !params.is<picojson::object>() ||
        !params.contains("object") || !params["object"].is<std::string>()) {
      continue;
    }
    for (char const* const output : {".pose", ".goal", ".target"}) {
      std::string const marker = command.name + output;
      if (knows(marker)) {
        std::string const& object = params["object"].get<std::string>();
        return {marker, knows(object) ? object : std::string{}};
      }
    }
  }
  return {};
}

std::vector<std::string> GoalScalarNames(
    std::vector<std::string> const& markers,
    std::vector<CommandSpec> const& commands,
    std::vector<std::pair<std::string, std::size_t>> const& outputs) {
  std::vector<std::string> names;
  for (std::string const& marker : markers) {
    std::size_t const dot = marker.find('.');
    if (marker.find(':') != std::string::npos || dot == std::string::npos) {
      continue;
    }
    std::string const command = marker.substr(0, dot);
    if (std::none_of(commands.begin(), commands.end(), [&command](CommandSpec const& c) {
          return c.name == command;
        })) {
      continue;
    }
    for (auto const& [output, values] : outputs) {
      if (!output.starts_with(command + ".")) {
        continue;
      }
      for (std::size_t i = 0; i < values; ++i) {
        std::string name = values == 1 ? output : output + "[" + std::to_string(i) + "]";
        if (std::find(names.begin(), names.end(), name) == names.end()) {
          names.push_back(std::move(name));
        }
      }
    }
  }
  return names;
}

} // namespace superdex::lab
