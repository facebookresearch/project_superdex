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

#include "replay_player.h"

#include "overlay_style.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <string>
#include <utility>

namespace superdex::web {

namespace {

// Studio's smallest ground grid (GroundGridSettings' default extent).
constexpr float kGridMinSize = 1.0f; // [m]
// ReplayPlayer::Show's names, as TunerView's "show" names them.
constexpr char const* kShowNames[] = {"render", "collision", "both"};

OrbitCamera ToOrbit(replay::Camera const& camera) {
  mochi::Real3 const d = camera.eye - camera.target;
  double const distance = std::max(1e-3, static_cast<double>(mochi::Norm(d)));
  OrbitCamera orbit;
  orbit.target = camera.target;
  orbit.distance = distance;
  orbit.yaw = std::atan2(d[1], d[0]);
  orbit.pitch = std::asin(std::clamp(d[2] / distance, -1.0, 1.0));
  return orbit;
}

} // namespace

GroundGrid FitGroundGrid(float const lo[2], float const hi[2], float extent, float minSize) {
  constexpr float kMaxSize = 12.0f; // [m]
  float const footprint = std::max(hi[0] - lo[0], hi[1] - lo[1]);
  float const margin = std::clamp(footprint, 0.25f, 1.0f);
  float const unit = footprint < 1.0f ? 0.5f : 1.0f;
  GroundGrid grid;
  for (int axis = 0; axis < 2; ++axis) {
    float const start = unit * std::floor((lo[axis] - margin) / unit);
    float const end = unit * std::ceil((hi[axis] + margin) / unit);
    grid.size[axis] = std::min(std::max(end - start, minSize), kMaxSize);
    grid.corner[axis] = unit * std::round((0.5f * (start + end - grid.size[axis])) / unit);
    float const middle = 0.5f * (lo[axis] + hi[axis]);
    grid.fineLo[axis] = std::min(lo[axis] - margin, middle - 0.5f * minSize);
    grid.fineHi[axis] = std::max(hi[axis] + margin, middle + 0.5f * minSize);
  }
  grid.radius = std::clamp(0.001f * extent, 0.0005f, 0.0015f);
  return grid;
}

std::vector<GridLine> GetGridLines(GroundGrid const& grid, float spacing) {
  constexpr double kMaxLines = 1024;
  std::vector<GridLine> lines;
  for (int axis = 0; axis < 2; ++axis) {
    int const other = 1 - axis;
    float const end = grid.corner[axis] + grid.size[axis];
    float const otherEnd = grid.corner[other] + grid.size[other];
    // Counted, not stepped: a float stepped by 1 m stops moving far from the origin.
    double const firstMetre = std::ceil(grid.corner[axis]);
    int const numMetres =
        static_cast<int>(std::clamp(std::floor(end) - firstMetre + 1.0, 0.0, kMaxLines));
    for (int i = 0; i < numMetres; ++i) {
      lines.push_back(
          {axis, static_cast<float>(firstMetre + i), grid.corner[other], otherEnd, true});
    }
    // Computed in double and clamped before the cast: the ratios can overflow int.
    double const first = std::ceil(
        (std::max(grid.fineLo[axis], grid.corner[axis]) - grid.corner[axis]) / spacing - 1e-3);
    double const last =
        std::floor((std::min(grid.fineHi[axis], end) - grid.corner[axis]) / spacing + 1e-3);
    int const count = static_cast<int>(std::clamp(last - first + 1.0, 0.0, kMaxLines));
    float const from = std::max(grid.corner[other], grid.fineLo[other]);
    float const to = std::min(otherEnd, grid.fineHi[other]);
    for (int i = 0; i < count; ++i) {
      float const offset = grid.corner[axis] + static_cast<float>((first + i) * spacing);
      // Unless it falls on a metre line, to within rounding.
      if (std::abs(offset - std::round(offset)) >= 0.01f * spacing) {
        lines.push_back({axis, offset, from, to, false});
      }
    }
  }
  return lines;
}

bool ReplayPlayer::Open(
    std::string const& manifestPath,
    std::string& outError,
    std::string const& scene) {
  if (!replay::ReadBundle(manifestPath, _bundle, outError)) {
    return false;
  }
  replay::ApplySceneOption(_bundle, scene);
  replay::Stage const& stage = _bundle.stage;
  float const lo[2] = {static_cast<float>(stage.lo[0]), static_cast<float>(stage.lo[1])};
  float const hi[2] = {static_cast<float>(stage.hi[0]), static_cast<float>(stage.hi[1])};
  mochi::Real3 const size = stage.hi - stage.lo;
  // A stage with an unbounded body keeps the default grid.
  if (std::isfinite(mochi::Sum(size))) {
    _grid = FitGroundGrid(
        lo, hi, static_cast<float>(std::max({size[0], size[1], size[2]})), kGridMinSize);
  }
  _folder = std::filesystem::path(manifestPath).parent_path().string();
  _shot = _bundle.shots.empty() ? -1 : 0;
  for (replay::Body const& body : _bundle.bodies) {
    if (!body.layer.empty()) {
      _layers[body.layer] = true;
    }
  }
  return true;
}

double ReplayPlayer::GetTimeStep() const {
  return _timeStep;
}

bool ReplayPlayer::SetTimeStep(double timeStep) {
  _timeStep = timeStep;
  return true;
}

void ReplayPlayer::Step() {
  double const duration = GetDuration();
  double const next = _time + _timeStep;
  if (next <= duration) {
    _time = next;
  } else if (_loop && duration > 0.0) {
    _time = std::fmod(next, duration);
    if (_onEvent) {
      _onEvent("looped");
    }
  } else {
    _time = duration;
    if (!_ended && _onEvent) {
      _onEvent("ended");
    }
    _ended = true;
  }
}

double ReplayPlayer::GetSimulationTime() const {
  return _time;
}

OrbitCamera ReplayPlayer::GetInitialCamera() const {
  return _bundle.shots.empty() ? OrbitCamera{} : ToOrbit(GetShotCamera(0));
}

std::string ReplayPlayer::InBundle(std::string const& file) const {
  return (std::filesystem::path(_folder) / file).string();
}

bool ReplayPlayer::SetShow(std::string const& mode) {
  for (int s = 0; s < static_cast<int>(std::size(kShowNames)); ++s) {
    if (mode == kShowNames[s]) {
      _show = static_cast<Show>(s);
      return true;
    }
  }
  return false;
}

bool ReplayPlayer::IsShown(replay::Body const& body) const {
  return body.layer.empty() || _layers.at(body.layer);
}

std::string ReplayPlayer::GetStatus() const {
  replay::Cursor const cursor = replay::Locate(_bundle, _time);
  return "replay   |   episode " + std::to_string(cursor.episode + 1) + " of " +
      std::to_string(_bundle.episodes.size()) + ", " + std::to_string(_bundle.bodies.size()) +
      " bodies";
}

void ReplayPlayer::Describe(picojson::object& outResult) const {
  outResult["duration"] = picojson::value(GetDuration());
  picojson::array episodes;
  for (replay::Episode const& e : _bundle.episodes) {
    double const duration =
        _bundle.times[e.firstSample + e.numSamples - 1] - _bundle.times[e.firstSample];
    episodes.emplace_back(
        picojson::object{
            {"name", picojson::value(e.name)},
            {"start", picojson::value(e.start)},
            {"duration", picojson::value(duration)},
            {"outcome", picojson::value(e.outcome)}});
  }
  outResult["episodes"] = picojson::value(episodes);
  picojson::array shots;
  for (replay::Shot const& s : _bundle.shots) {
    shots.emplace_back(s.name);
  }
  outResult["shots"] = picojson::value(shots);
  outResult["shot"] = picojson::value(_shot >= 0 ? _bundle.shots[_shot].name : "");
  outResult["loop"] = picojson::value(_loop);
  outResult["layers"] = LayersToJson();
  picojson::array legend;
  for (OverlayStyle const& style : kOverlayStyles) {
    if (_layers.contains(std::string{style.layer})) {
      filament::math::float3 const c = style.color * 255.0f;
      std::string const color = "rgb(" + std::to_string(std::lround(c.r)) + ", " +
          std::to_string(std::lround(c.g)) + ", " + std::to_string(std::lround(c.b)) + ")";
      legend.emplace_back(
          picojson::object{
              {"layer", picojson::value(std::string{style.layer})},
              {"text", picojson::value(std::string{style.legend})},
              {"color", picojson::value(color)}});
    }
  }
  outResult["legend"] = picojson::value(legend);
  outResult["show"] = picojson::value(kShowNames[static_cast<int>(_show)]);
}

bool ReplayPlayer::ShowLayer(std::string const& layer, bool shown) {
  auto const it = _layers.find(layer);
  if (it == _layers.end()) {
    return false;
  }
  it->second = shown;
  return true;
}

picojson::value ReplayPlayer::LayersToJson() const {
  picojson::object layers;
  for (auto const& [layer, shown] : _layers) {
    layers[layer] = picojson::value(shown);
  }
  return {layers};
}

bool ReplayPlayer::RunCommand(
    std::string const& op,
    picojson::object const& args,
    picojson::object& outResult) {
  auto const number = [&](char const* name, double fallback) {
    auto const it = args.find(name);
    return it != args.end() && it->second.is<double>() ? it->second.get<double>() : fallback;
  };
  if (op == "seek") {
    Seek(number("time", _time));
  } else if (op == "episode") {
    double const index = number("index", -1.0);
    if (index >= 0.0 && index < static_cast<double>(_bundle.episodes.size())) {
      Seek(_bundle.episodes[static_cast<size_t>(index)].start);
    } else {
      outResult["error"] = picojson::value("no episode " + std::to_string(index));
    }
  } else if (op == "shot") {
    auto const it = args.find("name");
    int const shot = FindShot(it != args.end() ? it->second.to_str() : "");
    if (shot < 0) {
      outResult["error"] =
          picojson::value("no shot " + (it != args.end() ? it->second.to_str() : ""));
    } else {
      _shot = shot;
      outResult["shot"] = picojson::value(_bundle.shots[shot].name);
    }
  } else if (op == "layers") {
    for (auto const& [layer, shown] : args) {
      if (shown.is<bool>()) {
        ShowLayer(layer, shown.get<bool>());
      }
    }
    outResult["layers"] = LayersToJson();
  } else if (op == "show") {
    auto const it = args.find("mode");
    if (it == args.end() || !SetShow(it->second.to_str())) {
      outResult["error"] = picojson::value("show needs a mode: render, collision or both");
    }
    outResult["show"] = picojson::value(kShowNames[static_cast<int>(_show)]);
  } else {
    return false;
  }
  outResult["time"] = picojson::value(_time);
  return true;
}

bool ReplayPlayer::GetDirectedCamera(OrbitCamera& outCamera, double& outFovDegrees) const {
  if (_shot < 0) {
    return false;
  }
  replay::Camera const camera = GetShotCamera(_shot);
  outCamera = ToOrbit(camera);
  outFovDegrees = camera.fovDeg;
  return true;
}

void ReplayPlayer::OnCameraMoved() {
  _shot = -1;
}

void ReplayPlayer::SetLoop(bool loop, std::function<void(std::string const&)> onEvent) {
  _loop = loop;
  _onEvent = std::move(onEvent);
}

void ReplayPlayer::Seek(double time) {
  _time = std::clamp(time, 0.0, GetDuration());
  _ended = _ended && _time >= GetDuration();
}

double ReplayPlayer::GetDuration() const {
  return replay::GetDuration(_bundle);
}

replay::Camera ReplayPlayer::GetShotCamera(int shot) const {
  return replay::EvaluateShot(_bundle, _bundle.shots[shot], _time);
}

int ReplayPlayer::FindShot(std::string const& name) const {
  for (size_t i = 0; i < _bundle.shots.size(); ++i) {
    if (_bundle.shots[i].name == name) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

} // namespace superdex::web
