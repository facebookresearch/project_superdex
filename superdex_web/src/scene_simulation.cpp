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

#include "scene_simulation.h"

#include <superdex_asset_tuner/tuner_spec.h>

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <string_view>
#include <utility>

namespace superdex::web {

void FrameQueue::Push(SceneFrame frame) {
  while (!_frames.empty() && _frames.back().time >= frame.time) {
    _frames.pop_back();
  }
  _frames.push_back(std::move(frame));
}

SceneFrame const* FrameQueue::Find(double time) const {
  if (_frames.empty()) {
    return nullptr;
  }
  auto const after =
      std::upper_bound(_frames.begin(), _frames.end(), time, [](double t, SceneFrame const& frame) {
        return t < frame.time;
      });
  if (after == _frames.begin()) {
    return &_frames.front();
  }
  if (after == _frames.end()) {
    return &_frames.back();
  }
  auto const before = std::prev(after);
  return time - before->time < after->time - time ? &*before : &*after;
}

void FrameQueue::ForgetBefore(double time) {
  while (_frames.size() > 1 && _frames[1].time <= time) {
    _frames.pop_front();
  }
}

SceneFrame const* FrameQueue::GetNewest() const {
  return _frames.empty() ? nullptr : &_frames.back();
}

size_t FrameQueue::GetSize() const {
  return _frames.size();
}

std::deque<SceneFrame> FrameQueue::Take() {
  return std::exchange(_frames, {});
}

SceneSimulation::SceneSimulation(
    std::unique_ptr<TunerScene> scene,
    SimulationOptions options,
    std::function<void(std::string const& type, std::string const& error)> onEvent)
    : _scene(std::move(scene)),
      _options(std::move(options)),
      _onEvent(std::move(onEvent)),
      _description(_scene->Describe()) {
  _scripted =
      std::string_view(_options.path).ends_with(tuner::kTunerFileExtension) || _scene->HasHands();
}

void SceneSimulation::SetFrameSink(std::function<void(SceneFrame&&)> sink) {
  _sink = std::move(sink);
  BindFrames();
}

void SceneSimulation::BindFrames() {
  if (!_sink) {
    _scene->SetFrameSink(nullptr);
    return;
  }
  _scene->SetFrameSink([this](SceneFrame&& frame) {
    frame.time += _timeOffset;
    _sink(std::move(frame));
  });
}

SceneDescription const& SceneSimulation::GetDescription() const {
  return _description;
}

void SceneSimulation::Step() {
  // With the script off the scene runs on past the script's end.
  if (_scripted && _scene->IsScriptEnabled() &&
      _scene->GetSimulationTime() >= _scene->GetDuration()) {
    if (_options.loop) {
      // The same file gives the same bodies, so the description holds.
      std::string error;
      if (Reload(error)) {
        _onEvent("looped", "");
      } else {
        // Stop looping rather than retry every step.
        _options.loop = false;
        _ended = true;
        _onEvent("ended", error);
      }
    } else if (!_ended) {
      _ended = true;
      _onEvent("ended", "");
    }
  }
  _scene->Step();
}

double SceneSimulation::GetTimeStep() const {
  return _scene->GetTimeStep();
}

double SceneSimulation::GetTime() const {
  return _timeOffset + _scene->GetSimulationTime();
}

double SceneSimulation::GetSceneTime() const {
  return _scene->GetSimulationTime();
}

bool SceneSimulation::Reload(std::string& outError) {
  if (_options.path.empty()) {
    outError = "the scene cannot load again";
    return false;
  }
  std::unique_ptr<TunerScene> scene = TunerScene::Load(_options.path, _options.scene, outError);
  if (scene == nullptr) {
    return false;
  }
  _timeOffset = GetTime();
  _scene->SetFrameSink(nullptr);
  _scene = std::move(scene);
  _scene->SetRecordSkinCollision(_recordSkinCollision);
  _dragDeformable = -1;
  _ended = false;
  BindFrames();
  return true;
}

void SceneSimulation::Apply(SceneInput const& input) {
  std::string error;
  bool ok = true;
  switch (input.kind) {
    case SceneInput::Kind::Drag:
      _dragDeformable = -1;
      _scene->SetDrag(input.index, input.point, input.target);
      break;
    case SceneInput::Kind::DragDeformable:
      // The grab picks the node; the moves after it keep it.
      if (input.index != _dragDeformable) {
        _dragDeformable = input.index;
        _dragNode = _scene->FindNearestNode(input.index, input.point);
      }
      _scene->SetDeformableDrag(_dragDeformable, _dragNode, input.target);
      break;
    case SceneInput::Kind::ClearDrag:
      _dragDeformable = -1;
      _scene->ClearDrag();
      break;
    case SceneInput::Kind::DriveLoad:
      ok = _scene->DriveLoad(input.load, static_cast<mochi::real>(input.value), error);
      break;
    case SceneInput::Kind::DriveLoadTo:
      ok = _scene->DriveLoadTo(input.load, input.point, error);
      break;
    case SceneInput::Kind::ReleaseLoad:
      ok = _scene->ReleaseLoad(input.load, error);
      break;
    case SceneInput::Kind::Script:
      if (!input.on) {
        ok = _scene->SetScriptEnabled(false, error);
      } else if (!_scene->IsScriptEnabled()) {
        ok = Reload(error);
      }
      break;
    case SceneInput::Kind::TimeStep:
      if (_scene->SetTimeStep(input.value)) {
        // For the loops after.
        _options.scene.timeStep = input.value;
      }
      break;
    case SceneInput::Kind::SkinCollision:
      _recordSkinCollision = input.on;
      _scene->SetRecordSkinCollision(input.on);
      break;
  }
  if (!ok) {
    std::printf("[viewer] %s\n", error.c_str());
  }
  // What a frame draws, such as a drag's line, can change without a step.
  _scene->RecordFrame();
}

namespace {

class LocalSource final : public SceneSource {
 public:
  explicit LocalSource(std::unique_ptr<SceneSimulation> simulation)
      : _simulation(std::move(simulation)) {
    _simulation->SetFrameSink([this](SceneFrame&& frame) { _frames.Push(std::move(frame)); });
  }

  ~LocalSource() override {
    _simulation->SetFrameSink(nullptr);
  }

  LocalSource(LocalSource const&) = delete;
  LocalSource& operator=(LocalSource const&) = delete;

  SceneDescription const& GetDescription() const override {
    return _simulation->GetDescription();
  }

  void Step() override {
    _simulation->Step();
    _frames.ForgetBefore(GetTime());
  }

  double GetTimeStep() const override {
    return _simulation->GetTimeStep();
  }

  double GetTime() const override {
    return _simulation->GetTime();
  }

  double GetSceneTime() const override {
    return _simulation->GetSceneTime();
  }

  SceneFrame const* FindFrame(double time) const override {
    return _frames.Find(time);
  }

  void Send(SceneInput const& input) override {
    _simulation->Apply(input);
  }

 private:
  std::unique_ptr<SceneSimulation> _simulation;
  FrameQueue _frames;
};

} // namespace

std::unique_ptr<SceneSource> CreateLocalSource(std::unique_ptr<SceneSimulation> simulation) {
  return std::make_unique<LocalSource>(std::move(simulation));
}

} // namespace superdex::web
