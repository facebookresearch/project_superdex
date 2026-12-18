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

#include "scene_stream.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>

namespace superdex::web {

namespace {

using mochi::real;
using mochi::Real3;

// What the bytes start with: what they hold, and the version of their layout.
constexpr uint32_t kDescriptionTag = 0x31445853; // "SXD1"
constexpr uint32_t kFramesTag = 0x33465853; // "SXF3"
constexpr uint32_t kInputTag = 0x31495853; // "SXI1"

// A frame's time can be a sum of time steps in another order than the view's.
constexpr double kTimeTolerance = 1e-9; // [s]
// How far past its shortest the lead can grow: about what a slow frame draws, which drags then lag.
constexpr double kMaxExtraLead = 0.2; // [s]
// How much of a time step the lead shrinks by at each step that did not wait.
constexpr double kLeadDecay = 0.02;

// Writes a value as it is in memory, for an instance of the same build to read: one that copies as
// bytes as it is, a string, a vector, or a struct whose Visit names its fields.
class Writer {
 public:
  explicit Writer(std::vector<uint8_t>& out) : _out(out) {}

  template <typename T>
  void operator()(T const& value) {
    if constexpr (std::is_trivially_copyable_v<T>) {
      Raw(&value, sizeof(T));
    } else {
      // Visit takes what Reader fills in; writing only reads it.
      Visit(*this, const_cast<T&>(value));
    }
  }
  void operator()(std::string const& value) {
    (*this)(static_cast<uint32_t>(value.size()));
    Raw(value.data(), value.size());
  }
  void operator()(std::vector<bool> const& values) {
    (*this)(static_cast<uint32_t>(values.size()));
    for (bool const value : values) {
      (*this)(value);
    }
  }
  template <typename T>
  void operator()(std::vector<T> const& values) {
    (*this)(static_cast<uint32_t>(values.size()));
    if constexpr (std::is_trivially_copyable_v<T>) {
      Raw(values.data(), values.size() * sizeof(T));
    } else {
      for (T const& value : values) {
        (*this)(value);
      }
    }
  }

 private:
  void Raw(void const* data, size_t size) {
    auto const* bytes = static_cast<uint8_t const*>(data);
    _out.insert(_out.end(), bytes, bytes + size);
  }

  std::vector<uint8_t>& _out;
};

// Reads what a Writer wrote. Past the end of the bytes, or at a count they cannot hold, it stops:
// values read as zero and IsComplete() is false.
class Reader {
 public:
  explicit Reader(mochi::Span<uint8_t const> bytes) : _bytes(bytes) {}

  // Whether every value read, and nothing is left.
  [[nodiscard]] bool IsComplete() const {
    return _ok && _at == _bytes.size();
  }

  template <typename T>
  void operator()(T& value) {
    if constexpr (std::is_trivially_copyable_v<T>) {
      Raw(&value, sizeof(T));
    } else {
      Visit(*this, value);
    }
  }
  void operator()(std::string& value) {
    value.resize(Count(1));
    Raw(value.data(), value.size());
  }
  void operator()(std::vector<bool>& values) {
    values.resize(Count(1));
    for (auto&& value : values) {
      bool read = false;
      (*this)(read);
      value = read;
    }
  }
  template <typename T>
  void operator()(std::vector<T>& values) {
    if constexpr (std::is_trivially_copyable_v<T>) {
      values.resize(Count(sizeof(T)));
      Raw(values.data(), values.size() * sizeof(T));
    } else {
      values.resize(Count(1));
      for (T& value : values) {
        (*this)(value);
      }
    }
  }

 private:
  void Raw(void* data, size_t size) {
    if (!_ok || _bytes.size() - _at < size) {
      _ok = false;
      std::memset(data, 0, size);
      return;
    }
    std::memcpy(data, _bytes.data() + _at, size);
    _at += size;
  }

  // A count of things of at least @p minSize bytes each, which the bytes left must hold.
  size_t Count(size_t minSize) {
    uint32_t count = 0;
    (*this)(count);
    if (count > (_bytes.size() - _at) / minSize) {
      _ok = false;
      return 0;
    }
    return count;
  }

  mochi::Span<uint8_t const> _bytes;
  size_t _at = 0;
  bool _ok = true;
};

template <typename A>
void Visit(A& a, std::pair<Real3, Real3>& segment) {
  a(segment.first);
  a(segment.second);
}

// The actor handles stay behind: a view only draws.
template <typename A>
void Visit(A& a, TunerBody& body) {
  a(body.name);
  a(body.link);
  a(body.renderModelFile);
  a(body.actorFromRenderModel);
  a(body.renderModelScale);
  a(body.collides);
  a(body.hidden);
}

template <typename A>
void Visit(A& a, TunerMesh& mesh) {
  a(mesh.positions);
  a(mesh.triangles);
}

template <typename A>
void Visit(A& a, TunerRoomModel& model) {
  a(model.name);
  a(model.renderModelFile);
  a(model.viewPose);
  a(model.scale);
}

template <typename A>
void Visit(A& a, TunerDeformable& deformable) {
  a(deformable.name);
  a(deformable.isRod);
  a(deformable.surface);
  a(deformable.indices);
  a(deformable.renderModelFile);
  a(deformable.radius);
}

template <typename A>
void Visit(A& a, TunerSkin& skin) {
  a(skin.name);
  a(skin.renderModelFile);
  a(skin.rootFromModel);
  a(skin.renderModelScale);
  a(skin.boneLinks);
  a(skin.rootFromBoneRest);
  a(skin.triangles);
}

template <typename A>
void Visit(A& a, TunerLoad& load) {
  a(load.name);
  a(load.type);
  a(load.target);
  a(load.magnitude);
}

template <typename A>
void Visit(A& a, SceneDescription& description) {
  a(description.bodies);
  a(description.draggable);
  a(description.boundsLocal);
  a(description.collisionMeshes);
  a(description.room);
  a(description.deformables);
  a(description.skins);
  a(description.loads);
  a(description.zUpFromWorld);
  a(description.bounds);
  a(description.goalBody);
  a(description.followBody);
  a(description.timeStep);
  a(description.stepAhead);
  a(description.timeStepChanges);
  a(description.duration);
  a(description.hasHands);
}

template <typename A>
void Visit(A& a, SceneFrame& frame) {
  a(frame.time);
  a(frame.sceneTime);
  a(frame.bodies);
  a(frame.skinRoots);
  a(frame.skinBones);
  a(frame.skinNodes);
  a(frame.deformableNodes);
  a(frame.deformableNormals);
  a(frame.hasGoal);
  a(frame.goal);
  a(frame.trackedBones);
  a(frame.hasDrag);
  a(frame.dragAttachment);
  a(frame.dragHand);
  a(frame.contacts);
}

template <typename A>
void Visit(A& a, SceneInput& input) {
  a(input.kind);
  a(input.index);
  a(input.point);
  a(input.target);
  a(input.load);
  a(input.value);
  a(input.on);
}

template <typename T>
std::vector<uint8_t> Write(uint32_t tag, T const& value) {
  std::vector<uint8_t> bytes;
  Writer writer(bytes);
  writer(tag);
  writer(value);
  return bytes;
}

template <typename T>
bool Read(uint32_t tag, mochi::Span<uint8_t const> bytes, T& outValue) {
  Reader reader(bytes);
  uint32_t read = 0;
  reader(read);
  if (read != tag) {
    return false;
  }
  reader(outValue);
  return reader.IsComplete();
}

// How many nodes a surface's indices reach: one past the highest.
size_t CountNodes(std::vector<int> const& indices) {
  return indices.empty()
      ? 0
      : static_cast<size_t>(*std::max_element(indices.begin(), indices.end())) + 1;
}

} // namespace

std::vector<uint8_t> WriteDescription(SceneDescription const& description) {
  return Write(kDescriptionTag, description);
}

bool ReadDescription(mochi::Span<uint8_t const> bytes, SceneDescription& outDescription) {
  return Read(kDescriptionTag, bytes, outDescription);
}

std::vector<uint8_t> WriteFrames(std::deque<SceneFrame> const& frames) {
  std::vector<uint8_t> bytes;
  Writer writer(bytes);
  writer(kFramesTag);
  writer(static_cast<uint32_t>(frames.size()));
  for (SceneFrame const& frame : frames) {
    writer(frame);
  }
  return bytes;
}

bool ReadFrames(mochi::Span<uint8_t const> bytes, std::vector<SceneFrame>& outFrames) {
  return Read(kFramesTag, bytes, outFrames);
}

std::vector<uint8_t> WriteInput(SceneInput const& input) {
  return Write(kInputTag, input);
}

bool ReadInput(mochi::Span<uint8_t const> bytes, SceneInput& outInput) {
  return Read(kInputTag, bytes, outInput);
}

StreamSource::StreamSource(
    SceneDescription description,
    std::function<void(double until)> requestUntil,
    std::function<void(std::vector<uint8_t> const& input)> send)
    : _description(std::move(description)),
      _requestUntil(std::move(requestUntil)),
      _send(std::move(send)),
      _timeStep(_description.timeStep),
      _lead(GetMinLead()),
      _askedAtWait(_lead) {
  for (TunerDeformable const& deformable : _description.deformables) {
    _deformableNodeCounts.push_back(CountNodes(deformable.indices));
  }
  for (TunerSkin const& skin : _description.skins) {
    _skinNodeCounts.push_back(CountNodes(skin.triangles));
  }
  _requestUntil(_lead);
}

bool StreamSource::PushFrames(mochi::Span<uint8_t const> bytes) {
  if (!ReadFrames(bytes, _pushed) ||
      !std::all_of(_pushed.begin(), _pushed.end(), [this](SceneFrame const& frame) {
        return Fits(frame);
      })) {
    return false;
  }
  for (SceneFrame& frame : _pushed) {
    if (!_started) {
      _started = true;
      _time = frame.time;
    }
    _frames.Push(std::move(frame));
  }
  return true;
}

double StreamSource::GetMinLead() const {
  return std::max(_description.stepAhead, _timeStep) + 2.0 * _timeStep;
}

bool StreamSource::Fits(SceneFrame const& frame) const {
  size_t const skins = _description.skins.size();
  size_t const deformables = _description.deformables.size();
  if (frame.bodies.size() != _description.bodies.size() || frame.skinRoots.size() != skins ||
      frame.skinBones.size() != skins || frame.skinNodes.size() != skins ||
      frame.deformableNodes.size() != deformables ||
      frame.deformableNormals.size() != deformables) {
    return false;
  }
  // A skin's collision surface is in a frame only while it is recorded. Normals that do not match
  // their nodes are worked out again from the triangles when drawn.
  for (size_t i = 0; i < skins; ++i) {
    if (frame.skinBones[i].size() != _description.skins[i].boneLinks.size() ||
        (!frame.skinNodes[i].empty() && frame.skinNodes[i].size() < 3 * _skinNodeCounts[i])) {
      return false;
    }
  }
  for (size_t i = 0; i < deformables; ++i) {
    if (frame.deformableNodes[i].size() < 3 * _deformableNodeCounts[i]) {
      return false;
    }
  }
  return true;
}

std::string StreamSource::GetStatus() const {
  return "streamed, " + std::to_string(_waits) + " waits, lead " +
      std::to_string(static_cast<int>(std::lround(1e3 * _lead))) + " ms";
}

int64_t StreamSource::GetWaits() const {
  return _waits;
}

double StreamSource::GetLead() const {
  return _lead;
}

SceneDescription const& StreamSource::GetDescription() const {
  return _description;
}

void StreamSource::Step() {
  // Before the simulation's first frame, the view only asks for frames.
  SceneFrame const* newest = _frames.GetNewest();
  if (newest != nullptr && newest->time + kTimeTolerance >= _time + _timeStep) {
    _time += _timeStep;
    _frames.ForgetBefore(_time);
    _lead = std::max(GetMinLead(), _lead - kLeadDecay * _timeStep);
  } else if (newest != nullptr) {
    ++_waits;
    // The simulation handed over all the view asked for when it last waited, so a frame draws more
    // than the lead. A simulation that has not caught up gains nothing from asking further ahead.
    if (newest->time + kTimeTolerance >= _askedAtWait) {
      _lead = std::min(_lead + _timeStep, GetMinLead() + kMaxExtraLead);
    }
    _askedAtWait = _time + _lead;
  }
  _requestUntil(_time + _lead);
}

double StreamSource::GetTimeStep() const {
  return _timeStep;
}

double StreamSource::GetTime() const {
  return _time;
}

double StreamSource::GetSceneTime() const {
  SceneFrame const* frame = _frames.Find(_time);
  return frame != nullptr ? frame->sceneTime + (_time - frame->time) : _time;
}

SceneFrame const* StreamSource::FindFrame(double time) const {
  return _frames.Find(time);
}

void StreamSource::Send(SceneInput const& input) {
  if (input.kind == SceneInput::Kind::TimeStep) {
    _timeStep = input.value;
  }
  _send(WriteInput(input));
}

} // namespace superdex::web
