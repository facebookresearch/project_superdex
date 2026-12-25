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

#include "component_runner.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/domain_randomization/derive.h>

#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace superdex::lab {

BindContext::BindContext(ComponentRunner& runner, std::string_view name, std::string params)
    : KindBind{std::move(params)}, _runner{runner}, _name{name} {}

std::string BindContext::LabPath(std::string const& path) {
  std::string const directory = _runner._host.LabDirectory();
  std::string resolved = std::filesystem::path{path}.is_absolute() || directory.empty()
      ? path
      : (std::filesystem::path{directory} / path).string();
  _runner._labFiles.insert(resolved);
  return resolved;
}

int BindContext::Object(std::string_view name) {
  std::string error;
  int const id = _runner._host.ObjectId(name, error);
  if (id < 0) {
    Fail(error);
  }
  return id;
}

int BindContext::PoseClass(int object, std::string_view name) {
  std::string error = "pose class '" + std::string{name} + "' needs an object";
  if (object < 0 || !_runner._host.HasPoseClass(object, name, error)) {
    Fail(error);
    return -1;
  }
  _runner._poseClasses.emplace_back(name);
  return static_cast<int>(_runner._poseClasses.size()) - 1;
}

int BindContext::Feature(std::string_view feature) {
  return BindFeature(feature, /*senseOnly*/ false);
}

int BindContext::SenseFeature(std::string_view feature) {
  return BindFeature(feature, /*senseOnly*/ true);
}

int BindContext::BindFeature(std::string_view feature, bool senseOnly) {
  std::string error;
  FeatureReader reader = senseOnly ? _runner._host.SenseFeature(feature, error)
                                   : _runner._host.LiveFeature(feature, error);
  if (!reader) {
    Fail(error + " (an output must come from a component listed before this one)");
    return -1;
  }
  _runner._featureValues.emplace_back(reader.width);
  _runner._features.push_back(std::move(reader));
  _runner._senseOnly.push_back(senseOnly);
  return static_cast<int>(_runner._features.size()) - 1;
}

int BindContext::Output(
    std::string_view name,
    int width,
    bool isPose,
    std::string_view inFrameOf,
    bool isUnit) {
  std::string full = names::FeatureOf(_name, name);
  int const slot = _runner._outputs.Declare(full, width, isPose);
  if (slot < 0) {
    Fail(
        "cannot declare output '" + full +
        "': taken, narrower than 1, or a pose not 7 values wide");
    return -1;
  }
  if (isPose && !_runner._host.AddPose(slot, inFrameOf, isUnit)) {
    Fail(
        "the frame of output '" + full + "' isn't known: '" + std::string{inFrameOf} +
        "' names no pose");
    return -1;
  }
  return slot;
}

std::vector<std::string> BindContext::Links(int object) {
  std::string error = "links need an object";
  std::vector<std::string> links =
      object >= 0 ? _runner._host.Links(object, error) : std::vector<std::string>{};
  if (links.empty()) {
    Fail(error);
  }
  return links;
}

int BindContext::Random(std::string_view key) {
  _runner._randomKeys.push_back(_name + "/" + std::string{key});
  return static_cast<int>(_runner._randomKeys.size()) - 1;
}

int BindContext::SharedRandom(std::string_view key, std::string_view draw) {
  auto const found = _runner._rowKeys.find(key);
  if (found != _runner._rowKeys.end()) {
    if (found->second.second != draw) {
      Fail(
          "rowKey '" + std::string{key} + "' draws " + std::string{draw} + " here but " +
          found->second.second +
          " in another component: the components of a rowKey draw alike, from as many rows");
      return -1;
    }
    return found->second.first;
  }
  // The leading '/' keeps the stream apart from every "<instance>/<key>" one.
  _runner._randomKeys.push_back("/rowKey/" + std::string{key});
  int const id = static_cast<int>(_runner._randomKeys.size()) - 1;
  _runner._rowKeys.emplace(std::string{key}, std::pair{id, std::string{draw}});
  return id;
}

int BindContext::JointGroup(std::string_view name, int& width) {
  std::string error;
  int const id = _runner._host.JointGroup(name, width, error);
  if (id < 0) {
    Fail(error);
  }
  return id;
}

int BindContext::Camera(std::string_view name) {
  std::string error;
  int const id = _runner._host.CameraId(name, error);
  if (id < 0) {
    Fail(error);
  }
  return id;
}

int BindContext::Controller(std::string_view name) {
  std::string error;
  int const id = _runner._host.ControllerId(name, error);
  if (id < 0) {
    Fail(error);
  }
  return id;
}

int BindContext::ContactBody(std::string_view name) {
  std::string error;
  int const id = _runner._host.ContactBody(name, error);
  if (id < 0) {
    Fail(error);
  }
  return id;
}

std::vector<std::array<double, 2>> BindContext::JointLimits(int group) {
  std::string error;
  std::vector<std::array<double, 2>> limits = _runner._host.JointLimits(group, error);
  if (limits.empty()) {
    Fail(error);
  }
  return limits;
}

std::vector<double> BindContext::FilterMargins(int group) {
  std::string error;
  std::vector<double> margins = _runner._host.FilterMargins(group, error);
  if (margins.empty()) {
    Fail(error);
  }
  return margins;
}

int BindContext::Frames(
    std::shared_ptr<recorder::FrameBank const> bank,
    bool expectDifferentDr,
    bool skipPoseDr) {
  std::string error = "needs a frame bank";
  int const id =
      bank ? _runner._host.BindFrames(std::move(bank), expectDifferentDr, skipPoseDr, error) : -1;
  if (id < 0) {
    Fail(error);
  }
  return id;
}

double BindContext::ControlDt() const {
  return _runner._host.ControlDt();
}

mochi::Span<float const> StepContext::Feature(int id) {
  MOCHI_ASSERT_VERBOSE(
      !_runner._senseOnly[id] || _runner._sensing, "a SenseFeature is read outside Sense");
  std::vector<float>& values = _runner._featureValues[id];
  _runner._features[id].read({values.data(), values.size()});
  return {values.data(), values.size()};
}

mochi::Span<float> StepContext::Output(int slot) {
  return _runner._outputs.Write(slot);
}

int64_t StepContext::Episode() const {
  return _runner._host.CurrentEpisode();
}

bool StepContext::Restored() const {
  return _runner._host.Restored();
}

std::optional<mochi::Real3> StepContext::RestoredGravity() const {
  return _runner._host.RestoredGravity();
}

uint64_t StepContext::Random(int key, int64_t index) const {
  return robotics::Derive(
      _runner._host.CurrentEpisodeSeed(), _runner._randomKeys[key], static_cast<uint64_t>(index));
}

namespace {

bool AllFinite(std::initializer_list<mochi::real> values) {
  return std::all_of(values.begin(), values.end(), [](mochi::real v) { return std::isfinite(v); });
}

bool FiniteVelocity(PlaceOptions const& options) {
  auto const [v, w] = options.velocity.value_or(Twist{});
  return AllFinite({v[0], v[1], v[2], w[0], w[1], w[2]});
}

} // namespace

bool StepContext::Finite(bool finite, char const* effect) {
  if (!finite) {
    _runner._host.RejectNonFinite(
        "effect: " + _runner._names[_runner._current] + " " + std::string{effect});
  }
  return finite;
}

void StepContext::Place(int object, mochi::TransformRT const& fromBase, PlaceOptions options) {
  mochi::Quaternion const& q = fromBase.GetRotation();
  mochi::Real3 const p = fromBase.GetTranslation();
  if (Finite(
          AllFinite({q.data[0], q.data[1], q.data[2], q.data[3], p[0], p[1], p[2]}) &&
              FiniteVelocity(options),
          "place")) {
    _runner._host.Place(object, fromBase, options, *_runner._error);
  }
}

void StepContext::Place(int object, int poseClass, uint64_t random, PlaceOptions options) {
  if (Finite(FiniteVelocity(options), "place")) {
    _runner._host.Place(object, _runner._poseClasses[poseClass], random, options, *_runner._error);
  }
}

void StepContext::Push(int object, mochi::Real3 const& velocityChange) {
  if (Finite(AllFinite({velocityChange[0], velocityChange[1], velocityChange[2]}), "push")) {
    _runner._host.Push(object, velocityChange, *_runner._error);
  }
}

void StepContext::PushRobot(mochi::Real3 const& linear, mochi::Real3 const& angular) {
  if (Finite(
          AllFinite({linear[0], linear[1], linear[2], angular[0], angular[1], angular[2]}),
          "push")) {
    _runner._host.PushRobot(linear, angular, *_runner._error);
  }
}

void StepContext::Raise(int object, double dz) {
  _runner._host.Raise(object, dz, *_runner._error);
}

mochi::Quaternion StepContext::ResetRotation(int object) {
  return _runner._host.ResetRotation(object);
}

mochi::TransformRT StepContext::StationMove() {
  return _runner._host.StationMove();
}

void StepContext::SetGravity(mochi::Real3 const& fromBase) {
  if (Finite(AllFinite({fromBase[0], fromBase[1], fromBase[2]}), "set_gravity")) {
    _runner._host.SetGravity(fromBase, *_runner._error);
  }
}

void StepContext::Support(int object, double fraction) {
  if (Finite(std::isfinite(fraction), "support")) {
    _runner._host.Support(object, fraction, *_runner._error);
  }
}

void StepContext::ScaleConstraints(int object, double scale) {
  _runner._host.ScaleConstraints(object, scale, *_runner._error);
}

std::vector<mochi::TransformRT> StepContext::LinkTransforms(int object) {
  return _runner._host.LinkTransforms(object, *_runner._error);
}

void StepContext::SetLinkTransforms(
    int object,
    mochi::Span<mochi::TransformRT const> worldFromLinks) {
  bool finite = true;
  for (mochi::TransformRT const& t : worldFromLinks) {
    mochi::Quaternion const& q = t.GetRotation();
    mochi::Real3 const p = t.GetTranslation();
    finite = finite && AllFinite({q.data[0], q.data[1], q.data[2], q.data[3], p[0], p[1], p[2]});
  }
  if (Finite(finite, "set_link_transforms")) {
    _runner._host.SetLinkTransforms(object, worldFromLinks, *_runner._error);
  }
}

void StepContext::SetJoints(
    int group,
    mochi::Span<mochi::real const> positions,
    mochi::Span<mochi::real const> velocities) {
  auto const finite = [](mochi::Span<mochi::real const> values) {
    return std::all_of(
        values.begin(), values.end(), [](mochi::real v) { return std::isfinite(v); });
  };
  if (Finite(finite(positions) && finite(velocities), "set_joints")) {
    _runner._host.SetJoints(group, positions, velocities, *_runner._error);
  }
}

void StepContext::Restore(int bank, int64_t episode, int64_t frame) {
  if (!_runner._eventReset) {
    Fail("Restore runs only in a reset event's Reset");
    return;
  }
  _runner._host.Restore(bank, episode, frame, *_runner._error);
}

robotics::SensorCamera const& StepContext::Camera(int id) const {
  return *_runner._host.Camera(id);
}

mochi::TransformRT StepContext::WorldFromBase() const {
  return _runner._host.WorldFromBase();
}

robotics::ControllerBase* StepContext::Controller(int id) {
  return _runner._host.Controller(id);
}

void StepContext::SetContactPair(int a, int b, mochi::ContactPairParamsOverride const& params) {
  bool finite = true;
  for (std::optional<mochi::real> const& field :
       {params.penaltyCoefficient,
        params.frictionFalloffVel,
        params.preslidingDisplacement,
        params.viscousFrictionCoefficient,
        params.coulombFrictionCoefficient,
        params.normalViscousDampingCoefficient}) {
    finite = finite && (!field || std::isfinite(*field));
  }
  if (Finite(finite, "set_contact_pair")) {
    _runner._host.SetContactPair(a, b, params, *_runner._error);
  }
}

void StepContext::ClearContactPair(int a, int b) {
  _runner._host.ClearContactPair(a, b, *_runner._error);
}

void StepContext::ReplayActions(mochi::Span<float const> actions) {
  if (!_runner._eventReset) {
    Fail("ReplayActions runs only in a reset event's Reset");
    return;
  }
  bool const finite =
      std::all_of(actions.begin(), actions.end(), [](float v) { return std::isfinite(v); });
  if (Finite(finite, "replay_actions")) {
    _runner._host.ReplayActions(actions, *_runner._error);
  }
}

void StepContext::Fail(std::string const& message) {
  mochi::Error& error = *_runner._error;
  if (error.IsOK()) {
    MOCHI_LOG_ERROR("TaskEnv: %s: %s", _runner._names[_runner._current].c_str(), message.c_str());
    MOCHI_ERROR_SET(error, "a component failed");
  }
}

namespace {

/* One event or command to bind: whether it is an event, its section's noun and its spec's
   fields. */
struct Entry {
  bool event = false;
  bool enabled = true;
  char const* noun = nullptr;
  std::string const& name;
  std::string const& kind;
  std::string const& params;
};

} // namespace

bool ComponentRunner::Bind(
    std::span<CommandSpec const> events,
    std::span<CommandSpec const> commands,
    LabKinds const& kinds,
    std::string& error) {
  std::vector<Entry> entries;
  for (CommandSpec const& e : events) {
    entries.push_back({true, e.enabled, "event", e.name, e.kind, e.params});
  }
  for (CommandSpec const& c : commands) {
    entries.push_back({false, c.enabled, "command", c.name, c.kind, c.params});
  }
  for (Entry const& spec : entries) {
    std::string const noun = std::string{spec.noun} + " " + spec.name;
    ComponentKind const* const kind = kinds.Components().Find(spec.kind);
    if (kind == nullptr || kind->event != spec.event) {
      std::string known;
      for (ComponentKind const& k : kinds.Components().All()) {
        if (k.event == spec.event) {
          known += (known.empty() ? "" : ", ") + std::string{k.name};
        }
      }
      error = noun + ": unknown " + spec.noun + " kind '" + spec.kind + "' (known: " + known + ")";
      return false;
    }
    BindContext ctx{*this, spec.name, spec.params};
    std::unique_ptr<Component> component = kind->make(ctx);
    std::string const unread = ctx.UnreadParam();
    if (ctx.Failed() || component == nullptr || !unread.empty()) {
      std::string const detail = ctx.Failed() ? ctx.Error()
          : component == nullptr              ? std::string{"cannot be made"}
                                              : "takes no params ('" + unread + "' given)";
      error = noun + " (" + spec.kind + "): " + detail;
      return false;
    }
    _components.push_back(std::move(component));
    _names.push_back(spec.name);
    _enabled.push_back(spec.enabled);
    _events += spec.event ? 1 : 0;
  }
  return true;
}

void ComponentRunner::Run(
    void (Component::*hook)(StepContext&),
    double dt,
    std::size_t first,
    std::size_t last,
    mochi::Error& error) {
  _error = &error;
  StepContext ctx{*this, dt};
  for (_current = first; _current < last && error.IsOK(); ++_current) {
    if (_enabled[_current]) {
      ((*_components[_current]).*hook)(ctx);
    }
  }
  _error = nullptr;
}

void ComponentRunner::ResetEvents(mochi::Error& error) {
  _outputs.Clear();
  _eventReset = true;
  Run(&Component::Reset, _host.ControlDt(), 0, _events, error);
  _eventReset = false;
}

void ComponentRunner::ResetCommands(mochi::Error& error) {
  Run(&Component::Reset, _host.ControlDt(), _events, _components.size(), error);
}

void ComponentRunner::Started(mochi::Error& error) {
  Run(&Component::Started, 0.0, 0, _components.size(), error);
}

void ComponentRunner::Settled(mochi::Error& error) {
  Run(&Component::Settled, 0.0, 0, _components.size(), error);
}

void ComponentRunner::Sense(mochi::Error& error) {
  _sensing = true;
  Run(&Component::Sense, _host.ControlDt(), 0, _components.size(), error);
  _sensing = false;
}

void ComponentRunner::Advance(mochi::Error& error) {
  Run(&Component::Advance, _host.ControlDt(), 0, _components.size(), error);
}

void ComponentRunner::Update(double dt, mochi::Error& error) {
  Run(&Component::Update, dt, 0, _components.size(), error);
}

} // namespace superdex::lab
