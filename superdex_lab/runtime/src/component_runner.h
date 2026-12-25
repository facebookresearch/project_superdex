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

#include "feature_reader.h"

#include <superdex_lab/component.h>

#include <mochi_core/utils/error.h>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

class LabKinds;
struct CommandSpec;

/// What the env running components gives them (TaskEnv): name lookups, live feature readers and
/// the effects.
class ComponentHost {
 public:
  virtual ~ComponentHost() = default;
  /// Task object `name`'s id, or -1 with `error` set.
  [[nodiscard]] virtual int ObjectId(std::string_view name, std::string& error) = 0;
  /// Whether pose class `name` draws poses for task object `object`; else sets `error`.
  [[nodiscard]] virtual bool HasPoseClass(int object, std::string_view name, std::string& error)
      const = 0;
  /// The reader of a feature (see BindContext::Feature), read when sampled; empty with `error`
  /// set.
  [[nodiscard]] virtual FeatureReader LiveFeature(std::string_view feature, std::string& error)
      const = 0;
  /// The reader of a feature for a component's Sense (see BindContext::SenseFeature), which may
  /// also be a record-phase feature, such as a contact force; empty with `error` set. By default
  /// the live features alone.
  [[nodiscard]] virtual FeatureReader SenseFeature(std::string_view feature, std::string& error)
      const {
    return LiveFeature(feature, error);
  }
  /// Makes pose output `slot` an object of the feature grammar, by its output name, in the frame
  /// of pose `inFrameOf` (empty: the env's), its quaternion normalized unless `isUnit`. False if
  /// that frame isn't known.
  [[nodiscard]] virtual bool AddPose(int slot, std::string_view inFrameOf, bool isUnit) = 0;
  /// Binds a frame bank for Restore (see BindContext::Frames); its id, or -1 with `error` set.
  [[nodiscard]] virtual int BindFrames(
      std::shared_ptr<recorder::FrameBank const> bank,
      bool expectDifferentDr,
      bool skipPoseDr,
      std::string& error) = 0;
  /// Whether this reset restored a frame, and its episode's recorded gravity (base axes; see
  /// StepContext::Restored and RestoredGravity).
  [[nodiscard]] virtual bool Restored() const {
    return false;
  }
  [[nodiscard]] virtual std::optional<mochi::Real3> RestoredGravity() const {
    return std::nullopt;
  }
  [[nodiscard]] virtual double ControlDt() const = 0;
  /// The directory relative paths in params are relative to (lab::LabDirectory of the env's
  /// config); empty for none (the working directory).
  [[nodiscard]] virtual std::string LabDirectory() const {
    return {};
  }
  [[nodiscard]] virtual uint64_t CurrentEpisodeSeed() const = 0;
  /// The current episode's id.
  [[nodiscard]] virtual int64_t CurrentEpisode() const {
    return 0;
  }
  /// The effects (see StepContext).
  virtual void Place(
      int object,
      mochi::TransformRT const& fromBase,
      PlaceOptions const& options,
      mochi::Error& error) = 0;
  /// Called instead of an effect given a value that is not finite; `what` names the component and
  /// the effect. The env ends the episode as non-finite at its next decision.
  virtual void RejectNonFinite(std::string /*what*/) {}
  virtual void Place(
      int object,
      std::string_view poseClass,
      uint64_t random,
      PlaceOptions const& options,
      mochi::Error& error) = 0;
  virtual void Push(int object, mochi::Real3 const& velocityChange, mochi::Error& error) = 0;
  /// Adds to the robot's free root velocity (see StepContext::PushRobot); by default refuses.
  virtual void
  PushRobot(mochi::Real3 const& /*linear*/, mochi::Real3 const& /*angular*/, mochi::Error& error) {
    MOCHI_ERROR_SET(error, "this env cannot push its robot");
  }
  virtual void Raise(int /*object*/, double /*dz*/, mochi::Error& error) {
    MOCHI_ERROR_SET(error, "this env cannot raise task objects");
  }
  [[nodiscard]] virtual mochi::Quaternion ResetRotation(int /*object*/) const {
    return mochi::Quaternion{0, 0, 0, 1};
  }
  [[nodiscard]] virtual mochi::TransformRT StationMove() const {
    return {};
  }
  virtual void SetGravity(mochi::Real3 const& fromBase, mochi::Error& error) = 0;
  virtual void Support(int object, double fraction, mochi::Error& error) = 0;
  virtual void ScaleConstraints(int /*object*/, double /*scale*/, mochi::Error& error) {
    MOCHI_ERROR_SET(error, "this env cannot scale constraints");
  }
  /// An articulated task object's link names and world link transforms, and setting them (see
  /// BindContext::Links, StepContext::LinkTransforms and SetLinkTransforms).
  [[nodiscard]] virtual std::vector<std::string> Links(int /*object*/, std::string& error) {
    error = "this env has no articulated objects";
    return {};
  }
  [[nodiscard]] virtual std::vector<mochi::TransformRT> LinkTransforms(
      int /*object*/,
      mochi::Error& error) {
    MOCHI_ERROR_SET(error, "this env has no articulated objects");
    return {};
  }
  virtual void SetLinkTransforms(
      int /*object*/,
      mochi::Span<mochi::TransformRT const> /*worldFromLinks*/,
      mochi::Error& error) {
    MOCHI_ERROR_SET(error, "this env has no articulated objects");
  }
  virtual void Restore(int bank, int64_t episode, int64_t frame, mochi::Error& error) = 0;
  /// Queues `actions` (whole rows of the action's width, oldest first) to replace the policy's
  /// actions at the episode's first decisions (see StepContext::ReplayActions).
  virtual void ReplayActions(mochi::Span<float const> /*actions*/, mochi::Error& error) {
    MOCHI_ERROR_SET(error, "this env cannot replay actions");
  }
  /// A joint controller's id and joint count (see BindContext::JointGroup), or -1 with `error`
  /// set.
  [[nodiscard]] virtual int JointGroup(std::string_view name, int& width, std::string& error) {
    width = 0;
    error = "this env has no joint groups to set, such as " + std::string{name};
    return -1;
  }
  /// Joint group `group`'s position limits (see BindContext::JointLimits), or empty with `error`
  /// set.
  [[nodiscard]] virtual std::vector<std::array<double, 2>> JointLimits(
      int /*group*/,
      std::string& error) {
    error = "this env has no joint limits to read";
    return {};
  }
  /// Joint group `group`'s action filter margins (see BindContext::FilterMargins), or empty with
  /// `error` set.
  [[nodiscard]] virtual std::vector<double> FilterMargins(int /*group*/, std::string& error) {
    error = "this env has no joint filters to read";
    return {};
  }
  virtual void SetJoints(
      int /*group*/,
      mochi::Span<mochi::real const> /*positions*/,
      mochi::Span<mochi::real const> /*velocities*/,
      mochi::Error& error) {
    MOCHI_ERROR_SET(error, "this env cannot set joints");
  }
  /// A robot controller's id (see BindContext::Controller), or -1 with `error` set; the controller
  /// of an id.
  [[nodiscard]] virtual int ControllerId(std::string_view name, std::string& error) {
    error = "this env has no robot controllers, such as " + std::string{name};
    return -1;
  }
  [[nodiscard]] virtual robotics::ControllerBase* Controller(int /*id*/) {
    return nullptr;
  }
  /// A camera's id (see BindContext::Camera), or -1 with `error` set; the camera of an id.
  [[nodiscard]] virtual int CameraId(std::string_view name, std::string& error) {
    error = "this env has no cameras, such as " + std::string{name};
    return -1;
  }
  [[nodiscard]] virtual robotics::SensorCamera const* Camera(int /*id*/) const {
    return nullptr;
  }
  [[nodiscard]] virtual mochi::TransformRT WorldFromBase() const {
    return {};
  }
  /// A contact body's id (see BindContext::ContactBody), or -1 with `error` set.
  [[nodiscard]] virtual int ContactBody(std::string_view name, std::string& error) {
    error = "this env has no contact bodies, such as " + std::string{name};
    return -1;
  }
  /// Sets or clears the contact pairs of two contact bodies (see StepContext::SetContactPair and
  /// ClearContactPair).
  virtual void SetContactPair(
      int /*a*/,
      int /*b*/,
      mochi::ContactPairParamsOverride const& /*params*/,
      mochi::Error& error) {
    MOCHI_ERROR_SET(error, "this env cannot override contact pairs");
  }
  virtual void ClearContactPair(int /*a*/, int /*b*/, mochi::Error& error) {
    MOCHI_ERROR_SET(error, "this env cannot override contact pairs");
  }
};

/// An env's components and their outputs: binds them from the lab file's specs and runs their
/// hooks (see Component).
class ComponentRunner {
 public:
  explicit ComponentRunner(ComponentHost& host) : _host{host} {}

  /// Binds `events`, then `commands`, each in order, from the kinds of `kinds`: they run in that
  /// order. One not `enabled` is bound but its hooks never run (see CommandSpec::enabled). Returns
  /// false and sets `error`, naming the event or command, on an unknown kind, a kind of the other
  /// section, a failed bind or params a kind does not take.
  [[nodiscard]] bool Bind(
      std::span<CommandSpec const> events,
      std::span<CommandSpec const> commands,
      LabKinds const& kinds,
      std::string& error);

  /// Restores every output (Outputs::Clear) and runs the events' Reset; then the commands' (see
  /// Component::Reset).
  void ResetEvents(mochi::Error& error);
  void ResetCommands(mochi::Error& error);
  /// Every component's Settled, after a reset's settle.
  void Settled(mochi::Error& error);
  /// Every component's Started, after a reset's first sensor samples.
  void Started(mochi::Error& error);
  void Sense(mochi::Error& error);
  void Advance(mochi::Error& error);
  /// The commands' compute, advancing `dt` (s): the control step's, 0 after a reset.
  void Update(double dt, mochi::Error& error);

  [[nodiscard]] Outputs const& Values() const {
    return _outputs;
  }
  [[nodiscard]] Outputs& Values() {
    return _outputs;
  }
  /// The files the components named, through BindContext::LabPath.
  [[nodiscard]] std::set<std::string> const& LabFiles() const {
    return _labFiles;
  }

 private:
  friend class BindContext;
  friend class StepContext;

  /* Runs `hook` of components [first, last) in order, stopping at the first failure. */
  void Run(
      void (Component::*hook)(StepContext&),
      double dt,
      std::size_t first,
      std::size_t last,
      mochi::Error& error);

  ComponentHost& _host;
  std::set<std::string> _labFiles;
  std::vector<std::unique_ptr<Component>> _components;
  std::vector<std::string> _names;
  std::vector<bool> _enabled;
  Outputs _outputs;
  std::vector<FeatureReader> _features;
  std::vector<std::vector<float>> _featureValues;
  /// Per feature, whether it was bound by SenseFeature, so only Sense reads it; and whether Sense
  /// runs now.
  std::vector<bool> _senseOnly;
  bool _sensing = false;
  std::vector<std::string> _poseClasses;
  std::vector<std::string> _randomKeys;
  /// Each row key's stream (an index into _randomKeys) and what its components draw with it (see
  /// BindContext::SharedRandom).
  std::map<std::string, std::pair<int, std::string>, std::less<>> _rowKeys;
  /// The events, which come first among the components.
  std::size_t _events = 0;
  /// While a hook runs: the component's index, the error it may set, and whether it is an event's
  /// Reset (where Restore may run).
  std::size_t _current = 0;
  mochi::Error* _error = nullptr;
  bool _eventReset = false;
};

} // namespace superdex::lab
