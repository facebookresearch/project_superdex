/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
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

// MjlabDiffIkFilter is adapted from DifferentialIKAction in mjlab
// (https://github.com/mujocolab/mjlab, src/mjlab/envs/mdp/actions/differential_ik.py), licensed
// under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// Copyright 2025, The mjlab Developers.
// Modified by Meta Platforms, Inc. and affiliates: ported to C++, position only.

#include "action_manager.h"

#include "actions/pose_input.h"

#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/domain_randomization/random.h>

#include <Eigen/Cholesky>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

namespace superdex::lab {

using mochi::real;
using mochi::Span;
namespace control = superdex::control;

namespace {

// The streams of the decisions' holds and of a settle's (see ActionManager::SetRandomness and
// SetSettling).
constexpr std::string_view kHoldKey = "action_hold";
constexpr std::string_view kSettleHoldKey = "settle_action_hold";
// The bits of a noise draw's index below its decision, which hold the slice's place.
constexpr int kPlaceBits = 16;

Span<double const> Of(std::vector<double> const& v) {
  return {v.data(), v.size()};
}

Span<double const> Of(Eigen::VectorXd const& v) {
  return {v.data(), static_cast<std::size_t>(v.size())};
}

/* The TCP pose a pose input (x, y, z, then the rotation's x, y, z, w) gives. */
pinocchio::SE3 TcpPose(Span<real const> input) {
  return {
      Eigen::Quaterniond{input[6], input[3], input[4], input[5]}.normalized().toRotationMatrix(),
      Eigen::Vector3d{input[0], input[1], input[2]}};
}

/* Writes `reference` into `out`. */
void Write(control::JointReference const& reference, JointReferenceOut out) {
  for (std::size_t i = 0; i < out.positions.size(); ++i) {
    Eigen::Index const k = static_cast<Eigen::Index>(i);
    out.positions[i] = static_cast<real>(reference.position[k]);
    out.velocities[i] = static_cast<real>(reference.velocity[k]);
    out.accelerations[i] = static_cast<real>(reference.acceleration[k]);
  }
}

class RuckigFilter final : public ActionFilter {
 public:
  RuckigFilter(std::unique_ptr<control::JointTrajectoryFilter> filter, std::vector<int> dofs)
      : _filter{std::move(filter)}, _dofs{std::move(dofs)} {
    Eigen::Index const width = static_cast<Eigen::Index>(_dofs.size());
    _goal.setZero(width);
    _lastGoal.setZero(width);
    _reference.position.setZero(width);
    _reference.velocity.setZero(width);
    _reference.acceleration.setZero(width);
    _now = _reference;
    _stop.setZero(width);
  }

  void Reset(Span<real const> /*input*/, JointState joints) override {
    for (std::size_t i = 0; i < _dofs.size(); ++i) {
      Eigen::Index const k = static_cast<Eigen::Index>(i);
      _reference.position[k] = joints.positions[_dofs[i]];
      _reference.velocity[k] = joints.velocities[_dofs[i]];
    }
    _reference.acceleration.setZero();
    _time = 0.0;
    _filter->Reset(_reference, _time);
    _planned = false;
    _stopOk.reset();
  }

  void Apply(Span<real const> input, JointState /*joints*/, double dt, JointReferenceOut out)
      override {
    for (std::size_t i = 0; i < input.size(); ++i) {
      _goal[static_cast<Eigen::Index>(i)] = input[i];
    }
    if (!_planned || _goal != _lastGoal) {
      // A failed plan keeps the active trajectory; the next change of input replans.
      if (_filter->SetGoal(_goal, _time) == control::Status::Ok) {
        _lastGoal = _goal;
        _planned = true;
      }
    }
    _filter->Sample(_time, _reference);
    Write(_reference, out);
    _time += dt;
    _stopOk.reset();
  }

  [[nodiscard]] ActionFilterState State() const override {
    auto const of = [](Eigen::VectorXd const& v) {
      return Span<double const>{v.data(), static_cast<std::size_t>(v.size())};
    };
    return {
        of(_reference.position),
        of(_reference.velocity),
        of(_reference.acceleration),
        of(Stop() ? _stop : _reference.position)};
  }

  [[nodiscard]] bool Ruckig() const override {
    return true;
  }

  bool JointAnchor(DeltaAnchor anchor, Span<real> out) const override {
    if (anchor == DeltaAnchor::Filter) {
      _filter->Sample(_time, _now);
    } else if (anchor != DeltaAnchor::Stop || !Stop()) {
      return false;
    }
    Eigen::VectorXd const& at = anchor == DeltaAnchor::Filter ? _now.position : _stop;
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] = static_cast<real>(at[static_cast<Eigen::Index>(i)]);
    }
    return true;
  }

 private:
  std::unique_ptr<control::JointTrajectoryFilter> _filter;
  std::vector<int> const _dofs;
  Eigen::VectorXd _goal;
  /// The input it last planned toward, once it has planned since the reset.
  Eigen::VectorXd _lastGoal;
  bool _planned = false;
  double _time = 0.0;
  control::JointReference _reference;
  /// The reference at the clock now, as JointAnchor last sampled it.
  mutable control::JointReference _now;
  /// The stop point at the clock now, planned once per step (see Stop).
  mutable Eigen::VectorXd _stop;
  mutable std::optional<bool> _stopOk;

  /// Whether `_stop` holds the stop point at the clock now, planning it on the step's first call.
  bool Stop() const {
    if (!_stopOk) {
      _stopOk = _filter->StopPosition(_time, _stop) == control::Status::Ok;
    }
    return *_stopOk;
  }
};

class JointQpFilter final : public ActionFilter {
 public:
  JointQpFilter(
      std::unique_ptr<control::JointQp> qp,
      std::vector<int> dofs,
      std::vector<JointQpBody> bodies,
      bool faultOnPredictedOverlap)
      : _qp{std::move(qp)},
        _dofs{std::move(dofs)},
        _bodies{std::move(bodies)},
        _faultOnPredictedOverlap{faultOnPredictedOverlap},
        _faultOnFailedSolve{_qp->Config().solveFailure == control::JointQpSolveFailure::Fault} {
    auto const width = static_cast<Eigen::Index>(_dofs.size());
    _goal.setZero(width);
    _lastGoal.setZero(width);
    _measured.q.setZero(width);
    _measured.dq.setZero(width);
    _reference.position.setZero(width);
    _reference.velocity.setZero(width);
    _reference.acceleration.setZero(width);
    _next = _reference;
    _now = _reference;
    _stop.setZero(width);
  }

  void Reset(Span<real const> /*input*/, JointState joints) override {
    _time = 0.0;
    Measure(joints);
    bool placed = true;
    for (JointQpBody const& body : _bodies) {
      placed = _qp->SetCollisionBodyPose(body.body, body.pose()) == control::Status::Ok && placed;
    }
    _failed = _qp->Reset(_measured) != control::Status::Ok || !placed;
    _holding = false;
    _brakeOverlaps = 0;
    _lastGoal = _measured.q;
    _reference.position = _measured.q;
    _reference.velocity = _measured.dq;
    _reference.acceleration.setZero();
    _atDecision = {};
  }

  void Decide() override {
    _atDecision = Fallbacks();
  }

  void Apply(Span<real const> input, JointState joints, double dt, JointReferenceOut out) override {
    for (std::size_t i = 0; i < input.size(); ++i) {
      _goal[static_cast<Eigen::Index>(i)] = input[i];
    }
    if (_goal != _lastGoal && _qp->SetTarget(_goal) == control::Status::Ok) {
      _lastGoal = _goal;
    }
    Measure(joints);
    if (!_holding) {
      uint64_t const fallbacks = FallbackSolves();
      control::JointQpDiagnostics const& diagnostics = _qp->Diagnostics();
      uint64_t const brakes = diagnostics.brakeSolves;
      uint64_t const brakeFaults = diagnostics.brakeFaults;
      bool const solved = _qp->Update(_measured, _reference) == control::Status::Ok;
      _failed = !solved || _failed;
      if (_faultOnPredictedOverlap && FallbackSolves() != fallbacks) {
        std::optional<double> const predicted = PredictedMinDistance();
        if (predicted && *predicted < 0.0) {
          Hold();
        }
      }
      if (diagnostics.brakeSolves != brakes) {
        std::optional<double> const predicted = PredictedMinDistance();
        if (predicted && *predicted < 0.0) {
          ++_brakeOverlaps;
          Hold();
        }
        if (diagnostics.brakeFaults != brakeFaults) {
          Hold();
        }
      }
      if (_faultOnFailedSolve && !solved) {
        Hold();
      }
    }
    Write(_reference, out);
    _time += dt;
  }

  [[nodiscard]] ActionFilterState State() const override {
    if (_holding || _qp->StopPosition(_time, _stop) != control::Status::Ok) {
      _stop = _reference.position;
    }
    return {
        Of(_reference.position), Of(_reference.velocity), Of(_reference.acceleration), Of(_stop)};
  }

  [[nodiscard]] bool Ruckig() const override {
    return true;
  }

  [[nodiscard]] bool Failed() const override {
    return _failed;
  }

  [[nodiscard]] ActionFilterFallbacks Fallbacks() const override {
    control::JointQpDiagnostics const& diagnostics = _qp->Diagnostics();
    return {
        .unsafePairs = diagnostics.unsafePairSolves,
        .relaxed = diagnostics.collisionRelaxedSolves,
        .relaxationFallbacks = diagnostics.relaxationFallbacks,
        .solves = diagnostics.solves,
        .brakes = diagnostics.brakeSolves,
        .brakeOverlaps = _brakeOverlaps,
        .consecutiveBrakes = static_cast<uint64_t>(diagnostics.consecutiveBrakes),
        .unsafePairFaults = diagnostics.unsafePairFaults,
        .conflictFaults = diagnostics.collisionConflictFaults,
        .effortDropped = diagnostics.effortDroppedSolves,
        .effortFaults = diagnostics.effortFaults,
        .startInsideSafety = diagnostics.startInsideSafetySolves,
        .failedSolves = diagnostics.failedSolves};
  }

  [[nodiscard]] ActionFilterFallbacks DecisionFallbacks() const override {
    ActionFilterFallbacks const now = Fallbacks();
    ActionFilterFallbacks decision{
        .unsafePairs = now.unsafePairs - _atDecision.unsafePairs,
        .relaxed = now.relaxed - _atDecision.relaxed,
        .relaxationFallbacks = now.relaxationFallbacks - _atDecision.relaxationFallbacks,
        .solves = now.solves - _atDecision.solves,
        .brakes = now.brakes - _atDecision.brakes,
        .brakeOverlaps = now.brakeOverlaps - _atDecision.brakeOverlaps,
        .consecutiveBrakes = now.consecutiveBrakes,
        .unsafePairFaults = now.unsafePairFaults - _atDecision.unsafePairFaults,
        .conflictFaults = now.conflictFaults - _atDecision.conflictFaults,
        .effortDropped = now.effortDropped - _atDecision.effortDropped,
        .effortFaults = now.effortFaults - _atDecision.effortFaults,
        .startInsideSafety = now.startInsideSafety - _atDecision.startInsideSafety};
    for (std::size_t status = 0; status < decision.failedSolves.size(); ++status) {
      decision.failedSolves[status] = now.failedSolves[status] - _atDecision.failedSolves[status];
    }
    return decision;
  }

  [[nodiscard]] control::JointQp* Qp() override {
    return _qp.get();
  }

  [[nodiscard]] std::optional<double> MeasuredMinDistance() override {
    return MinDistanceAt(_measured.q);
  }

  [[nodiscard]] std::optional<double> PredictedMinDistance() override {
    if (_holding) {
      return MinDistanceAt(_reference.position);
    }
    _qp->Sample(_qp->Segment().time + 1.0 / _qp->Config().solveRate, _next);
    return MinDistanceAt(_next.position);
  }

  bool JointAnchor(DeltaAnchor anchor, Span<real> out) const override {
    if (_holding && (anchor == DeltaAnchor::Filter || anchor == DeltaAnchor::Stop)) {
      _stop = _reference.position;
    } else if (anchor == DeltaAnchor::Filter) {
      _qp->Sample(_time, _now);
      _stop = _now.position;
    } else if (
        anchor != DeltaAnchor::Stop || _qp->StopPosition(_time, _stop) != control::Status::Ok) {
      return false;
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] = static_cast<real>(_stop[static_cast<Eigen::Index>(i)]);
    }
    return true;
  }

 private:
  /* The joints into _measured, at the filter's clock. */
  void Measure(JointState joints) {
    for (std::size_t i = 0; i < _dofs.size(); ++i) {
      auto const k = static_cast<Eigen::Index>(i);
      _measured.q[k] = joints.positions[_dofs[i]];
      _measured.dq[k] = joints.velocities[_dofs[i]];
    }
    _measured.time = _time;
  }

  /* The QP's solves since its reset that relaxed the collision rows or braked a pair as hard as
     the joints allow. */
  [[nodiscard]] uint64_t FallbackSolves() const {
    ActionFilterFallbacks const fallbacks = Fallbacks();
    return fallbacks.relaxed + fallbacks.unsafePairs;
  }

  /* The smallest collision-pair distance at the joints `q`; nullopt without collision pairs. */
  [[nodiscard]] std::optional<double> MinDistanceAt(Eigen::VectorXd const& q) {
    if (_qp->CollisionDistances(q, _distances) != control::Status::Ok || _distances.empty()) {
      return std::nullopt;
    }
    return *std::ranges::min_element(_distances);
  }

  /* Holds the arm at the measured joints, at rest, and fails until the next Reset. After a brake
   * fault this drops the rest of the QP's certified tail (JointQp::Tail): in sim the episode ends
   * there; on hardware the tail should first play to rest (a follow-up). */
  void Hold() {
    _holding = true;
    _failed = true;
    _reference.position = _measured.q;
    _reference.velocity.setZero();
    _reference.acceleration.setZero();
  }

  std::unique_ptr<control::JointQp> _qp;
  std::vector<int> const _dofs;
  std::vector<JointQpBody> const _bodies;
  bool const _faultOnPredictedOverlap;
  /// Whether the QP's config has control::JointQpSolveFailure::Fault: an update that does not
  /// return Ok then holds (see Hold).
  bool const _faultOnFailedSolve;
  /// MinDistanceAt's pair distances.
  std::vector<double> _distances;
  Eigen::VectorXd _goal;
  /// The input it last took as its target, the joints at the reset until the input changes.
  Eigen::VectorXd _lastGoal;
  control::RobotState _measured;
  double _time = 0.0;
  bool _failed = false;
  /// Whether a solve predicted an overlap since the last Reset (with _faultOnPredictedOverlap), a
  /// brake step faulted or predicted one, or an update failed (with _faultOnFailedSolve): the
  /// reference then holds (see Hold).
  bool _holding = false;
  /// The brake steps since the last Reset after which PredictedMinDistance was below 0.
  uint64_t _brakeOverlaps = 0;
  control::JointReference _reference;
  /// The reference one solve period after the last solve, as PredictedMinDistance last sampled it.
  control::JointReference _next;
  /// The reference at the clock now and the stop point (or the Filter anchor), as State and
  /// JointAnchor last computed them.
  mutable control::JointReference _now;
  mutable Eigen::VectorXd _stop;
  /// Fallbacks at the last Decide (zeros at the reset), from which DecisionFallbacks counts.
  ActionFilterFallbacks _atDecision;
};

class DiffIkFilter final : public ActionFilter {
 public:
  DiffIkFilter(
      std::unique_ptr<control::IkReferenceGenerator> ik,
      pinocchio::SE3 const& modelFromInput,
      std::vector<int> dofs,
      std::shared_ptr<control::RobotModel const> model,
      control::FrameId tcp)
      : _ik{std::move(ik)},
        _modelFromInput{modelFromInput},
        _dofs{std::move(dofs)},
        _model{std::move(model)},
        _tcp{tcp} {
    Eigen::Index const width = static_cast<Eigen::Index>(_dofs.size());
    if (_model != nullptr) {
      _workspace.emplace(_model);
      _poseWorkspace.emplace(_model);
      _referenceWorkspace.emplace(_model);
      _referenceJacobian.setZero(6, width);
      _jacobian.setZero(6, width);
      _sigma.assign(4, 0.0);
      _nullSpeed.assign(1 + kNullSpeedLags.size(), 0.0);
      _selfMotion.assign(1, 0.0);
      _velocity.assign(_dofs.size(), 0.0);
      _postureOffset.assign(_dofs.size(), 0.0);
      _margin.assign(_dofs.size(), 0.0);
    }
    _measured.q.setZero(width);
    _measured.dq.setZero(width);
    // The model has no passive joints (see CreateArmIk).
    _measured.qPassive.setZero(0);
    _measured.dqPassive.setZero(0);
    _stateReference.position.setZero(width);
    _stateReference.velocity.setZero(width);
    _stateReference.acceleration.setZero(width);
  }

  [[nodiscard]] ActionFilterState State() const override {
    return {
        Of(_stateReference.position),
        Of(_stateReference.velocity),
        Of(_stateReference.acceleration),
        {}};
  }

  [[nodiscard]] std::optional<TcpReference> CartesianReference() const override {
    control::FrameReference const* const filtered = _ik->FilteredTaskReference(0);
    control::FrameReference reference;
    if (filtered != nullptr && _applied) {
      reference = *filtered;
    } else if (!_referenceWorkspace || !ModelReference(reference)) {
      return std::nullopt;
    }
    pinocchio::SE3 const inputFromTcp = _modelFromInput.actInv(reference.pose);
    Eigen::Quaterniond rotation{inputFromTcp.rotation()};
    if (rotation.w() < 0.0) {
      rotation.coeffs() = -rotation.coeffs();
    }
    TcpReference out;
    for (int i = 0; i < 3; ++i) {
      out.pose[i] = inputFromTcp.translation()[i];
    }
    for (int i = 0; i < 4; ++i) {
      out.pose[3 + i] = rotation.coeffs()[i];
    }
    // Both are world-aligned in the model's root frame: only their axes turn.
    Eigen::Matrix3d const inputFromModel = _modelFromInput.rotation().transpose();
    for (int k = 0; k < 2; ++k) {
      Eigen::Vector3d const velocity = inputFromModel * reference.twist.segment<3>(3 * k);
      Eigen::Vector3d const acceleration =
          inputFromModel * reference.acceleration.segment<3>(3 * k);
      for (int i = 0; i < 3; ++i) {
        out.twist[3 * k + i] = velocity[i];
        out.acceleration[3 * k + i] = acceleration[i];
      }
    }
    return out;
  }

  bool ToolPose(JointState joints, Span<real> pose) const override {
    if (!_poseWorkspace || pose.size() != 7) {
      return false;
    }
    control::RobotState state = _measured;
    for (std::size_t i = 0; i < _dofs.size(); ++i) {
      state.q[static_cast<Eigen::Index>(i)] = joints.positions[_dofs[i]];
    }
    if (_poseWorkspace->UpdateKinematics(state) != control::Status::Ok) {
      return false;
    }
    pinocchio::SE3 const inputFromTcp = _modelFromInput.actInv(_poseWorkspace->FramePose(_tcp));
    Eigen::Quaterniond rotation{inputFromTcp.rotation()};
    if (rotation.w() < 0.0) {
      rotation.coeffs() = -rotation.coeffs();
    }
    for (int i = 0; i < 3; ++i) {
      pose[i] = static_cast<real>(inputFromTcp.translation()[i]);
    }
    pose[3] = static_cast<real>(rotation.x());
    pose[4] = static_cast<real>(rotation.y());
    pose[5] = static_cast<real>(rotation.z());
    pose[6] = static_cast<real>(rotation.w());
    return true;
  }

  void Reset(Span<real const> input, JointState joints) override {
    _goal.assign(input.begin(), input.end());
    _time = 0.0;
    Measure(joints);
    control::ReferenceSeed const seed = Seed();
    // A state that does not fit the model leaves the IK where it was, which tests catch.
    (void)_ik->Reset(_measured, seed);
    // Until the first Apply, the reference is the restart's: the measured joints, at rest or
    // moving with the seed.
    _applied = false;
    _stateReference.position = _measured.q;
    _stateReference.velocity =
        seed.velocity.size() != 0 ? seed.velocity : Eigen::VectorXd::Zero(_measured.q.size());
    _stateReference.acceleration = seed.acceleration.size() != 0
        ? seed.acceleration
        : Eigen::VectorXd::Zero(_measured.q.size());
    if (_workspace) {
      std::fill(_postureOffset.begin(), _postureOffset.end(), 0.0);
      std::fill(_velocity.begin(), _velocity.end(), 0.0);
      Condition(0.0);
    }
  }

  void Apply(Span<real const> input, JointState joints, double dt, JointReferenceOut out) override {
    if (!std::equal(input.begin(), input.end(), _goal.begin(), _goal.end())) {
      _goal.assign(input.begin(), input.end());
      (void)_ik->SetTaskGoal(0, _modelFromInput * TcpPose(input), _time);
    }
    Measure(joints);
    // A failed solve holds the commanded configuration, which the reference then tracks. An update
    // the generator refuses (a measured state that is not finite) writes no reference, so the last
    // one is held at rest.
    if (_ik->Update(_measured, _reference) != control::Status::Ok) {
      _reference.position = _stateReference.position;
      _reference.velocity.setZero(_stateReference.position.size());
      _reference.acceleration.setZero(_stateReference.position.size());
    }
    Write(_reference, out);
    _stateReference = _reference;
    _applied = true;
    if (_workspace) {
      for (std::size_t i = 0; i < _velocity.size(); ++i) {
        _velocity[i] = _reference.velocity[static_cast<Eigen::Index>(i)];
      }
      Condition(dt);
    }
    _time += dt;
  }

  [[nodiscard]] std::optional<IkConditioning> Conditioning() const override {
    if (!_workspace) {
      return std::nullopt;
    }
    return IkConditioning{
        Of(_sigma),
        Of(_nullSpeed),
        Of(_selfMotion),
        Of(_velocity),
        Of(_postureOffset),
        Of(_margin)};
  }

  void SetResetSeed(Span<float const> seed) override {
    _seed.assign(seed.begin(), seed.end());
  }

  bool SetPostureOffset(Span<real const> offset, Span<real const> nominal) override {
    if (nominal.size() != offset.size() || offset.size() != _dofs.size()) {
      return false;
    }
    Eigen::VectorXd target(static_cast<Eigen::Index>(offset.size()));
    for (std::size_t i = 0; i < offset.size(); ++i) {
      target[static_cast<Eigen::Index>(i)] = nominal[i] + offset[i];
    }
    if (_ik->SetPostureTarget(target) != control::Status::Ok) {
      return false;
    }
    if (_workspace) {
      std::copy(offset.begin(), offset.end(), _postureOffset.begin());
    }
    return true;
  }

 private:
  /* The model's TCP at the joint reference, in the model's root frame: its pose, its twist J q̇_ref
     and its classical acceleration J q̈_ref + J̇ q̇_ref; false when the reference does not fit the
     model. */
  bool ModelReference(control::FrameReference& out) const {
    control::RobotState state = _measured;
    state.q = _stateReference.position;
    state.dq = _stateReference.velocity;
    if (_referenceWorkspace->UpdateKinematics(state) != control::Status::Ok) {
      return false;
    }
    _referenceWorkspace->FrameJacobian(_tcp, _referenceJacobian);
    out.pose = _referenceWorkspace->FramePose(_tcp);
    out.twist = _referenceWorkspace->FrameVelocity(_tcp);
    out.acceleration = _referenceJacobian * _stateReference.acceleration +
        _referenceWorkspace->FrameBiasAcceleration(_tcp);
    return true;
  }

  /* The IK's restart from the reset seed: moving at the measured velocities and the seed's
     accelerations, its target filter at the seed's TCP reference (the input's frame, into the
     model's); at rest without a seed that fits. */
  [[nodiscard]] control::ReferenceSeed Seed() const {
    control::ReferenceSeed seed;
    std::size_t const n = _dofs.size();
    if (_seed.size() != n + 19) {
      return seed;
    }
    seed.velocity = _measured.dq;
    seed.acceleration.resize(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
      seed.acceleration[static_cast<Eigen::Index>(i)] = _seed[i];
    }
    std::array<real, 7> pose{};
    std::copy(
        _seed.begin() + static_cast<std::ptrdiff_t>(n),
        _seed.begin() + static_cast<std::ptrdiff_t>(n + 7),
        pose.begin());
    control::FrameReference task;
    task.pose = _modelFromInput * TcpPose(Span<real const>{pose.data(), pose.size()});
    Eigen::Matrix3d const& rotation = _modelFromInput.rotation();
    for (int k = 0; k < 2; ++k) {
      float const* const v = _seed.data() + n + 7 + 6 * k;
      control::Vector6d& out = k == 0 ? task.twist : task.acceleration;
      out.head<3>() = rotation * Eigen::Vector3d{v[0], v[1], v[2]};
      out.tail<3>() = rotation * Eigen::Vector3d{v[3], v[4], v[5]};
    }
    seed.tasks.push_back(task);
    return seed;
  }

  /* The conditioning at the measured joints, the physics step `dt` long (0 at a reset, which
     restarts the histories). */
  void Condition(double dt) {
    control::RobotState const state = _measured;
    if (_workspace->UpdateKinematics(state) != control::Status::Ok) {
      return;
    }
    _workspace->FrameJacobian(_tcp, _jacobian);
    Eigen::Index const n = _jacobian.cols();
    Eigen::JacobiSVD<Eigen::MatrixXd> const position(_jacobian.topRows(3));
    Eigen::MatrixXd weighted = _jacobian;
    weighted.bottomRows(3) *= std::sqrt(0.05);
    Eigen::JacobiSVD<Eigen::MatrixXd> const w6(weighted);
    Eigen::JacobiSVD<Eigen::MatrixXd> const full(_jacobian, Eigen::ComputeFullV);
    double const sigmaPosition = position.singularValues()[2];
    double const sigmaW6 = w6.singularValues()[w6.singularValues().size() - 1];
    // N q̇ = q̇ - V_r V_rᵀ q̇ over the singular values above 1e-6 of the largest.
    Eigen::VectorXd const& s = full.singularValues();
    Eigen::Index rank = 0;
    while (rank < s.size() && s[rank] > 1e-6 * s[0]) {
      ++rank;
    }
    Eigen::MatrixXd const v = full.matrixV().leftCols(rank);
    Eigen::VectorXd const null = _measured.dq - v * (v.transpose() * _measured.dq);
    double const speed = null.norm();
    control::JointLimits const& limits = _model->Limits();
    for (Eigen::Index i = 0; i < n; ++i) {
      double const q = _measured.q[i];
      _margin[static_cast<std::size_t>(i)] =
          std::min(q - limits.positionLower[i], limits.positionUpper[i] - q);
    }
    // Histories at the physics rate: each step's speed and sigmas, newest first.
    if (dt <= 0.0) {
      _speeds.clear();
      _sigmas.clear();
      _selfMotion[0] = 0.0;
    } else {
      _dt = dt;
    }
    _speeds.push_front(speed);
    _sigmas.emplace_front(sigmaPosition, sigmaW6);
    std::size_t const second = static_cast<std::size_t>(std::lround(1.0 / _dt));
    std::size_t const keep =
        std::max(second, static_cast<std::size_t>(std::lround(kNullSpeedLags.back() / _dt)) + 1);
    _selfMotion[0] += speed * dt;
    if (_speeds.size() > second) {
      _selfMotion[0] -= _speeds[second] * _dt;
    }
    while (_speeds.size() > keep + 1) {
      _speeds.pop_back();
    }
    std::size_t const rateSteps = static_cast<std::size_t>(std::lround(0.02 / _dt));
    while (_sigmas.size() > rateSteps + 1) {
      _sigmas.pop_back();
    }
    auto const& [oldPosition, oldW6] = _sigmas.back();
    double const span = static_cast<double>(_sigmas.size() - 1) * _dt;
    _sigma = {
        sigmaPosition,
        sigmaW6,
        span > 0.0 ? (sigmaPosition - oldPosition) / span : 0.0,
        span > 0.0 ? (sigmaW6 - oldW6) / span : 0.0};
    _nullSpeed[0] = speed;
    for (std::size_t l = 0; l < kNullSpeedLags.size(); ++l) {
      std::size_t const back = static_cast<std::size_t>(std::lround(kNullSpeedLags[l] / _dt));
      _nullSpeed[1 + l] = _speeds[std::min(_speeds.size() - 1, back)];
    }
  }

  void Measure(JointState joints) {
    _measured.time = _time;
    for (std::size_t i = 0; i < _dofs.size(); ++i) {
      _measured.q[static_cast<Eigen::Index>(i)] = joints.positions[_dofs[i]];
      _measured.dq[static_cast<Eigen::Index>(i)] = joints.velocities[_dofs[i]];
    }
  }

  static constexpr std::array<double, 6> kNullSpeedLags{0.02, 0.04, 0.08, 0.16, 0.32, 0.64};

  std::unique_ptr<control::IkReferenceGenerator> _ik;
  pinocchio::SE3 const _modelFromInput;
  std::vector<int> const _dofs;
  /// The input it last set as the IK's goal.
  std::vector<real> _goal;
  double _time = 0.0;
  control::RobotState _measured;
  control::JointReference _reference;
  /// The mid-motion start for the next Reset (see SetResetSeed); empty: at rest.
  std::vector<float> _seed;
  /// The conditioning's model, workspace and TCP frame; no workspace without a model.
  std::shared_ptr<control::RobotModel const> const _model;
  control::FrameId const _tcp;
  std::optional<control::ModelWorkspace> _workspace;
  /* Its model's kinematics for ToolPose, apart from the conditioning's. */
  mutable std::optional<control::ModelWorkspace> _poseWorkspace;
  /* Its model's kinematics at the joint reference, for CartesianReference without a target
     filter. */
  mutable std::optional<control::ModelWorkspace> _referenceWorkspace;
  mutable control::Matrix6Xd _referenceJacobian;
  /// The reference for State and CartesianReference: the restart's from Reset (the measured
  /// joints, at rest or moving with the seed) until the first Apply, then the one each Apply wrote.
  /// Apart from `_reference`, which the IK alone writes.
  control::JointReference _stateReference;
  /// Whether it applied since its last Reset (the target filter then holds this episode's sample).
  bool _applied = false;
  control::Matrix6Xd _jacobian;
  double _dt = 0.005;
  std::deque<double> _speeds;
  std::deque<std::pair<double, double>> _sigmas;
  std::vector<double> _sigma;
  std::vector<double> _nullSpeed;
  std::vector<double> _selfMotion;
  std::vector<double> _velocity;
  std::vector<double> _postureOffset;
  std::vector<double> _margin;
};

class MjlabDiffIkFilter final : public ActionFilter {
 public:
  MjlabDiffIkFilter(
      TcpKinematics kinematics,
      std::vector<int> dofs,
      std::vector<double> lower,
      std::vector<double> upper,
      double damping,
      double maxDq,
      double jointLimitWeight)
      : _kinematics{std::move(kinematics)},
        _dofs{std::move(dofs)},
        _lower{std::move(lower)},
        _upper{std::move(upper)},
        _damping{std::max(damping, 1e-6)},
        _maxDq{maxDq},
        _limitWeight{jointLimitWeight},
        _jacobian(3, static_cast<Eigen::Index>(_dofs.size())) {}

  void Reset(Span<real const> /*targets*/, JointState /*joints*/) override {}

  void Apply(Span<real const> targets, JointState joints, double /*dt*/, JointReferenceOut out)
      override {
    Eigen::Vector3d tcp;
    _kinematics(tcp, _jacobian);
    Eigen::Vector3d const error = Eigen::Vector3d{targets[0], targets[1], targets[2]} - tcp;
    Eigen::Index const n = _jacobian.cols();
    Eigen::MatrixXd jtj = _jacobian.transpose() * _jacobian;
    Eigen::VectorXd jtdx = _jacobian.transpose() * error;
    double const wl2 = _limitWeight * _limitWeight;
    for (Eigen::Index i = 0; i < n; ++i) {
      double const q = joints.positions[_dofs[i]];
      double const violation = std::min(_upper[i] - q, 0.0) + std::max(_lower[i] - q, 0.0);
      if (violation != 0.0) {
        jtj(i, i) += wl2;
        jtdx[i] += wl2 * violation;
      }
      jtj(i, i) += _damping * _damping;
    }
    Eigen::VectorXd const dq = jtj.ldlt().solve(jtdx);
    for (Eigen::Index i = 0; i < n; ++i) {
      out.positions[i] =
          static_cast<real>(joints.positions[_dofs[i]] + std::clamp(dq[i], -_maxDq, _maxDq));
      out.velocities[i] = 0;
      out.accelerations[i] = 0;
    }
  }

 private:
  TcpKinematics const _kinematics;
  std::vector<int> const _dofs;
  std::vector<double> const _lower;
  std::vector<double> const _upper;
  double const _damping;
  double const _maxDq;
  double const _limitWeight;
  Eigen::Matrix3Xd _jacobian;
};

} // namespace

std::unique_ptr<ActionFilter> MakeMjlabDiffIkFilter(
    TcpKinematics kinematics,
    std::vector<int> dofs,
    std::vector<double> lower,
    std::vector<double> upper,
    double damping,
    double maxDq,
    double jointLimitWeight) {
  return std::make_unique<MjlabDiffIkFilter>(
      std::move(kinematics),
      std::move(dofs),
      std::move(lower),
      std::move(upper),
      damping,
      maxDq,
      jointLimitWeight);
}

std::unique_ptr<ActionFilter> MakeRuckigFilter(
    std::unique_ptr<control::JointTrajectoryFilter> filter,
    std::vector<int> dofs) {
  return std::make_unique<RuckigFilter>(std::move(filter), std::move(dofs));
}

std::unique_ptr<ActionFilter> MakeJointQpFilter(
    std::unique_ptr<control::JointQp> qp,
    std::vector<int> dofs,
    std::vector<JointQpBody> bodies,
    bool faultOnPredictedOverlap) {
  return std::make_unique<JointQpFilter>(
      std::move(qp), std::move(dofs), std::move(bodies), faultOnPredictedOverlap);
}

std::unique_ptr<ActionFilter> MakeDiffIkFilter(
    std::unique_ptr<control::IkReferenceGenerator> ik,
    pinocchio::SE3 const& modelFromInput,
    std::vector<int> dofs,
    std::shared_ptr<control::RobotModel const> model,
    control::FrameId tcp) {
  return std::make_unique<DiffIkFilter>(
      std::move(ik), modelFromInput, std::move(dofs), std::move(model), tcp);
}

void ActionManager::AddSlice(ActionSlice slice, int controller, bool substeps, DeltaAnchor anchor) {
  int const width = slice.Width();
  int const place = static_cast<int>(_terms.size());
  _terms.push_back(
      {.slice = std::move(slice),
       .controller = controller,
       .substeps = substeps,
       .place = place,
       .anchor = anchor,
       .width = width});
}

void ActionManager::AddJointCommand(JointCommand command) {
  int const width = command.dofs;
  int const controller = command.controller;
  _terms.push_back({.controller = controller, .command = std::move(command), .width = width});
}

void ActionManager::AddStream(
    int controller,
    StreamFn stream,
    ToInputFn toInput,
    double physicsDt) {
  _terms.push_back(
      {.stream = Stream{std::move(stream), std::move(toInput), physicsDt},
       .controller = controller});
}

void ActionManager::AddPosture(
    int controller,
    std::vector<real> scale,
    bool absolute,
    StreamFn nominal,
    double physicsDt) {
  int const width = static_cast<int>(scale.size());
  std::vector<real> offset(scale.size(), 0);
  std::vector<real> target(scale.size(), 0);
  _terms.push_back(
      {.posture =
           Posture{
               .scale = std::move(scale),
               .absolute = absolute,
               .nominal = std::move(nominal),
               .physicsDt = physicsDt,
               .offset = std::move(offset),
               .target = std::move(target)},
       .controller = controller,
       .width = width});
}

bool ActionManager::TakesSubsteps() const {
  return std::any_of(_terms.begin(), _terms.end(), [](Term const& t) {
    return t.substeps || t.stream || t.posture;
  });
}

void ActionManager::ApplyPosture(
    Posture& posture,
    int controller,
    Span<float const> values,
    int substep) {
  bool changed = !posture.sent;
  if (substep == 0) {
    for (std::size_t i = 0; i < posture.offset.size(); ++i) {
      real const step = posture.scale[i] * values[i];
      real const offset = posture.absolute ? step : posture.offset[i] + step;
      changed = changed || offset != posture.offset[i];
      posture.offset[i] = offset;
    }
  }
  Span<float const> const all = posture.nominal();
  std::size_t const width = posture.target.size();
  if (all.size() >= 1 + width && all[0] > 0.0f) {
    std::size_t const samples = (all.size() - 1) / width;
    // As a stream: the physics step's time in grid steps.
    double const position = substep * posture.physicsDt / all[0] + 1e-9;
    std::size_t const k = std::min(samples - 1, static_cast<std::size_t>(std::max(0.0, position)));
    std::size_t const next = std::min(samples - 1, k + 1);
    double const alpha = next == k ? 0.0 : std::clamp(position - static_cast<double>(k), 0.0, 1.0);
    for (std::size_t i = 0; i < width; ++i) {
      real const target = static_cast<real>(
          (1.0 - alpha) * all[1 + width * k + i] + alpha * all[1 + width * next + i]);
      changed = changed || target != posture.target[i];
      posture.target[i] = target;
    }
  }
  if (!changed) {
    return;
  }
  posture.sent = true;
  for (Filter& f : _filters) {
    if (f.controller == controller) {
      (void)f.filter->SetPostureOffset(
          {posture.offset.data(), posture.offset.size()},
          {posture.target.data(), posture.target.size()});
    }
  }
}

void ActionManager::WriteStream(Stream const& stream, int substep, std::vector<real>& held) {
  Span<float const> const all = stream.read();
  if (all.size() < 8 || !(all[0] > 0.0f) || held.size() < 7) {
    return;
  }
  Span<float const> const poses = all.subspan(1);
  std::size_t const count = poses.size() / 7;
  // The physics step's time in grid steps; the 1e-9 keeps a step on a grid time at that sample.
  double const position = substep * stream.physicsDt / all[0] + 1e-9;
  std::size_t const k = std::min(count - 1, static_cast<std::size_t>(std::max(0.0, position)));
  std::array<real, 7> pose{};
  std::copy_n(poses.data() + 7 * k, 7, pose.begin());
  WritePoseInput(stream.toInput(PoseFromInput({pose.data(), pose.size()})), {held.data(), 7});
}

void ActionManager::Anchor(
    int controller,
    Span<std::vector<real> const> inputs,
    std::vector<real>& out) const {
  out = inputs[controller];
  for (Term const& term : _terms) {
    if (!term.slice || term.controller != controller) {
      continue;
    }
    std::vector<real> anchor;
    if (FilterAnchor(term, anchor)) {
      out = std::move(anchor);
    } else {
      out.resize(static_cast<std::size_t>(term.width));
    }
    return;
  }
}

bool ActionManager::FilterAnchor(Term const& term, std::vector<real>& out) const {
  ActionFilter const* const filter = FilterOf(term.controller);
  out.resize(static_cast<std::size_t>(term.width));
  return term.anchor != DeltaAnchor::Held && filter != nullptr &&
      filter->JointAnchor(term.anchor, {out.data(), out.size()});
}

void ActionManager::SetResetSeed(int controller, Span<float const> seed) {
  for (Filter& f : _filters) {
    if (f.controller == controller) {
      f.filter->SetResetSeed(seed);
    }
  }
}

int ActionManager::BoundTargets(int controller) const {
  if (_held) {
    return 0;
  }
  int bound = 0;
  for (Term const& term : _terms) {
    if (term.controller == controller) {
      bound += term.bound;
    }
  }
  return bound;
}

bool ActionManager::HasShapedSlice(int controller) const {
  return std::any_of(_terms.begin(), _terms.end(), [controller](Term const& term) {
    return term.controller == controller && term.slice && term.slice->Shaped();
  });
}

ActionFilter const* ActionManager::FilterOf(int controller) const {
  for (Filter const& f : _filters) {
    if (f.controller == controller) {
      return f.filter.get();
    }
  }
  return nullptr;
}

Span<real const> ActionManager::FilteredReference(int controller) const {
  auto const c = static_cast<std::size_t>(controller);
  for (Filter const& f : _filters) {
    if (f.controller == controller && c < _filtered.size() &&
        std::cmp_greater_equal(_filtered[c].size(), f.dofs)) {
      return {_filtered[c].data(), static_cast<std::size_t>(f.dofs)};
    }
  }
  return {};
}

void ActionManager::AddFilter(
    int controller,
    int inputWidth,
    int dofs,
    int width,
    std::unique_ptr<ActionFilter> filter) {
  _filters.push_back(
      {.controller = controller,
       .inputWidth = inputWidth,
       .dofs = dofs,
       .width = width,
       .filter = std::move(filter),
       .velocities = std::vector<real>(dofs, 0),
       .accelerations = std::vector<real>(dofs, 0),
       .lastAccelerations = std::vector<double>(dofs, 0.0),
       .jerk = std::vector<double>(dofs, 0.0),
       .limitExcess = std::vector<double>(dofs, 0.0)});
}

Span<double const> ActionManager::FilterJerk(int controller) const {
  for (Filter const& f : _filters) {
    if (f.controller == controller) {
      return Of(f.jerk);
    }
  }
  return {};
}

void ActionManager::SetPositionLimits(
    int controller,
    std::vector<int> dofs,
    std::vector<std::array<double, 2>> limits) {
  for (Filter& f : _filters) {
    if (f.controller == controller) {
      f.jointDofs = std::move(dofs);
      f.positionLimits = std::move(limits);
      return;
    }
  }
}

Span<double const> ActionManager::FilterLimitExcess(int controller) const {
  for (Filter const& f : _filters) {
    if (f.controller == controller) {
      return Of(f.limitExcess);
    }
  }
  return {};
}

bool ActionManager::TrackMinDistance(int controller) {
  for (Filter& f : _filters) {
    if (f.controller == controller && f.filter->MeasuredMinDistance()) {
      f.trackMinDistance = true;
      return true;
    }
  }
  return false;
}

double ActionManager::FilterMinDistance(int controller) const {
  for (Filter const& f : _filters) {
    if (f.controller == controller) {
      return f.minDistance;
    }
  }
  return std::numeric_limits<double>::infinity();
}

bool ActionManager::TrackPredictedMinDistance(int controller) {
  for (Filter& f : _filters) {
    if (f.controller == controller && f.filter->PredictedMinDistance()) {
      f.trackPredictedMinDistance = true;
      return true;
    }
  }
  return false;
}

double ActionManager::FilterPredictedMinDistance(int controller) const {
  for (Filter const& f : _filters) {
    if (f.controller == controller) {
      return f.predictedMinDistance;
    }
  }
  return std::numeric_limits<double>::infinity();
}

control::JointQp* ActionManager::ArmJointQp() {
  for (Filter& f : _filters) {
    if (control::JointQp* const qp = f.filter->Qp()) {
      return qp;
    }
  }
  return nullptr;
}

void ActionManager::SetRandomness(
    uint64_t const& episodeSeed,
    std::string const& prefix,
    double holdProbability) {
  _episodeSeed = &episodeSeed;
  _noiseKey = prefix + "action_noise";
  _settleNoiseKey = prefix + "settle_action_noise";
  _holdProbability = holdProbability;
}

void ActionManager::Reset(Span<std::vector<real> const> inputs, JointState joints) {
  _decided = _held = false;
  for (Filter& f : _filters) {
    std::vector<real> const& input = inputs[f.controller];
    f.filter->Reset({input.data(), static_cast<std::size_t>(f.inputWidth)}, joints);
    std::fill(f.lastAccelerations.begin(), f.lastAccelerations.end(), 0.0);
    std::fill(f.jerk.begin(), f.jerk.end(), 0.0);
    std::fill(f.limitExcess.begin(), f.limitExcess.end(), 0.0);
    f.minDistance = std::numeric_limits<double>::infinity();
    if (f.trackMinDistance) {
      if (std::optional<double> const distance = f.filter->MeasuredMinDistance()) {
        f.minDistance = *distance;
      }
    }
    f.predictedMinDistance = std::numeric_limits<double>::infinity();
    if (f.trackPredictedMinDistance) {
      if (std::optional<double> const distance = f.filter->PredictedMinDistance()) {
        f.predictedMinDistance = *distance;
      }
    }
  }
  for (Term& term : _terms) {
    if (term.posture) {
      std::fill(term.posture->offset.begin(), term.posture->offset.end(), 0);
      term.posture->sent = false;
    }
    if (term.slice && term.slice->Anchored()) {
      std::vector<real> const& input = inputs[term.controller];
      term.start = ActionSlice::Anchor({input.data(), input.size()});
    }
  }
}

void ActionManager::Process(
    Span<float const> action,
    int step,
    CurrentInputFn const& current,
    Span<std::vector<real>> inputs) {
  _held = _decided && _holdProbability > 0 && DrawHold(step);
  if (_held) {
    return;
  }
  _decided = true;
  Apply(action, step, current, inputs, /*substep*/ 0);
}

void ActionManager::Substep(
    Span<float const> action,
    int step,
    CurrentInputFn const& current,
    Span<std::vector<real>> inputs,
    int substep) {
  if (_held) {
    return;
  }
  Apply(action, step, current, inputs, substep);
}

bool ActionManager::DrawHold(int step) const {
  uint64_t state = robotics::Derive(
      _episodeSeed != nullptr ? *_episodeSeed : 0,
      _settling ? kSettleHoldKey : kHoldKey,
      static_cast<uint64_t>(step));
  return robotics::Uniform(state, 0.0, 1.0) < _holdProbability;
}

Span<real const> ActionManager::DrawNormals(int place, int step, int width) {
  uint64_t state = robotics::Derive(
      _episodeSeed != nullptr ? *_episodeSeed : 0,
      _settling ? _settleNoiseKey : _noiseKey,
      (static_cast<uint64_t>(step) << kPlaceBits) | static_cast<uint64_t>(place));
  _normals.resize(static_cast<std::size_t>(width));
  for (real& n : _normals) {
    n = static_cast<real>(robotics::Normal(state));
  }
  return {_normals.data(), _normals.size()};
}

Span<std::vector<real> const> ActionManager::ControllerInputs(
    Span<std::vector<real> const> inputs,
    JointState joints,
    double dt,
    bool decision) {
  if (_filters.empty()) {
    return inputs;
  }
  _filtered.resize(inputs.size());
  for (std::size_t c = 0; c < inputs.size(); ++c) {
    _filtered[c].assign(inputs[c].begin(), inputs[c].end());
  }
  for (Filter& f : _filters) {
    std::vector<real> const& input = inputs[f.controller];
    std::vector<real>& out = _filtered[f.controller];
    if (std::cmp_not_equal(out.size(), f.width)) {
      out.assign(f.width, 0);
    }
    if (decision) {
      f.filter->Decide();
      std::fill(f.jerk.begin(), f.jerk.end(), 0.0);
      std::fill(f.limitExcess.begin(), f.limitExcess.end(), 0.0);
      f.minDistance = std::numeric_limits<double>::infinity();
      f.predictedMinDistance = std::numeric_limits<double>::infinity();
    }
    f.filter->Apply(
        {input.data(), static_cast<std::size_t>(f.inputWidth)},
        joints,
        dt,
        {{out.data(), static_cast<std::size_t>(f.dofs)},
         {f.velocities.data(), f.velocities.size()},
         {f.accelerations.data(), f.accelerations.size()}});
    for (int i = 0; i < f.dofs; ++i) {
      auto const k = static_cast<std::size_t>(i);
      double const acceleration = f.accelerations[k];
      f.jerk[k] = std::max(f.jerk[k], std::abs(acceleration - f.lastAccelerations[k]) / dt);
      f.lastAccelerations[k] = acceleration;
      if (k < f.jointDofs.size() && k < f.positionLimits.size()) {
        double const position = joints.positions[f.jointDofs[k]];
        auto const [lower, upper] = f.positionLimits[k];
        f.limitExcess[k] = std::max({f.limitExcess[k], position - upper, lower - position});
      }
    }
    if (f.trackMinDistance) {
      if (std::optional<double> const distance = f.filter->MeasuredMinDistance()) {
        f.minDistance = std::min(f.minDistance, *distance);
      }
    }
    if (f.trackPredictedMinDistance) {
      if (std::optional<double> const distance = f.filter->PredictedMinDistance()) {
        f.predictedMinDistance = std::min(f.predictedMinDistance, *distance);
      }
    }
    // A reference input's velocities and accelerations follow its positions.
    if (f.width >= 3 * f.dofs) {
      std::copy(f.velocities.begin(), f.velocities.end(), out.begin() + f.dofs);
      std::copy(f.accelerations.begin(), f.accelerations.end(), out.begin() + 2 * f.dofs);
    }
  }
  return {_filtered.data(), _filtered.size()};
}

void ActionManager::Apply(
    Span<float const> action,
    int step,
    CurrentInputFn const& current,
    Span<std::vector<real>> inputs,
    int substep) {
  float const* cursor = action.data();
  for (Term& term : _terms) {
    Span<float const> const values{cursor, static_cast<std::size_t>(term.width)};
    cursor += term.width;
    if (term.stream) {
      WriteStream(*term.stream, substep, inputs[term.controller]);
    } else if (term.posture) {
      ApplyPosture(*term.posture, term.controller, values, substep);
    } else if (term.slice) {
      if (substep && !term.substeps) {
        continue;
      }
      if (term.slice->Anchored()) {
        term.slice->ApplyAnchored(values, term.start, inputs[term.controller]);
        continue;
      }
      // The anchor replaces the held positions; one that can't be had leaves them.
      std::vector<real>& held = inputs[term.controller];
      if (std::cmp_less_equal(term.width, held.size()) && FilterAnchor(term, _anchor)) {
        std::copy(_anchor.begin(), _anchor.end(), held.begin());
      }
      _current.clear();
      if (substep || term.slice->ReadsCurrent()) {
        current(term.controller, _current);
      }
      if (term.slice->Shaped()) {
        term.slice->ApplyShaped(
            values,
            step,
            {_current.data(), _current.size()},
            inputs[term.controller],
            DrawNormals(term.place, step, term.slice->NoiseWidth()));
      } else {
        term.bound = term.slice->Apply(
            values, step, {_current.data(), _current.size()}, inputs[term.controller]);
      }
    } else if (!substep) {
      // A reference input: positions, velocities, accelerations, efforts.
      JointCommand const& command = term.command;
      int const first =
          command.target == JointCommand::Target::Velocity ? command.dofs : 3 * command.dofs;
      std::vector<real>& input = inputs[term.controller];
      for (int i = 0; i < command.dofs; ++i) {
        real const a = !command.clipEach.empty()
            ? std::clamp<real>(values[i], -command.clipEach[i], command.clipEach[i])
            : command.clip ? std::clamp<real>(values[i], -*command.clip, *command.clip)
                           : values[i];
        input[first + i] = a * command.scale[i];
      }
    }
  }
}

} // namespace superdex::lab
