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

#include <superdex/control/controller_qp.h>

#include <cmath>
#include <utility>

namespace superdex::control {
namespace {

bool IsJointVector(Eigen::VectorXd const& value, Eigen::Index joints) {
  return value.size() == joints && value.allFinite() && (value.array() >= 0.0).all();
}

} // namespace

bool AreValidQpWeights(QpSettings const& settings, Eigen::Index joints) {
  return IsJointVector(settings.accelerationWeights, joints) &&
      IsJointVector(settings.effortWeights, joints) &&
      IsJointVector(settings.effortSmoothing, joints);
}

std::string ValidateQpSettings(QpSettings const& settings, RobotModel const& model) {
  Eigen::Index const joints = model.ControlledCount();
  if (!AreValidQpWeights(settings, joints) || !IsJointVector(settings.positionMargin, joints) ||
      !IsJointVector(settings.velocityMargin, joints) ||
      (settings.maxEffortRate.size() != 0 && !IsJointVector(settings.maxEffortRate, joints))) {
    return "QP weights, margins, and maxEffortRate need one finite, nonnegative value per "
           "controlled joint";
  }
  if (!std::isfinite(settings.controlPeriod) || settings.controlPeriod <= 0.0) {
    return "QP controlPeriod must be positive";
  }
  if (!std::isfinite(settings.velocityHorizon) || settings.velocityHorizon < 0.0) {
    return "QP velocityHorizon must be finite and nonnegative";
  }
  if (!model.Limits().velocity.allFinite() || (model.Limits().velocity.array() <= 0.0).any()) {
    return "The model needs finite, positive velocity limits (URDF or overrides)";
  }
  return {};
}

ControllerQp::ControllerQp(
    QpDimensions dimensions,
    QpSettings settings,
    RobotModel const& model,
    Eigen::VectorXd const& effortLimit)
    : _settings(std::move(settings)),
      _config(dimensions),
      _input(dimensions),
      _output(dimensions),
      _capture(dimensions),
      _captures(_settings.captureCapacity, _capture) {
  _config.effortLower = -effortLimit;
  _config.effortUpper = effortLimit;
  _config.velocityLower = -model.Limits().velocity;
  _config.velocityUpper = model.Limits().velocity;
  _config.positionMargin = _settings.positionMargin;
  _config.velocityMargin = _settings.velocityMargin;
  _config.positionPreview = _settings.positionPreview;
  _config.velocityHorizon = _settings.velocityHorizon;
  _config.activeSetSolver = _settings.activeSetSolver;
  _config.solver = _settings.solver;
  _input.positionLower = model.Limits().positionLower;
  _input.positionUpper = model.Limits().positionUpper;
  _input.maxEffortChange.setZero();
  _input.dt = _settings.controlPeriod;
  if (_settings.maxEffortRate.size() != 0) {
    _input.maxEffortChange = _settings.maxEffortRate * _settings.controlPeriod;
  }
}

Status ControllerQp::Configure(
    QpSettings const& weights,
    Eigen::Ref<Eigen::VectorXd const> taskWeights,
    Eigen::Ref<Eigen::VectorXd const> secondaryWeights) {
  _config.taskWeights = taskWeights;
  _config.secondaryWeights = secondaryWeights;
  _config.accelerationWeights = weights.accelerationWeights;
  _config.effortWeights = weights.effortWeights;
  _config.effortSmoothingWeights = weights.effortSmoothing / _settings.controlPeriod;
  if (Status const status = _solver.Configure(_config); status != Status::Ok) {
    if (_solver.IsConfigured()) {
      _config = _solver.Config();
    }
    return status;
  }
  _settings.accelerationWeights = weights.accelerationWeights;
  _settings.effortWeights = weights.effortWeights;
  _settings.effortSmoothing = weights.effortSmoothing;
  return Status::Ok;
}

Status ControllerQp::SetControlPeriod(double period) {
  if (!std::isfinite(period) || period <= 0.0) {
    return Status::InvalidConfig;
  }
  bool const changed = period != _settings.controlPeriod;
  _settings.controlPeriod = period;
  _input.dt = period;
  if (_settings.maxEffortRate.size() != 0) {
    _input.maxEffortChange = _settings.maxEffortRate * period;
  }
  if (!changed || !_solver.IsConfigured()) {
    return Status::Ok;
  }
  _config.effortSmoothingWeights = _settings.effortSmoothing / period;
  return _solver.Configure(_config);
}

void ControllerQp::Reset() {
  _solver.Reset();
  _hasPreviousEffort = false;
}

Status ControllerQp::Solve(ModelWorkspace const& model, RobotState const& state) {
  _input.q = state.q;
  _input.dq = state.dq;
  // Position-dependent velocity limits at the measured position; without them the configured
  // constant limits alone bind.
  if (JointLimits const& limits = model.Model().Limits(); !limits.velocityEnvelope.Empty()) {
    for (Eigen::Index joint = 0; joint < state.q.size(); ++joint) {
      _input.velocityLower[joint] = VelocityLower(limits, joint, state.q[joint]);
      _input.velocityUpper[joint] = VelocityUpper(limits, joint, state.q[joint]);
    }
  }
  _input.massMatrix = model.MassMatrix();
  _input.biasEffort = model.Bias();
  _input.actuatorEffort = model.ActuatorGravity();
  _input.hasPreviousEffort = _hasPreviousEffort;
  _input.limitEffortChange = _settings.maxEffortRate.size() != 0 && _hasPreviousEffort;

  // Without the warm start a capture would not replay bit-exactly, so it is skipped.
  bool const capturing =
      _captures.Capacity() > 0 && _solver.GetWarmStart(_capture.warmStart) == Status::Ok;
  Status const status = _solver.Step(_input, _output);
  if (capturing &&
      (status != Status::Ok || _output.diagnostics.quality != QpSolveQuality::Solved ||
       _output.diagnostics.osqpFallback)) {
    _capture.time = state.time;
    _capture.config = _solver.Config();
    _capture.input = _input;
    _capture.status = status;
    _capture.output = _output;
    (void)_captures.TryPush(_capture);
  }
  if (status != Status::Ok) {
    // A failed solve must not warm-start or smooth the next one.
    Reset();
    return status;
  }
  _input.previousEffort = _output.effort;
  _hasPreviousEffort = true;
  return Status::Ok;
}

} // namespace superdex::control
