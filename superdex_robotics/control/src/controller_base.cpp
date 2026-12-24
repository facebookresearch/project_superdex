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

#include <superdex/control/controller_base.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace superdex::control {
namespace {

bool IsFiniteCommand(RobotCommand const& command, Eigen::Index joints) {
  auto ok = [joints](Eigen::VectorXd const& value) {
    return value.size() == joints && value.allFinite();
  };
  return ok(command.position) && ok(command.velocity) && ok(command.acceleration) &&
      ok(command.effort) && ok(command.stiffness) && ok(command.damping);
}

void PrepareCommand(RobotCommand& command, Eigen::Index joints, double time) {
  if (command.effort.size() != joints) {
    command = RobotCommand{joints};
  }
  command.SetZero();
  command.time = time;
}

} // namespace

ControllerBase::ControllerBase(std::shared_ptr<RobotModel const> model, ControllerBaseConfig config)
    : _workspace(model),
      _config(std::move(config)),
      _effortLimit(_config.effortLimitScale * model->Limits().effort),
      _holdPosition(Eigen::VectorXd::Zero(model->ControlledCount())),
      _holdAcceleration(Eigen::VectorXd::Zero(model->ControlledCount())),
      _lastValidGravity(Eigen::VectorXd::Zero(model->ControlledCount())),
      _lastValidActuatorGravity(Eigen::VectorXd::Zero(model->ControlledCount())),
      _log(_config.logCapacity, model->ControlledCount()) {
  _lastValidState.q = Eigen::VectorXd::Zero(model->ControlledCount());
  _lastValidState.dq = Eigen::VectorXd::Zero(model->ControlledCount());
  _lastValidState.qPassive = Eigen::VectorXd::Zero(model->PassiveCount());
  _lastValidState.dqPassive = Eigen::VectorXd::Zero(model->PassiveCount());
}

ControllerBase::~ControllerBase() = default;

bool ControllerBase::IsValid(ControllerBaseConfig const& config, RobotModel const& model) {
  Eigen::Index const joints = model.ControlledCount();
  bool const effortLimitsOk = model.Limits().effort.allFinite() &&
      (model.Limits().effort.array() > 0.0).all() && std::isfinite(config.effortLimitScale) &&
      config.effortLimitScale > 0.0 && config.effortLimitScale <= 1.0;
  bool const holdGainsOk = config.faultPolicy != FaultPolicy::HoldPosition ||
      (config.holdStiffness.size() == joints && config.holdDamping.size() == joints &&
       config.holdStiffness.allFinite() && config.holdDamping.allFinite() &&
       (config.holdStiffness.array() >= 0.0).all() && (config.holdDamping.array() >= 0.0).all());
  bool const brakeGainsOk = config.faultPolicy != FaultPolicy::Brake ||
      (config.holdDamping.size() == joints && config.holdDamping.allFinite() &&
       (config.holdDamping.array() >= 0.0).all());
  return effortLimitsOk && holdGainsOk && brakeGainsOk;
}

Status ControllerBase::Reset(RobotState const& measured) {
  _diagnostics = ControllerDiagnostics{};
  _isReset = false;
  if (Status const status = _workspace.Update(measured); status != Status::Ok) {
    _diagnostics.status = status;
    return status;
  }
  CacheWorkspace();
  _lastValidState = measured;
  _hasLastValidState = true;
  OnReset(measured);
  _isReset = true;
  return Status::Ok;
}

Status
ControllerBase::SetTaskGoal(int32_t /*task*/, pinocchio::SE3 const& /*pose*/, double /*time*/) {
  return Status::InvalidConfig;
}

Status ControllerBase::Update(RobotState const& state, RobotCommand& command) {
  auto const start = std::chrono::steady_clock::now();
  Eigen::Index const joints = Model().ControlledCount();
  PrepareCommand(command, joints, state.time);
  ++_diagnostics.tick;

  Status const updateStatus = _workspace.Update(state);
  Status status = updateStatus;
  if (updateStatus != Status::Ok) {
    if (_hasLastValidState && _workspace.Update(_lastValidState) == Status::Ok) {
      CacheWorkspace();
      if (std::isfinite(state.time)) {
        _lastValidState.time = state.time;
      }
      if (_config.faultPolicy == FaultPolicy::HoldPosition && _diagnostics.faultLatched) {
        CommandHold(_lastValidState, command);
        status = Status::FaultLatched;
      } else {
        status = Fail(updateStatus, _lastValidState, command);
      }
    } else {
      CommandLastValidGravity(command);
      _diagnostics.faultCause = updateStatus;
      if (_config.faultPolicy == FaultPolicy::HoldPosition && _hasLastValidState) {
        _diagnostics.faultLatched = true;
        _holdPosition = _lastValidState.q;
        status = Status::FaultLatched;
      }
    }
  } else {
    CacheWorkspace();
    _lastValidState = state;
    _hasLastValidState = true;
  }

  if (updateStatus == Status::Ok && _diagnostics.faultLatched) {
    CommandHold(state, command);
    status = Status::FaultLatched;
  } else if (updateStatus == Status::Ok) {
    status = _isReset ? ComputeCommand(state, command) : Status::InvalidState;
    if (status == Status::Ok && !IsFiniteCommand(command, joints)) {
      status = Status::ModelFailure;
    }
    if (status == Status::Ok) {
      if (ClampEffort(command.effort) > _clampCountTolerance) {
        ++_diagnostics.effortClampedTicks;
      }
      _log.Push(command);
    } else {
      status = Fail(status, state, command);
    }
  }

  _diagnostics.status = status;
  _diagnostics.computeSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return status;
}

void ControllerBase::CacheWorkspace() {
  _lastValidGravity = _workspace.Gravity();
  _lastValidActuatorGravity = _workspace.ActuatorGravity();
}

void ControllerBase::CommandLastValidGravity(RobotCommand& command) const {
  command.effort = _lastValidGravity.cwiseMax(-_effortLimit - _lastValidActuatorGravity)
                       .cwiseMin(_effortLimit - _lastValidActuatorGravity);
}

Status ControllerBase::Fail(Status cause, RobotState const& state, RobotCommand& command) {
  PrepareCommand(command, Model().ControlledCount(), state.time);
  if (_config.faultPolicy == FaultPolicy::Brake) {
    _holdAcceleration = -_config.holdDamping.cwiseProduct(state.dq);
    command.effort.noalias() = _workspace.MassMatrix() * _holdAcceleration;
    command.effort += _workspace.Bias();
    ClampEffort(command.effort);
    if (!command.effort.allFinite()) {
      command.effort = _workspace.Gravity();
      ClampEffort(command.effort);
    }
    command.acceleration = _holdAcceleration;
    _diagnostics.faultCause = cause;
    return cause;
  }
  if (_config.faultPolicy == FaultPolicy::ReturnError) {
    command.effort = _workspace.Gravity();
    ClampEffort(command.effort);
    _diagnostics.faultCause = cause;
    return cause;
  }
  _diagnostics.faultLatched = true;
  _diagnostics.faultCause = cause;
  _holdPosition = state.q;
  CommandHold(state, command);
  return Status::FaultLatched;
}

/* Runs only after an Ok model update, which rejects non-finite state, mass matrix, and bias, so
 * with the validated hold gains the effort is finite. */
void ControllerBase::CommandHold(RobotState const& state, RobotCommand& command) {
  _holdAcceleration = _config.holdStiffness.cwiseProduct(_holdPosition - state.q) -
      _config.holdDamping.cwiseProduct(state.dq);
  command.effort.noalias() = _workspace.MassMatrix() * _holdAcceleration;
  command.effort += _workspace.Bias();
  ClampEffort(command.effort);
  if (!command.effort.allFinite()) {
    command.effort.setZero();
  }
  command.acceleration = _holdAcceleration;
  command.position = _holdPosition;
}

double ControllerBase::ClampEffort(Eigen::VectorXd& effort) const {
  Eigen::VectorXd const& actuator = _workspace.ActuatorGravity();
  double largestChange = 0.0;
  for (Eigen::Index index = 0; index < effort.size(); ++index) {
    double const lower = -_effortLimit[index] - actuator[index];
    double const upper = _effortLimit[index] - actuator[index];
    double const value = std::clamp(effort[index], lower, upper);
    largestChange = std::max(largestChange, std::abs(value - effort[index]));
    effort[index] = value;
  }
  return largestChange;
}

} // namespace superdex::control
