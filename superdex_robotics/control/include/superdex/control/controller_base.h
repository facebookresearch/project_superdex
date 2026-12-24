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

#include <superdex/control/controller_log.h>
#include <superdex/control/robot_model.h>
#include <superdex/control/robot_types.h>
#include <superdex/control/status.h>

#include <Eigen/Core>

#include <cstdint>
#include <memory>

namespace superdex::control {

/* @brief What Update does after a failure. */
enum class FaultPolicy : uint8_t {
  /* Report the failure and command gravity compensation only. Simulation uses this to end the
   * episode. */
  ReturnError,
  /* Latch a bounded joint hold at the configuration where the fault occurred, using the same model
   * and gravity ownership as normal control, until Reset. Hardware uses this. */
  HoldPosition,
  /* Report the failure, as ReturnError, but command a brake rather than gravity alone: each joint
   * decelerates toward rest, qdd = -holdDamping .* dq through the mass matrix, within the effort
   * limits. Nothing latches; the next step runs normally. Opt-in. */
  Brake,
};

struct ControllerBaseConfig {
  FaultPolicy faultPolicy = FaultPolicy::ReturnError;
  /* Joint-hold gains, applied through the mass matrix: qdd = holdStiffness .* (q_hold - q) -
   * holdDamping .* dq. Required for HoldPosition; Brake uses holdDamping. [1/s^2], [1/s] */
  Eigen::VectorXd holdStiffness;
  Eigen::VectorXd holdDamping;
  /* The motor torque (the command plus the gravity an actuator adds after it, see
   * ActuatorModelConfig) is kept within effortLimitScale times the model effort limits. */
  double effortLimitScale = 0.9;
  /* Records per log queue; zero disables logging. */
  size_t logCapacity = 0;
};

struct ControllerDiagnostics {
  Status status = Status::Ok;
  bool faultLatched = false;
  /* The failure that latched the hold, or Ok. */
  Status faultCause = Status::Ok;
  uint64_t tick = 0;
  /* Successful updates whose command the effort limits clamped (by more than the QP's constraint
   * tolerance for QP controllers). While clamped, the command no longer follows the controller's
   * law. */
  uint64_t effortClampedTicks = 0;
  double computeSeconds = 0.0;
};

/* @brief Shared update pipeline for every controller.
 *
 * Update validates the state, runs the model pass, asks the derived controller for a command,
 * validates and clamps it, and applies the fault policy. Derived controllers implement only
 * ComputeCommand and OnReset. Update and Reset are real-time safe; Update is allocation-free once
 * the command has been sized with RobotCommand(Model().ControlledCount()). */
class ControllerBase {
 public:
  virtual ~ControllerBase();
  ControllerBase(ControllerBase const&) = delete;
  ControllerBase& operator=(ControllerBase const&) = delete;
  ControllerBase(ControllerBase&&) = delete;
  ControllerBase& operator=(ControllerBase&&) = delete;

  [[nodiscard]] virtual CommandMode GetCommandMode() const = 0;

  /* @brief Restarts from the measured state: references hold (or brake to) it and any fault latch
   * clears. Call on activation and on episode reset. */
  [[nodiscard]] Status Reset(RobotState const& measured);

  /* @brief Computes the command for state. After a valid model state is available, the command is
   * safe to send: on failure it is the hold or last-valid gravity command described by FaultPolicy,
   * and the returned status says why. Before any valid state, no gravity estimate is available.
   * Updating before the first successful Reset is a failure (InvalidState). */
  [[nodiscard]] Status Update(RobotState const& state, RobotCommand& command);

  /* @brief For controllers that track poses: the goal of task, in the model root frame, from the
   * next Update. Other controllers refuse it with InvalidConfig. Call on the control thread.
   * Real-time safe. */
  [[nodiscard]] virtual Status SetTaskGoal(int32_t task, pinocchio::SE3 const& pose, double time);

  [[nodiscard]] ControllerDiagnostics const& Diagnostics() const {
    return _diagnostics;
  }
  [[nodiscard]] RobotModel const& Model() const {
    return _workspace.Model();
  }
  /* @brief Adapters use this to set gravity and to query frames after Update. */
  [[nodiscard]] ModelWorkspace& Workspace() {
    return _workspace;
  }
  [[nodiscard]] ControllerLog& Log() {
    return _log;
  }

 protected:
  ControllerBase(std::shared_ptr<RobotModel const> model, ControllerBaseConfig config);

  /* @brief Validates the base configuration; derived factories call this before construction. */
  [[nodiscard]] static bool IsValid(ControllerBaseConfig const& config, RobotModel const& model);

  /* The workspace is already updated for state; command arrives zeroed, sized, and stamped. */
  [[nodiscard]] virtual Status ComputeCommand(RobotState const& state, RobotCommand& command) = 0;
  /* The workspace is already updated for measured. */
  virtual void OnReset(RobotState const& measured) = 0;

  [[nodiscard]] Eigen::VectorXd const& EffortLimit() const {
    return _effortLimit;
  }
  /* @brief Clamps up to tolerance are not counted in effortClampedTicks: a QP may return effort
   * that far past a bound after handling the saturation itself. */
  void SetClampCountTolerance(double tolerance) {
    _clampCountTolerance = tolerance;
  }

 private:
  [[nodiscard]] Status Fail(Status cause, RobotState const& state, RobotCommand& command);
  void CacheWorkspace();
  void CommandLastValidGravity(RobotCommand& command) const;
  /* Clamps a command so that it plus the actuator's gravity stays within the effort limits.
   * Returns the largest change of any entry. */
  double ClampEffort(Eigen::VectorXd& effort) const;
  void CommandHold(RobotState const& state, RobotCommand& command);

  ModelWorkspace _workspace;
  ControllerBaseConfig _config;
  Eigen::VectorXd _effortLimit;
  double _clampCountTolerance = 0.0;
  Eigen::VectorXd _holdPosition;
  Eigen::VectorXd _holdAcceleration;
  Eigen::VectorXd _lastValidGravity;
  Eigen::VectorXd _lastValidActuatorGravity;
  RobotState _lastValidState;
  ControllerLog _log;
  ControllerDiagnostics _diagnostics;
  bool _isReset = false;
  bool _hasLastValidState = false;
};

} // namespace superdex::control
