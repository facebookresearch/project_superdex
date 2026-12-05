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

#include <superdex/control/acceleration_qp.h>
#include <superdex/control/qp_capture.h>
#include <superdex/control/robot_model.h>
#include <superdex/control/spsc_queue.h>

#include <Eigen/Core>

#include <cstddef>
#include <string>

namespace superdex::control {

/* @brief Everything about an AccelerationQp solve that is not the task: the objective weights
 * besides the task's, the hard-limit margins, the step, and the solver. Every QP controller shares
 * it, and the spec writes it with the same keys under osc_qp and jsc.qp. */
struct QpSettings {
  Eigen::VectorXd accelerationWeights;
  Eigen::VectorXd effortWeights;
  /* Penalty on the change from the previous successful command (skipped after a reset or fault),
   * per second [s]: each solve weighs ||effort - previousEffort||^2 by effortSmoothing /
   * controlPeriod, so the smoothing lasts the same time at any control rate. */
  Eigen::VectorXd effortSmoothing;
  /* Hard margins inside the model position and velocity limits, and the position preview horizon.
   */
  Eigen::VectorXd positionMargin; /* [rad] */
  Eigen::VectorXd velocityMargin; /* [rad/s] */
  double positionPreview = 0.2; /* [s] */
  /* Horizon over which a velocity past its limit must be brought back (QpConfig::velocityHorizon);
   * 0, or anything below controlPeriod, is one step. [s] */
  double velocityHorizon = 0.0;
  /* Optional hard limit on effort change, as a rate [Nm/s]; empty disables it. */
  Eigen::VectorXd maxEffortRate;
  /* Step used by the one-step velocity and position constraints, the effort-rate limit, and the
   * effort smoothing. A nominal value keeps the solve identical regardless of scheduling jitter. */
  double controlPeriod = 1e-3;
  /* QpConfig::activeSetSolver: the exact active-set solver; specs refuse false. */
  bool activeSetSolver = true;
  QpSolverSettings solver;
  /* Queue length for QP captures, taken whenever a solve fails, is not fully converged, or falls
   * back to OSQP, so it can be replayed offline (see QpCapture). Zero disables capturing. */
  size_t captureCapacity = 0;
};

/* @brief Checks settings against the model; returns an empty string when they fit. */
[[nodiscard]] std::string ValidateQpSettings(QpSettings const& settings, RobotModel const& model);

/* @brief The live-tunable part of QpSettings (the three objective weights). Allocation-free. */
[[nodiscard]] bool AreValidQpWeights(QpSettings const& settings, Eigen::Index joints);

/* @brief One controller's AccelerationQp and everything around it that does not depend on the task.
 *
 * It builds the QP configuration from QpSettings, the model limits, and the controller's effort
 * limit; fills the model terms (mass matrix, bias, actuator effort, state) each solve; carries the
 * previous effort for smoothing and the effort-rate limit; resets the warm start and smoothing
 * after a failed solve; and captures anomalous solves. A controller fills only its task through
 * Task() (the Jacobian, its bias, the desired task acceleration, and the optional secondary
 * objective) and sets the task and secondary weights through Configure. Everything after
 * construction is allocation-free. */
class ControllerQp {
 public:
  /* Settings must have passed ValidateQpSettings; call Configure before the first Solve. */
  ControllerQp(
      QpDimensions dimensions,
      QpSettings settings,
      RobotModel const& model,
      Eigen::VectorXd const& effortLimit);

  /* @brief Applies taskWeights, secondaryWeights, and the objective weights of weights. On failure
   * the previous configuration stays active (and the settings unchanged). */
  [[nodiscard]] Status Configure(
      QpSettings const& weights,
      Eigen::Ref<Eigen::VectorXd const> taskWeights,
      Eigen::Ref<Eigen::VectorXd const> secondaryWeights);

  /* @brief Changes the step; the smoothing weight, which is per second, follows. */
  [[nodiscard]] Status SetControlPeriod(double period);

  /* @brief Clears the warm start and the previous effort, e.g. on reset or after a failure. */
  void Reset();

  /* @brief The task rows of the next solve: jacobian, jacobianBias, desiredTaskAcceleration,
   * secondaryMatrix, secondaryTarget. */
  [[nodiscard]] QpInput& Task() {
    return _input;
  }

  /* @brief Solves with the model terms of the updated workspace. On failure the warm start and
   * smoothing are reset and the output is left unchanged. */
  [[nodiscard]] Status Solve(ModelWorkspace const& model, RobotState const& state);

  [[nodiscard]] QpOutput const& Output() const {
    return _output;
  }
  [[nodiscard]] QpSettings const& Settings() const {
    return _settings;
  }
  /* @brief Captured anomalous solves; drain from one non-real-time thread. Pushing copies into
   * preallocated slots, and a full queue drops the capture. */
  [[nodiscard]] SpscQueue<QpCapture>& Captures() {
    return _captures;
  }

 private:
  QpSettings _settings;
  QpConfig _config;
  AccelerationQp _solver;
  QpInput _input;
  QpOutput _output;
  QpCapture _capture;
  SpscQueue<QpCapture> _captures;
  bool _hasPreviousEffort = false;
};

} // namespace superdex::control
