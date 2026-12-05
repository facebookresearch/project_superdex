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

#include <superdex/control/status.h>

#include <Eigen/Core>

#include <cstdint>
#include <memory>

namespace superdex::control {

struct QpDimensions {
  int32_t jointCount = 0;
  int32_t taskDimension = 0;

  friend constexpr bool operator==(QpDimensions left, QpDimensions right) {
    return left.jointCount == right.jointCount && left.taskDimension == right.taskDimension;
  }
  friend constexpr bool operator!=(QpDimensions left, QpDimensions right) {
    return !(left == right);
  }
};

/* The solve's settings. The active-set solver reads only constraintViolationTolerance; the others
 * are OSQP's, used only by the offline reference (activeSetSolver false). */
struct QpSolverSettings {
  double epsAbs = 1e-7;
  double epsRel = 1e-8;
  /* Initial ADMM step; with adaptiveRho, OSQP re-tunes it every 25 iterations. */
  double rho = 0.1;
  int32_t maxIterations = 1000;
  bool adaptiveRho = true;
  /* A non-converged (inaccurate or iteration-limited) solution is accepted only when both
   * residuals are at or below this value. */
  double inaccurateResidualTolerance = 1e-4;
  /* Maximum accepted violation of any hard constraint by the returned solution. */
  double constraintViolationTolerance = 1e-5;
};

struct QpConfig {
  explicit QpConfig(QpDimensions dimensions);

  QpDimensions dimensions;
  Eigen::VectorXd taskWeights; /* taskDimension */
  Eigen::VectorXd secondaryWeights; /* jointCount */
  Eigen::VectorXd accelerationWeights; /* jointCount */
  Eigen::VectorXd effortWeights; /* jointCount */
  /* Penalizes the change from the previous command; unused when no previous effort is given. */
  Eigen::VectorXd effortSmoothingWeights; /* jointCount */

  /* Bounds on the motor torque: the command plus QpInput::actuatorEffort. */
  Eigen::VectorXd effortLower;
  Eigen::VectorXd effortUpper;
  Eigen::VectorXd velocityLower;
  Eigen::VectorXd velocityUpper;
  /* Kept free inside the previewed position limits and the velocity limits. */
  Eigen::VectorXd positionMargin;
  Eigen::VectorXd velocityMargin;
  /* Horizon [s] over which the current velocity and acceleration must keep the joint inside its
   * position limits minus positionMargin. */
  double positionPreview = 0.2;
  /* Horizon [s] over which the acceleration must bring the velocity back inside its limits minus
   * velocityMargin; the step dt when shorter. One step demands that a velocity measured past the
   * limit be undone within dt, which the effort limits may not allow, and which a robot whose
   * torque takes effect only after several steps cannot follow. */
  double velocityHorizon = 0.0;

  /* The exact dense active-set method (DenseActiveSetQp), the controllers' only solver: controller
   * specs refuse false. A solve it cannot finish (a Hessian that is not positive definite after
   * rounding, or its iteration limit) brakes (QpDiagnostics::braked), where OSQP used to take
   * over; rows that admit no acceleration return Infeasible as before.
   * False solves with OSQP's ADMM, kept only as an offline reference for tests and tools. */
  bool activeSetSolver = true;
  /* Braking steps in a row after which Step returns SolverFailed, the controller's fault path,
   * instead of braking again. */
  int32_t maxConsecutiveBrakes = 10;
  QpSolverSettings solver;
};

struct QpInput {
  explicit QpInput(QpDimensions dimensions);

  QpDimensions dimensions;
  Eigen::VectorXd q;
  Eigen::VectorXd dq;
  Eigen::VectorXd positionLower;
  Eigen::VectorXd positionUpper;
  /* This step's velocity limits (e.g. position-dependent ones), lower <= 0 <= upper, applied with
   * QpConfig::velocityLower and velocityUpper: the tighter of the two binds. +-infinity by default.
   */
  Eigen::VectorXd velocityLower;
  Eigen::VectorXd velocityUpper;

  Eigen::MatrixXd massMatrix;
  Eigen::MatrixXd jacobian;
  Eigen::VectorXd desiredTaskAcceleration;
  /* Jdot * v, so that the task acceleration is jacobian * qdd + jacobianBias. */
  Eigen::VectorXd jacobianBias;
  Eigen::MatrixXd secondaryMatrix;
  Eigen::VectorXd secondaryTarget;
  /* Effort at zero acceleration: effort = massMatrix * qdd + biasEffort. */
  Eigen::VectorXd biasEffort;
  /* Effort the actuator adds after the command (e.g. libfranka's gravity compensation). The
   * effort limits bound command + actuatorEffort. */
  Eigen::VectorXd actuatorEffort;
  double dt = 0.001;

  bool hasPreviousEffort = false;
  Eigen::VectorXd previousEffort;
  /* Hard |effort - previousEffort| <= maxEffortChange per step; requires a previous effort. */
  bool limitEffortChange = false;
  Eigen::VectorXd maxEffortChange;
};

enum class QpSolveQuality : uint8_t {
  Solved,
  SolvedInaccurate,
  MaxIterations,
  /* OSQP did not run (the problem was rejected first) or returned no usable solution. */
  Failed,
};

struct QpDiagnostics {
  QpSolveQuality quality = QpSolveQuality::Solved;
  int32_t iterations = 0;
  double primalResidual = 0.0;
  double dualResidual = 0.0;
  double maxConstraintViolation = 0.0;
  bool effortLimitActive = false;
  bool effortChangeLimitActive = false;
  bool velocityLimitActive = false;
  bool positionLimitActive = false;
  /* Always false: nothing falls back to OSQP. */
  bool osqpFallback = false;
  /* The active-set solve failed and Step braked: each joint decelerates toward rest as hard as the
   * step's acceleration bounds allow, with the effort clamped to its bounds. */
  bool braked = false;
  /* Braking steps in a row, this one included, and in all since Configure. */
  int32_t consecutiveBrakes = 0;
  int64_t totalBrakes = 0;
};

struct QpOutput {
  explicit QpOutput(QpDimensions dimensions);

  QpDimensions dimensions;
  Eigen::VectorXd acceleration;
  Eigen::VectorXd effort;
  QpDiagnostics diagnostics;
};

/* @brief The solver state carried from one solve to the next. */
struct QpWarmStart {
  explicit QpWarmStart(QpDimensions dimensions);

  Eigen::VectorXd primal; /* jointCount */
  Eigen::VectorXd dual; /* 2 * jointCount */
  /* OSQP's current step size, including adaptive-rho updates. */
  double rho = 0.0;
  /* OSQP's variable and cost scaling from the previous update. The next update rescales the linear
   * cost through them before recomputing the scaling, so a bit-exact replay needs them. */
  Eigen::VectorXd primalScaling; /* jointCount */
  double costScaling = 1.0;
};

/* @brief Weighted acceleration-level QP for a fixed-base, fully actuated robot with scalar joints.
 *
 * With z = qdd and effort = M z + biasEffort, it minimizes
 *
 *   ||J z + jacobianBias - desiredTaskAcceleration||^2_Wtask
 *   + ||secondaryMatrix z - secondaryTarget||^2_Wsecondary
 *   + ||z||^2_Wacceleration + ||effort||^2_Weffort + ||effort - previousEffort||^2_Wsmoothing
 *
 * subject to hard limits on the motor torque (the effort plus the effort the actuator adds),
 * optional effort-change limits, and acceleration bounds that keep the velocity after
 * max(dt, velocityHorizon), the next-step position, and the previewed position inside their limits.
 * Limits that leave no acceleration and effort return Status::Infeasible.
 *
 * Configure allocates and sets up both solvers; Step only updates and solves the fixed-size
 * problem, so it is real-time safe. Step writes acceleration and effort only after the solution
 * passes every check; the diagnostics always describe the attempt, including a rejected one. */
class AccelerationQp {
 public:
  AccelerationQp();
  ~AccelerationQp();
  AccelerationQp(AccelerationQp const&) = delete;
  AccelerationQp& operator=(AccelerationQp const&) = delete;
  AccelerationQp(AccelerationQp&&) = delete;
  AccelerationQp& operator=(AccelerationQp&&) = delete;

  /* @brief Validates the configuration and applies it. When only weights, limits, or acceptance
   * tolerances change, the solver and its warm start are kept; otherwise OSQP is set up again
   * (allocates). On failure the previous configuration stays active. */
  [[nodiscard]] Status Configure(QpConfig const& config);

  [[nodiscard]] Status Step(QpInput const& input, QpOutput& output);

  /* @brief Clears the warm start and restores the configured initial rho. */
  void Reset();

  /* @brief Copies the warm start the next Step will use. Allocation-free when out is sized. */
  [[nodiscard]] Status GetWarmStart(QpWarmStart& out) const;
  /* @brief Installs a warm start, e.g. a captured one, so the next Step repeats a recorded solve.
   * Changing rho refactors the KKT system. */
  [[nodiscard]] Status SetWarmStart(QpWarmStart const& warmStart);

  [[nodiscard]] bool IsConfigured() const;
  /* @brief The active configuration; an empty (zero-dimension) QpConfig until Configure first
   * succeeds. */
  [[nodiscard]] QpConfig const& Config() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> _impl;
};

} // namespace superdex::control
