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

#include <superdex/control/diff_ik.h>

#include "collision_pairs.h"

#include <superdex/control/dense_qp.h>

#include <superdex/control/jerk_diff_ik.h>
#include <superdex/control/trajectory_id.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/explog.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <osqp.h>

#include <Eigen/Cholesky>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace superdex::control {
namespace {

// A solve is due once this little short of a full period has passed, so that a period that is a
// multiple of the control step is not missed by floating-point roundoff.
constexpr double kPeriodSlack = 1e-9;
// A bound counts as active in diagnostics when v is this close to it [rad/s].
constexpr double kActiveTolerance = 1e-6;
// Floor on the regularization of the task Gram matrix in the posture projector.
constexpr double kProjectorRegularization = 1e-9;
constexpr double kDefaultInfluence = 0.1;
// 2 (3 - 2 sqrt(2)); see DamperStepLimit.
constexpr double kFirstOrderDamperStepLimit = 0.3431457505076198;

bool IsPositive(double value) {
  return std::isfinite(value) && value > 0.0;
}

bool IsNonnegative(double value) {
  return std::isfinite(value) && value >= 0.0;
}

/* Empty, or one finite, nonnegative value per controlled joint. */
bool IsOptionalJointVector(Eigen::VectorXd const& value, Eigen::Index joints) {
  return value.size() == 0 ||
      (value.size() == joints && value.allFinite() && (value.array() >= 0.0).all());
}

/* value, or fallback on every joint when it is empty. */
Eigen::VectorXd PerJoint(Eigen::VectorXd const& value, Eigen::Index joints, double fallback) {
  return value.size() == 0 ? Eigen::VectorXd::Constant(joints, fallback) : value;
}

bool IsValidPose(pinocchio::SE3 const& pose) {
  Eigen::Matrix3d const& rotation = pose.rotation();
  return pose.translation().allFinite() && rotation.allFinite() &&
      (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() <= 1e-6 &&
      rotation.determinant() > 0.0;
}

std::string Format(double value) {
  std::array<char, 32> text{};
  std::snprintf(text.data(), text.size(), "%.3g", value);
  return text.data();
}

/* The largest speed toward a limit `gap` away from which steps of dt, decelerating by a dt each,
 * stop inside it: v^2 / 2a + v dt <= gap. Unlike sqrt(2 a gap), the bound one step later is always
 * within a dt of the current one, so it never asks for more than the acceleration limit. */
double BrakingSpeed(double acceleration, double dt, double gap) {
  double const step = acceleration * dt;
  return std::sqrt(step * step + 2.0 * acceleration * std::max(0.0, gap)) - step;
}

/* The largest dt v_max / D for which a damper bound v <= v_max (d - d_stop) / D, ridden every
 * solve, never carries d below d_stop. With the zero-order hold, x = d - d_stop follows
 * x_k+1 = (1 - r) x_k with r = dt v_max / D, so r <= 1. With the first-order hold the trapezoid
 * step also carries v_k-1: x_k+1 = (1 - r/2) x_k - (r/2) x_k-1, whose roots are real and positive
 * (no overshoot) only for r/2 <= 3 - 2 sqrt(2). */
double DamperStepLimit(DiffIkVelocityHold hold) {
  switch (hold) {
    case DiffIkVelocityHold::FirstOrder:
      return kFirstOrderDamperStepLimit;
    case DiffIkVelocityHold::ZeroOrder:
      return 1.0;
  }
  return 1.0;
}

/* s(d) = clamp((d - d_stop) / (d_infl - d_stop), 0, 1). */
double DamperScale(double distance, double stop, double influence) {
  return std::clamp((distance - stop) / (influence - stop), 0.0, 1.0);
}

std::string ValidateTasks(DiffIkConfig const& config) {
  if (config.tasks.empty()) {
    return "DiffIk needs at least one task";
  }
  for (DiffIkTaskConfig const& task : config.tasks) {
    if (!task.positionWeight.allFinite() || !task.orientationWeight.allFinite() ||
        (task.positionWeight.array() < 0.0).any() || (task.orientationWeight.array() < 0.0).any() ||
        !IsPositive(task.gain)) {
      return "DiffIk task '" + task.frame +
          "' needs finite, nonnegative weights and a positive gain";
    }
  }
  return {};
}

std::string ValidateCosts(DiffIkConfig const& config, Eigen::Index joints) {
  DiffIkPostureConfig const& posture = config.posture;
  if (!IsOptionalJointVector(posture.weight, joints) || !IsNonnegative(posture.gain) ||
      !IsNonnegative(config.damping)) {
    return "DiffIk posture weight (empty or one per controlled joint), posture gain, and damping "
           "must be finite and nonnegative";
  }
  bool const postureOnEveryJoint =
      posture.weight.size() == joints && (posture.weight.array() > 0.0).all();
  if (config.damping <= 0.0 && !postureOnEveryJoint) {
    return "DiffIk needs a positive damping or a positive posture weight on every joint, so that "
           "the QP has a unique solution";
  }
  if ((config.errorCap.translation && !IsPositive(*config.errorCap.translation)) ||
      (config.errorCap.rotation && !IsPositive(*config.errorCap.rotation))) {
    return "DiffIk error caps must be positive when set";
  }
  if (!IsNonnegative(config.singularity.threshold) || !IsNonnegative(config.singularity.damping)) {
    return "DiffIk singularity threshold and damping must be finite and nonnegative";
  }
  return {};
}

std::string ValidateJointLimits(DiffIkConfig const& config, RobotModel const& model) {
  DiffIkJointLimitConfig const& limits = config.jointLimits;
  Eigen::Index const joints = model.ControlledCount();
  JointLimits const& modelLimits = model.Limits();
  if (!modelLimits.velocity.allFinite() || (modelLimits.velocity.array() <= 0.0).any()) {
    return "DiffIk needs finite, positive velocity limits (URDF or overrides)";
  }
  if (!std::isfinite(config.velocityScale) || config.velocityScale <= 0.0 ||
      config.velocityScale > 1.0) {
    return "DiffIk velocity scale must be in (0, 1]";
  }
  Eigen::VectorXd const margin = PerJoint(limits.margin, joints, 0.0);
  if (!IsOptionalJointVector(limits.margin, joints) ||
      ((modelLimits.positionLower + margin).array() >= (modelLimits.positionUpper - margin).array())
          .any()) {
    return "DiffIk joint-limit margin must be empty or one nonnegative value per controlled joint "
           "that leaves part of each position range free";
  }
  Eigen::VectorXd const influence = PerJoint(limits.influence, joints, kDefaultInfluence);
  if (!IsOptionalJointVector(limits.influence, joints) || !IsNonnegative(limits.stopDistance) ||
      (influence.array() <= limits.stopDistance).any()) {
    return "DiffIk joint-limit influence must be empty or one value per controlled joint, each "
           "above a nonnegative stop distance";
  }
  if (!std::isfinite(limits.oneStepGain) || limits.oneStepGain <= 0.0 || limits.oneStepGain > 1.0) {
    return "DiffIk joint-limit one-step gain must be in (0, 1]";
  }
  double const period = 1.0 / config.solveRate;
  bool const firstOrder = config.velocityHold == DiffIkVelocityHold::FirstOrder;
  switch (limits.mode) {
    case DiffIkJointLimitMode::Damper: {
      double const stepLimit = DamperStepLimit(config.velocityHold);
      if ((period * modelLimits.velocity.array() >
           stepLimit * (influence.array() - limits.stopDistance))
              .any()) {
        return "DiffIk joint-limit damper needs dt v_max <= " + Format(stepLimit) +
            " (influence - stop distance) on every joint with this hold; raise the solve rate "
            "or the influence";
      }
      break;
    }
    case DiffIkJointLimitMode::OneStep:
      // The trapezoid step may pass the margin by up to dt |v_k-1| / 2 before the bound stops it.
      if (firstOrder && (margin.array() < 0.5 * period * modelLimits.velocity.array()).any()) {
        return "DiffIk one-step joint limits with the first-order hold need a margin of at least "
               "v_max dt / 2 on every joint";
      }
      break;
  }
  if (limits.maxAcceleration.size() != 0) {
    if (limits.maxAcceleration.size() != joints || !limits.maxAcceleration.allFinite() ||
        (limits.maxAcceleration.array() <= 0.0).any()) {
      return "DiffIk maximum acceleration must be empty or one finite, positive value per "
             "controlled joint";
    }
    if (firstOrder || config.collision.mode != DiffIkCollisionMode::Off ||
        !limits.couplings.empty()) {
      return "DiffIk maximum acceleration needs the zero-order hold and no collision or coupling "
             "rows";
    }
  }
  if (std::string error = ValidateJointCouplings(limits.couplings, joints); !error.empty()) {
    return error;
  }
  // The coupling rows follow the collision damper's dynamics.
  double const stepLimit = DamperStepLimit(config.velocityHold);
  for (DiffIkJointCoupling const& coupling : limits.couplings) {
    if (period * coupling.maxApproachSpeed > stepLimit * (coupling.influence - coupling.margin)) {
      return "DiffIk joint coupling needs dt max_approach_speed <= " + Format(stepLimit) +
          " (influence - margin) with this hold; raise the solve rate or lower the speed";
    }
  }
  return {};
}

std::string ValidateCollision(DiffIkConfig const& config) {
  DiffIkCollisionConfig const& collision = config.collision;
  if (collision.mode == DiffIkCollisionMode::Off) {
    return {};
  }
  if (!IsNonnegative(collision.safetyDistance) || !std::isfinite(collision.influenceDistance) ||
      collision.influenceDistance <= collision.safetyDistance || collision.maxActivePairs < 1 ||
      collision.geometry.pairs.empty()) {
    return "DiffIk collisions need 0 <= safety distance < influence distance, at least one row, "
           "and at least one pair";
  }
  if (collision.fastApproachRows &&
      (collision.mode != DiffIkCollisionMode::Damper ||
       collision.fastApproachDistance <= collision.influenceDistance ||
       !std::isfinite(collision.fastApproachDistance))) {
    return "DiffIk fast-approach rows extend the damper: they need the damper mode and a finite "
           "fast-approach distance above the influence distance";
  }
  if (collision.mode == DiffIkCollisionMode::Damper) {
    if (!IsPositive(collision.maxApproachSpeed)) {
      return "DiffIk collision maximum approach speed must be positive";
    }
    // The damper rows follow the joint-limit damper's dynamics with xi in place of v_max.
    double const stepLimit = DamperStepLimit(config.velocityHold);
    double const band = collision.influenceDistance - collision.safetyDistance;
    if (collision.maxApproachSpeed / config.solveRate > stepLimit * band) {
      return "DiffIk collision damper needs dt xi <= " + Format(stepLimit) +
          " (influence - safety distance) with this hold; raise the solve rate or lower the "
          "maximum approach speed";
    }
  }
  std::set<std::string, std::less<>> names;
  std::set<std::string, std::less<>> boxes;
  for (CollisionBody const& body : collision.geometry.bodies) {
    bool const box = body.shape == CollisionShape::Box;
    bool const sized = box ? body.halfExtents.allFinite() && body.halfExtents.minCoeff() > 0.0 &&
            std::abs(body.rotation.norm() - 1.0) <= 1e-6 && body.start == body.end
                           : IsPositive(body.radius);
    if (!sized || !body.start.allFinite() || !body.end.allFinite() ||
        !names.insert(body.name).second) {
      return "DiffIk collision body '" + body.name +
          "' needs a unique name, finite points, and a positive radius (a box: positive half " +
          "extents and a unit rotation)";
    }
    if (box) {
      boxes.insert(body.name);
    }
  }
  for (CollisionPair const& pair : collision.geometry.pairs) {
    if (boxes.count(pair.first) != 0 && boxes.count(pair.second) != 0) {
      return "DiffIk collision pair (" + pair.first + ", " + pair.second +
          ") has two boxes; box-box distance is not supported";
    }
  }
  return {};
}

std::string ValidateSolver(QpSolverSettings const& solver) {
  if (!IsPositive(solver.epsAbs) || !IsPositive(solver.epsRel) || !IsPositive(solver.rho) ||
      solver.maxIterations <= 0 || !IsPositive(solver.inaccurateResidualTolerance) ||
      !IsPositive(solver.constraintViolationTolerance)) {
    return "DiffIk solver settings must be positive";
  }
  if (10.0 * solver.epsAbs > solver.constraintViolationTolerance) {
    return "DiffIk solver epsAbs must be at least 10x below constraintViolationTolerance";
  }
  return {};
}

std::string ValidateConfig(DiffIkConfig const& config, RobotModel const& model) {
  if (!IsPositive(config.solveRate)) {
    return "DiffIk solve rate must be positive";
  }
  for (std::string error :
       {ValidateTasks(config),
        ValidateCosts(config, model.ControlledCount()),
        ValidateJointLimits(config, model),
        ValidateCollision(config),
        ValidateSolver(config.solver)}) {
    if (!error.empty()) {
      return error;
    }
  }
  return {};
}

/* min 1/2 v'Hv + g'v subject to lower <= [I; C] v <= upper, solved by OSQP on a dense
 * upper-triangular P and A = [I; C], where C holds one row per collision slot (none without
 * collisions). Each solve normalizes the objective by its largest term, which keeps OSQP's
 * tolerances relative to the problem's size (a large gain pushing against a bound otherwise
 * inflates its multiplier and stalls the absolute dual residual); the minimizer is unchanged, and
 * the warm-start duals are kept in unnormalized units. Setup allocates; after it, only values
 * change. */
class DenseQp {
 public:
  struct Result {
    Status status = Status::Ok;
    QpSolveQuality quality = QpSolveQuality::Failed;
    int32_t iterations = 0;
    double primalResidual = 0.0;
    double dualResidual = 0.0;
    /* The active-set solve failed and OSQP solved instead. */
    bool osqpFallback = false;
  };

  DenseQp(Eigen::Index variables, Eigen::Index rows, QpSolverSettings settings, bool activeSet)
      : _settings(settings),
        _activeSet(activeSet),
        _n(static_cast<c_int>(variables)),
        _rows(static_cast<c_int>(rows)),
        _pValues(variables * (variables + 1) / 2),
        _aValues(Eigen::VectorXd::Ones(variables * (1 + rows))),
        _linearCost(Eigen::VectorXd::Zero(variables)),
        _lower(Eigen::VectorXd::Zero(variables + rows)),
        _upper(Eigen::VectorXd::Zero(variables + rows)),
        _primal(Eigen::VectorXd::Zero(variables)),
        _dual(Eigen::VectorXd::Zero(variables + rows)),
        _scaledDual(Eigen::VectorXd::Zero(variables + rows)),
        _solution(Eigen::VectorXd::Zero(variables)),
        _hessian(Eigen::MatrixXd::Zero(variables, variables)),
        _gradient(Eigen::VectorXd::Zero(variables)),
        _constraintRows(Eigen::MatrixXd::Zero(rows, variables)),
        _exact(activeSet ? variables : 0, activeSet ? 2 * variables + rows : 0) {
    _lower.tail(_rows).setConstant(-OSQP_INFTY);
    _upper.tail(_rows).setConstant(OSQP_INFTY);
    if (_activeSet) {
      // Columns: v >= lower, -v >= -upper, then the rows.
      Eigen::MatrixXd const identity = Eigen::MatrixXd::Identity(variables, variables);
      _exact.Constraints().leftCols(variables) = identity;
      _exact.Constraints().middleCols(variables, variables) = -identity;
      _exact.DeclareBoxColumns();
    }
  }

  ~DenseQp() {
    if (_workspace != nullptr) {
      osqp_cleanup(_workspace);
    }
    c_free(_problem.P);
    c_free(_problem.A);
  }

  DenseQp(DenseQp const&) = delete;
  DenseQp& operator=(DenseQp const&) = delete;
  DenseQp(DenseQp&&) = delete;
  DenseQp& operator=(DenseQp&&) = delete;

  /* Sets up OSQP, also with the active-set solver, which falls back to it. */
  [[nodiscard]] bool Setup() {
    for (c_int column = 0; column < _n; ++column) {
      _pColumns.push_back(static_cast<c_int>(_pRows.size()));
      for (c_int row = 0; row <= column; ++row) {
        _pRows.push_back(row);
      }
      _aColumns.push_back(static_cast<c_int>(_aRows.size()));
      _aRows.push_back(column);
      for (c_int row = 0; row < _rows; ++row) {
        _aRows.push_back(_n + row);
      }
    }
    _pColumns.push_back(static_cast<c_int>(_pRows.size()));
    _aColumns.push_back(static_cast<c_int>(_aRows.size()));
    // OSQP fixes the sparsity pattern at setup and drops explicit zeros, so the off-diagonal
    // entries and the collision rows are seeded nonzero.
    auto const seed = [](double value) {
      return value == 0.0 ? std::numeric_limits<double>::epsilon() : value;
    };
    PackUpperTriangle(Eigen::MatrixXd::Identity(_n, _n));
    _pValues = _pValues.unaryExpr(seed);
    PackRows();
    _aValues = _aValues.unaryExpr(seed);
    _problem.P = csc_matrix(
        _n,
        _n,
        static_cast<c_int>(_pValues.size()),
        _pValues.data(),
        _pRows.data(),
        _pColumns.data());
    _problem.A = csc_matrix(
        _n + _rows,
        _n,
        static_cast<c_int>(_aValues.size()),
        _aValues.data(),
        _aRows.data(),
        _aColumns.data());
    if (_problem.P == nullptr || _problem.A == nullptr) {
      return false;
    }
    _problem.n = _n;
    _problem.m = _n + _rows;
    _problem.q = _linearCost.data();
    _problem.l = _lower.data();
    _problem.u = _upper.data();

    OSQPSettings osqp;
    osqp_set_default_settings(&osqp);
    osqp.eps_abs = _settings.epsAbs;
    osqp.eps_rel = _settings.epsRel;
    osqp.max_iter = _settings.maxIterations;
    osqp.rho = _settings.rho;
    osqp.adaptive_rho = _settings.adaptiveRho ? 1 : 0;
    osqp.adaptive_rho_interval = 25;
    osqp.polish = 0;
    osqp.verbose = 0;
    osqp.warm_start = 1;
    osqp.scaled_termination = 0;
    osqp.check_termination = 1;
    return osqp_setup(&_workspace, &_problem, &osqp) == 0 && _workspace != nullptr;
  }

  /* The objective, built in place before each Solve. */
  Eigen::MatrixXd& Hessian() {
    return _hessian;
  }
  Eigen::VectorXd& Gradient() {
    return _gradient;
  }

  void SetBox(Eigen::VectorXd const& lower, Eigen::VectorXd const& upper) {
    _lower.head(_n) = lower;
    _upper.head(_n) = upper;
  }

  /* rate'v >= lower in row slot `row`. */
  void SetRow(Eigen::Index row, Eigen::VectorXd const& rate, double lower) {
    _constraintRows.row(row) = rate.transpose();
    _lower[_n + row] = lower;
  }

  /* Frees row slot `row`: no constraint, and no warm start for its next occupant. */
  void ClearRow(Eigen::Index row) {
    _constraintRows.row(row).setZero();
    _lower[_n + row] = -OSQP_INFTY;
    ForgetRow(row);
  }

  /* Drops the warm-start multiplier of row slot `row`, for a new pair taking it over. */
  void ForgetRow(Eigen::Index row) {
    _dual[_n + row] = 0.0;
  }

  /* Clears the warm start and every row. */
  void Reset() {
    _primal.setZero();
    _dual.setZero();
    _constraintRows.setZero();
    _lower.tail(_rows).setConstant(-OSQP_INFTY);
    if (_workspace != nullptr) {
      osqp_update_rho(_workspace, _settings.rho);
    }
  }

  [[nodiscard]] Eigen::MatrixXd const& Rows() const {
    return _constraintRows;
  }
  [[nodiscard]] double RowLower(Eigen::Index row) const {
    return _lower[_n + row];
  }

  /* The minimizer of the last successful Solve, clamped into the box: ADMM meets the bounds only
   * to its tolerance, and the box is what keeps q_d inside the limits. */
  [[nodiscard]] Eigen::VectorXd const& Solution() const {
    return _solution;
  }

  /* The exact active-set solve; one it cannot finish (a Hessian that is not positive definite
   * after rounding, or its iteration limit) fails, and the IK holds its command. Nothing falls
   * back to OSQP; without the active-set solver (an offline reference only) OSQP solves. */
  [[nodiscard]] Result Solve() {
    return _activeSet ? SolveExactly() : SolveWithOsqp();
  }

 private:
  [[nodiscard]] Result SolveWithOsqp() {
    static_assert(std::is_same_v<c_float, double>, "OSQP must be built in double precision");
    Result result;
    if (_workspace == nullptr) {
      result.status = Status::SolverFailed;
      return result;
    }
    double const scale = std::max(_hessian.diagonal().maxCoeff(), _gradient.cwiseAbs().maxCoeff());
    if (!(scale > 0.0) || !_hessian.allFinite() || !_gradient.allFinite() ||
        !_constraintRows.allFinite()) {
      result.status = Status::InvalidState;
      return result;
    }
    PackUpperTriangle(_hessian);
    _pValues /= scale;
    _linearCost = _gradient / scale;
    _scaledDual = _dual / scale;
    // Updating P recomputes OSQP's scaling, including the cost scale derived from q, so q must be
    // installed first.
    auto const pCount = static_cast<c_int>(_pValues.size());
    bool updated = osqp_update_lin_cost(_workspace, _linearCost.data()) == 0;
    if (_rows > 0) {
      PackRows();
      updated = updated &&
          osqp_update_P_A(
              _workspace,
              _pValues.data(),
              nullptr,
              pCount,
              _aValues.data(),
              nullptr,
              static_cast<c_int>(_aValues.size())) == 0;
    } else {
      updated = updated && osqp_update_P(_workspace, _pValues.data(), nullptr, pCount) == 0;
    }
    updated = updated && osqp_update_bounds(_workspace, _lower.data(), _upper.data()) == 0 &&
        osqp_warm_start(_workspace, _primal.data(), _scaledDual.data()) == 0;
    if (!updated) {
      result.status = Status::SolverFailed;
      return result;
    }
    if (osqp_solve(_workspace) != 0) {
      result.status = Status::SolverFailed;
      return result;
    }
    OSQPInfo const* info = _workspace->info;
    OSQPSolution const* solution = _workspace->solution;
    if (info == nullptr || solution == nullptr || solution->x == nullptr ||
        solution->y == nullptr) {
      result.status = Status::SolverFailed;
      return result;
    }
    result.iterations = static_cast<int32_t>(info->iter);
    result.primalResidual = info->pri_res;
    result.dualResidual = info->dua_res;
    result.status = Accept(*info, *solution, scale, result.quality);
    return result;
  }

  /* The exact active-set solve. The box always contains v = 0 and every row admits it (its lower
   * bound is at most zero), so the problem is always feasible. */
  [[nodiscard]] Result SolveExactly() {
    Result result;
    if (!_hessian.allFinite() || !_gradient.allFinite() || !_constraintRows.allFinite()) {
      result.status = Status::InvalidState;
      return result;
    }
    _exact.Hessian() = _hessian;
    _exact.Gradient() = _gradient;
    _exact.Constraints().rightCols(_rows) = _constraintRows.transpose();
    _exact.Bounds().head(_n) = _lower.head(_n);
    _exact.Bounds().segment(_n, _n) = -_upper.head(_n);
    _exact.Bounds().tail(_rows) = _lower.tail(_rows);
    DenseActiveSetQp::Result const solved = _exact.Solve();
    result.iterations = solved.iterations;
    result.status = solved.status;
    if (solved.status == Status::Ok) {
      result.quality = QpSolveQuality::Solved;
      _solution = _exact.Solution().cwiseMax(_lower.head(_n)).cwiseMin(_upper.head(_n));
    }
    return result;
  }

  /* Maps OSQP's outcome to a status and, when the solution is usable, keeps it and the warm
   * start. */
  Status Accept(
      OSQPInfo const& info,
      OSQPSolution const& osqpSolution,
      double scale,
      QpSolveQuality& quality) {
    switch (info.status_val) {
      case OSQP_SOLVED:
        quality = QpSolveQuality::Solved;
        break;
      case OSQP_SOLVED_INACCURATE:
        quality = QpSolveQuality::SolvedInaccurate;
        break;
      case OSQP_MAX_ITER_REACHED:
        quality = QpSolveQuality::MaxIterations;
        break;
      default:
        return Status::SolverFailed;
    }
    double const worstResidual = std::max(info.pri_res, info.dua_res);
    if (!std::isfinite(worstResidual) ||
        (quality != QpSolveQuality::Solved &&
         worstResidual > _settings.inaccurateResidualTolerance)) {
      return Status::SolverFailed;
    }
    Eigen::Map<Eigen::VectorXd const> const x(osqpSolution.x, _n);
    Eigen::Map<Eigen::VectorXd const> const y(osqpSolution.y, _n + _rows);
    if (!x.allFinite() || !y.allFinite()) {
      return Status::SolverFailed;
    }
    double const violation =
        std::max({0.0, (_lower.head(_n) - x).maxCoeff(), (x - _upper.head(_n)).maxCoeff()});
    if (violation > _settings.constraintViolationTolerance) {
      return Status::LimitViolation;
    }
    _solution = x.cwiseMax(_lower.head(_n)).cwiseMin(_upper.head(_n));
    _primal = x;
    _dual = y * scale;
    return Status::Ok;
  }

  /* Column-major upper triangle, matching _pRows/_pColumns. */
  void PackUpperTriangle(Eigen::MatrixXd const& matrix) {
    Eigen::Index offset = 0;
    for (Eigen::Index column = 0; column < matrix.cols(); ++column) {
      _pValues.segment(offset, column + 1) = matrix.col(column).head(column + 1);
      offset += column + 1;
    }
  }

  /* Each column of A is its identity entry followed by that column of the collision rows. */
  void PackRows() {
    for (Eigen::Index column = 0; column < _n; ++column) {
      _aValues.segment(column * (1 + _rows) + 1, _rows) = _constraintRows.col(column);
    }
  }

  QpSolverSettings _settings;
  bool _activeSet;
  c_int _n;
  c_int _rows;
  OSQPWorkspace* _workspace = nullptr;
  OSQPData _problem{};
  // OSQP keeps pointers into these (c_float is double).
  Eigen::VectorXd _pValues;
  std::vector<c_int> _pRows;
  std::vector<c_int> _pColumns;
  Eigen::VectorXd _aValues;
  std::vector<c_int> _aRows;
  std::vector<c_int> _aColumns;
  Eigen::VectorXd _linearCost;
  Eigen::VectorXd _lower;
  Eigen::VectorXd _upper;
  Eigen::VectorXd _primal;
  Eigen::VectorXd _dual;
  Eigen::VectorXd _scaledDual;
  Eigen::VectorXd _solution;
  Eigen::MatrixXd _hessian;
  Eigen::VectorXd _gradient;
  Eigen::MatrixXd _constraintRows;
  DenseActiveSetQp _exact;
};

struct Task {
  FrameId frame;
  pinocchio::SE3 target = pinocchio::SE3::Identity();
  Vector6d twist = Vector6d::Zero();
  pinocchio::SE3 pose = pinocchio::SE3::Identity();
};

/* The configuration's task frames on the model, or an error. */
std::string
ResolveTasks(DiffIkConfig const& config, RobotModel const& model, std::vector<Task>& tasks) {
  for (DiffIkTaskConfig const& task : config.tasks) {
    std::optional<FrameId> const frame = model.FindFrame(task.frame);
    if (!frame) {
      return "Unknown DiffIk task frame '" + task.frame + "'";
    }
    tasks.push_back({*frame});
  }
  return {};
}

} // namespace

JointCouplingState EvaluateJointCoupling(
    DiffIkJointCoupling const& coupling,
    Eigen::VectorXd const& position,
    Eigen::VectorXd const& velocity) {
  auto const side = [&](int32_t joint) {
    double const q = position[joint];
    return q > 0.0 || (q == 0.0 && velocity[joint] >= 0.0) ? 1.0 : -1.0;
  };
  double const first = side(coupling.first);
  double const second = side(coupling.second);
  return {
      coupling.intercept - coupling.slope * first * position[coupling.first] -
          second * position[coupling.second],
      -coupling.slope * first,
      -second};
}

std::string ValidateJointCouplings(
    std::vector<DiffIkJointCoupling> const& couplings,
    Eigen::Index joints) {
  for (DiffIkJointCoupling const& coupling : couplings) {
    if (coupling.first < 0 || coupling.first >= joints || coupling.second < 0 ||
        coupling.second >= joints || coupling.first == coupling.second ||
        !IsPositive(coupling.slope) || !IsNonnegative(coupling.margin) ||
        !std::isfinite(coupling.intercept) || coupling.intercept <= coupling.margin ||
        !std::isfinite(coupling.influence) || coupling.influence <= coupling.margin ||
        !IsPositive(coupling.maxApproachSpeed)) {
      return "DiffIk joint coupling needs two distinct controlled joints, a positive slope and "
             "max_approach_speed, and 0 <= margin < influence, margin < intercept";
    }
  }
  return {};
}

struct DiffIk::Impl {
  Impl(
      std::shared_ptr<RobotModel const> const& model,
      DiffIkConfig configValue,
      std::vector<Task> taskValues,
      CollisionPairs collisionPairs)
      : workspace(model),
        measuredWorkspace(model),
        config(std::move(configValue)),
        tasks(std::move(taskValues)),
        collisions(std::move(collisionPairs)),
        joints(model->ControlledCount()),
        period(1.0 / config.solveRate),
        margin(PerJoint(config.jointLimits.margin, joints, 0.0)),
        influence(PerJoint(config.jointLimits.influence, joints, kDefaultInfluence)),
        postureWeight(PerJoint(config.posture.weight, joints, 0.0)),
        hasPosture((postureWeight.array() > 0.0).any()),
        hasAccelerationLimit(config.jointLimits.maxAcceleration.size() != 0),
        qp(joints,
           collisions.RowCount() + static_cast<Eigen::Index>(config.jointLimits.couplings.size()),
           config.solver,
           config.activeSetSolver),
        svd(6, joints) {
    Eigen::Index const passive = model->PassiveCount();
    auto const taskRows = static_cast<Eigen::Index>(6 * tasks.size());
    Eigen::Index const rowCount = collisions.RowCount();
    commandState.q.setZero(joints);
    commandState.dq.setZero(joints);
    commandState.qPassive.setZero(passive);
    commandState.dqPassive.setZero(passive);
    commandedPosition.setZero(joints);
    velocity.setZero(joints);
    previousVelocity.setZero(joints);
    heldPosition.setZero(joints);
    postureTarget.setZero(joints);
    lower.setZero(joints);
    upper.setZero(joints);
    jacobian.setZero(6, joints);
    weightedJacobian.setZero(6, joints);
    stackedJacobian.setZero(taskRows, joints);
    gram.setZero(taskRows, taskRows);
    gramFactorization = Eigen::LDLT<Eigen::MatrixXd>(taskRows);
    gramSolution.setZero(taskRows, joints);
    nullspace.setZero(joints, joints);
    postureScratch.setZero(joints, joints);
    postureMetric.setZero(joints, joints);
    postureVelocity.setZero(joints);
    rows.resize(static_cast<size_t>(rowCount));
    for (DiffIkCollisionRow& row : rows) {
      row.rate.setZero(joints);
    }
    rowActivity.setZero(qp.Rows().rows());
    couplingRate.setZero(joints);
    pointJacobianA.setZero(3, joints);
    pointJacobianB.setZero(3, joints);
    passivePointJacobianA.setZero(3, passive);
    passivePointJacobianB.setZero(3, passive);
  }

  [[nodiscard]] bool FitsModel(RobotState const& state) const {
    RobotModel const& model = workspace.Model();
    return state.q.size() == model.ControlledCount() &&
        state.qPassive.size() == model.PassiveCount() &&
        state.dqPassive.size() == model.PassiveCount() && state.q.allFinite() &&
        state.qPassive.allFinite() && state.dqPassive.allFinite() && std::isfinite(state.time);
  }

  [[nodiscard]] bool HasCollisions() const {
    return config.collision.mode != DiffIkCollisionMode::Off;
  }

  [[nodiscard]] Status Reset(RobotState const& measured) {
    if (!FitsModel(measured)) {
      return Status::InvalidState;
    }
    isReset = false;
    commandState.q = measured.q;
    commandState.dq.setZero();
    commandState.qPassive = measured.qPassive;
    commandState.dqPassive = measured.dqPassive;
    commandState.time = measured.time;
    if (Status const status = workspace.UpdateKinematics(commandState); status != Status::Ok) {
      diagnostics.status = status;
      return status;
    }
    commandedPosition = measured.q;
    velocity.setZero();
    previousVelocity.setZero();
    postureTarget = measured.q;
    for (Task& task : tasks) {
      task.pose = workspace.FramePose(task.frame);
      task.target = task.pose;
      task.twist.setZero();
    }
    collisions.ForgetNormals();
    ForgetRowSlots();
    diagnostics = DiffIkDiagnostics{};
    trajectoryId = ids.Next();
    solveTime = measured.time;
    solvePending = true;
    isReset = true;
    return Status::Ok;
  }

  void SetTarget(int32_t task, pinocchio::SE3 const& pose, Vector6d const& twist) {
    assert(task >= 0 && static_cast<size_t>(task) < tasks.size());
    tasks[task].target = pose;
    tasks[task].twist = twist;
    trajectoryId = ids.Next();
  }

  [[nodiscard]] Status Update(RobotState const& measured, JointReference& out) {
    if (!isReset || !FitsModel(measured) || measured.time < solveTime) {
      return Status::InvalidState;
    }
    Status status = Status::Ok;
    if (solvePending || measured.time - solveTime + kPeriodSlack >= period) {
      status = Solve(measured);
    }
    WriteHold(measured.time - solveTime, out.position, out.velocity, out.acceleration);
    out.trajectoryId = trajectoryId;
    return status;
  }

  [[nodiscard]] Status Solve(RobotState const& measured) {
    diagnostics.solveInterval = measured.time - solveTime;
    AdvanceCommand(measured);
    Status status = workspace.UpdateKinematics(commandState);
    if (status == Status::Ok) {
      AddTaskCosts();
      AddPostureCost();
      SetJointBounds();
      qp.SetBox(lower, upper);
      if (HasCollisions()) {
        auto const start = std::chrono::steady_clock::now();
        // Only rows at the measured configuration need the measured state; without them a failed
        // update leaves just the tracking monitor stale for this solve.
        Status const measuredStatus = measuredWorkspace.UpdateKinematics(measured);
        if (config.collision.rowsAtMeasured) {
          status = measuredStatus;
        }
        if (status == Status::Ok) {
          UpdateCollisionRows(measured.dqPassive);
        }
        diagnostics.collision.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      }
      UpdateCouplingRows();
      // Without fresh rows the solve would keep the last solve's, so a failed update holds the
      // command instead.
      if (status == Status::Ok) {
        auto const start = std::chrono::steady_clock::now();
        DenseQp::Result const result = qp.Solve();
        diagnostics.qpSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        diagnostics.quality = result.quality;
        diagnostics.iterations = result.iterations;
        diagnostics.primalResidual = result.primalResidual;
        diagnostics.dualResidual = result.dualResidual;
        diagnostics.osqpFallback = result.osqpFallback;
        status = result.status;
      }
    }
    diagnostics.status = status;
    diagnostics.commandDeviation = (commandedPosition - measured.q).norm();
    ++diagnostics.solveAttempts;
    if (status != Status::Ok) {
      velocity.setZero();
      previousVelocity.setZero();
      ForgetRowSlots();
      return status;
    }
    velocity = qp.Solution();
    if (qp.Rows().rows() > 0) {
      ScaleToMeetCollisionRows();
    }
    diagnostics.jointBoundActive = ((velocity - lower).array() <= kActiveTolerance).any() ||
        ((upper - velocity).array() <= kActiveTolerance).any();
    ++diagnostics.solves;
    return Status::Ok;
  }

  /* Clears the solver's warm start and every collision row, and frees every row slot. */
  void ForgetRowSlots() {
    qp.Reset();
    collisions.ForgetSlots();
  }

  /* Moves q_d to now along the hold, continuous with the streamed reference. */
  void AdvanceCommand(RobotState const& measured) {
    // Roundoff must not carry a joint that was inside a limit past it. With OneStep and the
    // first-order hold the trapezoid step may pass the margin by up to dt |v_k-1| / 2, which the
    // margin absorbs, so only the model limits clip it.
    JointLimits const& limits = workspace.Model().Limits();
    bool const passesMargin = config.velocityHold == DiffIkVelocityHold::FirstOrder &&
        config.jointLimits.mode == DiffIkJointLimitMode::OneStep;
    HoldPosition(measured.time - solveTime, heldPosition);
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      double const kept = passesMargin ? 0.0 : margin[joint];
      double const lowerLimit = limits.positionLower[joint] + kept;
      double const upperLimit = limits.positionUpper[joint] - kept;
      double const before = commandedPosition[joint];
      double after = heldPosition[joint];
      if (before >= lowerLimit) {
        after = std::max(after, lowerLimit);
      }
      if (before <= upperLimit) {
        after = std::min(after, upperLimit);
      }
      commandedPosition[joint] = after;
    }
    previousVelocity = velocity;
    solveTime = measured.time;
    solvePending = false;
    commandState.q = commandedPosition;
    commandState.dq = velocity;
    commandState.qPassive = measured.qPassive;
    commandState.dqPassive = measured.dqPassive;
    commandState.time = measured.time;
  }

  /* H = sum J'WJ + lambda I and g = -sum J'W(alpha e + nu): the task part of the class comment's
   * objective, up to a factor of two and a constant. */
  void AddTaskCosts() {
    assert(tasks.size() == config.tasks.size());
    Eigen::MatrixXd& hessian = qp.Hessian();
    Eigen::VectorXd& gradient = qp.Gradient();
    hessian.setZero();
    hessian.diagonal().setConstant(config.damping);
    gradient.setZero();
    diagnostics.maxPositionError = 0.0;
    diagnostics.maxOrientationError = 0.0;
    diagnostics.minSingularValue = std::numeric_limits<double>::infinity();
    for (size_t index = 0; index < tasks.size(); ++index) {
      assert(index < config.tasks.size());
      Task& task = tasks[index];
      DiffIkTaskConfig const& taskConfig = config.tasks[index];
      task.pose = workspace.FramePose(task.frame);
      Vector6d error;
      error << task.target.translation() - task.pose.translation(),
          pinocchio::log3(task.target.rotation() * task.pose.rotation().transpose());
      diagnostics.maxPositionError = std::max(diagnostics.maxPositionError, error.head<3>().norm());
      diagnostics.maxOrientationError =
          std::max(diagnostics.maxOrientationError, error.tail<3>().norm());
      Vector6d weight;
      weight << taskConfig.positionWeight, taskConfig.orientationWeight;
      Vector6d const desired = taskConfig.gain * ErrorScale(error) * error + task.twist;
      workspace.FrameJacobian(task.frame, jacobian);
      weightedJacobian.noalias() = weight.asDiagonal() * jacobian;
      hessian.noalias() += jacobian.transpose() * weightedJacobian;
      gradient.noalias() -= weightedJacobian.transpose() * desired;
      // Unscaled rows wherever the weight is nonzero, for the posture projector.
      stackedJacobian.middleRows<6>(static_cast<Eigen::Index>(6 * index)).noalias() =
          (weight.array() > 0.0).cast<double>().matrix().asDiagonal() * jacobian;
      if (config.singularity.threshold > 0.0) {
        AddSingularityDamping(weight);
      }
    }
  }

  /* The common factor that brings both parts of a task error within the error caps. */
  [[nodiscard]] double ErrorScale(Vector6d const& error) const {
    DiffIkErrorCap const& cap = config.errorCap;
    double const positionError = error.head<3>().norm();
    double const orientationError = error.tail<3>().norm();
    double scale = 1.0;
    if (cap.translation && positionError > *cap.translation) {
      scale = *cap.translation / positionError;
    }
    if (cap.rotation && orientationError > *cap.rotation) {
      scale = std::min(scale, *cap.rotation / orientationError);
    }
    return scale;
  }

  /* Reports the current task's sigma, and adds the singularity damping on the joints that move
   * its frame. Uses jacobian, the current task's frame Jacobian. */
  void AddSingularityDamping(Vector6d const& weight) {
    // sigma over the weighted rows only: a zero-weight row would always give sigma = 0.
    auto const weighted = static_cast<Eigen::Index>((weight.array() > 0.0).count());
    Eigen::Index const rank = std::min(weighted, joints);
    if (rank == 0) {
      return;
    }
    weightedJacobian.noalias() = weight.cwiseSqrt().asDiagonal() * jacobian;
    svd.compute(weightedJacobian);
    double const sigma = svd.singularValues()[rank - 1];
    diagnostics.minSingularValue = std::min(diagnostics.minSingularValue, sigma);
    double const threshold = config.singularity.threshold;
    if (sigma >= threshold || config.singularity.damping <= 0.0) {
      return;
    }
    double const ratio = sigma / threshold;
    double const extra = config.singularity.damping * (1.0 - ratio * ratio);
    Eigen::MatrixXd& hessian = qp.Hessian();
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      if (jacobian.col(joint).squaredNorm() > 0.0) {
        hessian(joint, joint) += extra;
      }
    }
  }

  /* Adds N'W_pN to H and -N'W_pN alpha_p (q_post - q_d) to g, with N = I - Jt^T (Jt Jt^T +
   * lambda I)^-1 Jt over the task rows of nonzero weight, unscaled, so the posture cost has no
   * component along any task direction however small its weight. */
  void AddPostureCost() {
    // The collision diagnostics still hold the previous solve's rows here.
    if (!hasPosture || (config.posture.whileRowsActive && diagnostics.collision.activePairs == 0)) {
      return;
    }
    gram.noalias() = stackedJacobian * stackedJacobian.transpose();
    gram.diagonal().array() += std::max(config.damping, kProjectorRegularization);
    gramFactorization.compute(gram);
    gramSolution = stackedJacobian;
    gramFactorization.solveInPlace(gramSolution);
    nullspace.setIdentity();
    nullspace.noalias() -= stackedJacobian.transpose() * gramSolution;
    postureScratch.noalias() = postureWeight.asDiagonal() * nullspace;
    postureMetric.noalias() = nullspace.transpose() * postureScratch;
    qp.Hessian() += postureMetric;
    postureVelocity = config.posture.gain * (postureTarget - commandedPosition);
    qp.Gradient().noalias() -= postureMetric * postureVelocity;
  }

  void SetJointBounds() {
    JointLimits const& limits = workspace.Model().Limits();
    DiffIkJointLimitConfig const& jointLimits = config.jointLimits;
    bool const firstOrder = config.velocityHold == DiffIkVelocityHold::FirstOrder;
    diagnostics.accelerationLimitOverridden = false;
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      double const q = commandedPosition[joint];
      // The velocity limits at q_d, the envelope's where the model has one.
      double const vUp = config.velocityScale * VelocityUpper(limits, joint, q);
      double const vDown = -config.velocityScale * VelocityLower(limits, joint, q);
      double const upperGap = limits.positionUpper[joint] - margin[joint] - q;
      double const lowerGap = q - (limits.positionLower[joint] + margin[joint]);
      switch (jointLimits.mode) {
        case DiffIkJointLimitMode::Damper:
          upper[joint] = vUp * DamperScale(upperGap, jointLimits.stopDistance, influence[joint]);
          lower[joint] = -vDown * DamperScale(lowerGap, jointLimits.stopDistance, influence[joint]);
          break;
        case DiffIkJointLimitMode::OneStep: {
          // With the first-order hold the trapezoid step dt (v_k-1 + v_k) / 2 must stay within
          // k_lim of the gap. The bounds are relaxed to include zero when q_d is past a margin.
          double const previous = firstOrder ? previousVelocity[joint] : 0.0;
          double const reach = (firstOrder ? 2.0 : 1.0) * jointLimits.oneStepGain / period;
          upper[joint] = std::min(vUp, std::max(0.0, reach * upperGap - previous));
          lower[joint] = std::max(-vDown, std::min(0.0, -reach * lowerGap - previous));
          break;
        }
      }
      if (hasAccelerationLimit) {
        // Slow enough to stop inside the margin at the acceleration limit, and within one solve's
        // velocity change of v_k-1. The position and velocity bounds win when both cannot hold.
        double const aMax = jointLimits.maxAcceleration[joint];
        lower[joint] = std::max(lower[joint], -BrakingSpeed(aMax, period, lowerGap));
        upper[joint] = std::min(upper[joint], BrakingSpeed(aMax, period, upperGap));
        double const lowerStep = previousVelocity[joint] - aMax * period;
        double const upperStep = previousVelocity[joint] + aMax * period;
        if (lowerStep <= upper[joint] && upperStep >= lower[joint]) {
          lower[joint] = std::max(lower[joint], lowerStep);
          upper[joint] = std::min(upper[joint], upperStep);
        } else {
          diagnostics.accelerationLimitOverridden = true;
        }
      }
    }
  }

  /* Measures every pair, gives the closest frame pairs within the influence distance a row each
   * (filled by their closest body pair), and writes the rows into the QP. */
  void UpdateCollisionRows(Eigen::VectorXd const& passiveVelocity) {
    collisions.Measure(workspace, measuredWorkspace, diagnostics.collision);
    for (int32_t const index : collisions.FarPairs()) {
      CollisionPairs::Pair const& pair = collisions.PairAt(index);
      Eigen::Vector3d witnessA;
      Eigen::Vector3d witnessB;
      collisions.Witnesses(pair, witnessA, witnessB);
      // phi_dot = a'v + b from the frames' twists at q_d's velocity (no Jacobians).
      double const rate = pair.distance.normal.dot(
          collisions.PointVelocity(workspace, pair.first, witnessA) -
          collisions.PointVelocity(workspace, pair.second, witnessB));
      // Rule B: the damper extended past phi_i, h = phi_dot + w (phi - phi_s) < 0. This row binds
      // exactly then, so admitting it earlier would only hold a slot.
      DiffIkCollisionConfig const& collision = config.collision;
      collisions.Admit(
          index,
          rate,
          -rate > collision.maxApproachSpeed * (pair.gap - collision.safetyDistance) /
                  (collision.influenceDistance - collision.safetyDistance));
    }
    std::vector<CollisionPairs::Selected> const& selected =
        collisions.Select(diagnostics.collision);
    for (int32_t const slot : collisions.FreedSlots()) {
      qp.ClearRow(slot);
    }
    for (size_t index = 0; index < selected.size(); ++index) {
      CollisionPairs::Selected const& row = selected[index];
      if (row.newSlot) {
        qp.ForgetRow(row.slot);
      }
      DiffIkCollisionRow& filled = rows.at(index);
      filled.pair = row.pair;
      FillCollisionRow(collisions.PairAt(row.pair), passiveVelocity, filled);
      qp.SetRow(row.slot, filled.rate, filled.lower);
    }
    diagnostics.collision.scale = 1.0;
    collisions.ReportWork(diagnostics.collision);
  }

  void FillCollisionRow(
      CollisionPairs::Pair const& pair,
      Eigen::VectorXd const& passiveVelocity,
      DiffIkCollisionRow& row) {
    PrimitiveDistance const& distance = pair.distance;
    Eigen::Vector3d const& normal = distance.normal;
    double const gap = pair.gap;
    row.distance = distance;
    row.distance.distance = gap;
    collisions.Witnesses(pair, row.witnessA, row.witnessB);
    row.atMeasured = pair.atMeasured;
    collisions.PointJacobian(
        workspace, pair.first, row.witnessA, pointJacobianA, passivePointJacobianA);
    collisions.PointJacobian(
        workspace, pair.second, row.witnessB, pointJacobianB, passivePointJacobianB);
    row.rate.noalias() = pointJacobianA.transpose() * normal;
    row.rate.noalias() -= pointJacobianB.transpose() * normal;
    row.passiveRate = normal.dot(passivePointJacobianA * passiveVelocity) -
        normal.dot(passivePointJacobianB * passiveVelocity);
    DiffIkCollisionConfig const& collision = config.collision;
    double const safety = collision.safetyDistance;
    double bound = 0.0;
    switch (collision.mode) {
      case DiffIkCollisionMode::Damper:
        bound = -collision.maxApproachSpeed * std::max(gap - safety, 0.0) /
                (collision.influenceDistance - safety) -
            row.passiveRate;
        break;
      case DiffIkCollisionMode::OneStep:
        bound = config.velocityHold == DiffIkVelocityHold::FirstOrder
            ? 2.0 * (safety - gap) / period - row.rate.dot(previousVelocity) - 2.0 * row.passiveRate
            : (safety - gap) / period - row.passiveRate;
        break;
      case DiffIkCollisionMode::Off:
        break;
    }
    row.lower = std::min(0.0, bound);
  }

  /* One row per joint coupling after the collision slots: rate'v >= the collision damper's bound
   * on h at q_d. */
  void UpdateCouplingRows() {
    Eigen::Index slot = collisions.RowCount();
    for (DiffIkJointCoupling const& coupling : config.jointLimits.couplings) {
      JointCouplingState const state =
          EvaluateJointCoupling(coupling, commandedPosition, previousVelocity);
      couplingRate.setZero();
      couplingRate[coupling.first] = state.firstRate;
      couplingRate[coupling.second] = state.secondRate;
      qp.SetRow(
          slot++,
          couplingRate,
          -coupling.maxApproachSpeed * std::max(state.distance - coupling.margin, 0.0) /
              (coupling.influence - coupling.margin));
    }
  }

  /* Nearly parallel active rows (several pairs between the same two arms) are degenerate for ADMM,
   * which may stop short of them. Every row admits v = 0 and so does the box, so scaling v toward
   * zero by the largest factor that brings each row within the solver's violation tolerance keeps
   * the box and meets the rows. */
  void ScaleToMeetCollisionRows() {
    double const tolerance = config.solver.constraintViolationTolerance;
    rowActivity.noalias() = qp.Rows() * velocity;
    double scale = 1.0;
    for (Eigen::Index row = 0; row < rowActivity.size(); ++row) {
      double const bound = qp.RowLower(row) - tolerance;
      if (rowActivity[row] < bound) {
        scale = std::min(scale, bound / rowActivity[row]);
      }
    }
    velocity *= scale;
    diagnostics.collision.scale = scale;
  }

  void HoldPosition(double tau, Eigen::VectorXd& position) const {
    switch (config.velocityHold) {
      case DiffIkVelocityHold::ZeroOrder:
        position = commandedPosition + velocity * tau;
        return;
      case DiffIkVelocityHold::FirstOrder: {
        double const ramp = std::min(tau, period);
        position = commandedPosition + previousVelocity * ramp +
            (velocity - previousVelocity) * (ramp * ramp / (2.0 * period)) +
            velocity * (tau - ramp);
        return;
      }
    }
  }

  void WriteHold(
      double tau,
      Eigen::VectorXd& position,
      Eigen::VectorXd& referenceVelocity,
      Eigen::VectorXd& acceleration) const {
    HoldPosition(tau, position);
    switch (config.velocityHold) {
      case DiffIkVelocityHold::ZeroOrder:
        referenceVelocity = velocity;
        acceleration.setZero(velocity.size());
        return;
      case DiffIkVelocityHold::FirstOrder: {
        double const ramp = std::min(tau, period);
        referenceVelocity = previousVelocity + (velocity - previousVelocity) * (ramp / period);
        if (tau < period) {
          acceleration = (velocity - previousVelocity) / period;
        } else {
          acceleration.setZero(velocity.size());
        }
        return;
      }
    }
  }

  ModelWorkspace workspace;
  ModelWorkspace measuredWorkspace; /* at the measured state, for the tracking monitor and rows */
  DiffIkConfig config;
  std::vector<Task> tasks;
  CollisionPairs collisions;
  Eigen::Index joints;
  double period;
  Eigen::VectorXd margin;
  Eigen::VectorXd influence;
  Eigen::VectorXd postureWeight;
  bool hasPosture;
  bool hasAccelerationLimit;
  DenseQp qp;
  Eigen::JacobiSVD<Matrix6Xd> svd;
  TrajectoryIdGenerator ids;
  TrajectoryId trajectoryId;
  DiffIkDiagnostics diagnostics;
  RobotState commandState;
  Eigen::VectorXd commandedPosition;
  Eigen::VectorXd velocity;
  Eigen::VectorXd previousVelocity;
  Eigen::VectorXd heldPosition;
  Eigen::VectorXd postureTarget;
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  Matrix6Xd jacobian;
  Matrix6Xd weightedJacobian;
  Eigen::MatrixXd stackedJacobian;
  Eigen::MatrixXd gram;
  Eigen::LDLT<Eigen::MatrixXd> gramFactorization;
  Eigen::MatrixXd gramSolution;
  Eigen::MatrixXd nullspace;
  Eigen::MatrixXd postureScratch;
  Eigen::MatrixXd postureMetric;
  Eigen::VectorXd postureVelocity;
  std::vector<DiffIkCollisionRow> rows;
  Eigen::VectorXd rowActivity;
  Eigen::VectorXd couplingRate;
  Eigen::Matrix3Xd pointJacobianA;
  Eigen::Matrix3Xd pointJacobianB;
  Eigen::Matrix3Xd passivePointJacobianA;
  Eigen::Matrix3Xd passivePointJacobianB;
  double solveTime = 0.0;
  bool solvePending = false;
  bool isReset = false;
};

std::unique_ptr<DiffIk> DiffIk::Create(
    std::shared_ptr<RobotModel const> model,
    DiffIkConfig const& config,
    std::string& error) {
  if (config.formulation == DiffIkFormulation::Jerk) {
    std::unique_ptr<JerkDiffIk> jerk = JerkDiffIk::Create(std::move(model), config, error);
    return jerk == nullptr ? nullptr : std::unique_ptr<DiffIk>(new DiffIk(std::move(jerk)));
  }
  if (model == nullptr) {
    error = "DiffIk needs a robot model";
    return nullptr;
  }
  if (error = ValidateConfig(config, *model); !error.empty()) {
    return nullptr;
  }
  std::vector<Task> tasks;
  CollisionPairs collisions;
  if (error = ResolveTasks(config, *model, tasks); !error.empty()) {
    return nullptr;
  }
  if (error = CollisionPairs::Resolve(config.collision, *model, collisions); !error.empty()) {
    return nullptr;
  }
  auto impl = std::make_unique<Impl>(model, config, std::move(tasks), std::move(collisions));
  if (!impl->qp.Setup()) {
    error = "DiffIk QP setup failed";
    return nullptr;
  }
  return std::unique_ptr<DiffIk>(new DiffIk(std::move(impl)));
}

DiffIk::DiffIk(std::unique_ptr<Impl> impl) : _impl(std::move(impl)) {}

DiffIk::DiffIk(std::unique_ptr<JerkDiffIk> jerk) : _jerk(std::move(jerk)) {}

DiffIk::~DiffIk() = default;

Status DiffIk::Reset(RobotState const& measured) {
  return _jerk ? _jerk->Reset(measured) : _impl->Reset(measured);
}

Status DiffIk::Reset(
    RobotState const& measured,
    Eigen::VectorXd const& velocity,
    Eigen::VectorXd const& acceleration) {
  if (!_jerk) {
    return Status::InvalidConfig;
  }
  return _jerk->Reset(measured, velocity, acceleration);
}

Status DiffIk::SetTarget(
    int32_t task,
    pinocchio::SE3 const& pose,
    Vector6d const& twist,
    Vector6d const& acceleration) {
  if (_jerk) {
    return _jerk->SetTarget(task, pose, twist, acceleration);
  }
  if (task < 0 || task >= TaskCount() || !IsValidPose(pose) || !twist.allFinite()) {
    return Status::InvalidGoal;
  }
  _impl->SetTarget(task, pose, twist);
  return Status::Ok;
}

Status DiffIk::SetPostureTarget(Eigen::VectorXd const& position) {
  if (_jerk) {
    return _jerk->SetPostureTarget(position);
  }
  if (position.size() != _impl->joints || !position.allFinite()) {
    return Status::InvalidGoal;
  }
  _impl->postureTarget = position;
  return Status::Ok;
}

Status DiffIk::SetGain(double gain) {
  if (_jerk) {
    return _jerk->SetGain(gain);
  }
  if (!IsPositive(gain)) {
    return Status::InvalidConfig;
  }
  for (DiffIkTaskConfig& task : _impl->config.tasks) {
    task.gain = gain;
  }
  return Status::Ok;
}

Status DiffIk::RestartCommand(
    Eigen::VectorXd const& position,
    Eigen::VectorXd const& velocity,
    Eigen::VectorXd const& acceleration,
    Eigen::Array<bool, Eigen::Dynamic, 1> const& locked) {
  return _jerk ? _jerk->RestartCommand(position, velocity, acceleration, locked)
               : Status::InvalidConfig;
}

Status DiffIk::Update(RobotState const& measured, JointReference& out) {
  return _jerk ? _jerk->Update(measured, out) : _impl->Update(measured, out);
}

DiffIkDiagnostics const& DiffIk::Diagnostics() const {
  return _jerk ? _jerk->Diagnostics() : _impl->diagnostics;
}

DiffIkConfig const& DiffIk::Config() const {
  return _jerk ? _jerk->Config() : _impl->config;
}

int32_t DiffIk::TaskCount() const {
  return _jerk ? _jerk->TaskCount() : static_cast<int32_t>(_impl->tasks.size());
}

pinocchio::SE3 const& DiffIk::TaskPose(int32_t task) const {
  return _jerk ? _jerk->TaskPose(task) : _impl->tasks.at(task).pose;
}

Eigen::VectorXd const& DiffIk::CommandedPosition() const {
  return _jerk ? _jerk->Segment().position : _impl->commandedPosition;
}

Eigen::VectorXd const& DiffIk::Velocity() const {
  return _jerk ? _jerk->Segment().velocity : _impl->velocity;
}

Eigen::VectorXd const& DiffIk::PreviousVelocity() const {
  return _jerk ? _jerk->PreviousVelocity() : _impl->previousVelocity;
}

std::vector<DiffIkCollisionRow> const& DiffIk::CollisionRows() const {
  return _jerk ? _jerk->CollisionRows() : _impl->rows;
}

std::optional<int32_t> DiffIk::FindCollisionBody(std::string_view name) const {
  if (_jerk) {
    return _jerk->FindCollisionBody(name);
  }
  std::optional<int32_t> const body = _impl->collisions.FindBody(name);
  if (!body || _impl->collisions.BodyAt(*body).frame) {
    return std::nullopt;
  }
  return body;
}

Status DiffIk::SetCollisionBodyPose(int32_t body, pinocchio::SE3 const& pose) {
  if (_jerk) {
    return _jerk->SetCollisionBodyPose(body, pose);
  }
  return _impl->collisions.SetBodyPose(body, pose) ? Status::Ok : Status::InvalidConfig;
}

} // namespace superdex::control
