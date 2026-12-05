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

#include <superdex/control/acceleration_qp.h>

#include <superdex/control/dense_qp.h>

#include <osqp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace superdex::control {
namespace {

/* Keeps the Hessian positive definite when every weight on a joint is zero. */
constexpr double kHessianFloor = 1e-8;
/* A hard bound counts as active in diagnostics when the solution is this close to it. */
constexpr double kActiveTolerance = 1e-3;

bool IsValid(QpDimensions dimensions) {
  if (dimensions.jointCount <= 0 || dimensions.taskDimension <= 0) {
    return false;
  }
  // OSQP stores CSC indices as c_int; A has jointCount * (jointCount + 1) nonzeros.
  auto const joints = static_cast<uint64_t>(dimensions.jointCount);
  auto const task = static_cast<uint64_t>(dimensions.taskDimension);
  auto const maxIndex = static_cast<uint64_t>(std::numeric_limits<c_int>::max());
  return joints * (joints + 1) <= maxIndex && joints * task <= maxIndex;
}

Eigen::Index JointsOrZero(QpDimensions dimensions) {
  return IsValid(dimensions) ? dimensions.jointCount : 0;
}

Eigen::Index TaskOrZero(QpDimensions dimensions) {
  return IsValid(dimensions) ? dimensions.taskDimension : 0;
}

bool RequiresSolverSetup(QpConfig const& active, QpConfig const& candidate) {
  QpSolverSettings const& left = active.solver;
  QpSolverSettings const& right = candidate.solver;
  return active.dimensions != candidate.dimensions || left.epsAbs != right.epsAbs ||
      left.epsRel != right.epsRel || left.rho != right.rho ||
      left.maxIterations != right.maxIterations || left.adaptiveRho != right.adaptiveRho;
}

bool IsValidConfig(QpConfig const& config) {
  QpDimensions const dims = config.dimensions;
  if (!IsValid(dims)) {
    return false;
  }
  auto jointVector = [&](Eigen::VectorXd const& value) {
    return value.size() == dims.jointCount && value.allFinite();
  };
  auto nonnegativeJointVector = [&](Eigen::VectorXd const& value) {
    return jointVector(value) && (value.array() >= 0.0).all();
  };
  QpSolverSettings const& solver = config.solver;
  auto positive = [](double value) { return std::isfinite(value) && value > 0.0; };
  return config.taskWeights.size() == dims.taskDimension && config.taskWeights.allFinite() &&
      (config.taskWeights.array() >= 0.0).all() &&
      nonnegativeJointVector(config.secondaryWeights) &&
      nonnegativeJointVector(config.accelerationWeights) &&
      nonnegativeJointVector(config.effortWeights) &&
      nonnegativeJointVector(config.effortSmoothingWeights) && jointVector(config.effortLower) &&
      jointVector(config.effortUpper) &&
      (config.effortLower.array() <= config.effortUpper.array()).all() &&
      jointVector(config.velocityLower) && jointVector(config.velocityUpper) &&
      nonnegativeJointVector(config.positionMargin) &&
      nonnegativeJointVector(config.velocityMargin) &&
      (config.velocityLower.array() + config.velocityMargin.array() <
       config.velocityUpper.array() - config.velocityMargin.array())
          .all() &&
      positive(config.positionPreview) && std::isfinite(config.velocityHorizon) &&
      config.velocityHorizon >= 0.0 && config.maxConsecutiveBrakes >= 0 &&
      positive(solver.epsAbs) && positive(solver.epsRel) && positive(solver.rho) &&
      solver.maxIterations > 0 && positive(solver.inaccurateResidualTolerance) &&
      positive(solver.constraintViolationTolerance);
}

/* The velocity bounds row joint keeps after the horizon: the configured limits and the step's,
 * each with the margin inside it; a step bound within the margin of zero holds the joint at rest
 * rather than demanding it move away. */
std::pair<double, double>
VelocityRow(QpConfig const& config, QpInput const& input, Eigen::Index joint) {
  double const margin = config.velocityMargin[joint];
  return {
      std::max(
          config.velocityLower[joint] + margin, std::min(input.velocityLower[joint] + margin, 0.0)),
      std::min(
          config.velocityUpper[joint] - margin,
          std::max(input.velocityUpper[joint] - margin, 0.0))};
}

bool IsValidInput(QpInput const& input, QpDimensions dims) {
  Eigen::Index const n = dims.jointCount;
  Eigen::Index const m = dims.taskDimension;
  auto vector = [](Eigen::VectorXd const& value, Eigen::Index size) {
    return value.size() == size && value.allFinite();
  };
  auto matrix = [](Eigen::MatrixXd const& value, Eigen::Index rows, Eigen::Index cols) {
    return value.rows() == rows && value.cols() == cols && value.allFinite();
  };
  if (input.dimensions != dims || !vector(input.q, n) || !vector(input.dq, n) ||
      !vector(input.positionLower, n) || !vector(input.positionUpper, n) ||
      (input.positionLower.array() >= input.positionUpper.array()).any() ||
      input.velocityLower.size() != n || input.velocityUpper.size() != n ||
      input.velocityLower.hasNaN() || input.velocityUpper.hasNaN() ||
      (input.velocityLower.array() > 0.0).any() || (input.velocityUpper.array() < 0.0).any() ||
      !matrix(input.massMatrix, n, n) || !matrix(input.jacobian, m, n) ||
      !vector(input.desiredTaskAcceleration, m) || !vector(input.jacobianBias, m) ||
      !matrix(input.secondaryMatrix, n, n) || !vector(input.secondaryTarget, n) ||
      !vector(input.biasEffort, n) || !vector(input.actuatorEffort, n) ||
      !std::isfinite(input.dt) || input.dt <= 0.0) {
    return false;
  }
  if (input.hasPreviousEffort && !vector(input.previousEffort, n)) {
    return false;
  }
  return !input.limitEffortChange ||
      (input.hasPreviousEffort && vector(input.maxEffortChange, n) &&
       (input.maxEffortChange.array() >= 0.0).all());
}

} // namespace

QpConfig::QpConfig(QpDimensions dimensions)
    : dimensions(dimensions),
      taskWeights(Eigen::VectorXd::Ones(TaskOrZero(dimensions))),
      secondaryWeights(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      accelerationWeights(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      effortWeights(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      effortSmoothingWeights(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      effortLower(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      effortUpper(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      velocityLower(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      velocityUpper(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      positionMargin(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      velocityMargin(Eigen::VectorXd::Zero(JointsOrZero(dimensions))) {}

QpInput::QpInput(QpDimensions dimensions)
    : dimensions(dimensions),
      q(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      dq(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      positionLower(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      positionUpper(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      velocityLower(
          Eigen::VectorXd::Constant(
              JointsOrZero(dimensions),
              -std::numeric_limits<double>::infinity())),
      velocityUpper(
          Eigen::VectorXd::Constant(
              JointsOrZero(dimensions),
              std::numeric_limits<double>::infinity())),
      massMatrix(Eigen::MatrixXd::Identity(JointsOrZero(dimensions), JointsOrZero(dimensions))),
      jacobian(Eigen::MatrixXd::Zero(TaskOrZero(dimensions), JointsOrZero(dimensions))),
      desiredTaskAcceleration(Eigen::VectorXd::Zero(TaskOrZero(dimensions))),
      jacobianBias(Eigen::VectorXd::Zero(TaskOrZero(dimensions))),
      secondaryMatrix(Eigen::MatrixXd::Zero(JointsOrZero(dimensions), JointsOrZero(dimensions))),
      secondaryTarget(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      biasEffort(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      actuatorEffort(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      previousEffort(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      maxEffortChange(Eigen::VectorXd::Zero(JointsOrZero(dimensions))) {}

QpOutput::QpOutput(QpDimensions dimensions)
    : dimensions(dimensions),
      acceleration(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      effort(Eigen::VectorXd::Zero(JointsOrZero(dimensions))) {}

QpWarmStart::QpWarmStart(QpDimensions dimensions)
    : primal(Eigen::VectorXd::Zero(JointsOrZero(dimensions))),
      dual(Eigen::VectorXd::Zero(2 * JointsOrZero(dimensions))),
      primalScaling(Eigen::VectorXd::Ones(JointsOrZero(dimensions))) {}

struct AccelerationQp::Impl {
  explicit Impl(QpConfig configValue) : config(std::move(configValue)) {}

  ~Impl() {
    if (workspace != nullptr) {
      osqp_cleanup(workspace);
    }
    c_free(problem.P);
    c_free(problem.A);
  }

  Impl(Impl const&) = delete;
  Impl& operator=(Impl const&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  /* Allocates every buffer, fixes the active-set solver's box columns, and sets up OSQP with the
   * dense sparsity patterns that Step fills: the upper triangle of P and A = [I; M]. */
  bool Setup() {
    auto const n = static_cast<c_int>(config.dimensions.jointCount);
    auto const task = static_cast<Eigen::Index>(config.dimensions.taskDimension);
    c_int const constraints = 2 * n;

    // OSQP fixes the sparsity pattern at setup and drops explicit zeros, so seed every entry that
    // Step later overwrites with a nonzero value.
    pValues.resize(n * (n + 1) / 2);
    aValues.resize(n * (n + 1));
    pRows.clear();
    pColumns.clear();
    aRows.clear();
    aColumns.clear();
    for (c_int column = 0; column < n; ++column) {
      pColumns.push_back(static_cast<c_int>(pRows.size()));
      for (c_int row = 0; row <= column; ++row) {
        pRows.push_back(row);
      }
      aColumns.push_back(static_cast<c_int>(aRows.size()));
      aRows.push_back(column);
      for (c_int row = 0; row < n; ++row) {
        aRows.push_back(n + row);
      }
    }
    pColumns.push_back(static_cast<c_int>(pRows.size()));
    aColumns.push_back(static_cast<c_int>(aRows.size()));
    PackUpperTriangle(Eigen::MatrixXd::Identity(n, n));
    PackConstraintMatrix(Eigen::MatrixXd::Identity(n, n));

    linearCost = Eigen::VectorXd::Zero(n);
    lower = Eigen::VectorXd::Constant(constraints, -OSQP_INFTY);
    upper = Eigen::VectorXd::Constant(constraints, OSQP_INFTY);
    primal = Eigen::VectorXd::Zero(n);
    dual = Eigen::VectorXd::Zero(constraints);
    hessian.resize(n, n);
    gradient.resize(n);
    weightedJacobian.resize(task, n);
    weightedSecondary.resize(n, n);
    weightedMass.resize(n, n);
    taskTerm.resize(task);
    secondaryTerm.resize(n);
    effortTerm.resize(n);
    accelerationLower.resize(n);
    accelerationUpper.resize(n);
    effortLower.resize(n);
    effortUpper.resize(n);
    solutionAcceleration.resize(n);
    solutionEffort.resize(n);
    solutionDual.resize(constraints);
    stationarity.resize(n);
    // Columns: z >= accelerationLower, -z >= -accelerationUpper, then the effort rows' M z >=
    // lower and -M z >= -upper, which SolveExactly fills.
    exact.Constraints().leftCols(n).setIdentity();
    exact.Constraints().middleCols(n, n) = -Eigen::MatrixXd::Identity(n, n);
    exact.DeclareBoxColumns();

    problem.P = csc_matrix(
        n, n, static_cast<c_int>(pValues.size()), pValues.data(), pRows.data(), pColumns.data());
    problem.A = csc_matrix(
        constraints,
        n,
        static_cast<c_int>(aValues.size()),
        aValues.data(),
        aRows.data(),
        aColumns.data());
    if (problem.P == nullptr || problem.A == nullptr) {
      return false;
    }
    problem.n = n;
    problem.m = constraints;
    problem.q = linearCost.data();
    problem.l = lower.data();
    problem.u = upper.data();

    OSQPSettings settings;
    osqp_set_default_settings(&settings);
    settings.eps_abs = config.solver.epsAbs;
    settings.eps_rel = config.solver.epsRel;
    settings.max_iter = config.solver.maxIterations;
    settings.rho = config.solver.rho;
    settings.adaptive_rho = config.solver.adaptiveRho ? 1 : 0;
    settings.adaptive_rho_interval = 25;
    settings.polish = 0;
    settings.verbose = 0;
    settings.warm_start = 1;
    settings.scaled_termination = 0;
    settings.check_termination = 1;
    return osqp_setup(&workspace, &problem, &settings) == 0 && workspace != nullptr;
  }

  /* Column-major upper triangle, matching pRows/pColumns. Off-diagonal zeros are replaced by
   * epsilon only during setup, where the identity seeds the pattern. */
  void PackUpperTriangle(Eigen::MatrixXd const& matrix) {
    Eigen::Index offset = 0;
    for (Eigen::Index column = 0; column < matrix.cols(); ++column) {
      pValues.segment(offset, column + 1) = matrix.col(column).head(column + 1);
      offset += column + 1;
    }
    if (workspace == nullptr) {
      pValues = pValues.unaryExpr([](double value) {
        return value == 0.0 ? std::numeric_limits<double>::epsilon() : value;
      });
    }
  }

  /* Column-major A = [I; mass], matching aRows/aColumns. */
  void PackConstraintMatrix(Eigen::MatrixXd const& mass) {
    Eigen::Index const n = mass.cols();
    for (Eigen::Index column = 0; column < n; ++column) {
      aValues(column * (n + 1)) = 1.0;
      aValues.segment(column * (n + 1) + 1, n) = mass.col(column);
    }
    if (workspace == nullptr) {
      aValues = aValues.unaryExpr([](double value) {
        return value == 0.0 ? std::numeric_limits<double>::epsilon() : value;
      });
    }
  }

  /* Fills the cost and constraints for input. Returns Infeasible when the limits leave no
   * admissible acceleration or effort. */
  Status BuildProblem(QpInput const& input) {
    auto const n = static_cast<Eigen::Index>(config.dimensions.jointCount);
    Eigen::MatrixXd const& mass = input.massMatrix;
    Eigen::MatrixXd const& jacobian = input.jacobian;
    Eigen::MatrixXd const& secondary = input.secondaryMatrix;
    auto const taskWeight = config.taskWeights.asDiagonal();
    auto const secondaryWeight = config.secondaryWeights.asDiagonal();
    Eigen::VectorXd const& smoothingWeights =
        input.hasPreviousEffort ? config.effortSmoothingWeights : zeroJointVector;
    Eigen::VectorXd const& previousEffort =
        input.hasPreviousEffort ? input.previousEffort : zeroJointVector;

    // Objective 1/2 z'Hz + g'z: the quadratic terms of the class comment expanded and scaled by two
    // for OSQP's 1/2 convention. Weighted factors go through preallocated buffers so that no
    // product needs a heap temporary.
    weightedJacobian.noalias() = taskWeight * jacobian;
    weightedSecondary.noalias() = secondaryWeight * secondary;
    weightedMass.noalias() = (config.effortWeights + smoothingWeights).asDiagonal() * mass;
    hessian.noalias() = 2.0 * jacobian.transpose() * weightedJacobian;
    hessian.noalias() += 2.0 * secondary.transpose() * weightedSecondary;
    hessian.noalias() += 2.0 * mass.transpose() * weightedMass;
    hessian.diagonal() += 2.0 * config.accelerationWeights;
    hessian.diagonal().array() += kHessianFloor;

    taskTerm = config.taskWeights.cwiseProduct(input.desiredTaskAcceleration - input.jacobianBias);
    secondaryTerm = config.secondaryWeights.cwiseProduct(input.secondaryTarget);
    effortTerm = config.effortWeights.cwiseProduct(input.biasEffort) +
        smoothingWeights.cwiseProduct(input.biasEffort - previousEffort);
    gradient.noalias() = -2.0 * jacobian.transpose() * taskTerm;
    gradient.noalias() -= 2.0 * secondary.transpose() * secondaryTerm;
    gradient.noalias() += 2.0 * mass.transpose() * effortTerm;

    // Normalizing by the largest diagonal entry keeps OSQP's termination tolerances meaningful
    // across very different weight magnitudes.
    double const scale = std::max(kHessianFloor, hessian.diagonal().maxCoeff());
    hessian /= scale;
    gradient /= scale;

    double const dt = input.dt;
    double const preview = config.positionPreview;
    double const velocityHorizon = std::max(dt, config.velocityHorizon);
    for (Eigen::Index joint = 0; joint < n; ++joint) {
      double const q = input.q[joint];
      double const dq = input.dq[joint];
      double const margin = config.positionMargin[joint];
      // The velocity after the velocity horizon, the previewed position, and the next-step position
      // must stay in bounds.
      auto const [velocityLower, velocityUpper] = VelocityRow(config, input, joint);
      double const velocityLowerBound = (velocityLower - dq) / velocityHorizon;
      double const velocityUpperBound = (velocityUpper - dq) / velocityHorizon;
      double const previewLowerBound =
          2.0 * (input.positionLower[joint] + margin - q - preview * dq) / (preview * preview);
      double const previewUpperBound =
          2.0 * (input.positionUpper[joint] - margin - q - preview * dq) / (preview * preview);
      double const stepLowerBound = 2.0 * (input.positionLower[joint] - q - dt * dq) / (dt * dt);
      double const stepUpperBound = 2.0 * (input.positionUpper[joint] - q - dt * dq) / (dt * dt);
      accelerationLower[joint] = std::max({velocityLowerBound, previewLowerBound, stepLowerBound});
      accelerationUpper[joint] = std::min({velocityUpperBound, previewUpperBound, stepUpperBound});

      effortLower[joint] = config.effortLower[joint] - input.actuatorEffort[joint];
      effortUpper[joint] = config.effortUpper[joint] - input.actuatorEffort[joint];
      if (input.limitEffortChange) {
        effortLower[joint] =
            std::max(effortLower[joint], previousEffort[joint] - input.maxEffortChange[joint]);
        effortUpper[joint] =
            std::min(effortUpper[joint], previousEffort[joint] + input.maxEffortChange[joint]);
      }
      if (!(accelerationLower[joint] <= accelerationUpper[joint]) ||
          !(effortLower[joint] <= effortUpper[joint])) {
        return Status::Infeasible;
      }
    }
    if (!hessian.allFinite() || !gradient.allFinite()) {
      return Status::InvalidState;
    }
    lower.head(n) = accelerationLower;
    upper.head(n) = accelerationUpper;
    lower.tail(n) = effortLower - input.biasEffort;
    upper.tail(n) = effortUpper - input.biasEffort;
    linearCost = gradient;
    PackUpperTriangle(hessian);
    PackConstraintMatrix(mass);
    return Status::Ok;
  }

  /* Solves the built problem with the active-set method into solutionAcceleration and
   * solutionDual. In place of OSQP's residuals, the diagnostics report the largest bound violation
   * (set by Step) and the largest entry of H z + g + A'y. */
  Status SolveExactly(Eigen::MatrixXd const& mass, QpDiagnostics& diagnostics) {
    auto const n = static_cast<Eigen::Index>(config.dimensions.jointCount);
    exact.Hessian() = hessian;
    exact.Gradient() = gradient;
    exact.Constraints().middleCols(2 * n, n) = mass.transpose();
    exact.Constraints().rightCols(n) = -mass.transpose();
    exact.Bounds().head(n) = lower.head(n);
    exact.Bounds().segment(n, n) = -upper.head(n);
    exact.Bounds().segment(2 * n, n) = lower.tail(n);
    exact.Bounds().tail(n) = -upper.tail(n);
    DenseActiveSetQp::Result const solved = exact.Solve();
    diagnostics.iterations = solved.iterations;
    if (solved.status != Status::Ok) {
      return solved.status;
    }
    diagnostics.quality = QpSolveQuality::Solved;
    solutionAcceleration = exact.Solution().cwiseMax(accelerationLower).cwiseMin(accelerationUpper);
    // OSQP's sign convention (positive at an upper bound), so that a later ADMM solve warm-starts
    // from this one.
    Eigen::VectorXd const& multipliers = exact.Multipliers();
    solutionDual.head(n) = multipliers.segment(n, n) - multipliers.head(n);
    solutionDual.tail(n) = multipliers.tail(n) - multipliers.segment(2 * n, n);
    stationarity.noalias() = hessian * solutionAcceleration;
    stationarity += gradient + solutionDual.head(n);
    stationarity.noalias() += mass.transpose() * solutionDual.tail(n);
    diagnostics.dualResidual = stationarity.lpNorm<Eigen::Infinity>();
    return Status::Ok;
  }

  /* Solves the built problem with OSQP into solutionAcceleration and solutionDual, and accepts an
   * unconverged solution only within the residual tolerance. */
  Status SolveAdmm(QpDiagnostics& diagnostics) {
    if (!UpdateSolver()) {
      return Status::SolverFailed;
    }
    if (workspace == nullptr) {
      return Status::InvalidConfig;
    }
    if (osqp_solve(workspace) != 0) {
      return Status::SolverFailed;
    }
    OSQPInfo const* info = workspace->info;
    OSQPSolution const* solution = workspace->solution;
    if (info == nullptr || solution == nullptr || solution->x == nullptr ||
        solution->y == nullptr) {
      return Status::SolverFailed;
    }

    diagnostics.iterations = static_cast<int32_t>(info->iter);
    diagnostics.primalResidual = info->pri_res;
    diagnostics.dualResidual = info->dua_res;
    switch (info->status_val) {
      case OSQP_SOLVED:
        diagnostics.quality = QpSolveQuality::Solved;
        break;
      case OSQP_SOLVED_INACCURATE:
        diagnostics.quality = QpSolveQuality::SolvedInaccurate;
        break;
      case OSQP_MAX_ITER_REACHED:
        diagnostics.quality = QpSolveQuality::MaxIterations;
        break;
      case OSQP_PRIMAL_INFEASIBLE:
      case OSQP_PRIMAL_INFEASIBLE_INACCURATE:
        return Status::Infeasible;
      default:
        return Status::SolverFailed;
    }
    double const worstResidual = std::max(diagnostics.primalResidual, diagnostics.dualResidual);
    if (!std::isfinite(worstResidual) ||
        (diagnostics.quality != QpSolveQuality::Solved &&
         worstResidual > config.solver.inaccurateResidualTolerance)) {
      return Status::SolverFailed;
    }
    auto const n = static_cast<Eigen::Index>(config.dimensions.jointCount);
    solutionAcceleration = Eigen::Map<Eigen::VectorXd const>(solution->x, n);
    solutionDual = Eigen::Map<Eigen::VectorXd const>(solution->y, 2 * n);
    return Status::Ok;
  }

  bool UpdateSolver() {
    static_assert(std::is_same_v<c_float, double>, "OSQP must be built in double precision");
    auto const pNonzeros = static_cast<c_int>(pValues.size());
    auto const aNonzeros = static_cast<c_int>(aValues.size());
    // Updating P and A recomputes OSQP's scaling, including the cost scale derived from q, so q
    // must be installed first.
    return osqp_update_lin_cost(workspace, linearCost.data()) == 0 &&
        osqp_update_P_A(
            workspace, pValues.data(), nullptr, pNonzeros, aValues.data(), nullptr, aNonzeros) ==
        0 &&
        osqp_update_bounds(workspace, lower.data(), upper.data()) == 0 &&
        osqp_warm_start(workspace, primal.data(), dual.data()) == 0;
  }

  /* A failed active-set solve: each joint decelerates toward rest as hard as the step's
   * acceleration bounds allow, with the effort clamped to its bounds, and the warm start is
   * dropped. SolverFailed once more than config.maxConsecutiveBrakes steps in a row brake. */
  Status Brake(QpInput const& input, QpOutput& output) {
    ++consecutiveBrakes;
    ++totalBrakes;
    QpDiagnostics& diagnostics = output.diagnostics;
    diagnostics = QpDiagnostics{};
    diagnostics.quality = QpSolveQuality::Failed;
    diagnostics.braked = true;
    diagnostics.consecutiveBrakes = consecutiveBrakes;
    diagnostics.totalBrakes = totalBrakes;
    primal.setZero();
    dual.setZero();
    if (consecutiveBrakes > config.maxConsecutiveBrakes) {
      return Status::SolverFailed;
    }
    Eigen::Index const n = config.dimensions.jointCount;
    for (Eigen::Index joint = 0; joint < n; ++joint) {
      solutionAcceleration[joint] = std::min(
          std::max(-input.dq[joint] / input.dt, accelerationLower[joint]),
          accelerationUpper[joint]);
    }
    solutionEffort.noalias() = input.massMatrix * solutionAcceleration;
    solutionEffort += input.biasEffort;
    solutionEffort = solutionEffort.cwiseMax(effortLower).cwiseMin(effortUpper);
    if (!solutionAcceleration.allFinite() || !solutionEffort.allFinite()) {
      return Status::SolverFailed;
    }
    output.acceleration = solutionAcceleration;
    output.effort = solutionEffort;
    return Status::Ok;
  }

  QpConfig config;
  int32_t consecutiveBrakes = 0;
  int64_t totalBrakes = 0;
  Eigen::VectorXd zeroJointVector = Eigen::VectorXd::Zero(config.dimensions.jointCount);
  DenseActiveSetQp exact{config.dimensions.jointCount, 4 * config.dimensions.jointCount};
  OSQPWorkspace* workspace = nullptr;
  OSQPData problem{};

  /* OSQP problem data (c_float is double); OSQP keeps pointers into these. */
  Eigen::VectorXd pValues;
  std::vector<c_int> pRows;
  std::vector<c_int> pColumns;
  Eigen::VectorXd aValues;
  std::vector<c_int> aRows;
  std::vector<c_int> aColumns;
  Eigen::VectorXd linearCost;
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  Eigen::VectorXd primal;
  Eigen::VectorXd dual;

  Eigen::MatrixXd hessian;
  Eigen::VectorXd gradient;
  Eigen::MatrixXd weightedJacobian;
  Eigen::MatrixXd weightedSecondary;
  Eigen::MatrixXd weightedMass;
  Eigen::VectorXd taskTerm;
  Eigen::VectorXd secondaryTerm;
  Eigen::VectorXd effortTerm;
  Eigen::VectorXd accelerationLower;
  Eigen::VectorXd accelerationUpper;
  Eigen::VectorXd effortLower;
  Eigen::VectorXd effortUpper;
  Eigen::VectorXd solutionAcceleration;
  Eigen::VectorXd solutionEffort;
  Eigen::VectorXd solutionDual;
  Eigen::VectorXd stationarity;
};

AccelerationQp::AccelerationQp() = default;

AccelerationQp::~AccelerationQp() = default;

Status AccelerationQp::Configure(QpConfig const& config) {
  if (!IsValidConfig(config)) {
    return Status::InvalidConfig;
  }
  if (_impl != nullptr && !RequiresSolverSetup(_impl->config, config)) {
    _impl->config = config;
    return Status::Ok;
  }
  auto candidate = std::make_unique<Impl>(config);
  if (!candidate->Setup()) {
    return Status::SolverFailed;
  }
  _impl = std::move(candidate);
  return Status::Ok;
}

Status AccelerationQp::Step(QpInput const& input, QpOutput& output) {
  if (_impl == nullptr) {
    return Status::InvalidConfig;
  }
  Impl& impl = *_impl;
  QpDimensions const dims = impl.config.dimensions;
  if (output.dimensions != dims || output.acceleration.size() != dims.jointCount ||
      output.effort.size() != dims.jointCount || !IsValidInput(input, dims)) {
    return Status::InvalidState;
  }
  QpDiagnostics& diagnostics = output.diagnostics;
  diagnostics = QpDiagnostics{};
  diagnostics.quality = QpSolveQuality::Failed;
  if (Status const status = impl.BuildProblem(input); status != Status::Ok) {
    return status;
  }
  if (!impl.config.activeSetSolver) {
    if (Status const status = impl.SolveAdmm(diagnostics); status != Status::Ok) {
      return status;
    }
  } else if (Status const solved = impl.SolveExactly(input.massMatrix, diagnostics);
             solved == Status::InvalidState || solved == Status::SolverFailed) {
    return impl.Brake(input, output);
  } else if (solved != Status::Ok) {
    return solved;
  }
  impl.consecutiveBrakes = 0;
  diagnostics.totalBrakes = impl.totalBrakes;

  Eigen::Index const n = dims.jointCount;
  impl.solutionEffort.noalias() = input.massMatrix * impl.solutionAcceleration;
  impl.solutionEffort += input.biasEffort;
  if (!impl.solutionAcceleration.allFinite() || !impl.solutionEffort.allFinite() ||
      !impl.solutionDual.allFinite()) {
    return Status::SolverFailed;
  }

  diagnostics.maxConstraintViolation = std::max(
      {0.0,
       (impl.accelerationLower - impl.solutionAcceleration).maxCoeff(),
       (impl.solutionAcceleration - impl.accelerationUpper).maxCoeff(),
       (impl.effortLower - impl.solutionEffort).maxCoeff(),
       (impl.solutionEffort - impl.effortUpper).maxCoeff()});
  if (impl.config.activeSetSolver) {
    diagnostics.primalResidual = diagnostics.maxConstraintViolation;
  }
  if (diagnostics.maxConstraintViolation > impl.config.solver.constraintViolationTolerance) {
    return Status::LimitViolation;
  }

  QpConfig const& config = impl.config;
  double const dt = input.dt;
  double const preview = config.positionPreview;
  double const velocityHorizon = std::max(dt, config.velocityHorizon);
  for (Eigen::Index joint = 0; joint < n; ++joint) {
    double const qdd = impl.solutionAcceleration[joint];
    double const q = input.q[joint];
    double const dq = input.dq[joint];
    double const horizonVelocity = dq + velocityHorizon * qdd;
    double const nextPosition = q + dt * dq + 0.5 * dt * dt * qdd;
    double const previewPosition = q + preview * dq + 0.5 * preview * preview * qdd;
    double const margin = config.positionMargin[joint];
    auto const [velocityLower, velocityUpper] = VelocityRow(config, input, joint);
    diagnostics.velocityLimitActive = diagnostics.velocityLimitActive ||
        std::min(horizonVelocity - velocityLower, velocityUpper - horizonVelocity) <=
            kActiveTolerance;
    diagnostics.positionLimitActive = diagnostics.positionLimitActive ||
        std::min(
            {nextPosition - input.positionLower[joint],
             input.positionUpper[joint] - nextPosition,
             previewPosition - (input.positionLower[joint] + margin),
             input.positionUpper[joint] - margin - previewPosition}) <= kActiveTolerance;
    double const effort = impl.solutionEffort[joint];
    diagnostics.effortLimitActive = diagnostics.effortLimitActive ||
        std::min(
            effort + input.actuatorEffort[joint] - config.effortLower[joint],
            config.effortUpper[joint] - input.actuatorEffort[joint] - effort) <= kActiveTolerance;
    diagnostics.effortChangeLimitActive = diagnostics.effortChangeLimitActive ||
        (input.limitEffortChange &&
         input.maxEffortChange[joint] - std::abs(effort - input.previousEffort[joint]) <=
             kActiveTolerance);
  }

  impl.primal = impl.solutionAcceleration;
  impl.dual = impl.solutionDual;
  output.acceleration = impl.solutionAcceleration;
  output.effort = impl.solutionEffort;
  return Status::Ok;
}

void AccelerationQp::Reset() {
  if (_impl == nullptr) {
    return;
  }
  _impl->primal.setZero();
  _impl->dual.setZero();
  // Adaptive rho mutates the workspace; restore the configured value so solver history does not
  // leak across episodes or activations. Setup succeeded, so this update cannot fail.
  osqp_update_rho(_impl->workspace, _impl->config.solver.rho);
}

Status AccelerationQp::GetWarmStart(QpWarmStart& out) const {
  if (_impl == nullptr || _impl->workspace == nullptr) {
    return Status::InvalidConfig;
  }
  out.primal = _impl->primal;
  out.dual = _impl->dual;
  out.rho = _impl->workspace->settings->rho;
  OSQPScaling const* scaling = _impl->workspace->scaling;
  if (scaling != nullptr) {
    out.primalScaling = Eigen::Map<Eigen::VectorXd const>(scaling->D, out.primalScaling.size());
    out.costScaling = scaling->c;
  }
  return Status::Ok;
}

Status AccelerationQp::SetWarmStart(QpWarmStart const& warmStart) {
  if (_impl == nullptr || _impl->workspace == nullptr) {
    return Status::InvalidConfig;
  }
  if (warmStart.primal.size() != _impl->primal.size() ||
      warmStart.dual.size() != _impl->dual.size() || !warmStart.primal.allFinite() ||
      !warmStart.dual.allFinite() || !std::isfinite(warmStart.rho) || warmStart.rho <= 0.0 ||
      warmStart.primalScaling.size() != _impl->primal.size() ||
      !warmStart.primalScaling.allFinite() || (warmStart.primalScaling.array() <= 0.0).any() ||
      !std::isfinite(warmStart.costScaling) || warmStart.costScaling <= 0.0) {
    return Status::InvalidState;
  }
  OSQPScaling* scaling = _impl->workspace->scaling;
  if (scaling == nullptr &&
      ((warmStart.primalScaling.array() != 1.0).any() || warmStart.costScaling != 1.0)) {
    return Status::InvalidConfig;
  }
  if (warmStart.rho != _impl->workspace->settings->rho &&
      osqp_update_rho(_impl->workspace, warmStart.rho) != 0) {
    return Status::SolverFailed;
  }
  _impl->primal = warmStart.primal;
  _impl->dual = warmStart.dual;
  if (scaling != nullptr) {
    // Inverses as OSQP computes them, so that unscaling matches the live solver bit for bit.
    for (Eigen::Index index = 0; index < warmStart.primalScaling.size(); ++index) {
      scaling->D[index] = warmStart.primalScaling[index];
      scaling->Dinv[index] = 1.0 / warmStart.primalScaling[index];
    }
    scaling->c = warmStart.costScaling;
    scaling->cinv = 1.0 / warmStart.costScaling;
  }
  return Status::Ok;
}

bool AccelerationQp::IsConfigured() const {
  return _impl != nullptr;
}

QpConfig const& AccelerationQp::Config() const {
  static QpConfig const kUnconfigured{QpDimensions{}};
  return _impl != nullptr ? _impl->config : kUnconfigured;
}

} // namespace superdex::control
