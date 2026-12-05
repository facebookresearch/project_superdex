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

#include <superdex/control/dense_qp.h>

#include "collide_qp_fixtures.h"

#include <gtest/gtest.h>
#include <osqp.h>

#include <limits>
#include <random>
#include <vector>

namespace superdex::control {
namespace {

/* The KKT conditions of min 1/2 x'Hx + g'x s.t. C'x >= b at (x, u): stationarity, primal and
 * dual feasibility and complementarity, each as its largest violation. */
struct Kkt {
  double stationarity;
  double primal;
  double dual;
  double complementarity;
};

Kkt Check(DenseActiveSetQp& qp) {
  Eigen::VectorXd const& x = qp.Solution();
  Eigen::VectorXd const& u = qp.Multipliers();
  Eigen::VectorXd const slack = qp.Constraints().transpose() * x - qp.Bounds();
  Eigen::MatrixXd const h = qp.Hessian().selfadjointView<Eigen::Lower>();
  return {
      .stationarity = (h * x + qp.Gradient() - qp.Constraints() * u).cwiseAbs().maxCoeff(),
      .primal = std::max(0.0, -slack.minCoeff()),
      .dual = std::max(0.0, -u.minCoeff()),
      .complementarity = u.cwiseProduct(slack).cwiseAbs().maxCoeff()};
}

/* The same problem solved by OSQP with tight tolerances and polishing: the reference for the
 * cross-checks. */
struct OsqpResult {
  bool solved = false;
  Eigen::VectorXd x;
};

OsqpResult SolveWithOsqp(DenseActiveSetQp& qp, double eps, c_int maxIterations) {
  Eigen::Index const n = qp.Hessian().rows();
  Eigen::Index const m = qp.Bounds().size();
  std::vector<c_float> pValues;
  std::vector<c_int> pRows;
  std::vector<c_int> pColumns;
  std::vector<c_float> aValues;
  std::vector<c_int> aRows;
  std::vector<c_int> aColumns;
  for (Eigen::Index column = 0; column < n; ++column) {
    pColumns.push_back(static_cast<c_int>(pRows.size()));
    for (Eigen::Index row = 0; row <= column; ++row) {
      pRows.push_back(static_cast<c_int>(row));
      pValues.push_back(qp.Hessian()(column, row));
    }
    aColumns.push_back(static_cast<c_int>(aRows.size()));
    for (Eigen::Index row = 0; row < m; ++row) {
      aRows.push_back(static_cast<c_int>(row));
      aValues.push_back(qp.Constraints()(column, row));
    }
  }
  pColumns.push_back(static_cast<c_int>(pRows.size()));
  aColumns.push_back(static_cast<c_int>(aRows.size()));
  Eigen::VectorXd gradient = qp.Gradient();
  Eigen::VectorXd lower = qp.Bounds().cwiseMax(-OSQP_INFTY);
  Eigen::VectorXd upper = Eigen::VectorXd::Constant(m, OSQP_INFTY);
  OSQPData data{};
  data.n = static_cast<c_int>(n);
  data.m = static_cast<c_int>(m);
  data.P = csc_matrix(
      data.n,
      data.n,
      static_cast<c_int>(pValues.size()),
      pValues.data(),
      pRows.data(),
      pColumns.data());
  data.A = csc_matrix(
      data.m,
      data.n,
      static_cast<c_int>(aValues.size()),
      aValues.data(),
      aRows.data(),
      aColumns.data());
  data.q = gradient.data();
  data.l = lower.data();
  data.u = upper.data();
  OSQPSettings settings;
  osqp_set_default_settings(&settings);
  settings.eps_abs = eps;
  settings.eps_rel = eps;
  settings.max_iter = maxIterations;
  settings.polish = 1;
  settings.verbose = 0;
  OSQPWorkspace* workspace = nullptr;
  OsqpResult result;
  if (osqp_setup(&workspace, &data, &settings) == 0 && osqp_solve(workspace) == 0) {
    result.solved = workspace->info->status_val == OSQP_SOLVED;
    result.x = Eigen::Map<Eigen::VectorXd>(workspace->solution->x, n);
  }
  osqp_cleanup(workspace);
  c_free(data.P);
  c_free(data.A);
  return result;
}

TEST(DenseActiveSetQp, SolvesRandomStrictlyConvexProblems) {
  // Random positive definite H, random constraints that a known point meets with margin: the
  // solution satisfies the KKT conditions to rounding.
  std::mt19937 random{3};
  std::normal_distribution<double> normal;
  for (int sample = 0; sample < 200; ++sample) {
    Eigen::Index const n = 2 + sample % 12;
    Eigen::Index const m = 1 + (sample * 7) % 30;
    DenseActiveSetQp qp{n, m};
    Eigen::MatrixXd const a =
        Eigen::MatrixXd::NullaryExpr(n + 2, n, [&] { return normal(random); });
    qp.Hessian() = a.transpose() * a + 0.1 * Eigen::MatrixXd::Identity(n, n);
    qp.Gradient() = Eigen::VectorXd::NullaryExpr(n, [&] { return 10.0 * normal(random); });
    qp.Constraints() = Eigen::MatrixXd::NullaryExpr(n, m, [&] { return normal(random); });
    Eigen::VectorXd const inside = Eigen::VectorXd::NullaryExpr(n, [&] { return normal(random); });
    qp.Bounds() = qp.Constraints().transpose() * inside -
        Eigen::VectorXd::NullaryExpr(m, [&] { return std::abs(normal(random)); });
    ASSERT_EQ(qp.Solve().status, Status::Ok) << "sample " << sample;
    Kkt const kkt = Check(qp);
    double const scale = 1.0 + qp.Gradient().cwiseAbs().maxCoeff();
    EXPECT_LT(kkt.stationarity, 1e-9 * scale) << "sample " << sample;
    EXPECT_LT(kkt.primal, 1e-9 * scale) << "sample " << sample;
    EXPECT_LT(kkt.dual, 1e-12) << "sample " << sample;
    EXPECT_LT(kkt.complementarity, 1e-8 * scale) << "sample " << sample;
  }
}

TEST(DenseActiveSetQp, SolvesBoxesWithRowsAndUnusedRows) {
  // The jerk QP's shape: every variable boxed (two constraints each), a few dense rows, and
  // unused rows (zero, with a -inf bound).
  std::mt19937 random{11};
  std::normal_distribution<double> normal;
  constexpr Eigen::Index kN = 10;
  constexpr Eigen::Index kRows = 4;
  for (int sample = 0; sample < 100; ++sample) {
    DenseActiveSetQp qp{kN, 2 * kN + kRows};
    Eigen::MatrixXd const a = Eigen::MatrixXd::NullaryExpr(kN, kN, [&] { return normal(random); });
    qp.Hessian() = a.transpose() * a + 1e-3 * Eigen::MatrixXd::Identity(kN, kN);
    qp.Gradient() = Eigen::VectorXd::NullaryExpr(kN, [&] { return 5.0 * normal(random); });
    qp.Constraints().setZero();
    qp.Constraints().leftCols(kN).setIdentity();
    qp.Constraints().middleCols(kN, kN) = -Eigen::MatrixXd::Identity(kN, kN);
    qp.Bounds().head(kN).setConstant(-1.0);
    qp.Bounds().segment(kN, kN).setConstant(-1.0);
    for (Eigen::Index row = 0; row < kRows; ++row) {
      if (row % 2 == 0) {
        qp.Constraints().col(2 * kN + row) =
            Eigen::VectorXd::NullaryExpr(kN, [&] { return normal(random); });
        qp.Bounds()[2 * kN + row] = -0.5;
      } else {
        qp.Bounds()[2 * kN + row] = -std::numeric_limits<double>::infinity();
      }
    }
    ASSERT_EQ(qp.Solve().status, Status::Ok) << "sample " << sample;
    Kkt const kkt = Check(qp);
    EXPECT_LT(kkt.stationarity, 1e-9) << "sample " << sample;
    EXPECT_LT(kkt.primal, 1e-9) << "sample " << sample;
    EXPECT_LT(kkt.dual, 1e-12) << "sample " << sample;
  }
}

TEST(DenseActiveSetQp, MatchesOsqpOnRandomBoxedProblems) {
  // DiffIk's shape: every variable boxed, a few one-sided dense rows. OSQP at tight tolerances
  // with polishing finds the same minimizer.
  std::mt19937 random{5};
  std::normal_distribution<double> normal;
  int compared = 0;
  for (int sample = 0; sample < 100; ++sample) {
    Eigen::Index const n = 7 + sample % 8;
    Eigen::Index const rows = sample % 9;
    DenseActiveSetQp qp{n, 2 * n + rows};
    Eigen::MatrixXd const a = Eigen::MatrixXd::NullaryExpr(6, n, [&] { return normal(random); });
    qp.Hessian() = a.transpose() * a + 1e-2 * Eigen::MatrixXd::Identity(n, n);
    qp.Gradient() = Eigen::VectorXd::NullaryExpr(n, [&] { return 5.0 * normal(random); });
    qp.Constraints().setZero();
    qp.Constraints().leftCols(n).setIdentity();
    qp.Constraints().middleCols(n, n) = -Eigen::MatrixXd::Identity(n, n);
    qp.Bounds().head(2 * n).setConstant(-1.0);
    for (Eigen::Index row = 0; row < rows; ++row) {
      qp.Constraints().col(2 * n + row) =
          Eigen::VectorXd::NullaryExpr(n, [&] { return normal(random); });
      qp.Bounds()[2 * n + row] = -0.3 * std::abs(normal(random));
    }
    ASSERT_EQ(qp.Solve().status, Status::Ok) << "sample " << sample;
    OsqpResult const reference = SolveWithOsqp(qp, 1e-10, 200000);
    if (!reference.solved) {
      continue;
    }
    ++compared;
    EXPECT_LT((qp.Solution() - reference.x).cwiseAbs().maxCoeff(), 1e-6) << "sample " << sample;
  }
  EXPECT_GE(compared, 95);
}

TEST(DenseActiveSetQp, SolvesNearlyParallelRowsExactly) {
  // Arms wrapping around each other give many collision rows with nearly parallel normals, where
  // ADMM stalls. The active-set method meets the KKT conditions to rounding, and OSQP agrees
  // whenever it converges at tight tolerances.
  std::mt19937 random{7};
  std::normal_distribution<double> normal;
  constexpr Eigen::Index kN = 14;
  constexpr Eigen::Index kRows = 12;
  for (int sample = 0; sample < 50; ++sample) {
    DenseActiveSetQp qp{kN, 2 * kN + kRows};
    Eigen::MatrixXd const jacobian =
        Eigen::MatrixXd::NullaryExpr(12, kN, [&] { return normal(random); });
    qp.Hessian() = jacobian.transpose() * jacobian + 1e-4 * Eigen::MatrixXd::Identity(kN, kN);
    qp.Gradient() = Eigen::VectorXd::NullaryExpr(kN, [&] { return 3.0 * normal(random); });
    qp.Constraints().setZero();
    qp.Constraints().leftCols(kN).setIdentity();
    qp.Constraints().middleCols(kN, kN) = -Eigen::MatrixXd::Identity(kN, kN);
    qp.Bounds().head(2 * kN).setConstant(-2.0);
    Eigen::VectorXd const normal0 =
        Eigen::VectorXd::NullaryExpr(kN, [&] { return normal(random); }).normalized();
    for (Eigen::Index row = 0; row < kRows; ++row) {
      qp.Constraints().col(2 * kN + row) =
          normal0 + 1e-3 * Eigen::VectorXd::NullaryExpr(kN, [&] { return normal(random); });
      qp.Bounds()[2 * kN + row] = 0.2 + 1e-3 * normal(random);
    }
    ASSERT_EQ(qp.Solve().status, Status::Ok) << "sample " << sample;
    Kkt const kkt = Check(qp);
    double const scale = 1.0 + qp.Gradient().cwiseAbs().maxCoeff();
    EXPECT_LT(kkt.stationarity, 1e-8 * scale) << "sample " << sample;
    EXPECT_LT(kkt.primal, 1e-9 * scale) << "sample " << sample;
    EXPECT_LT(kkt.dual, 1e-12) << "sample " << sample;
    OsqpResult const reference = SolveWithOsqp(qp, 1e-10, 200000);
    if (reference.solved) {
      EXPECT_LT((qp.Solution() - reference.x).cwiseAbs().maxCoeff(), 1e-5) << "sample " << sample;
    }
  }
}

TEST(DenseActiveSetQp, SolvesTheJerkStudysHardestCollideQps) {
  // Real QPs from the jerk-limited DiffIk's collide-stress runs (both hands driven into each other;
  // 10-14 nearly parallel collision rows), where cold OSQP hit its iteration cap or returned an
  // accepted answer far from the minimiser. The active-set method reproduces the exact minimiser.
  for (fixtures::CollideQp const& fixture : fixtures::kCollideQps) {
    constexpr Eigen::Index kN = fixtures::kVariables;
    DenseActiveSetQp qp{kN, fixtures::kConstraints};
    Eigen::Index entry = 0;
    for (Eigen::Index row = 0; row < kN; ++row) {
      for (Eigen::Index column = 0; column <= row; ++column) {
        qp.Hessian()(row, column) = fixture.lowerHessian[entry++];
      }
    }
    qp.Gradient() = Eigen::Map<Eigen::VectorXd const>(fixture.gradient.data(), kN);
    qp.Constraints().setZero();
    qp.Constraints().leftCols(kN).setIdentity();
    qp.Constraints().middleCols(kN, kN) = -Eigen::MatrixXd::Identity(kN, kN);
    qp.Constraints().rightCols(fixtures::kRows) =
        Eigen::Map<Eigen::MatrixXd const>(fixture.rowColumns.data(), kN, fixtures::kRows);
    qp.Bounds() = Eigen::Map<Eigen::VectorXd const>(fixture.bounds.data(), fixtures::kConstraints);
    ASSERT_EQ(qp.Solve().status, Status::Ok) << fixture.name;
    Eigen::Map<Eigen::VectorXd const> const exact(fixture.solution.data(), kN);
    EXPECT_LT((qp.Solution() - exact).cwiseAbs().maxCoeff(), 1e-8) << fixture.name;
    EXPECT_LT(Check(qp).primal, 1e-9) << fixture.name;
  }
}

TEST(DenseActiveSetQp, RejectsAnIndefiniteHessianOrNonFiniteInput) {
  DenseActiveSetQp qp{2, 1};
  qp.Hessian() << 1.0, 0.0, 0.0, -1.0;
  qp.Constraints() << 1.0, 0.0;
  EXPECT_EQ(qp.Solve().status, Status::InvalidState);
  qp.Hessian() << 1.0, 0.0, 0.0, 1.0;
  qp.Gradient() << std::numeric_limits<double>::quiet_NaN(), 0.0;
  EXPECT_EQ(qp.Solve().status, Status::InvalidState);
  qp.Gradient() << 0.0, 0.0;
  qp.Bounds() << std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(qp.Solve().status, Status::InvalidState);
}

TEST(DenseActiveSetQp, ReportsInfeasibleConstraints) {
  // x >= 1 and -x >= 0 admit no x.
  DenseActiveSetQp qp{1, 2};
  qp.Hessian() << 1.0;
  qp.Gradient() << 0.0;
  qp.Constraints() << 1.0, -1.0;
  qp.Bounds() << 1.0, 0.0;
  EXPECT_EQ(qp.Solve().status, Status::Infeasible);
  // x >= +infinity admits none either; x >= -infinity imposes nothing.
  qp.Bounds() << std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity();
  EXPECT_EQ(qp.Solve().status, Status::Infeasible);
  qp.Bounds() << -std::numeric_limits<double>::infinity(), 0.0;
  ASSERT_EQ(qp.Solve().status, Status::Ok);
  EXPECT_NEAR(qp.Solution()[0], 0.0, 1e-12);
}

} // namespace
} // namespace superdex::control
