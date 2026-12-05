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

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <limits>

namespace superdex::control {
namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
// Relative size below which a step direction or a constraint's new pivot counts as zero.
constexpr double kZero = 1e-14;
// Relative violation [of 1 + |b_k| + |C_k| |x|] below which a constraint counts as met.
constexpr double kFeasibility = 1e-11;

/* The rotation [c s; -s c] that maps (a, b) to (h, 0), h = hypot(a, b) with a's sign rule. */
void Givens(double a, double b, double& c, double& s, double& h) {
  h = std::hypot(a, b);
  if (h == 0.0) {
    c = 1.0;
    s = 0.0;
    return;
  }
  c = a / h;
  s = b / h;
}

} // namespace

DenseActiveSetQp::DenseActiveSetQp(Eigen::Index variables, Eigen::Index constraints)
    : _n(variables),
      _m(constraints),
      _hessian(Eigen::MatrixXd::Zero(variables, variables)),
      _gradient(Eigen::VectorXd::Zero(variables)),
      _constraints(Eigen::MatrixXd::Zero(variables, constraints)),
      _bounds(Eigen::VectorXd::Zero(constraints)),
      _x(Eigen::VectorXd::Zero(variables)),
      _multipliers(Eigen::VectorXd::Zero(constraints)),
      _factor(Eigen::MatrixXd::Zero(variables, variables)),
      _j(Eigen::MatrixXd::Zero(variables, variables)),
      _r(Eigen::MatrixXd::Zero(variables, variables)),
      _d(Eigen::VectorXd::Zero(variables)),
      _z(Eigen::VectorXd::Zero(variables)),
      _step(Eigen::VectorXd::Zero(variables)),
      _u(Eigen::VectorXd::Zero(variables + 1)),
      _active(Eigen::VectorXi::Constant(variables, -1)),
      _activeIndex(Eigen::VectorXi::Constant(constraints, -1)),
      _slack(Eigen::VectorXd::Zero(constraints)),
      _columnNorms(Eigen::VectorXd::Zero(constraints)) {}

bool DenseActiveSetQp::AddConstraint() {
  // Rotate d's tail into position q, applying the same rotations to J's columns, so that
  // J's first q + 1 columns span the active normals (in H's metric) and R gains column q.
  for (Eigen::Index k = _n - 1; k > _q; --k) {
    double c = 1.0;
    double s = 0.0;
    double h = 0.0;
    Givens(_d[k - 1], _d[k], c, s, h);
    if (s == 0.0) {
      continue;
    }
    _d[k - 1] = h;
    _d[k] = 0.0;
    for (Eigen::Index row = 0; row < _n; ++row) {
      double const first = _j(row, k - 1);
      double const second = _j(row, k);
      _j(row, k - 1) = c * first + s * second;
      _j(row, k) = -s * first + c * second;
    }
  }
  if (std::abs(_d[_q]) <= kZero * std::max(1.0, _d.head(_q + 1).norm())) {
    return false;
  }
  _r.col(_q).head(_q + 1) = _d.head(_q + 1);
  ++_q;
  return true;
}

void DenseActiveSetQp::DropConstraint(Eigen::Index position) {
  _activeIndex[_active[position]] = -1;
  for (Eigen::Index k = position; k + 1 < _q; ++k) {
    _active[k] = _active[k + 1];
    _activeIndex[_active[k]] = static_cast<int32_t>(k);
    _u[k] = _u[k + 1];
    _r.col(k).head(_q) = _r.col(k + 1).head(_q);
  }
  _active[_q - 1] = -1;
  // R is now upper Hessenberg from column position on: restore it with rotations of rows k, k+1
  // (and of J's columns k, k+1).
  for (Eigen::Index k = position; k + 1 < _q; ++k) {
    double c = 1.0;
    double s = 0.0;
    double h = 0.0;
    Givens(_r(k, k), _r(k + 1, k), c, s, h);
    if (s == 0.0) {
      continue;
    }
    for (Eigen::Index column = k; column + 1 < _q; ++column) {
      double const first = _r(k, column);
      double const second = _r(k + 1, column);
      _r(k, column) = c * first + s * second;
      _r(k + 1, column) = -s * first + c * second;
    }
    for (Eigen::Index row = 0; row < _n; ++row) {
      double const first = _j(row, k);
      double const second = _j(row, k + 1);
      _j(row, k) = c * first + s * second;
      _j(row, k + 1) = -s * first + c * second;
    }
  }
  _r.col(_q - 1).setZero();
  _r.row(_q - 1).setZero();
  --_q;
}

void DenseActiveSetQp::DeclareBoxColumns() {
  _boxColumns = _m >= 2 * _n && _constraints.leftCols(_n) == Eigen::MatrixXd::Identity(_n, _n) &&
      _constraints.middleCols(_n, _n) == -Eigen::MatrixXd::Identity(_n, _n);
}

DenseActiveSetQp::Result DenseActiveSetQp::Solve() {
  Result result;
  if (!_hessian.allFinite() || !_gradient.allFinite() || !_constraints.allFinite() ||
      _bounds.hasNaN()) {
    result.status = Status::InvalidState;
    return result;
  }
  if ((_bounds.array() == kInfinity).any()) {
    result.status = Status::Infeasible;
    return result;
  }
  // H = L L': J = L^-T, x the unconstrained minimizer.
  Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> cholesky(_factor = _hessian);
  if (cholesky.info() != Eigen::Success) {
    result.status = Status::InvalidState;
    return result;
  }
  _j.setIdentity();
  cholesky.matrixU().solveInPlace(_j);
  _x = -_gradient;
  cholesky.solveInPlace(_x);
  _r.setZero();
  _q = 0;
  _active.setConstant(-1);
  _activeIndex.setConstant(-1);
  _multipliers.setZero();
  for (Eigen::Index k = 0; k < _m; ++k) {
    _columnNorms[k] = _constraints.col(k).norm();
  }
  auto const limit = static_cast<int32_t>(10 * (_n + _m) + 10);
  while (true) {
    // The most violated constraint.
    // Box columns: +-x_k is the product's exact value but for the sign of a zero, which no test
    // below reads. The rows' products are the full product's (the same kernel per row).
    if (_boxColumns) {
      Eigen::Index const rows = _m - 2 * _n;
      _slack.head(_n) = _x;
      _slack.segment(_n, _n) = -_x;
      _slack.tail(rows).noalias() = _constraints.rightCols(rows).transpose() * _x;
    } else {
      _slack.noalias() = _constraints.transpose() * _x;
    }
    _slack -= _bounds;
    Eigen::Index violated = -1;
    double worst = 0.0;
    double const size = _x.norm();
    for (Eigen::Index k = 0; k < _m; ++k) {
      if (_activeIndex[k] >= 0) {
        continue;
      }
      double const tolerance = kFeasibility * (1.0 + std::abs(_bounds[k]) + _columnNorms[k] * size);
      if (_slack[k] < -tolerance && _slack[k] < worst) {
        worst = _slack[k];
        violated = k;
      }
    }
    if (violated < 0) {
      break;
    }
    double added = 0.0;
    double violation = _slack[violated];
    while (true) {
      if (++result.iterations > limit) {
        result.status = Status::SolverFailed;
        return result;
      }
      _d.noalias() = _j.transpose() * _constraints.col(violated);
      _z.noalias() = _j.rightCols(_n - _q) * _d.tail(_n - _q);
      _step.head(_q) = _r.topLeftCorner(_q, _q).triangularView<Eigen::Upper>().solve(_d.head(_q));
      // Partial step: the largest dual step keeping every active multiplier nonnegative.
      double partial = kInfinity;
      Eigen::Index drop = -1;
      for (Eigen::Index k = 0; k < _q; ++k) {
        if (_step[k] > 0.0 && _u[k] / _step[k] < partial) {
          partial = _u[k] / _step[k];
          drop = k;
        }
      }
      // Full step: the primal step that meets the violated constraint.
      double const curvature = _z.dot(_constraints.col(violated));
      double const full =
          std::abs(curvature) > kZero * std::max(1.0, _z.norm() * _columnNorms[violated])
          ? -violation / curvature
          : kInfinity;
      double const t = std::min(partial, full);
      if (t == kInfinity) {
        result.status = Status::Infeasible;
        return result;
      }
      _u.head(_q) -= t * _step.head(_q);
      added += t;
      if (full == kInfinity) {
        DropConstraint(drop);
        continue;
      }
      _x += t * _z;
      if (t == full) {
        if (!AddConstraint()) {
          result.status = Status::SolverFailed;
          return result;
        }
        _active[_q - 1] = static_cast<int32_t>(violated);
        _activeIndex[violated] = static_cast<int32_t>(_q - 1);
        _u[_q - 1] = added;
        break;
      }
      DropConstraint(drop);
      violation = _constraints.col(violated).dot(_x) - _bounds[violated];
    }
  }
  for (Eigen::Index k = 0; k < _q; ++k) {
    _multipliers[_active[k]] = _u[k];
  }
  result.active = static_cast<int32_t>(_q);
  return result;
}

} // namespace superdex::control
