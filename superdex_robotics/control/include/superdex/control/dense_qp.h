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

namespace superdex::control {

/* @brief min 1/2 x'Hx + g'x  s.t.  C'x >= b, for small dense problems with H positive definite:
 * the dual active-set method of Goldfarb and Idnani (1983). It is exact up to rounding (no
 * tolerances to tune) and starts from the unconstrained minimizer each solve; with n variables
 * and m constraints each iteration costs O(n^2 + n m). Sized at construction; no heap allocation
 * in Solve. */
class DenseActiveSetQp {
 public:
  struct Result {
    Status status = Status::Ok;
    int32_t iterations = 0;
    int32_t active = 0;
  };

  DenseActiveSetQp(Eigen::Index variables, Eigen::Index constraints);

  /* H (n x n, positive definite; only the lower triangle is read) and g. */
  [[nodiscard]] Eigen::MatrixXd& Hessian() {
    return _hessian;
  }
  [[nodiscard]] Eigen::VectorXd& Gradient() {
    return _gradient;
  }
  /* Column k of C (n x m) and b_k: constraint k is C.col(k)'x >= b_k. A zero column with
   * b_k <= 0, or b_k = -infinity, imposes nothing; b_k = +infinity admits no x. */
  [[nodiscard]] Eigen::MatrixXd& Constraints() {
    return _constraints;
  }
  [[nodiscard]] Eigen::VectorXd& Bounds() {
    return _bounds;
  }

  /* Declares the first 2n columns of C to be I and -I (a box on x: b holds its lower bounds and
   * minus its upper bounds), so that Solve forms their products C_k'x = +-x_k directly. Declares
   * nothing if they are not. */
  void DeclareBoxColumns();

  /* Returns InvalidState when H is not positive definite or an input is not finite, Infeasible
   * when the constraints admit no x, SolverFailed when the iteration limit is reached. */
  [[nodiscard]] Result Solve();

  [[nodiscard]] Eigen::VectorXd const& Solution() const {
    return _x;
  }
  /* The multiplier of every constraint at the solution (zero for the inactive). */
  [[nodiscard]] Eigen::VectorXd const& Multipliers() const {
    return _multipliers;
  }

 private:
  /* Adds the constraint whose transformed normal is _d to the active set; false when it is
   * linearly dependent on the active ones. */
  bool AddConstraint();
  /* Drops active constraint position l. */
  void DropConstraint(Eigen::Index position);

  Eigen::Index _n;
  Eigen::Index _m;
  Eigen::MatrixXd _hessian;
  Eigen::VectorXd _gradient;
  Eigen::MatrixXd _constraints;
  Eigen::VectorXd _bounds;
  Eigen::VectorXd _x;
  Eigen::VectorXd _multipliers;
  // Working state: J = L^-T Q (L the Cholesky factor of H), R upper triangular over the active set.
  Eigen::MatrixXd _factor;
  Eigen::MatrixXd _j;
  Eigen::MatrixXd _r;
  Eigen::VectorXd _d;
  Eigen::VectorXd _z;
  Eigen::VectorXd _step;
  Eigen::VectorXd _u;
  Eigen::VectorXi _active;
  Eigen::VectorXi _activeIndex;
  Eigen::VectorXd _slack;
  Eigen::VectorXd _columnNorms; /* |C_k|, once per Solve */
  bool _boxColumns = false;
  Eigen::Index _q = 0;
};

} // namespace superdex::control
