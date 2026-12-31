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

#include <mochi_core/linear_algebra/block_sparse_matrix.h>
#include <mochi_core/linear_algebra/krylov/block_pentadiagonal_kernels.h>
#include <mochi_core/linear_algebra/utils/matrix_concepts.h>
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/simd.h>

#include <cstddef>
#include <optional>

namespace mochi::krylov::details::pentadiagonal {

/// @brief Block LDL^T factorization of a symmetric positive definite block pentadiagonal matrix of
/// 4x4 blocks.
///
/// @details Rows are eliminated from both ends at the same time, until two or three are left in the
/// middle. The two ends are independent until then, so each half of a vector holds one of them.
template <typename T>
class BlockPentadiagonalCholesky {
 public:
  static constexpr int kBlockSize = pentadiagonal::kBlockSize;

  /// @brief Whether a matrix has at least two block rows, and each one holds exactly the blocks of
  /// the rows up to two before and after it.
  template <IsBlockSparseMatrix MatrixType>
  [[nodiscard]] static bool Supports(MatrixType const& A) {
    static_assert(MatrixType::kBlockSize == kBlockSize, "Unsupported block size.");
    int const numRows = A.BlockRows();
    for (int row = 0; row < numRows; ++row) {
      int const firstColumn = FirstColumn(row);
      auto const columns = A.Indices(row);
      if (isize(columns) != Min(row + 2, numRows - 1) - firstColumn + 1) {
        return false;
      }
      for (int i = 0; i < isize(columns); ++i) {
        if (columns[i] != firstColumn + i) {
          return false;
        }
      }
    }
    return numRows >= 2;
  }

  /// @pre @ref Supports the matrix.
  template <IsBlockSparseMatrix MatrixType>
  explicit BlockPentadiagonalCholesky(MatrixType const& A) : _numBlockRows(A.BlockRows()) {
    MOCHI_ASSERT_VERBOSE(_numBlockRows >= 2, "Too few block rows.");
    _ends.resize_noinit(static_cast<size_t>(_numBlockRows / 2 - 1));
    Factorize(A);
  }

  [[nodiscard]] int Rows() const {
    return _numBlockRows * kBlockSize;
  }

  /// @brief Factorize another matrix with the same sparsity pattern.
  template <IsBlockSparseMatrix MatrixType>
  void Factorize(MatrixType const& A) {
    MOCHI_ASSERT_VERBOSE(
        A.BlockRows() == _numBlockRows && Supports(A), "Sparsity pattern mismatch.");
    int row = 0;
    Pending<V8> ends{.pivot = LoadBlocks<V8>(A, _numBlockRows, 0, 0)};
    for (auto& endFactor : _ends) {
      EliminateRow(A, _numBlockRows, row++, ends, endFactor);
    }

    // The ends meet at the last two rows. If there's one more row, the first end takes it.
    auto first = GetEnd<0>(ends);
    auto const last = GetEnd<1>(ends);
    if (_numBlockRows % 2 != 0) {
      EliminateRow(A, _numBlockRows, row++, first, _extraRow.emplace());
    }
    auto const w = LoadBlocks<V4>(A, _numBlockRows, row, 1) - first.couplingUpdate -
        Transpose4x4(last.couplingUpdate);
    auto const pivot = FactorizePivot(first.pivot - last.nextPivotUpdate);
    auto const u = ForwardSubstitute(pivot, w);
    auto const scaledU = pivot.invDd * u;
    _lastRows.invD0 = Inverse(pivot);
    _lastRows.lT = BackSubstitute(pivot, scaledU);
    _lastRows.invD1 = Inverse(
        FactorizePivot(SubtractTransposeDot(last.pivot - first.nextPivotUpdate, u, scaledU)));
  }

  /// @brief Solve for one or more right-hand sides.
  /// @param[in] x Right-hand sides, with @ref Rows rows.
  /// @param[out] y Solutions, with the size of @p x. May be the same matrix as @p x.
  template <typename Input, typename Output>
  void Solve(Input const& x, Output&& y) const {
    SolveColumns<T>(x, y, [this](T const* xColumn, T* yColumn) { SolveColumn(xColumn, yColumn); });
  }

 private:
  using V4 = Simd<T, 4>;
  using V8 = Simd<T, 8>;

  /// Blocks of the factor for the last two rows.
  struct LastRows {
    Block<V4> invD0;
    Block<V4> lT;
    Block<V4> invD1;
  };

  /// Solve D L^T y = z for one row, given the solution of the next two.
  template <typename V>
  [[nodiscard]] static MOCHI_FORCE_INLINE V
  BackwardRow(V z, V next1, V next2, FactorRow<V> const& factor) {
    auto const& [invD, lT1, lT2] = factor;
    return HSumRows(
        Block<V>{
            invD[0] * z - lT2[0] * next2 - lT1[0] * next1,
            invD[1] * z - lT2[1] * next2 - lT1[1] * next1,
            invD[2] * z - lT2[2] * next2 - lT1[2] * next1,
            invD[3] * z - lT2[3] * next2 - lT1[3] * next1});
  }

  /// Solve for one right-hand side. x and y may be the same array.
  void SolveColumn(T const* x, T* y) const {
    int const numEndRows = isize(_ends);
    T const* const xLast = x + kBlockSize * (_numBlockRows - 1);
    T* const yLast = y + kBlockSize * (_numBlockRows - 1);

    // A local copy: the compiler may not know that writing y leaves the member unchanged.
    auto const* const endFactors = _ends.data();

    // L z = x
    PendingRhs<V8> ends{.rhs = LoadEnds(x, xLast, 0), .nextRhs = LoadEnds(x, xLast, 1)};
    for (int row = 0; row < numEndRows; ++row) {
      V8 const z = ForwardRow(LoadEnds(x, xLast, row + 2), endFactors[row], ends);
      StoreEnds(y, yLast, row, z);
    }

    PendingRhs<V4> first{.rhs = GetHalf<0>(ends.rhs), .nextRhs = GetHalf<0>(ends.nextRhs)};
    PendingRhs<V4> const last{.rhs = GetHalf<1>(ends.rhs), .nextRhs = GetHalf<1>(ends.nextRhs)};
    V4 const x0 = Load<V4>(xLast - kBlockSize * (numEndRows + 1));
    V4 const x1 = Load<V4>(xLast - kBlockSize * numEndRows);
    V4 zExtra{};
    if (_extraRow) {
      zExtra = ForwardRow(x1, *_extraRow, first);
    }
    auto const& [invD0, lT, invD1] = _lastRows;

    // Both ends already include the right-hand sides of these two rows, so subtract them once.
    V4 const z0 = first.rhs + (last.nextRhs - x0);
    V4 const z1 = SubtractDot(last.rhs + (first.nextRhs - x1), z0, lT);

    // D L^T y = z
    V4 const y1 = DotVecMat4x4(z1, invD1); // D^-1 is symmetric.
    V4 const y0 = HSumRows(
        Block<V4>{
            invD0[0] * z0 - lT[0] * y1,
            invD0[1] * z0 - lT[1] * y1,
            invD0[2] * z0 - lT[2] * y1,
            invD0[3] * z0 - lT[3] * y1});
    Store(yLast - kBlockSize * numEndRows, y1);
    Store(yLast - kBlockSize * (numEndRows + 1), y0);
    if (_extraRow) {
      Store(y + kBlockSize * numEndRows, BackwardRow(zExtra, y0, y1, *_extraRow));
    }
    V8 next1 = LoadEnds(y, yLast, numEndRows);
    V8 next2 = LoadEnds(y, yLast, numEndRows + 1);
    for (int row = numEndRows - 1; row >= 0; --row) {
      V8 const solution = BackwardRow(LoadEnds(y, yLast, row), next1, next2, endFactors[row]);
      StoreEnds(y, yLast, row, solution);
      next2 = next1;
      next1 = solution;
    }
  }

  int _numBlockRows = 0;
  DynamicArray<FactorRow<V8>> _ends; // Rows eliminated from both ends, from the outside in.
  std::optional<FactorRow<V4>> _extraRow; // Eliminated after them, if the number of rows is odd.
  LastRows _lastRows;
};

} // namespace mochi::krylov::details::pentadiagonal
