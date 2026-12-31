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

#include <algorithm>
#include <cstddef>
#include <optional>

namespace mochi::krylov::details::pentadiagonal {

// TODO: Avoid subnormal numbers, which are slow on Intel CPUs. The factor's blocks for the closing
// rows decay with the distance to those rows, so they become subnormal in long cycles with weak
// coupling, mostly in float.
/// @brief Block LDL^T factorization of a symmetric positive definite matrix of 4x4 blocks where
/// each row is coupled to the two rows before and after it, cyclically.
///
/// @details The last two rows close the cycle. Without them, the matrix is block pentadiagonal, so
/// the others, called open, are eliminated from both ends as in @ref BlockPentadiagonalCholesky.
/// This couples every row to the closing ones, which are eliminated last.
template <typename T>
class CyclicBlockPentadiagonalCholesky {
 public:
  static constexpr int kBlockSize = pentadiagonal::kBlockSize;

  /// @brief Whether a matrix has at least four block rows, and each one holds exactly the blocks of
  /// the rows up to two before and after it, cyclically.
  template <IsBlockSparseMatrix MatrixType>
  [[nodiscard]] static bool Supports(MatrixType const& A) {
    static_assert(MatrixType::kBlockSize == kBlockSize, "Unsupported block size.");
    int const numRows = A.BlockRows();
    for (int row = 0; row < numRows; ++row) {
      auto const columns = A.Indices(row);
      if (isize(columns) != Min(numRows, 5) || !std::ranges::is_sorted(columns)) {
        return false;
      }
      for (int const column : columns) {
        int const distance = Abs(column - row);
        if (Min(distance, numRows - distance) > 2) {
          return false;
        }
      }
    }
    return numRows >= 4;
  }

  /// @pre @ref Supports the matrix.
  template <IsBlockSparseMatrix MatrixType>
  explicit CyclicBlockPentadiagonalCholesky(MatrixType const& A)
      : _numOpenRows(A.BlockRows() - kNumClosing) {
    MOCHI_ASSERT_VERBOSE(_numOpenRows >= 2, "Too few block rows.");
    _ends.resize_noinit(static_cast<size_t>(_numOpenRows / 2 - 1));
    Factorize(A);
  }

  [[nodiscard]] int Rows() const {
    return (_numOpenRows + kNumClosing) * kBlockSize;
  }

  /// @brief Factorize another matrix with the same sparsity pattern.
  template <IsBlockSparseMatrix MatrixType>
  void Factorize(MatrixType const& A) {
    MOCHI_ASSERT_VERBOSE(A.Rows() == Rows() && Supports(A), "Sparsity pattern mismatch.");
    int row = 0;
    Pending<V8> ends = LoadFirstRows(A);
    for (auto& endFactor : _ends) {
      EliminateRow(A, row++, ends, endFactor);
    }

    // The ends meet at the last two open rows. If there's one more row, the first end takes it.
    auto first = GetEnd<0>(ends);
    auto const last = GetEnd<1>(ends);
    if (_numOpenRows % 2 != 0) {
      EliminateRow(A, row++, first, _extraRow.emplace());
    }

    Blocks<V4, kNumLast, kNumLast> blocks MOCHI_NO_INIT; // Only the upper triangle.
    blocks[0][0] = first.open.pivot - last.open.nextPivotUpdate;
    blocks[0][1] = LoadBlocks<V4>(A, _numOpenRows, row, 1) - first.open.couplingUpdate -
        Transpose4x4(last.open.couplingUpdate);
    blocks[1][1] = last.open.pivot - first.open.nextPivotUpdate;
    for (int i = 0; i < kNumClosing; ++i) {
      blocks[0][2 + i] = first.coupling[i] + last.nextCoupling[i];
      blocks[1][2 + i] = last.coupling[i] + first.nextCoupling[i];
      for (int j = 0; j <= i; ++j) {
        blocks[2 + j][2 + i] = first.closing[j][i] + last.closing[j][i];
      }
    }
    FactorizeLastRows(blocks);
  }

  /// @brief Solve for one or more right-hand sides.
  /// @param[in] x Right-hand sides, with @ref Rows rows.
  /// @param[out] y Solutions, with the size of @p x. May be the same matrix as @p x.
  template <typename Input, typename Output>
  void Solve(Input const& x, Output&& y) const {
    SolveColumns<T>(x, y, [this](T const* xColumn, T* yColumn) { SolveColumn(xColumn, yColumn); });
  }

 private:
  static constexpr int kNumClosing = 2; // Rows that close the cycle.
  static constexpr int kNumLast = 2 + kNumClosing; // Rows eliminated after both ends.

  using V4 = Simd<T, 4>;
  using V8 = Simd<T, 8>;

  template <typename V, size_t... kSizes>
  using Blocks = NdArray<V, kSizes..., 4>;

  /// Blocks of the factor for one eliminated row.
  template <typename V>
  struct FactorRow {
    pentadiagonal::FactorRow<V> open;
    Blocks<V, kNumClosing> closingLT; // L^T blocks for the closing rows.
  };

  /// Blocks of the factor for the last rows: the open rows where the ends meet and the closing
  /// ones.
  struct LastRows {
    Blocks<V4, kNumLast> invD;
    Blocks<V4, kNumLast, kNumLast> lT{}; // Zero on and below the diagonal.
  };

  /// Row to eliminate now, and what the eliminated ones change in the next and closing rows.
  template <typename V>
  struct Pending {
    pentadiagonal::Pending<V> open;
    Blocks<V, kNumClosing> coupling; // To the closing rows, up to date.
    Blocks<V, kNumClosing> nextCoupling; // The same for the next row.
    // Upper triangle of the blocks between closing rows. Each end holds one half of the original
    // blocks minus its own updates.
    Blocks<V, kNumClosing, kNumClosing> closing;
  };

  /// Right-hand sides of the row to eliminate now and of the next one, up to date.
  template <typename V>
  struct PendingRhs {
    pentadiagonal::PendingRhs<V> open;
    NdArray<V, kNumClosing> closing; // To subtract from those of the closing rows.
  };

  template <int kEnd, size_t kSize>
  [[nodiscard]] static MOCHI_FORCE_INLINE Blocks<V4, kSize> GetEnd(Blocks<V8, kSize> const& a) {
    Blocks<V4, kSize> end MOCHI_NO_INIT;
    for (size_t i = 0; i < kSize; ++i) {
      end[i] = pentadiagonal::GetEnd<kEnd>(a[i]);
    }
    return end;
  }

  template <int kEnd>
  [[nodiscard]] static MOCHI_FORCE_INLINE Pending<V4> GetEnd(Pending<V8> const& a) {
    return {
        .open = pentadiagonal::GetEnd<kEnd>(a.open),
        .coupling = GetEnd<kEnd>(a.coupling),
        .nextCoupling = GetEnd<kEnd>(a.nextCoupling),
        .closing = {GetEnd<kEnd>(a.closing[0]), GetEnd<kEnd>(a.closing[1])}};
  }

  template <int kEnd>
  [[nodiscard]] static MOCHI_FORCE_INLINE PendingRhs<V4> GetEnd(PendingRhs<V8> const& a) {
    return {
        .open = {.rhs = GetHalf<kEnd>(a.open.rhs), .nextRhs = GetHalf<kEnd>(a.open.nextRhs)},
        .closing = {GetHalf<kEnd>(a.closing[0]), GetHalf<kEnd>(a.closing[1])}};
  }

  /// Load the coupling of a row to closing row i. The row must also hold the blocks of all later
  /// columns.
  template <typename MatrixType>
  [[nodiscard]] static MOCHI_FORCE_INLINE Block<V4>
  LoadClosingBlock(MatrixType const& A, int row, int i) {
    return LoadBlock<V4>(A.Values(row)[isize(A.Indices(row)) - kNumClosing + i]);
  }

  /// Load the first row to eliminate from each end. From the start, it's coupled to both closing
  /// rows, and the second one of each end to the closest of them.
  template <typename MatrixType>
  [[nodiscard]] MOCHI_FORCE_INLINE Pending<V8> LoadFirstRows(MatrixType const& A) const {
    int const last = _numOpenRows - 1;
    Pending<V8> ends{.open = {.pivot = LoadBlocks<V8>(A, _numOpenRows, 0, 0)}};
    for (int i = 0; i < kNumClosing; ++i) {
      ends.coupling[i] = Combine(LoadClosingBlock(A, 0, i), LoadClosingBlock(A, last, i));
      for (int j = 0; j <= i; ++j) {
        auto const half = V4{T{0.5}} * LoadClosingBlock(A, _numOpenRows + j, i);
        ends.closing[j][i] = Combine(half, half);
      }
    }
    if (last > 1) { // Otherwise, the first row of each end is the second one of the other.
      Block<V4> const zeros{};
      ends.nextCoupling[0] = Combine(zeros, LoadBlocks<V4>(A, _numOpenRows, last - 1, 2));
      ends.nextCoupling[1] = Combine(LoadClosingBlock(A, 1, 1), zeros);
    }
    return ends;
  }

  /// Eliminate a row and move on to the next one, as in @ref pentadiagonal::EliminateRow, and
  /// update the closing rows.
  template <typename V, typename MatrixType>
  MOCHI_FORCE_INLINE void
  EliminateRow(MatrixType const& A, int row, Pending<V>& pending, FactorRow<V>& out) const {
    auto const [pivot, u1, u2] =
        pentadiagonal::EliminateRow(A, _numOpenRows, row, pending.open, out.open);
    Blocks<V, kNumClosing> u MOCHI_NO_INIT;
    for (int i = 0; i < kNumClosing; ++i) {
      u[i] = ForwardSubstitute(pivot, pending.coupling[i]);
      auto const scaledU = pivot.invDd * u[i];
      out.closingLT[i] = BackSubstitute(pivot, scaledU);
      pending.coupling[i] = SubtractTransposeDot(pending.nextCoupling[i], u1, scaledU);
      pending.nextCoupling[i] = -TransposeDot(u2, scaledU);
      for (int j = 0; j <= i; ++j) {
        pending.closing[j][i] = SubtractTransposeDot(pending.closing[j][i], u[j], scaledU);
      }
    }
  }

  /// Factorize the last rows, given the upper triangle of their blocks, which is overwritten.
  void FactorizeLastRows(Blocks<V4, kNumLast, kNumLast>& blocks) {
    for (int i = 0; i < kNumLast; ++i) {
      auto const pivot = FactorizePivot(blocks[i][i]);
      _lastRows.invD[i] = Inverse(pivot);
      Blocks<V4, kNumLast> u MOCHI_NO_INIT;
      for (int j = i + 1; j < kNumLast; ++j) {
        u[j] = ForwardSubstitute(pivot, blocks[i][j]);
        auto const scaledU = pivot.invDd * u[j];
        _lastRows.lT[i][j] = BackSubstitute(pivot, scaledU);
        for (int k = i + 1; k <= j; ++k) {
          blocks[k][j] = SubtractTransposeDot(blocks[k][j], u[k], scaledU);
        }
      }
    }
  }

  /// a^T B
  template <typename V>
  [[nodiscard]] static MOCHI_FORCE_INLINE V Dot(V a, Block<V> const& b) {
    return Splat<0>(a) * b[0] + Splat<1>(a) * b[1] + Splat<2>(a) * b[2] + Splat<3>(a) * b[3];
  }

  /// Solve L z = x for one row, and move on to the next one.
  template <typename V>
  [[nodiscard]] static MOCHI_FORCE_INLINE V
  ForwardRow(V xAfterNext, FactorRow<V> const& factor, PendingRhs<V>& pending) {
    V const z = pentadiagonal::ForwardRow(xAfterNext, factor.open, pending.open);
    for (int i = 0; i < kNumClosing; ++i) {
      pending.closing[i] += Dot(z, factor.closingLT[i]);
    }
    return z;
  }

  /// Solve D L^T y = z for one row, given the solution of the next two and of the closing ones.
  template <typename V>
  [[nodiscard]] static MOCHI_FORCE_INLINE V BackwardRow(
      V z,
      V next1,
      V next2,
      NdArray<V, kNumClosing> const& closing,
      FactorRow<V> const& factor) {
    auto const& [open, closingLT] = factor;
    auto const terms = [&](int i) MOCHI_FORCE_INLINE_LAMBDA {
      return open.invD[i] * z - closingLT[0][i] * closing[0] - closingLT[1][i] * closing[1] -
          open.lT2[i] * next2 - open.lT1[i] * next1;
    };
    return HSumRows(Block<V>{terms(0), terms(1), terms(2), terms(3)});
  }

  /// Solve for the last rows, given their right-hand sides.
  [[nodiscard]] MOCHI_FORCE_INLINE NdArray<V4, kNumLast> SolveLastRows(
      NdArray<V4, kNumLast> y) const {
    auto const& [invD, lT] = _lastRows;
    for (int i = 0; i < kNumLast; ++i) {
      for (int j = i + 1; j < kNumLast; ++j) {
        y[j] = SubtractDot(y[j], y[i], lT[i][j]);
      }
    }
    for (int i = kNumLast - 1; i >= 0; --i) {
      auto const terms = [&](int k) MOCHI_FORCE_INLINE_LAMBDA {
        V4 sum = invD[i][k] * y[i];
        for (int j = kNumLast - 1; j > i; --j) {
          sum -= lT[i][j][k] * y[j];
        }
        return sum;
      };
      y[i] = HSumRows(Block<V4>{terms(0), terms(1), terms(2), terms(3)});
    }
    return y;
  }

  /// Solve for one right-hand side. x and y may be the same array.
  void SolveColumn(T const* x, T* y) const {
    int const numEndRows = isize(_ends);
    T const* const xLast = x + kBlockSize * (_numOpenRows - 1);
    T* const yLast = y + kBlockSize * (_numOpenRows - 1);

    // A local copy: the compiler may not know that writing y leaves the member unchanged.
    auto const* const endFactors = _ends.data();

    // L z = x
    PendingRhs<V8> ends{.open = {.rhs = LoadEnds(x, xLast, 0), .nextRhs = LoadEnds(x, xLast, 1)}};
    for (int row = 0; row < numEndRows; ++row) {
      V8 const z = ForwardRow(LoadEnds(x, xLast, row + 2), endFactors[row], ends);
      StoreEnds(y, yLast, row, z);
    }

    auto first = GetEnd<0>(ends);
    auto const last = GetEnd<1>(ends);
    V4 const x0 = Load<V4>(xLast - kBlockSize * (numEndRows + 1));
    V4 const x1 = Load<V4>(xLast - kBlockSize * numEndRows);
    V4 zExtra{};
    if (_extraRow) {
      zExtra = ForwardRow(x1, *_extraRow, first);
    }

    // Both ends already include the right-hand sides of the last open rows, so subtract them once.
    auto const lastY = SolveLastRows(
        {first.open.rhs + (last.open.nextRhs - x0),
         last.open.rhs + (first.open.nextRhs - x1),
         Load<V4>(xLast + kBlockSize) - first.closing[0] - last.closing[0],
         Load<V4>(xLast + 2 * kBlockSize) - first.closing[1] - last.closing[1]});
    Store(yLast - kBlockSize * (numEndRows + 1), lastY[0]);
    Store(yLast - kBlockSize * numEndRows, lastY[1]);
    Store(yLast + kBlockSize, lastY[2]);
    Store(yLast + 2 * kBlockSize, lastY[3]);

    // D L^T y = z
    if (_extraRow) {
      Store(
          y + kBlockSize * numEndRows,
          BackwardRow(zExtra, lastY[0], lastY[1], {lastY[2], lastY[3]}, *_extraRow));
    }
    NdArray<V8, kNumClosing> const closing{V8{lastY[2], lastY[2]}, V8{lastY[3], lastY[3]}};
    V8 next1 = LoadEnds(y, yLast, numEndRows);
    V8 next2 = LoadEnds(y, yLast, numEndRows + 1);
    for (int row = numEndRows - 1; row >= 0; --row) {
      V8 const solution =
          BackwardRow(LoadEnds(y, yLast, row), next1, next2, closing, endFactors[row]);
      StoreEnds(y, yLast, row, solution);
      next2 = next1;
      next1 = solution;
    }
  }

  int _numOpenRows = 0; // Block rows except the closing ones.
  DynamicArray<FactorRow<V8>> _ends; // Rows eliminated from both ends, from the outside in.
  std::optional<FactorRow<V4>> _extraRow; // Eliminated after them, if their number is odd.
  LastRows _lastRows;
};

} // namespace mochi::krylov::details::pentadiagonal
