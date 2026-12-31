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

#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/linear_algebra/utils/matrix_concepts.h>
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/simd.h>

// Operations shared by the factorizations of block pentadiagonal matrices of 4x4 blocks, cyclic or
// not. They eliminate rows from both ends at the same time, so each half of a vector with 8 lanes
// holds one end. "Next" always means towards the middle.
namespace mochi::krylov::details::pentadiagonal {

inline constexpr int kBlockSize = 4;

/// A 4x4 block by rows, or one per end if V has 8 lanes.
template <typename V>
using Block = NdArray<V, 4>;

/// Blocks of the factor for one eliminated row and its next two rows.
template <typename V>
struct FactorRow {
  Block<V> invD; // Inverse of the D block.
  Block<V> lT1; // L^T blocks.
  Block<V> lT2;
};

/// Row to eliminate now, and what the eliminated ones subtract from the next row.
template <typename V>
struct Pending {
  Block<V> pivot; // Diagonal block, up to date.
  Block<V> couplingUpdate; // To subtract from its coupling to the next row.
  Block<V> nextPivotUpdate; // To subtract from the next row's diagonal block.
};

/// Right-hand sides of the row to eliminate now and of the next one, up to date.
template <typename V>
struct PendingRhs {
  V rhs;
  V nextRhs;
};

/// A factorized pivot block S = L_d D_d L_d^T, with D_d diagonal and L_d unit lower triangular.
template <typename V>
struct PivotFactors {
  NdArray<V, 3> lT; // L_d^T without its last row. Only elements above the diagonal are valid.
  Block<V> invDd; // Row i repeats element i of D_d^-1 over each block's lanes.
};

/// Results of the elimination of a row that are needed to update other rows.
template <typename V>
struct EliminatedRow {
  PivotFactors<V> pivot;
  Block<V> u1; // L_d^-1 times the couplings to the next two rows.
  Block<V> u2;
};

template <int kEnd, typename T>
[[nodiscard]] MOCHI_FORCE_INLINE Block<Simd<T, 4>> GetEnd(Block<Simd<T, 8>> const& a) {
  return {GetHalf<kEnd>(a[0]), GetHalf<kEnd>(a[1]), GetHalf<kEnd>(a[2]), GetHalf<kEnd>(a[3])};
}

template <int kEnd, typename T>
[[nodiscard]] MOCHI_FORCE_INLINE Pending<Simd<T, 4>> GetEnd(Pending<Simd<T, 8>> const& a) {
  return {
      .pivot = GetEnd<kEnd>(a.pivot),
      .couplingUpdate = GetEnd<kEnd>(a.couplingUpdate),
      .nextPivotUpdate = GetEnd<kEnd>(a.nextPivotUpdate)};
}

/// Put one block of each end into the halves of a block with 8 lanes.
template <typename T>
[[nodiscard]] MOCHI_FORCE_INLINE Block<Simd<T, 8>> Combine(
    Block<Simd<T, 4>> const& a,
    Block<Simd<T, 4>> const& b) {
  using V8 = Simd<T, 8>;
  return {V8{a[0], b[0]}, V8{a[1], b[1]}, V8{a[2], b[2]}, V8{a[3], b[3]}};
}

template <typename V4, typename MatrixBlock>
[[nodiscard]] MOCHI_FORCE_INLINE Block<V4> LoadBlock(MatrixBlock const& block) {
  return {
      Load<V4>(&block(0, 0)),
      Load<V4>(&block(1, 0)),
      Load<V4>(&block(2, 0)),
      Load<V4>(&block(3, 0))};
}

/// The first column of a row's pentadiagonal blocks.
[[nodiscard]] MOCHI_FORCE_INLINE int FirstColumn(int row) {
  return Max(row - 2, 0);
}

/// Load block (row, row + distance) and, with 8 lanes, its mirror image from the other end of the
/// first @p numRows rows. The rows may also hold blocks in later columns.
template <typename V, typename MatrixType>
[[nodiscard]] MOCHI_FORCE_INLINE Block<V>
LoadBlocks(MatrixType const& A, int numRows, int row, int distance) {
  auto const load = [&](int i, int j) MOCHI_FORCE_INLINE_LAMBDA {
    return LoadBlock<Simd<typename V::Scalar, 4>>(A.Values(i)[j - FirstColumn(i)]);
  };
  auto const a = load(row, row + distance);
  if constexpr (V::kSize == 4) {
    return a;
  } else {
    int const mirrorRow = numRows - 1 - row;
    return Combine(a, load(mirrorRow, mirrorRow - distance));
  }
}

/// Load the values of a row and of its mirror image, given the first and last rows.
template <typename T>
[[nodiscard]] MOCHI_FORCE_INLINE Simd<T, 8> LoadEnds(T const* first, T const* last, int row) {
  using V4 = Simd<T, 4>;
  return {Load<V4>(first + kBlockSize * row), Load<V4>(last - kBlockSize * row)};
}

/// Store the values of a row and of its mirror image.
template <typename T>
MOCHI_FORCE_INLINE void StoreEnds(T* first, T* last, int row, Simd<T, 8> values) {
  Store(first + kBlockSize * row, GetHalf<0>(values));
  Store(last - kBlockSize * row, GetHalf<1>(values));
}

/// Broadcast element i of each block's row, unlike Broadcast<i>, which fills all 8 lanes with
/// one.
template <int i, typename V>
[[nodiscard]] MOCHI_FORCE_INLINE V Splat(V a) {
  return Shuffle<i, i, i, i>(a);
}

/// c - a^T B. This subtracts in pairs, because each row of a solve waits for the previous one.
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE V SubtractDot(V c, V a, Block<V> const& b) {
  return (c - Splat<0>(a) * b[0] - Splat<1>(a) * b[1]) - (Splat<2>(a) * b[2] + Splat<3>(a) * b[3]);
}

/// The sum of each row's elements.
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE V HSumRows(Block<V> const& a) {
  if constexpr (V::kSize == 4) {
    return HSumEach(a[0], a[1], a[2], a[3]);
  } else if constexpr (V::kIsComposite) {
    return {HSumRows(GetEnd<0>(a)), HSumRows(GetEnd<1>(a))};
  } else {
    V const sums01 = Shuffle<0, 1, 0, 1>(a[0], a[1]) + Shuffle<2, 3, 2, 3>(a[0], a[1]);
    V const sums23 = Shuffle<0, 1, 0, 1>(a[2], a[3]) + Shuffle<2, 3, 2, 3>(a[2], a[3]);
    return Shuffle<0, 2, 0, 2>(sums01, sums23) + Shuffle<1, 3, 1, 3>(sums01, sums23);
  }
}

/// A^T B, without the transpose that @ref Dot4x4 would need.
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE Block<V> TransposeDot(Block<V> const& a, Block<V> const& b) {
  auto const row = [&]<int i>() MOCHI_FORCE_INLINE_LAMBDA {
    return Splat<i>(a[0]) * b[0] + Splat<i>(a[1]) * b[1] + Splat<i>(a[2]) * b[2] +
        Splat<i>(a[3]) * b[3];
  };
  return {
      row.template operator()<0>(),
      row.template operator()<1>(),
      row.template operator()<2>(),
      row.template operator()<3>()};
}

/// C - A^T B
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE Block<V>
SubtractTransposeDot(Block<V> const& c, Block<V> const& a, Block<V> const& b) {
  auto const row = [&]<int i>() MOCHI_FORCE_INLINE_LAMBDA {
    return c[i] - Splat<i>(a[0]) * b[0] - Splat<i>(a[1]) * b[1] - Splat<i>(a[2]) * b[2] -
        Splat<i>(a[3]) * b[3];
  };
  return {
      row.template operator()<0>(),
      row.template operator()<1>(),
      row.template operator()<2>(),
      row.template operator()<3>()};
}

/// Factorize a pivot block, given by its upper triangle.
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE PivotFactors<V> FactorizePivot(Block<V> s) {
  using T = typename V::Scalar;
  PivotFactors<V> pivot MOCHI_NO_INIT;
  auto& [lT, invDd] = pivot;

  // Two pivots at a time. The second one is the determinant of both divided by the first one, so
  // the divisions don't wait for each other.
  auto const invertPivots = [&]<int k>() MOCHI_FORCE_INLINE_LAMBDA {
    V const a = Splat<k>(s[k]);
    V const b = Splat<k + 1>(s[k]);
    invDd[k] = V{T{1}} / a;
    invDd[k + 1] = a / (a * Splat<k + 1>(s[k + 1]) - b * b);
  };

  invertPivots.template operator()<0>();
  lT[0] = invDd[0] * s[0];
  s[1] = s[1] - Splat<1>(lT[0]) * s[0];
  lT[1] = invDd[1] * s[1];
  s[2] = s[2] - Splat<2>(lT[0]) * s[0] - Splat<2>(lT[1]) * s[1];
  s[3] = s[3] - Splat<3>(lT[0]) * s[0] - Splat<3>(lT[1]) * s[1];
  invertPivots.template operator()<2>();
  lT[2] = invDd[2] * s[2];
  return pivot;
}

/// L_d^-1 B
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE Block<V> ForwardSubstitute(
    PivotFactors<V> const& pivot,
    Block<V> b) {
  auto const& lT = pivot.lT;
  b[1] = b[1] - Splat<1>(lT[0]) * b[0];
  b[2] = b[2] - Splat<2>(lT[0]) * b[0] - Splat<2>(lT[1]) * b[1];
  b[3] = b[3] - Splat<3>(lT[0]) * b[0] - Splat<3>(lT[1]) * b[1] - Splat<3>(lT[2]) * b[2];
  return b;
}

/// L_d^-T B
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE Block<V> BackSubstitute(PivotFactors<V> const& pivot, Block<V> b) {
  auto const& lT = pivot.lT;
  b[2] = b[2] - Splat<3>(lT[2]) * b[3];
  b[1] = b[1] - Splat<3>(lT[1]) * b[3] - Splat<2>(lT[1]) * b[2];
  b[0] = b[0] - Splat<3>(lT[0]) * b[3] - Splat<2>(lT[0]) * b[2] - Splat<1>(lT[0]) * b[1];
  return b;
}

/// S^-1
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE Block<V> Inverse(PivotFactors<V> const& pivot) {
  using T = typename V::Scalar;
  static constexpr T kUnitRow[8] = {T{1}, T{0}, T{0}, T{0}, T{1}, T{0}, T{0}, T{0}};
  V const unitRow = Load<V>(kUnitRow);
  Block<V> const identity{
      unitRow,
      Shuffle<1, 0, 1, 1>(unitRow),
      Shuffle<1, 1, 0, 1>(unitRow),
      Shuffle<1, 1, 1, 0>(unitRow)};
  return BackSubstitute(pivot, pivot.invDd * ForwardSubstitute(pivot, identity));
}

/// Eliminate a row and move on to the next one. For an up-to-date coupling W of the row,
/// u = L_d^-1 W and scaledU = D_d^-1 u, so L^T = S^-1 W = L_d^-T scaledU, and
/// W^T S^-1 W = u^T scaledU.
template <typename V, typename MatrixType>
MOCHI_FORCE_INLINE EliminatedRow<V>
EliminateRow(MatrixType const& A, int numRows, int row, Pending<V>& pending, FactorRow<V>& out) {
  // The next pivot comes first, because the next row waits for it.
  auto const pivot = FactorizePivot(pending.pivot);
  auto const u1 =
      ForwardSubstitute(pivot, LoadBlocks<V>(A, numRows, row, 1) - pending.couplingUpdate);
  auto const scaledU1 = pivot.invDd * u1;
  pending.pivot = SubtractTransposeDot(
      LoadBlocks<V>(A, numRows, row + 1, 0) - pending.nextPivotUpdate, u1, scaledU1);
  out.lT1 = BackSubstitute(pivot, scaledU1);
  out.invD = Inverse(pivot);

  auto const u2 = ForwardSubstitute(pivot, LoadBlocks<V>(A, numRows, row, 2));
  auto const scaledU2 = pivot.invDd * u2;
  out.lT2 = BackSubstitute(pivot, scaledU2);
  pending.couplingUpdate = TransposeDot(u1, scaledU2);
  pending.nextPivotUpdate = TransposeDot(u2, scaledU2);
  return {pivot, u1, u2};
}

/// Solve L z = x for one row, and move on to the next one.
template <typename V>
[[nodiscard]] MOCHI_FORCE_INLINE V
ForwardRow(V xAfterNext, FactorRow<V> const& factor, PendingRhs<V>& pending) {
  V const z = pending.rhs;
  pending.rhs = SubtractDot(pending.nextRhs, z, factor.lT1);
  pending.nextRhs = SubtractDot(xAfterNext, z, factor.lT2);
  return z;
}

/// Call solveColumn(T const*, T*) for each column of x and y, which may be the same matrix.
template <typename T, typename Input, typename Output, typename SolveColumnFn>
void SolveColumns(Input const& x, Output& y, SolveColumnFn const& solveColumn) {
  if constexpr (
      mochi::details::MatTraits<Input>::kMajorDir == Direction::ColMajor &&
      mochi::details::MatTraits<Output>::kMajorDir == Direction::ColMajor) {
    for (int c = 0; c < y.Cols(); ++c) {
      solveColumn(x.Col(c).data(), y.Col(c).data());
    }
  } else {
    ColumnVector<T> column;
    for (int c = 0; c < y.Cols(); ++c) {
      column = x.Col(c);
      solveColumn(column.data(), column.data());
      y.Col(c) = column;
    }
  }
}

} // namespace mochi::krylov::details::pentadiagonal
