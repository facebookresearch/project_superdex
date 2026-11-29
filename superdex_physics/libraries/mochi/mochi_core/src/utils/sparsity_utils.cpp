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

#include <mochi_core/linear_algebra/krylov_interop.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/sparsity_utils.h>
#include <mochi_core/utils/task_scheduler.h>

#include <algorithm>
#include <iterator>
#include <numeric>
#include <optional>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

using namespace mochi;

#if MOCHI_DEBUG
static bool EveryValidRowIsSortedAndWithoutDuplicatesUpToGivenBound(
    std::vector<std::vector<int>> const& M,
    std::vector<int> const& usableColumnsCountPerRow) {
  for (int i = 0; i < usableColumnsCountPerRow.size(); ++i) {
    auto it_begin = M[i].cbegin();
    auto it_end = it_begin + usableColumnsCountPerRow[i];

    bool const b1 = std::is_sorted(it_begin, it_end);
    if (!b1) {
      return false;
    }
    bool const b2 = std::adjacent_find(it_begin, it_end) == it_end;
    if (!b2) {
      return false;
    }
  }

  return true;
}
#endif

static Graph<int, int> CreateCSRGraphFromSortedAndUniquedMatrix(
    int const numRows,
    std::vector<std::vector<int>> const& M,
    std::vector<int> const& usableColumnsCountPerRow) {
  MOCHI_PROFILE_SCOPE();

  MOCHI_ASSERT(usableColumnsCountPerRow.size() == M.size());
#if MOCHI_DEBUG
  MOCHI_ASSERT(
      EveryValidRowIsSortedAndWithoutDuplicatesUpToGivenBound(M, usableColumnsCountPerRow));
#endif

  DynamicArray<int> pointers;
  DynamicArray<int> indices;

  auto indicesSize = std::accumulate(
      usableColumnsCountPerRow.begin(),
      usableColumnsCountPerRow.end(),
      0); // It could also be precomputed and passed as argument to
          // CreateCSRGraphFromSortedAndUniquedMatrix
  indices.reserve(indicesSize);

  pointers.reserve(numRows + 1);
  pointers.push_back(0);
  for (int i = 0; i < numRows; ++i) {
    // this if is needed to cover the case when numRowsOps is used to modify the number of rows
    if (i < isize(M)) {
      auto from_it_begin = M[i].cbegin();
      auto from_it_end = M[i].cbegin() + usableColumnsCountPerRow[i];
      auto destination_it = std::back_inserter(indices);
      std::copy(from_it_begin, from_it_end, destination_it);
    }
    pointers.push_back(isize(indices));
  }

  return Graph<int, int>{std::move(pointers), std::move(indices)};
}

static void SortAndUniqueEachValidRow(
    std::vector<std::vector<int>>& M,
    std::vector<int>& usableColumnsCountPerRow) {
  // on entry:
  // - M contains the values to sort and unique
  // - usableColumnsCountPerRow contains the number of usable entries per row in M.
  //
  // on exit:
  // - M[i] is sorted and without duplicates up to usableColumnsCountPerRow[i]
  // - usableColumnsCountPerRow contains the new count per row to use

  MOCHI_PROFILE_SCOPE();

  MOCHI_ASSERT(usableColumnsCountPerRow.size() == M.size());
  int const numRows = isize(M);

  // FRIZZI: this 200 should be tuned
  int const itemsPerThread = std::min(numRows, 200);
  ParallelForN("SortAndFindDuplicates", numRows, itemsPerThread, [&](int i) {
    MOCHI_ASSERT(usableColumnsCountPerRow[i] <= M[i].size());

    auto it_begin = M[i].begin();
    auto it_end = it_begin + usableColumnsCountPerRow[i];
    std::sort(it_begin, it_end);
    auto unique_end_it = std::unique(it_begin, it_end);

    // overwrite to reflect the sort and unique
    usableColumnsCountPerRow[i] = static_cast<int>(std::distance(it_begin, unique_end_it));
  });
}

//
// overloads accepting r-value ref of vector of vectors
//

Graph<int, int> mochi::MakeSparsityGraph(
    std::vector<std::vector<int>>&& M,
    std::optional<int> numRowsOpt) {
  MOCHI_PROFILE_SCOPE();
  if (numRowsOpt) {
    MOCHI_ASSERT(numRowsOpt.value() >= 0, "Number of rows must be non-negative.");
  }

  if (M.empty()) {
    int const numRows = numRowsOpt.value_or(0);
    return CreateCSRGraphFromSortedAndUniquedMatrix(numRows, {}, {});
  }

  // since here M is given, the number
  // of usable entries per row is just the size of each row
  std::vector<int> usableCountPerRow;
  usableCountPerRow.reserve(M.size());
  for (auto const& row : M) {
    usableCountPerRow.push_back(isize(row));
  }

  int numGraphRows = isize(M);
  if (numRowsOpt) {
    MOCHI_ASSERT(numRowsOpt.value() >= numGraphRows, "Input rows don't match coordinates.");
    numGraphRows = numRowsOpt.value();
  }

  SortAndUniqueEachValidRow(M, usableCountPerRow);
  return CreateCSRGraphFromSortedAndUniquedMatrix(numGraphRows, M, usableCountPerRow);
}

//
// overload accepting vector of (row, col) pairs
//

Graph<int, int> mochi::MakeSparsityGraph(
    std::vector<Int2> coordinates,
    std::optional<int> numRowsOpt) {
  // Coordinates is a list of (row, col) pairs.
  MOCHI_PROFILE_SCOPE();

  if (coordinates.empty()) {
    int const numRows = numRowsOpt.value_or(0);
    return CreateCSRGraphFromSortedAndUniquedMatrix(numRows, {}, {});
  }

  auto const max_row_it = std::ranges::max_element(
      coordinates, [](Int2 const& a, Int2 const& b) { return a[0] < b[0]; });

  // since we have the max row, we need + 1 below to account for 0-based enumeration
  std::vector<std::vector<int>> M((*max_row_it)[0] + 1, std::vector<int>{});
  for (auto const& coord_it : coordinates) {
    auto const i = coord_it[0];
    auto const j = coord_it[1];
    M[i].emplace_back(j);
  }

  // since here M was filled with only the values needed, so the number
  // of usable entries per row is just the size of each row
  std::vector<int> usableCountPerRow;
  usableCountPerRow.reserve(M.size());
  for (auto const& row : M) {
    usableCountPerRow.push_back(isize(row));
  }

  int numGraphRows = isize(M);
  if (numRowsOpt) {
    MOCHI_ASSERT(numRowsOpt.value() >= numGraphRows, "Input rows don't match coordinates");
    numGraphRows = numRowsOpt.value();
  }

  SortAndUniqueEachValidRow(M, usableCountPerRow);
  return CreateCSRGraphFromSortedAndUniquedMatrix(numGraphRows, M, usableCountPerRow);
}

//
// other functions
//

void mochi::SetZeroOnRows(
    SparseMatrixView<real> mat,
    Span<int const> rowIndices,
    int rowOffset,
    real diagonalValue) {
  if (mat.NumNonZeros() == 0) {
    return; // Early exit (also avoids division by zero).
  }

  int const numRows = mat.Rows();
  bool const isDiagNonZero = (diagonalValue != 0_r);

  auto workerTask = [&](int iBegin, int iEnd) {
    for (int r : rowIndices.subspan(iBegin, iEnd - iBegin)) {
      r += rowOffset; // rowOffset may be negative
      if (r >= 0 && r < numRows) {
        auto values = mat.Values(r);
        AsView(values).SetZero();
        if (isDiagNonZero) {
          auto indices = mat.Indices(r);
          auto const* it = std::ranges::find(indices, r);
          if (it != indices.end()) {
            values[std::distance(indices.begin(), it)] = diagonalValue;
          }
        }
      }
    }
  };

  constexpr long long kMinValuesPerTask = 50000; // 50 μs @ 1G values per second.
  int const minRowsPerTask =
      Max(1, static_cast<int>(kMinValuesPerTask * mat.Rows() / mat.NumNonZeros()));
  ParallelForRange(
      "SetZeroOnRows_SparseMatrix", 0, isize(rowIndices), minRowsPerTask, INT_MAX, workerTask);
}

template <int kBlockSize>
static void SetZeroOnRowsBlockSparseImpl(
    BlockSparseMatrixView<real, kBlockSize> mat,
    Span<int const> rowIndices,
    int rowOffset,
    real diagonalValue) {
  if (mat.NumNonZeros() == 0) {
    return; // Early exit (also avoids division by zero).
  }

  int const numRows = mat.Rows();
  bool const isDiagNonZero = (diagonalValue != 0_r);
  using IdxType = typename BlockSparseMatrixView<real, kBlockSize>::NonConstIdx;

  auto workerTask = [&](int iBegin, int iEnd) {
    for (int i = iBegin; i < iEnd; ++i) {
      int r = rowIndices[i] + rowOffset; // rowOffset may be negative
      if (r >= 0 && r < numRows) {
        int br = r / kBlockSize;
        int lr = r % kBlockSize;
        auto blockIndices = mat.Indices(br);
        auto blockValues = mat.Values(br);
        MOCHI_ASSERT_VERBOSE(isize(blockIndices) == blockValues.NumBlocks());

        // Check if we have a full block of consecutive rows
        bool hasFullBlock = (lr == 0) && (i + kBlockSize - 1 < iEnd);
        if (hasFullBlock) {
          for (int k = 1; k < kBlockSize; ++k) {
            hasFullBlock &= (rowIndices[i + k] == rowIndices[i] + k);
          }
        }

        if (hasFullBlock) {
          // Zero the entire block
          blockValues.Underlying().SetZero();
          if (isDiagNonZero) {
            auto const* it = std::find(blockIndices.begin(), blockIndices.end(), br);
            if (it != blockIndices.end()) {
              auto diagBlock =
                  blockValues[static_cast<IdxType>(std::distance(blockIndices.begin(), it))];
              for (int k = 0; k < kBlockSize; ++k) {
                diagBlock(k, k) = diagonalValue;
              }
            }
          }
          i += kBlockSize - 1; // Skip the next (kBlockSize-1) rows. We already handled them.
        } else {
          // Since we were not given a set of consecutive rows, we have to set values individually.
          blockValues.Underlying().Row(lr).SetZero();
          if (isDiagNonZero) {
            auto const* it = std::find(blockIndices.begin(), blockIndices.end(), br);
            if (it != blockIndices.end()) {
              blockValues[static_cast<IdxType>(std::distance(blockIndices.begin(), it))](lr, lr) =
                  diagonalValue;
            }
          }
        }
      }
    }
  };

  constexpr long long kMinValuesPerTask = 50000; // 50 μs @ 1G values per second.
  int const minRowsPerTask =
      Max(1, static_cast<int>(kMinValuesPerTask * mat.Rows() / mat.NumNonZeros()));
  ParallelForRange(
      "SetZeroOnRows_BlockSparseMatrix", 0, isize(rowIndices), minRowsPerTask, INT_MAX, workerTask);
}

void mochi::SetZeroOnRows(
    BlockSparseMatrixView<real, 3> mat,
    Span<int const> rowIndices,
    int rowOffset,
    real diagonalValue) {
  SetZeroOnRowsBlockSparseImpl<3>(mat, rowIndices, rowOffset, diagonalValue);
}

void mochi::SetZeroOnRows(
    BlockSparseMatrixView<real, 4> mat,
    Span<int const> rowIndices,
    int rowOffset,
    real diagonalValue) {
  SetZeroOnRowsBlockSparseImpl<4>(mat, rowIndices, rowOffset, diagonalValue);
}

void mochi::SetZeroOnRows(
    MatrixView<real> mat,
    Span<int const> rowIndices,
    int rowOffset,
    real diagonalValue) {
  for (int r : rowIndices) {
    r += rowOffset; // rowOffset may be negative
    if (r >= 0 && r < mat.Rows()) {
      mat.Row(r).SetZero();
      if (r < mat.Cols()) {
        mat(r, r) = diagonalValue;
      }
    }
  }
}

void mochi::SetZeroOnRows(ColumnVectorView<real> col, Span<int const> rowIndices, int rowOffset) {
  int const numRows = col.Rows();
  for (int r : rowIndices) {
    r += rowOffset; // rowOffset may be negative
    if (r >= 0 && r < numRows) {
      col[r] = 0_r;
    }
  }
}

void mochi::SetZeroOnRows(
    AnyMatrixView<real> anyMat,
    Span<int const> rowIndices,
    int rowOffset,
    real diagonalValue) {
  std::visit([&](auto& mat) { SetZeroOnRows(mat, rowIndices, rowOffset, diagonalValue); }, anyMat);
}

// Appends the value indices of column c of a block sparse matrix with a symmetric block pattern.
template <typename MatType>
static MOCHI_FORCE_INLINE void
AppendColValueIndices(MatType const& mat, int c, DynamicArray<int>& valueIndices) {
  constexpr int kBlockSize = MatType::kBlockSize;
  int const bc = c / kBlockSize;
  int const ci = c % kBlockSize;
  // By symmetry, the block rows with a block in block column bc are the block columns of block
  // row bc.
  for (int const br : mat.Indices(bc)) {
    auto const brIndices = mat.Indices(br);
    auto const dist = static_cast<int>(std::ranges::find(brIndices, bc) - brIndices.begin());
    MOCHI_ASSERT_VERBOSE(dist != isize(brIndices), "Sparsity pattern is not symmetric.");
    // A block row stores its scalar rows one after another, each spanning all of its blocks.
    int const brValuesBegin = kBlockSize * kBlockSize * mat.Pointers()[br];
    for (int ri = 0; ri < kBlockSize; ++ri) {
      valueIndices.push_back(brValuesBegin + kBlockSize * (ri * isize(brIndices) + dist) + ci);
    }
  }
}

#if MOCHI_ASSERT_VERBOSE_ENABLED
template <typename Mat, typename SymPair>
static void AssertSymmetricPairConsistency(Mat const& mat, SymPair const& symPair) {
  MOCHI_ASSERT_VERBOSE(
      symPair.Rows() == mat.Cols() && symPair.Cols() == mat.Rows(),
      "Inconsistent sizes between symmetric pairs.");
  auto const matGraph = AsGraphView(mat);
  auto const lookupGraph = AsGraphView(symPair);
  auto reversedLookupGraph = Reverse<int, int>(lookupGraph, GetNumBlockRows(mat)).SortTargets();
  MOCHI_ASSERT_VERBOSE(
      reversedLookupGraph.GetPointers() == matGraph.GetPointers() &&
          reversedLookupGraph.GetTargets() == matGraph.GetTargets(),
      "Inconsistent sparsity between symmetric pairs.");
}

template <typename MatType>
static void AssertValueIndicesCacheConsistency(
    MatType const& mat,
    Span<int const> colIndices,
    int colOffset,
    Span<int const> valueIndicesCache) {
  DynamicArray<int> expectedCache;
  expectedCache.reserve(valueIndicesCache.size());
  for (int const c : colIndices) {
    int const adjustedCol = c + colOffset;
    if (adjustedCol >= 0 && adjustedCol < mat.Cols()) {
      AppendColValueIndices(mat, adjustedCol, expectedCache);
    }
  }

  std::unordered_set<int> expectedSet(expectedCache.begin(), expectedCache.end());
  std::unordered_set<int> providedSet(valueIndicesCache.begin(), valueIndicesCache.end());
  MOCHI_ASSERT_VERBOSE(expectedSet == providedSet, "Inconsistent value indices cache.");
}
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

template <typename MatType>
static void AppendBlockColValueIndexCache(
    MatType const& mat,
    Span<int const> newColIndices,
    DynamicArray<int>& valueIndicesCache) {
  auto const initialSize = valueIndicesCache.size();
  for (int const c : newColIndices) {
    MOCHI_ASSERT_VERBOSE(c >= 0 && c < mat.Cols(), "Column index out of range.");
    AppendColValueIndices(mat, c, valueIndicesCache);
  }

  // Sort new indices for better memory access during lookup.
  ParallelSort(valueIndicesCache.begin() + initialSize, valueIndicesCache.end());
}

// One overload per AnyMatrixView type, so that a new type fails to compile until it gets one.
static void AppendColValueIndexCacheImpl(
    BlockSparseMatrixView<real const, 3> mat,
    Span<int const> newColIndices,
    DynamicArray<int>& valueIndicesCache) {
  AppendBlockColValueIndexCache(mat, newColIndices, valueIndicesCache);
}
static void AppendColValueIndexCacheImpl(
    BlockSparseMatrixView<real const, 4> mat,
    Span<int const> newColIndices,
    DynamicArray<int>& valueIndicesCache) {
  AppendBlockColValueIndexCache(mat, newColIndices, valueIndicesCache);
}
static void AppendColValueIndexCacheImpl(
    SparseMatrixView<real const> mat,
    Span<int const> newColIndices,
    DynamicArray<int>& valueIndicesCache) {
  AppendBlockColValueIndexCache(mat, newColIndices, valueIndicesCache);
}
// Dense matrices zero their columns without a cache.
static void AppendColValueIndexCacheImpl(
    MatrixView<real const> /*mat*/,
    Span<int const> /*newColIndices*/,
    DynamicArray<int>& /*valueIndicesCache*/) {}

void mochi::AppendColValueIndexCache(
    AnyMatrixView<real const> mat,
    Span<int const> newColIndices,
    DynamicArray<int>& valueIndicesCache) {
  MOCHI_PROFILE_SCOPE();
  std::visit(
      [&](auto const& m) { AppendColValueIndexCacheImpl(m, newColIndices, valueIndicesCache); },
      mat);
}

static void SetZeroIndexed(Span<real> values, Span<int const> indices, std::string_view taskName) {
  constexpr int kMinValuesPerTask = 50000; // 50 μs @ 1G values per second.
  ParallelForEach(taskName, indices, kMinValuesPerTask, [&](int i) { values[i] = 0_r; });
}

void mochi::SetZeroOnCols(
    SparseMatrixView<real> mat,
    Span<int const> colIndices,
    int colOffset,
    AnyMatrixView<real const> symmetricPair,
    Span<int const> valueIndicesCache) {
  MOCHI_PROFILE_SCOPE();
  if (mat.NumNonZeros() == 0) {
    return; // Early exit (also avoids division by zero).
  }

  if (!valueIndicesCache.empty()) {
    // Fast path: use precomputed cache of value indices.
#if MOCHI_ASSERT_VERBOSE_ENABLED
    // Verify cache is correct.
    AssertValueIndicesCacheConsistency(mat, colIndices, colOffset, valueIndicesCache);
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

    SetZeroIndexed(mat.Values(), valueIndicesCache, "SetZeroOnCols_SparseMatrix");

  } else {
    // Use row indices from the symmetric pair's sparsity pattern.
    // The symmetric pair's row c contains the column indices of row c in the transpose,
    // which are exactly the row indices that have non-zeros in column c of this matrix.
    MOCHI_ASSERT(std::holds_alternative<SparseMatrixView<real const>>(symmetricPair));
    auto const& lookupMat = std::get<SparseMatrixView<real const>>(symmetricPair);
#if MOCHI_ASSERT_VERBOSE_ENABLED
    AssertSymmetricPairConsistency(mat, lookupMat);
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

    auto workerTask = [&](int iBegin, int iEnd) {
      for (auto c : colIndices.subspan(iBegin, iEnd - iBegin)) {
        c += colOffset; // colOffset may be negative
        if (c >= 0 && c < mat.Cols()) {
          auto const rowIndices = lookupMat.Indices(c);
          for (auto r : rowIndices) {
            mat.SetValue(r, c, 0_r);
          }
        }
      }
    };

    constexpr long long kMinValuesPerTask = 10000; // 50 μs @ 200M values per second.
    int const minColsPerTask =
        Max(1, static_cast<int>(kMinValuesPerTask * mat.Cols() / mat.NumNonZeros()));
    ParallelForRange(
        "SetZeroOnCols_SparseMatrix", 0, isize(colIndices), minColsPerTask, INT_MAX, workerTask);
  }
}

template <int kBlockSize>
static void SetZeroOnColsBlockSparseImpl(
    BlockSparseMatrixView<real, kBlockSize> mat,
    Span<int const> colIndices,
    int colOffset,
    AnyMatrixView<real const> symmetricPair,
    Span<int const> valueIndicesCache) {
  MOCHI_PROFILE_SCOPE();
  if (mat.NumNonZeros() == 0) {
    return; // Early exit (also avoids division by zero).
  }

  if (!valueIndicesCache.empty()) {
    // Fast path: use precomputed cache of value indices.
#if MOCHI_ASSERT_VERBOSE_ENABLED
    // Verify cache is correct.
    AssertValueIndicesCacheConsistency(mat, colIndices, colOffset, valueIndicesCache);
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

    SetZeroIndexed(mat.Values(), valueIndicesCache, "SetZeroOnCols_BlockSparseMatrix");

  } else {
    // Use block row indices from the symmetric pair's sparsity pattern.
    // The symmetric pair's block row bc contains the block column indices of block row bc in the
    // transpose, which are exactly the block row indices that have non-zeros in block column bc of
    // this matrix.
    MOCHI_ASSERT(
        (std::holds_alternative<BlockSparseMatrixView<real const, kBlockSize>>(symmetricPair)));
    auto const& lookupMat = std::get<BlockSparseMatrixView<real const, kBlockSize>>(symmetricPair);
#if MOCHI_ASSERT_VERBOSE_ENABLED
    AssertSymmetricPairConsistency(mat, lookupMat);
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

    auto workerTask = [&](int iBegin, int iEnd) {
      for (auto c : colIndices.subspan(iBegin, iEnd - iBegin)) {
        c += colOffset; // colOffset may be negative
        if (c >= 0 && c < mat.Cols()) {
          auto const bc = c / kBlockSize;
          auto const bRowIndices = lookupMat.Indices(bc);
          for (auto br : bRowIndices) {
            for (auto r = br * kBlockSize; r < (br + 1) * kBlockSize; ++r) {
              mat.SetValue(r, c, 0_r);
            }
          }
        }
      }
    };

    constexpr long long kMinValuesPerTask = 10000; // 50 μs @ 200M values per second.
    int const minColsPerTask =
        Max(1, static_cast<int>(kMinValuesPerTask * mat.Cols() / mat.NumNonZeros()));
    ParallelForRange(
        "SetZeroOnCols_BlockSparseMatrix",
        0,
        isize(colIndices),
        minColsPerTask,
        INT_MAX,
        workerTask);
  }
}

void mochi::SetZeroOnCols(
    BlockSparseMatrixView<real, 3> mat,
    Span<int const> colIndices,
    int colOffset,
    AnyMatrixView<real const> symmetricPair,
    Span<int const> valueIndicesCache) {
  SetZeroOnColsBlockSparseImpl<3>(mat, colIndices, colOffset, symmetricPair, valueIndicesCache);
}

void mochi::SetZeroOnCols(
    BlockSparseMatrixView<real, 4> mat,
    Span<int const> colIndices,
    int colOffset,
    AnyMatrixView<real const> symmetricPair,
    Span<int const> valueIndicesCache) {
  SetZeroOnColsBlockSparseImpl<4>(mat, colIndices, colOffset, symmetricPair, valueIndicesCache);
}

void mochi::SetZeroOnCols(
    MatrixView<real> mat,
    Span<int const> colIndices,
    int colOffset,
    AnyMatrixView<real const> /*symmetricPair*/,
    Span<int const> /*valueIndicesCache*/) {
  MOCHI_PROFILE_SCOPE();
  for (auto c : colIndices) {
    c += colOffset; // colOffset may be negative
    if (c >= 0 && c < mat.Cols()) {
      mat.Col(c).SetZero();
    }
  }
}

void mochi::SetZeroOnCols(
    AnyMatrixView<real> anyMat,
    Span<int const> colIndices,
    int colOffset,
    AnyMatrixView<real const> symmetricPair,
    Span<int const> valueIndicesCache) {
  std::visit(
      [&](auto& mat) {
        SetZeroOnCols(mat, colIndices, colOffset, symmetricPair, valueIndicesCache);
      },
      anyMat);
}
