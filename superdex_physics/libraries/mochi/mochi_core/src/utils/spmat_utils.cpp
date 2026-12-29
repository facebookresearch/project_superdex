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

#include <mochi_core/linear_algebra/base_tools.h>
#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/spmat_utils.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <ranges>
#include <variant>
#include <vector>

using namespace mochi;

IndexGroups mochi::CreateIndexGroups(Span<int const> inds, Allocator* allocator) {
  IndexGroups outGroups(allocator);
  if (inds.empty()) {
    return outGroups;
  }

  // Conservative memory allocation
  outGroups.reserve(inds.size());

  // Traverse the DoF indices creating consecutive groups
  int src = 0;
  for (int j = 1; j < inds.size(); j++) {
    if (inds[j] != inds[j - 1] + 1) {
      outGroups.push_back(IndexGroup{src, inds[src], j - src});
      src = j;
    }
  }
  outGroups.push_back(IndexGroup{src, inds[src], isize(inds) - src});

  // Sort the index groups. This makes assembly into a sparse matrix a bit faster,
  // as we can assume that the index groups come in ascending order.
  std::ranges::sort(
      outGroups, [](IndexGroup const& a, IndexGroup const& b) { return a.dst < b.dst; });

  return outGroups;
}

#if MOCHI_ASSERT_VERBOSE_ENABLED
static void CheckRowsColsConsistency(
    Span<IndexGroup const> rows,
    Span<IndexGroup const> cols,
    RowMatrixView<real const, krylov::kDynamic, krylov::kDynamic, krylov::kDynamic> values) {
  int numRows = 0;
  for (auto row : rows) {
    MOCHI_ASSERT(row.src + row.count <= values.Rows(), "Indices of source rows out of bounds");
    numRows += row.count;
  }
  MOCHI_ASSERT(numRows == values.Rows(), "Row indices and values must have the same size");
  int numCols = 0;
  for (auto col : cols) {
    MOCHI_ASSERT(col.src + col.count <= values.Cols(), "Indices of source cols out of bounds");
    numCols += col.count;
  }
  MOCHI_ASSERT(numCols == values.Cols(), "Col indices and values must have the same size");
}
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

// dst >= 0, so unsigned division gives the same quotient without signed division's rounding fixup.
template <int kBlockSize>
static MOCHI_FORCE_INLINE int BlockCol(IndexGroup group) {
  return StaticCast<int>(StaticCast<unsigned>(group.dst) / kBlockSize);
}

// Stores in offsets[j] the position of block column cols[j].dst / kBlockSize in the sorted block
// column indices of a block row (a sparse matrix row is a block row with kBlockSize = 1). The
// groups are sorted too, so each search starts where the previous one stopped, and a forward scan
// finds them all in one pass over the row.
// TODO: Optimize this search if it becomes a bottleneck: it has substantial room for improvement
// (e.g. D138161050).
template <int kBlockSize>
static MOCHI_FORCE_INLINE void
FindColGroupOffsets(Span<int const> indices, Span<IndexGroup const> cols, Span<int> offsets) {
  // Rows with more indices per group use binary searches. Sequential scan compares cost far less
  // than dependent binary-search probes, so this sits far above log2(row length).
  constexpr int64_t kMaxScanIndicesPerGroup = 32;
  bool const scan = isize(indices) <= kMaxScanIndicesPerGroup * isize(cols);
  int const* searchBegin = indices.begin();
  for (int j = 0; j < cols.size(); ++j) {
    int const blockCol = BlockCol<kBlockSize>(cols[j]);
    int const* found = scan
        ? std::find_if(searchBegin, indices.end(), [blockCol](int c) { return c >= blockCol; })
        : std::lower_bound(searchBegin, indices.end(), blockCol);
    MOCHI_ASSERT_VERBOSE(
        (found != indices.end()) && (*found == blockCol),
        "Position [row][col] is not in the sparsity pattern.");
    offsets[j] = static_cast<int>(found - indices.begin());
    // Do NOT start the next search at (found + 1): IndexGroups may repeat the same destination
    // block column, i.e. cols[j + 1].dst / kBlockSize == cols[j].dst / kBlockSize is possible.
    searchBegin = found;
  }
}

// Requires a row as long as the one the offsets were found in, which keeps them in bounds.
template <int kBlockSize>
static MOCHI_FORCE_INLINE bool ColGroupOffsetsMatch(
    Span<int const> indices,
    Span<IndexGroup const> cols,
    Span<int const> offsets) {
  for (int j = 0; j < cols.size(); ++j) {
    if (indices[offsets[j]] != BlockCol<kBlockSize>(cols[j])) {
      return false;
    }
  }
  return true;
}

void mochi::MatAddSubBlocks(
    SparseMatrixView<real> dstMatrix,
    Span<IndexGroup const> rows,
    Span<IndexGroup const> cols,
    RowMatrixView<real const, krylov::kDynamic, krylov::kDynamic, krylov::kDynamic> values) {
#if MOCHI_ASSERT_VERBOSE_ENABLED
  CheckRowsColsConsistency(rows, cols, values);
#endif
  // Subsequent rows in dstMatrix often have the same sparsity. To avoid repeated searches, we
  // store the offset of the start of each column IndexGroup. We can then reuse this information
  // for any subsequent row that has the same sparsity (same column indices in dstMatrix).
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 512 * sizeof(int)); // Up to 512 index groups.
  DynamicArray<int> dstColOffsets(&allocator);
  dstColOffsets.resize_noinit(cols.size());
  int dstNumColsInRow = -1;

  // For each row group
  for (auto row : rows) {
    for (int k = 0; k < row.count; ++k) {
      int srcRow = row.src + k;
      int dstRow = row.dst + k;
      auto srcValues = values.Row(srcRow);
      auto dstValues = RowVectorView<real>{dstMatrix.Values(dstRow)};
      auto dstIndices = dstMatrix.Indices(dstRow);
      if (isize(dstIndices) != dstNumColsInRow ||
          !ColGroupOffsetsMatch<1>(dstIndices, cols, MakeSpan(dstColOffsets))) {
        FindColGroupOffsets<1>(dstIndices, cols, MakeSpan(dstColOffsets));
        dstNumColsInRow = isize(dstIndices);
      }
      for (int j = 0; j < cols.size(); ++j) {
        // Row indices are sorted and unique, so this checks that the whole group is in the row.
        MOCHI_ASSERT_VERBOSE(
            dstIndices[dstColOffsets[j] + cols[j].count - 1] == cols[j].dst + cols[j].count - 1);
        auto dst = dstValues.MiddleCols(dstColOffsets[j], cols[j].count);
        auto src = srcValues.MiddleCols(cols[j].src, cols[j].count);
        dst += src;
      }
    }
  }
}

template <int kBlockSize>
static MOCHI_FORCE_INLINE void MatAddSubBlocksImpl(
    BlockSparseMatrixView<real, kBlockSize> dstMatrix,
    Span<IndexGroup const> rows,
    Span<IndexGroup const> cols,
    RowMatrixView<real const, krylov::kDynamic, krylov::kDynamic, krylov::kDynamic> values) {
#if MOCHI_ASSERT_VERBOSE_ENABLED
  CheckRowsColsConsistency(rows, cols, values);
#endif

  // Subsequent block rows in dstMatrix often have the same sparsity. To avoid repeated searches, we
  // store the offset of the start of each column IndexGroup. We can then reuse this information
  // for any subsequent block row that has the same sparsity (same block column indices in
  // dstMatrix).
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 512 * sizeof(int)); // Up to 512 index groups.
  DynamicArray<int> dstBlockColOffsets(&allocator);
  dstBlockColOffsets.resize_noinit(cols.size());
  int dstNumBlockColsInRow = -1;

  for (auto row : rows) {
    int numRowsInBlock = {};
    int dstBr = row.dst / kBlockSize;
    int lr = row.dst - kBlockSize * dstBr; // Local row within the block row.
    for (int k = 0; k < row.count; k += numRowsInBlock, ++dstBr, lr = 0) {
      numRowsInBlock = Min(kBlockSize - lr, row.count - k);
      auto srcValues = values.MiddleRows(row.src + k, numRowsInBlock);
      auto dstValues = dstMatrix.Values(dstBr).Underlying();
      auto dstIndices = dstMatrix.Indices(dstBr);
      if (isize(dstIndices) != dstNumBlockColsInRow ||
          !ColGroupOffsetsMatch<kBlockSize>(dstIndices, cols, MakeSpan(dstBlockColOffsets))) {
        FindColGroupOffsets<kBlockSize>(dstIndices, cols, MakeSpan(dstBlockColOffsets));
        dstNumBlockColsInRow = isize(dstIndices);
      }
      for (int j = 0; j < cols.size(); ++j) {
        int lc = cols[j].dst - kBlockSize * BlockCol<kBlockSize>(cols[j]);
        // Block column indices are sorted and unique, so this checks that the whole group is in the
        // block row.
        MOCHI_ASSERT_VERBOSE(
            dstIndices[dstBlockColOffsets[j] + (lc + cols[j].count - 1) / kBlockSize] ==
            (cols[j].dst + cols[j].count - 1) / kBlockSize);
        auto dst = dstValues.Block(
            lr, kBlockSize * dstBlockColOffsets[j] + lc, numRowsInBlock, cols[j].count);
        auto src = srcValues.MiddleCols(cols[j].src, cols[j].count);
        dst += src;
      }
    }
  }
}

void mochi::MatAddSubBlocks(
    BlockSparseMatrixView<real, 3> dstMatrix,
    Span<IndexGroup const> rows,
    Span<IndexGroup const> cols,
    RowMatrixView<real const, krylov::kDynamic, krylov::kDynamic, krylov::kDynamic> values) {
  MatAddSubBlocksImpl<3>(dstMatrix, rows, cols, values);
}

void mochi::MatAddSubBlocks(
    BlockSparseMatrixView<real, 4> dstMatrix,
    Span<IndexGroup const> rows,
    Span<IndexGroup const> cols,
    RowMatrixView<real const, krylov::kDynamic, krylov::kDynamic, krylov::kDynamic> values) {
  MatAddSubBlocksImpl<4>(dstMatrix, rows, cols, values);
}

void mochi::MatAddSubBlocks(
    MatrixView<real> dstMatrix,
    Span<IndexGroup const> rows,
    Span<IndexGroup const> cols,
    RowMatrixView<real const, krylov::kDynamic, krylov::kDynamic, krylov::kDynamic> values) {
#if MOCHI_ASSERT_VERBOSE_ENABLED
  CheckRowsColsConsistency(rows, cols, values);
#endif
  for (auto row : rows) {
    for (auto col : cols) {
      dstMatrix.Block(row.dst, col.dst, row.count, col.count) +=
          values.Block(row.src, col.src, row.count, col.count);
    }
  }
}

void mochi::MatAddSubBlocks(
    AnyMatrixView<real>& dstMatrix,
    Span<IndexGroup const> rows,
    Span<IndexGroup const> cols,
    RowMatrixView<real const, krylov::kDynamic, krylov::kDynamic, krylov::kDynamic> values) {
  std::visit([&](auto& dest) { MatAddSubBlocks(dest, rows, cols, values); }, dstMatrix);
}

template <class DstT>
static void AddMirroredBlocks(
    DstT dstMatrix,
    int firstDof,
    Span<int const> blockIndices,
    Span<VMatrix3x3r const> upperBlocks,
    DynamicArray<int>& scratch) {
  constexpr int kBlockSize = 3;
  constexpr int kDstBlockSize = DstT::kBlockSize;
  static_assert(kDstBlockSize == 1 || kDstBlockSize == kBlockSize);
  int const numBlockRows = isize(blockIndices);
  MOCHI_ASSERT_VERBOSE(isize(upperBlocks) == numBlockRows * (numBlockRows + 1) / 2);
  MOCHI_ASSERT_VERBOSE(firstDof % kDstBlockSize == 0);
  auto const toDstIndex = [firstDof](int blockIndex) MOCHI_FORCE_INLINE_LAMBDA {
    return firstDof / kDstBlockSize + (kBlockSize / kDstBlockSize) * blockIndex;
  };

  // colPositions[c] is the position of column c in the current row, so finding a column takes no
  // search. Entries for columns not stored in the row are stale or uninitialized.
  scratch.resize_noinit(dstMatrix.Cols() / kDstBlockSize);
  Span<int> const colPositions = scratch;

  for (int p = 0; p < numBlockRows; ++p) {
    int const dstRow = toDstIndex(blockIndices[p]);
    Span<int const> const dstIndices = dstMatrix.Indices(dstRow);
    for (int i = 0; i < isize(dstIndices); ++i) {
      colPositions[dstIndices[i]] = i;
    }

    // Both formats store the three rows of a block row back to back. The rows have the same
    // columns, so we can view them as one matrix with 3 rows and use colPositions for all three.
    for (int r = 1; r < kBlockSize / kDstBlockSize; ++r) {
      MOCHI_ASSERT_VERBOSE(
          std::ranges::equal(dstMatrix.Indices(dstRow + r), dstIndices),
          "The three rows of a block row must store the same columns.");
    }
    RowMatrixView<real, kBlockSize> dstValues(
        dstMatrix.Values(dstRow).data(), kBlockSize, kDstBlockSize * isize(dstIndices));

    // For block row p, read upperBlocks down column p to the diagonal, then right along row p.
    // With four block rows, p = 2 reads (0, 2), (1, 2), (2, 2), (2, 3).
    // Row q of the triangle has numBlockRows - q blocks, and the next row starts one column later.
    // So the block below is numBlockRows - q - 1 blocks further on.
    VMatrix3x3r const* block = &upperBlocks[p];
    for (int q = 0; q < numBlockRows; ++q) {
      int const dstCol = toDstIndex(blockIndices[q]);
      MOCHI_ASSERT_VERBOSE(
          std::ranges::includes(
              dstIndices, std::views::iota(dstCol, dstCol + kBlockSize / kDstBlockSize)),
          "The destination row is missing one or more columns of this block.");
      int const valuesCol = kDstBlockSize * colPositions[dstCol];
      for (int r = 0; r < kBlockSize; ++r) {
        real* const entries = &dstValues(r, valuesCol);
        Store<kBlockSize>(entries, Load<kBlockSize, Vec4r>(entries) + (*block)[r]);
      }
      block += q < p ? numBlockRows - q - 1 : 1;
    }
  }
}

void mochi::MatAddSubBlocks(
    AnyMatrixView<real>& dstMatrix,
    int firstDof,
    Span<int const> blockIndices,
    Span<VMatrix3x3r const> upperBlocks,
    DynamicArray<int>& scratch) {
  if (auto* const sparse = std::get_if<SparseMatrixView<real>>(&dstMatrix)) {
    AddMirroredBlocks(*sparse, firstDof, blockIndices, upperBlocks, scratch);
  } else if (auto* const bsr = std::get_if<BlockSparseMatrixView<real, 3>>(&dstMatrix)) {
    AddMirroredBlocks(*bsr, firstDof, blockIndices, upperBlocks, scratch);
  } else MOCHI_UNLIKELY {
    MOCHI_ASSERT(false, "Expected a sparse matrix or a block-sparse matrix with 3x3 blocks.");
  }
}
