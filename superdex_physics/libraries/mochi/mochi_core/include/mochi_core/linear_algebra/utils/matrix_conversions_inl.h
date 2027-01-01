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

#include <mochi_core/linear_algebra/utils/matrix_conversions.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/task_scheduler.h>

#include <algorithm>
#include <array>
#include <functional>
#include <limits>

namespace mochi::details {

/** @brief Check that a series of interaction matrices can be added to a block sparse matrix.
 *
 * @tparam kBlockSize Block size
 * @tparam Scalar Type for the numerical values
 * @param[in] interactionMatrices Interaction matrices to be added
 * @param[in] ABsr Target block sparse matrix
 * @param[in] AOffset Global offset of the target block sparse matrix
 */
template <int kBlockSize, typename Scalar>
void CheckDimensionsOffsets(
    std::vector<AnyInteractionMatrixViewInfo<Scalar const>> const& interactionMatrices,
    BlockSparseMatrix<std::remove_const_t<Scalar>, kBlockSize, int, int> const& ABsr,
    int AOffset) {
  for (auto const& [rOffset, cOffset, interactionMatrix, _] : interactionMatrices) {
    // Check the overlap in the rows
    if ((rOffset + GetNumRows(interactionMatrix) <= AOffset) ||
        (AOffset + ABsr.Rows() <= rOffset)) {
      continue;
    }
    // Check the overlap in the columns
    if ((cOffset + GetNumCols(interactionMatrix) <= AOffset) ||
        (AOffset + ABsr.Cols() <= cOffset)) {
      continue;
    }

    // The interaction matrix overlaps the actor matrix. If it does, it must be square and have the
    // same row and col offset (see documentation in InteractionMatrixInfoImpl).
    MOCHI_ASSERT(
        rOffset == cOffset && GetNumRows(interactionMatrix) == GetNumCols(interactionMatrix),
        "Unsupported interaction matrix layout.");

    static_assert(
        std::variant_size_v<decltype(interactionMatrix)> == 4,
        "Please update the logic below if the interaction matrix types change");
    int constexpr kOtherBlockSize = (kBlockSize == 3) ? 4 : 3; // Only 3 and 4 are supported.
    if (auto const* sp = std::get_if<SparseMatrixView<Scalar const>>(&interactionMatrix)) {
      // Adding sparse matrix to block sparse matrix is always supported.
    } else if (
        auto const* bsp =
            std::get_if<BlockSparseMatrixView<Scalar const, kBlockSize>>(&interactionMatrix)) {
      // Adding block sparse matrix to block sparse matrix requires offsets to be consistent.
      MOCHI_ASSERT(
          rOffset % kBlockSize == AOffset % kBlockSize &&
              cOffset % kBlockSize == AOffset % kBlockSize,
          "Offset of interaction matrix incompatible with offset of block sparse actor matrix");
    } else if (
        auto const* otherBSp =
            std::get_if<BlockSparseMatrixView<Scalar const, kOtherBlockSize>>(&interactionMatrix)) {
      // Adding block sparse matrix to block sparse matrix of different block size is only supported
      // if there are no entries in the overlap region.
      int const brBegin = Max(0, (AOffset - rOffset) / kOtherBlockSize);
      int const brEnd =
          Min(otherBSp->BlockRows(),
              (ABsr.Rows() + AOffset - rOffset + kOtherBlockSize - 1) / kOtherBlockSize);
      MOCHI_ASSERT(
          otherBSp->NumNonZeroBlocksInBlockRowRange(brBegin, brEnd) == 0,
          "Cannot add block sparse interaction matrix to block sparse actor matrix with different block size.");
    } else {
      MOCHI_ASSERT(false, "Cannot add dense interaction matrix to block sparse actor matrix.");
    }
  }
}

/**
 * @brief Add to @p sum the compensation D of a missing block B on the diagonal block of its row:
 * |B| if B is symmetric semidefinite, or else the absolute sum of each row, as a diagonal matrix.
 *
 * @details Removing B and its transpose, and adding the compensation of each one, changes the
 * matrix by [D(B), -B; -B^T, D(B^T)]. This is positive semidefinite in both cases, up to rounding.
 * For a symmetric semidefinite B, |B| is the smallest such D.
 */
template <typename BlockType, typename Scalar, int kBlockSize>
MOCHI_FORCE_INLINE void AddAbsoluteBlock(
    BlockType const& block,
    RowMatrix<Scalar, kBlockSize, kBlockSize>& sum) {
  Scalar trace{};
  for (int i = 0; i < kBlockSize; ++i) {
    trace += block(i, i);
  }

  // Rounding can turn the zero eigenvalues of a singular block into small ones of either sign, so
  // accept B if it's semidefinite and symmetric up to this tolerance.
  Scalar constexpr kRelativeTolerance = 10 * std::numeric_limits<Scalar>::epsilon();
  Scalar const tolerance = kRelativeTolerance * Abs(trace);
  Scalar const sign = Sign(trace);
  bool isSemidefinite = trace != 0; // Only the zero block is semidefinite with a zero trace.
  Scalar const invTrace = isSemidefinite ? 1 / trace : Scalar(0);
  Matrix<Scalar, kBlockSize, kBlockSize> absoluteBlock MOCHI_NO_INIT;
  // B / trace + kRelativeTolerance * I, which has no scale. Only the lower triangle.
  Matrix<Scalar, kBlockSize, kBlockSize> normalized MOCHI_NO_INIT;
  for (int i = 0; i < kBlockSize; ++i) {
    absoluteBlock(i, i) = sign * block(i, i);
    normalized(i, i) = invTrace * block(i, i) + kRelativeTolerance;
    for (int j = 0; j < i; ++j) {
      isSemidefinite &= Abs(block(i, j) - block(j, i)) <= tolerance;
      Scalar const mean = Scalar(0.5) * (block(i, j) + block(j, i));
      absoluteBlock(i, j) = sign * mean;
      absoluteBlock(j, i) = absoluteBlock(i, j);
      normalized(i, j) = invTrace * mean;
    }
  }

  // B is semidefinite if Gaussian elimination finds only positive pivots. Scaling the other rows by
  // the pivot, instead of dividing by it, preserves the signs.
  for (int k = 0; k < kBlockSize; ++k) {
    isSemidefinite &= normalized(k, k) > 0;
    for (int i = k + 1; i < kBlockSize; ++i) {
      for (int j = k + 1; j <= i; ++j) {
        normalized(i, j) =
            normalized(k, k) * normalized(i, j) - normalized(i, k) * normalized(j, k);
      }
    }
  }

  if (isSemidefinite) {
    // D + B and D - B must be semidefinite. One of them is 2 * absoluteBlock, whose eigenvalues can
    // be as low as -2 * tolerance, so add that much. The rest covers rounding and the asymmetry of
    // B.
    for (int i = 0; i < kBlockSize; ++i) {
      absoluteBlock(i, i) += 4 * tolerance;
    }
    sum += absoluteBlock;
  } else {
    for (int i = 0; i < kBlockSize; ++i) {
      for (int j = 0; j < kBlockSize; ++j) {
        sum(i, i) += Abs(block(i, j));
      }
    }
  }
}

/**
 * @brief Add the interaction matrices of an actor pseudo-matrix to a block sparse copy of its actor
 * matrix.
 *
 * @tparam kMissingSparsityPolicy How to handle interaction entries outside the target matrix's
 * sparsity pattern.
 * @tparam kBlockSize Block size
 * @tparam Scalar Type for the numerical values
 * @param[in] actorMatrix Actor pseudo-matrix
 * @param[in,out] ABsr Block sparse matrix
 *
 * @note The constraints for the interaction matrices are documented in @ref
 * InteractionMatrixInfoImpl.
 */
template <MissingSparsityPolicy kMissingSparsityPolicy, int kBlockSize, typename Scalar>
void AddInteractionToBlockSparseMatrix(
    ActorPseudoMatrix<Scalar> const& actorMatrix,
    BlockSparseMatrix<std::remove_const_t<Scalar>, kBlockSize, int, int>& ABsr) {
  using NonConstScalar = std::remove_const_t<Scalar>;
  using Block = RowMatrix<NonConstScalar, kBlockSize, kBlockSize>;
  auto const& interactionMatrices = actorMatrix.interactionMatrices;
  int const AOffset = actorMatrix.offset;
  CheckDimensionsOffsets<kBlockSize>(interactionMatrices, ABsr, AOffset);

  auto const aRows = ABsr.Rows();
  auto const aCols = ABsr.Cols();

  using Params = AddNearbyAbsToDiagonalParams<NonConstScalar>;
  static_assert(kBlockSize <= Params::kMaxBlockSize, "Unsupported block size.");
  constexpr bool kDiscard = kMissingSparsityPolicy == MissingSparsityPolicy::Discard;
  constexpr bool kNearbyOnly =
      kMissingSparsityPolicy == MissingSparsityPolicy::AddNearbyAbsToDiagonal;
  Params const& params = actorMatrix.addNearbyAbsToDiagonalParams;
  MOCHI_ASSERT_VERBOSE(
      Min(MakeConstSpan(params.dofScales)) > 0, "The scales of the DoFs must be positive.");
  auto const invDofScales = NonConstScalar(1) / params.dofScales;

  // Adds blocks to a block row. forEachBlock calls its argument once per block, with the column and
  // the values, in ascending order of columns.
  auto const addBlocks = [&](int blockRow, auto const& forEachBlock) MOCHI_FORCE_INLINE_LAMBDA {
    auto const colIndices = ABsr.Indices(blockRow);
    auto values = ABsr.Values(blockRow);
    Block compensation = Block::Zero(); // On the diagonal block. Diagonal if kNearbyOnly.
    bool hasMissingBlock = false;
    auto target = colIndices.begin(); // Only moves forward, because the blocks are in order.
    forEachBlock([&](int blockCol, auto const& block) MOCHI_FORCE_INLINE_LAMBDA {
      while (target != colIndices.end() && *target < blockCol) {
        ++target;
      }
      if (target != colIndices.end() && *target == blockCol) MOCHI_LIKELY {
        values[static_cast<int>(target - colIndices.begin())] += block;
        ++target;
        return;
      }

      if constexpr (!kDiscard) {
        int const distance = Abs(blockRow - blockCol);
        if (kNearbyOnly && Min(distance, ABsr.BlockRows() - distance) > params.maxBlockDistance) {
          return;
        }
        hasMissingBlock = true;
        if constexpr (kNearbyOnly) {
          for (int i = 0; i < kBlockSize; ++i) {
            NonConstScalar rowSum{};
            for (int j = 0; j < kBlockSize; ++j) {
              rowSum += Abs(block(i, j)) * invDofScales[j];
            }
            compensation(i, i) += params.dofScales[i] * rowSum;
          }
        } else {
          AddAbsoluteBlock(block, compensation);
        }
      }
    });

    if (hasMissingBlock) {
      auto const diagonal = std::lower_bound(colIndices.begin(), colIndices.end(), blockRow);
      MOCHI_ASSERT_VERBOSE(
          diagonal != colIndices.end() && *diagonal == blockRow,
          "Target matrix must contain every diagonal block.");
      auto diagonalBlock = values[static_cast<int>(diagonal - colIndices.begin())];
      if constexpr (kNearbyOnly) {
        for (int i = 0; i < kBlockSize; ++i) {
          diagonalBlock(i, i) += compensation(i, i);
        }
      } else {
        diagonalBlock += compensation;
      }
    }
  };

  for (auto const& info : interactionMatrices) {
    auto const rOffset = info.rowOffset;
    auto const cOffset = info.colOffset;
    auto const& interactionMatrix = info.matrix;
    auto const globalRowBegin = Max(AOffset, rOffset);
    auto const globalRowEnd = Min(AOffset + aRows, rOffset + GetNumRows(interactionMatrix));
    if (globalRowEnd <= globalRowBegin) {
      continue;
    }
    auto const globalColBegin = Max(AOffset, cOffset);
    auto const globalColEnd = Min(AOffset + aCols, cOffset + GetNumCols(interactionMatrix));
    if (globalColEnd <= globalColBegin) {
      continue;
    }
    MOCHI_ASSERT_VERBOSE(
        rOffset == cOffset && globalRowBegin == globalColBegin && globalRowEnd == globalColEnd,
        "Supported overlapping interaction matrices must be diagonal for this actor.");

    if (auto const* bsp =
            std::get_if<BlockSparseMatrixView<Scalar const, kBlockSize>>(&interactionMatrix)) {
      auto const bStart = (globalRowBegin - rOffset) / kBlockSize;
      auto const bEnd = (globalRowEnd - rOffset) / kBlockSize;
      auto const bNnz = bsp->NumNonZeroBlocksInBlockRowRange(bStart, bEnd);
      if (bNnz == 0) {
        continue;
      }
      auto workerTask = [&, AOffset, rOffset, bStart, bEnd](int brInit, int brStop) {
        auto const& interactionBsr = *bsp;
        int const blockShift = (rOffset - AOffset) / kBlockSize;
        for (int br = brInit; br < brStop; ++br) {
          auto const blockColIdx = interactionBsr.Indices(br);
          if (blockColIdx.empty()) {
            continue;
          }
          MOCHI_ASSERT_VERBOSE(
              std::ranges::adjacent_find(blockColIdx, std::greater_equal<>{}) == blockColIdx.end(),
              "The blocks of a row must be sorted and unique.");
          auto const blockValues = interactionBsr.Values(br);
          addBlocks(blockShift + br, [&](auto const& addBlock) MOCHI_FORCE_INLINE_LAMBDA {
            for (int k = static_cast<int>(
                     std::ranges::lower_bound(blockColIdx, bStart) - blockColIdx.begin());
                 (k < isize(blockColIdx)) && (blockColIdx[k] < bEnd);
                 ++k) {
              addBlock(blockShift + blockColIdx[k], blockValues[k]);
            }
          });
        }
      };
      // TODO Generalize the heuristic '100' value for any block size
      constexpr long long kMinBlocksPerTask = 100;
      int const minBlockRowsPerTask =
          Max(1, static_cast<int>((kMinBlocksPerTask * (bEnd - bStart)) / bNnz));
      ParallelForRange(
          "AddBlockSparseInteraction", bStart, bEnd, minBlockRowsPerTask, INT_MAX, workerTask);
    } else if (auto const* sp = std::get_if<SparseMatrixView<Scalar const>>(&interactionMatrix)) {
      // Note: The sparsity pattern of a sparse interaction matrix that overlapps the actor matrix
      // may NOT be blockable.
      auto const localRowStart = globalRowBegin - rOffset;
      auto const localRowEnd = globalRowEnd - rOffset;
      auto const localColStart = globalColBegin - cOffset;
      auto const localColEnd = globalColEnd - cOffset;
      auto const localNnz = sp->NumNonZerosInRowRange(localRowStart, localRowEnd);
      if (localNnz == 0) {
        continue;
      }
      int const shift = AOffset - rOffset; // From the DoFs of ABsr to those of the interaction.
      auto workerTask = [&, shift, localRowStart, localRowEnd, localColStart, localColEnd](
                            int blockRowInit, int blockRowStop) {
        for (int blockRow = blockRowInit; blockRow < blockRowStop; ++blockRow) {
          int const firstRow = blockRow * kBlockSize + shift;
          if (sp->NumNonZerosInRowRange(
                  Max(firstRow, localRowStart), Min(firstRow + kBlockSize, localRowEnd)) == 0) {
            continue;
          }

          // The rows of a block row may have different columns, so go through them together.
          std::array<Span<int const>, kBlockSize> cols;
          std::array<Scalar const*, kBlockSize> values{};
          for (int i = 0; i < kBlockSize; ++i) {
            int const row = firstRow + i;
            if (row >= localRowStart && row < localRowEnd) {
              auto const rowCols = sp->Indices(row);
              MOCHI_ASSERT_VERBOSE(
                  std::ranges::adjacent_find(rowCols, std::greater_equal<>{}) == rowCols.end(),
                  "The entries of a row must be sorted and unique.");
              auto const first = std::ranges::lower_bound(rowCols, localColStart) - rowCols.begin();
              cols[i] = rowCols.subspan(first);
              values[i] = sp->Values(row).data() + first;
            }
          }
          addBlocks(blockRow, [&](auto const& addBlock) MOCHI_FORCE_INLINE_LAMBDA {
            while (true) {
              int nextCol = localColEnd;
              for (auto const& rowCols : cols) {
                nextCol = rowCols.empty() ? nextCol : Min(nextCol, rowCols.front());
              }
              if (nextCol == localColEnd) {
                return;
              }
              int const blockCol = (nextCol - shift) / kBlockSize;
              int const colBegin = blockCol * kBlockSize + shift;

              // Full blocks need no zero fill and no lookup of each column.
              bool isFull = true;
              for (auto const& rowCols : cols) {
                isFull = isFull && isize(rowCols) >= kBlockSize && rowCols[0] == colBegin &&
                    rowCols[kBlockSize - 1] == colBegin + kBlockSize - 1;
              }
              if (isFull) {
                Block block MOCHI_NO_INIT;
                for (int i = 0; i < kBlockSize; ++i) {
                  for (int j = 0; j < kBlockSize; ++j) {
                    block(i, j) = values[i][j];
                  }
                  cols[i] = cols[i].subspan(kBlockSize);
                  values[i] += kBlockSize;
                }
                addBlock(blockCol, block);
                continue;
              }

              int const colEnd = Min(colBegin + kBlockSize, localColEnd);
              auto block = Block::Zero();
              for (int i = 0; i < kBlockSize; ++i) {
                int k = 0;
                for (; k < isize(cols[i]) && cols[i][k] < colEnd; ++k) {
                  block(i, cols[i][k] - colBegin) = values[i][k];
                }
                cols[i] = cols[i].subspan(k);
                values[i] += k;
              }
              addBlock(blockCol, block);
            }
          });
        }
      };
      // TODO Generalize the heuristic '300' value for any block size
      constexpr long long kMinValuesPerTask = 300;
      int const blockRowBegin = (localRowStart - shift) / kBlockSize;
      int const blockRowEnd = (localRowEnd - shift - 1) / kBlockSize + 1;
      int const minBlockRowsPerTask =
          Max(1, static_cast<int>((kMinValuesPerTask * (blockRowEnd - blockRowBegin)) / localNnz));
      ParallelForRange(
          "AddSparseInteraction",
          blockRowBegin,
          blockRowEnd,
          minBlockRowsPerTask,
          INT_MAX,
          workerTask);
    }
  }
}

} // namespace mochi::details

namespace mochi {

template <int kBlockSize, MissingSparsityPolicy kMissingSparsityPolicy, typename Scalar>
BlockSparseMatrix<std::remove_const_t<Scalar>, kBlockSize, int, int> ToBlockSparseMatrix(
    ActorPseudoMatrix<Scalar> const& in) {
  // Verify that the actor matrix is block sparse with the correct block size.
  using NonConstScalar = std::remove_const_t<Scalar>;
  using BSpMatrixView = BlockSparseMatrixView<Scalar const, kBlockSize>;
  MOCHI_ASSERT(
      std::holds_alternative<BSpMatrixView>(in.actorMatrix),
      "Actor matrix type not supported for conversion to block sparse matrix.");
  MOCHI_ASSERT_VERBOSE(in.Rows() == in.Cols(), "Expected square actor matrix.");
  MOCHI_ASSERT(in.Rows() % kBlockSize == 0, "Number of rows must be a multiple of the block size.");

  auto const& bsr = std::get<BSpMatrixView>(in.actorMatrix);
  // Make a copy of the actor matrix in block sparse format
  BlockSparseMatrix<NonConstScalar, kBlockSize> ABsr(bsr);
  // Add interaction to block sparse matrix
  details::AddInteractionToBlockSparseMatrix<kMissingSparsityPolicy>(in, ABsr);
  return ABsr;
}

} // namespace mochi
