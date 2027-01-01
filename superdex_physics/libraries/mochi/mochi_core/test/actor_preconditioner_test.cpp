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

#include <mochi_core/linear_algebra/actor_pseudo_matrix.h>
#include <mochi_core/linear_algebra/block_sparse_matrix.h>
#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/linear_algebra/sparse_matrix.h>
#include <mochi_core/linear_algebra/utils/matrix_conversions.h>
#include <mochi_core/solvers/actor_preconditioner.h>
#include <mochi_core/solvers/island_operators.h>
#include <mochi_core/test/linear_algebra_test_helpers.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/rand_utils.h>
#include <mochi_core/utils/task_scheduler.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <variant>

using namespace mochi;
using namespace mochi::test;

namespace {

/**
 * @brief Extract sparse matrix C from actorMat
 *
 * @param[in] rowC Number of rows in the contact matrix
 * @param[in] localCStart Local start index of the contact matrix
 * @param[in,out] actorMat Actor matrix
 * @return Contact matrix C in SparseMatrix format
 *
 * @note We assume that the column indices on each row are sorted.
 */
auto ExtractPseudoContactMatrix(int rowC, int localCstart, SparseMatrix<real>& actorMat) {
  // Prepare a contact matrix
  DynamicArray<int> ptr1(rowC + 1);
  ptr1[0] = 0;
  //
  DynamicArray<int> col1;
  DynamicArray<real> val1;
  // Transfer the contact part
  for (int i = 0; i < rowC; ++i) {
    int rowActor = i + localCstart;
    if ((rowActor < 0) || (rowActor >= actorMat.Rows())) {
      ptr1[i + 1] = ptr1[i];
      continue;
    }
    auto const myCol = actorMat.Indices(rowActor);
    auto myVal = actorMat.Values(rowActor);
    for (int p = 0; p < isize(myCol); ++p) {
      if (myCol[p] < localCstart) {
        continue;
      }
      // Assume that the column indices are sorted
      if (myCol[p] >= localCstart + rowC) {
        break;
      }
      col1.push_back(myCol[p] - localCstart);
      val1.push_back(myVal[p]);
      myVal[p] = 0_r;
    }
    ptr1[i + 1] = isize(col1);
  }
  return SparseMatrix<real>{rowC, std::move(ptr1), std::move(col1), std::move(val1)};
}

/**
 * @brief Extract block sparse matrix C from actorMat
 *
 * @param[in] numBlocks Number of blocks in the contact matrix
 * @param[in] cLocalStart Local start block index of the contact matrix
 * @param[in,out] actorMat Actor matrix
 * @return Contact matrix C in BlockSparseMatrix format
 * @note We assume that the block column indices on each block row are sorted.
 */
template <int kBlockSize>
auto ExtractPseudoContactMatrix(
    int numBlocks,
    int cLocalStart,
    BlockSparseMatrix<real, kBlockSize>& actorMat) {
  // Prepare a contact matrix
  DynamicArray<int> ptr1(numBlocks + 1);
  ptr1[0] = 0;
  DynamicArray<int> col1;
  // Transfer the contact part in two passes
  // First pass for the "graph"
  for (int i = 0; i < numBlocks; ++i) {
    int actorBlockRow = i + cLocalStart;
    if ((actorBlockRow < 0) || (actorBlockRow >= actorMat.BlockRows())) {
      ptr1[i + 1] = ptr1[i];
      continue;
    }
    auto const myCol = actorMat.Indices(actorBlockRow);
    for (int p = 0; p < isize(myCol); ++p) {
      if (myCol[p] < cLocalStart) {
        continue;
      }
      // Assume that the column indices are sorted
      if (myCol[p] >= cLocalStart + numBlocks) {
        break;
      }
      col1.push_back(myCol[p] - cLocalStart);
    }
    ptr1[i + 1] = isize(col1);
  }
  DynamicArray<real> val1(kBlockSize * kBlockSize * ptr1[numBlocks], 0_r);
  BlockSparseMatrix<real, kBlockSize> C{
      numBlocks, std::move(ptr1), std::move(col1), std::move(val1)};
  // Second pass for the numerical values
  for (int i = 0; i < numBlocks; ++i) {
    int actorBlockRow = i + cLocalStart;
    if ((actorBlockRow < 0) || (actorBlockRow >= actorMat.BlockRows())) {
      continue;
    }
    auto const myCol = actorMat.Indices(actorBlockRow);
    auto myVal = actorMat.Values(actorBlockRow);
    auto const cCol = C.Indices(i);
    auto cVal = C.Values(i);
    for (int k = 0; k < isize(cCol); ++k) {
      auto const* myPtr = std::lower_bound(myCol.begin(), myCol.end(), cCol[k] + cLocalStart);
      auto const p = int(myPtr - myCol.begin());
      // Copy matrix kBlockSize x kBlockSize
      cVal[k] = myVal[p];
      myVal[p].SetZero();
    }
  }
  return std::move(C);
}

template <int kPrecBlockSize, typename MatType>
void TestActorPrecSolve(
    MatType const& A,
    ActorPseudoMatrix<real> const& actorPM,
    Span<PreconditionerType const> precList) {
  int const n = GetNumRows(A);
  ColumnVector<real> x(n), Px(n), Nx(n);
  x.SetRandom(123);
  for (auto pType : precList) {
    switch (pType) {
      default: {
        MOCHI_ASSERT(
            false, "Per-actor preconditioner type (%i) not supported.", static_cast<int>(pType));
        break;
      }
      case PreconditionerType::AMG: {
        krylov::AMGPrec<real, kPrecBlockSize> P(A);
        AMGActorPrec<real, kPrecBlockSize> N(actorPM);
        EXPECT_EQ(pType, N.GetType());
        P.Solve(x, Px);
        N.Solve(x, Nx);
        break;
      }
      case PreconditionerType::BlockJacobi: {
        krylov::BlockJacobiPrec<real, kPrecBlockSize> P(A);
        BlockJacobiActorPrec<real, kPrecBlockSize> N(actorPM);
        EXPECT_EQ(pType, N.GetType());
        P.Solve(x, Px);
        N.Solve(x, Nx);
        break;
      }
      case PreconditionerType::ColoredSSOR: {
        krylov::ColoredSSORPrec<MatType> P(A);
        ColoredSSORActorPrec<real, kPrecBlockSize> N(actorPM);
        EXPECT_EQ(pType, N.GetType());
        P.Solve(x, Px);
        N.Solve(x, Nx);
        break;
      }
      case PreconditionerType::IC0: // Exact, like the inverse.
      case PreconditionerType::SymInverse: {
        krylov::SymInversePrec<real> P(A);
        auto const N = CreateActorPreconditioner(pType, actorPM);
        EXPECT_EQ(pType, N->GetType());
        P.Solve(x, Px);
        N->Solve(x, Nx);
        break;
      }
      case PreconditionerType::Jacobi: {
        krylov::JacobiPrec<real> P(A);
        BlockJacobiActorPrec<real, 1> N(actorPM);
        EXPECT_EQ(pType, N.GetType());
        P.Solve(x, Px);
        N.Solve(x, Nx);
        break;
      }
    };
    EXPECT_TRUE(mochi::test::NearEqualMatrices(Px, Nx));
  }
}

template <int kActorBlockSize>
void TestActorPrecFromBlockSparseActorMatrix(
    Span<PreconditionerType const> precList,
    BlockSparseMatrix<real, kActorBlockSize> const& Ab =
        mochi::test::MakeBlockSparseMatrix<real, kActorBlockSize>(3, 4, 5)) {
  BlockSparseMatrix<real, kActorBlockSize> actorMat(Ab);
  int const offsetA = Ab.Rows();
  //--- First "pseudo-contact" matrix
  int const localCStart = -kActorBlockSize;
  int const offsetC = offsetA + localCStart;
  auto C = ExtractPseudoContactMatrix(3, localCStart / kActorBlockSize, actorMat);
  //--- Second "pseudo-contact" matrix
  int const localDStart = Ab.Rows() - 3 * kActorBlockSize;
  int const offsetD = offsetA + localDStart;
  auto D = ExtractPseudoContactMatrix(5, localDStart / kActorBlockSize, actorMat);
  auto Dsp = ToSparseMatrix(D);
  ActorPseudoMatrix<real> actorPM{
      offsetA,
      actorMat,
      {{offsetC, offsetC, C, std::nullopt}, {offsetD, offsetD, Dsp, std::nullopt}}};
  {
    auto const matAb = ToMatrix(Ab);
    auto const matActor = ToMatrix(actorPM.actorMatrix);
    EXPECT_FALSE(mochi::test::NearEqualMatrices(matAb, matActor));
    EXPECT_TRUE(mochi::test::NearEqualMatrices(matAb, ToMatrix(actorPM)));
  }
  TestActorPrecSolve</*kPrecBlockSize*/ kActorBlockSize>(Ab, actorPM, precList);
}

void TestActorPrecFromDenseActorMatrix(Span<PreconditionerType const> precList) {
  int constexpr kBlockSize = 3;
  int const n = 3;
  auto Ab = mochi::test::MakeBlockSparseMatrix<real, kBlockSize>(n, n + 1, n + 2);
  BlockSparseMatrix<real, kBlockSize> actorMat(Ab);
  int const offsetA = Ab.Rows();
  //--- First "pseudo-contact" matrix
  int const localCStart = -kBlockSize;
  int const offsetC = offsetA + localCStart;
  auto C = ExtractPseudoContactMatrix(3, localCStart / kBlockSize, actorMat);
  //--- Second "pseudo-contact" matrix
  int const localDStart = Ab.Rows() - 3 * kBlockSize;
  int const offsetD = offsetA + localDStart;
  auto D = ExtractPseudoContactMatrix(5, localDStart / kBlockSize, actorMat);
  auto Dsp = ToSparseMatrix(D);
  //--- Third "pseudo-contact" matrix
  int const localEStart = Ab.Rows() / 2;
  MOCHI_ASSERT(localEStart % kBlockSize == 0);
  int const offsetE = offsetA + localEStart;
  auto E = ExtractPseudoContactMatrix(kBlockSize, localEStart / kBlockSize, actorMat);
  auto Emat = ToMatrix(E);
  //
  auto const matActor = ToMatrix(actorMat);
  //
  ActorPseudoMatrix<real> actorPM{
      offsetA,
      matActor,
      {{offsetC, offsetC, C, std::nullopt},
       {offsetD, offsetD, Dsp, std::nullopt},
       {offsetE, offsetE, Emat, std::nullopt}}};
  {
    auto const matAb = ToMatrix(Ab);
    EXPECT_FALSE(mochi::test::NearEqualMatrices(matAb, matActor));
    EXPECT_TRUE(mochi::test::NearEqualMatrices(matAb, ToMatrix(actorPM)));
  }
  TestActorPrecSolve</*kPrecBlockSize*/ kBlockSize>(Ab, actorPM, precList);
}

void TestActorPrecFromSparseActorMatrix(Span<PreconditionerType const> precList) {
  int constexpr kPrecBlockSize = 3;
  int const n = 8 * kPrecBlockSize;
  auto As = mochi::test::Make3ptLaplacianMatrix(n);
  SparseMatrix<real> actorMat(As);
  int const offsetA = As.Rows();
  //--- Use a 3x3 matrix for the contact C
  int const localCstart = -1;
  int const offsetC = offsetA + localCstart;
  auto C = ExtractPseudoContactMatrix(3, localCstart, actorMat);
  //--- Use a single diagonal entry for the contact D
  int const localDstart = n / 2;
  int const offsetD = offsetA + localDstart;
  auto D = ExtractPseudoContactMatrix(1, localDstart, actorMat);
  //
  ActorPseudoMatrix<real> actorPM{
      offsetA,
      actorMat,
      {{offsetC, offsetC, C, std::nullopt}, {offsetD, offsetD, D, std::nullopt}}};
  {
    auto const matAs = ToMatrix(As);
    auto const matActor = ToMatrix(actorPM.actorMatrix);
    EXPECT_FALSE(mochi::test::NearEqualMatrices(matAs, matActor));
    EXPECT_TRUE(mochi::test::NearEqualMatrices(matAs, ToMatrix(actorPM)));
  }
  TestActorPrecSolve<kPrecBlockSize>(As, actorPM, precList);
}

} // namespace

TEST(ActorPreconditionerTest, ActorPreconditioner) {
  static_assert(
      std::variant_size_v<std::decay_t<decltype(ActorPseudoMatrix<real>::actorMatrix)>> == 4,
      "Please update the unit test if the actor matrix types change");

  // Preconditioners supported for all actor matrix types.
  DynamicArray<PreconditionerType> precAll(
      {PreconditionerType::BlockJacobi,
       PreconditionerType::SymInverse,
       PreconditionerType::Jacobi});
  TestActorPrecFromDenseActorMatrix(precAll);
  TestActorPrecFromSparseActorMatrix(precAll);
  TestActorPrecFromBlockSparseActorMatrix<3>(precAll);
  TestActorPrecFromBlockSparseActorMatrix<4>(precAll);

  // Preconditioners only supported for block sparse actor matrices.
  DynamicArray<PreconditionerType> precBSp(
      {PreconditionerType::AMG, PreconditionerType::ColoredSSOR});
  TestActorPrecFromBlockSparseActorMatrix<3>(precBSp);
  TestActorPrecFromBlockSparseActorMatrix<4>(precBSp);

  // IC0 only supports block pentadiagonal matrices with block size 4, cyclic or not. Only cyclic
  // ones have fill.
  auto rng = RandomGenerator(123);
  auto const cyclic = CreateCyclicBlockPentadiagonalMatrix<real, 4>(/*numBlockRows*/ 12, rng);
  TestActorPrecFromBlockSparseActorMatrix<4>(
      DynamicArray<PreconditionerType>{PreconditionerType::IC0},
      ToBlockSparseMatrix<4>(cyclic, /*pruneZeros*/ true));
}

TEST(ActorPreconditionerTest, MissingInteractionEntryPolicies) {
  auto actorDense = RowMatrix<real>::Zero(6, 6);
  for (int i = 0; i < actorDense.Rows(); ++i) {
    actorDense(i, i) = 10_r;
  }
  auto const actor = ToBlockSparseMatrix<3>(actorDense, true);

  auto interactionDense = RowMatrix<real>::Zero(6, 6);
  interactionDense(1, 2) = 2_r;
  interactionDense(3, 5) = -1_r;
  interactionDense(0, 3) = -4_r;
  interactionDense(0, 4) = 5_r;
  interactionDense(1, 5) = -6_r;
  interactionDense(3, 0) = -7_r;
  interactionDense(4, 1) = 8_r;
  interactionDense(5, 2) = -9_r;
  auto const sparseInteraction = ToSparseMatrix(interactionDense, true);
  auto const blockSparseInteraction = ToBlockSparseMatrix<3>(interactionDense, true);

  RowMatrix<real> expectedDiscard = actorDense;
  expectedDiscard(1, 2) += 2_r;
  expectedDiscard(3, 5) -= 1_r;
  RowMatrix<real> expectedCompensated = expectedDiscard;
  expectedCompensated(0, 0) += 9_r;
  expectedCompensated(1, 1) += 6_r;
  expectedCompensated(3, 3) += 7_r;
  expectedCompensated(4, 4) += 8_r;
  expectedCompensated(5, 5) += 9_r;

  auto checkInteractionFormat = [&](auto const& interaction) {
    ActorPseudoMatrix<real> const pseudoMatrix{
        5, AsConstView(actor), {{5, 5, interaction, /*symmetricPair*/ std::nullopt}}};
    auto const discardResult = ToBlockSparseMatrix<3, MissingSparsityPolicy::Discard>(pseudoMatrix);
    auto const compensatedResult =
        ToBlockSparseMatrix<3, MissingSparsityPolicy::AddAbsBlocksToDiagonal>(pseudoMatrix);
    EXPECT_TRUE(NearEqualMatrices(expectedDiscard, ToMatrix(discardResult), 0_r));
    EXPECT_TRUE(NearEqualMatrices(expectedCompensated, ToMatrix(compensatedResult), 0_r));
  };
  checkInteractionFormat(sparseInteraction);
  checkInteractionFormat(blockSparseInteraction);
}

TEST(ActorPreconditionerTest, CompensatesMissingBlocksByDefiniteness) {
  real constexpr kEpsilon = std::numeric_limits<real>::epsilon();
  Matrix3x3r const identity{Real3{1_r, 0_r, 0_r}, Real3{0_r, 1_r, 0_r}, Real3{0_r, 0_r, 1_r}};
  // Negative semidefinite up to rounding.
  Matrix3x3r const negative{
      Real3{-1_r, -2_r, 0_r}, Real3{-2_r, -4_r, 0_r}, Real3{0_r, 0_r, kEpsilon}};
  Matrix3x3r const positive{Real3{2_r, 1_r, 0_r}, Real3{1_r, 2_r, 0_r}, Real3{0_r, 0_r, 1_r}};
  Matrix3x3r const indefinite{Real3{1_r, -2_r, 0_r}, Real3{-2_r, 1_r, 0_r}, Real3{0_r, 0_r, 1_r}};
  Matrix3x3r const indefiniteRowSums{
      Real3{3_r, 0_r, 0_r}, Real3{0_r, 3_r, 0_r}, Real3{0_r, 0_r, 1_r}};

  auto const setBlock = [](RowMatrix<real>& matrix, int row, int col, Matrix3x3r const& block) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        matrix(3 * row + i, 3 * col + j) = block[i][j];
      }
    }
  };
  int constexpr kNumDofs = 12;
  auto actorDense = RowMatrix<real>::Zero(kNumDofs, kNumDofs);
  for (int i = 0; i < 4; ++i) {
    setBlock(actorDense, i, i, identity);
  }

  // Couple node 0 to each other node, outside of the actor's pattern.
  auto interactionDense = RowMatrix<real>::Zero(kNumDofs, kNumDofs);
  for (auto const& [node, block] : {std::pair{1, negative}, {2, positive}, {3, indefinite}}) {
    setBlock(interactionDense, 0, node, block);
    setBlock(interactionDense, node, 0, block);
  }
  // Rounding can make a block and its transpose slightly unsymmetric.
  interactionDense(0, 7) += kEpsilon;
  interactionDense(7, 0) = interactionDense(0, 7);

  auto expected = RowMatrix<real>::Zero(kNumDofs, kNumDofs);
  setBlock(expected, 0, 0, identity - negative + positive + indefiniteRowSums);
  setBlock(expected, 1, 1, identity - negative);
  setBlock(expected, 2, 2, identity + positive);
  setBlock(expected, 3, 3, identity + indefiniteRowSums);

  auto const checkInteractionFormat = [&](auto const& toInteractionFormat, int offset) {
    // The rule doesn't depend on the scale, not even if products of two entries overflow.
    int constexpr kLargeExponent = std::numeric_limits<real>::max_exponent / 2 + 1;
    for (int const exponent : {0, -kLargeExponent, kLargeExponent}) {
      real const scale = std::ldexp(1_r, exponent);
      auto const actor =
          ToBlockSparseMatrix<3>(RowMatrix<real>(scale * actorDense), /*pruneZeros*/ true);
      auto islandDense = RowMatrix<real>::Zero(offset + kNumDofs, offset + kNumDofs);
      islandDense.Block(offset, offset, kNumDofs, kNumDofs) = scale * interactionDense;
      auto const interaction = toInteractionFormat(islandDense);
      ActorPseudoMatrix<real> const pseudoMatrix{
          .offset = offset,
          .actorMatrix = AsConstView(actor),
          .interactionMatrices = {{0, 0, interaction, /*symmetricPair*/ std::nullopt}}};
      RowMatrix<real> const actual = (1_r / scale) *
          ToMatrix(ToBlockSparseMatrix<3, MissingSparsityPolicy::AddAbsBlocksToDiagonal>(
              pseudoMatrix));
      EXPECT_TRUE(NearEqualMatrices(expected, actual, 1e-4_r));
      EXPECT_TRUE(NearEqualMatrices(actual, RowMatrix<real>(actual.Transpose()), 0_r));
      // Four times the tolerance is added too: 4 * 10 epsilon * 5, as the trace of the block is -5.
      EXPECT_EQ(expected(5, 5) + 200_r * kEpsilon, actual(5, 5));
    }
  };
  auto const toSparse = [](auto const& dense) { return ToSparseMatrix(dense, true); };
  auto const toBlockSparse = [](auto const& dense) { return ToBlockSparseMatrix<3>(dense, true); };
  checkInteractionFormat(toSparse, /*offset*/ 0);
  checkInteractionFormat(toSparse, /*offset*/ 1); // Not a multiple of the block size.
  checkInteractionFormat(toBlockSparse, /*offset*/ 0);
}

TEST_IF(MOCHI_HAS_THREADS, ActorPreconditionerTest, RefreshBlockSparseCopyAcrossWorkers) {
  // More values than one task copies, so the refresh splits the copy.
  auto const actor = MakeBlockSparseMatrix<real, 3>(7, 7, 7);
  ActorPseudoMatrix<real> const pseudoMatrix{
      .offset = 0, .actorMatrix = AsConstView(actor), .interactionMatrices = {}};
  auto copy = ToBlockSparseMatrix<3, MissingSparsityPolicy::Discard>(pseudoMatrix);
  copy.SetZero();
  TaskScheduler scheduler(Min(2, TaskScheduler::GetNumSupportedLogicalProcessors()));
  details::RefreshBlockSparseCopy<MissingSparsityPolicy::Discard>(pseudoMatrix, copy);
  EXPECT_SPAN_EQ(actor.Values(), copy.Values());
}

template <typename ActorPrec>
class AMGActorPreconditionerTest : public testing::Test {};

using AMGActorPreconditioners =
    testing::Types<AMGActorPrec<real, 3>, RigidBodyModesAMGActorPrec<real>>;
TYPED_TEST_SUITE(AMGActorPreconditionerTest, AMGActorPreconditioners);

TYPED_TEST(
    AMGActorPreconditionerTest,
    CompensatesMissingInteractionEntriesAndUpdatesLikeConstruction) {
  // The actor couples nodes 0 and 1 to node 2. The interaction couples nodes 0 and 1, outside the
  // actor's pattern, only in the direction (1, 1, 0).
  auto actorDense = RowMatrix<real>::Zero(9, 9);
  for (int i = 0; i < actorDense.Rows(); ++i) {
    actorDense(i, i) = 10_r;
  }
  for (int const i : {0, 3}) {
    actorDense(i, 6) = -1_r;
    actorDense(6, i) = -1_r;
  }
  auto actor = ToBlockSparseMatrix<3>(actorDense, true);

  auto interactionDense = RowMatrix<real>::Zero(9, 9);
  auto expected = actorDense;
  for (int const i : {0, 1}) {
    for (int const j : {0, 1}) {
      interactionDense(i, 3 + j) = -2_r;
      interactionDense(3 + i, j) = -2_r;
      expected(i, j) += 2_r;
      expected(3 + i, 3 + j) += 2_r;
    }
  }
  auto interaction = ToSparseMatrix(interactionDense, true);
  DynamicArray<real> const reference{0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 0_r, 1_r, 0_r};
  DynamicArray<real> displacement(9, 0_r);
  ActorPseudoMatrix<real> pseudoMatrix{
      5,
      AsConstView(actor),
      {{5, 5, interaction, /*symmetricPair*/ std::nullopt}},
      {.reference = MakeConstSpan(reference), .displacement = MakeConstSpan(displacement)}};
  pseudoMatrix.addNearbyAbsToDiagonalParams.maxBlockDistance = 0; // Must have no effect.

  TypeParam preconditioner(pseudoMatrix);
  EXPECT_TRUE(NearEqualMatrices(expected, ToMatrix(preconditioner.Afine), 1e-4_r));

  actor.SetValue(0, 0, 20_r);
  interaction.SetValue(0, 3, -5_r);
  interaction.SetValue(3, 0, -5_r);
  displacement[8] = 0.5_r;
  preconditioner.Update(pseudoMatrix);
  TypeParam const constructed(pseudoMatrix);
  ColumnVector<real> x(9), Px(9), constructedPx(9);
  x.SetRandom(3);
  preconditioner.Solve(x, Px);
  constructed.Solve(x, constructedPx);
  EXPECT_SPAN_EQ(Px.GetConstSpan(), constructedPx.GetConstSpan());
}

TEST(ActorPreconditionerTest, IC0CompensatesMissingInteractionEntries) {
  // A stiff spring couples nodes 0, 2 and 3. Only its entries between nodes 0 and 3 are outside the
  // actor's pattern, and near enough to be compensated. Another spring couples nodes 1 and 5, which
  // are too far apart.
  auto rng = RandomGenerator(5);
  auto const actor = ToBlockSparseMatrix<4>(
      CreateBlockBandedMatrix<real, 4>(
          /*numBlockRows*/ 8, /*bandwidth*/ 2, rng, /*enforceDiagonallyDominant*/ true),
      /*pruneZeros*/ true);
  auto springs = RowMatrix<real>::Zero(2, actor.Cols());
  springs(0, 0) = 1_r;
  springs(0, 8) = -0.5_r;
  springs(0, 15) = -0.5_r;
  springs(1, 4) = 1_r;
  springs(1, 20) = -1_r;
  RowMatrix<real> const springMatrix = (1e3_r * springs.Transpose()) * springs;
  auto interaction = ToSparseMatrix(springMatrix, /*pruneZeros*/ true);

  AddNearbyAbsToDiagonalParams<real> const params{
      .maxBlockDistance = 3, .dofScales = {1_r, 1_r, 1_r, 0.5_r}};
  ActorPseudoMatrix<real> const pseudoMatrix{
      .offset = 0,
      .actorMatrix = AsConstView(actor),
      .interactionMatrices = {{0, 0, interaction, /*symmetricPair*/ std::nullopt}},
      .addNearbyAbsToDiagonalParams = params};
  std::unique_ptr<ActorPreconditioner<real>> preconditioner;
  IslandOperators<real> const operators(
      {{0, pseudoMatrix.actorMatrix}},
      pseudoMatrix.interactionMatrices,
      {{.offset = 0,
        .preconditioner = preconditioner,
        .type = PreconditionerType::IC0,
        .nodePositions = {},
        .addNearbyAbsToDiagonalParams = params}});

  // Create the preconditioner, then update it.
  for (int i = 0; i < 2; ++i) {
    auto expected = ToMatrix(ToBlockSparseMatrix<4, MissingSparsityPolicy::Discard>(pseudoMatrix));
    EXPECT_FALSE(krylov::details::IsPositiveDefinite(expected));

    (void)operators.MakePerActorPreconditionerEntries();
    auto const compensated = ToMatrix(dynamic_cast<IC0ActorPrec<real> const&>(*preconditioner).A);
    EXPECT_TRUE(krylov::details::IsPositiveDefinite(compensated));
    expected(0, 0) += 2_r * Abs(interaction(0, 15));
    expected(15, 15) += 0.5_r * Abs(interaction(15, 0));
    EXPECT_TRUE(NearEqualMatrices(expected, compensated, 0_r));

    ColumnVector<real> x(actor.Rows()), Px(actor.Rows()), constructedPx(actor.Rows());
    x.SetRandom(3);
    preconditioner->Solve(x, Px);
    IC0ActorPrec<real>(pseudoMatrix).Solve(x, constructedPx);
    EXPECT_SPAN_EQ(constructedPx.GetConstSpan(), Px.GetConstSpan());

    for (real& value : interaction.Values()) {
      value *= 2_r;
    }
  }
}

// The per-actor AMG is krylov::RigidBodyModesAMGPrec on the actor's node positions.
TEST(ActorPreconditionerTest, AMGUsesNodePositions) {
  auto const A = MakeBlockSparseMatrix<real, 3>(3, 4, 5);
  int const n = A.Rows();
  ColumnVector<real> reference(n), displacement(n), x(n), Px(n), Nx(n);
  // Zero reference positions make every level-0 aggregate member-only, exposing a swap.
  reference.SetZero();
  displacement.SetRandom(2);
  x.SetRandom(123);
  ActorPseudoMatrix<real> const actorPM{
      .offset = 0,
      .actorMatrix = AsConstView(A),
      .interactionMatrices = {},
      .nodePositions = {
          .reference = reference.GetConstSpan(), .displacement = displacement.GetConstSpan()}};
  krylov::RigidBodyModesAMGPrec<real>(A, reference.GetConstSpan(), displacement.GetConstSpan())
      .Solve(x, Px);
  auto const N = CreateActorPreconditioner(PreconditionerType::AMG, actorPM);
  EXPECT_EQ(PreconditionerType::AMG, N->GetType());
  N->Solve(x, Nx);
  EXPECT_TRUE(NearEqualMatrices(Px, Nx));
}
