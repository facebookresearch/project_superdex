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

#include <mochi_core/element_operations/element_assembler.h>
#include <mochi_core/elements/triangular/finite_element.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/rand_utils.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <random>

using namespace mochi;

using BoundaryEleT = triangular::Pk2DElement<1, 6>;

constexpr int kBatchSize = kDefaultFemBatchSize;

// Batched objective-only op integrating the constant 1 over each element (i.e. its measure),
// accumulating per batch lane into the batched energy. Drives the FEM assembler.
static auto MakeOneBatchedObjOp(Span<BoundaryEleT const> elements) {
  return [elements](
             NdArray<int, kBatchSize> const& batchElemIndices,
             Span<int const> /*indicesFlat*/,
             fem::BatchElementVector<kBatchSize, BoundaryEleT> const& /*disp*/,
             BatchDouble<kBatchSize>* outEnergy,
             fem::BatchElementVector<kBatchSize, BoundaryEleT>* /*outRes*/,
             fem::BatchElementMatrix<kBatchSize, BoundaryEleT>* /*outDRes*/,
             bool /*projectPsd*/) -> bool {
    if (outEnergy == nullptr) {
      return false;
    }
    for (int b = 0; b < kBatchSize; ++b) {
      auto const measure = static_cast<double>(Sum(elements[batchElemIndices[b]].quadWeights));
      *outEnergy = Set(*outEnergy, b, (*outEnergy)[b] + measure);
    }
    return true;
  };
}

template <typename MeshType>
static auto ComputeSampleMeshWeights(MeshType const& mesh, DynamicArray<int> const& activeList) {
  real fullSum = 0_r;
  for (int i = 0; i < mesh.GetNumElements(); ++i) {
    fullSum += mesh.GetElementMeasure(i);
  }

  real activeSum = 0_r;
  for (auto indexIt : activeList) {
    activeSum += mesh.GetElementMeasure(indexIt);
  }

  real const faceReweightFactor = fullSum / activeSum;
  return DynamicArray<real>(activeList.size(), faceReweightFactor);
}

TEST(HyperReduction, SubsamplingWeightConsistencyCube) {
  // A solid cube with one corner at (0,0,0)
  //
  //         2 ------- 3
  //       / |       / |
  //      /  |      /  |
  //     6 ------- 7   |
  //     |   0 ----|-- 1
  //     |  /      |  /
  //     | /       | /
  //     4 ------- 5

  real scaleX = 0.5_r;
  real scaleY = 1.0_r;
  real scaleZ = 2.5_r;
  Real3 scale = Real3{scaleX, scaleY, scaleZ};
  TetrahedralMesh mesh = test::CreateMinimalTetMeshUnitCube(scale);
  auto const& bdMesh = *mesh.GetBoundaryMesh();
  NodalBasedStructure const nbs(bdMesh.GetElementConnectivity());
  Local2GlobalMap l2g;
  l2g.InitializeFromMesh(&bdMesh, 3);

  TaskScheduler scheduler(TaskScheduler::GetNumSupportedLogicalProcessors() - 1);

  auto zerosFull = ColumnVector<real>::Zero(mesh.GetNumNodes() * 3);

  double resultA1 = 0.0;
  double resultA2 = 0.0;
  double resultB1 = 0.0;
  double resultB2 = 0.0;
  AssemblyParams params{.assemObj = true, .assemRes = false, .assemDRes = false};
  {
    auto bdFaces = BoundaryEleT::CreateElements(bdMesh);

    // Shuffle all boundary face indices to test order-independence and subset filtering
    DynamicArray<int> allBdFaceIndices(bdFaces.size());
    std::iota(allBdFaceIndices.begin(), allBdFaceIndices.end(), 0);
    auto rng = RandomGenerator(42);
    std::shuffle(allBdFaceIndices.begin(), allBdFaceIndices.end(), rng);
    DynamicArray<bool> isAllBdFaceActive(bdFaces.size(), true);

    AssembleObjResDRes<BoundaryEleT, 3, kBatchSize>(
        l2g,
        nbs,
        MakeOneBatchedObjOp(bdFaces),
        zerosFull,
        AssemblyResults<real>{.outObj = &resultA1, .outRes = {}, .outDRes = {}, .params = params},
        AssemblyActiveSubset{allBdFaceIndices, isAllBdFaceActive});

    // do it manually now
    for (auto const& face : bdFaces) {
      resultA2 += Sum(face.quadWeights);
    }
  }

  {
    auto bdFaces = BoundaryEleT::CreateElements(bdMesh);

    DynamicArray<int> activeFaceIndex{1};

    // Active subset: boundary face indices
    DynamicArray<bool> isActiveFace(bdFaces.size(), false);
    for (int i : activeFaceIndex) {
      isActiveFace[i] = true;
    }

    auto const faceW = ComputeSampleMeshWeights(bdMesh, activeFaceIndex);
    bdFaces[activeFaceIndex[0]].quadWeights *= faceW[0];

    AssembleObjResDRes<BoundaryEleT, 3, kBatchSize>(
        l2g,
        nbs,
        MakeOneBatchedObjOp(bdFaces),
        zerosFull,
        AssemblyResults<real>{.outObj = &resultB1, .outRes = {}, .outDRes = {}, .params = params},
        AssemblyActiveSubset{activeFaceIndex, isActiveFace});

    resultB2 = Sum(bdFaces[activeFaceIndex[0]].quadWeights);
  }

  EXPECT_NEAR(resultA1, resultA2, 1E-4_r);
  EXPECT_NEAR(resultB1, resultB2, 1E-4_r);
  EXPECT_NEAR(resultA1, resultB1, 1E-4_r);
}
