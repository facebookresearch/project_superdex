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
#include <mochi_core/elements/tetrahedral/finite_element.h>
#include <mochi_core/elements/tetrahedral/finite_element_trace.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/rand_utils.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

using namespace mochi;

// Utilities to create finite element discretizations
using LowVolEleT = tetrahedral::Pk3DElement<1, 1>;

using BoundaryEleT = tetrahedral::Pk3DElementTrace<tetrahedral::Pk3DElement<1, 1>, 6>;

// Minimal assembler "shape" type: every discretization in these tests assembles into the parent
// tet's 4 nodes x 3 fields (L2G stride 12), so a single 4-node/3-field shape drives the batched
// assembler. The objective-only op below ignores the displacement, so only kNumDofs/kSpaceDim
// matter.
struct Q1ShapeElement {
  static constexpr int kNumDofs = 4;
  static constexpr int kSpaceDim = 3;
};

constexpr int kBatchSize = kDefaultFemBatchSize;

template <typename ElementT>
std::vector<ElementT> MakeElements(TetrahedralMesh const& mesh) {
  std::vector<ElementT> elements;
  elements.reserve(mesh.GetNumElements());
  for (int i = 0; i < mesh.GetNumElements(); ++i) {
    elements.emplace_back(i, mesh.GetNodeCoordinates(), mesh.GetElementConnectivity());
  }
  return elements;
}

template <typename ElementT, typename BaseElementT>
std::vector<ElementT> MakeBoundaryElements(
    TetrahedralMesh const& mesh,
    Span<BaseElementT const> baseElements) {
  std::vector<ElementT> elements;
  for (int i = 0; i < mesh.GetNumBoundaryFaces(); ++i) {
    auto const& info = mesh.GetBoundaryFaces()[i];
    elements.emplace_back(baseElements[info.element], info.faceNum);
  }
  return elements;
}

// Batched objective-only op integrating the constant 1 over each element (i.e. its measure),
// accumulating per batch lane into the batched energy. Drives the FEM assembler.
template <typename ElementT>
auto MakeOneBatchedObjOp(Span<ElementT const> elements) {
  return [elements](
             NdArray<int, kBatchSize> const& batchElemIndices,
             Span<int const> /*indicesFlat*/,
             fem::BatchElementVector<kBatchSize, Q1ShapeElement> const& /*disp*/,
             BatchDouble<kBatchSize>* outEnergy,
             fem::BatchElementVector<kBatchSize, Q1ShapeElement>* /*outRes*/,
             fem::BatchElementMatrix<kBatchSize, Q1ShapeElement>* /*outDRes*/,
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
static auto ComputeSampleMeshWeights(MeshType const& mesh, std::vector<int> const& activeList) {
  real fullSum = 0_r;
  for (int i = 0; i < mesh.GetNumElements(); ++i) {
    fullSum += mesh.GetElementMeasure(i);
  }

  real activeSum = 0_r;
  for (auto indexIt : activeList) {
    activeSum += mesh.GetElementMeasure(indexIt);
  }

  real const faceReweightFactor = fullSum / activeSum;
  return std::vector<real>(activeList.size(), faceReweightFactor);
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
  NodalBasedStructure volumeNbs(mesh.GetElementConnectivity());

  TaskScheduler scheduler(TaskScheduler::GetNumSupportedLogicalProcessors() - 1);

  auto zerosFull = ColumnVector<real>::Zero(mesh.GetNumNodes() * 3);

  double resultA1 = 0.0;
  double resultA2 = 0.0;
  double resultB1 = 0.0;
  double resultB2 = 0.0;
  AssemblyParams params{.assemObj = true, .assemRes = false, .assemDRes = false};
  {
    auto volLowElems = MakeElements<LowVolEleT>(mesh);
    auto bdTraces = MakeBoundaryElements<BoundaryEleT, LowVolEleT>(mesh, volLowElems);

    // Build boundary-face L2G and NBS
    BoundaryAssemblyData bdData(
        MakeConstSpan(bdTraces), mesh.GetElementConnectivity(), volumeNbs.GetNToN(), 3);

    // Shuffle all boundary face indices to test order-independence and subset filtering
    std::vector<int> allBdFaceIndices(bdTraces.size());
    std::iota(allBdFaceIndices.begin(), allBdFaceIndices.end(), 0);
    auto rng = RandomGenerator(42);
    std::shuffle(allBdFaceIndices.begin(), allBdFaceIndices.end(), rng);
    DynamicArray<bool> isAllBdFaceActive(bdTraces.size(), true);

    AssembleObjResDRes<Q1ShapeElement, 3, kBatchSize>(
        bdData.l2g,
        bdData.nbs,
        MakeOneBatchedObjOp<BoundaryEleT>(bdTraces),
        zerosFull,
        AssemblyResults<real>{.outObj = &resultA1, .outRes = {}, .outDRes = {}, .params = params},
        AssemblyActiveSubset{allBdFaceIndices, isAllBdFaceActive});

    // do it manually now
    for (auto const& trace : bdTraces) {
      resultA2 += Sum(trace.quadWeights);
    }
  }

  {
    auto volLowElems = MakeElements<LowVolEleT>(mesh);
    auto bdTraces = MakeBoundaryElements<BoundaryEleT, LowVolEleT>(mesh, volLowElems);

    std::vector<int> activeTraceIndex{1};

    // Build boundary-face L2G and NBS
    BoundaryAssemblyData bdData(
        MakeConstSpan(bdTraces), mesh.GetElementConnectivity(), volumeNbs.GetNToN(), 3);

    // Active subset: boundary face indices
    DynamicArray<bool> isActiveTrace(bdTraces.size(), false);
    for (int i : activeTraceIndex) {
      isActiveTrace[i] = true;
    }

    auto const& bdMesh = *mesh.GetBoundaryMesh();
    auto const faceW = ComputeSampleMeshWeights(bdMesh, activeTraceIndex);
    bdTraces[activeTraceIndex[0]].quadWeights *= faceW[0];

    AssembleObjResDRes<Q1ShapeElement, 3, kBatchSize>(
        bdData.l2g,
        bdData.nbs,
        MakeOneBatchedObjOp<BoundaryEleT>(bdTraces),
        zerosFull,
        AssemblyResults<real>{.outObj = &resultB1, .outRes = {}, .outDRes = {}, .params = params},
        AssemblyActiveSubset{activeTraceIndex, isActiveTrace});

    resultB2 = Sum(bdTraces[activeTraceIndex[0]].quadWeights);
  }

  EXPECT_NEAR(resultA1, resultA2, 1E-4_r);
  EXPECT_NEAR(resultB1, resultB2, 1E-4_r);
  EXPECT_NEAR(resultA1, resultB1, 1E-4_r);
}
