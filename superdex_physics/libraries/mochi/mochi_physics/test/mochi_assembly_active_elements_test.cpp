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
#include <mochi_core/element_operations/fem_gravity.h>
#include <mochi_core/element_operations/fem_stress.h>
#include <mochi_core/element_operations/fem_traction.h>
#include <mochi_core/elements/tetrahedral/finite_element.h>
#include <mochi_core/elements/triangular/finite_element.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/materials/batched_materials.h>
#include <mochi_core/materials/material_params.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/local_to_global_map.h>
#include <mochi_core/utils/rand_utils.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/src/mochi_discretization_components.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

using namespace mochi;

// The mesh assets used by these tests are not shipped externally.
#if MOCHI_USE_HDF5 && MOCHI_INTERNAL
#define MOCHI_HDF5_AND_INTERNAL 1
#else
#define MOCHI_HDF5_AND_INTERNAL 0
#endif

namespace {

constexpr int kNumFields = 3;
constexpr int kBatchSize = kDefaultFemBatchSize;
constexpr real kEnergyResTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-10_r : 1.5e-5_r;
constexpr real kDResTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-10_r : 1e-3_r;
using VolumeElementLow = tetrahedral::Pk3DElement<1, 1>;
using VolumeElementHigh = tetrahedral::Pk3DElement<1, 4>;
using FaceElement = triangular::Pk2DElement<1, 3>;

TetrahedralMesh LoadMeshFromAsset(std::string const& meshFilePath) {
  // Create a MochiPhysics instance just so it can load the mesh for us.
  Context* mochiContext = mochi::CreateContext(0);
  auto duckPath = test::GetAssetPath(meshFilePath);
  auto shape = mochiContext->LoadShapeFromFile(duckPath, ErrorAssert{});
  auto const& mesh = mochiContext->GetShapeMesh(shape, ErrorAssert{});
  auto coordinates = Unflatten<Real3 const>(mesh.coordinates);
  auto connectivity = Unflatten<Int4 const>(mesh.connectivity);
  TetrahedralMesh tetMesh(coordinates, connectivity);
  mochi::DestroyContext(mochiContext);
  return tetMesh;
}

auto CreateFemDiscretizations(TetrahedralMesh const& tetMesh) {
  int const numElements = tetMesh.GetNumElements();
  DynamicArray<VolumeElementLow> femLowVolDisc;
  DynamicArray<VolumeElementHigh> femHighVolDisc;
  femLowVolDisc.reserve(numElements);
  femHighVolDisc.reserve(numElements);
  for (int i = 0; i < numElements; ++i) {
    femLowVolDisc.emplace_back(i, tetMesh.GetNodeCoordinates(), tetMesh.GetElementConnectivity());
    femHighVolDisc.emplace_back(i, tetMesh.GetNodeCoordinates(), tetMesh.GetElementConnectivity());
  }

  return std::make_tuple(femLowVolDisc, femHighVolDisc);
}

struct SpecificElements {
  DynamicArray<int> activeBdFaceIndices;
  DynamicArray<int> selectedVolumeElements;
};

struct StepSizes {
  int bdSampleStepSize = {};
  int innSampleStepSize = {};
};

struct Toggles {
  bool doGravity = true;
  bool doStress = true;
  bool doTraction = true;
};

constexpr Toggles kOnlyVolumeWork =
    Toggles{.doGravity = true, .doStress = true, .doTraction = false};
constexpr Toggles kOnlySurfaceWork =
    Toggles{.doGravity = false, .doStress = false, .doTraction = true};

DynamicArray<Toggles> CreateAllTogglesPermutations() {
  DynamicArray<Toggles> result;
  for (auto gravityB : {true, false}) {
    for (auto stressB : {true, false}) {
      for (auto tractionB : {true, false}) {
        result.emplace_back(
            Toggles{.doGravity = gravityB, .doStress = stressB, .doTraction = tractionB});
      }
    }
  }
  return result;
}

template <typename T>
void RemoveDuplicates(DynamicArray<T>& v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  auto rng = RandomGenerator(42);
  std::shuffle(v.begin(), v.end(), rng);
}

// Evaluates a batched element op for a single element (all lanes set to elemIndex). This builds an
// independently scattered reference from the same batched kernels that drive the assembler, so the
// comparison validates the assembler's gather / active-subset / scatter and lane independence, with
// kernel physics covered by per-kernel tests.
template <int kDof>
struct ElementEval {
  double energy = 0.0;
  std::array<real, kDof> residual{};
  std::array<real, kDof * kDof> dresidual{};
};

template <class ElementT, class OpT>
ElementEval<ElementT::kNumDofs * ElementT::kSpaceDim> EvalElementViaBatched(
    OpT const& op,
    int elemIndex,
    Span<int const> globalIndices,
    ColumnVector<real> const& sol,
    bool assemDRes = false) {
  constexpr int kDof = ElementT::kNumDofs * ElementT::kSpaceDim;
  using V = BatchReal<kBatchSize>;
  using DispT = fem::BatchElementVector<kBatchSize, ElementT>;
  using DResT = fem::BatchElementMatrix<kBatchSize, ElementT>;
  NdArray<int, kBatchSize> idx;
  for (int b = 0; b < kBatchSize; ++b) {
    idx[b] = elemIndex;
  }
  BatchDouble<kBatchSize> energy{};
  DispT res{};
  DResT dres{};
  bool const hasOutput = [&]() {
    if constexpr (std::is_invocable_v<
                      OpT const&,
                      NdArray<int, kBatchSize> const&,
                      Span<int const>,
                      DispT const&,
                      BatchDouble<kBatchSize>*,
                      DispT*,
                      DResT*,
                      bool>) {
      DispT disp{};
      for (int k = 0; k < kDof; ++k) {
        disp[k] = V{sol[globalIndices[k]]};
      }
      return op(idx, Span<int const>{}, disp, &energy, &res, assemDRes ? &dres : nullptr, false);
    } else {
      return op(idx, Span<int const>{}, &energy, &res, assemDRes ? &dres : nullptr, false);
    }
  }();
  EXPECT_TRUE(hasOutput);

  ElementEval<kDof> out;
  out.energy = energy[0];
  for (int k = 0; k < kDof; ++k) {
    out.residual[k] = res[k][0];
  }
  if (assemDRes) {
    for (int k = 0; k < kDof * kDof; ++k) {
      out.dresidual[k] = dres[k][0];
    }
  }
  return out;
}

} // namespace

void TestImpl(
    Toggles toggles,
    int numThreads,
    std::string const& meshFilePath,
    std::optional<SpecificElements> specificIds = {},
    std::optional<StepSizes> stepSz = {}) {
  MOCHI_ASSERT(specificIds || stepSz);

  int const numWorkerThreads = numThreads - 1;

  bool const doGravity = toggles.doGravity;
  bool const doStress = toggles.doStress;
  bool const doTraction = toggles.doTraction;
  constexpr bool kAssemObj = true;
  constexpr bool kAssemRes = true;
  bool const assemVolumeDRes = doStress;

  auto tetMesh = LoadMeshFromAsset(meshFilePath);

  // Create the material object
  auto generator = RandomGenerator(42);
  real E = RandomUniformValue(generator, 10_r, 10000_r);
  real nu = RandomUniformValue(generator, 0.1_r, 0.4_r);
  NeoHookeanMaterialParams materialParams;
  materialParams.youngsModulus = E;
  materialParams.poissonRatio = nu;

  auto [femLowVolDisc, femHighVolDisc] = CreateFemDiscretizations(tetMesh);

  auto const& boundaryMesh = *tetMesh.GetBoundaryMesh();
  auto const faces = FaceElement::CreateElements(boundaryMesh);
  auto const normals = boundaryMesh.GetElementNormals();

  NodalBasedStructure nbs(tetMesh.GetElementConnectivity());

  Local2GlobalMap l2gTetra;
  tetrahedral::BarycentricBasisTetrahedra<1> basis;
  l2gTetra.InitializeFromMeshAndBasis(&tetMesh, basis, kNumFields);

  // SNLE data
  int numGlobalDofs = l2gTetra.GetGlobalRange().Size();
  ColumnVector<real> sol(numGlobalDofs);
  sol.SetRandom(111, -0.02_r, 0.02_r);

  auto dres = BlockSparseMatrix<real, kNumFields>(numGlobalDofs / kNumFields, nbs.GetNToN());
  MOCHI_ASSERT(dres.Rows() == sol.Rows());

  // Physics parameters shared by the batched element operations below.
  Real3 const gravityVec = {0_r, -9.8_r, 0_r}; // any value will do
  constexpr real kDensity = 1000_r; // any value will do

  // Batched element operations, used to drive the FEM assembler. Both volume terms assemble into
  // the parent tet's 4 nodes, so the low-order element drives the assembler; the boundary traction
  // assembles into the 3 nodes of each boundary face.
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  fem::BatchElementVector<kBatchSize, VolumeElementLow> const stageStartDispl{};
  auto const lowElems = MakeConstSpan(femLowVolDisc);
  auto const highElems = MakeConstSpan(femHighVolDisc);
  auto const faceElems = MakeConstSpan(faces);

  auto const lame = materials::BuildBatchParams<kBatchSize>(materialParams);
  auto batchedConstitutive =
      [&](auto const&, auto const& F, auto* energy, auto* pk1, auto* tangent, bool psd) {
        materials::BatchedSmithNeoHookeanConstitutiveResponse<kBatchSize>(
            lame, F, energy, pk1, tangent, psd);
      };

  auto volumeOp = [&](NdArray<int, kBatchSize> const& batchElemIndices,
                      Span<int const> /*indicesFlat*/,
                      fem::BatchElementVector<kBatchSize, VolumeElementLow> const& batchDispl,
                      Vd* outEnergy,
                      fem::BatchElementVector<kBatchSize, VolumeElementLow>* outRes,
                      fem::BatchElementMatrix<kBatchSize, VolumeElementLow>* outDRes,
                      bool projectPsd) -> bool {
    bool out = false;
    if (doGravity) {
      out |= fem::GravityWork<kBatchSize>(
          batchElemIndices,
          lowElems,
          batchDispl,
          stageStartDispl,
          outEnergy,
          outRes,
          gravityVec,
          kDensity);
    }
    if (doStress) {
      out |= fem::StressWork<kBatchSize>(
          batchElemIndices,
          highElems,
          batchDispl,
          outEnergy,
          outRes,
          outDRes,
          projectPsd,
          batchedConstitutive);
    }
    return out;
  };

  auto tractionOp = [&](NdArray<int, kBatchSize> const& batchElemIndices,
                        Span<int const> /*indicesFlat*/,
                        Vd* outEnergy,
                        fem::BatchElementVector<kBatchSize, FaceElement>* outRes,
                        fem::BatchElementMatrix<kBatchSize, FaceElement>* outDRes,
                        bool /*projectPsd*/) -> bool {
    // Deterministic force/tangent. This test validates active-subset scatter, not traction physics.
    auto batchedTraction = [normals](
                               NdArray<int, kBatchSize> const& eleIndices,
                               int q,
                               Vd* cbEnergy,
                               BatchReal3<kBatchSize>* cbForce,
                               BatchReal3x3<kBatchSize>* cbDForce,
                               NdArray<bool, kBatchSize>& hasForce) {
      real const scale = static_cast<real>(q + 1); // Tells the nodes of a face apart.
      double energy[Vd::kSize]{};
      real sx[V::kSize]{};
      real sy[V::kSize]{};
      real sz[V::kSize]{};
      for (int b = 0; b < isize(eleIndices); ++b) {
        hasForce[b] = true;
        auto const& normal = normals[eleIndices[b]];
        energy[b] = static_cast<double>(eleIndices[b]) + static_cast<double>(q) * 0.25;
        sx[b] = scale * normal[0];
        sy[b] = scale * normal[1];
        sz[b] = scale * normal[2];
      }
      if (cbEnergy) {
        *cbEnergy = Load<Vd>(energy);
      }
      if (cbForce) {
        (*cbForce)[0] = Load<V>(sx);
        (*cbForce)[1] = Load<V>(sy);
        (*cbForce)[2] = Load<V>(sz);
      }
      if (cbDForce) {
        V const zero{0_r};
        V const stiffness{0.25_r * scale};
        (*cbDForce)[0] = {stiffness, stiffness, zero}; // Not symmetric.
        (*cbDForce)[1] = {zero, stiffness, zero};
        (*cbDForce)[2] = {zero, zero, stiffness};
      }
    };
    return fem::TractionWork<kBatchSize, FaceElement, kNumFields>(
        batchElemIndices, faceElems, outEnergy, outRes, outDRes, batchedTraction);
  };

  // Create a task scheduler and bind it to this thread
  TaskScheduler scheduler(numWorkerThreads);

  // ************************************************************************
  //
  // figure out active elements
  //
  // ************************************************************************

  DynamicArray<int> activeBdFaceIndices;
  DynamicArray<int> activeVolumeElements;
  if (specificIds) {
    activeBdFaceIndices = specificIds.value().activeBdFaceIndices;
    activeVolumeElements = specificIds.value().selectedVolumeElements;

  } else {
    // collect the subset of boundary faces
    int const stepSizeForBoundaryFacesSelection = stepSz.value().bdSampleStepSize;
    int const numBdFaces = tetMesh.GetNumBoundaryFaces();
    for (int i = 0; i < numBdFaces; i += stepSizeForBoundaryFacesSelection) {
      activeBdFaceIndices.emplace_back(i);
    }

    // collect the subset of tet vol elements
    int const stepSizeForInteriorElementsSelection = stepSz.value().innSampleStepSize;
    int const numElements = tetMesh.GetNumElements();
    for (int i = 0; i < numElements; i += stepSizeForInteriorElementsSelection) {
      activeVolumeElements.emplace_back(i);
    }
  }
  RemoveDuplicates(activeBdFaceIndices);
  RemoveDuplicates(activeVolumeElements);

  // check the inputs are admissible for the given discretization
  auto maxBdIndex = std::ranges::max_element(activeBdFaceIndices);
  if (maxBdIndex != activeBdFaceIndices.end()) {
    MOCHI_ASSERT(*maxBdIndex < tetMesh.GetNumBoundaryFaces());
  }
  auto maxInnIndex = std::ranges::max_element(activeVolumeElements);
  if (maxInnIndex != activeVolumeElements.end()) {
    MOCHI_ASSERT(*maxInnIndex < tetMesh.GetNumElements());
  }

  int const numTotalElements = tetMesh.GetNumElements();
  DynamicArray<bool> isActiveVolElement;
  if (!activeVolumeElements.empty()) {
    isActiveVolElement.resize(numTotalElements, false);
    for (int e : activeVolumeElements) {
      isActiveVolElement[e] = true;
    }
  }

  // Build boundary-face L2G, NBS, and active bitmap for traction assembly
  Local2GlobalMap l2gFaces;
  l2gFaces.InitializeFromMesh(&boundaryMesh, kNumFields);
  NodalBasedStructure const nbsFaces(
      GraphFromRangeOfRanges<int, int>(boundaryMesh.GetElementConnectivity()), nbs.GetNToN());

  DynamicArray<bool> isActiveBdFace(faces.size(), false);
  for (int i : activeBdFaceIndices) {
    isActiveBdFace[i] = true;
  }

  if (doGravity || doStress) {
    auto assembledResidualStressGravity = ColumnVector<real>::Zero(numGlobalDofs);
    double assembledEnergyStressGravity = 0.0;
    AssemblyParams params{
        .assemObj = kAssemObj,
        .assemRes = kAssemRes,
        .assemDRes = assemVolumeDRes,
        .psdDRes = false};
    AssembleObjResDRes<VolumeElementLow, kNumFields, kBatchSize>(
        l2gTetra,
        nbs,
        volumeOp,
        sol,
        AssemblyResults<real>{
            .outObj = &assembledEnergyStressGravity,
            .outRes = AsView(assembledResidualStressGravity),
            .outDRes = AsView(dres),
            .params = params},
        AssemblyActiveSubset{activeVolumeElements, isActiveVolElement});

    // Compare against a hand-scattered reference for exactly the active volume subset.
    auto refResidualStressGravity = ColumnVector<real>::Zero(numGlobalDofs);
    auto refDResStressGravity = Matrix<real>::Zero(numGlobalDofs, numGlobalDofs);
    double refEnergyStressGravity = 0.0;
    constexpr int kVolumeDof = VolumeElementLow::kNumDofs * kNumFields;
    for (int e : activeVolumeElements) {
      auto globalIndices = l2gTetra.GetGlobalIndices(e);
      auto const elementEval =
          EvalElementViaBatched<VolumeElementLow>(volumeOp, e, globalIndices, sol, assemVolumeDRes);
      refEnergyStressGravity += elementEval.energy;
      for (int d = 0; d < isize(globalIndices); ++d) {
        refResidualStressGravity[globalIndices[d]] += elementEval.residual[d];
      }
      if (assemVolumeDRes) {
        for (int i = 0; i < isize(globalIndices); ++i) {
          for (int j = 0; j < isize(globalIndices); ++j) {
            refDResStressGravity(globalIndices[i], globalIndices[j]) +=
                elementEval.dresidual[i * kVolumeDof + j];
          }
        }
      }
    }

    EXPECT_NEAR(
        refEnergyStressGravity, assembledEnergyStressGravity, static_cast<double>(kEnergyResTol));
    EXPECT_TRUE(
        test::NearEqualMatrices(
            refResidualStressGravity, assembledResidualStressGravity, kEnergyResTol));
    if (assemVolumeDRes) {
      EXPECT_TRUE(test::NearEqualMatrices(refDResStressGravity, dres, kDResTol));
    }
  }

  if (doTraction) {
    auto assembledResidualTraction = ColumnVector<real>::Zero(numGlobalDofs);
    double assembledEnergyTraction = 0.0;
    dres.SetZero();
    AssemblyParams params{
        .assemObj = kAssemObj, .assemRes = kAssemRes, .assemDRes = true, .psdDRes = false};
    AssembleObjResDRes<FaceElement, kNumFields, kBatchSize>(
        l2gFaces,
        nbsFaces,
        tractionOp,
        AssemblyResults<real>{
            .outObj = &assembledEnergyTraction,
            .outRes = AsView(assembledResidualTraction),
            .outDRes = AsView(dres),
            .params = params},
        AssemblyActiveSubset{activeBdFaceIndices, isActiveBdFace});

    // Compare against a hand-scattered reference for exactly the active boundary-face subset.
    auto refResidualTraction = ColumnVector<real>::Zero(numGlobalDofs);
    auto refDResTraction = Matrix<real>::Zero(numGlobalDofs, numGlobalDofs);
    double refEnergyTraction = 0.0;
    constexpr int kTractionDof = FaceElement::kNumDofs * kNumFields;
    for (int faceIndex : activeBdFaceIndices) {
      // Take the DoFs from the parent tetrahedron, independently of the boundary mesh.
      auto const& [element, faceNum] = tetMesh.GetBoundaryFaces()[faceIndex];
      NdArray<int, kTractionDof> globalIndices;
      for (int d = 0; d < kTractionDof; ++d) {
        int const localNode = TetFaces::kIndices[faceNum][d / kNumFields];
        int const node = tetMesh.GetElementConnectivity()[element][localNode];
        globalIndices[d] = kNumFields * node + d % kNumFields;
      }

      auto const elementEval = EvalElementViaBatched<FaceElement>(
          tractionOp, faceIndex, MakeConstSpan(globalIndices), sol, true);
      refEnergyTraction += elementEval.energy;
      for (int d = 0; d < isize(globalIndices); ++d) {
        refResidualTraction[globalIndices[d]] += elementEval.residual[d];
      }
      for (int i = 0; i < isize(globalIndices); ++i) {
        for (int j = 0; j < isize(globalIndices); ++j) {
          refDResTraction(globalIndices[i], globalIndices[j]) +=
              elementEval.dresidual[i * kTractionDof + j];
        }
      }
    }

    EXPECT_NEAR(refEnergyTraction, assembledEnergyTraction, static_cast<double>(kEnergyResTol));
    EXPECT_TRUE(
        test::NearEqualMatrices(refResidualTraction, assembledResidualTraction, kEnergyResTol));
    // In float, the entries of this dresidual are about as small as kDResTol, so use a tighter one.
    EXPECT_TRUE(test::NearEqualMatrices(refDResTraction, dres, kEnergyResTol));

    // The projected assembly matches the projection of the reference.
    constexpr int kReducedDofs = 5;
    RowMatrix<real> J(numGlobalDofs, kReducedDofs);
    J.SetRandom(42, -1_r, 1_r);
    ColumnVector<real> const refProjectedResidual = J.Transpose() * refResidualTraction;
    Matrix<real> const refDResJ = refDResTraction * J;
    Matrix<real> const refProjectedDRes = J.Transpose() * refDResJ;
    for (bool const assemDRes : {true, false}) {
      params.assemDRes = assemDRes;
      double projectedEnergy = 0.0;
      auto projectedResidual = ColumnVector<real>::Zero(kReducedDofs);

      // The assembly adds to the dresidual, which keeps its contents when it isn't assembled.
      Matrix<real> projectedDRes = Matrix<real>::Ones(kReducedDofs, kReducedDofs);
      Matrix<real> expectedDRes = projectedDRes;
      if (assemDRes) {
        expectedDRes += refProjectedDRes;
      }

      AssembleAndProjectObjResDRes<FaceElement, kNumFields, kBatchSize>(
          l2gFaces,
          tractionOp,
          AssemblyActiveSubset{activeBdFaceIndices, isActiveBdFace},
          AsConstView(J),
          projectedEnergy,
          AsView(projectedResidual),
          AsView(projectedDRes),
          params);
      EXPECT_NEAR(refEnergyTraction, projectedEnergy, static_cast<double>(kEnergyResTol));
      EXPECT_TRUE(test::NearEqualMatrices(refProjectedResidual, projectedResidual, kEnergyResTol));
      EXPECT_TRUE(test::NearEqualMatrices(expectedDRes, projectedDRes, kEnergyResTol));
    }
  }
}

//===================================================================
//===================================================================
//
// tests
//
//===================================================================
//===================================================================

TEST_IF(MOCHI_HDF5_AND_INTERNAL, AssemblerWithActiveElements, TestActiveElements0) {
  std::string const meshFilePath = "duck/duck_359.mochi.h5";

  /*no elements, because we want only volume work here*/
  DynamicArray<int> activeBdFaceIndices;

  // the inner active elements indices are based on the tetrahedra indexing
  DynamicArray<int> activeVolumeElements{5, 122, 943};

  int const numThreads = 1;
  TestImpl(
      kOnlyVolumeWork,
      numThreads,
      meshFilePath,
      SpecificElements{
          .activeBdFaceIndices = activeBdFaceIndices,
          .selectedVolumeElements = activeVolumeElements});
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, AssemblerWithActiveElements, TestActiveElements1) {
  std::string const meshFilePath = "duck/duck_359.mochi.h5";

  // the boundary active elements indices are based on the boundary face indexing
  DynamicArray<int> activeBdFaceIndices{0, 255, 576};

  /*no volume elements, because we want only traction here*/
  DynamicArray<int> activeVolumeElements = {};

  int const numThreads = 1;
  TestImpl(
      kOnlySurfaceWork,
      numThreads,
      meshFilePath,
      SpecificElements{
          .activeBdFaceIndices = activeBdFaceIndices,
          .selectedVolumeElements = activeVolumeElements});
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, AssemblerWithActiveElements, TestActiveElements2) {
  std::string const meshFilePath = "duck/duck_359.mochi.h5";

  // the boundary active elements indices are based on the boundary face indexing
  DynamicArray<int> activeBdFaceIndices{0, 255, 576};

  // the inner active elements indices are based on the tetrahedra indexing
  DynamicArray<int> activeVolumeElements{5, 122, 943};

  int const numThreads = 1;
  for (auto const& t : CreateAllTogglesPermutations()) {
    TestImpl(
        t,
        numThreads,
        meshFilePath,
        SpecificElements{
            .activeBdFaceIndices = activeBdFaceIndices,
            .selectedVolumeElements = activeVolumeElements});
  }
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, AssemblerWithActiveElements, TestActiveElements3) {
  std::string const meshFilePath = "duck/duck_359.mochi.h5";

  for (int numThreads : {1, 2, 3, 5}) {
    for (auto const& t : CreateAllTogglesPermutations()) {
      TestImpl(
          t,
          numThreads,
          meshFilePath,
          {},
          StepSizes{.bdSampleStepSize = 4, .innSampleStepSize = 7});
    }
  }
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, AssemblerWithActiveElements, TestActiveElements4) {
  std::string const meshFilePath = "duck/duck_359.mochi.h5";
  for (int numThreads : {1, 2, 3}) {
    for (auto const& t : CreateAllTogglesPermutations()) {
      TestImpl(
          t,
          numThreads,
          meshFilePath,
          {},
          StepSizes{.bdSampleStepSize = 14, .innSampleStepSize = 27});
    }
  }
}

TEST_IF(MOCHI_HDF5_AND_INTERNAL, AssemblerWithActiveElements, TestActiveElements5) {
  std::string const meshFilePath = "duck/duck_359.mochi.h5";
  for (int numThreads : {1, 2}) {
    for (auto const& t : CreateAllTogglesPermutations()) {
      TestImpl(
          t,
          numThreads,
          meshFilePath,
          {},
          StepSizes{.bdSampleStepSize = 22, .innSampleStepSize = 57});
    }
  }
}
