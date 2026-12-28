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

#include <mochi_core/element_operations/fem_shell.h>
#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/linear_algebra/matrix_operations.h>
#include <mochi_core/test/batch_helpers.h>
#include <mochi_core/test/batched_work_test_utils.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/rand_utils.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <tuple>
#include <utility>

#if MOCHI_USE_EIGEN
MOCHI_WARNING_PUSH()
MOCHI_WARNING_SUPPRESS_EIGEN()
#include <Eigen/Eigenvalues>
MOCHI_WARNING_POP()
#endif

using namespace mochi;
using namespace mochi::fem;
using namespace mochi::test;

// The batched shell kernel (membrane + bending over a 6-node stencil) is validated against a
// constitutive-agnostic oracle:
//   - residual is the gradient of the energy   (res ≈ ∂E/∂u, central differences)
//   - dresidual is the gradient of the residual (dRes ≈ ∂res/∂u, central differences)
//   - rest state (zero displacement, flat reference) has zero energy
//   - missing (boundary) stencil nodes contribute zero residual/dresidual (mask coverage)
//   - PSD projection yields a symmetric positive-semi-definite dresidual.
// Boundary configs (sentinel nodes) and mixed-lane batches exercise the per-lane masking that is
// the main correctness risk. Finite differences cover the assembly + masking.

static constexpr real kMembraneLambda = 100_r;
static constexpr real kMembraneMu = 50_r;
static constexpr real kBendingAlpha = 0.1_r;
static constexpr real kBendingBeta = 0.05_r;

namespace {
struct ShellStencilConfig {
  NdArray<Real3, kBendingStencilNodes> refPositions;
  NdArray<Real3, kBendingStencilNodes> displacements;
  NdArray<int, kBendingStencilNodes> globalNodeIndices;
};
} // namespace

static ShellStencilConfig MakeInteriorConfig() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0_r, 1_r, 0_r},
       Real3{1_r, 1_r, 0_r},
       Real3{-1_r, 1_r, 0_r},
       Real3{1_r, -1_r, 0_r}},
      {Real3{0.1_r, 0.2_r, 0.3_r},
       Real3{0.4_r, 0.05_r, 0.06_r},
       Real3{0.01_r, -0.02_r, 0.03_r},
       Real3{0.04_r, -0.05_r, 0.06_r},
       Real3{-0.01_r, -0.02_r, -0.03_r},
       Real3{-0.04_r, -0.05_r, -0.06_r}},
      {0, 1, 2, 3, 4, 5}};
}

static ShellStencilConfig PermuteCentralNodes(
    ShellStencilConfig const& cfg,
    std::array<int, kTriangleNodes> const& permutation) {
  ShellStencilConfig permuted{};
  for (int i = 0; i < kTriangleNodes; ++i) {
    int const oldCentralNode = permutation[i];
    permuted.refPositions[i] = cfg.refPositions[oldCentralNode];
    permuted.refPositions[i + kTriangleNodes] = cfg.refPositions[oldCentralNode + kTriangleNodes];
    permuted.displacements[i] = cfg.displacements[oldCentralNode];
    permuted.displacements[i + kTriangleNodes] = cfg.displacements[oldCentralNode + kTriangleNodes];
  }
  permuted.globalNodeIndices = {0, 1, 2, 3, 4, 5};
  return permuted;
}

static ShellStencilConfig MakeEquilateralConfig() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0.5_r, 0_r, kSqrt3Over2},
       Real3{1.5_r, 0_r, kSqrt3Over2},
       Real3{-0.5_r, 0_r, kSqrt3Over2},
       Real3{0.5_r, 0_r, -kSqrt3Over2}},
      {Real3{0.1_r, 0.5_r, 0.1_r},
       Real3{0.2_r, -0.3_r, 0.2_r},
       Real3{-0.1_r, 0.8_r, -0.1_r},
       Real3{0.3_r, 0.2_r, 0.3_r},
       Real3{-0.2_r, -0.1_r, 0.4_r},
       Real3{0.15_r, 0.4_r, -0.2_r}},
      {0, 1, 2, 3, 4, 5}};
}

static ShellStencilConfig MakeBoundaryNode3Missing() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0.5_r, 0_r, kSqrt3Over2},
       Real3{0_r, 0_r, 0_r},
       Real3{-0.5_r, 0_r, kSqrt3Over2},
       Real3{0.5_r, 0_r, -kSqrt3Over2}},
      {Real3{0.2_r, 0.5_r, 0.1_r},
       Real3{0.02_r, -0.3_r, 0.02_r},
       Real3{-0.1_r, 0.08_r, -0.01_r},
       Real3{0_r, 0_r, 0_r},
       Real3{-0.02_r, -0.01_r, 0.04_r},
       Real3{0.015_r, 0.04_r, -0.02_r}},
      {0, 1, 2, kSentinelIndex, 4, 5}};
}

static ShellStencilConfig MakeBoundaryNode4Missing() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0_r, 1_r, 0_r},
       Real3{1_r, 1_r, 0_r},
       Real3{0_r, 0_r, 0_r},
       Real3{1_r, -1_r, 0_r}},
      {Real3{0.1_r, 0.2_r, 0.3_r},
       Real3{0.4_r, 0.05_r, 0.06_r},
       Real3{0.01_r, -0.02_r, 0.03_r},
       Real3{0.04_r, -0.05_r, 0.06_r},
       Real3{0_r, 0_r, 0_r},
       Real3{-0.04_r, -0.05_r, -0.06_r}},
      {0, 1, 2, 3, kSentinelIndex, 5}};
}

static ShellStencilConfig MakeBoundaryNode5Missing() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0.5_r, 0_r, kSqrt3Over2},
       Real3{1.5_r, 0_r, kSqrt3Over2},
       Real3{-0.5_r, 0_r, kSqrt3Over2},
       Real3{0_r, 0_r, 0_r}},
      {Real3{0.1_r, 0.5_r, 0.1_r},
       Real3{0.2_r, -0.3_r, 0.2_r},
       Real3{-0.1_r, 0.8_r, -0.1_r},
       Real3{0.3_r, 0.2_r, 0.3_r},
       Real3{-0.2_r, -0.1_r, 0.4_r},
       Real3{0_r, 0_r, 0_r}},
      {0, 1, 2, 3, 4, kSentinelIndex}};
}

static ShellStencilConfig MakeBoundary34Missing() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0.5_r, 0_r, kSqrt3Over2},
       Real3{0_r, 0_r, 0_r},
       Real3{0_r, 0_r, 0_r},
       Real3{0.5_r, 0_r, -kSqrt3Over2}},
      {Real3{0.2_r, 0.5_r, 0.1_r},
       Real3{0.02_r, -0.3_r, 0.02_r},
       Real3{-0.1_r, 0.08_r, -0.01_r},
       Real3{0_r, 0_r, 0_r},
       Real3{0_r, 0_r, 0_r},
       Real3{0.015_r, 0.04_r, -0.02_r}},
      {0, 1, 2, kSentinelIndex, kSentinelIndex, 5}};
}

static ShellStencilConfig MakeBoundary35Missing() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0.5_r, 0_r, kSqrt3Over2},
       Real3{0_r, 0_r, 0_r},
       Real3{-0.5_r, 0_r, kSqrt3Over2},
       Real3{0_r, 0_r, 0_r}},
      {Real3{0.2_r, 0.5_r, 0.1_r},
       Real3{0.02_r, -0.3_r, 0.02_r},
       Real3{-0.1_r, 0.08_r, -0.01_r},
       Real3{0_r, 0_r, 0_r},
       Real3{-0.02_r, -0.01_r, 0.04_r},
       Real3{0_r, 0_r, 0_r}},
      {0, 1, 2, kSentinelIndex, 4, kSentinelIndex}};
}

static ShellStencilConfig MakeBoundary45Missing() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0.5_r, 0_r, kSqrt3Over2},
       Real3{1.5_r, 0_r, kSqrt3Over2},
       Real3{0_r, 0_r, 0_r},
       Real3{0_r, 0_r, 0_r}},
      {Real3{0.1_r, 0.5_r, 0.1_r},
       Real3{0.2_r, -0.3_r, 0.2_r},
       Real3{-0.1_r, 0.8_r, -0.1_r},
       Real3{0.3_r, 0.2_r, 0.3_r},
       Real3{0_r, 0_r, 0_r},
       Real3{0_r, 0_r, 0_r}},
      {0, 1, 2, 3, kSentinelIndex, kSentinelIndex}};
}

// As in production, the missing nodes move with node 0, so that they lie on two of the hinges.
[[nodiscard]] static ShellStencilConfig MakeBoundaryAllMissing() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0.5_r, 0_r, kSqrt3Over2},
       Real3{0_r, 0_r, 0_r},
       Real3{0_r, 0_r, 0_r},
       Real3{0_r, 0_r, 0_r}},
      {Real3{0.2_r, 0.5_r, 0.1_r},
       Real3{0.02_r, -0.3_r, 0.02_r},
       Real3{-0.1_r, 0.08_r, -0.01_r},
       Real3{0.2_r, 0.5_r, 0.1_r},
       Real3{0.2_r, 0.5_r, 0.1_r},
       Real3{0.2_r, 0.5_r, 0.1_r}},
      {0, 1, 2, kSentinelIndex, kSentinelIndex, kSentinelIndex}};
}

static ShellStencilConfig MakeFlatHelperConfig() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0_r, 1_r, 0_r},
       Real3{1_r, 1_r, 0_r},
       Real3{-1_r, 1_r, 0_r},
       Real3{1_r, -1_r, 0_r}},
      {Real3{1_r, 2_r, 3_r},
       Real3{4_r, 5_r, 6_r},
       Real3{1_r, -2_r, 3_r},
       Real3{4_r, -5_r, 6_r},
       Real3{-1_r, -2_r, -3_r},
       Real3{-4_r, -5_r, -6_r}},
      {0, 1, 2, 3, 4, 5}};
}

static ShellStencilConfig MakeRotatedHelperConfig() {
  real constexpr kInvSqrt2 = 1_r / kSqrt2;
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{kInvSqrt2, kInvSqrt2, 0_r},
       Real3{-kInvSqrt2, kInvSqrt2, 0_r},
       Real3{0_r, 2_r * kInvSqrt2, 0_r},
       Real3{-2_r * kInvSqrt2, 0_r, 0_r},
       Real3{2_r * kInvSqrt2, 0_r, 0_r}},
      {Real3{0.5_r, 0.5_r, 1_r},
       Real3{1_r, -0.5_r, 2_r},
       Real3{-0.5_r, 1_r, 1.5_r},
       Real3{1.5_r, 1_r, 2.5_r},
       Real3{-1_r, 0_r, 0.5_r},
       Real3{2_r, -1_r, 3_r}},
      {0, 1, 2, 3, 4, 5}};
}

static ShellStencilConfig MakeYZHelperConfig() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{0_r, 1_r, 0_r},
       Real3{0_r, 0_r, 1_r},
       Real3{0_r, 1_r, 1_r},
       Real3{0_r, -1_r, 1_r},
       Real3{0_r, 1_r, -1_r}},
      {Real3{2_r, 0.1_r, 0.1_r},
       Real3{-1_r, 0.2_r, -0.1_r},
       Real3{1.5_r, -0.1_r, 0.2_r},
       Real3{-0.5_r, 0.3_r, 0.3_r},
       Real3{0.8_r, -0.2_r, -0.2_r},
       Real3{-1.2_r, 0.15_r, 0.1_r}},
      {0, 1, 2, 3, 4, 5}};
}

static ShellStencilConfig MakeLargeDeformationHelperConfig() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{2_r, 0_r, 0_r},
       Real3{1_r, 2_r, 0_r},
       Real3{3_r, 2_r, 0_r},
       Real3{-1_r, 2_r, 0_r},
       Real3{1_r, -2_r, 0_r}},
      {Real3{5_r, 5_r, 5_r},
       Real3{-3_r, 4_r, 6_r},
       Real3{2_r, -4_r, 3_r},
       Real3{-2_r, -3_r, 4_r},
       Real3{4_r, 2_r, -2_r},
       Real3{-1_r, 3_r, -4_r}},
      {0, 1, 2, 3, 4, 5}};
}

static ShellStencilConfig MakeSmallPerturbationHelperConfig() {
  return {
      {Real3{0_r, 0_r, 0_r},
       Real3{1_r, 0_r, 0_r},
       Real3{0.5_r, 1_r, 0_r},
       Real3{1.5_r, 1_r, 0_r},
       Real3{-0.5_r, 1_r, 0_r},
       Real3{0.5_r, -1_r, 0_r}},
      {Real3{0.001_r, 0.002_r, 0.003_r},
       Real3{0.002_r, -0.001_r, 0.001_r},
       Real3{-0.001_r, 0.001_r, 0.002_r},
       Real3{0.0015_r, 0.0005_r, -0.001_r},
       Real3{-0.0005_r, -0.001_r, 0.001_r},
       Real3{0.001_r, 0.002_r, -0.0015_r}},
      {0, 1, 2, 3, 4, 5}};
}

static std::array<ShellStencilConfig, 6> MakeHelperConfigs() {
  return {
      MakeFlatHelperConfig(),
      MakeEquilateralConfig(),
      MakeRotatedHelperConfig(),
      MakeYZHelperConfig(),
      MakeLargeDeformationHelperConfig(),
      MakeSmallPerturbationHelperConfig()};
}

// Unlike the other configurations, its reference shape is curved.
[[nodiscard]] static ShellStencilConfig MakeCurvedConfig() {
  ShellStencilConfig cfg = MakeInteriorConfig();
  cfg.refPositions[3][2] = 0.3_r;
  cfg.refPositions[4][2] = -0.4_r;
  cfg.refPositions[5][2] = 0.5_r;
  return cfg;
}

[[nodiscard]] static std::array<ShellStencilConfig, 15> MakeShellWorkFdConfigs() {
  return {
      MakeInteriorConfig(),
      MakeCurvedConfig(),
      MakeEquilateralConfig(),
      MakeBoundaryNode3Missing(),
      MakeBoundaryNode4Missing(),
      MakeBoundaryNode5Missing(),
      MakeBoundary34Missing(),
      MakeBoundary35Missing(),
      MakeBoundary45Missing(),
      MakeBoundaryAllMissing(),
      MakeFlatHelperConfig(),
      MakeRotatedHelperConfig(),
      MakeYZHelperConfig(),
      MakeLargeDeformationHelperConfig(),
      MakeSmallPerturbationHelperConfig()};
}

static ShellStencilConfig WithBoundary35(ShellStencilConfig cfg) {
  cfg.globalNodeIndices = {0, 1, 2, kSentinelIndex, 4, kSentinelIndex};
  return cfg;
}

template <int kBS>
using ShellBatchVector = NdArray<BatchReal<kBS>, kBendingStencilDofs>;

template <int kBS>
using ShellBatchMatrix = NdArray<BatchReal<kBS>, kBendingStencilDofs * kBendingStencilDofs>;

namespace {
struct ShellFdOptions {
  bool checkEnergyResidual = true;
  bool checkResidualDResidual = true;
  bool checkPsdProjection = false;
  real dispScale = 1_r;
  real fdStep = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-3_r;
  real membraneLambda = kMembraneLambda;
  real membraneMu = kMembraneMu;
  real bendingAlpha = kBendingAlpha;
  real bendingBeta = kBendingBeta;
  real membraneCollapseBarrierStiffness = 0_r;
  real membraneStrainStiffeningStiffness = 0_r;
  real stiffnessDampingFactor = 0_r;
  real stageStartDispScale = 0_r; // Scale for stage-start displacements (0 = no damping data).
  // Bending plasticity of all lanes, if set, with the post-yield stiffness fraction
  // bendingPostYieldStiffnessFraction, the plastic curvature strain plasticCurvatureStrain and the
  // accumulated plastic curvature strain accumulatedPlasticCurvatureStrain.
  std::optional<real> bendingYieldEnergyDensity;
  real bendingPostYieldStiffnessFraction = 0_r;
  Real3 plasticCurvatureStrain{};
  real accumulatedPlasticCurvatureStrain = 0_r;
  // Membrane plasticity of all lanes, likewise.
  std::optional<real> membraneYieldEnergyDensity;
  real membranePostYieldStiffnessFraction = 0_r;
  Real3 plasticMembraneStrain{};
  real accumulatedPlasticMembraneStrain = 0_r;
};
} // namespace

template <int kBS>
static ShellBatchVector<kBS> BroadcastNodeValues(
    NdArray<Real3, kBendingStencilNodes> const& values) {
  ShellBatchVector<kBS> out{};
  for (int dof = 0; dof < kBendingStencilDofs; ++dof) {
    out[dof] = BatchReal<kBS>{values[dof / kSpaceDim3][dof % kSpaceDim3]};
  }
  return out;
}

template <int kBS>
static BatchShellPlasticity<kBS> BroadcastPlasticity(
    real yieldEnergyDensity,
    real postYieldStiffnessFraction,
    Real3 const& plasticStrain,
    real accumulated = 0_r) {
  BatchShellPlasticity<kBS> out{};
  out.yieldEnergyDensity = yieldEnergyDensity;
  out.postYieldStiffnessFraction = postYieldStiffnessFraction;
  for (int c = 0; c < 3; ++c) {
    out.plasticStrain[c] = BatchReal<kBS>{plasticStrain[c]};
  }
  out.accumulatedPlasticStrain = BatchReal<kBS>{accumulated};
  return out;
}

namespace {
// Runs ShellWork for a batch of (per-lane) configs and a given displacement.
template <int kBS>
struct ShellHarness {
  DynamicArray<Real3> meshNodes;
  NdArray<int, kBendingStencilNodes, kBS> stencilGlobalNodes;
  NdArray<BatchReal<kBS>, kBendingStencilDofs> baseDisp{};
  ShellFdOptions fdOptions;

  explicit ShellHarness(
      std::array<ShellStencilConfig const*, kBS> const& cfgs,
      ShellFdOptions options = {})
      : fdOptions(options) {
    using V = BatchReal<kBS>;
    meshNodes.resize(kBS * kBendingStencilNodes);
    for (int b = 0; b < kBS; ++b) {
      int const offset = b * kBendingStencilNodes;
      for (int n = 0; n < kBendingStencilNodes; ++n) {
        int const idx = cfgs[b]->globalNodeIndices[n];
        if (idx != kSentinelIndex) {
          stencilGlobalNodes[n][b] = idx + offset;
          meshNodes[idx + offset] = cfgs[b]->refPositions[n];
        } else {
          stencilGlobalNodes[n][b] = kSentinelIndex;
        }
      }
    }
    alignas(alignof(V)) real staging[V::kSize]{};
    for (int dof = 0; dof < kBendingStencilDofs; ++dof) {
      for (int b = 0; b < kBS; ++b) {
        staging[b] =
            fdOptions.dispScale * cfgs[b]->displacements[dof / kSpaceDim3][dof % kSpaceDim3];
      }
      baseDisp[dof] = Load<V>(staging);
    }
    // Stage-start displacements for stiffness damping tests.
    if (fdOptions.stiffnessDampingFactor > 0_r) {
      stageStartDisp.emplace();
      for (int dof = 0; dof < kBendingStencilDofs; ++dof) {
        for (int b = 0; b < kBS; ++b) {
          staging[b] = fdOptions.stageStartDispScale *
              cfgs[b]->displacements[dof / kSpaceDim3][dof % kSpaceDim3];
        }
        (*stageStartDisp)[dof] = Load<V>(staging);
      }
    }
    if (fdOptions.bendingYieldEnergyDensity) {
      bendingPlasticity = BroadcastPlasticity<kBS>(
          *fdOptions.bendingYieldEnergyDensity,
          fdOptions.bendingPostYieldStiffnessFraction,
          fdOptions.plasticCurvatureStrain,
          fdOptions.accumulatedPlasticCurvatureStrain);
    }
    if (fdOptions.membraneYieldEnergyDensity) {
      membranePlasticity = BroadcastPlasticity<kBS>(
          *fdOptions.membraneYieldEnergyDensity,
          fdOptions.membranePostYieldStiffnessFraction,
          fdOptions.plasticMembraneStrain,
          fdOptions.accumulatedPlasticMembraneStrain);
    }
  }

  void Run(
      NdArray<BatchReal<kBS>, kBendingStencilDofs> const& disp,
      BatchDouble<kBS>* energy,
      NdArray<BatchReal<kBS>, kBendingStencilDofs>* res,
      NdArray<BatchReal<kBS>, kBendingStencilDofs * kBendingStencilDofs>* dres,
      bool projectPsd) const {
    ShellWork<kBS>(
        stencilGlobalNodes,
        MakeConstSpan(meshNodes),
        disp,
        energy,
        res,
        dres,
        fdOptions.membraneLambda,
        fdOptions.membraneMu,
        fdOptions.bendingAlpha,
        fdOptions.bendingBeta,
        fdOptions.membraneCollapseBarrierStiffness,
        fdOptions.membraneStrainStiffeningStiffness,
        projectPsd,
        fdOptions.stiffnessDampingFactor,
        stageStartDisp ? &*stageStartDisp : nullptr,
        membranePlasticity ? &*membranePlasticity : nullptr,
        bendingPlasticity ? &*bendingPlasticity : nullptr);
  }

  std::optional<NdArray<BatchReal<kBS>, kBendingStencilDofs>> stageStartDisp;
  std::optional<BatchShellPlasticity<kBS>> membranePlasticity;
  std::optional<BatchShellPlasticity<kBS>> bendingPlasticity;
};

template <int kBS>
struct ShellOutputs {
  BatchDouble<kBS> energy{};
  NdArray<BatchReal<kBS>, kBendingStencilDofs> res{};
  NdArray<BatchReal<kBS>, kBendingStencilDofs * kBendingStencilDofs> dres{};
};
}; // namespace

template <int kBS>
static ShellOutputs<kBS>
RunShell(ShellHarness<kBS> const& h, OutputConfig cfg, bool projectPsd = false) {
  ShellOutputs<kBS> out;
  h.Run(
      h.baseDisp,
      cfg.energy ? &out.energy : nullptr,
      cfg.residual ? &out.res : nullptr,
      cfg.dresidual ? &out.dres : nullptr,
      projectPsd);
  return out;
}

template <int kBS>
static void ExpectNear2x2Lanes(
    BatchReal2x2<kBS> const& ref,
    BatchReal2x2<kBS> const& actual,
    real relTol,
    real absTol) {
  for (int b = 0; b < kBS; ++b) {
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        real const r = ref[i][j][b];
        EXPECT_NEAR_TOL(r, actual[i][j][b], Max(absTol, relTol * Abs(r)));
      }
    }
  }
}

// Applies a symmetric tangent in the layout of D2PsiStrainStiffeningSym2x2 to a symmetric tensor.
template <int kBS>
[[nodiscard]] static BatchSymMatrix2x2<kBS> ApplySym2x2Tangent(
    BatchSymMatrix3x3<kBS> const& tangent,
    BatchSymMatrix2x2<kBS> const& x) {
  // The tangent applies to strains with a doubled 01 component.
  return DotMatVec(SymToFull3x3(tangent), BatchReal3<kBS>{x[0], 2_r * x[1], x[2]});
}

template <typename T>
[[nodiscard]] static NdArray<T, 2, 2> ToMatrix(NdArray<T, 3> const& sym) {
  return SymMatrix2x2(sym[0], sym[1], sym[2]);
}

// Principal strains ε₀ ≥ ε₁ of each sign combination, including equal and zero principal strains
// and one near zero on either side of a sign change.
static constexpr Real2 kPositivePartPrincipalStrains[] = {
    {0.3_r, 0.1_r},
    {0.2_r, 0.2_r},
    {0.25_r, 0_r},
    {0.3_r, 1e-4_r},
    {0.3_r, -1e-4_r},
    {0.3_r, -0.2_r},
    {0.2_r, -0.2_r},
    {0.1_r, -0.4_r},
    {1e-4_r, -0.3_r},
    {0_r, -0.25_r},
    {-0.1_r, -0.3_r},
    {-0.2_r, -0.2_r},
    {0_r, 0_r}};
static constexpr int kNumPositivePartCases = isize(kPositivePartPrincipalStrains);

// Square root L of the non-diagonal metric A = L² of MixedStrainWithPrincipalStrains.
static constexpr Matrix2x2r kMixedStrainMetricRoot{Real2{1.2_r, 0.3_r}, Real2{0.3_r, 0.8_r}};

// L⁻¹·(ε₀·r₀⊗r₀ + ε₁·r₁⊗r₁)·L for orthonormal rᵢ at the given angle, which is the mixed form A⁻¹·S
// of the covariant strain S = L·(ε₀·r₀⊗r₀ + ε₁·r₁⊗r₁)·L in the non-diagonal metric A = L². It has
// eigenvalues εᵢ and eigenprojectors L⁻¹·rᵢ⊗rᵢ·L.
static Matrix2x2r MixedStrainWithPrincipalStrains(Real2 const& principal, real angle) {
  Matrix2x2r const& L = kMixedStrainMetricRoot;
  Real2 const r0{Cos(angle), Sin(angle)};
  Real2 const r1{-r0[1], r0[0]};
  return Dot(Invert(L), Dot(principal[0] * Outer(r0, r0) + principal[1] * Outer(r1, r1), L));
}

template <int kBS>
static void VerifyPositivePartHelper() {
  real constexpr kTol = 64_r * std::numeric_limits<real>::epsilon();
  auto const angle = [](int c) { return 0.3_r + 0.7_r * StaticCast<real>(c); };
  auto const positive = [](Real2 const& e) { return Real2{Max(e[0], 0_r), Max(e[1], 0_r)}; };
  auto const decompose = [&](real scaling, int first) {
    std::array<Matrix2x2r, kBS> strains{};
    for (int i = 0; i < kBS; ++i) {
      int const c = (first + i) % kNumPositivePartCases;
      strains[i] =
          MixedStrainWithPrincipalStrains(scaling * kPositivePartPrincipalStrains[c], angle(c));
    }
    return PositivePart<kBS>(LoadBatchMatrix2x2<kBS>(MakeConstSpan(strains)));
  };

  // Each lane holds a different case.
  for (real scaling : {1e-12_r, 1e-6_r, 1_r, 1e6_r, 1e12_r}) {
    for (int first = 0; first < kNumPositivePartCases; first += kBS) {
      auto const part = decompose(scaling, first);
      for (int i = 0; i < kBS; ++i) {
        int const c = (first + i) % kNumPositivePartCases;
        Real2 const e = scaling * kPositivePartPrincipalStrains[c];
        real const tol = kTol * Max(Abs(e[0]), Abs(e[1]));
        EXPECT_NEAR(part.e0[i], e[0], tol);
        EXPECT_NEAR(part.e1[i], e[1], tol);
        EXPECT_NEAR_TOL(
            GetLane(part.epsPlus, i), MixedStrainWithPrincipalStrains(positive(e), angle(c)), tol);

        if (e[0] > 0_r && e[1] < 0_r) {
          real const r = e[0] / (e[0] - e[1]);
          EXPECT_NEAR(part.a[i], r, kTol);
          EXPECT_NEAR(part.b[i], -r * e[1], tol);
          EXPECT_NEAR_TOL(
              GetLane(part.projector, i),
              MixedStrainWithPrincipalStrains({1_r, 0_r}, angle(c)),
              kTol);
        } else {
          // With a zero principal strain, rounding may select either neighboring case, which give
          // the same positive part.
          EXPECT_NEAR(part.a[i], e[1] >= 0_r ? 1_r : 0_r, kTol);
          EXPECT_NEAR(part.b[i], 0_r, tol);
          if (e[0] * e[1] > 0_r) {
            EXPECT_EQ(0_r, Norm(GetLane(part.projector, i)));
          }
        }
      }
    }
  }

  // The outputs stay finite and the weights in range where the determinant is subnormal.
  real const tinyScaling = 0.1_r * Sqrt(std::numeric_limits<real>::min());
  for (int first = 0; first < kNumPositivePartCases; first += kBS) {
    auto const part = decompose(tinyScaling, first);
    for (int i = 0; i < kBS; ++i) {
      EXPECT_TRUE(IsFinite(part.e0[i]) && IsFinite(part.e1[i]));
      EXPECT_TRUE(IsFinite(GetLane(part.epsPlus, i)) && IsFinite(GetLane(part.projector, i)));
      EXPECT_TRUE(part.a[i] >= 0_r && part.a[i] <= 1_r);
      EXPECT_TRUE(part.b[i] >= 0_r && IsFinite(part.b[i]));
    }
  }
}

template <int kBS>
static void VerifyStrainStiffeningHelpers() {
  using V = BatchReal<kBS>;
  using V2x2 = BatchReal2x2<kBS>;
  // Small, because central differences are only first-order accurate across the tangent's kink
  // where an eigenvalue vanishes.
  real constexpr kEps = MOCHI_USE_DOUBLE_PRECISION ? 1e-7_r : 1e-4_r;
  real constexpr kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-5_r : 5e-3_r;
  double constexpr kEnergyRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9 : 1e-4;
  real constexpr kStiffness = 1.7_r;
  // Absolute, in units of the stiffness, because individual components may vanish.
  real constexpr kAbsTol = kTol * kStiffness;
  V const k{kStiffness};

  auto const broadcast = [](Matrix2x2r const& m) {
    std::array<Matrix2x2r, kBS> mats{};
    mats.fill(m);
    return LoadBatchMatrix2x2<kBS>(MakeConstSpan(mats));
  };
  // Covariant strains A·(A⁻¹·S) in the non-diagonal metric of MixedStrainWithPrincipalStrains.
  V2x2 const A = broadcast(Dot(kMixedStrainMetricRoot, kMixedStrainMetricRoot));
  V2x2 const AInv = Invert(A, Det(A));
  auto const strainWithPrincipalStrains = [&](Real2 const& e) {
    return Dot(A, broadcast(MixedStrainWithPrincipalStrains(e, 0.6_r)));
  };
  auto const psi = [&](V2x2 const& strain) {
    return PsiStrainStiffening<kBS>(PositivePart<kBS>(Dot(AInv, strain)), k);
  };
  auto const dpsi = [&](V2x2 const& strain) {
    return DPsiStrainStiffening<kBS>(PositivePart<kBS>(Dot(AInv, strain)), AInv, k);
  };
  auto const d2psi = [&](V2x2 const& strain) {
    return D2PsiStrainStiffeningSym2x2<kBS>(PositivePart<kBS>(Dot(AInv, strain)), AInv, k);
  };
  // Raw [00, 01, 11] coordinate directions; the shear one perturbs both 01 and 10.
  std::array<V2x2, 3> const directions{
      SymMatrix2x2(V{1_r}, V{0_r}, V{0_r}),
      SymMatrix2x2(V{0_r}, V{1_r}, V{0_r}),
      SymMatrix2x2(V{0_r}, V{0_r}, V{1_r})};

  // Principal strains both positive, equal, or with one zero, and with opposite signs for each sign
  // of the trace. (Cases with one near zero would need looser tolerances, since its absolute error
  // scales with the other.)
  for (Real2 const& e :
       {Real2{0.3_r, 0.1_r},
        Real2{0.2_r, 0.2_r},
        Real2{0.25_r, 0_r},
        Real2{0.3_r, -0.2_r},
        Real2{0.2_r, -0.2_r},
        Real2{0.1_r, -0.4_r}}) {
    V2x2 const strain = strainWithPrincipalStrains(e);
    auto const e0 = static_cast<double>(e[0]);
    auto const e1 = static_cast<double>(Max(e[1], 0_r));
    double const expectedPsi = static_cast<double>(kStiffness) * (e0 * e0 * e0 + e1 * e1 * e1);
    auto const actualPsi = psi(strain);
    V2x2 const stress = dpsi(strain);
    BatchSymMatrix3x3<kBS> const tangent = d2psi(strain);
    for (int b = 0; b < kBS; ++b) {
      EXPECT_NEAR(expectedPsi, actualPsi[b], kEnergyRelTol * expectedPsi);
    }

    // Central differences of ψ along each direction, and of dψ/dε for each tangent column.
    for (V2x2 const& direction : directions) {
      V2x2 const step = V{kEps} * direction;
      auto const psiP = psi(strain + step);
      auto const psiM = psi(strain - step);
      V const directional = Colon(stress, direction);
      for (int b = 0; b < kBS; ++b) {
        real const fd = static_cast<real>((psiP[b] - psiM[b]) / (2.0 * static_cast<double>(kEps)));
        EXPECT_NEAR_TOL(fd, directional[b], kAbsTol);
      }
      V2x2 const dpsiFd = V{0.5_r / kEps} * (dpsi(strain + step) - dpsi(strain - step));
      auto const applied = ApplySym2x2Tangent<kBS>(tangent, Sym2x2Components(direction));
      ExpectNear2x2Lanes<kBS>(dpsiFd, ToMatrix(applied), 0_r, kAbsTol);
    }

    // The tangent is PSD as a quadratic form on symmetric strain increments.
    for (int t = 0; t < 5; ++t) {
      auto const delta = MakeRandomArray<3>(static_cast<unsigned int>(7 * t + 1), -1_r, 1_r);
      BatchSymMatrix2x2<kBS> const batchDelta{V{delta[0]}, V{delta[1]}, V{delta[2]}};
      V const q = ColonSym2x2(batchDelta, ApplySym2x2Tangent<kBS>(tangent, batchDelta));
      for (int b = 0; b < kBS; ++b) {
        EXPECT_GE(q[b], -kTol * Norm(GetLane(tangent, b)) * NormSqr(delta));
      }
    }
  }

  // Strains with no positive eigenvalue give exact zeros.
  for (V2x2 const& strain :
       {strainWithPrincipalStrains(Real2{-0.1_r, -0.3_r}),
        strainWithPrincipalStrains(Real2{-0.2_r, -0.2_r}),
        SymMatrix2x2(V{0_r}, V{0_r}, V{0_r})}) {
    auto const zeroPsi = psi(strain);
    auto const zeroStress = Sym2x2Components(dpsi(strain));
    auto const zeroTangent = d2psi(strain);
    for (int b = 0; b < kBS; ++b) {
      EXPECT_EQ(0.0, zeroPsi[b]);
      EXPECT_SPAN_EQ((NdArray<real, 3>{}), GetLane(zeroStress, b));
      EXPECT_SPAN_EQ((NdArray<real, 6>{}), GetLane(zeroTangent, b));
    }
  }

  // Outputs are continuous where an eigenvalue changes sign.
  {
    real constexpr kDelta = 1e-4_r;
    V2x2 const above = strainWithPrincipalStrains(Real2{0.3_r, kDelta});
    V2x2 const below = strainWithPrincipalStrains(Real2{0.3_r, -kDelta});
    auto const stressAbove = Sym2x2Components(dpsi(above));
    auto const stressBelow = Sym2x2Components(dpsi(below));
    auto const tangentAbove = d2psi(above);
    auto const tangentBelow = d2psi(below);
    for (int b = 0; b < kBS; ++b) {
      ExpectNearL2(GetLane(stressAbove, b), GetLane(stressBelow, b), 100_r * kDelta);
      ExpectNearL2(GetLane(tangentAbove, b), GetLane(tangentBelow, b), 100_r * kDelta);
    }
  }

  // With opposite-signed eigenvalues, the stress and tangent scale as the strain squared and the
  // strain, respectively, down to strains where cubing the eigenvalue gap would overflow in single
  // precision; they stay finite where the strain's determinant is subnormal there.
  for (Real2 const& e : {Real2{0.3_r, -0.2_r}, Real2{0.1_r, -0.4_r}}) {
    real constexpr kScale = 1e-15_r;
    V2x2 const strain = strainWithPrincipalStrains(e);
    auto const stress = Sym2x2Components(dpsi(strain));
    auto const tangent = d2psi(strain);
    auto const scaledStress =
        V{1_r / (kScale * kScale)} * Sym2x2Components(dpsi(V{kScale} * strain));
    auto const scaledTangent = V{1_r / kScale} * d2psi(V{kScale} * strain);
    auto const tinyTangent = d2psi(V{1e-21_r} * strain);
    for (int b = 0; b < kBS; ++b) {
      ExpectNearL2(GetLane(stress, b), GetLane(scaledStress, b), kTol);
      ExpectNearL2(GetLane(tangent, b), GetLane(scaledTangent, b), kTol);
      for (real const v : GetLane(tinyTangent, b)) {
        EXPECT_TRUE(IsFinite(v));
      }
    }
  }
}

template <int kDim>
static double QuadraticForm(NdArray<real, kDim * kDim> const& m, NdArray<real, kDim> const& v) {
  double q = 0.0;
  for (int i = 0; i < kDim; ++i) {
    for (int j = 0; j < kDim; ++j) {
      q += static_cast<double>(v[i]) * static_cast<double>(m[i * kDim + j]) *
          static_cast<double>(v[j]);
    }
  }
  return q;
}

// Expects m to be symmetric and to have no eigenvalue below −tol·‖m‖, with tolerances relative to
// the Frobenius norm ‖m‖, since rounding errors scale with it. Without Eigen, it checks only the
// necessary conditions on coordinate vectors and their pairwise sums and differences.
static void ExpectSymmetricPsd(NdArray<real, kBendingStencilDofs * kBendingStencilDofs> m) {
  constexpr int kN = kBendingStencilDofs;
  real constexpr kSymRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9_r : 1e-5_r;
  real constexpr kPsdRelTol =
      (MOCHI_USE_DOUBLE_PRECISION ? 300_r : 100_r) * std::numeric_limits<real>::epsilon();
  // The norm of large entries can overflow.
  m /= Max(MaxAbs(MakeConstSpan(m)), std::numeric_limits<real>::min());
  real const norm = Norm(m);
  ASSERT_TRUE(IsFinite(norm));

  for (int i = 0; i < kN; ++i) {
    for (int j = i + 1; j < kN; ++j) {
      EXPECT_NEAR_TOL(m[i * kN + j], m[j * kN + i], kSymRelTol * norm);
    }
  }

  real const psdTol = kPsdRelTol * norm;
#if MOCHI_USE_EIGEN
  using EMatType = Eigen::Matrix<real, kN, kN, Eigen::RowMajor | Eigen::DontAlign>;
  Eigen::Map<EMatType const> const eigenMat(&m[0]);
  Eigen::SelfAdjointEigenSolver<EMatType> const eigenSolver(eigenMat, Eigen::EigenvaluesOnly);
  ASSERT_EQ(Eigen::Success, eigenSolver.info());
  EXPECT_GE(eigenSolver.eigenvalues().minCoeff(), -psdTol);
#else
  for (int i = 0; i < kN; ++i) {
    double const diagonal = static_cast<double>(m[i * kN + i]);
    EXPECT_GE(diagonal, -psdTol);
    for (int j = i + 1; j < kN; ++j) {
      double const diagonalSum = diagonal + static_cast<double>(m[j * kN + j]);
      double const offDiagonalSum =
          static_cast<double>(m[i * kN + j]) + static_cast<double>(m[j * kN + i]);
      EXPECT_GE(diagonalSum + offDiagonalSum, -2_r * psdTol);
      EXPECT_GE(diagonalSum - offDiagonalSum, -2_r * psdTol);
    }
  }
#endif
}

template <int kBS>
static void VerifyShellFd(
    std::array<ShellStencilConfig const*, kBS> const& cfgs,
    ShellFdOptions options = {}) {
  using V = BatchReal<kBS>;
  constexpr int kN = kBendingStencilDofs;
  ShellHarness<kBS> h(cfgs, options);

  if (options.checkEnergyResidual || options.checkResidualDResidual) {
    real constexpr kResTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-4_r : 1e-3_r;
    real constexpr kDResTol = MOCHI_USE_DOUBLE_PRECISION ? 2e-3_r : 5e-3_r;

    BatchDouble<kBS> e{};
    NdArray<V, kN> baseRes{};
    NdArray<V, kN * kN> baseDRes{};
    h.Run(
        h.baseDisp,
        options.checkEnergyResidual ? &e : nullptr,
        &baseRes,
        options.checkResidualDResidual ? &baseDRes : nullptr,
        /*projectPsd*/ false);

    // res == d(energy)/d(disp); dRes == d(res)/d(disp). Stored per-lane (AoS) since SIMD lanes are
    // not individually assignable.
    NdArray<NdArray<real, kN>, kBS> resFd{};
    NdArray<NdArray<real, kN * kN>, kBS> dresFd{};
    for (int j = 0; j < kN; ++j) {
      auto dispP = h.baseDisp;
      auto dispM = h.baseDisp;
      dispP[j] = dispP[j] + V{options.fdStep};
      dispM[j] = dispM[j] - V{options.fdStep};
      // Fresh outputs each call: ShellWork accumulates (+=) into them.
      BatchDouble<kBS> ep{}, em{};
      NdArray<V, kN> rp{}, rm{};
      h.Run(
          dispP,
          options.checkEnergyResidual ? &ep : nullptr,
          options.checkResidualDResidual ? &rp : nullptr,
          nullptr,
          /*projectPsd*/ false);
      h.Run(
          dispM,
          options.checkEnergyResidual ? &em : nullptr,
          options.checkResidualDResidual ? &rm : nullptr,
          nullptr,
          /*projectPsd*/ false);
      for (int b = 0; b < kBS; ++b) {
        if (options.checkEnergyResidual) {
          resFd[b][j] =
              static_cast<real>((ep[b] - em[b]) / (2.0 * static_cast<double>(options.fdStep)));
        }
        if (options.checkResidualDResidual) {
          for (int i = 0; i < kN; ++i) {
            dresFd[b][i * kN + j] = (rp[i][b] - rm[i][b]) / (2_r * options.fdStep);
          }
        }
      }
    }

    for (int b = 0; b < kBS; ++b) {
      if (options.checkEnergyResidual) {
        NdArray<real, kN> actRes{};
        for (int i = 0; i < kN; ++i) {
          actRes[i] = baseRes[i][b];
        }
        ExpectNearL2(resFd[b], actRes, kResTol);
      }

      if (options.checkResidualDResidual) {
        NdArray<real, kN * kN> actDRes{};
        for (int k = 0; k < kN * kN; ++k) {
          actDRes[k] = baseDRes[k][b];
        }
        ExpectNearL2(actDRes, dresFd[b], kDResTol);
      }
    }

    // Missing (sentinel) nodes contribute zero residual/dresidual.
    for (int b = 0; b < kBS; ++b) {
      for (int n = 0; n < kBendingStencilNodes; ++n) {
        if (cfgs[b]->globalNodeIndices[n] == kSentinelIndex) {
          for (int d = 0; d < kSpaceDim3; ++d) {
            int const dof = n * kSpaceDim3 + d;
            EXPECT_EQ(0_r, baseRes[dof][b]);
            if (options.checkResidualDResidual) {
              for (int j = 0; j < kN; ++j) {
                EXPECT_EQ(0_r, baseDRes[dof * kN + j][b]);
                EXPECT_EQ(0_r, baseDRes[j * kN + dof][b]);
              }
            }
          }
        }
      }
    }
  }

  if (options.checkPsdProjection) {
    NdArray<V, kN * kN> psdDRes{};
    h.Run(h.baseDisp, nullptr, nullptr, &psdDRes, /*projectPsd*/ true);
    for (int b = 0; b < kBS; ++b) {
      auto const mat = GetLane(psdDRes, b);
      ExpectSymmetricPsd(mat);
      for (int t = 0; t < 5; ++t) {
        auto const v = MakeRandomArray<kN>(static_cast<unsigned int>(13 * t + b), -1_r, 1_r);
        EXPECT_GE(QuadraticForm<kN>(mat, v), -1e-4);
      }
    }
  }
}

template <int kBS>
static void VerifyShellOutputModes(
    std::array<ShellStencilConfig const*, kBS> const& cfgs,
    ShellFdOptions const& options = {}) {
  ShellHarness<kBS> h(cfgs, options);
  auto const all = RunShell(h, {.energy = true, .residual = true, .dresidual = true});
  for (OutputConfig const cfg : kAllOutputConfigs) {
    auto const actual = RunShell(h, cfg);
    for (int b = 0; b < kBS; ++b) {
      if (cfg.energy) {
        ExpectNearEnergy(all.energy[b], actual.energy[b]);
      }
      if (cfg.residual) {
        ExpectNearL2(GetLane(all.res, b), GetLane(actual.res, b));
      }
      if (cfg.dresidual) {
        ExpectNearL2(GetLane(all.dres, b), GetLane(actual.dres, b));
      }
    }
  }
}

template <int kBS>
static std::array<ShellStencilConfig const*, kBS> BroadcastConfig(ShellStencilConfig const& cfg) {
  std::array<ShellStencilConfig const*, kBS> cfgs{};
  cfgs.fill(&cfg);
  return cfgs;
}

// Broadcasts one config to all lanes.
template <int kBS>
static void VerifyShellFdBroadcast(ShellStencilConfig const& cfg, ShellFdOptions options) {
  VerifyShellFd<kBS>(BroadcastConfig<kBS>(cfg), options);
}

template <int kBS>
static void VerifyShellOutputModesBroadcast(ShellStencilConfig const& cfg) {
  VerifyShellOutputModes<kBS>(BroadcastConfig<kBS>(cfg));
}

static void VerifyShellFdCanonicalConfigs(ShellFdOptions const& options) {
  auto const configs = MakeShellWorkFdConfigs();
  for (auto const& cfg : configs) {
    RunSupportedFemShellRodBatchSizes(
        [&]<int kBS>() { VerifyShellFdBroadcast<kBS>(cfg, options); });
  }
}

template <int kBS, class VerifyFn>
static void RunShellMixedLaneConfigs(VerifyFn const& verify) {
  static_assert(kBS > 1, "Batch size must be greater than 1 for mixed-lane tests");
  auto const interior = MakeEquilateralConfig();
  auto const b3 = MakeBoundaryNode3Missing();
  auto const b4 = MakeBoundaryNode4Missing();
  auto const b5 = MakeBoundaryNode5Missing();
  auto const b34 = MakeBoundary34Missing();
  auto const b35 = MakeBoundary35Missing();
  auto const b45 = MakeBoundary45Missing();
  auto const bAll = MakeBoundaryAllMissing();

  if constexpr (kBS == 4) {
    verify(std::array<ShellStencilConfig const*, 4>{&interior, &b3, &b4, &b35});
    verify(std::array<ShellStencilConfig const*, 4>{&b5, &b34, &b45, &interior});
    // Simulates the assembler padding convention: last real element duplicated into the tail.
    verify(std::array<ShellStencilConfig const*, 4>{&interior, &b3, &b4, &b4});
  } else if constexpr (kBS == 8) {
    verify(
        std::array<ShellStencilConfig const*, 8>{
            &b4, &b35, &bAll, &b34, &interior, &b3, &b5, &b45});
  } else {
    std::array<ShellStencilConfig const*, kBS> cfgs{};
    std::array<ShellStencilConfig const*, 8> const allConfigs = {
        &interior, &b3, &b4, &b5, &b34, &b35, &b45, &bAll};
    for (int lane = 0; lane < kBS; ++lane) {
      cfgs[lane] = allConfigs[lane % isize(allConfigs)];
    }
    verify(cfgs);

    cfgs[kBS - 1] = cfgs[kBS - 2];
    verify(cfgs);
  }
}

static void VerifyShellFdMixedLanes(ShellFdOptions const& options) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    if constexpr (kBS == 1) {
      // Batch size 1 is covered by broadcast tests, but cannot exercise mixed-lane behavior.
    } else {
      RunShellMixedLaneConfigs<kBS>([&](std::array<ShellStencilConfig const*, kBS> const& cfgs) {
        VerifyShellFd<kBS>(cfgs, options);
      });
    }
  });
}

// Rest state: zero displacement, flat reference => zero energy.
template <int kBS>
static void VerifyShellRest(ShellStencilConfig const& cfg) {
  ShellHarness<kBS> h(BroadcastConfig<kBS>(cfg));
  NdArray<BatchReal<kBS>, kBendingStencilDofs> zero{};
  BatchDouble<kBS> e{};
  h.Run(zero, &e, nullptr, nullptr, /*projectPsd*/ false);
  for (int b = 0; b < kBS; ++b) {
    EXPECT_NEAR(0.0, e[b], 1e-9);
  }
}

TEST(ShellHelpers, PositivePart) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() { VerifyPositivePartHelper<kBS>(); });
}

TEST(ShellHelpers, StrainStiffeningDerivatives) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() { VerifyStrainStiffeningHelpers<kBS>(); });
}

// Anchors the membrane energy magnitude, which finite differences cannot check, and the residual.
// The central triangle has a constant Green strain, ε = G⁻¹ (g - G) / 2 in terms of the reference
// and current edge metrics G and g, so its St. Venant-Kirchhoff energy is
// (μ tr(ε²) + λ/2 tr(ε)²) · area. Its gradient with respect to the current edge eᵢ is
// area · Σⱼ Sᵢⱼ eⱼ, with the symmetric stress S = (λ tr(ε) I + 2μ ε) G⁻¹.
TEST(ShellWork, MembraneMatchesClosedForm) {
  ShellFdOptions options;
  options.bendingAlpha = 0_r;
  options.bendingBeta = 0_r;
  options.membraneCollapseBarrierStiffness = 0_r;
  for (auto const& cfg : MakeHelperConfigs()) {
    auto const edges = [&](real dispScale) {
      auto const position = [&](int n) {
        return cfg.refPositions[n] + dispScale * cfg.displacements[n];
      };
      return std::array<Real3, 2>{position(1) - position(0), position(2) - position(0)};
    };
    auto const metric = [](std::array<Real3, 2> const& e) {
      return SymMatrix2x2(Dot(e[0], e[0]), Dot(e[0], e[1]), Dot(e[1], e[1]));
    };
    auto const e = edges(1_r);
    Matrix2x2r const G = metric(edges(0_r));
    Matrix2x2r const GInv = Invert(G);
    Matrix2x2r const strain = Dot(GInv, 0.5_r * (metric(e) - G));
    real const trace = Trace(strain);
    real const traceOfSquare = Trace(Dot(strain, strain));
    real const area = 0.5_r * Sqrt(Det(G));
    Matrix2x2r const stress =
        kMembraneLambda * trace * GInv + 2_r * kMembraneMu * Dot(strain, GInv);
    NdArray<real, kBendingStencilDofs> residual{};
    for (int i = 0; i < 2; ++i) {
      Real3 const edgeGradient = area * (stress[i][0] * e[0] + stress[i][1] * e[1]);
      for (int d = 0; d < kSpaceDim3; ++d) {
        residual[kSpaceDim3 * (i + 1) + d] = edgeGradient[d];
        residual[d] -= edgeGradient[d];
      }
    }
    ShellHarness<1> const harness(BroadcastConfig<1>(cfg), options);
    auto const out = RunShell(harness, {.energy = true, .residual = true});
    ExpectNearEnergy(
        (kMembraneMu * traceOfSquare + 0.5_r * kMembraneLambda * Sqr(trace)) * area, out.energy[0]);
    ExpectNearL2(residual, GetLane(out.res, 0));

    // The PSD projection removes the compression from the stress S of the geometric stiffness
    // area (∇N_a · S ∇N_b) I.
    std::array<Matrix2x2r, 1> const mixedStress = {Dot(stress, G)};
    auto const tension = PositivePart<1>(LoadBatchMatrix2x2<1>(MakeConstSpan(mixedStress))).epsPlus;
    Matrix2x2r const compression = stress - Dot(GetLane(tension, 0), GInv);
    std::array<Real2, kTriangleNodes> constexpr kShapeGradients = {
        Real2{-1_r, -1_r}, Real2{1_r, 0_r}, Real2{0_r, 1_r}};
    auto projected = GetLane(RunShell(harness, {.dresidual = true}).dres, 0);
    for (int a = 0; a < kTriangleNodes; ++a) {
      for (int b = 0; b < kTriangleNodes; ++b) {
        real const removed =
            area * Dot(kShapeGradients[a], DotMatVec(compression, kShapeGradients[b]));
        for (int d = 0; d < kSpaceDim3; ++d) {
          projected[(a * kSpaceDim3 + d) * kBendingStencilDofs + b * kSpaceDim3 + d] -= removed;
        }
      }
    }
    ExpectNearL2(
        projected,
        GetLane(RunShell(harness, {.dresidual = true}, /*projectPsd*/ true).dres, 0),
        100_r * std::numeric_limits<real>::epsilon());
  }
}

// Anchors the bending energy magnitude, which finite differences cannot check. The second
// fundamental form has the entries 2 (n₁ - n₀) · e₀, -2 n₀ · e₁ and 2 (n₂ - n₀) · e₁, with the
// triangle edges eᵢ and the mid-edge normals nᵢ = m / |m|². The mean m averages the unit normals on
// both sides of an edge, or is the normal of the triangle where the other side is missing.
[[nodiscard]] static double BendingEnergyClosedForm(
    ShellStencilConfig const& cfg,
    ShellFdOptions const& options) {
  auto const secondFundamentalForm = [&](real dispScale) {
    auto const x = [&](int n) { return cfg.refPositions[n] + dispScale * cfg.displacements[n]; };
    Real3 const e0 = x(1) - x(0);
    Real3 const e1 = x(2) - x(0);
    Real3 const normal = Normalize(Cross(e0, e1));
    NdArray<Real3, 3> n{};
    for (int i = 0; i < 3; ++i) {
      Real3 const hinge = x((i + 2) % 3) - x((i + 1) % 3);
      Real3 const other = (cfg.globalNodeIndices[i + 3] == kSentinelIndex)
          ? normal
          : Normalize(Cross(x(i + 3) - x((i + 1) % 3), hinge));
      Real3 const mean = 0.5_r * (normal + other);
      n[i] = mean / NormSqr(mean);
    }
    return SymMatrix2x2(
        2_r * Dot(n[1] - n[0], e0), -2_r * Dot(n[0], e1), 2_r * Dot(n[2] - n[0], e1));
  };
  Real3 const E0 = cfg.refPositions[1] - cfg.refPositions[0];
  Real3 const E1 = cfg.refPositions[2] - cfg.refPositions[0];
  Matrix2x2r const A = SymMatrix2x2(Dot(E0, E0), Dot(E0, E1), Dot(E1, E1));
  Matrix2x2r const AInv = Invert(A);
  Matrix2x2r const B = secondFundamentalForm(0_r);
  auto const strain = [&](real dispScale) {
    return Dot(AInv, B - secondFundamentalForm(dispScale));
  };
  // Stiffness damping scales the stiffness by 1 + factor and modifies the strain.
  real const factor = options.stiffnessDampingFactor;
  Matrix2x2r const s =
      strain(1_r) - (factor / (1_r + factor)) * strain(options.stageStartDispScale);
  return 0.5_r * Sqrt(Det(A)) * (1_r + factor) *
      (0.5_r * options.bendingAlpha * Sqr(Trace(s)) +
       0.5_r * options.bendingBeta * Trace(Dot(s, s)));
}

// Each lane has a different configuration.
TEST(ShellWork, BendingMatchesClosedForm) {
  ShellFdOptions options;
  options.membraneLambda = 0_r;
  options.membraneMu = 0_r;
  options.stageStartDispScale = 0.5_r;
  auto const configs = MakeShellWorkFdConfigs();
  for (real const dampingFactor : {0_r, 3_r}) {
    options.stiffnessDampingFactor = dampingFactor;
    RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
      for (int first = 0; first < isize(configs); first += kBS) {
        std::array<ShellStencilConfig const*, kBS> batch{};
        for (int b = 0; b < kBS; ++b) {
          batch[b] = &configs[(first + b) % isize(configs)];
        }
        auto const out = RunShell(
            ShellHarness<kBS>(batch, options),
            {.energy = true, .residual = false, .dresidual = false});
        for (int b = 0; b < kBS; ++b) {
          ExpectNearEnergy(BendingEnergyClosedForm(*batch[b], options), out.energy[b]);
        }
      }
    });
  }
}

// Two square triangles folded by 60° and stretched by 5% across the fold. They were folded by 25°
// at the start of the stage. Finite differences check the bending tangent only at rest, but a
// single curved hinge also gives it away from there: the tangent K follows from the energy E and
// the residual r, 2 E K = r rᵀ. All of them scale with the size of the triangles.
TEST(ShellWork, BendingOfFoldAtSmallSizes) {
  constexpr int kN = kBendingStencilDofs;
  constexpr real kTol = 200_r * std::numeric_limits<real>::epsilon();
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    auto const evaluate = [&](real size, real dampingFactor) {
      auto const positions = [&](real angle, real stretch) {
        real const height = stretch * size;
        NdArray<Real3, kBendingStencilNodes> x{};
        x[1] = {size, 0_r, 0_r};
        x[2] = {0_r, height, 0_r};
        x[5] = {size, -height * Cos(angle), height * Sin(angle)};
        return x;
      };
      auto const reference = positions(0_r, 1_r);
      ShellStencilConfig const cfg{
          reference,
          positions(kPI / 3_r, 1.05_r) - reference,
          {0, 1, 2, kSentinelIndex, kSentinelIndex, 5}};
      ShellFdOptions options;
      options.membraneLambda = 0_r;
      options.membraneMu = 0_r;
      options.stiffnessDampingFactor = dampingFactor;
      ShellHarness<kBS> harness(BroadcastConfig<kBS>(cfg), options);
      harness.stageStartDisp =
          BroadcastNodeValues<kBS>(positions(25_r * kRadiansPerDegree, 1_r) - reference);
      // ShellWork adds to its outputs, so a second call doubles them.
      ShellOutputs<kBS> out;
      harness.Run(harness.baseDisp, &out.energy, &out.res, &out.dres, /*projectPsd*/ false);
      double const singleEnergy = out.energy[0];
      harness.Run(harness.baseDisp, &out.energy, &out.res, &out.dres, /*projectPsd*/ false);
      EXPECT_EQ(2.0 * singleEnergy, out.energy[0]);
      return std::tuple{
          static_cast<real>(0.5 * out.energy[0]),
          0.5_r * GetLane(out.res, 0),
          0.5_r * GetLane(out.dres, 0)};
    };
    for (real const dampingFactor : {0_r, 3_r}) {
      auto const [energy, residual, tangent] = evaluate(1_r, dampingFactor);
      NdArray<real, kN * kN> residualOuter MOCHI_NO_INIT;
      for (int i = 0; i < kN * kN; ++i) {
        residualOuter[i] = residual[i / kN] * residual[i % kN];
      }
      ExpectNearL2(residualOuter, (2_r * energy) * tangent, kTol);
      for (real const size : {1e-3_r, 1e-2_r}) {
        auto const [smallEnergy, smallResidual, smallTangent] = evaluate(size, dampingFactor);
        EXPECT_NEAR(1_r, smallEnergy / energy, kTol);
        ExpectNearL2(residual, size * smallResidual, kTol);
        ExpectNearL2(tangent, Sqr(size) * smallTangent, kTol);
      }
    }
  });
}

// The bending energy depends only on the stencil's shape. The translation keeps reference positions
// exact, so it changes no edge, but it moves a small, nearly flat stencil far from the local
// origin, where adding displacements to positions would round its dihedral. Translating the
// reference positions and displacements of a stencil with missing hinges by 1 keeps tilts of ε
// exact, but extrapolating the missing hinge positions would round them away.
TEST(ShellWork, BendingEnergyInvariantUnderCentralNodePermutationsAndTranslation) {
  auto const cfg = MakeInteriorConfig();
  ShellFdOptions options;
  options.membraneLambda = 0_r;
  options.membraneMu = 0_r;
  auto const energy = [&](ShellStencilConfig const& stencil) {
    return RunShell(
               ShellHarness<1>(BroadcastConfig<1>(stencil), options),
               {.energy = true, .residual = false, .dresidual = false})
        .energy[0];
  };

  double const referenceEnergy = energy(cfg);
  EXPECT_NE(referenceEnergy, 0.0);

  std::array<int, kTriangleNodes> permutation = {0, 1, 2};
  while (std::next_permutation(permutation.begin(), permutation.end())) {
    ExpectNearEnergy(referenceEnergy, energy(PermuteCentralNodes(cfg, permutation)));
  }

  real constexpr kEdgeLength = 0x1p-7_r;
  ShellStencilConfig nearlyFlat = cfg;
  for (int n = 0; n < kBendingStencilNodes; ++n) {
    nearlyFlat.refPositions[n] = kEdgeLength * cfg.refPositions[n];
    nearlyFlat.displacements[n] = Real3{};
  }
  nearlyFlat.displacements[3][2] = 1e-3_r * kEdgeLength;
  ShellStencilConfig translated = nearlyFlat;
  for (Real3& position : translated.refPositions) {
    position += Real3{10_r, -10_r, 10_r};
  }
  ShellStencilConfig boundary = WithBoundary35(nearlyFlat);
  boundary.refPositions[1][2] = std::numeric_limits<real>::epsilon();
  boundary.displacements = {};
  boundary.displacements[1][2] = std::numeric_limits<real>::epsilon();
  ShellStencilConfig translatedBoundary = boundary;
  for (int n = 0; n < kBendingStencilNodes; ++n) {
    translatedBoundary.refPositions[n] += Real3{1_r, -1_r, 1_r};
    translatedBoundary.displacements[n] += Real3{1_r, -1_r, 1_r};
  }
  double constexpr kTol = 16.0 * std::numeric_limits<real>::epsilon();
  auto const expectEqualEnergies = [&](ShellStencilConfig const& stencil,
                                       ShellStencilConfig const& moved) {
    double const stencilEnergy = energy(stencil);
    EXPECT_GT(stencilEnergy, 0.0);
    EXPECT_NEAR(stencilEnergy, energy(moved), kTol * stencilEnergy);
  };
  options.stageStartDispScale = 0.5_r;
  for (real const dampingFactor : {0_r, 3_r}) {
    options.stiffnessDampingFactor = dampingFactor;
    expectEqualEnergies(nearlyFlat, translated);
    expectEqualEnergies(boundary, translatedBoundary);
  }
}

TEST(ShellWork, EnergyResidualFd) {
  ShellFdOptions options;
  options.checkResidualDResidual = false;
  VerifyShellFdCanonicalConfigs(options);
  VerifyShellFdMixedLanes(options);
}

TEST(ShellWork, ResidualDResidualFdAtRest) {
  ShellFdOptions options;
  options.checkEnergyResidual = false;
  options.dispScale = 0_r;
  VerifyShellFdCanonicalConfigs(options);
  VerifyShellFdMixedLanes(options);
}

TEST(ShellWork, ResidualDResidualFdAtRestBendingOnly) {
  ShellFdOptions options;
  options.checkEnergyResidual = false;
  options.membraneLambda = 0_r;
  options.membraneMu = 0_r;
  options.dispScale = 0_r;
  for (real const dampingFactor : {0_r, 3_r}) {
    options.stiffnessDampingFactor = dampingFactor;
    VerifyShellFdCanonicalConfigs(options);
    VerifyShellFdMixedLanes(options);
  }
}

TEST(ShellWork, ResidualDResidualFdMembraneOnly) {
  ShellFdOptions options;
  options.checkEnergyResidual = false;
  options.bendingAlpha = 0_r;
  options.bendingBeta = 0_r;
  VerifyShellFdCanonicalConfigs(options);
  VerifyShellFdMixedLanes(options);
}

TEST(ShellWork, PsdProjection) {
  ShellFdOptions options;
  options.checkEnergyResidual = false;
  options.checkResidualDResidual = false;
  options.checkPsdProjection = true;
  VerifyShellFdCanonicalConfigs(options);
  VerifyShellFdMixedLanes(options);
}

// The projected tangent stays PSD for a triangle with an aspect ratio of 100, whichever node comes
// first.
TEST(ShellWork, PsdProjectionOfNeedle) {
  ShellFdOptions options;
  options.checkEnergyResidual = false;
  options.checkResidualDResidual = false;
  options.checkPsdProjection = true;
  Real3 constexpr kNodes[] = {{0_r, 0_r, 0_r}, {1_r, 0_r, 0_r}, {1.01_r, 0.01_r, 0_r}};
  for (int first = 0; first < kTriangleNodes; ++first) {
    ShellStencilConfig cfg = MakeBoundaryAllMissing();
    for (int n = 0; n < kTriangleNodes; ++n) {
      Real3 const& X = kNodes[(first + n) % kTriangleNodes];
      cfg.refPositions[n] = X;
      cfg.displacements[n] = {
          0.1_r * X[0] + 0.3_r * X[1], 0.05_r * X[0] - 0.1_r * X[1], 0.2_r * X[0]};
    }
    RunSupportedFemShellRodBatchSizes(
        [&]<int kBS>() { VerifyShellFdBroadcast<kBS>(cfg, options); });
  }
}

TEST(ShellWork, RestState) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    VerifyShellRest<kBS>(MakeInteriorConfig());
    VerifyShellRest<kBS>(MakeEquilateralConfig());
    VerifyShellRest<kBS>(MakeBoundaryNode3Missing());
  });
}

// A neighbor that collapsed onto the hinge has no normal, so it doesn't bend the hinge. The large
// triangle must not make the products with its zero normal overflow.
TEST(ShellWork, CollapsedNeighborCausesNoForces) {
  auto cfg = MakeInteriorConfig();
  cfg.refPositions *= 4_r;
  cfg.displacements = {};
  cfg.displacements[5] = cfg.refPositions[0] - cfg.refPositions[5];
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    ShellHarness<kBS> const harness(BroadcastConfig<kBS>(cfg), ShellFdOptions{});
    auto const out = RunShell(harness, {.energy = true, .residual = true, .dresidual = true});
    for (int b = 0; b < kBS; ++b) {
      EXPECT_EQ(0.0, out.energy[b]);
      EXPECT_EQ((NdArray<real, kBendingStencilDofs>{}), GetLane(out.res, b));
      EXPECT_TRUE(IsFinite(Norm(GetLane(out.dres, b))));
    }
  });
}

TEST(ShellWork, OutputModes) {
  auto const interior = MakeEquilateralConfig();
  auto const boundary = MakeBoundaryNode3Missing();
  auto const allMissing = MakeBoundaryAllMissing();
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    VerifyShellOutputModesBroadcast<kBS>(interior);
    VerifyShellOutputModesBroadcast<kBS>(boundary);
  });
  std::array<ShellStencilConfig const*, kDefaultFemBatchSize> mixedConfigs{};
  for (int b = 0; b < kDefaultFemBatchSize; ++b) {
    mixedConfigs[b] = (b % 3 == 0) ? &interior : (b % 3 == 1) ? &boundary : &allMissing;
  }
  VerifyShellOutputModes<kDefaultFemBatchSize>(mixedConfigs);
}

// ---------------------------------------------------------------------------
// Stiffness damping FD consistency tests
// ---------------------------------------------------------------------------
//
// Stiffness-proportional damping is unified into the elastic response: each material stiffness is
// scaled to (1+factor)·k and the modified strain ε̃ = ε − (factor/(1+factor))·ε_stageStart is fed
// through the same formulas as the undamped path. When factor == 0 the kernel runs the existing
// undamped path. The stage-start state is held fixed during a stage, so the FD scaffolding (which
// perturbs `disp` only) carries damping through transparently.

TEST(ShellWork, EnergyResidualFdWithStiffnessDamping) {
  ShellFdOptions options;
  options.checkResidualDResidual = false;
  options.stiffnessDampingFactor = 3_r;
  options.stageStartDispScale = 0.5_r;
  VerifyShellFdCanonicalConfigs(options);
}

TEST(ShellWork, ResidualDResidualFdAtRestWithStiffnessDamping) {
  ShellFdOptions options;
  options.checkEnergyResidual = false;
  options.dispScale = 0_r;
  options.stiffnessDampingFactor = 3_r;
  VerifyShellFdCanonicalConfigs(options);
}

TEST(ShellWork, EnergyResidualFdWithStiffnessDampingMembraneOnly) {
  ShellFdOptions options;
  options.checkResidualDResidual = false;
  options.bendingAlpha = 0_r;
  options.bendingBeta = 0_r;
  options.stiffnessDampingFactor = 3_r;
  options.stageStartDispScale = 0.5_r;
  VerifyShellFdCanonicalConfigs(options);
}

TEST(ShellWork, ResidualDResidualFdWithStiffnessDampingMembraneOnly) {
  ShellFdOptions options;
  options.checkEnergyResidual = false;
  options.bendingAlpha = 0_r;
  options.bendingBeta = 0_r;
  options.stiffnessDampingFactor = 3_r;
  options.stageStartDispScale = 0.5_r;
  VerifyShellFdCanonicalConfigs(options);
}

TEST(ShellWork, EnergyResidualFdWithStiffnessDampingBendingOnly) {
  ShellFdOptions options;
  options.checkResidualDResidual = false;
  options.membraneLambda = 0_r;
  options.membraneMu = 0_r;
  // With bending alone, the finite differences' FP32 rounding error (∝ 1/step) dominates their
  // truncation error (∝ step²) at the default step, so a larger step balances the two.
  options.fdStep = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 3e-3_r;
  options.stiffnessDampingFactor = 3_r;
  options.stageStartDispScale = 0.5_r;
  VerifyShellFdCanonicalConfigs(options);
}

// ---------------------------------------------------------------------------
// Membrane collapse barrier k·⟨tr(C⁻¹) − 2⟩³
// ---------------------------------------------------------------------------

static constexpr real kCollapseBarrierStiffness = 50_r;

// cfg with homogeneous principal stretches along the world axes, plus perturbationScale times its
// own displacements.
static ShellStencilConfig
MakeStretchedConfig(ShellStencilConfig cfg, Real3 const& stretches, real perturbationScale) {
  for (int n = 0; n < kBendingStencilNodes; ++n) {
    cfg.displacements[n] =
        (stretches - 1_r) * cfg.refPositions[n] + perturbationScale * cfg.displacements[n];
  }
  return cfg;
}

// Flat interior config in the xy-plane with in-plane principal stretches (sx, sy). The central
// triangle has reference metric A = I and reference area 0.5.
static ShellStencilConfig
MakeStretchedInteriorConfig(real sx, real sy, real perturbationScale = 0_r) {
  return MakeStretchedConfig(MakeInteriorConfig(), Real3{sx, sy, 1_r}, perturbationScale);
}

// Flat equilateral config in the xz-plane with in-plane principal stretches (sx, sz). The central
// triangle has a non-identity reference metric A and reference area √3/4.
static ShellStencilConfig
MakeStretchedEquilateralConfig(real sx, real sz, real perturbationScale = 0_r) {
  return MakeStretchedConfig(MakeEquilateralConfig(), Real3{sx, 1_r, sz}, perturbationScale);
}

static std::array<ShellStencilConfig, 5> MakeCompressedConfigs() {
  return {
      MakeStretchedInteriorConfig(0.7_r, 0.8_r),
      MakeStretchedInteriorConfig(0.6_r, 1.1_r),
      MakeStretchedInteriorConfig(0.7_r, 0.8_r, 0.1_r),
      MakeStretchedEquilateralConfig(0.7_r, 0.8_r),
      MakeStretchedEquilateralConfig(0.6_r, 1.1_r, 0.1_r)};
}

// Contribution of an optional membrane term: outputs with its stiffness option set to `stiffness`
// minus outputs with it zero, all else equal.
template <int kBS>
static ShellOutputs<kBS> MembraneTermContribution(
    real ShellFdOptions::* term,
    real stiffness,
    std::array<ShellStencilConfig const*, kBS> const& cfgs,
    ShellFdOptions options,
    bool projectPsd) {
  OutputConfig constexpr kAll{.energy = true, .residual = true, .dresidual = true};
  options.*term = stiffness;
  auto const with = RunShell(ShellHarness<kBS>(cfgs, options), kAll, projectPsd);
  options.*term = 0_r;
  auto const without = RunShell(ShellHarness<kBS>(cfgs, options), kAll, projectPsd);
  return {with.energy - without.energy, with.res - without.res, with.dres - without.dres};
}

template <int kBS>
static ShellOutputs<kBS> CollapseBarrierContribution(
    std::array<ShellStencilConfig const*, kBS> const& cfgs,
    ShellFdOptions options = {},
    bool projectPsd = false) {
  return MembraneTermContribution<kBS>(
      &ShellFdOptions::membraneCollapseBarrierStiffness,
      kCollapseBarrierStiffness,
      cfgs,
      options,
      projectPsd);
}

template <int kBS>
static void ExpectZeroLane(ShellOutputs<kBS> const& out, int b) {
  using LaneVector = NdArray<real, kBendingStencilDofs>;
  using LaneMatrix = NdArray<real, kBendingStencilDofs * kBendingStencilDofs>;
  EXPECT_EQ(0.0, out.energy[b]);
  EXPECT_SPAN_EQ(LaneVector{}, GetLane(out.res, b));
  EXPECT_SPAN_EQ(LaneMatrix{}, GetLane(out.dres, b));
}

template <size_t kNumConfigs>
static void ExpectMembraneTermIndependentOfStiffnessDamping(
    real ShellFdOptions::* term,
    real stiffness,
    std::array<ShellStencilConfig, kNumConfigs> const& cfgs) {
  real constexpr kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9_r : 1e-4_r;
  ShellFdOptions damped;
  damped.stiffnessDampingFactor = 3_r;
  damped.stageStartDispScale = 0.5_r;
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (auto const& cfg : cfgs) {
      auto const lanes = BroadcastConfig<kBS>(cfg);
      auto const undampedTerm = MembraneTermContribution<kBS>(term, stiffness, lanes, {}, false);
      auto const dampedTerm = MembraneTermContribution<kBS>(term, stiffness, lanes, damped, false);
      for (int b = 0; b < kBS; ++b) {
        EXPECT_NEAR(
            undampedTerm.energy[b],
            dampedTerm.energy[b],
            static_cast<double>(kTol) * undampedTerm.energy[b]);
        ExpectNearL2(GetLane(undampedTerm.res, b), GetLane(dampedTerm.res, b), kTol);
        ExpectNearL2(GetLane(undampedTerm.dres, b), GetLane(dampedTerm.dres, b), kTol);
      }
    }
  });
}

// Homogeneous in-plane principal stretches (s₀, s₁) give g = s₀⁻² + s₁⁻² − 2, independent of the
// reference triangle. Anisotropic cases guard against formulas that agree only when s₀ = s₁, and
// cases with g = 0 must leave every output unchanged. (2⁻⁸, 1) lies just past the single-precision
// onset of the energy's linear continuation, which must still match.
TEST(ShellWork, CollapseBarrierEnergyClosedForm) {
  double constexpr kEnergyRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9 : 1e-4;
  std::array<Real2, 15> constexpr kStretches = {
      Real2{0.01_r, 0.01_r},
      Real2{0.3_r, 0.3_r},
      Real2{0.5_r, 0.5_r},
      Real2{0.8_r, 0.8_r},
      Real2{0.95_r, 0.95_r},
      Real2{1_r, 1_r},
      Real2{1.2_r, 1.2_r},
      Real2{2_r, 2_r},
      Real2{0.6_r, 1.1_r},
      Real2{0.5_r, 0.9_r},
      Real2{1.3_r, 0.7_r},
      Real2{0.05_r, 1_r},
      Real2{1_r, 0.01_r},
      Real2{0x1p-8_r, 1_r},
      Real2{1.5_r, 0.95_r}};
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (Real2 const& s : kStretches) {
      auto const s0 = static_cast<double>(s[0]);
      auto const s1 = static_cast<double>(s[1]);
      double const g = Max(1.0 / (s0 * s0) + 1.0 / (s1 * s1) - 2.0, 0.0);
      for (auto const& [cfg, refArea] :
           {std::pair{MakeStretchedInteriorConfig(s[0], s[1]), 0.5},
            std::pair{MakeStretchedEquilateralConfig(s[0], s[1]), std::numbers::sqrt3 / 4.0}}) {
        auto const barrier = CollapseBarrierContribution<kBS>(BroadcastConfig<kBS>(cfg));
        double const expected =
            static_cast<double>(kCollapseBarrierStiffness) * refArea * g * g * g;
        for (int b = 0; b < kBS; ++b) {
          if (g == 0.0) {
            ExpectZeroLane(barrier, b);
          } else {
            EXPECT_NEAR(expected, barrier.energy[b], kEnergyRelTol * expected);
          }
        }
      }
    }
  });
}

TEST(ShellWork, CollapseBarrierOutputModes) {
  ShellFdOptions options;
  options.membraneCollapseBarrierStiffness = kCollapseBarrierStiffness;
  for (auto const& cfg : MakeCompressedConfigs()) {
    RunSupportedFemShellRodBatchSizes(
        [&]<int kBS>() { VerifyShellOutputModes<kBS>(BroadcastConfig<kBS>(cfg), options); });
  }
}

// Inactive lanes must be unaffected by active neighbors.
TEST(ShellWork, CollapseBarrierInactiveUnderTensionBesideCompressedLanes) {
  auto const biaxial = MakeStretchedInteriorConfig(1.3_r, 1.1_r);
  auto const compressed = MakeStretchedInteriorConfig(0.7_r, 0.8_r);
  std::array<ShellStencilConfig const*, kDefaultFemBatchSize> mixed{};
  for (int b = 0; b < kDefaultFemBatchSize; ++b) {
    mixed[b] = (b % 2 == 0) ? &compressed : &biaxial;
  }
  auto const barrier = CollapseBarrierContribution<kDefaultFemBatchSize>(mixed);
  for (int b = 0; b < kDefaultFemBatchSize; ++b) {
    if (b % 2 == 0) {
      EXPECT_GT(barrier.energy[b], 0.0);
    } else {
      ExpectZeroLane(barrier, b);
    }
  }
}

// The near-collapse cases (smallest stretch 2⁻⁷ or 2⁻¹⁰) straddle the onset of saturation in single
// precision. They need steps far below their collapsed extent (powers of two keep the perturbed
// near-unit displacements exact) and a small stiffness, so that the squared norms of the compared
// gradients can't overflow.
TEST(ShellWork, CollapseBarrierEnergyResidualFd) {
  std::array<ShellStencilConfig, 3> const nearCollapse = {
      MakeStretchedInteriorConfig(1_r, 0x1p-7_r),
      MakeStretchedInteriorConfig(0.5_r, 0x1p-10_r, 0x1p-13_r),
      MakeStretchedEquilateralConfig(0x1p-10_r, 0.5_r)};
  for (real const dampingFactor : {0_r, 3_r}) {
    ShellFdOptions options;
    options.checkResidualDResidual = false;
    options.membraneCollapseBarrierStiffness = kCollapseBarrierStiffness;
    options.stiffnessDampingFactor = dampingFactor;
    options.stageStartDispScale = 0.5_r;
    for (auto const& cfg : MakeCompressedConfigs()) {
      RunSupportedFemShellRodBatchSizes(
          [&]<int kBS>() { VerifyShellFdBroadcast<kBS>(cfg, options); });
    }
    options.fdStep = MOCHI_USE_DOUBLE_PRECISION ? 0x1p-20_r : 0x1p-17_r;
    options.membraneCollapseBarrierStiffness = 0x1p-12_r;
    for (auto const& cfg : nearCollapse) {
      RunSupportedFemShellRodBatchSizes(
          [&]<int kBS>() { VerifyShellFdBroadcast<kBS>(cfg, options); });
    }
  }
}

// The DRes contribution is the Gauss–Newton tangent 6kAg·∇g∇gᵀ. With barrier energy E = kAg³ and
// residual r = 3kAg²·∇g, this equals 2·r rᵀ / (3E).
TEST(ShellWork, CollapseBarrierGaussNewtonDResidual) {
  constexpr int kN = kBendingStencilDofs;
  real constexpr kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-8_r : 1e-4_r;
  auto const compressed = MakeCompressedConfigs();
  DynamicArray<ShellStencilConfig> cfgs(compressed.begin(), compressed.end());
  cfgs.push_back(MakeStretchedInteriorConfig(0.03_r, 0.03_r));
  for (bool const projectPsd : {false, true}) {
    RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
      for (auto const& cfg : cfgs) {
        auto const barrier =
            CollapseBarrierContribution<kBS>(BroadcastConfig<kBS>(cfg), {}, projectPsd);
        for (int b = 0; b < kBS; ++b) {
          ASSERT_GT(barrier.energy[b], 0.0);
          auto const r = GetLane(barrier.res, b);
          real const scale = static_cast<real>(2.0 / (3.0 * barrier.energy[b]));
          NdArray<real, kN * kN> expected MOCHI_NO_INIT;
          for (int i = 0; i < kN; ++i) {
            for (int j = 0; j < kN; ++j) {
              expected[i * kN + j] = scale * r[i] * r[j];
            }
          }
          ExpectNearL2(expected, GetLane(barrier.dres, b), kTol);
        }
      }
    });
  }
}

// Ordered by increasing g. The residual and tangent saturate near collapse (J ≤ 1e-10) in single
// precision only; exact collapse onto a line or a point (J = 0) saturates every term in both
// precisions. The energy keeps growing past force saturation, and while not fully collapsed, the
// saturated barrier must still push back. At J = 0, the residual vanishes regardless: a is
// quadratic in x, so ∂a/∂x has no component along the collapsed direction.
TEST(ShellWork, CollapseBarrierNearCollapse) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    double previousEnergy = 0.0;
    for (auto const& stretches :
         {Real2{1e-2_r, 1e-2_r},
          Real2{1e-3_r, 1e-3_r},
          Real2{1e-4_r, 1e-4_r},
          Real2{1e-5_r, 1e-5_r},
          Real2{1e-3_r, 1e-7_r},
          Real2{0_r, 1_r},
          Real2{0_r, 1e-3_r},
          Real2{0_r, 0_r}}) {
      bool const isFullyCollapsed = stretches[0] == 0_r;
      auto const cfg = MakeStretchedInteriorConfig(stretches[0], stretches[1]);
      auto const barrier = CollapseBarrierContribution<kBS>(BroadcastConfig<kBS>(cfg));
      for (int b = 0; b < kBS; ++b) {
        EXPECT_TRUE(IsFinite(barrier.energy[b]));
        for (real const v : GetLane(barrier.res, b)) {
          EXPECT_TRUE(IsFinite(v));
        }
        for (real const v : GetLane(barrier.dres, b)) {
          EXPECT_TRUE(IsFinite(v));
        }
        if (isFullyCollapsed) {
          EXPECT_GE(barrier.energy[b], previousEnergy);
        } else {
          EXPECT_GT(barrier.energy[b], previousEnergy);
          EXPECT_GT(Norm(GetLane(barrier.res, b)), 0_r);
          EXPECT_GT(Norm(GetLane(barrier.dres, b)), 0_r);
        }
      }
      if (!isFullyCollapsed) {
        previousEnergy = barrier.energy[kBS - 1];
      }
    }
  });
}

// The edges of a triangle that is almost collapsed onto a line are almost parallel, so their
// contributions to the stiffness nearly cancel. It has to stay PSD.
TEST(ShellWork, CollapseBarrierPsdNearCollapse) {
  auto cfg = MakeInteriorConfig();
  Real3 const direction{0.6_r, -0.8_r, 0_r};
  for (int n = 0; n < kBendingStencilNodes; ++n) {
    cfg.displacements[n] = (1e-3_r - 1_r) * Dot(direction, cfg.refPositions[n]) * direction;
  }
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    auto const barrier = CollapseBarrierContribution<kBS>(BroadcastConfig<kBS>(cfg));
    for (int b = 0; b < kBS; ++b) {
      EXPECT_GT(barrier.energy[b], 0.0);
      ExpectSymmetricPsd(GetLane(barrier.dres, b));
    }
  });
}

TEST(ShellWork, CollapseBarrierIndependentOfStiffnessDamping) {
  ExpectMembraneTermIndependentOfStiffnessDamping(
      &ShellFdOptions::membraneCollapseBarrierStiffness,
      kCollapseBarrierStiffness,
      MakeCompressedConfigs());
}

// ---------------------------------------------------------------------------
// Membrane strain stiffening k·Σᵢ⟨εᵢ⟩³
// ---------------------------------------------------------------------------

static constexpr real kStrainStiffeningStiffness = 200_r;

template <int kBS>
static ShellOutputs<kBS> StrainStiffeningContribution(
    std::array<ShellStencilConfig const*, kBS> const& cfgs,
    ShellFdOptions options = {},
    bool projectPsd = false) {
  return MembraneTermContribution<kBS>(
      &ShellFdOptions::membraneStrainStiffeningStiffness,
      kStrainStiffeningStiffness,
      cfgs,
      options,
      projectPsd);
}

static std::array<ShellStencilConfig, 5> MakeStretchedConfigs() {
  return {
      MakeStretchedInteriorConfig(1.2_r, 1.1_r),
      MakeStretchedInteriorConfig(1.3_r, 0.75_r),
      MakeStretchedInteriorConfig(1.2_r, 0.9_r, 0.1_r),
      MakeStretchedEquilateralConfig(1.2_r, 1.2_r),
      MakeStretchedEquilateralConfig(1.3_r, 0.8_r, 0.1_r)};
}

// Homogeneous in-plane principal stretches (s₀, s₁) give the energy k·A·Σᵢ⟨εᵢ⟩³ for reference area
// A and principal Green–Lagrange strains εᵢ = ½(sᵢ² − 1). Cases without stretch must leave every
// output unchanged.
TEST(ShellWork, StrainStiffeningEnergyClosedForm) {
  double constexpr kEnergyRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9 : 1e-4;
  std::array<Real2, 10> constexpr kStretches = {
      Real2{1.2_r, 0.7_r},
      Real2{1.3_r, 0.75_r},
      Real2{1.5_r, 1.5_r},
      Real2{2_r, 0.4_r},
      Real2{0.7_r, 1.1_r},
      Real2{1.05_r, 1_r},
      Real2{1.0001_r, 0.9999_r},
      Real2{0.9_r, 0.9_r},
      Real2{0.95_r, 0.7_r},
      Real2{1_r, 1_r}};
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (Real2 const& s : kStretches) {
      double strainSum = 0.0;
      for (real const si : s) {
        double const e = Max(0.5 * (Sqr(static_cast<double>(si)) - 1.0), 0.0);
        strainSum += e * e * e;
      }
      for (auto const& [cfg, refArea] :
           {std::pair{MakeStretchedInteriorConfig(s[0], s[1]), 0.5},
            std::pair{MakeStretchedEquilateralConfig(s[0], s[1]), std::numbers::sqrt3 / 4.0}}) {
        auto const stiffening = StrainStiffeningContribution<kBS>(BroadcastConfig<kBS>(cfg));
        double const expected =
            static_cast<double>(kStrainStiffeningStiffness) * refArea * strainSum;
        for (int b = 0; b < kBS; ++b) {
          if (expected == 0.0) {
            ExpectZeroLane(stiffening, b);
          } else {
            EXPECT_NEAR(expected, stiffening.energy[b], kEnergyRelTol * expected);
          }
        }
      }
    }
  });
}

// Permuting the nodes of a sheared triangle stretched along oblique axes changes the covariant
// components of its metric and strain, but not the energy. Its residual and stiffness follow, since
// the FD tests check that they are its exact derivatives.
TEST(ShellWork, StrainStiffeningEnergyInvariantUnderCentralNodePermutations) {
  auto cfg = MakeInteriorConfig();
  Real3 const axis0{0.8_r, 0.6_r, 0_r};
  Real3 const axis1{-0.6_r, 0.8_r, 0_r};
  Real2 const stretches{1.3_r, 0.75_r};
  for (int n = 0; n < kBendingStencilNodes; ++n) {
    auto& position = cfg.refPositions[n];
    position = Real3{1.3_r * position[0] + 0.4_r * position[1], 0.7_r * position[1], position[2]};
    cfg.displacements[n] = (stretches[0] - 1_r) * Dot(axis0, position) * axis0 +
        (stretches[1] - 1_r) * Dot(axis1, position) * axis1;
  }

  real constexpr kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9_r : 1e-4_r;
  OutputConfig constexpr kEnergyOnly{.energy = true, .residual = false, .dresidual = false};
  ShellFdOptions options;
  options.membraneLambda = 0_r;
  options.membraneMu = 0_r;
  options.bendingAlpha = 0_r;
  options.bendingBeta = 0_r;
  options.membraneStrainStiffeningStiffness = kStrainStiffeningStiffness;
  double const referenceEnergy =
      RunShell(ShellHarness<1>(BroadcastConfig<1>(cfg), options), kEnergyOnly).energy[0];
  EXPECT_NE(referenceEnergy, 0.0);

  std::array<int, kTriangleNodes> permutation = {0, 1, 2};
  while (std::ranges::next_permutation(permutation).found) {
    auto const permutedCfg = PermuteCentralNodes(cfg, permutation);
    ShellHarness<1> const permutedHarness(BroadcastConfig<1>(permutedCfg), options);
    ExpectNearEnergy(referenceEnergy, RunShell(permutedHarness, kEnergyOnly).energy[0], kTol);
  }
}

TEST(ShellWork, StrainStiffeningOutputModes) {
  ShellFdOptions options;
  options.membraneStrainStiffeningStiffness = kStrainStiffeningStiffness;
  for (auto const& cfg : MakeStretchedConfigs()) {
    RunSupportedFemShellRodBatchSizes(
        [&]<int kBS>() { VerifyShellOutputModes<kBS>(BroadcastConfig<kBS>(cfg), options); });
  }
}

// Inactive lanes must be unaffected by active neighbors.
TEST(ShellWork, StrainStiffeningInactiveUnderCompressionBesideStretchedLanes) {
  auto const compressed = MakeStretchedInteriorConfig(0.7_r, 0.8_r);
  auto const stretched = MakeStretchedInteriorConfig(1.3_r, 0.8_r);
  std::array<ShellStencilConfig const*, kDefaultFemBatchSize> mixed{};
  for (int b = 0; b < kDefaultFemBatchSize; ++b) {
    mixed[b] = (b % 2 == 0) ? &stretched : &compressed;
  }
  auto const stiffening = StrainStiffeningContribution<kDefaultFemBatchSize>(mixed);
  for (int b = 0; b < kDefaultFemBatchSize; ++b) {
    if (b % 2 == 0) {
      EXPECT_GT(stiffening.energy[b], 0.0);
    } else {
      ExpectZeroLane(stiffening, b);
    }
  }
}

// The stiffness is exact, so both finite-difference checks apply, including with compressed lanes
// beside stretched ones. Bending is disabled because its stiffness omits the geometric part.
TEST(ShellWork, StrainStiffeningFd) {
  auto const stretched = MakeStretchedConfigs();
  auto const compressed = MakeStretchedInteriorConfig(0.7_r, 0.8_r);
  for (real const svkScale : {0_r, 1_r}) {
    for (real const dampingFactor : {0_r, 3_r}) {
      ShellFdOptions options;
      options.membraneLambda = svkScale * kMembraneLambda;
      options.membraneMu = svkScale * kMembraneMu;
      options.bendingAlpha = 0_r;
      options.bendingBeta = 0_r;
      options.membraneStrainStiffeningStiffness = kStrainStiffeningStiffness;
      options.stiffnessDampingFactor = dampingFactor;
      options.stageStartDispScale = 0.5_r;
      RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
        for (auto const& cfg : stretched) {
          VerifyShellFdBroadcast<kBS>(cfg, options);
        }
        if constexpr (kBS > 1) {
          std::array<ShellStencilConfig const*, kBS> mixed{};
          for (int b = 0; b < kBS; ++b) {
            mixed[b] = (b % 2 == 0) ? &stretched[(b / 2) % isize(stretched)] : &compressed;
          }
          VerifyShellFd<kBS>(mixed, options);
        }
      });
    }
  }
}

// The collapse barrier, which is on by default, adds its stress after the stiffening stress.
// Stretching one direction and compressing the other activates both. Only the residual is checked,
// because the barrier's stiffness is approximate.
TEST(ShellWork, StrainStiffeningWithCollapseBarrierEnergyResidualFd) {
  ShellFdOptions options;
  options.checkResidualDResidual = false;
  options.membraneCollapseBarrierStiffness = kCollapseBarrierStiffness;
  options.membraneStrainStiffeningStiffness = kStrainStiffeningStiffness;
  for (auto const& cfg :
       {MakeStretchedInteriorConfig(1.3_r, 0.6_r),
        MakeStretchedEquilateralConfig(0.6_r, 1.3_r, 0.1_r)}) {
    RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
      auto const lanes = BroadcastConfig<kBS>(cfg);
      auto const barrier = CollapseBarrierContribution<kBS>(lanes);
      auto const stiffening = StrainStiffeningContribution<kBS>(lanes);
      for (int b = 0; b < kBS; ++b) {
        EXPECT_GT(barrier.energy[b], 0.0);
        EXPECT_GT(stiffening.energy[b], 0.0);
      }
      VerifyShellFd<kBS>(lanes, options);
    });
  }
}

TEST(ShellWork, StrainStiffeningIndependentOfStiffnessDamping) {
  ExpectMembraneTermIndependentOfStiffnessDamping(
      &ShellFdOptions::membraneStrainStiffeningStiffness,
      kStrainStiffeningStiffness,
      MakeStretchedConfigs());
}

// The exact stiffness is PSD at any stretch, including where it dominates the SVK stiffness, and so
// is the full stiffness with the projected geometric part.
TEST(ShellWork, StrainStiffeningDResidualPsd) {
  auto const stretched = MakeStretchedConfigs();
  DynamicArray<ShellStencilConfig> cfgs(stretched.begin(), stretched.end());
  cfgs.push_back(MakeStretchedInteriorConfig(2_r, 0.4_r, 0.1_r));
  cfgs.push_back(MakeStretchedEquilateralConfig(1.8_r, 1.6_r, 0.1_r));
  auto const expectPsd = [](auto const& dres) {
    ASSERT_GT(Norm(dres), 0_r);
    ExpectSymmetricPsd(dres);
  };
  ShellFdOptions options;
  options.membraneStrainStiffeningStiffness = kStrainStiffeningStiffness;
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (auto const& cfg : cfgs) {
      auto const stiffening = StrainStiffeningContribution<kBS>(BroadcastConfig<kBS>(cfg));
      auto const projected = RunShell(
          ShellHarness<kBS>(BroadcastConfig<kBS>(cfg), options),
          {.energy = false, .residual = false, .dresidual = true},
          /*projectPsd*/ true);
      for (int b = 0; b < kBS; ++b) {
        expectPsd(GetLane(stiffening.dres, b));
        expectPsd(GetLane(projected.dres, b));
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Shell plasticity
// ---------------------------------------------------------------------------

namespace {
// Stiffness of the plasticity tests.
struct TestStiffness {
  Matrix3x3r K;

  template <class V>
  NdArray<V, 3> operator*(NdArray<V, 3> const& z) const {
    NdArray<V, 3> out{};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        out[i] += V{K[i][j]} * z[j];
      }
    }
    return out;
  }

  template <class V>
  V NormSqr(NdArray<V, 3> const& z) const {
    return Dot(z, *this * z);
  }
};

// Energy, resultant and tangent of a mode.
template <int kBS>
struct LocalResponse {
  BatchReal<kBS> energy;
  BatchReal3<kBS> resultant;
  BatchReal3x3<kBS> tangent;
};
} // namespace

template <int kBS>
[[nodiscard]] static LocalResponse<kBS> ComputeLocalResponse(
    BatchReal3<kBS> const& strain,
    TestStiffness const& stiffness,
    BatchShellPlasticity<kBS> const* plasticity,
    BatchReal3<kBS> const* stageStartStrain = nullptr,
    real dampingFactor = 0_r) {
  using V = BatchReal<kBS>;
  auto const response = ComputeModeResponse<kBS, 3>(
      strain, stageStartStrain, dampingFactor, stiffness, plasticity, /*evalEnergy*/ true);
  auto const n = stiffness * response.direction;
  LocalResponse<kBS> out{
      .energy = response.energy, .resultant = stiffness * response.elasticStrain, .tangent = {}};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      V const k{stiffness.K[i][j]};
      out.tangent[i][j] = response.isotropic * k + response.radial * (k - n[i] * n[j]);
    }
  }
  return out;
}

// Scalar oracle in one mode with a unit stiffness. With W_y = ½, the initial yield radius is 1.
// From pₙ = 0, loading to k = 1.5 flows by d = 0.5/(1 + H); unloading to k = 0 is elastic; reverse
// loading to k = -1.5 yields again only beyond the hardened radius 1 + H·a. Without hardening,
// W = ½(r − d)² + d is 1.5 at r = 2, d = 1. With φ = ½ (H = 1), the reverse load reaches the
// hardened radius 1.25 at k = -1, flows by d = 0.25 back to p = 0, and its moment -1.5 exceeds that
// of the forward load.
TEST(ShellPlasticResponse, ScalarOracle) {
  using V = BatchReal<1>;
  TestStiffness const identity{Eye<3, real>()};
  real const kTol = 1e-5_r;
  struct Step {
    real k;
    real moment;
    real plasticStrain;
    double energy;
  };
  struct Case {
    real postYieldStiffnessFraction;
    std::array<Step, 3> steps;
  };
  Case const cases[] = {
      {.postYieldStiffnessFraction = 0_r,
       .steps =
           {{{1.5_r, 1_r, 0.5_r, 1.0}, {0_r, -0.5_r, 0.5_r, 0.125}, {-1.5_r, -1_r, -0.5_r, 1.5}}}},
      {.postYieldStiffnessFraction = 0.5_r,
       .steps =
           {{{1.5_r, 1.25_r, 0.25_r, 1.0625},
             {0_r, -0.25_r, 0.25_r, 0.03125},
             {-1.5_r, -1.5_r, 0_r, 1.46875}}}},
  };
  for (auto const& [phi, steps] : cases) {
    auto plasticity = BroadcastPlasticity<1>(0.5_r, phi, {});
    for (auto const& step : steps) {
      BatchReal3<1> const strain{V{step.k}, V{0_r}, V{0_r}};
      auto const response = ComputeLocalResponse<1>(strain, identity, &plasticity);
      plasticity = ReturnPlasticState<1, 3>(strain, identity, plasticity);
      EXPECT_NEAR(step.moment, response.resultant[0][0], kTol);
      EXPECT_NEAR(0_r, response.resultant[2][0], kTol);
      EXPECT_NEAR(step.energy, response.energy[0], kTol);
      EXPECT_NEAR(step.plasticStrain, plasticity.plasticStrain[0][0], kTol);
    }
  }
}

// Trial elastic strains q = t·d from a hardened plastic state, on both sides of the yield surface
// |t| = 1, away from it, with and without hardening. The stiffness couples the strains.
static constexpr real kPlasticTrialScales[] = {0.3_r, 0.9_r, -0.7_r, 1.2_r, 3_r, -2_r};
static constexpr int kNumPlasticTrialScales = isize(kPlasticTrialScales);
static constexpr Real3 kPlasticCurvatureStrain{-0.3_r, 0.4_r, 0.5_r};
static constexpr TestStiffness kPlasticStiffness{
    {Real3{2_r, 0.5_r, -0.3_r}, Real3{0.5_r, 1_r, 0.2_r}, Real3{-0.3_r, 0.2_r, 1.5_r}}};
static constexpr real kPostYieldStiffnessFractions[] = {0_r, 0.3_r};

TEST(ShellPlasticity, GatherZeroPadsPartialBatch) {
  std::array const strains = {Real3{1_r, 2_r, 3_r}, Real3{4_r, 5_r, 6_r}};
  std::array const accumulated = {7_r, 8_r};
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    NdArray<int, kBS> indices;
    for (int b = 0; b < kBS; ++b) {
      indices[b] = (b + 1) % 2;
    }
    auto const batch = GatherPlasticity<kBS, 3>(
        0.5_r, 0.3_r, Flatten(MakeConstSpan(strains)), MakeConstSpan(accumulated), indices);
    for (int b = 0; b < BatchReal<kBS>::kSize; ++b) {
      bool const active = b < kBS;
      EXPECT_EQ(active ? strains[indices[b]] : Real3{}, GetLane(batch.plasticStrain, b));
      EXPECT_EQ(active ? accumulated[indices[b]] : 0_r, batch.accumulatedPlasticStrain[b]);
    }
  });
}

// The scalar oracle's unit-stiffness mode, just beyond the initial yield radius of one.
TEST(ShellPlasticResponse, YieldLimits) {
  using V = BatchReal<1>;
  real constexpr kStrain = 1_r + 2e-4_r;
  real constexpr kTol = 32_r * std::numeric_limits<real>::epsilon();
  BatchReal3<1> const strain{V{kStrain}, V{0_r}, V{0_r}};
  TestStiffness const identity{Eye<3, real>()};
  for (real const phi : kPostYieldStiffnessFractions) {
    auto const response = [&](real yieldEnergy) {
      auto const plasticity = BroadcastPlasticity<1>(yieldEnergy, phi, {});
      return ComputeLocalResponse<1>(strain, identity, &plasticity);
    };
    EXPECT_NEAR(0.5_r * Sqr(kStrain), response(std::numeric_limits<real>::max()).energy[0], kTol);
    EXPECT_NEAR(phi, response(0.5_r).tangent[0][0][0], kTol);
  }
}

// Incremental potential min_γ≥0 ½(r − γ)² + R·γ + ½H·γ² of a trial norm r, by golden-section
// search.
static double MinimizeIncrementalPotential(double r, double R, double H) {
  auto const f = [&](double g) { return 0.5 * Sqr(r - g) + R * g + 0.5 * H * Sqr(g); };
  double lo = 0.0;
  double hi = Max(r, 0.0);
  double const kInvPhi = 0.5 * (std::sqrt(5.0) - 1.0);
  for (int i = 0; i < 200; ++i) {
    double const a = hi - kInvPhi * (hi - lo);
    double const b = lo + kInvPhi * (hi - lo);
    if (f(a) < f(b)) {
      hi = b;
    } else {
      lo = a;
    }
  }
  return f(0.5 * (lo + hi));
}

template <int kBS>
static void VerifyPlasticResponse(int scaleOffset, real postYieldStiffnessFraction) {
  using V = BatchReal<kBS>;
  using V3 = BatchReal3<kBS>;
  real constexpr kEps = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-3_r;
  real constexpr kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 2e-3_r;
  real constexpr kDampingFactor = 3_r;
  TestStiffness const& stiffness = kPlasticStiffness;
  Real3 constexpr kDirection{0.4_r, 0.25_r, -0.3_r};
  real const phi = postYieldStiffnessFraction;
  real const H = plasticity::HardeningModulus(phi);

  // The committed yield radius Rₙ = √(2W_y) + H·aₙ is the norm of the direction, half of it from
  // hardening.
  real const radius = Sqrt(stiffness.NormSqr(kDirection));
  real const accumulated = 0.5_r * radius;
  real const yieldEnergy = 0.5_r * Sqr(radius - H * accumulated);
  auto const plasticity =
      BroadcastPlasticity<kBS>(yieldEnergy, phi, kPlasticCurvatureStrain, accumulated);
  alignas(alignof(V)) real staging[V::kSize]{};
  for (int b = 0; b < kBS; ++b) {
    staging[b] = kPlasticTrialScales[(b + scaleOffset) % kNumPlasticTrialScales];
  }
  V const t = Load<V>(staging);
  V3 direction;
  for (int c = 0; c < 3; ++c) {
    direction[c] = V{kDirection[c]};
  }
  V3 const strain = plasticity.plasticStrain + t * direction;

  auto const response = [&](V3 const& z) {
    return ComputeLocalResponse<kBS>(z, stiffness, &plasticity);
  };
  auto const base = response(strain);
  auto const returned = ReturnPlasticState<kBS, 3>(strain, stiffness, plasticity);
  auto const flow = returned.plasticStrain - plasticity.plasticStrain;
  V const work = Dot(base.resultant, flow);
  V const returnedNorm = Sqrt(stiffness.NormSqr(strain - returned.plasticStrain));
  for (int b = 0; b < kBS; ++b) {
    real const trialNorm = Abs(t[b]) * radius;
    double const expectedEnergy = MinimizeIncrementalPotential(trialNorm, radius, H);
    EXPECT_NEAR(expectedEnergy, base.energy[b], kTol * Max(expectedEnergy, double{Sqr(radius)}));

    // The return reaches the hardened yield surface, or stays within it, and dissipates.
    real const returnedRadius = Sqrt(2_r * yieldEnergy) + H * returned.accumulatedPlasticStrain[b];
    EXPECT_NEAR(Abs(t[b]) > 1_r ? returnedRadius : trialNorm, returnedNorm[b], kTol * radius);
    EXPECT_GE(work[b], 0_r);
    EXPECT_GE(returned.accumulatedPlasticStrain[b], accumulated);
  }

  // Resultant and tangent, against finite differences of the energy and the resultant.
  for (int c = 0; c < 3; ++c) {
    V3 plus = strain;
    V3 minus = strain;
    plus[c] += V{kEps};
    minus[c] -= V{kEps};
    auto const responsePlus = response(plus);
    auto const responseMinus = response(minus);
    for (int b = 0; b < kBS; ++b) {
      real const energyFd = (responsePlus.energy[b] - responseMinus.energy[b]) / (2_r * kEps);
      EXPECT_NEAR_TOL(energyFd, base.resultant[c][b], kTol * Max(Abs(energyFd), 1_r));
      for (int i = 0; i < 3; ++i) {
        real const resultantFd =
            (responsePlus.resultant[i][b] - responseMinus.resultant[i][b]) / (2_r * kEps);
        EXPECT_NEAR_TOL(resultantFd, base.tangent[i][c][b], kTol * Max(Abs(resultantFd), 1_r));
      }
    }
  }

  // At the returned state, whose trial norm is on the hardened yield surface up to rounding, the
  // tangent is elastic, to predict the elastic unloading that follows.
  auto const atReturned = ComputeLocalResponse<kBS>(strain, stiffness, &returned);
  for (int b = 0; b < kBS; ++b) {
    for (int i = 0; i < 3; ++i) {
      ExpectNearL2(stiffness.K[i], GetLane(atReturned.tangent[i], b), kTol);
    }
  }

  // The tangent is PSD, with the fraction φ of the elastic stiffness along continued radial
  // loading.
  auto const quadraticForm = [&](V3 const& x) { return Dot(x, DotMatVec(base.tangent, x)); };
  V const radial = quadraticForm(strain - plasticity.plasticStrain);
  V const transverse = quadraticForm(V3{V{-0.2_r}, V{0.7_r}, V{0.1_r}});
  for (int b = 0; b < kBS; ++b) {
    EXPECT_GE(transverse[b], 0_r);
    EXPECT_NEAR(
        (Abs(t[b]) > 1_r ? phi : 1_r) * Sqr(radius * t[b]),
        radial[b],
        kTol * Sqr(radius) * Max(Sqr(t[b]), 1_r));
  }

  // Stiffness damping acts on the elastic strain. With M₀ the resultant at the stage start,
  // returned from the same committed state, it adds f·(M − M₀) to the resultant.
  V3 const stageStartStrain = plasticity.plasticStrain - V{0.6_r} * t * direction;
  auto const stageStart = response(stageStartStrain);
  auto const damped =
      ComputeLocalResponse<kBS>(strain, stiffness, &plasticity, &stageStartStrain, kDampingFactor);
  auto const expectedResultant =
      base.resultant + V{kDampingFactor} * (base.resultant - stageStart.resultant);
  V const expectedEnergy = base.energy +
      V{kDampingFactor} *
          (base.energy - stageStart.energy - Dot(stageStart.resultant, strain - stageStartStrain));
  for (int b = 0; b < kBS; ++b) {
    ExpectNearL2(GetLane(expectedResultant, b), GetLane(damped.resultant, b), kTol);
    EXPECT_NEAR(expectedEnergy[b], damped.energy[b], kTol * expectedEnergy[b]);
    for (int i = 0; i < 3; ++i) {
      ExpectNearL2(
          (1_r + kDampingFactor) * GetLane(base.tangent[i], b),
          GetLane(damped.tangent[i], b),
          kTol);
    }
  }
}

TEST(ShellPlasticResponse, Fd) {
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    for (real const phi : kPostYieldStiffnessFractions) {
      for (int offset = 0; offset < kNumPlasticTrialScales; ++offset) {
        VerifyPlasticResponse<kBS>(offset, phi);
      }
    }
  });
}

// Bending-only options with plasticity, so that its response dominates the finite differences.
static ShellFdOptions MakePlasticBendingFdOptions(real yieldEnergyDensity) {
  ShellFdOptions options;
  options.membraneLambda = 0_r;
  options.membraneMu = 0_r;
  // In single precision, the rounding error (∝ 1/step) of some configs and the truncation error
  // (∝ step²) of others, where the plastic energy ∝ |κ − κₚ,ₙ|_𝔻 curves strongly, balance near this
  // step.
  options.fdStep = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 2e-3_r;
  options.bendingYieldEnergyDensity = yieldEnergyDensity;
  // Far from the configs' curvatures, the hardened moment ∝ φ·|κ − κₚ,ₙ|_𝔻 of a plastic curvature
  // strain would amplify the rounding of κ into energy noise beyond the finite-difference
  // tolerance.
  options.plasticCurvatureStrain = 0.1_r * kPlasticCurvatureStrain;
  return options;
}

// Small enough for every config to yield.
static constexpr real kSmallBendingYieldEnergy = 1e-4_r;

// Finite differences resolve the energy of a stiffness-damped plastic mode only in double
// precision. While it yields, its elastic strain changes little over the stage, so damping
// multiplies the truncation error by 1 + factor but hardly the force.
// ShellPlasticResponse.Fd checks the damped resultant and tangent without finite differences, in
// both precisions.
static constexpr bool CanDifferentiateEnergy(real dampingFactor) {
  return MOCHI_USE_DOUBLE_PRECISION || dampingFactor == 0_r;
}

TEST(ShellPlasticity, BendingEnergyResidualFd) {
  for (real const phi : kPostYieldStiffnessFractions) {
    SCOPED_TRACE(phi);
    for (real const dampingFactor : {0_r, 3_r}) {
      SCOPED_TRACE(dampingFactor);
      if (!CanDifferentiateEnergy(dampingFactor)) {
        continue;
      }
      auto options = MakePlasticBendingFdOptions(kSmallBendingYieldEnergy);
      options.checkResidualDResidual = false;
      options.bendingPostYieldStiffnessFraction = phi;
      options.stiffnessDampingFactor = dampingFactor;
      options.stageStartDispScale = 0.5_r;
      VerifyShellFdCanonicalConfigs(options);
      VerifyShellFdMixedLanes(options);
    }
  }
}

// At fixed geometry the material tangent pulls back through the same curvature Jacobian as
// the elastic residual, so its radial correction is a rank-one update in nodal coordinates.
TEST(ShellPlasticity, YieldedBendingMaterialTangent) {
  constexpr int kN = kBendingStencilDofs;
  OutputConfig constexpr kAll{.energy = true, .residual = true, .dresidual = true};
  ShellFdOptions options;
  options.membraneLambda = 0_r;
  options.membraneMu = 0_r;
  for (auto const& cfg : MakeHelperConfigs()) {
    auto const& X = cfg.refPositions;
    real const area = 0.5_r * Norm(Cross(X[1] - X[0], X[2] - X[0]));
    ShellHarness<1> h(BroadcastConfig<1>(cfg), options);
    auto const elastic = RunShell(h, kAll);
    real const energy = static_cast<real>(elastic.energy[0]);
    ASSERT_GT(energy, 0_r);
    auto const force = GetLane(elastic.res, 0);
    // Damping from the current state scales the tangent.
    h.stageStartDisp = h.baseDisp;
    for (real const dampingFactor : {0_r, 3_r}) {
      h.fdOptions.stiffnessDampingFactor = dampingFactor;
      for (real const phi : kPostYieldStiffnessFractions) {
        // Yields at 1/√2 of the elastic strain.
        h.bendingPlasticity = BroadcastPlasticity<1>(0.5_r * energy / area, phi, {});
        auto const yielded = RunShell(h, kAll);
        real const radial = (1_r - phi) / kSqrt2;
        auto expected = (phi + radial) * GetLane(elastic.dres, 0);
        real const correction = radial / (2_r * energy);
        for (int i = 0; i < kN; ++i) {
          for (int j = 0; j < kN; ++j) {
            expected[i * kN + j] -= correction * force[i] * force[j];
          }
        }
        expected *= 1_r + dampingFactor;
        ExpectNearL2(
            expected, GetLane(yielded.dres, 0), 100_r * std::numeric_limits<real>::epsilon());
      }
    }
  }
}

TEST(ShellPlasticity, BendingOutputModes) {
  auto const interior = MakeEquilateralConfig();
  auto const boundary = MakeBoundaryNode3Missing();
  for (real const yieldEnergy : {kSmallBendingYieldEnergy, 1e6_r}) {
    for (real const dampingFactor : {0_r, 3_r}) {
      auto options = MakePlasticBendingFdOptions(yieldEnergy);
      options.membraneLambda = kMembraneLambda;
      options.membraneMu = kMembraneMu;
      options.stiffnessDampingFactor = dampingFactor;
      options.stageStartDispScale = 0.5_r;
      RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
        VerifyShellOutputModes<kBS>(BroadcastConfig<kBS>(interior), options);
        VerifyShellOutputModes<kBS>(BroadcastConfig<kBS>(boundary), options);
      });
    }
  }
}

// Accumulated plastic curvature strain of the return configs, which hardens them by a fraction of
// the yield radius of kSmallBendingYieldEnergy.
static constexpr real kAccumulatedPlasticCurvatureStrain = 3e-3_r;

// Small enough for the membrane of every config to yield, from kPlasticMembraneStrain.
static constexpr real kSmallMembraneYieldEnergy = 1e-6_r;
static constexpr Real3 kPlasticMembraneStrain{-0.005_r, 0.015_r, 0.025_r};
// Hardens the membrane by half the yield radius of kSmallMembraneYieldEnergy, times H.
static real const kAccumulatedPlasticMembraneStrain = 0.5_r * Sqrt(2_r * kSmallMembraneYieldEnergy);

// Membrane-only options with plasticity, so that its response dominates the finite differences.
static ShellFdOptions MakePlasticMembraneFdOptions(real yieldEnergyDensity) {
  ShellFdOptions options;
  options.bendingAlpha = 0_r;
  options.bendingBeta = 0_r;
  options.membraneYieldEnergyDensity = yieldEnergyDensity;
  options.plasticMembraneStrain = kPlasticMembraneStrain;
  return options;
}

enum class PlasticModes { Membrane, Bending, Both };
static constexpr PlasticModes kAllPlasticModes[] = {
    PlasticModes::Membrane,
    PlasticModes::Bending,
    PlasticModes::Both};

// Options with plasticity of @p modes, with the yield energy densities of the plastic FD options
// scaled by @p yieldEnergyScale, and full membrane and bending elasticity.
static ShellFdOptions
MakePlasticFdOptions(PlasticModes modes, real yieldEnergyScale, real postYieldStiffnessFraction) {
  ShellFdOptions options;
  if (modes != PlasticModes::Membrane) {
    options = MakePlasticBendingFdOptions(yieldEnergyScale * kSmallBendingYieldEnergy);
    options.bendingPostYieldStiffnessFraction = postYieldStiffnessFraction;
    options.accumulatedPlasticCurvatureStrain = kAccumulatedPlasticCurvatureStrain;
    options.membraneLambda = kMembraneLambda;
    options.membraneMu = kMembraneMu;
  }
  if (modes != PlasticModes::Bending) {
    options.membraneYieldEnergyDensity = yieldEnergyScale * kSmallMembraneYieldEnergy;
    options.membranePostYieldStiffnessFraction = postYieldStiffnessFraction;
    options.plasticMembraneStrain = kPlasticMembraneStrain;
    options.accumulatedPlasticMembraneStrain = kAccumulatedPlasticMembraneStrain;
  }
  return options;
}

// Without yield and plastic strain, plasticity reproduces the elastic response, up to a constant
// energy with stiffness damping.
TEST(ShellPlasticity, MatchesElasticWithinYieldSurface) {
  OutputConfig constexpr kAll{.energy = true, .residual = true, .dresidual = true};
  auto const configs = MakeShellWorkFdConfigs();
  for (PlasticModes const modes : kAllPlasticModes) {
    SCOPED_TRACE(static_cast<int>(modes));
    for (real const dampingFactor : {0_r, 3_r}) {
      ShellFdOptions elastic;
      elastic.stiffnessDampingFactor = dampingFactor;
      elastic.stageStartDispScale = 0.5_r;
      ShellFdOptions plastic = elastic;
      if (modes != PlasticModes::Membrane) {
        plastic.bendingYieldEnergyDensity = 1e6_r;
        plastic.bendingPostYieldStiffnessFraction = 0.3_r;
      }
      if (modes != PlasticModes::Bending) {
        plastic.membraneYieldEnergyDensity = 1e9_r;
        plastic.membranePostYieldStiffnessFraction = 0.3_r;
      }
      RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
        for (auto const& cfg : configs) {
          auto const expected =
              RunShell(ShellHarness<kBS>(BroadcastConfig<kBS>(cfg), elastic), kAll);
          auto const actual = RunShell(ShellHarness<kBS>(BroadcastConfig<kBS>(cfg), plastic), kAll);
          for (int b = 0; b < kBS; ++b) {
            if (dampingFactor == 0_r) {
              ExpectNearEnergy(expected.energy[b], actual.energy[b]);
            }
            ExpectNearL2(GetLane(expected.res, b), GetLane(actual.res, b));
            ExpectNearL2(GetLane(expected.dres, b), GetLane(actual.dres, b));
          }
        }
      });
    }
  }
}

// The harness with the plastic state that the step from its committed state reaches at its
// displacement.
template <int kBS>
static ShellHarness<kBS> ReturnPlasticity(ShellHarness<kBS> h) {
  ShellFdOptions const& o = h.fdOptions;
  ReturnShellPlasticity<kBS>(
      h.stencilGlobalNodes,
      MakeConstSpan(h.meshNodes),
      h.baseDisp,
      o.membraneLambda,
      o.membraneMu,
      o.bendingAlpha,
      o.bendingBeta,
      h.membranePlasticity ? &*h.membranePlasticity : nullptr,
      h.bendingPlasticity ? &*h.bendingPlasticity : nullptr);
  return h;
}

template <int kBS>
static void ExpectNearPlasticState(
    BatchShellPlasticity<kBS> const& expected,
    BatchShellPlasticity<kBS> const& actual,
    int b) {
  ExpectNearL2(GetLane(expected.plasticStrain, b), GetLane(actual.plasticStrain, b), 1e-5_r);
  EXPECT_NEAR(
      expected.accumulatedPlasticStrain[b],
      actual.accumulatedPlasticStrain[b],
      1e-6_r * Max(expected.accumulatedPlasticStrain[b], 1_r));
}

// The endpoint return reaches a plastic state at which the step's stress is elastic: the residual
// is unchanged, and returning again keeps it. Within the yield surface, it keeps the plastic state.
// The membrane and bending returns are independent.
TEST(ShellPlasticity, ReturnPlasticState) {
  OutputConfig constexpr kResidual{.energy = false, .residual = true, .dresidual = false};
  real constexpr kRoundingTol = 100_r * std::numeric_limits<real>::epsilon();
  auto const configs = MakeShellWorkFdConfigs();
  RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
    constexpr std::array kModeMembers = {
        &ShellHarness<kBS>::membranePlasticity, &ShellHarness<kBS>::bendingPlasticity};
    for (auto const& cfg : configs) {
      for (auto const [yieldEnergyScale, fraction] :
           {std::pair{1_r, 0_r}, std::pair{1_r, 0.3_r}, std::pair{1e14_r, 0.3_r}}) {
        bool const yields = yieldEnergyScale == 1_r;
        for (PlasticModes const modes : kAllPlasticModes) {
          SCOPED_TRACE(static_cast<int>(modes));
          ShellHarness<kBS> const h(
              BroadcastConfig<kBS>(cfg), MakePlasticFdOptions(modes, yieldEnergyScale, fraction));
          auto const returned = ReturnPlasticity(h);
          auto const twice = ReturnPlasticity(returned);
          // Far beyond yield, the elastic strain E − Eₚ loses the rounding of E, which is
          // proportional to the elastic stress at E.
          ShellHarness<kBS> elastic = h;
          for (auto const member : kModeMembers) {
            (elastic.*member).reset();
          }
          auto const before = RunShell(h, kResidual);
          auto const after = RunShell(returned, kResidual);
          auto const elasticRes = RunShell(elastic, kResidual);
          for (int b = 0; b < kBS; ++b) {
            EXPECT_LE(
                Norm(GetLane(before.res, b) - GetLane(after.res, b)),
                1e-3_r * Norm(GetLane(before.res, b)) +
                    kRoundingTol * Norm(GetLane(elasticRes.res, b)));
          }

          for (auto const member : kModeMembers) {
            if (!(h.*member)) {
              continue;
            }
            auto const& committed = *(h.*member);
            auto const& next = *(returned.*member);
            // Returning one mode alone matches returning it with the other.
            ShellHarness<kBS> alone = h;
            for (auto const other : kModeMembers) {
              if (other != member) {
                (alone.*other).reset();
              }
            }
            auto const returnedAlone = *(ReturnPlasticity(alone).*member);
            for (int b = 0; b < kBS; ++b) {
              ExpectNearPlasticState(next, *(twice.*member), b);
              EXPECT_EQ(GetLane(returnedAlone.plasticStrain, b), GetLane(next.plasticStrain, b));
              EXPECT_EQ(
                  returnedAlone.accumulatedPlasticStrain[b], next.accumulatedPlasticStrain[b]);
              if (yields) {
                EXPECT_GT(next.accumulatedPlasticStrain[b], committed.accumulatedPlasticStrain[b]);
                EXPECT_GT(
                    Norm(GetLane(next.plasticStrain, b) - GetLane(committed.plasticStrain, b)),
                    0_r);
              } else {
                EXPECT_EQ(GetLane(committed.plasticStrain, b), GetLane(next.plasticStrain, b));
                EXPECT_EQ(committed.accumulatedPlasticStrain[b], next.accumulatedPlasticStrain[b]);
              }
            }
          }
        }
      }
    }
  });
}

// Proportional loading of the membrane of a sheared triangle, rotated out of its plane, along a
// homogeneous Green–Lagrange strain t·D with |D|_C = 1, so that the trial norm is the distance of t
// from the amplitude tₚ of the plastic strain εₚ = tₚ·D. With the initial yield radius 1
// (W_y = ½), loading to t = 1.5, unloading to t = 0 and reverse loading to t = -1.5 follow the
// scalar oracle of ShellPlasticResponse.ScalarOracle: the endpoint return leaves the plastic
// strain amplitude tₚ = (1 − φ)·(t − 1) after the first load, and the hardened reverse load yields
// only beyond the grown yield surface. The energy of each pose is the incremental potential from
// the plastic state before it, and the plastic strain is stress-free.
//
// Stiffness damping with the factor f scales the force by 1 + f·(e − e₀)/e, for the elastic
// amplitudes e = t − tₚ at the end and e₀ at the start of the stage: plastic flow is not damped. It
// adds f·(W − W₀ − e₀·(t − t₀)) to the energy W, which vanishes with the damping force for a stage
// that starts at the pose, even beyond the yield surface of the committed state.
TEST(ShellPlasticity, MembraneProportionalLoadOracle) {
  real constexpr kLambda = -20_r; // Admissible: λ + μ > 0.
  real constexpr kMu = 50_r;
  real const kTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-9_r : 2e-4_r;
  Real2 d{1_r, -0.4_r};
  d /= Sqrt(kLambda * Sqr(d[0] + d[1]) + 2_r * kMu * (Sqr(d[0]) + Sqr(d[1])));
  real const cosRotation = Cos(0.6_r);
  real const sinRotation = Sin(0.6_r);

  ShellStencilConfig base = MakeBoundaryAllMissing();
  base.refPositions[0] = Real3{0.1_r, -0.2_r, 0_r};
  base.refPositions[1] = Real3{1.3_r, 0.1_r, 0_r};
  base.refPositions[2] = Real3{0.5_r, 0.7_r, 0_r};
  Real3 const e0 = base.refPositions[1] - base.refPositions[0];
  Real3 const e1 = base.refPositions[2] - base.refPositions[0];
  real const refArea = 0.5_r * Norm(Cross(e0, e1));
  // Displacements x − X, x = R·F·X with F = diag(√(1 + 2t·d₀), √(1 + 2t·d₁), 1), whose
  // Green–Lagrange strain is t·diag(d₀, d₁), and a rotation R about the x-axis.
  auto const atLoad = [&](real t) {
    ShellStencilConfig cfg = base;
    Real3 const f{Sqrt(1_r + 2_r * t * d[0]), Sqrt(1_r + 2_r * t * d[1]), 1_r};
    for (int n = 0; n < kTriangleNodes; ++n) {
      Real3 const& X = base.refPositions[n];
      Real3 const fX = f * X;
      Real3 const x{
          fX[0],
          cosRotation * fX[1] - sinRotation * fX[2],
          sinRotation * fX[1] + cosRotation * fX[2]};
      cfg.displacements[n] = x - X;
    }
    return cfg;
  };

  struct Step {
    real t;
    real plasticStrain;
    real accumulatedPlasticStrain;
    double energy;
  };
  struct Case {
    real postYieldStiffnessFraction;
    std::array<Step, 3> steps;
  };
  Case const cases[] = {
      {.postYieldStiffnessFraction = 0_r,
       .steps =
           {{{1.5_r, 0.5_r, 0.5_r, 1.0},
             {0_r, 0.5_r, 0.5_r, 0.125},
             {-1.5_r, -0.5_r, 1.5_r, 1.5}}}},
      {.postYieldStiffnessFraction = 0.5_r,
       .steps =
           {{{1.5_r, 0.25_r, 0.25_r, 1.0625},
             {0_r, 0.25_r, 0.25_r, 0.03125},
             {-1.5_r, 0_r, 0.5_r, 1.46875}}}},
  };
  OutputConfig constexpr kEnergyResidual{.energy = true, .residual = true, .dresidual = false};
  real constexpr kDampingFactor = 2_r;
  for (auto const& [phi, steps] : cases) {
    SCOPED_TRACE(phi);
    ShellFdOptions options = MakePlasticMembraneFdOptions(0.5_r);
    options.membraneLambda = kLambda;
    options.membraneMu = kMu;
    options.membranePostYieldStiffnessFraction = phi;
    options.plasticMembraneStrain = {};
    std::optional<BatchShellPlasticity<1>> state;
    ShellBatchVector<1> previousDisp{};
    real previousT = 0_r;
    real previousElastic = 0_r;
    for (auto const& step : steps) {
      SCOPED_TRACE(step.t);
      auto const cfg = atLoad(step.t);
      ShellHarness<1> harness(BroadcastConfig<1>(cfg), options);
      if (state) {
        harness.membranePlasticity = state;
      }
      auto const loaded = RunShell(harness, kEnergyResidual);
      EXPECT_NEAR(step.energy * refArea, loaded.energy[0], kTol * refArea);
      state = ReturnPlasticity(harness).membranePlasticity;
      EXPECT_NEAR(step.accumulatedPlasticStrain, state->accumulatedPlasticStrain[0], kTol);

      real const elastic = step.t - step.plasticStrain;
      auto const expectDamping = [&](ShellBatchVector<1> const& stageStartDisp,
                                     real elasticChange,
                                     double potential) {
        ShellHarness<1> damped = harness;
        damped.fdOptions.stiffnessDampingFactor = kDampingFactor;
        damped.stageStartDisp = stageStartDisp;
        auto const actual = RunShell(damped, kEnergyResidual);
        ExpectNearL2(
            (1_r + kDampingFactor * elasticChange / elastic) * GetLane(loaded.res, 0),
            GetLane(actual.res, 0),
            kTol);
        EXPECT_NEAR(
            (step.energy + kDampingFactor * potential) * refArea, actual.energy[0], kTol * refArea);
      };
      expectDamping(
          previousDisp,
          elastic - previousElastic,
          step.energy - 0.5 * Sqr(previousElastic) - previousElastic * (step.t - previousT));
      expectDamping(harness.baseDisp, 0_r, 0.0);
      previousDisp = harness.baseDisp;
      previousT = step.t;
      previousElastic = elastic;

      // The plastic strain is the stress-free strain.
      auto const restCfg = atLoad(step.plasticStrain);
      ShellHarness<1> rest(BroadcastConfig<1>(restCfg), options);
      rest.membranePlasticity = state;
      auto const atRest = RunShell(rest, kEnergyResidual);
      EXPECT_NEAR(0.0, atRest.energy[0], kTol * refArea);
      EXPECT_NEAR(0_r, Norm(GetLane(atRest.res, 0)), kTol);
    }
  }
}

// Energy → residual and residual → tangent, material and geometric, which is exact away from the
// yield surface.
TEST(ShellPlasticity, MembraneFd) {
  for (real const phi : kPostYieldStiffnessFractions) {
    SCOPED_TRACE(phi);
    for (real const dampingFactor : {0_r, 3_r}) {
      SCOPED_TRACE(dampingFactor);
      auto options = MakePlasticMembraneFdOptions(kSmallMembraneYieldEnergy);
      options.checkEnergyResidual = CanDifferentiateEnergy(dampingFactor);
      options.membranePostYieldStiffnessFraction = phi;
      options.accumulatedPlasticMembraneStrain = kAccumulatedPlasticMembraneStrain;
      options.stiffnessDampingFactor = dampingFactor;
      options.stageStartDispScale = 0.5_r;
      VerifyShellFdCanonicalConfigs(options);
      VerifyShellFdMixedLanes(options);
    }
  }
}

// The collapse barrier and strain stiffening stay elastic functions of the total strain, outside
// the return, with their usual forces and (for stiffening, exact) tangents.
TEST(ShellPlasticity, MembraneWithBarrierAndStrainStiffeningFd) {
  for (real const phi : kPostYieldStiffnessFractions) {
    SCOPED_TRACE(phi);
    auto options = MakePlasticMembraneFdOptions(kSmallMembraneYieldEnergy);
    options.membranePostYieldStiffnessFraction = phi;
    options.membraneStrainStiffeningStiffness = 0.1_r * kMembraneMu;
    options.checkEnergyResidual = false;
    VerifyShellFdCanonicalConfigs(options);
    options.membraneCollapseBarrierStiffness = 0.1_r * kMembraneMu;
    options.checkEnergyResidual = true;
    options.checkResidualDResidual = false;
    VerifyShellFdCanonicalConfigs(options);
  }
}

TEST(ShellPlasticity, MembraneOutputModes) {
  auto const interior = MakeEquilateralConfig();
  auto const boundary = MakeBoundaryNode3Missing();
  for (real const yieldEnergy : {kSmallMembraneYieldEnergy, 1e9_r}) {
    for (real const dampingFactor : {0_r, 3_r}) {
      auto options = MakePlasticMembraneFdOptions(yieldEnergy);
      options.bendingAlpha = kBendingAlpha;
      options.bendingBeta = kBendingBeta;
      options.stiffnessDampingFactor = dampingFactor;
      options.stageStartDispScale = 0.5_r;
      RunSupportedFemShellRodBatchSizes([&]<int kBS>() {
        VerifyShellOutputModes<kBS>(BroadcastConfig<kBS>(interior), options);
        VerifyShellOutputModes<kBS>(BroadcastConfig<kBS>(boundary), options);
      });
    }
  }
}
