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

#include "config.h"

#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/utils/batch_config.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/rand_utils.h>

#include <functional>

using namespace mochi;
using namespace mochi::fem;

namespace mochi_benchmark {

// -------------------------------------------------------------------------------------
// Constants
// -------------------------------------------------------------------------------------

static constexpr int kBatchSize = kDefaultFemBatchSize;
static constexpr int kDofs = kNumRodStencilDofs;

enum class BenchmarkMode { Objective, Residual, DresidualWithoutPsd, DresidualWithPsd, All };

// -------------------------------------------------------------------------------------
// Shared benchmark data: rod stencil with realistic parameters
// -------------------------------------------------------------------------------------

namespace {

struct RodWorkBenchmarkData {
  DynamicArray<Real3> meshNodes;
  DynamicArray<real> nodalMasses;
  DynamicArray<Real3> frameAxes;
  DynamicArray<Real3> referenceBendTwist;
  DynamicArray<int> l2gFlat;
  static constexpr real kAxialStiffness = 1e4_r;
  // The default RodMaterialParams::axialCollapseBarrierScale times kAxialStiffness.
  static constexpr real kAxialCollapseBarrierStiffness = 1e-3_r * kAxialStiffness;
  static constexpr Real2 kFlexuralStiffness = {1e-2_r, 1e-2_r};
  static constexpr real kTorsionalStiffness = 5e-3_r;
  static constexpr Real3 kGravity = {0_r, -9.81_r, 0_r};

  int numStencils;

  NdArray<NdArray<real, kDofs>, kBatchSize> displacements;
  NdArray<int, kBatchSize> elementIndices;

  RodWorkBenchmarkData() {
    // Create a straight rod with 200 nodes (199 elements, 200 stencils).
    int const numNodes = 200;
    numStencils = numNodes;
    real const segmentLength = 0.01_r;

    meshNodes.resize(numNodes);
    nodalMasses.resize(numNodes);
    frameAxes.resize(numNodes - 1);
    referenceBendTwist.resize(numStencils, Real3{}); // The rod is straight.
    l2gFlat.resize(numStencils * kDofs);

    for (int i = 0; i < numNodes; ++i) {
      meshNodes[i] = Real3{StaticCast<real>(i) * segmentLength, 0_r, 0_r};
      nodalMasses[i] = 0.001_r;
    }
    for (int i = 0; i < numNodes - 1; ++i) {
      frameAxes[i] = Real3{0_r, 1_r, 0_r};
    }

    // Build padded L2G: interior stencils have 3 distinct nodes; boundary stencils are padded.
    for (int s = 0; s < numStencils; ++s) {
      for (int n = 0; n < kNumRodStencilNodes; ++n) {
        int const nodeIdx = Min(s + n, numNodes - 1);
        for (int d = 0; d < kNumRodFields; ++d) {
          l2gFlat[s * kDofs + n * kNumRodFields + d] = nodeIdx * kNumRodFields + d;
        }
      }
    }

    // Random displacements for each batch lane, evenly spaced element indices.
    auto gen = RandomGenerator(42);
    for (int b = 0; b < kBatchSize; ++b) {
      SetRandom(gen, -0.001_r, 0.001_r, displacements[b]);
      elementIndices[b] = 1 + b * ((numStencils - 2) / kBatchSize); // skip boundary stencils

      // Keep the current frame axes orthogonal to the deformed edges.
      auto const displacement = [&](int n) {
        real const* const u = &displacements[b][n * kNumRodFields];
        return Real3{u[0], u[1], u[2]};
      };
      for (int e = 0; e < 2; ++e) {
        int const edge = elementIndices[b] + e;
        frameAxes[edge] = TransportFrameAxis(
            meshNodes[edge + 1] - meshNodes[edge],
            ComputeRodElementEdge(
                meshNodes[edge], meshNodes[edge + 1], displacement(e), displacement(e + 1)),
            displacements[b][e * kNumRodFields + kRodThetaDofOffset],
            frameAxes[edge]);
      }
    }
  }
};

} // namespace

static auto const& GetSharedData() {
  static RodWorkBenchmarkData const data;
  return data;
}

// -------------------------------------------------------------------------------------
// Rod work benchmark
// -------------------------------------------------------------------------------------

// With plasticity, bending and torsion are both plastic with a negligible yield energy density, so
// every stencil yields.
static void BenchmarkRodWork(benchmark::State& state, BenchmarkMode mode, bool plastic) {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;

  auto const& data = GetSharedData();

  bool const evalObj = (mode == BenchmarkMode::Objective || mode == BenchmarkMode::All);
  bool const evalRes = (mode == BenchmarkMode::Residual || mode == BenchmarkMode::All);
  bool const evalDRes =
      (mode == BenchmarkMode::DresidualWithPsd || mode == BenchmarkMode::DresidualWithoutPsd ||
       mode == BenchmarkMode::All);
  bool const projectPsd = (mode == BenchmarkMode::DresidualWithPsd || mode == BenchmarkMode::All);

  // Pre-pack displacements into SIMD (AoS → SoA).
  alignas(alignof(V)) real staging[V::kSize]{};
  NdArray<V, kDofs> batchedDisp;
  for (int d = 0; d < kDofs; ++d) {
    for (int b = 0; b < kBatchSize; ++b) {
      staging[b] = data.displacements[b][d];
    }
    batchedDisp[d] = Load<V>(staging);
  }
  NdArray<V, kDofs> const batchedStageStartDisp{};

  BatchRodBendingPlasticity<kBatchSize> bendingPlasticity{};
  BatchRodTorsionPlasticity<kBatchSize> torsionPlasticity{};
  bendingPlasticity.yieldEnergyDensity = torsionPlasticity.yieldEnergyDensity = 1e-12_r;
  bendingPlasticity.postYieldStiffnessFraction = torsionPlasticity.postYieldStiffnessFraction =
      0.1_r;

  Vd energy{};
  NdArray<V, kDofs> batchRes{};
  NdArray<V, kDofs * kDofs> batchDRes{};

  std::function<void()> fn = [&]() {
    energy = {};
    batchRes = {};
    batchDRes = {};

    RodGravity<kBatchSize>(
        MakeConstSpan(data.nodalMasses),
        batchedDisp,
        MakeConstSpan(batchedStageStartDisp),
        data.elementIndices,
        evalObj ? &energy : nullptr,
        evalRes ? &batchRes : nullptr,
        RodWorkBenchmarkData::kGravity);

    RodAxialStress<kBatchSize>(
        MakeConstSpan(data.meshNodes),
        batchedDisp,
        data.elementIndices,
        MakeConstSpan(data.l2gFlat),
        evalObj ? &energy : nullptr,
        evalRes ? &batchRes : nullptr,
        evalDRes ? &batchDRes : nullptr,
        RodWorkBenchmarkData::kAxialStiffness,
        RodWorkBenchmarkData::kAxialCollapseBarrierStiffness,
        projectPsd);

    RodBendTwistStress<kBatchSize>(
        MakeConstSpan(data.meshNodes),
        MakeConstSpan(data.frameAxes),
        MakeConstSpan(data.referenceBendTwist),
        batchedDisp,
        data.elementIndices,
        MakeConstSpan(data.l2gFlat),
        evalObj ? &energy : nullptr,
        evalRes ? &batchRes : nullptr,
        evalDRes ? &batchDRes : nullptr,
        RodWorkBenchmarkData::kFlexuralStiffness,
        RodWorkBenchmarkData::kTorsionalStiffness,
        /*stiffnessDampingFactor*/ 0_r,
        /*stageStartDisp*/ nullptr,
        /*stageStartFrameAxes*/ {},
        plastic ? &bendingPlasticity : nullptr,
        plastic ? &torsionPlasticity : nullptr);
  };

  for (auto _ : state) {
    CallNoInline(fn);
  }
  state.counters["elements/s"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
}

// -------------------------------------------------------------------------------------
// Benchmark registration
// -------------------------------------------------------------------------------------

#define MOCHI_ROD_WORK_MODES(Prefix, Func, Plastic)                                             \
  BENCHMARK_CAPTURE(Func, Prefix##_Objective, BenchmarkMode::Objective, Plastic);               \
  BENCHMARK_CAPTURE(Func, Prefix##_Residual, BenchmarkMode::Residual, Plastic);                 \
  BENCHMARK_CAPTURE(                                                                            \
      Func, Prefix##_DresidualWithoutPsd, BenchmarkMode::DresidualWithoutPsd, Plastic);         \
  BENCHMARK_CAPTURE(Func, Prefix##_DresidualWithPsd, BenchmarkMode::DresidualWithPsd, Plastic); \
  BENCHMARK_CAPTURE(Func, Prefix##_All, BenchmarkMode::All, Plastic);

MOCHI_ROD_WORK_MODES(RodWork, BenchmarkRodWork, false)
MOCHI_ROD_WORK_MODES(RodWorkPlastic, BenchmarkRodWork, true)

} // namespace mochi_benchmark
