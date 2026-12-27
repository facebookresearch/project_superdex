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

#include <mochi_core/element_operations/fem_traction.h>
#include <mochi_core/elements/triangular/finite_element.h>
#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/utils/batch_config.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/dynamic_array.h>

#include <functional>

using namespace mochi;

namespace mochi_benchmark {

static constexpr int kBatchSize = kDefaultFemBatchSize;
static constexpr int kNumFaces = 1024;
static constexpr int kNumFields = 3;
static constexpr real kTractionStiffness = 10_r;

enum class TractionWorkMode { Objective, Residual, Dresidual, All };

// Synthetic energy, force, and diagonal stiffness.
static auto MakeTractionCallback() {
  using V = BatchReal<kBatchSize>;
  using Vd = BatchDouble<kBatchSize>;
  return [](NdArray<int, kBatchSize> const& /*elementIndices*/,
            int quadPointIndex,
            BatchDouble<kBatchSize>* outEnergy,
            BatchReal3<kBatchSize>* outForce,
            BatchReal3x3<kBatchSize>* outDForce,
            NdArray<bool, kBatchSize>& outHasForce) {
    for (int b = 0; b < kBatchSize; ++b) {
      outHasForce[b] = (b + quadPointIndex) % 4 != 0;
    }
    if (outEnergy) {
      *outEnergy = Vd{0.5};
    }
    if (outForce) {
      (*outForce)[0] = V{1_r};
      (*outForce)[1] = V{0_r};
      (*outForce)[2] = V{-1_r};
    }
    if (outDForce) {
      V const zero{0_r};
      V const k{kTractionStiffness};
      (*outDForce)[0] = {k, zero, zero};
      (*outDForce)[1] = {zero, k, zero};
      (*outDForce)[2] = {zero, zero, k};
    }
  };
}

template <int kNumQuadPoints, TractionWorkMode kMode>
static void BenchmarkTractionWork(benchmark::State& state) {
  using V = BatchReal<kBatchSize>;
  using FaceElement = triangular::Pk2DElement<1, kNumQuadPoints>;
  constexpr int kDim = FaceElement::kNumDofs * kNumFields;

  constexpr Real3 kCoordinates[] = {
      Real3{0_r, 0_r, 0_r}, Real3{1_r, 0_r, 0_r}, Real3{0_r, 1_r, 0_r}};
  constexpr Int3 kConnectivity[] = {Int3{0, 1, 2}};
  TriangularMesh const mesh(kCoordinates, kConnectivity);
  DynamicArray<FaceElement> const faces(kNumFaces, FaceElement(mesh, 0));

  // Space the lanes out, as the faces of an actor are not read in order.
  NdArray<int, kBatchSize> elementIndices;
  for (int b = 0; b < kBatchSize; ++b) {
    elementIndices[b] = b * (kNumFaces / kBatchSize);
  }

  bool const evalObj = (kMode == TractionWorkMode::Objective || kMode == TractionWorkMode::All);
  bool const evalRes = (kMode == TractionWorkMode::Residual || kMode == TractionWorkMode::All);
  bool const evalDRes = (kMode == TractionWorkMode::Dresidual || kMode == TractionWorkMode::All);

  auto traction = MakeTractionCallback();

  BatchDouble<kBatchSize> energy{0.0};
  NdArray<V, kDim> res{};
  NdArray<V, kDim * kDim> dres{};
  std::function<void()> fn = [&]() {
    // Clear only the requested outputs, as assembly does.
    if (evalObj) {
      energy = 0.0;
    }
    if (evalRes) {
      res = {};
    }
    if (evalDRes) {
      dres = {};
    }

    fem::TractionWork<kBatchSize, FaceElement, kNumFields>(
        elementIndices,
        MakeConstSpan(faces),
        evalObj ? &energy : nullptr,
        evalRes ? &res : nullptr,
        evalDRes ? &dres : nullptr,
        traction);
  };

  for (auto _ : state) {
    CallNoInline(fn);
  }
  state.counters["elements/s"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
}

#define MOCHI_BENCHMARK_TRACTION(Q)                                          \
  BENCHMARK_TEMPLATE2(BenchmarkTractionWork, Q, TractionWorkMode::Objective) \
      ->Name("TractionWork/P1Q" #Q "/Objective");                            \
  BENCHMARK_TEMPLATE2(BenchmarkTractionWork, Q, TractionWorkMode::Residual)  \
      ->Name("TractionWork/P1Q" #Q "/Residual");                             \
  BENCHMARK_TEMPLATE2(BenchmarkTractionWork, Q, TractionWorkMode::Dresidual) \
      ->Name("TractionWork/P1Q" #Q "/DResidual");                            \
  BENCHMARK_TEMPLATE2(BenchmarkTractionWork, Q, TractionWorkMode::All)       \
      ->Name("TractionWork/P1Q" #Q "/All")

MOCHI_BENCHMARK_TRACTION(1);
MOCHI_BENCHMARK_TRACTION(3);
MOCHI_BENCHMARK_TRACTION(6);
MOCHI_BENCHMARK_TRACTION(7);
MOCHI_BENCHMARK_TRACTION(12);
MOCHI_BENCHMARK_TRACTION(16);
#undef MOCHI_BENCHMARK_TRACTION

} // namespace mochi_benchmark
