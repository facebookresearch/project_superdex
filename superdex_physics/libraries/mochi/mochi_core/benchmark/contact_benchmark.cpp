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

#include <mochi_core/contact/contact_utils.h>

using namespace mochi;

namespace mochi_benchmark {

template <int kBatchSize>
static void ComputeBatchCollisionForceDForce(benchmark::State& state) {
  auto const assemEnergy = static_cast<bool>(state.range(0));
  auto const assemForce = static_cast<bool>(state.range(1));
  auto const assemDForce = static_cast<bool>(state.range(2));
  auto const isSdfGradUnitary = static_cast<bool>(state.range(3));
  auto const explicitNormals = static_cast<bool>(state.range(4));
  auto const fullDissipation = static_cast<bool>(state.range(5));
  auto const elastoPlasticFriction = static_cast<bool>(state.range(6));

  DynamicArray<Real3> posColliding;
  DynamicArray<Real3> posCollidingStageStart;
  SdfInfo sdfInfo;
  SdfInfo sdfInfoStageStart;
  DynamicArray<Real3> normalColliding;
  DynamicArray<Real3> anchorOffset;
  ContactParams params = {}; // Default contact params.
  ContactEvalConfig config = {
      .explicitNormals = explicitNormals, .elastoPlasticFriction = elastoPlasticFriction};
  if (fullDissipation) {
    params.viscousFrictionCoefficient = 1_r;
    params.normalViscousDampingCoefficient = 1_r;
    config.useFittedHessian = false;
  }

  posColliding.resize(kBatchSize);
  posCollidingStageStart.resize(kBatchSize);
  sdfInfo.resize(kBatchSize);
  sdfInfoStageStart.resize(kBatchSize);
  normalColliding.resize(kBatchSize);

  double energyBuffer[kBatchSize];
  Real3 forceBuffer[kBatchSize];
  VMatrix3x3r dforceBuffer[kBatchSize];
  Real3 normal = {1_r, -1_r, 1_r};

  auto outEnergy = assemEnergy ? MakeSpan(energyBuffer) : Span<double>{};
  auto outForce = assemForce ? MakeSpan(forceBuffer) : Span<Real3>{};
  auto outDForce = assemDForce ? MakeSpan(dforceBuffer) : Span<VMatrix3x3r>{};

  for (int i = 0; i < kBatchSize; ++i) {
    normalColliding[i] = -Normalize(normal);
    sdfInfo.grad[i] = isSdfGradUnitary ? -normalColliding[i] : normal;
    sdfInfoStageStart.grad[i] = sdfInfo.grad[i];
  }

  if (elastoPlasticFriction) {
    // Tangential anchor offsets within the presliding displacement.
    anchorOffset.resize(kBatchSize, Real3{0.5_r, 0_r, -0.5_r} * params.preslidingDisplacement);
  }

  for (auto x : state) {
    CallNoInline([&]() {
      ComputeBatchCollisionForceDForce<kBatchSize, GradTarget::Current>(
          outEnergy,
          outForce,
          outDForce,
          MakeConstSpan(sdfInfo.val),
          MakeConstSpan(sdfInfo.grad),
          MakeConstSpan(sdfInfoStageStart.val),
          MakeConstSpan(sdfInfoStageStart.grad),
          MakeConstSpan(normalColliding),
          MakeConstSpan(posColliding),
          MakeConstSpan(posCollidingStageStart),
          MakeConstSpan(anchorOffset),
          params,
          config,
          /*dtStage*/ 0.01_r,
          assemEnergy,
          assemForce,
          assemDForce,
          isSdfGradUnitary,
          /*isNormalCollidingUnitary*/ true);
    });
  }

  state.counters["Points/second"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
}

#define MOCHI_CONTACT_BENCHMARK(benchmarkName, ...)                            \
  BENCHMARK_TEMPLATE(ComputeBatchCollisionForceDForce, kCollResponseBatchSize) \
      ->Name("Contact/BatchCollisionForceDForce/" benchmarkName)               \
      ->ArgNames(                                                              \
          {"objective",                                                        \
           "residual",                                                         \
           "dresidual",                                                        \
           "unitSdfGradient",                                                  \
           "explicitNormals",                                                  \
           "fullDissipation",                                                  \
           "elastoPlasticFriction"})                                           \
      ->Args({__VA_ARGS__})

MOCHI_CONTACT_BENCHMARK("Objective", true, false, false, true, false, false, false);
MOCHI_CONTACT_BENCHMARK("Residual", false, true, false, true, false, false, false);
MOCHI_CONTACT_BENCHMARK("DResidual", false, false, true, true, false, false, false);
MOCHI_CONTACT_BENCHMARK("ResidualDResidual", false, true, true, true, false, false, false);
MOCHI_CONTACT_BENCHMARK("All", true, true, true, true, false, false, false);
MOCHI_CONTACT_BENCHMARK("All/NonUnitSdfGradient", true, true, true, false, false, false, false);
MOCHI_CONTACT_BENCHMARK("All/ExplicitNormals", true, true, true, true, true, false, false);
MOCHI_CONTACT_BENCHMARK(
    "All/NonUnitSdfGradient/ExplicitNormals",
    true,
    true,
    true,
    false,
    true,
    false,
    false);
MOCHI_CONTACT_BENCHMARK(
    "All/NonUnitSdfGradient/ExplicitNormals/FullDissipation",
    true,
    true,
    true,
    false,
    true,
    true,
    false);
MOCHI_CONTACT_BENCHMARK("All/ElastoPlasticFriction", true, true, true, true, false, false, true);
MOCHI_CONTACT_BENCHMARK(
    "All/ExplicitNormals/ElastoPlasticFriction",
    true,
    true,
    true,
    true,
    true,
    false,
    true);

#undef MOCHI_CONTACT_BENCHMARK

// Advance of the friction anchor offsets of a batch of contacts to the end of a stage. The offsets
// are updated in place every iteration, which costs the same since the update has no branches.
template <int kBatchSize>
static void ComputeBatchAnchorOffsets(benchmark::State& state) {
  auto const isSdfGradUnitary = static_cast<bool>(state.range(0));
  auto const explicitNormals = static_cast<bool>(state.range(1));

  ContactParams const params = {}; // Default contact params.
  ContactEvalConfig const config = {
      .explicitNormals = explicitNormals, .elastoPlasticFriction = true};
  real const delta = params.preslidingDisplacement;

  DynamicArray<Real3> anchorOffset;
  anchorOffset.resize(kBatchSize, Real3{0.5_r, 0_r, -0.5_r} * delta);
  DynamicArray<bool> keepsAnchor;
  keepsAnchor.resize(kBatchSize);
  DynamicArray<Real3> posColliding;
  posColliding.resize(kBatchSize, Real3{0.3_r, 0.1_r, -0.2_r} * delta);
  DynamicArray<Real3> posCollidingStageStart;
  posCollidingStageStart.resize(kBatchSize);
  SdfInfo sdfInfo;
  sdfInfo.resize(kBatchSize);
  SdfInfo sdfInfoStageStart;
  sdfInfoStageStart.resize(kBatchSize);
  DynamicArray<Real3> normalColliding;
  normalColliding.resize(kBatchSize);
  Real3 const normal = {1_r, -1_r, 1_r};
  for (int i = 0; i < kBatchSize; ++i) {
    normalColliding[i] = -Normalize(normal);
    sdfInfo.grad[i] = isSdfGradUnitary ? -normalColliding[i] : normal;
    sdfInfoStageStart.grad[i] = sdfInfo.grad[i];
  }

  for (auto x : state) {
    CallNoInline([&]() {
      ComputeBatchAnchorOffsets<kBatchSize>(
          MakeSpan(anchorOffset),
          MakeSpan(keepsAnchor),
          MakeConstSpan(anchorOffset),
          MakeConstSpan(sdfInfo.val),
          MakeConstSpan(sdfInfo.grad),
          MakeConstSpan(sdfInfoStageStart.grad),
          MakeConstSpan(normalColliding),
          MakeConstSpan(posColliding),
          MakeConstSpan(posCollidingStageStart),
          params,
          config,
          isSdfGradUnitary,
          /*isNormalCollidingUnitary*/ true);
    });
  }

  state.counters["Points/second"] =
      benchmark::Counter(state.iterations() * kBatchSize, benchmark::Counter::kIsRate);
}

#define MOCHI_ANCHOR_BENCHMARK(benchmarkName, ...)                      \
  BENCHMARK_TEMPLATE(ComputeBatchAnchorOffsets, kCollResponseBatchSize) \
      ->Name("Contact/BatchAnchorOffsets/" benchmarkName)               \
      ->ArgNames({"unitSdfGradient", "explicitNormals"})                \
      ->Args({__VA_ARGS__})

MOCHI_ANCHOR_BENCHMARK("Default", true, false);
MOCHI_ANCHOR_BENCHMARK("NonUnitSdfGradient", false, false);
MOCHI_ANCHOR_BENCHMARK("ExplicitNormals", true, true);

#undef MOCHI_ANCHOR_BENCHMARK

} // namespace mochi_benchmark
