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

#pragma once

#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>

#include <cstdint>
#include <type_traits>
#include <utility>

namespace mochi::fem {

// Batched element vector (displacement, residual).
template <int kBatchSize, class ElementT, int kNumFields = ElementT::kSpaceDim>
using BatchElementVector = NdArray<BatchReal<kBatchSize>, ElementT::kNumDofs * kNumFields>;

// Batched element matrix (dresidual).
template <int kBatchSize, class ElementT, int kNumFields = ElementT::kSpaceDim>
using BatchElementMatrix = NdArray<
    BatchReal<kBatchSize>,
    ElementT::kNumDofs * kNumFields * ElementT::kNumDofs * kNumFields>;

namespace details {

/// @brief Gather @p kNumValues consecutive values per lane, starting at values[offsetOf(b)] for
/// lane b. Padding lanes repeat the last one.
template <int kBatchSize, int kNumValues, class OffsetFn>
MOCHI_FORCE_INLINE void
GatherConsecutive(real const* values, OffsetFn const& offsetOf, BatchReal<kBatchSize>* out) {
  static_assert(kNumValues >= 2, "The values are loaded in pairs.");
  using V = BatchReal<kBatchSize>;
  using I = Simd<std::conditional_t<sizeof(real) == sizeof(int), int, int64_t>, V::kSize>;

  // The lanes and pairs are expanded at compile time: some compilers (e.g. MSVC) don't unroll loops
  // over them.
  // TODO: Consider one vector load per lane, transposed in registers. Needs a LoadTransposed
  // variant that takes one offset per lane. See D122821232.
  [&]<size_t... kLanes, size_t... kPairs>(
      std::index_sequence<kLanes...>, std::index_sequence<kPairs...>) MOCHI_FORCE_INLINE_LAMBDA {
    I const offsets{offsetOf(Min(static_cast<int>(kLanes), kBatchSize - 1))...};
    (LoadIndexedPairs(values + 2 * kPairs, offsets, out[2 * kPairs], out[2 * kPairs + 1]), ...);

    if constexpr (kNumValues % 2 != 0) {
      V loadedAbove MOCHI_NO_INIT;
      LoadIndexedPairs(values + kNumValues - 2, offsets, loadedAbove, out[kNumValues - 1]);
    }
  }(std::make_index_sequence<V::kSize>{}, std::make_index_sequence<kNumValues / 2>{});
}

} // namespace details

/// @brief Gather one 3-vector per lane. Padding lanes repeat the last one.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal3<kBatchSize> GatherReal3(
    Span<Real3 const> values,
    NdArray<int, kBatchSize> const& indices) {
  MOCHI_ASSERT_VERBOSE(Min(indices) >= 0 && Max(indices) < isize(values), "Index out of range.");
  BatchReal3<kBatchSize> out MOCHI_NO_INIT;
  details::GatherConsecutive<kBatchSize, 3>(
      Flatten(values).data(),
      [&](int b) MOCHI_FORCE_INLINE_LAMBDA { return 3 * indices[b]; },
      out.data());
  return out;
}

/// @brief Gather the basis gradients of one element per lane at quadrature point @p q, node by
/// node. Padding lanes repeat the last one.
template <int kBatchSize, class ElementT>
MOCHI_FORCE_INLINE void GatherBasisGradients(
    Span<ElementT const> elements,
    NdArray<int, kBatchSize> const& elementIndices,
    int q,
    BatchElementVector<kBatchSize, ElementT>& outBasisGradients) {
  static_assert(
      sizeof(ElementT) % sizeof(real) == 0, "Elements must be a whole number of values apart.");
  constexpr int kStride = sizeof(ElementT) / sizeof(real);
  details::GatherConsecutive<kBatchSize, ElementT::kNumDofs * ElementT::kSpaceDim>(
      &elements[0].dBasisEvaluated[q][0][0],
      [&](int b) MOCHI_FORCE_INLINE_LAMBDA { return kStride * elementIndices[b]; },
      outBasisGradients.data());
}

// Compute per-element extra weights.
template <size_t kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE NdArray<real, kBatchSize> ComputeExtraWeights(
    NdArray<int, kBatchSize> const& elementIndices,
    Span<real const> perElementExtraWeight) {
  NdArray<real, kBatchSize> extraWeight MOCHI_NO_INIT;
  for (size_t b = 0; b < kBatchSize; ++b) {
    extraWeight[b] = perElementExtraWeight.empty() ? 1_r : perElementExtraWeight[elementIndices[b]];
  }
  return extraWeight;
}

template <class ElementT, size_t kBatchSize>
MOCHI_FORCE_INLINE BatchReal<kBatchSize> PackQuadWeight(
    NdArray<int, kBatchSize> const& elementIndices,
    Span<ElementT const> elements,
    NdArray<real, kBatchSize> const& extraWeight,
    int q) {
  using V = BatchReal<kBatchSize>;
  alignas(alignof(V)) real staging[V::kSize]{};
  for (size_t b = 0; b < kBatchSize; ++b) {
    staging[b] = elements[elementIndices[b]].quadWeights[q] * extraWeight[b];
  }
  return Load<V>(staging);
}

/**
 * @brief Gather a batch element vector from a global vector, e.g. the solution or the predicted
 * target.
 *
 * @tparam kBatchSize  Number of elements per batch
 * @tparam ElementT    Element type
 * @tparam kNumFields  Number of fields per node
 * @tparam kStride     Stride (in DoFs) between consecutive elements in @p indicesFlat. Defaults to
 *                     ElementT::kNumDofs * kNumFields (matching a uniform-stride L2G). Set to a
 *                     larger value when gathering a sub-stencil from a padded L2G with wider stride
 *                     (e.g., 3-node triangle inertia from a 6-node shell bending stencil with
 *                     stride 18).
 * @tparam kOutDofs    Size of @p outBatchElemVec: from one element's DoFs up to @p kStride
 * @param[in]  indicesFlat       Flat local-to-global DoF indices
 * @param[in]  globalElemIndices Per-batch-lane element indices (padded to kBatchSize)
 * @param[in]  globalVec         Global vector
 * @param[out] outBatchElemVec   Batch element vector. It may belong to a larger stencil that starts
 *                               with the element's nodes; its other entries are left unchanged.
 */
template <
    int kBatchSize,
    class ElementT,
    int kNumFields = ElementT::kSpaceDim,
    int kStride = ElementT::kNumDofs * kNumFields,
    size_t kOutDofs>
MOCHI_FORCE_INLINE void GatherBatchElementVector(
    Span<int const> indicesFlat,
    NdArray<int, kBatchSize> const& globalElemIndices,
    Span<real const> globalVec,
    NdArray<BatchReal<kBatchSize>, kOutDofs>& outBatchElemVec) {
  static_assert(ElementT::kSpaceDim == 3, "GatherBatchElementVector requires kSpaceDim == 3");
  static_assert(
      kNumFields >= 2 && kNumFields <= 4, "GatherBatchElementVector requires 2 to 4 fields");
  constexpr int kNumNodes = ElementT::kNumDofs;
  constexpr int kNumEleDofs = kNumNodes * kNumFields;
  static_assert(kStride >= kNumEleDofs, "Stride must be >= element DoF count.");
  static_assert(
      kOutDofs >= kNumEleDofs && kOutDofs <= kStride,
      "The batch element vector must hold the element and fit in the stride.");

#if MOCHI_ASSERT_VERBOSE_ENABLED
  for (int b = 0; b < kBatchSize; ++b) {
    int const* const elemDofs = &indicesFlat[globalElemIndices[b] * kStride];
    for (int d = 0; d < kNumEleDofs; ++d) {
      MOCHI_ASSERT_VERBOSE(
          elemDofs[d] == elemDofs[d - d % kNumFields] + d % kNumFields,
          "Per-node DoFs must be contiguous in the global vector.");
      MOCHI_ASSERT_VERBOSE(
          elemDofs[d] >= 0 && elemDofs[d] < isize(globalVec), "DoF index out of range.");
    }
  }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  // Per-node DoFs are contiguous in the global vector, so each node needs one index load per lane.
  for (int nI = 0; nI < kNumNodes; ++nI) {
    int const nodeDof = nI * kNumFields;
    details::GatherConsecutive<kBatchSize, kNumFields>(
        globalVec.data(),
        [&](int b) MOCHI_FORCE_INLINE_LAMBDA {
          return indicesFlat[globalElemIndices[b] * kStride + nodeDof];
        },
        &outBatchElemVec[nodeDof]);
  }
}

} // namespace mochi::fem
