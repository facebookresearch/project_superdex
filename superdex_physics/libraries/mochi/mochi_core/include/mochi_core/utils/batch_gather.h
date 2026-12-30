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

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/batch_types.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace mochi {

/// @brief Gather @p kNumValues consecutive values per lane, starting at values[offsetOf(b)] for
/// lane b. Padding lanes repeat the last one.
template <int kBatchSize, int kNumValues, class OffsetFn>
MOCHI_FORCE_INLINE void
GatherConsecutive(real const* values, OffsetFn const& offsetOf, BatchReal<kBatchSize>* out) {
  static_assert(kNumValues > 0, "Invalid number of values.");
  using V = BatchReal<kBatchSize>;
  using I = Simd<std::conditional_t<sizeof(real) == sizeof(int), int, int64_t>, V::kSize>;

  // The lanes and pairs are expanded at compile time: some compilers (e.g. MSVC) don't unroll loops
  // over them.
  // TODO: Consider one vector load per lane, transposed in registers. Needs a LoadTransposed
  // variant that takes one offset per lane. See D122821232.
  [&]<size_t... kLanes, size_t... kPairs>(
      std::index_sequence<kLanes...>, std::index_sequence<kPairs...>) MOCHI_FORCE_INLINE_LAMBDA {
    if constexpr (kNumValues == 1) {
      out[0] = V{values[offsetOf(Min(static_cast<int>(kLanes), kBatchSize - 1))]...};
    } else {
      I const offsets{offsetOf(Min(static_cast<int>(kLanes), kBatchSize - 1))...};
      (LoadIndexedPairs(values + 2 * kPairs, offsets, out[2 * kPairs], out[2 * kPairs + 1]), ...);

      if constexpr (kNumValues % 2 != 0) {
        V loadedAbove MOCHI_NO_INIT;
        LoadIndexedPairs(values + kNumValues - 2, offsets, loadedAbove, out[kNumValues - 1]);
      }
    }
  }(std::make_index_sequence<V::kSize>{}, std::make_index_sequence<kNumValues / 2>{});
}

/// @brief Gather one value per lane. Padding lanes repeat the last one.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal<kBatchSize> GatherIndexed(
    Span<real const> values,
    NdArray<int, kBatchSize> const& indices) {
  MOCHI_ASSERT_VERBOSE(Min(indices) >= 0 && Max(indices) < isize(values), "Index out of range.");
  BatchReal<kBatchSize> out MOCHI_NO_INIT;
  GatherConsecutive<kBatchSize, 1>(
      values.data(), [&](int b) MOCHI_FORCE_INLINE_LAMBDA { return indices[b]; }, &out);
  return out;
}

/// @brief Gather one 3-vector per lane. Padding lanes repeat the last one.
template <int kBatchSize>
[[nodiscard]] MOCHI_FORCE_INLINE BatchReal3<kBatchSize> GatherReal3(
    Span<Real3 const> values,
    NdArray<int, kBatchSize> const& indices) {
  MOCHI_ASSERT_VERBOSE(Min(indices) >= 0 && Max(indices) < isize(values), "Index out of range.");
  BatchReal3<kBatchSize> out MOCHI_NO_INIT;
  GatherConsecutive<kBatchSize, 3>(
      Flatten(values).data(),
      [&](int b) MOCHI_FORCE_INLINE_LAMBDA { return 3 * indices[b]; },
      out.data());
  return out;
}

} // namespace mochi
