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

#include <mochi_core/mochi_config.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/simd.h>

namespace mochi {

/**
 * @brief Represents a fixed-size collection of axis-aligned bounding boxes for efficient SIMD batch
 * processing.
 *
 * @note Each lane is expected to hold corners with min <= max on every axis. Corners may be
 * infinite, as for the box around a @ref Plane.
 *
 * @tparam kBatchSize The number of boxes in a batch. Requires @ref Simd<T,
 * kBatchSize>::kIsSupported.
 * @tparam T The lane type: real, or float for boxes that double builds store in single precision
 * (the batched @ref HasOverlap tests convert them to real).
 */
template <int kBatchSize, typename T = real>
struct BatchAabb {
  static_assert(
      Simd<T, kBatchSize>::kIsSupported,
      "Please use a supported SIMD size for BatchAabb queries");
  static constexpr int kSize = kBatchSize; ///< Number of SIMD lanes.
  NdArray<Simd<T, kBatchSize>, 3> min; ///< Minimum corners [m], stored as X/Y/Z lane vectors.
  NdArray<Simd<T, kBatchSize>, 3> max; ///< Maximum corners [m], stored as X/Y/Z lane vectors.
};

} // namespace mochi
