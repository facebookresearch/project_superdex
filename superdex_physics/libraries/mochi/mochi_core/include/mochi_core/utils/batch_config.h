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
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/simd.h>

namespace mochi {

/**
 * @brief Default batch size for batched FEM operations: one SIMD register, or two on ARM.
 * @details A second register hides latency, at the cost of more code and register spills. On
 * average, that pays off on ARM but not on x64, where instruction caches are usually smaller.
 * @note This is an overridable default. Tune the batch size per kernel, e.g., based on register
 * pressure.
 */
// TODO(T264957520): One size for all kernels is a compromise. Consider:
// - 8 elements for soft bodies with AVX2 FP64, which large meshes favor on some CPUs.
// - Narrower on ARM for high-register-pressure codepaths (e.g., constitutive response with 81-entry
//   tangent, stress dresidual contraction with 144-entry element matrix).
// - Wider on x64 for latency-bound codepaths (e.g., SVD).
inline constexpr int kDefaultFemBatchSize =
    Max(4, // Simd<int, N> needs at least 4 lanes.
        MOCHI_ARCH_ARM_NEON ? (2 * Simd<real>::kSize) : Simd<real>::kSize);

} // namespace mochi
