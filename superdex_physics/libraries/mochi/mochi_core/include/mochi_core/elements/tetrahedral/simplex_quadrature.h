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

#include <mochi_core/utils/nd_array.h>

namespace mochi::tetrahedral {

// A quadrature is a a rule that has a set of points (Real3) and a set of weights (real). The
// quadrature rule structures are templatized by the kNumQuadPoints that refers to the number of
// quadrature points used in the rule
template <int kNumQuadPoints>
struct TetrahedralQuadrature final {
  NdArray<real, kNumQuadPoints, 3> points;
  NdArray<real, kNumQuadPoints> weights;
};

static constexpr TetrahedralQuadrature<1> kTetrahedralQuadrature1{
    {Real3{1_r / 4_r, 1_r / 4_r, 1_r / 4_r}},
    {1_r / 6_r}};

static constexpr TetrahedralQuadrature<4> kTetrahedralQuadrature4{
    {Real3{0.58541019662496852_r, 0.13819660112501051_r, 0.13819660112501051_r},
     Real3{0.13819660112501051_r, 0.58541019662496852_r, 0.13819660112501051_r},
     Real3{0.13819660112501051_r, 0.13819660112501051_r, 0.58541019662496852_r},
     Real3{0.13819660112501051_r, 0.13819660112501051_r, 0.13819660112501051_r}},
    {1_r / 24_r, 1_r / 24_r, 1_r / 24_r, 1_r / 24_r}};

/// @brief The volume quadrature of a tetrahedron with @p kNumQuadPoints points.
template <int kNumQuadPoints>
constexpr TetrahedralQuadrature<kNumQuadPoints> GetTetrahedralQuadrature() {
  static_assert(
      kNumQuadPoints == 1 || kNumQuadPoints == 4, "Unsupported number of quadrature points.");
  if constexpr (kNumQuadPoints == 1) {
    return kTetrahedralQuadrature1;
  } else {
    return kTetrahedralQuadrature4;
  }
}

} // namespace mochi::tetrahedral
