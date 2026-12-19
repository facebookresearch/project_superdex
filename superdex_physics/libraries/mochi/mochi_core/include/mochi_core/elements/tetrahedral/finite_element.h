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

#include <mochi_core/elements/finite_element_utils.h>
#include <mochi_core/elements/tetrahedral/basis_functions_evaluated.h>
#include <mochi_core/elements/tetrahedral/simplex_quadrature.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/span.h>

namespace mochi::tetrahedral {

/**
The lagrange Tetrahedral element.
  In the mindset of keeping memory demand as low as possible
  and high efficiency, the element assumes the same interpolant
  for each of the fields; a reasonable assumption in the case of
  elasticity. This code is not intended to be as general as
  possible rather striking a balance between somewhat
  efficient and versatile.
*/
template <int kPolyOrder_, int kNumQuadPoints_ = 1>
class Pk3DElement final {
  static_assert(kPolyOrder_ == 1, "Higher order polynomials not yet implemented");

 public:
  using Basis = BarycentricBasisTetrahedra<kPolyOrder_>;

  static constexpr int kPolyOrder = kPolyOrder_;
  static constexpr int kNumQuadPoints = kNumQuadPoints_;
  static constexpr int kSpaceDimParam = 3;
  static constexpr int kSpaceDim = 3;
  static constexpr int kNumDofs = Basis::kNumDofs;
  static constexpr TetrahedralQuadrature<kNumQuadPoints> kQuadrature =
      GetTetrahedralQuadrature<kNumQuadPoints>();

  // The basis functions, and their gradients with respect to parametric coordinates, evaluated at
  // the quad points. They are the same for every element.
  static constexpr NdArray<real, kNumQuadPoints, kNumDofs> kBasisEvaluated =
      EvaluateBasis<kPolyOrder>(kQuadrature);
  static constexpr NdArray<real, kNumQuadPoints, kNumDofs, kSpaceDimParam>
      kDBasisEvaluatedParametric = EvaluateBasisGradients<kPolyOrder>(kQuadrature);
  static constexpr NdArray<real, kNumQuadPoints, kNumDofs> basisEvaluated = kBasisEvaluated;

  /// @brief Borrow the mesh arrays and tabulate this tet's quadrature weights and basis gradients.
  ///
  /// @note Both mesh arrays must remain valid and unchanged for the element's lifetime.
  Pk3DElement(int elementIndex, Span<Real3 const> coordinates, Span<Int4 const> connectivity)
      : coordinates(coordinates), connectivity(connectivity), elementIndex(elementIndex) {
    auto const nodesCrdsPhys = NodeCoordinates();
    for (int q = 0; q < kNumQuadPoints; ++q) {
      // Note this is slight abuse of this function as technically should be called with the
      // derivative of the basis wrt to reference coordinates not parametric coordinates.
      // We need the induced basis from the isoparametric mapping (dMap) to compute the element
      // basis derivative wrt reference coordinates (dBasisEvaluated).
      NdArray<real, kSpaceDim, kSpaceDimParam> dMap;
      EvaluateFieldGradient<kSpaceDim, kNumDofs, kSpaceDimParam>(
          kDBasisEvaluatedParametric[q], nodesCrdsPhys, &dMap);
      real const dMapDet = Det(dMap);
      NdArray<real, kSpaceDimParam, kSpaceDim> const dMapInv = Invert(dMap, dMapDet);

      // Compute quadrature weight
      quadWeights[q] = kQuadrature.weights[q] * dMapDet;

      // Compute gradient with respect to physical coordinates
      for (int f = 0; f < kNumDofs; ++f) {
        dBasisEvaluated[q][f] = DotMatVec(Transpose(dMapInv), kDBasisEvaluatedParametric[q][f]);
      }
    }
  }

  Span<Real3 const> coordinates;
  Span<Int4 const> connectivity;
  int elementIndex;

  // dbasis evaluated at quad pts
  NdArray<real, kNumQuadPoints, kNumDofs, kSpaceDim> dBasisEvaluated;

  // The quadrature weights for volume integration
  NdArray<real, kNumQuadPoints> quadWeights = {};

  inline int GetElementIndex() const {
    return elementIndex;
  }

  /// @brief Get the node indices of the element.
  Int4 const& Nodes() const {
    return connectivity[elementIndex];
  }

  /// @brief Rest positions in the element's local node order.
  NdArray<real, kNumDofs, kSpaceDim> NodeCoordinates() const {
    auto const& nodes = Nodes();
    return {
        coordinates[nodes[0]], coordinates[nodes[1]], coordinates[nodes[2]], coordinates[nodes[3]]};
  }

  /// @brief Map a physical point to parametric coordinates using the tet's rest positions.
  static Real3 GetInvMap(NdArray<real, kNumDofs, kSpaceDim> const& positions, Real3 const& x) {
    auto const coords =
        BarycentricCoords4(positions[0], positions[1], positions[2], positions[3], x);
    return {coords[1], coords[2], coords[3]}; // Drop the first coordinate
  }
};

} // namespace mochi::tetrahedral
