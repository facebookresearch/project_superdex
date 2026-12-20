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

#include <mochi_core/elements/triangular/basis_functions_evaluated.h>
#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array_utils.h>

#include <vector>

namespace mochi::triangular {

/**
  The lagrange triangle element.

  In the mindset of keeping memory demand as low as possible
  and high efficiency, the element assumes the same interpolant
  for each of the fields; a reasonable assumption in the case of
  elasticity. This code is not intended to be as general as
  possible rather striking a balance between somewhat
  efficient and versatile.
*/
template <int kPolyOrder_, int kNumQuadPoints_ = 1>
class Pk2DElement final {
  static_assert(kPolyOrder_ == 1, "Higher order polynomials not yet implemented");

 public:
  static constexpr int kPolyOrder = kPolyOrder_;
  static constexpr int kNumQuadPoints = kNumQuadPoints_;
  static constexpr int kNumNodes = 3;
  static constexpr int kSpaceDim = 3;
  static constexpr int kSpaceDimParam = 2;
  using Basis = BarycentricBasisTriangular<kPolyOrder>;
  using BasisEvaluated = BasisFunctionsEvaluatedTriangular<kPolyOrder, kNumQuadPoints>;
  static constexpr int kNumDofs = Basis::kNumDofs;

  /// @brief Tabulate the quadrature data of triangle @p elementIndex of @p mesh. The weights scale
  /// the reference rule to the triangle's area, @ref SimplicialMesh::GetElementMeasure.
  Pk2DElement(TriangularMesh const& mesh, int elementIndex)
      : _nodes(Unflatten<Int3 const>(mesh.GetActiveNodesFlatConnectivity())[elementIndex]) {
    // Here we are using an isoparametric map
    auto const nodesCrdsPhys = InterpolateInteriorNodes(mesh.GetActiveNodeCoordinates(), _nodes);
    mapEvaluated = Dot(kBasisEvaluated, nodesCrdsPhys);

    // The weights of the reference rule sum to one half, the area of the reference triangle
    quadWeights = mesh.GetElementMeasure(elementIndex) * (2_r * kQuadrature.weights);
  }

  /// @brief Build one element per triangle of @p mesh, in element order.
  static std::vector<Pk2DElement> CreateElements(TriangularMesh const& mesh) {
    int const numElements = mesh.GetNumElements();
    std::vector<Pk2DElement> elements;
    elements.reserve(numElements);
    for (int e = 0; e < numElements; ++e) {
      elements.emplace_back(mesh, e);
    }
    return elements;
  }

 private:
  Int3 const _nodes;

  /**
    Returns the physical coordinates of the element nodes: the vertices, plus linearly
    interpolated interior nodes for higher orders.
  */
  static NdArray<real, kNumDofs, kSpaceDim> InterpolateInteriorNodes(
      Span<Real3 const> coordinates,
      Int3 nodes) {
    NdArray<real, kNumDofs, kSpaceDim> nodesCrdsPhys;

    // Here we are simply interpolating linearly the physical coordinates
    // of the interior nodes this could be more general
    constexpr int kNumVertex = 3;
    for (int i = 0; i < kNumVertex; ++i) {
      nodesCrdsPhys[i] = coordinates[nodes[i]];
    }

    if constexpr (kPolyOrder > 1) {
      auto nodeCrdsParams = PrecomputeNodesCrdsParam();
      for (int i = kNumVertex; i < kNumDofs; ++i) {
        nodesCrdsPhys[i] = nodeCrdsParams[0] * nodeCrdsParams[0] +
            nodeCrdsParams[1] * nodeCrdsParams[1] +
            (1_r - nodeCrdsParams[0] - nodeCrdsParams[1]) * nodeCrdsParams[2];
      }
    }
    return nodesCrdsPhys;
  }

 public:
  static constexpr TriangleQuadrature<kNumQuadPoints> kQuadrature = {};
  static constexpr BasisEvaluated kBasisEvaluatedParametric = {};
  static constexpr Basis kBasis = {};
  static constexpr NdArray<real, kNumQuadPoints, kNumDofs> kBasisEvaluated =
      kBasisEvaluatedParametric.kBasisEvaluated;

  // Compile-time algorithm to compute kNodesCrdsParam
  static constexpr auto PrecomputeNodesCrdsParam() {
    // Get the coordinates of the nodes in the parametric domain
    // this are the nodes of the exterior vertices, edge nodes,
    // as well as interior nodes. Here we remove the last column
    // that correspond to the additional barycentric coordinate
    NdArray<real, kNumDofs, kSpaceDimParam> nodesCrdsParam = {};
    for (size_t i = 0; i < kBasis.kDofNodes.size(); ++i) { // for each row
      auto const& row = kBasis.kDofNodes[i];
      for (size_t j = 0; j < row.size() - 1; ++j) { // for each column except the last one
        nodesCrdsParam[i][j] = kBasis.kDofNodes[i][j];
      }
    }
    return nodesCrdsParam;
  }

  static constexpr NdArray<real, kNumDofs, kSpaceDimParam> kNodesCrdsParam =
      PrecomputeNodesCrdsParam();

  // Generic contact code uses the basis in Nodes() order, including on tetrahedral traces.
  static constexpr auto const& GetNodeBasis() {
    return kBasisEvaluated;
  }

  /// @brief Indices of the triangle's nodes into @ref SimplicialMesh::GetActiveNodeCoordinates.
  inline Int3 Nodes() const {
    return _nodes;
  }

  // The array of mapped quadrature points into physical space
  NdArray<real, kNumQuadPoints, kSpaceDim> mapEvaluated;

  // The quadrature weights for area integration
  NdArray<real, kNumQuadPoints> quadWeights = {};
};

} // namespace mochi::triangular
