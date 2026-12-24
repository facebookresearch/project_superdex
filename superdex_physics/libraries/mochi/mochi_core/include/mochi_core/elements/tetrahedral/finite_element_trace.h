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

#include <mochi_core/elements/tetrahedral/basis_functions.h>
#include <mochi_core/elements/triangular/basis_functions_evaluated.h>
#include <mochi_core/elements/triangular/simplex_quadrature.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/nd_array.h>

#include <vector>

namespace mochi::tetrahedral {

/// @brief Trace of a tetrahedral element on one boundary face, sampled by the triangle rule in the
/// order of @ref Nodes.
template <int kPolyOrder_, int kNumQuadPoints_>
class Pk3DElementTrace final {
  static_assert(kPolyOrder_ == 1, "Only P1 tetrahedral traces are supported");

 public:
  // Traction assembly reads the weights and face number together.
  NdArray<real, kNumQuadPoints_> quadWeights;

 private:
  static constexpr auto const& kNodeBasis =
      triangular::BasisFunctionsEvaluatedTriangular<kPolyOrder_, kNumQuadPoints_>::kBasisEvaluated;

  int const _faceNum;
  int const _elementIndex;
  Int3 const _nodes;

 public:
  static constexpr int kPolyOrder = kPolyOrder_;
  static constexpr int kNumQuadPoints = kNumQuadPoints_;
  static constexpr int kNumNodes = 3;
  static constexpr int kSpaceDim = 3;
  static constexpr int kSpaceDimParam = 3;
  static constexpr int kNumDofs = BarycentricBasisTetrahedra<kPolyOrder>::kNumDofs;

  /// @brief Tabulate the samples of boundary face @p boundaryFaceIndex of @p mesh. The weights
  /// scale the triangle rule to the face's area in @ref TetrahedralMesh::GetBoundaryMesh.
  Pk3DElementTrace(TetrahedralMesh const& mesh, int boundaryFaceIndex)
      : _faceNum(mesh.GetBoundaryFaces()[boundaryFaceIndex].faceNum),
        _elementIndex(mesh.GetBoundaryFaces()[boundaryFaceIndex].element),
        _nodes(mesh.GetBoundaryFacesConnectivity()[boundaryFaceIndex]) {
    auto const coordinates = mesh.GetNodeCoordinates();
    auto const& basis = GetNodeBasis();
    for (int q = 0; q < kNumQuadPoints; ++q) {
      mapEvaluated[q] = {};
      for (int i = 0; i < kNumNodes; ++i) {
        mapEvaluated[q] += basis[q][i] * coordinates[_nodes[i]];
      }
    }

    // The weights of the triangle rule sum to one half, the area of the reference triangle
    quadWeights = mesh.GetBoundaryMesh()->GetElementMeasure(boundaryFaceIndex) *
        (2_r * triangular::TriangleQuadrature<kNumQuadPoints>::weights);
  }

  /// @brief Build one trace per boundary face in @ref TetrahedralMesh::GetBoundaryFaces order.
  static std::vector<Pk3DElementTrace> CreateBoundaryTraces(TetrahedralMesh const& mesh) {
    int const numFaces = isize(mesh.GetBoundaryFaces());
    std::vector<Pk3DElementTrace> traces;
    traces.reserve(numFaces);
    for (int i = 0; i < numFaces; ++i) {
      traces.emplace_back(mesh, i);
    }
    return traces;
  }

  /// @brief Index of the parent tetrahedron in the volume mesh.
  int GetElementIndex() const {
    return _elementIndex;
  }

  /// @brief Basis values at each quadrature point in parent-tet node order.
  auto const& GetBasisEvaluated() const {
    return kBasisEvaluatedPerFace[_faceNum];
  }

  /// @brief Basis values in the same order as the three face vertices in @ref Nodes: those of the
  /// triangle, for every face.
  static constexpr auto const& GetNodeBasis() {
    return kNodeBasis;
  }

  /// @brief Volume-mesh node indices of the face in outward winding order.
  Int3 Nodes() const {
    return _nodes;
  }

  /// @brief Parent-tet local indices corresponding to @ref Nodes, for indexing @ref
  /// GetBasisEvaluated.
  Int3 LocalNodes() const {
    return TetFaces::kIndices[_faceNum];
  }

  // Four-node basis for assembly in parent-tet order, zero at the node opposite to the face.
  static constexpr auto kBasisEvaluatedPerFace = [] {
    NdArray<real, 4, kNumQuadPoints, kNumDofs> basis{};
    for (int face = 0; face < 4; ++face) {
      for (int q = 0; q < kNumQuadPoints; ++q) {
        for (int i = 0; i < kNumNodes; ++i) {
          basis[face][q][TetFaces::kIndices[face][i]] = kNodeBasis[q][i];
        }
      }
    }
    return basis;
  }();

  // The array of mapped quadrature points into physical space
  NdArray<real, kNumQuadPoints, kSpaceDim> mapEvaluated;
};

} // namespace mochi::tetrahedral
