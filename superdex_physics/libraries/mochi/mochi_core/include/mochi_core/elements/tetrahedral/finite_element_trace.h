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

#include <mochi_core/elements/tetrahedral/basis_functions_evaluated.h>
#include <mochi_core/elements/tetrahedral/finite_element.h>
#include <mochi_core/elements/tetrahedral/simplex_quadrature.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array.h>

#include <cmath>
#include <vector>

namespace mochi::tetrahedral {

/// @brief Trace of a tetrahedral element on one boundary face.
template <class ElementT_, int kNumQuadPoints_>
class Pk3DElementTrace final {
 public:
  // Traction assembly reads the weights and face number together.
  NdArray<real, kNumQuadPoints_> quadWeights;

 private:
  int const _faceNum;
  int const _elementIndex;
  Int3 const _nodes;

 public:
  using ElementT = ElementT_;
  static constexpr int kPolyOrder = ElementT::kPolyOrder;
  static constexpr int kNumQuadPoints = kNumQuadPoints_;
  static constexpr int kNumNodes = 3;
  static constexpr int kSpaceDim = 3;
  static constexpr int kSpaceDimParam = 3;
  static constexpr int kNumDofs = ElementT::kNumDofs;
  static_assert(kNumDofs == 4, "Unexpected number of DoFs");

  Pk3DElementTrace(TetrahedralMesh const& mesh, int boundaryFaceIndex)
      : _faceNum(mesh.GetBoundaryFaces()[boundaryFaceIndex].faceNum),
        _elementIndex(mesh.GetBoundaryFaces()[boundaryFaceIndex].element),
        _nodes(mesh.GetBoundaryFacesConnectivity()[boundaryFaceIndex]) {
    auto const& tet = mesh.GetElementConnectivity()[_elementIndex];
    auto const coordinates = mesh.GetNodeCoordinates();
    NdArray<real, kNumDofs, kSpaceDim> tetCoordinates;
    for (int i = 0; i < kNumDofs; ++i) {
      tetCoordinates[i] = coordinates[tet[i]];
    }

    for (int q = 0; q < kNumQuadPoints; ++q) {
      Matrix3x3r dMap;
      QuadraturePointEvaluateMap(q, tetCoordinates, mapEvaluated[q], dMap);
      real const det = Det(dMap);
      Real3 normal;
      QuadraturePointEvaluateWeightNormal(q, det, Invert(dMap, det), quadWeights[q], normal);
    }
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

  /// @brief Basis values in the same order as the three face vertices in @ref Nodes.
  auto const& GetNodeBasis() const {
    static constexpr auto kNodeBasis = [] {
      NdArray<real, 4, kNumQuadPoints, kNumNodes> basis{};
      for (int face = 0; face < 4; ++face) {
        for (int q = 0; q < kNumQuadPoints; ++q) {
          for (int i = 0; i < kNumNodes; ++i) {
            basis[face][q][i] = kBasisEvaluatedPerFace[face][q][TetFaces::kIndices[face][i]];
          }
        }
      }
      return basis;
    }();
    return kNodeBasis[_faceNum];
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

  /**
    Evaluate map and dmap for one quadrature point given nodal positions
  */
  void QuadraturePointEvaluateMap(
      int qpoint,
      NdArray<real, 4, 3> const& nodesCrds,
      NdArray<real, 3>& outMap,
      NdArray<real, 3, 3>& outDMap) const {
    // Here we are using an isoparametric map
    outMap = {};
    outDMap = {};

    for (int f = 0; f < kNumDofs; ++f) {
      // Get the map of the quadrature point
      outMap += GetBasisEvaluated()[qpoint][f] * nodesCrds[f];

      // Get the tangent map at the quadrature point
      outDMap += Outer(nodesCrds[f], kDBasisEvaluatedPerFace[_faceNum][qpoint][f]);
    }
  }

  /**
    Evaluate weight and normal for one quadrature point given the inverse of the map
  */
  void QuadraturePointEvaluateWeightNormal(
      int qpoint,
      real dMapDet,
      NdArray<real, 3, 3> const& dMapInv,
      real& outWeight,
      NdArray<real, 3>& outNormal) const {
    // Compute quadrature weights using Nanson's formula for metric change
    outWeight = 0_r;
    outNormal = {};
    for (int j = 0; j < kSpaceDim; ++j) {
      for (int i = 0; i < kSpaceDim; ++i) {
        outNormal[j] += dMapDet * dMapInv[i][j] * kReferenceNormals[_faceNum][i];
      }
      outWeight +=
          Sqr(outNormal[j]); // the square of the component of the Piola transform of the norm
    }
    outWeight = std::sqrt(outWeight); // the norm of the Piola transform of the norm
    // Normalize the normal
    for (int i = 0; i < kSpaceDim; ++i) {
      outNormal[i] /= outWeight;
    }
    outWeight *= kQuadratures[_faceNum].weights[qpoint]; // scale by the area of the face
  }

  // The quadrature of each face, and the basis functions and their gradients with respect to
  // parametric coordinates evaluated at its points. They depend only on the face.
  static constexpr NdArray<TetrahedralQuadrature<kNumQuadPoints>, 4> kQuadratures =
      GetTetrahedralTraceQuadratures<kNumQuadPoints>();
  static constexpr NdArray<NdArray<real, kNumQuadPoints, kNumDofs>, 4> kBasisEvaluatedPerFace =
      EvaluateBasis<ElementT::kPolyOrder>(kQuadratures);
  static constexpr NdArray<NdArray<real, kNumQuadPoints, kNumDofs, kSpaceDimParam>, 4>
      kDBasisEvaluatedPerFace = EvaluateBasisGradients<ElementT::kPolyOrder>(kQuadratures);

  // The normals to the parametric element faces (for each of the 4 face we have a 3 dimensional
  // normal)
  static constexpr real kSqrt3 = 1.732050807568877_r;
  static constexpr NdArray<real, 4, 3> kReferenceNormals = {
      Real3{0_r, 0_r, -1_r},
      Real3{0_r, -1_r, 0_r},
      Real3{-1_r, 0_r, 0_r},
      Real3{1_r / kSqrt3, 1_r / kSqrt3, 1_r / kSqrt3}};

  // The reference area of each of the faces
  static constexpr NdArray<real, 4> kReferenceFaceAreas = {
      1_r / 2_r,
      1_r / 2_r,
      1_r / 2_r,
      kSqrt3 / 2_r};

  // The array of mapped quadrature points into physical space
  NdArray<real, kNumQuadPoints, kSpaceDim> mapEvaluated;
};

} // namespace mochi::tetrahedral
