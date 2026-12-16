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

#include "mochi_common_components.h"
#include "mochi_contact.h"
#include "mochi_discretization_components.h"

#include <mochi_core/contact/contact_utils.h>
#include <mochi_core/geometry/spatial_hash_table.h>
#include <mochi_core/linear_algebra/block_sparse_matrix.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/overload_visitor.h>

#include <variant>

namespace mochi {

// A lightweight pseudo-element that makes the nodal collider representation look like a degenerate
// quadrature case: one "element" per mesh node, with exactly 1 DOF and 1 quadrature point whose
// basis function value is 1.0.
struct NodalColliderElement {
  static constexpr int kSpaceDim = 3;
  static constexpr int kNumDofs = 1;
  static constexpr int kNumQuadPoints = 1;
  // clang-format off
  static inline NdArray<real, 1, 1> const kBasisEvaluated = [] { NdArray<real, 1, 1> b{}; b[0][0] = 1_r; return b; }();
  // clang-format on

  int const elementIndex;
  Span<Real3 const> const coordinates;
  // For the nodal case, the "element" is a single node, so the connectivity is trivial.
  struct NodalConnectivity {
    int nodeIndex;
    NdArray<int, 1> operator[](int) const {
      return {nodeIndex};
    }
  };
  NodalConnectivity const connectivity;

  NdArray<real, 1, kSpaceDim> mapEvaluated;
  NdArray<real, 1> quadWeights;

  NodalColliderElement(
      int elementIndex,
      Span<Real3 const> coordinates,
      int globalNodeIndex,
      real weight)
      : elementIndex(elementIndex), coordinates(coordinates), connectivity{globalNodeIndex} {
    for (int d = 0; d < kSpaceDim; ++d) {
      mapEvaluated[0][d] = coordinates[globalNodeIndex][d];
    }
    quadWeights[0] = weight;
  }
};

using NodalColliderDiscretization = FemDiscretization<NodalColliderElement>;

// Collider-side point cloud discretization that supports nodal, surface (quadrature-based), and
// segment (1D curve) representations. Uses a multi-level dispatch: check for
// NodalColliderDiscretization first, then CFemSegmentDiscretization, then fall through to
// CFemSurfaceDiscretization::Visit() for the FEM surface element types. The dispatch happens once
// per algorithm function call (not in hot loops), so the cost is negligible.
struct CColliderPointCloudDiscretization {
  using variant_t = std::
      variant<NodalColliderDiscretization, CFemSurfaceDiscretization, CFemSegmentDiscretization>;
  variant_t value;

  // Number of DoFs per node in the displacement array. Must be set explicitly by the caller at
  // construction time (use kSpaceDim3 = 3 for spatial-only DoF layouts — shell, surface, and
  // nodal colliders — and fem::kNumRodFields = 4 for rods, whose nodes carry 3 displacement +
  // 1 twist DoF and where only the spatial components participate in position interpolation).
  int dofsPerNode{};

  explicit CColliderPointCloudDiscretization(NodalColliderDiscretization&& disc, int dofsPerNode)
      : value(std::move(disc)), dofsPerNode(dofsPerNode) {}
  explicit CColliderPointCloudDiscretization(CFemSurfaceDiscretization&& disc, int dofsPerNode)
      : value(std::move(disc)), dofsPerNode(dofsPerNode) {}
  explicit CColliderPointCloudDiscretization(CFemSegmentDiscretization&& disc, int dofsPerNode)
      : value(std::move(disc)), dofsPerNode(dofsPerNode) {}

  // Dispatches to the visitor with a concrete FemDiscretization<ElementT>. For the nodal case,
  // the visitor receives FemDiscretization<NodalColliderElement>. For the segment case, it
  // dispatches through CFemSegmentDiscretization::Visit(). For the surface case, it dispatches
  // through CFemSurfaceDiscretization::Visit() to resolve the concrete Pk2DElement type.
  template <typename Visitor>
  auto VisitCollider(Visitor&& vis) const {
    return std::visit(
        OverloadVisitor{
            [&](NodalColliderDiscretization const& nodal) { return vis(nodal); },
            [&](CFemSurfaceDiscretization const& fem) {
              return fem.Visit(std::forward<Visitor>(vis));
            },
            [&](CFemSegmentDiscretization const& segment) {
              return segment.Visit(std::forward<Visitor>(vis));
            }},
        value);
  }

  int GetNumColliderPoints() const {
    return VisitCollider([](auto const& disc) { return disc.GetNumQuadPoints(); });
  }
};

namespace details {
// Loads the displacements of a collider element's nodes.
template <typename DiscretizationT, typename ElementT>
[[nodiscard]] MOCHI_FORCE_INLINE NdArray<Vec4r, DiscretizationT::kNumEleNodes>
LoadColliderNodeDisplacements(
    ElementT const& element,
    int elementIndex,
    ColumnVectorView<real const> displacements,
    int dofsPerNode) {
  NdArray<Vec4r, DiscretizationT::kNumEleNodes> nodeDisplacements MOCHI_NO_INIT;
  for (int k = 0; k < DiscretizationT::kNumEleNodes; ++k) {
    int const dofOffset = element.connectivity[elementIndex][k] * dofsPerNode;
    nodeDisplacements[k] = Load<kSpaceDim3, Vec4r>(&displacements[dofOffset]);
  }
  return nodeDisplacements;
}

// Interpolates the current position of a collider point from the element's reference-configuration
// map and its nodes' displacements.
template <typename DiscretizationT, typename ElementT>
[[nodiscard]] MOCHI_FORCE_INLINE Vec4r InterpolateColliderPointPosition(
    ElementT const& element,
    int localQuadIndex,
    NdArray<Vec4r, DiscretizationT::kNumEleNodes> const& nodeDisplacements) {
  Vec4r position = ToSimd(element.mapEvaluated[localQuadIndex]);
  for (int k = 0; k < DiscretizationT::kNumEleNodes; ++k) {
    real const basisVal = DiscretizationT::ElementT::kBasisEvaluated[localQuadIndex][k];
    position += basisVal * nodeDisplacements[k];
  }
  return position;
}

// Interpolates the current position of a collider point, loading its element's node displacements.
template <typename DiscretizationT, typename ElementT>
[[nodiscard]] MOCHI_FORCE_INLINE Vec4r InterpolateColliderPointPosition(
    ElementT const& element,
    int elementIndex,
    int localQuadIndex,
    ColumnVectorView<real const> displacements,
    int dofsPerNode) {
  return InterpolateColliderPointPosition<DiscretizationT>(
      element,
      localQuadIndex,
      LoadColliderNodeDisplacements<DiscretizationT>(
          element, elementIndex, displacements, dofsPerNode));
}
} // namespace details

// The reference positions, in the actor's local frame, of a self-contacting point-cloud collider's
// points, by collider point index, and of its contact samples, by sample index: the inputs of the
// self-contact exclusion test. Built with the actor: whatever changes its reference configuration
// must rebuild it.
struct CPointCloudSelfContactReferencePositions : NoCopy {
  DynamicArray<Real3> colliderPoints;
  DynamicArray<Real3> samples;
};

/// Validates point-cloud collider parameters and their combined contact range.
void ValidatePointCloudColliderParams(
    PointCloudColliderParams const& params,
    ContactParams const& contactParams,
    Error& error);

SpatialHashTable CreateSpatialHashTable(
    PointCloudColliderParams const& params,
    CColliderPointCloudDiscretization const& colliderDiscretization,
    real contactThreshold);

// Gathers the self-contact reference positions of a point-cloud collider: those of its points and
// of its contact samples, the quadrature points of sampleDiscretization, a
// CFemSurfaceDiscretization or CFemSegmentDiscretization.
template <typename SampleDiscretizationT>
CPointCloudSelfContactReferencePositions CreatePointCloudSelfContactReferencePositions(
    CColliderPointCloudDiscretization const& colliderDiscretization,
    SampleDiscretizationT const& sampleDiscretization);

// ComputePointCloudContactIndices processes the colliding points in ranges of this many
// consecutive points, which ParallelForN runs independently. Larger ranges group more query points
// by bin, which speeds up single-threaded calls, but make fewer tasks, which slows down calls with
// many worker threads.
inline int constexpr kPointCloudCollidingPointsPerRange = 512;

// ComputePointCloudContactIndices sorts a call's pairs in one pass, with a counter per collider
// element on the stack, if they span at most this many elements.
inline int constexpr kPointCloudMaxStackAllocatedElements = 4096;

// Finds point pairs within the contact range, at the collider point positions colliderHashTable
// was filled with. Corresponding output entries identify each pair, and the pairs come by the
// collider point's element, then by colliding point, so that consecutive colliding points with the
// same DoFs, e.g. the samples of one element, make runs of pairs with the same DoFs on both sides
// (see ContactDetectionResult). Self-contact queries pass the collider's
// selfContactReferencePositions, null between actors, and omit pairs within the self-contact
// exclusion distance in the reference configuration; collidingPointSampleIndices maps their input
// points to samples, and an empty span denotes identity.
void ComputePointCloudContactIndices(
    PointCloudColliderParams const& pointCloudColliderParams,
    CColliderPointCloudDiscretization const& colliderDiscretization,
    TransformRT const& worldFromCollider,
    CPointCloudSelfContactReferencePositions const* selfContactReferencePositions,
    Span<Real3 const> collidingPointPositions,
    Span<int const> collidingPointSampleIndices,
    TransformRT const& worldFromColliding,
    SpatialHashTable const& colliderHashTable,
    real contactThreshold,
    DynamicArray<int>& outPointIndices,
    DynamicArray<int>& outColliderPointIndices);

// Computes contact fields for corresponding entries in pointIndices and colliderPointIndices.
void ComputePointCloudContactDetectionFields(
    CColliderPointCloudDiscretization const& colliderDiscretization,
    ColumnVectorView<real const> colliderDisplacements,
    TransformRT const& worldFromCollider,
    Span<Real3 const> collidingPointPositions,
    TransformRT const& worldFromColliding,
    Span<int const> pointIndices,
    Span<int const> colliderPointIndices,
    real radius,
    DynamicArray<Real3>& outPosColliding,
    SdfInfo* outSdfInfo,
    int* outNdofs,
    DynamicArray<real>* outColliderIntegrationWeights,
    DynamicArray<VMatrix3x3r>* outJacColliderFromWorld,
    DynamicArray<ColliderJacDofs>* outJacWorldFromDofs);

/// Assembles nodal weights from any FemDiscretization by accumulating basis-weighted quadrature.
/// Works for surface, segment, or any element type with the standard FemDiscretization interface.
/// @p numNodes is the number of nodes of the mesh the elements were built from.
template <typename ElementT>
DynamicArray<real> InitializeNodalWeights(
    FemDiscretization<ElementT> const& femDiscretization,
    int numNodes) {
  int constexpr kNumNodes = FemDiscretization<ElementT>::kNumEleNodes;
  int constexpr kNumQuadPoints = FemDiscretization<ElementT>::kNumQuads;
  int const numElements = isize(femDiscretization.femElements);
  MOCHI_ASSERT(numElements > 0, "Attempting to compute nodal weights with no elements");
  DynamicArray<real> nodalWeights(numNodes, 0_r);
  for (int elementIndex = 0; elementIndex < numElements; ++elementIndex) {
    auto const& element = femDiscretization.femElements[elementIndex];
    for (int localNodeIndex = 0; localNodeIndex < kNumNodes; ++localNodeIndex) {
      int const globalNodeIndex = element.connectivity[elementIndex][localNodeIndex];
      MOCHI_ASSERT_VERBOSE(
          globalNodeIndex >= 0 && globalNodeIndex < numNodes,
          "numNodes must exceed every node index referenced by the elements.");
      for (int quadPointIndex = 0; quadPointIndex < kNumQuadPoints; ++quadPointIndex) {
        real const basisEval = ElementT::kBasisEvaluated[quadPointIndex][localNodeIndex];
        real const quadPointWeight = element.quadWeights[quadPointIndex];
        nodalWeights[globalNodeIndex] += basisEval * quadPointWeight;
      }
    }
  }
  return nodalWeights;
}

// Spatial hash table of the collider's points. Before each collision detection pass, its island
// rebuilds it for the state being evaluated only if some actor's sync conservative potential
// colliders hold the collider or any actor has CRequiresFarSdfEvaluation. Far SDF queries can also
// read it when it holds the points of an earlier rebuild, or none (see CRequiresFarSdfEvaluation).
using CSpatialHashTable = SpatialHashTable;
struct CNodalWeights {
  CNodalWeights(DynamicArray<real> valuesIn) : values(std::move(valuesIn)) {}
  DynamicArray<real> values;
};

template <TimeStep kTimeStep>
void UpdateSpatialHashTable(
    ecs::Included<TagUsePointCloudContact>,
    CColliderPointCloudDiscretization const& colliderDiscretization,
    CFinalDisplacementRef<kTimeStep> const& colliderDisplacementsRef,
    CSpatialHashTable& outHashTable);

namespace point_cloud_contact {
void InitializeOnce(entt::registry& reg);
} // namespace point_cloud_contact

} // namespace mochi
