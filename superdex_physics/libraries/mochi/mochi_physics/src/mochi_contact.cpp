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

#include "mochi_contact.h"

#include "mochi_actor.h"
#include "mochi_actor_convergence.h"
#include "mochi_articulated_body.h"
#include "mochi_blended.h"
#include "mochi_capture.h"
#include "mochi_contact_anchors.h"
#include "mochi_contact_filter.h"
#include "mochi_deformable.h"
#include "mochi_ecs.h"
#include "mochi_ecs_utils.h"
#include "mochi_group.h"
#include "mochi_hyper_reduction.h"
#include "mochi_island.h"
#include "mochi_linear_contact_skin.h"
#include "mochi_point_cloud_contact.h"
#include "mochi_rigid.h"
#include "mochi_rod.h"
#include "mochi_scene_recorder.h"
#include "mochi_shell.h"
#include "mochi_simulation.h"
#include "mochi_skinned_contact.h"
#include "mochi_sleep.h"
#include "mochi_soft.h"
#include "mochi_soft_rom_systems.h"
#include "mochi_soft_skinned.h"
#include "mochi_step.h"

#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/geometry/batch_sphere.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/grid_sdf.h>
#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/precise_transform_rt.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/sparsity_utils.h>
#include <mochi_core/utils/spmat_utils.h>
#include <mochi_core/utils/string_utils.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

using namespace mochi;
using namespace mochi::experimental;

/*************************************************************************************************/

void mochi::InitializeContactSkinElementColumns(
    CFemSurfaceDiscretization const& surfaceDisc,
    SparseMatrixView<Real3 const> skinningJacobian,
    ContactSkinElementColumns& outColumns) {
  MOCHI_PROFILE_SCOPE();

  outColumns = {};
  surfaceDisc.Visit([&](auto const& discImpl) {
    using DiscT = std::decay_t<decltype(discImpl)>;
    using ElementT = typename DiscT::ElementT;
    static_assert(
        ElementT::kNumNodes == ContactSkinElementColumns::kNodesPerElement,
        "Contact skinning supports triangular surfaces.");

    int const numElements = isize(discImpl.femElements);
    MOCHI_ASSERT_VERBOSE(
        discImpl.GetNumQuadPoints() == numElements * ElementT::kNumQuadPoints,
        "Unexpected contact-surface sample layout.");

    outColumns.elementDofOffsets.reserve(numElements + 1);
    outColumns.elementDofOffsets.push_back(0);
    outColumns.nodeEntryColumnOffsets.reserve(numElements * ElementT::kNumNodes + 1);
    outColumns.nodeEntryColumnOffsets.push_back(0);

    DynamicArray<int> elementDofs;
    for (int elementIndex = 0; elementIndex < numElements; ++elementIndex) {
      auto const nodes = discImpl.femElements[elementIndex].Nodes();
      elementDofs.clear();
      for (int node = 0; node < ElementT::kNumNodes; ++node) {
        int const skinNode = nodes[node];
        MOCHI_ASSERT_VERBOSE(
            skinNode >= 0 && skinNode < skinningJacobian.Rows(),
            "Contact-surface node is outside the skinning Jacobian.");
        auto const rowDofs = skinningJacobian.Indices(skinNode);
        for (int i = 0; i < isize(rowDofs); ++i) {
          MOCHI_ASSERT_VERBOSE(
              rowDofs[i] >= 0 && rowDofs[i] < skinningJacobian.Cols(),
              "Skinning Jacobian DoF is out of range.");
          MOCHI_ASSERT_VERBOSE(
              i == 0 || rowDofs[i - 1] < rowDofs[i],
              "Skinning Jacobian rows must be sorted and duplicate-free.");
        }
        elementDofs.append(rowDofs);
      }

      std::sort(elementDofs.begin(), elementDofs.end());
      elementDofs.erase(std::unique(elementDofs.begin(), elementDofs.end()), elementDofs.end());
      MOCHI_ASSERT_VERBOSE(!elementDofs.empty(), "Contact-surface elements must affect a DoF.");
      outColumns.elementDofIndices.append(elementDofs);
      outColumns.elementDofOffsets.push_back(isize(outColumns.elementDofIndices));

      for (int node = 0; node < ElementT::kNumNodes; ++node) {
        auto const rowDofs = skinningJacobian.Indices(nodes[node]);
        for (int dof : rowDofs) {
          auto* const it = std::lower_bound(elementDofs.begin(), elementDofs.end(), dof);
          MOCHI_ASSERT_VERBOSE(it != elementDofs.end() && *it == dof);
          outColumns.nodeEntryColumns.push_back(static_cast<int>(it - elementDofs.begin()));
        }
        outColumns.nodeEntryColumnOffsets.push_back(isize(outColumns.nodeEntryColumns));
      }
    }
  });
}

// Writes the colliding Jacobian of the contacts of a query. Each contact acts on the DoFs of its
// element (see ContactSkinElementColumns): each column sums the skinning Jacobian entries of the
// element's nodes on its DoF, weighted by the sample's basis weights, and maps the sum from actor
// space to the collider's frame.
template <typename ElementT>
static void WriteContactSkinCollidingJacobian(
    Span<ElementT const> femElements,
    ContactSkinElementColumns const& elementColumns,
    SparseMatrixView<Real3 const> skinningJacobian,
    VMatrix3x3r const& worldFromLocalT,
    int dofOffset,
    ContactDetectionResult const& query,
    ContactJac& outJac) {
  static_assert(
      ElementT::kNumNodes == ContactSkinElementColumns::kNodesPerElement,
      "Contact skinning supports triangular surfaces.");
  MOCHI_ASSERT_VERBOSE(
      elementColumns.NumElements() == isize(femElements),
      "Contact-skin element columns do not match the surface discretization.");

  Span<int const> const sampleIndices = query.sampleIndices;
  int width = 0;
  for (int sample : sampleIndices) {
    width = Max(width, isize(elementColumns.ElementDofIndices(sample / ElementT::kNumQuadPoints)));
  }
  outJac.Resize(/*sharedDoFs=*/false, /*sharedJacs=*/false, width, isize(sampleIndices));

  // Column sums in actor space, in full SIMD vectors so that each addition reloads a full-width
  // store (store-to-load forwarding).
  int constexpr kMaxStackColumns = 64;
  MOCHI_FILO_STACK_ALLOCATOR(allocator, kMaxStackColumns * sizeof(Vec4r) + alignof(Vec4r));
  DynamicArray<Vec4r> columnSums(&allocator);
  columnSums.resize_noinit(width);

  Span<VMatrix3x3r const> const colliderFromWorld = query.jacColliderFromWorld;
  MOCHI_ASSERT_VERBOSE(
      isize(colliderFromWorld) == 1 || isize(colliderFromWorld) == isize(sampleIndices),
      "Inconsistent to-collider Jacobians.");

  // One to-collider Jacobian for all contacts, e.g. for rigid and point-cloud colliders.
  bool const hasSharedColliderFrame = isize(colliderFromWorld) == 1;
  VMatrix3x3r const sharedColliderFromLocalT =
      Dot3x3(worldFromLocalT, Transpose3x3(colliderFromWorld[0]));

  static_assert(decltype(outJac.Jac(0))::kIsColMajor, "Requires contiguous Jacobian columns");
  for (int i = 0; i < isize(sampleIndices); ++i) {
    int const sample = sampleIndices[i];
    int const element = sample / ElementT::kNumQuadPoints;
    Span<int const> const dofs = elementColumns.ElementDofIndices(element);
    int const numDofs = isize(dofs);
    NdArray<int, ElementT::kNumNodes> const nodes = GetNodeInfo(femElements, sample);
    NdArray<real, ElementT::kNumNodes> const weights = GetWeightInfo<ElementT>(sample);
    Fill(MakeSpan(columnSums).subspan(0, numDofs), Vec4r{});
    for (int k = 0; k < ElementT::kNumNodes; ++k) {
      Span<Real3 const> const entries = skinningJacobian.Values(nodes[k]);
      Span<int const> const columns = elementColumns.NodeEntryColumns(element, k);
      MOCHI_ASSERT_VERBOSE(
          isize(entries) == isize(columns),
          "The skinning Jacobian's sparsity changed after its element columns were built.");
      for (int j = 0; j < isize(entries); ++j) {
        MOCHI_ASSERT_VERBOSE(
            skinningJacobian.Indices(nodes[k])[j] == dofs[columns[j]],
            "The skinning Jacobian's sparsity changed after its element columns were built.");
        columnSums[columns[j]] += weights[k] * ToSimd(entries[j]);
      }
    }

    VMatrix3x3r const colliderFromLocalT = hasSharedColliderFrame
        ? sharedColliderFromLocalT
        : Dot3x3(worldFromLocalT, Transpose3x3(colliderFromWorld[i]));
    auto jac = outJac.Jac(i);
    for (int c = 0; c < numDofs; ++c) {
      Store<3>(jac.Col(c).Data(), DotVecMat3x3(columnSums[c], colliderFromLocalT));
    }
    jac.RightCols(width - numDofs).SetZero();

    Span<int> const inds = outJac.Inds(i);
    for (int c = 0; c < numDofs; ++c) {
      inds[c] = dofOffset + dofs[c];
    }
    Fill(inds.subspan(numDofs), inds[0]);
  }
}

void mochi::SetupContactSkinCollidingJacobians(
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CFemSurfaceDiscretization const& surfaceDisc,
    CRootTransform const& transform,
    CDofOffset const& dofOffset,
    CContactSkinningData const& skinningData,
    CCollJacs<CollRole::Colliding>& outJacobians) {
  MOCHI_PROFILE_SCOPE();

  VMatrix3x3r const worldFromLocalT =
      ToVMatrix3x3Transpose(transform.GetWorldFromLocal().GetRotation());

  surfaceDisc.Visit([&](auto const& discImpl) {
    ParallelForEach(
        "SetupContactSkinCollidingJacobians Range", outJacobians, 1, [&](JacData& jacData) {
          if (jacData.query->sampleIndices.empty()) {
            return;
          }

          ContactJac& contactJac = jacData.PrepareJacs(1).front();
          WriteContactSkinCollidingJacobian(
              MakeConstSpan(discImpl.femElements),
              skinningData.elementColumns,
              AsConstView(skinningData.jacobian),
              worldFromLocalT,
              dofOffset.dofsOffset,
              *jacData.query,
              contactJac);
          contactJac.CompressIndices();
        });
  });
}

namespace {
// The contact bounds of a non-static collider. Its island's CollisionDetectionPipeline computes
// them before collision detection, for that call only.
struct CColliderWorldBounds {
  AnyShape shape;
  // Whether some actor's CConservativePotentialColliders</*kIsSync*/ true> holds this collider.
  // Collision detection reads `shape`, the mapped SDF (see CSdfMapping) and the spatial hash table
  // of such colliders only, so their islands update them only when this is set.
  bool isPotentialSyncCollider = false;
};
} // namespace

// Whether some actor's sync conservative potential colliders hold the collider [e]. Async lists
// need no flag: they hold only static colliders, as DetectCollisionsWithPotentialColliders asserts,
// and mapped SDFs and spatial hash tables exist only on deformable actors, which are never static.
[[nodiscard]] static bool IsPotentialSyncCollider(ecs::Registry const& reg, ecs::Entity e) {
  auto const* bounds = ecs::TryGet<CColliderWorldBounds const>(reg, e);
  return bounds && bounds->isPotentialSyncCollider;
}

// A collider's world-space bounds, padded for contact and for the rounding of their placement.
[[nodiscard]] static AnyShape ComputeColliderWorldBounds(
    TransformRT const& worldFromCollider,
    CBoundingVolume const& bounds,
    CContactParams const& params) {
  return TransformShape(
      worldFromCollider,
      ExpandColliderBoundsForContact(
          bounds.localShape, params, GetRoundingPadding(worldFromCollider)));
}

// Find all the entities that might collide with the colliding actor. Cull the ones that don't
// overlap the colliding's bounding volume at all. Outputs CPotentialColliders with a list of the
// entities that are worth considering for collision detection.
template <bool kIsSync, TimeStep kTimeStep>
static void UpdatePotentialColliders(
    ecs::Registry const& reg,
    ecs::Entity colliding,
    CBoundingVolume const& boundsColliding,
    CConservativePotentialColliders<kIsSync> const& conservativeColliders,
    CRootTransform const& rootColliding,
    CTimeIntegratorState const& intState,
    CPotentialColliders<kIsSync>& potentialColliders) {
  MOCHI_PROFILE_SCOPE();

  // Discard previous colliders
  potentialColliders.clear();

  // The potential colliders are a subset of the conservative ones.
  if (conservativeColliders.empty()) {
    return;
  }

  TransformRT const worldFromColliding =
      ToTransformRT(GetContactRootTransform<kTimeStep>(intState, reg, colliding, rootColliding));

  // The colliding padding pads the colliding bounds, because the collider bounds are shared by all
  // colliding actors. Colliders that ignore it are culled conservatively. The rounding padding
  // covers the placement of the colliding bounds, as ComputeColliderWorldBounds does for colliders.
  real const collidingBoundsPadding =
      ecs::Get<CContactParams const>(reg, colliding).collidingPenaltyThresholdPadding +
      GetRoundingPadding(worldFromColliding);

  // conservativeColliders lists actors that overlap the CConservativeStepBounds of the colliding
  // actor. Collider types and contact filtering have already been taken into account. We simply
  // have to find the subset of those actors which also overlap the colliding's tight fitting
  // bounds.
  AnyShape const worldBoundsColliding = TransformShape(
      worldFromColliding, ExpandShape(boundsColliding.localShape, collidingBoundsPadding));

#if MOCHI_ASSERT_VERBOSE_ENABLED
  ecs::Entity const islandColliding = ecs::Get<CIslandMemberInfo const>(reg, colliding).island;
  for (ecs::Entity const collider : conservativeColliders) {
    MOCHI_ASSERT_VERBOSE(
        (ecs::HasAll<CBoundingVolume, CColliderInfo, CContactParams, CRootTransform>(
            reg, collider)),
        "Entities listed by CConservativePotentialColliders should have all of these components.");

    // Colliders must not have type "none".
    MOCHI_ASSERT_VERBOSE(
        ecs::Get<CColliderInfo const>(reg, collider).type != ColliderType::None,
        "CConservativePotentialColliders should only list entities with valid colliders.");

    MOCHI_ASSERT_VERBOSE(
        !kIsSync || ecs::Get<CIslandMemberInfo const>(reg, collider).island == islandColliding,
        "Sync colliders should be members of the colliding actor's island.");
    MOCHI_ASSERT_VERBOSE(
        !kIsSync ||
            (ecs::Has<CColliderWorldBounds>(reg, collider) &&
             ecs::Get<CColliderWorldBounds const>(reg, collider).isPotentialSyncCollider),
        "Sync colliders should be flagged, so that their island computes their bounds.");
  }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  if constexpr (kIsSync) {
    // A bounding sphere test culls most of the distant Obbs before the exact test.
    Sphere const sphereColliding = GetBoundingSphere(worldBoundsColliding);

    // Precondition: this island's CollisionDetectionPipeline computed these bounds in this call.
    auto const& colliderWorldBounds = ecs::FindPool<CColliderWorldBounds>(reg);
    for (ecs::Entity const collider : conservativeColliders) {
      AnyShape const& worldBoundsCollider = colliderWorldBounds.get(collider).shape;
      bool const isCulled = std::holds_alternative<Obb>(worldBoundsCollider) &&
          IsObbOutsideSphere(std::get<Obb>(worldBoundsCollider), sphereColliding);
      if (!isCulled && HasOverlap(worldBoundsColliding, worldBoundsCollider)) {
        potentialColliders.emplace_back(collider);
      }
    }
  } else {
    // Async colliders are static, and other islands read them concurrently.
    auto const& rootTransforms = ecs::FindPool<CRootTransform>(reg);
    auto const& boundingVolumes = ecs::FindPool<CBoundingVolume>(reg);
    auto const& contactParams = ecs::FindPool<CContactParams>(reg);
    for (ecs::Entity const collider : conservativeColliders) {
      AnyShape const worldBoundsCollider = ComputeColliderWorldBounds(
          ToTransformRT(
              GetStaticColliderTransform<kTimeStep>(
                  intState, reg, collider, rootTransforms.get(collider))),
          boundingVolumes.get(collider),
          contactParams.get(collider));
      if (HasOverlap(worldBoundsColliding, worldBoundsCollider)) {
        potentialColliders.emplace_back(collider);
      }
    }
  }
}

// The current and stage-start queries both take their relative pose from this function, which is
// not inlined, so equal poses give identical results and a resting pair doesn't creep.
[[nodiscard]] MOCHI_NO_INLINE static PreciseTransformRT ComputeColliderFromColliding(
    PreciseTransformRT const& parentFromColliding,
    PreciseTransformRT const& parentFromCollider) {
  return InvertAndCompose(parentFromCollider, parentFromColliding);
}

template <class T>
[[nodiscard]] static MOCHI_FORCE_INLINE auto const& GetColliderShape(T const& collider) {
  return collider.shape;
}

[[nodiscard]] static MOCHI_FORCE_INLINE MeshCollider const& GetColliderShape(
    CMeshCollider const& collider) {
  return collider;
}

// Note: outContacts and outSdf are in the collider's frame, with outContacts measured from
// positionsOrigin (see ContactDetectionResult::positionsOrigin).
template <class T>
static void QueryShape(
    ecs::Registry const& reg,
    ecs::Entity collider,
    ecs::Entity /* colliding */,
    AnyShape const& /* colliderBoundsInCollider */,
    Quaternion const& /* worldFromColliderRot */,
    ContactQueryFrame const& frame,
    Span<Real3 const> positionsInColliding,
    Span<int const> /* indicesToQuery */,
    ContactDetectionParams const& params,
    Span<int const> /* colliderFeatureIndices */,
    DynamicArray<int>& outIndices,
    DynamicArray<int>* /* outColliderFeatureIndices */,
    DynamicArray<Real3>& outContacts,
    SdfInfo& outSdf,
    bool& outIsSdfGradUnitary,
    int* /* outNDofs */,
    DynamicArray<real>* /* outColliderIntegrationWeights */,
    DynamicArray<VMatrix3x3r>* /* outMapJac */,
    DynamicArray<ColliderJacDofs>* /* outDofsJac */) {
  // Run the query.
  FindPointContactsParallel(
      positionsInColliding,
      &GetColliderShape(ecs::Get<T const>(reg, collider)),
      params,
      frame,
      outIndices,
      outContacts,
      outSdf,
      outIsSdfGradUnitary);
}

// The pose of a query's points in the space of the collider's SDF, given their pose in the
// collider's. The two spaces differ by the rigid transform of ROM colliders.
template <TimeStep kTimeStep>
[[nodiscard]] static PreciseTransformRT GetSdfFromPoints(
    ecs::Registry const& reg,
    ecs::Entity collider,
    PreciseTransformRT const& colliderFromPoints) {
  if (ecs::Has<TagRomActor>(reg, collider)) {
    if (auto const colliderFromSdf = rom::GetRigidTransform<kTimeStep>(reg, collider)) {
      return ComputeColliderFromColliding(
          colliderFromPoints, ToPreciseTransformRT(*colliderFromSdf));
    }
  }
  return colliderFromPoints;
}

// Note: outContacts and outSdf are in SDF space, in the reference configuration for mapped SDFs,
// with outContacts measured from positionsOrigin, which must be zero for mapped SDFs.
template <TimeStep kTimeStep>
static void QuerySdf(
    ecs::Registry const& reg,
    ecs::Entity collider,
    ecs::Entity /* colliding */,
    AnyShape const& colliderBoundsInCollider,
    Quaternion const& worldFromColliderRot,
    ContactQueryFrame const& frame,
    Span<Real3 const> positionsInColliding,
    Span<int const> /* indicesToQuery */,
    ContactDetectionParams const& params,
    Span<int const> /* colliderFeatureIndices */,
    DynamicArray<int>& outIndices,
    DynamicArray<int>* /* outColliderFeatureIndices */,
    DynamicArray<Real3>& outContacts,
    SdfInfo& outSdf,
    bool& outIsSdfGradUnitary,
    int* outNDofs,
    DynamicArray<real>* /* outColliderIntegrationWeights */,
    DynamicArray<VMatrix3x3r>* outMapJac,
    DynamicArray<ColliderJacDofs>* outDofsJac) {
  // Get Sdf collider
  auto const* sdf = ecs::Get<CSdfCollider const>(reg, collider).shape.get();

  // Check if there's a mapping
  auto const* map = static_cast<std::unique_ptr<BaseMap> const*>(
      ecs::TryGet<CSdfMapping<kTimeStep> const>(reg, collider));
  if (map) {
    MOCHI_ASSERT_VERBOSE(
        frame.positionsOrigin == Double3{},
        "Contact with mapped colliders has no positions origin.");

    // Transform collider bounds to SDF space.
    auto const sdfFromCollider =
        ToTransformRT(GetSdfFromPoints<kTimeStep>(reg, collider, PreciseTransformRT{}));
    auto colliderBoundsInSdf = TransformShape(sdfFromCollider, colliderBoundsInCollider);

    // Create a MappedSdfCollider
    MappedSdfCollider mappedCollider{.shape = sdf, .mapping = map->get()};

    // Run the query
    FindPointContactsMapped(
        positionsInColliding,
        &mappedCollider,
        params,
        GetSdfFromPoints<kTimeStep>(reg, collider, frame.colliderFromPoints),
        colliderBoundsInSdf,
        outIndices,
        outContacts,
        &outSdf,
        outIsSdfGradUnitary,
        outNDofs,
        outMapJac,
        outDofsJac);

    // The map's Jacobians are in SDF space. Rotate them so that outMapJac is the derivative of the
    // reference position wrt the world position, and outDofsJac that of the world position wrt the
    // DoFs.
    VMatrix3x3r const rotSdfFromWorld =
        ToVMatrix3x3Transpose(worldFromColliderRot * sdfFromCollider.GetRotation().GetConjugate());
    if (outMapJac) {
      for (auto& jac : *outMapJac) {
        jac = Dot3x3(jac, rotSdfFromWorld);
      }
    }
    if (outDofsJac) {
      int const numDofs = mappedCollider.mapping->GetNumDofs();
      for (auto& dofsJac : *outDofsJac) {
        for (int j = 0; j < numDofs; ++j) {
          dofsJac.jac[j] = DotVecMat3x3(dofsJac.jac[j], rotSdfFromWorld);
        }
      }
    }
  } else {
    // Run the query with a regular SDF.
    auto const* gridSdf = dynamic_cast<GridSdf const*>(sdf);
    MOCHI_ASSERT(gridSdf, "Only grid SDF is supported.");
    FindPointContactsT(
        positionsInColliding,
        gridSdf,
        params,
        frame,
        outIndices,
        outContacts,
        outSdf,
        outIsSdfGradUnitary);
  }
}

template <TimeStep kTimeStep>
static void QueryPointCloud(
    ecs::Registry const& reg,
    ecs::Entity collider,
    ecs::Entity colliding,
    AnyShape const& /* colliderBoundsInCollider */,
    Quaternion const& worldFromColliderRot,
    ContactQueryFrame const& frame,
    Span<Real3 const> positionsInColliding,
    Span<int const> indicesToQuery,
    ContactDetectionParams const& /* params */,
    Span<int const> colliderFeatureIndices,
    DynamicArray<int>& outIndices,
    DynamicArray<int>* outColliderFeatureIndices,
    DynamicArray<Real3>& outContacts,
    SdfInfo& outSdf,
    bool& outIsSdfGradUnitary,
    int* outNDofs,
    DynamicArray<real>* outColliderIntegrationWeights,
    DynamicArray<VMatrix3x3r>* outMapJac,
    DynamicArray<ColliderJacDofs>* outDofsJac) {
  MOCHI_ASSERT(
      kTimeStep == TimeStep::Current || kTimeStep == TimeStep::StageStart,
      "QueryPointCloud assumes TimeStep::Current or TimeStep::StageStart");
  MOCHI_ASSERT_VERBOSE(
      colliderFeatureIndices.empty() == (outColliderFeatureIndices != nullptr),
      "Provide or request collider features, but not both or neither.");
  MOCHI_ASSERT_VERBOSE(
      ecs::Has<TagUsePointCloudContact>(reg, collider),
      "QueryPointCloud must only be called for point-cloud colliders.");

  // SDF gradients are explicitly normalized for point-cloud colliders.
  outIsSdfGradUnitary = true;

  bool const selfContact = (colliding == collider);
  TransformRT const colliderFromColliding = ToTransformRT(frame.colliderFromPoints);

  // Get collider-side data from registry.
  auto const& colliderDiscretization =
      ecs::Get<CColliderPointCloudDiscretization const>(reg, collider);
  ColumnVectorView<real const> colliderDisplacements =
      ecs::Get<CFinalDisplacementRef<kTimeStep> const>(reg, collider).value;
  auto const& params = ecs::Get<CPointCloudColliderParams const>(reg, collider);
  auto const& contactParams = ecs::Get<CContactParams const>(reg, collider);

  if (colliderFeatureIndices.empty()) {
    auto const& colliderSpatialHashTable = ecs::Get<CSpatialHashTable const>(reg, collider);

    // Find colliding-point/collider-point pairs within the contact range.
    ComputePointCloudContactIndices(
        params,
        colliderDiscretization,
        selfContact ? &ecs::Get<CPointCloudSelfContactReferencePositions const>(reg, collider)
                    : nullptr,
        positionsInColliding,
        indicesToQuery,
        colliderFromColliding,
        colliderSpatialHashTable,
        contactParams.GetPenaltyThresholdDist(true),
        outIndices,
        *outColliderFeatureIndices);
  } else {
    // Skip the secondary culling based on the spatial hash table, fill in outIndices with an
    // identity mapping, and use colliderFeatureIndices as input (computed in a previous pass).
    MOCHI_ASSERT_VERBOSE(
        isize(positionsInColliding) == isize(colliderFeatureIndices),
        "Size mismatch between colliding samples and collider points.");
    outIndices.resize_noinit(positionsInColliding.size());
    std::iota(outIndices.begin(), outIndices.end(), 0);
  }

  Span<int const> colliderPointIndicesToUse = outColliderFeatureIndices != nullptr
      ? MakeConstSpan(*outColliderFeatureIndices)
      : colliderFeatureIndices;

  // Compute contact fields for the selected point pairs.
  ComputePointCloudContactDetectionFields(
      colliderDiscretization,
      colliderDisplacements,
      worldFromColliderRot,
      positionsInColliding,
      colliderFromColliding,
      outIndices,
      colliderPointIndicesToUse,
      params.radius,
      outContacts,
      &outSdf,
      outNDofs,
      outColliderIntegrationWeights,
      outMapJac,
      outDofsJac);
}

/*
  Get the query function pointer for full collision detection (points and distances)
*/
template <TimeStep kTimeStep>
static auto GetQueryFuncForPointsAndSdf(ecs::Registry const& reg, ecs::Entity collider) {
  auto const colliderType = ecs::Get<CColliderInfo const>(reg, collider).type;
  auto queryFunc = &QueryShape<CBoxCollider>;
  switch (colliderType) {
    case ColliderType::Sphere: {
      queryFunc = &QueryShape<CSphereCollider>;
    } break;
    case ColliderType::Plane: {
      queryFunc = &QueryShape<CPlaneCollider>;
    } break;
    case ColliderType::Mesh: {
      queryFunc = &QueryShape<CMeshCollider>;
    } break;
    case ColliderType::Sdf: {
      queryFunc = &QuerySdf<kTimeStep>;
    } break;
    case ColliderType::PointCloud: {
      queryFunc = &QueryPointCloud<kTimeStep>;
    } break;
    case ColliderType::Auto: {
      MOCHI_ASSERT(false, "ColliderType::Auto should have been resolved before reaching here.");
    } break;
    case ColliderType::None: {
      MOCHI_ASSERT(false, "Expected a collider.");
    } break;
    default:
      break;
  }
  static_assert(
      static_cast<int>(ColliderType::Count) == 8,
      "Please update the switch statement above if ColliderType enum changes");

  return queryFunc;
}

// Not inlined, so equal poses give bit-identical matrices at every call site.
MOCHI_NO_INLINE VMatrix4x4d mochi::StageDisplacement::ComputeColliderFromCollidingMatT(
    PreciseTransformRT const& worldFromColliding,
    PreciseTransformRT const& worldFromCollider) {
  Quaternion const colliderFromWorld = worldFromCollider.rotation.GetConjugate();
  Vec4d const rotation = mochi::details::MultiplyQuaternions(
      StaticCast<Vec4d>(colliderFromWorld.data),
      StaticCast<Vec4d>(worldFromColliding.rotation.data));
  auto const rotate = [&](Double3 const& axis) MOCHI_FORCE_INLINE_LAMBDA {
    return ToSimd(RotateNormalized(rotation, axis));
  };

  return {
      rotate({1.0, 0.0, 0.0}),
      rotate({0.0, 1.0, 0.0}),
      rotate({0.0, 0.0, 1.0}),
      ToSimd(
          RotateNormalized(
              colliderFromWorld, worldFromColliding.translation - worldFromCollider.translation),
          1.0)};
}

// Stage-start positions are the current positions minus each sample's displacement, so they are
// equal for a stationary pair however the query rounded positions.
static void TransformToCollider(
    [[maybe_unused]] ecs::Registry const& reg,
    [[maybe_unused]] ecs::Entity collider,
    PreciseTransformRT const& worldFromColliding,
    PreciseTransformRT const& worldFromCollidingStageStart,
    PreciseTransformRT const& worldFromCollider,
    PreciseTransformRT const& worldFromColliderStageStart,
    Span<Real3 const> samples,
    Span<Real3 const> samplesStageStart,
    Span<int const> sampleIndices,
    Span<int const> /* colliderFeatureIndices */,
    Span<Real3 const> posColliding,
    DynamicArray<Real3>& /* positionsBuffer */,
    DynamicArray<int>& /* outIndices */,
    DynamicArray<Real3>& outPosCollidingStageStart) {
  MOCHI_ASSERT_VERBOSE(
      (ecs::HasAny<TagRigidActor, TagStaticActor>(reg, collider)),
      "TransformToCollider must only be called for rigid colliders.");
  MOCHI_ASSERT_VERBOSE(
      posColliding.size() == sampleIndices.size(), "Expected one current position per contact.");
  StageDisplacement const displacement(
      worldFromColliding,
      worldFromCollidingStageStart,
      worldFromCollider,
      worldFromColliderStageStart,
      samples,
      samplesStageStart);
  int const numContacts = isize(sampleIndices);
  outPosCollidingStageStart.resize_noinit(numContacts);
  for (int i = 0; i < numContacts; ++i) {
    outPosCollidingStageStart[i] = posColliding[i] - displacement(sampleIndices[i]);
  }
}

static void MapToCollider(
    ecs::Registry const& reg,
    ecs::Entity collider,
    PreciseTransformRT const& /* worldFromColliding */,
    PreciseTransformRT const& worldFromCollidingStageStart,
    PreciseTransformRT const& /* worldFromCollider */,
    PreciseTransformRT const& worldFromColliderStageStart,
    Span<Real3 const> /* samples */,
    Span<Real3 const> samplesStageStart,
    Span<int const> sampleIndices,
    Span<int const> /* colliderFeatureIndices */,
    Span<Real3 const> /* posColliding */,
    DynamicArray<Real3>& positionsBuffer,
    DynamicArray<int>& outIndices,
    DynamicArray<Real3>& outPosCollidingStageStart) {
  // The query takes contiguous points.
  positionsBuffer.clear();
  positionsBuffer.reserve(sampleIndices.size());
  for (auto const& i : sampleIndices) {
    positionsBuffer.push_back(samplesStageStart[i]);
  }

  // Get collider shape and mapping
  auto const& sdfCollider = ecs::Get<CSdfCollider const>(reg, collider);
  auto const& map = ecs::Get<CSdfMapping<TimeStep::StageStart> const>(reg, collider);

  // Create a MappedSdfCollider
  MappedSdfCollider mappedCollider{.shape = sdfCollider.shape.get(), .mapping = map.get()};

  // Set infinite tolerance and collider bounds.
  ContactDetectionParams detectionParams;
  detectionParams.tolerance = kInf;
  Sphere colliderBounds(Real3{}, kInf);

  // Run the query
  bool isSdfGradUnitary{}; // unused
  FindPointContactsMapped(
      positionsBuffer,
      &mappedCollider,
      detectionParams,
      GetSdfFromPoints<TimeStep::StageStart>(
          reg,
          collider,
          ComputeColliderFromColliding(worldFromCollidingStageStart, worldFromColliderStageStart)),
      colliderBounds,
      outIndices,
      outPosCollidingStageStart,
      /*outSdf*/ nullptr,
      isSdfGradUnitary,
      /*outNDofs*/ nullptr,
      /*outMapJac*/ nullptr,
      /*outDofsJac*/ nullptr);
}

// Points-only query for point-cloud colliders. This is a lightweight wrapper that extracts collider
// data from the registry and delegates to ComputePointCloudContactDetectionFields with null
// optional outputs.
static void QueryPointCloudPointsOnly(
    ecs::Registry const& reg,
    ecs::Entity collider,
    PreciseTransformRT const& /* worldFromColliding */,
    PreciseTransformRT const& worldFromCollidingStageStart,
    PreciseTransformRT const& /* worldFromCollider */,
    PreciseTransformRT const& worldFromColliderStageStart,
    Span<Real3 const> /* samples */,
    Span<Real3 const> samplesStageStart,
    Span<int const> sampleIndices,
    Span<int const> colliderFeatureIndices,
    Span<Real3 const> /* posColliding */,
    DynamicArray<Real3>& /* positionsBuffer */,
    DynamicArray<int>& /* outIndices */,
    DynamicArray<Real3>& outPosCollidingStageStart) {
  int const totalContacts = isize(colliderFeatureIndices);
  MOCHI_ASSERT_VERBOSE(
      isize(sampleIndices) == totalContacts,
      "Size mismatch between colliding samples and collider nodes.");
  if (totalContacts == 0) {
    return;
  }

  // Get collider-side data from registry.
  auto const& colliderDiscretization =
      ecs::Get<CColliderPointCloudDiscretization const>(reg, collider);
  ColumnVectorView<real const> colliderDisplacements =
      ecs::Get<CFinalDisplacementRef<TimeStep::StageStart> const>(reg, collider).value;

  // Call ComputePointCloudContactDetectionFields with null optional outputs. It reads the samples
  // through sampleIndices, so they need not be gathered.
  ComputePointCloudContactDetectionFields(
      colliderDiscretization,
      colliderDisplacements,
      worldFromColliderStageStart.rotation,
      samplesStageStart,
      ToTransformRT(
          ComputeColliderFromColliding(worldFromCollidingStageStart, worldFromColliderStageStart)),
      sampleIndices,
      colliderFeatureIndices,
      /*radius=*/0_r,
      outPosCollidingStageStart,
      /*outSdfInfo=*/nullptr,
      /*outNdofs=*/nullptr,
      /*outColliderIntegrationWeights=*/nullptr,
      /*outJacColliderFromWorld=*/nullptr,
      /*outJacWorldFromDofs=*/nullptr);
}

/*
  Get the query function pointer for stage-start contact positions (points only). Unsuffixed
  arguments are current values.
*/
static auto GetQueryFuncForPointsOnly(ecs::Registry const& reg, ecs::Entity collider) {
  auto const colliderType = ecs::Get<CColliderInfo const>(reg, collider).type;
  // MappedSdfCollider requires a special function. Point-cloud colliders use their own query.
  // Other colliders are rigid and just use a transform function.
  if (colliderType == ColliderType::PointCloud) {
    return &QueryPointCloudPointsOnly;
  }
  auto const* map = ecs::TryGet<CSdfMapping<TimeStep::StageStart> const>(reg, collider);
  return map ? &MapToCollider : &TransformToCollider;
}

/*
  Distribute an aggregate narrow-phase result to the active partition results. The function is
  templatized with TimeStep to distinguish behavior with TimeStep::Current and TimeStep::StageStart.
  In TimeStep::Current, both current and stage-start fields are populated. In TimeStep::StageStart,
  only current fields are populated (it's not necessary to populate the stage-start fields, because
  their content would be duplicated).
*/
template <TimeStep kTimeStep>
static void DistributeContactDetectionResultToPartitions(
    bool explicitNormals,
    ContactDetectionResult& sourceResult,
    Span<ContactDetectionResult*> resultPerPartition,
    CContactPartitions const& collisionPartitions) {
  static_assert(kTimeStep == TimeStep::Current || kTimeStep == TimeStep::StageStart);

  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(collisionPartitions.size() > 1, "Expected multiple partitions.");
  MOCHI_ASSERT_VERBOSE(resultPerPartition.size() == collisionPartitions.size());
  // TODO: Distribute and truncate jacWorldFromDofs, colliderIntegrationWeights, and
  // colliderFeatureIndices to support soft colliders.
  MOCHI_ASSERT_VERBOSE(
      sourceResult.jacColliderFromWorld.size() == 1, "Deformable colliders are not supported");
  MOCHI_ASSERT_VERBOSE(
      sourceResult.jacColliderFromWorldStageStart.empty() ||
          (explicitNormals && (sourceResult.jacColliderFromWorldStageStart.size() == 1)),
      "Unexpected size");

  for (int p = 1; p < isize(resultPerPartition); ++p) {
    auto* targetPartition = resultPerPartition[p];
    if (!targetPartition) {
      continue;
    }
    targetPartition->positionsOrigin = sourceResult.positionsOrigin;
    targetPartition->isSdfGradUnitary = sourceResult.isSdfGradUnitary;
    targetPartition->isNormalCollidingUnitary = sourceResult.isNormalCollidingUnitary;
    targetPartition->jacColliderFromWorld.resize_noinit(1);
    targetPartition->jacColliderFromWorld[0] = sourceResult.jacColliderFromWorld[0];
    if constexpr (kTimeStep == TimeStep::Current) {
      if (explicitNormals) {
        targetPartition->jacColliderFromWorldStageStart.resize_noinit(1);
        targetPartition->jacColliderFromWorldStageStart[0] =
            sourceResult.jacColliderFromWorldStageStart[0];
      }
    }
  }

  // Keep partition zero in the aggregate result so its arrays can be moved into the active result.
  int firstPartitionCount = 0;
  for (int i = 0; i < isize(sourceResult.sampleIndices); ++i) {
    int const sampleIdx = sourceResult.sampleIndices[i];
    int const partitionIdx = collisionPartitions.SampleIdxToPartitionIdx(sampleIdx);

    if (partitionIdx == 0) {
      if (i != firstPartitionCount) {
        sourceResult.sampleIndices[firstPartitionCount] = sampleIdx;

        // TODO: Copy arrays instead of individual points
        sourceResult.posColliding[firstPartitionCount] = sourceResult.posColliding[i];
        sourceResult.sdfInfo.grad[firstPartitionCount] = sourceResult.sdfInfo.grad[i];
        sourceResult.sdfInfo.val[firstPartitionCount] = sourceResult.sdfInfo.val[i];
        if constexpr (kTimeStep == TimeStep::Current) {
          sourceResult.posCollidingStageStart[firstPartitionCount] =
              sourceResult.posCollidingStageStart[i];
          if (explicitNormals) {
            sourceResult.sdfInfoStageStart.grad[firstPartitionCount] =
                sourceResult.sdfInfoStageStart.grad[i];
            sourceResult.sdfInfoStageStart.val[firstPartitionCount] =
                sourceResult.sdfInfoStageStart.val[i];
          }
        }
      }
      ++firstPartitionCount;
      continue;
    }

    auto* targetPartition = resultPerPartition[partitionIdx];
    MOCHI_ASSERT_VERBOSE(targetPartition, "Expected an active contact partition.");
    targetPartition->sampleIndices.push_back(sampleIdx);

    // TODO: Copy arrays instead of individual points
    targetPartition->posColliding.push_back(sourceResult.posColliding[i]);
    targetPartition->sdfInfo.grad.push_back(sourceResult.sdfInfo.grad[i]);
    targetPartition->sdfInfo.val.push_back(sourceResult.sdfInfo.val[i]);
    if constexpr (kTimeStep == TimeStep::Current) {
      targetPartition->posCollidingStageStart.push_back(sourceResult.posCollidingStageStart[i]);
      if (explicitNormals) {
        targetPartition->sdfInfoStageStart.push_back(
            sourceResult.sdfInfoStageStart.val[i], sourceResult.sdfInfoStageStart.grad[i]);
      }
    }
  }

  sourceResult.sampleIndices.resize(firstPartitionCount);
  sourceResult.posColliding.resize(firstPartitionCount);
  sourceResult.sdfInfo.resize(firstPartitionCount);
  if constexpr (kTimeStep == TimeStep::Current) {
    sourceResult.posCollidingStageStart.resize(firstPartitionCount);
    if (explicitNormals) {
      sourceResult.sdfInfoStageStart.resize(firstPartitionCount);
    }
  }
}

/**
 * @brief Filters sample points that are potentially in contact to reduce collision detection
 * workload.
 *
 * @param reg
 * @param colliding
 * @param collider
 * @param contactSamples
 * @param collidingBounds
 * @param colliderBounds
 * @param colliderFromColliding
 * @param culledPositionsBuffer Output buffer for filtered positions (only populated if culling
 *                              occurs)
 * @param culledIndicesBuffer   Output buffer for filtered indices (only populated if culling
 *                              occurs)
 *
 * @return A pair containing:
 *   - Span of positions to query for collision detection
 *   - Span of indices mapping these points to sample point indices (empty means identity mapping)
 *
 * @note The returned spans may point to:
 *   - culledPositionsBuffer/culledIndicesBuffer (if culling is performed)
 *   - contactSamples.activePositions/activeIndices (with subsampling but no culling)
 *   - contactSamples.positions (neither subsampling nor culling)
 */
template <TimeStep kTimeStep>
[[nodiscard]] static std::pair<Span<Real3 const>, Span<int const>> FilterSamplePointsForCollision(
    ecs::Registry const& reg,
    ecs::Entity colliding,
    ecs::Entity collider,
    ContactSamples const& contactSamples,
    AnyShape const& collidingBounds,
    AnyShape const& colliderBounds,
    TransformRT const& colliderFromColliding,
    DynamicArray<Real3>& culledPositionsBuffer,
    DynamicArray<int>& culledIndicesBuffer) {
  MOCHI_PROFILE_SCOPE();
  culledPositionsBuffer.clear();
  culledIndicesBuffer.clear();

  AnyShape const colliderBoundsInCollidingSpace =
      TransformShape(Invert(colliderFromColliding), colliderBounds);
  if (!HasOverlap(collidingBounds, colliderBoundsInCollidingSpace)) {
    return {{}, {}};
  }

  auto const* activeBoundaryFaces = ecs::TryGet<CActiveBoundaryFaces const>(reg, colliding);
  if (activeBoundaryFaces) {
    [[maybe_unused]] auto const numActiveSamples =
        activeBoundaryFaces->ViewIndices().size() * activeBoundaryFaces->NumQuadPerFace();
    MOCHI_ASSERT(
        (contactSamples.activePositions.size() == numActiveSamples) &&
            (contactSamples.activeIndices.size() == numActiveSamples),
        "Active sample points must have been computed before performing collision detection.");
  }

  Span<Real3 const> outPositionsToQuery = activeBoundaryFaces
      ? MakeConstSpan(contactSamples.activePositions)
      : contactSamples.positions;
  Span<int const> outIndices =
      activeBoundaryFaces ? MakeConstSpan(contactSamples.activeIndices) : Span<int const>{};

  // Cull sample points by checking the BSH tree of the (active) sample points against the
  // collider's bounding volume. For now, this is the only culling strategy. Other strategies may be
  // introduced in the future.
  if (contactSamples.bsh) {
    MOCHI_ASSERT(
        outPositionsToQuery.size() == contactSamples.bsh->GetNumSamples(),
        "Inconsistent number of sample points. Is the SphereTree tree up-to-date with the number of active sample points?");

    AnyBoundingVolume colliderBvForCulling;
    bool shouldCull = true;
    auto const colliderType = ecs::Get<CColliderInfo const>(reg, collider).type;
    switch (colliderType) {
      case ColliderType::Box:
      case ColliderType::Sphere:
      case ColliderType::Plane:
      case ColliderType::PointCloud: {
        // For Box, Sphere, Plane, and PointCloud colliders, cull against their BV. Box and Sphere
        // colliders are second-class citizens and could be optimized further:
        // - The BV of Box colliders is often OBB (tighter than AABB but with more expensive
        //   HadOverlap overloads). Using the AABB that bounds the OBB may be a better tradeoff.
        // - If the colliding's BV largely overlaps the collider's BV, it may be more efficient to
        //   skip culling altogether.
        // PointCloud colliders will do a secondary pass of culling within the query, using their
        // spatial hash tables.
        colliderBvForCulling = ToAnyBoundingVolume(colliderBoundsInCollidingSpace);
      } break;
      case ColliderType::Sdf: {
        // For SDF colliders, cull against their SDF level set.
        // TODO(T225595100): Support culling with mapping and/or rigid transform.
        shouldCull = !ecs::Has<CSdfMapping<kTimeStep>>(reg, collider) &&
            !rom::GetRigidTransform<kTimeStep>(reg, collider);
        if (shouldCull) {
          auto const* gridSdf =
              assert_cast<GridSdf const*>(ecs::Get<CSdfCollider const>(reg, collider).shape.get());
          auto const gridFromCollidingT = Dot4x4(
              ToVMatrix4x4Transpose(colliderFromColliding), gridSdf->GetGridFromActorTranspose());
          auto const& contactParams = ecs::Get<CContactParams const>(reg, collider);
          colliderBvForCulling = SdfBv{
              .gridSdf = gridSdf,
              .distanceThreshold = GetColliderPadding(contactParams) +
                  GetCollidingPadding(reg, colliding, collider) +
                  GetRoundingPadding(colliderFromColliding),
              .gridFromPointsT = gridFromCollidingT};
        }
      } break;
      case ColliderType::Mesh: {
        // TODO(T225595100): Support culling against Mesh colliders.
        shouldCull = false;
      } break;
      case ColliderType::Auto: {
        MOCHI_ASSERT(false, "ColliderType::Auto should have been resolved before reaching here.");
      } break;
      case ColliderType::None: {
        MOCHI_ASSERT(false, "Expected a collider.");
      } break;
      default:
        break;
    }
    static_assert(
        static_cast<int>(ColliderType::Count) == 8,
        "Please update the switch statement above if ColliderType enum changes");

    // Perform culling.
    if (shouldCull) {
      culledIndicesBuffer.reserve(outPositionsToQuery.size());

      std::visit(
          [&](auto const& bv) {
            contactSamples.bsh->FindIntersectingSamples(bv, culledIndicesBuffer);
          },
          colliderBvForCulling);

      // Store culled positions and make 'outPositionsToQuery' point to them.
      culledPositionsBuffer.resize_noinit(culledIndicesBuffer.size());
      std::ranges::transform(culledIndicesBuffer, culledPositionsBuffer.begin(), [&](int idx) {
        return outPositionsToQuery[idx];
      });

      // Remap indices.
      if (activeBoundaryFaces) {
        for (int& idx : culledIndicesBuffer) {
          MOCHI_ASSERT_VERBOSE(idx >= 0 && idx < contactSamples.activeIndices.size());
          idx = contactSamples.activeIndices[idx];
        }
      }

      outPositionsToQuery = MakeConstSpan(culledPositionsBuffer);
      outIndices = MakeConstSpan(culledIndicesBuffer);
    }
  }

  return {outPositionsToQuery, outIndices};
}

/**
 * @brief Performs collision detection between a colliding entity (collidee) and a collider entity.
 *
 * @tparam kTimeStep           Time slice for collider data (Current or StageStart)
 * @param reg                  Registry
 * @param colliding            Colliding entity (collidee)
 * @param contactSamples       Sample points on the colliding entity's surface
 * @param collidingBounds      Bounding shape of the colliding entity
 * @param worldFromColliding   Transform from colliding entity's local space to world space
 * @param collider             Collider entity to check against
 * @param worldFromCollider    Collider's root transform
 * @param outResult            Output for collision detection results (one for all the partitions),
 *                             with its positionsOrigin set
 */
template <TimeStep kTimeStep>
static void DetectCollisionsWithSingleCollider(
    ecs::Registry const& reg,
    ecs::Entity colliding,
    ContactSamples const& contactSamples,
    AnyShape const& collidingBounds,
    PreciseTransformRT const& worldFromColliding,
    ecs::Entity collider,
    PreciseTransformRT const& worldFromCollider,
    ContactDetectionResult& outResult) {
  MOCHI_PROFILE_SCOPE();

  auto const& colliderContactParams = ecs::Get<CContactParams const>(reg, collider);
  auto const& colliderBounds = ecs::Get<CBoundingVolume const>(reg, collider).localShape;
  ContactQueryFrame const frame{
      .colliderFromPoints = ComputeColliderFromColliding(worldFromColliding, worldFromCollider),
      .positionsOrigin = outResult.positionsOrigin};
  TransformRT const colliderFromColliding = ToTransformRT(frame.colliderFromPoints);
  AnyShape expandedColliderBounds = ExpandColliderBoundsForContact(
      colliderBounds,
      colliderContactParams,
      GetCollidingPadding(reg, colliding, collider) + GetRoundingPadding(colliderFromColliding));

  // List of sample points to be tested.
  auto [positionsToQuery, indicesToQuery] = FilterSamplePointsForCollision<kTimeStep>(
      reg,
      colliding,
      collider,
      contactSamples,
      collidingBounds,
      expandedColliderBounds,
      colliderFromColliding,
      outResult.culledPositionsBuffer,
      outResult.culledIndicesBuffer);

  if (positionsToQuery.empty()) {
    return;
  }

  // Set tolerance depending on the penalty threshold distance of the pair.
  ContactDetectionParams detectionParams;
  detectionParams.tolerance = GetPairPenaltyThresholdDist(reg, colliding, collider);

  // Initialize outResult.jacColliderFromWorld assuming a rigid collider. This will be overwritten
  // for deformable colliders.
  outResult.jacColliderFromWorld.resize_noinit(1);
  outResult.jacColliderFromWorld[0] = ToVMatrix3x3Transpose(worldFromCollider.rotation);

  // Only mapped colliders have Jacobians that aren't rotations.
  outResult.isNormalCollidingUnitary = !ecs::Has<CSdfMapping<kTimeStep>>(reg, collider);

  // Run the collision query.
  auto queryFunc = GetQueryFuncForPointsAndSdf<kTimeStep>(reg, collider);
  queryFunc(
      reg,
      collider,
      colliding,
      expandedColliderBounds,
      worldFromCollider.rotation,
      frame,
      positionsToQuery,
      indicesToQuery,
      detectionParams,
      /*colliderFeatureIndices=*/{},
      outResult.sampleIndices,
      &outResult.colliderFeatureIndices,
      outResult.posColliding,
      outResult.sdfInfo,
      outResult.isSdfGradUnitary,
      &outResult.ndofs,
      &outResult.colliderIntegrationWeights,
      &outResult.jacColliderFromWorld,
      &outResult.jacWorldFromDofs);

  // If the collider is a ROM with a rigid transform layer, add the rigid Jacobians.
  if (!outResult.sampleIndices.empty() && /*isContactMapped*/ (outResult.ndofs > 0) &&
      ecs::Has<TagRomActor>(reg, collider)) {
    rom::AddRigidContactJacobians(
        reg, collider, positionsToQuery, Invert(colliderFromColliding), outResult);
  }

  // Reindex points in contact to sample point indices.
  if (!indicesToQuery.empty()) {
    for (int& idx : outResult.sampleIndices) {
      idx = indicesToQuery[idx];
    }
  }
}

static void EvalStageStartContactWithSingleCollider(
    ecs::Registry const& reg,
    ecs::Entity colliding,
    bool explicitNormals,
    ContactSamples const& contactSamples,
    ContactSamples const& contactSamplesStageStart,
    PreciseTransformRT const& worldFromColliding,
    PreciseTransformRT const& worldFromCollidingStageStart,
    ecs::Entity collider,
    PreciseTransformRT const& worldFromCollider,
    PreciseTransformRT const& worldFromColliderStageStart,
    ContactDetectionResult& outResult) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(!outResult.sampleIndices.empty(), "Expected at least one collision.");

  // Output container for indices. Do not pass outResult.sampleIndices, because the query expects
  // an empty container. Branches that output every contact may leave it empty.
  auto& outIndices = outResult.culledIndicesBuffer;
  outIndices.clear();

  // If explicitNormals, evaluate contact points, SDF and Jacobians; otherwise evaluate contact
  // points only.
  if (explicitNormals) {
    // List of sample points to be tested.
    auto& positionsInColliding = outResult.culledPositionsBuffer;
    positionsInColliding.clear();
    positionsInColliding.reserve(outResult.sampleIndices.size());
    for (auto const& i : outResult.sampleIndices) {
      positionsInColliding.push_back(contactSamplesStageStart.positions[i]);
    }

    // Initialize outResult.jacColliderFromWorldStageStart assuming a rigid collider. This will be
    // overwritten for deformable colliders.
    outResult.jacColliderFromWorldStageStart.resize_noinit(1);
    outResult.jacColliderFromWorldStageStart[0] =
        ToVMatrix3x3Transpose(worldFromColliderStageStart.rotation);

    // Set infinite tolerance and collider bounds.
    ContactDetectionParams detectionParams;
    detectionParams.tolerance = kInf;
    Sphere colliderBounds(Real3{}, kInf);
    bool isSdfGradUnitary{};
    auto queryFunc = GetQueryFuncForPointsAndSdf<TimeStep::StageStart>(reg, collider);
    queryFunc(
        reg,
        collider,
        colliding,
        colliderBounds,
        worldFromColliderStageStart.rotation,
        {.colliderFromPoints = ComputeColliderFromColliding(
             worldFromCollidingStageStart, worldFromColliderStageStart),
         .positionsOrigin = outResult.positionsOrigin},
        positionsInColliding,
        outResult.sampleIndices,
        detectionParams,
        outResult.colliderFeatureIndices,
        outIndices,
        /*outColliderFeatureIndices=*/nullptr,
        outResult.posCollidingStageStart,
        outResult.sdfInfoStageStart,
        isSdfGradUnitary,
        nullptr, /* outNdofs: registered in the detection pass, no need to update */
        nullptr, /* outColliderIntegrationWeights: registered in the detection pass */
        &outResult.jacColliderFromWorldStageStart,
        nullptr /* outDofsJac: registered in the detection pass, no need to update */);

    MOCHI_ASSERT_VERBOSE(
        isSdfGradUnitary == outResult.isSdfGradUnitary, "Inconsistent isSdfGradUnitary flags");
  } else {
    auto queryFunc = GetQueryFuncForPointsOnly(reg, collider);
    queryFunc(
        reg,
        collider,
        worldFromColliding,
        worldFromCollidingStageStart,
        worldFromCollider,
        worldFromColliderStageStart,
        contactSamples.positions,
        contactSamplesStageStart.positions,
        outResult.sampleIndices,
        outResult.colliderFeatureIndices,
        outResult.posColliding,
        outResult.culledPositionsBuffer,
        outIndices,
        outResult.posCollidingStageStart);
  }

  // If needed, fill any missing results. Queries that miss contacts list the ones they output in
  // outIndices.
  if (outResult.posCollidingStageStart.size() != outResult.sampleIndices.size()) {
    MOCHI_ASSERT_VERBOSE(outResult.ndofs > 0, "Only mapped colliders may miss results");
    MOCHI_ASSERT_VERBOSE(
        outResult.posCollidingStageStart.size() == outIndices.size(),
        "Positions and indices size mismatch");
    MOCHI_ASSERT_VERBOSE(
        !explicitNormals || (outResult.sdfInfoStageStart.val.size() == outIndices.size()),
        "Distances and indices size mismatch");
    MOCHI_ASSERT_VERBOSE(
        !explicitNormals || (outResult.sdfInfoStageStart.grad.size() == outIndices.size()),
        "Gradients and indices size mismatch");
    MOCHI_ASSERT_VERBOSE(
        !explicitNormals || (outResult.jacColliderFromWorldStageStart.size() == outIndices.size()),
        "Jacobians and indices size mismatch");
    // Reserve stack memory for 128 contacts involving position, distance, gradient and Jacobian.
    MOCHI_FILO_STACK_ALLOCATOR(
        allocator, 128 * (sizeof(real) + 2 * sizeof(Real3) + sizeof(VMatrix3x3r)));
    DynamicArray<Real3> posCollidingTemp(&allocator);
    DynamicArray<real> sdfValTemp(&allocator);
    DynamicArray<Real3> sdfGradTemp(&allocator);
    DynamicArray<VMatrix3x3r> jacColliderFromWorldTemp(&allocator);
    posCollidingTemp.resize_noinit(outResult.sampleIndices.size());
    if (explicitNormals) {
      sdfValTemp.resize_noinit(outResult.sampleIndices.size());
      sdfGradTemp.resize_noinit(outResult.sampleIndices.size());
      jacColliderFromWorldTemp.resize_noinit(outResult.sampleIndices.size());
    }
    for (int i = 0, j = 0; i < outResult.sampleIndices.size(); ++i) {
      if (j < isize(outIndices) && outIndices[j] == i) {
        // This contact is in the output data. Use it.
        posCollidingTemp[i] = outResult.posCollidingStageStart[j];
        if (explicitNormals) {
          sdfValTemp[i] = outResult.sdfInfoStageStart.val[j];
          sdfGradTemp[i] = outResult.sdfInfoStageStart.grad[j];
          jacColliderFromWorldTemp[i] = outResult.jacColliderFromWorldStageStart[j];
        }
        j++;
      } else {
        // This contact is missing. Use infinite distance and cached data, hence friction is
        // cancelled and positions and normals are the same as those at current time.
        posCollidingTemp[i] = outResult.posColliding[i];
        if (explicitNormals) {
          sdfValTemp[i] = kInf;
          sdfGradTemp[i] = outResult.sdfInfo.grad[i];
          jacColliderFromWorldTemp[i] = outResult.jacColliderFromWorld[i];
        }
      }
    }
    outResult.posCollidingStageStart = posCollidingTemp;
    if (explicitNormals) {
      outResult.sdfInfoStageStart.val = sdfValTemp;
      outResult.sdfInfoStageStart.grad = sdfGradTemp;
      outResult.jacColliderFromWorldStageStart = jacColliderFromWorldTemp;
    }
  }
  outResult.culledIndicesBuffer.clear(); // = outIndices
  outResult.culledPositionsBuffer.clear(); // = positionsInColliding
}

/**
 * @brief Finds sample points of an actor that are in contact with a collection of potential
 * colliders. For each potential collider, it performs collision detection in parallel and stores
 * the results in the output active collisions structure.
 *
 * @param reg                  Registry
 * @param colliding            Colliding entity (collidee)
 * @param boundingVolume       Bounding volume of the colliding entity
 * @param samplesCurrent       Sample points on the colliding entity's surface
 * @param samplesStageStartDeformable Sample points at stage start if the surface deforms, or null
 * @param collisionPartitions  Optional partitioning of the colliding entity's surface
 * @param rootColliding        Root transform of the colliding entity
 * @param intState             Time integrator state of the colliding entity
 * @param potentialColliders   List of potential colliders to check against
 * @param outActiveCollisions  Output for active collision results
 */
template <bool kIsSync, TimeStep kTimeStep>
static void DetectCollisionsWithPotentialColliders(
    ecs::Registry const& reg,
    ecs::Entity colliding,
    CBoundingVolume const& boundingVolume,
    CContactSamples<TimeStep::Current> const& samplesCurrent,
    CContactSamples<TimeStep::StageStart> const* samplesStageStartDeformable,
    CContactPartitions const* collisionPartitions,
    CRootTransform const& rootColliding,
    CTimeIntegratorState const& intState,
    CPotentialColliders<kIsSync>& potentialColliders,
    CActiveCollisions<kIsSync, kTimeStep>& outActiveCollisions) {
  MOCHI_PROFILE_SCOPE();

  int const numPartitions = collisionPartitions ? isize(*collisionPartitions) : 1;
  MOCHI_ASSERT_VERBOSE(
      outActiveCollisions.GetNumPartitions() == numPartitions,
      "Active collision component does not match contact partition count.");

  // Set up memory for collision points.
  outActiveCollisions.SetUp(potentialColliders);

  if (potentialColliders.empty()) {
    return;
  }

// Contact must be sync for dynamic colliders and async for static colliders.
#if MOCHI_ASSERT_VERBOSE_ENABLED
  for (ecs::Entity const potentialCollider : potentialColliders) {
    MOCHI_ASSERT_VERBOSE(
        kIsSync != ecs::Has<TagStaticActor>(reg, potentialCollider),
        "Wrong contact type for this collider");
  }
#endif

  // If the actor has a deforming surface, CContactSamples<TimeStep::StageStart> stores collision
  // sample positions at stage start. If the actor has a rigid surface,
  // CContactSamples<TimeStep::Current> stores the positions for all time slices.
  MOCHI_ASSERT_VERBOSE(
      !samplesCurrent.positions.empty(),
      "Sample points should have been computed/updated BEFORE calling DetectCollisionsWithPotentialColliders.");
  if (samplesStageStartDeformable) {
    MOCHI_ASSERT_VERBOSE(
        !samplesStageStartDeformable->positions.empty(),
        "Sample points should have been computed/updated BEFORE calling DetectCollisionsWithPotentialColliders.");
  }
  auto const& samplesTimeStep = (kTimeStep == TimeStep::Current || !samplesStageStartDeformable)
      ? static_cast<ContactSamples const&>(samplesCurrent)
      : static_cast<ContactSamples const&>(*samplesStageStartDeformable);
  [[maybe_unused]] auto const& samplesStageStart = samplesStageStartDeformable
      ? static_cast<ContactSamples const&>(*samplesStageStartDeformable)
      : static_cast<ContactSamples const&>(samplesCurrent);

  // Get the transforms of the colliding actor.
  PreciseTransformRT const worldFromColliding =
      GetContactRootTransform<kTimeStep>(intState, reg, colliding, rootColliding);
  [[maybe_unused]] PreciseTransformRT const worldFromCollidingStageStart =
      kTimeStep == TimeStep::StageStart
      ? worldFromColliding
      : GetContactRootTransform<TimeStep::StageStart>(intState, reg, colliding, rootColliding);

  // Origin of async contact positions (see ContactDetectionResult::positionsOrigin).
  [[maybe_unused]] Double3 positionsOriginWorld{};
  if constexpr (!kIsSync) {
    positionsOriginWorld = ecs::Has<TagRigidActor>(reg, colliding)
        ? rigid::GetWorldFromCenterOfMass<TimeStep::StageStart>(reg, colliding).translation
        : worldFromCollidingStageStart.translation;
  }

  // If explicitNormals = true, we also need SDF distance and gradient evaluation at
  // TimeStep::StageStart.
  bool const explicitNormals = reg.ctx<CSimulationParams const>().experimentalEval.explicitNormals;

  // Prepare one narrow-phase output per collider. With one partition, this points directly to the
  // active result. With multiple partitions, it points to an aggregate result that is later
  // distributed among the active partition results.
  int const numPotentialColliders = isize(potentialColliders);
  MOCHI_FILO_STACK_ALLOCATOR(filoAllocator, 4096);
  DynamicArray<ContactDetectionResult*> resultPerCollider(&filoAllocator);
  resultPerCollider.reserve(numPotentialColliders);
  for (ecs::Entity const potentialCollider : potentialColliders) {
    resultPerCollider.push_back(&outActiveCollisions.GetNarrowPhaseResult(potentialCollider));
  }

  // In case of multiple partitions, prepare also a double-array of storage pointers. In the first
  // pass, they are used only as non-null activation markers.
  DynamicArray<DynamicArray<ContactDetectionResult*>> resultPerColliderPerPartition(&filoAllocator);
  if (numPartitions > 1) {
    MOCHI_ASSERT_VERBOSE(collisionPartitions, "Expected contact partitions.");
    resultPerColliderPerPartition.reserve(numPotentialColliders);
    for (int c = 0; c < numPotentialColliders; ++c) {
      resultPerColliderPerPartition.emplace_back(&filoAllocator);
      resultPerColliderPerPartition.back().resize(numPartitions, nullptr);
    }
  }

  // Narrow-phase collision detection with all colliders.
  ParallelForN("DetectCollisionsWithSingleCollider", numPotentialColliders, 1, [&](int c) {
    // Perform collision detection with this collider.
    ecs::Entity const collider = potentialColliders[c];
    auto const& root = ecs::Get<CRootTransform const>(reg, collider);
    PreciseTransformRT const worldFromCollider =
        GetContactRootTransform<kTimeStep>(intState, reg, collider, root);

    // Sync contact needs it only if there are contacts.
    [[maybe_unused]] PreciseTransformRT worldFromColliderStageStart{};
    if constexpr (!kIsSync) {
      worldFromColliderStageStart = kTimeStep == TimeStep::StageStart
          ? worldFromCollider
          : GetContactRootTransform<TimeStep::StageStart>(intState, reg, collider, root);
      resultPerCollider[c]->positionsOrigin =
          worldFromColliderStageStart.TransformPointInverse(positionsOriginWorld);
    }

    DetectCollisionsWithSingleCollider<kTimeStep>(
        reg,
        colliding,
        samplesTimeStep,
        /*collidingBounds*/ boundingVolume.localShape,
        worldFromColliding,
        collider,
        worldFromCollider,
        *resultPerCollider[c]);
    if constexpr (kTimeStep == TimeStep::Current) {
      // For queries in TimeStep::Current, complete with data from TimeStep::StageStart.
      // WARNING: Do not use CBoundingVolume or CSpatialHashTable here. They contain
      // TimeStep::Current data, while this path evaluates TimeStep::StageStart.
      if (!resultPerCollider[c]->sampleIndices.empty()) {
        if constexpr (kIsSync) {
          worldFromColliderStageStart =
              GetContactRootTransform<TimeStep::StageStart>(intState, reg, collider, root);
        }
        EvalStageStartContactWithSingleCollider(
            reg,
            colliding,
            explicitNormals,
            samplesTimeStep,
            samplesStageStart,
            worldFromColliding,
            worldFromCollidingStageStart,
            collider,
            worldFromCollider,
            worldFromColliderStageStart,
            *resultPerCollider[c]);
      }
    }

    // With multiple partitions, flag active collider-partition pairs. Use the aggregate pointer
    // only as a temporary non-null activation marker.
    if (numPartitions > 1) {
      auto& resultPerPartition = resultPerColliderPerPartition[c];
      int numActivePartitions = 0;
      for (int sampleIdx : resultPerCollider[c]->sampleIndices) {
        int const partitionIdx = collisionPartitions->SampleIdxToPartitionIdx(sampleIdx);
        if (!resultPerPartition[partitionIdx]) {
          resultPerPartition[partitionIdx] = resultPerCollider[c];
          if (++numActivePartitions == numPartitions) {
            break;
          }
        }
      }
    }
  });

  if (numPartitions == 1) {
    return;
  }

  // Connect the ContactDetectionResult pointers of active collider-partition pairs to their final
  // storage within the ActiveCollision array. This is done in three steps: (1) Allocate/reuse
  // memory for active pairs. (2) Sort pairs for efficient lookup. (3) Connect the pointers.
  for (int c = 0; c < numPotentialColliders; ++c) {
    for (int p = 0; p < numPartitions; ++p) {
      if (resultPerColliderPerPartition[c][p]) {
        outActiveCollisions.ActivatePartitionResult(potentialColliders[c], p);
      }
    }
  }
  outActiveCollisions.FinalizeActiveCollisions();
  for (int c = 0; c < numPotentialColliders; ++c) {
    for (int p = 0; p < numPartitions; ++p) {
      if (resultPerColliderPerPartition[c][p]) {
        resultPerColliderPerPartition[c][p] =
            &outActiveCollisions.GetActivePartitionResult(potentialColliders[c], p);
      }
    }
  }

  // Distribute partitions 1..N-1 to their active results and compact partition 0 in the aggregate.
  // Then move the partition 0 aggregate into its active result without copying its arrays; the
  // next SetUp restores the aggregate storage.
  ParallelForN(
      "DistributeContactDetectionResultToPartitions", numPotentialColliders, 1, [&](int c) {
        if (resultPerCollider[c]->sampleIndices.empty()) {
          return;
        }
        DistributeContactDetectionResultToPartitions<kTimeStep>(
            explicitNormals,
            *resultPerCollider[c],
            MakeSpan(resultPerColliderPerPartition[c]),
            *collisionPartitions);
        if (auto* const partitionZeroResult = resultPerColliderPerPartition[c][0]) {
          std::swap(*resultPerCollider[c], *partitionZeroResult);
        }
      });
}

// Whether collision detection can change anything for a colliding actor. It takes potential
// colliders only from the conservative ones. Without potential colliders, it only empties the
// potential colliders and active collisions that earlier passes left.
template <bool kIsSync, TimeStep kTimeStep>
[[nodiscard]] static MOCHI_FORCE_INLINE bool NeedsCollisionDetection(
    ecs::ComponentStorage<CConservativePotentialColliders<kIsSync>> const& conservativeColliders,
    ecs::ComponentStorage<CPotentialColliders<kIsSync>> const& potentialColliders,
    ecs::ComponentStorage<CActiveCollisions<kIsSync, kTimeStep>> const& activeCollisions,
    ecs::Entity e) {
  return !conservativeColliders.get(e).empty() || !potentialColliders.get(e).empty() ||
      activeCollisions.get(e).HasColliders();
}

// Runs collision detection on a colliding actor if it can change anything.
template <bool kIsSync, TimeStep kTimeStep>
static MOCHI_FORCE_INLINE void DetectCollisionsIfNeeded(
    ecs::Registry& reg,
    ecs::ComponentStorage<CConservativePotentialColliders<kIsSync>> const& conservativeColliders,
    ecs::ComponentStorage<CPotentialColliders<kIsSync>> const& potentialColliders,
    ecs::ComponentStorage<CActiveCollisions<kIsSync, kTimeStep>> const& activeCollisions,
    ecs::Entity e) {
  if (NeedsCollisionDetection(conservativeColliders, potentialColliders, activeCollisions, e)) {
    // Cull potential colliders using the updated Aabb and determine active contact components.
    ecs::TryInvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
        &UpdatePotentialColliders<kIsSync, kTimeStep>, reg, e);

    // Perform collision detection (updates CActiveCollisions).
    ecs::TryInvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
        &DetectCollisionsWithPotentialColliders<kIsSync, kTimeStep>, reg, e);
  }

  MOCHI_ASSERT_VERBOSE(
      !conservativeColliders.get(e).empty() ||
          (potentialColliders.get(e).empty() && !activeCollisions.get(e).HasColliders()),
      "An actor without conservative colliders must have no potential colliders or active collisions after collision detection.");
}

template <CollRole kRole>
[[nodiscard]] static MOCHI_FORCE_INLINE bool HasCollJacs(ecs::Registry const& reg, ecs::Entity e) {
  auto const* collJacs = ecs::TryGet<CCollJacs<kRole> const>(reg, e);
  return collJacs && !collJacs->empty();
}

// Contact Jacobian setup systems only iterate CCollJacs, so actors without contact Jacobians have
// nothing to set up.
template <CollRole kRole, class SystemT>
static MOCHI_FORCE_INLINE void ScheduleForActorsWithCollJacs(
    TaskSemaphore& sem,
    std::string_view debugLabel,
    SystemT system,
    ecs::Registry& reg,
    Span<ecs::Entity const> actors) {
  for (ecs::Entity const e : actors) {
    if (HasCollJacs<kRole>(reg, e)) {
      ecs::TryScheduleInvokeOnEntity(sem, debugLabel, system, reg, e);
    }
  }
}

template <TimeStep kTimeStep>
static void InitCollidingJacobians(
    TaskSemaphore& sem,
    ecs::Registry& reg,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();

  // Schedule all deforming actors in parallel
  ScheduleForActorsWithCollJacs<CollRole::Colliding>(
      sem,
      "deformable::SetupCollidingJacobians<TagSoftActor, CFemSurfaceDiscretization>",
      &deformable::SetupCollidingJacobians<TagSoftActor, CFemSurfaceDiscretization>,
      reg,
      descendants.softActors);
  ScheduleForActorsWithCollJacs<CollRole::Colliding>(
      sem,
      "deformable::SetupCollidingJacobians<TagShellActor, CFemSurfaceDiscretization>",
      &deformable::SetupCollidingJacobians<TagShellActor, CFemSurfaceDiscretization>,
      reg,
      descendants.shellActors);
  // Centerline Jacobians for rods without surface contact.
  ScheduleForActorsWithCollJacs<CollRole::Colliding>(
      sem,
      "deformable::SetupCollidingJacobians<TagRodActor, CFemSegmentDiscretization>",
      &deformable::SetupCollidingJacobians<TagRodActor, CFemSegmentDiscretization>,
      reg,
      descendants.rodActors);
  std::array<Span<ecs::Entity const>, 3> contactSkinActors = {
      descendants.softActors, descendants.shellActors, descendants.rodActors};
  for (auto actors : contactSkinActors) {
    ScheduleForActorsWithCollJacs<CollRole::Colliding>(
        sem,
        "SetupContactSkinCollidingJacobians",
        &SetupContactSkinCollidingJacobians,
        reg,
        actors);
  }
  ScheduleForActorsWithCollJacs<CollRole::Colliding>(
      sem,
      "rom::SetupCollidingJacobians",
      &rom::SetupCollidingJacobians,
      reg,
      descendants.softActors);
  ScheduleForActorsWithCollJacs<CollRole::Colliding>(
      sem,
      "articulated::compound::SetupCollidingJacobians",
      &articulated::compound::SetupCollidingJacobians,
      reg,
      descendants.compoundActors);
  ScheduleForActorsWithCollJacs<CollRole::Colliding>(
      sem,
      "skinned::SetupCollidingJacobians",
      &skinned::SetupCollidingJacobians,
      reg,
      descendants.nestedSoftActors);
  ScheduleForActorsWithCollJacs<CollRole::Colliding>(
      sem,
      "blended::SetupCollidingJacobians",
      &blended::SetupCollidingJacobians,
      reg,
      descendants.blendedActors);

  // Schedule jointly all the rigid links in an articulated actor
  for (auto e : descendants.compoundActors) {
    auto const hasCollJacs = [&reg](ecs::Entity link) {
      return HasCollJacs<CollRole::Colliding>(reg, link);
    };
    if (ecs::Has<TagArticulatedActor>(reg, e) &&
        std::ranges::any_of(ecs::Get<CGroupMembers const>(reg, e).actors, hasCollJacs)) {
      Schedule(sem, "SetupCollidingJacobians_Articulated", [&reg, hasCollJacs, e]() {
        for (auto link : ecs::Get<CGroupMembers const>(reg, e).actors) {
          if (hasCollJacs(link)) {
            ecs::TryInvokeOnEntity(
                &articulated::rigid::SetupCollidingJacobians<kTimeStep>, reg, link);
          }
        }
      });
    }
  }

  // Rigid actors are pretty cheap. Do them on the calling thread.
  for (auto e : descendants.rigidActors) {
    if (HasCollJacs<CollRole::Colliding>(reg, e)) {
      ecs::TryInvokeOnEntity(&rigid::SetupCollidingJacobians<kTimeStep>, reg, e);
    }
  }
}

void mochi::QueryColliderDistances(
    ecs::Registry const& reg,
    ecs::Entity colliding,
    Span<Real3 const> pointsWorld,
    real maxDistance,
    Span<real> inOutDistances) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(
      inOutDistances.size() == pointsWorld.size(), "Expected one distance per point.");

  if (pointsWorld.empty()) {
    return;
  }

  ContactDetectionParams params;
  params.tolerance = maxDistance;
  DynamicArray<int> indices;
  DynamicArray<Real3> contacts;
  SdfInfo sdf;
  bool isSdfGradUnitary{}; // unused

  std::array<Span<ecs::Entity const>, 2> const colliderLists = {
      ecs::Get<CConservativePotentialColliders</*kIsSync*/ false> const>(reg, colliding),
      ecs::Get<CConservativePotentialColliders</*kIsSync*/ true> const>(reg, colliding)};
  for (Span<ecs::Entity const> const colliders : colliderLists) {
    for (ecs::Entity const collider : colliders) {
      MOCHI_ASSERT_VERBOSE(
          ecs::Get<CColliderInfo const>(reg, collider).type != ColliderType::PointCloud,
          "Point-cloud colliders are not supported.");

      TransformRT const& worldFromCollider =
          ecs::Get<CRootTransform const>(reg, collider).GetWorldFromLocal();
      AnyShape const colliderBounds = ExpandColliderBoundsForContact(
          ecs::Get<CBoundingVolume const>(reg, collider).localShape,
          ecs::Get<CContactParams const>(reg, collider),
          GetCollidingPadding(reg, colliding, collider));

      indices.clear();
      contacts.clear();
      sdf.clear();
      GetQueryFuncForPointsAndSdf<TimeStep::Current>(reg, collider)(
          reg,
          collider,
          colliding,
          colliderBounds,
          worldFromCollider.GetRotation(),
          {.colliderFromPoints =
               InvertAndCompose(ToPreciseTransformRT(worldFromCollider), PreciseTransformRT{})},
          pointsWorld,
          /*indicesToQuery=*/{},
          params,
          /*colliderFeatureIndices=*/{},
          indices,
          /*outColliderFeatureIndices=*/nullptr,
          contacts,
          sdf,
          isSdfGradUnitary,
          /*outNDofs=*/nullptr,
          /*outColliderIntegrationWeights=*/nullptr,
          /*outMapJac=*/nullptr,
          /*outDofsJac=*/nullptr);

      for (int i = 0; i < isize(indices); ++i) {
        inOutDistances[indices[i]] = Min(inOutDistances[indices[i]], sdf.val[i]);
      }

      if (ecs::Has<CSdfMapping<TimeStep::Current>>(reg, collider)) {
        MOCHI_ASSERT_VERBOSE(
            std::holds_alternative<Obb>(colliderBounds),
            "Mapped colliders are soft actors, whose bounds are Obbs.");

        Obb const worldBounds = TransformShape(worldFromCollider, std::get<Obb>(colliderBounds));
        for (int i = 0; i < isize(pointsWorld); ++i) {
          real const boundsDistanceSqr =
              Get0(VDistancePointShapeSqr(ToSimd(pointsWorld[i]), worldBounds));
          inOutDistances[i] = Min(inOutDistances[i], Sqrt(Max(boundsDistanceSqr, 0_r)));
        }
      }
    }
  }
}

// Whether the contact between a colliding actor's partition and a collider is assembled from
// contact sums, without per-contact Jacobian blocks: contact between rigid actors (including
// articulated links), and contact of articulated skins with rigid or static colliders. For blended
// skins, only partitions without a soft actor, whose slices are all skinning bones.
static bool UseContactSums(
    ecs::Registry const& reg,
    ecs::Entity colliding,
    ecs::Entity collider,
    int collidingPartitionId) {
  if (ecs::Has<TagRigidActor>(reg, colliding)) {
    return ecs::Has<TagRigidActor>(reg, collider);
  }
  if (ecs::Has<TagArticulatedActor>(reg, colliding) &&
      ecs::HasAny<TagRigidActor, TagStaticActor>(reg, collider)) {
    auto const& descriptors =
        ecs::Get<CContactPartitions const>(reg, colliding)[collidingPartitionId]
            .GetDofDescriptors();
    bool const hasSoftSlice =
        ecs::Has<TagBlendedActor>(reg, colliding) && std::get<int>(descriptors[1]) >= 0;
    return !hasSoftSlice && !std::get<DynamicArray<int>>(descriptors[0]).empty();
  }
  return false;
}

namespace {
// Whether any actor of an island has contact Jacobians of each role.
struct ContactJacobianRoles {
  bool hasCollidingJacs = false;
  bool hasColliderJacs = false;
};
} // namespace

[[nodiscard]] static ContactJacobianRoles RegisterContactJacobians(
    ecs::Registry& reg,
    Span<ecs::Entity const> actors) {
  MOCHI_PROFILE_SCOPE();

  auto& collidingJacsStorage = ecs::FindPool<CCollJacs<CollRole::Colliding>>(reg);
  auto& colliderJacsStorage = ecs::FindPool<CCollJacs<CollRole::Collider>>(reg);
  auto& activeCollsAsyncStorage =
      ecs::FindPool<CActiveCollisions</*kIsSync*/ false, TimeStep::Current>>(reg);
  auto& activeCollsSyncStorage =
      ecs::FindPool<CActiveCollisions</*kIsSync*/ true, TimeStep::Current>>(reg);

  // At input, the contact Jacobians are from the previous assembly. Invalidate them, since their
  // queries point to the previous collision results and they may no longer be in contact.
  for (auto const& e : actors) {
    if (auto* collidingJacs = ecs::TryGet(collidingJacsStorage, e)) {
      for (auto& collJac : *collidingJacs) {
        MOCHI_ASSERT_VERBOSE(collJac.query, "Expected a registered contact Jacobian.");
        collJac.Invalidate();
      }
    }
    if (auto* colliderJacs = ecs::TryGet(colliderJacsStorage, e)) {
      for (auto& collJac : *colliderJacs) {
        MOCHI_ASSERT_VERBOSE(collJac.query, "Expected a registered contact Jacobian.");
        collJac.Invalidate();
      }
    }
  }

  // Register the contact Jacobians for all the active collisions.
  for (auto const& e : actors) {
    auto* activeCollsAsync = ecs::TryGet(activeCollsAsyncStorage, e);
    auto* activeCollsSync = ecs::TryGet(activeCollsSyncStorage, e);
    int const numActiveColls = (activeCollsAsync ? isize(*activeCollsAsync) : 0) +
        (activeCollsSync ? isize(*activeCollsSync) : 0);
    if (numActiveColls == 0) {
      continue;
    }

    auto& collidingJacs = collidingJacsStorage.get(e);
    int const prevCollidingJacs = isize(collidingJacs);
    collidingJacs.reserve(prevCollidingJacs + numActiveColls);

    auto registerJacobians = [&](auto& activeColls, bool isSync) {
      for (auto& activeColl : activeColls) {
        int const partitionId = activeColl.collisionResult.collidingPartitionId;

        // Register colliding Jacobian (owned by this entity e).
        bool wasPreviouslyActive = false;
        for (int i = 0; i < prevCollidingJacs; ++i) {
          auto& collJac = collidingJacs[i];
          if ((collJac.otherEntity == activeColl.colliderEntity) &&
              (collJac.collidingPartitionId == partitionId)) {
            wasPreviouslyActive = true;
            activeColl.collidingJacId = i;
            collJac.isSync = isSync;
            collJac.query = &activeColl.collisionResult;
            MOCHI_ASSERT_VERBOSE(
                collJac.useContactSums ==
                    UseContactSums(reg, e, activeColl.colliderEntity, partitionId),
                "Inconsistent 'useContactSums' flag.");
            break;
          }
        }
        if (!wasPreviouslyActive) {
          activeColl.collidingJacId = isize(collidingJacs);
          collidingJacs.emplace_back(
              isSync,
              &activeColl.collisionResult,
              UseContactSums(reg, e, activeColl.colliderEntity, partitionId),
              activeColl.colliderEntity,
              partitionId);
        }
        if (isSync) {
          // Register collider Jacobian (owned by the other entity).
          MOCHI_ASSERT_VERBOSE(
              Contains(actors, activeColl.colliderEntity), "Invalid collider entity.");
          MOCHI_ASSERT_VERBOSE(
              activeColl.collisionResult.positionsOrigin == Double3{},
              "Sync contact keeps the collider's origin, which lever arms about its COM assume.");
          auto& colliderJacs = colliderJacsStorage.get(activeColl.colliderEntity);
          wasPreviouslyActive = false;
          for (int i = 0; i < isize(colliderJacs); ++i) {
            auto& collJac = colliderJacs[i];
            if ((collJac.otherEntity == e) && (collJac.collidingPartitionId == partitionId)) {
              // Recycle this JacData
              wasPreviouslyActive = true;
              activeColl.colliderJacId = i;
              collJac.isSync = isSync;
              collJac.query = &activeColl.collisionResult;
              MOCHI_ASSERT_VERBOSE(
                  collJac.useContactSums ==
                      UseContactSums(reg, e, activeColl.colliderEntity, partitionId),
                  "Inconsistent 'useContactSums' flag.");
              break;
            }
          }
          if (!wasPreviouslyActive) {
            activeColl.colliderJacId = isize(colliderJacs);
            colliderJacs.emplace_back(
                isSync,
                &activeColl.collisionResult,
                UseContactSums(reg, e, activeColl.colliderEntity, partitionId),
                e,
                partitionId);
          }
        }
      }
    };

    if (activeCollsAsync) {
      registerJacobians(*activeCollsAsync, /*isSync*/ false);
    }
    if (activeCollsSync) {
      registerJacobians(*activeCollsSync, /*isSync*/ true);
    }
  }

  // Remove contact Jacobians that were previously active (in contact) but are no longer active,
  // i.e., whose query was not registered again. Each Jacobian that moves gets its new ID set in its
  // active collision.
  auto removeInactiveJacs = [](auto& jacs, auto const& setJacId) {
    int writeIdx = 0;
    for (int readIdx = 0; readIdx < isize(jacs); ++readIdx) {
      if (jacs[readIdx].query) {
        if (writeIdx != readIdx) {
          jacs[writeIdx] = std::move(jacs[readIdx]);
          setJacId(jacs[writeIdx], writeIdx);
        }
        ++writeIdx;
      }
    }
    jacs.erase(jacs.begin() + writeIdx, jacs.end());
  };

  ContactJacobianRoles roles;
  for (auto const& e : actors) {
    // A colliding Jacobian's collision is in the actor's active collisions, under its collider
    // (the other entity) and partition.
    if (auto* collidingJacs = ecs::TryGet(collidingJacsStorage, e)) {
      removeInactiveJacs(*collidingJacs, [&](JacData const& jac, int jacId) {
        if (jac.isSync) {
          activeCollsSyncStorage.get(e)
              .GetActiveCollision(jac.otherEntity, jac.collidingPartitionId)
              .collidingJacId = jacId;
        } else {
          activeCollsAsyncStorage.get(e)
              .GetActiveCollision(jac.otherEntity, jac.collidingPartitionId)
              .collidingJacId = jacId;
        }
      });
      roles.hasCollidingJacs |= !collidingJacs->empty();
    }

    // A collider Jacobian's collision is in the sync active collisions of its colliding actor (the
    // other entity), under this collider and the colliding partition.
    if (auto* colliderJacs = ecs::TryGet(colliderJacsStorage, e)) {
      removeInactiveJacs(*colliderJacs, [&](JacData const& jac, int jacId) {
        activeCollsSyncStorage.get(jac.otherEntity)
            .GetActiveCollision(e, jac.collidingPartitionId)
            .colliderJacId = jacId;
      });
      roles.hasColliderJacs |= !colliderJacs->empty();
    }
  }

#if MOCHI_ASSERT_VERBOSE_ENABLED
  // Every active collision must index the Jacobians registered for it.
  auto indexesJacOf = [](auto const* jacs, int jacId, ActiveCollision const& activeColl) {
    return jacs && jacId >= 0 && jacId < isize(*jacs) &&
        (*jacs)[jacId].query == &activeColl.collisionResult;
  };

  ContactJacobianRoles neededRoles;
  for (auto const& e : actors) {
    auto const* collidingJacs = ecs::TryGet(collidingJacsStorage, e);
    if (auto const* activeCollsAsync = ecs::TryGet(activeCollsAsyncStorage, e)) {
      neededRoles.hasCollidingJacs |= !activeCollsAsync->empty();
      for (auto const& activeColl : *activeCollsAsync) {
        MOCHI_ASSERT_VERBOSE(
            indexesJacOf(collidingJacs, activeColl.collidingJacId, activeColl),
            "Expected the colliding Jacobian registered for this collision.");
      }
    }
    if (auto const* activeCollsSync = ecs::TryGet(activeCollsSyncStorage, e)) {
      neededRoles.hasCollidingJacs |= !activeCollsSync->empty();
      neededRoles.hasColliderJacs |= !activeCollsSync->empty();
      for (auto const& activeColl : *activeCollsSync) {
        MOCHI_ASSERT_VERBOSE(
            indexesJacOf(collidingJacs, activeColl.collidingJacId, activeColl),
            "Expected the colliding Jacobian registered for this collision.");
        MOCHI_ASSERT_VERBOSE(
            indexesJacOf(
                ecs::TryGet(colliderJacsStorage, activeColl.colliderEntity),
                activeColl.colliderJacId,
                activeColl),
            "Expected the collider Jacobian registered for this collision.");
      }
    }
  }
  MOCHI_ASSERT_VERBOSE(
      roles.hasCollidingJacs == neededRoles.hasCollidingJacs &&
          roles.hasColliderJacs == neededRoles.hasColliderJacs,
      "Expected colliding Jacobians exactly when there are active collisions, and collider Jacobians exactly when there are sync ones.");
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  return roles;
}

template <TimeStep kTimeStep>
static void InitColliderJacobians(
    TaskSemaphore& sem,
    ecs::Registry& reg,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();

  ScheduleForActorsWithCollJacs<CollRole::Collider>(
      sem,
      "deformable::SetupColliderJacobians (soft)",
      &deformable::SetupColliderJacobians,
      reg,
      descendants.softActors);

  ScheduleForActorsWithCollJacs<CollRole::Collider>(
      sem,
      "deformable::SetupColliderJacobians (shell)",
      &deformable::SetupColliderJacobians,
      reg,
      descendants.shellActors);

  ScheduleForActorsWithCollJacs<CollRole::Collider>(
      sem,
      "deformable::SetupColliderJacobians (rod)",
      &deformable::SetupColliderJacobians,
      reg,
      descendants.rodActors);

  ScheduleForActorsWithCollJacs<CollRole::Collider>(
      sem,
      "articulated::rigid::SetupColliderJacobians",
      &articulated::rigid::SetupColliderJacobians<kTimeStep>,
      reg,
      descendants.articulatedLinkActors);

  // Rigid actors are pretty cheap. Do them on the calling thread.
  for (auto e : descendants.rigidActors) {
    if (HasCollJacs<CollRole::Collider>(reg, e)) {
      ecs::TryInvokeOnEntity(&rigid::SetupColliderJacobians<kTimeStep>, reg, e);
    }
  }
}

// Whether the residual of a contact Jacobian slice is assembled in link space. This is the case for
// slices with an internal DoF offset (articulated links and skinning bones), whose residual is
// projected to joint space after assembly. Other slices assemble into the solver-space residual.
static MOCHI_FORCE_INLINE bool HasLinkResidual(ContactJac const& jac) {
  return jac.internalDofOffset != kSentinelIndex;
}

// Link residual slot of slice 'a' of a contact pair. 'linkRes' holds 6 values per slice, and only
// the slots of the slices with link residuals are written.
template <typename T>
static MOCHI_FORCE_INLINE ColumnVectorView<T, RigidSize::kDAll> LinkResidualSlot(
    ColumnVectorView<T> linkRes,
    int a) {
  return linkRes.template Slice<RigidSize::kDAll>(RigidSize::kDAll * a, RigidSize::kDAll);
}

// Adds the link residual slots of the slices in 'jacs' that have them to the link-space residual of
// their articulation, or to its non-potential part, at their internal DoF offsets.
static void AddLinkResiduals(
    Span<ContactJac const*> jacs,
    ColumnVectorView<real const> linkRes,
    ArticulatedLinkResidual* linkResidual,
    bool nonPotential) {
  MOCHI_ASSERT_VERBOSE(linkRes.Rows() == RigidSize::kDAll * isize(jacs));
  for (int a = 0; a < isize(jacs); ++a) {
    if (!HasLinkResidual(*jacs[a])) {
      continue;
    }
    MOCHI_ASSERT_VERBOSE(linkResidual, "Expected a link-space residual destination.");
    if (nonPotential) {
      linkResidual->AddNonPotentialLinkResidual(
          jacs[a]->internalDofOffset, LinkResidualSlot(linkRes, a));
    } else {
      linkResidual->AddLinkResidual(jacs[a]->internalDofOffset, LinkResidualSlot(linkRes, a));
    }
  }
}

// Merges two lists of index groups sorted by destination into outGroups, sorted by destination,
// adding srcOffsetB to the sources of groupsB: the source rows or columns of B follow those of A.
static void MergeIndexGroups(
    Span<IndexGroup const> groupsA,
    Span<IndexGroup const> groupsB,
    int srcOffsetB,
    Span<IndexGroup> outGroups) {
  MOCHI_ASSERT_VERBOSE(outGroups.size() == groupsA.size() + groupsB.size());
  IndexGroup const* a = groupsA.begin();
  IndexGroup const* b = groupsB.begin();
  for (auto& group : outGroups) {
    if (b == groupsB.end() || (a != groupsA.end() && a->dst <= b->dst)) {
      group = *a;
      ++a;
    } else {
      group = {.src = b->src + srcOffsetB, .dst = b->dst, .count = b->count};
      ++b;
    }
  }
}

// Whether two lists of index groups sorted by destination have a destination in common.
[[nodiscard]] static bool HaveCommonDestination(
    Span<IndexGroup const> groupsA,
    Span<IndexGroup const> groupsB) {
  IndexGroup const* a = groupsA.begin();
  IndexGroup const* b = groupsB.begin();
  while (a != groupsA.end() && b != groupsB.end()) {
    if (a->dst + a->count <= b->dst) {
      ++a;
    } else if (b->dst + b->count <= a->dst) {
      ++b;
    } else {
      return true;
    }
  }
  return false;
}

// Appends the kBlockSize-block indices of the DoFs that an element maps to, in increasing order.
template <int kBlockSize>
static void AppendLinearContactSkinElementIndices(
    DynamicArray<int>& outIndices,
    CLinearContactSkinElementMap const& elementMap,
    int elementIndex,
    int dofOffset) {
  static_assert(kBlockSize == 1 || kBlockSize == kSpaceDim3 || kBlockSize == fem::kNumRodFields);
  int previousBlock = -1;
  for (int physicsNode : elementMap.PhysicsNodeIndices(elementIndex)) {
    int const firstDof = dofOffset + kSpaceDim3 * physicsNode;
    for (int component = 0; component < kSpaceDim3; ++component) {
      int const blockIndex = (firstDof + component) / kBlockSize;
      if (blockIndex != previousBlock) {
        outIndices.push_back(blockIndex);
        previousBlock = blockIndex;
      }
    }
  }
}

// View of a block with compile-time rows and cols, each of which may be krylov::kDynamic.
template <int kRows, int kCols, typename Scalar, int kBlockRows, int kBlockCols, int kLeadDim>
static MOCHI_FORCE_INLINE RowMatrixView<Scalar, kRows, kCols, kLeadDim> AsFixedSize(
    RowMatrixView<Scalar, kBlockRows, kBlockCols, kLeadDim> block) {
  if constexpr (kRows != krylov::kDynamic) {
    MOCHI_ASSERT_VERBOSE(block.Rows() == kRows, "Inconsistent number of rows.");
  }
  if constexpr (kCols != krylov::kDynamic) {
    MOCHI_ASSERT_VERBOSE(block.Cols() == kCols, "Inconsistent number of columns.");
  }
  return {block.Data(), block.Rows(), block.Cols(), block.LeadDim()};
}

namespace {

class ContactResAssembler {
 public:
  ContactResAssembler(ContactJac const& jac, Allocator* filoAllocator)
      : _jac(jac), _resTerm(jac.nDoFsInternal, filoAllocator) {
    if (jac.hasSharedDoFs) {
      _resTerm.SetZero();
    }
  }

  void ComputeTerm(int nContact, Real3 const& resContact, ColumnVectorView<real> outRes) {
    if (_jac.hasSharedDoFs) {
      _resTerm += _jac.Jac(nContact).Transpose() * ColumnVectorView<real const, 3>(&resContact[0]);
    } else {
      _resTerm = _jac.Jac(nContact).Transpose() * ColumnVectorView<real const, 3>(&resContact[0]);
      AssembleTerm(nContact, _resTerm, outRes);
    }
  }

  // Deferred assemble. If the slice, with index 'a' in its contact pair, has a link residual, it is
  // written to its slot in linkRes.
  void DeferredAssemble(ColumnVectorView<real> outRes, ColumnVectorView<real> linkRes, int a) {
    MOCHI_ASSERT_VERBOSE(
        _jac.hasSharedDoFs || !HasLinkResidual(_jac), "Link residuals require shared DoFs.");
    if (!_jac.hasSharedDoFs) {
      return;
    }
    if (HasLinkResidual(_jac)) {
      LinkResidualSlot(linkRes, a) = _resTerm.Slice<RigidSize::kDAll>(0, RigidSize::kDAll);
    } else {
      AssembleTerm(0, _resTerm, outRes);
    }
  }

 protected:
  ContactJac const& _jac;
  ColumnVector<real> _resTerm;

  void
  AssembleTerm(int nContact, ColumnVectorView<real const> resTerm, ColumnVectorView<real> outRes) {
    for (IndexGroup const& inds : _jac.IndGroups(nContact)) {
      outRes.Slice(inds.dst, inds.count) += resTerm.Slice(inds.src, inds.count);
    }
  }
};

// Assembles the dresidual blocks of contact Jacobian slices with shared DoFs, among themselves and
// with any DoFs (couplings), given between their internal DoFs and mapped to their state DoFs with
// the auxiliary Jacobians, if any. If the slices share state DoFs (e.g. the links of an
// articulation), the blocks are summed over the sorted union of their state DoFs, which has fewer
// DoFs than the slices together: Finish() scatters the blocks among the slices once, and
// WriteCoupling() scatters each call's coupling and its transpose once each. These sums are dense
// in the dresidual, since each block couples all the DoFs of its slices. Otherwise, the blocks are
// assembled directly.
// Note: assembling directly takes one scatter per ordered pair of slices, so many slices that share
// no state DoFs make many small scatters, e.g. a skinned partition over several sibling bones under
// a fixed root.
class SharedDResWriter {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(SharedDResWriter);

 public:
  // numCouplingRows is the number of rows of the couplings passed to WriteCoupling(), if any.
  SharedDResWriter(
      AnyMatrixView<real>& outDRes,
      Span<ContactJac const*> slices,
      int numCouplingRows,
      Allocator* filoAllocator)
      : _outDRes(outDRes), _slices(slices), _filoAllocator(filoAllocator) {
    MOCHI_ASSERT_VERBOSE(std::ranges::all_of(slices, &ContactJac::hasSharedDoFs));
    if (HaveOverlappingStateDofs(slices)) {
      _union.emplace(slices, numCouplingRows, filoAllocator);
    }
  }

  // Add the block between the internal DoFs of slices a (rows) and b (cols) and, if a != b, its
  // transpose between b and a. Compile-time sizes of the block (e.g. the 6x6 blocks of rigid
  // slices) are kept for its products and transpose.
  void Add(int a, int b, IsMatrix auto const& block) {
    ContactJac const& sliceA = *_slices[a];
    ContactJac const& sliceB = *_slices[b];
    if (sliceA.JacAux() || sliceB.JacAux()) {
      AddState(a, b, ToStateDofs(sliceA.JacAux(), sliceB.JacAux(), AsConstView(block)));
    } else {
      AddState(a, b, block);
    }
  }

  // Assemble a coupling: the block between the DoFs in rowGroups (rows) and the internal DoFs of
  // the slices, in order (cols), and its transpose.
  void WriteCoupling(
      Span<IndexGroup const> rowGroups,
      RowMatrixView<real const, krylov::kDynamic, krylov::kDynamic, krylov::kDynamic> coupling) {
    if (_union) {
      _union->coupling.SetZero();
    }

    int offset = 0;
    for (int a = 0; a < isize(_slices); ++a) {
      ContactJac const& slice = *_slices[a];
      auto const block = coupling.MiddleCols(offset, slice.nDoFsInternal);
      offset += slice.nDoFsInternal;
      if (slice.JacAux()) {
        AddCouplingState(rowGroups, a, ToStateDofs(/*auxRows*/ {}, slice.JacAux(), block));
      } else {
        AddCouplingState(rowGroups, a, block);
      }
    }

    MOCHI_ASSERT_VERBOSE(offset == coupling.Cols());

    if (_union) {
      AddWithTranspose(rowGroups, _union->groups, _union->coupling);
    }
  }

  // Assemble the blocks among the slices summed in the union, if any.
  void Finish() {
    if (_union) {
      MatAddSubBlocks(_outDRes, _union->groups, _union->groups, _union->sum);
    }
  }

 private:
  // Sorted union of the state DoFs of the slices, with its index groups, the index in it of each
  // state DoF of the slices, and the sums over it of the blocks among the slices and of a coupling.
  struct Union {
    Union(Span<ContactJac const*> slices, int numCouplingRows, Allocator* filoAllocator)
        : offsets(filoAllocator), indices(filoAllocator), groups(filoAllocator) {
      offsets.resize_noinit(slices.size() + 1);
      offsets[0] = 0;
      size_t numGroups = 0;
      for (int i = 0; i < isize(slices); ++i) {
        offsets[i + 1] = offsets[i] + slices[i]->nDoFsState;
        numGroups += slices[i]->IndGroups(0).size();
      }

      indices.resize_noinit(offsets.back());
      groups.resize_noinit(numGroups);
      size_t numCopied = 0;
      for (int i = 0; i < isize(slices); ++i) {
        for (auto group : slices[i]->IndGroups(0)) {
          group.src += offsets[i];
          groups[numCopied++] = group;
        }
      }

      // Merge overlapping or adjacent groups in place. Visiting them by destination numbers the
      // union's DoFs in increasing order: a merged group's src is the union index of its first DoF,
      // and indices maps each state DoF of the slices to the union index of its destination.
      std::ranges::sort(groups, {}, &IndexGroup::dst);
      int numUnionGroups = 0;
      int numUnionDofs = 0;
      for (auto const group : groups) {
        if (numUnionGroups == 0 ||
            group.dst > groups[numUnionGroups - 1].dst + groups[numUnionGroups - 1].count) {
          groups[numUnionGroups++] = {.src = numUnionDofs, .dst = group.dst, .count = group.count};
        }
        auto& last = groups[numUnionGroups - 1];
        last.count = Max(last.count, group.dst + group.count - last.dst);
        numUnionDofs = last.src + last.count;
        int* const first = indices.data() + group.src;
        std::iota(first, first + group.count, last.src + (group.dst - last.dst));
      }
      groups.resize(numUnionGroups);

      sum.Reset(numUnionDofs, numUnionDofs, filoAllocator);
      sum.SetZero();
      coupling.Reset(numCouplingRows, numUnionDofs, filoAllocator);
    }

    // Members are declared in allocation order to satisfy the FILO allocator.
    // Offset of each slice in indices, followed by their total.
    DynamicArray<int> offsets;
    // Concatenated UnionIndices() of the slices.
    DynamicArray<int> indices;
    IndexGroups groups;
    RowMatrix<real> sum;
    RowMatrix<real> coupling;
  };

  // Whether two of the slices share a state DoF.
  [[nodiscard]] static bool HaveOverlappingStateDofs(Span<ContactJac const*> slices) {
    for (int a = 0; a < isize(slices); ++a) {
      for (int b = a + 1; b < isize(slices); ++b) {
        if (HaveCommonDestination(slices[a]->IndGroups(0), slices[b]->IndGroups(0))) {
          return true;
        }
      }
    }
    return false;
  }

  // Index in the union of each state DoF of slice a.
  [[nodiscard]] Span<int const> UnionIndices(int a) const {
    int const offset = _union->offsets[a];
    return MakeConstSpan(_union->indices).subspan(offset, _union->offsets[a + 1] - offset);
  }

  // Add a block between the state DoFs in rowGroups and colGroups, and its transpose.
  void AddWithTranspose(
      Span<IndexGroup const> rowGroups,
      Span<IndexGroup const> colGroups,
      IsMatrix auto const& block) {
    using Traits = krylov::details::MatTraits<decltype(block)>;
    RowMatrix<real, Traits::kNumCols, Traits::kNumRows> const transpose(
        block.Transpose(), _filoAllocator);
    MatAddSubBlocks(_outDRes, colGroups, rowGroups, transpose);
    MatAddSubBlocks(_outDRes, rowGroups, colGroups, block);
  }

  // Add the block between the state DoFs of slices a (rows) and b (cols) and, if a != b, its
  // transpose between b and a.
  void AddState(int a, int b, IsMatrix auto const& block) {
    if (!_union) {
      Span<IndexGroup const> const groupsA = _slices[a]->IndGroups(0);
      Span<IndexGroup const> const groupsB = _slices[b]->IndGroups(0);
      if (a == b) {
        MatAddSubBlocks(_outDRes, groupsA, groupsB, block);
      } else {
        AddWithTranspose(groupsA, groupsB, block);
      }
      return;
    }

    Span<int const> const rows = UnionIndices(a);
    Span<int const> const cols = UnionIndices(b);
    MOCHI_ASSERT_VERBOSE(block.Rows() == isize(rows) && block.Cols() == isize(cols));
    auto const blockView = AsConstView(block);
    RowMatrixView<real> sum = _union->sum;
    for (int r = 0; r < isize(rows); ++r) {
      int const row = rows[r];
      for (int c = 0; c < isize(cols); ++c) {
        real const value = blockView(r, c);
        int const col = cols[c];
        sum(row, col) += value;
        if (a != b) {
          sum(col, row) += value;
        }
      }
    }
  }

  // Add the block between the DoFs in rowGroups (rows) and the state DoFs of slice a (cols) and its
  // transpose, or, with the union, sum it in the coupling over the union.
  void AddCouplingState(Span<IndexGroup const> rowGroups, int a, IsMatrix auto const& block) {
    if (!_union) {
      AddWithTranspose(rowGroups, _slices[a]->IndGroups(0), block);
      return;
    }

    // The DoFs of a group are consecutive in the union too.
    Span<int const> const unionIndices = UnionIndices(a);
    for (IndexGroup const& group : _slices[a]->IndGroups(0)) {
      _union->coupling.MiddleCols(unionIndices[group.src], group.count) +=
          block.MiddleCols(group.src, group.count);
    }
  }

  // Map a block between internal DoFs to state DoFs, with the auxiliary Jacobians of its rows and
  // cols, at least one of which is not empty. The internal DoFs of an auxiliary Jacobian are 6
  // rigid DoFs. If the other side also has 6 internal DoFs (e.g. a rigid slice), the products are
  // fixed-size.
  template <int kRows, int kCols, int kLeadDim>
  [[nodiscard]] RowMatrix<real> ToStateDofs(
      ContactJac::AuxView auxRows,
      ContactJac::AuxView auxCols,
      RowMatrixView<real const, kRows, kCols, kLeadDim> block) const {
    MOCHI_ASSERT_VERBOSE(auxRows || auxCols);
    RowMatrix<real> state(
        auxRows ? auxRows.Cols() : block.Rows(),
        auxCols ? auxCols.Cols() : block.Cols(),
        _filoAllocator);
    RowMatrixView<real> result = state;
    if (!auxCols) {
      if (block.Cols() == RigidSize::kDAll) {
        auto fixedResult = AsFixedSize<krylov::kDynamic, RigidSize::kDAll>(result);
        fixedResult = auxRows.Transpose() * AsFixedSize<RigidSize::kDAll, RigidSize::kDAll>(block);
      } else {
        result = auxRows.Transpose() * AsFixedSize<RigidSize::kDAll, krylov::kDynamic>(block);
      }
    } else if (!auxRows) {
      if (block.Rows() == RigidSize::kDAll) {
        auto fixedResult = AsFixedSize<RigidSize::kDAll, krylov::kDynamic>(result);
        fixedResult = AsFixedSize<RigidSize::kDAll, RigidSize::kDAll>(block) * auxCols;
      } else {
        result = AsFixedSize<krylov::kDynamic, RigidSize::kDAll>(block) * auxCols;
      }
    } else {
      RowMatrix<real, krylov::kDynamic, RigidSize::kDAll> const temp(
          auxRows.Transpose() * AsFixedSize<RigidSize::kDAll, RigidSize::kDAll>(block),
          _filoAllocator);
      result = temp * auxCols;
    }
    return state;
  }

  AnyMatrixView<real>& _outDRes;
  Span<ContactJac const*> _slices;
  Allocator* _filoAllocator;
  // The union, if the slices share state DoFs.
  std::optional<Union> _union;
};

// Accumulates J^T D J for a range of contact points, with symmetric point dresiduals D, in sums
// over the internal DoFs of the slices. It orders the slices with per-point DoFs first, and each
// slice's rows hold its blocks with itself and later slices. The rows of the per-point slices are
// assembled at the end of each run of points with the same per-point DoFs, and those of the shared
// slices, summed over the range, at the end. Blocks of shared slices go to SharedDResWriter.
// TODO: Explore reducing repeated scatters to the same dresidual block across runs in a range,
// e.g. an element's diagonal block across its contact partners.
class ContactDResAssembler {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(ContactDResAssembler);

 public:
  ContactDResAssembler(
      AnyMatrixView<real>& outDRes,
      Span<ContactJac const*> jacs,
      Allocator* filoAllocator)
      : _outDRes(outDRes),
        _slices(PerPointSlicesFirst(jacs, filoAllocator)),
        _numPerPointSlices(
            static_cast<int>(std::ranges::count_if(
                _slices,
                [](ContactJac const* jac) { return !jac->hasSharedDoFs; }))),
        _offsets(InternalDofOffsets(MakeConstSpan(_slices), filoAllocator)),
        _writer(
            outDRes,
            MakeSpan(_slices).subspan(_numPerPointSlices),
            NumPerPointDofs(),
            filoAllocator),
        _dresJac(3, NumDofs(), filoAllocator),
        _sums(NumDofs(), NumDofs(), filoAllocator),
        _perPointGroups(filoAllocator) {
    MOCHI_ASSERT_VERBOSE(
        _numPerPointSlices <= 2, "At most two per-point slices, one per collision role.");
    for ([[maybe_unused]] auto const* jac : jacs) {
      MOCHI_ASSERT_VERBOSE(jac->hasSharedDoFs || !jac->JacAux(), "Per-point slices have no aux.");
    }

    // A merged list holds at most one index group per DoF.
    if (_numPerPointSlices == 2) {
      _perPointGroups.reserve(NumPerPointDofs());
    }
  }

  // Add the blocks of a point with dresidual dres. The first point of the range assigns the rows of
  // all slices, the first point of each later run those of the per-point slices, and other points
  // add to them.
  void Add(int point, VMatrix3x3r const& dres) {
    int numAssignedSlices = 0;
    if (_runPoint == kSentinelIndex) {
      numAssignedSlices = isize(_slices);
      _runPoint = point;
    } else if (!SamePerPointDofs(_runPoint, point)) {
      WriteRun();
      numAssignedSlices = _numPerPointSlices;
      _runPoint = point;
    }

    int const numDofs = NumDofs();
    // D is symmetric, so the transpose of its row-major view is a column-major view of it.
    auto const dresView = AsMatrixView(dres).Transpose();
    for (int k = 0; k < isize(_slices); ++k) {
      _dresJac.MiddleCols(_offsets[k], Width(k)) = dresView * Slice(k).Jac(point);
    }

    for (int k = 0; k < isize(_slices); ++k) {
      int const offset = _offsets[k];
      auto rows = _sums.Block(offset, offset, Width(k), numDofs - offset);
      auto const jacTranspose = Slice(k).Jac(point).Transpose();
      auto const dresJac = _dresJac.RightCols(numDofs - offset);
      if (k < numAssignedSlices) {
        rows = jacTranspose * dresJac;
      } else {
        rows += jacTranspose * dresJac;
      }
    }
  }

  // Assemble the blocks of the last run and those among the slices with shared DoFs.
  void Finish() {
    MOCHI_ASSERT_VERBOSE(_runPoint != kSentinelIndex, "Finish() requires at least one point.");
    WriteRun();
    for (int k = _numPerPointSlices; k < isize(_slices); ++k) {
      for (int l = k; l < isize(_slices); ++l) {
        _writer.Add(
            k - _numPerPointSlices,
            l - _numPerPointSlices,
            _sums.Block(_offsets[k], _offsets[l], Width(k), Width(l)));
      }
    }
    _writer.Finish();
  }

 private:
  // The slices with internal DoFs, those with per-point DoFs first. The others, e.g. of a
  // partition without bones, add nothing.
  [[nodiscard]] static DynamicArray<ContactJac const*> PerPointSlicesFirst(
      Span<ContactJac const*> jacs,
      Allocator* filoAllocator) {
    DynamicArray<ContactJac const*> slices(filoAllocator);
    slices.resize_noinit(jacs.size());
    size_t numSlices = 0;
    for (bool const shared : {false, true}) {
      for (auto const* jac : jacs) {
        if (jac->hasSharedDoFs == shared && jac->nDoFsInternal > 0) {
          slices[numSlices++] = jac;
        }
      }
    }
    slices.resize(numSlices);
    return slices;
  }

  // Offsets of the internal DoFs of the slices, in order, followed by their total.
  [[nodiscard]] static DynamicArray<int> InternalDofOffsets(
      Span<ContactJac const* const> slices,
      Allocator* filoAllocator) {
    DynamicArray<int> offsets(filoAllocator);
    offsets.resize_noinit(slices.size() + 1);
    offsets[0] = 0;
    for (int i = 0; i < isize(slices); ++i) {
      offsets[i + 1] = offsets[i] + slices[i]->nDoFsInternal;
    }
    return offsets;
  }

  [[nodiscard]] int NumDofs() const {
    return _offsets.back();
  }

  [[nodiscard]] int NumPerPointDofs() const {
    return _offsets[_numPerPointSlices];
  }

  [[nodiscard]] int Width(int k) const {
    return _offsets[k + 1] - _offsets[k];
  }

  [[nodiscard]] ContactJac const& Slice(int k) const {
    return *_slices[k];
  }

  // Whether points a and b have the same per-point DoFs, and so the same per-point rows.
  [[nodiscard]] bool SamePerPointDofs(int a, int b) const {
    for (int k = 0; k < _numPerPointSlices; ++k) {
      if (Slice(k).Inds(a) != Slice(k).Inds(b)) {
        return false;
      }
    }
    return true;
  }

  // Assemble the rows of the slices with per-point DoFs, summed over the run: their block among
  // themselves and their coupling with the slices with shared DoFs.
  void WriteRun() {
    int const numPerPointDofs = NumPerPointDofs();
    if (numPerPointDofs == 0) {
      return;
    }

    auto perPoint = _sums.Block(0, 0, numPerPointDofs, numPerPointDofs);
    Span<IndexGroup const> perPointGroups = Slice(0).IndGroups(_runPoint);
    // With two per-point slices, the block between the second and the first is the transpose of the
    // one between the first and the second, and their index groups are merged.
    if (_numPerPointSlices == 2) {
      int const width0 = Width(0);
      int const width1 = Width(1);
      perPoint.Block(width0, 0, width1, width0) =
          perPoint.Block(0, width0, width0, width1).Transpose();

      Span<IndexGroup const> const groups1 = Slice(1).IndGroups(_runPoint);
      _perPointGroups.resize_noinit(perPointGroups.size() + groups1.size());
      MergeIndexGroups(perPointGroups, groups1, width0, MakeSpan(_perPointGroups));
      perPointGroups = MakeConstSpan(_perPointGroups);
    }

    MatAddSubBlocks(_outDRes, perPointGroups, perPointGroups, perPoint);
    _writer.WriteCoupling(
        perPointGroups,
        _sums.Block(0, numPerPointDofs, numPerPointDofs, NumDofs() - numPerPointDofs));
  }

  AnyMatrixView<real>& _outDRes;
  // Members below are declared in allocation order to satisfy the FILO allocator.
  // The slices in the order of their internal DoFs in the sums.
  DynamicArray<ContactJac const*> _slices;
  int _numPerPointSlices;
  // Offsets of the internal DoFs of the slices in the sums, followed by their total.
  DynamicArray<int> _offsets;
  // Writer of the blocks of the slices with shared DoFs.
  SharedDResWriter _writer;
  // D J of the current point.
  RowMatrix<real, 3> _dresJac;
  // Sums of the blocks, between internal DoFs.
  RowMatrix<real> _sums;
  // Index groups of the per-point DoFs of a run, if there are two slices with per-point DoFs.
  IndexGroups _perPointGroups;
  // First point of the current run, or kSentinelIndex before the first point.
  int _runPoint = kSentinelIndex;
};

} // namespace

// Writes the residual of contact Jacobian slice 'a', with 6 rigid internal DoFs, to its link
// residual slot, or adds it to the solver-space residual if it has none.
static MOCHI_FORCE_INLINE void AddRigidSliceResidual(
    Span<ContactJac const*> jacs,
    int a,
    ColumnVector<real, RigidSize::kDAll> const& res,
    ColumnVectorView<real> outRes,
    ColumnVectorView<real> linkRes) {
  ContactJac const& jac = *jacs[a];
  MOCHI_ASSERT_VERBOSE(jac.hasSharedDoFs && jac.nDoFsInternal == RigidSize::kDAll);
  if (HasLinkResidual(jac)) {
    LinkResidualSlot(linkRes, a) = res;
    return;
  }
  MOCHI_ASSERT_VERBOSE(
      jac.IndGroups(0).size() == 1 && jac.IndGroups(0)[0].count == RigidSize::kDAll,
      "A rigid slice without link residual must map to 6 consecutive DoFs.");
  outRes.Slice<RigidSize::kDAll>(jac.IndGroups(0)[0].dst, RigidSize::kDAll) += res;
}

// Sync contact assembly between a pair of rigid actors (including articulated rigid), given the
// RigidContactSums of their contact points about the collider's center of mass. Faster than the
// generic assembly since (1) it operates with compile-time size matrices, and (2) it skips the
// products that involve the identity sub-blocks in the contact Jacobians.
// NOTES:
// - Only supported for sync contact. Async contact is assembled through rigid::EntityAssemble.
// - The 1st contact Jacobian must be the colliding Jacobian, and the 2nd must be the collider
//   Jacobian. Those with link residuals write them to their slots in linkRes.
// - If nonPotentialSums is not null, their energy is added to outNonPotentialObj, and their
//   residual to outNonPotentialRes or nonPotentialLinkRes like the residual of 'sums'.
template <GradTarget kGradTarget>
static void AssembleSyncRigidContactSums(
    ContactAssemblyReg reg,
    ecs::Entity colliding,
    ecs::Entity collider,
    RigidContactSums const& sums,
    RigidContactSums const* nonPotentialSums,
    Span<ContactJac const*> jacs,
    Allocator* filoAllocator,
    double* outObj,
    ColumnVectorView<real> outRes,
    ColumnVectorView<real> linkRes,
    AnyMatrixView<real> outDRes,
    double* outNonPotentialObj,
    ColumnVectorView<real> outNonPotentialRes,
    ColumnVectorView<real> nonPotentialLinkRes) {
  bool const assemObj = (outObj != nullptr);
  bool const assemRes = !outRes.empty() || !linkRes.empty();
  bool const assemDRes = (GetNumValues(outDRes) > 0);

  if (assemObj) {
    *outObj += sums.energy;
  }
  if (nonPotentialSums) {
    *outNonPotentialObj += nonPotentialSums->energy;
  }

  if (!assemRes && !assemDRes && !nonPotentialSums) {
    return;
  }

  // Check assumptions on Jacobians.
#if MOCHI_ASSERT_VERBOSE_ENABLED
  MOCHI_ASSERT_VERBOSE(jacs.size() == 2 && jacs[0] && jacs[1], "Requires 2 contact Jacobians.");
  MOCHI_ASSERT_VERBOSE(jacs[0]->groupsInitialized && jacs[1]->groupsInitialized);
  MOCHI_ASSERT_VERBOSE(jacs[0]->hasSharedDoFs && jacs[1]->hasSharedDoFs);
  MOCHI_ASSERT_VERBOSE(
      jacs[0]->JacAux() ||
      (jacs[0]->IndGroups(0).size() == 1 && jacs[0]->IndGroups(0)[0].count == 6));
  MOCHI_ASSERT_VERBOSE(
      jacs[1]->JacAux() ||
      (jacs[1]->IndGroups(0).size() == 1 && jacs[1]->IndGroups(0)[0].count == 6));
#endif

  // Use the rigid state corresponding to the appropriate gradient target.
  TimeStep constexpr kTimeStep = GetTimeStep<kGradTarget>();

  // WARNING: If this implementation is modified, consider modifying also
  // AccumulateAllSyncRigidContactForceAdjoints, which is its dual for differentiability.

  // clang-format off
  // With p the collision point in world space, p' the collision point in collider's local space
  // and comB' the collider's com in local space:
  // Trans jac A (colliding): rotBT
  // Trans jac B (collider): -rotBT
  // Rot jac A: rotBT * sk(comA - p) = rotBT * sk(comA - comB) - sk(pB' - comB') * rotBT
  // Rot jac B: rotBT * sk(p - comB) = sk(pB' - comB') * rotBT
  // The only point-dependent term is sk(pB' - comB'), which the sums (with lever arms pB' - comB')
  // account for. All other terms are applied here. For convenience, the transpose Jacobians are:
  // Trans jacT A: rotB
  // Trans jacT B: -rotB
  // Rot jacT A: rotB * sk(pB' - comB') - sk(comA - comB) * rotB
  // Rot jacT B: - rotB * sk(pB' - comB')
  // clang-format on
  auto const a = rigid::GetWorldFromCenterOfMass<kTimeStep>(reg, colliding);
  auto const b = rigid::GetWorldFromCenterOfMass<kTimeStep>(reg, collider);
  auto [rotB, rotBT] = ToVMatrix3x3_WithTranspose(b.rotation);
  Vec4r const comAMinusComB = ToSimd(StaticCast<Real3>(a.translation - b.translation));

  // NOTE: For up to N DoFs per actor, the SharedDResWriter allocates from filoAllocator dense
  //       matrices of at most 2 * max(N, 6)^2 reals and, if the actors share DoFs (e.g. two links
  //       of one articulation), (2 * N)^2 reals and O(N) ints for the union of their DoFs.

  auto const addResidual = [&](RigidContactSums const& anySums,
                               ColumnVectorView<real> anyRes,
                               ColumnVectorView<real> anyLinkRes) {
    MOCHI_PROFILE_SCOPE_N("Residual Assembly");
    Vec4r const res = DotVecMat3x3(-anySums.force, rotBT);
    Vec4r const skPRes = DotVecMat3x3(-anySums.torque, rotBT);
    ColumnVector<real, 6> resA;
    ColumnVector<real, 6> resB;
    Store(resA.data(), res);
    Store<3>(resA.data() + 3, skPRes - Cross3(comAMinusComB, res));
    Store(resB.data(), -res);
    Store<3>(resB.data() + 3, -skPRes);
    AddRigidSliceResidual(jacs, 0, resA, anyRes, anyLinkRes);
    AddRigidSliceResidual(jacs, 1, resB, anyRes, anyLinkRes);
  };
  if (assemRes) {
    addResidual(sums, outRes, linkRes);
  }
  if (nonPotentialSums) {
    addResidual(*nonPotentialSums, outNonPotentialRes, nonPotentialLinkRes);
  }

  if (assemDRes) {
    MOCHI_PROFILE_SCOPE_N("DResidual Assembly");
    // The DResidual is composed of 4 6x6 blocks: AA, BB, AB, BA. Each 6x6 block is composed of 4
    // 3x3 sub-blocks. Some of the 3x3 sub-blocks are shared across 6x6 blocks. The assembly is
    // performed on the 3x3 sub-blocks, which are stored into the 6x6 blocks at the end.
    VMatrix3x3r const dres = Dot3x3(rotB, Dot3x3(-sums.dForce, rotBT));
    VMatrix3x3r const skPDres = Dot3x3(rotB, Dot3x3(-sums.skewDForce, rotBT));
    VMatrix3x3r dresSkPNeg = Transpose3x3(skPDres);
    VMatrix3x3r const skPDresSkP = Dot3x3(rotB, Dot3x3(-sums.skewDForceSkew, rotBT));
    VMatrix3x3r skCom = Skew3(comAMinusComB);
    VMatrix3x3r dresSkCom = Dot3x3(dres, skCom);
    VMatrix3x3r skComDresSkCom = Dot3x3(skCom, dresSkCom);
    VMatrix3x3r skComDresNeg = Transpose3x3(dresSkCom);
    VMatrix3x3r skPDresSkCom = Dot3x3(skPDres, skCom);
    VMatrix3x3r skComDresSkP = Transpose3x3(skPDresSkCom);

    // AA diagonal block.
    RowMatrix<real, 6, 6> aaBlock;
    aaBlock.Block<3, 3>(0, 0, 3, 3) = AsMatrixView(dres);
    aaBlock.Block<3, 3>(0, 3, 3, 3) = AsMatrixView(dresSkCom + dresSkPNeg);
    aaBlock.Block<3, 3>(3, 0, 3, 3) = aaBlock.Block<3, 3>(0, 3, 3, 3).Transpose();
    aaBlock.Block<3, 3>(3, 3, 3, 3) =
        AsMatrixView(skPDresSkCom + skComDresSkP - skPDresSkP - skComDresSkCom);

    // BB diagonal block.
    RowMatrix<real, 6, 6> bbBlock;
    bbBlock.Block<3, 3>(0, 0, 3, 3) = AsMatrixView(dres);
    bbBlock.Block<3, 3>(0, 3, 3, 3) = AsMatrixView(dresSkPNeg);
    bbBlock.Block<3, 3>(3, 0, 3, 3) = bbBlock.Block<3, 3>(0, 3, 3, 3).Transpose();
    bbBlock.Block<3, 3>(3, 3, 3, 3) = AsMatrixView(-skPDresSkP);

    // AB off-diagonal block.
    RowMatrix<real, 6, 6> abBlock;
    abBlock.Block<3, 3>(0, 0, 3, 3) = AsMatrixView(-dres);
    abBlock.Block<3, 3>(0, 3, 3, 3) = AsMatrixView(-dresSkPNeg);
    abBlock.Block<3, 3>(3, 0, 3, 3) = AsMatrixView(-skPDres - skComDresNeg);
    abBlock.Block<3, 3>(3, 3, 3, 3) = AsMatrixView(skPDresSkP - skComDresSkP);

    // The writer maps the 6x6 blocks to state DoFs with the auxiliary Jacobians, if any.
    SharedDResWriter writer(outDRes, jacs, /*numCouplingRows*/ 0, filoAllocator);
    writer.Add(0, 0, aaBlock);
    writer.Add(1, 1, bbBlock);
    writer.Add(0, 1, abBlock);
    writer.Finish();
  }
}

// Rigid-form slices of the bones of a skinned actor's partition, in the local space of the collider
// of 'query', followed by a rigid-collider slice if 'rigidColliderOrigin' is set (see
// SkinnedContactSlices). The bone rotations are stored in outBoneRotations.
static SkinnedContactSlices GetSkinnedContactSlices(
    ecs::Registry const& reg,
    ecs::Entity skinned,
    ContactDetectionResult const& query,
    std::optional<Vec4r> rigidColliderOrigin,
    DynamicArray<VMatrix3x3r>& outBoneRotations) {
  auto const& bonePoints = ecs::Get<CContactSampleBonePoints const>(reg, skinned);
  auto const& partition =
      ecs::Get<CContactPartitions const>(reg, skinned)[query.collidingPartitionId];
  auto const& boneIds = std::get<DynamicArray<int>>(partition.GetDofDescriptors()[0]);
  auto const& linkTransforms =
      ecs::Get<CArticulatedLinkTransforms<TimeStep::Current> const>(reg, skinned);
  MOCHI_ASSERT_VERBOSE(query.jacColliderFromWorld.size() == 1, "Expected a rigid collider frame.");
  VMatrix3x3r const& colliderFromWorld = query.jacColliderFromWorld[0];
  outBoneRotations.reserve(isize(boneIds));
  for (int boneId : boneIds) {
    outBoneRotations.push_back(
        Dot3x3(colliderFromWorld, ToVMatrix3x3(linkTransforms[boneId].GetRotation())));
  }
  return {
      .pointOffsets = bonePoints.offsets,
      .points = bonePoints.points,
      .boneRotations = outBoneRotations,
      .rigidColliderOrigin = rigidColliderOrigin};
}

// Contact assembly of the rigid-form slices of a skinned actor's partition, given their sums (see
// SkinnedContactSums). 'jacs' holds the structure of the slices, in the order of the sums: the bone
// slices, then the rigid-collider slice if 'hasRigidColliderSlice', with sign -1. With Q the
// collider-from-world rotation:
// - residual of slice a: -sign_a diag(Q, Q)^T [force_a; torque_a]. Slices with link residuals write
//   it to their slots in linkRes, and others add it to their 6 rigid DoFs.
// - dresidual: sum_ab L_a^T B_ab L_b, with L_a = sign_a diag(Q, Q) JacAux_a, B_ab = [[-dForce,
//   -skewBDForce^T], [-skewADForce, skewDForceSkew]] of the pair (a, b), and B_ba = B_ab^T.
// Like the generic assembly, Q is applied to the 6x6 blocks rather than to JacAux, and the
// dresidual blocks are passed to a SharedDResWriter.
static void AssembleSkinnedContactSums(
    SkinnedContactSums const& sums,
    Span<ContactJac const*> jacs,
    bool hasRigidColliderSlice,
    VMatrix3x3r const& colliderFromWorld,
    Allocator* filoAllocator,
    double* outObj,
    ColumnVectorView<real> outRes,
    ColumnVectorView<real> linkRes,
    AnyMatrixView<real> outDRes) {
  bool const assemRes = !outRes.empty() || !linkRes.empty();
  bool const assemDRes = (GetNumValues(outDRes) > 0);
  if (outObj) {
    *outObj += sums.energy;
  }
  if (!assemRes && !assemDRes) {
    return;
  }
  int const numSlices = sums.numSlices;
  MOCHI_ASSERT_VERBOSE(isize(jacs) == numSlices, "Inconsistent contact Jacobian slices.");
  for ([[maybe_unused]] auto const* jac : jacs) {
    MOCHI_ASSERT_VERBOSE(jac->hasSharedDoFs && jac->nDoFsInternal == RigidSize::kDAll);
  }
  auto sign = [&](int a) { return (hasRigidColliderSlice && a == numSlices - 1) ? -1_r : 1_r; };

  if (assemRes) {
    MOCHI_PROFILE_SCOPE_N("Residual Assembly");
    for (int a = 0; a < numSlices; ++a) {
      // -sign_a diag(Q, Q)^T [force_a; torque_a]
      real const s = -sign(a);
      ColumnVector<real, RigidSize::kDAll> res;
      Store(res.data(), DotVecMat3x3(s * sums.force[a], colliderFromWorld));
      Store<3>(res.data() + 3, DotVecMat3x3(s * sums.torque[a], colliderFromWorld));
      AddRigidSliceResidual(jacs, a, res, outRes, linkRes);
    }
  }

  if (assemDRes) {
    MOCHI_PROFILE_SCOPE_N("DResidual Assembly");
    VMatrix3x3r const worldFromCollider = Transpose3x3(colliderFromWorld);
    auto toWorld = [&](VMatrix3x3r const& m) {
      return Dot3x3(worldFromCollider, Dot3x3(m, colliderFromWorld));
    };
    SharedDResWriter writer(outDRes, jacs, /*numCouplingRows*/ 0, filoAllocator);
    for (int a = 0; a < numSlices; ++a) {
      for (int b = a; b < numSlices; ++b) {
        // D_ab = sign_a sign_b diag(Q, Q)^T B_ab diag(Q, Q)
        int const p = sums.PairIndex(a, b);
        real const s = sign(a) * sign(b);
        RowMatrix<real, 6, 6> block;
        block.Block<3, 3>(0, 0, 3, 3) = AsMatrixView(-s * toWorld(sums.dForce[p]));
        block.Block<3, 3>(0, 3, 3, 3) =
            AsMatrixView(-s * Transpose3x3(toWorld(sums.skewBDForce[p])));
        block.Block<3, 3>(3, 0, 3, 3) = AsMatrixView(-s * toWorld(sums.skewADForce[p]));
        block.Block<3, 3>(3, 3, 3, 3) = AsMatrixView(s * toWorld(sums.skewDForceSkew[p]));
        writer.Add(a, b, block);
      }
    }
    writer.Finish();
  }
}

static void AssembleCollisionResponseRange(
    Interval<int> pointRange,
    ContactDetectionResult const& contactQuery,
    CollisionResponseResult const& collisionResponse,
    Span<real const> intWeights,
    Span<ContactJac const*> jacs,
    Allocator* filoAllocator,
    double* outObj,
    ColumnVectorView<real> outRes,
    ColumnVectorView<real> linkRes, // 6 values per slice, for those with link residuals
    AnyMatrixView<real> outDRes) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(pointRange.Valid());
  MOCHI_ASSERT_VERBOSE(
      pointRange.Min() >= 0 && pointRange.Max() < isize(contactQuery.sampleIndices));

  if (pointRange.Size() == 0) {
    return;
  }

  bool assemObj = (outObj != nullptr);
  bool assemRes = !outRes.empty() || !linkRes.empty();
  bool assemDRes = (GetNumValues(outDRes) > 0);

  if (assemRes || assemDRes) {
    for (auto const* jac : jacs) {
      MOCHI_ASSERT(jac, "Contact Jacobian must exist");
      MOCHI_ASSERT(jac->groupsInitialized, "Index groups not initialized");
    }
  }

  // Assemble objective
  if (assemObj) {
    for (auto s : pointRange) {
      real intWeight = intWeights[contactQuery.sampleIndices[s]];
      *outObj += intWeight * collisionResponse.energy[s];
    }
  }

  // Assemble residual
  if (assemRes) {
    DynamicArray<ContactResAssembler> resAssemblers(filoAllocator);
    resAssemblers.reserve(jacs.size());
    for (auto const* jac : jacs) {
      resAssemblers.emplace_back(*jac, filoAllocator);
    }
    {
      MOCHI_PROFILE_SCOPE_N("Residual Assembly Products");
      for (auto s : pointRange) {
        real intWeight = intWeights[contactQuery.sampleIndices[s]];
        // Transform force to DoFs.
        Real3 collRes = -intWeight * collisionResponse.force[s];
        for (auto& resAssembler : resAssemblers) {
          resAssembler.ComputeTerm(s, collRes, outRes);
        }
      }
    }
    {
      MOCHI_PROFILE_SCOPE_N("Residual Deferred Assembly");
      for (int a = 0; a < isize(resAssemblers); ++a) {
        resAssemblers[a].DeferredAssemble(outRes, linkRes, a);
      }
    }
  }

  // Assemble dresidual
  if (assemDRes) {
    ContactDResAssembler dresAssembler(outDRes, jacs, filoAllocator);
    {
      MOCHI_PROFILE_SCOPE_N("Assembly products");
      for (auto s : pointRange) {
        real const intWeight = intWeights[contactQuery.sampleIndices[s]];
        dresAssembler.Add(s, -intWeight * collisionResponse.dforce[s]);
      }
    }
    {
      MOCHI_PROFILE_SCOPE_N("Deferred assembly");
      dresAssembler.Finish();
    }
  }
}

void mochi::AssembleCollisionResponse(
    ContactDetectionResult const& contactQuery,
    CollisionResponseResult const& collisionResponse,
    Span<real const> intWeights,
    Span<ContactJac const*> jacs,
    Allocator* filoAllocator,
    double* outObj,
    ColumnVectorView<real> outRes,
    AnyMatrixView<real> outDRes,
    ColumnVectorView<real> outLinkRes) {
  int const numContactPoints = isize(contactQuery.sampleIndices);
  AssembleCollisionResponseRange(
      Interval<int>{0, numContactPoints}, // full range
      contactQuery,
      collisionResponse,
      intWeights,
      jacs,
      filoAllocator,
      outObj,
      outRes,
      outLinkRes,
      outDRes);
}

// Interpolates the samples of the elements, or of the active faces, in [begin, end) from their node
// values: positions, or displacements added to the reference samples. Copies the active-face
// samples and their indices, in the order of the active faces, to the active positions and indices.
// The spans are passed by value: read through the references that a task captures, they would be
// reloaded after every store that may alias them.
template <
    bool kUpdateOnlyActiveFaces,
    bool kNodeValuesArePositions,
    int kNumFields,
    typename ElementT>
static MOCHI_FORCE_INLINE void InterpolateCollisionSamples(
    Span<ElementT const> elements,
    Span<int const> activeFaces,
    Span<real const> nodeValues,
    Span<Real3> outPositions,
    Span<Real3> outActivePositions,
    Span<int> outActiveIndices,
    int begin,
    int end) {
  static_assert(ElementT::kSpaceDim == 3, "Invalid spatial dimensions");
  static_assert(kNumFields >= ElementT::kSpaceDim, "Not enough fields to define displacement");
  static_assert(ElementT::kNumQuadPoints > 0, "Elements need at least one sample");
  int constexpr kNumQuads = ElementT::kNumQuadPoints;
  int constexpr kNumNodes = ElementT::kNumNodes;
  using ElementSamplesT = NdArray<real, kSpaceDim3 * kNumQuads>;
  auto const fields = Unflatten<NdArray<real, kNumFields> const>(nodeValues);
  auto const positions = Unflatten<ElementSamplesT>(Flatten(outPositions));
  auto const activePositions = Unflatten<ElementSamplesT>(Flatten(outActivePositions));

  // Four lanes are cheaper to load and store than three, which take a mask or several instructions.
  // The fourth lane falls on the next sample, which is stored later, so every sample of an element
  // but the last can use it. A vector of two registers has nothing to gain, because three lanes
  // already use both.
  int constexpr kNumFourLaneSamples = Vec4r::kIsComposite ? 0 : kNumQuads - 1;

  for (int j = begin; j < end; ++j) {
    int const elementIndex = kUpdateOnlyActiveFaces ? activeFaces[j] : j;
    ElementT const& element = elements[elementIndex];
    auto const nodes = element.Nodes();
    auto const& basis = ElementT::kBasisEvaluated;
    NdArray<Vec4r, kNumNodes> values MOCHI_NO_INIT;
    for (int i = 0; i < kNumNodes; ++i) {
      // A fourth field, if any, only affects the fourth lane, which no sample keeps
      values[i] = Load<Min(kNumFields, Vec4r::kSize), Vec4r>(fields[nodes[i]].data());
    }

    auto const interpolateSample = [&](int q, auto numLanes) MOCHI_FORCE_INLINE_LAMBDA {
      int constexpr kNumLanes = numLanes;
      int const offset = kSpaceDim3 * q;
      Vec4r sample = kNodeValuesArePositions
          ? SimdZero<Vec4r>()
          : Load<kNumLanes, Vec4r>(&Flatten(element.mapEvaluated)[offset]);
      for (int i = 0; i < kNumNodes; ++i) {
        sample += values[i] * basis[q][i];
      }
      Store<kNumLanes>(&positions[elementIndex][offset], sample);
      if constexpr (kUpdateOnlyActiveFaces) {
        Store<kNumLanes>(&activePositions[j][offset], sample);
      }
    };

    for (int q = 0; q < kNumFourLaneSamples; ++q) {
      interpolateSample(q, std::integral_constant<int, 4>{});
    }
    for (int q = kNumFourLaneSamples; q < kNumQuads; ++q) {
      interpolateSample(q, std::integral_constant<int, 3>{});
    }

    // In a loop of their own, the indices can be stored as vectors
    if constexpr (kUpdateOnlyActiveFaces) {
      for (int q = 0; q < kNumQuads; ++q) {
        outActiveIndices[kNumQuads * j + q] = kNumQuads * elementIndex + q;
      }
    }
  }
}

template <
    bool kUpdateOnlyActiveFaces,
    bool kNodeValuesArePositions,
    typename DiscretizationType,
    int kNumFields>
static void UpdateCollisionSamplePositionsImplInternal(
    ColumnVectorView<real const> nodeValues,
    DiscretizationType const& discretization,
    CActiveBoundaryFaces const* activeBoundaryFaces,
    ContactSamples& outSamples) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(
      !kUpdateOnlyActiveFaces || activeBoundaryFaces,
      "Cannot update active faces without CActiveBoundaryFaces component.");

  discretization.Visit([&](auto const& disc) {
    using ElementT = typename std::decay_t<decltype(disc)>::ElementT;
    int constexpr kNumQuads = ElementT::kNumQuadPoints;

    Span<ElementT const> const elements = MakeConstSpan(disc.femElements);
    Span<int const> const activeFaces =
        kUpdateOnlyActiveFaces ? activeBoundaryFaces->ViewIndices() : Span<int const>{};
    int const numElementsToUpdate = kUpdateOnlyActiveFaces ? isize(activeFaces) : isize(elements);

    if constexpr (kUpdateOnlyActiveFaces) {
      size_t const numActiveSamples = static_cast<size_t>(numElementsToUpdate) * kNumQuads;
      outSamples.activePositions.resize(numActiveSamples);
      outSamples.activeIndices.resize(numActiveSamples);
    } else {
      outSamples.activePositions.clear();
      outSamples.activeIndices.clear();
    }

    Span<real const> const values = nodeValues.GetConstSpan();
    Span<Real3> const positions = outSamples.GetDeformablePositions();
    Span<Real3> const activePositions = MakeSpan(outSamples.activePositions);
    Span<int> const activeIndices = MakeSpan(outSamples.activeIndices);

    // At least 20 μs per task (assuming ~100 ns per element with 3 quadrature points).
    int constexpr kMinPerTask = 600 / kNumQuads;
    ParallelForRange(
        "CalcCollisionSample",
        0,
        numElementsToUpdate,
        kMinPerTask,
        INT_MAX,
        [&](int begin, int end) {
          InterpolateCollisionSamples<kUpdateOnlyActiveFaces, kNodeValuesArePositions, kNumFields>(
              elements, activeFaces, values, positions, activePositions, activeIndices, begin, end);
        });
  });

  MOCHI_ASSERT(
      !outSamples.bsh,
      "SphereOctTree does not currently support refitting. You could rebuild the tree from scratch, "
      "or add a Refit method, but the best solution probably involves a different data structure "
      "(e.g. an AABB tree).");
}

template <bool kUpdateOnlyActiveFaces, typename DiscretizationType, int kNumFields>
void mochi::UpdateCollisionSamplePositionsFromNodeDisplacements(
    ColumnVectorView<real const> currSol,
    DiscretizationType const& boundaryDiscrVariant,
    CActiveBoundaryFaces const* activeBoundaryFaces,
    ContactSamples& outSamples) {
  UpdateCollisionSamplePositionsImplInternal<
      kUpdateOnlyActiveFaces,
      /*kNodeValuesArePositions=*/false,
      DiscretizationType,
      kNumFields>(currSol, boundaryDiscrVariant, activeBoundaryFaces, outSamples);
}

#define MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(activeFaces, discretization, numFields)          \
  template void mochi::                                                                            \
      UpdateCollisionSamplePositionsFromNodeDisplacements<activeFaces, discretization, numFields>( \
          ColumnVectorView<real const>,                                                            \
          discretization const&,                                                                   \
          CActiveBoundaryFaces const*,                                                             \
          ContactSamples&);
MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(false, CFemSurfaceDiscretization, 3);
MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(true, CFemSurfaceDiscretization, 3);
MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(false, CFemSegmentDiscretization, 4);
MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(true, CFemSegmentDiscretization, 4);
#undef MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES

template <typename DiscretizationType, TimeStep kTimeStep, int kNumFields>
void mochi::UpdateCollisionSamplePositions(
    ecs::RequiredTag<TagUseContact>,
    ecs::Excluded<TagUseDeformableContactSkin>,
    CFinalDisplacementRef<kTimeStep> const& currSol,
    DiscretizationType const& discretization,
    CActiveBoundaryFaces const* activeBoundaryFaces,
    CContactSamples<kTimeStep>& outSamples) {
  MOCHI_PROFILE_SCOPE();

  if (!activeBoundaryFaces) {
    UpdateCollisionSamplePositionsFromNodeDisplacements<
        /*kUpdateOnlyActiveFaces*/ false,
        DiscretizationType,
        kNumFields>(currSol.value, discretization, activeBoundaryFaces, outSamples);
  } else {
    UpdateCollisionSamplePositionsFromNodeDisplacements<
        /*kUpdateOnlyActiveFaces*/ true,
        DiscretizationType,
        kNumFields>(currSol.value, discretization, activeBoundaryFaces, outSamples);
  }
}

#define MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(dicretization, timeStep, numFields)      \
  template void mochi::UpdateCollisionSamplePositions<dicretization, timeStep, numFields>( \
      ecs::RequiredTag<TagUseContact>,                                                     \
      ecs::Excluded<TagUseDeformableContactSkin>,                                          \
      CFinalDisplacementRef<timeStep> const&,                                              \
      dicretization const&,                                                                \
      CActiveBoundaryFaces const*,                                                         \
      CContactSamples<timeStep>&);
MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(CFemSurfaceDiscretization, TimeStep::Current, 3);
MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(CFemSurfaceDiscretization, TimeStep::StageStart, 3);
MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(CFemSegmentDiscretization, TimeStep::Current, 4);
MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES(CFemSegmentDiscretization, TimeStep::StageStart, 4);
#undef MOCHI_SPECIALIZE_UPDATE_COLLISION_SAMPLES

template <TimeStep kTimeStep>
void mochi::UpdateContactSkinSamplePositions(
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CFemSurfaceDiscretization const& surfaceDisc,
    CDeformedContactSkinNodes const& deformedNodes,
    CContactSamples<kTimeStep>& outSamples) {
  MOCHI_PROFILE_SCOPE();
  UpdateCollisionSamplePositionsImplInternal<
      /*kUpdateOnlyActiveFaces=*/false,
      /*kNodeValuesArePositions=*/true,
      CFemSurfaceDiscretization,
      kSpaceDim3>(
      AsConstView(MakeConstSpan(deformedNodes.positions)), surfaceDisc, nullptr, outSamples);
}

template void mochi::UpdateContactSkinSamplePositions<TimeStep::Current>(
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CFemSurfaceDiscretization const&,
    CDeformedContactSkinNodes const&,
    CContactSamples<TimeStep::Current>&);
template void mochi::UpdateContactSkinSamplePositions<TimeStep::StageStart>(
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CFemSurfaceDiscretization const&,
    CDeformedContactSkinNodes const&,
    CContactSamples<TimeStep::StageStart>&);

void mochi::UpdateQuerySdfSurface(
    CSdfCollider const& collider,
    CBoundingVolume const& bounds,
    CQuerySdfSurface& outQuery) {
  MOCHI_PROFILE_SCOPE();

  static constexpr int kMaxIterations = 5;
  static constexpr real kCloseEnough = 0.001_r; // Stop iterating when it gets at least this close
  static constexpr real kTooFarToConsider = 0.01_r; // Immediately cull points farther than this
  static constexpr int kMinSamplesPerSide = 2; // Min  resolution is 2x2x2 points (box corners).
  static constexpr int kMaxSamplesPerSide = 32; // Max resolution
  static constexpr real kMinSampleSpacing = 0.005_r; // Use fewer samples if they would be too close

  // Clear
  outQuery.positions.clear();
  outQuery.normals.clear();

  Aabb localAabb = GetAabb(bounds.localShape);
  Real3 localAabbSize = localAabb.GetSize();

  // Subdivide the local Aabb into a grid of points.
  auto numNodesPerSide = StaticCast<Int3>(localAabbSize / kMinSampleSpacing);
  for (int& num : numNodesPerSide) {
    num = Clamp(num, kMinSamplesPerSide, kMaxSamplesPerSide);
  }

  int numNodes = numNodesPerSide[0] * numNodesPerSide[1] * numNodesPerSide[2];
  std::vector<Real3> tempPositions(numNodes);
  Real3 corner = localAabb.GetMin();
  Real3 increment = localAabbSize / StaticCast<Real3>(numNodesPerSide - Int3{1, 1, 1});
  int idx = 0;
  Real3 pt;
  pt[0] = corner[0];
  for (int x = 0; x < numNodesPerSide[0]; ++x, pt[0] += increment[0]) {
    pt[1] = corner[1];
    for (int y = 0; y < numNodesPerSide[1]; ++y, pt[1] += increment[1]) {
      pt[2] = corner[2];
      for (int z = 0; z < numNodesPerSide[2]; ++z, pt[2] += increment[2]) {
        tempPositions[idx++] = pt;
      }
    }
  }

  ContactDetectionParams params;
  ContactDetectionResult result;

  // We don't just want points on the surface. We also want points some distance beyond the surface
  // because we can project them onto the surface and iterate from there.
  params.tolerance = kTooFarToConsider;

  // Iteratively move points toward the surface (where abs(sd) is zero)
  for (int i = 0; i < kMaxIterations; ++i) {
    // Calc signed distance for temp positions.
    FindPointContactsT(
        tempPositions,
        static_cast<GridSdf const*>(collider.shape.get()),
        params,
        ContactQueryFrame{},
        result.sampleIndices,
        result.posColliding,
        result.sdfInfo,
        result.isSdfGradUnitary);
    int const numResults = isize(result.sdfInfo);
    int redoCount = 0;
    for (int r = 0; r < numResults; ++r) {
      auto normal = Normalize(result.sdfInfo.grad[r]);
      auto distance = result.sdfInfo.val[r];
      auto posCollider = result.posColliding[r] - normal * distance;
      if (std::abs(distance) <= kCloseEnough) {
        // This point is close enough. Copy it to the query output
        outQuery.positions.push_back(posCollider);
        outQuery.normals.push_back(normal);
      } else {
        // Copy the revised position back into tempPositions for the next iteration.
        tempPositions[redoCount] = posCollider;
        redoCount++;
      }
    }

    // Trim tempPositions (gets smaller as values move to query.positions)
    tempPositions.resize(redoCount);
    if (tempPositions.empty()) {
      break; // done
    }

    // Reset for the next iteration
    result.Clear();
  }
}

// Interpolates every sample of the discretization to the query, in sample order.
template <bool kNodeValuesArePositions, int kNumFields, typename DiscretizationT>
static void InterpolateQuerySamples(
    DiscretizationT const& discretization,
    Span<real const> nodeValues,
    CQueryContactSamples& outQuery) {
  outQuery.positions.resize_noinit(discretization.GetNumQuadPoints());
  discretization.Visit([&](auto const& disc) {
    InterpolateCollisionSamples<
        /*kUpdateOnlyActiveFaces=*/false,
        kNodeValuesArePositions,
        kNumFields>(
        MakeConstSpan(disc.femElements),
        /*activeFaces=*/{},
        nodeValues,
        MakeSpan(outQuery.positions),
        /*outActivePositions=*/{},
        /*outActiveIndices=*/{},
        /*begin=*/0,
        /*end=*/isize(disc.femElements));
  });
}

void mochi::UpdateQueryContactSamples(
    QueryContactSamplesReg reg,
    ecs::Entity e,
    CContactSamples<TimeStep::Current> const& samples,
    CFinalDisplacementRef<TimeStep::Current> const* displacements,
    CDeformedContactSkinNodes const* skin,
    ecs::OptionalTag<TagRigidActor> isRigid,
    ecs::OptionalTag<TagRodActor> isRod,
    CQueryContactSamples& outQuery) {
  MOCHI_PROFILE_SCOPE();
  // Rigid samples are fixed in local space, so the query is only filled once.
  if (isRigid) {
    if (outQuery.positions.empty()) {
      outQuery.positions.assign(samples.positions.begin(), samples.positions.end());
    }
    return;
  }

  if (skin) {
    InterpolateQuerySamples</*kNodeValuesArePositions=*/true, kSpaceDim3>(
        reg.get<CFemSurfaceDiscretization const>(e), skin->positions, outQuery);
    return;
  }

  MOCHI_ASSERT_VERBOSE(displacements, "Deformable actors have displacements.");
  auto const nodeValues = displacements->value.GetConstSpan();
  if (isRod) {
    // Rod displacements carry the twist of each centerline node after its translation.
    InterpolateQuerySamples</*kNodeValuesArePositions=*/false, fem::kNumRodFields>(
        reg.get<CFemSegmentDiscretization const>(e), nodeValues, outQuery);
    return;
  }

  MOCHI_ASSERT_VERBOSE(
      (reg.any_of<TagSoftActor, TagShellActor, TagSkinnedArticulatedActor, TagBlendedActor>(e)),
      "Only soft, shell, skinned articulated and blended actors have 3 displacements per node.");
  InterpolateQuerySamples</*kNodeValuesArePositions=*/false, kSpaceDim3>(
      reg.get<CFemSurfaceDiscretization const>(e), nodeValues, outQuery);
}

namespace {

struct SdfSample {
  real distance;
  Real3 worldPosition;
  Real3 distanceGrad;
};

} // namespace

template <bool kIsSync>
static void AppendActiveSdfSamplesWorldSpace(
    CActiveCollisions<kIsSync, TimeStep::Current> const& collisions,
    CContactSamples<TimeStep::Current> const& collidingSamples,
    TransformRT const& collidingTransform,
    std::unordered_map<int, SdfSample>& samples) {
  size_t const numColliders = collisions.size();
  if (numColliders > 0) {
    for (size_t iCollider = 0; iCollider < numColliders; ++iCollider) {
      auto const& collisionResults = collisions[iCollider].collisionResult;
      size_t const numContacts = collisionResults.posColliding.size();

      // Handle jacColliderFromWorld indexing: size 1 for rigid, per-contact for deformable
      int const dJac = collisionResults.jacColliderFromWorld.size() == 1 ? 0 : 1;
      for (size_t iColliderContact = 0, iJac = 0; iColliderContact < numContacts;
           ++iColliderContact, iJac += dJac) {
        auto const sampleIndex = collisionResults.sampleIndices[iColliderContact];

        // Fetch the Jacobian between collider and world space
        auto const& jacColliderFromWorld = collisionResults.jacColliderFromWorld[iJac];

        // Compute world position from colliding sample position
        Real3 const worldPosition =
            collidingTransform.TransformPoint(collidingSamples.positions[sampleIndex]);

        // Transform distance gradient from collider space to world space
        Real3 const distanceGrad = ToReal3(DotVecMat3x3(
            ToSimd(collisionResults.sdfInfo.grad[iColliderContact]), jacColliderFromWorld));

        auto sample = SdfSample{
            .distance = collisionResults.sdfInfo.val[iColliderContact],
            .worldPosition = worldPosition,
            .distanceGrad = distanceGrad};

        if (auto it = samples.find(sampleIndex); it != samples.end()) {
          // This sample index has already been processed, so we need to update the distance if
          // closer
          if (it->second.distance > sample.distance) {
            it->second = sample;
          }
        } else {
          // This sample index has not been processed yet, so we need to add it to the list
          samples.emplace_hint(it, sampleIndex, sample);
        }
      }
    }
  }
}

void mochi::UpdateQuerySdfDistances(
    CContactSamples<TimeStep::Current> const& collidingSamples,
    CRootTransform const& rootTransform,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const* collisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const* collisionsSync,
    CConvergenceStatus const* convergenceStatus,
    CQuerySdfDistances& outQuerySdfDistances) {
  MOCHI_PROFILE_SCOPE();

  // Compute the closest contact point for each sample index
  std::unordered_map<int, SdfSample> contactPointDetails;

  // If the solver diverged, contact/SDF data is stale (actor state was rolled back without
  // re-running assembly). Do not populate query.
  if (!convergenceStatus || convergenceStatus->stepStatus != ConvergenceStatus::Diverged) {
    if (collisionsAsync) {
      AppendActiveSdfSamplesWorldSpace(
          *collisionsAsync,
          collidingSamples,
          rootTransform.GetWorldFromLocal(),
          contactPointDetails);
    }
    if (collisionsSync) {
      AppendActiveSdfSamplesWorldSpace(
          *collisionsSync,
          collidingSamples,
          rootTransform.GetWorldFromLocal(),
          contactPointDetails);
    }
  }

  // Aggregate the results into the output query structure
  outQuerySdfDistances.Clear();
  outQuerySdfDistances.Reserve(contactPointDetails.size());

  for (auto const& [sampleIndex, deets] : contactPointDetails) {
    outQuerySdfDistances.sampleIndices.push_back(sampleIndex);
    outQuerySdfDistances.distances.push_back(deets.distance);
    outQuerySdfDistances.worldPositions.push_back(deets.worldPosition);
    outQuerySdfDistances.distanceGrads.push_back(deets.distanceGrad);
  }
  outQuerySdfDistances.isInitialized = true;
}

// Async contact on deformable actors stores query forces in the colliding actor's local frame,
// except skinned contact, which stores them in the collider's local frame like all other contact.
static bool
IsQueryForceCollidingLocal(ecs::Registry const& reg, ecs::Entity colliding, bool isSync) {
  return !isSync && ecs::Has<TagDeformableActor>(reg, colliding) &&
      !ecs::Has<TagSkinnedContact>(reg, colliding);
}

// Like the collider's local frame, the colliding actor's local frame for query forces is that of
// the last solve, so that the forces stay fixed in world space if the actor is moved before the
// next step. A deformable actor's root transform does not change during a step, so that frame is
// the one in worldFromLocalPrev, which setters such as SetRootTransform leave unchanged.
static VMatrix3x3r GetQueryForceJacCollidingFromWorld(
    ecs::Registry const& reg,
    ecs::Entity colliding) {
  return ToVMatrix3x3Transpose(
      ecs::Get<CRootTransform const>(reg, colliding).worldFromLocalPrev.GetRotation());
}

void mochi::UpdateQueryActiveContactsWorldSpace(
    ecs::Registry const& reg,
    ecs::Entity e,
    ecs::RequiredTag<TagQueryActiveContacts>,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const& collisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const& collisionsSync,
    CCollJacs<CollRole::Collider> const* colliderJacs,
    CConvergenceStatus const* convergenceStatus,
    CQueryContactPoints* outQueryActiveContacts,
    CQueryNodeContactForces* outQueryNodeForces) {
  if (!outQueryActiveContacts && !outQueryNodeForces) {
    return;
  }

  MOCHI_PROFILE_SCOPE();

  // Clear outputs
  if (outQueryActiveContacts) {
    outQueryActiveContacts->contactPoints.clear();
  }
  if (outQueryNodeForces) {
    outQueryNodeForces->nodeContactForcesMap.clear();
  }

  // If the solver diverged, contact data is stale (actor state was rolled back without re-running
  // assembly). Do not populate queries.
  if (!convergenceStatus || convergenceStatus->stepStatus != ConvergenceStatus::Diverged) {
    SceneHandle sceneHandle = reg.ctx<CSceneHandle const>().value;

    auto appendActiveContactsForPair = [&](ecs::Entity colliding,
                                           ecs::Entity collider,
                                           ContactDetectionResult const& collisionResult,
                                           CQueryContactPoints* outActiveContacts,
                                           CQueryNodeContactForces* outNodeForces,
                                           bool isSync) {
      // Validate that the force data is available
      int numContacts = isize(collisionResult.posColliding);
      MOCHI_ASSERT(
          numContacts == collisionResult.forcePerUnitArea.size(),
          "Expected a force vector for every contact between this pair of entities");

      ActorHandle collidingActor = GetActorHandle(colliding, sceneHandle);
      ActorHandle colliderActor = GetActorHandle(collider, sceneHandle);

      // Fetch colliding actor data
      auto const forceIsCollidingLocal = IsQueryForceCollidingLocal(reg, colliding, isSync);
      auto const jacCollidingFromWorld = GetQueryForceJacCollidingFromWorld(reg, colliding);
      auto const& rootColliding = ecs::Get<CRootTransform const>(reg, colliding);
      auto const& intStateColliding = ecs::Get<CTimeIntegratorState const>(reg, colliding);
      PreciseTransformRT const worldFromColliding = GetContactRootTransform<TimeStep::Current>(
          intStateColliding, reg, colliding, rootColliding);
      PreciseTransformRT const worldFromCollidingStageStart =
          GetContactRootTransform<TimeStep::StageStart>(
              intStateColliding, reg, colliding, rootColliding);
      auto const translationCurrent = StaticCast<Real3>(worldFromColliding.translation);
      Double3 const rootDisplacement =
          worldFromColliding.translation - worldFromCollidingStageStart.translation;
      auto const& samples = ecs::Get<CContactSamples<TimeStep::Current> const>(reg, colliding);
      auto const weights = GetContactSampleWeights(reg, colliding);
      auto const* samplesStageStart =
          ecs::TryGet<CContactSamples<TimeStep::StageStart> const>(reg, colliding);

      // Rod actors don't report triangles, even with a contact skin.
      auto const isRodActor = ecs::Has<TagRodActor>(reg, colliding);
      auto const* surfaceDiscretization =
          isRodActor ? nullptr : ecs::TryGet<CFemSurfaceDiscretization const>(reg, colliding);
      auto const* rigidDiscretization =
          ecs::TryGet<CFemSurfaceDiscretizationLite const>(reg, colliding);

      // Fetch dtStage for velocity computation
      real const dtStage = intStateColliding.dtStage;
      MOCHI_ASSERT(
          surfaceDiscretization || rigidDiscretization || isRodActor,
          "Colliding actor must have a surface discretization unless it is a rod actor");
      MOCHI_ASSERT(
          !outNodeForces || !isRodActor, "Node contact forces not supported for rod actors");

      // Add contacts to the query data
      int const dJac = collisionResult.jacColliderFromWorld.size() == 1 ? 0 : 1;
      for (int iContact = 0, iJac = 0; iContact < numContacts; ++iContact, iJac += dJac) {
        int sampleIndex = collisionResult.sampleIndices[iContact];

        // Fetch the Jacobian between collider and world space
        auto const& jacColliderFromWorld = collisionResult.jacColliderFromWorld[iJac];

        // Fetch the integration weight
        real const weight = weights[sampleIndex];

        // Fetch the force and scale by the integration weight
        Real3 force = weight * collisionResult.forcePerUnitArea[iContact];

        // Transform the force to world space. See @ref IsQueryForceCollidingLocal.
        force = ToReal3(DotVecMat3x3(
            ToSimd(force), forceIsCollidingLocal ? jacCollidingFromWorld : jacColliderFromWorld));

        // Get the discretization info of the contact point (element, nodes and basis weights).
        // Rigid actors only have the lite surface discretization. Rod actors report zeros.
        int elementIndex = {}; // Needed for CQueryContactPoints
        Int3 nodeIndices = {}; // Needed for CQueryNodeContactForces
        Real3 basisWeights = {}; // Needed for both
        auto const setTriangle = [&](auto const& disc) {
          using ElementT = typename std::decay_t<decltype(disc)>::ElementT;
          elementIndex = sampleIndex / ElementT::kNumQuadPoints;
          basisWeights = GetWeightInfo<ElementT>(sampleIndex);
          if (outNodeForces) {
            nodeIndices = disc.GetElementNodes(elementIndex);
          }
        };
        if (surfaceDiscretization) {
          surfaceDiscretization->Visit(setTriangle);
        } else if (rigidDiscretization) {
          rigidDiscretization->Visit(setTriangle);
        }

        // Add to the query data
        if (outActiveContacts) {
          auto const& sdfInfo = collisionResult.sdfInfo;
          auto const& posColliding = collisionResult.posColliding;
          auto const& posCollidingStageStart = collisionResult.posCollidingStageStart;

          // Much of the data in collisionResult is in collider space and cannot be used directly.
          // distance: use the value in sdfInfo.val
          real const distance = sdfInfo.val[iContact];
          // normal: Transform from collider space to world space and normalize.
          Real3 const normal = ToReal3(
              Normalize<3>(DotVecMat3x3(ToSimd(sdfInfo.grad[iContact]), jacColliderFromWorld)));
          // posA: Fetch the colliding sample position and transform to world space.
          Real3 const& sample = samples.positions[sampleIndex];
          Real3 const rotatedSample = worldFromColliding.rotation * sample;
          Real3 const posA = translationCurrent + rotatedSample;
          // posB: Estimate based on posA, distance and normal
          Real3 const posB = posA - normal * distance;

          // pointVelocityA: velocity of the colliding point. Estimated by finite differences of
          // current and stage-start world positions, taken without rounding at the world scale.
          Real3 const& sampleStageStart =
              samplesStageStart ? samplesStageStart->positions[sampleIndex] : sample;
          auto const displacementA = StaticCast<Real3>(
              rootDisplacement +
              StaticCast<Double3>(
                  rotatedSample - worldFromCollidingStageStart.rotation * sampleStageStart));
          Real3 const pointVelocityA = displacementA / dtStage;
          // pointVelocityB: velocity of the collider point. Compute relative velocity in collider
          // space, transform to world space, and subtract from pointVelocityA.
          // Use jacWorldFromCollider = jacColliderFromWorld^T, which is accurate for rigid
          // colliders.
          Real3 velDiff = (posColliding[iContact] - posCollidingStageStart[iContact]) / dtStage;
          velDiff = ToReal3(DotVecMat3x3(ToSimd(velDiff), jacColliderFromWorld));
          Real3 const pointVelocityB = pointVelocityA - velDiff;

          outQueryActiveContacts->contactPoints.push_back(
              ContactPoint{
                  .actorA = collidingActor,
                  .actorB = colliderActor,
                  .distance = distance,
                  .posA = posA,
                  .posB = posB,
                  .normal = normal,
                  .force = force,
                  .pointVelocityA = pointVelocityA,
                  .pointVelocityB = pointVelocityB,
                  .sampleIndex = sampleIndex,
                  .intWeight = weight,
                  .elementIndex = elementIndex,
                  .parametricCoords = basisWeights});
        }
        if (outNodeForces) {
          outNodeForces->AddContactForce(force, nodeIndices, basisWeights);
        }
      }
    };

    // Add contacts from async contact.
    for (auto const& coll : collisionsAsync) {
      appendActiveContactsForPair(
          e,
          coll.colliderEntity,
          coll.collisionResult,
          outQueryActiveContacts,
          outQueryNodeForces,
          /*isSync*/ false);
    }

    // Add contacts from sync contact.
    for (auto const& coll : collisionsSync) {
      appendActiveContactsForPair(
          e,
          coll.colliderEntity,
          coll.collisionResult,
          outQueryActiveContacts,
          outQueryNodeForces,
          /*isSync*/ true);
    }

    // Process contacts as collider entity. Not needed for CQueryNodeContactForces
    if (colliderJacs && outQueryActiveContacts) {
      for (auto const& jac : *colliderJacs) {
        // Self-contacts were already reported from the sync collisions above.
        if (jac.otherEntity == e) {
          continue;
        }
        // Collider jacs are always from sync contact
        appendActiveContactsForPair(
            jac.otherEntity, e, *jac.query, outQueryActiveContacts, nullptr, /*isSync*/ true);
      }
    }
  }

  // Indicate that the data is now ready to be queried
  if (outQueryActiveContacts) {
    outQueryActiveContacts->isInitialized = true;
  }
  if (outQueryNodeForces) {
    outQueryNodeForces->FinalizeContactForces();
  }
}

void mochi::UpdateQueryActorContactForces(
    ecs::Registry const& reg,
    ecs::Entity e,
    CContactSamples<TimeStep::Current> const& samples,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const& collisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const& collisionsSync,
    CCollJacs<CollRole::Collider> const* colliderJacs,
    CRigidState<TimeStep::Current> const* rigidState,
    CConvergenceStatus const* convergenceStatus,
    ecs::OptionalTag<TagRigidActor> hasRigidActorTag,
    CQueryActorContactForces& outQueryActorForces) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(!hasRigidActorTag || rigidState, "Rigid actors must have a rigid state");

  // If the solver diverged, contact data is stale (actor state was rolled back without re-running
  // assembly). Clear query outputs and return.
  if (convergenceStatus && convergenceStatus->stepStatus == ConvergenceStatus::Diverged) {
    outQueryActorForces.Clear();
    outQueryActorForces.isInitialized = true;
    return;
  }

  // Clear output and reserve size
  int size = isize(collisionsAsync) + isize(collisionsSync);
  if (colliderJacs) {
    size += isize(*colliderJacs);
  }
  outQueryActorForces.Clear();
  outQueryActorForces.Reserve(size);

  Double3 const comWorld = hasRigidActorTag
      ? rigidState->GetCenterOfMassWorld(ecs::Get<CRootTransform const>(reg, e))
      : Double3{};

  auto appendActiveContactsForPair = [&](ecs::Entity otherEntity,
                                         ContactDetectionResult const& collisionResult,
                                         bool isSync,
                                         bool isColliderRole) {
    // Derive the colliding entity from the role of `e` in this contact pair.
    ecs::Entity const colliding = isColliderRole ? otherEntity : e;

    // Validate that the force data is available
    int numContacts = isize(collisionResult.posColliding);
    MOCHI_ASSERT(
        numContacts == collisionResult.forcePerUnitArea.size(),
        "Expected a force vector for every contact between this pair of entities");

    auto const weights = GetContactSampleWeights(reg, colliding);
    auto const& collidingSamples = !isColliderRole
        ? samples
        : ecs::Get<CContactSamples<TimeStep::Current> const>(reg, colliding);

    // Define the source entity's transform. The torques of a rigid actor take the contact positions
    // relative to its center of mass, in world axes.
    auto const forceIsCollidingLocal = IsQueryForceCollidingLocal(reg, colliding, isSync);
    auto const jacCollidingFromWorld = GetQueryForceJacCollidingFromWorld(reg, colliding);
    PreciseTransformRT const worldFromColliding =
        ecs::Get<CRootTransform const>(reg, colliding).GetPreciseWorldFromLocal();
    TransformRT const comFromColliding = ToTransformRT(worldFromColliding, comWorld);
    VMatrix4x4r const comFromCollidingMatT = ToVMatrix4x4Transpose(comFromColliding);

    // Force and torque accumulators
    Vec4r totalForce = {};
    Vec4r totalTorque = {};

    // Define the stride for collider transforms
    int const stride = collisionResult.jacColliderFromWorld.size() > 1 ? 1 : 0;

    // Add contacts to the query data.
    for (int iContact = 0, iTransform = 0; iContact < numContacts;
         ++iContact, iTransform += stride) {
      int sampleIndex = collisionResult.sampleIndices[iContact];

      // Fetch the force and scale by the integration weight.
      Vec4r force = weights[sampleIndex] * ToSimd(collisionResult.forcePerUnitArea[iContact]);

      // Transform the force to world space. See @ref IsQueryForceCollidingLocal.
      if (forceIsCollidingLocal) {
        force = DotVecMat3x3(force, jacCollidingFromWorld);
      } else {
        force = DotVecMat3x3(force, collisionResult.jacColliderFromWorld[iTransform]);
      }

      // Add to the accumulators
      totalForce += force;
      if (hasRigidActorTag) {
        Vec4r const leverArm = DotVecMat4x4(
            ToSimd(collidingSamples.positions[sampleIndex], 1_r), comFromCollidingMatT);
        totalTorque += Cross3(leverArm, force);
      }
    }

    // Add to the query container, keyed by the other entity. When `e` is the colliding entity, it
    // receives the direct force; when `e` is the collider, it receives the reaction force.
    if (!isColliderRole) {
      outQueryActorForces.Add(otherEntity, totalForce, totalTorque);
    } else {
      outQueryActorForces.Add(otherEntity, -totalForce, -totalTorque);
    }
  };

  // Add contacts from async contact.
  for (auto const& coll : collisionsAsync) {
    appendActiveContactsForPair(
        coll.colliderEntity, coll.collisionResult, /*isSync=*/false, /*isColliderRole=*/false);
  }

  // Add contacts from sync contact.
  for (auto const& coll : collisionsSync) {
    appendActiveContactsForPair(
        coll.colliderEntity, coll.collisionResult, /*isSync=*/true, /*isColliderRole=*/false);
  }

  // Process contacts as collider entity.
  if (colliderJacs) {
    for (auto const& jac : *colliderJacs) {
      // Collider jacs are always from sync contact
      appendActiveContactsForPair(
          jac.otherEntity, *jac.query, /*isSync=*/true, /*isColliderRole=*/true);
    }
  }

  // Indicate that the data is now ready to be queried
  outQueryActorForces.isInitialized = true;
}

// Take a Span of full DOF indices and appends block indices to the output vector.
// Example with (kBlockSize == 3): [0, 1, 2, 3, 4, 5, 6, 10, 14] --> [0, 1, 2, 3, 4]
template <int kBlockSize>
static void AppendBlockIndices(DynamicArray<int>& outBlockIndices, Span<int const> fullIndices) {
  if constexpr (kBlockSize == 1) {
    Append(outBlockIndices, fullIndices);
  } else {
    int outIdx = isize(outBlockIndices);
    int prevIdx = -1;
    outBlockIndices.resize_noinit(outBlockIndices.size() + fullIndices.size()); // worst case
    for (int i : fullIndices) {
      int bi = i / kBlockSize;
      if (bi != prevIdx) {
        outBlockIndices[outIdx++] = bi;
        prevIdx = bi;
      }
    }
    outBlockIndices.resize(outIdx);
  }
};

template <int kBlockSize, bool kIsSync>
Graph<int, int> mochi::MakeContactGraph(ecs::Registry const& reg, Span<ecs::Entity const> actors) {
  MOCHI_PROFILE_SCOPE();
  using PtrT = int; // Just "Ptr" would alias a type in the global namespace on Mac/iOS
  DynamicArray<PtrT> ptr;
  DynamicArray<int> targetIndices;

  ptr.push_back(0);
  for (auto e : actors) {
    auto const* activeCollisions =
        ecs::TryGet<CActiveCollisions<kIsSync, TimeStep::Current> const>(reg, e);
    if (!activeCollisions) {
      continue; // No collisions
    }
    auto const* elementMap = ecs::TryGet<CLinearContactSkinElementMap const>(reg, e);
    int const mappedDofOffset = elementMap ? ecs::Get<CDofOffset const>(reg, e).dofsOffset : 0;

    // A row of a mapped contact holds the DoFs of its element's physics nodes, plus in sync contact
    // those of the contact's collider Jacobians. So the contacts of a physics-node set can share
    // one row: across all pairs in async contact, and within a pair in sync contact unless the
    // pair's collider Jacobians have different DoFs per contact. setRowKeys marks the sets that
    // already have a row with the current key: 0 in async contact, the pair index in sync contact.
    DynamicArray<int> setRowKeys;

    // Traverse colliding entities
    for (int pairIndex = 0; pairIndex < isize(*activeCollisions); ++pairIndex) {
      auto const& coll = (*activeCollisions)[pairIndex];
      [[maybe_unused]] JacData const* colliderJacData = nullptr;
      if constexpr (kIsSync) {
        colliderJacData = &ecs::Get<CCollJacs<CollRole::Collider> const>(
            reg, coll.colliderEntity)[coll.colliderJacId];
      }

      if (elementMap) {
        auto const& query = coll.collisionResult;
        if (query.sampleIndices.empty()) {
          continue;
        }

        bool sharesSetRows = true;
        if constexpr (kIsSync) {
          colliderJacData->ForEachActiveJac(
              [&](ContactJac const& jac) { sharesSetRows = sharesSetRows && jac.hasSharedDoFs; });
        }
        int const rowKey = kIsSync ? pairIndex : 0;
        if (sharesSetRows && setRowKeys.empty()) {
          setRowKeys.resize(elementMap->numNodeSets, -1);
        }

        for (int contactIndex = 0; contactIndex < isize(query.sampleIndices); ++contactIndex) {
          int const elementIndex =
              query.sampleIndices[contactIndex] / elementMap->samplesPerElement;
          if (sharesSetRows) {
            int& setRowKey = setRowKeys[elementMap->nodeSetIndices[elementIndex]];
            if (setRowKey == rowKey) {
              continue;
            }
            setRowKey = rowKey;
          }

          int const rowBegin = isize(targetIndices);
          AppendLinearContactSkinElementIndices<kBlockSize>(
              targetIndices, *elementMap, elementIndex, mappedDofOffset);
          if constexpr (kIsSync) {
            colliderJacData->ForEachActiveJac([&](ContactJac const& jac) {
              AppendBlockIndices<kBlockSize>(targetIndices, jac.Inds(contactIndex));
            });
            auto const rowIndices =
                std::ranges::subrange(targetIndices.begin() + rowBegin, targetIndices.end());
            std::ranges::sort(rowIndices);
            targetIndices.erase(std::ranges::unique(rowIndices).begin(), targetIndices.end());
          }
          // Drop a row that repeats the previous one, e.g. for consecutive contacts on one element.
          int const previousRowBegin = isize(ptr) > 1 ? ptr[isize(ptr) - 2] : rowBegin;
          auto* const rowStart = targetIndices.begin() + rowBegin;
          if (std::equal(
                  targetIndices.begin() + previousRowBegin,
                  rowStart,
                  rowStart,
                  targetIndices.end())) {
            targetIndices.resize(rowBegin);
          } else {
            ptr.push_back(static_cast<PtrT>(targetIndices.size()));
          }
        }
        continue;
      }

      // Lambda on active contact Jacobians of the pair. Async contact has only colliding Jacobians.
      auto const& collidingJacData =
          ecs::Get<CCollJacs<CollRole::Colliding> const>(reg, e)[coll.collidingJacId];
      auto const forEachActiveJac = [&](auto const& fn) {
        collidingJacData.ForEachActiveJac(fn);
        if constexpr (kIsSync) {
          colliderJacData->ForEachActiveJac(fn);
        }
      };

      // Gather the number of contacts and whether all Jacobians share DoFs.
      int nContacts = 0;
      bool allSharedDoFs = true;
      forEachActiveJac([&](ContactJac const& jac) {
        MOCHI_ASSERT_VERBOSE(nContacts == 0 || jac.nContacts == nContacts);
        nContacts = jac.nContacts;
        allSharedDoFs = allSharedDoFs && jac.hasSharedDoFs;
      });

      // Add one row per group of consecutive contacts with identical DoFs, holding the DoFs of all
      // active slices. Traverse() below couples all the DoFs of a row.
      int const numRows = allSharedDoFs ? Min(nContacts, 1) : nContacts;
      for (int i = 0; i < numRows; ++i) {
        if (i > 0) {
          bool sameDofs = true;
          forEachActiveJac([&](ContactJac const& jac) {
            sameDofs = sameDofs && (jac.Inds(i) == jac.Inds(i - 1));
          });
          if (sameDofs) {
            continue;
          }
        }
        forEachActiveJac([&](ContactJac const& jac) {
          AppendBlockIndices<kBlockSize>(targetIndices, jac.Inds(i));
        });
        ptr.push_back(static_cast<PtrT>(targetIndices.size()));
      }
    }
  }

  auto cToN = Graph<int, int>{std::move(ptr), std::move(targetIndices)};
  return Traverse(Reverse(cToN), cToN).SortTargets();
}

// Template specializations used outside this file
template Graph<int, int> mochi::MakeContactGraph<1, /*kIsSync*/ true>(
    ecs::Registry const& reg,
    Span<ecs::Entity const> actors);
template Graph<int, int> mochi::MakeContactGraph<3, /*kIsSync*/ true>(
    ecs::Registry const& reg,
    Span<ecs::Entity const> actors);

// Sync link-space contact residual of the articulation that owns the link residuals of 'actor' (the
// articulation of a link or a nested soft actor, or the actor itself), or null if none.
static CArticulatedSyncContactLinkResidual* TryGetSyncContactLinkResidual(
    ecs::Registry const& reg,
    ecs::PartialRegistry<CArticulatedSyncContactLinkResidual> regOut,
    ecs::Entity actor) {
  ecs::Entity articulation = entt::null;
  if (auto const* articulatedEntity = ecs::TryGet<CArticulatedEntity const>(reg, actor)) {
    articulation = articulatedEntity->entity;
  } else if (auto const* composition = ecs::TryGet<CSkinnedComposition const>(reg, actor)) {
    articulation = composition->articulated;
  } else if (ecs::Has<TagArticulatedActor>(reg, actor)) {
    articulation = actor;
  }
  return articulation == entt::null
      ? nullptr
      : regOut.try_get<CArticulatedSyncContactLinkResidual>(articulation);
}

namespace {

struct ContactAssemblyPair {
  ecs::Entity collidingEntity = {};
  ActiveCollision* collision = nullptr;
  // The Jacobians of this pair in allJacs, contiguous because GetActiveJacs only appends. The
  // colliding Jacobians go first.
  Interval<int> jacRange;
  int numCollidingJacs = 0;
  CLinearContactSkinElementMap const* linearElementMap = nullptr;
  // Link-space residuals of the colliding and collider slices with link residuals, if any.
  ArticulatedLinkResidual* collidingLinkResidual = nullptr;
  ArticulatedLinkResidual* colliderLinkResidual = nullptr;
  // Set by the pair builders, since sync and async contact retain forces under different
  // conditions, and read again after the tasks.
  bool retainForces = false;
  // Whether the pair also assembles its non-potential terms (see HasNonPotentialTerms) separately.
  bool reportsNonPotential = false;
  // Whether the pair assembles from contact sums rather than per-point responses.
  bool useContactSums = false;
  double costPerPoint = 0;

  [[nodiscard]] bool UsesLinearElementMap() const {
    return linearElementMap != nullptr;
  }
};

} // namespace

ContactEvalConfig mochi::MakeContactEvalConfigForCollider(
    ContactEvalConfig config,
    ContactAssemblyReg reg,
    ecs::Entity collider,
    ContactParams const& pairParams) {
  config.elastoPlasticFriction = config.elastoPlasticFriction &&
      HasFrictionAnchors(reg, collider) && pairParams.preferElastoPlasticFriction;
  return config;
}

void CDeformableAsyncContactResponses::BuildIndex(
    Span<ActiveCollision const> collisions,
    int numContactElements,
    int numQuads) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(
      numContactElements >= 0 && numQuads > 0, "Invalid contact integration discretization.");

  // Only the previous active elements have nonzero entries: zero them, then size the arrays for the
  // contact elements. Unless the arrays grow, the build then takes time proportional to the
  // contacts.
  for (int const element : _activeElements) {
    _numRanges[element] = 0;
    _rangeEnd[element] = 0;
    _isActiveElement[element] = false;
  }
  _numRanges.resize(numContactElements);
  _rangeEnd.resize(numContactElements);
  _isActiveElement.resize(numContactElements);

  // Split the contacts of each collision into contact ranges, count the ranges of each element, and
  // list the active elements, the elements with contacts, in order of first contact. Detection
  // lists the contacts of an element together, so most elements have one range per collision.
  _elementRanges.clear();
  _activeElements.clear();
  for (int collision = 0; collision < isize(collisions); ++collision) {
    auto const samples = MakeConstSpan(collisions[collision].collisionResult.sampleIndices);
    int first = 0;
    while (first < isize(samples)) {
      MOCHI_ASSERT_VERBOSE(
          samples[first] >= 0 && samples[first] < numContactElements * numQuads,
          "Contact sample index is outside the contact elements.");

      int const element = samples[first] / numQuads;
      Interval<int> const elementSamples{element * numQuads, (element + 1) * numQuads};
      int end = first + 1;
      while (end < isize(samples) && elementSamples.Within(samples[end])) {
        ++end;
      }
      _elementRanges.push_back(
          {.element = element, .range = {.collision = collision, .points = {first, end}}});
      if (_numRanges[element]++ == 0) {
        _isActiveElement[element] = true;
        _activeElements.push_back(element);
      }
      first = end;
    }
  }

  // Place the ranges of each element together, in collision, then point order: _rangeEnd[e] is the
  // position of the next range of element e, then the end of its ranges.
  int numRanges = 0;
  for (int const element : _activeElements) {
    _rangeEnd[element] = numRanges;
    numRanges += _numRanges[element];
  }
  _ranges.resize_noinit(numRanges);
  for (auto const& elementRange : _elementRanges) {
    _ranges[_rangeEnd[elementRange.element]++] = elementRange.range;
  }
}

void CDeformableAsyncContactResponses::MatchResponses(Span<ActiveCollision const> collisions) {
  MOCHI_ASSERT_VERBOSE(
      std::ranges::is_sorted(collisions, {}, &ActiveCollision::colliderEntity),
      "Collisions must be sorted by collider.");

  // The colliders are usually unchanged.
  if (IsMatchedTo(collisions)) {
    return;
  }

  // Free the responses of the colliders no longer in collisions.
  auto const removed = std::ranges::remove_if(responses, [&](auto const& entry) {
    return !std::ranges::binary_search(
        collisions, entry.colliderEntity, {}, &ActiveCollision::colliderEntity);
  });
  responses.erase(removed.begin(), removed.end());

  // Move the kept responses to their collisions, from the back so that each moves at most once,
  // and add empty responses for the new colliders.
  int numKept = isize(responses);
  responses.resize(collisions.size());
  for (int collision = isize(collisions) - 1; collision >= numKept; --collision) {
    ecs::Entity const collider = collisions[collision].colliderEntity;
    if (numKept > 0 && responses[numKept - 1].colliderEntity == collider) {
      responses[collision] = std::move(responses[--numKept]);
    } else {
      responses[collision] = {.colliderEntity = collider};
    }
  }
}

bool CDeformableAsyncContactResponses::IsMatchedTo(Span<ActiveCollision const> collisions) const {
  return std::ranges::equal(
      responses,
      collisions,
      {},
      &CollisionResponses::colliderEntity,
      &ActiveCollision::colliderEntity);
}

// The pairs that report non-potential terms, which require outNonPotentialSnle, also assemble their
// non-potential terms (see HasNonPotentialTerms) into its non-potential energy and, if
// nonPotentialResSize is positive, its non-potential residual of that size. Slices with link
// residuals add theirs to the non-potential parts of the link-space residuals instead. If
// outTrustMargin is not null, it is lowered to the minimum trust margin of the contact points (see
// ComputeBatchTrustMargin).
template <GradTarget kGradTarget>
static void AssembleContactPairRanges(
    ecs::Registry const& reg,
    bool isSync,
    Span<ContactAssemblyPair> allPairs,
    Span<ContactJac const*> allJacs,
    Allocator* filoAllocator,
    double* outObj,
    real* outTrustMargin,
    bool assemRes,
    ColumnVectorView<real> outRes, // Empty if no slice assembles into it
    AnyMatrixView<real> outDRes,
    bool psdDRes,
    bool useFittedHessian,
    InteractionSnle* outNonPotentialSnle,
    int nonPotentialResSize) {
  MOCHI_PROFILE_SCOPE();
  bool const assemObj = (outObj != nullptr);
  bool const assemDRes = (GetNumValues(outDRes) > 0);

  // This function can be VERY expensive. The interaction matrix can have many thousands of non-zero
  // values, even for a single object contacting the hands. Most of the cost comes from from adding
  // the values into the SparseMatrix, not from computing those values.
  //
  // For the future:
  //  Ideally, we wouldn't assemble contact into a sparse matrix at all. The matrix outDRes is just
  //  intermediate storage. Ideally, we would store dense blocks of on-diagonal values, and dense
  //  blocks of off-diagonal values. The linear solve could use those blocks directly, or it could
  //  efficiently merge them into a global matrix.
  //
  // For now:
  //  This code subdivides the work. It is dumb. It doesn't take advantage of the fact that some
  //  contacts affect non-overlapping DOF ranges. It duplicates the entire dresidual value array for
  //  every task (except one). It adds them at the end, even though many of the values will be zero.
  //  This is inefficient, but still much faster than doing it all on one thread.

  // Estimate the cost of each pair.
  double totalCost = 0;
  bool anyReportsNonPotential = false;
  for (auto& pair : allPairs) {
    int const numContacts = isize(pair.collision->collisionResult.sampleIndices);
    anyReportsNonPotential |= pair.reportsNonPotential;
    pair.costPerPoint = 0;
    if (assemObj) {
      pair.costPerPoint += 1;
    }
    double const averageMappedDofs =
        pair.UsesLinearElementMap() ? pair.linearElementMap->AverageDofsPerElement() : 0.0;
    // Linear cost, once per residual map: the residual and the non-potential residual.
    int const numResidualMaps =
        static_cast<int>(assemRes) + static_cast<int>(pair.reportsNonPotential);
    if (numResidualMaps > 0) {
      double linearCost = averageMappedDofs;
      for (int i : pair.jacRange) {
        double const alpha = allJacs[i]->hasSharedDoFs ? 0 : 2.5;
        linearCost += allJacs[i]->nDoFsInternal * (1 + alpha);
      }
      pair.costPerPoint += numResidualMaps * linearCost;
    }
    if (assemDRes) { // quadratic cost
      pair.costPerPoint += averageMappedDofs * averageMappedDofs;
      for (int a : pair.jacRange) {
        double const alpha = allJacs[a]->hasSharedDoFs ? 0 : 5;
        int const nDofsInternalA = allJacs[a]->nDoFsInternal;
        int const nDofsStateA = allJacs[a]->nDoFsState;
        pair.costPerPoint += 2 * averageMappedDofs * nDofsStateA;
        pair.costPerPoint += static_cast<double>(nDofsInternalA) * nDofsInternalA * (1 + alpha);
        for (int b = pair.jacRange.Min(); b < a; ++b) {
          double const beta = allJacs[a]->hasSharedDoFs && allJacs[b]->hasSharedDoFs ? 1 : 0;
          int const nDofsInternalB = allJacs[b]->nDoFsInternal;
          int const nDofsStateB = allJacs[b]->nDoFsState;
          pair.costPerPoint += static_cast<double>(nDofsInternalA) * nDofsInternalB * beta;
          pair.costPerPoint += static_cast<double>(nDofsStateA) * nDofsStateB * (1 - beta + alpha);
        }
      }
    }
    // Pairs without contacts are never split below, so only their cost may be zero. The clamp
    // keeps the split, which divides by the cost per point, valid where assertions are disabled.
    if (numContacts > 0) {
      MOCHI_ASSERT_VERBOSE(pair.costPerPoint > 0, "Contact pair assembly cost must be positive.");
      pair.costPerPoint = Max(pair.costPerPoint, 1.0);
      totalCost += numContacts * pair.costPerPoint;
    }
  }
  MOCHI_ASSERT_VERBOSE(
      !anyReportsNonPotential || outNonPotentialSnle,
      "Pairs that report non-potential terms require outNonPotentialSnle.");
  if (totalCost == 0) {
    return;
  }
  double* const nonPotentialObj =
      anyReportsNonPotential ? &outNonPotentialSnle->nonPotentialEnergy : nullptr;
  ColumnVectorView<real> nonPotentialRes = (anyReportsNonPotential && nonPotentialResSize > 0)
      ? outNonPotentialSnle->NonPotentialResidual(nonPotentialResSize)
      : ColumnVectorView<real>{};

  // Determine the target number of tasks. The actual number of tasks may be smaller than the
  // target, depending on how the cost is distributed across contact pairs. If we use too many
  // tasks, it will be diminishing returns because of the high cost of duplicating the value
  // arrays and adding them back together.
  // TODO: Retune parallelization. It seems to over-parallelize.
  int constexpr kTargetCostPerTask = 10000;
  int constexpr kMaxTasks = 12;
  int const maxTasks = Min(kMaxTasks, TaskScheduler::StaticGetNumOtherThreads() + 1);
  int const numTargetTasks =
      static_cast<int>(Min<double>(Ceil(totalCost / kTargetCostPerTask), maxTasks));

  // Work to be done for a contact pair.
  struct PairWork {
    PairWork(ContactAssemblyPair* contactPair_, Interval<int> pointRange_)
        : contactPair(contactPair_), pointRange(pointRange_) {}
    ContactAssemblyPair* contactPair = nullptr;
    Interval<int> pointRange;
    // Offset of the pair's link residuals in linkResiduals and nonPotentialLinkResiduals.
    int linkResOffset = 0;
  };

  // Work to be done by each task.
  struct TaskWork {
    DynamicArray<PairWork> pairWork;
    double objective = 0.0;
    ColumnVector<real> resValues;
    ColumnVector<real> dresValues;
    double nonPotentialObjective = 0.0;
    ColumnVector<real> nonPotentialResValues;
    real trustMargin = kInf;
    double cost = 0;
  };

  // Split the work into tasks of roughly equal cost.
  DynamicArray<TaskWork> taskWork(filoAllocator);
  taskWork.reserve(kMaxTasks);
  double const targetCostPerTask = totalCost / numTargetTasks;
  for (auto& pair : allPairs) {
    Interval<int> pointsRemaining{0, isize(pair.collision->collisionResult.sampleIndices)};
    while (pointsRemaining.Size() > 0) {
      if (isize(taskWork) == kMaxTasks) {
        // Floating-point rounding can leave work after kMaxTasks. Do not grow taskWork:
        // DynamicArray::GrowCapacity allocates a new FILO block, then tries to free the previous
        // block. FiloAllocator only permits freeing the most recently allocated block.
        taskWork.back().pairWork.emplace_back(&pair, pointsRemaining);
        break;
      }
      if (taskWork.empty() || taskWork.back().cost >= targetCostPerTask) {
        taskWork.push_back({});
      }
      auto& currentTaskWork = taskWork.back();
      double const taskRemainingCost = targetCostPerTask - currentTaskWork.cost;
      int const numPointsToAdd = static_cast<int>(
          Min<double>(Ceil(taskRemainingCost / pair.costPerPoint), pointsRemaining.Size()));
      MOCHI_ASSERT(numPointsToAdd > 0 && numPointsToAdd <= pointsRemaining.Size());
      Interval<int> const subRange{pointsRemaining.Min(), pointsRemaining.Min() + numPointsToAdd};
      currentTaskWork.pairWork.emplace_back(&pair, subRange);
      currentTaskWork.cost += numPointsToAdd * pair.costPerPoint;
      pointsRemaining.Min() += numPointsToAdd;
    }
  }

  // Link residuals of all the work, with a contiguous range for each PairWork, with 6 values per
  // slice of its pair. A pair may be split between tasks, but each PairWork belongs to one task, so
  // the ranges are written concurrently. The non-potential link residuals of the pairs that report
  // non-potential terms use the same layout.
  int linkResSize = 0;
  if (assemRes || anyReportsNonPotential) {
    for (auto& task : taskWork) {
      for (auto& pairWork : task.pairWork) {
        pairWork.linkResOffset = linkResSize;
        linkResSize += RigidSize::kDAll * pairWork.contactPair->jacRange.size();
      }
    }
  }
  ColumnVector<real> linkResiduals(assemRes ? linkResSize : 0, filoAllocator);
  ColumnVector<real> nonPotentialLinkResiduals(
      anyReportsNonPotential ? linkResSize : 0, filoAllocator);

  // The point ranges of a pair are disjoint, so the tasks write the retained forces directly, and
  // together they cover every contact.
  if (assemRes) {
    for (auto const& pair : allPairs) {
      auto& query = pair.collision->collisionResult;
      if (pair.retainForces && !query.sampleIndices.empty()) {
        query.forcePerUnitArea.resize_noinit(query.sampleIndices.size());
      }
    }
  }

  auto doTask = [&](int iTask) {
    auto& myTask = taskWork[iTask];
    double* taskObj = outObj;
    ColumnVectorView<real> taskRes = outRes;
    AnyMatrixView<real> taskDRes = outDRes;
    double* taskNonPotentialObj = nonPotentialObj;
    ColumnVectorView<real> taskNonPotentialRes = nonPotentialRes;
    real* taskTrustMargin = outTrustMargin;

    if (iTask == 0) {
      // The first task assembles directly to the output residual and matrix.
    } else {
      MOCHI_PROFILE_SCOPE_N("Init Task Data");
      // Other threads allocate private values arrays for the residual and derivative, and for the
      // non-potential residual if some of their pairs report non-potential terms.
      if (assemObj) {
        taskObj = &myTask.objective;
      }
      if (outTrustMargin) {
        taskTrustMargin = &myTask.trustMargin;
      }
      if (!outRes.empty()) {
        myTask.resValues.Reset(outRes.size());
        taskRes.Reset(AsView(myTask.resValues));
        taskRes.SetZero();
      }
      if (assemDRes) {
        myTask.dresValues.Reset(ColumnVector<real>::Zero(GetNumValues(outDRes)));
        std::visit(
            OverloadVisitor{
                // Use emplace<> to ensure the constructor of the desired matrix view type (and not
                // the move assignment) is called.
                [&](MatrixView<real> dense) {
                  taskDRes.emplace<MatrixView<real>>(
                      myTask.dresValues.data(), dense.Rows(), dense.Cols());
                },
                [&](SparseMatrixView<real> sp) {
                  taskDRes.emplace<SparseMatrixView<real>>(
                      sp.Cols(), sp.Pointers(), sp.Indices(), myTask.dresValues.GetSpan());
                },
                [&](BlockSparseMatrixView<real, 3> bsp) {
                  taskDRes.emplace<BlockSparseMatrixView<real, 3>>(
                      bsp.BlockCols(), bsp.Pointers(), bsp.Indices(), myTask.dresValues.GetSpan());
                },
                [&](BlockSparseMatrixView<real, 4> bsp) {
                  taskDRes.emplace<BlockSparseMatrixView<real, 4>>(
                      bsp.BlockCols(), bsp.Pointers(), bsp.Indices(), myTask.dresValues.GetSpan());
                }},
            outDRes);
      }
      if (nonPotentialObj) {
        taskNonPotentialObj = &myTask.nonPotentialObjective;
      }
      if (!nonPotentialRes.empty()) {
        bool const taskReportsNonPotential = std::ranges::any_of(
            myTask.pairWork,
            [](PairWork const& pairWork) { return pairWork.contactPair->reportsNonPotential; });
        myTask.nonPotentialResValues.Reset(taskReportsNonPotential ? nonPotentialRes.size() : 0);
        taskNonPotentialRes.Reset(AsView(myTask.nonPotentialResValues));
        taskNonPotentialRes.SetZero();
      }
    }

    // Preallocate memory for collision response. Use stack memory if possible. 32 KiB is enough in
    // most cases.
    MOCHI_FILO_STACK_ALLOCATOR(taskLocalAlloc, 32 * 1024);

    CollisionResponseResult response(&taskLocalAlloc);
    CollisionResponseResult nonPotential(&taskLocalAlloc);
    // The per-point non-potential response is used only by the reporting pairs without contact
    // sums.
    int maxContacts = 0;
    int maxReportingContacts = 0;
    for (auto const& pairWork : myTask.pairWork) {
      auto const& pair = *pairWork.contactPair;
      int const numContacts = isize(pair.collision->collisionResult.sampleIndices);
      maxContacts = Max(numContacts, maxContacts);
      if (pair.reportsNonPotential && !pair.useContactSums) {
        maxReportingContacts = Max(numContacts, maxReportingContacts);
      }
    }
    response.ResizeNoInit(maxContacts, assemObj, assemRes, assemDRes);
    nonPotential.ResizeNoInit(maxReportingContacts, true, true, false);

    auto const& simParams = reg.ctx<CSimulationParams const>();
    for (auto& pairWork : myTask.pairWork) {
      auto const& pair = *pairWork.contactPair;
      ecs::Entity const entity0 = pair.collidingEntity;
      ecs::Entity const entity1 = pair.collision->colliderEntity;
      bool const useContactSums = pair.useContactSums;
      int const numContacts = isize(pair.collision->collisionResult.sampleIndices);
      real const dtStage = ecs::Get<CTimeIntegratorState const>(reg, entity0).dtStage;
      auto const weights = GetContactSampleWeights(reg, entity0);

      // Compute collision response and assemble it
      auto const& query = pair.collision->collisionResult;
      auto const contactParams = GetContactPairParams(reg, entity0, entity1);
      ContactEvalConfig const configPair = MakeContactEvalConfigForCollider(
          MakeContactEvalConfigForColliding(simParams, reg, entity0, psdDRes, useFittedHessian),
          reg,
          entity1,
          contactParams);
      bool const reportsNonPotential = pair.reportsNonPotential;
      MOCHI_ASSERT_VERBOSE(
          !outNonPotentialSnle ||
              reportsNonPotential ==
                  HasNonPotentialTerms(contactParams, configPair.validCollidingNormals),
          "A pair of a reporting assembly reports iff it has non-potential terms.");
      response.ResizeNoInit(numContacts, assemObj, assemRes, assemDRes);
      auto const jacs = (pair.jacRange.size() > 0)
          ? Span{&allJacs[pair.jacRange.Min()], pair.jacRange.size()}
          : Span<ContactJac const*>{};
      ColumnVectorView<real> const linkRes = assemRes
          ? ColumnVectorView<real>(
                linkResiduals.data() + pairWork.linkResOffset, RigidSize::kDAll * isize(jacs))
          : ColumnVectorView<real>{};
      ColumnVectorView<real> const nonPotentialLinkRes = reportsNonPotential
          ? ColumnVectorView<real>(
                nonPotentialLinkResiduals.data() + pairWork.linkResOffset,
                RigidSize::kDAll * isize(jacs))
          : ColumnVectorView<real>{};
      bool const storeForces = assemRes && pair.retainForces;
      Span<Real3> const retainedForces =
          storeForces ? MakeSpan(pair.collision->collisionResult.forcePerUnitArea) : Span<Real3>{};
      if (useContactSums && ecs::Has<TagRigidActor>(reg, entity0)) {
        // Between rigid actors, only sums of the per-point response are needed. Async contact never
        // reaches here; see the TagRigidActor assert in AssembleAsyncSkinnedContact.
        MOCHI_ASSERT_VERBOSE(isSync, "Rigid contact sums require sync contact.");
        Vec4r const comBLocal = (assemRes || assemDRes || reportsNonPotential)
            ? ecs::Get<CRigidBodyInertia const>(reg, entity1).GetCenterOfMassLocal()
            : Vec4r{};
        std::optional<RigidContactSums> nonPotentialSums;
        if (reportsNonPotential) {
          nonPotentialSums.emplace();
        }
        RigidContactSums const sums = ComputeRigidContactSums<kGradTarget>(
            pairWork.pointRange,
            query,
            contactParams,
            configPair,
            dtStage,
            weights,
            comBLocal,
            assemObj,
            assemRes,
            assemDRes,
            storeForces ? MakeSpan(response.force) : Span<Real3>{},
            nonPotentialSums ? &*nonPotentialSums : nullptr,
            taskTrustMargin);
        AssembleSyncRigidContactSums<kGradTarget>(
            reg,
            entity0,
            entity1,
            sums,
            nonPotentialSums ? &*nonPotentialSums : nullptr,
            jacs,
            &taskLocalAlloc,
            taskObj,
            taskRes,
            linkRes,
            taskDRes,
            taskNonPotentialObj,
            taskNonPotentialRes,
            nonPotentialLinkRes);
      } else if (useContactSums) {
        // A skinned actor against a rigid or static collider: sums over the bone slices and, for
        // sync contact, the rigid-collider slice about the collider's center of mass.
        MOCHI_ASSERT_VERBOSE(
            kGradTarget == GradTarget::Current,
            "Only contact between rigid actors supports differentiability.");
        std::optional<Vec4r> rigidColliderOrigin;
        if (isSync) {
          rigidColliderOrigin = (assemRes || assemDRes || reportsNonPotential)
              ? ecs::Get<CRigidBodyInertia const>(reg, entity1).GetCenterOfMassLocal()
              : Vec4r{};
        }
        DynamicArray<VMatrix3x3r> boneRotations(&taskLocalAlloc);
        SkinnedContactSlices const slices =
            GetSkinnedContactSlices(reg, entity0, query, rigidColliderOrigin, boneRotations);
        // Allocated before the sums of the response, in FILO order.
        std::optional<SkinnedContactSums> nonPotentialSums;
        if (reportsNonPotential) {
          nonPotentialSums.emplace(
              slices.NumSlices(), /*assemForce*/ true, /*assemDForce*/ false, &taskLocalAlloc);
        }
        SkinnedContactSums const sums = ComputeSkinnedContactSums(
            pairWork.pointRange,
            query,
            contactParams,
            configPair,
            dtStage,
            weights,
            slices,
            assemObj,
            assemRes,
            assemDRes,
            &taskLocalAlloc,
            storeForces ? MakeSpan(response.force) : Span<Real3>{},
            nonPotentialSums ? &*nonPotentialSums : nullptr,
            taskTrustMargin);
        AssembleSkinnedContactSums(
            sums,
            jacs,
            slices.rigidColliderOrigin.has_value(),
            query.jacColliderFromWorld[0],
            &taskLocalAlloc,
            taskObj,
            taskRes,
            linkRes,
            taskDRes);
        if (nonPotentialSums) {
          AssembleSkinnedContactSums(
              *nonPotentialSums,
              jacs,
              slices.rigidColliderOrigin.has_value(),
              query.jacColliderFromWorld[0],
              &taskLocalAlloc,
              taskNonPotentialObj,
              taskNonPotentialRes,
              nonPotentialLinkRes,
              AnyMatrixView<real>{});
        }
      } else {
        MOCHI_ASSERT_VERBOSE(
            kGradTarget == GradTarget::Current,
            "Only contact between rigid actors supports differentiability.");
        if (reportsNonPotential) {
          nonPotential.ResizeNoInit(numContacts, true, true, false);
        }
        ComputeCollisionResponseRange<kGradTarget>(
            pairWork.pointRange,
            query,
            contactParams,
            configPair,
            dtStage,
            assemObj,
            assemRes,
            assemDRes,
            /*assemDForceAnchor*/ false,
            response,
            reportsNonPotential ? &nonPotential : nullptr,
            taskTrustMargin);
        auto const assembleResponse = [&](CollisionResponseResult const& anyResponse,
                                          double* obj,
                                          ColumnVectorView<real> res,
                                          ColumnVectorView<real> anyLinkRes,
                                          AnyMatrixView<real> dres) {
          if (pair.UsesLinearElementMap()) {
            linear_contact_skin::AssembleContactResponseRange(
                query,
                *pair.linearElementMap,
                ecs::Get<CFemSurfaceDiscretization const>(reg, entity0),
                ecs::Get<CRootTransform const>(reg, entity0),
                weights,
                ecs::Get<CDofOffset const>(reg, entity0).dofsOffset,
                pairWork.pointRange,
                anyResponse,
                jacs,
                &taskLocalAlloc,
                {.outObj = obj,
                 .outRes = res,
                 .outDRes = dres,
                 .params = {
                     .assemObj = obj != nullptr,
                     .assemRes = !res.empty(),
                     .assemDRes = GetNumValues(dres) > 0,
                     .psdDRes = psdDRes}});
          }
          // Mapped pairs hold only collider Jacobians here, none for async, and their energy is
          // assembled above.
          if (!pair.UsesLinearElementMap() || !jacs.empty()) {
            AssembleCollisionResponseRange(
                pairWork.pointRange,
                query,
                anyResponse,
                weights,
                jacs,
                &taskLocalAlloc,
                pair.UsesLinearElementMap() ? nullptr : obj,
                res,
                anyLinkRes,
                dres);
          }
        };
        assembleResponse(response, taskObj, taskRes, linkRes, taskDRes);
        if (reportsNonPotential) {
          assembleResponse(
              nonPotential,
              taskNonPotentialObj,
              taskNonPotentialRes,
              nonPotentialLinkRes,
              AnyMatrixView<real>{});
        }
      }

      if (storeForces) {
        std::copy(
            response.force.begin() + pairWork.pointRange.Min(),
            response.force.begin() + pairWork.pointRange.Max() + 1,
            retainedForces.begin() + pairWork.pointRange.Min());
      }
    }
  };

  ParallelForN("AssemblePairs", isize(taskWork), 1, doTask);

  {
    MOCHI_PROFILE_SCOPE_N("Accumulate");
    for (int i = 1; i < isize(taskWork); ++i) {
      if (assemObj) {
        *outObj += taskWork[i].objective;
      }
      if (outTrustMargin) {
        *outTrustMargin = Min(*outTrustMargin, taskWork[i].trustMargin);
      }
      if (!outRes.empty()) {
        outRes += taskWork[i].resValues;
      }
      if (assemDRes) {
        AsView(GetValues(outDRes)) += taskWork[i].dresValues;
      }
      if (nonPotentialObj) {
        *nonPotentialObj += taskWork[i].nonPotentialObjective;
      }
      if (!taskWork[i].nonPotentialResValues.empty()) {
        nonPotentialRes += taskWork[i].nonPotentialResValues;
      }
    }
  }

  // Gather the link residuals into the link-space residuals of their articulations, in a fixed
  // order. Each is zeroed on its first gathered link residual, since it is inactive until then.
  // Likewise for the non-potential link residuals of the pairs that report non-potential terms.
  auto const gatherLinkResiduals = [&](ColumnVectorView<real const> allLinkRes, bool nonPotential) {
    for (auto const& task : taskWork) {
      for (auto const& pairWork : task.pairWork) {
        auto const& pair = *pairWork.contactPair;
        Span<ContactJac const*> const jacs{
            allJacs.data() + pair.jacRange.Min(), pair.jacRange.size()};
        if ((nonPotential && !pair.reportsNonPotential) ||
            std::none_of(
                jacs.begin(), jacs.end(), [](auto const* jac) { return HasLinkResidual(*jac); })) {
          continue;
        }
        int const numColliding = pair.numCollidingJacs;
        int const numCollider = isize(jacs) - numColliding;
        real const* const linkRes = allLinkRes.data() + pairWork.linkResOffset;
        AddLinkResiduals(
            jacs.subspan(0, numColliding),
            ColumnVectorView<real const>(linkRes, RigidSize::kDAll * numColliding),
            pair.collidingLinkResidual,
            nonPotential);
        AddLinkResiduals(
            jacs.subspan(numColliding),
            ColumnVectorView<real const>(
                linkRes + RigidSize::kDAll * numColliding, RigidSize::kDAll * numCollider),
            pair.colliderLinkResidual,
            nonPotential);
      }
    }
  };
  if (assemRes) {
    gatherLinkResiduals(AsConstView(linkResiduals), /*nonPotential*/ false);
  }
  if (anyReportsNonPotential) {
    gatherLinkResiduals(AsConstView(nonPotentialLinkResiduals), /*nonPotential*/ true);
  }
}

template <GradTarget kGradTarget>
static void AssembleAllSyncContactPairs(
    ecs::Registry const& reg,
    ecs::PartialRegistry<
        CActiveCollisions</*kIsSync*/ true, TimeStep::Current>,
        CArticulatedSyncContactLinkResidual> regOut,
    Span<ecs::Entity const> actors,
    Allocator* filoAllocator,
    double* outObj,
    real* outTrustMargin, // See AssembleContactPairRanges
    bool assemRes,
    ColumnVectorView<real> outRes, // Empty if no slice assembles into it
    AnyMatrixView<real> outDRes,
    bool psdDRes,
    bool useFittedHessian,
    InteractionSnle* outNonPotentialSnle, // See AssembleContactPairRanges
    int nonPotentialResSize) {
  MOCHI_PROFILE_SCOPE();
  bool const needsJacs = assemRes || GetNumValues(outDRes) > 0;

  // FILO-backed arrays must reserve their full capacities before they begin filling. The number of
  // contact Jacobians is an upper bound on the active ones, which the pairs that report
  // non-potential terms need too.
  int numContactPairs = 0;
  int numJacs = 0;
  for (ecs::Entity const entity : actors) {
    if (auto const* activeCollisions =
            regOut.try_get<CActiveCollisions</*kIsSync*/ true, TimeStep::Current>>(entity)) {
      numContactPairs += isize(*activeCollisions);
      if (needsJacs || outNonPotentialSnle) {
        auto const& collidingJacs = ecs::Get<CCollJacs<CollRole::Colliding> const>(reg, entity);
        for (auto const& collision : *activeCollisions) {
          auto const& colliderJacs =
              ecs::Get<CCollJacs<CollRole::Collider> const>(reg, collision.colliderEntity);
          numJacs += isize(collidingJacs[collision.collidingJacId].GetJacs());
          numJacs += isize(colliderJacs[collision.colliderJacId].GetJacs());
        }
      }
    }
  }
  if (numContactPairs == 0) {
    return;
  }

  DynamicArray<ContactJac const*> allJacs(filoAllocator);
  DynamicArray<ContactAssemblyPair> allPairs(filoAllocator);
  if (needsJacs || outNonPotentialSnle) {
    allJacs.reserve(numJacs);
  }
  allPairs.reserve(numContactPairs);
  for (ecs::Entity const entity0 : actors) {
    if (auto* activeCollisions =
            regOut.try_get<CActiveCollisions</*kIsSync*/ true, TimeStep::Current>>(entity0)) {
      auto const* linearElementMap = ecs::TryGet<CLinearContactSkinElementMap const>(reg, entity0);
      auto const& collidingJacs = ecs::Get<CCollJacs<CollRole::Colliding> const>(reg, entity0);
      auto* const collidingLinkResidual = (assemRes || outNonPotentialSnle)
          ? TryGetSyncContactLinkResidual(reg, regOut, entity0)
          : nullptr;
      bool const collidingRetainsForces =
          assemRes && ecs::Has<TagQueryActiveContacts>(reg, entity0);
      for (auto& collision : *activeCollisions) {
        // Empty collisions get no work; see AssembleAsyncSkinnedContact.
        if (collision.collisionResult.Empty()) {
          continue;
        }
        int const firstJac = isize(allJacs);
        int numCollidingJacs = 0;
        ecs::Entity const entity1 = collision.colliderEntity;
        auto const& collidingJacData = collidingJacs[collision.collidingJacId];
        bool const reportsNonPotential =
            outNonPotentialSnle && PairHasNonPotentialTerms(reg, entity0, entity1);
        if (needsJacs || reportsNonPotential) {
          // Mapped contact retains only collider-side Jacobians. Unmapped fallback pairs preserve
          // colliding before collider ordering.
          if (!linearElementMap) {
            collidingJacData.GetActiveJacs(allJacs);
          }
          numCollidingJacs = isize(allJacs) - firstJac;
          auto const& colliderJacs = ecs::Get<CCollJacs<CollRole::Collider> const>(reg, entity1);
          colliderJacs[collision.colliderJacId].GetActiveJacs(allJacs);
        }
        allPairs.push_back({
            .collidingEntity = entity0,
            .collision = &collision,
            .jacRange = {firstJac, isize(allJacs)},
            .numCollidingJacs = numCollidingJacs,
            .linearElementMap = linearElementMap,
            .collidingLinkResidual = collidingLinkResidual,
            .colliderLinkResidual = (assemRes || reportsNonPotential)
                ? TryGetSyncContactLinkResidual(reg, regOut, entity1)
                : nullptr,
            .retainForces = collidingRetainsForces ||
                (assemRes && ecs::Has<TagQueryActiveContacts>(reg, entity1)),
            .reportsNonPotential = reportsNonPotential,
            .useContactSums = collidingJacData.useContactSums,
        });
      }
    }
  }

  AssembleContactPairRanges<kGradTarget>(
      reg,
      /*isSync*/ true,
      MakeSpan(allPairs),
      MakeSpan(allJacs),
      filoAllocator,
      outObj,
      outTrustMargin,
      assemRes,
      outRes,
      outDRes,
      psdDRes,
      useFittedHessian,
      outNonPotentialSnle,
      nonPotentialResSize);
}

template <bool kIsSync>
static bool ActorsHaveContact(ecs::Registry const& reg, Span<ecs::Entity const> actors) {
  MOCHI_PROFILE_SCOPE();
  for (auto e : actors) {
    if (auto const* activeCollisions =
            ecs::TryGet<CActiveCollisions<kIsSync, TimeStep::Current> const>(reg, e)) {
      for (auto const& col : *activeCollisions) {
        if (!col.collisionResult.Empty()) {
          return true;
        }
      }
    }
  }
  return false;
}

// Whether some contact Jacobian slice of 'actors' may assemble into the solver-space residual,
// i.e., some actor is neither an articulated link nor a non-blended articulated actor (whose slices
// all have link residuals). A blended actor may have soft slices.
static bool NeedResidual(ecs::Registry const& reg, Span<ecs::Entity const> actors) {
  return std::any_of(actors.begin(), actors.end(), [&](ecs::Entity e) {
    return !ecs::HasAny<TagArticulatedLinkActor, TagArticulatedActor>(reg, e) ||
        ecs::Has<TagBlendedActor>(reg, e);
  });
}

// Returns a contact dresidual of 'actors' with blocks of blockSize (1, 3 or 4) DoFs, whose sparsity
// holds the DoFs that their contacts couple, and uninitialized values.
// TODO: Explore reusing the storage of the contact dresiduals across assemblies, e.g. with an
// island-level memory pool for all of the island's interaction matrices.
template <bool kIsSync>
[[nodiscard]] static AnyMatrix<real>
MakeContactDResidual(int blockSize, ecs::Registry const& reg, Span<ecs::Entity const> actors) {
  if (blockSize == 3) {
    return BlockSparseMatrix<real, 3>::NoInit(MakeContactGraph<3, kIsSync>(reg, actors));
  }
  if (blockSize == 4) {
    return BlockSparseMatrix<real, 4>::NoInit(MakeContactGraph<4, kIsSync>(reg, actors));
  }
  MOCHI_ASSERT_VERBOSE(blockSize == 1, "Unsupported contact block size.");
  return SparseMatrix<real>::NoInit(MakeContactGraph<1, kIsSync>(reg, actors));
}

void mochi::AssembleIslandSyncContact(
    AssemblyParams const& params,
    int blockSize,
    ecs::Registry& reg,
    CIslandDofInfo const& islandDofInfo,
    CIslandDescendants const& descendants,
    CIslandContactSnle& outContactSnle) {
  MOCHI_PROFILE_SCOPE();

  // If this is an input grad target, all we need to do is resize the residual to 0
  auto const gradTarget = params.gradTarget;
  if (IsInputGradTarget(gradTarget)) {
    MOCHI_ASSERT_VERBOSE(
        !params.assemObj && params.assemRes && !params.assemDRes, "Invalid request");
    outContactSnle.residuals.resize(1);
    outContactSnle.residuals[0].second.Resize(0);
    return;
  }

  auto const& actors = descendants.actors;
  if (!ActorsHaveContact</*kIsSync*/ true>(reg, actors)) {
    outContactSnle.useInSolver = false;
    return;
  }

  outContactSnle.dresiduals.resize(1);
  auto& outContactDResidual = outContactSnle.dresiduals[0].matrix;

  ColumnVectorView<real> outContactResidual; // Empty if not assembled or no actor assembles into it
  if (params.assemRes) {
    if (NeedResidual(reg, actors)) {
      // TODO: A sparse vector would be more efficient.
      outContactSnle.residuals.resize(1);
      outContactSnle.residuals[0].second.Resize(islandDofInfo.dofsSize);
      outContactResidual.Reset(outContactSnle.residuals[0].second);
    } else {
      outContactSnle.residuals.clear();
    }
  }

  if (params.assemDRes) {
    // Build a dresidual matrix based on the DOFs that are actually affected by contact
    MOCHI_PROFILE_SCOPE_N("Make Contact Matrix");
    outContactDResidual = MakeContactDResidual</*kIsSync*/ true>(blockSize, reg, actors);
    MOCHI_ASSERT_VERBOSE(
        GetNumValues(outContactDResidual) > 0,
        "If there was no sync contact in the island, then we shouldn't have gotten this far.");
  }

  outContactSnle.SetZero(params);
  outContactSnle.useInSolver = true;

  // Allocator for temporary memory throughout the assembly process.
  // Uses stack memory first, but can fall back on heap memory if needed.
  MOCHI_FILO_STACK_ALLOCATOR(filoAllocator, 128 * 1024);

  // Dispatch to the appropriate templatized assembly based on GradTarget.
  MOCHI_ASSERT_VERBOSE(
      params.gradTarget == GradTarget::Current || params.gradTarget == GradTarget::Previous,
      "Unsupported gradient target");
  MOCHI_ASSERT(
      params.gradTarget == GradTarget::Current || !params.assemDRes,
      "The contact DResidual only supports GradTarget::Current.");
  auto assembleAllSyncContactPairsFn = params.gradTarget == GradTarget::Previous
      ? AssembleAllSyncContactPairs<GradTarget::Previous>
      : AssembleAllSyncContactPairs<GradTarget::Current>;
  bool const reportsNonPotential =
      ReportsContactNonPotentialTerms(params, reg.ctx<CSimulationParams const>());
  assembleAllSyncContactPairsFn(
      reg,
      reg,
      actors,
      &filoAllocator,
      params.assemObj ? &outContactSnle.objective : nullptr,
      ReportsContactTrustMargin(params) ? &outContactSnle.trustMargin : nullptr,
      params.assemRes,
      outContactResidual,
      params.assemDRes ? AsView(outContactDResidual) : AnyMatrixView<real>{},
      params.psdDRes,
      params.fittedSaturationHessian.contactFriction,
      reportsNonPotential ? &outContactSnle : nullptr,
      (reportsNonPotential && NeedResidual(reg, actors)) ? islandDofInfo.dofsSize : 0);
}

// Returns the island-sized contact residual, empty if not assembled or if no slice may assemble
// into it, rather than into a link-space residual.
static ColumnVectorView<real> SetUpAsyncSkinnedContactSnle(
    AssemblyParams const& params,
    int blockSize,
    ecs::Registry const& reg,
    ecs::Entity e,
    CIslandMemberInfo const& islandMember,
    CSkinnedContactSnle& outContactSnle) {
  outContactSnle.dresiduals.resize(1);
  auto& outContactDResidual = outContactSnle.dresiduals[0].matrix;

  ColumnVectorView<real> outContactResidual;
  if (params.assemRes) {
    if (NeedResidual(reg, MakeSingletonConstSpan(e))) {
      // TODO: Skinned contact should assemble directly into this entity's reduced CActorSnle, or
      // to another residual/dresidual of the same size. For now, it produces an
      // interactionResidual and interactionMatrix for the island's SNLE problem, so they need to
      // be the size of the island.
      auto const& islandDofInfo = ecs::Get<CIslandDofInfo const>(reg, islandMember.island);
      outContactSnle.residuals.resize(1);
      outContactSnle.residuals[0].second.Resize(islandDofInfo.dofsSize);
      outContactResidual.Reset(AsView(outContactSnle.residuals[0].second));
    } else {
      outContactSnle.residuals.clear();
    }
  }

  if (params.assemDRes) {
    // Compute sparsity based on the DOFs that are actually affected by explicit contact.
    outContactDResidual =
        MakeContactDResidual</*kIsSync*/ false>(blockSize, reg, MakeSingletonConstSpan(e));
    MOCHI_ASSERT_VERBOSE(
        GetNumValues(outContactDResidual) > 0,
        "If there was no async contact with this actor, then we shouldn't have gotten this far.");
  }

  outContactSnle.SetZero(params);
  return outContactResidual;
}

void mochi::AssembleAsyncSkinnedContact(
    AssemblyParams const& params,
    int blockSize,
    ecs::RequiredTag<TagSkinnedContact>,
    ecs::OptionalTag<TagQueryActiveContacts> queryActiveContacts,
    ecs::Registry const& reg,
    ecs::Entity e,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& activeCollisions,
    CIslandMemberInfo const& islandMember,
    CTimeIntegratorState const& intState,
    CCollJacs<CollRole::Colliding> const& collJacs,
    CLinearContactSkinElementMap const* linearElementMap,
    CSkinnedContactSnle& outContactSnle,
    CArticulatedAsyncContactLinkResidual* outLinkResidual) {
  MOCHI_PROFILE_SCOPE();

  MOCHI_ASSERT_VERBOSE(params.gradTarget == GradTarget::Current, "Unexpected grad target");
  // TagSkinnedContact is only on articulated skins and on nested-soft, blended, and contact-skinned
  // deformable actors.
  MOCHI_ASSERT_VERBOSE(
      !ecs::Has<TagRigidActor>(reg, e), "Rigid actors have no async skinned contact.");

  // Mapped contact reaches the DoFs through the linear element map rather than through colliding
  // Jacobians, so all of its collisions have solver DoFs.
  auto const hasSolverDoFs = [&](ActiveCollision const& collision) {
    return linearElementMap || collJacs[collision.collidingJacId].HasSolverDoFs();
  };

  // Skip if there are no contacts at all
  bool hasContact = false;
  bool hasContactWithDofs = false;
  bool hasContactWithoutDofs = false;
  for (auto const& coll : activeCollisions) {
    if (!coll.collisionResult.Empty()) {
      hasContact = true;
      bool const withDofs = hasSolverDoFs(coll);
      hasContactWithDofs |= withDofs;
      hasContactWithoutDofs |= !withDofs;
    }
  }
  outContactSnle.useInSolver = hasContactWithDofs;
  bool const needForces = params.assemRes && queryActiveContacts;
  if (!hasContact || (!hasContactWithDofs && !needForces)) {
    return;
  }

  // Set up the output SNLE if needed
  ColumnVectorView<real> outContactResidual; // Empty if not assembled or no slice assembles into it
  if (hasContactWithDofs) {
    outContactResidual.Reset(
        SetUpAsyncSkinnedContactSnle(params, blockSize, reg, e, islandMember, outContactSnle));
  }

  MOCHI_FILO_STACK_ALLOCATOR(filoAllocator, 64 * 1024);
  // Collisions without solver DoFs are evaluated only for contact-query forces.
  CollisionResponseResult forceOnlyResponse(&filoAllocator);
  ContactEvalConfig forceOnlyConfig;
  if (needForces && hasContactWithoutDofs) {
    forceOnlyResponse.Reserve(activeCollisions, false, true, false);
    forceOnlyConfig = MakeContactEvalConfigForColliding(
        simParams.value, reg, e, params.psdDRes, params.fittedSaturationHessian.contactFriction);
  }
  // FILO-backed arrays must reserve their full capacities before they begin filling. The number of
  // contact Jacobians is an upper bound on the active ones, which the pairs that report
  // non-potential terms need too.
  bool const reportsNonPotential = ReportsContactNonPotentialTerms(params, simParams.value);
  bool const needsJacs = params.assemRes || params.assemDRes;
  DynamicArray<ContactJac const*> allJacs(&filoAllocator);
  DynamicArray<ContactAssemblyPair> allPairs(&filoAllocator);
  if (needsJacs || reportsNonPotential) {
    int numJacs = 0;
    for (auto const& collision : activeCollisions) {
      numJacs += isize(collJacs[collision.collidingJacId].GetJacs());
    }
    allJacs.reserve(numJacs);
  }
  allPairs.reserve(activeCollisions.size());

  for (auto& collision : activeCollisions) {
    // An empty collision holds no forces to reset: CActiveCollisions::SetUp clears every result
    // each pass, and ContactDetectionResult::CheckSizes keeps forcePerUnitArea sized to the
    // contacts.
    if (collision.collisionResult.Empty()) {
      continue;
    }
    auto const& jacData = collJacs[collision.collidingJacId];
    if (!hasSolverDoFs(collision)) {
      if (needForces) {
        auto& query = collision.collisionResult;
        forceOnlyResponse.ResizeNoInit(isize(query.sampleIndices), false, true, false);
        ContactParams const pairParams = GetContactPairParams(reg, e, collision.colliderEntity);
        ComputeCollisionResponse<GradTarget::Current>(
            query,
            pairParams,
            MakeContactEvalConfigForCollider(
                forceOnlyConfig, reg, collision.colliderEntity, pairParams),
            intState.dtStage,
            false,
            true,
            false,
            /*assemDForceAnchor*/ false,
            forceOnlyResponse);
        query.forcePerUnitArea = forceOnlyResponse.force;
      }
      continue;
    }

    bool const pairReportsNonPotential =
        reportsNonPotential && PairHasNonPotentialTerms(reg, e, collision.colliderEntity);
    int const firstJac = isize(allJacs);
    if ((needsJacs || pairReportsNonPotential) && !linearElementMap) {
      jacData.GetActiveJacs(allJacs);
    }
    allPairs.push_back({
        .collidingEntity = e,
        .collision = &collision,
        .jacRange = {firstJac, isize(allJacs)},
        .numCollidingJacs = isize(allJacs) - firstJac,
        .linearElementMap = linearElementMap,
        // Async pairs have no collider Jacobians, so colliderLinkResidual is never used.
        .collidingLinkResidual = outLinkResidual,
        .retainForces = static_cast<bool>(queryActiveContacts),
        .reportsNonPotential = pairReportsNonPotential,
        .useContactSums = jacData.useContactSums,
    });
  }

  if (!hasContactWithDofs) {
    return;
  }

  auto& outContactDResidual = outContactSnle.dresiduals[0].matrix;
  AssembleContactPairRanges<GradTarget::Current>(
      reg,
      /*isSync*/ false,
      MakeSpan(allPairs),
      MakeSpan(allJacs),
      &filoAllocator,
      params.assemObj ? &outContactSnle.objective : nullptr,
      ReportsContactTrustMargin(params) ? &outContactSnle.trustMargin : nullptr,
      params.assemRes,
      outContactResidual,
      params.assemDRes ? AsView(outContactDResidual) : AnyMatrixView<real>{},
      params.psdDRes,
      params.fittedSaturationHessian.contactFriction,
      reportsNonPotential ? &outContactSnle : nullptr,
      (reportsNonPotential && NeedResidual(reg, MakeSingletonConstSpan(e)))
          ? ecs::Get<CIslandDofInfo const>(reg, islandMember.island).dofsSize
          : 0);
}

Aabb mochi::ExpandConservativeBoundsWithContactPadding(
    Aabb bounds,
    ecs::PartialRegistry<CContactParams const, CConservativeStepBoundsPadding const> reg,
    ecs::Entity e) {
  auto const* contactParams = reg.try_get<CContactParams const>(e);

  // Point-cloud collider radii are already included in the actors' local bounding volumes.
  // Bounds overlap if their distance is at most the sum of their paddings. Padding each actor by
  // the max of its collider and colliding paddings covers the threshold in both pair directions,
  // e.g., max(colliderA, collidingA) + max(colliderB, collidingB) >= colliderA + collidingB.
  // Eroding the bounds can cull pairs in contact.
  if (contactParams) {
    real const colliderPadding = GetColliderPadding(*contactParams);
    real const collidingPadding = contactParams->collidingPenaltyThresholdPadding;
    bounds = ExpandShape(bounds, Max(0_r, colliderPadding, collidingPadding));
  }

  if (auto const* padding = reg.try_get<CConservativeStepBoundsPadding const>(e)) {
    bounds = ExpandShape(bounds, padding->distance);
  }

  return bounds;
}

void mochi::CheckConservativeStepBounds(ecs::Registry const& reg, ecs::Entity e) {
  MOCHI_PROFILE_SCOPE();

  // This function only logs warnings.
  if (!IsLogChannelEnabled(mochi::LogChannel::Warning)) {
    return;
  }

  if (ecs::Has<TagIsland>(reg, e)) {
    auto const& descendants = ecs::Get<CIslandDescendants const>(reg, e).actors;
    for (ecs::Entity child : descendants) {
      CheckConservativeStepBounds(reg, child);
    }
    return;
  }

  auto const* csb = ecs::TryGet<CConservativeStepBounds const>(reg, e);
  if (csb) {
    // Any actor with CConservativeStepBounds should also have these:
    auto const& root = ecs::Get<CRootTransform const>(reg, e);
    auto const& bounds = ecs::Get<CBoundingVolume const>(reg, e);

    // Compute the current world bounds
    Aabb worldAabb = GetAabb(TransformShape(root.GetWorldFromLocal(), bounds.localShape));
    worldAabb = ExpandConservativeBoundsWithContactPadding(worldAabb, reg, e);

    bool inBounds = AllTrue<3>(
        (worldAabb.VGetMin() >= csb->worldAabb.VGetMin()) &
        (worldAabb.VGetMax() <= csb->worldAabb.VGetMax()));

    if (!inBounds) {
      [[maybe_unused]] real maxErrorDistance = HMax<3>(
          Max(csb->worldAabb.VGetMin() - worldAabb.VGetMin(),
              worldAabb.VGetMax() - csb->worldAabb.VGetMax()));

      [[maybe_unused]] auto const* actorInfo = ecs::TryGet<CActorInfo const>(reg, e);

      // TODO: Use MOCHI_LOG_WARNING here so that it causes unit tests to fail.
      //       It isn't a critical failure yet because all our current samples and demos force
      //       actors into the same compound, and thus the same island. That island will not be
      //       dynamically split even if CConservativeStepBounds was wrong.
      MOCHI_LOG(
          "[WARNING] Actor %u (\"%s\") has moved outside of the expected CConservativeStepBounds by a "
          "distance of %g. Island culling may be incorrect.",
          e,
          actorInfo ? actorInfo->name.c_str() : " no name",
          maxErrorDistance);
    }
  }
}

void mochi::LogSdfColliderDiagnostics(SdfCollider const& collider, std::string const& actorName) {
  auto const* gridSdf = dynamic_cast<GridSdf const*>(collider.shape.get());
  if (!gridSdf) {
    return;
  }
  auto const& res = gridSdf->GetCellResolution();
  if (Min(res) < 6) {
    MOCHI_LOG_WARNING(
        "Actor '%s': SDF grid has very low resolution (%d x %d x %d cells).\n"
        "  This may cause inaccurate collision detection.\n"
        "  - For simple shapes like boxes or spheres, consider using ColliderType::Box or ColliderType::Sphere instead.\n"
        "  - For complex shapes, consider increasing the SDF grid resolution (see GridSdfParams documentation for details).",
        actorName.c_str(),
        res[0],
        res[1],
        res[2]);
  }
  if (!gridSdf->IsMeshClosed()) {
    MOCHI_LOG_WARNING(
        "Actor '%s': The collider mesh is not topologically closed (not a closed surface).\n"
        "  The SDF sign may be incorrect, causing unreliable collision detection near the open boundaries.",
        actorName.c_str());
  }
}

void mochi::LogMeshColliderDiagnostics(MeshCollider const& collider, std::string const& actorName) {
  if (!collider.IsMeshClosed()) {
    MOCHI_LOG_WARNING(
        "Actor '%s': The collider mesh is not topologically closed (not a closed surface).\n"
        "  Collision detection may be unreliable near the open boundaries.",
        actorName.c_str());
  }
}

void mochi::WaitForPendingSdfCollider(
    mochi::CActorInfo const& actorInfo,
    mochi::CSdfColliderPending& pendingComp,
    mochi::CSdfCollider& finalComp) {
  pendingComp.gridSdfShape->GetGridSdfSemaphore().Wait();
  finalComp.shape = pendingComp.gridSdfShape->GetGridSdf();
  LogSdfColliderDiagnostics(finalComp, actorInfo.name);
}

// Global context component used in this cpp file to reduce re-allocation of temporary data storage.
namespace {
struct CTempPotentialColliderData {
  std::vector<ecs::Entity> staticColliders;
  std::vector<Aabb> staticBounds;
  std::vector<ecs::Entity> dynamicEntities;
  std::vector<Aabb> dynamicBounds;
  std::vector<uint8_t> dynamicHasCollider;
  DynamicArray<uint8_t> dynamicIsAwake;
  DynamicArray<std::pair<real, int>> dynamicSweepOrder; // (lower bound, index in dynamicBounds)
  DynamicArray<int> awakeSweepIndices; // Positions of awake actors in dynamicSweepOrder
  DynamicArray<int> sleepingSweepIndices; // Positions of sleeping actors in dynamicSweepOrder
  DynamicArray<ecs::Entity> wokenActors;
};
} // namespace

void mochi::AdvanceFrictionAnchorOffsets(
    ContactAssemblyReg reg,
    ecs::Entity e,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CConvergenceStatus const* convergence,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& asyncCollisions,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current>& syncCollisions) {
  if (convergence && convergence->stepStatus == ConvergenceStatus::Diverged) {
    return;
  }
  // The advance evaluates no Hessian. Its back-propagation (AccumulateAnchorAdvanceAdjoints) uses
  // the same configuration.
  ContactEvalConfig const config = MakeContactEvalConfigForColliding(
      simParams.value, reg, e, /*psdDRes*/ false, /*useFittedHessian*/ false);
  std::array<Span<ActiveCollision>, 2> const allCollisions{
      MakeSpan(asyncCollisions), MakeSpan(syncCollisions)};
  for (auto const collisions : allCollisions) {
    for (auto& collision : collisions) {
      // Only the contacts that use elasto-plastic friction have anchor offsets.
      if (!collision.collisionResult.anchorOffset.empty()) {
        ContactParams const pairParams = GetContactPairParams(reg, e, collision.colliderEntity);
        AdvanceAnchorOffsets(
            collision.collisionResult,
            pairParams,
            MakeContactEvalConfigForCollider(config, reg, collision.colliderEntity, pairParams));
      }
    }
  }
}

namespace mochi::contact {
void InitializeOnce(ecs::Registry& reg) {
  ecs::RegisterComponent<CActiveCollisions</*kIsSync*/ false, TimeStep::Current>>(reg);
  ecs::RegisterComponent<CActiveCollisions</*kIsSync*/ false, TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CActiveCollisions</*kIsSync*/ true, TimeStep::Current>>(reg);
  ecs::RegisterComponent<CActiveCollisions</*kIsSync*/ true, TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CBoxCollider>(reg);
  ecs::RegisterComponent<CColliderInfo>(reg);
  ecs::RegisterComponent<CColliderWorldBounds>(reg);
  ecs::RegisterComponent<CCollidingGeometry>(reg);
  ecs::RegisterComponent<CCollJacs<CollRole::Collider>>(reg);
  ecs::RegisterComponent<CCollJacs<CollRole::Colliding>>(reg);
  ecs::RegisterComponent<CContactPairParamsOverrideTable>(reg);
  ecs::RegisterComponent<CContactPartitions>(reg);
  ecs::RegisterComponent<CContactQuadratureWeights>(reg);
  ecs::RegisterComponent<CContactSamples<TimeStep::Current>>(reg);
  ecs::RegisterComponent<CContactSamples<TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CFrictionAnchors<AnchorSet::Active>>(reg);
  ecs::RegisterComponent<CFrictionAnchors<AnchorSet::Pending>>(reg);
  ecs::RegisterComponent<CFrictionAnchorIndex<AnchorSet::Active>>(reg);
  ecs::RegisterComponent<CFrictionAnchorIndex<AnchorSet::Pending>>(reg);
  ecs::RegisterComponent<CFrictionAnchorClearRequest>(reg);
  ecs::RegisterComponent<CContactSkinningData>(reg);
  ecs::RegisterComponent<CLinearContactSkinElementMap>(reg);
  ecs::RegisterComponent<CDeformedContactSkinNodes>(reg);
  ecs::RegisterComponent<CContactCorrespondence</*kIsSync*/ false>>(reg);
  ecs::RegisterComponent<CContactCorrespondence</*kIsSync*/ true>>(reg);
  ecs::RegisterComponent<CMeshCollider>(reg);
  ecs::RegisterComponent<CPlaneCollider>(reg);
  ecs::RegisterComponent<CDeformableAsyncContactResponses>(reg);
  ecs::RegisterComponent<CConservativePotentialColliders</*kIsSync*/ false>>(reg);
  ecs::RegisterComponent<CConservativePotentialColliders</*kIsSync*/ true>>(reg);
  ecs::RegisterComponent<CConservativeStepBoundsPadding>(reg);
  ecs::RegisterComponent<CPotentialColliders</*kIsSync*/ false>>(reg);
  ecs::RegisterComponent<CPotentialColliders</*kIsSync*/ true>>(reg);
  ecs::RegisterComponent<CSdfCollider>(reg);
  ecs::RegisterComponent<CSdfColliderPending>(reg);
  ecs::RegisterComponent<CSdfMapping<TimeStep::Current>>(reg);
  ecs::RegisterComponent<CSdfMapping<TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CContactSampleBonePoints>(reg);
  ecs::RegisterComponent<CSphereCollider>(reg);

  // A restore changes the friction anchors without indexing them.
  capture::RegisterPostRestoreSystem(
      +[](CFrictionAnchorIndex<AnchorSet::Active>& outIndex) { outIndex.anchorsChanged = true; },
      reg);

  // Global Context
  reg.set<CContactFilterTable>();
  reg.set<CContactPairParamsOverrideTable>();
  auto& data = reg.set<CTempPotentialColliderData>();
  int constexpr kReserveSize = 128; // Reserve memory for a modest number of actors up front
  data.staticColliders.reserve(kReserveSize);
  data.staticBounds.reserve(kReserveSize);
  data.dynamicEntities.reserve(kReserveSize);
  data.dynamicBounds.reserve(kReserveSize);
  data.dynamicHasCollider.reserve(kReserveSize);
  data.dynamicSweepOrder.reserve(kReserveSize);
}
} // namespace mochi::contact

size_t mochi::contact::SelectSweepAxis(Span<Aabb const> bounds) {
  // Accumulate offsets from the first finite center, in double, so that the variances don't cancel
  // far from the origin.
  Double3 origin{};
  Double3 sum{};
  Double3 sumSqr{};
  double count = 0.0;
  for (Aabb const& box : bounds) {
    // Non-finite boxes don't vote. Check them before taking the center: the center of infinite
    // (quasistatic) bounds computes -inf + inf, which raises an invalid-operation exception.
    if (!IsFinite(box.GetMin()) || !IsFinite(box.GetMax())) {
      continue;
    }
    auto const center = StaticCast<Double3>(box.GetCenter());
    if (count == 0.0) {
      origin = center;
    }
    Double3 const offset = center - origin;
    sum += offset;
    sumSqr += offset * offset;
    ++count;
  }
  // count^2 times the variances, all zero (selecting x) if no box is finite.
  return ArgMax(count * sumSqr - sum * sum);
}

// Tags the actors of the islands that wake up in this step awake, and updates the step bounds of
// those it tags.
static void WakeActorsOfWakingIslands(ecs::Registry& reg) {
  auto& wokenActors = reg.ctx<CTempPotentialColliderData>().wokenActors;
  wokenActors.clear();
  sleep::TagActorsOfIslands(reg, ecs::FindPool<TagWakeUp>(reg), &wokenActors);
  auto const& stepBounds = ecs::FindPool<CConservativeStepBounds>(reg);
  auto const& statics = ecs::FindPool<TagStaticActor>(reg);
  for (ecs::Entity e : wokenActors) {
    if (stepBounds.contains(e) && !statics.contains(e)) {
      UpdateConservativeStepBounds(reg, e);
    }
  }
}

// Updates CConservativePotentialColliders for every pair that involves an awake actor. Pairs of
// sleeping actors are skipped, so a sleeping actor's conservative potential colliders are awake
// actors, and only awake actors have sleeping ones.
// If canWake, then the islands of sleeping actors in such pairs are tagged to wake up. Returns the
// number of islands tagged. Otherwise, all actors count as awake, as a solve-free assembly
// reproduces the contact queries of sleeping actors too.
static int SweepActors(ecs::Registry& reg, bool canWake) {
  auto const& contactTable = reg.ctx<CContactFilterTable const>();
  auto& ctx = reg.ctx<CTempPotentialColliderData>();
  auto const& staticColliders = ctx.staticColliders;
  auto const& staticBounds = ctx.staticBounds;
  auto& dynamicEntities = ctx.dynamicEntities;
  auto& dynamicBounds = ctx.dynamicBounds;
  auto& dynamicHasCollider = ctx.dynamicHasCollider;
  auto& dynamicIsAwake = ctx.dynamicIsAwake;
  auto& dynamicSweepOrder = ctx.dynamicSweepOrder;
  auto& awakeSweepIndices = ctx.awakeSweepIndices;
  auto& sleepingSweepIndices = ctx.sleepingSweepIndices;
  dynamicEntities.clear();
  dynamicBounds.clear();
  dynamicHasCollider.clear();
  dynamicIsAwake.clear();
  dynamicSweepOrder.clear();
  awakeSweepIndices.clear();
  sleepingSweepIndices.clear();

  // Clear CConservativePotentialColliders for all actors
  ecs::GetView<CConservativePotentialColliders</*kIsSync*/ false>>(reg).each(
      [](auto& colliders) { colliders.clear(); });
  ecs::GetView<CConservativePotentialColliders</*kIsSync*/ true>>(reg).each(
      [](auto& colliders) { colliders.clear(); });

  auto& colliderWorldBounds = ecs::GetOrAddPool<CColliderWorldBounds>(reg);
  auto const& awakeActors = ecs::FindPool<TagActorIsAwake>(reg);

  // Find all dynamic actors that participate in contact (colliding and/or collider)
  for (auto&& [e, bounds, membership, layer] :
       ecs::GetView<CConservativeStepBounds const, CIslandMemberInfo const, CContactLayer const>(
           reg, entt::exclude_t<TagStaticActor>())
           .each()) {
    auto const* cinfo = ecs::TryGet<CColliderInfo>(reg, e);
    // NOTE: Point-cloud colliders are excluded here, since they only collide with each other (and
    // potentially themselves). Their conservative potential colliders are updated separately.
    bool hasCollider =
        cinfo && (cinfo->type != ColliderType::None) && (cinfo->type != ColliderType::PointCloud);
    dynamicEntities.push_back(e);
    dynamicBounds.push_back(bounds.worldAabb);
    dynamicHasCollider.push_back(hasCollider ? 1 : 0);
    dynamicIsAwake.push_back(!canWake || awakeActors.contains(e) ? 1 : 0);
    // Islands set CColliderWorldBounds concurrently, so it is emplaced here. Unlike hasCollider,
    // this includes point-cloud colliders, which the point-cloud loop below adds to sync lists.
    if (cinfo && (cinfo->type != ColliderType::None) && !colliderWorldBounds.contains(e)) {
      colliderWorldBounds.emplace(e);
    }
  }

  auto const& memberInfos = ecs::FindPool<CIslandMemberInfo>(reg);
  auto& wakeUps = ecs::GetOrAddPool<TagWakeUp>(reg);
  int numIslandsToWake = 0;
  auto const wakeIslandOf = [&](ecs::Entity e) {
    ecs::Entity const island = memberInfos.get(e).island;
    if (!wakeUps.contains(island)) {
      wakeUps.emplace(island);
      ++numIslandsToWake;
    }
  };

  // Find pairs of overlapping actors and update CConservativePotentialColliders
  auto const& layers = ecs::FindPool<CContactLayer>(reg);
  auto const& usesContact = ecs::FindPool<TagUseContact>(reg);
  auto& asyncColliders = ecs::FindPool<CConservativePotentialColliders</*kIsSync*/ false>>(reg);
  auto& syncColliders = ecs::FindPool<CConservativePotentialColliders</*kIsSync*/ true>>(reg);
  CConservativePotentialColliders</*kIsSync*/ false>* iAsync = nullptr;
  CConservativePotentialColliders</*kIsSync*/ true>* iSync = nullptr;
  int const numDynamic = isize(dynamicEntities);
  int const numStatic = isize(staticColliders);
  size_t const axis = contact::SelectSweepAxis(dynamicBounds);

  // Sort the dynamic actors by lower bound on that axis, then by index so that the order does not
  // depend on the sort implementation. A NaN must not reach the comparator (undefined behavior),
  // and NaN bounds overlap nothing, so they sort last.
  for (int i = 0; i < numDynamic; ++i) {
    real const lower = dynamicBounds[i].GetMin()[axis];
    dynamicSweepOrder.emplace_back(std::isnan(lower) ? kInf : lower, i);
  }
  std::ranges::sort(dynamicSweepOrder);

  // Split the sweep into awake and sleeping actors, so that sleeping actors only scan awake ones.
  for (int iSweep = 0; iSweep < numDynamic; ++iSweep) {
    auto& indices =
        dynamicIsAwake[dynamicSweepOrder[iSweep].second] ? awakeSweepIndices : sleepingSweepIndices;
    indices.push_back(iSweep);
  }
  int const numAwake = isize(awakeSweepIndices);
  int const numSleeping = isize(sleepingSweepIndices);

  // Positions in awakeSweepIndices and sleepingSweepIndices of the first actors after iSweep.
  int nextAwake = 0;
  int nextSleeping = 0;
  for (int iSweep = 0; iSweep < numDynamic; ++iSweep) {
    int const i = dynamicSweepOrder[iSweep].second;
    bool const iAwake = dynamicIsAwake[i];
    if (iAwake) {
      ++nextAwake;
    } else {
      ++nextSleeping;
    }
    ecs::Entity ie = dynamicEntities[i];
    Aabb const iBounds = dynamicBounds[i];
    auto iLayer = layers.get(ie).id;
    bool iUseContact = usesContact.contains(ie);
    if (iUseContact) {
      iAsync = &asyncColliders.get(ie);
      iSync = &syncColliders.get(ie);

      // Find static actors that overlap entity ie. Sleeping actors wake when a static actor that
      // could touch them changes.
      for (int j = 0; iAwake && j < numStatic; ++j) {
        if (HasOverlap(iBounds, staticBounds[j])) {
          ecs::Entity je = staticColliders[j];
          ContactLayerId jLayer = layers.get(je).id;
          if (contactTable.IsContactEnabled(ie, je, iLayer, jLayer)) {
            MOCHI_ASSERT_VERBOSE(iAsync != nullptr);
            iAsync->emplace_back(je); // NOLINT(facebook-hte-NullableDereference)
          }
        }
      }
    }

    // Iterate over the later dynamic actors in the sweep that overlap entity ie on the sweep axis,
    // in sweep order, skipping sleeping ones if ie is asleep. They may contact entity ie even if it
    // doesn't contact them.
    real const iUpper = iBounds.GetMax()[axis];
    int a = nextAwake;
    int s = iAwake ? nextSleeping : numSleeping;
    while (true) {
      bool const hasAwake = a < numAwake && dynamicSweepOrder[awakeSweepIndices[a]].first <= iUpper;
      bool const hasSleeping =
          s < numSleeping && dynamicSweepOrder[sleepingSweepIndices[s]].first <= iUpper;
      int jSweep = 0;
      if (hasAwake && (!hasSleeping || awakeSweepIndices[a] < sleepingSweepIndices[s])) {
        jSweep = awakeSweepIndices[a++];
      } else if (hasSleeping) {
        jSweep = sleepingSweepIndices[s++];
      } else {
        break;
      }
      int const j = dynamicSweepOrder[jSweep].second;
      if (HasOverlap(iBounds, dynamicBounds[j])) {
        ecs::Entity je = dynamicEntities[j];
        ContactLayerId jLayer = layers.get(je).id;
        bool isConservativePotentialCollider = false;

        // Consider i-vs-j
        if (iUseContact && dynamicHasCollider[j]) {
          if (contactTable.IsContactEnabled(ie, je, iLayer, jLayer)) {
            MOCHI_ASSERT_VERBOSE(iSync != nullptr);
            iSync->emplace_back(je); // NOLINT(facebook-hte-NullableDereference)
            isConservativePotentialCollider = true;
          }
        }

        // Consider j-vs-i
        if (usesContact.contains(je) && dynamicHasCollider[i]) {
          if (contactTable.IsContactEnabled(je, ie, jLayer, iLayer)) {
            auto& jSync = syncColliders.get(je);
            jSync.emplace_back(ie);
            isConservativePotentialCollider = true;
          }
        }

        if (canWake && isConservativePotentialCollider && !(iAwake && dynamicIsAwake[j])) {
          wakeIslandOf(iAwake ? je : ie);
        }
      }
    }
  }

  // All point-cloud colliders with overlapping conservative step bounds are potential colliders
  // with each other (including themselves, if self-contact is active), and point-cloud colliders
  // with overlapping conservative step bounds must be grouped into the same island. Additionally,
  // point-cloud colliders cannot be colliders for any other type of actor. These potential collider
  // relationships are excluded from the above process and added separately here, to enforce the
  // specialized logic for point-cloud collisions. As above, pairs of sleeping actors are skipped.
  ecs::GetView<TagUsePointCloudContact const, CConservativeStepBounds const>(reg).each(
      [&](ecs::Entity collidingEntity, CConservativeStepBounds const& collidingStepBounds) {
        bool const isCollidingAwake = !canWake || awakeActors.contains(collidingEntity);
        auto const& collidingLayer = layers.get(collidingEntity);
        auto const& collidingPointCloudColliderParams =
            ecs::Get<CPointCloudColliderParams>(reg, collidingEntity);
        // Only sync contact is supported for point-cloud collisions.
        auto& potentialColliders = syncColliders.get(collidingEntity);
        // Point-cloud colliders with overlapping conservative step bounds are potential colliders
        // with each other (including themselves)
        ecs::GetView<TagUsePointCloudContact const, CConservativeStepBounds const>(reg).each(
            [&](ecs::Entity colliderEntity, CConservativeStepBounds const& colliderStepBounds) {
              bool const isColliderAwake = !canWake || awakeActors.contains(colliderEntity);
              if (!isCollidingAwake && !isColliderAwake) {
                return;
              }
              // Skip self-collisions if indicated by the point-cloud collider parameters.
              bool const isSelfContact = (colliderEntity == collidingEntity);
              if (isSelfContact && !collidingPointCloudColliderParams.selfContact) {
                return;
              }
              if (!HasOverlap(collidingStepBounds.worldAabb, colliderStepBounds.worldAabb)) {
                return;
              }
              auto const& colliderLayer = layers.get(colliderEntity);
              if (contactTable.IsContactEnabled(
                      collidingEntity, colliderEntity, collidingLayer.id, colliderLayer.id)) {
                potentialColliders.emplace_back(colliderEntity);
                if (canWake && !(isCollidingAwake && isColliderAwake)) {
                  wakeIslandOf(isCollidingAwake ? colliderEntity : collidingEntity);
                }
              }
            });
      });
  return numIslandsToWake;
}

#if MOCHI_ASSERT_VERBOSE_ENABLED
static void CheckSleepingActorsHaveNoConservativePotentialColliders(ecs::Registry const& reg) {
  auto const& awakeActors = ecs::FindPool<TagActorIsAwake>(reg);
  auto const check = [&](ecs::Entity e, auto const& colliders) {
    if (!awakeActors.contains(e)) {
      MOCHI_ASSERT_VERBOSE(
          colliders.empty(), "A sleeping actor has conservative potential colliders.");
    }
    for (ecs::Entity collider : colliders) {
      MOCHI_ASSERT_VERBOSE(
          awakeActors.contains(collider) || ecs::Has<TagStaticActor>(reg, collider),
          "An awake actor has a sleeping actor as a conservative potential collider.");
    }
  };
  ecs::GetView<CConservativePotentialColliders</*kIsSync*/ false> const>(reg).each(check);
  ecs::GetView<CConservativePotentialColliders</*kIsSync*/ true> const>(reg).each(check);
}
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

void mochi::contact::UpdateConservativePotentialColliders(ecs::Registry& reg) {
  MOCHI_PROFILE_SCOPE();

  // Recycled memory storage
  auto& ctx = reg.ctx<CTempPotentialColliderData>();
  auto& staticColliders = ctx.staticColliders;
  auto& staticBounds = ctx.staticBounds;
  staticColliders.clear();
  staticBounds.clear();

  // Find all static colliders
  // TODO: These rarely change. We could cache this information and update it incrementally.
  Real2 const stageFractionRange = GetStaticColliderStageFractionRange(reg);
  for (auto&& [e, colliderInfo, root, bounds, contactParams] : ecs::GetView<
                                                                   TagStaticActor,
                                                                   CColliderInfo const,
                                                                   CRootTransform const,
                                                                   CBoundingVolume const,
                                                                   CContactParams const>(reg)
                                                                   .each()) {
    if (colliderInfo.type != ColliderType::None) {
      staticColliders.push_back(e);
      staticBounds.push_back(GetStaticColliderStepBounds(
          root,
          bounds,
          contactParams,
          ecs::TryGet<CStaticPrescribedMotion const>(reg, e),
          stageFractionRange));
    }
  }

  // Sleeping actors keep their parked step bounds, and only pairs involving an awake actor are
  // considered. A sleeping actor that could touch an awake one wakes up with its island, which
  // updates the step bounds of its actors, so the sweep repeats until it wakes no more islands. A
  // solve-free assembly does not change the sleep state.
  bool const canWake = !reg.try_ctx<TagAssemblyPreserveHistory>();
  if (canWake) {
    sleep::GatherWakeRequestsBeforeBroadphase(reg);
    WakeActorsOfWakingIslands(reg);
  }
  while (SweepActors(reg, canWake) > 0) {
    WakeActorsOfWakingIslands(reg);
  }
#if MOCHI_ASSERT_VERBOSE_ENABLED
  if (canWake) {
    CheckSleepingActorsHaveNoConservativePotentialColliders(reg);
  }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  FlagPotentialSyncColliders(reg);
}

void mochi::contact::FlagPotentialSyncColliders(ecs::Registry& reg) {
  auto& colliderWorldBounds = ecs::FindPool<CColliderWorldBounds>(reg);
  ecs::GetView<CColliderWorldBounds>(reg).each(
      [](auto& bounds) { bounds.isPotentialSyncCollider = false; });
  ecs::GetView<CConservativePotentialColliders</*kIsSync*/ true> const>(reg).each(
      [&](auto const& colliders) {
        for (ecs::Entity const collider : colliders) {
          MOCHI_ASSERT_VERBOSE(
              colliderWorldBounds.contains(collider),
              "Sync colliders should have CColliderWorldBounds, which the broadphase emplaces.");
          colliderWorldBounds.get(collider).isPotentialSyncCollider = true;
        }
      });
#if MOCHI_ASSERT_VERBOSE_ENABLED
  DynamicArray<ecs::Entity> potentialSyncColliders;
  ecs::GetView<CConservativePotentialColliders</*kIsSync*/ true> const>(reg).each(
      [&](auto const& colliders) { potentialSyncColliders.append(colliders); });
  std::ranges::sort(potentialSyncColliders);
  ecs::GetView<CColliderWorldBounds const>(reg).each([&](ecs::Entity e, auto const& bounds) {
    MOCHI_ASSERT_VERBOSE(
        bounds.isPotentialSyncCollider == std::ranges::binary_search(potentialSyncColliders, e),
        "isPotentialSyncCollider should flag exactly the colliders that sync lists hold.");
  });
#endif // MOCHI_ASSERT_VERBOSE_ENABLED
}

// Collider-only actors have no contact samples. Use the extent of the reference shape.
[[nodiscard]] static Real3 GetColliderReferenceSize(Shape const& shape) {
  if (auto const& mesh = shape.GetSurfaceMesh()) {
    return mesh->GetAabb().GetSize();
  }

  return GetAabb(shape.GetBoundingVolume(ErrorAssert{})).GetSize();
}

[[nodiscard]] static bool IsTooStiff(Actor const& actor, Actor const* collider) {
  auto const [reg, e] = GetActorRegistryAndEntity(&actor, ErrorAssert{});
  bool const isColliding = ecs::Has<TagUseContact>(*reg, e);
  bool const hasCollider = (collider ? *collider : actor).GetColliderType() != ColliderType::None;
  bool const hasContact = collider ? isColliding && hasCollider : isColliding || hasCollider;
  if (!hasContact || actor.IsStatic()) {
    return false;
  }

  auto params = actor.GetContactParams(ErrorAssert{});

  static_assert(
      static_cast<int>(ActorType::Count) == 6,
      "Please update the contact area below if new actor types are introduced");
  MOCHI_ASSERT_VERBOSE(
      isColliding || ColliderIntegralDim(*reg, e) != 1,
      "A 1D collider without contact samples needs its own area estimate.");

  auto const* geometry = isColliding ? &ecs::Get<CCollidingGeometry const>(*reg, e) : nullptr;
  Real3 const size = geometry ? geometry->referenceSize
                              : GetColliderReferenceSize(*ecs::Get<CShape const>(*reg, e).shape);

  // Only the colliding actor integrates over its mesh. A collider alone can present a larger
  // surface, e.g. a box around a diagonal strip. For a centerline, use the box diagonal to
  // estimate the length in contact, not the full length of a coiled rod.
  real const boxArea = Max(size[0] * size[1], size[1] * size[2], size[2] * size[0]);
  real const area = !geometry              ? boxArea
      : CollidingIntegralDim(*reg, e) == 1 ? Norm(size) * params.collidingPenaltyLengthScale
                                           : Min(geometry->referenceArea, boxArea);

  if (collider) {
    // Keep the penalty in Pa/m: `area` already includes the length scale of rods, and we don't
    // integrate over the points of point-cloud colliders. The padding only shifts the threshold,
    // which is reset below.
    params = CombineContactParams(
        params,
        collider->GetContactParams(ErrorAssert{}),
        FindContactPairParamsOverride(
            *reg, e, GetActorRegistryAndEntity(collider, ErrorAssert{}).e),
        collider->IsStatic(),
        /*collidingIntegralDim=*/2,
        /*colliderIntegralDim=*/0,
        /*colliderPenaltyLengthScale=*/1_r,
        /*collidingPadding=*/0_r,
        /*logWarnings=*/false);
  } else if (!hasCollider) {
    // Contact uses the smoothing distance of the collider, which is unknown: assume the default.
    params.penaltySmoothingHalfDistance = ContactParams{}.penaltySmoothingHalfDistance;
  }

  real const mass = actor.GetMass(ErrorAssert{});
  if (mass == 0_r || params.penaltyCoefficient == 0_r) {
    return false;
  }

  // Estimated relative force tolerance, which treats absTol as a force in Global mode. The floor of
  // 1000 epsilon is empirical, and accounts for the rounding of other terms.
  real constexpr kEpsilon = std::numeric_limits<real>::epsilon();
  real const weight = mass * GetReferenceAcceleration(*reg);
  auto const& solver = reg->ctx<CSimulationParams const>().nonLinearSolver;
  static_assert(
      static_cast<int>(NonLinearSolverConvergenceMode::Count) == 2,
      "Please update the tolerance below if new convergence modes are introduced");
  bool const isGlobal = solver.convergenceMode == NonLinearSolverConvergenceMode::Global;
  real const tolerance = Max(isGlobal ? solver.absTol / weight : solver.absTol, 1000_r * kEpsilon);

  // Rounding error of contact distances, which grows with the actor's size.
  real const distanceError = 0.5_r * kEpsilon * Max(size);

  // Penetration at which that error changes the contact force by about 1 (no smoothing) to 5 times
  // the tolerance. Contact is too stiff if it supports the actor's weight at less penetration.
  real const penetration = distanceError / tolerance;
  params.penaltyThresholdDefault = 0_r; // Measure penetration from where the force starts
  using V = BatchReal<1>;
  V pressure, unused;
  ComputeBatchContactPenaltyForceNormDForceNorm<1>(
      pressure,
      unused,
      V{-penetration},
      /*alignmentWeight=*/V{1_r},
      /*alignmentFactor=*/V{1_r},
      params,
      /*config=*/{},
      /*assemDForceNorm=*/false);
  return pressure[0] * area > weight;
}

void mochi::contact::WarnIfTooStiff(Actor const& actor, Actor const* collider) {
  if (!IsLogChannelEnabled(LogChannel::Warning) || !IsTooStiff(actor, collider)) {
    return;
  }

  std::string const contact = collider
      ? Format("actor '%s' with collider '%s'", actor.GetName(), collider->GetName())
      : actor.GetColliderType() != ColliderType::None
      ? Format("actor '%s'", actor.GetName())
      : Format(
            "colliding-only actor '%s' with a collider of default penaltySmoothingHalfDistance",
            actor.GetName());
  MOCHI_LOG_WARNING(
      "Contact of %s may be too stiff for %s precision. If the solver fails to converge, consider "
      "reducing penaltyCoefficient or increasing the collider's penaltySmoothingHalfDistance.%s",
      contact.c_str(),
      MOCHI_USE_DOUBLE_PRECISION ? "double" : "single",
      MOCHI_USE_DOUBLE_PRECISION ? "" : " Switching to double precision may also help.");
}

namespace {
// Actors that one collision detection or stage-start update processes. The four typed lists hold
// the actors with a deforming surface whose bounds and contact samples need updating: colliding
// actors with candidates, and other actors' candidates. geometryActors is their union.
// detectOnlyActors holds the colliding actors whose samples aren't updated: rigid actors, whose
// samples are fixed, and colliding actors with a deforming surface in no candidate pair, whose
// detection only clears old contacts. The spans view the caller's scratch, or the island's rigid
// actors.
struct ContactWork {
  Span<ecs::Entity const> softActors;
  Span<ecs::Entity const> compoundActors;
  Span<ecs::Entity const> shellActors;
  Span<ecs::Entity const> rodActors;
  Span<ecs::Entity const> geometryActors;
  Span<ecs::Entity const> detectOnlyActors;
};
} // namespace

[[nodiscard]] static MOCHI_FORCE_INLINE bool HasConservativePotentialColliders(
    ecs::Registry const& reg,
    ecs::Entity e) {
  return !ecs::Get<CConservativePotentialColliders</*kIsSync*/ false> const>(reg, e).empty() ||
      !ecs::Get<CConservativePotentialColliders</*kIsSync*/ true> const>(reg, e).empty();
}

// Candidates are fixed for the step, so the stage-start and current passes select the same actors.
[[nodiscard]] static ContactWork SelectContactWork(
    ecs::Registry const& reg,
    CIslandDescendants const& descendants,
    bool detectCollisions,
    DynamicArray<ecs::Entity>& scratch) {
  ContactWork work;
  auto const usesContact = [&](ecs::Entity e) { return ecs::Has<TagUseContact>(reg, e); };
  size_t const numWithDeformingSurface = descendants.softActors.size() +
      descendants.compoundActors.size() + descendants.shellActors.size() +
      descendants.rodActors.size();
  MOCHI_ASSERT_VERBOSE(
      descendants.actors.size() == numWithDeformingSurface + descendants.rigidActors.size(),
      "The compound, rigid, soft, shell and rod lists must partition the island's actors.");

  // Rigid-only islands update no samples, and need no filtering when every rigid actor uses
  // contact.
  if (numWithDeformingSurface == 0) {
    if (!detectCollisions) {
      return work;
    }

    if (std::ranges::all_of(descendants.rigidActors, usesContact)) {
      work.detectOnlyActors = descendants.rigidActors;
      return work;
    }
  }

  // An empty array frees its old block before growing, as FILO allocators require.
  scratch.clear();
  scratch.resize_noinit(
      numWithDeformingSurface + (detectCollisions ? descendants.rigidActors.size() : 0));

  // Pack the typed geometry ranges from the front and the remaining colliding actors from the
  // back. Each input contributes at most one entry.
  size_t front = 0;
  size_t back = scratch.size();
  auto const select = [&](Span<ecs::Entity const> actors) MOCHI_FORCE_INLINE_LAMBDA {
    size_t const begin = front;
    for (auto e : actors) {
      bool const isColliding = usesContact(e);
      // Detection reads this geometry for the actor's own candidates, or when another actor's sync
      // list holds it. Async lists hold only static colliders, which never deform.
      if ((isColliding && HasConservativePotentialColliders(reg, e)) ||
          IsPotentialSyncCollider(reg, e)) {
        scratch[front++] = e;
      } else if (isColliding && detectCollisions) {
        scratch[--back] = e;
      }
    }
    return MakeConstSpan(scratch).subspan(begin, front - begin);
  };

  work.softActors = select(descendants.softActors);
  work.compoundActors = select(descendants.compoundActors);
  work.shellActors = select(descendants.shellActors);
  work.rodActors = select(descendants.rodActors);
  if (detectCollisions) {
    for (auto e : descendants.rigidActors) {
      if (usesContact(e)) {
        scratch[--back] = e;
      }
    }
  }

  work.geometryActors = MakeConstSpan(scratch).subspan(0, front);
  work.detectOnlyActors = MakeConstSpan(scratch).subspan(back);
  return work;
}

// Like ecs::ScheduleInvokeForEach with first, but invokes second on each actor right after first,
// so that second can read what first writes. second must apply to every actor that first applies
// to.
template <typename FirstT, typename SecondT>
static void ScheduleChainedInvokeForEach(
    TaskSemaphore const& sem,
    std::string_view debugLabel,
    FirstT first,
    SecondT second,
    ecs::Registry& reg,
    Span<ecs::Entity const> actors) {
  ScheduleForEachIf(
      sem,
      debugLabel,
      actors,
      [&](ecs::Entity e) { return ecs::CanInvokeOnEntity(first, reg, e); },
      [&reg, first, second](ecs::Entity e) {
        ecs::InvokeOnEntity(first, reg, e);
        ecs::InvokeOnEntity(second, reg, e);
      });
}

void mochi::UpdateStageStartDataPipeline(
    ecs::Registry& reg,
    CIslandDescendants const& descendants) {
  // Update the stage-start maps that collision detection reads (see CSdfMapping).
  for (ecs::Entity const e : descendants.softActors) {
    if (IsPotentialSyncCollider(reg, e)) {
      ecs::TryInvokeOnEntity(&soft::UpdateMap<TimeStep::StageStart>, reg, e);
      ecs::TryInvokeOnEntity(&rom::UpdateMap<TimeStep::StageStart>, reg, e);
    }
  }

  TaskSemaphore sem;
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 4096);
  DynamicArray<ecs::Entity> scratch(&allocator);
  auto const work = SelectContactWork(reg, descendants, /*detectCollisions=*/false, scratch);

  // Update stage-start contact samples of soft, shell and compound actors.
  // TODO: When the Newton solve starts at the stage-start state, the initial current contact
  // samples match the stage-start ones, so they could just be copied over.
  std::array<Span<ecs::Entity const>, 3> surfaceActors = {
      work.softActors, work.shellActors, work.compoundActors};
  for (auto actors : surfaceActors) {
    ecs::ScheduleInvokeForEach(
        sem,
        "UpdateCollisionSamplePositions<CFemSurfaceDiscretization,TimeStep::StageStart>",
        UpdateCollisionSamplePositions<CFemSurfaceDiscretization, TimeStep::StageStart, kSpaceDim3>,
        reg,
        actors);
  }
  // Rods interpolate their contact-skin samples from their skin nodes, so each updates them first.
  ScheduleChainedInvokeForEach(
      sem,
      "UpdateContactSkinSamplePositions<TimeStep::StageStart>",
      &rod::UpdateContactSkinNodes<TimeStep::StageStart>,
      &UpdateContactSkinSamplePositions<TimeStep::StageStart>,
      reg,
      work.rodActors);
  std::array<Span<ecs::Entity const>, 2> linearContactSkinActors = {
      work.softActors, work.shellActors};
  for (auto actors : linearContactSkinActors) {
    ecs::ScheduleInvokeForEach(
        sem,
        "linear_contact_skin::UpdatePositionsAndSamples<TimeStep::StageStart>",
        linear_contact_skin::UpdatePositionsAndSamples<TimeStep::StageStart>,
        reg,
        actors);
  }
  ecs::ScheduleInvokeForEach(
      sem,
      "UpdateCollisionSamplePositions<CFemSegmentDiscretization,TimeStep::StageStart>",
      UpdateCollisionSamplePositions<
          CFemSegmentDiscretization,
          TimeStep::StageStart,
          (kSpaceDim3 + 1)>,
      reg,
      work.rodActors);
  sem.Wait();
}

// Whether the contacts of a colliding actor with a collider use elasto-plastic friction, in a scene
// that allows it: the collider keeps friction anchors, and the pair prefers it. Only these contacts
// have anchor offsets and keep anchors.
static bool
UsesFrictionAnchors(ContactAssemblyReg reg, ecs::Entity colliding, ecs::Entity collider) {
  return HasFrictionAnchors(reg, collider) &&
      CombinePreferElastoPlasticFriction(
             reg.get<CContactParams const>(colliding),
             reg.get<CContactParams const>(collider),
             FindContactPairParamsOverride(reg, colliding, collider));
}

// System to set the anchor offsets of the current contacts of a colliding actor that use
// elasto-plastic friction from its Active friction anchors, after a collision detection pass at
// TimeStep::Current. The pass leaves the offsets of the other contacts empty.
template <bool kIsSync>
static void FillActorFrictionAnchorOffsets(
    ContactAssemblyReg reg,
    ecs::Entity e,
    CFrictionAnchorIndex<AnchorSet::Active> const& index,
    CFrictionAnchors<AnchorSet::Active> const& active,
    CActiveCollisions<kIsSync, TimeStep::Current>& activeCollisions) {
  int hint = 0;
  for (auto& collision : activeCollisions) {
    if (!collision.collisionResult.Empty() &&
        UsesFrictionAnchors(reg, e, collision.colliderEntity)) {
      FillFrictionAnchorOffsets(index, MakeConstSpan(active.anchors), collision, hint);
    }
  }
}

// Sets up the contact normals and, with elasto-plastic friction, the anchor offsets of a colliding
// actor's contacts, after a collision detection pass at TimeStep::Current.
template <bool kIsSync>
static void SetupContactNormalsAndAnchorOffsets(
    ecs::Registry& reg,
    ecs::ComponentStorage<CActiveCollisions<kIsSync, TimeStep::Current>> const& activeCollisions,
    ecs::Entity e,
    bool elastoPlasticFriction) {
  MOCHI_PROFILE_SCOPE();
  if (!activeCollisions.get(e).HasContact()) {
    return;
  }

  ecs::TryInvokeOnEntity(&linear_contact_skin::SetupActiveCollisionNormals<kIsSync>, reg, e);
  ecs::TryInvokeOnEntity(&deformable::SetupActiveCollisionNormals<kIsSync>, reg, e);
  ecs::TryInvokeOnEntity(&rigid::SetupActiveCollisionNormals<kIsSync>, reg, e);

  if (elastoPlasticFriction) {
    ecs::TryInvokeOnEntity(&FillActorFrictionAnchorOffsets<kIsSync>, reg, e);
  }
}

// Computes the contact bounds of the island's potential sync colliders, for this collision
// detection call. Sync lists only hold members of their actor's island, so other islands never
// touch them.
template <TimeStep kTimeStep>
static void UpdateIslandColliderWorldBounds(ecs::Registry& reg, Span<ecs::Entity const> actors) {
  for (ecs::Entity const e : actors) {
    if (IsPotentialSyncCollider(reg, e)) {
      ecs::Get<CColliderWorldBounds>(reg, e).shape = ComputeColliderWorldBounds(
          ToTransformRT(
              GetContactRootTransform<kTimeStep>(
                  ecs::Get<CTimeIntegratorState const>(reg, e),
                  reg,
                  e,
                  ecs::Get<CRootTransform const>(reg, e))),
          ecs::Get<CBoundingVolume const>(reg, e),
          ecs::Get<CContactParams const>(reg, e));
    }
  }
}

template <TimeStep kTimeStep>
void mochi::CollisionDetectionPipeline(ecs::Registry& reg, CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();
  TaskSemaphore sem;

  ////////////////////////////////////////////////////////////////////////////////
  // Pre-Collision Setup
  ////////////////////////////////////////////////////////////////////////////////

  MOCHI_FILO_STACK_ALLOCATOR(allocator, 4096);
  DynamicArray<ecs::Entity> scratch(&allocator);
  auto const work = SelectContactWork(reg, descendants, /*detectCollisions=*/true, scratch);

  // Update the local-space bounds of actors that deform
  {
    MOCHI_PROFILE_SCOPE_N("InvokeForEach UpdateBounds");
    // Soft and compound actors with a skinned tet mesh.
    std::array<Span<ecs::Entity const>, 2> softAndCompoundActors = {
        work.softActors, work.compoundActors};
    for (auto actors : softAndCompoundActors) {
      ecs::ScheduleInvokeForEach(
          sem, "soft::UpdateBounds", &soft::UpdateBounds<kTimeStep>, reg, actors);
    }
    std::array<Span<ecs::Entity const>, 2> linearContactSkinActors = {
        work.softActors, work.shellActors};
    for (auto actors : linearContactSkinActors) {
      ecs::ScheduleInvokeForEach(
          sem,
          "linear_contact_skin::UpdateBounds",
          &linear_contact_skin::UpdateBounds<kTimeStep>,
          reg,
          actors);
    }
    // Compound actors with a skinned tri mesh.
    ecs::ScheduleInvokeForEach(
        sem,
        "articulated::compound::UpdateBounds",
        &articulated::compound::UpdateBounds<kTimeStep>,
        reg,
        work.compoundActors);
    ecs::ScheduleInvokeForEach(
        sem, "shell::UpdateBounds", &shell::UpdateBounds<kTimeStep>, reg, work.shellActors);
    // Schedule contact-skin bounds first, then centerline bounds.
    // ECS component matching ensures rod actors with TagUseDeformableContactSkin match
    // UpdateContactSkinNodes; those without match UpdateBounds. The contact-skin bounds and the
    // sample updates below read the skin nodes, which each actor updates first.
    ScheduleChainedInvokeForEach(
        sem,
        "rod::UpdateSurfaceContactBounds",
        &rod::UpdateContactSkinNodes<kTimeStep>,
        &rod::UpdateSurfaceContactBounds<kTimeStep>,
        reg,
        work.rodActors);
    ecs::ScheduleInvokeForEach(
        sem, "rod::UpdateBounds", &rod::UpdateBounds<kTimeStep>, reg, work.rodActors);
  }

  // Update the mapped SDFs that collision detection reads (see CSdfMapping).
  {
    MOCHI_PROFILE_SCOPE_N("UpdateMap");
    for (ecs::Entity const e : descendants.softActors) {
      if (IsPotentialSyncCollider(reg, e)) {
        ecs::TryScheduleInvokeOnEntity(
            sem, "soft::UpdateMap<kTimeStep>", &soft::UpdateMap<kTimeStep>, reg, e);
        ecs::TryScheduleInvokeOnEntity(
            sem, "rom::UpdateMap<kTimeStep>", &rom::UpdateMap<kTimeStep>, reg, e);
      }
    }
  }

  // Update the spatial hash tables that point-cloud contact reads. This is a collider-side update,
  // and must complete before the loop over colliding actors below. Collision detection reads the
  // tables of potential sync colliders only.
  std::array<Span<ecs::Entity const>, 2> shellAndRodActors = {
      descendants.shellActors, descendants.rodActors};
  for (auto actors : shellAndRodActors) {
    ScheduleForEachIf(
        sem,
        "UpdateSpatialHashTable",
        actors,
        [&](ecs::Entity e) {
          return IsPotentialSyncCollider(reg, e) &&
              ecs::CanInvokeOnEntity(&UpdateSpatialHashTable<kTimeStep>, reg, e);
        },
        [&reg](ecs::Entity e) { ecs::InvokeOnEntity(&UpdateSpatialHashTable<kTimeStep>, reg, e); });
  }

  // The above must complete before collision detection can start.
  sem.Wait();

  UpdateIslandColliderWorldBounds<kTimeStep>(reg, descendants.actors);

  ////////////////////////////////////////////////////////////////////////////////
  // Per Actor Collision Detection & Response
  ////////////////////////////////////////////////////////////////////////////////
  [[maybe_unused]] bool const explicitNormals =
      reg.ctx<CSimulationParams const>().experimentalEval.explicitNormals;
  [[maybe_unused]] bool const elastoPlasticFriction =
      AllowsElastoPlasticFriction(reg.ctx<CSimulationParams const>());

  auto const& asyncConservative =
      ecs::FindPool<CConservativePotentialColliders</*kIsSync*/ false>>(reg);
  auto const& syncConservative =
      ecs::FindPool<CConservativePotentialColliders</*kIsSync*/ true>>(reg);
  auto const& asyncPotential = ecs::FindPool<CPotentialColliders</*kIsSync*/ false>>(reg);
  auto const& syncPotential = ecs::FindPool<CPotentialColliders</*kIsSync*/ true>>(reg);
  auto const& asyncActive = ecs::FindPool<CActiveCollisions</*kIsSync*/ false, kTimeStep>>(reg);
  auto const& syncActive = ecs::FindPool<CActiveCollisions</*kIsSync*/ true, kTimeStep>>(reg);

  auto asyncCollisionAndResponse = [&](ecs::Entity e) {
    MOCHI_PROFILE_SCOPE_N("asyncCollisionAndResponse");
    DetectCollisionsIfNeeded(reg, asyncConservative, asyncPotential, asyncActive, e);
    if constexpr (kTimeStep == TimeStep::Current) {
      if (explicitNormals) {
        ecs::TryInvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
            AddStageStartCollisionDetection</*kIsSync*/ false>, reg, e);
      }
      SetupContactNormalsAndAnchorOffsets(reg, asyncActive, e, elastoPlasticFriction);
    }
    // Notify other systems (e.g. soft actor assembly) that async collision detection and response
    // has been completed.
    if (auto* semComp = ecs::TryGet<CActorAsyncContactSemaphore>(reg, e)) {
      if (!semComp->asyncContactUpToDate->IsDone()) {
        semComp->asyncContactUpToDate->Done();
      }
    }
  };

  auto syncCollisionAndResponse = [&](ecs::Entity e) {
    MOCHI_PROFILE_SCOPE_N("syncCollisionAndResponse");
    DetectCollisionsIfNeeded(reg, syncConservative, syncPotential, syncActive, e);
    if constexpr (kTimeStep == TimeStep::Current) {
      if (explicitNormals) {
        ecs::TryInvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
            AddStageStartCollisionDetection</*kIsSync*/ true>, reg, e);
      }
      SetupContactNormalsAndAnchorOffsets(reg, syncActive, e, elastoPlasticFriction);
    }
  };

  // Schedules a deformable actor's collision detection after updateSamples computes its contact
  // samples, if updateSamples applies to the actor.
  auto tryScheduleAfterSampleUpdate = [&](std::string_view debugLabel,
                                          auto updateSamples,
                                          ecs::Entity e) MOCHI_FORCE_INLINE_LAMBDA {
    if (!ecs::CanInvokeOnEntity(updateSamples, reg, e)) {
      return false;
    }

    Schedule(sem, debugLabel, [&, updateSamples, e]() {
      ecs::InvokeOnEntity(updateSamples, reg, e);
      Schedule(sem, "AsyncCollisionAndResponse", [&, e]() { asyncCollisionAndResponse(e); });
      syncCollisionAndResponse(e); // Do the work on this thread
    });
    return true;
  };

  for (auto e : work.geometryActors) {
    if (!ecs::Has<TagUseContact>(reg, e)) {
      continue; // Collider only.
    }

    [[maybe_unused]] bool const scheduled =
        tryScheduleAfterSampleUpdate(
            "UpdateContactSkinSamplePositions", &UpdateContactSkinSamplePositions<kTimeStep>, e) ||
        tryScheduleAfterSampleUpdate(
            "UpdateCollisionSamplePositions<CFemSurfaceDiscretization>",
            &UpdateCollisionSamplePositions<CFemSurfaceDiscretization, kTimeStep, kSpaceDim3>,
            e) ||
        tryScheduleAfterSampleUpdate(
            "UpdateCollisionSamplePositions<CFemSegmentDiscretization>",
            &UpdateCollisionSamplePositions<CFemSegmentDiscretization, kTimeStep, (kSpaceDim3 + 1)>,
            e);
    MOCHI_ASSERT(
        scheduled, "Colliding actors with a deforming surface must update their contact samples.");
  }

  // Rigid samples are fixed. Colliding actors without candidates still clear old contacts and
  // signal async completion, neither of which reads geometry.
  ScheduleForN(
      sem,
      "CollisionAndResponseWithoutSampleUpdate",
      2 * isize(work.detectOnlyActors),
      [&](int i) MOCHI_FORCE_INLINE_LAMBDA {
        ecs::Entity const e = work.detectOnlyActors[i / 2];
        MOCHI_ASSERT_VERBOSE(
            ecs::Has<TagRigidActor>(reg, e) ||
                (!IsPotentialSyncCollider(reg, e) && !HasConservativePotentialColliders(reg, e)),
            "Cannot skip geometry for a deformable actor in a candidate pair.");
        if (i % 2 == 0) {
          asyncCollisionAndResponse(e);
        } else {
          syncCollisionAndResponse(e);
        }
      });

  sem.Wait();
}

void mochi::ContactJacobiansPipeline(
    ecs::Registry& reg,
    GradTarget gradTarget,
    CIslandDescendants const& descendants,
    TaskSemaphore const& updateJacobianSem) {
  MOCHI_PROFILE_SCOPE();
  TaskSemaphore sem;

  ////////////////////////////////////////////////////////////////////////////////
  // Post-Collisions
  ////////////////////////////////////////////////////////////////////////////////

  // Register contact Jacobians. This call cannot be parallelized, as it will write collider data.
  ContactJacobianRoles const roles = RegisterContactJacobians(reg, descendants.actors);

  // Wait for UpdateJacobiansSubpipeline (which has probably already finished), then call
  // InitCollidingJacobians and InitColliderJacobians for the roles that have contact Jacobians.
  // TODO: It may be possible to start InitCollidingJacobians earlier.
  updateJacobianSem.Wait();

  // Schedule work to initialize collision jacobians. Dispatch to the appropriate templatized
  // implementations based on gradTarget.
  if (gradTarget == GradTarget::Current) {
    if (roles.hasCollidingJacs) {
      InitCollidingJacobians<TimeStep::Current>(sem, reg, descendants);
    }
    if (roles.hasColliderJacs) {
      InitColliderJacobians<TimeStep::Current>(sem, reg, descendants);
    }
  } else {
    MOCHI_ASSERT_VERBOSE(gradTarget == GradTarget::Previous, "Unsupported gradient target");
    if (roles.hasCollidingJacs) {
      InitCollidingJacobians<TimeStep::StageStart>(sem, reg, descendants);
    }
    if (roles.hasColliderJacs) {
      InitColliderJacobians<TimeStep::StageStart>(sem, reg, descendants);
    }
  }

  sem.Wait();
}

// Explicit instantiations for CollisionDetectionPipeline
template void mochi::CollisionDetectionPipeline<TimeStep::Current>(
    ecs::Registry& reg,
    CIslandDescendants const& descendants);

template void mochi::CollisionDetectionPipeline<TimeStep::StageStart>(
    ecs::Registry& reg,
    CIslandDescendants const& descendants);

/*************************************************************************************************/

// Rational-fit coefficients relating normal viscous damping to the effective coefficient of
// restitution: alpha = (1 - e) * (1 + kCorFitA*e) / (e * (1 + kCorFitB*e)), with alpha = c * v.
static constexpr real kCorFitA = 9_r / 2_r;
static constexpr real kCorFitB = 8_r / 3_r;

real mochi::experimental::CalibrateNormalViscousDampingCoefficient(
    real cor,
    real impactVelocity,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(cor) && (cor > 0_r) && (cor <= 1_r),
      error,
      "Invalid CoR for normal viscous damping calibration: cor must be finite and in (0, 1].");
  MOCHI_ERROR_IF_NOT(
      IsFinite(impactVelocity) && (impactVelocity > 0_r),
      error,
      "Invalid impact velocity for normal viscous damping calibration: impactVelocity must be "
      "finite and positive.");
  MOCHI_ERROR_RETURN(error, {});

  real const alpha = (1_r - cor) * (1_r + kCorFitA * cor) / (cor * (1_r + kCorFitB * cor));
  return alpha / impactVelocity;
}

real mochi::experimental::EffectiveCoefficientOfRestitution(
    real normalViscousDampingCoefficient,
    real impactVelocity,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(normalViscousDampingCoefficient) && (normalViscousDampingCoefficient >= 0_r),
      error,
      "Invalid normal viscous damping coefficient for effective CoR: must be finite and "
      "non-negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(impactVelocity) && (impactVelocity > 0_r),
      error,
      "Invalid impact velocity for effective CoR: impactVelocity must be finite and positive.");
  MOCHI_ERROR_RETURN(error, {});

  // Solve the positive root of (a + b*alpha) e^2 + (alpha + 1 - a) e - 1 = 0.
  real const alpha = normalViscousDampingCoefficient * impactVelocity;
  real const quadA = kCorFitA + kCorFitB * alpha;
  real const quadB = alpha + 1_r - kCorFitA;
  return 2_r / (quadB + Sqrt(Sqr(quadB) + 4_r * quadA));
}
