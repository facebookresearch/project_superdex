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

#include "mochi_deformable.h"
#include "mochi_ecs.h"
#include "mochi_point_cloud_contact.h"
#include "mochi_rigid.h"
#include "mochi_shell.h"

#include <mochi_core/contact/contact_correspondence.h>
#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/precise_transform_rt.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/transform_rt.h>
#include <mochi_core/utils/vmatrix.h>

#include <entt/entt.hpp>

#include <functional>
#include <utility>

using namespace mochi;

template <bool kIsSync>
void mochi::AddMissingStageStartCollisions(
    CActiveCollisions<kIsSync, TimeStep::StageStart> const& stageStartCollisions,
    CActiveCollisions<kIsSync, TimeStep::Current>& outCurrentCollisions) {
  // Both inputs are sorted. Activation only appends, so entries [0, numCurrent) keep their position
  // and order during the merge traversal.
  int const numCurrent = isize(outCurrentCollisions);
  int currentIdx = 0;
  for (auto const& stageStartCollision : stageStartCollisions) {
    auto const& stageStartResult = stageStartCollision.collisionResult;
    if (stageStartResult.sampleIndices.empty()) {
      continue;
    }

    auto const key = ColliderPartitionLess::GetKey(stageStartCollision);
    while (currentIdx < numCurrent &&
           ColliderPartitionLess::GetKey(outCurrentCollisions[currentIdx]) < key) {
      ++currentIdx;
    }
    if (currentIdx == numCurrent ||
        ColliderPartitionLess::GetKey(outCurrentCollisions[currentIdx]) != key) {
      // Preserve metadata needed when the contacts are copied later.
      auto& result = outCurrentCollisions.ActivatePartitionResult(
          stageStartCollision.colliderEntity, stageStartResult.collidingPartitionId);
      result.positionsOrigin = stageStartResult.positionsOrigin;
      result.isSdfGradUnitary = stageStartResult.isSdfGradUnitary;
      result.isNormalCollidingUnitary = stageStartResult.isNormalCollidingUnitary;
    }
  }

  if (isize(outCurrentCollisions) != numCurrent) {
    outCurrentCollisions.FinalizeActiveCollisions();
  }
  MOCHI_ASSERT_VERBOSE(
      std::is_sorted(
          outCurrentCollisions.begin(), outCurrentCollisions.end(), ColliderPartitionLess{}),
      "Expected sorted active collisions.");
}

// Explicit template instantiations
template void mochi::AddMissingStageStartCollisions</*kIsSync*/ false>(
    CActiveCollisions</*kIsSync*/ false, TimeStep::StageStart> const& stageStartCollisions,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& outCurrentCollisions);

template void mochi::AddMissingStageStartCollisions</*kIsSync*/ true>(
    CActiveCollisions</*kIsSync*/ true, TimeStep::StageStart> const& stageStartCollisions,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current>& outCurrentCollisions);

static void TransformToColliderSpaceMapped(
    ContactDetectionResult const& stageStart,
    Span<ContactCorrespondence::Pair const> missingSamples,
    Span<Real3> outPos) {
  for (int i = 0; i < missingSamples.size(); ++i) {
    auto const& contactIdx = missingSamples[i].second;
    outPos[i] = stageStart.posColliding[contactIdx];
  }
}

static void TransformToColliderSpacePointCloud(
    entt::registry const& reg,
    entt::entity collider,
    CContactSamples<TimeStep::Current> const& samples,
    ContactDetectionResult const& stageStart,
    VMatrix4x4r const& colliderFromCollidingT,
    Span<ContactCorrespondence::Pair const> missingSamples,
    Span<Real3> outPos) {
  auto const& colliderDiscretization =
      ecs::Get<CColliderPointCloudDiscretization const>(reg, collider);
  auto const& disp = ecs::Get<CFinalDisplacementRef<TimeStep::Current> const>(reg, collider).value;

  // The computation of collider-space positions for point-cloud colliders mimics the approach in
  // ComputePointCloudContactDetectionFields() in mochi_point_cloud_contact.cpp. Each collider
  // point defines a local reference system.
  colliderDiscretization.VisitCollider([&](auto const& disc) {
    using DiscretizationT = std::decay_t<decltype(disc)>;
    int constexpr kNumQuads = DiscretizationT::kNumQuads;

    for (int i = 0; i < missingSamples.size(); ++i) {
      auto const& [sampleIdx, contactIdx] = missingSamples[i];
      Vec4r const collidingSamplePos = ToSimd(samples.positions[sampleIdx], 1_r);
      int const cpIndex = stageStart.colliderFeatureIndices[contactIdx];
      int const elementIndex = cpIndex / kNumQuads;
      int const localQuadIndex = cpIndex % kNumQuads;
      auto const& element = disc.femElements[elementIndex];
      Vec4r const colliderPointPosition = details::InterpolateColliderPointPosition(
          element, localQuadIndex, disp, colliderDiscretization.dofsPerNode);
      Vec4r const collidingInColliderFrame =
          DotVecMat4x4(collidingSamplePos, colliderFromCollidingT) - colliderPointPosition;
      outPos[i] = ToReal3(collidingInColliderFrame);
    }
  });
}

// Both slices measure positions from the same origin, so they differ by the sample's displacement.
static void TransformToColliderSpaceRigid(
    StageDisplacement const& displacement,
    ContactDetectionResult const& stageStart,
    Span<ContactCorrespondence::Pair const> missingSamples,
    Span<Real3> outPos) {
  for (int i = 0; i < missingSamples.size(); ++i) {
    auto const& [sampleIdx, contactIdx] = missingSamples[i];
    outPos[i] = stageStart.posColliding[contactIdx] + displacement(sampleIdx);
  }
}

static void AddPerCollisionMissingStageStartContacts(
    entt::registry const& reg,
    entt::entity colliding,
    entt::entity collider,
    CContactSamples<TimeStep::Current> const& samples,
    Span<Real3 const> positionsStageStart,
    PreciseTransformRT const& worldFromColliding,
    TimeIntegratorState const& intState,
    ContactDetectionResult const& stageStart,
    Span<ContactCorrespondence::Pair const> missingSamples,
    ContactDetectionResult& current) {
  MOCHI_ASSERT_VERBOSE(
      NearEqual(stageStart.positionsOrigin, current.positionsOrigin),
      "Both slices should measure positions from the same origin.");

  // Identify collider type.
  bool const isMappedCollider = ecs::Has<CSdfMapping<TimeStep::Current>>(reg, collider);
  bool const isPointCloudCollider = ecs::Has<TagUsePointCloudContact>(reg, collider);

  auto const& rootCollider = ecs::Get<CRootTransform const>(reg, collider);
  PreciseTransformRT const worldFromCollider =
      GetContactRootTransform<TimeStep::Current>(intState, reg, collider, rootCollider);

  // Transform missing samples to collider space.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 1024 * sizeof(Real3));
  DynamicArray<Real3> posCollidingMissing(&allocator);
  int const numMissing = isize(missingSamples);
  posCollidingMissing.resize_noinit(numMissing);
  if (isMappedCollider) {
    TransformToColliderSpaceMapped(stageStart, missingSamples, posCollidingMissing);
  } else if (isPointCloudCollider) {
    TransformToColliderSpacePointCloud(
        reg,
        collider,
        samples,
        stageStart,
        ToVMatrix4x4Transpose(
            ToTransformRT(InvertAndCompose(worldFromCollider, worldFromColliding))),
        missingSamples,
        posCollidingMissing);
  } else {
    StageDisplacement const displacement(
        worldFromColliding,
        GetContactRootTransform<TimeStep::StageStart>(
            intState, reg, colliding, ecs::Get<CRootTransform const>(reg, colliding)),
        worldFromCollider,
        GetContactRootTransform<TimeStep::StageStart>(intState, reg, collider, rootCollider),
        samples.positions,
        positionsStageStart);
    TransformToColliderSpaceRigid(displacement, stageStart, missingSamples, posCollidingMissing);
  }

  // Reserve space for appending missing stage-start contacts.
  // Mapped colliders have per-contact Jacobians; rigid and point-cloud colliders share a single
  // Jacobian. Point-cloud colliders have integration weights and feature indices; others do not.
  // Mapped and point-cloud colliders have jacWorldFromDofs; rigid colliders do not.
  int const newSize = isize(current.sampleIndices) + numMissing;
  current.sampleIndices.reserve(newSize);
  current.posColliding.reserve(newSize);
  current.sdfInfo.val.reserve(newSize);
  current.sdfInfo.grad.reserve(newSize);
  current.posCollidingStageStart.reserve(newSize);
  current.sdfInfoStageStart.val.reserve(newSize);
  current.sdfInfoStageStart.grad.reserve(newSize);
  if (isMappedCollider) {
    current.jacColliderFromWorld.reserve(newSize);
    current.jacColliderFromWorldStageStart.reserve(newSize);
  } else if (current.sampleIndices.empty()) {
    // Rigid or point-cloud collider with no current contacts - initialize shared Jacobian.
    current.jacColliderFromWorld.resize_noinit(1);
    current.jacColliderFromWorld[0] = ToVMatrix3x3Transpose(worldFromCollider.rotation);
    current.jacColliderFromWorldStageStart.resize_noinit(1);
    current.jacColliderFromWorldStageStart[0] = stageStart.jacColliderFromWorld[0];
  }
  if (isPointCloudCollider) {
    current.colliderIntegrationWeights.reserve(newSize);
    current.colliderFeatureIndices.reserve(newSize);
  }
  if (isMappedCollider || isPointCloudCollider) {
    current.jacWorldFromDofs.reserve(newSize);
  }

  // If the current collision is empty, initialize shared data.
  if (current.sampleIndices.empty()) {
    current.isSdfGradUnitary = stageStart.isSdfGradUnitary;
    current.isNormalCollidingUnitary = stageStart.isNormalCollidingUnitary;
    current.ndofs = stageStart.ndofs;
  }

  // Append missing stage-start contacts.
  // As the point is not colliding, use the distance tolerance and the stage-start gradient.
  real const distanceTolerance = GetPairPenaltyThresholdDist(reg, colliding, collider);
  for (int i = 0; i < numMissing; ++i) {
    auto const& [sampleIdx, contactIdx] = missingSamples[i];
    current.sampleIndices.push_back(sampleIdx);
    current.posColliding.push_back(posCollidingMissing[i]);
    current.sdfInfo.val.push_back(distanceTolerance);
    current.sdfInfo.grad.push_back(stageStart.sdfInfo.grad[contactIdx]);
    current.posCollidingStageStart.push_back(stageStart.posColliding[contactIdx]);
    current.sdfInfoStageStart.val.push_back(stageStart.sdfInfo.val[contactIdx]);
    current.sdfInfoStageStart.grad.push_back(stageStart.sdfInfo.grad[contactIdx]);
    if (isMappedCollider) {
      current.jacColliderFromWorld.push_back(stageStart.jacColliderFromWorld[contactIdx]);
      current.jacColliderFromWorldStageStart.push_back(stageStart.jacColliderFromWorld[contactIdx]);
    }
    if (isPointCloudCollider) {
      current.colliderIntegrationWeights.push_back(
          stageStart.colliderIntegrationWeights[contactIdx]);
      current.colliderFeatureIndices.push_back(stageStart.colliderFeatureIndices[contactIdx]);
    }
    if (isMappedCollider || isPointCloudCollider) {
      current.jacWorldFromDofs.push_back(stageStart.jacWorldFromDofs[contactIdx]);
    }
  }
}

template <bool kIsSync>
static void AddMissingStageStartContacts(
    entt::registry const& reg,
    entt::entity colliding,
    CContactSamples<TimeStep::Current> const& samples,
    Span<Real3 const> positionsStageStart,
    PreciseTransformRT const& worldFromColliding,
    TimeIntegratorState const& intState,
    CActiveCollisions<kIsSync, TimeStep::StageStart> const& stageStartCollisions,
    CActiveCollisions<kIsSync, TimeStep::Current>& outCurrentCollisions,
    CContactCorrespondence<kIsSync>& correspondence) {
  int s = 0;
  for (int c = 0; c < isize(outCurrentCollisions) && s < isize(stageStartCollisions); ++c) {
    while (s < isize(stageStartCollisions) &&
           ColliderPartitionLess::GetKey(stageStartCollisions[s]) <
               ColliderPartitionLess::GetKey(outCurrentCollisions[c])) {
      ++s;
    }
    if (s < isize(stageStartCollisions) &&
        ColliderPartitionLess::GetKey(stageStartCollisions[s]) ==
            ColliderPartitionLess::GetKey(outCurrentCollisions[c])) {
      ContactDetectionResult const& stageStart = stageStartCollisions[s].collisionResult;
      ContactDetectionResult& current = outCurrentCollisions[c].collisionResult;

      // Identify stage-start contacts missing in current using correspondence lookup.
      Span<ContactCorrespondence::Pair const> missingSamples = correspondence.GetMissingSamples(
          stageStart.sampleIndices,
          stageStart.colliderFeatureIndices,
          current.sampleIndices,
          current.colliderFeatureIndices);
      if (!missingSamples.empty()) {
        AddPerCollisionMissingStageStartContacts(
            reg,
            colliding,
            outCurrentCollisions[c].colliderEntity,
            samples,
            positionsStageStart,
            worldFromColliding,
            intState,
            stageStart,
            missingSamples,
            current);
      }

      ++s;
    }
  }
}

template <bool kIsSync>
void mochi::AddStageStartCollisionDetection(
    entt::registry const& reg,
    entt::entity e,
    CContactSamples<TimeStep::Current> const& samples,
    CContactSamples<TimeStep::StageStart> const* samplesStageStartDeformable,
    CRootTransform const& root,
    CTimeIntegratorState const& intState,
    CActiveCollisions<kIsSync, TimeStep::StageStart> const& stageStartCollisions,
    CActiveCollisions<kIsSync, TimeStep::Current>& outCurrentCollisions,
    CContactCorrespondence<kIsSync>& correspondence) {
  PreciseTransformRT const worldFromColliding =
      GetContactRootTransform<TimeStep::Current>(intState, reg, e, root);
  AddMissingStageStartCollisions(stageStartCollisions, outCurrentCollisions);
  AddMissingStageStartContacts(
      reg,
      e,
      samples,
      samplesStageStartDeformable ? samplesStageStartDeformable->positions : samples.positions,
      worldFromColliding,
      intState,
      stageStartCollisions,
      outCurrentCollisions,
      correspondence);
}

// Explicit template instantiations
template void mochi::AddStageStartCollisionDetection</*kIsSync*/ false>(
    entt::registry const& reg,
    entt::entity e,
    CContactSamples<TimeStep::Current> const& samples,
    CContactSamples<TimeStep::StageStart> const* samplesStageStartDeformable,
    CRootTransform const& root,
    CTimeIntegratorState const& intState,
    CActiveCollisions</*kIsSync*/ false, TimeStep::StageStart> const& stageStartCollisions,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& outCurrentCollisions,
    CContactCorrespondence</*kIsSync*/ false>& correspondence);

template void mochi::AddStageStartCollisionDetection</*kIsSync*/ true>(
    entt::registry const& reg,
    entt::entity e,
    CContactSamples<TimeStep::Current> const& samples,
    CContactSamples<TimeStep::StageStart> const* samplesStageStartDeformable,
    CRootTransform const& root,
    CTimeIntegratorState const& intState,
    CActiveCollisions</*kIsSync*/ true, TimeStep::StageStart> const& stageStartCollisions,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current>& outCurrentCollisions,
    CContactCorrespondence</*kIsSync*/ true>& correspondence);
