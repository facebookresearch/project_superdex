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

#include "mochi_sleep.h"

#include "mochi_articulated_body.h"
#include "mochi_blended.h"
#include "mochi_capture.h"
#include "mochi_common_components.h"
#include "mochi_compound.h"
#include "mochi_constraint.h"
#include "mochi_contact.h"
#include "mochi_differentiable.h"
#include "mochi_ecs.h"
#include "mochi_ecs_utils.h"
#include "mochi_group.h"
#include "mochi_integration.h"
#include "mochi_island.h"
#include "mochi_rigid.h"
#include "mochi_rod.h"
#include "mochi_rod_pose.h"
#include "mochi_scene_recorder.h"
#include "mochi_shape.h"
#include "mochi_soft.h"
#include "mochi_step.h"

#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/span.h>

#include <algorithm>
#include <limits>

using namespace mochi;

void sleep::ValidateParams(
    entt::registry const& reg,
    SleepParamsInternal const& params,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.maxRestSpeed) && params.maxRestSpeed >= 0.0,
      error,
      "Maximum rest speed (maxRestSpeed) must be finite and non-negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.maxRestDisplacement) && params.maxRestDisplacement >= 0.0,
      error,
      "Maximum rest displacement (maxRestDisplacement) must be finite and non-negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.roundingNoiseSteps) && params.roundingNoiseSteps >= 0.0,
      error,
      "Rounding noise steps (roundingNoiseSteps) must be finite and non-negative.");
  MOCHI_ERROR_IF_NOT(
      params.minRestSteps >= 2,
      error,
      "Minimum rest steps (SleepParams::minRestSteps) must be at least 2.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.minRestTime) && params.minRestTime >= 0.0,
      error,
      "Minimum rest time (SleepParams::minRestTime) must be finite and "
      "non-negative.");
  MOCHI_ERROR_IF(
      params.canSleep && reg.try_ctx<TagDifferentiableScene const>() != nullptr,
      error,
      "Island sleeping (SleepParams::canSleep) is not supported in differentiable scenes.");
  MOCHI_ERROR_IF(
      params.canSleep && reg.try_ctx<TagIKScene const>() != nullptr,
      error,
      "Island sleeping (SleepParams::canSleep) is not supported in scenes owned by an IKSolver.");
}

void sleep::InitIsland(entt::registry& reg, entt::entity island) {
  reg.emplace<TagIslandIsAwake>(island);
  reg.emplace<CIslandSleepState>(island);
}

static void
CountRestSolve(SleepParamsInternal const& params, CIslandSleepState& state, double timeStep) {
  if (state.numConsecutiveRestSteps < params.minRestSteps) {
    ++state.numConsecutiveRestSteps;
  }
  state.consecutiveRestTime = Min(params.minRestTime, state.consecutiveRestTime + timeStep);
}

static void RestartRestWindow(CIslandSleepState& state) {
  state.numConsecutiveRestSteps = 0;
  state.consecutiveRestTime = 0.0;
}

static void ClearRestPose(CIslandSleepState& state) {
  state.restPose.clear();
}

static void ResetRestHistory(CIslandSleepState& state) {
  RestartRestWindow(state);
  ClearRestPose(state);
}

static void AddWakeUpRegionForStaticCollider(entt::registry& reg, entt::entity e) {
  // If the actor has a collider, then wake up dynamic actors that overlap its Aabb.
  // NOTE: This is a conservative heuristic. It may wake actors that would not actually interact
  // through contact.
  auto const* colliderInfo = ecs::TryGet<CColliderInfo const>(reg, e);
  auto const* root = ecs::TryGet<CRootTransform const>(reg, e);
  auto const* bounds = ecs::TryGet<CBoundingVolume const>(reg, e);
  auto const* contactParams = ecs::TryGet<CContactParams const>(reg, e);
  if (!colliderInfo || colliderInfo->type == ColliderType::None || !root || !bounds ||
      !contactParams) {
    return; // Cannot touch anything
  }
  // Same swept bounds as the broadphase uses for static colliders.
  reg.ctx<CWakeUpRequests>().regions.push_back(GetStaticColliderStepBounds(
      *root,
      *bounds,
      *contactParams,
      ecs::TryGet<CStaticPrescribedMotion const>(reg, e),
      GetStaticColliderStageFractionRange(reg)));
}

static void AddWakeUpRegionsForStaticDescendants(entt::registry& reg, entt::entity e) {
  auto const* members = ecs::TryGet<CGroupMembers const>(reg, e);
  if (!members) {
    return;
  }
  ForEachDescendant(reg, *members, [&](entt::entity child) {
    if (ecs::Has<TagStaticActor>(reg, child)) {
      AddWakeUpRegionForStaticCollider(reg, child);
    }
  });
}

void sleep::WakeUp(entt::registry& reg, entt::entity e) {
  if (!reg.ctx<CSleepParams const>().canSleep) {
    return;
  }
  // Tag islands even while a WakeAll is pending, which capture does not apply, so that a capture
  // before the step records the changed actors awake. A pending WakeAll covers the wake regions.
  bool const addRegions = !reg.ctx<CWakeUpRequests const>().wakeAll;
  if (ecs::Has<TagIsland>(reg, e)) {
    reg.emplace_or_replace<TagWakeUp>(e);
    return;
  }
  if (addRegions && ecs::Has<TagArticulatedActor>(reg, e)) {
    AddWakeUpRegionsForStaticDescendants(reg, e);
  }
  if (ecs::Has<TagStaticActor>(reg, e)) {
    if (addRegions) {
      AddWakeUpRegionForStaticCollider(reg, e);
    }
    // Static articulated links also belong to their articulation's island.
    if (auto const* memberInfo = ecs::TryGet<CIslandMemberInfo const>(reg, e)) {
      reg.emplace_or_replace<TagWakeUp>(memberInfo->island);
    }
    return;
  }
  if (auto const* memberInfo = ecs::TryGet<CIslandMemberInfo const>(reg, e)) {
    reg.emplace_or_replace<TagWakeUp>(memberInfo->island);
    return;
  }
  if (auto const* constraintInfo = ecs::TryGet<CConstraintInfo const>(reg, e)) {
    for (entt::entity actor : constraintInfo->actors) {
      // Wake the actor's island. Do not add wake regions for nested static links.
      if (auto const* memberInfo = ecs::TryGet<CIslandMemberInfo const>(reg, actor)) {
        reg.emplace_or_replace<TagWakeUp>(memberInfo->island);
      }
    }
  }
}

void sleep::WakeAll(entt::registry& reg) {
  reg.ctx<CWakeUpRequests>().wakeAll = true;
}

// Walks CIslandMembers, since CIslandDescendants may be out of date between steps.
void sleep::TagActorsOfIslands(
    entt::registry& reg,
    entt::sparse_set const& islands,
    DynamicArray<entt::entity>* outTagged) {
  auto const& tags = reg.storage<TagActorIsAwake>();
  auto const forEachUntagged = [&](auto&& fn) {
    for (entt::entity island : islands) {
      ForEachDescendant(reg, reg.get<CIslandMembers const>(island), [&](entt::entity e) {
        if (!tags.contains(e) && !compound::IsAutoCompound(reg, e)) {
          fn(e);
        }
      });
    }
  };
  size_t numUntagged = 0;
  forEachUntagged([&](entt::entity) { ++numUntagged; });
  if (numUntagged == 0) {
    return;
  }
  constexpr size_t kStackBytes = 256 * sizeof(entt::entity);
  MOCHI_FILO_STACK_ALLOCATOR(allocator, kStackBytes);
  DynamicArray<entt::entity> actors(&allocator);
  actors.reserve(numUntagged);
  forEachUntagged([&](entt::entity e) { actors.push_back(e); });
  std::ranges::sort(actors);
  for (entt::entity e : actors) {
    reg.emplace<TagActorIsAwake>(e);
  }
  if (outTagged) {
    outTagged->append(actors);
  }
}

void sleep::EnsureAllIslandsAwake(entt::registry& reg) {
  if (reg.storage<TagIslandIsAwake>().size() == reg.storage<TagIsland>().size()) {
    return;
  }
  TagActorsOfIslands(reg, reg.storage<TagIsland>());
  for (entt::entity island : reg.view<TagIsland>(entt::exclude<TagIslandIsAwake>)) {
    reg.emplace<TagIslandIsAwake>(island);
  }
}

static void EmplaceTagWakeUpOnOverlappingIslands(entt::registry& reg, Span<Aabb const> regions) {
  for (auto&& [e, stepBounds, memberInfo] :
       reg.view<CConservativeStepBounds const, CIslandMemberInfo const>().each()) {
    if (ecs::Has<TagWakeUp>(reg, memberInfo.island)) {
      continue;
    }
    for (Aabb const& region : regions) {
      if (HasOverlap(stepBounds.worldAabb, region)) {
        reg.emplace<TagWakeUp>(memberInfo.island);
        break;
      }
    }
  }
}

// Tag every island that must wake up.
static void GatherWakeRequests(entt::registry& reg) {
  auto const& requests = reg.ctx<CWakeUpRequests const>();
  if (requests.wakeAll) {
    for (entt::entity island : reg.view<TagIsland>()) {
      reg.emplace_or_replace<TagWakeUp>(island);
    }
  } else if (!requests.regions.empty()) {
    EmplaceTagWakeUpOnOverlappingIslands(reg, MakeConstSpan(requests.regions));
  }
}

void sleep::GatherWakeRequestsBeforeBroadphase(entt::registry& reg) {
  auto& requests = reg.ctx<CWakeUpRequests>();
  // Also wakes the islands that merge into a forced global island after the broadphase.
  if (requests.wakeAll || island::WillMergeIntoGlobalIsland(reg)) {
    for (entt::entity island : reg.view<TagIsland>(entt::exclude<TagWakeUp>)) {
      reg.emplace<TagWakeUp>(island);
    }
    return;
  }
  if (!requests.regions.empty()) {
    EmplaceTagWakeUpOnOverlappingIslands(reg, MakeConstSpan(requests.regions));
    requests.regions.clear();
  }
  for (entt::entity island :
       reg.view<TagIslandCompositionChanged>(entt::exclude<TagIslandIsAwake, TagWakeUp>)) {
    reg.emplace<TagWakeUp>(island);
  }
}

// True if any actor in the island cannot sleep, including compounds and static articulated links.
[[nodiscard]] static bool HasActorThatCannotSleep(
    entt::registry const& reg,
    CIslandDescendants const& descendants) {
  auto const& cannotSleep = reg.storage<TagCannotSleep>();
  return !cannotSleep.empty() && std::ranges::any_of(descendants.actors, [&](entt::entity e) {
    return cannotSleep.contains(e);
  });
}

// True if the island goes to sleep on request: every dynamic actor in it requested sleep, and every
// actor in it can sleep. Compounds need no request, so articulations and automatic compounds
// qualify if their members requested it.
[[nodiscard]] static bool ShouldSleepOnRequest(
    entt::registry const& reg,
    CIslandDescendants const& descendants) {
  if (HasActorThatCannotSleep(reg, descendants)) {
    return false;
  }
  auto const& requested = reg.storage<TagSleepRequested>();
  bool hasRequest = false;
  for (entt::entity e : descendants.actors) {
    if (ecs::Has<TagCompoundActor>(reg, e) || ecs::Has<TagStaticActor>(reg, e)) {
      continue;
    }
    if (!requested.contains(e)) {
      return false;
    }
    hasRequest = true;
  }
  return hasRequest;
}

// Sleep requests are ignored where islands cannot sleep. Quasistatic steps also ignore them.
[[nodiscard]] static bool CanHonorSleepRequests(entt::registry const& reg) {
  return !reg.storage<TagSleepRequested>().empty() && reg.ctx<CSleepParams const>().canSleep &&
      !reg.try_ctx<TagSceneRecordingEnabled>();
}

// Wake the tagged islands and restart their quiet windows. Sleep requests win over the wake
// requests made before the step, so islands that go to sleep on request are left for PreStep, which
// puts them to sleep. This keeps capturing, which applies wakes early, from changing the outcome.
void sleep::ApplyTaggedWakeRequests(entt::registry& reg) {
  if (CanHonorSleepRequests(reg)) {
    // Removing the current entity does not invalidate the view's iteration.
    for (auto&& [island, descendants] : reg.view<TagWakeUp, CIslandDescendants const>().each()) {
      if (ShouldSleepOnRequest(reg, descendants)) {
        reg.remove<TagWakeUp>(island);
      }
    }
  }
  TagActorsOfIslands(reg, reg.storage<TagWakeUp>());
  for (auto&& [island, state] : reg.view<TagWakeUp, CIslandSleepState>().each()) {
    ResetRestHistory(state);
    reg.emplace_or_replace<TagIslandIsAwake>(island);
  }
  reg.clear<TagWakeUp>();
}

static void ApplyWakeRequests(entt::registry& reg) {
  sleep::ApplyTaggedWakeRequests(reg);
  auto& requests = reg.ctx<CWakeUpRequests>();
  requests.wakeAll = false;
  requests.regions.clear();
}

// Parks a sleeping actor in a steady state that the per-actor step systems would leave unchanged.
// Its step bounds are parked separately, once its CBoundingVolume is up to date.
static void PutActorToSleep(entt::registry& reg, entt::entity e) {
  if (auto* convergence = ecs::TryGet<CConvergenceStatus>(reg, e)) {
    convergence->stageStatus = ConvergenceStatus::None;
    convergence->stepStatus = ConvergenceStatus::None;
  }
  integration::ParkAtRest(reg, e);
  if (auto* stepBounds = ecs::TryGet<CConservativeStepBounds>(reg, e)) {
    stepBounds->maxGeometrySpeed = 0_r;
  }
  // Caches that are otherwise updated only by a solve or by preparing the island for one, which a
  // sleep request can skip after the actor's state was set through the API.
  if (ecs::Has<TagArticulatedActor>(reg, e)) {
    articulated::compound::SyncLinkVelocities(reg, e);
  }
  ecs::TryInvokeOnEntity(&soft::UpdateRigidTransformEval, reg, e);
}

static bool HasDynamicStepBounds(entt::registry const& reg, entt::entity e) {
  return ecs::Has<CConservativeStepBounds>(reg, e) && !ecs::Has<TagStaticActor>(reg, e);
}

// Puts the tagged actors of sleeping islands to sleep and removes their TagActorIsAwake, in storage
// order, which a restore reproduces.
static void UntagActorsOfSleepingIslands(entt::registry& reg) {
  auto const& awakeIslands = reg.storage<TagIslandIsAwake>();
  // Removing the current entity does not invalidate the view's iteration.
  for (entt::entity e : reg.view<TagActorIsAwake>()) {
    auto const* memberInfo = ecs::TryGet<CIslandMemberInfo const>(reg, e);
    if (memberInfo && !awakeIslands.contains(memberInfo->island)) {
      PutActorToSleep(reg, e);
      if (HasDynamicStepBounds(reg, e)) {
        ParkConservativeStepBounds(reg, e);
      }
      reg.remove<TagActorIsAwake>(e);
    }
  }
}

#if MOCHI_ASSERT_VERBOSE_ENABLED
static void CheckActorAwakeTags(entt::registry const& reg) {
  auto const& awakeIslands = reg.storage<TagIslandIsAwake>();
  for (auto&& [e, memberInfo] : reg.view<CIslandMemberInfo const>().each()) {
    MOCHI_ASSERT_VERBOSE(
        ecs::Has<TagActorIsAwake>(reg, e) ==
            (awakeIslands.contains(memberInfo.island) && !compound::IsAutoCompound(reg, e)),
        "TagActorIsAwake should mark the members of awake islands.");
  }
}
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

// Largest coordinate magnitude [m] in an axis-aligned box.
[[nodiscard]] static real MaxAbsCoordinate(Aabb const& aabb) {
  auto const lo = aabb.VGetMin();
  auto const hi = aabb.VGetMax();
  // The w lanes hold 1, so reduce over x, y and z only.
  return HMax<3>(Max(Abs(lo), Abs(hi)));
}

// The inertia of an actor with mass but no shape, or null for any other actor. Such an articulated
// link has a point at its origin for bounds, which can stay still while its mass moves, e.g. on the
// axis of a revolute joint, so the rest checks judge the motion of its mass instead. Massless links
// without a shape, such as intermediate joint frames, cannot move anything on their own, so they
// are judged by their bounds.
[[nodiscard]] static RigidBodyInertia const* TryGetShapelessInertia(
    entt::registry const& reg,
    entt::entity e) {
  if (ecs::Has<CShape>(reg, e)) {
    return nullptr;
  }
  auto const* inertia = ecs::TryGet<CRigidBodyInertia const>(reg, e);
  return inertia && inertia->GetMass() > 0_r ? inertia : nullptr;
}

// World-space box whose coordinates set the actor's rounding noise: tight bounds of its current
// geometry, not padded for the next step like CConservativeStepBounds, so the rounding noise
// allowance does not grow with it. For an actor with mass but no shape, the box is centered on its
// center of mass with half-extents of the root-mean-square distance of its mass from it, which is
// at least its radius of gyration about any axis. Invalid inertia can make its square negative.
[[nodiscard]] static Aabb GetGeometryWorldAabb(entt::registry const& reg, entt::entity e) {
  TransformRT const& worldFromLocal = reg.get<CRootTransform const>(e).GetWorldFromLocal();
  if (auto const* inertia = TryGetShapelessInertia(reg, e)) {
    Vec4r const com = worldFromLocal.TransformPoint(inertia->GetCenterOfMassLocal());
    auto const radius =
        Broadcast<Vec4r>(Sqrt(Abs(Trace3x3(inertia->GetSecondMomentLocal())) / inertia->GetMass()));
    return Aabb{com - radius, com + radius};
  }
  return GetAabb(TransformShape(worldFromLocal, reg.get<CBoundingVolume const>(e).localShape));
}

// Distance [m] that rounding noise can move the actor's geometry.
[[nodiscard]] static real
GetRoundingNoise(real roundingNoiseSteps, entt::registry const& reg, entt::entity e) {
  return roundingNoiseSteps * std::numeric_limits<real>::epsilon() *
      MaxAbsCoordinate(GetGeometryWorldAabb(reg, e));
}

// True if the actor's state is the output of a solve that did not diverge. Actors that were asleep,
// were just created, or had their state overwritten through the API report ConvergenceStatus::None.
[[nodiscard]] static bool WasSolved(CConvergenceStatus const& convergence) {
  return convergence.stepStatus == ConvergenceStatus::Converged ||
      convergence.stepStatus == ConvergenceStatus::Stopped;
}

// Island sleep compares each actor's geometry against its rest pose, recorded at the first rest
// step of a rest window: its root transform, which the generic code records, plus whatever else the
// actor type needs to bound how far its geometry moved. The blocks below hold the code specific to
// each actor type.

namespace mochi::deformable {
namespace {

// Change of a deformable actor's root frame since its rest pose.
struct RootFrameChange {
  // Translation of the root frame, in the current root frame: R1^T (t1 - t0).
  Real3 localShift = {};
  // Rotation angle [rad] of the root frame, in [0, pi].
  real angle = 0_r;
};

// Local positions [m] of a soft or shell actor's geometry, 3 values per point.
struct GeometryPositions {
  Span<real const> nodes;
  Span<real const> contactSkin;
};

} // namespace

// Recentering can move and rotate the root frame and transform the local positions to match, so
// world positions are bounded by
//   |x1 - x0| <= |p1 - p0 + R1^T (t1 - t0)| + angle(R0^T R1) |p0|,
// where p0 and p1 are a point's local positions and |p0| is at most the rest pose's local bounds
// radius.
[[nodiscard]] static RootFrameChange GetRootFrameChange(
    TransformRT const& restRoot,
    TransformRT const& currentRoot) {
  RootFrameChange change{
      .localShift = currentRoot.TransformDirectionInverse(
          currentRoot.GetTranslation() - restRoot.GetTranslation())};
  Quaternion const rotation = Conjugate(restRoot.GetRotation()) * currentRoot.GetRotation();
  if (!(rotation == Quaternion::Identity())) {
    Real3 axis;
    rotation.ToAxisAngle(&axis, &change.angle);
    change.angle = Min(Abs(change.angle), 2_r * kPI - Abs(change.angle));
  }
  return change;
}

// Distance [m] from the root frame's origin to the farthest corner of the local bounds.
[[nodiscard]] static real GetLocalBoundsRadius(CBoundingVolume const& bounds) {
  Aabb const localBounds = GetAabb(bounds.localShape);
  Real3 const lo = localBounds.GetMin();
  Real3 const hi = localBounds.GetMax();
  real radiusSqr = 0_r;
  for (int i = 0; i < 3; ++i) {
    real const farthest = Max(Abs(lo[i]), Abs(hi[i]));
    radiusSqr += farthest * farthest;
  }
  return Sqrt(radiusSqr);
}

// Largest distance [m] between rest and current local positions, laid out with `stride` values per
// point, after adding `localShift`.
[[nodiscard]] static real ComputeMaxLocalDisplacement(
    Span<real const> rest,
    Span<real const> current,
    int stride,
    Real3 const& localShift) {
  MOCHI_ASSERT_VERBOSE(rest.size() == current.size());
  real maxDistanceSqr = 0_r;
  for (int i = 0; i + kSpaceDim3 <= isize(current); i += stride) {
    Real3 const delta = localShift +
        Real3{current[i] - rest[i], current[i + 1] - rest[i + 1], current[i + 2] - rest[i + 2]};
    maxDistanceSqr = Max(maxDistanceSqr, NormSqr(delta));
  }
  return Sqrt(maxDistanceSqr);
}

// The geometry that bounds maxGeometrySpeed: skinned actors use their skinned layer. Otherwise
// skin-only actors use their contact skin, and colliders also use their nodes. The bounds update
// has computed the contact skin from the current pose.
[[nodiscard]] static GeometryPositions GetGeometryPositions(
    entt::registry const& reg,
    entt::entity e) {
  if (auto const* skinned =
          reg.try_get<
              CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned> const>(e)) {
    return {.nodes = skinned->value.GetConstSpan()};
  }
  auto const* displacement = reg.try_get<CDisplacementSlice<real, TimeStep::Current> const>(e);
  if (!displacement) {
    return {};
  }
  auto const* contactSkin = reg.all_of<TagUseDeformableContactSkin>(e)
      ? reg.try_get<CDeformedContactSkinNodes const>(e)
      : nullptr;
  auto const* collider = reg.try_get<CColliderInfo const>(e);
  bool const isCollider = collider && collider->type != ColliderType::None;
  return {
      .nodes = isCollider || !contactSkin ? displacement->value.GetConstSpan() : Span<real const>{},
      .contactSkin = contactSkin ? MakeConstSpan(contactSkin->positions) : Span<real const>{}};
}

// Number of values that AppendRestPose appends for a soft or shell actor.
[[nodiscard]] static size_t GetRestPoseSize(entt::registry const& reg, entt::entity e) {
  GeometryPositions const positions = GetGeometryPositions(reg, e);
  return 1 + positions.nodes.size() + positions.contactSkin.size();
}

// Appends the local bounds radius and the local positions of the actor's geometry.
static void AppendRestPose(entt::registry const& reg, entt::entity e, DynamicArray<real>& out) {
  GeometryPositions const positions = GetGeometryPositions(reg, e);
  out.push_back(GetLocalBoundsRadius(reg.get<CBoundingVolume const>(e)));
  out.append(positions.nodes);
  out.append(positions.contactSkin);
}

// Upper bound on the distance [m] that a point of the actor's geometry moved since `restPose`.
[[nodiscard]] static real ComputeMaxGeometryDisplacement(
    entt::registry const& reg,
    entt::entity e,
    TransformRT const& restRoot,
    TransformRT const& currentRoot,
    Span<real const> restPose) {
  GeometryPositions const positions = GetGeometryPositions(reg, e);
  RootFrameChange const change = GetRootFrameChange(restRoot, currentRoot);
  real const restRadius = restPose[0];
  Span<real const> const restNodes = restPose.subspan(1, positions.nodes.size());
  Span<real const> const restSkin =
      restPose.subspan(1 + positions.nodes.size(), positions.contactSkin.size());
  real const maxLocalDistance = Max(
      ComputeMaxLocalDisplacement(restNodes, positions.nodes, kSpaceDim3, change.localShift),
      ComputeMaxLocalDisplacement(restSkin, positions.contactSkin, kSpaceDim3, change.localShift));
  return maxLocalDistance + change.angle * restRadius;
}

} // namespace mochi::deformable

namespace mochi::rigid {

// Magnitude of a local rotation vector [rad] times the radius of gyration about its axis: an
// upper bound on the root-mean-square distance [m] that the rotation moves the mass. Invalid
// inertia, which is accepted with a warning, can make the quadratic form negative, and so can
// rounding for singular inertia. Its magnitude still measures the motion.
[[nodiscard]] static real GetRotationAtRadiusOfGyration(
    RigidBodyInertia const& inertia,
    Vec4r localRotation) {
  real const moment =
      Dot<3>(localRotation, DotVecMat3x3(localRotation, inertia.GetMomentOfInertiaLocal()));
  return Sqrt(Abs(moment) / inertia.GetMass());
}

// Speed [m/s] of the mass of an actor with mass but no shape.
[[nodiscard]] static real ComputeMassSpeed(
    RigidBodyInertia const& inertia,
    TransformRT const& worldFromLocal,
    RigidBodyVel const& vel) {
  // gradientT = (G R)^T, so its second-moment contraction includes the symmetric finite-step
  // rotation velocity as well as omega.
  VMatrix3x3r const gradientT = Dot3x3(
      ToVMatrix3x3(Conjugate(worldFromLocal.GetRotation())),
      vel.GetFiniteRotationVelocityGradientT());
  real const rotationSpeedSqr =
      Colon3x3(gradientT, Dot3x3(inertia.GetSecondMomentLocal(), gradientT)) / inertia.GetMass();
  return Norm<3>(vel.GetVCom()) + Sqrt(Abs(rotationSpeedSqr));
}

// Distance [m] that the mass of an actor with mass but no shape moved since its rest root
// transform.
[[nodiscard]] static real ComputeMassDisplacement(
    RigidBodyInertia const& inertia,
    TransformRT const& restRoot,
    TransformRT const& currentRoot) {
  Vec4r const com = inertia.GetCenterOfMassLocal();
  real const comDistance = Norm<3>(currentRoot.TransformPoint(com) - restRoot.TransformPoint(com));
  Quaternion const rotation = Conjugate(restRoot.GetRotation()) * currentRoot.GetRotation();
  return comDistance + GetRotationAtRadiusOfGyration(inertia, rotation.VToRotationVector());
}

// Largest distance [m] that a point of the actor's local bounds moved since its rest root
// transform, or the distance its mass moved if it has mass but no shape. Rigid bodies and
// articulated links need nothing else in their rest pose.
[[nodiscard]] static real ComputeMaxGeometryDisplacement(
    entt::registry const& reg,
    entt::entity e,
    TransformRT const& restRoot,
    TransformRT const& currentRoot) {
  if (auto const* inertia = TryGetShapelessInertia(reg, e)) {
    return ComputeMassDisplacement(*inertia, restRoot, currentRoot);
  }
  Aabb const localBounds = GetAabb(reg.get<CBoundingVolume const>(e).localShape);
  Real3 const lo = localBounds.GetMin();
  Real3 const hi = localBounds.GetMax();
  real maxDistanceSqr = 0_r;
  // The displacement is affine in the point, so its largest norm over the box is at a corner.
  for (int corner = 0; corner < 8; ++corner) {
    Real3 const p{
        (corner & 1) ? hi[0] : lo[0], (corner & 2) ? hi[1] : lo[1], (corner & 4) ? hi[2] : lo[2]};
    maxDistanceSqr =
        Max(maxDistanceSqr, NormSqr(currentRoot.TransformPoint(p) - restRoot.TransformPoint(p)));
  }
  return Sqrt(maxDistanceSqr);
}

} // namespace mochi::rigid

namespace mochi::rod {
namespace {

// Local positions [m] of a rod's geometry.
struct GeometryPositions {
  Span<real const> centerline; // fem::kNumRodFields values per node
  Span<Real3 const> frameAxes;
  Span<real const> contactSkin; // 3 values per node
};

} // namespace

// Radius of gyration [m] of the rod's cross-section about its axis. The rod's mass, moving at this
// radius times its twist rate, has the kinetic energy of its twist.
[[nodiscard]] static real GetTwistRadius(CRodMaterialParams const& material) {
  MOCHI_ASSERT_VERBOSE(material.linearDensity > 0_r);
  return Sqrt(material.linearRotationalInertia / material.linearDensity);
}

// Largest speed [m/s] at which twist moves the rod's material, at its twist radius, given its DoF
// velocities. Only physical element twist rates count, so an open rod's padding twist DoF is
// ignored.
[[nodiscard]] static real ComputeMaxTwistSpeed(
    CRodMaterialParams const& material,
    CPolylineMesh const& polylineMesh,
    ColumnVectorView<real const> velocity) {
  real maxTwistRate = 0_r;
  for (int element = 0; element < polylineMesh.NumElements(); ++element) {
    maxTwistRate =
        Max(maxTwistRate, Abs(velocity[element * fem::kNumRodFields + fem::kRodThetaDofOffset]));
  }
  return GetTwistRadius(material) * maxTwistRate;
}

// Like maxGeometrySpeed: the contact skin, whose positions include twist, or the centerline. Rods
// without a skin also have their element frame axes, which hold their accumulated twist. A
// point-cloud collider also exposes the centerline of a rod with a skin. The bounds update has
// computed the skin from the current pose.
[[nodiscard]] static GeometryPositions GetGeometryPositions(
    entt::registry const& reg,
    entt::entity e) {
  RodPose const& pose = reg.get<CRodPose<TimeStep::Current> const>(e).value;
  auto const* contactSkin = reg.all_of<TagUseDeformableContactSkin>(e)
      ? reg.try_get<CDeformedContactSkinNodes const>(e)
      : nullptr;
  bool const hasCenterline = !contactSkin || reg.all_of<CPointCloudColliderParams>(e);
  return {
      .centerline = hasCenterline ? pose.displacements.GetConstSpan() : Span<real const>{},
      .frameAxes = contactSkin ? Span<Real3 const>{} : MakeConstSpan(pose.frameAxes),
      .contactSkin = contactSkin ? MakeConstSpan(contactSkin->positions) : Span<real const>{}};
}

// Number of values that AppendRestPose appends for a rod.
[[nodiscard]] static size_t GetRestPoseSize(entt::registry const& reg, entt::entity e) {
  GeometryPositions const positions = GetGeometryPositions(reg, e);
  return 1 + positions.centerline.size() + kSpaceDim3 * positions.frameAxes.size() +
      positions.contactSkin.size();
}

// Appends the local bounds radius, the local positions of the rod's geometry and, for rods without
// a skin, the frame axes.
static void AppendRestPose(entt::registry const& reg, entt::entity e, DynamicArray<real>& out) {
  GeometryPositions const positions = GetGeometryPositions(reg, e);
  out.push_back(deformable::GetLocalBoundsRadius(reg.get<CBoundingVolume const>(e)));
  out.append(positions.centerline);
  out.append(Flatten(positions.frameAxes));
  out.append(positions.contactSkin);
}

// Upper bound on the distance [m] that a point of the rod's geometry moved since `restPose`, like
// for other deformable actors. Like the speed check, rods without a skin add the motion of their
// material from the change of their frame axes, at their twist radius.
[[nodiscard]] static real ComputeMaxGeometryDisplacement(
    entt::registry const& reg,
    entt::entity e,
    TransformRT const& restRoot,
    TransformRT const& currentRoot,
    Span<real const> restPose) {
  GeometryPositions const positions = GetGeometryPositions(reg, e);
  Span<real const> const frameAxes = Flatten(positions.frameAxes);
  deformable::RootFrameChange const change = deformable::GetRootFrameChange(restRoot, currentRoot);
  real const restRadius = restPose[0];
  size_t offset = 1;
  auto const readRestPose = [&](size_t size) {
    Span<real const> const values = restPose.subspan(offset, size);
    offset += size;
    return values;
  };
  Span<real const> const restCenterline = readRestPose(positions.centerline.size());
  Span<real const> const restFrameAxes = readRestPose(frameAxes.size());
  Span<real const> const restSkin = readRestPose(positions.contactSkin.size());

  real const maxLocalDistance =
      Max(deformable::ComputeMaxLocalDisplacement(
              restCenterline, positions.centerline, fem::kNumRodFields, change.localShift),
          deformable::ComputeMaxLocalDisplacement(
              restSkin, positions.contactSkin, kSpaceDim3, change.localShift));
  real maxDistance = maxLocalDistance + change.angle * restRadius;
  if (!frameAxes.empty()) {
    real const maxAxisChange =
        deformable::ComputeMaxLocalDisplacement(restFrameAxes, frameAxes, kSpaceDim3, Real3{});
    // The unit axes also turn with the root frame.
    maxDistance +=
        GetTwistRadius(reg.get<CRodMaterialParams const>(e)) * (maxAxisChange + change.angle);
  }
  return maxDistance;
}

} // namespace mochi::rod

// Speed [m/s] of the actor's geometry judged by the speed check: its maxGeometrySpeed, plus the
// twist speed of rods without a contact skin. Twist moves a rod's material without moving its
// centerline, while a contact skin's speed already includes it. Actors with mass but no shape are
// judged by the speed of their mass instead. This is the only part of the speed check that depends
// on actor types.
[[nodiscard]] static real GetJudgedSpeed(
    entt::registry const& reg,
    entt::entity e,
    CConservativeStepBounds const& conservativeStepBounds) {
  if (auto const* inertia = TryGetShapelessInertia(reg, e)) {
    // The state shift has already moved the solve's final velocities to the previous step.
    return rigid::ComputeMassSpeed(
        *inertia,
        ecs::Get<CRootTransform const>(reg, e).GetWorldFromLocal(),
        ecs::Get<CRigidVel<TimeStep::Previous> const>(reg, e).value);
  }
  real speed = conservativeStepBounds.maxGeometrySpeed;
  if (reg.all_of<TagRodActor>(e) && !reg.all_of<TagUseDeformableContactSkin>(e)) {
    // The state shift has already moved the solve's final velocities to the previous step.
    speed += rod::ComputeMaxTwistSpeed(
        reg.get<CRodMaterialParams const>(e),
        reg.get<CPolylineMesh const>(e),
        reg.get<CVelocitySlice<real, TimeStep::Previous> const>(e).value);
  }
  return speed;
}

// Calls `visit(e, conservativeStepBounds)` for each actor whose speed is judged, in a stable order,
// until it returns false.
template <typename Visit>
static void ForEachJudgedActor(
    entt::registry const& reg,
    CIslandDescendants const& descendants,
    Visit&& visit) {
  auto const& conservativeStepBoundsStorage = reg.storage<CConservativeStepBounds>();
  auto const& tagStaticActorStorage = reg.storage<TagStaticActor>();
  for (entt::entity e : descendants.actors) {
    // Every geometry owner has CConservativeStepBounds. Static articulated links have it too, but
    // their speeds are not updated.
    auto const* conservativeStepBounds = ecs::TryGet(conservativeStepBoundsStorage, e);
    if (!conservativeStepBounds || tagStaticActorStorage.contains(e)) {
      continue;
    }
    if (!visit(e, *conservativeStepBounds)) {
      return;
    }
  }
}

[[nodiscard]] static bool AreAllActorsAtRest(
    entt::registry const& reg,
    CIslandDescendants const& descendants,
    SleepParamsInternal const& params,
    double timeStep) {
  auto const& convergenceStatusStorage = reg.storage<CConvergenceStatus>();
  MOCHI_ASSERT_VERBOSE(timeStep > 0.0);
  real const threshold = StaticCast<real>(params.maxRestSpeed);
  // Rounding noise speed [1/s] of a coordinate of 1 m.
  real const roundingSpeedPerMeter = StaticCast<real>(params.roundingNoiseSteps) *
      std::numeric_limits<real>::epsilon() / StaticCast<real>(timeStep);
  bool atRest = true;
  ForEachJudgedActor(
      reg, descendants, [&](entt::entity e, CConservativeStepBounds const& conservativeStepBounds) {
        // Only the output of a solve that did not diverge can be at rest. The threshold is raised
        // to the rounding noise of the actor's coordinates over one time step. NaN fails every
        // comparison.
        real const speed = GetJudgedSpeed(reg, e, conservativeStepBounds);
        atRest = WasSolved(convergenceStatusStorage.get(e)) && speed >= 0_r &&
            (speed <= threshold ||
             speed <= roundingSpeedPerMeter * MaxAbsCoordinate(GetGeometryWorldAabb(reg, e)));
        return atRest;
      });
  return atRest;
}

// Judge each awake island's last solve, now that CConservativeStepBounds::maxGeometrySpeed has been
// computed from its final velocities. The time has already advanced, so the last solve's time step
// is DeltaTimePrev(). Islands with an actor that cannot sleep are never at rest.
static void JudgeLastSolves(entt::registry& reg) {
  auto const& params = reg.ctx<CSleepParams const>();
  if (!params.canSleep) {
    return;
  }
  auto const& time = reg.ctx<CSceneTime const>();
  double const timeStep = time.DeltaTimePrev();
  // Quasi-static (infinite) solves have no speed, and speeds are not updated before a quasi-static
  // step.
  bool const areSpeedsValid = timeStep > 0.0 && IsFinite(timeStep) && IsFinite(time.DeltaTime());
  for (auto&& [island, state, descendants] :
       reg.view<CIslandSleepState, CIslandDescendants const, TagIslandIsAwake const>().each()) {
    if (areSpeedsValid && !HasActorThatCannotSleep(reg, descendants) &&
        AreAllActorsAtRest(reg, descendants, params, timeStep)) {
      CountRestSolve(params, state, timeStep);
    } else {
      ResetRestHistory(state);
    }
  }
}

static constexpr int kNumTransformValues = 7; // XYZ translation + XYZW quaternion

static void AppendTransform(TransformRT const& transform, DynamicArray<real>& out) {
  Real3 const translation = transform.GetTranslation();
  Real4 const rotation = transform.GetRotation().ToReal4();
  out.append(MakeConstSpan(translation));
  out.append(MakeConstSpan(rotation));
}

[[nodiscard]] static TransformRT ReadTransform(Span<real const> values) {
  return TransformRT{
      Quaternion{Real4{values[3], values[4], values[5], values[6]}},
      Real3{values[0], values[1], values[2]}};
}

// The rest pose of an actor's geometry beyond its root transform, and the comparison against it,
// are the only parts of the displacement check that depend on actor types.
[[nodiscard]] static size_t GetRestPoseSize(entt::registry const& reg, entt::entity e) {
  if (reg.all_of<TagRigidActor>(e)) {
    return 0;
  }
  if (reg.all_of<TagRodActor>(e)) {
    return rod::GetRestPoseSize(reg, e);
  }
  return deformable::GetRestPoseSize(reg, e);
}

static void AppendRestPose(entt::registry const& reg, entt::entity e, DynamicArray<real>& out) {
  if (reg.all_of<TagRigidActor>(e)) {
    return;
  }
  if (reg.all_of<TagRodActor>(e)) {
    rod::AppendRestPose(reg, e, out);
    return;
  }
  deformable::AppendRestPose(reg, e, out);
}

[[nodiscard]] static real ComputeMaxGeometryDisplacement(
    entt::registry const& reg,
    entt::entity e,
    TransformRT const& restRoot,
    TransformRT const& currentRoot,
    Span<real const> restPose) {
  if (reg.all_of<TagRigidActor>(e)) {
    return rigid::ComputeMaxGeometryDisplacement(reg, e, restRoot, currentRoot);
  }
  if (reg.all_of<TagRodActor>(e)) {
    return rod::ComputeMaxGeometryDisplacement(reg, e, restRoot, currentRoot, restPose);
  }
  return deformable::ComputeMaxGeometryDisplacement(reg, e, restRoot, currentRoot, restPose);
}

// Records, for each judged actor, its root transform followed by the rest of its rest pose.
static void RecordRestPose(
    entt::registry const& reg,
    CIslandDescendants const& descendants,
    CIslandSleepState& state) {
  size_t size = 0;
  ForEachJudgedActor(reg, descendants, [&](entt::entity e, CConservativeStepBounds const&) {
    size += kNumTransformValues + GetRestPoseSize(reg, e);
    return true;
  });
  auto& out = state.restPose;
  out.clear();
  out.reserve(size);
  ForEachJudgedActor(reg, descendants, [&](entt::entity e, CConservativeStepBounds const&) {
    AppendTransform(reg.get<CRootTransform const>(e).GetWorldFromLocal(), out);
    AppendRestPose(reg, e, out);
    return true;
  });
  MOCHI_ASSERT_VERBOSE(out.size() == size, "Rest pose size mismatch.");
}

// Makes the current rest solve the first of a new window: records the rest pose at its end, and
// counts the solve as a rest step but not its duration, so that minRestTime covers the motion that
// the comparison sees.
static void StartRestWindow(
    entt::registry const& reg,
    CIslandDescendants const& descendants,
    CIslandSleepState& state) {
  RecordRestPose(reg, descendants, state);
  state.numConsecutiveRestSteps = 1;
  state.consecutiveRestTime = 0.0;
}

// True if no point of any actor moved farther than the threshold, or than its rounding noise, since
// RecordRestPose.
[[nodiscard]] static bool AreAllActorsAtRestPose(
    entt::registry const& reg,
    CIslandDescendants const& descendants,
    Span<real const> restPose,
    SleepParamsInternal const& params) {
  real const threshold = StaticCast<real>(params.maxRestDisplacement);
  real const roundingNoiseSteps = StaticCast<real>(params.roundingNoiseSteps);
  bool atRest = true;
  size_t offset = 0;
  ForEachJudgedActor(reg, descendants, [&](entt::entity e, CConservativeStepBounds const&) {
    size_t const actorRestPoseSize = GetRestPoseSize(reg, e);
    // A different layout means the actor changed; record again.
    if (offset + kNumTransformValues + actorRestPoseSize > restPose.size()) {
      atRest = false;
      return false;
    }
    TransformRT const restRoot = ReadTransform(restPose.subspan(offset, kNumTransformValues));
    real const displacement = ComputeMaxGeometryDisplacement(
        reg,
        e,
        restRoot,
        reg.get<CRootTransform const>(e).GetWorldFromLocal(),
        restPose.subspan(offset + kNumTransformValues, actorRestPoseSize));
    offset += kNumTransformValues + actorRestPoseSize;
    atRest = displacement <= Max(threshold, GetRoundingNoise(roundingNoiseSteps, reg, e));
    return atRest;
  });
  return atRest && offset == restPose.size();
}

static void PutIslandToSleep(entt::registry& reg, entt::entity island) {
  MOCHI_ASSERT_VERBOSE(
      ecs::Has<TagIslandIsAwake>(reg, island), "Expected an island that was awake to begin with");

  // Remove TagIslandIsAwake which marked this island as awake. Note that it is safe to do this
  // while iterating over a view that is filtered by TagIslandIsAwake. Its actors go to sleep once
  // all islands have been judged.
  reg.remove<TagIslandIsAwake>(island);
}

// Put islands to sleep if they have been at rest long enough.
static void SleepRestingIslands(entt::registry& reg) {
  // Sleeping islands are not recorded, so nothing sleeps while recording.
  auto const& params = reg.ctx<CSleepParams const>();
  if (!params.canSleep || reg.try_ctx<TagSceneRecordingEnabled>()) {
    return;
  }
  MOCHI_ASSERT_VERBOSE(
      !reg.try_ctx<TagDifferentiableScene>(), "Sleep requires non-differentiable.");

  for (auto&& [island, state, descendants] :
       reg.view<CIslandSleepState, CIslandDescendants const, TagIslandIsAwake const>().each()) {
    if (state.numConsecutiveRestSteps == 0) {
      continue;
    }
    if (state.numConsecutiveRestSteps < params.minRestSteps ||
        state.consecutiveRestTime < params.minRestTime) {
      // A window's first rest solve records the rest pose that its last one is compared to.
      if (state.restPose.empty()) {
        StartRestWindow(reg, descendants, state);
      }
      continue;
    }
    if (AreAllActorsAtRestPose(reg, descendants, MakeConstSpan(state.restPose), params)) {
      ClearRestPose(state);
      PutIslandToSleep(reg, island);
    } else {
      // Start a new window, with this solve as its first.
      StartRestWindow(reg, descendants, state);
    }
  }
}

void sleep::RequestSleep(entt::registry& reg, entt::entity actor) {
  auto const request = [&](entt::entity e) {
    if (!ecs::Has<TagStaticActor>(reg, e)) {
      reg.emplace_or_replace<TagSleepRequested>(e);
    }
  };
  ForEntityAndEachDescendant(reg, actor, request);
  // A soft skinned actor's soft actors join its compound only at the next step.
  if (auto const* blended = ecs::TryGet<CBlendedComposition const>(reg, actor)) {
    for (entt::entity soft : blended->soft) {
      ForEntityAndEachDescendant(reg, soft, request);
    }
  }
}

void sleep::SetCanSleep(entt::registry& reg, entt::entity actor, bool canSleep) {
  if (canSleep) {
    reg.remove<TagCannotSleep>(actor);
    return;
  }
  if (ecs::Has<TagCannotSleep>(reg, actor)) {
    return;
  }
  reg.emplace<TagCannotSleep>(actor);
  // Nothing outside the actor's island is affected. Static actors outside articulations have none.
  if (auto const* memberInfo = ecs::TryGet<CIslandMemberInfo const>(reg, actor)) {
    reg.emplace_or_replace<TagWakeUp>(memberInfo->island);
  }
}

bool sleep::CanSleep(entt::registry const& reg, entt::entity actor) {
  return !ecs::Has<TagCannotSleep>(reg, actor);
}

// Put islands that go to sleep on request to sleep, regardless of motion and of the wake requests
// gathered so far, or keep them asleep, then clear all requests.
static void PutRequestedIslandsToSleep(entt::registry& reg) {
  // A quasistatic step solves every island.
  if (CanHonorSleepRequests(reg) && IsFinite(reg.ctx<CSceneTime const>().DeltaTime())) {
    auto const& awakeActors = reg.storage<TagActorIsAwake>();
    for (auto&& [island, state, descendants] :
         reg.view<CIslandSleepState, CIslandDescendants const>().each()) {
      if (ShouldSleepOnRequest(reg, descendants)) {
        reg.remove<TagWakeUp>(island);
        reg.remove<TagIslandIsAwake>(island);
        ResetRestHistory(state);
        // The actors of islands that were awake go to sleep once untagged. Those of islands that
        // were asleep go to sleep again, since their state may have been set since.
        for (entt::entity e : descendants.actors) {
          if (!awakeActors.contains(e) && !compound::IsAutoCompound(reg, e)) {
            PutActorToSleep(reg, e);
            if (HasDynamicStepBounds(reg, e)) {
              ParkConservativeStepBounds(reg, e);
            }
          }
        }
      }
    }
  }
  reg.clear<TagSleepRequested>();
}

void sleep::PreStep(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();
  GatherWakeRequests(reg);
  PutRequestedIslandsToSleep(reg);
  ApplyWakeRequests(reg);
  // Islands can also wake when they merge, or when their composition changes.
  TagActorsOfIslands(reg, reg.storage<TagIslandIsAwake>());
  JudgeLastSolves(reg);
  SleepRestingIslands(reg);
  // Also covers islands put to sleep since the last step, e.g. by ForceSleep.
  UntagActorsOfSleepingIslands(reg);
#if MOCHI_ASSERT_VERBOSE_ENABLED
  CheckActorAwakeTags(reg);
#endif // MOCHI_ASSERT_VERBOSE_ENABLED
}

bool sleep::IsIslandAwake(entt::registry const& reg, entt::entity island) {
  MOCHI_ASSERT_VERBOSE(ecs::Has<TagIsland>(reg, island), "Not an island.");
  return ecs::Has<TagIslandIsAwake>(reg, island);
}

void sleep::ForceSleep(entt::registry& reg, entt::entity island) {
  MOCHI_ASSERT_VERBOSE(ecs::Has<TagIsland>(reg, island), "Not an island.");
  reg.remove<TagIslandIsAwake>(island);
  reg.remove<TagWakeUp>(island);
}

static void ParkSleepingActorsAfterRestore(entt::registry& reg, Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (entt::entity e : reg.view<CIslandMemberInfo const>(entt::exclude<TagActorIsAwake>)) {
    if (!compound::IsAutoCompound(reg, e)) {
      PutActorToSleep(reg, e);
    }
  }
  reg.set<TagParkedStepBoundsStale>();
}

// A restore brings back the captured sleep state, but not the configuration that keeps islands
// awake. Must come after the islands are restored.
static void WakeIslandsIfTheyCannotSleep(entt::registry& reg, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!reg.ctx<CSleepParams const>().canSleep) {
    reg.ctx<CWakeUpRequests>().regions.clear();
    reg.ctx<CCapturedIslands>().snapshot.reset();
  } else if (!reg.try_ctx<TagSceneRecordingEnabled>()) {
    // Also restarts the rest windows that awake islands were captured with.
    for (auto&& [e, memberInfo] :
         reg.view<TagCannotSleep const, CIslandMemberInfo const>().each()) {
      reg.emplace_or_replace<TagWakeUp>(memberInfo.island);
    }
    sleep::ApplyTaggedWakeRequests(reg);
    return;
  }
  sleep::EnsureAllIslandsAwake(reg);
}

void sleep::InitializeOnce(entt::registry& reg) {
  ecs::RegisterComponent<CIslandSleepState>(reg);
  ecs::RegisterComponent<CSleepParams>(reg);
  ecs::RegisterComponent<CWakeUpRequests>(reg);
  ecs::RegisterComponent<TagIslandIsAwake>(reg);
  ecs::RegisterComponent<TagWakeUp>(reg);
  ecs::RegisterComponent<TagActorIsAwake>(reg);
  ecs::RegisterComponent<TagParkedStepBoundsStale>(reg);
  ecs::RegisterComponent<TagSleepRequested>(reg);
  ecs::RegisterComponent<TagCannotSleep>(reg);
  reg.set<CSleepParams>();
  reg.set<CWakeUpRequests>();
  // Previous states and step bounds are not captured. Must come before
  // WakeIslandsIfTheyCannotSleep.
  capture::details::RegisterPostRestoreCallback(reg, &ParkSleepingActorsAfterRestore);
  capture::details::RegisterPostRestoreCallback(reg, &WakeIslandsIfTheyCannotSleep);
}
