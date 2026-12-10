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

#include "mochi_capture.h"
#include "mochi_common_components.h"
#include "mochi_constraint.h"
#include "mochi_contact.h"
#include "mochi_differentiable.h"
#include "mochi_ecs.h"
#include "mochi_ecs_utils.h"
#include "mochi_group.h"
#include "mochi_island.h"
#include "mochi_rigid.h"
#include "mochi_rod.h"
#include "mochi_scene_recorder.h"

#include <mochi_core/element_operations/fem_rod.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/span.h>

#include <limits>

using namespace mochi;

void sleep::ValidateParams(
    entt::registry const& reg,
    experimental::SleepParams const& params,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.maxRestSpeed) && params.maxRestSpeed >= 0_r,
      error,
      "Maximum rest speed (SleepParams::maxRestSpeed) must be finite and "
      "non-negative.");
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
CountRestSolve(experimental::SleepParams const& params, CIslandSleepState& state, double timeStep) {
  if (state.numConsecutiveRestSteps < params.minRestSteps) {
    ++state.numConsecutiveRestSteps;
  }
  state.consecutiveRestTime = Min(params.minRestTime, state.consecutiveRestTime + timeStep);
}

static void ResetRestHistory(CIslandSleepState& state) {
  state.numConsecutiveRestSteps = 0;
  state.consecutiveRestTime = 0.0;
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
  if (!reg.ctx<CSleepParams const>().canSleep || reg.ctx<CWakeUpRequests const>().wakeAll) {
    return;
  }
  if (ecs::Has<TagIsland>(reg, e)) {
    reg.emplace_or_replace<TagWakeUp>(e);
    return;
  }
  if (ecs::Has<TagArticulatedActor>(reg, e)) {
    AddWakeUpRegionsForStaticDescendants(reg, e);
  }
  if (ecs::Has<TagStaticActor>(reg, e)) {
    AddWakeUpRegionForStaticCollider(reg, e);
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

void sleep::EnsureAllIslandsAwake(entt::registry& reg) {
  if (reg.storage<TagIslandIsAwake>().size() == reg.storage<TagIsland>().size()) {
    return;
  }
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

// Wake the tagged islands and restart their quiet windows.
void sleep::ApplyTaggedWakeRequests(entt::registry& reg) {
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

// Largest coordinate magnitude [m] in an axis-aligned box.
[[nodiscard]] static real MaxAbsCoordinate(Aabb const& aabb) {
  auto const lo = aabb.VGetMin();
  auto const hi = aabb.VGetMax();
  // The w lanes hold 1, so reduce over x, y and z only.
  return HMax<3>(Max(Abs(lo), Abs(hi)));
}

// Tight world-space bounds of the actor's current geometry. Unlike CConservativeStepBounds, they
// are not padded for the next step, so the rounding noise allowance does not grow with it.
[[nodiscard]] static Aabb GetGeometryWorldAabb(entt::registry const& reg, entt::entity e) {
  return GetAabb(TransformShape(
      reg.get<CRootTransform const>(e).worldFromLocal,
      reg.get<CBoundingVolume const>(e).localShape));
}

// True if the actor's state is the output of a solve that did not diverge. Actors that were asleep,
// were just created, or had their state overwritten through the API report ConvergenceStatus::None.
[[nodiscard]] static bool WasSolved(CConvergenceStatus const& convergence) {
  return convergence.stepStatus == ConvergenceStatus::Converged ||
      convergence.stepStatus == ConvergenceStatus::Stopped;
}

namespace mochi::rod {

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

} // namespace mochi::rod

// Speed [m/s] of the actor's geometry judged by the speed check: its maxGeometrySpeed, plus the
// twist speed of rods without a contact skin. Twist moves a rod's material without moving its
// centerline, while a contact skin's speed already includes it. This is the only part of the speed
// check that depends on actor types.
[[nodiscard]] static real GetJudgedSpeed(
    entt::registry const& reg,
    entt::entity e,
    CConservativeStepBounds const& conservativeStepBounds) {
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

[[nodiscard]] static bool AreAllActorsAtRest(
    entt::registry const& reg,
    CIslandDescendants const& descendants,
    real threshold,
    double timeStep) {
  auto const& conservativeStepBoundsStorage = reg.storage<CConservativeStepBounds>();
  auto const& tagStaticActorStorage = reg.storage<TagStaticActor>();
  auto const& convergenceStatusStorage = reg.storage<CConvergenceStatus>();
  MOCHI_ASSERT_VERBOSE(timeStep > 0.0);
  // Rounding noise speed [1/s] of a coordinate of 1 m.
  real const roundingSpeedPerMeter = sleep::kRoundingNoiseSteps *
      std::numeric_limits<real>::epsilon() / StaticCast<real>(timeStep);
  for (entt::entity e : descendants.actors) {
    // Every geometry owner has CConservativeStepBounds. Static articulated links have it too, but
    // their speeds are not updated.
    auto const* conservativeStepBounds = ecs::TryGet(conservativeStepBoundsStorage, e);
    if (!conservativeStepBounds || tagStaticActorStorage.contains(e)) {
      continue;
    }
    // Only the output of a solve that did not diverge can be at rest.
    if (!WasSolved(convergenceStatusStorage.get(e))) {
      return false;
    }
    // The threshold is raised to the rounding noise of the actor's coordinates over one time step.
    // NaN fails every comparison.
    real const speed = GetJudgedSpeed(reg, e, *conservativeStepBounds);
    bool const isAtRest = speed >= 0_r &&
        (speed <= threshold ||
         speed <= roundingSpeedPerMeter * MaxAbsCoordinate(GetGeometryWorldAabb(reg, e)));
    if (!isAtRest) {
      return false;
    }
  }
  return true;
}

// Judge each awake island's last solve, now that CConservativeStepBounds::maxGeometrySpeed has been
// computed from its final velocities. The time has already advanced, so the last solve's time step
// is DeltaTimePrev().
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
    if (areSpeedsValid &&
        AreAllActorsAtRest(reg, descendants, StaticCast<real>(params.maxRestSpeed), timeStep)) {
      CountRestSolve(params, state, timeStep);
    } else {
      ResetRestHistory(state);
    }
  }
}

static void PutActorToSleep(entt::registry& reg, entt::entity e) {
  if (auto* convergence = ecs::TryGet<CConvergenceStatus>(reg, e)) {
    convergence->stageStatus = ConvergenceStatus::None;
    convergence->stepStatus = ConvergenceStatus::None;
  }
}

static void PutIslandToSleep(entt::registry& reg, entt::entity island) {
  MOCHI_ASSERT_VERBOSE(
      ecs::Has<TagIslandIsAwake>(reg, island), "Expected an island that was awake to begin with");

  // Remove TagIslandIsAwake which marked this island as awake. Note that it is safe to do this
  // while iterating over a view that is filtered by TagIslandIsAwake.
  reg.remove<TagIslandIsAwake>(island);

  // Prepare island members for sleep
  for (entt::entity e : ecs::Get<CIslandDescendants const>(reg, island).actors) {
    PutActorToSleep(reg, e);
  }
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

  for (auto&& [island, state] :
       reg.view<CIslandSleepState const, TagIslandIsAwake const>().each()) {
    if (state.numConsecutiveRestSteps >= params.minRestSteps &&
        state.consecutiveRestTime >= params.minRestTime) {
      PutIslandToSleep(reg, island);
    }
  }
}

void sleep::PreStep(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();
  GatherWakeRequests(reg);
  ApplyWakeRequests(reg);
  JudgeLastSolves(reg);
  SleepRestingIslands(reg);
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

static void WakeIslandsIfTheyCannotSleep(entt::registry& reg, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!reg.ctx<CSleepParams const>().canSleep) {
    reg.ctx<CWakeUpRequests>().regions.clear();
    reg.ctx<CCapturedIslands>().snapshot.reset();
  } else if (!reg.try_ctx<TagSceneRecordingEnabled>()) {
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
  reg.set<CSleepParams>();
  reg.set<CWakeUpRequests>();
  capture::details::RegisterPostRestoreCallback(reg, &WakeIslandsIfTheyCannotSleep);
}
