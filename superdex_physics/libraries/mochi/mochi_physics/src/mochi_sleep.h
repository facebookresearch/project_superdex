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

#include "mochi_attributes.h"
#include "mochi_ecs.h"

#include <mochi_core/geometry/aabb.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/no_copy.h>
#include <mochi_physics/mochi_physics_experimental.h>

/*
  Island sleeping.

  An island at rest can be put to sleep. Sleeping islands are skipped by the simulation step.
  Sleeping actors keep their positions and report zero velocity. Anything that could change a
  sleeping island must wake it via WakeUp or WakeAll.

  Each PreStep judges every awake island's last solve, once the step bounds have computed
  CConservativeStepBounds::maxGeometrySpeed from the solve's final velocities. The solve is at rest
  if it had a finite time step, every actor's convergence status shows that it was solved and did
  not diverge, and no actor's geometry moves faster than SleepParams::maxRestSpeed, or than the
  rounding noise of the actor's coordinates in `real` precision if that is larger. Rods without a
  contact skin add the speed of their twist at their radius of gyration, since twist moves their
  material but not their centerline. An island goes to sleep once consecutive rest solves satisfy
  both SleepParams::minRestSteps and SleepParams::minRestTime.

  Everything the judgment reads (velocities, convergence status and scene time) is captured state,
  so a restored scene judges its last solve exactly as the original would.
*/

namespace mochi {

// Scene-global island sleeping parameters. See experimental::SleepParams.
struct CSleepParams final : public experimental::SleepParams, NoCopy {};

// Present on islands that are awake. Islands without it are asleep and are not simulated.
struct TagIslandIsAwake {};

// Requests that an island wakes up during the next PreStep.
struct TagWakeUp {};

// Per-island rest tracking.
struct CIslandSleepState : NoCopy {
  // Number of consecutive solves in which the island was at rest.
  int numConsecutiveRestSteps = 0;

  // Simulated duration [s] of consecutive rest solves, capped at minRestTime.
  double consecutiveRestTime = 0.0;
};

// Scene-global state which may cause islands to wake up.
struct CWakeUpRequests : NoCopy {
  // Request that all islands wake before the next step.
  bool wakeAll = false;

  // World-space regions that changed (e.g. static actors that moved). Sleeping islands with actors
  // overlapping any region will wake up before the next step.
  DynamicArray<Aabb> regions;

  MOCHI_STRUCT_BEGIN(mochi::CWakeUpRequests);
  MOCHI_ATTRIBUTE(CaptureStateCtx);
  MOCHI_FIELD(wakeAll);
  MOCHI_FIELD(regions);
  MOCHI_STRUCT_END();
};

} // namespace mochi

namespace mochi::sleep {

// Positions far from the origin can only change in steps of about epsilon * |x|, where epsilon is
// the machine epsilon of `real`, so solver rounding makes resting geometry there appear to move by
// a few such steps per time step. Speeds below this many rounding steps per time step are treated
// as rest. In single precision, rigid actors resting in contact far from the origin need about 6
// at 200 Hz, and a single noisy step restarts the rest window, so this leaves some margin.
inline constexpr real kRoundingNoiseSteps = 8_r;

// Validates the sleep parameters against the scene, reporting problems through the error.
void ValidateParams(
    entt::registry const& reg,
    experimental::SleepParams const& params,
    Error& error);

// Adds the sleep components to a newly created island. New islands are awake.
void InitIsland(entt::registry& reg, entt::entity island);

// Requests waking whatever could be affected by a change to the entity: the actor's island, the
// region around a static actor (including an articulation's static links), or the islands of a
// constraint's actors. For changes that move static colliders, call this before and after.
void WakeUp(entt::registry& reg, entt::entity e);

// Requests waking all islands. They will wake on the next PreStep.
void WakeAll(entt::registry& reg);

// Marks islands awake immediately, retaining rest counters and pending wake requests.
void EnsureAllIslandsAwake(entt::registry& reg);

// Apply per-island wake tags without consuming global or regional requests, or putting islands to
// sleep. This can complete deferred wake-ups before capturing state.
void ApplyTaggedWakeRequests(entt::registry& reg);

// Applies pending wake requests, judges the last solves from actor speeds, then puts islands to
// sleep if they have been at rest long enough. Must be called after islands have been merged and
// split for this step, and after CConservativeStepBounds::maxGeometrySpeed has been updated.
void PreStep(entt::registry& reg);

// Returns true if the island has TagIslandIsAwake.
[[nodiscard]] bool IsIslandAwake(entt::registry const& reg, entt::entity island);

// FOR UNIT TESTS ONLY: Put an island to sleep immediately.
void ForceSleep(entt::registry& reg, entt::entity island);

// Call once during scene initialization.
void InitializeOnce(entt::registry& reg);

} // namespace mochi::sleep
