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

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/no_copy.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_physics/mochi_physics_experimental.h>

/*
  Island sleeping.

  An island at rest can be put to sleep. Sleeping islands are skipped by the simulation step.
  Sleeping actors keep their positions and report zero velocity. Anything that could change a
  sleeping island must wake it via WakeUp or WakeAll.

  Each PreStep judges every awake island's last solve, once the step bounds have computed
  CConservativeStepBounds::maxGeometrySpeed from the solve's final velocities. The solve is at rest
  if it had a finite time step, every actor's convergence status shows that it was solved and did
  not diverge, and no actor's geometry moves faster than SleepParamsInternal::maxRestSpeed, or than
  the rounding noise of the actor's coordinates in `real` precision if that is larger. Rods without
  a contact skin add the speed of their twist at their radius of gyration, since twist moves their
  material but not their centerline.

  Speeds below the threshold can still add up to visible motion, e.g. slow creep or motion that
  happens only in the rare steps in which the solver iterates. So the first rest solve of a window
  records the rest pose of the island's actors. Once consecutive rest solves satisfy both
  SleepParams::minRestSteps and SleepParams::minRestTime, the island goes to sleep if no point of
  any actor's geometry moved farther than SleepParamsInternal::maxRestDisplacement (or the rounding
  noise of its coordinates) from the rest pose. Otherwise it records a new rest pose and starts a
  new window with the current solve as its first. Nothing is recorded or compared while the island
  is moving.

  Articulated links with mass but no shape have a point at their origin for bounds, so both checks
  judge the motion of their mass instead: the motion of their center of mass plus their rotation at
  their radius of gyration about the rotation axis. The coordinates of their mass set their rounding
  noise.

  An island with an actor that cannot sleep (see SetCanSleep) counts no rest solves, and sleep
  requests do not apply to it.

  Everything else the judgment reads (velocities, convergence status and scene time) is captured
  state, so a restored scene judges its last solve exactly as the original would. Whether actors can
  sleep is configuration instead, so a restore wakes the islands of actors that cannot sleep and
  restarts their rest windows, as their next judgment would.

  Per-actor step systems that require TagActorIsAwake skip sleeping actors. When an island goes to
  sleep, its actors lose the tag and are parked in a steady state that those systems would leave
  unchanged: previous state equal to the current state, and zero velocities and geometry speed.
  Their step bounds are still updated every step, so they match the current time step if a merge
  wakes the island before its solve. Wake requests made before a step tag the actors of the islands
  they wake before the step's systems run, since the changes that requested them may have changed
  those actors.
*/

namespace mochi {

// Island sleeping parameters, including the tuning of the rest heuristics, which is not part of the
// API. Only the debug console can change these. See SleepParams for the rest.
struct SleepParamsInternal : SleepParams {
  // Speed [m/s] at or below which actor geometry counts as at rest at the end of a step. Lower is
  // stricter: islands sleep later and creeping actors keep moving longer. Higher may freeze
  // noticeable motion. Absolute, independent of actor size and mass.
  double maxRestSpeed = 2.0e-5;

  // Distance [m] that actor geometry may move from its rest pose during a rest window.
  double maxRestDisplacement = 1.0e-6;

  // Positions far from the origin can only change in steps of about epsilon * |x|, where epsilon is
  // the machine epsilon of `real`, so solver rounding makes resting geometry there appear to move
  // by a few such steps per time step. Speeds below this many rounding steps per time step, and
  // displacements below this many rounding steps, also count as rest. In single precision, rigid
  // actors resting in contact far from the origin need about 6 at 200 Hz, and a single noisy step
  // restarts the rest window, so the default leaves some margin.
  double roundingNoiseSteps = 8.0;

  bool operator==(SleepParamsInternal const&) const = default;

  MOCHI_STRUCT_BEGIN(mochi::SleepParamsInternal)
  MOCHI_BASE_CLASS(mochi::SleepParams)

  MOCHI_FIELD(maxRestSpeed)
  MOCHI_ATTRIBUTE(Units("m/s"))
  MOCHI_ATTRIBUTE(Description("Speed at or below which actor geometry counts as at rest."))

  MOCHI_FIELD(maxRestDisplacement)
  MOCHI_ATTRIBUTE(Units("m"))
  MOCHI_ATTRIBUTE(Description("Distance actor geometry may move during a rest window."))

  MOCHI_FIELD(roundingNoiseSteps)
  MOCHI_ATTRIBUTE(Description(
      "Rounding steps of an actor's coordinates per time step (speed) or per window "
      "(displacement) that also count as rest."))

  MOCHI_STRUCT_END()
};

// Scene-global island sleeping parameters.
struct CSleepParams final : public SleepParamsInternal, NoCopy {};

// Present on islands that are awake. Islands without it are asleep and are not simulated.
struct TagIslandIsAwake {};

// Requests that an island wakes up during the next PreStep.
struct TagWakeUp {};

// Present on the members of awake islands, so that per-actor step systems can skip the members of
// sleeping islands. Whether an actor is awake is a property of its island (TagIslandIsAwake), so
// this isn't captured: a restore derives it from the islands. The storage order depends on when
// actors were woken or put to sleep, so code that iterates the storage must not depend on it.
// Automatic compounds are never tagged: they have no per-actor step state.
struct TagActorIsAwake {};

// Marks a dynamic actor that requested sleep since the last PreStep. See RequestSleep.
struct TagSleepRequested {
  MOCHI_STRUCT_BEGIN(mochi::TagSleepRequested);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_STRUCT_END();
};

// Marks an actor that keeps its island awake. See SetCanSleep.
struct TagCannotSleep {};

// Per-island rest tracking.
struct CIslandSleepState : NoCopy {
  // Number of consecutive solves in which the island was at rest.
  int numConsecutiveRestSteps = 0;

  // Simulated duration [s] of the consecutive rest solves after the first, capped at minRestTime.
  // The first solve's duration does not count, because the rest pose is recorded at its end.
  double consecutiveRestTime = 0.0;

  // Rest pose of the island's actors, recorded at the first rest solve of the window, in the order
  // of CIslandDescendants::actors. For each dynamic actor: its root translation and rotation,
  // followed by the local positions of its geometry if it is deformable.
  DynamicArray<real> restPose;
};

// A captured wake region stores only the spatial coordinates of its two corners.
struct WakeUpRegion {
  Real3 min{};
  Real3 max{};

  MOCHI_STRUCT_BEGIN(mochi::WakeUpRegion);
  MOCHI_FIELD(min);
  MOCHI_FIELD(max);
  MOCHI_STRUCT_END();
};

// Scene-global state which may cause islands to wake up.
struct CWakeUpRequests : NoCopy {
  // Request that all islands wake before the next step.
  bool wakeAll = false;

  // World-space regions that changed (e.g. static actors that moved). Sleeping islands with actors
  // overlapping any region will wake up before the next step.
  DynamicArray<WakeUpRegion> regions;

  MOCHI_STRUCT_BEGIN(mochi::CWakeUpRequests);
  MOCHI_ATTRIBUTE(CaptureStateCtx);
  MOCHI_FIELD(wakeAll);
  MOCHI_FIELD(regions);
  MOCHI_STRUCT_END();
};

// Set on the registry context (not on actors) when the parked step bounds of all sleeping actors
// are stale, because a restore captures neither them nor CBoundingVolume. The next step recomputes
// them once CBoundingVolume is up to date, then unsets it.
struct TagParkedStepBoundsStale {};

} // namespace mochi

namespace mochi::sleep {

// Validates the sleep parameters against the scene, reporting problems through the error.
void ValidateParams(ecs::Registry const& reg, SleepParamsInternal const& params, Error& error);

// Adds the sleep components to a newly created island. New islands are awake.
void InitIsland(ecs::Registry& reg, ecs::Entity island);

// Requests waking whatever could be affected by a change to the entity: the actor's island, the
// region around a static actor (including an articulation's static links), or the islands of a
// constraint's actors. For changes that move static colliders, call this before and after.
void WakeUp(ecs::Registry& reg, ecs::Entity e);

// Requests waking all islands. They will wake on the next PreStep.
void WakeAll(ecs::Registry& reg);

// Marks islands and their actors awake immediately, retaining rest counters and pending wake
// requests.
void EnsureAllIslandsAwake(ecs::Registry& reg);

// Apply per-island wake tags without consuming global or regional requests, or putting islands to
// sleep. This can complete deferred wake-ups before capturing state.
void ApplyTaggedWakeRequests(ecs::Registry& reg);

// Adds TagActorIsAwake to the actors of the given islands that lack it. If outTagged is given,
// appends the actors tagged.
void TagActorsOfIslands(
    ecs::Registry& reg,
    ecs::SparseSet const& islands,
    DynamicArray<ecs::Entity>* outTagged = nullptr);

// Adds TagWakeUp to the islands that must wake for reasons known before the broadphase: all of them
// if WakeAll was requested or they merge into a forced global island, otherwise those with actors
// overlapping a wake region or whose composition changed. Consumes the wake regions, unless all
// islands wake. Must come after the step bounds of awake actors are updated.
void GatherWakeRequestsBeforeBroadphase(ecs::Registry& reg);

// Puts islands to sleep whose dynamic actors all requested it, applies pending wake requests,
// judges the last solves from actor speeds, then puts islands to sleep if they have been at rest
// long enough. Must be called after islands have been merged and split for this step, and after
// CConservativeStepBounds::maxGeometrySpeed has been updated.
void PreStep(ecs::Registry& reg);

// Returns true if the island has TagIslandIsAwake.
[[nodiscard]] bool IsIslandAwake(ecs::Registry const& reg, ecs::Entity island);

// Requests that the actor and the actors it contains go to sleep at the next PreStep. Their island
// goes to sleep, regardless of motion and of other wake requests, if every dynamic actor in it
// requested sleep, unless an actor in it cannot sleep, islands cannot sleep or the step is
// quasistatic. All requests are cleared at the next PreStep. Static actors are ignored.
void RequestSleep(ecs::Registry& reg, ecs::Entity actor);

// Lets the actor's island sleep, or keeps it awake. Disabling sleep wakes the island. Any actor in
// an island can keep it awake, including compounds and static articulated links.
void SetCanSleep(ecs::Registry& reg, ecs::Entity actor, bool canSleep);

// Returns false if sleep was disabled for the actor with SetCanSleep.
[[nodiscard]] bool CanSleep(ecs::Registry const& reg, ecs::Entity actor);

// FOR UNIT TESTS ONLY: Put an island to sleep immediately. The next PreStep parks its actors, so do
// not capture state before it.
void ForceSleep(ecs::Registry& reg, ecs::Entity island);

#if MOCHI_ASSERT_VERBOSE_ENABLED
// Asserts that TagActorIsAwake marks the members of awake islands, which must hold after PreStep
// and whenever state is captured.
void CheckActorAwakeTags(ecs::Registry const& reg);
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

// Call once during scene initialization.
void InitializeOnce(ecs::Registry& reg);

} // namespace mochi::sleep
