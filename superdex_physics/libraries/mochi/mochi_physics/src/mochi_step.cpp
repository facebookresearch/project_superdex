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

#include "mochi_step.h"

#include "dbg/mochi_scene_profiler.h"
#include "mochi_articulated_body.h"
#include "mochi_blended.h"
#include "mochi_capture.h"
#include "mochi_common_components.h"
#include "mochi_compound.h"
#include "mochi_constraint.h"
#include "mochi_contact.h"
#include "mochi_contact_anchors.h"
#include "mochi_deformable.h"
#include "mochi_discretization_functions.h"
#include "mochi_ecs.h"
#include "mochi_group.h"
#include "mochi_island.h"
#include "mochi_joint_friction.h"
#include "mochi_linear_contact_skin.h"
#include "mochi_pose_controller.h"
#include "mochi_query.h"
#include "mochi_rigid.h"
#include "mochi_rod.h"
#include "mochi_shell.h"
#include "mochi_sleep.h"
#include "mochi_snle.h"
#include "mochi_soft.h"
#include "mochi_soft_rom_systems.h"
#include "mochi_soft_skinned.h"
#include "mochi_solve.h"

#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/task_scheduler.h>

#include <algorithm>

using namespace mochi;

// Update CBoundingVolume for actor types whose local bounds can change. Rod contact-skin bounds
// read the deformed skin nodes, which update first.
template <typename Invoke>
static void ForEachCurrentBoundsUpdateSystem(Invoke&& invoke) {
  invoke(&linear_contact_skin::UpdateBounds<TimeStep::Current>);
  invoke(&soft::UpdateBounds<TimeStep::Current>);
  invoke(&articulated::compound::UpdateBounds<TimeStep::Current>);
  invoke(&shell::UpdateBounds<TimeStep::Current>);
  invoke(&rod::UpdateContactSkinNodes<TimeStep::Current>);
  invoke(&rod::UpdateSurfaceContactBounds<TimeStep::Current>);
  invoke(&rod::UpdateBounds<TimeStep::Current>);
}

void mochi::UpdateMaxGeometrySpeeds(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();
#if MOCHI_ASSERT_VERBOSE_ENABLED
  auto const awakeStepBoundsView = ecs::GetView<CConservativeStepBounds, TagActorIsAwake const>(
      reg, entt::exclude<TagStaticActor>);
  for (entt::entity const entity : awakeStepBoundsView) {
    awakeStepBoundsView.get<CConservativeStepBounds>(entity).maxGeometrySpeed =
        std::numeric_limits<real>::quiet_NaN();
  }
#endif

  // Compute velocity-based bounds for awake actors; sleeping actors keep zero. Current rigid
  // velocities must have clean vsym; PreStepEcs satisfies this before reaching this function.
  // Blended actors raise their articulated skin's bound to those of their nested soft actors, so
  // they go last.
  ecs::InvokeForEachGlobal(&rigid::UpdateMaxGeometrySpeed, reg);
  ecs::InvokeForEachGlobal(&deformable::UpdateMaxGeometrySpeed, reg);
  ecs::InvokeForEachGlobal(&rod::UpdateMaxGeometrySpeed, reg);
  ecs::InvokeForEachGlobal(&skinned::UpdateMaxGeometrySpeedFromSkinnedVelocity, reg);
  ecs::InvokeForEachGlobal(&skinned::UpdateMaxGeometrySpeed, reg);
  ecs::InvokeForEachGlobal(&articulated::compound::UpdateMaxGeometrySpeed, reg);
  ecs::InvokeForEachGlobal<ecs::policy::AllowReadWriteSameComponent>(
      &blended::UpdateMaxGeometrySpeed, reg);

#if MOCHI_ASSERT_VERBOSE_ENABLED
  for (auto&& [entity, stepBounds] :
       ecs::GetView<CConservativeStepBounds const>(reg, entt::exclude<TagStaticActor>).each()) {
    MOCHI_ASSERT_VERBOSE(
        IsFinite(stepBounds.maxGeometrySpeed) && stepBounds.maxGeometrySpeed >= 0_r,
        "Every dynamic geometry owner must have a finite nonnegative maximum geometry speed.");
    MOCHI_ASSERT_VERBOSE(
        ecs::Has<TagActorIsAwake>(reg, entity) || stepBounds.maxGeometrySpeed == 0_r,
        "Sleeping actors must have zero maximum geometry speed.");
  }
#endif
}

// Tight world-space bounds of the actor's current geometry.
static Aabb GetCurrentWorldAabb(entt::registry const& reg, entt::entity e) {
  // Every actor with CConservativeStepBounds should have these
  auto const& root = ecs::Get<CRootTransform const>(reg, e);
  auto const& bounds = ecs::Get<CBoundingVolume const>(reg, e);
  return GetAabb(TransformShape(root.GetWorldFromLocal(), bounds.localShape));
}

// Pads step bounds for contact penalty falloff (if any) and a small absolute margin, which also
// covers the rounding of their placement, except far from the origin (see GetRoundingPadding).
static Aabb PadStepBoundsForContact(entt::registry const& reg, entt::entity e, Aabb stepBounds) {
  stepBounds = ExpandConservativeBoundsWithContactPadding(stepBounds, reg, e);
  static real kAbsPadding = 0.01_r;
  return ExpandShape(stepBounds, kAbsPadding);
}

static Aabb GetInfiniteAabb() {
  constexpr real kInfinity = std::numeric_limits<real>::infinity();
  Aabb aabb;
  aabb.SetMin(Real3{-kInfinity, -kInfinity, -kInfinity});
  aabb.SetMax(Real3{kInfinity, kInfinity, kInfinity});
  return aabb;
}

void mochi::UpdateConservativeStepBounds(entt::registry& reg, entt::entity e) {
  auto& outStepBounds = ecs::Get<CConservativeStepBounds>(reg, e);

  // If timestep is infinity, then we are doing quasistatic optimization, simply set all the bounds
  // to be infinity, because actors can move over arbitrarily large distances, as determined by the
  // optimizer, so we cannot use current configuration to determine a reasonable bound.
  real const currTimeStep = static_cast<real>(reg.ctx<CSceneTime const>().DeltaTime());
  if (!IsFinite(currTimeStep)) {
    outStepBounds.worldAabb = GetInfiniteAabb();
    return;
  }

  // NOTE: The conservative step bounds are heuristics based on geometry velocities, simple
  // acceleration padding, one-step actor-size relaxation after state discontinuities, etc.
  //
  // TODO: Known gaps:
  // - Contact-generated motion, especially from off-center impacts or collisions between actors
  //   whose masses differ by orders of magnitude.
  // - Force-driven motion from transmission actuators and non-target constraints such as joint
  //   limits.

  // Start with tight fitting world-space bounds.
  Aabb const currWorldAabb = GetCurrentWorldAabb(reg, e);
  Aabb stepBounds = currWorldAabb;

  // Exaggerate the speed.
  static real kSpeedScalar = 2_r;
  real predictedMaxSpeed = kSpeedScalar * outStepBounds.maxGeometrySpeed;

  // Add some additional acceleration. This will have the effect of expanding the step bounds even
  // if the actor was not originally moving. The amount of expansion will depend on the time step.
  static real kMaxPredicatedAccel = 400_r;
  predictedMaxSpeed += kMaxPredicatedAccel * currTimeStep;

  // Add the acceleration of gravity
  if (ecs::Has<TagUseGravity>(reg, e)) {
    predictedMaxSpeed += Norm<3>(reg.ctx<CSceneGravity const>().accel) * currTimeStep;
  }

  // Extend stepBounds to account for speed. To be conservative, we extend it in all directions
  // because the kinetic energy could be redirected (e.g. elastic collision).
  stepBounds = ExpandShape(stepBounds, predictedMaxSpeed * currTimeStep);

  stepBounds = PadStepBoundsForContact(reg, e, stepBounds);

  // A newly-created actor may be far from equilibrium, and an externally reset actor may have a
  // discontinuous state. Apply a finite, actor-size-based relaxation for this step only, then
  // clear the flag.
  if (outStepBounds.needsNextStepRelaxation) {
    constexpr real kNextStepRelaxationScale = 3_r; // Empirical value.
    real const actorDiagonal = Norm(currWorldAabb.GetMax() - currWorldAabb.GetMin());
    stepBounds = ExpandShape(stepBounds, kNextStepRelaxationScale * actorDiagonal);
    outStepBounds.needsNextStepRelaxation = false;
  }

  // Store
  outStepBounds.worldAabb = stepBounds;
}

void mochi::ParkConservativeStepBounds(entt::registry& reg, entt::entity e) {
  ecs::Get<CConservativeStepBounds>(reg, e).worldAabb =
      PadStepBoundsForContact(reg, e, GetCurrentWorldAabb(reg, e));
}

// Updates the step bounds of awake actors. Sleeping actors keep their parked bounds, which do not
// depend on the time step, unless a restore has made them stale.
static void UpdateAwakeConservativeStepBounds(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();

  if (reg.try_ctx<TagParkedStepBoundsStale>()) {
    for (entt::entity e : ecs::GetView<CConservativeStepBounds>(
             reg, entt::exclude<TagStaticActor, TagActorIsAwake>)) {
      ParkConservativeStepBounds(reg, e);
    }
    reg.unset<TagParkedStepBoundsStale>();
  }

  if (IsFinite(reg.ctx<CSceneTime const>().DeltaTime())) {
    UpdateMaxGeometrySpeeds(reg);
  }
  for (entt::entity e : ecs::GetView<CConservativeStepBounds, TagActorIsAwake const>(
           reg, entt::exclude<TagStaticActor>)) {
    UpdateConservativeStepBounds(reg, e);
  }
}

void mochi::PreStepEcs(entt::registry& reg) {
  // Called before each simulation step to prepare actors for simulation
  MOCHI_PROFILE_SCOPE();

  // A solve-free assembly (@ref TagAssemblyPreserveHistory) reproduces the current conditions
  // instead of starting a new step.
  bool const advanceStep = !reg.try_ctx<TagAssemblyPreserveHistory>();

  // The per-actor systems below skip sleeping actors, except those of islands that this step wakes
  // on request. A solve-free assembly does not change the sleep state.
  if (advanceStep) {
    if (reg.ctx<CWakeUpRequests const>().wakeAll) {
      sleep::TagActorsOfIslands(reg, ecs::FindPool<TagIsland>(reg));
    } else {
      sleep::TagActorsOfIslands(reg, ecs::FindPool<TagWakeUp>(reg));
    }
  }

  // Set velocities imposed externally that require knowledge of the time-step size
  ecs::InvokeForEachGlobal(&rigid::UpdateVSym, reg);
  ecs::InvokeForEachGlobal(&articulated::compound::UpdateVSym, reg);

  // Update CBoundingVolume to reflect any changes since the previous step, e.g., due to actor
  // creation or API calls. Must come BEFORE UpdateConservativeStepBounds, which reads it.
  ForEachCurrentBoundsUpdateSystem(
      [&](auto const& system) { ecs::InvokeForEachGlobal(system, reg); });

  // Update conservative step bounds for all awake dynamic actors. This also updates velocity-based
  // bounds for finite time steps. Must come before current velocities are cleared. The broadphase
  // updates the bounds of actors that it wakes.
  UpdateAwakeConservativeStepBounds(reg);

  // Set CRootTransform.worldFromLocalPrev equal to the current state. Must come before previous
  // state reconstruction, so worldFromLocalPrev is overwritten for rigid actors. Standalone static
  // actors instead set the start and end poses of the step from their prescribed motion.
  ecs::InvokeForEachGlobal(
      +[](ecs::RequiredTag<TagActorIsAwake>,
          ecs::Excluded<CStaticPrescribedMotion>,
          CRootTransform& root) { root.worldFromLocalPrev = root.GetWorldFromLocal(); },
      reg);
  ecs::InvokeForEachGlobal(&rigid::ApplyStaticStepStart, reg);

  // Promote the persistent Pending anchors to Active, apply queued resets, and index Active
  // before collision detection. Promotion preserves Pending while sleeping islands skip their
  // solve. A solve-free assembly retains the last Active anchors and applies resets temporarily.
  // Without elasto-plastic friction, drop any anchors instead.
  if (AllowsElastoPlasticFriction(reg.ctx<CSimulationParams const>())) {
    PrepareFrictionAnchors(reg, /*promotePending*/ advanceStep);
  } else {
    ClearFrictionAnchors(reg);
  }

  // Update of previous state and trajectory-dependent derived state.
  if (advanceStep) {
    // RomFomSwitchingPipeline emplaces and removes several components/tags. Must run before the
    // state-shift systems below, whose dispatch depends on TagRomActor.
    ecs::GetView<CRomFomSwitchingParams>(reg).each(
        [&](entt::entity e, CRomFomSwitchingParams const& params) {
          rom::RomFomSwitchingPipeline(reg, e, params);
        });

    // Initialize previous state (position and velocity)
    {
      MOCHI_PROFILE_SCOPE_N("Shift State");
      ecs::InvokeForEachGlobal(&soft::EntityIncrementStep, reg);
      ecs::InvokeForEachGlobal(&rigid::EntityIncrementStep, reg);
      ecs::InvokeForEachGlobal(&shell::EntityIncrementStep, reg);
      ecs::InvokeForEachGlobal(&rod::EntityIncrementStep, reg);
      articulated::compound::PreStepPipeline(reg);
      rom::PreStepPipeline(reg);
      ecs::InvokeForEachGlobal(&skinned::EntityIncrementStep, reg);
    }
  } else {
    // Reconstruct previous state (position and velocity)
    ecs::InvokeForEachGlobal(&soft::EntityReconstructPreviousStep, reg);
    ecs::InvokeForEachGlobal(&rigid::EntityReconstructPreviousStep, reg);
    ecs::InvokeForEachGlobal(&shell::EntityReconstructPreviousStep, reg);
    ecs::InvokeForEachGlobal(&rod::EntityReconstructPreviousStep, reg);
    articulated::compound::ReconstructPreviousStepPipeline(reg);
    ecs::InvokeForEachGlobal(&skinned::EntityReconstructPreviousStep, reg);
  }

  // Advance the joint friction anchors to the step-start pose, which the previous state now holds,
  // or anchor the joints there without friction preload. A solve-free assembly keeps them.
  ecs::InvokeForEachGlobal(&articulated::compound::PrepareJointFrictionAnchors, reg);

  // Wake islands swept by moving static actors. Must come BEFORE island::PreStep, which applies
  // wake requests. A solve-free assembly does not change the sleep state.
  if (advanceStep) {
    ecs::GetView<CStaticPrescribedMotion const, CRootTransform const>(reg).each(
        [&](entt::entity e, auto const&, CRootTransform const& root) {
          if (root.worldFromLocalPrev != root.GetWorldFromLocal()) {
            sleep::WakeUp(reg, e);
          }
        });
  }

  // Wait for any pending colliders to finish initialization
  ecs::InvokeForEachGlobal(&WaitForPendingSdfCollider, reg);
  ecs::Clear<CSdfColliderPending>(reg);

  // Set the old targets of pose controllers from their prescribed motion. A target velocity also
  // determines the old targets of the controller constraints, so it must come before the constraint
  // shifts below.
  ecs::InvokeForEachGlobal<ecs::policy::AllowFullRegistryAccess>(
      &articulated::compound::ApplyControllerStepStart, reg);

  // Start the step at the end targets of the last step, unless a new target was applied since then.
  // Between steps, old and current targets hold the targets at the start and at the end of the last
  // step.
  ecs::InvokeForEachGlobal(&ApplyConstraintTargetStepStart<real>, reg);
  ecs::InvokeForEachGlobal(&ApplyConstraintTargetStepStart<Real3>, reg);
  ecs::InvokeForEachGlobal(&ApplyConstraintTargetStepStart<Quaternion>, reg);
  ecs::InvokeForEachGlobal(&ApplyConstraintTargetStepStart<TransformRT>, reg);

  // Create compounds automatically for any newly added constraints.
  // Split automatically created compounds if constraints were removed.
  compound::UpdateAutoCompounds(reg);

  // Update CPotentialColliders for all dynamic actors with contact.
  // Must come AFTER CConservativeStepBounds has been updated (see above).
  contact::UpdateConservativePotentialColliders(reg);

  // Update all islands, merging or splitting them as necessary.
  // Must come AFTER CPotentialColliders has been updated (see above).
  // May add TagGlobalDofsChanged to actors.
  island::PreStep(reg, /*updateSleepState*/ advanceStep);

  // Handle TagGlobalDofsChanged
  ecs::InvokeForEachGlobal<ecs::policy::AllowFullRegistryAccess>(
      &compound::OnGlobalDofsChanged, reg);

  // If DoFs offsets change, then all such changes have been handled by this point.
  ecs::Clear<TagGlobalDofsChanged>(reg);

  // In float, recenter the standalone rigid actors of awake islands, so that their states stay
  // small as they move. Sleeping islands keep their current poses and state origins. Must come
  // AFTER island::PreStep, which decides which islands sleep, and BEFORE PreStepRigidActorAsync,
  // which reads the state origin. It isn't in PreStepIslandAsync, next to the deformable
  // recentering, because back-propagation runs that on the restored end-of-step state, which must
  // keep its step's state origin.
  // TODO: Optimize this serial pass if it becomes a bottleneck.
  if (rigid::kRecenterStates && advanceStep) {
    ecs::InvokeForEachGlobal(&rigid::RecenterState, reg);
  }
}

void mochi::PreStepIslandAsync(entt::registry& reg, CIslandDescendants const& descendants) {
  TaskSemaphore sem;

  // A solve-free assembly (@ref TagAssemblyPreserveHistory) runs on state that is restored
  // afterwards, so it must not recenter: queries computed in a recentered frame would not match the
  // restored root transform.
  bool const advanceStep = !reg.try_ctx<TagAssemblyPreserveHistory>();

  // Recenter only in islands that are about to be solved, so that a deformable actor's root
  // transform stays fixed from here until the next step and all of its state, contact data, and
  // queries share one local frame. Must come BEFORE anything reads the root transform.
  for (auto e : descendants.softActors) {
    Schedule(sem, "PreStepDeformableActorAsync", [&reg, e, advanceStep]() {
      if (advanceStep) {
        ecs::TryInvokeOnEntity(
            &soft::RecenterSolutionUsingRigidTransformEval, reg, e); // Non-ROM only
      }
      PreStepDeformableActorAsync(reg, e);
    });
  }

  for (auto e : descendants.shellActors) {
    Schedule(sem, "PreStepDeformableActorAsync", [&reg, e, advanceStep]() {
      if (advanceStep) {
        ecs::TryInvokeOnEntity(&shell::RecenterSolutionUsingPivotNode, reg, e);
        // Return to the last endpoint or an externally imposed pose. A solve-free assembly keeps
        // the history the last step used.
        ecs::TryInvokeOnEntity(&shell::AdvanceShellPlasticity, reg, e);
      }
      PreStepDeformableActorAsync(reg, e);
    });
  }

  for (auto e : descendants.rodActors) {
    if (advanceStep) {
      ecs::TryInvokeOnEntity(&rod::RecenterSolutionUsingPivotNode, reg, e);
      ecs::TryInvokeOnEntity(&rod::AdvanceRodPlasticity, reg, e);
    }
  }

  // PreStepRigidActorAsync is used for both (normal) rigid bodies and for articulated rigid bodies.
  for (auto e : descendants.rigidActors) {
    PreStepRigidActorAsync(reg, e);
  }

  for (auto e : descendants.compoundActors) {
    articulated::compound::PreStepArticulatedBodyActorAsync(reg, e);
  }

  // Wait for any scheduled tasks
  sem.Wait();
}

/**
 * @brief Update derived state, including queries, for a single actor.
 *
 * @remarks
 * - Called by PostStepIslandAsync during simulation step. Also called by UpdateAllActorQueries.
 * - Can be called concurrently for different actors.
 * - May schedule additional work. Wait for the semaphore to ensure completion.
 * - Contact-derived queries are updated by UpdateActorContactQueriesAsync.
 */
static void
UpdateActorNonAssemblyQueriesAsync(TaskSemaphore const& sem, entt::registry& reg, entt::entity e) {
  bool const isDeformable = ecs::
      HasAny<TagSoftActor, TagBlendedActor, TagSkinnedArticulatedActor, TagShellActor, TagRodActor>(
          reg, e);
  if (isDeformable) {
    // Update CBoundingVolume for actors that deform
    // NOTE: Invoke in this thread since CBoundingVolume is NOT a CQuery component and it's read by
    // some of the UpdateQuery systems below.
    ForEachCurrentBoundsUpdateSystem(
        [&](auto const& system) { ecs::TryInvokeOnEntity(system, reg, e); });

    // Writes CQueryElasticEnergy for soft actors, including nested soft actors. It assembles the
    // energy when stress is enabled and otherwise sets it to zero.
    ecs::TryScheduleInvokeOnEntity(
        sem, "UpdateQueryElasticEnergy", &soft::UpdateQueryElasticEnergy, reg, e);

    // Reads CDisplacementSlice, and others
    // Writes CQueryElementsDeformationGradients
    ecs::TryScheduleInvokeOnEntity(
        sem,
        "soft::UpdateQueryElementsDeformationGradient",
        &soft::UpdateQueryElementsDeformationGradient,
        reg,
        e);

    // Reads CDisplacementSlice, and others
    // Writes CQueryQuadraturePointsPosition
    ecs::TryScheduleInvokeOnEntity(
        sem,
        "soft::UpdateQueryQuadraturePointsPosition",
        &soft::UpdateQueryQuadraturePointsPosition,
        reg,
        e);
  }

  // Soft & Actors with skinned mesh.
  // Reads CDisplacementSlice, and others
  // Writes CQueryNodePositions (must happen before queries that read it)
  ecs::TryInvokeOnEntity(&UpdateQueryNodePositions, reg, e);

  // Rigid, Soft, Shell & Articulated
  // Reads CDisplacementSlice, and others
  // Writes CQuerySurfaceNodePositions (must happen before queries that read it)
  ecs::TryInvokeOnEntity(&UpdateQuerySurfaceNodePositions, reg, e);

  // Rigid, Soft, Shell & Articulated
  // Reads CQuerySurfaceNodePositions
  // Writes CQuerySurfaceNodeNormals
  ecs::TryScheduleInvokeOnEntity(
      sem, "UpdateQuerySurfaceNodeNormals", &UpdateQuerySurfaceNodeNormals, reg, e);

  // Actors with a visual mesh (and embeddings)
  // Writes CQueryVisualNodePositions, and (optionally) CQueryVisualNodeNormals
  ecs::TryScheduleInvokeOnEntity(
      sem,
      "rod::UpdateQueryVisualNodePositionsAndNormals",
      &rod::UpdateQueryVisualNodePositionsAndNormals,
      reg,
      e);
  // Reads CQueryNodePositions (for non-rod deformable actors)
  ecs::TryScheduleInvokeOnEntity(
      sem, "UpdateQueryVisual", &UpdateQueryVisualNodePositionsAndNormals, reg, e);

  // Actors with a contact skin (and embeddings)
  // Writes CQueryContactSkinNodePositions, and (optionally) CQueryContactSkinNodeNormals
  ecs::TryScheduleInvokeOnEntity(
      sem,
      "rod::UpdateQueryContactSkinNodePositionsAndNormals",
      &rod::UpdateQueryContactSkinNodePositionsAndNormals,
      reg,
      e);
  // Reads CQueryNodePositions (for non-rod deformable actors)
  ecs::TryScheduleInvokeOnEntity(
      sem, "UpdateQueryContactSkin", &UpdateQueryContactSkinNodePositionsAndNormals, reg, e);

  // Actors with contact samples
  // Reads CDeformedContactSkinNodes, updated with the bounds above
  // Writes CQueryContactSamples
  ecs::TryScheduleInvokeOnEntity(
      sem, "UpdateQueryContactSamples", &UpdateQueryContactSamples, reg, e);

  // For any actor with an SDF collider.
  // Write CQuerySdfSurface
  ecs::TryScheduleInvokeOnEntity(sem, "UpdateQuerySdfSurface", &UpdateQuerySdfSurface, reg, e);
}

// Schedule contact-derived queries from coherent Current state. Wait on sem before changing actor
// state or recording query results.
static void
UpdateActorContactQueriesAsync(TaskSemaphore const& sem, entt::registry& reg, entt::entity e) {
  ecs::TryScheduleInvokeOnEntity(sem, "UpdateQuerySdfDistances", &UpdateQuerySdfDistances, reg, e);

  // All dynamic actors
  // Writes CQueryContactPoints and/or CQueryNodeContactForces. Needs
  // entt::registry to look up info on the collider entity.
  ecs::TryScheduleInvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
      sem, "UpdateQueryActiveContactsWorldSpace", &UpdateQueryActiveContactsWorldSpace, reg, e);
  // Writes CQueryActorContactForces. Needs entt::registry to look up info on the collider entity.
  ecs::TryScheduleInvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
      sem, "UpdateQueryActorContactForces", &UpdateQueryActorContactForces, reg, e);
}

void mochi::UpdateIslandContactQueries(entt::registry& reg, CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();

  // Contact-derived queries require assembly (see QueryRequiresAssembly), so only actors tagged
  // with TagQueryRequiresAssembly can have any.
  auto const needsUpdate = [&](entt::entity e) {
    return ecs::Has<TagQueryRequiresAssembly>(reg, e);
  };
  if (std::ranges::none_of(descendants.actors, needsUpdate)) {
    return;
  }

  TaskSemaphore sem;
  for (auto e : descendants.actors) {
    if (needsUpdate(e)) {
      UpdateActorContactQueriesAsync(sem, reg, e);
    }
  }
  // Sync contacts read both actors' state. No actor may change state until all reads finish.
  sem.Wait();
}

void mochi::UpdateAllActorQueries(entt::registry& reg, bool includeAssemblyQueries) {
  TaskSemaphore sem;
  ecs::GetView<CActorInfo const, CIslandMemberInfo const>(reg).each(
      [&](entt::entity e, auto const& /*actorInfo*/, auto const& islandMemberInfo) {
        // Queries are normally updated for actors in islands (not static actors).
        // Therefore, we will process those same actors here.
        if (islandMemberInfo.island != entt::null) {
          Schedule(
              sem, "UpdateDynamicActorQueriesAsync", [&reg, &sem, e, includeAssemblyQueries]() {
                UpdateActorNonAssemblyQueriesAsync(sem, reg, e);
                if (includeAssemblyQueries) {
                  UpdateActorContactQueriesAsync(sem, reg, e);
                }
              });
        }
      });
  sem.Wait();
}

static void PostStepIslandAsync(entt::registry& reg, CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();
  TaskSemaphore sem;

  // Optionally verify that each actor's post-solve bounding volume fits within the
  // CConservativeStepBounds that were predicted at the beginning of the step. UpdateBounds must run
  // first, so that the check sees the current bounding volumes.
  static constexpr bool kVerifyConservativeStepBounds = false;
  if constexpr (kVerifyConservativeStepBounds) {
    // Update CBoundingVolume before the check.
    for (auto e : descendants.actors) {
      ForEachCurrentBoundsUpdateSystem(
          [&](auto const& system) { ecs::TryInvokeOnEntity(system, reg, e); });
    }
    for (auto e : descendants.actors) {
      CheckConservativeStepBounds(reg, e);
    }
  }

  for (auto e : descendants.actors) {
    if (ecs::HasAny<TagSoftActor, TagBlendedActor, TagShellActor>(reg, e)) {
      // Query updates for these actor types may be quite expensive, so we schedule an async task
      // for each one.
      Schedule(sem, "PostStepDeformableActorAsync", [&sem, &reg, e]() {
        UpdateActorNonAssemblyQueriesAsync(sem, reg, e);
      });
    } else {
      UpdateActorNonAssemblyQueriesAsync(sem, reg, e);
    }
  }

  // Wait for any scheduled tasks
  sem.Wait();
}

void mochi::StepEcs(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();
  TaskSemaphore eachTask;

  ecs::GetView<CIslandDescendants const, TagIslandIsAwake const>(reg).each(
      [&](entt::entity island, CIslandDescendants const& descendants) {
        Schedule(eachTask, "StepIsland", [island, &reg, &descendants]() {
          // Keep nested island parallelism under TSAN so CI exercises synchronization paths.
          bool const useLocalSingleThreadedMode =
              !MOCHI_COMPILER_TSAN && island::ShouldRunSingleThreaded(reg, island, descendants);
          ScopedLocalSingleThreadedMode const singleThreaded(useLocalSingleThreadedMode);

          if (auto* stats = ecs::TryGet<CIslandStats>(reg, island)) {
            *stats = {};
          }
          PreStepIslandAsync(reg, descendants);
          solver::StepIslandNewtonAsync(reg, island, descendants);
          profiler::ScopedIslandTimer const queryTimer(reg, island, &CIslandStats::queriesSec);
          PostStepIslandAsync(reg, descendants);
        });
      });

  eachTask.Wait();
}

void mochi::PostStepEcs(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();

  // Update CPrevRigidVelocity of soft actors
  ecs::InvokeForEachGlobal(&soft::UpdateRigidVelocity, reg);

  // Swap active elements, if necessary.
  ecs::GetView<TagRomActor>(reg).each([&](entt::entity e) { rom::SwapActiveElements(reg, e); });
}

namespace mochi::step {
void InitializeOnce(entt::registry& reg) {
  // CBoundingVolume is not captured, so recompute deforming bounds after restore. Must run after
  // the articulated post-restore systems, which rebuild the skinned displacements read here.
  ForEachCurrentBoundsUpdateSystem(
      [&](auto const& system) { capture::RegisterPostRestoreSystem(system, reg); });
}
} // namespace mochi::step
