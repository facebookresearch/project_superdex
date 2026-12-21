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
#include "mochi_differentiable.h"
#include "mochi_ecs.h"
#include "mochi_shape.h"
#include "mochi_simulation.h"
#include "mochi_sleep.h"
#include "mochi_snle.h"

#include <mochi_core/integration/integration_utils.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/precise_transform_rt.h>
#include <mochi_core/utils/rigid_body_utils.h>

#include <memory>
#include <optional>
#include <utility>

namespace mochi {

/**************************************************************************
  ECS components
*/

/*
  Stores a velocity slice
*/
struct RigidBodyVelContainer {
  RigidBodyVelContainer() = default;
  explicit RigidBodyVelContainer(RigidBodyVel const& valueIn) : value(valueIn) {}

  RigidBodyVel value;

  MOCHI_STRUCT_BEGIN(mochi::RigidBodyVelContainer);
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};

template <TimeStep kRelTime>
struct CRigidVel : public RigidBodyVelContainer {
  MOCHI_TEMPLATE_BEGIN(mochi::CRigidVel, kRelTime);
  MOCHI_ATTRIBUTE_IF(kRelTime == TimeStep::Current, CaptureState)
  MOCHI_BASE_CLASS(mochi::RigidBodyVelContainer);
  MOCHI_TEMPLATE_END();
};

/// @brief Component for time integration of rigid velocity.
MOCHI_DEFINE_INTEGRATION_COMPONENT(CIntegrationRigidVels, RigidBodyVelContainer);

// ECS component storing rigid actor creation params that are consumed during InitRigidActor
// and cannot be recovered from the ECS afterward. Used for lossless prefab export.
struct CRigidExportParams : NoCopy {
  ActorBoundaryElementType boundaryElementType = ActorBoundaryElementType::Default;
  std::optional<BoundarySubsamplingParams> boundarySubsampling;
};

/*
  Motion prescribed for a standalone static rigid actor over the next step. Velocity is applied at
  the beginning of the step, once the time step size is known.

  Between steps, CRootTransform::worldFromLocalPrev and the current root transform hold the start
  and end poses of the last step. SetRootTransform prescribes the end pose of the next step, moving
  the current root transform and setting worldFromLocalPrev to the end pose of the last step.
  SetVelocity prescribes the start pose of the next step: the end pose moved back by the velocity
  over the time step. Stage poses assume constant velocity in the pivot's Lie coordinates and the
  shortest rotation.
*/
struct CStaticPrescribedMotion : NoCopy {
  Real3 pivotLocal{}; // Velocity reference point: the bounding-sphere center
  Real3 linearVelocityWorld{}; // Velocity of the pivot
  Real3 angularVelocityWorld{};
  bool newPoseApplied = false; // SetRootTransform was called since the last step
  bool hasVelocity = false; // SetVelocity was called since the last step

  MOCHI_STRUCT_BEGIN(mochi::CStaticPrescribedMotion);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_FIELD(pivotLocal);
  MOCHI_FIELD(linearVelocityWorld);
  MOCHI_FIELD(angularVelocityWorld);
  MOCHI_FIELD(newPoseApplied);
  MOCHI_FIELD(hasVelocity);
  MOCHI_STRUCT_END();
};

namespace details {
[[nodiscard]] TransformRT InterpolateStaticColliderTransform(
    CRootTransform const& root,
    CStaticPrescribedMotion const& motion,
    real fraction);
} // namespace details

// Pose of a static collider at a fraction of the step (see CStaticPrescribedMotion).
[[nodiscard]] inline TransformRT SampleStaticColliderTransform(
    CRootTransform const& root,
    CStaticPrescribedMotion const& motion,
    real fraction) {
  if (fraction == 0_r) {
    return root.worldFromLocalPrev;
  }
  if (fraction == 1_r || root.worldFromLocalPrev == root.GetWorldFromLocal()) {
    return root.GetWorldFromLocal();
  }
  return details::InterpolateStaticColliderTransform(root, motion, fraction);
}

// Static contact uses the consuming island's stage references, without modifying shared poses.
template <TimeStep kTimeStep>
[[nodiscard]] MOCHI_FORCE_INLINE TransformRT GetStaticColliderTransform(
    TimeIntegratorState const& intState,
    ecs::PartialRegistry<CStaticPrescribedMotion const> reg,
    entt::entity collider,
    CRootTransform const& root) {
  real const fraction = GetStageFraction<kTimeStep>(intState);
  if (fraction == 0_r) {
    return root.worldFromLocalPrev;
  }
  if (fraction == 1_r || root.worldFromLocalPrev == root.GetWorldFromLocal()) {
    return root.GetWorldFromLocal();
  }
  // Only standalone static actors move during a step. Others, e.g., static articulated links, start
  // every step at its end pose.
  return details::InterpolateStaticColliderTransform(
      root, reg.get<CStaticPrescribedMotion const>(collider), fraction);
}

// GetContactRootTransform for a static collider.
template <TimeStep kTimeStep>
[[nodiscard]] MOCHI_FORCE_INLINE PreciseTransformRT GetStaticContactRootTransform(
    TimeIntegratorState const& intState,
    ecs::PartialRegistry<CStaticPrescribedMotion const> reg,
    entt::entity collider,
    CRootTransform const& root) {
  return ToPreciseTransformRT(GetStaticColliderTransform<kTimeStep>(intState, reg, collider, root));
}

// Precise root transform while solving the stage described by intState, except for static actors,
// which are sampled at the stage references. Rigid actors store their stage start; other actors
// keep their root transform during a step, e.g., soft actors with recentering express both
// stage-start and current displacements wrt it.
template <TimeStep kTimeStep>
[[nodiscard]] MOCHI_FORCE_INLINE PreciseTransformRT GetContactRootTransform(
    TimeIntegratorState const& intState,
    ecs::PartialRegistry<TagStaticActor const, TagRigidActor const, CStaticPrescribedMotion const>
        reg,
    entt::entity e,
    CRootTransform const& root) {
  static_assert(kTimeStep == TimeStep::Current || kTimeStep == TimeStep::StageStart);

  // Note: Order matters. Static links have both TagStaticActor and TagRigidActor.
  if (reg.all_of<TagStaticActor>(e)) {
    return GetStaticContactRootTransform<kTimeStep>(intState, reg, e, root);
  }

  if constexpr (kTimeStep == TimeStep::StageStart) {
    if (reg.all_of<TagRigidActor>(e)) {
      return root.worldFromLocalStageStart;
    }
  }
  return root.GetPreciseWorldFromLocal();
}

// A collider's root transform, with its origin moved to a ContactDetectionResult::positionsOrigin.
// Pass the root that detection measured the positions with (GetContactRootTransform, same time
// slice): another root shifts the lever arms and anchors.
[[nodiscard]] MOCHI_FORCE_INLINE PreciseTransformRT GetWorldFromContactPositions(
    PreciseTransformRT const& worldFromCollider,
    Double3 const& positionsOrigin) {
  if (positionsOrigin == Double3{}) {
    return worldFromCollider;
  }

  return {
      .rotation = worldFromCollider.rotation,
      .translation = worldFromCollider.translation +
          RotateNormalized(worldFromCollider.rotation, positionsOrigin)};
}

// Rotation of the frame of a rigid actor's async contact positions, and the actor's COM in it.
template <TimeStep kTimeStep>
[[nodiscard]] MOCHI_FORCE_INLINE std::pair<Quaternion, Vec4r> GetAsyncRigidContactPivot(
    TimeIntegratorState const& intState,
    ContactAssemblyReg reg,
    CRigidState<kTimeStep> const& collidingState,
    CRootTransform const& collidingRoot,
    ActiveCollision const& collision) {
  entt::entity const collider = collision.colliderEntity;
  MOCHI_ASSERT_VERBOSE(reg.all_of<TagStaticActor>(collider), "Async colliders are static.");

  PreciseTransformRT const worldFromPositions = GetWorldFromContactPositions(
      GetStaticContactRootTransform<kTimeStep>(
          intState, reg, collider, reg.get<CRootTransform const>(collider)),
      collision.collisionResult.positionsOrigin);
  Real3 const com = Rebase(
      collidingState.value.GetTranslation(),
      collidingRoot.GetStateOrigin(),
      worldFromPositions.translation);
  return {worldFromPositions.rotation, ToSimd(worldFromPositions.rotation.GetConjugate() * com)};
}

// World-space bounds of a static collider over a step, expanded to include contact penalty falloff
// and the rounding of their placement (see GetRoundingPadding). With prescribed motion, they sweep
// the stage fractions in stageFractionRange, which must contain those of every island, and the
// rotational arc. Unbounded colliders that turn fail open, except planes that turn about their
// normal. Without prescribed motion, they enclose the step endpoints.
[[nodiscard]] Aabb GetStaticColliderStepBounds(
    CRootTransform const& root,
    CBoundingVolume const& bounds,
    ContactParams const& contactParams,
    CStaticPrescribedMotion const* motion,
    Real2 stageFractionRange);

// Stage fraction range of the scene's integration method. Islands run this method or fall back to
// one whose fractions lie in [0, 1], e.g., Backward Euler in quasistatic steps and previews, so it
// contains the fractions of every island.
[[nodiscard]] Real2 GetStaticColliderStageFractionRange(entt::registry const& reg);

/**************************************************************************
  ECS Rigid-body Actor Utils
*/

// Initialize a rigid-body actor (static or dynamic)
void InitRigidActor(
    entt::registry& reg,
    entt::entity e,
    RigidActorParams const& params,
    bool isArticulatedLink,
    bool useContact,
    std::shared_ptr<Shape const> shapePtr,
    Error& error);

// Initialization specific to a differentiable scene
void InitDifferentiableRigidActor(entt::registry& reg, entt::entity e, bool isArticulatedLink);

// To be run pre-simulation step for all rigid actors
void PreStepRigidActorAsync(entt::registry& reg, entt::entity e);

// The center of mass of a rigid actor minus that of another, in world axes: the actor's state
// translation relative to the other's state origin, minus the other's state translation, in double,
// so that a link's state, a world position, doesn't round the result at the world scale.
template <TimeStep kTimeStep>
[[nodiscard]] MOCHI_FORCE_INLINE Real3 GetRigidCenterOfMassDifference(
    CRigidState<kTimeStep> const& state,
    CRootTransform const& root,
    CRigidState<kTimeStep> const& otherState,
    CRootTransform const& otherRoot) {
  return StaticCast<Real3>(
      ((root.GetStateOrigin() - otherRoot.GetStateOrigin()) +
       StaticCast<Double3>(state.value.GetTranslation())) -
      StaticCast<Double3>(otherState.value.GetTranslation()));
}

template <TimeStep kTimeStep, class Registry>
[[nodiscard]] MOCHI_FORCE_INLINE Real3
GetRigidCenterOfMassDifference(Registry const& reg, entt::entity e, entt::entity other) {
  return GetRigidCenterOfMassDifference(
      reg.template get<CRigidState<kTimeStep> const>(e),
      reg.template get<CRootTransform const>(e),
      reg.template get<CRigidState<kTimeStep> const>(other),
      reg.template get<CRootTransform const>(other));
}

namespace rigid {

// The only writer of CRootTransform's state origin, as its friend.
struct StateOrigin {
  // Moves a standalone dynamic rigid actor's state origin to `newOrigin` and re-expresses its
  // current and previous poses and its pose history relative to it, keeping their world positions
  // up to rounding. It leaves the root transform to the caller, which sets it or rebuilds it from
  // the current pose. Steps derive the stage poses and translational Dirichlet values from these
  // poses and from world-space targets, so it can run between steps or in the pre-step, as
  // RecenterState does.
  static void Move(
      Double3 const& newOrigin,
      CRigidState<TimeStep::Current>& currPose,
      CRigidState<TimeStep::Previous>& prevPose,
      CIntegrationRigidStates& intPoses,
      CRootTransform& rootTransform);
};

// Sets the pose of a dynamic rigid actor. A standalone actor's state origin moves to its center of
// mass, and its previous pose and pose history are re-expressed relative to it.
void SetRootTransform(
    PreciseTransformRT const& worldFromLocal,
    ecs::OptionalTag<TagArticulatedLinkActor> isLink,
    CRigidBodyInertia const& rbInertia,
    CRootTransform& rootTransform,
    CRigidState<TimeStep::Current>& outCurrState,
    CRigidState<TimeStep::Previous>& prevPose,
    CIntegrationRigidStates* intPoses);

// Set the velocity of the center of mass and the angular velocity of a standalone dynamic rigid
// actor.
void SetVelocity(
    Real3 const& linearVelocityWorld,
    Real3 const& angularVelocityWorld,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidVel<TimeStep::Current>& outCurrVel);

// Unrounded world root transform of a state stored relative to `stateOrigin`.
[[nodiscard]] MOCHI_FORCE_INLINE PreciseTransformRT RigidStateToPreciseRootTransform(
    Vec4r const& comLocal,
    TransformRT const& state,
    Double3 const& stateOrigin) {
  Quaternion const& rotation = state.GetRotation();
  return {
      .rotation = rotation,
      .translation = stateOrigin +
          (StaticCast<Double3>(state.GetTranslation()) -
           StaticCast<Double3>(ToReal3(rotation * comLocal)))};
}

void ComputeRootTransformAtStageStart(
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::StageStart> const& stageStartPose,
    CRootTransform& rootTransform);

void ComputeRootTransformCurrent(
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Current> const& currPose,
    CRootTransform& rootTransform);

void ComputeVelocityAtStageStart(
    CTimeIntegratorState const& intState,
    CIntegrationRigidVels& intVels,
    CRigidVel<TimeStep::StageStart>& stageStartVel);

void ComputeVelocityAtStageEnd(
    CTimeIntegratorState const& intState,
    CRigidState<TimeStep::StageStart> const& stageStartPose,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidVel<TimeStep::Current>& currVel);

void ComputeVelocityAtTimeStepEnd(
    CTimeIntegratorState const& intState,
    CIntegrationRigidVels& intVels,
    CRigidVel<TimeStep::Current>& currVel);

// Prescribe the end pose of the next step for a standalone static actor.
void SetStaticRootTransform(
    PreciseTransformRT const& worldFromLocal,
    CRootTransform& outRootTransform,
    CStaticPrescribedMotion& outMotion);

// Prescribe the velocity over the next step for a standalone static actor.
void SetStaticVelocity(
    Real3 const& linearVelocityWorld,
    Real3 const& angularVelocityWorld,
    CStaticPrescribedMotion& outMotion);

// Set the start and end poses of the step for a standalone static actor from its prescribed motion,
// and clear the prescription. A prescribed velocity is ignored in quasistatic steps. Without a new
// pose, a new step stays at the end pose of the last step, while a solve-free assembly
// (@p preserveHistory) keeps the current motion.
void ApplyStaticStepStart(
    ecs::CtxGlobal<CSceneTime const> time,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CRootTransform& outRootTransform,
    CStaticPrescribedMotion& outMotion);

// System to initialize state (position and velocity) for a new step
void EntityIncrementStep(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidVel<TimeStep::Current>& currVel,
    CRigidState<TimeStep::Previous>& prevPose,
    CRigidVel<TimeStep::Previous>& prevVel);

/*
 * Reconstructs the begin-of-step @ref TimeStep::Previous state from the integration history if
 * history is present and the integration method allows, otherwise it estimates the state from
 * constant velocity.
 */
void EntityReconstructPreviousStep(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidVel<TimeStep::Current> const& currVel,
    CIntegrationRigidStates const& intPoses,
    CIntegrationRigidVels const& intVels,
    CRigidState<TimeStep::Previous>& outPrevPose,
    CRigidVel<TimeStep::Previous>& outPrevVel,
    CRootTransform& rootTransform);

// Whether to recenter rigid states (see RecenterState). Only float needs it.
inline constexpr bool kRecenterStates = !MOCHI_USE_DOUBLE_PRECISION;

// Moves the state origin of an awake standalone dynamic rigid actor to its center of mass, so that
// its state stays small. Re-expresses the poses that a step reads before it overwrites them.
void RecenterState(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Current>& currPose,
    CRigidState<TimeStep::Previous>& prevPose,
    CIntegrationRigidStates& intPoses,
    CRootTransform& rootTransform);

// Pre-first-stage callback.
void EntityPreFirstStage(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CTimeIntegratorState const& intState,
    CRigidState<TimeStep::Previous> const& prevPose,
    CRigidVel<TimeStep::Previous> const& prevVel,
    CIntegrationRigidStates& intPoses,
    CIntegrationRigidVels& intVels);

// Pre-stage callback.
void EntityPreStage(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidBodyInertia const& rigidInertia,
    CTimeIntegratorState const& intState,
    CIntegrationRigidStates& intPoses,
    CIntegrationRigidVels& intVels,
    CRigidState<TimeStep::StageStart>& stageStartPose,
    CRigidVel<TimeStep::StageStart>& stageStartVel,
    CRootTransform& rootTransform);

// Post-stage callback.
void EntityPostStage(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CConvergenceStatus const& convergence,
    CTimeIntegratorState const& intState,
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Previous> const& prevPose,
    CRigidState<TimeStep::StageStart> const& stageStartPose,
    CRootTransform& rootTransform,
    CRigidState<TimeStep::Current>& currPose,
    CRigidVel<TimeStep::Current>& currVel,
    CIntegrationRigidStates& intPoses,
    CIntegrationRigidVels& intVels);

// Post-last-stage callback.
void EntityPostLastStage(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidBodyInertia const& rigidInertia,
    CTimeIntegratorState const& intState,
    CIntegrationRigidStates& intPoses,
    CIntegrationRigidVels& intVels,
    CRigidState<TimeStep::Current>& currPose,
    CRigidVel<TimeStep::Current>& currVel,
    CRootTransform& rootTransform);

// Set up kinematic data of all active collision points; specific for rigid actors
template <bool kIsSync>
void SetupActiveCollisionNormals(
    ecs::RequiredTag<TagRigidActor>,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CContactSamples<TimeStep::Current> const& samples,
    CRootTransform const& rootTransform,
    CActiveCollisions<kIsSync, TimeStep::Current>& activeCollisions);

// Compute the contact Jacobians as colliding actor
void SetupCollidingJacobiansImpl(
    TransformRT const& state,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CContactSamples<TimeStep::Current> const& samples,
    CCollJacs<CollRole::Colliding>& outJacobians,
    ContactJac::AuxView jacAux = {},
    Span<int const> dofsAux = {},
    int internalDofOffset = kSentinelIndex);

template <TimeStep kTimeStep>
MOCHI_FORCE_INLINE void SetupCollidingJacobians(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidState<kTimeStep> const& state,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CContactSamples<TimeStep::Current> const& samples, // Not templatized, they are constant
    CCollJacs<CollRole::Colliding>& outJacobians) {
  SetupCollidingJacobiansImpl(state.value, dofOffset, rigidInertia, samples, outJacobians);
}

// Compute the contact Jacobians as collider actor
void SetupColliderJacobiansImpl(
    TransformRT const& state,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CCollJacs<CollRole::Collider>& outJacobians,
    ContactJac::AuxView jacAux = {},
    Span<int const> dofsAux = {},
    int internalDofOffset = kSentinelIndex);

template <TimeStep kTimeStep>
MOCHI_FORCE_INLINE void SetupColliderJacobians(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidState<kTimeStep> const& state,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CCollJacs<CollRole::Collider>& outJacobians) {
  SetupColliderJacobiansImpl(state.value, dofOffset, rigidInertia, outJacobians);
}

/*
 * System executed when the solution of the non-linear problem is set. It MUST update the
 * position components of the rigid actor's internal state to make them consistent with the new
 * solution. It may OPTIONALLY update other quantities that are a function of the state (aka derived
 * state). The current implementation updates:
 * 1. CRigidState (state)
 * 2. CRootTransform (derived state)
 * Any derived state that is required for assembly and not updated in this system MUST be
 * updated in EntityAssemble or in mochi_solve's UpdateDerivedStateBeforeAssembly.
 */
void EntityPostNewSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Current>& rigidState,
    CRootTransform& rootTransform);

/*
 * System executed after the solution increment of the non-linear problem is updated. It MUST update
 * the position components of the rigid actor's internal state to make them consistent with the new
 * solution. It may OPTIONALLY update other quantities that are a function of the state (aka derived
 * state). The current implementation updates:
 * 1. CRigidState (state)
 * 2. CRootTransform (derived state)
 * Any derived state that is required for assembly and not updated in this system MUST be
 * updated in EntityAssemble or in mochi_solve's UpdateDerivedStateBeforeAssembly.
 */
void EntityPostNewIncrement(
    ColumnVectorView<real const> reference,
    ColumnVectorView<real const> increment,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CDirichletBC<real> const& dirichlet,
    CRigidState<TimeStep::Current>& rigidState,
    CRootTransform& rootTransform);

// Assemble the full DOFs of the rigid body. Includes gravity, inertia, and contact.
void EntityAssemble(
    AssemblyParams const& params,
    entt::entity e,
    CActorSnle& outActorSnle,
    ecs::Included<TagRigidActor>,
    ContactAssemblyReg reg,
    ecs::OptionalTag<TagUseGravity> hasGravityTag,
    ecs::OptionalTag<TagUseInertia> hasInertiaTag,
    ecs::OptionalTag<TagUseContact> hasContactTag,
    ecs::OptionalTag<TagUseNewtonEulerInertia> useNewtonEulerInertia,
    ecs::OptionalTag<TagQueryActiveContacts> queryActiveContacts,
    ecs::CtxGlobal<CSceneGravity const> sceneGravity,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CTimeIntegratorState const& intState,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidState<TimeStep::StageStart> const& stageStartPose,
    CRigidVel<TimeStep::StageStart> const& stageStartVel,
    CVelocityConstructionStep const* velocityStep,
    CRigidBodyInertia const& rigidInertia,
    CExternalForces const& externalForces,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>* activeCollisions);

/*
 * System to copy a column vector with the position state of the rigid actor to its CRigidState
 * component. The column vector usually contains the components of the non-linear problem solution
 * vector corresponding to the actor, thereby the name.
 */
template <TimeStep kTimeStep>
void EntitySetSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidState<kTimeStep>& outPose) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(solution.size() == RigidSize::kAll, "Invalid data size");
  outPose.value = TransformFromRawPose(solution.TopRows<RigidSize::kAll>(RigidSize::kAll));
}

/*
 * System to copy the position state of the rigid actor (i.e. CRigidState) to a column vector. The
 * column vector usually represents the components of the non-linear problem solution vector
 * corresponding to the actor, thereby the name.
 */
void EntityGetSolution(
    ColumnVectorView<real> outSolution,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidState<TimeStep::Current> const& state);

/*
 * ECS system to record the current state of a rigid actor.
 */
void RecordState(
    ecs::Included<TagRigidActor>,
    CRootTransform const& rootTransform,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidVel<TimeStep::Current> const& currVel,
    CRecordingData& outData);

/*
 * ECS system to possibly update vsym of the rigid velocity at the beginning of a time step.
 */
void UpdateVSym(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRigidActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    CRigidVel<TimeStep::Current>& outVel);

// Update the maximum world-space speed over the actor's current bounding volume.
void UpdateMaxGeometrySpeed(
    ecs::RequiredTag<TagRigidActor, TagActorIsAwake>,
    ecs::Excluded<TagStaticActor>,
    CRigidState<TimeStep::Current> const& state,
    CRigidVel<TimeStep::Current> const& vel,
    CRigidBodyInertia const& rigidInertia,
    CBoundingVolume const& bounds,
    CConservativeStepBounds& outStepBounds);

/*
 * [Differentiability] System to project a derived state gradient to a state gradient.
 * It computes dg/dq = dg/dx * dx/dq.
 * This is trivial for a rigid actor, where the derived state matches the state.
 */
MOCHI_FORCE_INLINE void ProjectDerivedStateGradient(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CDiffContainerDerivedState const& derivedStateGrad,
    CDiffContainerState& outStateGrad) {
  AsView(outStateGrad) = derivedStateGrad;
}

/*
 * [Differentiability] System to shift a derived state gradient.
 * It computes dg/dxold = dg/dDeltax * dDeltax/dxold
 */
MOCHI_FORCE_INLINE void ShiftDerivedStateGradient(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidState<TimeStep::Previous> const& prevPose,
    CDiffContainerDerivedState& outDerivedStateGrad) {
  ChainRigidGradientDDeltaDOld(
      currPose.value,
      prevPose.value,
      outDerivedStateGrad.TopRows<RigidSize::kDAll>(RigidSize::kDAll));
}

/*
 * System to transport a gradient according to Lie derivatives.
 */
void TransportGradient(
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outGradient,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CDofOffset const& dofOffset);

// Transpose the external-torque moving-chart term for the adjoint solve.
void AddExternalTorqueChartTerm(
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outGradient,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CDofOffset const& dofOffset,
    CExternalForces const& externalForces);

void InitializeOnce(entt::registry& reg);

// Get the mass of a rigid actor.
[[nodiscard]] real GetActorMass(entt::registry const& reg, entt::entity actor);

// World-space rigid velocity of an actor. The linear velocity is that of referencePointLocal.
struct RigidVelocity {
  Real3 linearVelocityWorld;
  Real3 angularVelocityWorld;
  Real3 referencePointLocal;
};

// Get the rigid velocity of an actor. Rigid actors (including links) report their velocity state,
// with reference point at the center of mass. Standalone static actors report their prescribed
// velocity if pending, or the finite difference of their root transforms otherwise, with reference
// point at the bounding-sphere center. Soft actors report CPrevRigidVelocity, with reference point
// at its approximate center of mass. Returns std::nullopt if the actor has no rigid velocity.
[[nodiscard]] std::optional<RigidVelocity> TryGetRigidVelocity(
    entt::registry const& reg,
    entt::entity actor);

} // namespace rigid

} // namespace mochi
