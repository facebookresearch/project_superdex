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

#include "mochi_contact.h"
#include "mochi_contact_anchors.h"
#include "mochi_ecs_utils.h"
#include "mochi_island.h"
#include "mochi_simulation.h"
#include "mochi_snle.h"

#include <mochi_core/utils/dynamic_array.h>

namespace mochi::diffsim {
// Forward declarations: this header only aliases these types as ECS components.
struct BackPropagationSolverParams;
struct BackPropagationSceneStats;
} // namespace mochi::diffsim

namespace mochi {

/**************************************************************************
  ECS components for differentiable scenes, islands and actors
*/

// Tag to denote a differentiable scene.
struct TagDifferentiableScene {};

// Tag set while differentiability is turned on (see MakeSceneNotDifferentiable).
struct TagDifferentiabilityEnabled {};

// Back-propagation call order. Output duals require Prepared. Input duals require Propagated.
enum class BackPropagationPhase {
  Idle, // Initial. Also after ResetBackPropagation, or if Prepare or BackPropagate fail midway.
  Prepared, // After PrepareBackPropagate.
  Propagated, // After BackPropagate.
};

// Current back-propagation phase of the scene.
struct CBackPropagationPhase {
  BackPropagationPhase value = BackPropagationPhase::Idle;
};

// Whether a differentiable scene with differentiability on is between PrepareBackPropagate and
// BackPropagate, where the output duals read the queries of the prepared step.
inline bool IsBackPropagationPrepared(entt::registry const& reg) {
  auto const* phase = reg.try_ctx<CBackPropagationPhase const>();
  return phase && phase->value == BackPropagationPhase::Prepared &&
      reg.try_ctx<TagDifferentiabilityEnabled const>();
}

// The backward step set up by PrepareBackPropagate: the state before the step and its dt.
struct CBackPropagationStep {
  StateHandle stateOld;
  real dtCurrent = 0_r;
};

// State setters are allowed before the first forward step of a rollout.
struct TagDifferentiableSimulationNotStarted {};

// Uncaptured. Construction step of a body's inherited stage-start velocity [s].
struct CVelocityConstructionStep {
  real value;
};

// Tag to denote a constraint with differentiable input (e.g. pose controller).
struct TagConstraintWithDifferentiableInput {};

// Component to store the differentiability solver parameters.
using CBackPropagationSolverParams = diffsim::BackPropagationSolverParams;

// Component to store the performance metrics of the last back-propagation step.
using CBackPropagationSceneStats = diffsim::BackPropagationSceneStats;

// Stores information on the size of the differentiable input of an island, necessary for sizing
// input vectors.
struct CIslandDiffInputInfo : NoCopy {
  int size = 0;
};

// Stores information on the statistics of an island backprop solve execution.
struct CIslandBackPropSolverStats : NoCopy {
  StageSolverStats stats;
  // Norm of the right-hand side of the adjoint solve.
  real rhsNorm = 0_r;
  // Number of fallbacks of the adjoint solve from PCG to MINRES, after a PCG breakdown.
  int numMinresFallbacks = 0;
  // Number of products of the adjoint solve that took a one-sided difference, because a gradient
  // discontinuity was inside the finite-difference stencil.
  int numOneSidedHessianVectorProducts = 0;
  // True if every finite-difference Hvp validation check this back-prop
  // performed (across every Hvp evaluation in the outer solve) passed its
  // tolerance. Only meaningful when BackPropagationSolverParams::validateFiniteDiff
  // is set; otherwise stays at its default of true. Aggregated into
  // BackPropagationSceneStats::finiteDiffValid via logical AND across islands.
  bool finiteDiffValid = true;
};

// Stores information on the size of the differentiable input of an actor, necessary for indexing
// input vectors.
struct CActorDiffInputInfo : NoCopy {
  int dofsSize = 0;
};

// Stores the offset of the differentiable input of an actor within an island, necessary for
// indexing input vectors.
struct CDiffInputOffset : NoCopy {
  int dofsOffset = 0;
};

// Pose adjoints receive gradients from output duals and expose them to input duals.
struct CDiffStateGrad {
  ColumnVector<real> value;

  CDiffStateGrad() = default;
  explicit CDiffStateGrad(int size) : value(ColumnVector<real>::Zero(size)) {}

  MOCHI_STRUCT_BEGIN(mochi::CDiffStateGrad);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_ATTRIBUTE(HasAdjoint);
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};
// Gradient w.r.t. the derived velocity (dual to v) between BackPropagate calls.
struct CDiffDerivedVelGrad {
  ColumnVector<real> value;

  CDiffDerivedVelGrad() = default;
  explicit CDiffDerivedVelGrad(int size) : value(ColumnVector<real>::Zero(size)) {}

  MOCHI_STRUCT_BEGIN(mochi::CDiffDerivedVelGrad);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_ATTRIBUTE(HasAdjoint);
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};
// Component to store contact-force adjoints, templatized by GradTarget. With GradTarget::Previous,
// it also takes the adjoint of the old pose from the joint friction anchors (see
// HandOffJointFrictionAnchorAdjoints).
template <GradTarget kGradTarget>
struct CDiffContactGrad : public ColumnVector<real> {
  using ColumnVector<real>::ColumnVector;
};
// Components to store temporary gradient data during the back-propagation step.
struct CDiffContainerState : public ColumnVector<real> {
  using ColumnVector<real>::ColumnVector;
};
struct CDiffContainerDerivedState : public ColumnVector<real> {
  using ColumnVector<real>::ColumnVector;
};
// Component to store gradients wrt pose targets computed during the back-propagation step.
struct CDiffTargetPoseGrad : NoCopy {
  ColumnVector<real> current; // Current-target Lie gradient, including a reconstructed old target
  ColumnVector<real> previous; // Old-target Lie gradient before the controller chain pullback
  ColumnVector<real> propagated; // Gradient accumulated from previous steps

  CDiffTargetPoseGrad() = default;
  explicit CDiffTargetPoseGrad(int size)
      : current(ColumnVector<real>::Zero(size)),
        previous(ColumnVector<real>::Zero(size)),
        propagated(ColumnVector<real>::Zero(size)) {}

  MOCHI_STRUCT_BEGIN(mochi::CDiffTargetPoseGrad);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_ATTRIBUTE(HasAdjoint);
  MOCHI_FIELD(propagated);
  // `current` and `previous` are not captured.
  MOCHI_STRUCT_END();
};
// Component to store the adjoint z of the back-propagation solve in the DoFs of an actor, read by
// the friction anchor adjoints. On articulated links, it is the adjoint in their rigid DoFs, set
// only in islands whose step read friction anchors.
struct CDiffSolveAdjoint : public ColumnVector<real> {
  CDiffSolveAdjoint() = default;
  explicit CDiffSolveAdjoint(int size) : ColumnVector<real>(ColumnVector<real>::Zero(size)) {}
  using ColumnVector<real>::operator=;
};
// Component to store the gradient wrt the pose-controller force of an articulated actor in the
// prepared step, from GetArticulatedControllerForceBackward. The back-propagation solve of the step
// reads it.
struct CDiffControllerForceGrad : public ColumnVector<real> {
  CDiffControllerForceGrad() = default;
  explicit CDiffControllerForceGrad(int size)
      : ColumnVector<real>(ColumnVector<real>::Zero(size)) {}
};
// Component to store the scene step counter at the last write of the external forces of an actor.
// Forces persist across steps, so a step inherits the forces of the step before unless they were
// written in between.
struct CExternalForcesSetStep {
  uint64_t value = 0;

  MOCHI_STRUCT_BEGIN(mochi::CExternalForcesSetStep);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};
// Component to store the gradient wrt the external forces of an actor as they were written, read by
// SetExternalForcesOnDofsBackward. Forces persist across steps, so it includes the gradient of the
// later steps that inherited them.
struct CDiffExternalForceGrad : NoCopy {
  ColumnVector<real> current; // Gradient wrt the forces of the step and of later inheriting steps
  ColumnVector<real> propagated; // Gradient from later steps that inherited the forces

  CDiffExternalForceGrad() = default;
  explicit CDiffExternalForceGrad(int size)
      : current(ColumnVector<real>::Zero(size)), propagated(ColumnVector<real>::Zero(size)) {}

  MOCHI_STRUCT_BEGIN(mochi::CDiffExternalForceGrad);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_ATTRIBUTE(HasAdjoint);
  MOCHI_FIELD(propagated);
  // `current` is not captured.
  MOCHI_STRUCT_END();
};
// Anchor-offset adjoints parallel to the corresponding Active/Pending anchor set. Pending carries
// incoming and handed-off state adjoints; Active accumulates the step-used-anchor adjoints.
// BackPropagate reverses drops from Active into the old Pending layout. Empty Pending means zero.
template <AnchorSet kSet>
struct CDiffFrictionAnchorGrad {
  DynamicArray<Real3> grads;

  MOCHI_TEMPLATE_BEGIN(mochi::CDiffFrictionAnchorGrad, kSet);
  MOCHI_ATTRIBUTE_IF(kSet == AnchorSet::Pending, CaptureState);
  MOCHI_ATTRIBUTE(HasAdjoint);
  MOCHI_FIELD(grads);
  MOCHI_TEMPLATE_END();
};
// Adjoint of the joint friction anchors of an articulated actor (CArticulatedJointFrictionAnchors),
// in its reduced DoFs (left increments for rotations): that of the anchors that the step read,
// carried from the back-propagation of the next step to that of the step before (see
// HandOffJointFrictionAnchorAdjoints). Empty means zero.
struct CDiffJointFrictionAnchorGrad {
  ColumnVector<real> grads;

  MOCHI_STRUCT_BEGIN(mochi::CDiffJointFrictionAnchorGrad);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_ATTRIBUTE(HasAdjoint);
  MOCHI_FIELD(grads);
  MOCHI_STRUCT_END();
};

/**************************************************************************
  Utility functions
*/

// Function to obtain TimeStep from GradTarget. Should not be called with GradTarget::PreviousDelta.
template <GradTarget kGradTarget>
TimeStep constexpr GetTimeStep() {
  if constexpr (kGradTarget == GradTarget::Current || kGradTarget == GradTarget::CurrentInput) {
    return TimeStep::Current;
  } else {
    static_assert(
        kGradTarget == GradTarget::Previous || kGradTarget == GradTarget::PreviousInput,
        "Unexpected grad target");
    return TimeStep::StageStart;
  }
}

// Get the colliding position at the appropriate time step. Only supported for TimeStep::Current and
// TimeStep::StageStart.
template <TimeStep kTimeStep>
Real3 const& GetCollidingPosition(ContactDetectionResult const& data, int contact) {
  static_assert(
      kTimeStep == TimeStep::Current || kTimeStep == TimeStep::StageStart,
      "Only TimeStep::Current and TimeStep::StageStart store colliding positions");
  return (kTimeStep == TimeStep::Current) ? data.posColliding[contact]
                                          : data.posCollidingStageStart[contact];
}

/**************************************************************************
  Back-propagation operations
*/

// Whether some actor of an island has contact-force queries. Only such islands have contact-force
// adjoints, which need the contacts at the solution.
[[nodiscard]] bool HasContactForceQueries(
    entt::registry const& reg,
    CIslandDescendants const& descendants);

void PrepareBackPropagation(entt::registry& reg);

void BackPropagationSolve(entt::registry& reg);

/**************************************************************************
  Per-actor systems
*/

// System to emplace differentiability components on actors
void EmplaceDifferentiabilityComponents(
    int numDerivedStateDofs,
    entt::registry& reg,
    entt::entity e,
    CActorDofInfo const& dofInfo);

// System to emplace components for differentiable contact forces
void EmplaceDifferentiableContactComponents(
    entt::registry& reg,
    entt::entity e,
    CActorDofInfo const& dofInfo);

// System to emplace differentiability components on constraints
void EmplaceConstraintDifferentiabilityComponents(entt::registry& reg, entt::entity e);

// System to reset back-propagation components between runs.
void ResetBackPropagationContainers(
    CDiffStateGrad& outGradState,
    CDiffDerivedVelGrad& outDerivedVelGrad,
    CDiffExternalForceGrad& outExternalForceGrad,
    CDiffTargetPoseGrad* outTargetPoseGrad);

// System to reset the friction anchor adjoints between runs. Separate from
// ResetBackPropagationContainers, because articulated links have anchor adjoints but no state
// adjoint.
void ResetFrictionAnchorAdjoints(
    CDiffFrictionAnchorGrad<AnchorSet::Active>& active,
    CDiffFrictionAnchorGrad<AnchorSet::Pending>& pending);

// System to reset the joint friction anchor adjoints of articulated actors between runs.
void ResetJointFrictionAnchorAdjoints(CDiffJointFrictionAnchorGrad& anchorGrad);

// System to reset contact force adjoints before running backward contact queries.
void PrepareContactForceAdjoints(
    CQueryActorContactForces const& queryActorContactForces,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& outActiveCollisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current>& outActiveCollisionsSync,
    CCollJacs<CollRole::Collider>* outColliderJacs);

// Adds a gradient wrt the pose of a rigid actor, the translation of its CoM and a world-frame
// rotation increment, to its state adjoint. A link adds it through its forward kinematics to the
// state adjoint of its articulated actor. Static actors have no state adjoint.
void AddRigidPoseGradient(
    entt::registry& reg,
    entt::entity e,
    ColumnVectorView<real const, RigidSize::kDAll> gradPose);

// Accumulates the adjoints gradForce and gradTorque of the world-frame total contact force and
// torque about the CoM of the dynamic rigid actor e (see UpdateQueryActorContactForces), from its
// collisions with exclusiveCollider, or all of them if it is entt::null. Must be called after
// PrepareBackPropagate and before BackPropagate.
void AddContactWrenchWorldAdjoints(
    entt::registry& reg,
    entt::entity e,
    entt::entity exclusiveCollider,
    Vec4r gradForce,
    Vec4r gradTorque);

// System to accumulate contact force adjoints to actor level. With elasto-plastic friction, it also
// adds the direct dependence of the queried contact forces on the anchor offsets that the step
// read.
void AccumulateContactForceAdjoints(entt::registry& reg);

// After restoring the old state except Active anchors and adjoints, reverse the forward drop:
// scatter the Active gradient into the old Pending layout, leaving dropped-anchor entries zero.
void ReverseFrictionAnchorDropAdjoints(
    CDiffFrictionAnchorGrad<AnchorSet::Active>& activeGrad,
    CDiffFrictionAnchorGrad<AnchorSet::Pending>& pendingGrad,
    CFrictionAnchors<AnchorSet::Active> const& activeAnchors,
    CFrictionAnchors<AnchorSet::Pending> const& pendingAnchors);

// Back-propagates through the friction anchor advance of the step (AdvanceFrictionAnchorOffsets),
// before the back-propagation solve: adds the contributions of the anchor-offset adjoint to
// CDiffContactGrad and its direct contribution to the offsets that the step read. Call after
// AccumulateContactForceAdjoints.
void AccumulateFrictionAnchorAdjoints(entt::registry& reg);

// Adds the dependence of the solve on the anchor offsets that the step read, using the solve's
// adjoint (CDiffSolveAdjoint), and stores their adjoint for the step before it. Call after
// BackPropagationSolve, before restoring the old state.
void PropagateFrictionAnchorAdjoints(entt::registry& reg);

namespace differentiable {
void InitializeOnce(entt::registry& reg);
}

} // namespace mochi
