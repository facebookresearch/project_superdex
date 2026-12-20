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

#include "mochi_rigid.h"

#include "mochi_actor_convergence.h"
#include "mochi_common_components.h"
#include "mochi_contact.h"
#include "mochi_contact_anchors.h"
#include "mochi_contact_filter.h"
#include "mochi_differentiable.h"
#include "mochi_discretization_components.h"
#include "mochi_discretization_functions.h"
#include "mochi_ecs.h"
#include "mochi_integration.h"
#include "mochi_simulation.h"
#include "mochi_snle.h"

#include <mochi_core/contact/dmap.h>
#include <mochi_core/geometry/any_shape.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/grid_sdf.h>
#include <mochi_core/linear_algebra/krylov_interop.h>
#include <mochi_core/linear_algebra/utils/assembly.h>
#include <mochi_core/utils/differentiability.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/quaternion.h>
#include <mochi_core/utils/rigid_body_assembly.h>
#include <mochi_core/utils/rigid_body_utils.h>
#include <mochi_core/utils/spmat_utils.h>

#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

using namespace mochi;
using namespace mochi::dmap;

/*****************************************************************************************************
  Utilities
*/

void rigid::EntityGetSolution(
    ColumnVectorView<real> outSolution,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidState<TimeStep::Current> const& state) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(outSolution.size() == RigidSize::kAll, "Invalid data size");
  TransformToRawPose(state.value, outSolution.TopRows<RigidSize::kAll>(RigidSize::kAll));
}

// Moves the state origin of a standalone dynamic rigid actor to `newOrigin`, and re-expresses the
// previous pose and the pose history, if any, relative to it. The caller updates the current pose.
static void MoveStateOrigin(
    Double3 const& newOrigin,
    CRigidState<TimeStep::Previous>* prevPose,
    CIntegrationRigidStates* intPoses,
    CRootTransform& rootTransform) {
  Double3 const oldOrigin = rootTransform.stateOrigin;
  if (prevPose) {
    prevPose->value = Rebase(prevPose->value, oldOrigin, newOrigin);
  }
  if (intPoses) {
    for (auto& pose : intPoses->prevSteps) {
      pose.value = Rebase(pose.value, oldOrigin, newOrigin);
    }
  }
  rootTransform.stateOrigin = newOrigin;
}

void rigid::SetRootTransform(
    PreciseTransformRT worldFromLocal,
    ecs::OptionalTag<TagArticulatedLinkActor> isLink,
    CRigidBodyInertia const& rbInertia,
    CRootTransform& rootTransform,
    CRigidState<TimeStep::Current>& outCurrState,
    CRigidState<TimeStep::Previous>* prevPose,
    CIntegrationRigidStates* intPoses) {
  rootTransform.SetPreciseWorldFromLocal(worldFromLocal);

  // Sum in double: rounding the COM at the world scale would misplace the body far from the origin.
  Double3 const com = worldFromLocal.translation +
      StaticCast<Double3>(ToReal3(worldFromLocal.rotation * rbInertia.GetCenterOfMassLocal()));
  if (!isLink) {
    MoveStateOrigin(com, prevPose, intPoses, rootTransform);
  }

  outCurrState.value.SetTranslation(StaticCast<Real3>(com - rootTransform.stateOrigin));
  outCurrState.value.SetRotation(worldFromLocal.rotation);
}

void rigid::SetVelocity(
    Real3 const& linearVelocityWorld,
    Real3 const& angularVelocityWorld,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidVel<TimeStep::Current>& outCurrVel) {
  outCurrVel.value.SetVCom(ToSimd(linearVelocityWorld));
  outCurrVel.value.SetOmega(ToSimd(angularVelocityWorld));
}

// If outNonPotentialEnergy and outNonPotentialGradient are not null, they receive the energy and
// gradient of the non-potential terms (see HasNonPotentialTerms) summed over the contacts. Returns
// whether it reported any. If outTrustMargin is not null, it is lowered to the minimum trust margin
// of the contacts (see ComputeBatchTrustMargin).
template <GradTarget kGradTarget>
[[nodiscard]] static bool AssembleRigidBodyAsyncContactResponse(
    ContactAssemblyReg reg,
    entt::entity e,
    ecs::OptionalTag<TagQueryActiveContacts> queryActiveContacts,
    ContactEvalConfig const& config,
    CTimeIntegratorState const& intState,
    TransformRT const& pose,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& collisions,
    double* outEnergy,
    RigidGradient* outGradient,
    RigidHessian* outHessian,
    double* outNonPotentialEnergy,
    RigidGradient* outNonPotentialGradient,
    real* outTrustMargin) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(
      (!outEnergy || *outEnergy == 0.0) && (!outGradient || *outGradient == RigidGradient{}) &&
          (!outHessian || *outHessian == RigidHessian{}) &&
          (!outNonPotentialEnergy || *outNonPotentialEnergy == 0.0) &&
          (!outNonPotentialGradient || *outNonPotentialGradient == RigidGradient{}),
      "Expected this to be the first assembly term, with zero energy");
  MOCHI_ASSERT_VERBOSE(
      kGradTarget == GradTarget::Current || !outHessian,
      "The contact DResidual only supports GradTarget::Current.");
  MOCHI_ASSERT_VERBOSE(
      (outNonPotentialEnergy == nullptr) == (outNonPotentialGradient == nullptr),
      "The non-potential energy and gradient must be requested together.");

  bool const assemEnergy = (outEnergy != nullptr);
  bool const assemGradient = (outGradient != nullptr);
  bool const assemHessian = (outHessian != nullptr);
  bool const storeForces = assemGradient && queryActiveContacts;
  bool reportedNonPotential = false;

  auto const weights = GetContactSampleWeights(reg, e);

  // Gradient and Hessian accumulation terms across all colliders
  Vec4r outGradientCom = {};
  Vec4r outGradientRot = {};
  Vec4r outNonPotentialGradientCom = {};
  Vec4r outNonPotentialGradientRot = {};
  VMatrix3x3r outHessianCom = {};
  VMatrix3x3r outHessianRot = {};
  VMatrix3x3r outHessianMix = {};

  Double3 const stateOrigin = reg.get<CRootTransform const>(e).stateOrigin;

  // For each actor with which we have async contact
  for (auto& collision : collisions) {
    auto contactParams = GetContactPairParams(reg, e, collision.colliderEntity);

    ContactDetectionResult& contactQuery = collision.collisionResult;
    int const numPoints = isize(contactQuery.sampleIndices);

    // WARNING: If this implementation is modified, consider modifying also
    // AccumulateRigidContactForceAdjoints, which is its dual for differentiability.

    // Contact res and dres are expressed in the collider's local frame.
    // Notation: (trans, rot) is the collider's root transform; p is the contact point in world
    // frame; p' is the contact point in collider's local frame:
    //   p = rot * p' + trans
    // com is the actor's COM in world frame; com' is the actor's COM in collider's local frame:
    //   com = rot * com' + trans
    // jVec is the lever arm from the actor's COM to the contact point, in collider's local frame:
    //   jVec = p' - com'
    // Trans jac: rotT
    // Rot jac: rotT * sk(com - p) = -sk(jVec) * rotT
    // Trans jac transpose: rot
    // Rot jac transpose: rot * sk(jVec)
    //
    // The per-contact contribution to the actor's energy Hessian (world frame) factors as
    //   J^T * (-df_world) * J,   J = [I, -sk(r)],   r = p - com = rot * jVec,
    // giving the three blocks:
    //   H_trans-trans = -df_world
    //   H_trans-rot   = df_world * sk(r)
    //   H_rot-rot     = sk(r) * df_world * sk(r)
    // In local frame, sk(r) = rot * sk(jVec) * rotT, so each block reduces to
    // R * (local sandwich) * R^T, which we sum over the contact points and rotate once.

    // Fetch the collider's world-from-local rotation and precompute the actor COM in the collider's
    // local frame.
    PreciseTransformRT const worldFromCollider = ToPreciseTransformRT(
        GetStaticColliderTransform<GetTimeStep<kGradTarget>()>(
            intState,
            reg,
            collision.colliderEntity,
            reg.get<CRootTransform const>(collision.colliderEntity)));
    auto const [rot, rotT] = ToVMatrix3x3_WithTranspose(worldFromCollider.rotation);
    Vec4r const comColliderSpace = ToSimd(
        worldFromCollider.rotation.GetConjugate() *
        Rebase(pose.GetTranslation(), stateOrigin, worldFromCollider.translation));

    if (storeForces) {
      contactQuery.forcePerUnitArea.resize_noinit(numPoints);
    }
    std::optional<RigidContactSums> nonPotentialSums;
    if (outNonPotentialEnergy &&
        HasNonPotentialTerms(contactParams, config.validCollidingNormals)) {
      nonPotentialSums.emplace();
      reportedNonPotential = true;
    }
    RigidContactSums const sums = ComputeRigidContactSums<kGradTarget>(
        Interval<int>{0, numPoints},
        contactQuery,
        contactParams,
        MakeContactEvalConfigForCollider(config, reg, collision.colliderEntity, contactParams),
        intState.dtStage,
        weights,
        comColliderSpace,
        assemEnergy,
        assemGradient,
        assemHessian,
        storeForces ? MakeSpan(contactQuery.forcePerUnitArea) : Span<Real3>{},
        nonPotentialSums ? &*nonPotentialSums : nullptr,
        outTrustMargin);
    if (assemEnergy) {
      *outEnergy += sums.energy;
    }

    // Rotate the per-collider local-frame sums into world frame (R * _ * R^T for matrices, R * _
    // for vectors) and accumulate into the actor's gradient/Hessian.
    if (assemGradient) {
      outGradientCom -= DotVecMat3x3(sums.force, rotT);
      outGradientRot -= DotVecMat3x3(sums.torque, rotT);
    }
    if (nonPotentialSums) {
      *outNonPotentialEnergy += nonPotentialSums->energy;
      outNonPotentialGradientCom -= DotVecMat3x3(nonPotentialSums->force, rotT);
      outNonPotentialGradientRot -= DotVecMat3x3(nonPotentialSums->torque, rotT);
    }

    if (assemHessian) {
      // The Hessian requires GradTarget::Current, whose force derivatives are symmetric, so the
      // Hessian is symmetric and outHessianMix accumulates its rot-trans block, -sum(sk(jVec) w D).
      outHessianCom -= Dot3x3(rot, Dot3x3(sums.dForce, rotT));
      outHessianRot += Dot3x3(rot, Dot3x3(sums.skewDForceSkew, rotT));
      outHessianMix -= Dot3x3(Dot3x3(rot, sums.skewDForce), rotT);
    }
  }

  // Store outputs
  if (assemGradient) {
    Store(outGradient->data(), outGradientCom);
    Store<RigidSize::kDRot>(outGradient->data() + RigidSize::kDTrans, outGradientRot);
  }
  if (outNonPotentialGradient) {
    Store(outNonPotentialGradient->data(), outNonPotentialGradientCom);
    Store<RigidSize::kDRot>(
        outNonPotentialGradient->data() + RigidSize::kDTrans, outNonPotentialGradientRot);
  }
  if (assemHessian) {
    StoreSubmatrix<RigidSize::kDTrans, RigidSize::kDTrans, RigidSize::kDAll, RigidSize::kDAll>(
        *outHessian, Int2{0, 0}, outHessianCom);
    StoreSubmatrix<RigidSize::kDRot, RigidSize::kDRot, RigidSize::kDAll, RigidSize::kDAll>(
        *outHessian, Int2{RigidSize::kDTrans, RigidSize::kDTrans}, outHessianRot);
    StoreSubmatrix<RigidSize::kDTrans, RigidSize::kDRot, RigidSize::kDAll, RigidSize::kDAll>(
        *outHessian, Int2{0, RigidSize::kDTrans}, Transpose3x3(outHessianMix));
    StoreSubmatrix<RigidSize::kDRot, RigidSize::kDTrans, RigidSize::kDAll, RigidSize::kDAll>(
        *outHessian, Int2{RigidSize::kDTrans, 0}, outHessianMix);
  }
  return reportedNonPotential;
}

/*****************************************************************************************************
  ECS Dynamic Rigid-body Actor Utils
*/

// Whether the external forces include a nonzero torque.
[[nodiscard]] static bool HasTorque(CExternalForces const& externalForces) {
  for (int i = 0; i < isize(externalForces.dofs); ++i) {
    if (externalForces.dofs[i] >= RigidSize::kDTrans && externalForces.forces[i] != 0_r) {
      return true;
    }
  }
  return false;
}

static void ComputePoseAtStageStart(
    CTimeIntegratorState const& intState,
    CIntegrationRigidStates& intPoses,
    CRigidState<TimeStep::StageStart>& stageStartPose) {
  // Pose is a differential variable. Use integration utilities to compute its value at the
  // beginning of the stage.
  integration::ApplyTimeIntegration<TimeTarget::StageStart>(intState, intPoses, stageStartPose);
}

void mochi::rigid::ComputeRootTransformAtStageStart(
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::StageStart> const& stageStartPose,
    CRootTransform& rootTransform) {
  rootTransform.SetPreciseWorldFromLocalStageStart(RigidStateToPreciseRootTransform(
      rigidInertia.GetCenterOfMassLocal(), stageStartPose.value, rootTransform.stateOrigin));
}

void mochi::rigid::ComputeRootTransformCurrent(
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Current> const& currPose,
    CRootTransform& rootTransform) {
  rootTransform.SetPreciseWorldFromLocal(RigidStateToPreciseRootTransform(
      rigidInertia.GetCenterOfMassLocal(), currPose.value, rootTransform.stateOrigin));
}

void mochi::rigid::ComputeVelocityAtStageStart(
    CTimeIntegratorState const& intState,
    CIntegrationRigidVels& intVels,
    CRigidVel<TimeStep::StageStart>& stageStartVel) {
  // Velocity is a differential variable. Use integration utilities to compute its value at the
  // beginning of the stage.
  integration::ApplyTimeIntegration<TimeTarget::StageStart>(intState, intVels, stageStartVel);
}

void mochi::rigid::ComputeVelocityAtStageEnd(
    CTimeIntegratorState const& intState,
    CRigidState<TimeStep::StageStart> const& stageStartPose,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidVel<TimeStep::Current>& currVel) {
  // Velocity is a differential variable but it's not explicitly solved for to reduce the number of
  // DoFs in the solver. Velocity at the end of the stage is recovered via finite differences of the
  // poses at the beginning and at the end of the stage.
  currVel.value.SetFromFiniteDifferencePose(stageStartPose.value, currPose.value, intState.dtStage);
}

static void ComputePoseAtTimeStepEnd(
    CTimeIntegratorState const& intState,
    CIntegrationRigidStates& intPoses,
    CRigidState<TimeStep::Current>& currPose) {
  // Pose is a differential variable. Use integration utilities to compute its value at the end of
  // the step.
  integration::ApplyTimeIntegration<TimeTarget::StepEnd>(intState, intPoses, currPose);
}

void mochi::rigid::ComputeVelocityAtTimeStepEnd(
    CTimeIntegratorState const& intState,
    CIntegrationRigidVels& intVels,
    CRigidVel<TimeStep::Current>& currVel) {
  // Velocity is a differential variable. Use integration utilities to compute its value at the end
  // of the step.
  integration::ApplyTimeIntegration<TimeTarget::StepEnd>(intState, intVels, currVel);
}

static void HandleSolverDivergence(
    CConvergenceStatus const& convergence,
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Previous> const& prevPose,
    CRigidState<TimeStep::Current>& currPose,
    CRigidVel<TimeStep::Current>& currVel,
    CRootTransform& rootTransform) {
  if (convergence.stageStatus == ConvergenceStatus::Diverged) {
    // If diverged, reset velocity to zero and pose to that at the previous time step. Do not reset
    // pose at the beginning of the stage since there is no guarantee that's a safe state.
    currPose.value = prevPose.value;
    currVel.value.SetZero();
    rigid::ComputeRootTransformCurrent(rigidInertia, currPose, rootTransform);
  }
}

void mochi::rigid::EntityIncrementStep(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidVel<TimeStep::Current>& currVel,
    CRigidState<TimeStep::Previous>& prevPose,
    CRigidVel<TimeStep::Previous>& prevVel) {
  MOCHI_PROFILE_SCOPE();
  prevPose.value = currPose.value;
  prevVel.value = currVel.value;

  // Reset current velocity to zero.
  currVel.value.SetZero();
}

void mochi::rigid::EntityReconstructPreviousStep(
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
    CRootTransform& rootTransform) {
  // Transform and velocity are both differential variables.
  auto const method = simParams->integrationMethod;
  integration::ReconstructPreviousPoseFromHistoryOrExtrapolate(
      method, time.value, intPoses, currPose, currVel, outPrevPose);
  integration::ReconstructPreviousVelocityFromHistoryOrCopy(method, intVels, currVel, outPrevVel);

  // Keep worldFromLocalPrev root-transform consistent.
  rootTransform.worldFromLocalPrev = ToTransformRT(RigidStateToPreciseRootTransform(
      rigidInertia.GetCenterOfMassLocal(), outPrevPose.value, rootTransform.stateOrigin));
}

void mochi::rigid::RecenterState(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Current>& currPose,
    CRigidState<TimeStep::Previous>& prevPose,
    CIntegrationRigidStates& intPoses,
    CRootTransform& rootTransform) {
  Double3 const oldOrigin = rootTransform.stateOrigin;
  Double3 const newOrigin = oldOrigin + StaticCast<Double3>(currPose.value.GetTranslation());
  currPose.value = Rebase(currPose.value, oldOrigin, newOrigin);
  MoveStateOrigin(newOrigin, &prevPose, &intPoses, rootTransform);

  // Keep the root transform derived from the shifted state.
  ComputeRootTransformCurrent(rigidInertia, currPose, rootTransform);
}

void mochi::rigid::EntityPreFirstStage(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CTimeIntegratorState const& intState,
    CRigidState<TimeStep::Previous> const& prevPose,
    CRigidVel<TimeStep::Previous> const& prevVel,
    CIntegrationRigidStates& intPoses,
    CIntegrationRigidVels& intVels) {
  MOCHI_PROFILE_SCOPE();
  integration::ApplyTimeIntegrationStepStart(
      !preserveHistory, intState, intPoses, prevPose, intPoses.stepStart);
  integration::ApplyTimeIntegrationStepStart(
      !preserveHistory, intState, intVels, prevVel, intVels.stepStart);
}

void mochi::rigid::EntityPreStage(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidBodyInertia const& rigidInertia,
    CTimeIntegratorState const& intState,
    CIntegrationRigidStates& intPoses,
    CIntegrationRigidVels& intVels,
    CRigidState<TimeStep::StageStart>& stageStartPose,
    CRigidVel<TimeStep::StageStart>& stageStartVel,
    CRootTransform& rootTransform) {
  MOCHI_PROFILE_SCOPE();
  // Compute pose, root transform, and velocity at the beginning of the stage.
  ComputePoseAtStageStart(intState, intPoses, stageStartPose);
  ComputeRootTransformAtStageStart(rigidInertia, stageStartPose, rootTransform);
  ComputeVelocityAtStageStart(intState, intVels, stageStartVel);
}

void mochi::rigid::EntityPostStage(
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
    CIntegrationRigidVels& intVels) {
  MOCHI_PROFILE_SCOPE();
  // Compute the velocity at the end of the stage.
  ComputeVelocityAtStageEnd(intState, stageStartPose, currPose, currVel);

  // Reset pose and velocity if the solver diverged.
  HandleSolverDivergence(convergence, rigidInertia, prevPose, currPose, currVel, rootTransform);

  // Pose and velocity are differential variables. Push them to the vectors containing the poses and
  // velocities at the end of each time integration stage.
  intPoses.stages[intState.currentStage].value = currPose.value;
  intVels.stages[intState.currentStage].value = currVel.value;
}

void mochi::rigid::EntityPostLastStage(
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CRigidBodyInertia const& rigidInertia,
    CTimeIntegratorState const& intState,
    CIntegrationRigidStates& intPoses,
    CIntegrationRigidVels& intVels,
    CRigidState<TimeStep::Current>& currPose,
    CRigidVel<TimeStep::Current>& currVel,
    CRootTransform& rootTransform) {
  MOCHI_PROFILE_SCOPE();
  // Compute pose and velocity at the end of the time step.
  ComputePoseAtTimeStepEnd(intState, intPoses, currPose);
  ComputeRootTransformCurrent(rigidInertia, currPose, rootTransform);
  ComputeVelocityAtTimeStepEnd(intState, intVels, currVel);
}

void rigid::SetupCollidingJacobiansImpl(
    TransformRT const& state,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CContactSamples<TimeStep::Current> const& samples,
    CCollJacs<CollRole::Colliding>& outJacobians,
    ContactJac::AuxView jacAux,
    Span<int const> dofsAux,
    int internalDofOffset) {
  MOCHI_PROFILE_SCOPE();

  // Create rigid-structure differentiable map, shared by all Jacobians
  DMapRigidStructure drigidStructure(0, dofOffset.dofsOffset);
  DMap<DMapRigidStructure> dmapRigidStructure(&drigidStructure);

  // Compute Jacobians
  for (auto& jac : outJacobians) {
    // Async pairs and pairs without contacts leave any slices inactive, as invalidated.
    if (!jac.isSync || jac.query->sampleIndices.empty()) {
      continue;
    }
    auto jacs = jac.PrepareJacs(1);
    if (jac.useContactSums) {
      dmapRigidStructure.GetJac(jac.query->sampleIndices, jacs);
    } else {
      // Create regular differentiable map
      DMapRTInput dtransform(
          0,
          state.GetRotation(),
          rigidInertia.GetCenterOfMassLocal(),
          dofOffset.dofsOffset,
          samples.positions,
          jac.query->jacColliderFromWorld);
      DMap<DMapRTInput> dmap(&dtransform);
      dmap.GetJac(jac.query->sampleIndices, jacs);
    }
    if (jacAux) {
      jacs[0].SetJacAux(jacAux, dofOffset.dofsOffset, dofsAux, internalDofOffset);
    }
    jacs[0].CompressIndices();
  }
}

void rigid::SetupColliderJacobiansImpl(
    TransformRT const& state,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CCollJacs<CollRole::Collider>& outJacobians,
    ContactJac::AuxView jacAux,
    Span<int const> dofsAux,
    int internalDofOffset) {
  MOCHI_PROFILE_SCOPE();

  // Create differentiable maps
  DMapRTOutput dtransform(
      0, state.GetRotation(), rigidInertia.GetCenterOfMassLocal(), dofOffset.dofsOffset);
  DMap<DMapRTOutput> dmap(&dtransform);
  DMapRigidStructure drigidStructure(0, dofOffset.dofsOffset);
  DMap<DMapRigidStructure> dmapRigidStructure(&drigidStructure);

  // Compute Jacobians
  for (auto& jac : outJacobians) {
    // Pairs without contacts leave any slices inactive, as invalidated.
    if (jac.query->sampleIndices.empty()) {
      continue;
    }
    auto jacs = jac.PrepareJacs(1);
    if (jac.useContactSums) {
      dmapRigidStructure.GetJac(jac.query->sampleIndices, jacs);
    } else {
      dtransform.SetData(jac.query);
      dmap.GetJac({}, jacs);
    }
    if (jacAux) {
      jacs[0].SetJacAux(jacAux, dofOffset.dofsOffset, dofsAux, internalDofOffset);
    }
    jacs[0].CompressIndices();
  }
}

template <bool kIsSync>
void mochi::rigid::SetupActiveCollisionNormals(
    ecs::RequiredTag<TagRigidActor>,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CContactSamples<TimeStep::Current> const& samples,
    CRootTransform const& transform,
    CActiveCollisions<kIsSync, TimeStep::Current>& activeCollisions) {
  MOCHI_PROFILE_SCOPE();

  MOCHI_ASSERT_VERBOSE(
      samples.normals.has_value() && samples.normals->size() == samples.positions.size(),
      "Contact sample normals should be pre-computed for rigid actors");

  auto const explicitNormals = simParams->experimentalEval.explicitNormals;
  auto const rotWorldFromCollidingT = ToVMatrix3x3Transpose(
      explicitNormals ? transform.worldFromLocalStageStart.GetRotation()
                      : transform.worldFromLocal.GetRotation());

  // The loops below access the arrays through local spans, which the stores of the normals can't
  // alias, so the compiler needn't reload their pointers and sizes per contact.
  auto const normals = MakeConstSpan(*samples.normals);

  for (auto& activeCollision : activeCollisions) {
    auto& collisionResult = activeCollision.collisionResult;
    int const numContacts = isize(collisionResult.sampleIndices);
    if (numContacts == 0) {
      continue;
    }

    collisionResult.normalColliding.resize_noinit(numContacts);

    auto const sampleIndices = MakeConstSpan(collisionResult.sampleIndices);
    auto const normalColliding = MakeSpan(collisionResult.normalColliding);
    auto const jacColliderFromWorld = MakeConstSpan(
        explicitNormals ? collisionResult.jacColliderFromWorldStageStart
                        : collisionResult.jacColliderFromWorld);
    MOCHI_ASSERT_VERBOSE(
        jacColliderFromWorld.size() == 1 || isize(jacColliderFromWorld) == numContacts,
        "The contacts must share one collider Jacobian or have one each.");

    if (jacColliderFromWorld.size() == 1) {
      // All contacts share one Jacobian, e.g. with rigid colliders.
      auto const jacColliderFromCollidingT =
          Dot3x3(rotWorldFromCollidingT, Transpose3x3(jacColliderFromWorld[0]));
      for (int i = 0; i < numContacts; ++i) {
        normalColliding[i] =
            ToReal3(DotVecMat3x3(ToSimd(normals[sampleIndices[i]]), jacColliderFromCollidingT));
      }
    } else {
      for (int i = 0; i < numContacts; ++i) {
        auto const normalWorld =
            DotVecMat3x3(ToSimd(normals[sampleIndices[i]]), rotWorldFromCollidingT);
        normalColliding[i] = ToReal3(DotMatVec3x3(jacColliderFromWorld[i], normalWorld));
      }
    }
  }
}

#define MOCHI_SPECIALIZE_SETUP_ACTIVE_COLLISIONS_KINEMATICS(isSync) \
  template void mochi::rigid::SetupActiveCollisionNormals<isSync>(  \
      ecs::RequiredTag<TagRigidActor>,                              \
      ecs::CtxGlobal<CSimulationParams const>,                      \
      CContactSamples<TimeStep::Current> const&,                    \
      CRootTransform const&,                                        \
      CActiveCollisions<isSync, TimeStep::Current>&);
MOCHI_SPECIALIZE_SETUP_ACTIVE_COLLISIONS_KINEMATICS(/*kIsSync*/ true);
MOCHI_SPECIALIZE_SETUP_ACTIVE_COLLISIONS_KINEMATICS(/*kIsSync*/ false);
#undef MOCHI_SPECIALIZE_SETUP_ACTIVE_COLLISIONS_KINEMATICS

static void EntityPostNewSolutionImpl(
    ColumnVectorView<real const, RigidSize::kAll> solution,
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Current>& rigidState,
    CRootTransform& rootTransform) {
  MOCHI_PROFILE_SCOPE();

  // Update internal state
  rigid::EntitySetSolution(solution, {}, {}, rigidState);

  // Update actor root transform
  rigid::ComputeRootTransformCurrent(rigidInertia, rigidState, rootTransform);
}

void mochi::rigid::EntityPostNewSolution(
    ColumnVectorView<real const> solution,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CRigidState<TimeStep::Current>& rigidState,
    CRootTransform& rootTransform) {
  auto solData = solution.MiddleRows<RigidSize::kAll>(dofOffset.poseOffset, RigidSize::kAll);
  EntityPostNewSolutionImpl(solData, rigidInertia, rigidState, rootTransform);
}

void mochi::rigid::EntityPostNewIncrement(
    ColumnVectorView<real const> reference,
    ColumnVectorView<real const> increment,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CDofOffset const& dofOffset,
    CRigidBodyInertia const& rigidInertia,
    CDirichletBC<real> const& dirichlet,
    CRigidState<TimeStep::Current>& rigidState,
    CRootTransform& rootTransform) {
  auto ref = reference.MiddleRows<RigidSize::kAll>(dofOffset.poseOffset, RigidSize::kAll);
  auto inc = increment.MiddleRows<RigidSize::kDAll>(dofOffset.dofsOffset, RigidSize::kDAll);
  ColumnVector<real, RigidSize::kAll> sol;
  // Add the increment translation to the reference translation
  Store(sol.data(), Load<Vec4r>(ref.data()) + Load<Vec4r>(inc.data()));
  // Compose the increment rotation with the reference rotation. Normalize to avoid drift.
  auto rot =
      Quaternion::FromRotationVector(Load<RigidSize::kDRot, Vec4r>(&inc[RigidSize::kDTrans])) *
      Quaternion(Load<RigidSize::kRot, Vec4r>(&ref[RigidSize::kTrans]));
  rot = Normalize(rot);
  Store<RigidSize::kRot>(&sol[RigidSize::kTrans], rot.data);

  // Apply Dirichlet boundary conditions explicitly, because the rotation composition may add noise.
  SetDirichletBCs(dirichlet, sol);

  EntityPostNewSolutionImpl(sol, rigidInertia, rigidState, rootTransform);
}

void mochi::rigid::EntityAssemble(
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
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>* activeCollisions) {
  MOCHI_PROFILE_SCOPE();

  // If this is an input grad target, all we need to do is resize the residual to 0
  auto const gradTarget = params.gradTarget;
  if (IsInputGradTarget(gradTarget)) {
    MOCHI_ASSERT_VERBOSE(
        !params.assemObj && params.assemRes && !params.assemDRes, "Invalid request");
    outActorSnle.fullResidual.Resize(0);
    return;
  }

  // Prepare energy call arguments
  double tempEnergy{};
  double* energy = params.assemObj ? &tempEnergy : nullptr;
  RigidGradient tempGradient{};
  RigidGradient* gradient = params.assemRes ? &tempGradient : nullptr;
  RigidHessian tempHessian{};
  RigidHessian* hessian = params.assemDRes ? &tempHessian : nullptr;
  bool const assembleInertia = hasInertiaTag && IsFinite(intState.dtStage) &&
      IsAssemblyNeeded(StateDependency::SecondOrder, false /*inputDependency*/, gradTarget);
  bool const assembleExternalForces = !externalForces.Empty() &&
      IsAssemblyNeeded(StateDependency::ZeroOrder, false /*inputDependency*/, gradTarget);

  // Newton-Euler inertia and external torques report their non-potential terms with the objective
  bool const reportsNonPotential = ReportsNonPotentialTerms(params, simParams.value) &&
      ((assembleInertia && useNewtonEulerInertia) ||
       (assembleExternalForces && HasTorque(externalForces)));
  RigidNonPotentialTerms tempNonPotential;
  RigidNonPotentialTerms* nonPotential = reportsNonPotential ? &tempNonPotential : nullptr;

  // So do the non-potential terms of contact.
  bool const reportsContactNonPotential = ReportsContactNonPotentialTerms(params, simParams.value);
  double contactNonPotentialEnergy = 0.0;
  RigidGradient contactNonPotentialGradient{};
  bool reportedContactNonPotential = false;

  // Compute async contact term first. It assumes that energy starts at zero.
  bool bContactEnabled = hasContactTag && activeCollisions &&
      IsAssemblyNeeded(StateDependency::FirstOrder, false /*inputDependency*/, gradTarget) &&
      activeCollisions->HasContact();
  if (bContactEnabled) {
    MOCHI_ASSERT(
        gradTarget == GradTarget::Current || !params.assemDRes,
        "The contact DResidual only supports GradTarget::Current.");
    ContactEvalConfig const config = MakeContactEvalConfigForColliding(
        simParams.value, reg, e, params.psdDRes, params.fittedSaturationHessian.contactFriction);
    auto const& pose = gradTarget == GradTarget::Current ? currPose.value : stageStartPose.value;
    // Dispatch to the appropriate templatized implementation
    auto assembleRigidBodyAsyncContactResponseFn = gradTarget == GradTarget::Previous
        ? AssembleRigidBodyAsyncContactResponse<GradTarget::Previous>
        : AssembleRigidBodyAsyncContactResponse<GradTarget::Current>;
    reportedContactNonPotential = assembleRigidBodyAsyncContactResponseFn(
        reg,
        e,
        queryActiveContacts,
        config,
        intState,
        pose,
        *activeCollisions,
        energy,
        gradient,
        hessian,
        reportsContactNonPotential ? &contactNonPotentialEnergy : nullptr,
        reportsContactNonPotential ? &contactNonPotentialGradient : nullptr,
        ReportsContactTrustMargin(params) ? &outActorSnle.trustMargin : nullptr);
  }

  // Compute gravitational terms
  if (hasGravityTag &&
      IsAssemblyNeeded(StateDependency::ZeroOrder, false /*inputDependency*/, gradTarget)) {
    AddRigidBodyGravity(
        currPose.value,
        stageStartPose.value,
        rigidInertia,
        ToReal3(sceneGravity->accel),
        energy,
        gradient);
  }

  // Compute inertial terms
  if (assembleInertia) {
    real const hVel = velocityStep ? velocityStep->value : intState.dtStage;
    auto const inertiaFunc =
        GetRigidInertiaFn<VMatrix3x3r>(gradTarget, useNewtonEulerInertia, params.psdDRes);
    inertiaFunc(
        rigidInertia.GetMass(),
        useNewtonEulerInertia ? rigidInertia.GetMomentOfInertiaLocal()
                              : rigidInertia.GetSecondMomentLocal(),
        intState.dtStage,
        hVel,
        currPose.value,
        stageStartPose.value,
        stageStartVel.value,
        energy,
        gradient,
        hessian,
        nonPotential);
  }

  // Compute external force terms
  if (assembleExternalForces) {
    AddRigidBodyExternalForces(
        currPose.value,
        stageStartPose.value,
        externalForces.dofs,
        externalForces.forces,
        energy,
        gradient,
        nonPotential);
  }

  // Sum energy
  if (params.assemObj) {
    outActorSnle.ResetObjective();
    outActorSnle.objective = tempEnergy;
    if (reportedContactNonPotential) {
      outActorSnle.AddNonPotentialTerms(
          contactNonPotentialEnergy, AsConstView(contactNonPotentialGradient), 0, RigidSize::kDAll);
    }
    if (reportsNonPotential) {
      outActorSnle.AddNonPotentialTerms(
          tempNonPotential.energy,
          AsConstView(tempNonPotential.rotGradient),
          RigidSize::kDTrans,
          RigidSize::kDAll);
    }
  }

  // Assemble residual at offset.
  if (params.assemRes) {
    outActorSnle.fullResidual.Resize(RigidSize::kDAll);
    outActorSnle.fullResidual = AsConstView(tempGradient);
  }

  // Assemble dresidual at offset
  if (params.assemDRes) {
    auto localDRes = Flatten(tempHessian);
    MOCHI_ASSERT(
        std::holds_alternative<Matrix<real>>(outActorSnle.fullDResidual),
        "Expected dense storage.");
    auto& actorDRes = std::get<Matrix<real>>(outActorSnle.fullDResidual);
    MOCHI_ASSERT(
        isize(actorDRes) == isize(localDRes) &&
        isize(actorDRes) == RigidSize::kDAll * RigidSize::kDAll);
    actorDRes = RowMatrixView<real const, RigidSize::kDAll, RigidSize::kDAll>(localDRes.begin());
  }
}

// Expands the caller-specified moment of inertia (upper triangle) into a full symmetric tensor.
static VMatrix3x3r UserMomentOfInertia(RigidActorParams const& params, Error& error) {
  MOCHI_ASSERT_VERBOSE(params.momentOfInertia.has_value(), "Expected a moment of inertia.");
  Real6 const& inI = *params.momentOfInertia;
  MOCHI_ERROR_IF_NOT(
      IsFinite(inI),
      error,
      "Unable to create dynamic rigid actor. Moment-of-inertia tensor must be finite.");
  MOCHI_ERROR_RETURN(error, {});
  if (!IsMomentOfInertiaValid(inI)) {
    MOCHI_LOG_WARNING(
        "Moment-of-inertia tensor of rigid actor \"%s\" is not physically valid: principal moments must be non-negative and satisfy the triangle inequality.",
        params.name.c_str());
  }
  return VMatrix3x3r{
      Vec4r{inI[0], inI[1], inI[2]}, // ixx, ixy, ixz
      Vec4r{inI[1], inI[3], inI[4]}, // ixy, iyy, iyz
      Vec4r{inI[2], inI[4], inI[5]}, // ixz, iyz, izz
  };
}

// Called at the end of InitRigidActor if the actor is dynamic (not static)
static void InitRigidActor_Dynamic(
    entt::registry& reg,
    entt::entity e,
    RigidActorParams const& params,
    bool isArticulatedLink,
    bool useContact,
    Shape const* shapePtr,
    Error& error) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ERROR_RETURN(error);
  MOCHI_ASSERT(reg.valid(e), "Expected the caller to create the entity");
  MOCHI_ASSERT(!params.isStatic, "This function is for dynamic rigid actors only");

  auto const* meshComponent = ecs::TryGet<CSurfaceMesh const>(reg, e);
  MOCHI_ERROR_IF(
      useContact && !meshComponent,
      error,
      "Unable to create dynamic rigid actor. The shape must have a surface mesh.");
  MOCHI_ERROR_RETURN(error);

  // Basic components
  reg.emplace_or_replace<CDofOffset>(e);
  reg.emplace<CConvergenceStatus>(e);

  // Surface discretization
  std::shared_ptr<TriangularMesh const> boundaryMesh;
  if (meshComponent) {
    boundaryMesh = meshComponent->mesh;
    bool hasZeroAreaTriangle = false;
    for (int i = 0; i < boundaryMesh->GetNumElements(); ++i) {
      hasZeroAreaTriangle |= boundaryMesh->GetElementMeasure(i) == 0_r;
    }
    MOCHI_ERROR_IF(
        hasZeroAreaTriangle,
        error,
        "Unable to create dynamic rigid actor. The shape mesh has a zero-area triangle.");
    MOCHI_ERROR_RETURN(error);
    reg.emplace<CFemSurfaceDiscretizationLite>(
        e, CFemSurfaceDiscretizationLite::Create(params.boundaryElementType, *boundaryMesh));
  }

  // Center-of-mass (if there is mass)
  std::optional<Vec4r> comLocal;

  // Inertia
  if (params.centerOfMass.has_value() != params.momentOfInertia.has_value()) {
    MOCHI_LOG_WARNING(
        "Creating rigid actor \"%s\" with a user-specified center-of-mass but no specified moment-of-inertia, or "
        "visa versa. Please set both of these parameters, or neither. Mochi will compute the missing data, but it "
        "will assume uniform density, which may not be correct.",
        params.name.c_str());
  }
  if (shapePtr) {
    // Get or compute volume
    std::optional<real> volume = shapePtr->GetVolume();
    if (!volume && boundaryMesh) {
      // Compute the volume, and store the center-of-mass for later use.
      comLocal = Vec4r{};
      volume = 0_r;
      ComputeVolumeAndCentroid(
          boundaryMesh->GetNodeCoordinates(),
          boundaryMesh->GetElementConnectivity(),
          *comLocal,
          *volume);
    }
    MOCHI_ERROR_IF(
        !volume.has_value() || (*volume <= 0_r),
        error,
        "Unable to create dynamic rigid actor. The shape has no volume.");
    MOCHI_ERROR_IF(
        volume.has_value() && !IsFinite(*volume),
        error,
        "Unable to create dynamic rigid actor. The shape volume is not finite.");
    MOCHI_ERROR_RETURN(error);

    // The caller is allowed to specify mass or density, but not both.
    std::optional<real> mass = params.mass;
    std::optional<real> density = params.density;
    if (mass && density) {
      MOCHI_LOG_WARNING(
          "Attempting to set both mass and density when creating rigid actor \"%s\". Please specify one or the other. Using the mass value. Ignoring the density value.",
          std::string{params.name}.c_str());
      density = std::nullopt;
    } else if (!mass && !density) {
      // Use default density
      density = kDefaultDensity;
    }

    // Compute mass or density, whichever is not provided by the caller.
    if (density) {
      mass = (*density) * (*volume);
    } else {
      density = (*mass) / (*volume);
    }

    MOCHI_ERROR_IF_NOT(
        *density > 0_r && IsFinite(*density),
        error,
        "Unable to create dynamic rigid actor. Density must be positive and finite.");
    MOCHI_ERROR_IF_NOT(
        *mass > 0_r && IsFinite(*mass),
        error,
        "Unable to create dynamic rigid actor. Mass must be positive and finite.");
    MOCHI_ERROR_RETURN(error);

    // The coller can provide center-of-mass. If not, we compute it.
    if (params.centerOfMass) {
      MOCHI_ERROR_IF_NOT(
          IsFinite(*params.centerOfMass),
          error,
          "Unable to create dynamic rigid actor. Center of mass must be finite.");
      MOCHI_ERROR_RETURN(error);
      comLocal = ToSimd(*params.centerOfMass);
    } else if (comLocal) {
      // Already computed (see above)
    } else {
      // Already computed by the Shape, which reported the volume
      auto const center = shapePtr->GetCentroid();
      MOCHI_ASSERT_VERBOSE(center.has_value(), "Shapes report their volume and centroid together.");
      comLocal = ToSimd(*center);
    }

    // Compute moment of inertia.
    VMatrix3x3r moi;
    if (params.momentOfInertia) {
      moi = UserMomentOfInertia(params, error);
      MOCHI_ERROR_RETURN(error);
    } else if (boundaryMesh) {
      auto moiTwo = ComputeSecondMomentOfInertia(
          boundaryMesh->GetNodeCoordinates(),
          boundaryMesh->GetElementConnectivity(),
          *density,
          *comLocal);
      moi = SecondMomentToMomentOfInertia(moiTwo);
    } else {
      MOCHI_ERROR_SET(error, "Cannot create dynamic rigid actor. Moment-of-inertia unknown.");
      return;
    }

    // Store the inertia properties, keeping whichever of mass and density the caller gave bitwise.
    auto& inertia = reg.emplace<CRigidBodyInertia>(e, *comLocal, *volume, moi, *density);
    if (params.mass) {
      inertia.SetInertiaProperties(*mass, *comLocal, moi);
    }

    // Energy terms used
    reg.emplace<TagUseInertia>(e);
    if (params.hasGravity) {
      reg.emplace<TagUseGravity>(e);
    }
  } else if (
      params.mass.has_value() && *params.mass > 0_r && params.centerOfMass.has_value() &&
      params.momentOfInertia.has_value()) {
    // A shapeless articulated link with explicit inertia. It has no volume, so no density.
    MOCHI_ERROR_IF_NOT(
        IsFinite(*params.mass) && IsFinite(*params.centerOfMass),
        error,
        "Unable to create dynamic rigid actor. Mass and center of mass must be finite.");
    MOCHI_ERROR_RETURN(error);
    VMatrix3x3r const moi = UserMomentOfInertia(params, error);
    MOCHI_ERROR_RETURN(error);
    reg.emplace<CRigidBodyInertia>(e, ToSimd(*params.centerOfMass), moi, *params.mass);
    reg.emplace<TagUseInertia>(e);
    if (params.hasGravity) {
      reg.emplace<TagUseGravity>(e);
    }
  } else {
    // This actor has no shape and no explicit inertia. It must be a massless dummy link in an
    // articulated actor. Systems elsewhere still expect it to have CRigidBodyInertia, even though
    // all the values will be zero. TODO: Remove this requirement.
    reg.emplace<CRigidBodyInertia>(e, Vec4r{}, VMatrix3x3r{}, 0_r);
  }

  // Scaled time step
  reg.emplace<CTimeIntegratorState>(e);

  // Initialize from the root transform. Links aren't tagged yet
  // (articulated::compound::InitArticulatedBodyActor tags them), so pass the tag: their state
  // origin stays at the world origin.
  auto const& rootTransform = ecs::Get<CRootTransform const>(reg, e);
  auto const& currState = reg.emplace<CRigidState<TimeStep::Current>>(e).value;
  ecs::InvokeOnEntity(
      &rigid::SetRootTransform,
      reg,
      e,
      ToPreciseTransformRT(rootTransform.worldFromLocal),
      ecs::OptionalTag<TagArticulatedLinkActor>{isArticulatedLink});
  reg.emplace<CRigidState<TimeStep::Previous>>(e, currState);
  reg.emplace<CRigidState<TimeStep::StageStart>>(e, currState);
  reg.emplace<CIntegrationRigidStates>(e);

  // Velocity components
  reg.emplace<CRigidVel<TimeStep::Previous>>(e);
  auto& vel = reg.emplace<CRigidVel<TimeStep::Current>>(e).value;
  reg.emplace<CRigidVel<TimeStep::StageStart>>(e);
  reg.emplace<CIntegrationRigidVels>(e);
  if (params.linearVelocity) {
    MOCHI_ERROR_IF_NOT(
        IsFinite(*params.linearVelocity),
        error,
        "Unable to create dynamic rigid actor. Linear velocity must be finite.");
    MOCHI_ERROR_RETURN(error);
    vel.SetVCom(ToSimd(*params.linearVelocity));
  }
  if (params.angularVelocity) {
    MOCHI_ERROR_IF_NOT(
        IsFinite(*params.angularVelocity),
        error,
        "Unable to create dynamic rigid actor. Angular velocity must be finite.");
    MOCHI_ERROR_RETURN(error);
    vel.SetOmega(ToSimd(*params.angularVelocity));
  }

  // Storage for external forces
  reg.emplace<CExternalForces>(e);

  // Components to detect and compute contact against other actors
  if (useContact) {
    MOCHI_ASSERT(boundaryMesh, "Surface mesh is missing.");
    reg.emplace<TagUseContact>(e);

    // Temporary for initialization. Not stored as component to reduce memory footprint.
    auto const surfDiscr =
        CFemSurfaceDiscretization::Create(params.boundaryElementType, *boundaryMesh);

    // Active boundary faces.
    CActiveBoundaryFaces* activeBoundaryFaces = nullptr;
    if (params.boundarySubsampling) {
      MOCHI_ERROR_IF_NOT(
          params.boundarySubsampling->subsamplingDensity >= 0_r &&
              params.boundarySubsampling->subsamplingDensity <= 1_r,
          error,
          "Boundary subsampling density must be between 0 and 1.");
      MOCHI_ERROR_RETURN(error);
      if (params.boundarySubsampling->subsamplingDensity < 1_r) {
        activeBoundaryFaces = &reg.emplace<CActiveBoundaryFaces>(
            e, CreateActiveBoundaryFaces(*params.boundarySubsampling, boundaryMesh, surfDiscr));
      }
    }

    if (!activeBoundaryFaces) {
      reg.emplace<CContactQuadratureWeights>(e, surfDiscr);
    }

    // Initialize contact sample with respect to the root transform.
    int const numSamples = surfDiscr.GetNumQuadPoints();
    auto& contactSamples = reg.emplace<CContactSamples<TimeStep::Current>>(e, numSamples);
    surfDiscr.Visit([&](auto& discrImpl) {
      constexpr int kNumQuadsPerFace = std::decay_t<decltype(discrImpl)>::kNumQuads;
      int const numBoundFaces = boundaryMesh->GetNumElements();

      contactSamples.normals = std::vector<Real3>(numSamples);
      if (activeBoundaryFaces) {
        contactSamples.activePositions.reserve(numSamples);
        contactSamples.activeIndices.reserve(numSamples);
      }

      // Add trace samples
      auto const normals = boundaryMesh->GetElementNormals();
      int count = 0;
      for (int i = 0; i < numBoundFaces; ++i) {
        bool const storePointAsActive = activeBoundaryFaces && activeBoundaryFaces->Contains(i);
        auto const& posLocalQuads = discrImpl.femElements[i].mapEvaluated;
        Real3 const normalLocal = normals[i];
        for (int j = 0; j < kNumQuadsPerFace; ++j) {
          contactSamples.positions[count] = posLocalQuads[j];
          (*contactSamples.normals)[count] = normalLocal;
          if (storePointAsActive) {
            contactSamples.activePositions.push_back(posLocalQuads[j]);
            contactSamples.activeIndices.push_back(count);
          }
          count++;
        }
      }

      // Create SphereTree to accelerate collision detection.
      // Increasing kMaxSamplePointsPerLeaf makes the spatial partitioning faster/coarser.
      // Decreasing it makes the partitioning slower/finer. Do not decrease it too much because we
      // don't want to have leaf nodes with only one point (might as well test the point not the
      // sphere).
      int constexpr kMaxSamplePointsPerLeaf = 16;
      auto const samplePoints = activeBoundaryFaces ? MakeConstSpan(contactSamples.activePositions)
                                                    : MakeConstSpan(contactSamples.positions);
      contactSamples.bsh = SphereOctTree::FromPoints(samplePoints, kMaxSamplePointsPerLeaf);
#if MOCHI_DEBUG && MOCHI_ASSERT_ENABLED
      contactSamples.bsh->AssertTreeIsValid(samplePoints);
#endif
    });

    // Emplace helper component to map stage-start and current contact results
    reg.emplace<CContactCorrespondence</*kIsSync*/ false>>(e, numSamples);
    reg.emplace<CContactCorrespondence</*kIsSync*/ true>>(e, numSamples);

    EmplaceFrictionAnchors(reg, e);

    reg.emplace<CConservativePotentialColliders</*kIsSync*/ false>>(e);
    reg.emplace<CConservativePotentialColliders</*kIsSync*/ true>>(e);
    reg.emplace<CPotentialColliders</*kIsSync*/ false>>(e);
    reg.emplace<CPotentialColliders</*kIsSync*/ true>>(e);
    reg.emplace<CActiveCollisions</*kIsSync*/ false, TimeStep::Current>>(e, /*numPartitions*/ 1);
    reg.emplace<CActiveCollisions</*kIsSync*/ false, TimeStep::StageStart>>(e, /*numPartitions*/ 1);
    reg.emplace<CActiveCollisions</*kIsSync*/ true, TimeStep::Current>>(e, /*numPartitions*/ 1);
    reg.emplace<CActiveCollisions</*kIsSync*/ true, TimeStep::StageStart>>(e, /*numPartitions*/ 1);
    reg.emplace<CCollJacs<CollRole::Colliding>>(e);
  }

  if (ecs::Get<CColliderInfo const>(reg, e).type != ColliderType::None) {
    reg.emplace<CCollJacs<CollRole::Collider>>(e);
  }

  // CActorDofInfo
  auto& dofInfo = reg.emplace<CActorDofInfo>(e);
  dofInfo.poseSize = RigidSize::kAll;
  dofInfo.dofsSize = RigidSize::kDAll;

  // Per-actor SNLE data
  reg.emplace<CActorSnle>(
      e,
      Matrix<real>(dofInfo.dofsSize, dofInfo.dofsSize),
      // Use symmetric inverse actor preconditioner (cheap and exact).
      PreconditionerType::SymInverse);

  // Non-linear solver convergence weights (lazily initialized).
  reg.emplace<CActorConvergenceWeights>(e);

  // Bounding volume used for island grouping
  reg.emplace<CConservativeStepBounds>(e);
}

// Used for both static and dynamic rigid actors
void mochi::InitRigidActor(
    entt::registry& reg,
    entt::entity e,
    RigidActorParams const& params,
    bool isArticulatedLink,
    bool useContact,
    std::shared_ptr<Shape const> shapePtr,
    Error& error) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(reg.valid(e), "Expected the caller to create the entity");
  ValidateContactParams(params.contact, error);
  auto const colliderTypeValue = static_cast<int>(params.colliderType);
  MOCHI_ERROR_IF(
      colliderTypeValue < 0 || colliderTypeValue >= static_cast<int>(ColliderType::Count),
      error,
      "Invalid collider type.");
  auto const boundaryElementType = static_cast<int>(params.boundaryElementType);
  MOCHI_ERROR_IF(
      boundaryElementType < 0 ||
          boundaryElementType >= static_cast<int>(ActorBoundaryElementType::Count),
      error,
      "Invalid actor boundary element type.");
  if (params.boundarySubsampling) {
    auto const subsamplingStrategy = static_cast<int>(params.boundarySubsampling->strategy);
    MOCHI_ERROR_IF(
        subsamplingStrategy < 0 ||
            subsamplingStrategy >= static_cast<int>(BoundarySubsamplingStrategy::Count),
        error,
        "Invalid boundary subsampling strategy.");
  }
  MOCHI_ERROR_RETURN(error);

  // Basic components
  reg.emplace<CActorInfo>(e, std::string(params.name), ActorType::Rigid);
  reg.emplace<CRootTransform>(e, params.worldFromLocal);

  // Disable contact if there's no shape
  useContact &= shapePtr != nullptr;

  // Collider Type (may be modified below)
  ColliderType colliderType = params.colliderType;

  // Rigid-body shape
  CSurfaceMesh* meshComponent = nullptr;
  if (shapePtr) {
    reg.emplace<CShape>(e, shapePtr);
    auto const* tetMeshShape = dynamic_cast<TetrahedralMeshShape const*>(shapePtr.get());
    auto const* triMeshShape = dynamic_cast<TriangularMeshShape const*>(shapePtr.get());
    if (tetMeshShape || triMeshShape) {
      auto const& surfMesh =
          tetMeshShape ? tetMeshShape->GetMesh()->GetBoundaryMesh() : triMeshShape->GetMesh();
      MOCHI_ASSERT(surfMesh != nullptr, "Missing surface mesh.");
      meshComponent = &reg.emplace<CSurfaceMesh>(e, surfMesh);
      if (auto const& visualMesh =
              tetMeshShape ? tetMeshShape->GetVisualMesh() : triMeshShape->GetVisualMesh();
          visualMesh) {
        reg.emplace<CVisualMesh>(e, visualMesh, nullptr);
      }

      // Auto-select Sdf for mesh shapes
      if (colliderType == ColliderType::Auto) {
        colliderType = ColliderType::Sdf;
      }
    } else if (
        auto const* implicitShape = dynamic_cast<ImplicitRigidShape const*>(shapePtr.get())) {
      // An implicit shape collides as itself or not at all.
      auto const resolveColliderType = [&](ColliderType shapeColliderType) {
        if (colliderType != ColliderType::Auto && colliderType != ColliderType::None &&
            colliderType != shapeColliderType) {
          MOCHI_LOG_WARNING(
              "Rigid actor \"%s\" requested a collider type that its implicit shape does not support. Using the shape's own collider type.",
              std::string(params.name).c_str());
        }
        return colliderType == ColliderType::None ? colliderType : shapeColliderType;
      };
      if (std::get_if<Sphere>(&implicitShape->shape)) {
        colliderType = resolveColliderType(ColliderType::Sphere);
      } else if (std::get_if<Plane>(&implicitShape->shape)) {
        colliderType = resolveColliderType(ColliderType::Plane);
      } else {
        MOCHI_ERROR_SET(error, "Not a supported ImplicitRigidShape type");
      }
    } else {
      MOCHI_ERROR_SET(error, "Not a supported shape type for rigid actors");
    }
    MOCHI_ERROR_RETURN(error);
  } else {
    colliderType = ColliderType::None; // No collider if there's no shape
  }

  // Collider
  auto& colliderInfo = reg.emplace<CColliderInfo>(e);
  colliderInfo.type = colliderType;
  AnyShape bv = shapePtr ? shapePtr->GetBoundingVolume(error) : AnyShape{Sphere()};
  MOCHI_ERROR_RETURN(error);
  if (shapePtr) {
    auto const& contactParams = reg.emplace<CContactParams>(e, params.contact);

    EmplaceContactLayer(reg, e, params.layer);
    static_assert(
        static_cast<int>(ColliderType::Count) == 8,
        "Please update the following switch statement if the ColliderType enum changes.");
    switch (colliderType) {
      case ColliderType::Sphere: {
        auto& sphereColl = reg.emplace<CSphereCollider>(e);
        if (auto* bvSphere = std::get_if<Sphere>(&bv)) {
          sphereColl.shape = *bvSphere; // already a sphere
        } else if (auto* bvObb = std::get_if<Obb>(&bv)) {
          // Use the sphere that inscribes the box. It should be a good match for the mesh, if the
          // mesh really is in the approximate shape of a sphere
          sphereColl.shape = Sphere{bvObb->GetCenter(), Min(bvObb->GetHalfExtents())};
        } else if (auto* bvAabb = std::get_if<Aabb>(&bv)) {
          // Similarly, use the sphere that inscribes the AABB.
          sphereColl.shape = Sphere{bvAabb->GetCenter(), Min(bvAabb->GetHalfExtents())};
        } else {
          // Fallback: Just wrap the shape in a sphere. Expand bv to make sure it is large enough
          // to contain both.
          sphereColl.shape = GetBoundingSphere(bv);
          bv = GetObb(EncloseShapes(GetAabb(sphereColl.shape), GetAabb(bv)));
        }
      } break;
      case ColliderType::Box: {
        auto& boxColl = reg.emplace<CBoxCollider>(e);
        boxColl.shape = mochi::GetObb(bv);
        // If the bv is something like a sphere, then our box collider would be larger than the
        // original shape. Let's expand the BV to contain both just in case.
        bv = GetObb(EncloseShapes(GetAabb(boxColl.shape), GetAabb(bv)));
      } break;
      case ColliderType::Mesh: {
        if (meshComponent) {
          auto& collider = reg.emplace<CMeshCollider>(e, meshComponent->mesh);
          collider.Initialize();
          LogMeshColliderDiagnostics(collider, std::string(params.name));
        } else {
          MOCHI_ERROR_SET(error, "ColliderType::Mesh requires a surface mesh");
        }
      } break;
      case ColliderType::Plane: {
        if (auto const* implicitShape = dynamic_cast<ImplicitRigidShape const*>(shapePtr.get())) {
          auto const* plane = std::get_if<Plane>(&implicitShape->shape);
          MOCHI_ASSERT(
              plane != nullptr,
              "If it were not a plane, then the previous check for ImplicitRigidShape should have changed the ColliderType or returned an error (see above).");
          reg.emplace<CPlaneCollider>(e, *plane);
        } else {
          MOCHI_ERROR_SET(
              error, "ColliderType::Plane requires a ShapeHandle representing an infinite plane.");
        }
      } break;
      case ColliderType::Sdf: {
        if (auto gridSdfShape = std::dynamic_pointer_cast<GridSdfShape const>(shapePtr)) {
          auto& sdfCollider = reg.emplace<CSdfCollider>(e);

          GridSdfParams gridSdfParams = params.sdf;
          gridSdfParams.boundaryPaddingDist = GetGridSdfPadding(contactParams);

          // Get or request the GridSdf.
          bool isPending = false;
          sdfCollider.shape = gridSdfShape->RequestGridSdf(gridSdfParams, &isPending, error);
          MOCHI_ERROR_RETURN(error);

          // If the GridSdf is being computed asynchronously, then add a component.
          // We will wait for completion before the next simulation step.
          if (isPending) {
            auto& sdfCollPending = reg.emplace<CSdfColliderPending>(e);
            sdfCollPending.gridSdfShape = gridSdfShape;
          } else {
            LogSdfColliderDiagnostics(sdfCollider, std::string(params.name));
          }
        } else {
          MOCHI_ERROR_SET(error, "Not a supported shape type for ColliderType::Sdf");
        }
      } break;
      case ColliderType::PointCloud: {
        MOCHI_ERROR_SET(error, "ColliderType::PointCloud is not supported for rigid actors");
      } break;
      case ColliderType::Auto: {
        MOCHI_ASSERT(false, "ColliderType::Auto should have been resolved before reaching here");
      } break;
      case ColliderType::None: {
        // Other actors won't be able to collide with this one. That is legal. Contact might still
        // be possible via sync coupling, as long as the other actor has a valid ColliderType.
      } break;
      default:
        MOCHI_ASSERT(false, "Invalid ColliderType");
        break;
    }
    MOCHI_ERROR_RETURN(error);
  }

  // This bounding volume contains all active nodes of the mesh and the shape of the collider.
  reg.emplace<CBoundingVolume>(e, bv);

  auto& exportParams = reg.emplace<CRigidExportParams>(e);
  exportParams.boundaryElementType = params.boundaryElementType;
  exportParams.boundarySubsampling = params.boundarySubsampling;

  if (params.isStatic) {
    reg.emplace<TagStaticActor>(e);
    reg.emplace<CStaticPrescribedMotion>(e).pivotLocal = GetBoundingSphere(bv).GetCenter();
  } else {
    reg.emplace<TagRigidActor>(e); // currently implies dynamic
    // Boundary conditions for articulated links belong to their parent, on its reduced DoFs.
    if (!isArticulatedLink) {
      reg.emplace<CDofPositionsBC>(e);
      reg.emplace<CDirichletBC<real>>(e);
    }
    InitRigidActor_Dynamic(reg, e, params, isArticulatedLink, useContact, shapePtr.get(), error);
  }

  // Rigid actors can be colliders with friction anchors (see HasFrictionAnchors), with or without
  // contact samples.
  reg.emplace<CFrictionAnchorClearRequest>(e);
}

void mochi::InitDifferentiableRigidActor(
    entt::registry& reg,
    entt::entity e,
    bool isArticulatedLink) {
  MOCHI_ASSERT_VERBOSE(!ecs::Has<TagStaticActor>(reg, e), "Do not call on static actors");

  // Emplace general components needed for differentiability. Stand-alone rigid actors only. Links
  // get only the solve adjoint in their rigid DoFs, projected from their articulated actor after
  // the back-propagation solve (see CDiffSolveAdjoint).
  if (!isArticulatedLink) {
    ecs::InvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
        &EmplaceDifferentiabilityComponents, reg, e, RigidSize::kDAll);
  } else {
    reg.emplace<CDiffSolveAdjoint>(e, RigidSize::kDAll);
  }

  // Emplace components needed for differentiable contact forces. Rigid and link actors.
  ecs::InvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
      &EmplaceDifferentiableContactComponents, reg, e);
}

static void ApplyRigidBoundaryConditions(
    ecs::RequiredTag<TagRigidActor>,
    CDofPositionsBC const& worldBC,
    CRootTransform const& rootTransform,
    CDirichletBC<real>& outBC) {
  // Copy boundary conditions. They are in world space; translations become relative to the state
  // origin.
  outBC.poseIndices = worldBC.poseIndices;
  outBC.dofIndices = worldBC.dofIndices;
  outBC.poseValues = worldBC.poseValues;
  outBC.colValueIndices = worldBC.colValueIndices;

  for (int i = 0; i < isize(outBC.poseIndices); ++i) {
    if (int const k = outBC.poseIndices[i]; k < RigidSize::kTrans) {
      outBC.poseValues[i] =
          StaticCast<real>(StaticCast<double>(outBC.poseValues[i]) - rootTransform.stateOrigin[k]);
    }
  }
}

void mochi::PreStepRigidActorAsync(entt::registry& reg, entt::entity e) {
  MOCHI_PROFILE_SCOPE();

  // Apply boundary conditions
  ecs::TryInvokeOnEntity(&ApplyRigidBoundaryConditions, reg, e);
}

void mochi::rigid::RecordState(
    ecs::Included<TagRigidActor>,
    CRootTransform const& rootTransform,
    CRigidState<TimeStep::Current> const& currPose,
    CRigidVel<TimeStep::Current> const& currVel,
    CRecordingData& outData) {
  // Record rigid state and velocity
  auto pos = Rebase(currPose.value.GetTranslation(), rootTransform.stateOrigin, /*to=*/{});
  auto rot = currPose.value.GetRotation().ToReal4();
  auto vcom = ToReal3(currVel.value.GetVCom());
  auto omega = ToReal3(currVel.value.GetOmegaAndVSym().first);
  auto vsym = ToNdArraySym3x3(currVel.value.GetOmegaAndVSym().second);
  RecordAttribute<real>("translationCom", pos, outData);
  RecordAttribute<real>("rotationCom", rot, outData);
  RecordAttribute<real>("vcom", vcom, outData);
  RecordAttribute<real>("omega", omega, outData);
  RecordAttribute<real>("vsym", Flatten(vsym), outData);
}

void mochi::rigid::UpdateVSym(
    ecs::RequiredTag<TagActorIsAwake>,
    ecs::Included<TagRigidActor>,
    ecs::CtxGlobal<CSceneTime const> time,
    CRigidVel<TimeStep::Current>& outVel) {
  outVel.value.UpdateVSymIfDirty(static_cast<real>(time->DeltaTime()));
}

void mochi::rigid::UpdateMaxGeometrySpeed(
    ecs::RequiredTag<TagRigidActor, TagActorIsAwake>,
    ecs::Excluded<TagStaticActor>,
    CRigidState<TimeStep::Current> const& state,
    CRigidVel<TimeStep::Current> const& vel,
    CRigidBodyInertia const& rigidInertia,
    CBoundingVolume const& bounds,
    CConservativeStepBounds& outStepBounds) {
  // In world axes, relative to the center of mass.
  Quaternion const& rotation = state.value.GetRotation();
  TransformRT const comFromLocal{
      rotation, -ToReal3(rotation * rigidInertia.GetCenterOfMassLocal())};
  Aabb const aabb = GetAabb(TransformShape(comFromLocal, bounds.localShape));
  VMatrix3x3r const rotationVelocityGradientT = vel.value.GetFiniteRotationVelocityGradientT();

  Vec4r const centerVelocity =
      vel.value.GetVCom() + DotVecMat3x3(aabb.VGetCenter(), rotationVelocityGradientT);

  // This bounds each velocity component over the AABB, so its norm bounds every point's speed.
  Vec4r const velocityRadius = DotVecMat3x3(aabb.VGetHalfExtents(), Abs(rotationVelocityGradientT));
  outStepBounds.maxGeometrySpeed = Norm<3>(Abs(centerVelocity) + velocityRadius);
}

void mochi::rigid::TransportGradient(
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outGradient,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CDofOffset const& dofOffset) {
  TransportInputOfLieJacobian(
      delta.MiddleRows<RigidSize::kDAll>(dofOffset.dofsOffset, RigidSize::kDAll),
      outGradient.MiddleRows<RigidSize::kDAll>(dofOffset.dofsOffset, RigidSize::kDAll).Transpose());
}

void mochi::rigid::AddExternalTorqueChartTerm(
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outGradient,
    ecs::Included<TagRigidActor>,
    ecs::Excluded<TagArticulatedLinkActor>,
    CDofOffset const& dofOffset,
    CExternalForces const& externalForces) {
  if (externalForces.Empty()) {
    return;
  }
  MOCHI_FILO_STACK_ALLOCATOR(allocator, RigidSize::kDAll * sizeof(real));
  DynamicArray<real> forces(RigidSize::kDAll, 0_r, &allocator);
  for (int i = 0; i < isize(externalForces.dofs); ++i) {
    forces[externalForces.dofs[i]] = externalForces.forces[i];
  }
  auto forceView = AsView(forces);
  forceView.TopRows<RigidSize::kDTrans>(RigidSize::kDTrans).SetZero();
  ConvertTorqueToChartTerm(
      Load<RigidSize::kDRot, Vec4r>(delta.data() + dofOffset.dofsOffset + RigidSize::kDTrans),
      Span(forces.data() + RigidSize::kDTrans, RigidSize::kDRot));
  outGradient.MiddleRows<RigidSize::kDAll>(dofOffset.dofsOffset, RigidSize::kDAll) += forceView;
}

TransformRT mochi::details::InterpolateStaticColliderTransform(
    CRootTransform const& root,
    CStaticPrescribedMotion const& motion,
    real fraction) {
  Vec4r linearDelta;
  Vec4r angularDelta;
  Vec4r const pivotLocal = ToSimd(motion.pivotLocal, 1_r);
  FiniteDifferenceRigidTransformLie(
      1_r, root.worldFromLocal, root.worldFromLocalPrev, pivotLocal, linearDelta, angularDelta);
  return IntegrateRigidTransformLie(
      fraction, root.worldFromLocalPrev, pivotLocal, linearDelta, angularDelta);
}

Aabb mochi::GetStaticColliderStepBounds(
    CRootTransform const& root,
    CBoundingVolume const& bounds,
    ContactParams const& contactParams,
    CStaticPrescribedMotion const* motion,
    Real2 stageFractionRange) {
  TransformRT const first = motion
      ? SampleStaticColliderTransform(root, *motion, stageFractionRange[0])
      : root.worldFromLocalPrev;
  TransformRT const last = motion
      ? SampleStaticColliderTransform(root, *motion, stageFractionRange[1])
      : root.worldFromLocal;
  Aabb stepBounds = GetAabb(TransformShape(last, bounds.localShape));
  if (first != last) {
    stepBounds = EncloseShapes(stepBounds, GetAabb(TransformShape(first, bounds.localShape)));
  }
  if (motion && root.worldFromLocal.GetRotation() != root.worldFromLocalPrev.GetRotation()) {
    Quaternion const deltaRotation =
        root.worldFromLocal.GetRotation() * root.worldFromLocalPrev.GetRotation().GetConjugate();
    Real3 const rotationVector = deltaRotation.ToRotationVector();
    real const angle = Norm(rotationVector) * (stageFractionRange[1] - stageFractionRange[0]);
    Sphere const sphere = GetBoundingSphere(bounds.localShape);
    real const radius = sphere.radius + Norm(sphere.center - motion->pivotLocal);
    if (IsFinite(radius)) {
      // Every point deviates from its endpoint chord by at most the rotational arc's sagitta.
      real const sagitta =
          angle < 2_r * kPI ? 2_r * radius * Sqr(Sin(0.25_r * angle)) : 2_r * radius;
      stepBounds = ExpandShape(stepBounds, sagitta);
      Aabb const pivotBounds = EncloseShapes(
          GetAabb(Sphere{first.TransformPoint(motion->pivotLocal), radius}),
          GetAabb(Sphere{last.TransformPoint(motion->pivotLocal), radius}));
      stepBounds = Aabb{
          Max(stepBounds.GetMin(), pivotBounds.GetMin()),
          Min(stepBounds.GetMax(), pivotBounds.GetMax())};
    } else {
      auto const* plane = std::get_if<Plane>(&bounds.localShape);
      // Only an exactly normal-aligned turn certifies a plane's endpoint half-space bounds.
      if (!plane ||
          Cross(rotationVector, root.worldFromLocalPrev.GetRotation() * plane->normal) != Real3{}) {
        stepBounds = GetAabb(Sphere{Real3{}, kInf});
      }
    }
  }
  return ExpandColliderBoundsForContact(
      stepBounds, contactParams, Max(GetRoundingPadding(first), GetRoundingPadding(last)));
}

Real2 mochi::GetStaticColliderStageFractionRange(entt::registry const& reg) {
  return GetTimeIntegratorParams(reg.ctx<CSimulationParams const>().integrationMethod)
      .StageFractionRange();
}

namespace mochi::rigid {
void InitializeOnce(entt::registry& reg) {
  ecs::RegisterComponent<CRigidBodyInertia>(reg);
  ecs::RegisterComponent<CRigidVel<TimeStep::Current>>(reg);
  ecs::RegisterComponent<CRigidVel<TimeStep::Previous>>(reg);
  ecs::RegisterComponent<CRigidVel<TimeStep::StageStart>>(reg);
  ecs::RegisterComponent<CIntegrationRigidVels>(reg);
  ecs::RegisterComponent<CRigidExportParams>(reg);
  ecs::RegisterComponent<CStaticPrescribedMotion>(reg);
}

void SetStaticRootTransform(
    TransformRT const& worldFromLocal,
    CRootTransform& outRootTransform,
    CStaticPrescribedMotion& outMotion) {
  // The first new pose applied since the last step starts at the end pose of the last step.
  if (!outMotion.newPoseApplied) {
    outRootTransform.worldFromLocalPrev = outRootTransform.worldFromLocal;
    outMotion.newPoseApplied = true;
  }
  outRootTransform.worldFromLocal = worldFromLocal;
}

void SetStaticVelocity(
    Real3 const& linearVelocityWorld,
    Real3 const& angularVelocityWorld,
    CStaticPrescribedMotion& outMotion) {
  outMotion.linearVelocityWorld = linearVelocityWorld;
  outMotion.angularVelocityWorld = angularVelocityWorld;
  outMotion.hasVelocity = true;
}

void ApplyStaticStepStart(
    ecs::CtxGlobal<CSceneTime const> time,
    ecs::OptionalCtxGlobal<TagAssemblyPreserveHistory const> preserveHistory,
    CRootTransform& outRootTransform,
    CStaticPrescribedMotion& outMotion) {
  auto const dt = static_cast<real>(time->DeltaTime());
  if (outMotion.hasVelocity && IsFinite(dt)) {
    if (outMotion.linearVelocityWorld == Real3{} && outMotion.angularVelocityWorld == Real3{}) {
      // Exact, since integrating a zero velocity does not round-trip the pose bit for bit.
      outRootTransform.worldFromLocalPrev = outRootTransform.worldFromLocal;
    } else {
      // Static actors have no inertia, so their velocity is in Lie coordinates.
      outRootTransform.worldFromLocalPrev = IntegrateRigidTransformLie(
          -dt,
          outRootTransform.worldFromLocal,
          ToSimd(outMotion.pivotLocal, 1_r),
          ToSimd(outMotion.linearVelocityWorld),
          ToSimd(outMotion.angularVelocityWorld));
    }
  } else if (!preserveHistory && !outMotion.newPoseApplied) {
    // Without a new pose, a new step stays at the end pose of the last step. A solve-free assembly
    // keeps the current motion instead: the last step, or the newly applied pose.
    outRootTransform.worldFromLocalPrev = outRootTransform.worldFromLocal;
  }
  outMotion.newPoseApplied = false;
  outMotion.hasVelocity = false;
}

real GetActorMass(entt::registry const& reg, entt::entity actor) {
  MOCHI_ASSERT(ecs::Has<TagRigidActor>(reg, actor), "Expected rigid actor.");
  MOCHI_ASSERT(
      !ecs::Has<TagStaticActor>(reg, actor) || ecs::Has<TagArticulatedLinkActor>(reg, actor),
      "Cannot get mass of static actor.");
  return ecs::Get<CRigidBodyInertia const>(reg, actor).GetMass();
}

std::optional<RigidVelocity> TryGetRigidVelocity(entt::registry const& reg, entt::entity actor) {
  // Soft actors
  if (auto const* prev = ecs::TryGet<CPrevRigidVelocity const>(reg, actor)) {
    return RigidVelocity{
        .linearVelocityWorld = ToReal3(prev->linearVelocityWorld),
        .angularVelocityWorld = ToReal3(prev->angularVelocityWorld),
        .referencePointLocal = ToReal3(prev->centerOfMassLocal),
    };
  }
  // Standalone static rigid actors
  if (auto const* motion = ecs::TryGet<CStaticPrescribedMotion const>(reg, actor)) {
    RigidVelocity velocity{.referencePointLocal = motion->pivotLocal};
    auto const dt = static_cast<real>(reg.ctx<CSceneTime const>().DeltaTime());
    if (motion->hasVelocity) {
      velocity.linearVelocityWorld = motion->linearVelocityWorld;
      velocity.angularVelocityWorld = motion->angularVelocityWorld;
    } else if (IsFinite(dt)) {
      // After SetRootTransform, the size of the next step is unknown, so the last one is used.
      auto const& root = ecs::Get<CRootTransform const>(reg, actor);
      Vec4r linearVelocityWorld;
      Vec4r angularVelocityWorld;
      FiniteDifferenceRigidTransformLie(
          dt,
          root.worldFromLocal,
          root.worldFromLocalPrev,
          ToSimd(motion->pivotLocal, 1_r),
          linearVelocityWorld,
          angularVelocityWorld);
      velocity.linearVelocityWorld = ToReal3(linearVelocityWorld);
      velocity.angularVelocityWorld = ToReal3(angularVelocityWorld);
    }
    return velocity;
  }
  // Dynamic rigid actors and links
  if (auto const* vel = ecs::TryGet<CRigidVel<TimeStep::Current> const>(reg, actor)) {
    return RigidVelocity{
        .linearVelocityWorld = ToReal3(vel->value.GetVCom()),
        .angularVelocityWorld = ToReal3(vel->value.GetOmegaAndVSym().first),
        .referencePointLocal =
            ToReal3(ecs::Get<CRigidBodyInertia const>(reg, actor).GetCenterOfMassLocal()),
    };
  }
  return std::nullopt;
}
} // namespace mochi::rigid
