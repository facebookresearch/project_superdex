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

#include "mochi_actor.h"
#include "mochi_articulated_body.h"
#include "mochi_common_components.h"
#include "mochi_differentiable.h"
#include "mochi_ecs.h"
#include "mochi_pose_controller.h"
#include "mochi_query.h"
#include "mochi_rigid.h"
#include "mochi_simulation.h"

#include <mochi_core/articulated_body/articulated_body_hessian.h>
#include <mochi_core/utils/rigid_body_utils.h>
#include <mochi_physics/diffsim/mochi_diffsim.h>
#include <mochi_physics/diffsim/mochi_gradient_conversion.h>

#include <algorithm>

namespace mochi {

// Output duals (Get*Backward) require BackPropagationPhase::Prepared. Input duals (Set*Backward)
// require BackPropagationPhase::Propagated.
#define MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(REQUIRED_PHASE)                          \
  auto const actorEntity = GetActorRegistryAndEntity(actor, error);                           \
  MOCHI_ERROR_RETURN(error);                                                                  \
  auto& reg = *actorEntity.reg;                                                               \
  MOCHI_ERROR_IF(                                                                             \
      !reg.try_ctx<TagDifferentiableScene>(), error, "The scene is not differentiable");      \
  MOCHI_ERROR_RETURN(error);                                                                  \
  MOCHI_ERROR_IF(                                                                             \
      !reg.try_ctx<TagDifferentiabilityEnabled>(), error, "Differentiability is turned off"); \
  MOCHI_ERROR_RETURN(error);                                                                  \
  MOCHI_ERROR_IF(                                                                             \
      reg.ctx<CBackPropagationPhase const>().value != (REQUIRED_PHASE),                       \
      error,                                                                                  \
      "Backward function called out of order. Output backward functions go after "            \
      "PrepareBackPropagate and before BackPropagate. Input backward functions go after "     \
      "BackPropagate.");                                                                      \
  MOCHI_ERROR_RETURN(error);                                                                  \
  [[maybe_unused]] auto e = actorEntity.e;

// Static actors have no adjoints.
#define MOCHI_ERROR_RETURN_IF_STATIC()                                          \
  MOCHI_ERROR_IF(actor->IsStatic(), error, "Static actors are not supported."); \
  MOCHI_ERROR_RETURN(error)

// Adds the gradient wrt the root or center-of-mass transform of a dynamic rigid actor or link, as
// (translation, quaternion XYZW), to the state gradient of the actor or of its articulated actor.
static void AddRigidTransformGradient(
    ecs::Registry& reg,
    ecs::Entity e,
    Span<real const> gradOutput,
    bool isRootTransform) {
  auto const& worldFromLocal = ecs::Get<CRootTransform const>(reg, e).GetWorldFromLocal();

  // Convert gradient from (translation, quaternion) to (translation, Lie rotation). The conversion
  // reads the rotation, which the root and center-of-mass transforms share.
  ColumnVector<real, RigidSize::kDAll> gradLie;
  diffsim::ConvertRigidGradientQuaternionToLie(worldFromLocal, gradOutput, gradLie, ErrorAssert{});

  if (isRootTransform) {
    // The rigid state stores the center-of-mass transform, while the root transform is
    // x_root = x_com - R * com_local. Add the indirect rotation gradient from the root translation.
    Vec4r const comOffsetWorld = worldFromLocal.GetRotation() *
        ecs::Get<CRigidBodyInertia const>(reg, e).GetCenterOfMassLocal();
    auto const gradTranslation = Load<RigidSize::kDTrans, Vec4r>(gradOutput.data());
    Vec4r const gradRotationFromTranslation = Cross3(gradTranslation, comOffsetWorld);
    gradLie.BottomRows<RigidSize::kDRot>(RigidSize::kDRot) +=
        AsColumnVectorView<RigidSize::kDRot>(gradRotationFromTranslation);
  }

  AddRigidPoseGradient(reg, e, gradLie);
}

static void GetRigidTransformBackward(
    Actor* actor,
    Span<real const> gradOutput,
    bool isRootTransform,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF(
      actor->GetType() != ActorType::Rigid || !ecs::Has<CRigidBodyInertia>(reg, e),
      error,
      "Only rigid actors (including links) are supported.");
  MOCHI_ERROR_IF_NOT(isize(gradOutput) == RigidSize::kAll, error, "gradOutput size must be 7.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  AddRigidTransformGradient(reg, e, gradOutput, isRootTransform);
}

void diffsim::GetCenterOfMassTransformBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  GetRigidTransformBackward(actor, gradOutput, /*isRootTransform*/ false, error);
}

void diffsim::GetRootTransformBackward(Actor* actor, Span<real const> gradOutput, Error& error) {
  GetRigidTransformBackward(actor, gradOutput, /*isRootTransform*/ true, error);
}

void diffsim::GetArticulatedLinkTransformsBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Articulated, error, "Only articulated actors are supported.");
  MOCHI_ERROR_RETURN(error);
  auto const& links = ecs::Get<CGroupMembers const>(reg, e).actors;
  MOCHI_ERROR_IF_NOT(
      isize(gradOutput) == RigidSize::kAll * isize(links),
      error,
      "gradOutput size must be 7 times the number of links.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  // GetArticulatedLinkTransforms returns the root transform of each link.
  for (int i = 0; i < isize(links); ++i) {
    AddRigidTransformGradient(
        reg,
        links[i],
        gradOutput.subspan(i * RigidSize::kAll, RigidSize::kAll),
        /*isRootTransform*/ true);
  }
}

// Accumulates the gradient wrt the world-frame total contact force, or torque, of a dynamic rigid
// actor, from its collisions with exclusiveCollider, or all of them if it is null.
static void GetContactWrenchWorldBackwardImpl(
    Actor* actor,
    Actor const* exclusiveCollider,
    Span<real const> gradOutput,
    bool isTorque,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF(
      actor->GetType() != ActorType::Rigid || !ecs::Has<CRigidBodyInertia>(reg, e),
      error,
      "Only dynamic rigid actors (including links) are supported.");
  MOCHI_ERROR_IF_NOT(isize(gradOutput) == RigidSize::kDTrans, error, "gradOutput size must be 3.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_IF_NOT(ecs::Has<CQueryActorContactForces>(reg, e), error, "No contact query.");
  MOCHI_ERROR_RETURN(error);

  auto const exclusiveEntity =
      exclusiveCollider ? GetEntity(reg, exclusiveCollider->GetHandle(), error) : entt::null;
  MOCHI_ERROR_RETURN(error);

  // The query reports zero force and torque after a diverged step (see
  // UpdateQueryActorContactForces).
  auto const* convergence = ecs::TryGet<CConvergenceStatus const>(reg, e);
  if (convergence && convergence->stepStatus == ConvergenceStatus::Diverged) {
    return;
  }

  Vec4r const grad = Load<RigidSize::kDTrans, Vec4r>(gradOutput.data());
  AddContactWrenchWorldAdjoints(
      reg, e, exclusiveEntity, isTorque ? Vec4r{} : grad, isTorque ? grad : Vec4r{});
}

void diffsim::GetContactForceWorldBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  GetContactWrenchWorldBackwardImpl(
      actor, /*exclusiveCollider*/ nullptr, gradOutput, /*isTorque*/ false, error);
}

void diffsim::GetContactForceFromActorWorldBackward(
    Actor* actor,
    Actor const* other,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_IF(!other, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  GetContactWrenchWorldBackwardImpl(
      actor, /*exclusiveCollider*/ other, gradOutput, /*isTorque*/ false, error);
}

void diffsim::GetContactTorqueWorldBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  GetContactWrenchWorldBackwardImpl(
      actor, /*exclusiveCollider*/ nullptr, gradOutput, /*isTorque*/ true, error);
}

// GetArticulatedPose returns the DoF values of the articulated actor (see GetDofValues).
void diffsim::GetArticulatedPoseBackward(Actor* actor, Span<real const> gradOutput, Error& error) {
  MOCHI_ERROR_IF(
      actor && actor->GetType() != ActorType::Articulated,
      error,
      "Only articulated actors are supported.");
  GetDofValuesBackward(actor, {}, gradOutput, error);
}

// The back-propagation solve of the step reads the gradient (see BackPropagationSolveIslandAsync).
void diffsim::GetArticulatedControllerForceBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF_NOT(ecs::Has<CControllerConstraints>(reg, e), error, "No pose controller.");
  MOCHI_ERROR_IF_NOT(
      ecs::Has<CQueryArticulatedControllerForce>(reg, e),
      error,
      "QueryType::ArticulatedControllerForce is not registered.");
  MOCHI_ERROR_IF_NOT(
      isize(gradOutput) == actor->GetNumDofs(), error, "gradOutput size must equal GetNumDofs().");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  ecs::Get<CDiffControllerForceGrad>(reg, e) += AsConstView(gradOutput);
}

void diffsim::GetDofValuesBackward(
    Actor* actor,
    Span<int const> dofIndices,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Prepared);
  MOCHI_ERROR_RETURN_IF_STATIC();
  auto const actorType = actor->GetType();
  MOCHI_ERROR_IF_NOT(
      actorType == ActorType::Rigid || actorType == ActorType::Articulated,
      error,
      "Only rigid and articulated actors are supported.");
  int const numDofs = actor->GetNumDofs();
  MOCHI_ERROR_IF(
      isize(gradOutput) != (dofIndices.empty() ? numDofs : isize(dofIndices)),
      error,
      "gradOutput size must equal the number of DoF indices, or GetNumDofs() without indices.");
  MOCHI_ERROR_IF(
      std::ranges::any_of(dofIndices, [&](int i) { return i < 0 || i >= numDofs; }),
      error,
      "DoF index out-of-range.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  // Scatter the gradient to all DoFs.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 512 * sizeof(real));
  ColumnVector<real> grad(numDofs, &allocator);
  if (dofIndices.empty()) {
    grad = AsConstView(gradOutput);
  } else {
    grad.SetZero();
    for (int i = 0; i < isize(dofIndices); ++i) {
      grad[dofIndices[i]] += gradOutput[i];
    }
  }

  // Convert the rotation-vector gradient to the Lie state gradient.
  ColumnVector<real> dofs(numDofs, &allocator);
  actor->GetDofValues({}, dofs, ErrorAssert{});
  if (actorType == ActorType::Articulated) {
    ConvertArticulatedGradientRotationVectorToLie(actor, dofs, grad, ErrorAssert{});
    ecs::Get<CDiffStateGrad>(reg, e).value += grad;
  } else {
    ColumnVectorView<real, RigidSize::kDAll> gradLie(grad);
    InverseTransportInputOfLieJacobian(
        ColumnVectorView<real const, RigidSize::kDAll>(dofs), gradLie.Transpose());
    AddRigidPoseGradient(reg, e, gradLie);
  }
}

// Velocity getters read the derived velocity of the prepared step, i.e. its derived step per unit
// time. Their duals add to CDiffDerivedVelGrad. Linear velocities (of the center of mass) and 1-DoF
// joint velocities equal the derived velocity, so their gradient adds as is.
static void
GetRigidVelocityBackward(Actor* actor, Span<real const> gradOutput, bool isAngular, Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Prepared);
  MOCHI_ERROR_RETURN_IF_STATIC();
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Rigid,
      error,
      "Only rigid actors (including links) are supported.");
  MOCHI_ERROR_IF_NOT(isize(gradOutput) == RigidSize::kDTrans, error, "gradOutput size must be 3.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  // The derived angular velocity is the finite rotation step per time, while the getter returns
  // omega. So the gradient with respect to omega is pulled back through the transpose of
  // d(omega)/d(step).
  Vec4r gradient = Load<RigidSize::kDTrans, Vec4r>(gradOutput.data());
  if (isAngular) {
    real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;
    auto const& velocity = ecs::Get<CRigidVel<TimeStep::Current> const>(reg, e).value;
    gradient = ChainOmegaGradientToFiniteRotationStep(velocity, dtCurrent, gradient);
  }

  // CDiffDerivedVelGrad stores the derived velocity adjoint. A rigid actor has its own. An
  // articulated actor has one for the joint velocities and the velocities of all its links.
  ecs::Entity owner = e;
  int offset = isAngular ? RigidSize::kDTrans : 0;
  if (auto const* artEntity = ecs::TryGet<CArticulatedEntity const>(reg, e)) {
    // The link rows follow the reducedDofsDim joint velocity rows. Each link has 6 rows, in link
    // order, linear then angular.
    owner = artEntity->entity;
    offset += ecs::Get<CArticulatedProps const>(reg, owner).reducedDofsDim +
        RigidSize::kDAll * artEntity->linkIndex;
  }
  ecs::Get<CDiffDerivedVelGrad>(reg, owner)
      .value.MiddleRows<RigidSize::kDTrans>(offset, RigidSize::kDTrans) +=
      AsColumnVectorView<RigidSize::kDTrans>(gradient);
}

void diffsim::GetLinearVelocityBackward(Actor* actor, Span<real const> gradOutput, Error& error) {
  GetRigidVelocityBackward(actor, gradOutput, /*isAngular*/ false, error);
}

void diffsim::GetAngularVelocityBackward(Actor* actor, Span<real const> gradOutput, Error& error) {
  GetRigidVelocityBackward(actor, gradOutput, /*isAngular*/ true, error);
}

void diffsim::GetArticulatedJointVelocitiesBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Articulated, error, "Only articulated actors are supported.");
  int const numDofs = actor->GetNumDofs();
  MOCHI_ERROR_IF_NOT(
      isize(gradOutput) == numDofs, error, "gradOutput size must equal GetNumDofs().");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // The joint velocities are the top rows of the derived state (see GetRigidVelocityBackward).
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 512 * sizeof(real));
  ColumnVector<real> gradient(numDofs, &allocator);
  gradient = AsConstView(gradOutput);
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
  articulated::ChainJointVelocityGradientToFiniteRotationSteps(
      joints->dofInfo,
      ecs::Get<CArticulatedJointVels<TimeStep::Current> const>(reg, e).value,
      dtCurrent,
      gradient);
  ecs::Get<CDiffDerivedVelGrad>(reg, e).value.TopRows(numDofs) += gradient;
}

static void ConvertArticulatedGradientLieToRotationVectorImpl(
    Actor const* actor,
    bool useTarget,
    Span<real> outGrad) {
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 256 * sizeof(real));
  DynamicArray<real> pose(&allocator);
  pose.resize_noinit(actor->GetNumDofs());
  if (useTarget) {
    actor->GetArticulatedTargetPose(pose, ErrorAssert{});
  } else {
    actor->GetArticulatedPose(pose, ErrorAssert{});
  }
  diffsim::ConvertArticulatedGradientLieToRotationVector(actor, pose, outGrad, ErrorAssert{});
}

static void AddControllerTargetVelocityGradient(
    ecs::Registry const& reg,
    ecs::Entity e,
    real dtCurrent,
    ColumnVectorView<real> outGrad) {
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
  auto const& velocity = ecs::Get<CControllerPrescribedMotion const>(reg, e).targetVelocity;
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 256 * sizeof(real));
  ColumnVector<real> rotationIncrement((-dtCurrent) * velocity, &allocator);
  // Target covectors are pose-dual, not normalized velocity adjoints.
  auto const& previousGrad =
      ecs::Get<CDiffTargetPoseGrad<InputGradSlot::Previous> const>(reg, e).value;
  ColumnVector<real> gradient((-dtCurrent) * previousGrad, &allocator);
  articulated::TransportInputOfLieJacobian(
      joints->jointTypes,
      joints->dofInfo,
      AsConstView(rotationIncrement),
      AsView(gradient).Transpose());
  outGrad += gradient;
}

// Writes the gradient wrt the target pose set by `owner`, or zero if a later setter overwrote it.
static void
TargetPoseBackward(Actor const* actor, TargetOwner owner, Span<real> outGradPose, Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Propagated);
  MOCHI_ERROR_IF_NOT(ecs::Has<CControllerConstraints>(reg, e), error, "No pose controller.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradPose) == actor->GetNumDofs(), error, "outGradPose size must equal GetNumDofs()");
  MOCHI_ERROR_RETURN(error);

  // Only claim CurrentInput if this backward function's forward counterpart was the last to set it.
  if (ecs::Get<CTargetOwners const>(reg, e).newPoseOwner != owner) {
    AsView(outGradPose).SetZero();
    return;
  }

  // `Current` already includes the old-target pullback when a velocity target was imposed,
  // including the zero target velocity of a reset.
  AsView(outGradPose) =
      AsConstView(ecs::Get<CDiffTargetPoseGrad<InputGradSlot::Current> const>(reg, e).value);

  // Convert from Lie gradient to rotation vector gradient.
  ConvertArticulatedGradientLieToRotationVectorImpl(actor, /*useTarget*/ true, outGradPose);
}

void diffsim::SetArticulatedTargetPoseBackward(
    Actor const* actor,
    Span<real> outGradPose,
    Error& error) {
  TargetPoseBackward(actor, TargetOwner::TargetPose, outGradPose, error);
}

void diffsim::ResetArticulatedTargetPoseBackward(
    Actor const* actor,
    Span<real> outGradPose,
    Error& error) {
  TargetPoseBackward(actor, TargetOwner::ResetTargetPose, outGradPose, error);
}

static void GetArticulatedJointVelocityGradient(
    ecs::Registry const& reg,
    ecs::Entity e,
    real dt,
    ColumnVectorView<real> outGradient) {
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
  outGradient = ecs::Get<CDiffDerivedVelGrad const>(reg, e).value.TopRows(outGradient.Rows());
  articulated::ChainFiniteRotationStepGradientToJointVelocities(
      joints->dofInfo,
      ecs::Get<CArticulatedJointVels<TimeStep::Current> const>(reg, e).value,
      dt,
      outGradient);
}

static void GetArticulatedLinkVelocityGradient(
    ecs::Registry const& reg,
    ecs::Entity e,
    real dt,
    ColumnVectorView<real> outGradient) {
  auto const& velocities = ecs::Get<CArticulatedLinkVels const>(reg, e);
  auto const velocityGradient =
      ecs::Get<CDiffDerivedVelGrad const>(reg, e).value.BottomRows(outGradient.Rows());
  outGradient = velocityGradient;
  for (int i = 0; i < isize(velocities); ++i) {
    int const offset = i * RigidSize::kDAll + RigidSize::kDTrans;
    ChainFiniteRotationStepGradientToOmega(
        velocities[i], dt, MakeSpan(outGradient).subspan(offset, RigidSize::kDRot));
  }
}

void diffsim::SetArticulatedPoseFromJointsBackward(
    Actor const* actor,
    Span<real> outGradPose,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Propagated);
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Articulated, error, "Only articulated actors are supported.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradPose) == actor->GetNumDofs(), error, "outGradPose size must equal GetNumDofs()");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // When a controller is present, SetArticulatedPoseFromJoints sets the body pose and resets the
  // controller target pose to the provided pose with zero target velocity. The input pose can
  // therefore own state, current-target, and previous-target gradients. Only add target gradients
  // that are still owned by SetArticulatedPoseFromJoints; later target setters may overwrite them.
  auto outGrad = AsView(outGradPose);
  outGrad = ecs::Get<CDiffStateGrad const>(reg, e).value;

  // A pose reset also updates the link velocities as v_link = J(q) * v_joint. Account for
  // d(v_link)/dq = dJ(q)/dq * v_joint. It is zero for a reset at rest.
  int const numDofs = outGrad.Rows();
  ColumnVector<real> jointVelocity(numDofs);
  actor->GetArticulatedJointVelocities(MakeSpan(jointVelocity), ErrorAssert{});
  if (!IsZero(jointVelocity)) {
    auto const& jacobian = ecs::Get<CArticulatedJacobian const>(reg, e).value;
    int const linkDofs = RigidSize::kDAll * jacobian.NumLinks();
    RowMatrix<real> denseJacobian(linkDofs, numDofs);
    jacobian.ToDense(denseJacobian);
    ColumnVector<real> linkVelocityGrad(linkDofs);
    GetArticulatedLinkVelocityGradient(reg, e, dtCurrent, linkVelocityGrad);

    auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
    articulated::JacobianDerivativeDoubleContract(
        joints->dofInfo,
        joints->jointAxes,
        ecs::Get<CArticulatedParents const>(reg, e),
        ecs::Get<CArticulatedRestTransforms const>(reg, e),
        ecs::Get<CRootTransform const>(reg, e).GetWorldAxesFromLocal(),
        ecs::Get<CArticulatedJointTransforms<TimeStep::Current> const>(reg, e),
        ecs::Get<CArticulatedLinkTransforms<TimeStep::Current> const>(reg, e),
        linkVelocityGrad,
        denseJacobian,
        MakeConstSpan(jointVelocity),
        outGrad);
  }

  if (ecs::Has<CControllerConstraints>(reg, e)) {
    auto const& owner = ecs::Get<CTargetOwners const>(reg, e);
    if (owner.newPoseOwner == TargetOwner::PoseFromJoints) {
      auto const& targetPoseGrad =
          ecs::Get<CDiffTargetPoseGrad<InputGradSlot::Current> const>(reg, e);
      outGrad += AsConstView(targetPoseGrad.value);
    }
  }

  // Convert from Lie gradient to rotation vector gradient.
  ConvertArticulatedGradientLieToRotationVectorImpl(actor, /*useTarget*/ false, outGradPose);
}

void diffsim::SetArticulatedTargetVelocityBackward(
    Actor const* actor,
    Span<real> outGradVelocity,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Propagated);
  MOCHI_ERROR_IF_NOT(ecs::Has<CControllerConstraints>(reg, e), error, "No pose controller.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradVelocity) == actor->GetNumDofs(),
      error,
      "outGradVelocity size must equal GetNumDofs()");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // Only claim PreviousInput if this backward function's forward counterpart was the last to set
  // it.
  auto outGrad = AsView(outGradVelocity);
  outGrad.SetZero();
  if (ecs::Get<CTargetOwners const>(reg, e).velOwner == TargetOwner::TargetVelocity) {
    AddControllerTargetVelocityGradient(reg, e, dtCurrent, outGrad);
  }
}

void diffsim::SetExternalForcesOnDofsBackward(
    Actor const* actor,
    Span<int const> dofIndices,
    Span<real> outGradForceValues,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Propagated);
  MOCHI_ERROR_RETURN_IF_STATIC();
  auto const actorType = actor->GetType();
  // Links have no CDiffExternalForceGrad.
  MOCHI_ERROR_IF_NOT(
      actorType == ActorType::Articulated ||
          (actorType == ActorType::Rigid && !actor->IsNestedLinkActor()),
      error,
      "Only articulated and standalone rigid actors are supported.");
  MOCHI_ERROR_IF(dofIndices.size() != outGradForceValues.size(), error, "Sizes do not match.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(IsUnique(dofIndices), error, "External force DoF indices must be unique.");
  MOCHI_ERROR_RETURN(error);

  if (dofIndices.empty()) {
    return;
  }

  int const numDofs = actor->GetNumDofs();
  auto const& forceGrad =
      ecs::Get<CDiffExternalForceGrad<InputGradSlot::Current> const>(reg, e).value;

  for (int i = 0; i < isize(dofIndices); ++i) {
    MOCHI_ERROR_IF(dofIndices[i] >= numDofs || dofIndices[i] < 0, error, "DOF index out of range.");
    MOCHI_ERROR_RETURN(error);
    outGradForceValues[i] = forceGrad[dofIndices[i]];
  }
}

void diffsim::SetArticulatedJointVelocitiesBackward(
    Actor const* actor,
    Span<real> outGradVelocities,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Propagated);
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Articulated, error, "Only articulated actors are supported.");
  int const numDofs = actor->GetNumDofs();
  MOCHI_ERROR_IF_NOT(
      isize(outGradVelocities) == numDofs, error, "outGradVelocities size must equal GetNumDofs()");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // Correct the normalized velocity covectors before projection in the joint outer frame.
  auto const& jacobian = ecs::Get<CArticulatedJacobian const>(reg, e).value;
  int const linkDofs = RigidSize::kDAll * jacobian.NumLinks();
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 512 * sizeof(real));
  ColumnVector<real> velocityGrad(numDofs + linkDofs, &allocator);
  GetArticulatedJointVelocityGradient(reg, e, dtCurrent, velocityGrad.TopRows(numDofs));
  GetArticulatedLinkVelocityGradient(reg, e, dtCurrent, velocityGrad.BottomRows(linkDofs));
  auto outGrad = AsView(outGradVelocities);
  articulated::compound::ProjectDerivedStateGradientImpl(
      jacobian, AsConstView(velocityGrad), outGrad);

  // Add the owned controller increment pullback.
  if (ecs::Has<CControllerConstraints>(reg, e) &&
      ecs::Get<CTargetOwners const>(reg, e).velOwner == TargetOwner::JointVelocities) {
    AddControllerTargetVelocityGradient(reg, e, dtCurrent, outGrad);
  }
}

void diffsim::SetVelocityBackward(
    Actor const* actor,
    Span<real> outGradLinearVel,
    Span<real> outGradAngularVel,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Propagated);
  MOCHI_ERROR_RETURN_IF_STATIC();
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Rigid && !actor->IsNestedLinkActor(),
      error,
      "Only standalone rigid actors are supported.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradLinearVel) == RigidSize::kDTrans, error, "outGradLinearVel size must be 3.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradAngularVel) == RigidSize::kDRot, error, "outGradAngularVel size must be 3.");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // The stored adjoint is already dual to velocity. The rigid projection is the identity.
  auto const& velocityGrad = ecs::Get<CDiffDerivedVelGrad const>(reg, e).value;
  AsView(outGradLinearVel) = velocityGrad.TopRows<RigidSize::kDTrans>(RigidSize::kDTrans);
  AsView(outGradAngularVel) =
      velocityGrad.MiddleRows<RigidSize::kDRot>(RigidSize::kDTrans, RigidSize::kDRot);
  auto const& velocity = ecs::Get<CRigidVel<TimeStep::Current> const>(reg, e).value;
  ChainFiniteRotationStepGradientToOmega(velocity, dtCurrent, outGradAngularVel);
}

// Writes the gradient wrt the root or center-of-mass transform set on a standalone dynamic rigid
// actor, as (translation, quaternion XYZW).
static void SetRigidTransformBackward(
    Actor const* actor,
    Span<real> outGradTransform,
    bool isRootTransform,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(BackPropagationPhase::Propagated);
  MOCHI_ERROR_RETURN_IF_STATIC();
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Rigid && !actor->IsNestedLinkActor(),
      error,
      "Only standalone rigid actors are supported.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradTransform) == RigidSize::kAll, error, "The output gradient size must be 7.");
  MOCHI_ERROR_RETURN(error);

  // The rigid state stores the center-of-mass transform. CDiffStateGrad holds dL/d(state) in Lie
  // representation.
  ColumnVector<real, RigidSize::kDAll> gradLie(ecs::Get<CDiffStateGrad const>(reg, e).value);
  auto const& worldFromLocal = ecs::Get<CRootTransform const>(reg, e).GetWorldFromLocal();
  if (isRootTransform) {
    // x_com = x_root + R * com_local. A rotation also moves the center of mass, which adds
    // (R * com_local) x dL/dx_com to the rotation gradient.
    Vec4r const comOffsetWorld = worldFromLocal.GetRotation() *
        ecs::Get<CRigidBodyInertia const>(reg, e).GetCenterOfMassLocal();
    Vec4r const gradTranslation = Load<RigidSize::kDTrans, Vec4r>(&gradLie[0]);
    gradLie.BottomRows<RigidSize::kDRot>(RigidSize::kDRot) +=
        AsColumnVectorView<RigidSize::kDRot>(Cross3(comOffsetWorld, gradTranslation));
  }

  // The output is in quaternion representation. The conversion reads the rotation, which the root
  // and center-of-mass transforms share.
  diffsim::ConvertRigidGradientLieToQuaternion(
      worldFromLocal, gradLie, outGradTransform, ErrorAssert{});
}

void diffsim::SetCenterOfMassTransformBackward(
    Actor const* actor,
    Span<real> outGradWorldFromCom,
    Error& error) {
  SetRigidTransformBackward(actor, outGradWorldFromCom, /*isRootTransform*/ false, error);
}

void diffsim::SetRootTransformBackward(
    Actor const* actor,
    Span<real> outGradWorldFromLocal,
    Error& error) {
  SetRigidTransformBackward(actor, outGradWorldFromLocal, /*isRootTransform*/ true, error);
}

#undef MOCHI_ERROR_RETURN_IF_STATIC
#undef MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED

// Converts an articulated gradient between the Lie and rotation-vector representations of the 3D
// rotations, in either direction.
static void ConvertArticulatedGradient(
    Actor const* actor,
    Span<real const> pose,
    bool toLie,
    Span<real> outGrad,
    Error& error) {
  auto const actorEntity = GetActorRegistryAndEntity(actor, error);
  MOCHI_ERROR_RETURN(error);
  auto const& reg = *actorEntity.reg;
  auto e = actorEntity.e;

  auto const* shapePtr = ecs::TryGet<CArticulatedBodyShape const>(reg, e);
  MOCHI_ERROR_IF(!shapePtr, error, "Actor must be articulated");
  MOCHI_ERROR_RETURN(error);

  auto const* joints = shapePtr->shape->GetJointsData();
  auto const numDofs = ecs::Get<CActorDofInfo const>(reg, e).dofsSize;
  MOCHI_ERROR_IF(isize(pose) != numDofs, error, "Invalid pose size");
  MOCHI_ERROR_IF(isize(outGrad) != numDofs, error, "Invalid gradient size");
  MOCHI_ERROR_RETURN(error);

  // Unlike other functions of articulated vectors, there's no need to convert the pose, because the
  // transports expect 3D rotations in rotation-vector representation.
  if (toLie) {
    // Cotangent chain rule: gradLie = (d rvec / d delta)^T * gradRotVec.
    articulated::InverseTransportInputOfLieJacobian(
        joints->jointTypes, joints->dofInfo, AsConstView(pose), AsView(outGrad).Transpose());
  } else {
    articulated::TransportInputOfLieJacobian(
        joints->jointTypes, joints->dofInfo, AsConstView(pose), AsView(outGrad).Transpose());
  }
}

void diffsim::ConvertArticulatedGradientLieToRotationVector(
    Actor const* actor,
    Span<real const> pose,
    Span<real> outGrad,
    Error& error) {
  ConvertArticulatedGradient(actor, pose, /*toLie*/ false, outGrad, error);
}

void diffsim::ConvertRigidGradientQuaternionToLie(
    TransformRT const& state,
    Span<real const> inGrad,
    Span<real> outGrad,
    Error& error) {
  MOCHI_ERROR_IF(isize(inGrad) != RigidSize::kAll, error, "Invalid input gradient size");
  MOCHI_ERROR_IF(isize(outGrad) != RigidSize::kDAll, error, "Invalid output gradient size");
  MOCHI_ERROR_RETURN(error);

  // Copy the translation gradient
  std::copy(inGrad.begin(), inGrad.begin() + RigidSize::kDTrans, outGrad.begin());

  // Convert the rotation gradient
  auto const dgdquat = Load<Vec4r>(inGrad.data() + RigidSize::kDTrans);
  Vec4r const dgdrot = DotVecMat4x4(dgdquat, lie::DQuatDRot(state.GetRotation()));
  Store<RigidSize::kDRot>(outGrad.data() + RigidSize::kDTrans, dgdrot);
}

void diffsim::ConvertRigidGradientLieToQuaternion(
    TransformRT const& state,
    Span<real const> inGrad,
    Span<real> outGrad,
    Error& error) {
  MOCHI_ERROR_IF(isize(inGrad) != RigidSize::kDAll, error, "Invalid input gradient size");
  MOCHI_ERROR_IF(isize(outGrad) != RigidSize::kAll, error, "Invalid output gradient size");
  MOCHI_ERROR_RETURN(error);

  // Copy the translation gradient
  std::copy(inGrad.begin(), inGrad.begin() + RigidSize::kDTrans, outGrad.begin());

  // Convert the rotation gradient. Pad the data with zeros before the multiplication.
  Vec4r const dgdrot = Load<RigidSize::kDRot, Vec4r>(inGrad.data() + RigidSize::kDTrans);
  Vec4r const dgdrotPadded = Blend<0, 0, 0, 1>(dgdrot, Vec4r{});
  VMatrix3x4r const drotdquat = lie::DRotDQuat(state.GetRotation());
  VMatrix4x4r const drotdquatPadded = {drotdquat[0], drotdquat[1], drotdquat[2], Vec4r{}};
  Vec4r const dgdquat = DotVecMat4x4(dgdrotPadded, drotdquatPadded);
  Store<RigidSize::kRot>(outGrad.data() + RigidSize::kTrans, dgdquat);
}

void diffsim::ConvertArticulatedGradientRotationVectorToLie(
    Actor const* actor,
    Span<real const> pose,
    Span<real> outGrad,
    Error& error) {
  ConvertArticulatedGradient(actor, pose, /*toLie*/ true, outGrad, error);
}

} // namespace mochi
