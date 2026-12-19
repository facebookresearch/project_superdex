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

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/rigid_body_utils.h>

#include <mochi_physics/diffsim/mochi_diffsim.h>
#include <mochi_physics/diffsim/mochi_gradient_conversion.h>
#include <mochi_physics/mochi_physics.h>

#include <string_view>

namespace mochi::test {

// The back-propagation defaults are for double precision. Single precision needs a larger
// finite-difference step and a looser relative tolerance.
inline constexpr real kEpsFiniteDiff = MOCHI_USE_DOUBLE_PRECISION ? 1e-7_r : 1e-4_r;
inline constexpr real kBackPropagationRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 1e-3_r;

// Makes the scene differentiable. In single precision, it also sets kEpsFiniteDiff and
// kBackPropagationRelTol in the back-propagation solver settings.
inline void MakeSceneDifferentiableForPrecision(Scene* scene) {
  diffsim::MakeSceneDifferentiable(scene, ExpectOK{});
  if constexpr (!MOCHI_USE_DOUBLE_PRECISION) {
    auto params = diffsim::GetBackPropagationSolverParams(scene, ExpectOK{});
    params.epsFiniteDiff = kEpsFiniteDiff;
    params.outerSolverRelTol = kBackPropagationRelTol;
    diffsim::SetBackPropagationSolverParams(scene, params, ExpectOK{});
  }
}

// Forward solver settings of gradient tests. The tolerance is tighter than the default to reduce
// finite-difference noise. Reaching it takes up to 20 Newton iterations in some contact scenes.
inline constexpr real kGradientTestSolverAbsTol = 1e-6_r;
inline constexpr int kGradientTestSolverMaxIter = 25;

// Sets the forward solver settings of gradient tests.
inline void TightenForwardSolver(Scene* scene, int maxIter = kGradientTestSolverMaxIter) {
  auto simParams = scene->GetSolverParams();
  simParams.nonLinearSolver.maxIter = maxIter;
  simParams.nonLinearSolver.absTol = kGradientTestSolverAbsTol;
  scene->SetSolverParams(simParams, ExpectOK{});
}

Actor* FindActorByName(Scene* scene, std::string_view actorName);
void LoadScenePrefab(Scene* scene, std::string_view prefabName);
Actor* LoadScenePrefab(Scene* scene, std::string_view prefabName, std::string_view actorName);

using ActorAddEpsFn = void (*)(Actor*, int, real);

inline void RigidActorAddEps(Actor* actor, int dof, real eps) {
  ColumnVector<real, RigidSize::kAll> pose;
  auto transform = actor->GetCenterOfMassTransform(ExpectOK{});
  TransformToRawPose(transform, pose);
  pose[dof] += eps;
  // Normalize quaternion after perturbation
  if (dof >= RigidSize::kTrans) {
    auto quat = pose.BottomRows<RigidSize::kRot>(RigidSize::kRot);
    quat /= quat.Norm();
  }
  transform = TransformFromRawPose(pose);
  actor->SetCenterOfMassTransform(transform, test::ExpectOK{});
}

inline void ArticulatedActorAddEps(Actor* actor, int dof, real eps) {
  auto const numDofs = actor->GetNumDofs();
  DynamicArray<real> pose(numDofs);
  actor->GetArticulatedPose(pose, test::ExpectOK{});
  pose[dof] += eps;
  actor->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});
}

inline void RigidActorAddVelEps(Actor* actor, int dof, real eps) {
  auto linVel = actor->GetLinearVelocity(test::ExpectOK{});
  auto angVel = actor->GetAngularVelocity(test::ExpectOK{});
  Real3 delta{};
  delta[dof % 3] = eps;
  if (dof < RigidSize::kDTrans) {
    linVel += delta;
  } else {
    angVel += delta;
  }
  actor->SetVelocity(linVel, angVel, test::ExpectOK{});
}

inline void ArticulatedActorAddVelEps(Actor* actor, int dof, real eps) {
  auto const numDofs = actor->GetNumDofs();
  DynamicArray<real> vel(numDofs);
  actor->GetArticulatedJointVelocities(vel, test::ExpectOK{});
  vel[dof] += eps;
  actor->SetArticulatedJointVelocities(vel, test::ExpectOK{});
}

inline ActorAddEpsFn GetActorAddEpsFn(ActorType type) {
  switch (type) {
    case ActorType::Rigid:
      return RigidActorAddEps;
    case ActorType::Articulated:
      return ArticulatedActorAddEps;
    default:
      MOCHI_ASSERT_VERBOSE(false, "Unsupported actor type");
      return nullptr;
  }
}

inline ActorAddEpsFn GetActorAddVelEpsFn(ActorType type) {
  switch (type) {
    case ActorType::Rigid:
      return RigidActorAddVelEps;
    case ActorType::Articulated:
      return ArticulatedActorAddVelEps;
    default:
      MOCHI_ASSERT_VERBOSE(false, "Unsupported actor type");
      return nullptr;
  }
}

inline ColumnVector<real, RigidSize::kAll> ConvertRigidGradientInternalToExternal(
    Actor* actor,
    ColumnVectorView<real const, RigidSize::kDAll> inGrad) {
  ColumnVector<real, RigidSize::kAll> outGrad;
  auto transform = actor->GetCenterOfMassTransform(test::ExpectOK{});
  diffsim::ConvertRigidGradientLieToQuaternion(transform, inGrad, outGrad, test::ExpectOK{});
  return outGrad;
}

inline ColumnVector<real> ConvertArticulatedGradientInternalToExternal(
    Actor* actor,
    ColumnVectorView<real const> inGrad) {
  ColumnVector<real> outGrad(inGrad);
  ColumnVector<real> pose(actor->GetNumDofs());
  actor->GetArticulatedPose(pose, test::ExpectOK{});
  diffsim::ConvertArticulatedGradientLieToRotationVector(actor, pose, outGrad, test::ExpectOK{});
  return outGrad;
}

inline ColumnVector<real> ConvertActorGradientInternalToExternal(
    Actor* actor,
    ColumnVectorView<real const> inGrad) {
  switch (actor->GetType()) {
    case ActorType::Rigid:
      return ConvertRigidGradientInternalToExternal(
          actor, inGrad.TopRows<RigidSize::kDAll>(RigidSize::kDAll));
    case ActorType::Articulated:
      return ConvertArticulatedGradientInternalToExternal(actor, inGrad);
    default:
      MOCHI_ASSERT_VERBOSE(false, "Unsupported actor type");
      return {};
  }
}
} // namespace mochi::test
