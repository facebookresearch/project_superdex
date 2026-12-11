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

/* Tests for ControllerMochiArticulatedPose targets. */

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <superdex_robotics/controllers/controller_mochi_articulated_pose.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <string>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

/* A bot of two links with offset centers of mass and no shapes: a root link, on a root joint with a
 * non-identity frame, and an arm on a revolute joint.
 * @param rootType Type of the root joint. */
BotPrefab MakeTwoLinkBot(ArticulatedJointType rootType) {
  BotPrefab prefab;
  prefab.name = "two_link_bot";
  for (int i = 0; i < 2; ++i) {
    BotLinkPrefab link;
    link.name = i == 0 ? "root" : "arm";
    link.parentLink = i == 0 ? kIndexNone : 0;
    link.mass = 1_r;
    link.centerOfMass = Real3{0.05_r, 0.02_r, 0_r};
    link.momentOfInertia = Real6{1_r, 0_r, 0_r, 1_r, 0_r, 1_r};
    prefab.links.push_back(link);
  }
  BotJointPrefab root;
  root.name = "root_joint";
  root.type = rootType;
  root.parentLinkFromJoint = TransformRT{Quaternion::RotationY(0.25_r), Real3{0.1_r, 0_r, 0_r}};
  BotJointPrefab arm;
  arm.name = "arm_joint";
  arm.type = ArticulatedJointType::Revolute;
  arm.axis = Real3{0_r, 0_r, 1_r};
  arm.parentLinkFromJoint = TransformRT{Real3{0.3_r, 0_r, 0_r}};
  prefab.joints = {root, arm};
  prefab.defaultPose.resize(rootType == ArticulatedJointType::Free ? 7 : 1);
  RebuildBotData(prefab, ExpectOK{});
  return prefab;
}

/* Expects two transforms to move a few points alike (within float precision). */
void ExpectNearTransform(TransformRT const& a, TransformRT const& b, std::string const& what) {
  for (Real3 const p :
       {Real3{0_r, 0_r, 0_r},
        Real3{0.1_r, 0_r, 0_r},
        Real3{0_r, 0.1_r, 0_r},
        Real3{0_r, 0_r, 0.1_r}}) {
    Real3 const pa = a.GetRotation() * p + a.GetTranslation();
    Real3 const pb = b.GetRotation() * p + b.GetTranslation();
    for (int i = 0; i < 3; ++i) {
      EXPECT_NEAR(pa[i], pb[i], 1e-4_r) << what << ", component " << i;
    }
  }
}

class ControllerMochiArticulatedPoseTest : public testing::Test {
 protected:
  void SetUp() override {
    _mochiContext = mochi::CreateContext(0);
    _botsCtx = CreateRoboticsContext();
    _scene = _mochiContext->CreateScene("ControllerMochiArticulatedPoseTest");
    _scene->SetGravity(Real3{0_r, 0_r, 0_r});
  }

  void TearDown() override {
    DestroyRoboticsContext(_botsCtx);
    _mochiContext->DestroyScene(_scene);
    mochi::DestroyContext(_mochiContext);
  }

  /* A two-link bot (MakeTwoLinkBot), its actor's root transform away from the identity (as for a
   * bot spawned anywhere but the origin), with a pose controller tracking link rotations and
   * joints.
   * @param rootType Type of the bot's root joint. */
  ControllerMochiArticulatedPose* SpawnController(ArticulatedJointType rootType) {
    _bot = CreateBot(_scene, MakeTwoLinkBot(rootType), _botsCtx, ExpectOK{});
    _actor = _bot->GetArticulatedActor();
    _actor->SetRootTransform(
        TransformRT(
            Quaternion::FromRotationVector(Real3{0.3_r, -0.2_r, 0.5_r}), Real3{1_r, 2_r, 0.5_r}),
        ExpectOK{});
    auto* const controller = dynamic_cast<ControllerMochiArticulatedPose*>(
        _bot->CreateController("MOCHI_ARTICULATED_POSE", "pose", ExpectOK{}));
    ControllerMochiArticulatedPose::Params params;
    params.poseControllerParams.linkRotTracking = {PoseTrackingParams{10_r, 0.1_r, -1_r}};
    params.poseControllerParams.jointTracking = {PoseTrackingParams{2_r, 0.01_r, -1_r}};
    controller->SetParams(params, ExpectOK{});
    controller->Initialize(/*removeExisting=*/true, ExpectOK{});
    return controller;
  }

  int NumLinks() const {
    return isize(_actor->GetArticulatedShapeInfo(ExpectOK{}).parents);
  }

  Context* _mochiContext = nullptr;
  RoboticsContext* _botsCtx = nullptr;
  Scene* _scene = nullptr;
  Bot* _bot = nullptr;
  Actor* _actor = nullptr;
};

} // namespace

/* A pose DOFs target places the root link at worldFromRoot in the world, whatever the actor's root
 * transform, and poses the links as the same pose given as link transforms. */
TEST_F(ControllerMochiArticulatedPoseTest, PoseDofsTargetMatchesLinkTransforms) {
  ControllerMochiArticulatedPose* const controller = SpawnController(ArticulatedJointType::Free);
  ASSERT_NE(controller, nullptr);
  int const numLinks = NumLinks();
  int const numJointDofs = _actor->GetNumDofs() - 6; // The root joint's 6 DOFs.

  ControllerMochiArticulatedPose::Target dofTarget;
  dofTarget.worldFromRoot = TransformRT(
      Quaternion::FromRotationVector(Real3{-0.4_r, 0.1_r, 0.2_r}), Real3{-0.5_r, 0.3_r, 1.2_r});
  dofTarget.poseDofs.resize(numJointDofs);
  for (int i = 0; i < numJointDofs; ++i) {
    dofTarget.poseDofs[i] = 0.1_r * static_cast<real>((i % 5) - 2);
  }
  controller->ComputeOutput({}, dofTarget, ExpectOK{});
  DynamicArray<TransformRT> fromDofs(numLinks);
  _actor->GetArticulatedTargetLinkTransforms(fromDofs, ExpectOK{});
  ExpectNearTransform(fromDofs[0], dofTarget.worldFromRoot, "root link");

  // The same pose as link transforms: the links relative to their parents at those DOFs.
  DynamicArray<real> actorDofs(_actor->GetNumDofs());
  mochi::experimental::GetArticulatedRootDofsFromLinkTransform(
      _actor, dofTarget.worldFromRoot, Span<real>(actorDofs.data(), 6), ExpectOK{});
  for (int i = 0; i < numJointDofs; ++i) {
    actorDofs[6 + i] = dofTarget.poseDofs[i];
  }
  _actor->SetArticulatedPoseFromJoints(actorDofs, ExpectOK{});
  DynamicArray<TransformRT> placed(numLinks);
  _actor->GetArticulatedLinkTransforms(placed, ExpectOK{});
  ArticulatedShapeInfo const shapeInfo = _actor->GetArticulatedShapeInfo(ExpectOK{});
  ControllerMochiArticulatedPose::Target linkTarget;
  linkTarget.worldFromRoot = dofTarget.worldFromRoot;
  linkTarget.localToParentTransforms.resize(numLinks);
  for (int i = 0; i < numLinks; ++i) {
    int const parent = shapeInfo.parents[i];
    linkTarget.localToParentTransforms[i] = parent < 0 ? Invert(dofTarget.worldFromRoot) * placed[i]
                                                       : Invert(placed[parent]) * placed[i];
  }
  controller->ComputeOutput({}, linkTarget, ExpectOK{});
  DynamicArray<TransformRT> fromLinks(numLinks);
  _actor->GetArticulatedTargetLinkTransforms(fromLinks, ExpectOK{});

  for (int i = 0; i < numLinks; ++i) {
    std::string const link = "link " + std::to_string(i);
    // The actor posed at the target sits at it, and both targets ask for the same links.
    ExpectNearTransform(placed[i], fromDofs[i], link + " placed");
    ExpectNearTransform(fromLinks[i], fromDofs[i], link + " target");
  }
}

/* A Hard root has no DOFs: a pose DOFs target is the joint DOFs alone, and the root link stays
 * where the actor's root transform places it, whatever worldFromRoot says. */
TEST_F(ControllerMochiArticulatedPoseTest, PoseDofsTargetOnHardRoot) {
  ControllerMochiArticulatedPose* const controller = SpawnController(ArticulatedJointType::Hard);
  ASSERT_NE(controller, nullptr);
  int const numDofs = _actor->GetNumDofs();
  DynamicArray<TransformRT> placed(NumLinks());
  _actor->GetArticulatedLinkTransforms(placed, ExpectOK{});

  ControllerMochiArticulatedPose::Target target;
  target.worldFromRoot = TransformRT(
      Quaternion::FromRotationVector(Real3{-0.4_r, 0.1_r, 0.2_r}), Real3{-0.5_r, 0.3_r, 1.2_r});
  target.poseDofs.resize(numDofs);
  for (int i = 0; i < numDofs; ++i) {
    target.poseDofs[i] = 0.1_r * static_cast<real>((i % 5) - 2);
  }
  controller->ComputeOutput({}, target, ExpectOK{});

  DynamicArray<real> targetPose(numDofs);
  _actor->GetArticulatedTargetPose(targetPose, ExpectOK{});
  for (int i = 0; i < numDofs; ++i) {
    EXPECT_NEAR(targetPose[i], target.poseDofs[i], 1e-4_r) << "DOF " << i;
  }
  DynamicArray<TransformRT> targets(NumLinks());
  _actor->GetArticulatedTargetLinkTransforms(targets, ExpectOK{});
  ExpectNearTransform(targets[0], placed[0], "root link");
}
