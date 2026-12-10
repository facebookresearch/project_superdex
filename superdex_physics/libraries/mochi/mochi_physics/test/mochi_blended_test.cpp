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

#include "mochi_physics_test_fixture.h"

#include <mochi_core/utils/constants.h>
#include <mochi_physics/src/mochi_articulated_body.h>
#include <mochi_physics/src/mochi_common_components.h>
#include <mochi_physics/src/mochi_context.h>
#include <mochi_physics/src/mochi_rigid.h>
#include <mochi_physics/src/mochi_soft_skinned.h>

#include <gtest/gtest.h>

#include <array>
#include <memory>

using namespace mochi;

namespace {

constexpr real kFiniteDifferenceStep = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 2e-3_r;
constexpr real kFiniteDifferenceTolerance = MOCHI_USE_DOUBLE_PRECISION ? 2e-7_r : 2e-3_r;
constexpr real kCompositionTolerance = MOCHI_USE_DOUBLE_PRECISION ? 1e-12_r : 1e-6_r;
constexpr Real3 kFreeJointLinearVelocity{1_r, 2_r, 0_r};

using CCurrentSkinnedVelocity = CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned>;

class SkinnedVelocityTest : public test::MochiSceneTestBase {
 protected:
  ArticulatedActorParams MakeRevoluteSkeletonParams() {
    ShapeHandle const linkShape = test::CreateUnitCubeTetMeshShape(_mochiContext);
    ArticulatedActorParams params;
    params.worldFromRoot = TransformRT{
        Quaternion::FromRotationVector(Real3{0.2_r, -0.3_r, 0.4_r}), Real3{1_r, 2_r, 3_r}};
    params.joints = {
        {.type = ArticulatedJointType::Hard},
        {.type = ArticulatedJointType::Revolute, .axis = Real3{0_r, 0_r, 1_r}},
    };
    params.links = {
        {.parentLink = -1,
         .shape = linkShape,
         .colliderType = ColliderType::None,
         .hasGravity = false},
        {.parentLink = 0,
         .shape = linkShape,
         .colliderType = ColliderType::None,
         .hasGravity = false},
    };
    return params;
  }

  ShapeHandle CreateSkinnedUnitCube(int boneIndex = 1) {
    auto&& [coords, connectivity] = test::CreateMinimalTetMeshUnitCube();
    auto mesh = std::make_shared<TetrahedralMesh const>(coords, connectivity);
    auto skinning = std::make_shared<SkinningData const>(
        test::MakeSingleBoneSkinning(mesh->GetNumNodes(), boneIndex));
    auto constrained = std::make_shared<ConstrainedNodesData const>(DynamicArray<int>{0});
    auto shape = std::make_shared<TetrahedralMeshShape>(mesh, skinning, constrained);
    return assert_cast<ContextImpl*>(_mochiContext)->RegisterShape(shape, test::ExpectOK{});
  }

  SoftSkinnedActorParams MakeFreeJointSoftSkinnedParams() {
    SoftSkinnedActorParams params;
    params.hasInertia = true;
    params.skeletonParams.joints = {{.type = ArticulatedJointType::Free}};
    params.skeletonParams.links = {
        {.parentLink = -1,
         .shape = test::CreateUnitCubeTetMeshShape(_mochiContext),
         .colliderType = ColliderType::None,
         .hasGravity = false},
    };

    SoftActorParams soft;
    soft.name = "soft";
    soft.shape = CreateSkinnedUnitCube(/*boneIndex=*/0);
    soft.hasGravity = false;
    soft.hasInertia = false;
    soft.hasStress = false;
    params.softParams = {soft};
    return params;
  }

  void PrepareInfinitesimalVelocityGradients() {
    auto& reg = GetRegistry();
    real constexpr kGradientTimeStep = kFiniteDifferenceStep * kFiniteDifferenceStep;
    reg.ctx<CSceneTime>().Reset(
        /*totalSeconds=*/0.0,
        /*deltaSecondsPrev=*/CSceneTime::kDefaultTimeStep,
        /*deltaSeconds=*/kGradientTimeStep);
    ecs::InvokeForEachGlobal(&rigid::UpdateVSym, reg);
    ecs::InvokeForEachGlobal(&articulated::compound::UpdateVSym, reg);
  }

  static DynamicArray<real> MakeFreeJointVelocity() {
    return {
        kFreeJointLinearVelocity[0],
        kFreeJointLinearVelocity[1],
        kFreeJointLinearVelocity[2],
        0_r,
        0_r,
        0_r};
  }

  Actor* CreateMovingFreeJointSoftSkinnedActor() {
    Actor* actor =
        _scene->CreateSoftSkinnedActor(MakeFreeJointSoftSkinnedParams(), test::ExpectOK{});
    actor->SetArticulatedJointVelocities(MakeFreeJointVelocity(), test::ExpectOK{});
    return actor;
  }

  static Quaternion RotateRootByQuarterTurn(Actor* actor) {
    TransformRT root = actor->GetRootTransform();
    Quaternion const rotation = Quaternion::FromRotationVector(Real3{0_r, 0_r, 0.5_r * kPI});
    root.SetRotation(rotation);
    actor->SetRootTransform(root, test::ExpectOK{});
    return rotation;
  }

  SoftSkinnedActorParams MakeSoftSkinnedParams() {
    SoftSkinnedActorParams params;
    params.skeletonParams = MakeRevoluteSkeletonParams();

    SoftActorParams soft;
    soft.name = "soft";
    soft.shape = CreateSkinnedUnitCube();
    soft.hasGravity = false;
    soft.hasInertia = true;
    soft.hasStress = false;
    params.softParams = {soft};
    return params;
  }

  static ColumnVector<real> GetFinalSkinPositionsWorld(
      entt::registry const& reg,
      entt::entity entity) {
    auto const& rest = reg.get<CArticulatedSkinningData const>(entity).restCoords;
    auto const& displacement =
        reg.get<CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned> const>(
               entity)
            .value;
    ColumnVector<real> positions(rest.Rows());
    positions = rest + displacement;
    auto const& worldFromLocal = reg.get<CRootTransform const>(entity).worldFromLocal;
    for (Real3& position : Unflatten<Real3>(positions.GetSpan())) {
      position = worldFromLocal.TransformPoint(position);
    }
    return positions;
  }

  static DynamicArray<real> PerturbPose(
      Actor const* actor,
      DynamicArray<real> const& pose,
      DynamicArray<real> const& velocity,
      real scale) {
    DynamicArray<real> delta(velocity.size());
    for (int i = 0; i < isize(velocity); ++i) {
      delta[i] = scale * velocity[i];
    }
    DynamicArray<real> perturbed(pose.size());
    actor->AddArticulatedDeltaToPose(pose, delta, perturbed, test::ExpectOK{});
    return perturbed;
  }
};

} // namespace

TEST_F(SkinnedVelocityTest, StepSynchronizesLinkVelocityMirror) {
  Actor* actor = _scene->CreateArticulatedActor(MakeRevoluteSkeletonParams(), test::ExpectOK{});
  actor->SetArticulatedJointVelocities(DynamicArray<real>{1.7_r}, test::ExpectOK{});

  auto& reg = GetRegistry();
  entt::entity const entity = GetEntity(actor);
  auto& linkVelocities = reg.get<CArticulatedLinkVels>(entity);
  ASSERT_EQ(2, isize(linkVelocities));
  for (RigidBodyVel& linkVelocity : linkVelocities) {
    linkVelocity.SetVCom({123_r, 123_r, 123_r});
    linkVelocity.SetOmega({123_r, 123_r, 123_r});
  }

  _scene->Step(0.01_r);

  auto const& links = reg.get<CGroupMembers const>(entity).actors;
  ASSERT_EQ(links.size(), linkVelocities.size());
  for (int i = 0; i < isize(links); ++i) {
    RigidBodyVel const& authoritative = reg.get<CRigidVel<TimeStep::Current> const>(links[i]).value;
    EXPECT_NEAR_EQ(ToReal3(authoritative.GetVCom()), ToReal3(linkVelocities[i].GetVCom()));
    auto const [authoritativeOmega, authoritativeVSym] = authoritative.GetOmegaAndVSym();
    auto const [mirroredOmega, mirroredVSym] = linkVelocities[i].GetOmegaAndVSym();
    EXPECT_NEAR_EQ(ToReal3(authoritativeOmega), ToReal3(mirroredOmega));
    EXPECT_NEAR_EQ(ToNdArraySym3x3(authoritativeVSym), ToNdArraySym3x3(mirroredVSym));
    EXPECT_EQ(authoritative.IsVSymDirty(), linkVelocities[i].IsVSymDirty());
  }
}

TEST_F(SkinnedVelocityTest, PoseChangeUpdatesLinkVelocity) {
  Actor* parent = CreateMovingFreeJointSoftSkinnedActor();
  auto const linkHandles = parent->GetNestedLinkActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(linkHandles));
  Actor* link = _scene->GetActor(linkHandles[0]);
  ASSERT_NE(nullptr, link);

  EXPECT_NEAR_EQ(kFreeJointLinearVelocity, link->GetLinearVelocity(test::ExpectOK{}));

  Quaternion const rotation = RotateRootByQuarterTurn(parent);

  EXPECT_NEAR_EQ(rotation * kFreeJointLinearVelocity, link->GetLinearVelocity(test::ExpectOK{}));
  DynamicArray<real> const jointVelocity = MakeFreeJointVelocity();
  DynamicArray<real> jointVelocityAfter(jointVelocity.size());
  parent->GetArticulatedJointVelocities(jointVelocityAfter, test::ExpectOK{});
  EXPECT_SPAN_EQ(jointVelocity, jointVelocityAfter);
}

TEST_F(SkinnedVelocityTest, PoseChangeUpdatesNestedSoftVelocity) {
  Actor* parent = CreateMovingFreeJointSoftSkinnedActor();
  auto const softHandles = parent->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(softHandles));

  auto& reg = GetRegistry();
  entt::entity const nestedEntity = GetEntity(_scene->GetActor(softHandles[0]));
  ASSERT_TRUE((reg.all_of<CIntegrationVelocitySlices<DisplacementLayer::Skinned>>(nestedEntity)));
  Quaternion const rotation = RotateRootByQuarterTurn(parent);

  auto const velocity = Unflatten<Real3 const>(
      reg.get<CCurrentSkinnedVelocity const>(nestedEntity).value.GetConstSpan());
  Real3 const expected = rotation * kFreeJointLinearVelocity;
  for (Real3 const& nodeVelocity : velocity) {
    EXPECT_NEAR_EQ(expected, nodeVelocity);
  }
}

TEST_F(SkinnedVelocityTest, CurrentVelocityIsUniversalWhileIntegrationHistoryIsConditional) {
  SoftSkinnedActorParams params = MakeSoftSkinnedParams();
  params.hasInertia = false;
  params.softParams[0].hasInertia = true;

  Actor* parent = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  auto const softHandles = parent->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(softHandles));

  auto& reg = GetRegistry();
  entt::entity const nestedEntity = GetEntity(_scene->GetActor(softHandles[0]));
  EXPECT_TRUE(reg.all_of<CCurrentSkinnedVelocity>(nestedEntity));
  EXPECT_FALSE((reg.all_of<CVelocitySlice<real, TimeStep::Previous, DisplacementLayer::Skinned>>(
      nestedEntity)));
  EXPECT_FALSE((reg.all_of<CVelocitySlice<real, TimeStep::StageStart, DisplacementLayer::Skinned>>(
      nestedEntity)));
  EXPECT_FALSE((reg.all_of<CIntegrationVelocitySlices<DisplacementLayer::Skinned>>(nestedEntity)));
  EXPECT_FALSE(ecs::CanInvokeOnEntity(&skinned::UpdateSkinningVelocity<true>, reg, nestedEntity));
  EXPECT_TRUE(ecs::CanInvokeOnEntity(&skinned::UpdateSkinningVelocity<false>, reg, nestedEntity));

  SoftSkinnedActorParams stateParams = MakeSoftSkinnedParams();
  stateParams.hasInertia = true;
  stateParams.softParams[0].hasInertia = false;
  Actor* stateParent = _scene->CreateSoftSkinnedActor(stateParams, test::ExpectOK{});
  auto const stateSoftHandles = stateParent->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(stateSoftHandles));
  entt::entity const stateNestedEntity = GetEntity(_scene->GetActor(stateSoftHandles[0]));
  EXPECT_TRUE(
      (reg.all_of<CIntegrationVelocitySlices<DisplacementLayer::Skinned>>(stateNestedEntity)));
  EXPECT_TRUE(
      ecs::CanInvokeOnEntity(&skinned::UpdateSkinningVelocity<true>, reg, stateNestedEntity));
  EXPECT_FALSE(
      ecs::CanInvokeOnEntity(&skinned::UpdateSkinningVelocity<false>, reg, stateNestedEntity));

  auto& currentVelocity = reg.get<CCurrentSkinnedVelocity>(nestedEntity).value;
  currentVelocity.SetConstant(123_r);
  ColumnVector<real> const expected = currentVelocity;
  skinned::UpdateDerivedStatePipeline(reg, MakeSingletonConstSpan(nestedEntity));
  EXPECT_TRUE(test::NearEqualMatrices(expected, currentVelocity, kCompositionTolerance));
}

TEST_F(
    SkinnedVelocityTest,
    CaptureRestoreRebuildsLinkVelocitiesAndRestoresStateBackedSkinnedVelocity) {
  SoftSkinnedActorParams params = MakeSoftSkinnedParams();
  params.hasInertia = true;
  params.softParams[0].hasInertia = false;
  Actor* parent = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});

  auto const softHandles = parent->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(softHandles));

  auto& reg = GetRegistry();
  entt::entity const parentEntity = GetEntity(parent);
  entt::entity const nestedEntity = GetEntity(_scene->GetActor(softHandles[0]));
  auto const& links = reg.get<CGroupMembers const>(parentEntity).actors;
  ASSERT_EQ(2, isize(links));
  ASSERT_TRUE((reg.all_of<CIntegrationVelocitySlices<DisplacementLayer::Skinned>>(nestedEntity)));

  constexpr std::array kExpectedFullVelocity{
      1_r,
      2_r,
      3_r,
      4_r,
      5_r,
      6_r,
      -7_r,
      8_r,
      -9_r,
      -10_r,
      11_r,
      12_r,
  };
  ASSERT_EQ(isize(kExpectedFullVelocity), isize(links) * RigidSize::kDAll);
  auto const expectedFullVelocity = MakeConstSpan(kExpectedFullVelocity);
  for (int i = 0; i < isize(links); ++i) {
    auto const packedVelocity =
        expectedFullVelocity.subspan(i * RigidSize::kDAll, RigidSize::kDAll);
    auto& linkVelocity = reg.get<CRigidVel<TimeStep::Current>>(links[i]).value;
    linkVelocity.SetVCom(Load<RigidSize::kDTrans, Vec4r>(packedVelocity.data()));
    linkVelocity.SetOmega(
        Load<RigidSize::kDRot, Vec4r>(packedVelocity.data() + RigidSize::kDTrans));
  }

  auto& skinnedVelocity = reg.get<CCurrentSkinnedVelocity>(nestedEntity).value;
  for (int i = 0; i < skinnedVelocity.Rows(); ++i) {
    skinnedVelocity[i] = StaticCast<real>(i + 1) * 0.125_r;
  }
  ColumnVector<real> const expectedSkinnedVelocity = skinnedVelocity;
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});

  for (RigidBodyVel& linkVelocity : reg.get<CArticulatedLinkVels>(parentEntity)) {
    linkVelocity.SetVCom({123_r, 123_r, 123_r});
    linkVelocity.SetOmega({123_r, 123_r, 123_r});
  }
  skinnedVelocity.SetConstant(456_r);
  for (entt::entity const link : links) {
    auto& linkVelocity = reg.get<CRigidVel<TimeStep::Current>>(link).value;
    linkVelocity.SetVCom({-1_r, -1_r, -1_r});
    linkVelocity.SetOmega({-1_r, -1_r, -1_r});
  }

  _scene->RestoreState(state, /*releaseImmediately=*/true, test::ExpectOK{});

  auto const& restoredLinkVelocities = reg.get<CArticulatedLinkVels const>(parentEntity);
  ASSERT_EQ(links.size(), restoredLinkVelocities.size());
  for (int i = 0; i < isize(restoredLinkVelocities); ++i) {
    auto const expected = expectedFullVelocity.subspan(i * RigidSize::kDAll, RigidSize::kDAll);
    RigidBodyVel const& restored = restoredLinkVelocities[i];
    EXPECT_NEAR_EQ(
        ToReal3(restored.GetVCom()), ToReal3(Load<RigidSize::kDTrans, Vec4r>(expected.data())));
    EXPECT_NEAR_EQ(
        ToReal3(restored.GetOmegaAndVSym().first),
        ToReal3(Load<RigidSize::kDRot, Vec4r>(expected.data() + RigidSize::kDTrans)));
    EXPECT_TRUE(restored.IsVSymDirty());
  }
  EXPECT_SPAN_EQ(
      expectedSkinnedVelocity.GetConstSpan(),
      reg.get<CCurrentSkinnedVelocity const>(nestedEntity).value.GetConstSpan());
}

TEST_F(SkinnedVelocityTest, NestedSoftVelocityMatchesSimultaneousFiniteDifference) {
  Actor* parent = _scene->CreateSoftSkinnedActor(MakeSoftSkinnedParams(), test::ExpectOK{});
  ASSERT_EQ(1, parent->GetNumDofs());
  auto const softHandles = parent->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(softHandles));

  auto& reg = GetRegistry();
  entt::entity const nestedEntity = GetEntity(_scene->GetActor(softHandles[0]));
  DynamicArray<real> pose = {-0.29_r};
  DynamicArray<real> articulatedVelocity = {1.25_r};

  auto& rawDisplacement = reg.get<CDisplacementSlice<real, TimeStep::Current>>(nestedEntity).value;
  ASSERT_GE(rawDisplacement.Rows(), 6);
  rawDisplacement[3] = 0.20_r;
  rawDisplacement[4] = 0.10_r;
  rawDisplacement[5] = -0.15_r;
  skinned::ResolveAllNodeSkinningDisplacementsPipeline(reg, MakeSingletonConstSpan(nestedEntity));
  ColumnVector<real> const displacement = rawDisplacement;

  auto& rawVelocity = reg.get<CVelocitySlice<real, TimeStep::Current>>(nestedEntity).value;
  rawVelocity.SetZero();
  rawVelocity[3] = 0.30_r;
  rawVelocity[4] = -0.40_r;
  rawVelocity[5] = 0.20_r;
  ColumnVector<real> const softVelocity = rawVelocity;

  auto const evaluatePerturbedPositions = [&](real sign) {
    parent->SetArticulatedPoseFromJoints(
        PerturbPose(parent, pose, articulatedVelocity, sign * kFiniteDifferenceStep),
        test::ExpectOK{});
    rawDisplacement = displacement + softVelocity * (sign * kFiniteDifferenceStep);
    skinned::ResolveAllNodeSkinningDisplacementsPipeline(reg, MakeSingletonConstSpan(nestedEntity));
    return GetFinalSkinPositionsWorld(reg, nestedEntity);
  };

  ColumnVector<real> const positionsPlus = evaluatePerturbedPositions(1_r);
  ColumnVector<real> const positionsMinus = evaluatePerturbedPositions(-1_r);
  ColumnVector<real> const expected =
      (positionsPlus - positionsMinus) * (0.5_r / kFiniteDifferenceStep);
  EXPECT_GT(expected.Norm(), 0_r);

  parent->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});
  rawDisplacement = displacement;
  rawVelocity = softVelocity;
  skinned::ResolveAllNodeSkinningDisplacementsPipeline(reg, MakeSingletonConstSpan(nestedEntity));
  parent->SetArticulatedJointVelocities(articulatedVelocity, test::ExpectOK{});
  PrepareInfinitesimalVelocityGradients();

  EXPECT_FALSE(ecs::CanInvokeOnEntity(&skinned::UpdateSkinningVelocity<true>, reg, nestedEntity));
  EXPECT_TRUE(ecs::CanInvokeOnEntity(&skinned::UpdateSkinningVelocity<false>, reg, nestedEntity));
  ecs::InvokeForEach<ecs::policy::AllowReadWriteSameComponent>(
      &skinned::UpdateSkinningVelocity<false>, reg, MakeSingletonConstSpan(nestedEntity));
  EXPECT_TRUE(
      test::NearEqualMatrices(
          expected,
          reg.get<CCurrentSkinnedVelocity const>(nestedEntity).value,
          kFiniteDifferenceTolerance));
}

TEST_F(SkinnedVelocityTest, NestedSoftFiniteStepVelocityMatchesForwardDifference) {
  real constexpr kTimeStep = 0.1_r;
  Actor* parent = _scene->CreateSoftSkinnedActor(MakeSoftSkinnedParams(), test::ExpectOK{});
  ASSERT_EQ(1, parent->GetNumDofs());
  auto const softHandles = parent->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(softHandles));

  auto& reg = GetRegistry();
  entt::entity const parentEntity = GetEntity(parent);
  entt::entity const nestedEntity = GetEntity(_scene->GetActor(softHandles[0]));
  DynamicArray<real> const pose = {-0.29_r};
  DynamicArray<real> const articulatedVelocity = {1.25_r};

  auto& rawDisplacement = reg.get<CDisplacementSlice<real, TimeStep::Current>>(nestedEntity).value;
  ASSERT_GE(rawDisplacement.Rows(), 6);
  rawDisplacement[3] = 0.20_r;
  rawDisplacement[4] = 0.10_r;
  rawDisplacement[5] = -0.15_r;
  ColumnVector<real> const displacement = rawDisplacement;

  auto& rawVelocity = reg.get<CVelocitySlice<real, TimeStep::Current>>(nestedEntity).value;
  rawVelocity.SetZero();
  rawVelocity[3] = 0.30_r;
  rawVelocity[4] = -0.40_r;
  rawVelocity[5] = 0.20_r;
  ColumnVector<real> const softVelocity = rawVelocity;

  auto const copyLinkTransforms = [&]() {
    auto const& transforms =
        reg.get<CArticulatedLinkTransforms<TimeStep::Current> const>(parentEntity);
    return DynamicArray<TransformRT>(transforms.begin(), transforms.end());
  };

  parent->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});
  rawDisplacement = displacement;
  skinned::ResolveAllNodeSkinningDisplacementsPipeline(reg, MakeSingletonConstSpan(nestedEntity));
  ColumnVector<real> const currentPositions = GetFinalSkinPositionsWorld(reg, nestedEntity);
  DynamicArray<TransformRT> const currentLinkTransforms = copyLinkTransforms();

  DynamicArray<real> const nextPose = PerturbPose(parent, pose, articulatedVelocity, kTimeStep);
  parent->SetArticulatedPoseFromJoints(nextPose, test::ExpectOK{});
  rawDisplacement = displacement + softVelocity * kTimeStep;
  skinned::ResolveAllNodeSkinningDisplacementsPipeline(reg, MakeSingletonConstSpan(nestedEntity));
  ColumnVector<real> const nextPositions = GetFinalSkinPositionsWorld(reg, nestedEntity);
  DynamicArray<TransformRT> const nextLinkTransforms = copyLinkTransforms();
  ColumnVector<real> const expected = (nextPositions - currentPositions) * (1_r / kTimeStep);
  EXPECT_GT(expected.Norm(), 0_r);

  parent->SetArticulatedPoseFromJoints(pose, test::ExpectOK{});
  rawDisplacement = displacement;
  rawVelocity = softVelocity;
  skinned::ResolveAllNodeSkinningDisplacementsPipeline(reg, MakeSingletonConstSpan(nestedEntity));

  reg.ctx<CSceneTime>().Reset(
      /*totalSeconds=*/0.0,
      /*deltaSecondsPrev=*/CSceneTime::kDefaultTimeStep,
      /*deltaSeconds=*/kTimeStep);
  auto& linkVelocities = reg.get<CArticulatedLinkVels>(parentEntity);
  ASSERT_EQ(currentLinkTransforms.size(), nextLinkTransforms.size());
  ASSERT_EQ(currentLinkTransforms.size(), linkVelocities.size());
  for (int i = 0; i < isize(linkVelocities); ++i) {
    linkVelocities[i].SetFromFiniteDifferencePose(
        nextLinkTransforms[i], currentLinkTransforms[i], -kTimeStep);
  }

  ecs::InvokeForEach<ecs::policy::AllowReadWriteSameComponent>(
      &skinned::UpdateSkinningVelocity<false>, reg, MakeSingletonConstSpan(nestedEntity));
  EXPECT_TRUE(
      test::NearEqualMatrices(
          expected,
          reg.get<CCurrentSkinnedVelocity const>(nestedEntity).value,
          kFiniteDifferenceTolerance));
}
