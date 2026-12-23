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

#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/utils/mesh_embedding.h>
#include <mochi_core/utils/rand_utils.h>
#include <mochi_physics/src/mochi_articulated_body.h>
#include <mochi_physics/src/mochi_common_components.h>
#include <mochi_physics/src/mochi_context.h>
#include <mochi_physics/src/mochi_deformable.h>
#include <mochi_physics/src/mochi_discretization_components.h>
#include <mochi_physics/src/mochi_rigid.h>
#include <mochi_physics/src/mochi_shell.h>
#include <mochi_physics/src/mochi_soft.h>
#include <mochi_physics/src/mochi_soft_skinned.h>
#include <mochi_physics/src/mochi_step.h>

#include <gtest/gtest.h>

#include <limits>
#include <memory>

using namespace mochi;

using UsesContactSkin = ecs::OptionalTag<TagUseDeformableContactSkin>;

// A single-triangle contact skin whose nodes all embed as weight0 * node 0 + weight1 * node 1.
[[nodiscard]] static CContactSkinMesh MakeTwoNodeContactSkin(real weight0, real weight1) {
  return CContactSkinMesh(
      std::make_shared<TriangularMesh const>(test::CreateMinimalTriMeshSingleTri()),
      std::make_shared<LinearMeshEmbedding const>(
          /*entriesPerValue=*/2,
          DynamicArray<int>{0, 1, 0, 1, 0, 1},
          DynamicArray<real>{weight0, weight1, weight0, weight1, weight0, weight1}));
}

namespace {
ShapeHandle CreateTetMeshShapeWithSkinning(
    Context* context,
    test::TetMeshParams const& meshParams = test::CreateMinimalTetMeshUnitCube()) {
  auto const& [coords, connectivity] = meshParams;
  auto mesh = std::make_shared<TetrahedralMesh const>(coords, connectivity);
  auto skinning = std::make_shared<SkinningData const>(
      test::MakeSingleBoneSkinning(mesh->GetNumNodes(), /*boneIndex=*/0));
  auto shape = std::make_shared<TetrahedralMeshShape>(mesh, skinning);
  return assert_cast<ContextImpl*>(context)->RegisterShape(shape, test::ExpectOK{});
}

ShapeHandle
CreateUnitCubeTetMeshShapeWithTwoBoneSkinning(Context* context, real weight0, real weight1) {
  auto&& [coords, connectivity] = test::CreateMinimalTetMeshUnitCube();
  auto mesh = std::make_shared<TetrahedralMesh const>(coords, connectivity);
  SkinningData skinningData;
  skinningData.weightsPerNode = 2;
  skinningData.indices.resize(2 * mesh->GetNumNodes());
  skinningData.weights.resize(2 * mesh->GetNumNodes());
  for (int node = 0; node < mesh->GetNumNodes(); ++node) {
    skinningData.indices[2 * node] = 0;
    skinningData.indices[2 * node + 1] = 1;
    skinningData.weights[2 * node] = weight0;
    skinningData.weights[2 * node + 1] = weight1;
  }
  auto shape = std::make_shared<TetrahedralMeshShape>(
      mesh, std::make_shared<SkinningData const>(std::move(skinningData)));
  return assert_cast<ContextImpl*>(context)->RegisterShape(shape, test::ExpectOK{});
}

std::shared_ptr<BlendingDataMap const>
MakeUniformBlendingMap(DynamicString const& softName, int numTargetNodes, real weight) {
  BlendingDataTargetMesh target;
  target.indices.resize(numTargetNodes);
  target.weights.resize(numTargetNodes);
  for (int targetNode = 0; targetNode < numTargetNodes; ++targetNode) {
    target.indices[targetNode] = targetNode;
    target.weights[targetNode] = weight;
  }
  auto map = std::make_shared<BlendingDataMap>();
  map->perSourceShapeData.emplace(softName, std::move(target));
  return map;
}

ShapeHandle
CreateUnitCubeTetBlendedSkinShape(Context* context, DynamicString const& softName, real weight) {
  auto&& [coords, connectivity] = test::CreateMinimalTetMeshUnitCube();
  auto mesh = std::make_shared<TetrahedralMesh const>(coords, connectivity);
  int const numNodes = mesh->GetNumNodes();
  auto skinning =
      std::make_shared<SkinningData const>(test::MakeSingleBoneSkinning(numNodes, /*boneIndex=*/0));
  auto shape = std::make_shared<TetrahedralMeshShape>(
      mesh,
      skinning,
      /*constrainedNodesData=*/nullptr,
      MakeUniformBlendingMap(softName, numNodes, weight));
  return assert_cast<ContextImpl*>(context)->RegisterShape(shape, test::ExpectOK{});
}

class ConservativeStepBoundsVelocityTest : public test::MochiSceneTestBase {
 protected:
  static constexpr real kBoundsTimeStep = 0.1_r;
  static constexpr real kAngularSpeed = 8_r;
  static_assert(kBoundsTimeStep * kAngularSpeed < 1_r);

  // Relative rounding allowance for speeds the bound and the test compute in different orders.
  // The checks scale it by the expected speed, not by max(|a|, |b|) as EXPECT_NEAR_RTOL does, so
  // that an infinite bound fails.
  static constexpr real kSpeedRelTol = 64_r * std::numeric_limits<real>::epsilon();

  static real TransverseVSym(real angularSpeed, real timeStep = kBoundsTimeStep) {
    return (1_r - Sqrt(1_r - Sqr(timeStep * angularSpeed))) / timeStep;
  }

  // The speed of the far corner of a cube rotating about the joint origin, including the
  // finite-step rotation term. The cube has the unit cube's center and the given half extent.
  [[nodiscard]] static real FullGradientMaxSpeed(real halfExtent = 0.5_r) {
    real const vSym = TransverseVSym(kAngularSpeed);
    return Sqrt(
        Sqr(0.5_r * kAngularSpeed + (kAngularSpeed + vSym) * halfExtent) +
        Sqr(0.5_r * kAngularSpeed + (kAngularSpeed - vSym) * halfExtent));
  }

  // Component-wise rigid AABB bounds add the transverse gradient magnitudes at half-extents 0.5.
  static real RigidRotationBoundMaxSpeed(real angularSpeed) {
    return Sqrt(2_r) * 0.5_r * (angularSpeed + Abs(TransverseVSym(angularSpeed)));
  }

  ArticulatedActorParams MakeArticulatedSkinParams(ShapeHandle skinShape) {
    ArticulatedActorParams params;
    params.joints = {{.type = ArticulatedJointType::Free}};
    params.links = {
        {.parentLink = -1,
         .shape = test::CreateUnitCubeTetMeshShape(_mochiContext),
         .colliderType = ColliderType::None,
         .centerOfMass = Real3{0.5_r, 0.5_r, 0.5_r},
         .momentOfInertia = Real6{1_r, 0_r, 0_r, 1_r, 0_r, 1_r}}};
    params.skin = ArticulatedSkinParams{.shape = skinShape};
    return params;
  }

  ArticulatedActorParams MakeTwoLinkArticulatedSkinParams(ShapeHandle skinShape) {
    ArticulatedActorParams params;
    params.joints = {
        {.type = ArticulatedJointType::Free},
        {.type = ArticulatedJointType::Prismatic, .axis = Real3{0_r, 1_r, 0_r}},
    };
    ShapeHandle const linkShape = test::CreateUnitCubeTetMeshShape(_mochiContext);
    params.links = {
        {.parentLink = -1, .shape = linkShape, .colliderType = ColliderType::None},
        {.parentLink = 0, .shape = linkShape, .colliderType = ColliderType::None},
    };
    params.skin = ArticulatedSkinParams{.shape = skinShape};
    return params;
  }

  SoftSkinnedActorParams MakeSoftSkinnedParams(std::optional<ShapeHandle> skinShape) {
    SoftSkinnedActorParams params;
    params.skeletonParams.joints = {{.type = ArticulatedJointType::Free}};
    params.skeletonParams.links = {
        {.parentLink = -1,
         .shape = test::CreateUnitCubeTetMeshShape(_mochiContext),
         .colliderType = ColliderType::None,
         .centerOfMass = Real3{0.5_r, 0.5_r, 0.5_r},
         .momentOfInertia = Real6{1_r, 0_r, 0_r, 1_r, 0_r, 1_r}}};
    if (skinShape) {
      params.skeletonParams.skin = ArticulatedSkinParams{.shape = *skinShape};
    }
    NestedSoftActorParams softParams;
    softParams.name = "soft";
    softParams.shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
    softParams.isColliding = !skinShape;
    softParams.hasGravity = false;
    softParams.inertiaMode = EnergyPoseMode::Unposed;
    softParams.stressMode = EnergyPoseMode::Unposed;
    params.softParams = {softParams};
    return params;
  }

  void PrepareVelocityGradientsForBounds() {
    auto& reg = GetRegistry();
    reg.ctx<CSceneTime>().Reset(
        /*totalSeconds=*/0.0,
        /*deltaSecondsPrev=*/CSceneTime::kDefaultTimeStep,
        /*deltaSeconds=*/kBoundsTimeStep);
    ecs::InvokeForEachGlobal(&rigid::UpdateVSym, reg);
    ecs::InvokeForEachGlobal(&articulated::compound::UpdateVSym, reg);

    auto const articulatedView = reg.view<CArticulatedLinkVels const, CGroupMembers const>();
    for (entt::entity const articulated : articulatedView) {
      auto const& linkVelocities = articulatedView.get<CArticulatedLinkVels const>(articulated);
      auto const& links = articulatedView.get<CGroupMembers const>(articulated).actors;
      ASSERT_EQ(linkVelocities.size(), links.size());
      for (int i = 0; i < isize(links); ++i) {
        EXPECT_FALSE(linkVelocities[i].IsVSymDirty());
        EXPECT_FALSE(reg.get<CRigidVel<TimeStep::Current> const>(links[i]).value.IsVSymDirty());
      }
    }
  }

  void SetNestedSoftVelocity(Actor* nested, Real3 velocity) {
    auto& values =
        GetRegistry().get<CVelocitySlice<real, TimeStep::Current>>(GetEntity(nested)).value;
    for (int node = 0; node < values.Rows() / kSpaceDim3; ++node) {
      for (int axis = 0; axis < kSpaceDim3; ++axis) {
        values[kSpaceDim3 * node + axis] = velocity[axis];
      }
    }
  }

  void ExpectBoundsContainPostStepUnitCube(entt::entity actor) {
    auto const& reg = GetRegistry();
    Aabb const bounds = reg.get<CConservativeStepBounds const>(actor).worldAabb;
    TransformRT const& worldFromLocal = reg.get<CRootTransform const>(actor).GetWorldFromLocal();
    auto const cube = test::CreateMinimalTetMeshUnitCube();
    for (Real3 const& vertexLocal : cube.first) {
      EXPECT_TRUE(ContainsPoint(bounds, worldFromLocal.TransformPoint(vertexLocal)));
    }
  }

  void ExpectBoundsContainPostStepSkin(entt::entity actor) {
    auto const& reg = GetRegistry();
    Aabb const bounds = reg.get<CConservativeStepBounds const>(actor).worldAabb;
    auto const& rest = reg.get<CArticulatedSkinningData const>(actor).restCoords;
    auto const& displacement =
        reg.get<CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned> const>(
               actor)
            .value;
    ColumnVector<real> positions(rest.Rows());
    positions = rest + displacement;
    TransformRT const& worldFromLocal = reg.get<CRootTransform const>(actor).GetWorldFromLocal();
    for (Real3 const& positionLocal : Unflatten<Real3>(positions.GetSpan())) {
      EXPECT_TRUE(ContainsPoint(bounds, worldFromLocal.TransformPoint(positionLocal)));
    }
  }
};
} // namespace

TEST_F(ConservativeStepBoundsVelocityTest, RigidMaxGeometrySpeedMatchesLinearSpeed) {
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  params.colliderType = ColliderType::None;
  params.hasGravity = false;
  Actor* actor = _scene->CreateRigidActor(params, test::ExpectOK{});
  entt::entity const actorEntity = GetEntity(actor);

  actor->SetVelocity({2_r, -3_r, 6_r}, {}, test::ExpectOK{});
  PrepareVelocityGradientsForBounds();
  UpdateMaxGeometrySpeeds(GetRegistry());

  EXPECT_NEAR_EQ(
      7_r, GetRegistry().get<CConservativeStepBounds const>(actorEntity).maxGeometrySpeed);
}

TEST(ConservativeStepBoundsVelocitySystemTest, DeformableMaxGeometrySpeedUsesEuclideanNorm) {
  CVelocitySlice<real, TimeStep::Current> velocity(6);
  velocity.value[3] = 3_r;
  velocity.value[4] = -4_r;
  CColliderInfo const collider;
  // An unused contact skin doesn't count, though it would be faster.
  CContactSkinMesh const contactSkin = MakeTwoNodeContactSkin(-1_r, 2_r);
  CConservativeStepBounds stepBounds;
  stepBounds.maxGeometrySpeed = std::numeric_limits<real>::quiet_NaN();

  deformable::UpdateMaxGeometrySpeed(
      {}, {}, {}, UsesContactSkin{false}, velocity, collider, &contactSkin, stepBounds);

  EXPECT_NEAR_EQ(5_r, stepBounds.maxGeometrySpeed);
}

TEST(ConservativeStepBoundsVelocitySystemTest, DeformableSkinOnlyMaxGeometrySpeedUsesContactSkin) {
  CVelocitySlice<real, TimeStep::Current> velocity(6);
  velocity.value[0] = 1_r;
  velocity.value[3] = -1_r;
  CColliderInfo const collider;
  CContactSkinMesh const contactSkin = MakeTwoNodeContactSkin(2_r, -1_r);
  CConservativeStepBounds stepBounds;

  deformable::UpdateMaxGeometrySpeed(
      {}, {}, {}, UsesContactSkin{true}, velocity, collider, &contactSkin, stepBounds);

  EXPECT_NEAR_EQ(3_r, stepBounds.maxGeometrySpeed);
}

TEST(ConservativeStepBoundsVelocitySystemTest, DeformableSkinOnlyExcludesPhysicsMeshSpeed) {
  CVelocitySlice<real, TimeStep::Current> velocity(6);
  velocity.value[0] = 5_r;
  velocity.value[3] = -3_r;
  CColliderInfo const collider;
  CContactSkinMesh const contactSkin = MakeTwoNodeContactSkin(0.5_r, 0.5_r);
  CConservativeStepBounds stepBounds;

  deformable::UpdateMaxGeometrySpeed(
      {}, {}, {}, UsesContactSkin{true}, velocity, collider, &contactSkin, stepBounds);

  EXPECT_NEAR_EQ(1_r, stepBounds.maxGeometrySpeed);
}

TEST(ConservativeStepBoundsVelocitySystemTest, DeformableSdfColliderIncludesPhysicsMeshSpeed) {
  CVelocitySlice<real, TimeStep::Current> velocity(6);
  velocity.value[0] = 5_r;
  velocity.value[3] = -3_r;
  CColliderInfo collider;
  collider.type = ColliderType::Sdf;
  CContactSkinMesh const contactSkin = MakeTwoNodeContactSkin(0.5_r, 0.5_r);
  CConservativeStepBounds stepBounds;

  deformable::UpdateMaxGeometrySpeed(
      {}, {}, {}, UsesContactSkin{true}, velocity, collider, &contactSkin, stepBounds);

  EXPECT_NEAR_EQ(5_r, stepBounds.maxGeometrySpeed);
}

TEST_F(ConservativeStepBoundsVelocityTest, ShellMaxGeometrySpeedUsesDeformableDispatch) {
  auto&& [coords, connectivity] = test::CreateMinimalTriMeshUnitCube();
  ShellActorParams params;
  params.shape = _mochiContext->CreateTriMeshShape(
      Flatten(MakeSpan(coords)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
  params.hasGravity = false;
  params.colliderType = ColliderType::None;
  Actor* actor = _scene->CreateShellActor(params, test::ExpectOK{});
  entt::entity const actorEntity = GetEntity(actor);

  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  velocity[3] = 3_r;
  velocity[4] = -4_r;
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});
  UpdateMaxGeometrySpeeds(GetRegistry());

  EXPECT_NEAR_EQ(
      5_r, GetRegistry().get<CConservativeStepBounds const>(actorEntity).maxGeometrySpeed);
}

TEST_F(ConservativeStepBoundsVelocityTest, RigidMaxGeometrySpeedRotationAndRecomputation) {
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  params.colliderType = ColliderType::None;
  params.hasGravity = false;
  Actor* actor = _scene->CreateRigidActor(params, test::ExpectOK{});
  entt::entity const actorEntity = GetEntity(actor);

  actor->SetVelocity({}, {0_r, 0_r, 2_r}, test::ExpectOK{});
  PrepareVelocityGradientsForBounds();
  UpdateMaxGeometrySpeeds(GetRegistry());
  EXPECT_NEAR_EQ(
      RigidRotationBoundMaxSpeed(2_r),
      GetRegistry().get<CConservativeStepBounds const>(actorEntity).maxGeometrySpeed);

  actor->SetVelocity({}, {}, test::ExpectOK{});
  PrepareVelocityGradientsForBounds();
  UpdateMaxGeometrySpeeds(GetRegistry());
  EXPECT_NEAR_EQ(
      0_r, GetRegistry().get<CConservativeStepBounds const>(actorEntity).maxGeometrySpeed);
}

TEST_F(ConservativeStepBoundsVelocityTest, SoftMaxGeometrySpeedUsesResolvedNodalVelocity) {
  SoftActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  params.hasGravity = false;
  params.hasStress = false;
  Actor* actor = _scene->CreateSoftActor(params, test::ExpectOK{});
  entt::entity const actorEntity = GetEntity(actor);

  DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
  for (int i = 0; i < isize(velocity); i += kSpaceDim3) {
    velocity[i] = 1_r;
    velocity[i + 1] = 2_r;
    velocity[i + 2] = 2_r;
  }
  actor->SetNodeVelocitiesLocal(MakeConstSpan(velocity), test::ExpectOK{});
  UpdateMaxGeometrySpeeds(GetRegistry());

  EXPECT_NEAR_EQ(
      3_r, GetRegistry().get<CConservativeStepBounds const>(actorEntity).maxGeometrySpeed);
}

TEST_F(ConservativeStepBoundsVelocityTest, ArticulatedSkinMaxGeometrySpeedUsesBoneBox) {
  Actor* actor = _scene->CreateArticulatedActor(
      MakeArticulatedSkinParams(CreateTetMeshShapeWithSkinning(_mochiContext)), test::ExpectOK{});
  real constexpr kSlowAngularSpeed = 2_r;
  real const slowVSym = TransverseVSym(kSlowAngularSpeed);

  // The bone's box is the unit cube, centered at the center of mass. The skin's nodes are its
  // corners, so the bound is the skin's exact speed. The cases are a translation, a rotation about
  // the joint origin and a slow rotation about the center of mass. In the last case, the joint's
  // linear velocity holds the center of mass at rest.
  struct {
    DynamicArray<real> jointVelocity;
    real maxSpeed;
  } const cases[] = {
      {.jointVelocity = {3_r, 4_r, 0_r, 0_r, 0_r, 0_r}, .maxSpeed = 5_r},
      {.jointVelocity = {0_r, 0_r, 0_r, 0_r, 0_r, kAngularSpeed},
       .maxSpeed = FullGradientMaxSpeed()},
      {.jointVelocity = {1_r, -1_r, 0_r, 0_r, 0_r, kSlowAngularSpeed},
       .maxSpeed = Sqrt(0.5_r * (Sqr(kSlowAngularSpeed) + Sqr(slowVSym)))}};
  for (auto const& [jointVelocity, maxSpeed] : cases) {
    actor->SetArticulatedJointVelocities(jointVelocity, test::ExpectOK{});
    PrepareVelocityGradientsForBounds();
    UpdateMaxGeometrySpeeds(GetRegistry());

    EXPECT_NEAR(
        maxSpeed,
        GetRegistry().get<CConservativeStepBounds const>(GetEntity(actor)).maxGeometrySpeed,
        kSpeedRelTol * maxSpeed);
  }
}

TEST_F(ConservativeStepBoundsVelocityTest, ArticulatedSkinMaxGeometrySpeedUsesBoneWeights) {
  // Bone velocities are (3, 0, 0) and (3, 4, 0). The bound takes the fastest bone with nonzero
  // weights, scaled by the largest sum of absolute weights of a node. That sum is 7 for weights
  // (4, -3), which move the skin at (3, -12, 0).
  struct {
    real weight0;
    real weight1;
    real maxSpeed;
  } const cases[] = {
      {.weight0 = 1_r, .weight1 = 0_r, .maxSpeed = 3_r},
      {.weight0 = 0_r, .weight1 = 1_r, .maxSpeed = 5_r},
      {.weight0 = 0.25_r, .weight1 = 0.75_r, .maxSpeed = 5_r},
      {.weight0 = 4_r, .weight1 = -3_r, .maxSpeed = 35_r}};
  for (auto const& [weight0, weight1, maxSpeed] : cases) {
    Actor* actor = _scene->CreateArticulatedActor(
        MakeTwoLinkArticulatedSkinParams(
            CreateUnitCubeTetMeshShapeWithTwoBoneSkinning(_mochiContext, weight0, weight1)),
        test::ExpectOK{});
    ASSERT_EQ(7, actor->GetNumDofs());
    DynamicArray<real> velocity(actor->GetNumDofs(), 0_r);
    velocity[0] = 3_r;
    velocity[6] = 4_r;
    actor->SetArticulatedJointVelocities(velocity, test::ExpectOK{});
    PrepareVelocityGradientsForBounds();
    UpdateMaxGeometrySpeeds(GetRegistry());

    EXPECT_NEAR_EQ(
        maxSpeed,
        GetRegistry().get<CConservativeStepBounds const>(GetEntity(actor)).maxGeometrySpeed);
  }
}

TEST_F(ConservativeStepBoundsVelocityTest, ArticulatedSkinMaxGeometrySpeedBoundsRotatedSkin) {
  // The skin's nodes are the corners of its box, so the bound is their largest speed. The box has
  // unequal sides and is centered far from the center of mass, so a bound that mixes frames, axes
  // or corners misses that speed in rotated poses.
  ArticulatedActorParams params = MakeArticulatedSkinParams(CreateTetMeshShapeWithSkinning(
      _mochiContext, test::CreateMinimalTetMeshUnitCube(Real3{1_r, 2_r, 0.5_r})));
  params.links[0].centerOfMass = Real3{2_r, -1.5_r, 3_r};
  Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  auto const& reg = GetRegistry();
  entt::entity const entity = GetEntity(actor);
  auto const& skinning = reg.get<CArticulatedSkinningData const>(entity);
  TransformRT const& preTransform = skinning.skinningTransform.GetBonePreTransform(0);

  auto generator = RandomGenerator(1);
  Real3 rotationVector;
  DynamicArray<real> jointVelocity(actor->GetNumDofs());
  for (int i = 0; i < 100; ++i) {
    SetRandom(generator, -3_r, 3_r, rotationVector);
    SetRandom(generator, -4_r, 4_r, MakeSpan(jointVelocity));
    TransformRT const worldFromLink{Quaternion::FromRotationVector(rotationVector)};
    actor->SetArticulatedPoseFromLinks(MakeSingletonConstSpan(worldFromLink), test::ExpectOK{});
    actor->SetArticulatedJointVelocities(jointVelocity, test::ExpectOK{});
    PrepareVelocityGradientsForBounds();
    UpdateMaxGeometrySpeeds(GetRegistry());

    // The skin follows its only bone, whose rotation R, linear velocity v and rotation velocity
    // gradient G move its bone-frame positions p at v + G R p.
    TransformRT const& stateFromBone =
        reg.get<CArticulatedLinkTransforms<TimeStep::Current> const>(entity)[0];
    RigidBodyVel const& boneVelocity = reg.get<CArticulatedLinkVels const>(entity)[0];
    VMatrix3x3r const gradientT = boneVelocity.GetFiniteRotationVelocityGradientT();
    real maxSkinSpeed = 0_r;
    for (Real3 const& rest : Unflatten<Real3 const>(MakeConstSpan(skinning.restCoords))) {
      Vec4r const offset =
          stateFromBone.TransformDirection(ToSimd(preTransform.TransformPoint(rest)));
      maxSkinSpeed =
          Max(maxSkinSpeed, Norm<3>(boneVelocity.GetVCom() + DotVecMat3x3(offset, gradientT)));
    }
    EXPECT_NEAR(
        maxSkinSpeed,
        reg.get<CConservativeStepBounds const>(entity).maxGeometrySpeed,
        kSpeedRelTol * maxSkinSpeed);
  }
}

TEST_F(ConservativeStepBoundsVelocityTest, NestedSoftMaxGeometrySpeedGrowsBoneReach) {
  Actor* parent =
      _scene->CreateSoftSkinnedActor(MakeSoftSkinnedParams(std::nullopt), test::ExpectOK{});
  ASSERT_EQ(1, isize(parent->GetNestedSoftActors(test::ExpectOK{})));
  entt::entity const nested =
      GetEntity(_scene->GetActor(parent->GetNestedSoftActors(test::ExpectOK{})[0]));
  DynamicArray<real> velocity(parent->GetNumDofs(), 0_r);
  velocity[5] = kAngularSpeed;
  parent->SetArticulatedJointVelocities(velocity, test::ExpectOK{});

  // The largest soft displacement and velocity are on different nodes.
  real constexpr kMaxDisplacement = 0.3_r;
  real constexpr kMaxSoftSpeed = 2_r;
  auto& reg = GetRegistry();
  auto& displacement = reg.get<CDisplacementSlice<real, TimeStep::Current>>(nested).value;
  auto& softVelocity = reg.get<CVelocitySlice<real, TimeStep::Current>>(nested).value;
  int const lastNode = displacement.Rows() / kSpaceDim3 - 1;
  displacement.SetZero();
  displacement[kSpaceDim3 * lastNode + 1] = kMaxDisplacement;
  softVelocity.SetZero();
  softVelocity[kSpaceDim3 * (lastNode - 1) + 2] = -kMaxSoftSpeed;

  PrepareVelocityGradientsForBounds();
  UpdateMaxGeometrySpeeds(reg);

  // As for the articulated skin, but over the bone's box grown by the reach of the end-of-step
  // positions, plus the soft speed. That reach is max |u| + h max |du/dt|.
  real const reach = kMaxDisplacement + kBoundsTimeStep * kMaxSoftSpeed;
  real const bound = FullGradientMaxSpeed(0.5_r + reach) + kMaxSoftSpeed;
  EXPECT_NEAR(
      bound, reg.get<CConservativeStepBounds const>(nested).maxGeometrySpeed, kSpeedRelTol * bound);

  // The largest sum of absolute weights of a node scales both terms. Signed weights can make it
  // exceed one.
  reg.get<CSkinBoneBounds>(nested).maxAbsWeightSum = 7_r;
  UpdateMaxGeometrySpeeds(reg);
  EXPECT_NEAR(
      7_r * bound,
      reg.get<CConservativeStepBounds const>(nested).maxGeometrySpeed,
      kSpeedRelTol * 7_r * bound);
}

TEST_F(ConservativeStepBoundsVelocityTest, NestedSoftStateVelocityIsNotRecomputed) {
  SoftSkinnedActorParams params = MakeSoftSkinnedParams(std::nullopt);
  params.softParams[0].inertiaMode = EnergyPoseMode::Posed;
  Actor* parent = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_EQ(1, isize(parent->GetNestedSoftActors(test::ExpectOK{})));
  Actor* nested = _scene->GetActor(parent->GetNestedSoftActors(test::ExpectOK{})[0]);
  entt::entity const nestedEntity = GetEntity(nested);
  auto& reg = GetRegistry();
  ASSERT_TRUE(reg.all_of<CIntegrationVelocitySlices<DisplacementLayer::Skinned>>(nestedEntity));

  DynamicArray<real> articulatedVelocity(parent->GetNumDofs(), 0_r);
  articulatedVelocity[5] = kAngularSpeed;
  parent->SetArticulatedJointVelocities(articulatedVelocity, test::ExpectOK{});
  PrepareVelocityGradientsForBounds();

  SetNestedSoftVelocity(nested, {20_r, 0_r, 0_r});
  auto& skinnedVelocity =
      reg.get<CVelocitySlice<real, TimeStep::Current, DisplacementLayer::Skinned>>(nestedEntity)
          .value;
  for (int node = 0; node < skinnedVelocity.Rows() / kSpaceDim3; ++node) {
    skinnedVelocity[kSpaceDim3 * node] = 0_r;
    skinnedVelocity[kSpaceDim3 * node + 1] = 3_r;
    skinnedVelocity[kSpaceDim3 * node + 2] = 4_r;
  }
  ColumnVector<real> const expectedVelocity = skinnedVelocity;
  UpdateMaxGeometrySpeeds(reg);

  EXPECT_SPAN_EQ(expectedVelocity.GetConstSpan(), skinnedVelocity.GetConstSpan());
  EXPECT_NEAR_EQ(5_r, reg.get<CConservativeStepBounds const>(nestedEntity).maxGeometrySpeed);
}

TEST_F(ConservativeStepBoundsVelocityTest, BlendedMaxGeometrySpeedUsesFasterOfSkinAndNested) {
  ShapeHandle const skin =
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}, 0.5_r);

  // The skin moves at (1, 0, 0). A nested actor with posed inertia moves at that plus its soft
  // velocity. The bound of one without posed inertia is the bone's speed plus the soft speed.
  struct {
    bool hasPosedInertia;
    Real3 softVelocity;
    real maxSpeed;
  } const cases[] = {
      {.hasPosedInertia = true, .softVelocity = {0_r, 2_r, 0_r}, .maxSpeed = Sqrt(5_r)},
      {.hasPosedInertia = true, .softVelocity = {-1_r, 0_r, 0_r}, .maxSpeed = 1_r},
      {.hasPosedInertia = false, .softVelocity = {0_r, 2_r, 0_r}, .maxSpeed = 3_r}};
  for (auto const& [hasPosedInertia, softVelocity, maxSpeed] : cases) {
    SoftSkinnedActorParams params = MakeSoftSkinnedParams(skin);
    params.softParams[0].hasInertia = true;
    params.softParams[0].inertiaMode =
        hasPosedInertia ? EnergyPoseMode::Posed : EnergyPoseMode::Unposed;
    Actor* parent = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
    ASSERT_EQ(1, isize(parent->GetNestedSoftActors(test::ExpectOK{})));
    Actor* nested = _scene->GetActor(parent->GetNestedSoftActors(test::ExpectOK{})[0]);

    DynamicArray<real> articulatedVelocity(parent->GetNumDofs(), 0_r);
    articulatedVelocity[0] = 1_r;
    parent->SetArticulatedJointVelocities(articulatedVelocity, test::ExpectOK{});
    SetNestedSoftVelocity(nested, softVelocity);
    skinned::SynchronizeAfterExternalChange(GetRegistry(), GetEntity(nested));
    PrepareVelocityGradientsForBounds();
    UpdateMaxGeometrySpeeds(GetRegistry());

    EXPECT_NEAR_EQ(
        maxSpeed,
        GetRegistry().get<CConservativeStepBounds const>(GetEntity(parent)).maxGeometrySpeed);
  }
}

TEST_F(ConservativeStepBoundsVelocityTest, BlendedBoundsContainCombinedMotion) {
  real constexpr kTimeStep = 0.01_r;
  real constexpr kAngularSpeed = 5_r;
  ShapeHandle const skin =
      CreateUnitCubeTetBlendedSkinShape(_mochiContext, DynamicString{"soft"}, 1_r);
  SoftSkinnedActorParams params = MakeSoftSkinnedParams(skin);
  Real3 const centerOfMass = *params.skeletonParams.links[0].centerOfMass;
  params.skeletonParams.links[0].hasGravity = false;
  Actor* parent = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_EQ(1, isize(parent->GetNestedSoftActors(test::ExpectOK{})));
  Actor* nested = _scene->GetActor(parent->GetNestedSoftActors(test::ExpectOK{})[0]);

  DynamicArray<real> articulatedVelocity(parent->GetNumDofs(), 0_r);
  articulatedVelocity[5] = kAngularSpeed;
  parent->SetArticulatedJointVelocities(articulatedVelocity, test::ExpectOK{});

  real const vSym = TransverseVSym(kAngularSpeed, kTimeStep);
  auto const coords = test::CreateMinimalTetMeshUnitCube().first;
  auto& softVelocity =
      GetRegistry().get<CVelocitySlice<real, TimeStep::Current>>(GetEntity(nested)).value;
  ASSERT_EQ(kSpaceDim3 * isize(coords), softVelocity.Rows());
  for (int node = 0; node < isize(coords); ++node) {
    Real3 const position = coords[node] - centerOfMass;
    softVelocity[kSpaceDim3 * node] = -vSym * position[0] + kAngularSpeed * position[1];
    softVelocity[kSpaceDim3 * node + 1] = -kAngularSpeed * position[0] - vSym * position[1];
    softVelocity[kSpaceDim3 * node + 2] = 0_r;
  }

  entt::entity const parentEntity = GetEntity(parent);
  GetRegistry().get<CConservativeStepBounds>(parentEntity).needsNextStepRelaxation = false;
  _scene->Step(kTimeStep);

  ExpectBoundsContainPostStepSkin(parentEntity);
}

TEST_F(ConservativeStepBoundsVelocityTest, RigidLinearVelocity) {
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  params.colliderType = ColliderType::None;
  params.hasGravity = false;
  Actor* actor = _scene->CreateRigidActor(params, test::ExpectOK{});
  entt::entity const actorEntity = GetEntity(actor);

  actor->SetVelocity({12_r, 16_r, 0_r}, {}, test::ExpectOK{});
  GetRegistry().get<CConservativeStepBounds>(actorEntity).needsNextStepRelaxation = false;

  _scene->Step(1e-2);

  EXPECT_NEAR_EQ(
      20_r, GetRegistry().get<CConservativeStepBounds const>(actorEntity).maxGeometrySpeed);
  ExpectBoundsContainPostStepUnitCube(actorEntity);
}

TEST_F(ConservativeStepBoundsVelocityTest, RigidAngularVelocity) {
  RigidActorParams params;
  params.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  params.colliderType = ColliderType::None;
  params.hasGravity = false;
  params.momentOfInertia = Real6{10_r, 0_r, 0_r, 10_r, 0_r, 10_r};

  // Offset center-of-mass rotation exercises the AABB-center velocity contribution.
  params.centerOfMass = Real3{3_r, 0.5_r, 0.5_r};
  Actor* offsetActor = _scene->CreateRigidActor(params, test::ExpectOK{});
  entt::entity const offsetActorEntity = GetEntity(offsetActor);
  offsetActor->SetVelocity({}, {0_r, 0_r, 10_r}, test::ExpectOK{});
  GetRegistry().get<CConservativeStepBounds>(offsetActorEntity).needsNextStepRelaxation = false;

  // Centered rotation at this speed makes containment depend on the velocity-radius contribution.
  params.centerOfMass = Real3{0.5_r, 0.5_r, 0.5_r};
  Actor* centeredActor = _scene->CreateRigidActor(params, test::ExpectOK{});
  entt::entity const centeredActorEntity = GetEntity(centeredActor);
  centeredActor->SetVelocity({}, {0_r, 0_r, 20_r}, test::ExpectOK{});
  GetRegistry().get<CConservativeStepBounds>(centeredActorEntity).needsNextStepRelaxation = false;

  _scene->Step(1e-2);

  ExpectBoundsContainPostStepUnitCube(offsetActorEntity);
  ExpectBoundsContainPostStepUnitCube(centeredActorEntity);
}

TEST_F(ConservativeStepBoundsVelocityTest, ArticulatedSkinLargeRotation) {
  ArticulatedActorParams params =
      MakeArticulatedSkinParams(CreateTetMeshShapeWithSkinning(_mochiContext));
  params.links[0].hasGravity = false;
  params.jointVelocities = DynamicArray<real>{0_r, 0_r, 0_r, 0_r, 0_r, kAngularSpeed};
  Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  entt::entity const actorEntity = GetEntity(actor);

  _scene->Step(kBoundsTimeStep);
  ASSERT_FALSE(
      GetRegistry().get<CConservativeStepBounds const>(actorEntity).needsNextStepRelaxation);

  // The integrator damps such large rotation steps: five steps rotate by about 1.9 rad.
  for (int i = 0; i < 4; ++i) {
    _scene->Step(kBoundsTimeStep);
  }

  auto const& linkTransforms =
      GetRegistry().get<CArticulatedLinkTransforms<TimeStep::Current> const>(actorEntity);
  ASSERT_EQ(1, isize(linkTransforms));
  EXPECT_GT(Norm(linkTransforms[0].GetRotation().ToRotationVector()), kPI / 2_r);
  ExpectBoundsContainPostStepSkin(actorEntity);
}

TEST_F(ConservativeStepBoundsVelocityTest, ArticulatedLinkJointVelocity) {
  ShapeHandle const shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  ArticulatedActorParams params;
  params.joints = {
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Revolute, .axis = {0_r, 0_r, 1_r}}};
  params.links = {
      {.parentLink = -1, .shape = shape, .colliderType = ColliderType::None, .hasGravity = false},
      {.parentLink = 0, .shape = shape, .colliderType = ColliderType::None, .hasGravity = false}};
  Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  auto const& links = actor->GetNestedLinkActors(test::ExpectOK{});
  ASSERT_EQ(2, isize(links));

  DynamicArray<real> const velocities = {20_r};
  actor->SetArticulatedJointVelocities(velocities, test::ExpectOK{});
  for (ActorHandle const link : links) {
    GetRegistry().get<CConservativeStepBounds>(GetEntity(link)).needsNextStepRelaxation = false;
  }

  _scene->Step(1e-2);

  ExpectBoundsContainPostStepUnitCube(GetEntity(links[1]));
}
