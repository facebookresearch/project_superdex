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

#include <mochi_physics/mochi_physics.h>

#include <gtest/gtest.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_physics/src/mochi_articulated_body.h>
#include <mochi_physics/src/mochi_common_components.h>
#include <mochi_physics/src/mochi_context.h>
#include <mochi_physics/src/mochi_ecs.h>
#include <mochi_physics/src/mochi_scene.h>
#include <mochi_physics/src/mochi_shape.h>
#include <mochi_physics/src/mochi_simulation.h>
#include <mochi_physics/src/mochi_soft.h>

#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

using namespace mochi;

// TODO: Move existing soft-skinned actor coverage here.

class CreateSoftSkinnedActorNameTest : public test::MochiSceneTestBase {
 protected:
  SoftSkinnedActorParams MakeParams(
      std::initializer_list<std::string_view> softNames,
      std::string_view linkName = "bone",
      std::string_view skeletonName = "Skel") {
    SoftSkinnedActorParams params;
    auto& skeleton = params.skeletonParams;
    skeleton.name = DynamicString(skeletonName);
    skeleton.joints = {{.type = ArticulatedJointType::Free}};
    skeleton.links = {
        {.name = DynamicString(linkName),
         .parentLink = -1,
         .shape = test::CreateUnitCubeTetMeshShape(_mochiContext),
         .colliderType = ColliderType::None}};

    for (auto softName : softNames) {
      NestedSoftActorParams softParams;
      softParams.name = DynamicString(softName);
      softParams.shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
      params.softParams.push_back(softParams);
    }
    return params;
  }

  // Append links named @p names to @p params, each a child of the previous one
  void AppendLinks(SoftSkinnedActorParams& params, std::initializer_list<char const*> names) {
    for (char const* name : names) {
      params.skeletonParams.joints.push_back().type = ArticulatedJointType::Spherical;
      int const parent = isize(params.skeletonParams.links) - 1;
      auto& link = params.skeletonParams.links.push_back();
      link.name = name;
      link.parentLink = parent;
      link.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
      link.colliderType = ColliderType::None;
    }
  }

  // The unit cube, constrained at node 0, whose node i has the influences i * k to (i + 1) * k of
  // @p indices and @p weights.
  ShapeHandle CreateConstrainedCube(int k, DynamicArray<int> indices, DynamicArray<real> weights) {
    SkinningData skinning;
    skinning.weightsPerNode = k;
    skinning.indices = std::move(indices);
    skinning.weights = std::move(weights);
    auto&& [coords, connectivity] = test::CreateMinimalTetMeshUnitCube();
    auto shape = std::make_shared<TetrahedralMeshShape>(
        std::make_shared<TetrahedralMesh const>(coords, connectivity),
        std::make_shared<SkinningData const>(std::move(skinning)),
        std::make_shared<ConstrainedNodesData const>(DynamicArray<int>{0}));
    return assert_cast<ContextImpl*>(_mochiContext)->RegisterShape(shape, test::ExpectOK{});
  }
};

TEST_F(CreateSoftSkinnedActorNameTest, RejectsEmptySoftParamsWithoutMutation) {
  auto const params = MakeParams({});
  for (bool const useExperimental : {false, true}) {
    int const numActorsBefore = _scene->GetNumActors();
    Error error;
    Actor const* const actor = useExperimental
        ? experimental::CreateSoftSkinnedActor(_scene, params, {}, error)
        : _scene->CreateSoftSkinnedActor(params, error);
    EXPECT_EQ(nullptr, actor);
    EXPECT_STREQ(
        "SoftSkinnedActorParams::softParams must contain at least one soft actor.",
        error.GetDescription());
    EXPECT_EQ(numActorsBefore, _scene->GetNumActors());
  }
}

TEST_F(CreateSoftSkinnedActorNameTest, RejectsInvalidNestedSoftParamsWithoutMutation) {
  auto const expectRejected =
      [&](SoftSkinnedActorParams params,
          experimental::ExperimentalSoftSkinnedActorParams const& experimentalParams = {}) {
        int const numActorsBefore = _scene->GetNumActors();
        EXPECT_EQ(
            nullptr,
            experimental::CreateSoftSkinnedActor(
                _scene, params, experimentalParams, test::ExpectNotOK{}));
        EXPECT_EQ(numActorsBefore, _scene->GetNumActors());
      };

  expectRejected(MakeParams({"soft/name"}));
  expectRejected(MakeParams({"soft\\name"}));

  std::string const softNameWithNull{"soft\0name", 9};
  expectRejected(MakeParams({std::string_view{softNameWithNull.data(), softNameWithNull.size()}}));

  expectRejected(MakeParams({"dup", "dup"}));
  expectRejected(MakeParams({"bone"}));
  expectRejected(MakeParams({"link_0"}, ""));

  auto slashLink = MakeParams({"soft"});
  slashLink.softParams[0].link = "bone/child";
  expectRejected(slashLink);

  auto backslashLink = MakeParams({"soft"});
  backslashLink.softParams[0].link = "bone\\child";
  expectRejected(backslashLink);

  std::string const linkWithNull{"bone\0child", 10};
  auto nullLink = MakeParams({"soft"});
  nullLink.softParams[0].link =
      DynamicString(std::string_view{linkWithNull.data(), linkWithNull.size()});
  expectRejected(nullLink);

  auto unknownLink = MakeParams({"soft"});
  unknownLink.softParams[0].link = "missing";
  expectRejected(unknownLink);

  // Energy modes: no unposed gravity, and at least one term. A term that is off ignores its mode.
  auto modeWhenOff = MakeParams({"soft"});
  modeWhenOff.softParams[0].hasGravity = false;
  modeWhenOff.softParams[0].hasStress = false;
  modeWhenOff.softParams[0].stressMode = EnergyPoseMode::Posed;
  modeWhenOff.softParams[0].gravityMode = EnergyPoseMode::Unposed;
  EXPECT_NE(nullptr, _scene->CreateSoftSkinnedActor(modeWhenOff, test::ExpectOK{}));

  auto unposedGravity = MakeParams({"soft"});
  unposedGravity.softParams[0].gravityMode = EnergyPoseMode::Unposed;
  expectRejected(unposedGravity);

  auto unconstrained = MakeParams({"soft"});
  unconstrained.softParams[0].shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  expectRejected(unconstrained);

  auto noTerm = MakeParams({"soft"});
  noTerm.softParams[0].hasGravity = false;
  noTerm.softParams[0].hasInertia = false;
  noTerm.softParams[0].hasStress = false;
  expectRejected(noTerm);

  experimental::ExperimentalSoftSkinnedActorParams softCollider;
  softCollider.softParams.resize(2);
  softCollider.softParams[1].colliderType = ColliderType::Sdf;
  expectRejected(MakeParams({"soft", "collider"}), softCollider);
}

// A nested soft actor whose shape has no skinning data and that has no link is rejected before any
// actor is created.
TEST_F(CreateSoftSkinnedActorNameTest, RejectsSoftWithoutSkinningOrLink) {
  auto params = MakeParams({"soft"});
  auto&& [coords, connectivity] = test::CreateMinimalTetMeshUnitCube();
  auto const shape = std::make_shared<TetrahedralMeshShape>(
      std::make_shared<TetrahedralMesh const>(coords, connectivity),
      nullptr,
      std::make_shared<ConstrainedNodesData const>(DynamicArray<int>{0}));
  params.softParams[0].shape =
      assert_cast<ContextImpl*>(_mochiContext)->RegisterShape(shape, test::ExpectOK{});
  int const numActorsBefore = _scene->GetNumActors();
  Error error;
  EXPECT_EQ(nullptr, _scene->CreateSoftSkinnedActor(params, error));
  EXPECT_STREQ(
      "A nested soft actor's shape must contain skinning data unless it has a link.",
      error.GetDescription());
  EXPECT_EQ(numActorsBefore, _scene->GetNumActors());
}

TEST_F(CreateSoftSkinnedActorNameTest, AcceptsLinksMatchingAutocorrectedLinkNames) {
  auto params = MakeParams({"soft"}, "");
  params.softParams[0].link = "link_0";

  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
}

// Stress defaults to unposed for a nested soft actor whose links are welded together by Hard
// joints: with a link, or skinned across welded links. Skinned across a joint with DoFs, it
// defaults to posed. Inertia and gravity default to posed.
TEST_F(CreateSoftSkinnedActorNameTest, ResolvesDefaultEnergyModes) {
  auto params = MakeParams({"linked", "welded", "jointed"});
  AppendLinks(params, {"tip", "weld"});
  params.skeletonParams.joints[1].type = ArticulatedJointType::Revolute;
  params.skeletonParams.joints[1].axis = {0_r, 0_r, 1_r};
  params.skeletonParams.joints[2].type = ArticulatedJointType::Hard;
  params.softParams[0].link = "tip";
  // Skinned half to bone @p bone and half to the next one
  auto const skinnedAcross = [&](int bone) {
    DynamicArray<int> indices;
    for (int node = 0; node < 8; ++node) {
      indices.push_back(bone);
      indices.push_back(bone + 1);
    }
    return CreateConstrainedCube(2, std::move(indices), DynamicArray<real>(16, 0.5_r));
  };
  params.softParams[1].shape = skinnedAcross(1);
  params.softParams[2].shape = skinnedAcross(0);
  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto& reg = GetRegistry();
  auto const softs = actor->GetNestedSoftActors(test::ExpectOK{});
  for (int i = 0; i < 3; ++i) {
    SCOPED_TRACE(testing::Message() << "soft " << i);
    entt::entity const e = GetEntity(softs[i]);
    auto const& posed = ecs::Get<CSkinnedEnergy const>(reg, e);
    EXPECT_EQ(i == 2, posed.stress);
    EXPECT_TRUE(posed.inertia);
    EXPECT_TRUE(posed.gravity);
    EXPECT_TRUE((ecs::HasAll<TagUseStress, TagUseInertia, TagUseGravity>(reg, e)));
  }
}

// A nested soft actor with a link does not contact it, the links its weld group meets, and their
// neighbours. One without a link is treated the same for each link that skins its constrained
// nodes: skinned to a link hard-welded to its parent, it does not contact that parent either.
TEST_F(CreateSoftSkinnedActorNameTest, DisablesDefaultContactWithItsLinks) {
  auto params = MakeParams({"linked", "skinned"});
  AppendLinks(params, {"tip", "end", "far"});
  params.skeletonParams.joints[3].type = ArticulatedJointType::Hard;
  params.softParams[0].link = "tip";
  DynamicArray<int> indices(8, 0);
  indices[0] = 3;
  params.softParams[1].shape =
      CreateConstrainedCube(1, std::move(indices), DynamicArray<real>(8, 1_r));
  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  // Links bone, tip, end and far, where far is welded to end
  std::array<std::array<bool, 4>, 2> constexpr expected = {
      {{false, false, false, true}, {true, false, false, false}}};
  auto const* sceneImpl = assert_cast<SceneImpl const*>(_scene);
  auto const links = actor->GetNestedLinkActors(test::ExpectOK{});
  auto const softs = actor->GetNestedSoftActors(test::ExpectOK{});
  for (int soft = 0; soft < 2; ++soft) {
    for (int link = 0; link < 4; ++link) {
      SCOPED_TRACE(testing::Message() << "soft " << soft << ", link " << link);
      EXPECT_EQ(
          expected[soft][link],
          sceneImpl->IsActorContactEnabled(softs[soft], links[link], test::ExpectOK{}));
    }
  }
}

TEST_F(CreateSoftSkinnedActorNameTest, NestedSoftWorldBoundsFollowTheRoot) {
  auto params = MakeParams({"soft"});
  params.skeletonParams.worldFromRoot = TransformRT(Quaternion{}, Real3{0.5_r, 0_r, 1.25_r});
  params.softParams[0].link = "bone";
  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  Actor const* soft = _scene->GetActor(actor->GetNestedSoftActors(test::ExpectOK{})[0]);
  auto const coordinates = test::CreateMinimalTetMeshUnitCube().first;
  for (int step = 0; step < 2; ++step) {
    Aabb const world = soft->GetAabbWorld(test::ExpectOK{});
    for (Real3 const& node : coordinates) {
      Real3 const p = actor->GetRootTransform().TransformPoint(node);
      for (int axis = 0; axis < 3; ++axis) {
        EXPECT_GE(p[axis], world.GetMin()[axis] - 0.01_r);
        EXPECT_LE(p[axis], world.GetMax()[axis] + 0.01_r);
      }
    }
    _scene->Step(0.01_r);
  }
}

TEST_F(CreateSoftSkinnedActorNameTest, RejectsContactSkinOnNestedSoftActor) {
  auto params = MakeParams({"soft"}, "");
  ModelData model = test::CreateUnitCubeContactSkinModel();
  model.constrainedNodes = DynamicArray<int>{0};
  params.softParams[0].shape = _mochiContext->CreateModelShape(model, test::ExpectOK{});
  params.softParams[0].useContactSkin = true;
  params.softParams[0].link = "link_0";
  Error error;
  EXPECT_EQ(nullptr, _scene->CreateSoftSkinnedActor(params, error));
  EXPECT_STREQ("useContactSkin is not supported for nested soft actors.", error.GetDescription());
}

TEST_F(CreateSoftSkinnedActorNameTest, PreservesContactSkinWhenCloningAttachedSoftShape) {
  auto params = MakeParams({"soft"}, "");
  ModelData model = test::CreateUnitCubeContactSkinModel();
  model.constrainedNodes = DynamicArray<int>{0};
  MeshData const expectedContactSkin = *model.contactSkinMesh;

  params.softParams[0].shape = _mochiContext->CreateModelShape(model, test::ExpectOK{});
  params.softParams[0].link = "link_0";
  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto const& softActors = actor->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(size_t{1}, softActors.size());
  auto& registry = GetRegistry();
  auto const entity = GetEntity(softActors[0]);
  auto const& shape = registry.get<CShape const>(entity).shape;
  auto const tetShape = std::dynamic_pointer_cast<TetrahedralMeshShape const>(shape);
  ASSERT_NE(nullptr, tetShape);
  ModelData const clonedModel = tetShape->GetModelData(test::ExpectOK{});
  ASSERT_TRUE(clonedModel.contactSkinMesh.has_value());
  EXPECT_EQ(expectedContactSkin, *clonedModel.contactSkinMesh);

  Actor const* const softActor = _scene->GetActor(softActors[0]);
  ASSERT_NE(nullptr, softActor);
  EXPECT_EQ(expectedContactSkin.GetNumNodes(), softActor->GetContactSkinMesh().GetNumNodes());
  EXPECT_TRUE(softActor->IsQuerySupported(QueryType::ContactSkinNodePositions));
}

TEST_F(CreateSoftSkinnedActorNameTest, NestedSoftActorsDoNotGetNodeVelocities) {
  Actor const* actor = _scene->CreateSoftSkinnedActor(MakeParams({"soft"}), test::ExpectOK{});
  ASSERT_NE(nullptr, actor);
  Actor const* const soft = _scene->GetActor(actor->GetNestedSoftActors(test::ExpectOK{})[0]);
  ASSERT_NE(nullptr, soft);

  EXPECT_TRUE(soft->GetNodeVelocitiesLocal(test::ExpectNotOK{}).empty());
}

TEST_F(CreateSoftSkinnedActorNameTest, AssignsCollisionFreeEmptyNestedSoftLocalNames) {
  auto params = MakeParams({"named", "", "", "soft_2"}, "soft_0");

  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto const& softActors = actor->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(size_t{4}, softActors.size());
  for (auto const soft : softActors) {
    ASSERT_EQ(actor->GetHandle(), _scene->GetActor(soft)->GetArticulatedActor(test::ExpectOK{}));
  }
  EXPECT_STREQ("Skel/named", _scene->GetActor(softActors[0])->GetName());
  EXPECT_STREQ("Skel/soft_1", _scene->GetActor(softActors[1])->GetName());
  EXPECT_STREQ("Skel/soft_3", _scene->GetActor(softActors[2])->GetName());
  EXPECT_STREQ("Skel/soft_2", _scene->GetActor(softActors[3])->GetName());
}

TEST_F(CreateSoftSkinnedActorNameTest, UsesFallbackParentNameForUnnamedNestedSoftActors) {
  auto params = MakeParams({""}, "bone", "");

  Actor const* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  ASSERT_NE(nullptr, actor);

  auto const& softActors = actor->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(size_t{1}, softActors.size());
  for (auto const soft : softActors) {
    ASSERT_EQ(actor->GetHandle(), _scene->GetActor(soft)->GetArticulatedActor(test::ExpectOK{}));
  }
  EXPECT_STREQ("unnamed_articulation/soft_0", _scene->GetActor(softActors[0])->GetName());
}

// Deformable node constraints model neither nested soft actor nodes, which are posed by skinning,
// nor ROM actor DoFs, which are reduced coordinates. Position constraints support nested soft
// actors (see ConstraintDeformableNodePositionNested), but coupling constraints don't.
TEST_F(CreateSoftSkinnedActorNameTest, DeformableNodeConstraintsRejectNestedSoftAndRomActors) {
  Actor* parent = _scene->CreateSoftSkinnedActor(MakeParams({"soft"}), test::ExpectOK{});
  ActorHandle const link = parent->GetNestedLinkActors(test::ExpectOK{})[0];
  SoftActorParams standaloneParams;
  standaloneParams.shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  ActorHandle const standalone =
      _scene->CreateSoftActor(standaloneParams, test::ExpectOK{})->GetHandle();

  ActorHandle const nested = parent->GetNestedSoftActors(test::ExpectOK{})[0];
  DynamicArray<ActorHandle> rejected;
  if constexpr (MOCHI_ENABLE_ROM_ACTORS) {
    // A ROM actor, and a ROM/FOM switching one in its full-order phase, which ends at step 3.
    experimental::ExperimentalSoftActorParams experimentalParams;
    experimentalParams.rom = experimental::RomParams{.source = "polynomial_crom_order_1"};
    auto const createRomActor = [&] {
      return experimental::CreateSoftActor(
                 _scene, standaloneParams, experimentalParams, test::ExpectOK{})
          ->GetHandle();
    };

    rejected.push_back(createRomActor());
    experimentalParams.rom->romFomSwitching = experimental::RomFomSwitchingTestOnlyParams{
        .romToFomSwappingStep = 1, .fomToRomSwappingStep = 3};
    rejected.push_back(createRomActor());
    _scene->Step(0.01);
    ASSERT_FALSE(GetRegistry().all_of<TagRomActor>(GetEntity(rejected.back())));
  }

  // Each constraint is valid on the standalone soft actor and fails on the rejected ones.
  auto const expectRejects = [&](auto const& create) {
    int const numConstraints = _scene->GetNumConstraints();
    for (ActorHandle const actor : rejected) {
      EXPECT_EQ(nullptr, create(actor, test::ExpectNotOK{}));
    }
    EXPECT_EQ(numConstraints, _scene->GetNumConstraints());
    EXPECT_NE(nullptr, create(standalone, test::ExpectOK{}));
  };
  expectRejects([&](ActorHandle actor, Error& error) {
    return _scene->CreateDeformableNodePositionConstraint({.nodeIndex = 1, .actor = actor}, error);
  });

  EXPECT_NE(
      nullptr,
      _scene->CreateDeformableNodePositionConstraint(
          {.nodeIndex = 1, .actor = nested}, test::ExpectOK{}));
  rejected.push_back(nested);
  expectRejects([&](ActorHandle actor, Error& error) {
    return _scene->CreateDeformableNodeToDeformableNodeConstraint(
        {.nodeIndexA = 1, .nodeIndexB = 2, .actorA = actor, .actorB = standalone}, error);
  });
  expectRejects([&](ActorHandle actor, Error& error) {
    return _scene->CreateDeformableNodeToDeformableNodeConstraint(
        {.nodeIndexA = 1, .nodeIndexB = 2, .actorA = standalone, .actorB = actor}, error);
  });
  expectRejects([&](ActorHandle actor, Error& error) {
    return _scene->CreateDeformableNodeToRigidConstraint(
        {.deformableNodeIndex = 1, .rigidActor = link, .deformableActor = actor}, error);
  });
}

// An articulated actor far from the origin, whose root link frame differs from its local frame.
// Skins are defined in the local frame. The root link is offset by less than half a float spacing
// of the root position, which a float world pose of the link would lose.
class SkinReferenceFrameTest : public test::MochiSceneTestBase {
 protected:
  static inline TransformRT const kWorldFromRoot{
      Quaternion::FromRotationVector(Real3{0.2_r, -0.4_r, 0.3_r}),
      Real3{5000.3_r, -6000.7_r, 4500.1_r}};

  static constexpr int kAttachedNode = 1;

  // Unit cube skinned to the root link, with a constrained node for nested soft actors.
  ShapeHandle CreateSkinShape() {
    auto&& [coords, connectivity] = test::CreateMinimalTetMeshUnitCube();
    auto mesh = std::make_shared<TetrahedralMesh const>(coords, connectivity);
    SkinningData skinning;
    skinning.weightsPerNode = 1;
    skinning.indices.resize(mesh->GetNumNodes(), 0);
    skinning.weights.resize(mesh->GetNumNodes(), 1_r);
    auto shape = std::make_shared<TetrahedralMeshShape>(
        mesh,
        std::make_shared<SkinningData const>(std::move(skinning)),
        std::make_shared<ConstrainedNodesData const>(DynamicArray<int>{kAttachedNode}));
    return assert_cast<ContextImpl*>(_mochiContext)->RegisterShape(shape, test::ExpectOK{});
  }

  ArticulatedActorParams MakeSkeletonParams() {
    ArticulatedActorParams params;
    params.worldFromRoot = kWorldFromRoot;
    params.joints = {
        {.name = "root",
         .type = ArticulatedJointType::Free,
         .parentLinkFromJoint = TransformRT{
             Quaternion::FromRotationVector(Real3{0_r, 0_r, 0.5_r}),
             Real3{1e-4_r, -1.5e-4_r, 0.5e-4_r}}}};
    params.links = {
        {.name = "root",
         .parentLink = -1,
         .shape = test::CreateUnitCubeTetMeshShape(_mochiContext),
         .colliderType = ColliderType::None}};
    return params;
  }

  // Expects the skin of entity e to be at its rest coordinates in the articulated root frame.
  void ExpectSkinAtRestInRootFrame(entt::entity e) {
    auto const& reg = GetRegistry();
    auto const rest = Unflatten<Real3 const>(
        MakeConstSpan(reg.get<CArticulatedSkinningData const>(e).restCoords));
    auto const displacements = Unflatten<Real3 const>(MakeConstSpan(
        reg.get<CDisplacementSlice<real, TimeStep::Current, DisplacementLayer::Skinned> const>(e)
            .value));
    TransformRT const rootFromLocal = ToTransformRT(InvertAndCompose(
        ToPreciseTransformRT(kWorldFromRoot),
        reg.get<CRootTransform const>(e).GetPreciseWorldFromLocal()));
    for (int node = 0; node < isize(rest); ++node) {
      EXPECT_NEAR_TOL(
          rootFromLocal.TransformPoint(rest[node] + displacements[node]), rest[node], 1e-5_r);
    }
  }
};

TEST_F(SkinReferenceFrameTest, ArticulatedSkinIsDefinedInRootFrame) {
  ArticulatedActorParams params = MakeSkeletonParams();
  params.skin.emplace();
  params.skin->shape = CreateSkinShape();
  Actor* actor = _scene->CreateArticulatedActor(params, test::ExpectOK{});
  ExpectSkinAtRestInRootFrame(GetEntity(actor));
}

TEST_F(SkinReferenceFrameTest, NestedAttachmentsStayInTheMovingFrameAcrossRestore) {
  SoftSkinnedActorParams params;
  params.skeletonParams = MakeSkeletonParams();
  params.softParams.push_back().shape = CreateSkinShape();
  Actor* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  Actor* soft = _scene->GetActor(actor->GetNestedSoftActors(test::ExpectOK{})[0]);
  auto const e = GetEntity(soft);
  EXPECT_FALSE(ecs::Has<CDofPositionsBC>(GetRegistry(), e));
  EXPECT_TRUE(soft->GetBoundaryConditionDofIndices().empty());
  EXPECT_TRUE(soft->GetBoundaryConditionDofValuesWorld().empty());

  auto& bc = ecs::Get<CDirichletBC<real>>(GetRegistry(), e);
  constexpr int kFirstDof = kSpaceDim3 * kAttachedNode;
  std::array const dofs{kFirstDof, kFirstDof + 1, kFirstDof + 2};
  EXPECT_SPAN_EQ(dofs, bc.dofIndices);
  EXPECT_SPAN_EQ(dofs, bc.poseIndices);
  EXPECT_SPAN_EQ(Real3{}, bc.poseValues);
  EXPECT_FALSE(bc.colValueIndices.empty());
  StateHandle const state = _scene->CaptureState(test::ExpectOK{});

  // The factory starts at zero. Inject a nonzero local target into the initialized attachment
  // to check that neither restore nor pre-step replaces it with a world-space pin.
  Real3 const target{0.001_r, -0.002_r, 0.003_r};
  bc.poseValues.assign(target.begin(), target.end());
  _scene->RestoreState(state, true, test::ExpectOK{});
  soft->ClearBoundaryConditions();
  actor->SetArticulatedPoseFromJoints(
      std::array{0.1_r, 0.2_r, 0_r, 0_r, 0_r, 0.3_r}, test::ExpectOK{});
  soft->RegisterQuery(QueryType::NodePositions, test::ExpectOK{});
  _scene->Step(0.01_r);
  Real3 displacement;
  soft->GetDofValues(dofs, displacement, test::ExpectOK{});
  EXPECT_EQ(target, displacement);

  auto& draw = _scene->GetDebugDraw();
  draw.Enable(true);
  draw.EnableFeature(draw.FindFeature("Actor Node BCs"), true);
  auto const data = draw.GatherData();
  ASSERT_FALSE(data.lineVertices.positions.empty());
  auto const positions = Unflatten<Real3 const>(soft->GetNodePositionsLocal(test::ExpectOK{}));
  ASSERT_GT(isize(positions), kAttachedNode);
  Real3 const expected = soft->GetRootTransform().TransformPoint(positions[kAttachedNode]);
  // The actor is about 1e4 m from the origin, which sets the rounding of world positions.
  real constexpr kTol = 1e4_r * std::numeric_limits<real>::epsilon();
  EXPECT_NEAR_TOL(expected, CalcAabb(data.lineVertices.positions).GetCenter(), kTol);
}

TEST_F(SkinReferenceFrameTest, NestedSoftSkinIsDefinedInRootFrame) {
  SoftSkinnedActorParams params;
  params.skeletonParams = MakeSkeletonParams();
  NestedSoftActorParams soft;
  soft.shape = CreateSkinShape();
  params.softParams.push_back(soft);
  auto& draw = _scene->GetDebugDraw();
  draw.Enable(true);
  draw.EnableFeature(draw.FindFeature("Actor Mesh (freeze root)"), true);
  Actor* actor = _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  auto const e = GetEntity(actor->GetNestedSoftActors(test::ExpectOK{})[0]);
  ExpectSkinAtRestInRootFrame(e);

  // The root is in place when the actor is created, where debug drawing freezes it.
  _scene->UpdateQueries(test::ExpectOK{});
  auto const data = draw.GatherData();
  ASSERT_FALSE(data.lineVertices.positions.empty());
  auto const rest = Unflatten<Real3 const>(
      MakeConstSpan(ecs::Get<CArticulatedSkinningData const>(GetRegistry(), e).restCoords));
  EXPECT_NEAR_TOL(
      kWorldFromRoot.TransformPoint(CalcAabb(rest).GetCenter()),
      CalcAabb(data.lineVertices.positions).GetCenter(),
      2e-3_r);
}
