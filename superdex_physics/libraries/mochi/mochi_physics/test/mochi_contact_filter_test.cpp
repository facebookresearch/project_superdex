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

#include "mochi_articulated_test_scenes.h"
#include "mochi_physics_test_fixture.h"

#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_physics/src/mochi_contact.h>
#include <mochi_physics/src/mochi_contact_filter.h>
#include <mochi_physics/src/mochi_island.h>

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace mochi;

class MochiContactFilter : public test::MochiSceneTestBase {
 public:
  Actor* CreateActor(std::string_view layer) {
    auto* mochiContext = _scene->GetContext();
    auto meshData = test::CreateMinimalTetMeshUnitCube();
    ShapeHandle shape = mochiContext->CreateTetMeshShape(
        Flatten(MakeConstSpan(meshData.first)),
        Flatten(MakeConstSpan(meshData.second)),
        test::ExpectOK{});

    RigidActorParams params;
    params.colliderType = ColliderType::Sphere;
    params.layer = layer;
    params.isStatic = false;
    params.shape = shape;

    return _scene->CreateRigidActor(params, test::ExpectOK{});
  }

  [[nodiscard]] Actor* CreateContactFilterArticulatedActor(std::initializer_list<int> parentLinks) {
    auto* mochiContext = _scene->GetContext();
    auto meshData = test::CreateMinimalTetMeshUnitCube();
    ShapeHandle shape = mochiContext->CreateTetMeshShape(
        Flatten(MakeConstSpan(meshData.first)),
        Flatten(MakeConstSpan(meshData.second)),
        test::ExpectOK{});

    ArticulatedActorParams params;
    params.joints.reserve(parentLinks.size());
    params.links.reserve(parentLinks.size());
    for (int parentLink : parentLinks) {
      ArticulatedJointParams joint;
      joint.type = parentLink < 0 ? ArticulatedJointType::Free : ArticulatedJointType::Spherical;
      params.joints.push_back(joint);

      ArticulatedLinkParams link;
      link.parentLink = parentLink;
      link.shape = shape;
      link.colliderType = ColliderType::Box;
      params.links.push_back(link);
    }

    return _scene->CreateArticulatedActor(params, test::ExpectOK{});
  }

  [[nodiscard]] Actor* CreateContactFilterSoftSkinnedActor() {
    SoftSkinnedActorParams params;
    params.skeletonParams.joints = {{.type = ArticulatedJointType::Free}};
    params.skeletonParams.links = {
        {.parentLink = -1,
         .shape = test::CreateUnitCubeTetMeshShape(_mochiContext),
         .colliderType = ColliderType::Box}};

    SoftActorParams softParams;
    softParams.shape = test::CreateUnitCubeTetSoftShape(_mochiContext);
    softParams.hasGravity = false;
    params.softParams.push_back(softParams);

    return _scene->CreateSoftSkinnedActor(params, test::ExpectOK{});
  }
};

TEST_F(MochiContactFilter, GetContactLayerId) {
  // Test internals using the ECS registry
  auto& reg = test::GetRegistry(_scene);
  auto& table = reg.ctx<CContactFilterTable>();
  EXPECT_EQ(0, table.layerNameToId.size());

  // Empty string
  EXPECT_EQ(ContactLayerId::None, GetContactLayerId(table, ""));
  EXPECT_EQ(ContactLayerId::None, GetOrAddContactLayerId(table, ""));
  EXPECT_EQ(0, table.layerNameToId.size());

  // Non-empty string
  EXPECT_EQ(ContactLayerId::None, GetContactLayerId(table, "fred"));
  auto fred = GetOrAddContactLayerId(table, "fred");
  EXPECT_NE(ContactLayerId::None, fred);
  EXPECT_EQ(fred, GetContactLayerId(table, "fred"));
  EXPECT_EQ(1, table.layerNameToId.size());

  // Again
  EXPECT_EQ(ContactLayerId::None, GetContactLayerId(table, "george"));
  auto george = GetOrAddContactLayerId(table, "george");
  EXPECT_NE(ContactLayerId::None, george);
  EXPECT_NE(fred, george);
  EXPECT_EQ(fred, GetContactLayerId(table, "fred"));
  EXPECT_EQ(george, GetContactLayerId(table, "george"));
  EXPECT_EQ(2, table.layerNameToId.size());
}

TEST_F(MochiContactFilter, LayerVsLayer) {
  // Contact must be enabled between all layers by default.
  EXPECT_TRUE(_scene->IsLayerContactEnabled("LayerA", "LayerA"));
  EXPECT_TRUE(_scene->IsLayerContactEnabled("LayerA", "LayerB"));
  EXPECT_TRUE(_scene->IsLayerContactEnabled("LayerB", "LayerA"));
  EXPECT_TRUE(_scene->IsLayerContactEnabled("LayerA", ""));
  EXPECT_TRUE(_scene->IsLayerContactEnabled("", "LayerB"));
  EXPECT_TRUE(_scene->IsLayerContactEnabled("", ""));

  // Set and check various combinations
  for (int enableAA = 0; enableAA < 2; ++enableAA) {
    for (int enableAB = 0; enableAB < 2; ++enableAB) {
      for (int enableBA = 0; enableBA < 2; ++enableBA) {
        _scene->EnableLayerContactAsymmetric("LayerA", "LayerA", enableAA, test::ExpectOK{});
        EXPECT_EQ(enableAA, _scene->IsLayerContactEnabled("LayerA", "LayerA"));
        _scene->EnableLayerContactAsymmetric("LayerA", "LayerB", enableAB, test::ExpectOK{});
        EXPECT_EQ(enableAB, _scene->IsLayerContactEnabled("LayerA", "LayerB"));
        _scene->EnableLayerContactAsymmetric("LayerB", "LayerA", enableBA, test::ExpectOK{});
        EXPECT_EQ(enableBA, _scene->IsLayerContactEnabled("LayerB", "LayerA"));
      }
    }
  }

  // Try to set an empty string
  _scene->EnableLayerContactAsymmetric("LayerA", "LayerB", true, test::ExpectOK{});
  EXPECT_TRUE(_scene->IsLayerContactEnabled("LayerA", "LayerB"));
  _scene->EnableLayerContactAsymmetric("LayerA", "", false, test::ExpectNotOK{});
  _scene->EnableLayerContactAsymmetric("", "LayerB", false, test::ExpectNotOK{});
  EXPECT_TRUE(_scene->IsLayerContactEnabled("LayerA", "LayerB")); // no change
}

TEST_F(MochiContactFilter, EnumerateContactLayerNames) {
  // No names in the table
  std::vector<std::string> names;
  _scene->EnumerateContactLayerNames([&](auto name) { names.emplace_back(name); });
  EXPECT_EQ(0, names.size());

  // EnableLayerContactAsymmetric adds names (only once each)
  _scene->EnableLayerContactAsymmetric("A", "B", false, test::ExpectOK{});
  _scene->EnableLayerContactAsymmetric("A", "B", true, test::ExpectOK{});
  _scene->EnumerateContactLayerNames([&](auto name) { names.emplace_back(name); });
  std::ranges::sort(names);
  EXPECT_EQ(2, names.size());
  EXPECT_EQ("A", names[0]);
  EXPECT_EQ("B", names[1]);

  // Actors also put names into the list (only once each)
  auto* actorA = CreateActor("A");
  auto* actorA2 = CreateActor("A");
  auto* actorB = CreateActor("B");
  auto* actorC = CreateActor("C");
  MOCHI_DEFER(_scene->DestroyActor(actorA));
  MOCHI_DEFER(_scene->DestroyActor(actorA2));
  MOCHI_DEFER(_scene->DestroyActor(actorB));
  MOCHI_DEFER(_scene->DestroyActor(actorC));

  // A link without a shape has no contact layer, so setting one is ignored and adds no name
  ArticulatedActorParams articulatedParams;
  articulatedParams.joints.push_back({.type = ArticulatedJointType::Free});
  articulatedParams.links.push_back({.parentLink = -1});
  auto* articulated = _scene->CreateArticulatedActor(articulatedParams, test::ExpectOK{});
  MOCHI_DEFER(_scene->DestroyActor(articulated));
  auto* shapelessLink = _scene->GetActor(articulated->GetNestedLinkActors(test::ExpectOK{})[0]);
  shapelessLink->SetContactLayer("D");
  EXPECT_EQ("", shapelessLink->GetContactLayer());

  names.clear();
  _scene->EnumerateContactLayerNames([&](auto name) { names.emplace_back(name); });
  std::ranges::sort(names);
  EXPECT_EQ(3, names.size());
  EXPECT_EQ("A", names[0]);
  EXPECT_EQ("B", names[1]);
  EXPECT_EQ("C", names[2]);
}

TEST_F(MochiContactFilter, IsContactEnabledCombinesLayerAndActorFilters) {
  ActorHandle const actorA = CreateActor("LayerA")->GetHandle();
  ActorHandle const actorB = CreateActor("LayerB")->GetHandle();
  for (bool const layerEnabled : {true, false}) {
    for (bool const actorEnabled : {true, false}) {
      _scene->EnableLayerContactAsymmetric("LayerA", "LayerB", layerEnabled, test::ExpectOK{});
      _scene->EnableActorContactAsymmetric(
          actorA, actorB, actorEnabled, IncludeNestedActors::No, test::ExpectOK{});
      EXPECT_EQ(
          layerEnabled && actorEnabled, _scene->IsContactEnabled(actorA, actorB, test::ExpectOK{}));
      // Order matters
      EXPECT_TRUE(_scene->IsContactEnabled(actorB, actorA, test::ExpectOK{}));
    }
  }

  // Adjacent links are disabled by default. A link without a shape has no contact layer and is
  // filtered by actor only.
  Actor* articulated = CreateContactFilterArticulatedActor({-1, 0});
  auto const links = articulated->GetNestedLinkActors(test::ExpectOK{});
  EXPECT_FALSE(_scene->IsContactEnabled(links[0], links[1], test::ExpectOK{}));
  EXPECT_TRUE(_scene->IsContactEnabled(links[0], actorA, test::ExpectOK{}));
  ArticulatedActorParams shapelessParams;
  shapelessParams.joints.push_back({.type = ArticulatedJointType::Free});
  shapelessParams.links.push_back({.parentLink = -1});
  ActorHandle const shapelessLink =
      _scene->CreateArticulatedActor(shapelessParams, test::ExpectOK{})
          ->GetNestedLinkActors(test::ExpectOK{})[0];
  EXPECT_TRUE(_scene->IsContactEnabled(shapelessLink, actorA, test::ExpectOK{}));
  _scene->EnableActorContactAsymmetric(
      shapelessLink, actorA, /*enable*/ false, IncludeNestedActors::No, test::ExpectOK{});
  EXPECT_FALSE(_scene->IsContactEnabled(shapelessLink, actorA, test::ExpectOK{}));

  // Invalid handles
  EXPECT_FALSE(_scene->IsContactEnabled(actorA, ActorHandle{}, test::ExpectNotOK{}));
  EXPECT_FALSE(_scene->IsContactEnabled(ActorHandle{}, actorA, test::ExpectNotOK{}));
}

TEST_F(MochiContactFilter, ActorVsActor) {
  auto* sceneImpl = assert_cast<SceneImpl*>(_scene);

  // Create some actors
  auto actorA = CreateActor("SomeLayer")->GetHandle();
  auto actorB = CreateActor("SomeLayer")->GetHandle();
  // E lies past C along the sweep, so creating it before C makes an unsorted sweep miss B-C.
  auto actorE = CreateActor("SomeLayer")->GetHandle();
  auto actorC = CreateActor("SomeLayer")->GetHandle();
  auto actorD = CreateActor("SomeLayer")->GetHandle();
  auto actorF = CreateActor("SomeLayer")->GetHandle();
  auto actorG = CreateActor("SomeLayer")->GetHandle();
  auto actorH = CreateActor("SomeLayer")->GetHandle();

  // Force them into one island
  _scene->SetForceSingleIsland(true);
  island::PreStep(GetRegistry(), /*updateSleepState*/ true);

  // Contact enabled by default
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorA, test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorC, test::ExpectOK{}));

  // Disable A-vs-A contact
  _scene->EnableActorContactAsymmetric(
      actorA, actorA, /*enable*/ false, IncludeNestedActors::No, test::ExpectOK{});
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorA, actorA, test::ExpectOK{}));

  // Disable A-vs-B contact
  _scene->EnableActorContactAsymmetric(
      actorA, actorB, /*enable*/ false, IncludeNestedActors::No, test::ExpectOK{});
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{})); // unchanged

  // Disable B-vs-A contact
  _scene->EnableActorContactAsymmetric(
      actorB, actorA, /*enable*/ false, IncludeNestedActors::No, test::ExpectOK{});
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{}));

  // Test symmetric overload
  _scene->EnableActorContactSymmetric(
      actorA, actorB, /*enable*/ true, IncludeNestedActors::No, test::ExpectOK{});
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{}));
  _scene->EnableActorContactSymmetric(
      actorA, actorB, /*enable*/ false, IncludeNestedActors::No, test::ExpectOK{});

  // Disable A-vs-C contact
  _scene->EnableActorContactAsymmetric(
      actorA, actorC, /*enable*/ false, IncludeNestedActors::No, test::ExpectOK{});
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorA, actorC, test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorC, actorA, test::ExpectOK{})); // unchanged

  // Revert override for A-vs-B contact
  _scene->EnableActorContactAsymmetric(
      actorA, actorB, /*enable*/ true, IncludeNestedActors::No, test::ExpectOK{});
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{})); // unchanged

  // Verify IsActorContactEnabled() is not affected by layers
  _scene->EnableLayerContactAsymmetric("SomeLayer", "SomeLayer", false, test::ExpectOK{});
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{})); // unchanged
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{})); // unchanged
  _scene->EnableLayerContactAsymmetric("SomeLayer", "SomeLayer", true, test::ExpectOK{});
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{})); // unchanged
  EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{})); // unchanged

  // The broadphase pairs actors whose step bounds overlap, subject to the filters above. The second
  // pass swaps x and z. The box centers vary most along x in the literals, so the sweep runs along
  // x in the first pass and along z in the second. In the literals, A, B and D tie in lower x, C
  // touches A and B, D overlaps A, B and C in x but not in y, and E is past the others in x. A,
  // thin in z in the literals, is thin in x in the second pass, so a stop test left on x would miss
  // C-A. F has a NaN lower bound, H a NaN upper bound and G infinite bounds; G comes first, so the
  // axis choice starts from a non-finite center.
  auto& reg = GetRegistry();
  auto entities = [&](auto... actors) { return std::multiset<entt::entity>{GetEntity(actors)...}; };
  auto syncColliders = [&](ActorHandle actor) {
    auto const& colliders =
        reg.get<CConservativePotentialColliders</*kIsSync*/ true> const>(GetEntity(actor));
    return std::multiset<entt::entity>(colliders.begin(), colliders.end());
  };
  real const nan = std::numeric_limits<real>::quiet_NaN();
  for (bool const swapXZ : {false, true}) {
    DynamicArray<Aabb> bounds;
    auto setBounds = [&](ActorHandle actor, Real3 const& min, Real3 const& max) {
      auto const map = [&](Real3 const& v) { return swapXZ ? Real3{v[2], v[1], v[0]} : v; };
      bounds.emplace_back(map(min), map(max));
      reg.get<CConservativeStepBounds>(GetEntity(actor)).worldAabb = bounds.back();
    };
    setBounds(actorG, -kInf3, kInf3);
    setBounds(actorA, {0_r, 0_r, 0_r}, {1_r, 1_r, 0.5_r});
    setBounds(actorB, {0_r, 0_r, 0_r}, {1_r, 1_r, 1_r});
    setBounds(actorC, {1_r, 0_r, 0_r}, {2_r, 1_r, 1_r});
    setBounds(actorD, {0_r, 2_r, 0_r}, {2_r, 3_r, 1_r});
    setBounds(actorE, {3_r, 0_r, 0_r}, {4_r, 1_r, 1_r});
    setBounds(actorF, {nan, 0_r, 0_r}, {1_r, 1_r, 1_r});
    setBounds(actorH, {0_r, 0_r, 0_r}, {nan, 1_r, 1_r});
    EXPECT_EQ(swapXZ ? 2u : 0u, contact::SelectSweepAxis(bounds));
    contact::UpdateConservativePotentialColliders(reg);
    EXPECT_EQ(entities(actorB, actorG), syncColliders(actorA));
    EXPECT_EQ(entities(actorC, actorG), syncColliders(actorB));
    EXPECT_EQ(entities(actorA, actorB, actorG), syncColliders(actorC));
    EXPECT_EQ(entities(actorG), syncColliders(actorD));
    EXPECT_EQ(entities(actorG), syncColliders(actorE));
    EXPECT_EQ(entities(), syncColliders(actorF));
    EXPECT_EQ(entities(), syncColliders(actorH));
    EXPECT_EQ(entities(actorA, actorB, actorC, actorD, actorE), syncColliders(actorG));
  }

  // Peak at the registry to ensure entries are removed from the table as actors are destroyed.
  auto const& table = reg.ctx<CContactFilterTable>();
  EXPECT_EQ(3, table.entitiesWithNoContact.size()); // AA, BA, AC
  _scene->DestroyActor(actorB);
  EXPECT_EQ(2, table.entitiesWithNoContact.size()); // AA, AC
  _scene->DestroyActor(actorC);
  EXPECT_EQ(1, table.entitiesWithNoContact.size()); // AA
  _scene->DestroyActor(actorA);
  EXPECT_EQ(0, table.entitiesWithNoContact.size()); // All gone
}

TEST_F(MochiContactFilter, ActorVsActor_InvalidIncludeNestedActorsErrorsWithoutMutation) {
  auto* sceneImpl = assert_cast<SceneImpl*>(_scene);

  auto actorA = CreateActor("SomeLayer")->GetHandle();
  auto actorB = CreateActor("SomeLayer")->GetHandle();

  _scene->EnableActorContactSymmetric(
      actorA, actorB, /*enable*/ false, IncludeNestedActors::Count, test::ExpectNotOK{});
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{}));

  _scene->EnableActorContactAsymmetric(
      actorA,
      actorB,
      /*enable*/ false,
      static_cast<IncludeNestedActors>(999),
      test::ExpectNotOK{});
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{}));
}

TEST_F(MochiContactFilter, ActorVsActor_IncludeNestedActorsAppliesResolvedCrossProduct) {
  auto* sceneImpl = assert_cast<SceneImpl*>(_scene);

  auto* parentA = CreateContactFilterArticulatedActor({-1, 0});
  auto* parentB = CreateContactFilterArticulatedActor({-1, 0, 1});

  auto const& linksA = parentA->GetNestedLinkActors(test::ExpectOK{});
  auto const& linksB = parentB->GetNestedLinkActors(test::ExpectOK{});
  ASSERT_EQ(2, isize(linksA));
  ASSERT_EQ(3, isize(linksB));

  std::vector<ActorHandle> handlesA = {parentA->GetHandle()};
  handlesA.insert(handlesA.end(), linksA.begin(), linksA.end());
  std::vector<ActorHandle> handlesB = {parentB->GetHandle()};
  handlesB.insert(handlesB.end(), linksB.begin(), linksB.end());

  _scene->SetForceSingleIsland(true);
  island::PreStep(GetRegistry(), /*updateSleepState*/ true);

  _scene->EnableActorContactSymmetric(
      parentA->GetHandle(),
      parentB->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::No,
      test::ExpectOK{});

  for (auto actorA : handlesA) {
    for (auto actorB : handlesB) {
      bool const isExactParentPair =
          actorA == parentA->GetHandle() && actorB == parentB->GetHandle();
      if (isExactParentPair) {
        EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
        EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{}));
      } else {
        EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
        EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{}));
      }
    }
  }

  _scene->EnableActorContactSymmetric(
      parentA->GetHandle(),
      parentB->GetHandle(),
      /*enable*/ true,
      IncludeNestedActors::No,
      test::ExpectOK{});
  _scene->EnableActorContactSymmetric(
      linksA[0], linksA[1], /*enable*/ true, IncludeNestedActors::No, test::ExpectOK{});
  _scene->EnableActorContactSymmetric(
      linksB[0], linksB[1], /*enable*/ true, IncludeNestedActors::No, test::ExpectOK{});
  _scene->EnableActorContactSymmetric(
      linksB[1], linksB[2], /*enable*/ true, IncludeNestedActors::No, test::ExpectOK{});

  _scene->EnableActorContactAsymmetric(
      parentA->GetHandle(),
      parentB->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::Yes,
      test::ExpectOK{});

  for (auto actorA : handlesA) {
    for (auto actorB : handlesB) {
      EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
      EXPECT_TRUE(sceneImpl->IsActorContactEnabled(actorB, actorA, test::ExpectOK{}));
    }
  }
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(linksA[0], linksA[1], test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(linksB[0], linksB[1], test::ExpectOK{}));
  EXPECT_TRUE(sceneImpl->IsActorContactEnabled(linksB[1], linksB[2], test::ExpectOK{}));

  _scene->EnableActorContactSymmetric(
      parentA->GetHandle(),
      parentA->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::Yes,
      test::ExpectOK{});

  for (auto actorA : handlesA) {
    for (auto actorB : handlesA) {
      EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
    }
  }
}

TEST_F(MochiContactFilter, ActorVsActor_IncludeNestedActorsIncludesNestedSoftActors) {
  auto* sceneImpl = assert_cast<SceneImpl*>(_scene);

  auto* parent = CreateContactFilterSoftSkinnedActor();
  auto const& links = parent->GetNestedLinkActors(test::ExpectOK{});
  auto const& softActors = parent->GetNestedSoftActors(test::ExpectOK{});
  ASSERT_EQ(1, isize(links));
  ASSERT_EQ(1, isize(softActors));

  _scene->SetForceSingleIsland(true);
  island::PreStep(GetRegistry(), /*updateSleepState*/ true);

  _scene->EnableActorContactSymmetric(
      parent->GetHandle(),
      parent->GetHandle(),
      /*enable*/ false,
      IncludeNestedActors::Yes,
      test::ExpectOK{});

  ActorHandle const handles[] = {parent->GetHandle(), links[0], softActors[0]};
  for (auto actorA : handles) {
    for (auto actorB : handles) {
      EXPECT_FALSE(sceneImpl->IsActorContactEnabled(actorA, actorB, test::ExpectOK{}));
    }
  }
}

// Expects contact between the skin of the articulated actor and each of its links to be disabled
// in both directions, and enabled after opting each link in.
static void ExpectSkinContactWithLinksIsOptIn(Scene* scene, Actor* articulated) {
  auto* sceneImpl = assert_cast<SceneImpl*>(scene);
  ActorHandle const skinned = articulated->GetHandle();
  auto const links = articulated->GetNestedLinkActors(test::ExpectOK{});
  auto expectContact = [&](bool enabled) {
    for (ActorHandle const link : links) {
      EXPECT_EQ(enabled, sceneImpl->IsActorContactEnabled(skinned, link, test::ExpectOK{}));
      EXPECT_EQ(enabled, sceneImpl->IsActorContactEnabled(link, skinned, test::ExpectOK{}));
    }
  };
  expectContact(/*enabled=*/false);
  for (ActorHandle const link : links) {
    scene->EnableActorContactSymmetric(
        skinned, link, /*enable=*/true, IncludeNestedActors::No, test::ExpectOK{});
  }
  expectContact(/*enabled=*/true);
}

TEST_F(MochiContactFilter, SkinContactWithLinksIsOptIn) {
  Actor* articulated = test::CreateThreeBoneSkinnedActor(
      _mochiContext, _scene, 0_r, 0_r, 0_r, ActorBoundaryElementType::P1Q1);
  ExpectSkinContactWithLinksIsOptIn(_scene, articulated);
}

TEST_F(MochiContactFilter, BlendedSkinContactWithLinksIsOptIn) {
  Actor* articulated = test::CreateThreeBoneSoftSkinnedActor(
      _mochiContext,
      _scene,
      test::ThreeBoneSoftSkinnedMode::BlendedFom,
      TransformRT{},
      0_r,
      0_r,
      0_r,
      ActorBoundaryElementType::P1Q1);
  ExpectSkinContactWithLinksIsOptIn(_scene, articulated);
}

// Contact is disabled by default between links with shape that reach each other, directly or
// through links entered through a hard joint or with no shape. Creation disables exactly these.
TEST_F(MochiContactFilter, DefaultNoContactLinkPairs) {
  auto* sceneImpl = assert_cast<SceneImpl*>(_scene);
  ShapeHandle const shape = test::CreateUnitCubeTetMeshShape(_mochiContext);
  Real3 const axis{0_r, 0_r, 1_r};
  auto shaped = [&](int parent) {
    return ArticulatedLinkParams{
        .parentLink = parent, .shape = shape, .colliderType = ColliderType::None};
  };
  auto shapeless = [](int parent) {
    return ArticulatedLinkParams{
        .parentLink = parent,
        .mass = 1_r,
        .centerOfMass = Real3{},
        .momentOfInertia = Real6{1_r, 0_r, 0_r, 1_r, 0_r, 1_r}};
  };
  auto expectPairs = [&](ArticulatedActorParams const& params,
                         DynamicArray<std::pair<int, int>> const& expected) {
    auto const links = _scene->CreateArticulatedActor(params, test::ExpectOK{})
                           ->GetNestedLinkActors(test::ExpectOK{});
    for (int a = 0; a < isize(links); ++a) {
      for (int b = a + 1; b < isize(links); ++b) {
        bool const enabled = std::ranges::find(expected, std::pair{a, b}) == expected.end();
        EXPECT_EQ(sceneImpl->IsActorContactEnabled(links[a], links[b], test::ExpectOK{}), enabled);
        EXPECT_EQ(sceneImpl->IsActorContactEnabled(links[b], links[a], test::ExpectOK{}), enabled);
      }
    }
  };

  // l0 - l1 - l2, with the hard joint on either side of l1, or none
  for (auto const [first, second] :
       {std::pair{ArticulatedJointType::Revolute, ArticulatedJointType::Hard},
        std::pair{ArticulatedJointType::Hard, ArticulatedJointType::Revolute}}) {
    ArticulatedActorParams params;
    params.joints = {
        {.type = ArticulatedJointType::Free},
        {.type = first, .axis = axis},
        {.type = second, .axis = axis}};
    params.links = {shaped(-1), shaped(0), shaped(1)};
    expectPairs(params, {std::pair{0, 1}, std::pair{0, 2}, std::pair{1, 2}});
  }
  ArticulatedActorParams params;
  params.joints = {
      {.type = ArticulatedJointType::Free},
      {.type = ArticulatedJointType::Revolute, .axis = axis},
      {.type = ArticulatedJointType::Revolute, .axis = axis}};
  params.links = {shaped(-1), shaped(0), shaped(1)};
  expectPairs(params, {std::pair{0, 1}, std::pair{1, 2}});

  // l1 has no shape
  params.links = {shaped(-1), shapeless(0), shaped(1)};
  expectPairs(params, {std::pair{0, 2}});

  // s (no shape) - a -Hard- d - e, and a cycle joint s - d. From a, d is reached first through s
  // and the cycle joint, which does not pass through d, and then through the hard joint.
  params.joints = {
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Revolute, .axis = axis},
      {.type = ArticulatedJointType::Hard},
      {.type = ArticulatedJointType::Revolute, .axis = axis}};
  params.links = {shapeless(-1), shaped(0), shaped(1), shaped(2)};
  params.cycles = {{.parentLink = 0, .childLink = 2}};
  expectPairs(params, {std::pair{1, 2}, std::pair{1, 3}, std::pair{2, 3}});
}
