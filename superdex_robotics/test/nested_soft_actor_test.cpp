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

/* Tests for nested soft actors on bot links. */

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/utils/mochi_model_utils.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <gtest/gtest.h>

#include <cmath>
#include <string>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

/* FR3 with a 4 cm cube pad, constrained at nodes 1, 2 and 3, on its last link. */
BotPrefab LoadFR3WithPad(std::filesystem::path const& dir) {
  auto const [coords, connectivity] = CreateMinimalTetMeshUnitCube(Real3{0.04_r, 0.04_r, 0.04_r});
  ModelData model;
  auto& mesh = model.mesh.emplace();
  mesh.nodesPerElement = 4;
  for (Real3 const& node : coords) {
    for (real const x : node) {
      mesh.coordinates.push_back(x);
    }
  }
  for (Int4 const& tet : connectivity) {
    for (int const node : tet) {
      mesh.connectivity.push_back(node);
    }
  }
  model.constrainedNodes = DynamicArray<int>{1, 2, 3};
  auto const padFile = (dir / "pad.mochi.h5").string();
  model_utils::SaveToFile(model, padFile, FileFormat::H5, ExpectOK{});

  BotPrefab bot = LoadBotPrefabFromFile(GetAssetPath("bots/arms/fr3/fr3.superdex_bot"), ExpectOK{});
  auto& pad = bot.nestedSoftActors.push_back();
  pad.name = "pad";
  pad.shapeFile = padFile;
  pad.shapeTranslation = {0_r, 0_r, 0.1_r};
  pad.link = bot.links.back().name;
  return bot;
}

class BotNestedSoftActorTest : public testing::Test {
 protected:
  void SetUp() override {
    _mochiContext = mochi::CreateContext(0);
    _botsCtx = CreateRoboticsContext();
    _scene = _mochiContext->CreateScene("BotNestedSoftActorTest");
  }

  BotPrefab LoadFR3WithPad() {
    return ::LoadFR3WithPad(_tempDir.Path());
  }

  void TearDown() override {
    DestroyRoboticsContext(_botsCtx);
    _mochiContext->DestroyScene(_scene);
    mochi::DestroyContext(_mochiContext);
  }

  Context* _mochiContext = nullptr;
  RoboticsContext* _botsCtx = nullptr;
  Scene* _scene = nullptr;
  TempDirCleanup _tempDir = CreateTempDirectory("bot_nested_soft_actor_test", ExpectOK{});
};

TEST_F(BotNestedSoftActorTest, CreatesTheNestedSoftActorsAsNestedSoftActorsOfTheBot) {
  BotPrefab prefab = LoadFR3WithPad();
  prefab.defaultPose = DynamicArray<real>(prefab.defaultPose.size(), 0_r);
  Bot* bot = CreateBot(_scene, prefab, _botsCtx, ExpectOK{});
  ASSERT_NE(bot, nullptr);

  auto const softActors = bot->GetArticulatedActor()->GetNestedSoftActors(ExpectOK{});
  ASSERT_EQ(1, isize(softActors));
  Actor* pad = _scene->GetActor(softActors[0]);
  EXPECT_EQ(std::string(bot->GetName()) + "/pad", pad->GetName());
  EXPECT_EQ(bot, _botsCtx->GetBotContainingActor(pad));
  // Its constrained nodes sit where its shape is placed in the bot's frame at the zero pose,
  // whatever its link, and move with its link from there
  Actor const* link =
      _scene->GetActor(bot->GetArticulatedActor()->GetNestedLinkActors(ExpectOK{}).back());
  TransformRT const linkFromRest =
      Invert(link->GetRootTransform()) * bot->GetArticulatedActor()->GetRootTransform();
  pad->RegisterQuery(QueryType::NodePositions, ExpectOK{});
  _scene->Step(0.01);
  auto const cube = CreateMinimalTetMeshUnitCube(Real3{0.04_r, 0.04_r, 0.04_r}).first;
  auto const nodes = Unflatten<Real3 const>(pad->GetNodePositionsLocal(ExpectOK{}));
  for (int const node : {1, 2, 3}) {
    EXPECT_NEAR_TOL(
        (link->GetRootTransform() * linkFromRest)
            .TransformPoint(cube[node] + prefab.nestedSoftActors[0].shapeTranslation),
        pad->GetRootTransform().TransformPoint(nodes[node]),
        1e-5_r);
  }

  for (int i = 0; i < 5; ++i) {
    _scene->Step(0.01);
  }
  for (real const u : pad->GetDisplacements(ExpectOK{})) {
    ASSERT_TRUE(std::isfinite(u));
  }
}

TEST_F(BotNestedSoftActorTest, NestedSoftActorsHaveNoGravityOnABotWithout) {
  BotPrefab prefab = LoadFR3WithPad();
  for (BotLinkPrefab& link : prefab.links) {
    link.hasGravity = false;
  }
  Bot* bot = CreateBot(_scene, prefab, _botsCtx, ExpectOK{});
  ASSERT_NE(bot, nullptr);
  Actor* pad = _scene->GetActor(bot->GetArticulatedActor()->GetNestedSoftActors(ExpectOK{})[0]);
  pad->RegisterQuery(QueryType::NodePositions, ExpectOK{});
  _scene->Step(0.01);
  DynamicArray<real> const start(pad->GetNodePositionsLocal(ExpectOK{}));

  // The pad would sag under gravity
  for (int i = 0; i < 20; ++i) {
    _scene->Step(0.01);
  }
  Span<real const> const end = pad->GetNodePositionsLocal(ExpectOK{});
  for (int i = 0; i < isize(start); ++i) {
    ASSERT_NEAR(start[i], end[i], 1e-5_r);
  }
}

TEST_F(BotNestedSoftActorTest, RejectsScaledBots) {
  BotPrefab bot = LoadFR3WithPad();
  bot.scale = 0.5_r;
  EXPECT_EQ(nullptr, CreateBot(_scene, bot, _botsCtx, ExpectNotOK{}));
}

TEST_F(BotNestedSoftActorTest, RejectsUnnamedScaledPosedDisplacedOrFlowNestedSoftActors) {
  BotPrefab const valid = LoadFR3WithPad();
  Validate(valid, nullptr, ExpectOK{});
  DynamicArray<BotPrefab> bots(6, valid);
  bots[0].nestedSoftActors[0].name = "";
  bots[1].nestedSoftActors[0].scale = {1_r, 2_r, 1_r};
  bots[2].nestedSoftActors[0].nodeDisplacements = DynamicArray<real>(24, 0_r);
  bots[3].nestedSoftActors[0].flowFile = "pad.flow";
  bots[4].nestedSoftActors[0].rotation = Quaternion::RotationX(0.5_r);
  bots[5].nestedSoftActors[0].translation = {0_r, 0_r, 0.1_r};
  auto const suppress = SuppressLogWarning();
  for (BotPrefab const& bot : bots) {
    Validate(bot, nullptr, ExpectNotOK{});
    EXPECT_EQ(nullptr, CreateBot(_scene, bot, _botsCtx, ExpectNotOK{}));
  }
}

} // namespace
