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

#include <mochi_physics/utils/mochi_prefab.h>

#include <optional>
#include <string>

using namespace mochi;
using namespace mochi::test;

namespace {

RenderModelParams MakeRenderModel(char const* file) {
  RenderModelParams model;
  model.file = file;
  model.actorFromModel = TransformRT(
      Quaternion::FromAxisAngle(Real3{0_r, 0_r, 1_r}, 0.5_r), Real3{0.1_r, 0.2_r, 0.3_r});
  model.scale = {1_r, 2_r, 3_r};
  return model;
}

class ActorRenderModelTest : public MochiSceneTestBase {
 protected:
  Actor* CreateRigidActor(std::optional<RenderModelParams> const& model) {
    auto const unitCube = CreateMinimalTetMeshUnitCube();
    RigidActorParams params;
    params.shape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(unitCube.first)), Flatten(MakeSpan(unitCube.second)), ExpectOK{});
    params.renderModel = model;
    return _scene->CreateRigidActor(params, ExpectOK{});
  }
};

} // namespace

TEST_F(ActorRenderModelTest, RigidActorKeepsItsRenderModel) {
  RenderModelParams const model = MakeRenderModel("models/cube.glb");

  Actor const* const actor = CreateRigidActor(model);

  ASSERT_NE(actor, nullptr);
  EXPECT_EQ(actor->GetRenderModel(ExpectOK{}), model);
}

TEST_F(ActorRenderModelTest, ActorWithoutARenderModelErrors) {
  Actor const* const actor = CreateRigidActor(std::nullopt);

  ASSERT_NE(actor, nullptr);
  EXPECT_EQ(actor->GetRenderModel(ExpectNotOK{}), RenderModelParams{});
}

TEST_F(ActorRenderModelTest, EachArticulatedLinkKeepsItsRenderModel) {
  ArticulatedActorParams params =
      MakeThreeBoneSkeletonParams(_mochiContext, {.linkDensity = 1e3_r});
  RenderModelParams const model = MakeRenderModel("models/forearm.glb");
  params.links[1].renderModel = model;

  Actor const* const actor = _scene->CreateArticulatedActor(params, ExpectOK{});

  ASSERT_NE(actor, nullptr);
  Span<ActorHandle const> const links = actor->GetNestedLinkActors(ExpectOK{});
  ASSERT_EQ(isize(links), 3);
  EXPECT_EQ(_scene->GetActor(links[0])->GetRenderModel(ExpectNotOK{}), RenderModelParams{});
  EXPECT_EQ(_scene->GetActor(links[1])->GetRenderModel(ExpectOK{}), model);
  EXPECT_EQ(actor->GetRenderModel(ExpectNotOK{}), RenderModelParams{});
}

TEST(RenderModelParams, RigidActorParamsRoundTripThroughJson) {
  RigidActorParams params;
  params.renderModel = MakeRenderModel("models/cube.glb");

  RigidActorParams loaded;
  ASSERT_TRUE(SReflect::FromJsonString(loaded, SReflect::ToJsonString(params, false)));

  EXPECT_EQ(loaded.renderModel, params.renderModel);
}

TEST(RenderModelParams, ArticulatedLinkParamsRoundTripThroughJson) {
  ArticulatedLinkParams params;
  params.renderModel = MakeRenderModel("models/forearm.glb");

  ArticulatedLinkParams loaded;
  ASSERT_TRUE(SReflect::FromJsonString(loaded, SReflect::ToJsonString(params, false)));

  EXPECT_EQ(loaded.renderModel, params.renderModel);
}

// A prefab's "renderModel" stays its file path, not the actor params' render model.
TEST(RenderModelParams, PrefabRenderModelKeyIsTheFile) {
  std::string const json = R"({
    "actors": {
      "rigid": [{"name": "cube", "renderModel": "models/cube.glb"}],
      "articulated": [{"name": "arm", "links": [{"name": "forearm", "renderModel": "models/forearm.glb"}]}]
    }
  })";

  prefab::ScenePrefab const loaded = prefab::ShallowLoadFromJsonString(json, ExpectOK{});

  ASSERT_EQ(loaded.actors.rigid.size(), 1);
  EXPECT_STREQ(loaded.actors.rigid[0].renderModelFile.c_str(), "models/cube.glb");
  EXPECT_FALSE(loaded.actors.rigid[0].renderModel.has_value());
  ASSERT_EQ(loaded.actors.articulated.size(), 1);
  ASSERT_EQ(loaded.actors.articulated[0].links.size(), 1);
  EXPECT_STREQ(loaded.actors.articulated[0].links[0].renderModelFile.c_str(), "models/forearm.glb");
  EXPECT_FALSE(loaded.actors.articulated[0].links[0].renderModel.has_value());
}
