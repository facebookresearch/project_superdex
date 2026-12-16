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

#include "rendering/blend_skin.h"

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_physics/mochi_physics.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <gtest/gtest.h>

#include <cstdlib>
#include <string>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace superdex::studio;
using namespace mochi::test;

namespace {

std::string AssetPath(char const* relative) {
  char const* const assets = std::getenv("SUPERDEX_ASSETS_PATH");
  return std::string(assets ? assets : "") + relative;
}

// The gloved Wuji's pads attached to an arm, as the editor stages a nested soft actor without a
// link: at rest, posed by its skinning from the zero pose to the default pose. Mochi poses it
// there.
TEST(NestedSoftPoseTest, AnUnlinkedSoftPosedByItsSkinningIsWhereMochiPutsIt) {
  BotPrefab bot =
      LoadBotPrefabFromFile(AssetPath("bots/arms/fr3_v2/fr3_v2.superdex_bot"), ExpectOK{});
  AttachBot mod;
  mod.path = AssetPath("bots/hands/wuji_hand2_2/right/wuji_hand2_2_glove_pads_right.superdex_bot");
  mod.parentLinkName = "fr3_link8";
  mod.joint.name = "mount";
  mod.joint.type = ArticulatedJointType::Hard;
  mod.joint.parentLinkFromJoint = TransformRT(Quaternion{1_r, 0_r, 0_r, 0_r}, Real3{});
  FileBotLoader const loader;
  ApplyMod(bot, mod, loader, /*validate=*/true, ExpectOK{});
  RebuildBotData(bot, ExpectOK{});

  Context* const context = CreateContext(0);
  RoboticsContext* const robotics = CreateRoboticsContext();
  Scene* const scene = context->CreateScene("NestedSoftPoseTest");
  scene->SetGravity(Real3{});
  Bot* const created = CreateBot(scene, bot, robotics, ExpectOK{});
  ASSERT_NE(created, nullptr);
  Actor* const art = created->GetArticulatedActor();
  auto const softs = art->GetNestedSoftActors(ExpectOK{});
  for (auto const handle : softs) {
    scene->GetActor(handle)->RegisterQuery(QueryType::NodePositions, ExpectOK{});
  }
  scene->Step(1e-6);
  auto const linkTransforms = [&] {
    std::vector<TransformRT> out;
    for (auto const handle : art->GetNestedLinkActors(ExpectOK{})) {
      out.push_back(scene->GetActor(handle)->GetRootTransform());
    }
    return out;
  };
  std::vector<TransformRT> const links = linkTransforms();
  std::vector<real> const zeros(art->GetNumDofs(), 0_r);
  art->SetArticulatedPoseFromJoints(MakeConstSpan(zeros), ExpectOK{});
  std::vector<TransformRT> const bindLinks = linkTransforms();

  int unlinked = 0;
  for (int s = 0; s < isize(bot.nestedSoftActors); ++s) {
    auto const& soft = bot.nestedSoftActors[s];
    if (!soft.link.empty()) {
      continue;
    }
    ++unlinked;
    std::vector<TransformRT> boneLinks;
    std::vector<TransformRT> boneBindLinks;
    for (int const link : FindNestedSoftBoneLinks(bot, s, loader, ExpectOK{})) {
      boneLinks.push_back(link == kIndexNone ? TransformRT{} : links[link]);
      boneBindLinks.push_back(link == kIndexNone ? TransformRT{} : bindLinks[link]);
    }
    TransformRT const worldFromRest =
        bindLinks[0] * TransformRT(soft.shapeRotation, soft.shapeTranslation);
    ModelData const model = loader.LoadModelData(soft.shapeFile, ExpectOK{});
    auto const& skinning = *model.mesh->skinning;
    std::vector<float> const rest(model.mesh->coordinates.begin(), model.mesh->coordinates.end());
    std::vector<float> const weights(skinning.weights.begin(), skinning.weights.end());
    std::vector<filament::math::mat4f> const bones = SkinBoneMatrices(
        worldFromRest,
        MakeConstSpan(boneLinks),
        MakeConstSpan(boneBindLinks),
        CoordinateSpaceConverter{});
    std::vector<float> const posed = BlendSkin(
        MakeConstSpan(rest),
        MakeConstSpan(skinning.indices),
        MakeConstSpan(weights),
        skinning.weightsPerNode,
        MakeConstSpan(bones),
        1.0f);

    Span<real const> const nodes = scene->GetActor(softs[s])->GetNodePositionsLocal(ExpectOK{});
    ASSERT_EQ(nodes.size(), posed.size());
    for (size_t v = 0; v < posed.size() / 3; ++v) {
      Real3 const expected =
          worldFromRest.TransformPoint(Real3{posed[3 * v], posed[3 * v + 1], posed[3 * v + 2]});
      for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(expected[c], nodes[3 * v + c], 1e-5_r) << soft.name << " node " << v;
      }
    }
  }
  EXPECT_EQ(unlinked, 2); // the palm and thumb middle pads

  context->DestroyScene(scene);
  DestroyRoboticsContext(robotics);
  DestroyContext(context);
}

} // namespace
