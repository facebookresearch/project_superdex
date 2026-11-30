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

/* Tests for the default contact between a bot's skin and its links. */

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_physics/mochi_physics.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

// A spawned arm with a skinned hand keeps skin contact disabled with the hand's links only. Contact
// with the arm and with a link attached after the skin is enabled, and overrides apply on top.
TEST(SkinContactTest, SpawnEnablesLinksAttachedAfterTheSkin) {
  BotPrefab bot = LoadBotPrefabFromFile(
      GetAssetPath(
          "bots/arm_hand_combos/tianji_m6_wuji2_beta1/left/tianji_m6_wuji2_beta1_left.superdex_bot"),
      ExpectOK{});
  ASSERT_TRUE(bot.skin.has_value());
  AttachLink attach;
  attach.parentLinkName = "link_01_wrist";
  attach.link.name = "sensor";
  attach.joint.name = "sensor_joint";
  attach.joint.type = ArticulatedJointType::Hard;
  ApplyMod(bot, attach, FileBotLoader{}, /*validate=*/false, ExpectOK{});
  RebuildBotData(bot, ExpectOK{});
  bot.contactOverrides.push_back(BotContactOverride{bot.name, "Link1_L", false});
  bot.contactOverrides.push_back(BotContactOverride{bot.name, "link_02_thumb_proximal", true});
  // Contact filtering does not need link colliders, and skipping them skips SDF generation.
  for (auto& link : bot.links) {
    link.colliderType = ColliderType::None;
  }

  Context* context = CreateContext(0);
  Scene* scene = context->CreateScene("SkinContactTest");
  Actor* actor = AddToScene(bot, scene, ExpectOK{});
  ASSERT_NE(actor, nullptr);
  Span<ActorHandle const> const linkActors = actor->GetNestedLinkActors(ExpectOK{});
  auto isSkinContactEnabled = [&](char const* linkName) {
    int const link = FindLinkIndexByName(bot, linkName);
    EXPECT_NE(link, kIndexNone) << linkName;
    return link != kIndexNone &&
        scene->IsContactEnabled(actor->GetHandle(), linkActors[link], ExpectOK{});
  };
  EXPECT_FALSE(isSkinContactEnabled("link_05_thumb_distal"));
  EXPECT_TRUE(isSkinContactEnabled("Link3_L"));
  EXPECT_TRUE(isSkinContactEnabled("sensor"));
  EXPECT_FALSE(isSkinContactEnabled("Link1_L"));
  EXPECT_TRUE(isSkinContactEnabled("link_02_thumb_proximal"));
  DestroyContext(context);
}
