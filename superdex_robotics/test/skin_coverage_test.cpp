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

#include <mochi_core/geometry/model_data.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <superdex_robotics/utils/bot_utils.h>

using namespace mochi;
using namespace superdex::robotics;

namespace {

DynamicArray<DynamicString> const kLinkNames = {"palm", "finger", "tip"};

BotPrefab MakeSkinnedBot() {
  BotPrefab bot;
  for (auto const& name : kLinkNames) {
    bot.links.push_back().name = name;
  }
  bot.skin.emplace().shapeFile = "skin.mochi.h5";
  return bot;
}

} // namespace

TEST(SkinCoverageTest, BoneLinkIndices_EmptyWithoutSkin) {
  EXPECT_TRUE(ComputeSkinBoneLinkIndices(BotPrefab{}, MakeConstSpan(kLinkNames)).empty());
}

// A standalone skinned bot records no bone->link names: skin bone b is link b.
TEST(SkinCoverageTest, BoneLinkIndices_IdentityWithoutBoneLinkNames) {
  DynamicArray<int> const expected = {0, 1, 2};
  EXPECT_EQ(ComputeSkinBoneLinkIndices(MakeSkinnedBot(), MakeConstSpan(kLinkNames)), expected);
}

// A composed bot names each bone's link; bones resolve by name, and an unknown name maps to none.
TEST(SkinCoverageTest, BoneLinkIndices_ResolvesBoneLinkNames) {
  BotPrefab bot = MakeSkinnedBot();
  bot._skinBoneLinks = {"tip", "palm", "removed"};
  DynamicArray<int> const expected = {2, 0, kIndexNone};
  EXPECT_EQ(ComputeSkinBoneLinkIndices(bot, MakeConstSpan(kLinkNames)), expected);
}

TEST(SkinCoverageTest, CoveredLinks_NoneWithoutSkin) {
  BotPrefab bot = MakeSkinnedBot();
  bot.skin.reset();
  bot.links[1].isColliding = false;
  DynamicArray<bool> const expected = {false, false, false};
  EXPECT_EQ(ComputeSkinCoveredLinks(bot, MakeConstSpan(kLinkNames)), expected);
}

// The skin covers the links that are not colliding.
TEST(SkinCoverageTest, CoveredLinks_LinksNotColliding) {
  BotPrefab bot = MakeSkinnedBot();
  bot.links[1].isColliding = false;
  bot.links[2].isRendered = false;
  DynamicArray<bool> const expected = {false, true, false};
  EXPECT_EQ(ComputeSkinCoveredLinks(bot, MakeConstSpan(kLinkNames)), expected);
}

// A render-only skin is not part of the physics actor, so it covers no link's collision.
TEST(SkinCoverageTest, CoveredLinks_NoneWithoutCollisionShape) {
  BotPrefab bot = MakeSkinnedBot();
  bot.skin->shapeFile.clear();
  bot.links[1].isColliding = false;
  DynamicArray<bool> const expected = {false, false, false};
  EXPECT_EQ(ComputeSkinCoveredLinks(bot, MakeConstSpan(kLinkNames)), expected);
}
