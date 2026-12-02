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

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/string_utils.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <algorithm>
#include <initializer_list>
#include <utility>

using namespace mochi;
using namespace superdex::robotics;

namespace {

// Bot with one link per joint type, each link the child of the previous one. A link has a shape
// unless listed in shapeless.
BotPrefab MakeChain(
    std::initializer_list<ArticulatedJointType> jointTypes,
    std::initializer_list<int> shapeless = {}) {
  BotPrefab bot;
  int i = 0;
  for (ArticulatedJointType const type : jointTypes) {
    BotLinkPrefab link;
    link.name = Format("l%d", i);
    link.parentLink = i - 1;
    if (std::ranges::find(shapeless, i) == shapeless.end()) {
      link.shapeFile = "shape.mochi.h5";
    }
    bot.links.push_back(std::move(link));
    BotJointPrefab joint;
    joint.name = Format("j%d", i);
    joint.type = type;
    bot.joints.push_back(std::move(joint));
    ++i;
  }
  return bot;
}

using Pairs = DynamicArray<std::pair<int, int>>;

} // namespace

// Links that reach each other through a Hard joint, on either side of the pair, have contact
// disabled.
TEST(ImplicitContact, HardJointOnEitherSide) {
  using enum ArticulatedJointType;
  Pairs const all{{0, 1}, {0, 2}, {1, 2}};
  EXPECT_EQ(all, CollectImplicitlyDisabledContactPairs(MakeChain({Free, Hard, Revolute})));
  EXPECT_EQ(all, CollectImplicitlyDisabledContactPairs(MakeChain({Free, Revolute, Hard})));
  EXPECT_EQ(
      (Pairs{{0, 1}, {1, 2}}),
      CollectImplicitlyDisabledContactPairs(MakeChain({Free, Revolute, Revolute})));
}

// A cycle joint is an edge that is not Hard. Reaching a link through it first does not prevent
// passing through that link when it is also entered through a Hard joint.
TEST(ImplicitContact, CycleJoints) {
  using enum ArticulatedJointType;
  // s (no shape) - a -Hard- d - e, and a cycle joint s - d
  BotPrefab bot = MakeChain({Hard, Revolute, Hard, Revolute}, /*shapeless*/ {0});
  ArticulatedCycleJointParams cycle;
  cycle.parentLink = 0;
  cycle.childLink = 2;
  bot.cycles.push_back(cycle);
  EXPECT_EQ((Pairs{{1, 2}, {1, 3}, {2, 3}}), CollectImplicitlyDisabledContactPairs(bot));

  // l0 - l1 - l2 - l3, and a cycle joint l0 - l3
  BotPrefab loop = MakeChain({Free, Revolute, Revolute, Revolute});
  cycle.childLink = 3;
  loop.cycles.push_back(cycle);
  EXPECT_EQ((Pairs{{0, 1}, {0, 3}, {1, 2}, {2, 3}}), CollectImplicitlyDisabledContactPairs(loop));
}

// A bot whose joints or link references are invalid gives no pairs
TEST(ImplicitContact, InvalidBotGivesNoPairs) {
  using enum ArticulatedJointType;
  BotPrefab const valid = MakeChain({Free, Revolute, Revolute});
  ASSERT_FALSE(CollectImplicitlyDisabledContactPairs(valid).empty());
  auto const suppressError = test::SuppressLogError();

  BotPrefab bot = valid;
  bot.joints.pop_back();
  EXPECT_TRUE(CollectImplicitlyDisabledContactPairs(bot).empty());
  bot = valid;
  bot.links[1].parentLink = 3;
  EXPECT_TRUE(CollectImplicitlyDisabledContactPairs(bot).empty());
  bot = valid;
  bot.links[1].parentLink = 1;
  EXPECT_TRUE(CollectImplicitlyDisabledContactPairs(bot).empty());
  bot = valid;
  ArticulatedCycleJointParams cycle;
  cycle.parentLink = 0;
  cycle.childLink = 0;
  bot.cycles.push_back(cycle);
  EXPECT_TRUE(CollectImplicitlyDisabledContactPairs(bot).empty());
}
