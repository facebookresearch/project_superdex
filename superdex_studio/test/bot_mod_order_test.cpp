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

#include "editors/bot_mod_order.h"

#include <gtest/gtest.h>

#include <string>
#include <variant>

namespace superdex::studio {
namespace {

using superdex::robotics::AttachBot;
using superdex::robotics::AttachLink;
using superdex::robotics::BotOverrideEntry;
using superdex::robotics::ModBotPrefab;
using superdex::robotics::Override;

Override MakeOverride(char const* path) {
  Override ov;
  BotOverrideEntry entry;
  entry.at = path;
  ov.entries.push_back(std::move(entry));
  return ov;
}

TEST(BotModOrderTest, KeepsOverridesLastAndPreservesRelativeOrder) {
  ModBotPrefab modBot;

  AttachBot a;
  a.name = "A";
  AttachLink b;
  b.name = "B";

  modBot.modifications.push_back(MakeOverride("links/first/mass"));
  modBot.modifications.push_back(std::move(a));
  modBot.modifications.push_back(MakeOverride("links/second/mass"));
  modBot.modifications.push_back(std::move(b));

  KeepOverrideLast(modBot);

  ASSERT_EQ(modBot.modifications.size(), 4u);
  ASSERT_TRUE(std::holds_alternative<AttachBot>(modBot.modifications[0]));
  EXPECT_EQ(std::string(std::get<AttachBot>(modBot.modifications[0]).name), "A");

  ASSERT_TRUE(std::holds_alternative<AttachLink>(modBot.modifications[1]));
  EXPECT_EQ(std::string(std::get<AttachLink>(modBot.modifications[1]).name), "B");

  ASSERT_TRUE(std::holds_alternative<Override>(modBot.modifications[2]));
  ASSERT_EQ(std::get<Override>(modBot.modifications[2]).entries.size(), 1u);
  EXPECT_EQ(
      std::string(std::get<Override>(modBot.modifications[2]).entries[0].at), "links/first/mass");

  ASSERT_TRUE(std::holds_alternative<Override>(modBot.modifications[3]));
  ASSERT_EQ(std::get<Override>(modBot.modifications[3]).entries.size(), 1u);
  EXPECT_EQ(
      std::string(std::get<Override>(modBot.modifications[3]).entries[0].at), "links/second/mass");
}

TEST(BotModOrderTest, HandlesEmptyAndAlreadyOrderedLists) {
  ModBotPrefab empty;
  KeepOverrideLast(empty);
  EXPECT_TRUE(empty.modifications.empty());

  ModBotPrefab ordered;
  AttachBot a;
  a.name = "A";
  ordered.modifications.push_back(std::move(a));
  ordered.modifications.push_back(MakeOverride("links/only/mass"));
  KeepOverrideLast(ordered);
  ASSERT_EQ(ordered.modifications.size(), 2u);
  ASSERT_TRUE(std::holds_alternative<AttachBot>(ordered.modifications[0]));
  ASSERT_TRUE(std::holds_alternative<Override>(ordered.modifications[1]));
}

} // namespace
} // namespace superdex::studio
