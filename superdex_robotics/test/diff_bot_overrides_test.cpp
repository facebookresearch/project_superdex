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

#include "mochi_bots_test_helpers.h"

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/json_utils.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_overrides.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <picojson/picojson.h>
#include <simple_reflection/simple_reflection.h>
#include <simple_reflection/simple_reflection_path.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

std::string AssetPath(std::string const& relative) {
  return std::filesystem::absolute(std::filesystem::path(GetAssetsDir()) / relative)
      .generic_string();
}

BotPrefab LoadBot(std::string const& path) {
  return LoadBotPrefab(path, FileBotLoader{}, /*validate=*/true, ExpectOK{});
}

// A child of nominalPath, declared in childPath, holding entries.
BotPrefab ComposeChild(
    std::string const& name,
    std::string const& nominalPath,
    std::string const& childPath,
    DynamicArray<BotOverrideEntry> const& entries) {
  ModBotPrefab child{.name = DynamicString(name), .base = DynamicString(nominalPath)};
  child.modifications.emplace_back(Override{{.name = "Overrides"}, entries});
  ComposeBotResults results;
  Error error;
  BotPrefab bot = ComposeBot(child, childPath, FileBotLoader{}, /*validate=*/true, &results, error);
  EXPECT_TRUE(error.IsOK()) << results.errorMessage;
  return bot;
}

std::string PairKey(BotContactOverride const& pair) {
  std::string a(pair.linkA);
  std::string b(pair.linkB);
  return a < b ? a + "|" + b : b + "|" + a;
}

std::map<std::string, std::string> ByPath(DynamicArray<BotOverrideEntry> const& entries) {
  std::map<std::string, std::string> byPath;
  for (auto const& entry : entries) {
    byPath[std::string(entry.at)] = std::string(entry.value.text);
  }
  return byPath;
}

// Edits every bot has room for: a link's mass, render model and contact friction, a joint's
// friction, a joint's default pose, a new sensor, a new contact pair and an existing one (the
// skin's on a skinned hand), and on the bots that have them, a cycle and a linear transmission's
// joints.
void Edit(BotPrefab& bot) {
  BotLinkPrefab& tip = bot.links.back();
  tip.mass = 0.123_r;
  tip.contact.coulombFrictionCoefficient = 0.77_r;
  auto const other = std::ranges::find_if(bot.links, [&](BotLinkPrefab const& link) {
    return !link.renderModelFile.empty() && link.renderModelFile != tip.renderModelFile;
  });
  if (other != bot.links.end()) {
    tip.renderModelFile = other->renderModelFile;
  }
  bot.links.front().sensors.push_back(
      {.type = "SENSOR_JOINT_ENCODER", .name = "diff_test_encoder"});
  bot.joints[bot._dofIndices.front()].friction.coulomb = 0.25_r;
  bot.defaultPose.front() += 0.1_r;
  if (!bot.contactOverrides.empty()) {
    bot.contactOverrides.front().enable = !bot.contactOverrides.front().enable;
  }
  // The engine creates a pair with its parties sorted.
  DynamicString const& first = bot.links.front().name;
  bool const sorted = std::string_view(first) < std::string_view(tip.name);
  bot.contactOverrides.push_back(
      {.linkA = sorted ? first : tip.name, .linkB = sorted ? tip.name : first});
  if (!bot.cycles.empty()) {
    bot.cycles.front().stiffness = 1234_r;
  }
  if (!bot.linearTransmissions.empty()) {
    std::ranges::reverse(bot.linearTransmissions.front().jointIndices);
  }
  RebuildBotData(bot, ExpectOK{});
}

} // namespace

// A child of the nominal bot holding the diff's entries composes to the edited bot.
TEST(DiffBotOverridesTest, ChildWithTheEntriesComposesToTheEditedBot) {
  for (std::string const relative : {
           "bots/arms/fr3_v2/fr3_v2.superdex_bot",
           "bots/grippers/2f_85/2f_85.superdex_bot",
           "bots/hands/wuji_hand2_2/right/wuji_hand2_2_skinned_right.superdex_bot",
           "bots/hands/openxr/right/openxr_hand_lowpoly_right.superdex_bot",
           "bots/arm_hand_combos/fr3_v2_wuji2_beta1/right/fr3_v2_wuji2_beta1_right.superdex_bot",
       }) {
    std::string const path = AssetPath(relative);
    SCOPED_TRACE(path);
    BotPrefab const nominal = LoadBot(path);
    std::string const childPath =
        (std::filesystem::path(path).parent_path() / "diff_test_child.superdex_bot").string();
    // An edit of the bot a child shows (a flat skinned bot records its skin's bindings then).
    BotPrefab edited = ComposeChild(std::string(nominal.name), path, childPath, {});
    Edit(edited);
    DynamicArray<BotComposeIssue> issues;
    auto const entries = DiffBotOverrides(nominal, edited, childPath, &issues);
    EXPECT_TRUE(issues.empty()) << FormatBotComposeIssue(issues.front());
    BotPrefab const child = ComposeChild(std::string(nominal.name), path, childPath, entries);
    EXPECT_TRUE(SReflect::Equal(SReflect::GetTypeInfo<BotPrefab>(), &child, &edited))
        << SReflect::ToJsonString(entries, true);
  }
}

// The entries' own spelling: names for indices, paths relative to the declaring file, @skin and
// the pose per joint.
TEST(DiffBotOverridesTest, EntriesNameElementsAndFilesTheWayChildrenWriteThem) {
  BotPrefab const gripper = LoadBot(AssetPath("bots/grippers/2f_85/2f_85.superdex_bot"));
  BotPrefab edited = gripper;
  edited.cycles.front().stiffness = 1234_r;
  edited.links.back().renderModelFile =
      DynamicString(AssetPath("bots/grippers/2f_85/render/2f_85_robotiq_base.glb"));
  edited.defaultPose.back() = 0.25_r;
  RebuildBotData(edited, ExpectOK{});
  auto const byPath = ByPath(DiffBotOverrides(
      gripper, edited, AssetPath("bots/grippers/2f_85/child.superdex_bot"), nullptr));

  std::string const lastJoint(gripper.joints[gripper._dofIndices.back()].name);
  std::string const renderModel =
      "links/" + std::string(gripper.links.back().name) + "/renderModel";
  std::vector<std::string> paths;
  paths.reserve(byPath.size());
  for (auto const& [at, value] : byPath) {
    paths.push_back(at);
  }
  EXPECT_EQ(paths, (std::vector<std::string>{"cycles", "defaultPose/" + lastJoint, renderModel}));
  EXPECT_EQ(byPath.at(renderModel), R"("render/2f_85_robotiq_base.glb")");
  EXPECT_EQ(byPath.at("defaultPose/" + lastJoint), "[0.25]");
  std::string const& cyclesText = byPath.at("cycles");
  picojson::object const cycle =
      ParseJsonFromString(Span<char const>(cyclesText.data(), cyclesText.size()), ExpectOK{})
          .get<picojson::array>()
          .front()
          .get<picojson::object>();
  EXPECT_EQ(
      cycle.at("parentLink").get<std::string>(),
      std::string(gripper.links[gripper.cycles.front().parentLink].name));
  EXPECT_EQ(
      cycle.at("childLink").get<std::string>(),
      std::string(gripper.links[gripper.cycles.front().childLink].name));
}

TEST(DiffBotOverridesTest, SkinPairsAreWrittenWithAtSkin) {
  std::string const path =
      AssetPath("bots/hands/wuji_hand2_2/right/wuji_hand2_2_skinned_right.superdex_bot");
  BotPrefab const hand = LoadBot(path);
  BotPrefab edited = hand;
  auto const pair = [&](char const* link) {
    return std::ranges::find_if(edited.contactOverrides, [&](BotContactOverride const& c) {
      return PairKey(c) == PairKey({.linkA = link, .linkB = hand.name});
    });
  };
  pair("link_00_mount")->enable = !pair("link_00_mount")->enable;
  edited.contactOverrides.erase(pair("link_01_wrist"));
  RebuildBotData(edited, ExpectOK{});
  auto const entries = DiffBotOverrides(hand, edited, path, nullptr);
  ASSERT_EQ(entries.size(), 2u);
  EXPECT_EQ(std::string(entries[0].at), "contactOverrides/link_00_mount|@skin/enable");
  EXPECT_EQ(std::string(entries[1].at), "contactOverrides/link_01_wrist|@skin");
  EXPECT_EQ(entries[1].op, BotOverrideOp::Remove);
  BotPrefab const child = ComposeChild(std::string(hand.name), path, path + ".child", entries);
  EXPECT_TRUE(SReflect::Equal(SReflect::GetTypeInfo<BotPrefab>(), &child, &edited));
}

// Pair entries name the pair with its parties sorted: a swap alone writes nothing, a swap that
// also flips the pair writes the flip. The engine creates a new pair with its parties sorted, so a
// new pair written the other way round composes to an equivalent bot, and the diff says so.
TEST(DiffBotOverridesTest, ReversedPairsWriteOnlyRealChanges) {
  std::string const path =
      AssetPath("bots/hands/openxr/right/openxr_hand_lowpoly_right.superdex_bot");
  BotPrefab const hand = LoadBot(path);
  BotPrefab edited = hand;
  auto& flipped = edited.contactOverrides[0];
  auto& swapped = edited.contactOverrides[1];
  std::string const flippedKey = PairKey(flipped);
  bool const enable = !flipped.enable;
  std::swap(flipped.linkA, flipped.linkB);
  flipped.enable = enable;
  std::swap(swapped.linkA, swapped.linkB);
  edited.contactOverrides.push_back({.linkA = "xr_20_ring_tip", .linkB = "xr_01_wrist"});
  RebuildBotData(edited, ExpectOK{});
  DynamicArray<BotComposeIssue> issues;
  auto const entries = DiffBotOverrides(hand, edited, path, &issues);

  std::map<std::string, std::string> const expected{
      {"contactOverrides/" + flippedKey, enable ? R"({"enable":true})" : R"({"enable":false})"},
      {"contactOverrides/xr_01_wrist|xr_20_ring_tip", R"({"enable":false})"},
  };
  EXPECT_EQ(ByPath(entries), expected);
  ASSERT_EQ(issues.size(), 1u);
  EXPECT_EQ(std::string(issues[0].message), "the entries do not make the edited bot");
  BotPrefab const child = ComposeChild(std::string(hand.name), path, path + ".child", entries);
  EXPECT_TRUE(std::ranges::any_of(child.contactOverrides, [](BotContactOverride const& pair) {
    return PairKey(pair) == "xr_01_wrist|xr_20_ring_tip";
  }));
}

// A difference the override policy refuses is reported and left out; the rest still apply.
TEST(DiffBotOverridesTest, RefusedDifferencesAreReportedNotWritten) {
  std::string const path = AssetPath("bots/arms/fr3_v2/fr3_v2.superdex_bot");
  BotPrefab const arm = LoadBot(path);
  BotPrefab edited = arm;
  BotLinkPrefab extra = edited.links.back();
  extra.name = "extra";
  extra.parentLink = isize(edited.links) - 1;
  extra.sensors.clear();
  BotJointPrefab joint = edited.joints.back();
  joint.name = "extra_joint";
  edited.links.push_back(extra);
  edited.joints.push_back(joint);
  edited.links.front().mass = 3_r;
  RebuildBotData(edited, ExpectOK{});

  DynamicArray<BotComposeIssue> issues;
  auto const entries = DiffBotOverrides(arm, edited, path, &issues);
  std::string const mass = "links/" + std::string(arm.links.front().name) + "/mass";
  EXPECT_EQ(ByPath(entries), (std::map<std::string, std::string>{{mass, "3"}}));
  EXPECT_TRUE(std::ranges::any_of(issues, [](BotComposeIssue const& issue) {
    return std::string_view(issue.message).starts_with("links/extra:");
  }));
}

// Lab's recorded edits go to entries and back unchanged.
TEST(DiffBotOverridesTest, PrefabEditRoundTripsThroughEntries) {
  std::string const path = AssetPath("bots/arms/fr3_v2/fr3_v2.superdex_bot");
  BotPrefab const arm = LoadBot(path);
  BotPrefab edited = arm;
  edited.links[2].hasGravity = false;
  edited.joints[3].friction.viscous = 0.5_r;
  DynamicString const edit = DiffPrefab(arm, edited);

  auto const entries = PrefabEditToBotOverrides(arm, edit, path, nullptr, ExpectOK{});
  std::map<std::string, std::string> const expected{
      {"joints/" + std::string(arm.joints[3].name) + "/friction/viscous", "0.5"},
      {"links/" + std::string(arm.links[2].name) + "/hasGravity", "false"},
  };
  EXPECT_EQ(ByPath(entries), expected);
  EXPECT_EQ(
      std::string(BotOverridesToPrefabEdit(arm, entries, path, nullptr, ExpectOK{})),
      std::string(edit));
}

// What Lab cannot replay from a prefab edit fails the conversion: a replaced bot file, a cleared
// value (named among a valid set and an entry that only warns), and a removed sensor ahead of
// another one, whose slot the remaining sensor's omitted defaults would not overwrite.
TEST(DiffBotOverridesTest, PrefabEditRefusesWhatLabCannotReplay) {
  BotPrefab arm = LoadBot(AssetPath("bots/arms/fr3_v2/fr3_v2.superdex_bot"));
  std::string const link(arm.links[2].name);
  arm.links[2].sensors = {
      {.type = "SENSOR_CAMERA",
       .name = "a",
       .parentFromSensor = TransformRT(Real3{0.1_r, 0_r, 0_r})},
      {.type = "SENSOR_CAMERA", .name = "b"}};
  BotOverrideEntry const absentPair{
      .at = "contactOverrides/fr3_link1|fr3_link5", .op = BotOverrideOp::Remove};
  BotOverrideEntry const clearMass{.at = "links/fr3_link1/mass", .value = {"null"}};
  BotOverrideEntry const setMass{.at = "links/fr3_link0/mass", .value = {"2"}};
  struct Case {
    DynamicArray<BotOverrideEntry> entries;
    int entry;
    std::string message;
  };
  for (Case const& c : {
           Case{
               {absentPair,
                {.replace = "//arms/fr3/fr3.superdex_bot",
                 .with = "//arms/fr3_v2/fr3_v2.superdex_bot"}},
               1,
               "a prefab edit cannot replace bot files"},
           Case{{setMass, absentPair, clearMass}, 2, "Lab cannot replay the prefab edit"},
           Case{
               {{.at = DynamicString("links/" + link + "/sensors/a"), .op = BotOverrideOp::Remove}},
               -1,
               "Lab's replay of the prefab edit differs here"},
       }) {
    DynamicArray<BotComposeIssue> issues;
    auto const _ = SuppressLogError();
    EXPECT_TRUE(BotOverridesToPrefabEdit(arm, c.entries, {}, &issues, ExpectNotOK{}).empty());
    auto const refused =
        std::ranges::find(issues, BotComposeSeverity::Error, &BotComposeIssue::severity);
    ASSERT_NE(refused, issues.end());
    EXPECT_EQ(refused->entry, c.entry);
    EXPECT_EQ(refused->path, c.entry < 0 ? refused->path : c.entries[c.entry].at);
    EXPECT_TRUE(std::string_view(refused->message).starts_with(c.message)) << refused->message;
  }
}

// A bot that is not rebuilt, or a scaled one (no child can compose it), is an issue, not a crash.
TEST(DiffBotOverridesTest, BotsAChildCannotHoldAreAnIssue) {
  BotPrefab const arm = LoadBot(AssetPath("bots/arms/fr3_v2/fr3_v2.superdex_bot"));
  BotPrefab notRebuilt = arm;
  notRebuilt.defaultPose.pop_back();
  BotPrefab scaled = arm;
  scaled.scale = 2_r;
  for (auto const& [nominal, edited] : {std::pair(arm, notRebuilt), std::pair(scaled, scaled)}) {
    DynamicArray<BotComposeIssue> issues;
    EXPECT_TRUE(DiffBotOverrides(nominal, edited, {}, &issues).empty());
    ASSERT_EQ(issues.size(), 1u);
    EXPECT_EQ(issues[0].severity, BotComposeSeverity::Error);
  }
}

TEST(DiffBotOverridesTest, NegativeIndexReferenceEmitsEmptyStringWithoutUb) {
  BotPrefab nominal = LoadBot(AssetPath("bots/arms/fr3_v2/fr3_v2.superdex_bot"));
  BotLinearTransmissionPrefab tx;
  tx.name = DynamicString{"tx0"};
  tx.jointIndices.push_back(1);
  tx.jointCoefficients.push_back(1_r);
  tx.jointAxisDisps.push_back(0_r);
  nominal.linearTransmissions.push_back(tx);

  BotPrefab edited = nominal;
  edited.linearTransmissions[0].jointIndices[0] = kIndexNone;

  DynamicArray<BotComposeIssue> issues;
  auto const _ = SuppressLogError();
  (void)DiffBotOverrides(nominal, edited, {}, &issues);
  ASSERT_FALSE(issues.empty());
  EXPECT_NE(std::string(issues[0].message).find(R"(no link or joint named "")"), std::string::npos)
      << issues[0].message;
}

TEST(DiffBotOverridesTest, ReorderedLinksAndJointsWarnAndFailReplayComparison) {
  BotPrefab nominal;
  nominal.name = "bot";
  BotLinkPrefab root;
  root.name = "root";
  root.parentLink = -1;
  BotLinkPrefab a;
  a.name = "a";
  a.parentLink = 0;
  BotLinkPrefab b;
  b.name = "b";
  b.parentLink = 0;
  nominal.links = {root, a, b};

  BotJointPrefab jRoot;
  jRoot.name = "j_root";
  jRoot.type = ArticulatedJointType::Hard;
  BotJointPrefab jA;
  jA.name = "j_a";
  jA.type = ArticulatedJointType::Revolute;
  BotJointPrefab jB;
  jB.name = "j_b";
  jB.type = ArticulatedJointType::Revolute;
  nominal.joints = {jRoot, jA, jB};
  RebuildBotData(nominal, ExpectOK{});

  auto checkReorder = [&](BotPrefab const& reordered, std::string_view expectedPath) {
    DynamicArray<BotComposeIssue> issues;
    (void)DiffBotOverrides(nominal, reordered, "test.superdex_bot", &issues);
    bool sawWarning = false;
    for (BotComposeIssue const& issue : issues) {
      if (issue.severity == BotComposeSeverity::Warning &&
          std::string_view(issue.message).find("the entries do not make the edited bot") !=
              std::string_view::npos) {
        sawWarning = true;
      }
    }
    EXPECT_TRUE(sawWarning) << expectedPath;
    EXPECT_EQ(FirstBotReplayMismatchPath(nominal, reordered), expectedPath);
    EXPECT_FALSE(SReflect::Equal(SReflect::GetTypeInfo<BotPrefab>(), &nominal, &reordered));
  };

  BotPrefab reorderedLinks = nominal;
  reorderedLinks.links = {root, b, a};
  checkReorder(reorderedLinks, "links");

  BotPrefab reorderedJoints = nominal;
  reorderedJoints.joints = {jRoot, jB, jA};
  checkReorder(reorderedJoints, "joints");
}

TEST(DiffBotOverrides, LinearJointTendonWithDistinctLinkAndJointNamesRoundTrips) {
  BotLinkPrefab base;
  base.name = "base";
  base.parentLink = -1;
  BotLinkPrefab linkA;
  linkA.name = "link_a";
  linkA.parentLink = 0;
  BotLinkPrefab linkB;
  linkB.name = "link_b";
  linkB.parentLink = 1;

  BotJointPrefab jRoot;
  jRoot.name = "root_joint";
  BotJointPrefab jA;
  jA.name = "joint_a";
  BotJointPrefab jB;
  jB.name = "joint_b";

  BotPrefab baseBot;
  baseBot.links = {base, linkA, linkB};
  baseBot.joints = {jRoot, jA, jB};
  BotSpatialTendonPrefab tendon;
  tendon.name = "t0";
  tendon.routingElements = {
      {.type = RoutingElementType::Waypoint, .index = 0},
      {.type = RoutingElementType::LinearJoint, .index = 1, .coefficient = 0.02_r}};
  baseBot.spatialTendons = {tendon};

  BotPrefab edited = baseBot;
  edited.spatialTendons[0].routingElements[1].index = 2;

  DynamicArray<BotComposeIssue> issues;
  DynamicArray<BotOverrideEntry> const entries =
      DiffBotOverrides(baseBot, edited, "test.superdex_bot", &issues);
  EXPECT_TRUE(issues.empty());
  ASSERT_FALSE(entries.empty());

  BotPrefab replayed = baseBot;
  ComposeBotResults applyResults;
  Error err;
  ApplyBotOverrides(replayed, MakeConstSpan(entries), "test.superdex_bot", &applyResults, err);
  EXPECT_TRUE(err.IsOK()) << err.GetDescription();
  EXPECT_TRUE(applyResults.issues.empty());
  EXPECT_EQ(replayed.spatialTendons[0].routingElements[1].index, 2);
}
