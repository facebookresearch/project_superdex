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
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/json_utils.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_overrides.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <picojson/picojson.h>
#include <simple_reflection/simple_reflection.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

constexpr char const* kArmPath = "/bots/arm.superdex_bot";

// base -> l1 -> l2 -> tip; j1..j3 revolute, so the default pose is one value per joint.
constexpr char const* kArm = R"({
  "name": "arm",
  "joints": [
    {"name": "world_joint", "type": "Hard"},
    {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "friction": {"coulomb": 0.1}},
    {"name": "j2", "type": "Revolute", "axis": [0, 0, 1]},
    {"name": "j3", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [0, 0, -1], "maxLimit": [0, 0, 1]}
  ],
  "links": [
    {"name": "base"},
    {"name": "l1", "parentLink": 0, "mass": 1, "actuators": [{"name": "motor", "type": "A"}]},
    {"name": "l2", "parentLink": 1, "mass": 2, "boundarySubsampling": {"subsamplingDensity": 3}},
    {"name": "tip", "parentLink": 2, "mass": 0.5, "boundarySubsampling": {"subsamplingDensity": 2},
     "sensors": [
      {"name": "cam", "type": "SENSOR_CAMERA"},
      {"name": "fused", "type": "SENSOR_CONCAT", "inputs": ["./cam"]}
    ]}
  ],
  "defaultPose": [0.1, 0.2, 0.3]
})";

template <typename T>
T FromJson(std::string const& json) {
  T value;
  SReflect::IssueList issues;
  SReflect::FromJsonString(value, json, SReflect::DeserializeFlags::Default, &issues);
  EXPECT_TRUE(issues.empty()) << (issues.empty() ? "" : issues.front().ToString());
  return value;
}

BotPrefab Bot(std::string const& json) {
  auto bot = FromJson<BotPrefab>(json);
  RebuildBotData(bot, ExpectOK{});
  return bot;
}

// A child of base whose only modification is an Override with these entries (a JSON array).
ModBotPrefab Child(std::string const& name, std::string const& base, std::string const& entries) {
  return FromJson<ModBotPrefab>(
      R"({"name": ")" + name + R"(", "base": ")" + base +
      R"(", "modifications": [{"Override": {"name": "Overrides", "entries": )" + entries + "}}]}");
}

struct Composed {
  BotPrefab bot;
  std::string errorMessage;
  ComposeBotResults results;
};

Composed Compose(std::string_view path, IBotLoader const& loader, bool report = false) {
  Composed composed;
  composed.results.reportOverrides = report;
  composed.results.keepInheritedBot = true;
  Error error;
  composed.bot = ComposeBot(path, loader, /*validate=*/false, &composed.results, error);
  composed.errorMessage = composed.results.errorMessage;
  EXPECT_EQ(error.IsOK(), composed.errorMessage.empty()) << composed.errorMessage;
  return composed;
}

BotLinkPrefab const& Link(BotPrefab const& bot, std::string_view name) {
  int const index = FindLinkIndexByName(bot, name);
  EXPECT_NE(index, kIndexNone) << name;
  return bot.links[index];
}

BotJointPrefab const& Joint(BotPrefab const& bot, std::string_view name) {
  auto const it = std::ranges::find_if(bot.joints, [&](BotJointPrefab const& joint) {
    return std::string_view(joint.name) == name;
  });
  EXPECT_NE(it, bot.joints.end()) << name;
  return *it;
}

std::vector<std::string> SensorNames(BotLinkPrefab const& link) {
  std::vector<std::string> names;
  for (auto const& sensor : link.sensors) {
    names.emplace_back(sensor.name);
  }
  return names;
}

struct ArmTest : ::testing::Test {
  ArmTest() {
    loader.files[kArmPath] = Bot(kArm);
  }

  void SetChild(std::string const& entries, std::string const& path = "/bots/child.superdex_bot") {
    loader.files[path] = Child("child", kArmPath, entries);
  }

  // The child's error, or empty.
  std::string ChildError(std::string const& entries) {
    SetChild(entries);
    auto const _ = SuppressLogError();
    return Compose("/bots/child.superdex_bot", loader).errorMessage;
  }

  MemoryBotLoader loader;
};

TEST_F(ArmTest, ChildMirrorsItsParent) {
  loader.files["/bots/child.superdex_bot"] =
      FromJson<ModBotPrefab>(R"({"name": "child", "base": "/bots/arm.superdex_bot"})");
  BotPrefab expected = std::get<BotPrefab>(loader.files[kArmPath]);
  expected.name = "child";
  BotPrefab const child = Compose("/bots/child.superdex_bot", loader).bot;
  EXPECT_EQ(SReflect::ToJsonString(child), SReflect::ToJsonString(expected));
}

TEST_F(ArmTest, OverrideOfOverrideKeepsItsPinWhenTheMiddleDropsItsEntry) {
  loader.files["/bots/mid.superdex_bot"] =
      Child("mid", kArmPath, R"([{"at": "links/l1/mass", "value": 3}])");
  loader.files["/bots/top.superdex_bot"] = Child(
      "top",
      "/bots/mid.superdex_bot",
      R"([{"at": "links/l1/mass", "value": 3.5}, {"at": "links/l2/mass", "value": 4}])");
  BotPrefab top = Compose("/bots/top.superdex_bot", loader).bot;
  EXPECT_EQ(Link(top, "l1").mass, 3.5_r);
  EXPECT_EQ(Link(top, "l2").mass, 4_r);
  EXPECT_EQ(Link(top, "tip").mass, 0.5_r);

  loader.files["/bots/mid.superdex_bot"] = Child("mid", kArmPath, "[]");
  top = Compose("/bots/top.superdex_bot", loader).bot;
  EXPECT_EQ(Link(top, "l1").mass, 3.5_r);
}

TEST_F(ArmTest, ChildOfAModBotUsesThePrefixedNamesAndAModBotCanAttachToAChild) {
  loader.files["/bots/hand.superdex_bot"] = Bot(R"({
    "name": "hand",
    "joints": [{"name": "world_joint", "type": "Hard"}, {"name": "f", "type": "Revolute", "axis": [1, 0, 0]}],
    "links": [{"name": "palm", "mass": 0.3}, {"name": "finger", "parentLink": 0}],
    "defaultPose": [0.4]
  })");
  auto combo = FromJson<ModBotPrefab>(R"({"name": "combo", "base": "/bots/arm.superdex_bot",
    "modifications": [{"AttachBot": {"name": "hand", "parentLinkName": "tip", "prefix": "h_",
      "path": "/bots/hand.superdex_bot", "joint": {"name": "h_mount", "type": "Hard"}}}]})");
  loader.files["/bots/combo.superdex_bot"] = combo;
  loader.files["/bots/tuned.superdex_bot"] =
      Child("tuned", "/bots/combo.superdex_bot", R"([{"at": "links/h_palm/mass", "value": 0.6}])");
  EXPECT_EQ(Link(Compose("/bots/tuned.superdex_bot", loader).bot, "h_palm").mass, 0.6_r);

  // The same attachment onto a child of the arm sees the child's overrides.
  SetChild(R"([{"at": "links/tip/mass", "value": 0.9}])");
  combo.base = "/bots/child.superdex_bot";
  loader.files["/bots/combo.superdex_bot"] = combo;
  BotPrefab const onChild = Compose("/bots/combo.superdex_bot", loader).bot;
  EXPECT_EQ(Link(onChild, "tip").mass, 0.9_r);
  EXPECT_EQ(Link(onChild, "h_palm").mass, 0.3_r);
}

TEST_F(ArmTest, UpstreamChangesPropagateAndARenameIsAChainedErrorWithAHint) {
  loader.files["/bots/child.superdex_bot"] =
      Child("child", kArmPath, R"([{"at": "links/l1/mass", "value": 3}])");
  loader.files["/bots/grand.superdex_bot"] =
      FromJson<ModBotPrefab>(R"({"name": "grand", "base": "/bots/child.superdex_bot"})");
  std::string arm = kArm;
  arm.replace(arm.find(R"("mass": 2)"), 9, R"("mass": 7)");
  loader.files[kArmPath] = Bot(arm);
  BotPrefab const grand = Compose("/bots/grand.superdex_bot", loader).bot;
  EXPECT_EQ(Link(grand, "l2").mass, 7_r);
  EXPECT_EQ(Link(grand, "l1").mass, 3_r);

  arm.replace(arm.find(R"("name": "l1")"), 12, R"("name": "l1x")");
  loader.files[kArmPath] = Bot(arm);
  auto const _ = SuppressLogError();
  EXPECT_EQ(
      Compose("/bots/grand.superdex_bot", loader).errorMessage,
      "/bots/child.superdex_bot: Override [0] \"Overrides\": entry 0: \"l1\" not found\n"
      "  | links/l1/mass\n"
      "  |       ^\n"
      "  hint: did you mean \"l1x\", \"l2\"\n"
      "  chain: /bots/grand.superdex_bot -> (base) /bots/child.superdex_bot");
}

TEST_F(ArmTest, SensorsAndActuatorsAreInsertedAndRemoved) {
  SetChild(R"([
    {"at": "links/l2/sensors/imu", "op": "Insert", "value": {"type": "SENSOR_IMU"}},
    {"at": "links/tip/sensors/fused", "op": "remove"},
    {"at": "links/tip/sensors/cam", "op": "remove"},
    {"at": "links/l1/actuators/motor", "op": "remove"},
    {"at": "links/l1/actuators/gone", "op": "remove"}
  ])");
  Composed const child = Compose("/bots/child.superdex_bot", loader);
  EXPECT_EQ(SensorNames(Link(child.bot, "l2")), std::vector<std::string>{"imu"});
  EXPECT_EQ(std::string(Link(child.bot, "l2").sensors[0].type), "SENSOR_IMU");
  EXPECT_TRUE(Link(child.bot, "tip").sensors.empty());
  EXPECT_TRUE(Link(child.bot, "l1").actuators.empty());
  ASSERT_EQ(child.results.issues.size(), 1);
  EXPECT_EQ(child.results.issues[0].severity, BotComposeSeverity::Warning);
  EXPECT_EQ(std::string(child.results.issues[0].message), "\"gone\" is already absent");
}

TEST_F(ArmTest, IndexReferencesAreWrittenAsNames) {
  SetChild(R"([{"at": "cycles", "value": [{"parentLink": "l1", "childLink": "tip"}]}])");
  BotPrefab const child = Compose("/bots/child.superdex_bot", loader).bot;
  ASSERT_EQ(child.cycles.size(), 1);
  EXPECT_EQ(child.cycles[0].parentLink, FindLinkIndexByName(child, "l1"));
  EXPECT_EQ(child.cycles[0].childLink, FindLinkIndexByName(child, "tip"));

  SetChild(R"([{"at": "linearTransmissions/t", "op": "Insert",
    "value": {"jointIndices": ["j2"], "jointCoefficients": [1], "jointAxisDisps": [0]}}])");
  BotPrefab const transmission = Compose("/bots/child.superdex_bot", loader).bot;
  ASSERT_EQ(transmission.linearTransmissions.size(), 1);
  EXPECT_EQ(
      transmission.linearTransmissions[0].jointIndices,
      DynamicArray<int>{FindLinkIndexByName(transmission, "l2")});

  EXPECT_NE(
      ChildError(R"([{"at": "cycles", "value": [{"parentLink": "l1", "childLink": 3}]}])")
          .find("\"childLink\" is written as link or joint names, not indices"),
      std::string::npos);
}

TEST_F(ArmTest, RemovingASensorAnotherReadsIsAnErrorAlsoThroughAWholeSet) {
  EXPECT_NE(
      ChildError(R"([{"at": "links/tip/sensors/cam", "op": "Remove"}])")
          .find("sensor \"tip/fused\" reads the removed sensor \"tip/cam\""),
      std::string::npos);
  EXPECT_NE(
      ChildError(
          R"([{"at": "links/tip/sensors", "value": [{"name": "fused", "inputs": ["./cam"]}]}])")
          .find("sensor \"tip/fused\" reads the removed sensor \"tip/cam\""),
      std::string::npos);
}

TEST_F(ArmTest, ReportModeChecksEachReapplyUntilNothingNewFails) {
  std::string arm = kArm;
  arm.replace(
      arm.find(R"("inputs": ["./cam"]})"),
      20,
      R"("inputs": ["./cam"]}, {"name": "out", "inputs": ["./fused"]})");
  loader.files[kArmPath] = Bot(arm);
  SetChild(R"([
    {"at": "links/tip/sensors/cam", "op": "Remove"},
    {"at": "links/tip/sensors/fused", "op": "Remove"}
  ])");
  Composed const report = Compose("/bots/child.superdex_bot", loader, /*report=*/true);
  EXPECT_EQ(
      SensorNames(Link(report.bot, "tip")), (std::vector<std::string>{"cam", "fused", "out"}));
  EXPECT_EQ(report.results.overrideEntries[0].status, BotOverrideStatus::Failed);
  EXPECT_EQ(report.results.overrideEntries[1].status, BotOverrideStatus::Failed);
  EXPECT_EQ(report.results.issues.size(), 2);

  // A removed sensor with two readers fails only its remove.
  arm.replace(
      arm.find(R"({"name": "out")"),
      14,
      R"({"name": "cam2", "inputs": ["./cam"]}, {"name": "out")");
  loader.files[kArmPath] = Bot(arm);
  SetChild(R"([
    {"at": "links/tip/sensors/cam", "op": "Remove"},
    {"at": "links/l2/mass", "value": 5}
  ])");
  Composed const readers = Compose("/bots/child.superdex_bot", loader, /*report=*/true);
  EXPECT_EQ(readers.results.overrideEntries[0].status, BotOverrideStatus::Failed);
  EXPECT_EQ(readers.results.overrideEntries[1].status, BotOverrideStatus::Applied);
  EXPECT_EQ(Link(readers.bot, "l2").mass, 5_r);
}

TEST_F(ArmTest, ContactPairsMatchEitherOrderAndTheSkinAndCannotRepeatTheLegacyList) {
  std::string arm = kArm;
  arm.replace(arm.find(R"("name": "arm",)"), 14, R"("name": "arm", "skin": {}, "contactOverrides": [
    {"linkA": "l2", "linkB": "l1", "enable": true}, {"linkA": "tip", "linkB": "base", "enable": true},
    {"linkA": "arm", "linkB": "l2", "enable": true}],)");
  loader.files[kArmPath] = Bot(arm);
  SetChild(R"([
    {"at": "contactOverrides/tip|l1/enable", "value": true},
    {"at": "contactOverrides/@skin|base", "value": {"enable": false}},
    {"at": "contactOverrides/l1|l2", "op": "Remove"},
    {"at": "contactOverrides/base|tip/enable", "value": false},
    {"at": "contactOverrides/@skin|*/enable", "value": false}
  ])");
  auto& child = std::get<ModBotPrefab>(loader.files["/bots/child.superdex_bot"]);
  child.contactOverrides.push_back({.linkA = "l2", .linkB = "base", .enable = true});
  child.contactOverrides.push_back({.linkA = "missing", .linkB = "base", .enable = true});
  Composed const composed = Compose("/bots/child.superdex_bot", loader);
  std::set<std::string> pairs;
  for (auto const& pair : composed.bot.contactOverrides) {
    auto const [a, b] = std::minmax({std::string(pair.linkA), std::string(pair.linkB)});
    pairs.insert(a + "|" + b + "=" + (pair.enable ? "1" : "0"));
  }
  EXPECT_EQ(
      pairs,
      (std::set<std::string>{"base|tip=0", "child|l2=0", "l1|tip=1", "base|child=0", "base|l2=1"}));
  ASSERT_EQ(composed.results.issues.size(), 1);
  EXPECT_NE(
      std::string(composed.results.issues[0].message).find("dropped missing|base"),
      std::string::npos);

  child.modifications =
      Child("child", kArmPath, R"([{"at": "contactOverrides/*|l2/enable", "value": false}])")
          .modifications;
  auto const _ = SuppressLogError();
  EXPECT_NE(
      Compose("/bots/child.superdex_bot", loader)
          .errorMessage.find("contactOverrides also set \"base|l2\""),
      std::string::npos);
}

TEST_F(ArmTest, PosesFollowTheirJointsAndPoseGlobsFitTheJointsAfterTheBlock) {
  SetChild(R"([
    {"at": "joints/j2/type", "value": "Spherical"},
    {"at": "defaultPose/j2", "value": [0.01, 0.02, 0.03]}
  ])");
  DynamicArray<real> const expected = {0.1_r, 0.01_r, 0.02_r, 0.03_r, 0.3_r};
  EXPECT_EQ(Compose("/bots/child.superdex_bot", loader).bot.defaultPose, expected);

  SetChild(R"([
    {"at": "joints/j2/type", "value": "Spherical"},
    {"at": "defaultPose/j*", "value": [0.01, 0.02, 0.03]},
    {"at": "defaultPose/j{1,3}", "value": [0.5]}
  ])");
  Composed const globbed = Compose("/bots/child.superdex_bot", loader);
  DynamicArray<real> const globExpected = {0.5_r, 0.01_r, 0.02_r, 0.03_r, 0.5_r};
  EXPECT_EQ(globbed.bot.defaultPose, globExpected);
  EXPECT_EQ(globbed.results.overrideEntries[1].matches, 1);
  EXPECT_EQ(globbed.results.overrideEntries[2].matches, 2);
}

TEST_F(ArmTest, ChecksAfterTheBlockBlameTheWinningEditAndReportModeDropsIt) {
  std::string arm = kArm;
  arm.replace(
      arm.find(R"("defaultPose")"),
      13,
      R"("linearTransmissions": [{"name": "t", "jointIndices": [2], "jointCoefficients": [1], "jointAxisDisps": [0]}],
    "spatialTendons": [{"name": "tendon", "routingElements": [{"type": "LinearJoint", "index": 3, "coefficient": 1}]}],
    "defaultPose")");
  loader.files[kArmPath] = Bot(arm);
  SetChild(R"([
    {"at": "joints/j*/type", "value": "Prismatic"},
    {"at": "joints/j2/type", "value": "Spherical"},
    {"at": "links/tip/sensors/cam", "op": "Remove"},
    {"at": "links/l1/mass", "value": 3},
    {"at": "spatialTendons/added", "op": "Insert", "value": {"routingElements": [{"type": "LinearJoint", "index": "j1", "coefficient": 2}]}},
    {"at": "defaultPose/j2", "value": [0.7]}
  ])");
  Composed const report = Compose("/bots/child.superdex_bot", loader, /*report=*/true);
  std::vector<BotOverrideStatus> statuses;
  for (auto const& entry : report.results.overrideEntries) {
    statuses.push_back(entry.status);
  }
  EXPECT_EQ(
      statuses,
      (std::vector<BotOverrideStatus>{
          BotOverrideStatus::Applied,
          BotOverrideStatus::Failed,
          BotOverrideStatus::Failed,
          BotOverrideStatus::Applied,
          BotOverrideStatus::Applied,
          BotOverrideStatus::Applied}));
  EXPECT_EQ(Joint(report.bot, "j2").type, ArticulatedJointType::Prismatic);
  EXPECT_EQ(report.bot.defaultPose[1], 0.7_r);
  EXPECT_EQ(SensorNames(Link(report.bot, "tip")), (std::vector<std::string>{"cam", "fused"}));
  EXPECT_EQ(Link(report.bot, "l1").mass, 3_r);
  ASSERT_EQ(report.bot.spatialTendons.size(), 2);
  EXPECT_EQ(
      report.bot.spatialTendons[1].routingElements[0].index, FindLinkIndexByName(report.bot, "l1"));
  ASSERT_EQ(report.results.issues.size(), 2);
  EXPECT_NE(
      std::string(report.results.issues[0].message)
          .find("\"t\" uses joint \"j2\", whose number of degrees of freedom changed"),
      std::string::npos);

  EXPECT_NE(
      ChildError(R"([{"at": "joints/j3/type", "value": "Spherical"}])")
          .find("\"tendon\" uses joint \"j3\""),
      std::string::npos);
}

TEST_F(ArmTest, PoseValuesAreRealsAndClampedAsInEveryBot) {
  EXPECT_NE(
      ChildError(R"([{"at": "defaultPose/j1", "value": [1e39]}])")
          .find("outside the range of float"),
      std::string::npos);
  loader.files["/bots/mid.superdex_bot"] =
      Child("mid", kArmPath, R"([{"at": "defaultPose/j3", "value": [2]}])");
  loader.files["/bots/top.superdex_bot"] = Child("top", "/bots/mid.superdex_bot", "[]");
  Composed const mid = Compose("/bots/mid.superdex_bot", loader);
  ASSERT_EQ(mid.results.issues.size(), 1);
  EXPECT_EQ(
      std::string(mid.results.issues[0].message),
      "defaultPose/j3 is clamped to the joint's limits");
  DynamicArray<real> const expected = {0.1_r, 0.2_r, 1};
  EXPECT_EQ(mid.bot.defaultPose, expected);
  EXPECT_EQ(Compose("/bots/top.superdex_bot", loader).bot.defaultPose, expected);

  // Two wrong-sized poses, the second on a joint that gains DOFs.
  EXPECT_NE(
      ChildError(
          R"([{"at": "defaultPose/j1", "value": [1, 2]}, {"at": "joints/j2/type", "value": "Spherical"},
        {"at": "defaultPose/j2", "value": [0.5]}])")
          .find("takes an array of"),
      std::string::npos);
  SetChild(R"([{"at": "defaultPose/zz*", "value": [1]}])");
  Composed const none = Compose("/bots/child.superdex_bot", loader);
  ASSERT_EQ(none.results.issues.size(), 1);
  EXPECT_EQ(std::string(none.results.issues[0].message), "the glob matches nothing");
}

TEST_F(ArmTest, InsertOrderDoesNotDependOnEntryOrder) {
  std::string const a = R"({"at": "links/l1/sensors/a", "op": "Insert", "value": {}})";
  std::string const b = R"({"at": "links/l1/sensors/b", "op": "Insert", "value": {}})";
  SetChild("[" + a + "," + b + "]");
  std::string const ab = SReflect::ToJsonString(Compose("/bots/child.superdex_bot", loader).bot);
  SetChild("[" + b + "," + a + "]");
  EXPECT_EQ(SReflect::ToJsonString(Compose("/bots/child.superdex_bot", loader).bot), ab);
}

TEST_F(ArmTest, ALiteralShadowsGlobsAndOtherOverlapsFailEveryEntryInvolved) {
  SetChild(R"([
    {"at": "links/l1/hasGravity", "value": true},
    {"at": "links/*/hasGravity", "value": false},
    {"at": "links/l{1,9}/hasGravity", "value": false},
    {"at": "links/*2/mass", "value": 5},
    {"at": "links/*/boundarySubsampling", "value": null},
    {"at": "links/l2/boundarySubsampling/subsamplingDensity", "value": 4},
    {"at": "links/*/sensors/cam", "op": "Remove"},
    {"at": "links/tip/sensors/cam/type", "value": "X"},
    {"at": "links/*/sensors/cam/params", "value": "{}"}
  ])");
  Composed const child = Compose("/bots/child.superdex_bot", loader);
  ASSERT_EQ(child.errorMessage, "");
  for (auto const& link : child.bot.links) {
    EXPECT_EQ(link.hasGravity, std::string_view(link.name) == "l1") << link.name;
  }
  EXPECT_EQ(Link(child.bot, "l2").mass, 5_r);
  EXPECT_EQ(Link(child.bot, "l2").boundarySubsampling->subsamplingDensity, 4_r);
  EXPECT_FALSE(Link(child.bot, "tip").boundarySubsampling.has_value());
  EXPECT_EQ(std::string(Link(child.bot, "tip").sensors[0].type), "X");
  EXPECT_EQ(std::string(Link(child.bot, "tip").sensors[0].params), "{}");
  EXPECT_EQ(child.results.overrideEntries[8].matches, 1);
  EXPECT_TRUE(child.results.issues.empty());

  EXPECT_NE(
      ChildError(R"([{"at": "links/*/mass", "value": 1}, {"at": "links/l?/mass", "value": 2}])")
          .find("entries 0 and 1 both edit \"links/l1/mass\""),
      std::string::npos);
  EXPECT_NE(
      ChildError(
          R"([{"at": "joints/j1/friction", "value": {"coulomb": 1}}, {"at": "joints/j1/friction/coulomb", "value": 2}])")
          .find("both edit \"joints/j1/friction/coulomb\""),
      std::string::npos);
  EXPECT_NE(
      ChildError(R"([{"at": "links/\"l*\"/mass", "value": 1}])").find("\"l*\" not found"),
      std::string::npos);

  // Three opinions on one value: every one fails, in any order, and a glob a failed literal no
  // longer shadows applies.
  std::string const a = R"({"at": "links/l1/mass", "value": 7})";
  std::string const b = R"({"at": "links/l1/mass", "value": 8})";
  std::string const c = R"({"at": "links/l1/mass", "value": 9})";
  std::string const glob = R"({"at": "links/*/mass", "value": 4})";
  for (std::string const& order :
       {"[" + a + "," + b + "," + c + "," + glob + "]",
        "[" + glob + "," + c + "," + b + "," + a + "]"}) {
    SetChild(order);
    Composed const report = Compose("/bots/child.superdex_bot", loader, /*report=*/true);
    EXPECT_EQ(Link(report.bot, "l1").mass, 4_r);
    EXPECT_EQ(report.results.issues.size(), 3);
  }

  // A set inside an element the block inserts, also twice: every one fails, in either order.
  std::string const set = R"({"at": "links/l2/sensors/cam/type", "value": "X"})";
  std::string const insertA =
      R"({"at": "links/l2/sensors/cam", "op": "Insert", "value": {"type": "A"}})";
  std::string const insertB =
      R"({"at": "links/l2/sensors/cam", "op": "Insert", "value": {"type": "B"}})";
  for (std::string const& order :
       {"[" + insertA + "," + insertB + "," + set + "]",
        "[" + set + "," + insertB + "," + insertA + "]"}) {
    SetChild(order);
    Composed const report = Compose("/bots/child.superdex_bot", loader, /*report=*/true);
    EXPECT_TRUE(Link(report.bot, "l2").sensors.empty());
    EXPECT_EQ(report.results.issues.size(), 3);
  }
  EXPECT_NE(
      ChildError(
          R"([{"at": "links/l2/sensors/cam/type", "value": "X"}, {"at": "links/l2/sensors/cam", "op": "Insert", "value": {}}])")
          .find("entries 0 and 1 both edit \"links/l2/sensors/cam\""),
      std::string::npos);
}

TEST(BotOverridesTest, AGlobMatchesNamesWithGlobCharactersAndFailsOnAnAmbiguousMatch) {
  MemoryBotLoader loader;
  loader.files["/bots/bot.superdex_bot"] = Bot(R"({"name": "bot",
    "joints": [{"name": "w", "type": "Hard"}, {"name": "j", "type": "Hard"}],
    "links": [{"name": "base", "sensors": [{"name": "s"}, {"name": "s"}, {"name": "t"}]},
              {"name": "*leftpad", "parentLink": 0}]})");
  loader.files["/bots/child.superdex_bot"] = Child("child", "/bots/bot.superdex_bot", R"([
    {"at": "links/*pad/mass", "value": 2},
    {"at": "links/\"*leftpad\"/hasGravity", "value": false}])");
  BotPrefab const child = Compose("/bots/child.superdex_bot", loader).bot;
  EXPECT_EQ(Link(child, "*leftpad").mass, 2_r);
  EXPECT_FALSE(Link(child, "*leftpad").hasGravity);

  loader.files["/bots/child.superdex_bot"] = Child("child", "/bots/bot.superdex_bot", R"([
    {"at": "links/ftpad/mass", "value": 2}])");
  Composed const typo = Compose("/bots/child.superdex_bot", loader, /*report=*/true);
  ASSERT_EQ(typo.results.issues.size(), 1);
  EXPECT_EQ(std::string(typo.results.issues[0].hint), "did you mean \"*leftpad\"");

  auto const _ = SuppressLogError();
  for (char const* path : {"links/base/sensors/*", "links/base/sensors/s"}) {
    loader.files["/bots/child.superdex_bot"] = Child(
        "child",
        "/bots/bot.superdex_bot",
        std::string(R"([{"at": ")") + path + R"(", "op": "Remove"}])");
    EXPECT_NE(
        Compose("/bots/child.superdex_bot", loader)
            .errorMessage.find("several elements are named \"s\""),
        std::string::npos)
        << path;
  }
}

TEST_F(ArmTest, StructValuesSetOnlyTheirMembersAndEngageAnAbsentOptional) {
  SetChild(R"([
    {"at": "joints/j1/friction", "value": {"viscous": 0.5}},
    {"at": "links/l1/boundarySubsampling", "value": {"subsamplingDensity": 2}},
    {"at": "links/l2/mass", "value": null}
  ])");
  BotPrefab const child = Compose("/bots/child.superdex_bot", loader).bot;
  EXPECT_EQ(Joint(child, "j1").friction.coulomb, 0.1_r);
  EXPECT_EQ(Joint(child, "j1").friction.viscous, 0.5_r);
  BoundarySubsamplingParams expected;
  expected.subsamplingDensity = 2;
  EXPECT_EQ(Link(child, "l1").boundarySubsampling, expected);
  EXPECT_FALSE(Link(child, "l2").mass.has_value());
}

TEST_F(ArmTest, PolicyRules) {
  struct Case {
    char const* entry;
    char const* error;
  };
  Case const cases[] = {
      {R"({"at": "name", "value": "x"})", "\"name\" cannot be overridden"},
      {R"({"at": "skinBoneLinks", "value": []})", "\"skinBoneLinks\" cannot be overridden"},
      {R"({"at": "nestedSoftBoneLinks", "value": []})",
       "\"nestedSoftBoneLinks\" cannot be overridden"},
      {R"({"at": "links/tip/sensors/cam/typeName", "value": "x"})",
       "\"typeName\" cannot be overridden"},
      {R"({"at": "links/l1/name", "value": "x"})", "\"name\" is the element's key"},
      {R"({"at": "links/l1", "value": {"name": "x"}})", "\"name\" is the element's key"},
      {R"({"at": "links/l1/parentLink", "value": 0})", "\"parentLink\" is a tree edge"},
      {R"({"at": "links", "value": []})", "\"links\" is set member by member"},
      {R"({"at": "links/l9", "op": "Insert", "value": {}})",
       "elements of \"links\" cannot be inserted"},
      {R"({"at": "joints/j1", "op": "Remove"})", "elements of \"joints\" cannot be inserted"},
      {R"({"at": "skin", "value": {}})", "\"skin\" is set member by member"},
      {R"({"at": "skin/shape", "value": "x"})", "\"skin\" has no value"},
      {R"({"at": "defaultPose", "value": [0, 0, 0]})", "only set, per joint"},
      {R"({"at": "defaultPose/world_joint", "value": []})", "has no degrees of freedom"},
      {R"({"at": "defaultPose/j1", "value": [1, 2]})", "takes an array of 1 numbers"},
      {R"({"at": "defaultPose/j9", "value": [1]})", "\"j9\" not found"},
      {R"({"at": "contactOverrides", "value": []})",
       "\"contactOverrides\" is set member by member"},
      {R"({"at": "contactOverrides/l1|l2", "op": "Insert", "value": {}})", "a set creates a pair"},
      {R"({"at": "links/*/mas", "value": 1})", "\"mas\" not found"},
      {R"({"at": "links/l*/sensors/x", "op": "Insert", "value": {}})",
       "an insert's path cannot hold a glob"},
      {R"({"at": "joints/j1/axis/0", "value": 1})", "\"axis\" is set whole"},
      {R"({"at": "links/tip/sensors/fused/inputs/0", "value": "x"})", "\"inputs\" is set whole"},
      {R"({"at": "links/tip/sensors/cam/params/fx", "value": 1})", "\"params\" is set whole"},
      {R"({"at": "joints/j1/limitStiffness", "value": null})", "null only clears an optional"},
      {R"({"at": "links/#1/mass", "value": 1})", "named by key, not by index"},
      {R"({"at": "links/tip/sensors/cam", "op": "Insert", "value": {}})", "\"cam\" already exists"},
      {R"({"at": "links/l1/mas", "value": 1})", "\"mas\" not found"},
      {R"({"at": "links/l1/sensors/x", "op": "Insert", "value": {"typeName": "SENSOR_CAMERA"}})",
       "value member \"typeName\" cannot be overridden"},
  };
  for (Case const& c : cases) {
    std::string const error = ChildError(std::string("[") + c.entry + "]");
    EXPECT_NE(error.find(c.error), std::string::npos) << c.entry << "\n" << error;
  }
}

TEST_F(ArmTest, ReportModeAppliesWholeEntriesAndReportsEach) {
  SetChild(R"([
    {"at": "links/l1/mass", "value": 3},
    {"at": "links/l1/mas", "value": 3},
    {"at": "links/l2/mass", "value": 4, "enabled": false},
    {"at": "joints/j1/friction", "value": {"coulomb": 0.7, "viscous": "fast"}},
    {"at": "links/*/hasGravity", "value": false},
    {"at": "links/zz*/mass", "value": 6}
  ])");
  Composed const report = Compose("/bots/child.superdex_bot", loader, /*report=*/true);
  EXPECT_EQ(Link(report.bot, "l1").mass, 3_r);
  EXPECT_EQ(Link(report.bot, "l2").mass, 2_r);
  EXPECT_EQ(Joint(report.bot, "j1").friction.coulomb, 0.1_r);
  ASSERT_TRUE(report.results.inheritedBot.has_value());
  EXPECT_EQ(Link(*report.results.inheritedBot, "l1").mass, 1_r);
  std::vector<std::pair<BotOverrideStatus, int>> entries;
  for (auto const& entry : report.results.overrideEntries) {
    entries.emplace_back(entry.status, entry.matches);
  }
  EXPECT_EQ(
      entries,
      (std::vector<std::pair<BotOverrideStatus, int>>{
          {BotOverrideStatus::Applied, 1},
          {BotOverrideStatus::Failed, 0},
          {BotOverrideStatus::Disabled, 0},
          {BotOverrideStatus::Failed, 1},
          {BotOverrideStatus::Applied, 4},
          {BotOverrideStatus::Applied, 0}}));
  ASSERT_EQ(report.results.issues.size(), 3);
  EXPECT_EQ(report.results.issues[0].entry, 1);
  EXPECT_EQ(std::string(report.results.issues[0].hint), "did you mean \"mass\"");
  EXPECT_EQ(report.results.issues[1].entry, 3);
  EXPECT_EQ(report.results.issues[2].entry, 5);
  EXPECT_EQ(std::string(report.results.issues[2].message), "the glob matches nothing");
}

TEST_F(ArmTest, ReportModeFailsEveryEntryOfABlockThatCannotApply) {
  BotPrefab bot = std::get<BotPrefab>(loader.files[kArmPath]);
  bot.defaultPose.clear();
  bot._dofIndices.clear();
  BotPrefab const before = bot;
  DynamicArray<BotOverrideEntry> entries = {
      FromJson<BotOverrideEntry>(R"({"at": "links/l1/mass", "value": 2})"),
      FromJson<BotOverrideEntry>(R"({"at": "links/l2/mass", "value": 2, "enabled": false})")};
  ComposeBotResults results{.reportOverrides = true};
  ApplyBotOverrides(bot, entries, {}, &results, ExpectOK{});
  EXPECT_EQ(SReflect::ToJsonString(bot), SReflect::ToJsonString(before));
  EXPECT_EQ(results.overrideEntries[0].status, BotOverrideStatus::Failed);
  EXPECT_EQ(results.overrideEntries[1].status, BotOverrideStatus::Disabled);
  ASSERT_EQ(results.issues.size(), 1);
  EXPECT_EQ(std::string(results.issues[0].message), "the bot is not rebuilt (see RebuildBotData)");
}

TEST_F(ArmTest, AFailingEntryLeavesTheBotUnchangedAndDisabledEntriesAreSkipped) {
  SetChild(R"([
    {"at": "links/l1/mass", "value": 3},
    {"at": "links/l1/mass2", "value": 3}
  ])");
  {
    auto const _ = SuppressLogError();
    Composed const failed = Compose("/bots/child.superdex_bot", loader);
    ASSERT_EQ(failed.results.issues.size(), 1);
    EXPECT_EQ(failed.results.issues[0].entry, 1);
  }
  // A failure while applying, after an entry applied.
  BotPrefab work = std::get<BotPrefab>(loader.files[kArmPath]);
  auto const entries = FromJson<Override>(R"({"entries": [
    {"at": "links/l1/mass", "value": 3},
    {"at": "joints/j1/friction", "value": {"coulomb": 0.7, "viscous": "fast"}}]})")
                           .entries;
  Error error;
  {
    auto const _ = SuppressLogError();
    ApplyBotOverrides(work, entries, {}, nullptr, error);
  }
  EXPECT_FALSE(error.IsOK());
  EXPECT_EQ(Link(work, "l1").mass, 1_r);
  EXPECT_EQ(Joint(work, "j1").friction.coulomb, 0.1_r);

  SetChild(R"([
    {"at": "links/l1/mass", "value": 3},
    {"at": "links/l2/mass", "value": 4, "enabled": false}
  ])");
  BotPrefab const child = Compose("/bots/child.superdex_bot", loader).bot;
  EXPECT_EQ(Link(child, "l1").mass, 3_r);
  EXPECT_EQ(Link(child, "l2").mass, 2_r);
}

TEST_F(ArmTest, ValuesAreReadExactlyAndInMemoryEntriesNeedOne) {
  SetChild(R"([{"at": "joints/j1/limitDamping", "value": -0}])");
  EXPECT_EQ(Joint(Compose("/bots/child.superdex_bot", loader).bot, "j1").limitDamping, 0_r);

  BotPrefab bot = std::get<BotPrefab>(loader.files[kArmPath]);
  BotOverrideEntry entry{.at = "links/l1/mass"};
  ComposeBotResults results;
  ApplyBotOverrides(bot, MakeSingletonConstSpan(entry), {}, &results, ExpectNotOK{});
  entry.value.text = "{oops";
  ApplyBotOverrides(bot, MakeSingletonConstSpan(entry), {}, &results, ExpectNotOK{});
  ASSERT_EQ(results.issues.size(), 2);
  EXPECT_EQ(std::string(results.issues[0].message), "missing \"value\"");
  EXPECT_NE(
      std::string(results.issues[1].message).find("value: Malformed JSON"), std::string::npos);
  EXPECT_EQ(Link(bot, "l1").mass, 1_r);
}

TEST_F(ArmTest, AnOverrideThatIsNotLastIsAnError) {
  ModBotPrefab recipe = Child("child", kArmPath, "[]");
  std::get<Override>(recipe.modifications[0]).enabled = false;
  recipe.modifications.push_back(AttachSkin{});
  ComposeBotResults results;
  Error error;
  (void)ComposeBot(recipe, "/bots/child.superdex_bot", loader, /*validate=*/false, &results, error);
  EXPECT_EQ(
      std::string(results.errorMessage),
      "/bots/child.superdex_bot: Override [0] \"Overrides\": The Override modification must be the "
      "last modification");
}

TEST_F(ArmTest, Caps) {
  EXPECT_NE(
      ChildError(R"([{"at": "links/{a,b,c,d,e,f,g,h}{a,b,c,d,e,f,g,h}{a,b}/mass", "value": 1}])")
          .find("a glob has at most 64 alternatives"),
      std::string::npos);
  EXPECT_NE(
      ChildError(
          R"([{"at": "links/*)" + std::string(kMaxOverrideGlobBytes, 'x') +
          R"(/mass", "value": 1}])")
          .find("a glob is at most 256 bytes"),
      std::string::npos);
  std::string const longPath = "links/l1/" + std::string(kMaxOverridePathBytes, 'x');
  EXPECT_NE(
      ChildError(R"([{"at": ")" + longPath + R"(", "value": 1}])").find("at most 4096 bytes"),
      std::string::npos);
  std::string deepPath = "links";
  for (int i = 0; i < kMaxOverridePathSteps; ++i) {
    deepPath += "/x";
  }
  EXPECT_NE(
      ChildError(R"([{"at": ")" + deepPath + R"(", "value": 1}])").find("at most 64 steps"),
      std::string::npos);
  std::string entries = "[";
  for (int i = 0; i <= kMaxOverrideEntries; ++i) {
    entries += std::string(i == 0 ? "" : ",") + R"({"at": "links/l1/mass", "value": 1})";
  }
  EXPECT_NE(ChildError(entries + "]").find("at most 10000 entries"), std::string::npos);
}

TEST(BotOverridesTest, FileStructureIsCheckedStrictly) {
  auto const check = [](std::string const& modifications) {
    std::string const text = R"({"base": "", "modifications": )" + modifications + "}";
    return superdex::robotics::details::CheckModBotJson(
        ParseJsonFromString(Span<char const>(text.data(), text.size()), ExpectOK{}));
  };
  std::string const override = R"({"Override": {"entries": [{"at": "links/a/mass", "value": 1}]}})";
  std::string const attach = R"({"AttachSkin": {}})";
  EXPECT_EQ(check("[" + attach + "," + override + "]"), "");
  EXPECT_EQ(
      check(R"([{"Override": {"entries": [{"at": "links/a/sensors/s", "op": "remove"}]}}])"), "");
  EXPECT_EQ(check(R"([{"Attach": {}}])"), "unknown modification type 'Attach'");
  EXPECT_EQ(
      check(R"([{"Override": {"entries": [{"at": "x", "value": 1, "comment": ""}]}}])"),
      "Override entry 0: unknown key 'comment'");
  EXPECT_EQ(
      check(R"([{"Override": {"entries": [{"at": "x", "value": 1, "op": "merge"}]}}])"),
      "Override entry 0: unknown op \"merge\"");
  EXPECT_EQ(check(R"([{"Override": {"entries": [1]}}])"), "Override entry 0 is not an object");
  EXPECT_NE(
      check(R"([{"Override": {"entries": [{"at": "x", "value": 1, "enabled": "false"}]}}])"), "");
}

TEST(BotOverridesTest, AFileWithAnUnknownModificationTypeFailsToLoadWithThePreciseError) {
  auto const tempDir = CreateTempDirectory("bot_overrides_test", ExpectOK{});
  std::string const path = (tempDir.Path() / "bad.superdex_bot").generic_string();
  WriteFile(path, R"({"name": "bad", "base": "", "modifications": [{"Atach": {}}]})", ExpectOK{});
  ComposeBotResults results;
  Error error;
  (void)ComposeBot(path, FileBotLoader{}, /*validate=*/false, &results, error);
  EXPECT_STREQ(error.GetDescription(), "Invalid bot modifications");
  EXPECT_EQ(std::string(results.errorMessage), path + ": unknown modification type 'Atach'");

  // A malformed Override body, and an Override outside the modifications array, over a real base.
  WriteFile(
      tempDir.Path() / "base.superdex_bot",
      R"({"name": "base", "joints": [{"name": "w", "type": "Hard"}], "links": [{"name": "a"}]})",
      ExpectOK{});
  for (std::string const modifications :
       {R"([{"Override": {"entries": {}}}])",
        R"({"Override": {"entries": [{"at": "links/a/mass", "value": 2}]}})"}) {
    WriteFile(
        path,
        R"({"name": "bad", "base": "base.superdex_bot", "modifications": )" + modifications + "}",
        ExpectOK{});
    error = {};
    (void)ComposeBot(path, FileBotLoader{}, /*validate=*/false, &results, error);
    EXPECT_STREQ(error.GetDescription(), "Invalid bot modifications") << modifications;
  }
}

TEST(BotOverridesTest, FilesKeepAnExplicitNullAndLeaveOutAnAbsentValue) {
  std::string const json =
      R"({"base":"","modifications":[{"Override":{"enabled":true,"entries":[)"
      R"({"at":"links/l1/mass","value":null,"was":null},)"
      R"({"at":"links/l1/sensors/s","note":"n","op":"Remove","was":{"a":[1,2.5]}}],)"
      R"("name":""}}],"name":"c"})";
  auto modBot = FromJson<ModBotPrefab>(json);
  auto const parse = [](std::string_view text) {
    return ParseJsonFromString(Span<char const>(text.data(), text.size()), ExpectOK{});
  };
  DynamicString const written = WriteToJsonString(modBot, ExpectOK{});
  EXPECT_EQ(parse(written), parse(json));
  DynamicString const mods = WriteToJsonString(modBot.modifications, ExpectOK{});
  EXPECT_EQ(parse(mods), parse(json).get<picojson::object>().at("modifications"));

  // Text that is not JSON is left out too, so it reloads as missing rather than as null; a null
  // written with spaces is kept.
  std::get<Override>(modBot.modifications[0]).entries[0].was.text = " null ";
  EXPECT_NE(
      std::string(WriteToJsonString(modBot, ExpectOK{})).find("\"was\": null"), std::string::npos);
  std::get<Override>(modBot.modifications[0]).entries[0].value.text = "{oops";
  EXPECT_EQ(
      std::string(WriteToJsonString(modBot, ExpectOK{})).find("\"value\""), std::string::npos);
}

TEST(BotOverridesTest, AFilePathIsResolvedAgainstTheDeclaringFileAndArchived) {
  auto const tempDir = CreateTempDirectory("bot_overrides_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / kRootMarkerFile, std::string_view{}, ExpectOK{});
  WriteFile(
      dir / "arm" / "arm.superdex_bot",
      R"({"name": "arm",
    "joints": [{"name": "world", "type": "Hard"}], "links": [{"name": "root"}]})",
      ExpectOK{});
  WriteFile(dir / "child" / "paint" / "root.glb", "glb", ExpectOK{});
  WriteFile(dir / "child" / "camera.json", "{}", ExpectOK{});
  WriteFile(
      dir / "child" / "child.superdex_bot",
      R"({"name": "child", "base": "//arm/arm.superdex_bot",
    "modifications": [{"Override": {"entries": [
      {"at": "links/root/renderModel", "value": "paint/root.glb"},
      {"at": "links/root/sensors/cam", "op": "Insert", "value": {"params": "camera.json"}}]}}]})",
      ExpectOK{});
  std::string const childPath = (dir / "child" / "child.superdex_bot").generic_string();

  // From the file, and from the recipe as Studio composes it.
  FileBotLoader const loader;
  ModBotPrefab const recipe = loader.LoadModBotPrefab(childPath, ExpectOK{});
  for (BotPrefab const& child :
       {LoadBotPrefabFromFile(childPath, ExpectOK{}),
        ComposeBot(recipe, childPath, loader, /*validate=*/false, nullptr, ExpectOK{})}) {
    EXPECT_TRUE(
        std::filesystem::equivalent(
            std::string(child.links[0].renderModelFile), dir / "child" / "paint" / "root.glb"));
    EXPECT_TRUE(
        std::filesystem::equivalent(
            std::string(child.links[0].sensors[0].params), dir / "child" / "camera.json"));
  }
  std::set<std::filesystem::path> const expected = {
      NormalizeBotPath(childPath),
      NormalizeBotPath(dir / "arm" / "arm.superdex_bot"),
      NormalizeBotPath(dir / "child" / "paint" / "root.glb"),
      NormalizeBotPath(dir / "child" / "camera.json")};
  EXPECT_EQ(CollectBotFiles(childPath, ExpectOK{}), expected);
}

TEST(BotOverridesTest, OptionalSkinShapeOverrideResolvesRelativeFilePathAgainstChildFile) {
  auto tmp = CreateTempDirectory("bot_override_skin_shape", ExpectOK{});
  auto const& root = tmp.Path();
  auto const baseDir = root / "base";
  auto const childDir = root / "child";
  std::filesystem::create_directories(baseDir);
  std::filesystem::create_directories(childDir);
  WriteFile(root / ".superdex_root", std::string_view{}, ExpectOK{});
  constexpr std::string_view kTetObj =
      "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n";
  WriteFile(baseDir / "orig_skin.obj", kTetObj, ExpectOK{});
  WriteFile(childDir / "s.obj", kTetObj, ExpectOK{});
  WriteFile(
      baseDir / "base.superdex_bot",
      R"({
        "name": "arm_with_skin",
        "joints": [{"name": "world", "type": "Hard"}],
        "links": [{"name": "base", "parentLink": -1, "mass": 1.0}],
        "skin": {"shape": "./orig_skin.obj"}
      })",
      ExpectOK{});
  auto const childPath = childDir / "child.superdex_bot";
  WriteFile(
      childPath,
      R"({
        "name": "arm_child",
        "base": "//base/base.superdex_bot",
        "modifications": [{
          "Override": {
            "entries": [{"at": "skin/shape", "value": "./s.obj"}]
          }
        }]
      })",
      ExpectOK{});

  Error err;
  BotPrefab const composed =
      ComposeBot(childPath.generic_string(), FileBotLoader{}, false, nullptr, err);
  ASSERT_TRUE(err.IsOK()) << err.GetDescription();
  ASSERT_TRUE(composed.skin.has_value());
  EXPECT_EQ(
      std::filesystem::weakly_canonical(std::string(composed.skin->shapeFile)),
      std::filesystem::weakly_canonical(childDir / "s.obj"));
}

} // namespace
