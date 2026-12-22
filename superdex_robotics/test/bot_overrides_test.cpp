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
#include <simple_reflection/simple_reflection_path.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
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

TEST_F(ArmTest, ResolvedTargetsAreTheValuesTheEngineWrites) {
  std::string arm = kArm;
  arm.replace(arm.find(R"("name": "arm",)"), 14, R"("name": "arm", "skin": {}, "contactOverrides": [
    {"linkA": "l2", "linkB": "l1", "enable": true}, {"linkA": "tip", "linkB": "base", "enable": true},
    {"linkA": "arm", "linkB": "l2", "enable": true}],)");
  BotPrefab const bot = Bot(arm);
  struct Case {
    std::string entry;
    std::vector<std::string> targets;
    std::string problem = {};
  };
  for (Case const& c : std::vector<Case>{
           {R"({"at": "contactOverrides/*|l1/enable", "value": false})",
            {"contactOverrides/l1|l2/enable"}},
           {R"({"at": "contactOverrides/@skin|*/enable", "value": false})",
            {"contactOverrides/arm|l2/enable"}},
           // One member of a struct value, at every match.
           {R"({"at": "joints/j{1,3}/friction", "value": {"coulomb": 0.7}})",
            {"joints/j1/friction/coulomb", "joints/j3/friction/coulomb"}},
           // A glob whose value is already there still writes it.
           {R"({"at": "joints/j1*/friction/coulomb", "value": 0.1})",
            {"joints/j1/friction/coulomb"}},
           {R"({"at": "links/l1/mass", "value": 9, "enabled": false})", {"links/l1/mass"}},
           // Literals come back canonical.
           {R"({"at": "contactOverrides/l2|l1/enable", "value": false})",
            {"contactOverrides/l1|l2/enable"}},
           {R"({"at": "contactOverrides/l2|@skin/enable", "value": false})",
            {"contactOverrides/arm|l2/enable"}},
           // Only the joints the value fits; world_joint has no degrees of freedom.
           {R"({"at": "defaultPose/*", "value": [0.5]})",
            {"defaultPose/j1", "defaultPose/j2", "defaultPose/j3"}},
           {R"({"at": "defaultPose/j1", "value": [1, 2]})",
            {},
            "defaultPose/j1 takes an array of 1 numbers"},
           {R"({"at": "links/{l1/mass", "value": 1})", {}, "unmatched brace"},
           {R"({"at": "links/l9/mass", "value": 1})", {}, "\"l9\" not found"}}) {
    std::string problem;
    DynamicArray<std::string> const targets =
        ResolveBotOverrideTargets(bot, FromJson<BotOverrideEntry>(c.entry), problem);
    EXPECT_EQ(std::vector<std::string>(targets.begin(), targets.end()), c.targets) << c.entry;
    EXPECT_NE(problem.find(c.problem), std::string::npos) << c.entry << ": " << problem;
    EXPECT_EQ(problem.empty(), c.problem.empty()) << c.entry << ": " << problem;
  }

  // A literal's canonical path, also where the engine writes elsewhere: a new pair is created
  // whole. No bot type has a field alias today.
  for (auto const& [json, canonical] : std::vector<std::pair<std::string, std::string>>{
           {R"({"at": "contactOverrides/tip|@skin/enable", "value": false})",
            "contactOverrides/arm|tip/enable"},
           {R"({"at": "contactOverrides/l2|@skin/enable", "value": false})",
            "contactOverrides/arm|l2/enable"},
           {R"({"at": "joints/j1/friction", "value": {"coulomb": 0.7}})", "joints/j1/friction"},
           {R"({"at": "links/tip/sensors/cam", "op": "Remove"})", "links/tip/sensors/cam"},
           {R"({"at": "defaultPose/j2", "value": [0.5]})", "defaultPose/j2"}}) {
    std::string problem;
    auto const entry = FromJson<BotOverrideEntry>(json);
    std::ignore = ResolveBotOverrideTargets(bot, entry, problem);
    EXPECT_EQ(problem, "") << json;
    EXPECT_EQ(CanonicalBotOverridePath(bot, entry.at), canonical) << json;
  }
  std::string problem;
  EXPECT_EQ(
      ResolveBotOverrideTargets(
          bot,
          FromJson<BotOverrideEntry>(
              R"({"at": "contactOverrides/tip|@skin/enable", "value": false})"),
          problem),
      DynamicArray<std::string>{"contactOverrides/arm|tip"});
  // A new pair takes only its own members, as its path does.
  EXPECT_EQ(
      ResolveBotOverrideTargets(
          bot,
          FromJson<BotOverrideEntry>(R"({"at": "contactOverrides/l1|tip/bogus", "value": 1})"),
          problem),
      DynamicArray<std::string>{});
  EXPECT_NE(problem.find("a contact pair has no member \"bogus\""), std::string::npos) << problem;
  EXPECT_EQ(CanonicalBotOverridePath(bot, "contactOverrides/l1|tip/bogus"), "");
}

TEST_F(ArmTest, PathsAreCanonicalAndCutToWhatAnEntryMayTarget) {
  std::string arm = kArm;
  arm.replace(arm.find(R"("name": "arm",)"), 14, R"("name": "arm", "skin": {}, "contactOverrides": [
    {"linkA": "l2", "linkB": "arm", "enable": true}],
    "cycles": [{"parentLink": 1, "childLink": 3}],)");
  BotPrefab const bot = Bot(arm);
  struct Case {
    std::string path;
    std::string canonical;
    std::string addressable;
  };
  for (Case const& c : std::vector<Case>{
           {"contactOverrides/@skin|l2/enable",
            "contactOverrides/arm|l2/enable",
            "contactOverrides/arm|l2/enable"},
           // A pair the block would create.
           {"contactOverrides/tip|@skin/enable",
            "contactOverrides/arm|tip/enable",
            "contactOverrides/arm|tip/enable"},
           // Set whole, as DiffBotOverrides writes a new skin pair.
           {"contactOverrides/@skin|tip", "contactOverrides/arm|tip", "contactOverrides/arm|tip"},
           {"contactOverrides/tip|nope/enable", "", ""},
           {"cycles/#0/stiffness", "cycles/#0/stiffness", "cycles"},
           {"joints/j3/maxLimit/2", "joints/j3/maxLimit/2", "joints/j3/maxLimit"},
           // Unset in l1: an entry ends at it.
           {"links/l1/boundarySubsampling/subsamplingDensity", "", "links/l1/boundarySubsampling"},
           {"links/l2/boundarySubsampling/subsamplingDensity",
            "links/l2/boundarySubsampling/subsamplingDensity",
            "links/l2/boundarySubsampling/subsamplingDensity"},
           {"links/l1/name", "links/l1/name", ""},
           {"skinBoneLinks/#0", "skinBoneLinks/#0", ""},
           {"links", "links", ""},
           {"defaultPose", "defaultPose", ""},
           {"defaultPose/j2", "defaultPose/j2", "defaultPose/j2"},
           {"defaultPose/j2/#0", "defaultPose/j2/#0", "defaultPose/j2"},
           // A joint without degrees of freedom has no pose to set.
           {"defaultPose/world_joint", "defaultPose/world_joint", ""},
           {"links/tip/sensors/cam/params",
            "links/tip/sensors/cam/params",
            "links/tip/sensors/cam/params"},
           {"links/l9/mass", "", ""},
           {"links/l*/mass", "", ""},
           // A glob anywhere, even inside a value set whole.
           {"cycles/#0/s*", "", ""}}) {
    EXPECT_EQ(CanonicalBotOverridePath(bot, c.path), c.canonical) << c.path;
    EXPECT_EQ(AddressableBotOverridePath(bot, c.path), c.addressable) << c.path;
  }
  EXPECT_EQ(BotContactPairKey(bot, "tip", "@skin"), "arm|tip");
  EXPECT_EQ(BotContactPairKey(bot, "l2", "l1"), "l1|l2");
  EXPECT_EQ(BotContactPairKey(bot, "l2", ""), "");

  // On a bot without a skin; malformed paths resolve to nothing and never fail.
  BotPrefab const skinless = Bot(kArm);
  EXPECT_EQ(BotContactPairKey(skinless, "@skin", "l1"), "");
  EXPECT_EQ(AddressableBotOverridePath(skinless, "skin/layer"), "");
  for (std::string const path :
       {"contactOverrides/@skin|l1/enable",
        "contactOverrides/l1/enable",
        "contactOverrides/|l1/enable",
        "contactOverrides/l1|/enable",
        "contactOverrides/|",
        "contactOverrides/@skin|@skin",
        "",
        "/",
        "\"",
        "links/\"tip",
        "links//mass",
        "links/#99/mass",
        "joints/#0/name",
        "defaultPose/#0",
        "defaultPose/nope",
        "links/tip/sensors/*",
        "skin/layer"}) {
    EXPECT_EQ(CanonicalBotOverridePath(skinless, path), "") << path;
    EXPECT_EQ(AddressableBotOverridePath(skinless, path), "") << path;
  }
}

TEST(BotOverridesTest, BotFileKeysFoldSpellingsAndSymlinks) {
  EXPECT_EQ(
      CanonicalBotFileKey("/bots/a/../arm.superdex_bot"),
      CanonicalBotFileKey("/bots/arm.superdex_bot"));
  auto const tempDir = CreateTempDirectory("bot_overrides_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / "real" / "arm.superdex_bot", "{}", ExpectOK{});
  std::error_code linked;
  std::filesystem::create_directory_symlink(dir / "real", dir / "link", linked);
  if (linked) {
    GTEST_SKIP() << "no symlinks: " << linked.message();
  }
  EXPECT_EQ(
      CanonicalBotFileKey((dir / "link" / "arm.superdex_bot").generic_string()),
      CanonicalBotFileKey((dir / "real" / "arm.superdex_bot").generic_string()));
}

TEST(BotOverridesTest, PosesFollowTheirJointsByName) {
  BotPrefab bot = Bot(kArm);
  BotPoseByJoint pose = GetBotPoseByJoint(bot);
  EXPECT_EQ(pose, (BotPoseByJoint{{"j1", {0.1_r}}, {"j2", {0.2_r}}, {"j3", {0.3_r}}}));
  bot.joints[FindLinkIndexByName(bot, "l2")].type = ArticulatedJointType::Spherical;
  RebuildBotData(bot, ExpectOK{});
  SetBotPoseByJoint(bot, pose);
  EXPECT_EQ(
      GetBotPoseByJoint(bot),
      (BotPoseByJoint{{"j1", {0.1_r}}, {"j2", {0, 0, 0}}, {"j3", {0.3_r}}}));
  EXPECT_EQ(GetBotJointNumDofs(ArticulatedJointType::Spherical), 3);
  EXPECT_EQ(GetBotJointNumDofs(ArticulatedJointType::Free), 0);
}

TEST(BotOverridesTest, AGlobIsAnUnquotedStepWithAWildcardOrBraces) {
  EXPECT_TRUE(IsBotOverrideGlob("links/*/mass"));
  EXPECT_TRUE(IsBotOverrideGlob("joints/j{1,2}/friction"));
  EXPECT_TRUE(IsBotOverrideGlob("contactOverrides/l?|@skin/enable"));
  EXPECT_FALSE(IsBotOverrideGlob("links/l1/mass"));
  EXPECT_FALSE(IsBotOverrideGlob(R"(links/"a*b"/mass)"));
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
    return superdex::robotics::CheckModBotJson(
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
  EXPECT_EQ(
      check(
          R"([{"Override": {"entries": [{"replace": "a.superdex_bot", "with": "b.superdex_bot"}]}}])"),
      "");
  EXPECT_EQ(
      check(R"([{"Override": {"entries": [{"replace": "a", "with": "b", "op": "Set"}]}}])"),
      "Override entry 0: a replace entry takes no \"at\", \"value\", \"op\" or \"was\"");
  EXPECT_EQ(
      check(R"([{"Override": {"entries": [{"note": "n"}]}}])"),
      "Override entry 0: an entry needs \"at\" or \"replace\"");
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

TEST(BotOverridesTest, RewritingFilePathsChangesOnlyTheFilePathFields) {
  auto entry = FromJson<BotOverrideEntry>(
      R"({"at": "links/l1/sensors/cam.json", "op": "Insert",
          "value": {"params": "cam.json", "type": "cam.json"}})");
  RewriteOverrideFilePaths(entry, [](std::string const& path, SReflect::FieldTypeInfo const&) {
    return path == "cam.json" ? std::string("cameras/cam.json") : std::string();
  });
  auto const parse = [](std::string_view text) {
    return ParseJsonFromString(Span<char const>(text.data(), text.size()), ExpectOK{});
  };
  EXPECT_EQ(
      parse(std::string_view(entry.value.text)),
      parse(R"({"params": "cameras/cam.json", "type": "cam.json"})"));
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

constexpr char const* kBranchPath = "/bots/branch.superdex_bot";

// base -> l1 -> l2 -> tip, and base -> side, with a skin bound to base and side.
constexpr char const* kBranch = R"({
  "name": "branch",
  "joints": [
    {"name": "world", "type": "Hard"},
    {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]},
    {"name": "j2", "type": "Revolute", "axis": [0, 0, 1]},
    {"name": "jt", "type": "Revolute", "axis": [0, 0, 1]},
    {"name": "js", "type": "Revolute", "axis": [0, 0, 1]}
  ],
  "links": [
    {"name": "base"},
    {"name": "l1", "parentLink": 0, "sensors": [{"name": "enc", "type": "E"}]},
    {"name": "l2", "parentLink": 1},
    {"name": "tip", "parentLink": 2},
    {"name": "side", "parentLink": 0,
     "sensors": [{"name": "fused", "type": "C", "inputs": ["../l1/enc"]}]}
  ],
  "defaultPose": [0.1, 0.2, 0.3, 0.4],
  "contactOverrides": [
    {"linkA": "base", "linkB": "tip", "enable": true},
    {"linkA": "l1", "linkB": "side"},
    {"linkA": "branch", "linkB": "tip"}
  ],
  "cycles": [{"parentLink": 3, "childLink": 4}],
  "linearTransmissions": [{"name": "t_drop", "jointIndices": [2, 3]}, {"name": "t_keep", "jointIndices": [1, 4]}],
  "spatialTendons": [{"name": "tendon", "routingElements": [{"type": "Waypoint", "index": 3}]}],
  "skin": {},
  "skinBoneLinks": ["base", "side"]
})";

template <typename T>
std::set<std::string> Names(DynamicArray<T> const& elements) {
  std::set<std::string> names;
  for (auto const& element : elements) {
    names.emplace(element.name);
  }
  return names;
}

std::set<std::string> Pairs(BotPrefab const& bot) {
  std::set<std::string> pairs;
  for (auto const& pair : bot.contactOverrides) {
    pairs.insert(std::string(pair.linkA) + "|" + std::string(pair.linkB));
  }
  return pairs;
}

std::map<std::string, real> PoseByJoint(BotPrefab const& bot) {
  std::map<std::string, real> pose;
  for (size_t k = 0; k < bot._dofIndices.size(); ++k) {
    pose[std::string(bot.joints[bot._dofIndices[k]].name)] = bot.defaultPose[k];
  }
  return pose;
}

struct BranchTest : ::testing::Test {
  BranchTest() {
    loader.files[kBranchPath] = Bot(kBranch);
  }

  // A child of the branch with these modifications (a JSON array).
  Composed ComposeChild(std::string const& mods) {
    loader.files["/bots/child.superdex_bot"] = FromJson<ModBotPrefab>(
        R"({"name": "child", "base": "/bots/branch.superdex_bot", "modifications": )" + mods + "}");
    return Compose("/bots/child.superdex_bot", loader);
  }

  std::string ChildError(std::string const& mods) {
    auto const _ = SuppressLogError();
    return ComposeChild(mods).errorMessage;
  }

  MemoryBotLoader loader;
};

TEST_F(BranchTest, RemoveLinkRemovesASubtreeAndWhatNamesItAndWarnsAboutWhatItDrops) {
  Composed const child = ComposeChild(R"([{"RemoveLink": {"name": "drop", "link": "l2"}}])");
  BotPrefab const& bot = child.bot;
  EXPECT_EQ(Names(bot.links), (std::set<std::string>{"base", "l1", "side"}));
  EXPECT_EQ(Names(bot.joints), (std::set<std::string>{"world", "j1", "js"}));
  EXPECT_EQ(PoseByJoint(bot), (std::map<std::string, real>{{"j1", 0.1_r}, {"js", 0.4_r}}));
  EXPECT_EQ(Pairs(bot), (std::set<std::string>{"l1|side"}));
  EXPECT_TRUE(bot.cycles.empty());
  EXPECT_EQ(Names(bot.linearTransmissions), (std::set<std::string>{"t_keep"}));
  EXPECT_TRUE(bot.spatialTendons.empty());
  std::vector<std::string> warnings;
  for (auto const& issue : child.results.issues) {
    EXPECT_EQ(issue.severity, BotComposeSeverity::Warning);
    warnings.emplace_back(issue.message);
  }
  EXPECT_EQ(
      warnings,
      (std::vector<std::string>{
          R"(RemoveLink [0] "drop": dropped the cycle joint between 'tip' and 'side')",
          R"(RemoveLink [0] "drop": dropped the linear transmission 't_drop')",
          R"(RemoveLink [0] "drop": dropped the spatial tendon 'tendon')"}));

  BotPrefab const leaf = ComposeChild(R"([{"RemoveLink": {"link": "tip"}}])").bot;
  EXPECT_EQ(Names(leaf.links), (std::set<std::string>{"base", "l1", "l2", "side"}));
  EXPECT_EQ(
      PoseByJoint(leaf),
      (std::map<std::string, real>{{"j1", 0.1_r}, {"j2", 0.2_r}, {"js", 0.4_r}}));
}

TEST_F(BranchTest, RemoveLinkErrors) {
  struct Case {
    std::string link;
    std::string error;
  };
  for (Case const& c : std::vector<Case>{
           {"nope", "no link named 'nope'"},
           {"base", "'base' is the root link"},
           {"side", "the skin is bound to link 'side'"},
           {"l1", "sensor 'side/fused' reads '../l1/enc' of a removed link"}}) {
    EXPECT_EQ(
        ChildError(R"([{"RemoveLink": {"name": "drop", "link": ")" + c.link + R"("}}])"),
        "/bots/child.superdex_bot: RemoveLink [0] \"drop\": " + c.error);
  }
}

TEST_F(BranchTest, RenameLinksRenamesEveryReferenceAndTheOverrideUsesTheNewNames) {
  Composed const child = ComposeChild(R"([
    {"RenameLinks": {"renames": [{"from": "l1", "to": "upper"}, {"from": "tip", "to": "hand"},
                                 {"from": "side", "to": "flank"}, {"from": "j2", "to": "elbow"}]}},
    {"Override": {"entries": [{"at": "links/upper/mass", "value": 5},
                              {"at": "joints/elbow/friction/coulomb", "value": 0.5}]}}])");
  ASSERT_EQ(child.errorMessage, "");
  BotPrefab const& bot = child.bot;
  EXPECT_EQ(Names(bot.links), (std::set<std::string>{"base", "upper", "l2", "hand", "flank"}));
  EXPECT_EQ(Names(bot.joints), (std::set<std::string>{"world", "j1", "elbow", "jt", "js"}));
  EXPECT_EQ(Pairs(bot), (std::set<std::string>{"base|hand", "upper|flank", "child|hand"}));
  EXPECT_EQ(bot._skinBoneLinks, (DynamicArray<DynamicString>{"base", "flank"}));
  EXPECT_EQ(Link(bot, "flank").sensors[0].inputs, (DynamicArray<DynamicString>{"../upper/enc"}));
  EXPECT_EQ(Link(bot, "upper").mass, 5_r);
  EXPECT_EQ(Joint(bot, "elbow").friction.coulomb, 0.5_r);
}

TEST_F(BranchTest, RenameLinksRefusesNestedSoftActorName) {
  BotPrefab bot = Bot(kBranch);
  mochi::prefab::NestedSoftActorPrefab soft;
  soft.name = "pad_soft";
  soft.link = "l1";
  bot.nestedSoftActors.push_back(std::move(soft));
  loader.files["/bots/soft_branch.superdex_bot"] = std::move(bot);
  loader.files["/bots/soft_child.superdex_bot"] = FromJson<ModBotPrefab>(R"({
    "name": "soft_child",
    "base": "/bots/soft_branch.superdex_bot",
    "modifications": [{"RenameLinks": {"name": "rn", "renames": [{"from": "tip", "to": "pad_soft"}]}}]
  })");
  auto const _ = SuppressLogError();
  EXPECT_EQ(
      Compose("/bots/soft_child.superdex_bot", loader).errorMessage,
      "/bots/soft_child.superdex_bot: RenameLinks [0] \"rn\": 'pad_soft' is already taken");
}

std::map<std::string, int> LinkSources(ComposeBotResults const& results) {
  std::map<std::string, int> sources;
  for (auto const& source : results.linkSources) {
    sources.emplace(source.link, source.modification);
  }
  return sources;
}

// The source of each link's joint, by link name.
std::map<std::string, int> JointSources(ComposeBotResults const& results) {
  std::map<std::string, int> sources;
  for (auto const& source : results.linkSources) {
    sources.emplace(source.link, source.jointModification);
  }
  return sources;
}

TEST_F(BranchTest, LinkSourcesFollowRenamesRemovalsAndReplacements) {
  // A rename keeps a link's source; a link added under the old name is new.
  Composed const renamed = ComposeChild(R"([
    {"RenameLinks": {"renames": [{"from": "l1", "to": "upper"}]}},
    {"AttachLink": {"parentLinkName": "base", "joint": {"name": "jn", "type": "Hard"},
                    "link": {"name": "l1"}}}])");
  EXPECT_EQ(
      LinkSources(renamed.results),
      (std::map<std::string, int>{
          {"base", -1}, {"upper", -1}, {"l2", -1}, {"tip", -1}, {"side", -1}, {"l1", 1}}));

  // A link removed with its parent is gone, and its name can come back from the base.
  Composed const removed = ComposeChild(R"([
    {"AttachLink": {"parentLinkName": "l2", "joint": {"name": "jt2", "type": "Hard"},
                    "link": {"name": "tool"}}},
    {"RemoveLink": {"link": "l2"}},
    {"RenameLinks": {"renames": [{"from": "l1", "to": "tool"}]}}])");
  EXPECT_EQ(
      LinkSources(removed.results),
      (std::map<std::string, int>{{"base", -1}, {"tool", -1}, {"side", -1}}));

  // Links attached under an attached link, and a link replaced by one with its own name.
  loader.files["/bots/finger.superdex_bot"] = Bot(R"({"name": "finger",
    "joints": [{"name": "w", "type": "Hard"}, {"name": "k", "type": "Revolute", "axis": [0, 0, 1]}],
    "links": [{"name": "root"}, {"name": "pad", "parentLink": 0}], "defaultPose": [0]})");
  Composed const attached = ComposeChild(R"([
    {"AttachLink": {"parentLinkName": "tip", "joint": {"name": "jm", "type": "Hard"},
                    "link": {"name": "mount"}}},
    {"AttachBot": {"parentLinkName": "mount", "prefix": "f_", "path": "/bots/finger.superdex_bot",
                   "joint": {"name": "jf", "type": "Hard"}}},
    {"ReplaceLink": {"linkToReplace": "l2", "link": {"name": "l2"}}}])");
  EXPECT_EQ(
      LinkSources(attached.results),
      (std::map<std::string, int>{{"base", -1}, {"l1", -1}, {"side", -1}, {"l2", 2}}));
  EXPECT_EQ(
      LinkSources(ComposeChild(R"([
    {"AttachLink": {"parentLinkName": "tip", "joint": {"name": "jm", "type": "Hard"},
                    "link": {"name": "mount"}}},
    {"AttachBot": {"parentLinkName": "mount", "prefix": "f_", "path": "/bots/finger.superdex_bot",
                   "joint": {"name": "jf", "type": "Hard"}}}])")
                      .results),
      (std::map<std::string, int>{
          {"base", -1},
          {"l1", -1},
          {"l2", -1},
          {"tip", -1},
          {"side", -1},
          {"mount", 0},
          {"f_root", 1},
          {"f_pad", 1}}));
}

TEST_F(BranchTest, JointAndSkinSourcesNameTheModificationThatHoldsThem) {
  loader.files["/bots/finger.superdex_bot"] = Bot(R"({"name": "finger",
    "joints": [{"name": "w", "type": "Hard"}, {"name": "k", "type": "Revolute", "axis": [0, 0, 1]}],
    "links": [{"name": "root"}, {"name": "pad", "parentLink": 0}], "defaultPose": [0],
    "skin": {}})");
  // A replaced link keeps its joint, held by the mod that attached it; a disabled mod adds nothing.
  Composed const replaced = ComposeChild(R"([
    {"AttachLink": {"parentLinkName": "l1", "joint": {"name": "jm", "type": "Hard"},
                    "link": {"name": "mount"}}},
    {"ReplaceLink": {"linkToReplace": "mount", "link": {"name": "mount2"}}},
    {"ReplaceLink": {"enabled": false, "linkToReplace": "tip", "link": {"name": "tip2"}}}])");
  EXPECT_EQ(LinkSources(replaced.results).at("mount2"), 1);
  EXPECT_EQ(LinkSources(replaced.results).at("tip"), -1);
  EXPECT_EQ(
      JointSources(replaced.results),
      (std::map<std::string, int>{
          {"base", -1}, {"l1", -1}, {"l2", -1}, {"tip", -1}, {"side", -1}, {"mount2", 0}}));
  EXPECT_EQ(replaced.results.skinModification, -1); // The branch's own skin.

  // On an unskinned branch, ReplaceLinkWithBot keeps the replaced link's (renamed) joint for the
  // bot's root and brings in the bot's skin; the bot's other joints are its own file's.
  BotPrefab unskinned = std::get<BotPrefab>(loader.files[kBranchPath]);
  unskinned.skin.reset();
  unskinned._skinBoneLinks.clear();
  unskinned.contactOverrides.clear();
  loader.files[kBranchPath] = unskinned;
  Composed const withBot = ComposeChild(R"([
    {"RenameLinks": {"renames": [{"from": "jt", "to": "j_tip"}]}},
    {"ReplaceLinkWithBot": {"linkToReplace": "tip", "prefix": "f_",
                            "path": "/bots/finger.superdex_bot"}}])");
  ASSERT_EQ(withBot.errorMessage, "");
  EXPECT_EQ(
      LinkSources(withBot.results),
      (std::map<std::string, int>{
          {"base", -1}, {"l1", -1}, {"l2", -1}, {"side", -1}, {"f_root", 1}, {"f_pad", 1}}));
  EXPECT_EQ(
      JointSources(withBot.results),
      (std::map<std::string, int>{
          {"base", -1}, {"l1", -1}, {"l2", -1}, {"side", -1}, {"f_root", -1}, {"f_pad", -1}}));
  EXPECT_EQ(withBot.results.skinModification, 1);
  EXPECT_EQ(ComposeChild(R"([{"AttachSkin": {"name": "s"}}])").results.skinModification, 0);

  // An AttachBot's body holds its mount joint; the attached bot's own joints are its file's.
  Composed const attached = ComposeChild(R"([
    {"AttachBot": {"parentLinkName": "tip", "prefix": "f_", "path": "/bots/finger.superdex_bot",
                   "joint": {"name": "mount", "type": "Hard"}}}])");
  EXPECT_EQ(LinkSources(attached.results).at("f_pad"), 0);
  EXPECT_EQ(JointSources(attached.results).at("f_root"), 0);
  EXPECT_EQ(JointSources(attached.results).at("f_pad"), -1);
}

TEST_F(BranchTest, RenameLinksErrors) {
  struct Case {
    std::string renames;
    std::string error;
  };
  for (Case const& c : std::vector<Case>{
           {R"({"from": "nope", "to": "x"})", "no link or joint named 'nope'"},
           {R"({"from": "l1", "to": ""})", "'l1' is renamed to an empty name"},
           {R"({"from": "l1", "to": "l2"})", "'l2' is already taken"},
           {R"({"from": "l1", "to": "js"})", "'js' is already taken"},
           {R"({"from": "l1", "to": "child"})", "'child' is already taken"},
           {R"({"from": "l1", "to": "a"}, {"from": "l1", "to": "b"})", "'l1' is renamed twice"},
           {R"({"from": "l1", "to": "a"}, {"from": "l2", "to": "a"})",
            "two names are renamed to 'a'"},
           {R"({"from": "l1", "to": "l2"}, {"from": "l2", "to": "l1"})",
            "'l1' and 'l2' swap names"}}) {
    EXPECT_EQ(
        ChildError(R"([{"RenameLinks": {"name": "r", "renames": [)" + c.renames + "]}}]"),
        "/bots/child.superdex_bot: RenameLinks [0] \"r\": " + c.error);
  }
}

constexpr char const* kHandBase = R"({
  "name": "hand",
  "joints": [{"name": "w", "type": "Hard"}, {"name": "fj", "type": "Revolute", "axis": [0, 0, 1]}],
  "links": [{"name": "palm", "mass": 0.2}, {"name": "finger", "parentLink": 0, "mass": 0.1}],
  "defaultPose": [0]
})";

// A mod bot: base, an AttachBot at parent per (prefix, path), then an Override with entries if any.
ModBotPrefab Recipe(
    std::string const& name,
    std::string const& base,
    std::string const& parent,
    std::vector<std::pair<std::string, std::string>> const& attaches,
    std::string const& entries = "") {
  std::string mods;
  for (auto const& [prefix, path] : attaches) {
    mods += std::string(mods.empty() ? "" : ",") + R"({"AttachBot": {"parentLinkName": ")" +
        parent + R"(", "prefix": ")" + prefix + R"(", "path": ")" + path +
        R"(", "joint": {"name": ")" + prefix + R"(joint", "type": "Hard"}}})";
  }
  if (!entries.empty()) {
    mods += std::string(mods.empty() ? "" : ",") + R"({"Override": {"entries": )" + entries + "}}";
  }
  return FromJson<ModBotPrefab>(
      R"({"name": ")" + name + R"(", "base": ")" + base + R"(", "modifications": [)" + mods + "]}");
}

std::string Replace(std::string const& replace, std::string const& with) {
  return R"({"replace": ")" + replace + R"(", "with": ")" + with + R"("})";
}

// T3-shaped: an arm with a hand attached whose own base is another file, children of the arm and
// of the hand's base, and children of the combo.
struct ReplaceTest : ::testing::Test {
  ReplaceTest() {
    loader.files[kArmPath] = Bot(kArm);
    loader.files["/bots/hand_base.superdex_bot"] = Bot(kHandBase);
    loader.files["/bots/hand.superdex_bot"] = Child(
        "hand", "/bots/hand_base.superdex_bot", R"([{"at": "links/palm/mass", "value": 0.3}])");
    loader.files["/bots/combo.superdex_bot"] = FromJson<ModBotPrefab>(R"({
      "name": "combo", "base": "/bots/arm.superdex_bot", "modifications": [{"AttachBot": {
        "name": "hand", "parentLinkName": "tip", "prefix": "h_", "path": "/bots/hand.superdex_bot",
        "joint": {"name": "mount", "type": "Hard"}}}]})");
    loader.files["/bots/arm_sysid.superdex_bot"] = Child(
        "arm",
        kArmPath,
        R"([{"at": "links/l1/mass", "value": 7}, {"at": "links/l2/mass", "value": 8}])");
    loader.files["/bots/arm_v2.superdex_bot"] =
        Child("arm", kArmPath, R"([{"at": "links/l1/mass", "value": 9}])");
    loader.files["/bots/hand_base_sysid.superdex_bot"] = Child(
        "hand",
        "/bots/hand_base.superdex_bot",
        R"([{"at": "joints/fj/friction/coulomb", "value": 0.9}])");
    loader.files["/bots/stand.superdex_bot"] = Bot(
        R"({"name": "stand", "joints": [{"name": "w", "type": "Hard"}], "links": [{"name": "stand"}]})");
    // Two with files that each replace the original inside a shared base.
    loader.files["/bots/arm_mid.superdex_bot"] = Child("arm", kArmPath, "[]");
    for (std::string const side : {"A", "B"}) {
      loader.files["/bots/arm_v2" + side + ".superdex_bot"] = Child(
          "arm",
          "/bots/arm_mid.superdex_bot",
          std::string("[") + kReplaceArm + R"(, {"at": "links/l1/mass", "value": )" +
              (side == "A" ? "9" : "10") + "}]");
      loader.files["/bots/outer" + side + ".superdex_bot"] = Child(
          "outer",
          "/bots/combo.superdex_bot",
          "[" + Replace(kArmPath, "/bots/arm_v2" + side + ".superdex_bot") + "]");
    }
    // A with file whose subtree reaches a file that references the original: X and Y attach the
    // arm, and w attaches s, which attaches Y.
    loader.files["/bots/y.superdex_bot"] =
        Recipe("y", "/bots/stand.superdex_bot", "stand", {{"y_", kArmPath}});
    loader.files["/bots/x.superdex_bot"] =
        Recipe("x", "/bots/stand.superdex_bot", "stand", {{"x_", kArmPath}});
    loader.files["/bots/s.superdex_bot"] =
        Recipe("s", "/bots/stand.superdex_bot", "stand", {{"s_", "/bots/y.superdex_bot"}});
    loader.files["/bots/w.superdex_bot"] =
        Recipe("arm", kArmPath, "tip", {{"w_", "/bots/s.superdex_bot"}});
    loader.files["/bots/sysid_combo.superdex_bot"] = Child(
        "sysid_combo",
        "/bots/combo.superdex_bot",
        std::string("[") + kReplaceArm + "," + kReplaceHand +
            R"(, {"at": "links/h_finger/mass", "value": 0.25}])");
  }

  static constexpr char const* kReplaceArm =
      R"({"replace": "/bots/arm.superdex_bot", "with": "/bots/arm_sysid.superdex_bot"})";
  static constexpr char const* kReplaceHand =
      R"({"replace": "/bots/hand_base.superdex_bot", "with": "/bots/hand_base_sysid.superdex_bot"})";

  // A child of the combo with these entries.
  Composed ComposeTop(std::string const& entries, bool report = false) {
    loader.files["/bots/top.superdex_bot"] = Child("top", "/bots/combo.superdex_bot", entries);
    auto const _ = SuppressLogError();
    return Compose("/bots/top.superdex_bot", loader, report);
  }

  MemoryBotLoader loader;
};

TEST_F(ReplaceTest, AChildBuildsItsParentFromOtherFiles) {
  BotPrefab expected = Compose("/bots/combo.superdex_bot", loader).bot;
  expected.name = "sysid_combo";
  expected.links[FindLinkIndexByName(expected, "l1")].mass = 7;
  expected.links[FindLinkIndexByName(expected, "l2")].mass = 8;
  expected.links[FindLinkIndexByName(expected, "h_finger")].mass = 0.25_r;
  for (auto& joint : expected.joints) {
    if (joint.name == DynamicString("h_fj")) {
      joint.friction.coulomb = 0.9_r;
    }
  }
  Composed const child = Compose("/bots/sysid_combo.superdex_bot", loader);
  EXPECT_EQ(SReflect::ToJsonString(child.bot), SReflect::ToJsonString(expected));
  EXPECT_EQ(Link(child.bot, "h_palm").mass, 0.3_r);
  std::vector<std::pair<std::string, std::string>> applied;
  for (auto const& replacement : child.results.replacements) {
    applied.emplace_back(replacement.replace, replacement.with);
  }
  EXPECT_EQ(
      applied,
      (std::vector<std::pair<std::string, std::string>>{
          {"/bots/arm.superdex_bot", "/bots/arm_sysid.superdex_bot"},
          {"/bots/hand_base.superdex_bot", "/bots/hand_base_sysid.superdex_bot"}}));
  EXPECT_EQ(
      FormatBotChain(child.results.replacements[0].chainLinks),
      "/bots/sysid_combo.superdex_bot -> (base) /bots/combo.superdex_bot -> (base) "
      "/bots/arm.superdex_bot");
}

TEST_F(ReplaceTest, TheOutermostFileWinsAndOneFileComposesTwoWaysInOneBot) {
  loader.files["/bots/outer.superdex_bot"] = Child(
      "outer",
      "/bots/sysid_combo.superdex_bot",
      R"([{"replace": "/bots/arm.superdex_bot", "with": "/bots/arm_v2.superdex_bot"}])");
  Composed const outer = Compose("/bots/outer.superdex_bot", loader);
  EXPECT_EQ(Link(outer.bot, "l1").mass, 9_r);
  EXPECT_EQ(Link(outer.bot, "l2").mass, 2_r); // arm_v2's own base is the stock arm.
  EXPECT_EQ(Joint(outer.bot, "h_fj").friction.coulomb, 0.9_r);
  std::vector<std::string> applied;
  for (auto const& replacement : outer.results.replacements) {
    applied.emplace_back(replacement.with);
  }
  EXPECT_EQ(
      applied,
      (std::vector<std::string>{
          "/bots/arm_v2.superdex_bot", "/bots/hand_base_sysid.superdex_bot"}));

  // A with file's own replacement of the file it replaces does not apply inside it.
  loader.files["/bots/arm_v2_self.superdex_bot"] = Child(
      "arm",
      kArmPath,
      std::string("[") + kReplaceArm + R"(, {"at": "links/l1/mass", "value": 9}])");
  loader.files["/bots/outer_self.superdex_bot"] = Child(
      "outer",
      "/bots/combo.superdex_bot",
      R"([{"replace": "/bots/arm.superdex_bot", "with": "/bots/arm_v2_self.superdex_bot"}])");
  loader.files["/bots/self_rig.superdex_bot"] = FromJson<ModBotPrefab>(R"({
    "name": "rig", "base": "/bots/arm.superdex_bot", "modifications": [
      {"AttachBot": {"parentLinkName": "tip", "prefix": "L_", "path": "/bots/outer_self.superdex_bot",
                     "joint": {"name": "left", "type": "Hard"}}},
      {"AttachBot": {"parentLinkName": "tip", "prefix": "R_", "path": "/bots/arm_v2_self.superdex_bot",
                     "joint": {"name": "right", "type": "Hard"}}}]})");
  Composed const selfRig = Compose("/bots/self_rig.superdex_bot", loader);
  EXPECT_EQ(Link(selfRig.bot, "L_l1").mass, 9_r);
  EXPECT_EQ(Link(selfRig.bot, "L_l2").mass, 2_r);
  EXPECT_EQ(Link(selfRig.bot, "R_l2").mass, 8_r); // Standalone, it is built on arm_sysid.
  applied.clear();
  for (auto const& replacement : selfRig.results.replacements) {
    applied.emplace_back(replacement.with);
  }
  EXPECT_EQ(
      applied,
      (std::vector<std::string>{"/bots/arm_v2_self.superdex_bot", "/bots/arm_sysid.superdex_bot"}));

  loader.files["/bots/rig.superdex_bot"] = Recipe(
      "rig",
      "/bots/stand.superdex_bot",
      "stand",
      {{"L_", "/bots/combo.superdex_bot"}, {"R_", "/bots/sysid_combo.superdex_bot"}});
  BotPrefab const rig = Compose("/bots/rig.superdex_bot", loader).bot;
  EXPECT_EQ(Link(rig, "L_l1").mass, 1_r);
  EXPECT_EQ(Link(rig, "R_l1").mass, 7_r);
  EXPECT_EQ(Joint(rig, "L_h_fj").friction.coulomb, 0_r);
  EXPECT_EQ(Joint(rig, "R_h_fj").friction.coulomb, 0.9_r);
}

TEST_F(ReplaceTest, AttachmentOrderDoesNotChangeTheBotOrTheError) {
  struct Rig {
    std::string path; // Composed with its attaches in each order.
    std::string base;
    std::string parent;
    std::vector<std::pair<std::string, std::string>> attaches;
    std::string entries;
    std::string top; // The file composed.
    bool finite = true;
    std::vector<std::pair<char const*, real>> expectedMasses{};
  };
  std::string const v3 = "/bots/arm_v3.superdex_bot";
  loader.files[v3] = Child("arm", kArmPath, R"([{"at": "links/l2/mass", "value": 3}])");
  loader.files["/bots/top3.superdex_bot"] = Child(
      "top3",
      "/bots/rig3.superdex_bot",
      "[" + Replace(kArmPath, "/bots/arm_v2.superdex_bot") + "]");
  // A with file that attaches a file attaching it back is a cycle however it is reached.
  loader.files["/bots/z.superdex_bot"] =
      Recipe("z", "/bots/stand.superdex_bot", "stand", {{"z_", "/bots/w2.superdex_bot"}});
  loader.files["/bots/w2.superdex_bot"] =
      Recipe("arm", kArmPath, "tip", {{"w_", "/bots/z.superdex_bot"}});
  for (Rig const& rig : std::vector<Rig>{
           // Two with files replacing the original inside a shared base do not share its result.
           {"/bots/ab_rig.superdex_bot",
            kArmPath,
            "tip",
            {{"A_", "/bots/outerA.superdex_bot"}, {"B_", "/bots/outerB.superdex_bot"}},
            "",
            "/bots/ab_rig.superdex_bot",
            true,
            {{"A_l1", 9_r}, {"B_l1", 10_r}, {"A_l2", 2_r}, {"B_l2", 2_r}}},
           // An entry that loses to an outer one does not keep the original inside its own with.
           {"/bots/rig3.superdex_bot",
            "/bots/stand.superdex_bot",
            "stand",
            {{"a_", kArmPath}, {"b_", v3}},
            "[" + Replace(kArmPath, v3) + "]",
            "/bots/top3.superdex_bot",
            true,
            {{"a_l1", 9_r}, {"b_l1", 9_r}, {"b_l2", 3_r}}},
           {"/bots/xy_rig.superdex_bot",
            "/bots/stand.superdex_bot",
            "stand",
            {{"X_", "/bots/x.superdex_bot"}, {"Y_", "/bots/y.superdex_bot"}},
            "[" + Replace(kArmPath, "/bots/w.superdex_bot") + "]",
            "/bots/xy_rig.superdex_bot"},
           {"/bots/xz_rig.superdex_bot",
            "/bots/stand.superdex_bot",
            "stand",
            {{"X_", "/bots/x.superdex_bot"}, {"Z_", "/bots/z.superdex_bot"}},
            "[" + Replace(kArmPath, "/bots/w2.superdex_bot") + "]",
            "/bots/xz_rig.superdex_bot",
            /*finite=*/false}}) {
    std::vector<std::pair<std::string, std::string>> attaches = rig.attaches;
    std::ranges::sort(attaches);
    std::set<std::string> outcomes;
    do {
      loader.files[rig.path] = Recipe("rig", rig.base, rig.parent, attaches, rig.entries);
      auto const _ = SuppressLogError();
      Composed const composed = Compose(rig.top, loader);
      EXPECT_EQ(composed.errorMessage.empty(), rig.finite) << composed.errorMessage;
      for (auto const& [linkName, expectedMass] : rig.expectedMasses) {
        EXPECT_EQ(Link(composed.bot, linkName).mass, expectedMass) << rig.path << "/" << linkName;
      }
      // The chain in an error starts at the attachment reached first, so compare its description.
      outcomes.insert(
          composed.errorMessage.empty()
              ? SReflect::ToJsonString(composed.bot)
              : composed.errorMessage.substr(0, composed.errorMessage.find(':')));
    } while (std::ranges::next_permutation(attaches).found);
    EXPECT_EQ(outcomes.size(), 1) << rig.path << "\n" << *outcomes.begin();
  }
}

TEST(BotOverridesTest, ARecipeReadsOnlyTheBotFilesOfWhatIsEnabled) {
  auto const recipe = FromJson<ModBotPrefab>(R"({"name": "r", "base": "/bots/base.superdex_bot",
    "modifications": [
      {"AttachBot": {"enabled": false, "path": "/bots/off.superdex_bot"}},
      {"AttachBot": {"path": "/bots/hand.superdex_bot"}},
      {"ReplaceLinkWithBot": {"linkToReplace": "l1", "path": "/bots/l1.superdex_bot"}},
      {"Override": {"entries": [
        {"replace": "/bots/arm.superdex_bot", "with": "/bots/arm_sysid.superdex_bot"},
        {"enabled": false, "replace": "/bots/arm.superdex_bot", "with": "/bots/arm_v2.superdex_bot"},
        {"at": "links/l1/mass", "value": 1}]}},
      {"Override": {"enabled": false, "entries": [
        {"replace": "/bots/hand.superdex_bot", "with": "/bots/hand_v2.superdex_bot"}]}}]})");
  EXPECT_EQ(
      GetReferencedBotFiles(recipe),
      (DynamicArray<std::string>{
          "/bots/base.superdex_bot",
          "/bots/hand.superdex_bot",
          "/bots/l1.superdex_bot",
          "/bots/arm_sysid.superdex_bot"}));
}

TEST_F(ReplaceTest, AWithFileMustDescendFromTheFileItReplaces) {
  std::string reason;
  EXPECT_TRUE(IsBotDescendantOf(loader, "/bots/arm_sysid.superdex_bot", kArmPath, reason));
  EXPECT_EQ(reason, "");
  EXPECT_FALSE(IsBotDescendantOf(loader, "/bots/hand_base_sysid.superdex_bot", kArmPath, reason));
  EXPECT_EQ(
      reason,
      "\"/bots/hand_base_sysid.superdex_bot\" is not a child of \"/bots/arm.superdex_bot\"");
}

TEST_F(ReplaceTest, AGlobAReplacementEmptiesIsReportedByReason) {
  // The ancestor's glob reaches the hand's finger, which the replacing hand removes.
  loader.files["/bots/fingered.superdex_bot"] = Child(
      "fingered", "/bots/combo.superdex_bot", R"([{"at": "links/h_fing*/mass", "value": 0.2}])");
  loader.files["/bots/no_finger.superdex_bot"] = FromJson<ModBotPrefab>(R"({
    "name": "hand", "base": "/bots/hand_base.superdex_bot",
    "modifications": [{"RemoveLink": {"link": "finger"}}]})");
  loader.files["/bots/top.superdex_bot"] = Child(
      "top",
      "/bots/fingered.superdex_bot",
      "[" + Replace("/bots/hand_base.superdex_bot", "/bots/no_finger.superdex_bot") + "]");
  for (bool const report : {false, true}) {
    Composed const top = Compose("/bots/top.superdex_bot", loader, report);
    EXPECT_EQ(top.errorMessage, "");
    auto const glob = std::ranges::find(
        top.results.issues, BotComposeIssueReason::GlobMatchesNothing, &BotComposeIssue::reason);
    ASSERT_NE(glob, top.results.issues.end()) << report;
    EXPECT_EQ(std::string(glob->file), "/bots/fingered.superdex_bot");
    EXPECT_EQ(glob->severity, BotComposeSeverity::Warning);
    std::vector<std::pair<std::string, std::string>> links;
    for (auto const& link : glob->chainLinks) {
      links.emplace_back(link.file, link.step);
    }
    EXPECT_EQ(
        links,
        (std::vector<std::pair<std::string, std::string>>{
            {"/bots/top.superdex_bot", ""}, {"/bots/fingered.superdex_bot", "base"}}));
    EXPECT_EQ(
        FormatBotChain(glob->chainLinks),
        "/bots/top.superdex_bot -> (base) /bots/fingered.superdex_bot");
    ASSERT_EQ(top.results.replacements.size(), 1);
    auto const& replaced = top.results.replacements[0];
    ASSERT_FALSE(replaced.chainLinks.empty());
    EXPECT_EQ(std::string(replaced.chainLinks.back().file), "/bots/hand_base.superdex_bot");
    EXPECT_EQ(std::string(replaced.chainLinks.back().step), "base");
  }
}

TEST_F(ReplaceTest, Rules) {
  loader.files["/bots/unused.superdex_bot"] = Bot(kHandBase);
  loader.files["/bots/unused_child.superdex_bot"] =
      Child("unused", "/bots/unused.superdex_bot", "[]");
  loader.files["/bots/top_child.superdex_bot"] = Child("top_child", "/bots/top.superdex_bot", "[]");
  // Children of the arm that bring the declaring file in by attaching it or replacing a bot with
  // it.
  loader.files["/bots/arm_attaches_top.superdex_bot"] =
      Recipe("arm", kArmPath, "tip", {{"t_", "/bots/top.superdex_bot"}});
  loader.files["/bots/arm_replaces_with_top.superdex_bot"] = Child(
      "arm",
      kArmPath,
      "[" + Replace("/bots/hand_base.superdex_bot", "/bots/top.superdex_bot") + "]");
  std::string const prefix = R"(/bots/top.superdex_bot: Override [0] "Overrides": entry 0: )";
  struct Case {
    std::string entry;
    std::string error;
  };
  for (
      Case const& c : std::vector<Case>{
          {R"({"replace": "/bots/arm.superdex_bot", "with": "/bots/hand_base_sysid.superdex_bot"})",
           "\"/bots/hand_base_sysid.superdex_bot\" is not a child of \"/bots/arm.superdex_bot\"\n  | "
           "/bots/arm.superdex_bot"},
          {R"({"replace": "/bots/unused.superdex_bot", "with": "/bots/unused_child.superdex_bot"})",
           "nothing in this bot uses it\n  | /bots/unused.superdex_bot"},
          {R"({"replace": "/bots/arm.superdex_bot", "with": "/bots/top.superdex_bot"})",
           "a bot cannot be replaced with this file or a bot built from it\n  | /bots/arm.superdex_bot"},
          {R"({"replace": "/bots/arm.superdex_bot", "with": "/bots/top_child.superdex_bot"})",
           "a bot cannot be replaced with this file or a bot built from it\n  | /bots/arm.superdex_bot"},
          {R"({"replace": "/bots/arm.superdex_bot", "with": "/bots/arm_attaches_top.superdex_bot"})",
           "a bot cannot be replaced with this file or a bot built from it\n  | /bots/arm.superdex_bot"},
          {R"({"replace": "/bots/arm.superdex_bot", "with": "/bots/arm_replaces_with_top.superdex_bot"})",
           "a bot cannot be replaced with this file or a bot built from it\n  | /bots/arm.superdex_bot"},
          {R"({"replace": "/bots/arm.superdex_bot"})",
           R"(a replace entry needs both "replace" and "with")"},
          {R"({"replace": "/bots/arm.superdex_bot", "with": "/bots/arm_sysid.superdex_bot", "at": "name"})",
           R"(a replace entry takes no "at", "value", "op" or "was")"},
          {R"({"replace": "/bots/arm.superdex_bot", "with": "/bots/arm_sysid.superdex_bot", "op": "Remove"})",
           R"(a replace entry takes no "at", "value", "op" or "was")"},
          {R"({"replace": "/bots/*.superdex_bot", "with": "/bots/arm_sysid.superdex_bot"})",
           "\"replace\" names one file, not a glob"}}) {
    EXPECT_EQ(ComposeTop("[" + c.entry + "]").errorMessage, prefix + c.error) << c.entry;
  }

  // A with file the tree also references directly keeps the original inside it: the probe link
  // it attaches appears once in each copy, not twice.
  std::string const probe = "/bots/arm_probe.superdex_bot";
  loader.files[probe] = Recipe("arm", kArmPath, "tip", {{"p_", "/bots/stand.superdex_bot"}});
  loader.files["/bots/combo2.superdex_bot"] = Recipe("combo2", kArmPath, "tip", {{"v2_", probe}});
  loader.files["/bots/top2.superdex_bot"] =
      Child("top2", "/bots/combo2.superdex_bot", "[" + Replace(kArmPath, probe) + "]");
  Composed const both = Compose("/bots/top2.superdex_bot", loader);
  EXPECT_EQ(both.errorMessage, "");
  for (std::string_view const name : {"p_stand", "v2_p_stand"}) {
    EXPECT_EQ(std::ranges::count(both.bot.links, DynamicString(name), &BotLinkPrefab::name), 1)
        << name;
  }

  // A cycle through a file that declares a replacement is still a cycle.
  loader.files["/bots/ca.superdex_bot"] = Recipe(
      "ca",
      "/bots/stand.superdex_bot",
      "stand",
      {{"a_", kArmPath}, {"b_", "/bots/cb.superdex_bot"}},
      "[" + Replace(kArmPath, "/bots/arm_v2.superdex_bot") + "]");
  loader.files["/bots/cb.superdex_bot"] =
      Recipe("cb", "/bots/stand.superdex_bot", "stand", {{"c_", "/bots/ca.superdex_bot"}});
  {
    auto const _ = SuppressLogError();
    EXPECT_TRUE(Compose("/bots/ca.superdex_bot", loader)
                    .errorMessage.starts_with("Bot files reference each other in a cycle"));
  }

  // Report mode skips a failing entry and applies the rest.
  Composed const report = ComposeTop(
      std::string(
          R"([{"replace": "/bots/unused.superdex_bot", "with": "/bots/unused_child.superdex_bot"}, )") +
          kReplaceArm + "]",
      /*report=*/true);
  EXPECT_EQ(report.errorMessage, "");
  EXPECT_EQ(Link(report.bot, "l1").mass, 7_r);
  ASSERT_EQ(report.results.overrideEntries.size(), 2);
  EXPECT_EQ(report.results.overrideEntries[0].status, BotOverrideStatus::Failed);
  EXPECT_EQ(report.results.overrideEntries[1].status, BotOverrideStatus::Applied);
  ASSERT_EQ(report.results.issues.size(), 1);
  EXPECT_EQ(std::string(report.results.issues[0].message), "nothing in this bot uses it");
  Composed const self = ComposeTop("[" + Replace(kArmPath, "/bots/top.superdex_bot") + "]", true);
  EXPECT_EQ(self.errorMessage, "");
  EXPECT_EQ(self.results.overrideEntries[0].status, BotOverrideStatus::Failed);
  EXPECT_EQ(Link(self.bot, "l1").mass, 1_r);
}

TEST(BotOverridesTest, AReplacementResolvesAgainstItsFileAndIsArchived) {
  auto const tempDir = CreateTempDirectory("bot_overrides_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / kRootMarkerFile, std::string_view{}, ExpectOK{});
  WriteFile(
      dir / "arm" / "arm.superdex_bot",
      R"({"name": "arm", "joints": [{"name": "world", "type": "Hard"}], "links": [{"name": "root"}]})",
      ExpectOK{});
  WriteFile(dir / "arm_sysid" / "paint.glb", "glb", ExpectOK{});
  WriteFile(
      dir / "arm_sysid" / "arm_sysid.superdex_bot",
      R"({"name": "arm", "base": "//arm/arm.superdex_bot", "modifications": [{"Override": {
        "entries": [{"at": "links/root/renderModel", "value": "paint.glb"}]}}]})",
      ExpectOK{});
  WriteFile(
      dir / "combo" / "combo.superdex_bot",
      R"({"name": "combo", "base": "//arm/arm.superdex_bot"})",
      ExpectOK{});
  WriteFile(
      dir / "child" / "child.superdex_bot",
      R"({"name": "child", "base": "//combo/combo.superdex_bot", "modifications": [{"Override": {
        "entries": [{"replace": "//arm/arm.superdex_bot", "with": "//arm_sysid/arm_sysid.superdex_bot"}]}}]})",
      ExpectOK{});
  std::string const childPath = (dir / "child" / "child.superdex_bot").generic_string();
  BotPrefab const child = LoadBotPrefabFromFile(childPath, ExpectOK{});
  EXPECT_TRUE(
      std::filesystem::equivalent(
          std::string(child.links[0].renderModelFile), dir / "arm_sysid" / "paint.glb"));
  std::set<std::filesystem::path> const expected = {
      NormalizeBotPath(childPath),
      NormalizeBotPath(dir / "combo" / "combo.superdex_bot"),
      NormalizeBotPath(dir / "arm" / "arm.superdex_bot"),
      NormalizeBotPath(dir / "arm_sysid" / "arm_sysid.superdex_bot"),
      NormalizeBotPath(dir / "arm_sysid" / "paint.glb")};
  EXPECT_EQ(CollectBotFiles(childPath, ExpectOK{}), expected);
}

TEST(BotOverridesTest, ResolveBotOverrideTargetsRejectsUnrebuiltBot) {
  auto const expectNotRebuilt = [](BotPrefab const& bot, char const* at) {
    std::string problem;
    EXPECT_TRUE(
        ResolveBotOverrideTargets(bot, BotOverrideEntry{.at = at, .value = {"[0.1]"}}, problem)
            .empty());
    EXPECT_NE(problem.find("not rebuilt"), std::string::npos) << at << ": " << problem;
  };
  // 1) Missing RebuildBotData (empty _dofIndices).
  expectNotRebuilt(FromJson<BotPrefab>(kArm), "defaultPose/j1");
  // 2) Rebuilt-then-mutated bot whose _dofIndices holds a stale out-of-range joint index.
  BotPrefab stale = Bot(kArm);
  ASSERT_FALSE(stale._dofIndices.empty());
  stale.joints.pop_back();
  stale.links.pop_back();
  expectNotRebuilt(stale, "defaultPose/*");
}

TEST(BotOverridesTest, ResolveAbstractPatternsMatchesPairedKeysInEitherOrder) {
  BotPrefab bot;
  bot.name = "pair_bot";
  auto& j0 = bot.joints.push_back();
  j0.name = "world";
  j0.type = ArticulatedJointType::Hard;
  auto& j1 = bot.joints.push_back();
  j1.name = "j1";
  j1.type = ArticulatedJointType::Revolute;
  auto& l0 = bot.links.push_back();
  l0.name = "palm";
  l0.parentLink = -1;
  l0.mass = 1.0_r;
  auto& l1 = bot.links.push_back();
  l1.name = "thumb";
  l1.parentLink = 0;
  l1.mass = 0.2_r;
  BotContactOverride co;
  co.linkA = "palm";
  co.linkB = "thumb";
  bot.contactOverrides.push_back(co);

  // Stored key is "palm|thumb"; both reversed literal "thumb|palm" and reversed glob "thumb|*"
  // must resolve to the canonical "contactOverrides/palm|thumb/..." path.
  std::vector<DynamicString> const patterns{
      DynamicString{"contactOverrides/thumb|palm/enable"},
      DynamicString{"contactOverrides/thumb|*/enable"},
  };
  std::string problem;
  auto const resolved = ResolveAbstractPatterns(
      &bot, SReflect::GetTypeInfo<BotPrefab>(), MakeConstSpan(patterns), problem);
  ASSERT_TRUE(problem.empty()) << problem;
  ASSERT_EQ(resolved.size(), 1u);
  EXPECT_EQ(resolved[0], "contactOverrides/palm|thumb/enable");
}

} // namespace
