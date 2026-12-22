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
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_physics/mochi_physics.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <filesystem>
#include <string>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

constexpr std::string_view kMinimalArmBotJson =
    R"({"name":"arm","joints":[{"name":"world","type":"Hard"}],"links":[{"name":"base","parentLink":-1,"mass":1.0,"centerOfMass":[0,0,0],"momentOfInertia":[0.01,0,0,0.01,0,0.01]}]})";

constexpr std::string_view kCubeObj =
    "v 0 0 0\nv 0.1 0 0\nv 0.1 0.1 0\nv 0 0.1 0\n"
    "v 0 0 0.1\nv 0.1 0 0.1\nv 0.1 0.1 0.1\nv 0 0.1 0.1\n"
    "f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\n"
    "f 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

struct TestRuntime {
  Context* ctx = nullptr;
  RoboticsContext* botsCtx = nullptr;
  explicit TestRuntime(uint32_t seed = 0)
      : ctx(CreateContext(seed)), botsCtx(CreateRoboticsContext()) {}
  ~TestRuntime() {
    if (botsCtx != nullptr) {
      DestroyRoboticsContext(botsCtx);
    }
    if (ctx != nullptr) {
      DestroyContext(ctx);
    }
  }
  TestRuntime(TestRuntime const&) = delete;
  TestRuntime& operator=(TestRuntime const&) = delete;
};

void WriteGoldenFittedCombo(
    std::filesystem::path const& dir,
    std::string_view rootJointType,
    std::string_view fittedViscous,
    bool slashSlashBase) {
  auto const baseRef = slashSlashBase ? "//leaf_golden.superdex_bot" : "leaf_golden.superdex_bot";
  auto const leafGolden = dir / "leaf_golden.superdex_bot";
  WriteFile(
      leafGolden,
      std::string(R"({"name":"leaf_golden","abstract":["joints/j1/friction/viscous"],"links":[)") +
          R"({"name":"base","parentLink":-1,"mass":1.0,"centerOfMass":[0,0,0],"momentOfInertia":[0.01,0,0,0.01,0,0.01]},)" +
          R"({"name":"arm","parentLink":0,"mass":0.5,"centerOfMass":[0,0,0],"momentOfInertia":[0.01,0,0,0.01,0,0.01]}],"joints":[)" +
          R"({"name":"world","type":")" + std::string(rootJointType) +
          R"("},{"name":"j1","type":"Revolute","axis":[0,0,1]}]})",
      ExpectOK{});
  FileBotLoader const loader;
  ComposeBotResults res;
  BotPrefab const bot = ComposeBot(leafGolden.generic_string(), loader, true, &res, ExpectOK{});
  DynamicArray<std::string> abs;
  for (DynamicString const& a : res.declaredAbstractPaths) {
    abs.emplace_back(a.c_str(), a.size());
  }
  std::string const hash(ComputePhysicsBotHash(bot, abs, ExpectOK{}).c_str());
  WriteFile(
      dir / "leaf_fitted.superdex_bot",
      std::string(R"({"name":"leaf_fitted","base":")") + baseRef +
          R"(","modifications":[{"Override":{"fit":{"method":"sysid","baseHash":")" + hash +
          R"("},"entries":[{"at":"joints/j1/friction/viscous","value":)" +
          std::string(fittedViscous) + R"(}]}}]})",
      ExpectOK{});
  WriteFile(
      dir / "combo_golden.superdex_bot",
      std::string(R"({"name":"combo_golden","base":")") + baseRef + R"("})",
      ExpectOK{});
}

void SaveReloadAndCheckNoAbsPath(
    std::filesystem::path const& scenePath,
    std::filesystem::path const& resavedPath,
    std::filesystem::path const& forbiddenAbsRoot,
    std::initializer_list<std::string_view> requiredSubstrings,
    BotPrefab& outBot) {
  Error err;
  BotScenePrefab const loaded = LoadBotScenePrefabFromFile(scenePath.generic_string(), err);
  ASSERT_TRUE(err.IsOK()) << err.GetDescription();
  SaveToFile(loaded, resavedPath.generic_string(), err);
  ASSERT_TRUE(err.IsOK()) << err.GetDescription();
  std::string savedText;
  ReadFile(resavedPath, savedText, ExpectOK{});
  EXPECT_EQ(savedText.find(forbiddenAbsRoot.generic_string()), std::string::npos)
      << "SaveToFile leaked absolute path:\n"
      << savedText;
  for (std::string_view needle : requiredSubstrings) {
    EXPECT_NE(savedText.find(needle), std::string::npos) << savedText;
  }
  BotScenePrefab const reloaded = LoadBotScenePrefabFromFile(resavedPath.generic_string(), err);
  ASSERT_TRUE(err.IsOK()) << err.GetDescription();
  ASSERT_EQ(reloaded.bots.size(), 1u);
  outBot = ComposeBotEntry(
      reloaded.bots[0], resavedPath.generic_string(), FileBotLoader{}, true, nullptr, err);
  ASSERT_TRUE(err.IsOK()) << err.GetDescription();
  ASSERT_EQ(outBot.links.size(), 1u);
}

TEST(BotSceneOverrideTest, BaseInheritanceOverridesScopedReplaceAndAbstractSpawnRefusal) {
  auto const tempDir = CreateTempDirectory("bot_scene_override_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});

  // Abstract golden arm + two concrete station-fitted arms (left/right).
  WriteFile(
      dir / "arm_golden.superdex_bot",
      R"({
        "name": "arm_golden",
        "abstract": ["joints/j1/friction/coulomb"],
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0, "centerOfMass": [0, 0, 0], "momentOfInertia": [0.01, 0, 0, 0.01, 0, 0.01]},
          {"name": "l1", "parentLink": 0, "mass": 0.5, "centerOfMass": [0, 0, 0], "momentOfInertia": [0.01, 0, 0, 0.01, 0, 0.01]}
        ]
      })",
      ExpectOK{});
  auto hashGolden = [](std::filesystem::path const& goldenPath) {
    FileBotLoader const loader;
    ComposeBotResults res;
    BotPrefab const bot = ComposeBot(goldenPath.generic_string(), loader, true, &res, ExpectOK{});
    DynamicArray<std::string> abs;
    for (DynamicString const& p : res.declaredAbstractPaths) {
      abs.emplace_back(p.c_str(), p.size());
    }
    return std::string(ComputePhysicsBotHash(bot, abs, ExpectOK{}).c_str());
  };
  std::string const hArm = hashGolden(dir / "arm_golden.superdex_bot");
  WriteFile(
      dir / "arm_fit_L.superdex_bot",
      std::string(R"({
        "name": "arm_fit_L",
        "base": "arm_golden.superdex_bot",
        "modifications": [{"Override": {
          "fit": {"method": "sysid_L", "baseHash": ")") +
          hArm + R"("},
          "entries": [{"at": "joints/j1/friction/coulomb", "value": 0.15}]
        }}]
      })",
      ExpectOK{});
  WriteFile(
      dir / "arm_fit_R.superdex_bot",
      std::string(R"({
        "name": "arm_fit_R",
        "base": "arm_golden.superdex_bot",
        "modifications": [{"Override": {
          "fit": {"method": "sysid_R", "baseHash": ")") +
          hArm + R"("},
          "entries": [{"at": "joints/j1/friction/coulomb", "value": 0.45}]
        }}]
      })",
      ExpectOK{});

  // Abstract Golden twin-arm station template (.superdex_scene) declaring per-unit abstract paths.
  WriteFile(
      dir / "station_golden.superdex_scene",
      R"({
        "abstract": [
          "bots/left/parentFromBot/translation",
          "sensors/overhead_cam/parentFromSensor/translation"
        ],
        "metadata": {"name": "station_golden"},
        "scene": {"baseScene": ""},
        "bots": [
          {
            "name": "left",
            "path": "arm_golden.superdex_bot",
            "parentFromBot": {"translation": [0, -0.5, 0]},
            "controllers": [{"type": "BASIC_JSC_PD", "name": "legacy_ctrl"}]
          },
          {
            "name": "right",
            "path": "arm_golden.superdex_bot",
            "parentFromBot": {"translation": [0, 0.5, 0]}
          }
        ],
        "sensors": [
          {
            "type": "SENSOR_CAMERA",
            "name": "overhead_cam",
            "parentFromSensor": {"translation": [0, 0, 1.0]}
          }
        ]
      })",
      ExpectOK{});

  // Partial station child that satisfies only the camera calibration, leaving left pose
  // unsatisfied.
  WriteFile(
      dir / "station_partial.superdex_scene",
      R"({
        "base": "station_golden.superdex_scene",
        "metadata": {"name": "station_partial"},
        "overrides": [
          {"at": "sensors/overhead_cam/parentFromSensor/translation", "value": [0.05, 0.0, 1.25]}
        ]
      })",
      ExpectOK{});

  // Concrete station child inheriting station_golden.superdex_scene via reflection overrides:
  // - calibrated mount pose on left bot
  // - calibrated extrinsics on overhead_cam
  // - attachment-scoped replace/with binding distinct sysID bots to left vs right
  // - Remove legacy_ctrl and Insert a new wrist_cam sensor
  WriteFile(
      dir / "station_unit01.superdex_scene",
      R"({
        "base": "station_golden.superdex_scene",
        "metadata": {"name": "station_unit01"},
        "overrides": [
          {"replace": "arm_golden.superdex_bot", "with": "arm_fit_L.superdex_bot", "scope": "left"},
          {"replace": "arm_golden.superdex_bot", "with": "arm_fit_R.superdex_bot", "scope": "right"},
          {"at": "bots/left/parentFromBot/translation", "value": [0.02, -0.49, 0.01]},
          {"at": "sensors/overhead_cam/parentFromSensor/translation", "value": [0.05, 0.0, 1.25]},
          {"at": "bots/left/controllers/legacy_ctrl", "op": "Remove"},
          {
            "at": "sensors/side_cam",
            "op": "Insert",
            "value": {"type": "SENSOR_CAMERA", "parentFromSensor": {"translation": [0.5, 0, 0.8]}}
          }
        ]
      })",
      ExpectOK{});

  std::string const goldenPath = (dir / "station_golden.superdex_scene").generic_string();
  std::string const unitPath = (dir / "station_unit01.superdex_scene").generic_string();

  // 1) Abstract scene loads cleanly (Studio opens & stages it), keeps incompleteness in
  //    BotSceneComposeResults (not on the composed prefab), and CheckSpawnable refuses spawn.
  BotSceneComposeResults goldenResults;
  BotScenePrefab const golden = ComposeBotScenePrefab(goldenPath, &goldenResults, ExpectOK{});
  EXPECT_TRUE(golden.abstract.empty());
  EXPECT_FALSE(goldenResults.IsSpawnable());
  EXPECT_EQ(
      goldenResults.unresolvedAbstractPaths,
      (DynamicArray<DynamicString>{
          "bots/left/parentFromBot/translation",
          "sensors/overhead_cam/parentFromSensor/translation"}));
  EXPECT_EQ(golden.bots.size(), 2u);
  {
    std::string detail;
    Error spawnErr;
    CheckSpawnable(goldenResults, detail, spawnErr);
    ASSERT_FALSE(spawnErr.IsOK());
    EXPECT_NE(detail.find("bots/left/parentFromBot/translation"), std::string::npos);
    EXPECT_NE(detail.find("sensors/overhead_cam/parentFromSensor/translation"), std::string::npos);
  }

  // 1b) Partial station satisfies only overhead_cam, leaving left pose unsatisfied.
  {
    BotSceneComposeResults partialResults;
    BotScenePrefab const partial = ComposeBotScenePrefab(
        (dir / "station_partial.superdex_scene").generic_string(), &partialResults, ExpectOK{});
    EXPECT_TRUE(partial.abstract.empty());
    EXPECT_FALSE(partialResults.IsSpawnable());
    EXPECT_EQ(
        partialResults.unresolvedAbstractPaths,
        DynamicArray<DynamicString>{"bots/left/parentFromBot/translation"});
  }

  Context* ctx = CreateContext(0);
  ASSERT_NE(ctx, nullptr);
  MOCHI_DEFER(DestroyContext(ctx));
  RoboticsContext* botsCtx = CreateRoboticsContext();
  ASSERT_NE(botsCtx, nullptr);
  MOCHI_DEFER(DestroyRoboticsContext(botsCtx));
  {
    // LoadBotScene itself does not refuse abstract scenes (Studio staging/preview relies on it).
    BotScene const previewed = LoadBotScene(goldenPath, ctx, botsCtx, ExpectOK{});
    EXPECT_NE(previewed.GetBot("left"), nullptr);
    EXPECT_NE(previewed.GetBot("right"), nullptr);
  }

  // 2) Concrete station child resolves base + overrides + scoped replace/with cleanly.
  BotSceneComposeResults unitResults;
  BotScenePrefab const unit = ComposeBotScenePrefab(unitPath, &unitResults, ExpectOK{});
  EXPECT_TRUE(unit.abstract.empty());
  EXPECT_TRUE(unitResults.unresolvedAbstractPaths.empty());
  EXPECT_TRUE(unitResults.IsSpawnable());
  CheckSpawnable(unitResults, ExpectOK{});
  EXPECT_EQ(std::string(unit.metadata.name), "station_unit01");
  ASSERT_EQ(unit.bots.size(), 2u);
  EXPECT_TRUE(
      std::filesystem::equivalent(std::string(unit.bots[0].path), dir / "arm_fit_L.superdex_bot"));
  EXPECT_TRUE(
      std::filesystem::equivalent(std::string(unit.bots[1].path), dir / "arm_fit_R.superdex_bot"));
  EXPECT_NEAR(unit.bots[0].parentFromBot.GetTranslation()[0], 0.02_r, 1e-6_r);
  EXPECT_NEAR(unit.bots[0].parentFromBot.GetTranslation()[1], -0.49_r, 1e-6_r);
  EXPECT_NEAR(unit.bots[0].parentFromBot.GetTranslation()[2], 0.01_r, 1e-6_r);
  EXPECT_TRUE(unit.bots[0].controllers.empty());
  ASSERT_EQ(unit.sensors.size(), 2u);
  EXPECT_EQ(std::string(unit.sensors[0].name), "overhead_cam");
  EXPECT_NEAR(unit.sensors[0].parentFromSensor.GetTranslation()[2], 1.25_r, 1e-6_r);
  EXPECT_EQ(std::string(unit.sensors[1].name), "side_cam");
  EXPECT_NEAR(unit.sensors[1].parentFromSensor.GetTranslation()[0], 0.5_r, 1e-6_r);

  // 3) Concrete scene spawns cleanly in Mochi with distinct fitted left/right bots.
  BotScene const spawned = LoadBotScene(unitPath, ctx, botsCtx, ExpectOK{});
  EXPECT_NE(spawned.GetBot("left"), nullptr);
  EXPECT_NE(spawned.GetBot("right"), nullptr);

  // 4) CollectBotSceneFiles includes both the child scene and its inherited base scene.
  auto const sceneFiles = CollectBotSceneFiles(dir / "station_unit01.superdex_scene", ExpectOK{});
  EXPECT_TRUE(sceneFiles.contains(NormalizeBotPath(goldenPath)));
  EXPECT_TRUE(sceneFiles.contains(NormalizeBotPath(unitPath)));
}

TEST(BotSceneOverrideTest, InheritanceErrorsMaxNestingAndLegacyInsert) {
  auto const tempDir = CreateTempDirectory("bot_scene_errors_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
  WriteFile(dir / "arm.superdex_bot", kMinimalArmBotJson, ExpectOK{});
  WriteFile(dir / "other.superdex_bot", kMinimalArmBotJson, ExpectOK{});
  WriteFile(
      dir / "base.superdex_scene",
      R"({"metadata":{"name":"base"},"bots":[{"name":"left","path":"arm.superdex_bot"}]})",
      ExpectOK{});
  WriteFile(dir / "cyc_a.superdex_scene", R"({"base":"cyc_b.superdex_scene"})", ExpectOK{});
  WriteFile(dir / "cyc_b.superdex_scene", R"({"base":"cyc_a.superdex_scene"})", ExpectOK{});

  struct BadSceneCase {
    char const* file;
    char const* json;
    char const* expectedSubstr;
    bool fromIssue = false;
  };
  constexpr BadSceneCase kCases[] = {
      {"cyc_a.superdex_scene", nullptr, "cycle", false},
      {"base_body.superdex_scene",
       R"({"base":"base.superdex_scene","sensors":[{"type":"SENSOR_CAMERA","name":"extra"}]})",
       "may only set metadata",
       false},
      {"bad_path.superdex_scene",
       R"({"base":"base.superdex_scene","overrides":[{"at":"bots/missing/hasGravity","value":false}]})",
       "",
       false},
      {"bad_replace_nomatch.superdex_scene",
       R"({"base":"base.superdex_scene","overrides":[{"replace":"other.superdex_bot","with":"other.superdex_bot"}]})",
       "",
       false},
      {"bad_replace_missing_with.superdex_scene",
       R"({"base":"base.superdex_scene","overrides":[{"replace":"arm.superdex_bot","with":"typo_missing.superdex_bot"}]})",
       "not found",
       true},
  };
  auto const suppressErr = SuppressLogError();
  for (auto const& c : kCases) {
    if (c.json != nullptr) {
      WriteFile(dir / c.file, std::string_view{c.json}, ExpectOK{});
    }
    BotSceneComposeResults res;
    Error err;
    (void)ComposeBotScenePrefab((dir / c.file).generic_string(), &res, err);
    ASSERT_FALSE(err.IsOK()) << c.file;
    if (c.fromIssue) {
      ASSERT_FALSE(res.issues.empty()) << c.file;
      EXPECT_NE(std::string(res.issues.front().message).find(c.expectedSubstr), std::string::npos)
          << c.file << ": " << res.issues.front().message.c_str();
    } else if (c.expectedSubstr[0] != '\0') {
      EXPECT_NE(std::string(err.GetDescription()).find(c.expectedSubstr), std::string::npos)
          << c.file << ": " << err.GetDescription();
    }
  }

  // Malformed value JSON (in-memory via unified ApplyOverrides)
  {
    BotScenePrefab scene =
        LoadBotScenePrefabFromFile((dir / "base.superdex_scene").generic_string(), ExpectOK{});
    BotOverrideEntry bad{.at = "bots/left/hasGravity", .value = {"{bad_json"}};
    ComposeBotResults ovRes;
    Error err;
    ApplyOverrides(scene, MakeSingletonConstSpan(bad), {}, &ovRes, err);
    EXPECT_FALSE(err.IsOK());
    ASSERT_EQ(ovRes.overrideEntries.size(), 1u);
    EXPECT_EQ(ovRes.overrideEntries[0].status, BotOverrideStatus::Failed);
    EXPECT_FALSE(ovRes.issues.empty());
  }

  // Nesting depth > 16 fails loudly
  WriteFile(dir / "chain_0.superdex_scene", R"({"metadata":{"name":"c0"}})", ExpectOK{});
  for (int i = 1; i <= 17; ++i) {
    WriteFile(
        dir / ("chain_" + std::to_string(i) + ".superdex_scene"),
        R"({"base":"chain_)" + std::to_string(i - 1) + R"(.superdex_scene"})",
        ExpectOK{});
  }
  {
    Error err;
    (void)LoadBotScenePrefabFromFile((dir / "chain_17.superdex_scene").generic_string(), err);
    ASSERT_FALSE(err.IsOK());
    EXPECT_NE(std::string(err.GetDescription()).find("too deeply"), std::string::npos);
  }

  // Inserted bot and sensor entries with legacy translation fold into parentFrom*.
  WriteFile(
      dir / "child_legacy_insert.superdex_scene",
      R"({"base":"base.superdex_scene","overrides":[
        {"op":"Insert","at":"bots/extra_arm","value":{"name":"extra_arm","path":"arm.superdex_bot","translation":[1.0,2.0,3.0]}},
        {"op":"Insert","at":"sensors/overhead_cam","value":{"name":"overhead_cam","type":"SENSOR_CAMERA","translation":[0.5,-0.5,1.5]}}
      ]})",
      ExpectOK{});
  BotScenePrefab const loaded = LoadBotScenePrefabFromFile(
      (dir / "child_legacy_insert.superdex_scene").generic_string(), ExpectOK{});
  auto const botIt =
      std::ranges::find_if(loaded.bots, [](BotEntry const& b) { return b.name == "extra_arm"; });
  ASSERT_NE(botIt, loaded.bots.end());
  EXPECT_NEAR(botIt->parentFromBot.GetTranslation()[0], 1.0_r, 1e-6_r);
  EXPECT_NEAR(botIt->parentFromBot.GetTranslation()[1], 2.0_r, 1e-6_r);
  EXPECT_NEAR(botIt->parentFromBot.GetTranslation()[2], 3.0_r, 1e-6_r);
  auto const sensorIt = std::ranges::find_if(
      loaded.sensors, [](SceneSensorEntry const& s) { return s.name == "overhead_cam"; });
  ASSERT_NE(sensorIt, loaded.sensors.end());
  EXPECT_NEAR(sensorIt->parentFromSensor.GetTranslation()[0], 0.5_r, 1e-6_r);
  EXPECT_NEAR(sensorIt->parentFromSensor.GetTranslation()[1], -0.5_r, 1e-6_r);
  EXPECT_NEAR(sensorIt->parentFromSensor.GetTranslation()[2], 1.5_r, 1e-6_r);
}

TEST(BotSceneOverrideTest, CrossDirectoryFilePathAndPartialStructMergeKeepRotation) {
  auto const tempDir = CreateTempDirectory("bot_scene_cross_dir_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
  std::filesystem::create_directories(dir / "base_dir");
  std::filesystem::create_directories(dir / "station_dir");
  WriteFile(dir / "base_dir" / "arm.superdex_bot", kMinimalArmBotJson, ExpectOK{});
  WriteFile(
      dir / "station_dir" / "arm_station.superdex_bot",
      R"({"name":"arm_station","base":"//base_dir/arm.superdex_bot"})",
      ExpectOK{});
  WriteFile(
      dir / "base_dir" / "golden.superdex_scene",
      R"({"bots":[{"name":"left","path":"arm.superdex_bot","parentFromBot":{"translation":[0,0,0],"rotation":[0,0,0.70710678,0.70710678]}}]})",
      ExpectOK{});
  WriteFile(
      dir / "station_dir" / "unit.superdex_scene",
      R"({"base":"//base_dir/golden.superdex_scene","overrides":[
        {"at":"bots/left/path","value":"arm_station.superdex_bot"},
        {"at":"bots/left/parentFromBot","value":{"translation":[0.25,-0.5,0.1]}}
      ]})",
      ExpectOK{});

  BotScenePrefab const unit = LoadBotScenePrefabFromFile(
      (dir / "station_dir" / "unit.superdex_scene").generic_string(), ExpectOK{});
  ASSERT_EQ(unit.bots.size(), 1u);
  EXPECT_TRUE(
      std::filesystem::equivalent(
          std::string(unit.bots[0].path), dir / "station_dir" / "arm_station.superdex_bot"));
  EXPECT_NEAR(unit.bots[0].parentFromBot.GetTranslation()[0], 0.25_r, 1e-6_r);
  auto const rot = unit.bots[0].parentFromBot.GetRotation().ToReal4();
  EXPECT_NEAR(rot[2], 0.70710678_r, 1e-5_r);
  EXPECT_NEAR(rot[3], 0.70710678_r, 1e-5_r);
}

TEST(BotSceneOverrideTest, UnifiedEngineProvidesGlobsShadowingOverlapAndReportModeOnScenes) {
  TempDirCleanup const tempDir = CreateTempDirectory("bot_scene_unified_engine", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".bots_root", "", ExpectOK{});
  WriteFile(
      dir / "arm.superdex_bot",
      R"({"name":"arm","joints":[{"name":"world","type":"Hard"}],"links":[{"name":"base","parentLink":-1,"mass":1.0}]})",
      ExpectOK{});
  WriteFile(
      dir / "base.superdex_scene",
      R"({
    "metadata": {"name": "station_base"},
    "bots": [
      {"name": "left", "path": "arm.superdex_bot", "hasGravity": true},
      {"name": "right", "path": "arm.superdex_bot", "hasGravity": true}
    ],
    "sensors": [
      {"name": "overhead_cam", "type": "SENSOR_CAMERA"},
      {"name": "wrist_cam", "type": "SENSOR_CAMERA"}
    ]
  })",
      ExpectOK{});

  // 1) Globs + literal-shadows-glob + unmatched-glob warning + per-entry results.
  WriteFile(
      dir / "glob_shadow.superdex_scene",
      R"({
    "base": "base.superdex_scene",
    "overrides": [
      {"at": "bots/*/hasGravity", "value": false},
      {"at": "bots/right/hasGravity", "value": true},
      {"at": "sensors/*_cam/parentFromSensor", "value": {"translation": [0, 0, 1.5]}},
      {"at": "sensors/nonexistent_*/parentFromSensor", "value": {"translation": [0, 0, 0]}}
    ]
  })",
      ExpectOK{});
  {
    BotSceneComposeResults res;
    BotScenePrefab const scene = ComposeBotScenePrefab(
        (dir / "glob_shadow.superdex_scene").generic_string(), &res, ExpectOK{});
    ASSERT_EQ(scene.bots.size(), 2u);
    EXPECT_FALSE(scene.bots[0].hasGravity); // left matched glob
    EXPECT_TRUE(scene.bots[1].hasGravity); // right shadowed by literal entry
    for (SceneSensorEntry const& s : scene.sensors) {
      EXPECT_NEAR(s.parentFromSensor.GetTranslation()[2], 1.5_r, 1e-6_r);
    }
    ASSERT_EQ(res.overrideEntries.size(), 4u);
    EXPECT_EQ(res.overrideEntries[0].status, BotOverrideStatus::Applied);
    EXPECT_EQ(res.overrideEntries[0].matches, 2);
    EXPECT_EQ(res.overrideEntries[1].status, BotOverrideStatus::Applied);
    EXPECT_EQ(res.overrideEntries[1].matches, 1);
    EXPECT_EQ(res.overrideEntries[2].status, BotOverrideStatus::Applied);
    EXPECT_EQ(res.overrideEntries[2].matches, 2);
    EXPECT_EQ(res.overrideEntries[3].status, BotOverrideStatus::Applied);
    EXPECT_EQ(res.overrideEntries[3].matches, 0);
    ASSERT_EQ(res.issues.size(), 1u);
    EXPECT_EQ(res.issues[0].severity, BotComposeSeverity::Warning);
    EXPECT_EQ(res.issues[0].reason, BotComposeIssueReason::GlobMatchesNothing);
  }

  // 2) Overlapping non-shadowed literal entries fail in strict mode and fail both in report mode.
  WriteFile(
      dir / "overlap.superdex_scene",
      R"({
    "base": "base.superdex_scene",
    "overrides": [
      {"at": "bots/left/hasGravity", "value": false},
      {"at": "bots/left/hasGravity", "value": true}
    ]
  })",
      ExpectOK{});
  {
    BotSceneComposeResults res;
    Error err;
    (void)ComposeBotScenePrefab((dir / "overlap.superdex_scene").generic_string(), &res, err);
    ASSERT_FALSE(err.IsOK());
    EXPECT_FALSE(res.issues.empty());
  }
  {
    BotSceneComposeResults res;
    res.reportOverrides = true;
    BotScenePrefab const scene =
        ComposeBotScenePrefab((dir / "overlap.superdex_scene").generic_string(), &res, ExpectOK{});
    EXPECT_TRUE(scene.bots[0].hasGravity); // neither conflicting entry applied
    ASSERT_EQ(res.overrideEntries.size(), 2u);
    EXPECT_EQ(res.overrideEntries[0].status, BotOverrideStatus::Failed);
    EXPECT_EQ(res.overrideEntries[1].status, BotOverrideStatus::Failed);
  }

  // 3) Report mode through ComposeBotScenePrefab: bad path + bad replace reported and skipped,
  //    while valid entries apply cleanly with per-entry outcomes and typo hints.
  WriteFile(
      dir / "report_mode.superdex_scene",
      R"({
    "base": "base.superdex_scene",
    "overrides": [
      {"at": "bots/left/hasGravity", "value": false},
      {"at": "bots/left/hasGravit", "value": false},
      {"replace": "arm.superdex_bot", "with": "missing_fit.superdex_bot"},
      {"at": "bots/right/hasGravity", "value": false, "enabled": false}
    ]
  })",
      ExpectOK{});
  {
    BotSceneComposeResults res;
    res.reportOverrides = true;
    BotScenePrefab const scene = ComposeBotScenePrefab(
        (dir / "report_mode.superdex_scene").generic_string(), &res, ExpectOK{});
    EXPECT_FALSE(scene.bots[0].hasGravity);
    EXPECT_TRUE(scene.bots[1].hasGravity); // disabled entry left untouched
    ASSERT_EQ(res.overrideEntries.size(), 4u);
    EXPECT_EQ(res.overrideEntries[0].status, BotOverrideStatus::Applied);
    EXPECT_EQ(res.overrideEntries[1].status, BotOverrideStatus::Failed);
    EXPECT_EQ(res.overrideEntries[2].status, BotOverrideStatus::Failed);
    EXPECT_EQ(res.overrideEntries[3].status, BotOverrideStatus::Disabled);
    bool sawHint = false;
    bool sawNotFound = false;
    for (BotComposeIssue const& issue : res.issues) {
      if (issue.entry == 1 && std::string(issue.hint).find("hasGravity") != std::string::npos) {
        sawHint = true;
      }
      if (issue.entry == 2 && std::string(issue.message).find("not found") != std::string::npos) {
        sawNotFound = true;
      }
    }
    EXPECT_TRUE(sawHint);
    EXPECT_TRUE(sawNotFound);
  }

  // 4) Direct generic ApplyOverrides works on any reflected root type (e.g. BaseSceneParams).
  {
    BaseSceneParams baseParams;
    baseParams.spawnablePrefabs.push_back(PrefabEntry{.name = "table", .path = "a.mochi_scene"});
    baseParams.spawnablePrefabs.push_back(PrefabEntry{.name = "mug", .path = "b.mochi_scene"});
    DynamicArray<BotOverrideEntry> entries;
    entries.push_back(
        BotOverrideEntry{.at = "spawnablePrefabs/*/path", .value = {"\"c.mochi_scene\""}});
    entries.push_back(
        BotOverrideEntry{.at = "spawnablePrefabs/mug/path", .value = {"\"d.mochi_scene\""}});
    ComposeBotResults ovRes;
    ApplyOverrides(baseParams, entries, {}, &ovRes, ExpectOK{});
    EXPECT_EQ(std::string(baseParams.spawnablePrefabs[0].path), "c.mochi_scene");
    EXPECT_EQ(std::string(baseParams.spawnablePrefabs[1].path), "d.mochi_scene");
    ASSERT_EQ(ovRes.overrideEntries.size(), 2u);
    EXPECT_EQ(ovRes.overrideEntries[0].matches, 2);
    EXPECT_EQ(ovRes.overrideEntries[1].matches, 1);
  }

  // 5) Calling ApplyOverrides with a replace/with entry and default OverrideOptions{} (no
  //    applyReplace hook and callerHandlesReplace=false) fails loudly instead of silently skipping.
  {
    BotScenePrefab scene;
    scene.bots.push_back(BotEntry{.name = "left", .path = "arm.superdex_bot"});
    DynamicArray<BotOverrideEntry> entries;
    entries.push_back(
        BotOverrideEntry{.replace = "arm.superdex_bot", .with = "arm_fit.superdex_bot"});
    ComposeBotResults ovRes;
    Error err;
    ApplyOverrides(scene, entries, {}, &ovRes, err);
    ASSERT_FALSE(err.IsOK());
    ASSERT_EQ(ovRes.overrideEntries.size(), 1u);
    EXPECT_EQ(ovRes.overrideEntries[0].status, BotOverrideStatus::Failed);
    ASSERT_FALSE(ovRes.issues.empty());
    EXPECT_NE(std::string(ovRes.issues[0].message).find("replace handler"), std::string::npos);
  }
}

TEST(BotSceneOverrideTest, ComposeBotEntryAppliesOverridesAndWeldRootExactlyOnce) {
  auto const tempDir = CreateTempDirectory("compose_bot_entry_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
  WriteGoldenFittedCombo(dir, "Free", "0.42", /*slashSlashBase=*/true);

  std::filesystem::path const scenePath = dir / "station.superdex_scene";
  WriteFile(
      scenePath,
      R"({"bots":[{"name":"robot","path":"//combo_golden.superdex_bot","weldRoot":true,"overrides":[
        {"replace":"//leaf_golden.superdex_bot","with":"//leaf_fitted.superdex_bot"},
        {"at":"links/arm/sensors/probe","op":"Insert","value":{"name":"probe","type":"SENSOR_LINK_CONTACT_FORCE"}}
      ]}]})",
      ExpectOK{});

  BotSceneComposeResults sceneRes;
  BotScenePrefab const scene =
      ComposeBotScenePrefab(scenePath.generic_string(), &sceneRes, ExpectOK{});
  ASSERT_EQ(scene.bots.size(), 1u);

  // 1) ComposeBotEntry applies replace/with, Insert override, and weldRoot ONCE.
  ComposeBotResults botRes;
  BotPrefab const composed =
      ComposeBotEntry(scene.bots[0], scenePath.generic_string(), true, &botRes, ExpectOK{});
  EXPECT_TRUE(botRes.IsSpawnable());
  EXPECT_EQ(composed.joints[0].type, ArticulatedJointType::Hard);
  EXPECT_NEAR(static_cast<double>(composed.joints[1].friction.viscous), 0.42, 1e-6);
  ASSERT_EQ(composed.links[1].sensors.size(), 1u);
  EXPECT_EQ(std::string(composed.links[1].sensors[0].name), "probe");

  // Re-applying BotEntry::overrides a second time MUST fail (Insert duplicate key).
  {
    auto const suppress = SuppressLogError();
    BotPrefab copy = composed;
    Error dupErr;
    ApplyBotOverrides(
        copy, MakeConstSpan(scene.bots[0].overrides), scenePath.generic_string(), nullptr, dupErr);
    EXPECT_FALSE(dupErr.IsOK());
  }

  DynamicArray<DynamicString> const depFiles =
      CollectBotEntryFiles(scene.bots[0], scenePath.generic_string(), ExpectOK{});
  EXPECT_TRUE(std::ranges::any_of(depFiles, [](DynamicString const& f) {
    return std::string_view(f).find("leaf_fitted.superdex_bot") != std::string_view::npos;
  }));

  // 2) LoadBotScene with pre-composed findBotPrefab does NOT re-apply overrides or weldRoot;
  //    standalone LoadBotScene without findBotPrefab composes via ComposeBotEntry ONCE.
  TestRuntime rt;
  std::array<std::string_view, 1> const sel = {"robot"};
  {
    Scene* physScene = rt.ctx->CreateScene("test_lookup");
    MOCHI_DEFER(rt.ctx->DestroyScene(physScene));
    BotPrefab customPrefab = composed;
    customPrefab.joints[0].type = ArticulatedJointType::Free;
    std::string const key(scene.bots[0].path);
    ArticulatedJointType seenRoot = ArticulatedJointType::Hard;
    size_t seenSensors = 0;
    BotScene loaded = LoadBotScene(
        physScene,
        scene,
        scenePath.parent_path().generic_string(),
        MakeConstSpan(sel),
        [&](std::string_view p) -> BotPrefab const* { return p == key ? &customPrefab : nullptr; },
        [&](BotEntry const&, BotPrefab& pf, Error&) {
          seenRoot = pf.joints[0].type;
          seenSensors = pf.links[1].sensors.size();
        },
        rt.ctx,
        rt.botsCtx,
        ExpectOK{});
    ASSERT_NE(loaded.GetBot("robot"), nullptr);
    EXPECT_EQ(seenRoot, ArticulatedJointType::Free);
    EXPECT_EQ(seenSensors, 1u);
  }
  {
    Scene* physScene = rt.ctx->CreateScene("test_standalone");
    MOCHI_DEFER(rt.ctx->DestroyScene(physScene));
    ArticulatedJointType seenRoot = ArticulatedJointType::Free;
    double seenViscous = 0.0;
    size_t seenSensors = 0;
    BotScene loaded = LoadBotScene(
        physScene,
        scenePath.generic_string(),
        MakeConstSpan(sel),
        [&](BotEntry const&, BotPrefab& pf, Error&) {
          seenRoot = pf.joints[0].type;
          seenViscous = static_cast<double>(pf.joints[1].friction.viscous);
          seenSensors = pf.links[1].sensors.size();
        },
        rt.ctx,
        rt.botsCtx,
        ExpectOK{});
    ASSERT_NE(loaded.GetBot("robot"), nullptr);
    EXPECT_EQ(seenRoot, ArticulatedJointType::Hard);
    EXPECT_NEAR(seenViscous, 0.42, 1e-6);
    EXPECT_EQ(seenSensors, 1u);
  }
}

TEST(BotSceneOverrideTest, PlainEntryInAbstractBotOverridesAppearsInBotGoldenDeviations) {
  auto const tempDir = CreateTempDirectory("abstract_bot_overrides_audit", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
  WriteGoldenFittedCombo(dir, "Hard", "0.25", /*slashSlashBase=*/false);

  WriteFile(
      dir / "station_golden.superdex_scene",
      R"({"abstract":["bots/robot/overrides"],"bots":[{"name":"robot","path":"combo_golden.superdex_bot"}]})",
      ExpectOK{});
  auto const concretePath = dir / "station_concrete.superdex_scene";
  WriteFile(
      concretePath,
      R"({"base":"station_golden.superdex_scene","overrides":[{"at":"bots/robot/overrides","value":[
        {"replace":"leaf_golden.superdex_bot","with":"leaf_fitted.superdex_bot"},
        {"at":"links/arm/mass","value":9.0}
      ]}]})",
      ExpectOK{});

  BotSceneComposeResults sceneRes;
  BotScenePrefab const scene =
      ComposeBotScenePrefab(concretePath.generic_string(), &sceneRes, ExpectOK{});
  EXPECT_TRUE(sceneRes.IsSpawnable());
  EXPECT_TRUE(sceneRes.goldenDeviations.empty());
  ASSERT_EQ(scene.bots.size(), 1u);

  ComposeBotResults botRes;
  BotPrefab const composed = ComposeBotEntry(
      scene.bots[0], concretePath.generic_string(), /*validate=*/true, &botRes, ExpectOK{});
  EXPECT_TRUE(botRes.IsSpawnable());
  EXPECT_NEAR(static_cast<double>(*composed.links[1].mass), 9.0, 1e-6);
  EXPECT_TRUE(std::ranges::any_of(botRes.goldenDeviations, [](DynamicString const& dev) {
    return std::string_view(dev) == "links/arm/mass";
  })) << "Plain non-fit entry in abstract bots/<name>/overrides must surface in bot goldenDeviations";
}

TEST(BotSceneOverrideTest, OverrideFilePathsLoadArchiveSaveRelativizeAndTwoRootCompose) {
  // 1) Disk-backed & caller-owned LoadBotScene resolve BotEntry::overrides FilePaths against scene
  // dir.
  {
    auto const tempDir = CreateTempDirectory("bot_scene_override_rel_path", ExpectOK{});
    auto const& dir = tempDir.Path();
    WriteFile(dir / ".superdex_root", std::string_view{}, ExpectOK{});
    std::filesystem::create_directories(dir / "stations" / "bots");
    WriteFile(dir / "stations" / "bots" / "orig.obj", kCubeObj, ExpectOK{});
    WriteFile(dir / "stations" / "custom.obj", kCubeObj, ExpectOK{});
    WriteFile(
        dir / "stations" / "bots" / "arm.superdex_bot",
        R"({"name":"arm","joints":[{"name":"world","type":"Hard"}],"links":[{"name":"base","parentLink":-1,"shape":"orig.obj","mass":1.0}]})",
        ExpectOK{});
    auto const scenePath = dir / "stations" / "st.superdex_scene";
    WriteFile(
        scenePath,
        R"({"metadata":{"name":"rel_override_scene"},"bots":[{"name":"arm","path":"bots/arm.superdex_bot","overrides":[{"at":"links/base/shape","value":"./custom.obj"}]}]})",
        ExpectOK{});
    TestRuntime rt;
    EXPECT_NE(
        LoadBotScene(scenePath.generic_string(), rt.ctx, rt.botsCtx, ExpectOK{}).GetBot("arm"),
        nullptr);
    Scene* const rawScene = rt.ctx->CreateScene("caller_owned_rel");
    ASSERT_NE(rawScene, nullptr);
    EXPECT_NE(
        LoadBotScene(rawScene, scenePath.generic_string(), rt.ctx, rt.botsCtx, ExpectOK{})
            .GetBot("arm"),
        nullptr);
  }

  // 2) SaveToFile relativization + CollectBotSceneFiles + ArchiveBotScene + prefab-only empty
  // scenePath.
  {
    auto tmp = CreateTempDirectory("scene_archive_override_file", ExpectOK{});
    auto const& root = tmp.Path();
    auto const sceneDir = root / "scenes";
    auto const botDir = root / "bots";
    std::filesystem::create_directories(sceneDir);
    std::filesystem::create_directories(botDir);
    WriteFile(root / ".superdex_root", std::string_view{}, ExpectOK{});
    WriteFile(botDir / "orig.obj", kCubeObj, ExpectOK{});
    WriteFile(sceneDir / "custom.obj", kCubeObj, ExpectOK{});
    WriteFile(
        botDir / "arm.superdex_bot",
        R"({"name":"arm","joints":[{"name":"world","type":"Hard"}],"links":[{"name":"base","parentLink":-1,"mass":1.0,"shape":"./orig.obj"}]})",
        ExpectOK{});
    auto const scenePath = sceneDir / "station.superdex_scene";
    WriteFile(
        scenePath,
        R"({"metadata":{"name":"station"},"bots":[{"name":"arm","path":"//bots/arm.superdex_bot","overrides":[{"at":"links/base/shape","value":"./custom.obj"}]}]})",
        ExpectOK{});
    auto const resavedPath = sceneDir / "station_resaved.superdex_scene";
    BotPrefab reloadedBot;
    ASSERT_NO_FATAL_FAILURE(
        SaveReloadAndCheckNoAbsPath(scenePath, resavedPath, root, {"custom.obj"}, reloadedBot));
    EXPECT_EQ(
        std::filesystem::weakly_canonical(std::string(reloadedBot.links[0].shapeFile)),
        std::filesystem::weakly_canonical(sceneDir / "custom.obj"));
    std::filesystem::remove(resavedPath);

    auto const files = CollectBotSceneFiles(scenePath, ExpectOK{});
    EXPECT_TRUE(files.contains(std::filesystem::weakly_canonical(sceneDir / "custom.obj")));
    auto const archivePath = root / "station.superdex_scene_archive";
    ArchiveParams params;
    params.src = DynamicString(scenePath.generic_string());
    params.dst = DynamicString(archivePath.generic_string());
    ArchiveBotScene(params, ExpectOK{});
    std::filesystem::remove_all(sceneDir);
    std::filesystem::remove_all(botDir);
    DynamicString const extractedDir =
        ExtractBotSceneArchiveToCache(archivePath.generic_string(), ExpectOK{});
    DynamicString const extractedScene =
        GetExtractedBotSceneArchiveTarget(extractedDir, ExpectOK{});
    BotScenePrefab const prefab = LoadBotScenePrefabFromFile(extractedScene, ExpectOK{});
    ASSERT_EQ(prefab.bots.size(), 1u);
    BotPrefab const composed = ComposeBotEntry(
        prefab.bots[0], /*scenePath=*/{}, FileBotLoader{}, /*validate=*/true, nullptr, ExpectOK{});
    ASSERT_EQ(composed.links.size(), 1u);
    EXPECT_TRUE(std::string_view(composed.links[0].shapeFile).ends_with("custom.obj"));
    EXPECT_TRUE(std::filesystem::exists(std::string(composed.links[0].shapeFile)));
  }

  // 3) Two-root scene (@bots -> Root A, relative override mesh ./custom.obj -> Root B) composes
  //    with empty scenePath and through caller-owned LoadBotScene.
  {
    auto const botRootTmp = CreateTempDirectory("two_root_bot", ExpectOK{});
    auto const sceneRootTmp = CreateTempDirectory("two_root_scene", ExpectOK{});
    auto const& botRoot = botRootTmp.Path();
    auto const& sceneRoot = sceneRootTmp.Path();
    WriteFile(botRoot / ".superdex_root", std::string_view{}, ExpectOK{});
    WriteFile(
        sceneRoot / ".superdex_root",
        std::string(R"({"@bots":")") + botRoot.generic_string() + R"("})",
        ExpectOK{});
    WriteFile(botRoot / "orig.obj", kCubeObj, ExpectOK{});
    WriteFile(sceneRoot / "custom.obj", kCubeObj, ExpectOK{});
    WriteFile(
        botRoot / "arm.superdex_bot",
        R"({"name":"arm","joints":[{"name":"world","type":"Hard"}],"links":[{"name":"base","parentLink":-1,"mass":1.0,"shape":"./orig.obj"}]})",
        ExpectOK{});
    auto const scenePath = sceneRoot / "station.superdex_scene";
    WriteFile(
        scenePath,
        R"({"metadata":{"name":"station"},"bots":[{"name":"arm","path":"@bots/arm.superdex_bot","overrides":[{"at":"links/base/shape","value":"./custom.obj"}]}]})",
        ExpectOK{});
    BotScenePrefab const prefab =
        LoadBotScenePrefabFromFile(scenePath.generic_string(), ExpectOK{});
    ASSERT_EQ(prefab.bots.size(), 1u);
    BotPrefab const composed = ComposeBotEntry(
        prefab.bots[0], /*scenePath=*/{}, FileBotLoader{}, /*validate=*/true, nullptr, ExpectOK{});
    ASSERT_EQ(composed.links.size(), 1u);
    EXPECT_EQ(
        std::filesystem::weakly_canonical(std::string(composed.links[0].shapeFile)),
        std::filesystem::weakly_canonical(sceneRoot / "custom.obj"));
    TestRuntime rt;
    Scene* const rawScene = rt.ctx->CreateScene("station");
    ASSERT_NE(rawScene, nullptr);
    EXPECT_NE(
        LoadBotScene(rawScene, prefab, /*rootPath=*/{}, rt.ctx, rt.botsCtx, ExpectOK{})
            .GetBot("arm"),
        nullptr);
  }

  // 4) SaveToFile relativizes replace/with BotOverrideEntry paths and reloads cleanly.
  {
    auto const tempDir = CreateTempDirectory("bot_scene_save_replace_with", ExpectOK{});
    auto const& root = tempDir.Path();
    WriteFile(root / ".superdex_root", std::string_view{}, ExpectOK{});
    auto const botDir = root / "bots";
    auto const sceneDir = root / "scenes";
    std::filesystem::create_directories(botDir);
    std::filesystem::create_directories(sceneDir);
    WriteFile(
        botDir / "leaf_a.superdex_bot",
        R"({"name":"leaf","joints":[{"name":"world","type":"Hard"}],"links":[{"name":"tip","parentLink":-1,"mass":0.5}]})",
        ExpectOK{});
    WriteFile(
        botDir / "leaf_b.superdex_bot",
        R"({"name":"leaf_b","base":"./leaf_a.superdex_bot","modifications":[{"Override":{"entries":[{"at":"links/tip/mass","value":1.75}]}}]})",
        ExpectOK{});
    WriteFile(
        botDir / "combo.superdex_bot",
        R"({"name":"combo","base":"./leaf_a.superdex_bot","modifications":[]})",
        ExpectOK{});
    auto const scenePath = sceneDir / "station.superdex_scene";
    WriteFile(
        scenePath,
        R"({"metadata":{"name":"station"},"bots":[{"name":"combo","path":"//bots/combo.superdex_bot","overrides":[{"replace":"//bots/leaf_a.superdex_bot","with":"//bots/leaf_b.superdex_bot"}]}]})",
        ExpectOK{});
    BotPrefab composed;
    ASSERT_NO_FATAL_FAILURE(SaveReloadAndCheckNoAbsPath(
        scenePath,
        sceneDir / "station_resaved.superdex_scene",
        root,
        {"leaf_a.superdex_bot", "leaf_b.superdex_bot"},
        composed));
    ASSERT_TRUE(composed.links[0].mass.has_value());
    EXPECT_NEAR(*composed.links[0].mass, 1.75_r, 1e-5_r);
  }
}

TEST(BotSceneOverrideTest, DerivedSceneInsertingBotResolvesOverrideFilePathsAgainstDeclaringFile) {
  auto const tmp = CreateTempDirectory("scene_insert_bot_override_paths", ExpectOK{});
  std::filesystem::path const& root = tmp.Path();
  WriteFile(root / kRootMarkerFile, std::string_view{}, ExpectOK{});
  std::filesystem::create_directories(root / "base");
  std::filesystem::create_directories(root / "derived");
  std::filesystem::create_directories(root / "bots");

  WriteFile(
      root / "base" / "empty.superdex_scene",
      std::string(R"({"metadata":{"name":"base"},"bots":[]})"),
      ExpectOK{});
  WriteFile(
      root / "bots" / "arm.superdex_bot",
      std::string(
          R"({"name":"arm","joints":[{"name":"world","type":"Hard"}],"links":[{"name":"base","parentLink":-1,"mass":1.0}]})"),
      ExpectOK{});
  WriteFile(root / "derived" / "x.obj", std::string("v 0 0 0\n"), ExpectOK{});

  // 1) Derived scene inserts bot with relative override file path "./x.obj" -> must resolve against
  //    derived/ even when ComposeBotEntry is called with an empty scenePath.
  std::filesystem::path const derivedScene = root / "derived" / "with_arm.superdex_scene";
  WriteFile(
      derivedScene,
      std::string(R"({
        "base": "//base/empty.superdex_scene",
        "overrides": [{
          "op": "Insert",
          "at": "bots/arm",
          "value": {
            "name": "arm",
            "path": "//bots/arm.superdex_bot",
            "overrides": [{"at": "links/base/shape", "value": "./x.obj"}]
          }
        }]
      })"),
      ExpectOK{});

  Error err;
  BotScenePrefab const loaded = LoadBotScenePrefabFromFile(derivedScene.generic_string(), err);
  ASSERT_TRUE(err.IsOK()) << err.GetDescription();
  ASSERT_EQ(loaded.bots.size(), 1u);
  BotPrefab const composed =
      ComposeBotEntry(loaded.bots[0], "", FileBotLoader{}, true, nullptr, err);
  ASSERT_TRUE(err.IsOK()) << err.GetDescription();
  ASSERT_EQ(composed.links.size(), 1u);
  EXPECT_TRUE(
      std::filesystem::equivalent(
          std::filesystem::path(std::string(composed.links[0].shapeFile)),
          root / "derived" / "x.obj"));

  // 2) Derived scene inserting an OS-absolute override file path must be refused.
  auto const suppress = SuppressLogError();
  std::filesystem::path const absScene = root / "derived" / "with_abs.superdex_scene";
  std::string const absSceneJson = std::string(R"({
        "base": "//base/empty.superdex_scene",
        "overrides": [{
          "op": "Insert",
          "at": "bots/arm",
          "value": {
            "name": "arm",
            "path": "//bots/arm.superdex_bot",
            "overrides": [{"at": "links/base/shape", "value": ")") +
      (root / "derived" / "x.obj").generic_string() + R"("}]
          }
        }]
      })";
  WriteFile(absScene, absSceneJson, ExpectOK{});
  Error absErr;
  (void)LoadBotScenePrefabFromFile(absScene.generic_string(), absErr);
  EXPECT_FALSE(absErr.IsOK());
}

TEST(BotSceneOverrideTest, NestedModBotWithOsAbsoluteOverrideFilePathRefusedDirectlyAndInScene) {
  auto const tmp = CreateTempDirectory("nested_os_abs_override_refusal", ExpectOK{});
  std::filesystem::path const& root = tmp.Path();
  WriteFile(root / kRootMarkerFile, std::string_view{}, ExpectOK{});
  WriteFile(root / "mesh.obj", std::string("v 0 0 0\n"), ExpectOK{});
  WriteFile(
      root / "base.superdex_bot",
      std::string(
          R"({"name":"base","joints":[{"name":"world","type":"Hard"}],"links":[{"name":"base","parentLink":-1,"mass":1.0}]})"),
      ExpectOK{});
  std::filesystem::path const badBot = root / "bad_mod.superdex_bot";
  std::string const badBotJson = std::string(R"({
        "name": "bad_mod",
        "base": "./base.superdex_bot",
        "modifications": [{"Override": {"name": "abs_ov", "entries": [
          {"at": "links/base/shape", "value": ")") +
      (root / "mesh.obj").generic_string() + R"("}
        ]}}]
      })";
  WriteFile(badBot, badBotJson, ExpectOK{});

  auto const suppress = SuppressLogError();
  // 1) Refused directly via ComposeBot.
  {
    Error err;
    (void)ComposeBot(badBot.generic_string(), FileBotLoader{}, true, nullptr, err);
    EXPECT_FALSE(err.IsOK());
  }
  // 2) Refused when mounted as a scene entry's path WITH outer pre-resolved overrides (relaxation
  //    must stay strictly confined to the top-level wrapper at _files.size() == 1).
  {
    BotEntry entry;
    entry.name = "arm";
    entry.path = DynamicString(badBot.generic_string());
    entry.overrides.push_back(BotOverrideEntry{.at = "links/base/mass", .value = {"2.0"}});
    Error err;
    (void)ComposeBotEntry(entry, "", FileBotLoader{}, true, nullptr, err);
    EXPECT_FALSE(err.IsOK());
  }
}

TEST(BotSceneOverrideTest, RootOverridesRecordZeroDeviationsAndNineArgLoadBotSceneValidatesBots) {
  auto const tmp = CreateTempDirectory("scene_root_deviations_and_validation", ExpectOK{});
  std::filesystem::path const& root = tmp.Path();
  WriteFile(root / kRootMarkerFile, std::string_view{}, ExpectOK{});
  WriteFile(root / "empty.mochi_scene", std::string(R"({"actors":{},"scene":{}})"), ExpectOK{});
  WriteFile(root / "arm.superdex_bot", kMinimalArmBotJson, ExpectOK{});

  // 1) Root scene with abstract sensor + own overrides records 0 goldenDeviations, refuses
  //    CheckSpawnable, yet previews via explicit preview LoadBotScene.
  auto const abstractScene = root / "abstract.superdex_scene";
  WriteFile(
      abstractScene,
      R"({"metadata":{"name":"abstract_station"},"scene":{"baseScene":"./empty.mochi_scene"},
        "bots":[{"name":"arm","path":"./arm.superdex_bot"}],"sensors":[{"name":"cam","type":"SENSOR_CAMERA"}],
        "abstract":["sensors/cam/parentFromSensor/translation"],
        "overrides":[{"at":"sensors/cam/parentFromSensor/translation","value":[0.0,0.0,1.0]}]})",
      ExpectOK{});
  {
    BotSceneComposeResults res;
    (void)ComposeBotScenePrefab(abstractScene.generic_string(), &res, ExpectOK{});
    EXPECT_FALSE(res.IsSpawnable());
    EXPECT_TRUE(res.goldenDeviations.empty());
    CheckSpawnable(res, ExpectNotOK{});
  }

  auto const concreteScene = root / "concrete.superdex_scene";
  WriteFile(
      concreteScene,
      R"({"base":"./abstract.superdex_scene","overrides":[{"at":"sensors/cam/parentFromSensor/translation","value":[0.1,0.2,1.0]}]})",
      ExpectOK{});

  TestRuntime rt(1);
  EXPECT_NE(
      LoadBotScene(abstractScene.generic_string(), rt.ctx, rt.botsCtx, ExpectOK{}).GetScene(),
      nullptr);

  // 2) 9-argument LoadBotScene validates botsToInitialize and refuses undeclared bot names.
  {
    auto const suppress = SuppressLogError();
    BotScenePrefab const prefab =
        ComposeBotScenePrefab(concreteScene.generic_string(), nullptr, ExpectOK{});
    Scene* s = rt.ctx->CreateScene("nine_arg_validation");
    ASSERT_NE(s, nullptr);
    MOCHI_DEFER(rt.ctx->DestroyScene(s));
    std::string_view const bogus[] = {"does_not_exist"};
    Error err;
    (void)LoadBotScene(
        s, prefab, root.generic_string(), MakeConstSpan(bogus), {}, {}, rt.ctx, rt.botsCtx, err);
    EXPECT_FALSE(err.IsOK());
    EXPECT_NE(std::string(err.GetDescription()).find("does not declare"), std::string::npos)
        << err.GetDescription();
  }

  // 3) Inherited already-absolute override paths stay intact on sibling edits & non-value
  // subfields;
  //    subdir derived scene resolves relative override FilePaths against its own directory.
  WriteFile(root / "alt_mesh.obj", kCubeObj, ExpectOK{});
  WriteFile(
      root / "parent_file_ov.superdex_scene",
      R"({"metadata":{"name":"parent_file_ov"},"bots":[{"name":"arm","path":"./arm.superdex_bot","overrides":[{"at":"links/base/shape","value":"./alt_mesh.obj"}]}]})",
      ExpectOK{});
  auto const childEditSibling = root / "child_edit_sibling.superdex_scene";
  WriteFile(
      childEditSibling,
      R"({"base":"./parent_file_ov.superdex_scene","overrides":[{"at":"bots/arm/parentFromBot/translation","value":[0.25,0.0,0.0]}]})",
      ExpectOK{});
  BotScenePrefab composed =
      ComposeBotScenePrefab(childEditSibling.generic_string(), nullptr, ExpectOK{});
  ASSERT_EQ(composed.bots.size(), 1u);
  ASSERT_EQ(composed.bots[0].overrides.size(), 1u);
  EXPECT_NE(
      std::string(composed.bots[0].overrides[0].value.text).find("alt_mesh.obj"),
      std::string::npos);
  DynamicString const enabledPath("bots/arm/overrides/0/enabled");
  superdex::robotics::details::ResolveSceneBotEntryOverrideValueFilePaths(
      composed, MakeSingletonConstSpan(enabledPath), childEditSibling.generic_string(), ExpectOK{});

  auto const subDir = root / "sub_station";
  std::filesystem::create_directories(subDir);
  WriteFile(subDir / "sub_mesh.obj", kCubeObj, ExpectOK{});
  auto const subScene = subDir / "derived_file_ov.superdex_scene";
  WriteFile(
      subScene,
      R"({"base":"//parent_file_ov.superdex_scene","overrides":[{"at":"bots/arm/overrides","value":[
        {"at":"links/base/shape","value":"./sub_mesh.obj","note":"derived"},
        {"at":"links/base/shape","value":"./disabled_nonexistent.obj","enabled":false}
      ]}]})",
      ExpectOK{});
  BotScenePrefab const subComposed =
      ComposeBotScenePrefab(subScene.generic_string(), nullptr, ExpectOK{});
  ASSERT_EQ(subComposed.bots.size(), 1u);
  BotPrefab const subBot = ComposeBotEntry(
      subComposed.bots[0], subScene.generic_string(), FileBotLoader{}, true, nullptr, ExpectOK{});
  EXPECT_NE(
      std::string(subBot.links[0].shapeFile).find("sub_station/sub_mesh.obj"), std::string::npos)
      << subBot.links[0].shapeFile;
}

TEST(BotSceneOverrideTest, AuditCounterexamplesMalformedAbstractPartialMergeAndReplacementArchive) {
  auto const tempDir = CreateTempDirectory("bot_scene_audit_p0", ExpectOK{});
  auto const& root = tempDir.Path();
  WriteFile(root / kRootMarkerFile, std::string_view{}, ExpectOK{});
  WriteFile(root / "base.mochi_scene", std::string(R"({"actors":{}})"), ExpectOK{});
  auto const goldenPath = root / "golden_arm.superdex_bot";
  WriteFile(
      goldenPath,
      std::string(R"({
        "name": "golden_arm",
        "abstract": ["joints/j1/friction/coulomb"],
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0},
          {"name": "arm", "parentLink": 0, "mass": 1.0}
        ]
      })"),
      ExpectOK{});
  FileBotLoader const loader;
  ComposeBotResults gRes;
  BotPrefab const gBot = ComposeBot(goldenPath.generic_string(), loader, true, &gRes, ExpectOK{});
  DynamicArray<std::string> gAbs;
  for (DynamicString const& p : gRes.declaredAbstractPaths) {
    gAbs.emplace_back(p.c_str(), p.size());
  }
  std::string const hG(ComputePhysicsBotHash(gBot, gAbs, ExpectOK{}).c_str());
  auto const fittedPath = root / "fitted_arm.superdex_bot";
  WriteFile(
      fittedPath,
      std::string(R"({
        "name": "fitted_arm",
        "base": "./golden_arm.superdex_bot",
        "modifications": [{"Override": {
          "fit": {"method": "sysid", "baseHash": ")") +
          hG + R"("},
          "entries": [{"at": "joints/j1/friction/coulomb", "value": 0.25}]
        }}]
      })",
      ExpectOK{});

  // `"abstract": 42` is a hard parse error (never degrades to a concrete scene).
  auto const badAbstract = root / "bad_abstract.superdex_scene";
  WriteFile(
      badAbstract,
      std::string(R"({
        "abstract": 42,
        "scene": {"baseScene": "./base.mochi_scene"},
        "bots": [{"name": "arm", "path": "./fitted_arm.superdex_bot"}]
      })"),
      ExpectOK{});
  {
    auto const _ = SuppressLogError();
    auto const _w = SuppressLogWarning();
    Error badErr;
    BotSceneComposeResults badRes;
    (void)ComposeBotScenePrefab(badAbstract.generic_string(), &badRes, badErr);
    EXPECT_FALSE(badErr.IsOK());
  }

  // Translation-only partial merge on `bots/arm/parentFromBot` leaves `rotation` unresolved.
  auto const parentScene = root / "parent.superdex_scene";
  WriteFile(
      parentScene,
      std::string(R"({
        "abstract": ["bots/arm/parentFromBot/rotation"],
        "scene": {"baseScene": "./base.mochi_scene"},
        "bots": [{"name": "arm", "path": "./fitted_arm.superdex_bot"}]
      })"),
      ExpectOK{});
  auto const partialScene = root / "partial.superdex_scene";
  WriteFile(
      partialScene,
      std::string(R"({
        "base": "./parent.superdex_scene",
        "overrides": [{"at": "bots/arm/parentFromBot", "value": {"translation": [1.0, 2.0, 3.0]}}]
      })"),
      ExpectOK{});
  {
    BotSceneComposeResults res;
    (void)ComposeBotScenePrefab(partialScene.generic_string(), &res, ExpectOK{});
    EXPECT_FALSE(res.IsSpawnable());
    EXPECT_EQ(
        res.unresolvedAbstractPaths,
        DynamicArray<DynamicString>{"bots/arm/parentFromBot/rotation"});
  }

  // A scene whose bot entry uses enabled replace/with archives, relocates, survives source
  // deletion, and composes cleanly to the fitted child with zero unresolved paths.
  auto const repScene = root / "replace_scene.superdex_scene";
  WriteFile(
      repScene,
      std::string(R"({
        "scene": {"baseScene": "./base.mochi_scene"},
        "bots": [{
          "name": "arm",
          "path": "./golden_arm.superdex_bot",
          "overrides": [{
            "replace": "./golden_arm.superdex_bot",
            "with": "./fitted_arm.superdex_bot"
          }]
        }]
      })"),
      ExpectOK{});
  auto const relocatedDir = CreateTempDirectory("bot_scene_audit_relocated", ExpectOK{});
  auto const archivePath = relocatedDir.Path() / "replace_scene.superdex_scene_archive";
  ArchiveParams ap;
  ap.src = repScene.generic_string();
  ap.dst = archivePath.generic_string();
  ArchiveBotScene(ap, ExpectOK{});

  // Delete ALL original sources before loading the relocated archive.
  std::filesystem::remove_all(root);
  BotSceneComposeResults archSceneRes;
  BotScenePrefab const archPrefab =
      ComposeBotScenePrefab(archivePath.generic_string(), &archSceneRes, ExpectOK{});
  ASSERT_EQ(archPrefab.bots.size(), 1u);
  ComposeBotResults archBotRes;
  BotPrefab const archBot = ComposeBotEntry(
      archPrefab.bots[0], archivePath.generic_string(), loader, true, &archBotRes, ExpectOK{});
  EXPECT_TRUE(archBotRes.IsSpawnable());
  EXPECT_NEAR(archBot.joints[1].friction.coulomb, 0.25_r, 1e-6_r);
}

} // namespace
