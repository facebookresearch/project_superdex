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

#include "test_kinds.h"

#include <superdex_lab/composed_lab.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/run_config.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/control_lowering.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/utils/asset_snapshot.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>

#include <gtest/gtest.h>
#include <mochi_core/utils/log.h>

#if defined(__linux__)
#include <linux/fs.h>
#include <sys/syscall.h>
#endif
#include <filesystem>
#include <set>
#include <string>
#include <string_view>

using namespace mochi;
using namespace mochi::test;
using namespace superdex::lab;
using namespace superdex::robotics;

namespace {

constexpr char const* kBoxObj =
    "v -0.02 -0.02 0\nv 0.02 -0.02 0\nv 0.02 0.02 0\nv -0.02 0.02 0\n"
    "v -0.02 -0.02 0.2\nv 0.02 -0.02 0.2\nv 0.02 0.02 0.2\nv -0.02 0.02 0.2\n"
    "f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8\n";

void WriteText(std::filesystem::path const& path, std::string_view text) {
  WriteFile(path, text, ExpectOK{});
}

DynamicArray<BotOverrideEntry> ParseTestOverrides(std::string const& json) {
  DynamicArray<BotOverrideEntry> out;
  SReflect::FromJsonString(out, json);
  return out;
}

constexpr char const* kSimpleOneJointArmJson =
    R"({"name":"arm","joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"minLimit":[-2,-2,-2],"maxLimit":[2,2,2],"effortLimit":40.0,"velocityLimit":3.0}],"links":[{"name":"base","parentLink":-1,"mass":1.0,"centerOfMass":[0,0,0],"momentOfInertia":[0.01,0,0,0.01,0,0.01]},{"name":"l1","parentLink":0,"mass":0.5,"centerOfMass":[0,0,0.1],"momentOfInertia":[0.01,0,0,0.01,0,0.01]}]})";

SlotBot MakeZeroCalSlot(std::string bot, std::string limits = "{}") {
  SlotBot sb;
  sb.bot = std::move(bot);
  sb.controllerModelSource = "golden_ir";
  sb.gravityCompensated = false;
  sb.hasExplicitGravityCompensated = true;
  sb.endEffectorGravity = false;
  sb.hasExplicitEndEffectorGravity = true;
  sb.controllerCalibration = R"({"mode":"zero"})";
  sb.controllerLimits = std::move(limits);
  return sb;
}

std::string ExpectResolveFailsWith(LabConfig cfg, std::string_view needle) {
  ComposedLabResolution res;
  std::string err;
  EXPECT_FALSE(ResolveComposedLab(cfg, res, err));
  if (!needle.empty()) {
    EXPECT_NE(err.find(needle), std::string::npos) << err;
  }
  return err;
}

struct ScopedLogCapture {
  std::string messages;
  mochi::LogFn prev;
  explicit ScopedLogCapture(bool errorsOnly = false) : prev(mochi::GetLogCallback()) {
    mochi::SetLogCallback(
        [this, errorsOnly](mochi::LogChannel ch, char const* msg, char const*, int) {
          if (msg != nullptr && (!errorsOnly || ch == mochi::LogChannel::Error)) {
            messages += msg;
            messages += '\n';
          }
        });
  }
  ~ScopedLogCapture() {
    mochi::SetLogCallback(prev);
  }
  ScopedLogCapture(ScopedLogCapture const&) = delete;
  ScopedLogCapture& operator=(ScopedLogCapture const&) = delete;
};

int SpawnArmDofs(
    std::function<BotScene(Scene*, Context*, RoboticsContext*)> const& loader,
    char const* sceneName) {
  Context* const ctx = CreateContext(0);
  if (ctx == nullptr) {
    ADD_FAILURE() << "CreateContext returned nullptr";
    return -1;
  }
  Scene* const scene = ctx->CreateScene(sceneName);
  RoboticsContext* const rctx = CreateRoboticsContext();
  int dofs = -1;
  {
    BotScene bs = loader(scene, ctx, rctx);
    Bot* const bot = bs.GetBot("arm_left");
    EXPECT_NE(bot, nullptr);
    if (bot != nullptr) {
      dofs = bot->GetArticulatedActor()->GetNumDofs();
    }
  }
  DestroyRoboticsContext(rctx);
  ctx->DestroyScene(scene);
  DestroyContext(ctx);
  return dofs;
}

struct UnifiedFixture {
  TempDirCleanup tempDir;
  std::filesystem::path dir;
  std::filesystem::path goldenBot;
  std::filesystem::path fittedBot;
  std::filesystem::path goldenScene;
  std::filesystem::path unitScene;
  std::filesystem::path taskFile;

  UnifiedFixture()
      : tempDir(CreateTempDirectory("unified_composed_lab_test", ExpectOK{})), dir(tempDir.Path()) {
    WriteText(dir / ".superdex_root", "");
    WriteText(dir / "mesh.obj", kBoxObj);

    BotLinkPrefab tmpLink;
    tmpLink.name = "arm";
    tmpLink.shapeFile = DynamicString((dir / "mesh.obj").generic_string());
    DynamicString const meshHash = ComputeLinkSourceMeshHash(tmpLink, ExpectOK{});

    WriteText(
        dir / "arm_golden.golden_collision.json",
        std::string(R"({
          "schemaVersion": "golden_collision/1",
          "goldenBot": "arm_golden.superdex_bot",
          "recipe": {},
          "provenance": {
            "generatorVersion": "test/1.0",
            "goldenBot": "arm_golden.superdex_bot",
            "linkTransforms": {},
            "sourceMeshHash": {"base": "xxh3_64:)")
                .append(meshHash.c_str()) +
            std::string(R"(", "arm": "xxh3_64:)").append(meshHash.c_str()) +
            R"("}
          },
          "bodies": [
            {"name": "base_c0", "link": "base", "group": "fixed", "shape": "sphere", "center": [0, 0, 0.05], "radius": 0.04},
            {"name": "arm_c0", "link": "arm", "group": "arm", "shape": "sphere", "center": [0, 0, 0.1], "radius": 0.04}
          ],
          "selfExclusionMode": "pairs",
          "selfExclusions": []
        })");

    goldenBot = dir / "arm_golden.superdex_bot";
    WriteText(
        goldenBot,
        R"({
          "name": "arm_golden",
          "abstract": [
            "joints/j1/friction/viscous",
            "joints/j1/inertia"
          ],
          "controllerCollision": "arm_golden.golden_collision.json",
          "joints": [
            {"name": "world", "type": "Hard"},
            {
              "name": "j1",
              "type": "Revolute",
              "axis": [0, 0, 1],
              "parentLinkFromJoint": {"translation": [0, 0, 0.125]},
              "minLimit": [0, 0, -2.0],
              "maxLimit": [0, 0, 2.0],
              "velocityLimit": 3.5,
              "effortLimit": 50.0,
              "manufacturerArmature": 0.25
            }
          ],
          "links": [
            {
              "name": "base",
              "parentLink": -1,
              "shape": "mesh.obj",
              "mass": 2.0,
              "centerOfMass": [0, 0, 0],
              "momentOfInertia": [0.0625, 0, 0, 0.0625, 0, 0.0625]
            },
            {
              "name": "arm",
              "parentLink": 0,
              "shape": "mesh.obj",
              "mass": 1.5,
              "centerOfMass": [0, 0, 0.25],
              "momentOfInertia": [0.03125, 0, 0, 0.03125, 0, 0.015625]
            }
          ]
        })");

    FileBotLoader rawLoader;
    BotPrefab goldenLoaded = rawLoader.LoadBotPrefab(goldenBot.generic_string(), ExpectOK{});
    RebuildBotData(goldenLoaded, ExpectOK{});
    DynamicString const baseHash = ComputePhysicsBotHash(goldenLoaded, ExpectOK{});

    fittedBot = dir / "arm_unit1.superdex_bot";
    WriteText(
        fittedBot,
        std::string(R"({
          "name": "arm_unit1",
          "base": "arm_golden.superdex_bot",
          "modifications": [{
            "Override": {
              "fit": {"baseHash": ")")
                .append(baseHash.c_str()) +
            R"(", "method": "sysid_v1"},
              "entries": [
                {"at": "joints/j1/friction/viscous", "value": 0.6},
                {"at": "joints/j1/inertia", "value": 0.18}
              ]
            }
          }]
        })");

    goldenScene = dir / "station_golden.superdex_scene";
    WriteText(
        goldenScene,
        R"({
          "metadata": {"name": "station_golden"},
          "abstract": ["bots/arm_left/encoderZeroOffsets"],
          "bots": [{
            "name": "arm_left",
            "path": "arm_golden.superdex_bot",
            "parentFromBot": {"translation": [0, 0, 0.5], "rotation": [0, 0, 0, 1]},
            "initialPose": [0.25],
            "weldRoot": true,
            "encoderZeroOffsets": [{"joint": "j1", "value": 0.02}]
          }],
          "slots": [{
            "name": "left",
            "controlledBots": ["arm_left"]
          }],
          "sceneCollision": [{
            "name": "table",
            "group": "scene",
            "shape": "box",
            "pose": {"translation": [0, 0, 0.0], "rotation": [0, 0, 0, 1]},
            "halfExtents": [0.5, 0.5, 0.05]
          }]
        })");

    unitScene = dir / "station_unit1.superdex_scene";
    WriteText(
        unitScene,
        R"({
          "metadata": {"name": "station_unit1"},
          "base": "station_golden.superdex_scene",
          "overrides": [
            {"replace": "arm_golden.superdex_bot", "with": "arm_unit1.superdex_bot", "scope": "arm_left"},
            {"at": "bots/arm_left/encoderZeroOffsets", "value": [{"joint": "j1", "value": 0.02}]},
            {"at": "bots/arm_left/overrides", "value": [{"at": "links/arm/mass", "value": 1.75}]}
          ]
        })");

    taskFile = dir / "dummy.superdex_task";
    WriteText(taskFile, R"({})");
  }
};

TEST(ComposedLabTest, ResolveEnforcesSpawnCompletenessAuditsOverridesAndLowersModels) {
  UnifiedFixture const fx;

  // 1) Abstract scene opens cleanly (incompleteness lives in BotSceneComposeResults, not on the
  //    composed prefab) while CheckSpawnable and ResolveComposedLab refuse spawn.
  {
    BotSceneComposeResults openedRes;
    BotScenePrefab const opened =
        ComposeBotScenePrefab(fx.goldenScene.generic_string(), &openedRes, ExpectOK{});
    EXPECT_TRUE(opened.abstract.empty());
    EXPECT_FALSE(openedRes.IsSpawnable());
    EXPECT_EQ(
        openedRes.unresolvedAbstractPaths,
        DynamicArray<DynamicString>{"bots/arm_left/encoderZeroOffsets"});
    std::string sceneDetail;
    CheckSpawnable(openedRes, sceneDetail, ExpectNotOK{});
    EXPECT_NE(sceneDetail.find("bots/arm_left/encoderZeroOffsets"), std::string::npos);

    LabConfig abstractCfg;
    abstractCfg.botScene = fx.goldenScene.generic_string();
    abstractCfg.task = fx.taskFile.generic_string();
    abstractCfg.multiAxis = true;
    ComposedLabResolution res;
    std::string err;
    EXPECT_FALSE(ResolveComposedLab(abstractCfg, res, err));
    EXPECT_NE(err.find("bots/arm_left/encoderZeroOffsets"), std::string::npos);
  }

  // 2) Scene whose scene-level calibrations are satisfied, but still referencing an abstract/
  //    unfitted bot, is refused by CheckSpawnable with exact unsatisfied bot abstract paths.
  WriteText(
      fx.dir / "unfitted_unit.superdex_scene",
      R"({
        "base": "station_golden.superdex_scene",
        "overrides": [
          {"at": "bots/arm_left/encoderZeroOffsets", "value": [{"joint": "j1", "value": 0.02}]}
        ]
      })");
  {
    auto const suppressErr = SuppressLogError();
    LabConfig unfittedCfg;
    unfittedCfg.botScene = (fx.dir / "unfitted_unit.superdex_scene").generic_string();
    unfittedCfg.task = fx.taskFile.generic_string();
    unfittedCfg.multiAxis = true;
    ComposedLabResolution res;
    std::string err;
    EXPECT_FALSE(ResolveComposedLab(unfittedCfg, res, err));
    EXPECT_NE(err.find("j1"), std::string::npos);
  }

  // 3) fitted_nominal calibration is refused in ResolveComposedLab.
  {
    LabConfig badCal;
    badCal.botScene = fx.unitScene.generic_string();
    badCal.task = fx.taskFile.generic_string();
    badCal.slots["left"].bot = "arm_left";
    badCal.slots["left"].controllerModelSource = "golden_ir";
    badCal.slots["left"].controllerCalibration = R"({"mode": "fitted_nominal"})";
    badCal.slots["left"].controllerLimits = R"({"velocityLimits": {"j1": 3.0}})";
    ComposedLabResolution res;
    std::string err;
    EXPECT_FALSE(ResolveComposedLab(badCal, res, err));
    EXPECT_NE(err.find("fitted_nominal"), std::string::npos);
  }

  // 4) Full unified resolution: keyed reflection sceneOverrides (individual sceneCollision &
  //    encoderZeroOffsets items) + station BotEntry::overrides + weldRoot +
  //    slot botOverrides + non-duplicated audit scopes + plant-invariant DescribeForControl +
  //    vetted_calibration + velocityEnvelope + golden_collision/1 + collisionPolicy.
  LabConfig cfg;
  cfg.botScene = fx.unitScene.generic_string();
  cfg.task = fx.taskFile.generic_string();
  cfg.sceneOverrides = ParseTestOverrides(
      R"([{"at": "bots/arm_left/parentFromBot", "value": {"translation": [0.2, 0.0, 0.5]}},
          {"at": "bots/arm_left/encoderZeroOffsets/j1/value", "value": 0.07},
          {"at": "sceneCollision/table/halfExtents", "value": [0.75, 0.5, 0.05]}])");
  cfg.collisionPolicy = R"({"include": ["self", "scene"]})";
  SlotBot& left = cfg.slots["left"];
  left.bot = "arm_left";
  left.controllerModelSource = "golden_ir";
  left.botOverrides = ParseTestOverrides(R"([{"at": "joints/j1/effortLimit", "value": 48.0}])");
  left.controllerCalibration =
      R"({"mode": "vetted_calibration", "apparentArmature": {"j1": 0.12}})";
  left.controllerLimits = R"({
    "velocityLimits": {"j1": 3.0},
    "effortLimits": {"j1": 40.0},
    "velocityEnvelope": {
      "positionLower": [-2.0],
      "positionUpper": [2.0],
      "gain": [4.0],
      "offset": [0.1]
    }
  })";

  ComposedLabResolution res;
  std::string err;
  ASSERT_TRUE(ResolveComposedLab(cfg, res, err)) << err;
  EXPECT_TRUE(res.isComposed);
  ASSERT_EQ(res.scenePrefab.bots.size(), 1u);
  EXPECT_NEAR(res.scenePrefab.bots[0].parentFromBot.GetTranslation()[0], 0.2_r, 1e-6_r);
  EXPECT_NEAR(res.scenePrefab.sceneCollision[0].halfExtents[0], 0.75_r, 1e-6_r);
  ASSERT_TRUE(res.botNominalEncoderOffsets.contains("arm_left"));
  EXPECT_DOUBLE_EQ(res.botNominalEncoderOffsets.at("arm_left").at("j1"), 0.07);

  // Clean, non-duplicated audit scopes: "scene", "station:arm_left", "slot:left" (no "bot"
  // entry since arm_unit1.superdex_bot only touched abstract fit paths).
  std::set<std::string> scopes;
  for (GoldenOverrideRecord const& rec : res.goldenOverrides) {
    EXPECT_TRUE(scopes.insert(rec.scope).second) << "Duplicate audit scope: " << rec.scope;
  }
  EXPECT_TRUE(scopes.contains("scene"));
  EXPECT_TRUE(scopes.contains("station:arm_left"));
  EXPECT_TRUE(scopes.contains("slot:left"));
  EXPECT_FALSE(scopes.contains("bot"));
  ASSERT_TRUE(res.slotModels.contains("left"));
  ComposedSlotModel const& sm = res.slotModels.at("left");
  ASSERT_NE(sm.model, nullptr);
  ASSERT_NE(sm.gravityModel, nullptr);
  EXPECT_DOUBLE_EQ(sm.model->PinocchioModel().armature[0], 0.12);
  EXPECT_FALSE(sm.model->Limits().velocityEnvelope.Empty());
  EXPECT_DOUBLE_EQ(sm.description.links[1].mass, 1.75);
  EXPECT_DOUBLE_EQ(sm.description.joints[0].effortLimit, 48.0);
  ASSERT_TRUE(sm.collisionGeometry.has_value());
  EXPECT_FALSE(sm.collisionGeometry->pairs.empty());
  EXPECT_NE(res.BotLookup()(std::string_view(res.scenePrefab.bots[0].path)), nullptr);

  // 5) End-to-end TaskEnv::Create + Reset + Step on the unified composed .superdex_scene +
  //    .superdex_bot (zero URDF I/O, verifying BotLookup + shared RobotModel + encoderZeroOffsets).
  WriteText(
      fx.dir / "unit1_with_env.superdex_scene",
      R"({
        "metadata": {"name": "unit1_with_env"},
        "base": "station_unit1.superdex_scene",
        "overrides": [
          {"at": "bots/arm_left/encoderZeroOffsets/j1/value", "value": 0.05},
          {"at": "bots/arm_left/controllers", "value": [{
            "type": "LAB_JOINT_PD",
            "name": "arm",
            "params": "{\"Kp\": [100.0], \"Kd\": [10.0], \"saturation\": [50.0], \"deadband\": [0.0]}"
          }]}
        ]
      })");
  LabConfig envCfg = cfg;
  envCfg.sceneOverrides.clear();
  envCfg.botScene = (fx.dir / "unit1_with_env.superdex_scene").generic_string();
  envCfg.controlHz = 50;
  envCfg.physicsHz = 200;
  envCfg.episodeS = 0.2;
  envCfg.slots["left"].gravityCompensated = false;
  envCfg.slots["left"].endEffectorGravity = false;
  envCfg.actions.push_back(ActionSpec{.controller = "arm", .scale = {0.1_r}});
  FeatureSpec obs;
  obs.name = "act";
  obs.feature = "action";
  envCfg.observation.push_back(std::move(obs));
  ComposedLabResolution envRes;
  ASSERT_TRUE(ResolveComposedLab(envCfg, envRes, err)) << err;
  ASSERT_TRUE(envRes.botNominalEncoderOffsets.contains("arm_left"));
  EXPECT_DOUBLE_EQ(envRes.botNominalEncoderOffsets.at("arm_left").at("j1"), 0.05);

  Context* const ctx = CreateContext(0);
  ASSERT_NE(ctx, nullptr);
  std::unique_ptr<TaskEnv> env =
      TaskEnv::Create(ctx, envCfg, superdex::lab::test::AllKinds(), ExpectOK{});
  ASSERT_NE(env, nullptr);
  env->Reset(42, ExpectOK{});
  std::array<float, 1> const zeroAction{0.0f};
  env->Step(MakeConstSpan(zeroAction), ExpectOK{});
  env.reset();
  DestroyContext(ctx);
}

TEST(ComposedLabTest, WeldRootOverridesSpawnedBotRootJoint) {
  UnifiedFixture const fx;
  WriteText(
      fx.dir / "arm_free_root.superdex_bot",
      R"({"name":"arm_free_root","base":"arm_unit1.superdex_bot","modifications":[{"Override":{"entries":[{"at":"joints/world/type","value":"Free"}]}}]})");
  auto const writeWeldScene = [&](char const* file, char const* botPath, char const* weld) {
    auto const p = fx.dir / file;
    WriteText(
        p,
        std::string(R"({"metadata":{"name":")") + file +
            R"("},"bots":[{"name":"arm_left","path":")" + botPath +
            R"(","parentFromBot":{"translation":[0,0,0.5],"rotation":[0,0,0,1]},"weldRoot":)" +
            weld + R"(}],"slots":[{"name":"left","controlledBots":["arm_left"]}]})");
    return p;
  };
  auto const weldedScene =
      writeWeldScene("welded_free_bot.superdex_scene", "arm_free_root.superdex_bot", "true");
  auto const freeScene =
      writeWeldScene("unwelded_hard_bot.superdex_scene", "arm_unit1.superdex_bot", "false");

  struct WeldCase {
    std::filesystem::path scenePath;
    ArticulatedJointType expectedRoot;
    int expectedDofs;
  };
  for (WeldCase const& c : {
           WeldCase{weldedScene, ArticulatedJointType::Hard, 1},
           WeldCase{freeScene, ArticulatedJointType::Free, 7},
       }) {
    // 1) Direct LoadBotScene path (Studio / Teleop / Python).
    EXPECT_EQ(
        SpawnArmDofs(
            [&](Scene* s, Context* ctx, RoboticsContext* rctx) {
              return LoadBotScene(s, c.scenePath.generic_string(), ctx, rctx, ExpectOK{});
            },
            "weld_direct"),
        c.expectedDofs);
    // 2) Composed Lab path (ResolveComposedLab -> pre-composed BotLookup -> LoadBotScene).
    LabConfig cfg;
    cfg.botScene = c.scenePath.generic_string();
    cfg.task = fx.taskFile.generic_string();
    cfg.slots["left"] = MakeZeroCalSlot("arm_left", R"({"velocityLimits":{"j1":3.0}})");
    cfg.slots["left"].controllerCalibration =
        R"({"mode":"vetted_calibration","apparentArmature":{"j1":0.12}})";
    ComposedLabResolution res;
    std::string err;
    ASSERT_TRUE(ResolveComposedLab(cfg, res, err)) << err;
    ASSERT_FALSE(res.scenePrefab.bots.empty());
    BotPrefab const* const pref = res.BotLookup()(std::string_view(res.scenePrefab.bots[0].path));
    ASSERT_NE(pref, nullptr);
    ASSERT_FALSE(pref->joints.empty());
    EXPECT_EQ(pref->joints[0].type, c.expectedRoot);
    std::array<std::string_view, 1> const initBots{"arm_left"};
    EXPECT_EQ(
        SpawnArmDofs(
            [&](Scene* s, Context* ctx, RoboticsContext* rctx) {
              return LoadBotScene(
                  s,
                  res.scenePrefab,
                  res.botsRoot,
                  MakeConstSpan(initBots),
                  res.BotLookup(),
                  BotPrefabEdit{},
                  ctx,
                  rctx,
                  ExpectOK{});
            },
            "weld_composed"),
        c.expectedDofs);
  }
}

TEST(ComposedLabTest, SceneOverridesUseUnifiedEngineGlobsPerEntryResultsAndReportMode) {
  UnifiedFixture const fx;
  LabConfig cfg;
  cfg.botScene = fx.unitScene.generic_string();
  cfg.task = fx.taskFile.generic_string();
  cfg.multiAxis = true;
  std::string err;

  // 1) Globs + literal shadowing + disabled entry report exact per-entry outcomes.
  cfg.sceneOverrides = ParseTestOverrides(R"([
    {"at": "bots/*/hasGravity", "value": false},
    {"at": "bots/arm_left/hasGravity", "value": true},
    {"at": "bots/arm_left/hasGravity", "value": false, "enabled": false}
  ])");
  {
    ComposedLabResolution res;
    ASSERT_TRUE(ResolveComposedLab(cfg, res, err)) << err;
    ASSERT_EQ(res.scenePrefab.bots.size(), 1u);
    EXPECT_TRUE(res.scenePrefab.bots[0].hasGravity); // literal shadowed glob
    ASSERT_EQ(res.sceneOverrideEntries.size(), 3u);
    EXPECT_EQ(res.sceneOverrideEntries[0].status, BotOverrideStatus::Applied);
    EXPECT_EQ(res.sceneOverrideEntries[0].matches, 1);
    EXPECT_EQ(res.sceneOverrideEntries[1].status, BotOverrideStatus::Applied);
    EXPECT_EQ(res.sceneOverrideEntries[1].matches, 1);
    EXPECT_EQ(res.sceneOverrideEntries[2].status, BotOverrideStatus::Disabled);
  }

  // 2) Report mode on Lab sceneOverrides skips bad entry with typo hint while applying valid ones.
  cfg.sceneOverrides = ParseTestOverrides(R"([
    {"at": "bots/arm_left/hasGravity", "value": false},
    {"at": "bots/arm_left/hasGravit", "value": true}
  ])");
  {
    ComposedLabResolution strictRes;
    EXPECT_FALSE(ResolveComposedLab(cfg, strictRes, err));
    ASSERT_EQ(strictRes.sceneOverrideEntries.size(), 2u);
    EXPECT_EQ(strictRes.sceneOverrideEntries[1].status, BotOverrideStatus::Failed);
    EXPECT_FALSE(strictRes.sceneOverrideIssues.empty());
  }
  {
    ComposedLabResolution reportRes;
    reportRes.reportSceneOverrides = true;
    ASSERT_TRUE(ResolveComposedLab(cfg, reportRes, err)) << err;
    EXPECT_FALSE(reportRes.scenePrefab.bots[0].hasGravity);
    ASSERT_EQ(reportRes.sceneOverrideEntries.size(), 2u);
    EXPECT_EQ(reportRes.sceneOverrideEntries[0].status, BotOverrideStatus::Applied);
    EXPECT_EQ(reportRes.sceneOverrideEntries[1].status, BotOverrideStatus::Failed);
    ASSERT_FALSE(reportRes.sceneOverrideIssues.empty());
    EXPECT_NE(
        std::string(reportRes.sceneOverrideIssues[0].hint).find("hasGravity"), std::string::npos);
  }

  // 3) Lab sceneOverrides with a replace/with entry actually swaps the bot in the scene (catches
  //    any caller that forgets MakeBotSceneOverrideOptions).
  {
    FileBotLoader rawLoader;
    BotPrefab goldenLoaded = rawLoader.LoadBotPrefab(fx.goldenBot.generic_string(), ExpectOK{});
    RebuildBotData(goldenLoaded, ExpectOK{});
    DynamicString const baseHash = ComputePhysicsBotHash(goldenLoaded, ExpectOK{});
    std::filesystem::path const unit2Bot = fx.dir / "arm_unit2.superdex_bot";
    WriteText(
        unit2Bot,
        std::string(R"({
          "name": "arm_unit2",
          "base": "arm_golden.superdex_bot",
          "modifications": [{
            "Override": {
              "fit": {"baseHash": ")")
                .append(baseHash.c_str()) +
            R"(", "method": "sysid_v2"},
              "entries": [
                {"at": "joints/j1/friction/viscous", "value": 0.99},
                {"at": "joints/j1/inertia", "value": 0.21}
              ]
            }
          }]
        })");

    LabConfig replaceCfg;
    replaceCfg.botScene = fx.goldenScene.generic_string();
    replaceCfg.task = fx.taskFile.generic_string();
    replaceCfg.multiAxis = true;
    replaceCfg.sceneOverrides = ParseTestOverrides(R"([
      {"replace": "arm_golden.superdex_bot", "with": "arm_unit2.superdex_bot", "scope": "arm_left"},
      {"at": "bots/arm_left/encoderZeroOffsets", "value": [{"joint": "j1", "value": 0.03}]}
    ])");
    ComposedLabResolution replaceRes;
    ASSERT_TRUE(ResolveComposedLab(replaceCfg, replaceRes, err)) << err;
    ASSERT_EQ(replaceRes.scenePrefab.bots.size(), 1u);
    BotPrefab const* const swapped =
        replaceRes.BotLookup()(std::string_view(replaceRes.scenePrefab.bots[0].path));
    ASSERT_NE(swapped, nullptr);
    EXPECT_NEAR(swapped->joints[1].friction.viscous, 0.99_r, 1e-6_r);
    ASSERT_TRUE(swapped->joints[1].inertia.has_value());
    EXPECT_NEAR(*swapped->joints[1].inertia, 0.21_r, 1e-6_r);
    ASSERT_EQ(replaceRes.sceneOverrideEntries.size(), 2u);
    EXPECT_EQ(replaceRes.sceneOverrideEntries[0].status, BotOverrideStatus::Applied);
    EXPECT_EQ(replaceRes.sceneOverrideEntries[0].matches, 1);
  }
}

TEST(ComposedLabTest, MultiSlotLabRefusesBareRobotRoleInsidePairTarget) {
  auto tmp = CreateTempDirectory("multislot_pair_robot", ExpectOK{});
  auto const& dir = tmp.Path();
  WriteText(dir / ".superdex_root", "");
  WriteText(
      dir / "arm.superdex_bot",
      R"({
        "name": "arm",
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [-1, -1, -1], "maxLimit": [1, 1, 1]}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0, "centerOfMass": [0, 0, 0], "momentOfInertia": [0.01, 0, 0, 0.01, 0, 0.01]},
          {"name": "hand", "parentLink": 0, "mass": 0.5, "centerOfMass": [0, 0, 0], "momentOfInertia": [0.005, 0, 0, 0.005, 0, 0.005]}
        ]
      })");
  WriteText(
      dir / "st.superdex_scene",
      R"({
        "metadata": {"name": "st"},
        "bots": [
          {
            "name": "left_arm",
            "path": "arm.superdex_bot",
            "controllers": [{
              "type": "LAB_JOINT_PD",
              "name": "arm",
              "params": "{\"Kp\": [100.0], \"Kd\": [10.0], \"saturation\": [50.0], \"deadband\": [0.0]}"
            }]
          },
          {
            "name": "right_arm",
            "path": "arm.superdex_bot",
            "controllers": [{
              "type": "LAB_JOINT_PD",
              "name": "arm",
              "params": "{\"Kp\": [100.0], \"Kd\": [10.0], \"saturation\": [50.0], \"deadband\": [0.0]}"
            }]
          }
        ],
        "slots": [
          {"name": "left", "controlledBots": ["left_arm"]},
          {"name": "right", "controlledBots": ["right_arm"]}
        ]
      })");
  WriteText(dir / "t.superdex_task", R"({"physicsHz": 200, "timeLimitS": 5.0})");
  auto const writeLab = [&](std::string const& name, std::string const& extra) {
    WriteText(
        dir / name,
        std::string(R"({
          "scene": "st.superdex_scene",
          "task": "t.superdex_task",
          "physicsHz": 200,
          "episodeS": 5.0,
          "controlHz": 20,
          "maxSteps": 10,
          "slots": {
            "left": {"bot": "left_arm", "controllerModelSource": "golden_ir", "gravityCompensated": false, "endEffectorGravity": false, "controllerCalibration": {"mode": "zero"}, "controllerLimits": {}},
            "right": {"bot": "right_arm", "controllerModelSource": "golden_ir", "gravityCompensated": false, "endEffectorGravity": false, "controllerCalibration": {"mode": "zero"}, "controllerLimits": {}}
          },
          "actions": [
            {"controller": "left.arm", "scale": [0.1]},
            {"controller": "right.arm", "scale": [0.1]}
          ],
          "observations": [
            {"name": "act", "feature": "action"}
          ])") +
            extra + "\n}");
  };

  mochi::Context* ctx = mochi::CreateContext();
  MOCHI_DEFER(mochi::DestroyContext(ctx));

  // Control: the identical two-slot lab without a bare pair/robot/ target must construct cleanly.
  writeLab("lab_ok.superdex_lab", "");
  {
    LabConfig okCfg;
    std::string err;
    ASSERT_TRUE(LoadLabFile((dir / "lab_ok.superdex_lab").generic_string(), okCfg, err)) << err;
    mochi::Error okErr;
    auto okEnv = TaskEnv::Create(ctx, okCfg, superdex::lab::test::AllKinds(), okErr);
    ASSERT_TRUE(okErr.IsOK()) << okErr.GetDescription();
    ASSERT_NE(okEnv, nullptr);
  }

  // DR and Events paths must both refuse bare pair/robot/ targets in a multi-slot lab.
  for (
      auto const& [file, extra] : std::initializer_list<std::pair<char const*, char const*>>{
          {"lab_dr.superdex_lab",
           R"(, "dr": [{"key": "dr/contact/normal_damping", "temporal": "reset", "target": "pair/robot/links/hand|scene/*", "distribution": ["constant", 0.1]}])"},
          {"lab_events.superdex_lab",
           R"(, "events": [{"name": "ev_pair", "kind": "randomize_field", "params": {"temporal": "reset", "target": "pair/robot/links/hand|scene/*", "field": "contact.normalViscousDampingCoefficient", "distribution": ["constant", 0.1]}}])"},
      }) {
    writeLab(file, extra);
    LabConfig badCfg;
    std::string err;
    ASSERT_TRUE(LoadLabFile((dir / file).generic_string(), badCfg, err)) << err;
    ScopedLogCapture log;
    mochi::Error createErr;
    EXPECT_EQ(TaskEnv::Create(ctx, badCfg, superdex::lab::test::AllKinds(), createErr), nullptr);
    EXPECT_FALSE(createErr.IsOK());
    EXPECT_NE(log.messages.find("a lab of several slots"), std::string::npos) << log.messages;
  }
}

// A bot may have another slot's name: a target that names the bot still reads as that bot, and only
// one that says `slot/` reads as the slot's. One key takes each target once, so the lab also would
// not load if both meant the same robot.
TEST(ComposedLabTest, DrTellsASlotFromABotOfTheSameName) {
  auto tmp = CreateTempDirectory("slot_named_like_a_bot", ExpectOK{});
  auto const& dir = tmp.Path();
  WriteText(dir / ".superdex_root", "");
  WriteText(dir / "arm.superdex_bot", kSimpleOneJointArmJson);
  auto const bot = [](std::string const& name) {
    return R"({"name": ")" + name +
        R"(", "path": "arm.superdex_bot", "controllers": [{)"
        R"("type": "LAB_JOINT_PD", "name": "arm", "params": "{\"Kp\": [100.0], \"Kd\": [10.0], )"
        R"(\"saturation\": [50.0], \"deadband\": [0.0]}"}]})";
  };
  WriteText(
      dir / "st.superdex_scene",
      R"({"metadata": {"name": "st"}, "bots": [)" + bot("right") + ", " + bot("other") +
          R"(], "slots": [{"name": "left", "controlledBots": ["right"]},)"
          R"( {"name": "right", "controlledBots": ["other"]}]})");
  WriteText(dir / "t.superdex_task", R"({"physicsHz": 200, "timeLimitS": 5.0})");
  auto const slot = [](std::string const& name) {
    return R"({"bot": ")" + name +
        R"(", "controllerModelSource": "golden_ir", )"
        R"("gravityCompensated": false, "endEffectorGravity": false, )"
        R"("controllerCalibration": {"mode": "zero"}, "controllerLimits": {}})";
  };
  auto const draw = [](std::string const& target) {
    return R"({"key": "dr/robot/stiffness_scale", "temporal": "startup", "target": ")" + target +
        R"(", "distribution": ["constant", 2.0]})";
  };
  WriteText(
      dir / "lab.superdex_lab",
      R"({"scene": "st.superdex_scene", "task": "t.superdex_task", "physicsHz": 200, )"
      R"("episodeS": 5.0, "controlHz": 20, "maxSteps": 10, "slots": {"left": )" +
          slot("right") + R"(, "right": )" + slot("other") +
          R"(}, "actions": [{"controller": "left.arm", "scale": [0.1]},)"
          R"( {"controller": "right.arm", "scale": [0.1]}],)"
          R"( "observations": [{"name": "act", "feature": "action"}], "dr": [)" +
          draw("controller/right/arm") + ", " + draw("slot/controller/right/arm") + "]}");

  mochi::Context* ctx = mochi::CreateContext();
  MOCHI_DEFER(mochi::DestroyContext(ctx));
  LabConfig cfg;
  std::string err;
  ASSERT_TRUE(LoadLabFile((dir / "lab.superdex_lab").generic_string(), cfg, err)) << err;
  auto const env = TaskEnv::Create(ctx, cfg, superdex::lab::test::AllKinds(), ExpectOK{});
  ASSERT_NE(env, nullptr);
  env->Reset(0, ExpectOK{});
  std::set<std::string> drawn;
  for (auto const& value : env->DrValues().values) {
    drawn.emplace(value.key.c_str());
  }
  std::set<std::string> const expected{
      "dr/robot/stiffness_scale@controller/other/arm",
      "dr/robot/stiffness_scale@controller/right/arm"};
  EXPECT_EQ(drawn, expected);
}

TEST(ComposedLabTest, RefusesUnknownControllerLimitJointAndSharedBotOverridesConflict) {
  auto tmp = CreateTempDirectory("composed_limit_and_shared_bot", ExpectOK{});
  auto const& dir = tmp.Path();
  WriteText(dir / ".superdex_root", "");
  WriteText(dir / "arm.superdex_bot", kSimpleOneJointArmJson);
  WriteText(
      dir / "st.superdex_scene",
      R"({"metadata":{"name":"st"},"bots":[{"name":"arm","path":"arm.superdex_bot"}]})");
  WriteText(dir / "t.superdex_task", R"({"name":"t"})");

  // 1) Unknown/typo'd joint & malformed coupling indices / maxApproachSpeed fail closed.
  LabConfig cfg;
  cfg.botScene = (dir / "st.superdex_scene").generic_string();
  cfg.task = (dir / "t.superdex_task").generic_string();
  cfg.slots["arm"] = MakeZeroCalSlot("arm", R"({"velocityLimits":{"typo_joint":1.0}})");
  (void)ExpectResolveFailsWith(cfg, "typo_joint");
  for (
      char const* badLimits : {
          R"({"couplings":[{"first":1.6,"second":0,"intercept":0,"slope":1,"margin":0.1,"influence":0.2}]})",
          R"({"couplings":[{"first":-1,"second":0,"intercept":0,"slope":1,"margin":0.1,"influence":0.2}]})",
          R"({"couplings":[{"first":0,"second":99,"intercept":0,"slope":1,"margin":0.1,"influence":0.2}]})",
          R"({"couplings":[{"first":0,"second":0,"intercept":0,"slope":1,"margin":0.1,"influence":0.2,"maxApproachSpeed":"fast"}]})",
      }) {
    LabConfig badCfg = cfg;
    badCfg.slots.at("arm").controllerLimits = badLimits;
    (void)ExpectResolveFailsWith(badCfg, "");
  }

  // 2) Two slots sharing one bot when either sets botOverrides must be refused.
  LabConfig sharedCfg;
  sharedCfg.botScene = cfg.botScene;
  sharedCfg.task = cfg.task;
  sharedCfg.slots["left"] = MakeZeroCalSlot("arm");
  sharedCfg.slots["left"].botOverrides =
      ParseTestOverrides(R"([{"at":"links/l1/mass","value":0.6}])");
  sharedCfg.slots["right"] = MakeZeroCalSlot("arm");
  (void)ExpectResolveFailsWith(sharedCfg, "share bot");
}

// Two or more independently driven arm slots with cross_arm enabled and no sharedIk.spec
// must be refused regardless of filter kind; held partner, sharedIk, and policy-off pass.
TEST(ComposedLabTest, CrossArmPolicyRequiresSharedIkForTwoOrMoreDrivenArmsTable) {
  auto const tmp = CreateTempDirectory("composed_lab_cross_arm_table", ExpectOK{});
  std::filesystem::path const& dir = tmp.Path();
  WriteText(dir / ".superdex_root", "");
  WriteText(dir / "mesh.obj", kBoxObj);
  BotLinkPrefab tmpLink;
  tmpLink.name = "base";
  tmpLink.shapeFile = DynamicString((dir / "mesh.obj").generic_string());
  DynamicString const meshHash = ComputeLinkSourceMeshHash(tmpLink, ExpectOK{});
  WriteText(
      dir / "arm.superdex_bot",
      R"({
        "name": "arm",
        "controllerCollision": "arm.golden_collision.json",
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [-2,-2,-2], "maxLimit": [2,2,2], "effortLimit": 40.0, "velocityLimit": 3.0}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "shape": "./mesh.obj", "mass": 1.0, "centerOfMass": [0,0,0], "momentOfInertia": [0.01,0,0,0.01,0,0.01]},
          {"name": "l1", "parentLink": 0, "shape": "./mesh.obj", "mass": 0.5, "centerOfMass": [0,0,0.1], "momentOfInertia": [0.01,0,0,0.01,0,0.01]}
        ]
      })");
  WriteText(
      dir / "arm.golden_collision.json",
      std::string(R"({
        "schemaVersion": "golden_collision/1",
        "goldenBot": "arm.superdex_bot",
        "recipe": {},
        "provenance": {
          "generatorVersion": "test/1.0",
          "goldenBot": "arm.superdex_bot",
          "linkTransforms": {},
          "sourceMeshHash": {"base": "xxh3_64:)")
              .append(meshHash.c_str()) +
          std::string(R"(", "l1": "xxh3_64:)").append(meshHash.c_str()) +
          R"("}
        },
        "bodies": [
          {"name": "base_c0", "link": "base", "group": "fixed", "shape": "sphere", "center": [0,0,0], "radius": 0.05},
          {"name": "l1_c0", "link": "l1", "group": "arm", "shape": "sphere", "center": [0,0,0.1], "radius": 0.05}
        ],
        "selfExclusionMode": "pairs",
        "selfExclusions": []
      })");
  WriteText(
      dir / "station.superdex_scene",
      R"({
        "metadata": {"name": "bimanual_st"},
        "bots": [
          {"name": "arm_l", "path": "arm.superdex_bot", "parentFromBot": {"translation": [0, 0.3, 0]}},
          {"name": "arm_r", "path": "arm.superdex_bot", "parentFromBot": {"translation": [0, -0.3, 0]},
           "controllers": [{
             "type": "LAB_JOINT_ACTUATORS",
             "name": "scene_arm_pd",
             "initArgs": "{\"joints\":[\"j1\"]}"
           }, {
             "type": "OSC_V2",
             "name": "arm_osc",
             "initArgs": "{\"baseLinkName\":\"base\",\"eeLinkName\":\"tip\"}"
           }, {
             "type": "LAB_JOINT_ACTUATORS",
             "name": "hand_pd",
             "initArgs": "{\"joints\":[\"finger_j1\"]}"
           }]}
        ],
        "slots": [
          {"name": "left", "controlledBots": ["arm_l"]},
          {"name": "right", "controlledBots": ["arm_r"]}
        ]
      })");
  WriteText(dir / "shared_spec.json", R"({"jsc":{"ik":{}}})");

  struct Row {
    char const* name;
    bool crossArm;
    bool hasSharedIk;
    std::vector<std::string> actionCtrls;
    std::vector<std::pair<std::string, std::string>> filters;
    bool expectPass;
  };
  std::vector<Row> const rows = {
      {"two_diff_ik_arms_no_shared_ik",
       true,
       false,
       {"left.arm", "right.arm"},
       {{"left.arm", "diff_ik"}, {"right.arm", "diff_ik"}},
       false},
      {"mixed_second_driver_no_shared_ik",
       true,
       false,
       {"left.arm", "right.arm"},
       {{"left.arm", "diff_ik"}},
       false},
      {"scene_named_arm_controller_no_shared_ik",
       true,
       false,
       {"left.arm", "right.scene_arm_pd"},
       {},
       false},
      {"osc_v2_link_only_controller_fails_closed_no_shared_ik",
       true,
       false,
       {"left.arm", "right.arm_osc"},
       {},
       false},
      {"scene_controller_listing_only_non_arm_joints_passes",
       true,
       false,
       {"left.arm", "right.hand_pd"},
       {},
       true},
      {"single_driven_arm_and_partner_gripper",
       true,
       false,
       {"left.arm", "right.gripper"},
       {},
       true},
      {"single_driven_arm_and_both_hands_held_partner",
       true,
       false,
       {"left.arm", "left.end_effector", "right.end_effector"},
       {{"left.arm", "diff_ik"}},
       true},
      {"two_arms_with_shared_ik", true, true, {"left.arm", "right.arm"}, {}, true},
      {"two_diff_ik_arms_cross_arm_off",
       false,
       false,
       {"left.arm", "right.arm"},
       {{"left.arm", "diff_ik"}, {"right.arm", "diff_ik"}},
       true},
  };

  for (Row const& row : rows) {
    SCOPED_TRACE(row.name);
    LabConfig cfg;
    cfg.botScene = (dir / "station.superdex_scene").generic_string();
    cfg.collisionPolicy =
        row.crossArm ? R"({"include":["self","cross_arm"]})" : R"({"include":["self"]})";
    if (row.hasSharedIk) {
      cfg.sharedIk.spec = (dir / "shared_spec.json").generic_string();
    }
    for (auto const& [slot, bot] :
         std::vector<std::pair<std::string, std::string>>{{"left", "arm_l"}, {"right", "arm_r"}}) {
      cfg.slots[slot] =
          MakeZeroCalSlot(bot, R"({"velocityLimits":{"j1":3.0},"effortLimits":{"j1":40.0}})");
    }
    for (std::string const& ctrl : row.actionCtrls) {
      ActionSpec a;
      a.controller = ctrl;
      a.scale = {0.1f};
      cfg.actions.push_back(std::move(a));
    }
    for (auto const& [ctrl, kind] : row.filters) {
      ActionFilterSpec f;
      f.controller = ctrl;
      f.kind = kind;
      cfg.actionFilters.push_back(std::move(f));
    }
    ComposedLabResolution res;
    std::string err;
    bool const ok = ResolveComposedLab(cfg, res, err);
    EXPECT_EQ(ok, row.expectPass) << err;
    if (!row.expectPass) {
      EXPECT_NE(err.find("cross_arm"), std::string::npos) << err;
      EXPECT_NE(err.find("sharedIk.spec"), std::string::npos) << err;
    }
  }
}

// Simultaneous scene inherited deviations, lab sceneOverrides, station BotEntry::overrides,
// independent inherited bot deviations, and slot botOverrides all survive with deduplicated paths.
TEST(ComposedLabTest, SimultaneousSceneStationBotAndSlotDeviationsAreAllAuditedWithoutMasking) {
  auto const tmp = CreateTempDirectory("composed_lab_mixed_audit", ExpectOK{});
  std::filesystem::path const& dir = tmp.Path();
  WriteText(dir / ".superdex_root", "");
  WriteText(
      dir / "golden_arm.superdex_bot",
      R"({
        "name": "golden_arm",
        "abstract": ["joints/j1/friction/coulomb"],
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [-2,-2,-2], "maxLimit": [2,2,2], "effortLimit": 40.0, "velocityLimit": 3.0}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0, "centerOfMass": [0,0,0], "momentOfInertia": [0.01,0,0,0.01,0,0.01]},
          {"name": "l1", "parentLink": 0, "mass": 0.5, "centerOfMass": [0,0,0.1], "momentOfInertia": [0.01,0,0,0.01,0,0.01]}
        ]
      })");
  // Derived bot satisfies abstract friction AND independently deviates on links/l1/mass.
  WriteText(
      dir / "derived_arm.superdex_bot",
      R"({
        "name": "derived_arm",
        "base": "./golden_arm.superdex_bot",
        "modifications": [{"Override": {"name": "bot_dev", "entries": [
          {"at": "joints/j1/friction/coulomb", "value": 0.1},
          {"at": "links/l1/mass", "value": 0.75}
        ]}}]
      })");
  // Golden scene declares abstract sensor translation, derived scene satisfies it AND deviates on
  // another sensor's translation AND applies a station BotEntry override on links/base/mass.
  WriteText(
      dir / "golden_station.superdex_scene",
      R"({
        "metadata": {"name": "golden_st"},
        "bots": [{"name": "arm", "path": "./derived_arm.superdex_bot"}],
        "sensors": [
          {"name": "cam_abs", "type": "SENSOR_CAMERA"},
          {"name": "cam_dev", "type": "SENSOR_CAMERA"}
        ],
        "abstract": ["sensors/cam_abs/parentFromSensor/translation"]
      })");
  WriteText(
      dir / "unit_station.superdex_scene",
      R"({
        "base": "./golden_station.superdex_scene",
        "overrides": [
          {"at": "sensors/cam_abs/parentFromSensor/translation", "value": [0.0, 0.0, 1.0]},
          {"at": "sensors/cam_dev/parentFromSensor/translation", "value": [0.5, 0.0, 1.0]},
          {"at": "bots/arm/overrides", "value": [{"at": "links/base/mass", "value": 1.5}]}
        ]
      })");

  LabConfig cfg;
  cfg.botScene = (dir / "unit_station.superdex_scene").generic_string();
  cfg.sceneOverrides =
      ParseTestOverrides(R"([{"at": "bots/arm/parentFromBot/translation", "value": [0.1, 0, 0]}])");
  cfg.slots["left"] =
      MakeZeroCalSlot("arm", R"({"velocityLimits":{"j1":3.0},"effortLimits":{"j1":30.0}})");
  cfg.slots["left"].botOverrides =
      ParseTestOverrides(R"([{"at": "joints/j1/effortLimit", "value": 35.0}])");

  ComposedLabResolution res;
  std::string err;
  ASSERT_TRUE(ResolveComposedLab(cfg, res, err)) << err;

  std::map<std::string, std::string> patchByScope;
  for (GoldenOverrideRecord const& rec : res.goldenOverrides) {
    EXPECT_TRUE(patchByScope.emplace(rec.scope, rec.patchJson).second)
        << "Duplicate audit scope: " << rec.scope;
  }
  ASSERT_TRUE(patchByScope.contains("scene"));
  ASSERT_TRUE(patchByScope.contains("scene_inherited"));
  ASSERT_TRUE(patchByScope.contains("station:arm"));
  ASSERT_TRUE(patchByScope.contains("bot"));
  ASSERT_TRUE(patchByScope.contains("slot:left"));

  EXPECT_NE(
      patchByScope["scene_inherited"].find("sensors/cam_dev/parentFromSensor/translation"),
      std::string::npos)
      << patchByScope["scene_inherited"];
  // Derived scene's `bots/arm/overrides` is audited under `station:arm`, NOT duplicated in
  // `scene_inherited` (Minor #5).
  EXPECT_EQ(patchByScope["scene_inherited"].find("bots/arm/overrides"), std::string::npos)
      << patchByScope["scene_inherited"];
  EXPECT_NE(patchByScope["station:arm"].find("links/base/mass"), std::string::npos)
      << patchByScope["station:arm"];
  // Bot scope MUST keep independent links/l1/mass and NOT duplicate station's links/base/mass.
  EXPECT_NE(patchByScope["bot"].find("links/l1/mass"), std::string::npos) << patchByScope["bot"];
  EXPECT_EQ(patchByScope["bot"].find("links/base/mass"), std::string::npos) << patchByScope["bot"];

  // Minor #2: lab sceneOverrides setting a relative file path inside `bots/arm/overrides[].value`
  // resolves against the lab file's directory (even when different from the station scene dir).
  {
    std::filesystem::path const labSubDir = dir / "labs_sub";
    std::filesystem::create_directories(labSubDir);
    WriteText(labSubDir / "lab_mesh.obj", kBoxObj);
    LabConfig labOvCfg = cfg;
    labOvCfg.source = (labSubDir / "custom.superdex_lab").generic_string();
    labOvCfg.sceneOverrides = ParseTestOverrides(
        R"([{"at": "bots/arm/overrides", "value": [{"at": "links/base/shape", "value": "./lab_mesh.obj"}]}])");
    ComposedLabResolution labOvRes;
    std::string labOvErr;
    ASSERT_TRUE(ResolveComposedLab(labOvCfg, labOvRes, labOvErr)) << labOvErr;
    auto const& botPrefab = labOvRes.composedBots.at("composed://arm");
    EXPECT_NE(
        std::string(botPrefab.links[0].shapeFile).find("labs_sub/lab_mesh.obj"), std::string::npos)
        << botPrefab.links[0].shapeFile;
  }

  // Prefix-boundary check:
  // (a) Narrower lab write `bots/arm/parentFromBot/translation` must NOT hide a broader inherited
  //     `bots/arm/parentFromBot` deviation on the derived scene;
  // (b) A lab write to `bots/arm/...` must NOT mask a sibling bot `bots/arm2/...` (`arm` vs
  // `arm2`).
  {
    WriteText(
        dir / "prefix_base.superdex_scene",
        R"({
          "metadata": {"name": "prefix_base"},
          "bots": [
            {"name": "arm", "path": "./derived_arm.superdex_bot"},
            {"name": "arm2", "path": "./derived_arm.superdex_bot"}
          ],
          "sensors": [{"name": "cam_abs", "type": "SENSOR_CAMERA"}],
          "abstract": ["sensors/cam_abs/parentFromSensor/translation"],
          "slots": [
            {"name": "left", "controlledBots": ["arm"]},
            {"name": "right", "controlledBots": ["arm2"]}
          ]
        })");
    WriteText(
        dir / "prefix_derived.superdex_scene",
        R"({
          "metadata": {"name": "prefix_derived"},
          "base": "./prefix_base.superdex_scene",
          "overrides": [
            {"at": "sensors/cam_abs/parentFromSensor/translation", "value": [0.0, 0.0, 1.0]},
            {"at": "bots/arm/parentFromBot", "value": {"translation": [0.1, 0.0, 0.0], "rotation": [0, 0, 0, 1]}},
            {"at": "bots/arm2/parentFromBot/translation", "value": [0.2, 0.0, 0.0]}
          ]
        })");
    LabConfig pCfg;
    pCfg.source = (dir / "prefix.superdex_lab").generic_string();
    pCfg.botScene = (dir / "prefix_derived.superdex_scene").generic_string();
    pCfg.sceneOverrides = ParseTestOverrides(
        R"([{"at": "bots/arm/parentFromBot/translation", "value": [0.3, 0.0, 0.0]}])");
    pCfg.slots["left"] =
        MakeZeroCalSlot("arm", R"({"velocityLimits":{"j1":2.0},"effortLimits":{"j1":20.0}})");
    pCfg.slots["right"] =
        MakeZeroCalSlot("arm2", R"({"velocityLimits":{"j1":2.0},"effortLimits":{"j1":20.0}})");
    auto const sceneInheritedPatch = [](LabConfig c) {
      ComposedLabResolution r;
      std::string e;
      EXPECT_TRUE(ResolveComposedLab(c, r, e)) << e;
      for (GoldenOverrideRecord const& rec : r.goldenOverrides) {
        if (rec.scope == "scene_inherited") {
          return rec.patchJson;
        }
      }
      return std::string{};
    };
    std::string const sceneInherited = sceneInheritedPatch(pCfg);
    EXPECT_NE(sceneInherited.find("\"bots/arm/parentFromBot/rotation\""), std::string::npos)
        << "narrower lab translation write must not hide inherited sibling rotation leaf: "
        << sceneInherited;
    EXPECT_NE(sceneInherited.find("\"bots/arm2/parentFromBot/translation\""), std::string::npos)
        << "bots/arm prefix must not mask bots/arm2: " << sceneInherited;

    LabConfig boundaryCfg = pCfg;
    boundaryCfg.sceneOverrides = ParseTestOverrides(
        R"([{"at": "bots/arm", "value": {"path": "./derived_arm.superdex_bot", "parentFromBot": {"translation": [0.3, 0.0, 0.0]}}}])");
    std::string const bInherited = sceneInheritedPatch(boundaryCfg);
    EXPECT_EQ(bInherited.find("\"bots/arm/parentFromBot\""), std::string::npos)
        << "whole-entry lab write to bots/arm should cover bots/arm/parentFromBot: " << bInherited;
    EXPECT_NE(bInherited.find("\"bots/arm2/parentFromBot/translation\""), std::string::npos)
        << "whole-entry lab write to bots/arm must NOT mask bots/arm2: " << bInherited;

    // Missing slot bot with non-empty botOverrides fails loudly even without golden_ir.
    LabConfig typoSlotCfg = pCfg;
    typoSlotCfg.slots["arm"].bot = "nonexistent_arm";
    typoSlotCfg.slots["arm"].controllerModelSource = "";
    typoSlotCfg.slots["arm"].botOverrides =
        ParseTestOverrides(R"([{"at": "joints/j1/damping", "value": 0.5}])");
    (void)ExpectResolveFailsWith(typoSlotCfg, "not found in scene");

    // Malformed controllerLimits JSON, duplicate maxApproachSpeed/max_approach_speed, and
    // slots.<name>: prefix.
    LabConfig badJsonCfg = pCfg;
    badJsonCfg.slots["arm"] = MakeZeroCalSlot("arm", "{not valid json");
    std::string const badJsonErr = ExpectResolveFailsWith(badJsonCfg, "controllerLimits:");
    EXPECT_EQ(badJsonErr.find("must be a JSON object"), std::string::npos) << badJsonErr;

    LabConfig dupSpeedCfg = badJsonCfg;
    dupSpeedCfg.slots["arm"].controllerLimits =
        R"({"couplings":[{"first":0,"second":1,"intercept":0.0,"slope":1.0,"margin":0.1,"influence":0.2,"maxApproachSpeed":0.5,"max_approach_speed":2.0}]})";
    (void)ExpectResolveFailsWith(dupSpeedCfg, "both maxApproachSpeed and max_approach_speed");

    LabConfig badJointCfg = badJsonCfg;
    badJointCfg.slots["arm"].controllerLimits = R"({"effortLimits":{"no_such_joint":10.0}})";
    (void)ExpectResolveFailsWith(badJointCfg, "slots.arm:");
  }
}

// Minor #3: A composed slot whose deferred inverse-dynamics actuator covers only a subset of the
// shared RobotModel's controlled joints must be refused at TaskEnv::Create (not at first Step).
TEST(ComposedLabTest, UnboundDeferredInverseDynamicsActuatorRefusedAtTaskEnvCreate) {
  auto const tmp = CreateTempDirectory("composed_lab_unbound_id_act", ExpectOK{});
  std::filesystem::path const& dir = tmp.Path();
  WriteText(dir / ".superdex_root", "");
  WriteText(
      dir / "two_joint.superdex_bot",
      R"({
        "name": "two_joint",
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [-2,-2,-2], "maxLimit": [2,2,2], "effortLimit": 40.0, "velocityLimit": 3.0},
          {"name": "j2", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [-2,-2,-2], "maxLimit": [2,2,2], "effortLimit": 40.0, "velocityLimit": 3.0}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0, "centerOfMass": [0,0,0], "momentOfInertia": [0.01,0,0,0.01,0,0.01]},
          {"name": "l1", "parentLink": 0, "mass": 0.5, "centerOfMass": [0,0,0.1], "momentOfInertia": [0.01,0,0,0.01,0,0.01]},
          {"name": "l2", "parentLink": 1, "mass": 0.5, "centerOfMass": [0,0,0.1], "momentOfInertia": [0.01,0,0,0.01,0,0.01]}
        ]
      })");
  WriteText(
      dir / "station.superdex_scene",
      R"({
        "metadata": {"name": "two_joint_st"},
        "bots": [{
          "name": "arm",
          "path": "./two_joint.superdex_bot",
          "controllers": [{
            "type": "LAB_JOINT_ACTUATORS",
            "name": "arm",
            "initArgs": "{\"joints\":[\"j1\"],\"actuators\":[{\"name\":\"partial_id\",\"label\":\"partial_id\",\"type\":\"idc_jsc\",\"joints\":[\"j1\"],\"kp\":[100.0],\"kd\":[10.0],\"effortLimit\":[40.0],\"armature\":[0.1],\"frictionloss\":[0.0],\"viscousDamping\":[0.0],\"gravityCompensation\":true,\"modelPath\":\"__superdex_deferred_shared_model__\"}]}"
          }]
        }],
        "slots": [{"name": "left", "controlledBots": ["arm"]}]
      })");
  WriteText(dir / "dummy.superdex_task", R"({"timeLimitS": 1.0})");
  std::filesystem::path const labPath = dir / "partial_id.superdex_lab";
  WriteText(
      labPath,
      R"({
        "scene": "station.superdex_scene",
        "task": "dummy.superdex_task",
        "controlHz": 50,
        "physicsHz": 200,
        "episodeS": 0.2,
        "slots": {
          "left": {
            "bot": "arm",
            "gravityCompensated": false,
            "endEffectorGravity": false,
            "controllerModelSource": "golden_ir",
            "controllerCalibration": {"mode": "zero"},
            "controllerLimits": {
              "velocityLimits": {"j1": 3.0, "j2": 3.0},
              "effortLimits": {"j1": 40.0, "j2": 40.0}
            }
          }
        },
        "actions": [{"controller": "arm", "scale": [0.1]}],
        "observations": [{"name": "act", "feature": "action"}]
      })");

  LabConfig cfg;
  std::string loadErr;
  ASSERT_TRUE(LoadLabFile(labPath.generic_string(), cfg, loadErr)) << loadErr;

  Context* const ctx = CreateContext(0);
  ASSERT_NE(ctx, nullptr);
  MOCHI_DEFER(DestroyContext(ctx));
  ScopedLogCapture log(/*errorsOnly=*/true);
  Error createErr;
  EXPECT_EQ(TaskEnv::Create(ctx, cfg, superdex::lab::test::AllKinds(), createErr), nullptr);
  EXPECT_FALSE(createErr.IsOK());
  EXPECT_NE(log.messages.find("remained unbound"), std::string::npos) << log.messages;
}

namespace {

void ReadJsonObjectFile(std::filesystem::path const& path, picojson::value& out) {
  std::string err;
  std::string const raw = mochi::ReadFileString(path, ExpectOK{});
  picojson::parse(out, raw.begin(), raw.end(), &err);
  ASSERT_TRUE(err.empty() && out.is<picojson::object>()) << path << ": " << err;
}

} // namespace

TEST(ComposedLabTest, CompileLabBundleIsDeterministicAndReloadsIdenticalModels) {
  UnifiedFixture const fx;
  WriteText(
      fx.dir / "unit1_pd.superdex_scene",
      R"({
        "metadata": {"name": "unit1_pd"},
        "base": "station_unit1.superdex_scene",
        "overrides": [
          {"at": "bots/arm_left/encoderZeroOffsets/j1/value", "value": 0.03},
          {"at": "bots/arm_left/controllers", "value": [{
            "type": "LAB_JOINT_PD",
            "name": "arm",
            "params": "{\"Kp\": [100.0], \"Kd\": [10.0], \"saturation\": [50.0], \"deadband\": [0.0]}"
          }]}
        ]
      })");

  std::filesystem::path const srcLab = fx.dir / "bundle_src.superdex_lab";
  WriteText(
      srcLab,
      R"({
        "scene": "unit1_pd.superdex_scene",
        "task": "dummy.superdex_task",
        "controlHz": 50,
        "physicsHz": 200,
        "episodeS": 0.2,
        "collisionPolicy": {"include": ["self", "scene"]},
        "slots": {
          "left": {
            "bot": "arm_left",
            "gravityCompensated": false,
            "endEffectorGravity": false,
            "controllerModelSource": "golden_ir",
            "controllerCalibration": {"mode": "vetted_calibration", "apparentArmature": {"j1": 0.12}},
            "controllerLimits": {
              "velocityLimits": {"j1": 3.0},
              "effortLimits": {"j1": 40.0},
              "velocityEnvelope": {
                "positionLower": [-2.0],
                "positionUpper": [2.0],
                "gain": [4.0],
                "offset": [0.1]
              }
            }
          }
        },
        "actions": [{"controller": "arm", "scale": [0.1]}],
        "observations": [{"name": "act", "feature": "action"}]
      })");

  // Compile twice into two separate directories and verify deterministic run_config.json output.
  std::string resolvedA;
  std::string runCfgA;
  std::string resolvedB;
  std::string runCfgB;
  std::string err;
  ASSERT_TRUE(CompileLabBundle(
      srcLab.generic_string(), (fx.dir / "bundle_a").generic_string(), resolvedA, runCfgA, err))
      << err;
  ASSERT_TRUE(CompileLabBundle(
      srcLab.generic_string(), (fx.dir / "bundle_b").generic_string(), resolvedB, runCfgB, err))
      << err;
  EXPECT_EQ(
      mochi::ReadFileString(std::filesystem::path(runCfgA), ExpectOK{}),
      mochi::ReadFileString(std::filesystem::path(runCfgB), ExpectOK{}));
  EXPECT_EQ(
      mochi::ReadFileString(std::filesystem::path(resolvedA), ExpectOK{}),
      mochi::ReadFileString(std::filesystem::path(resolvedB), ExpectOK{}));

  // Reload the compiled flat bundle lab ("golden_bundle") and compare M(q), g(q), armature,
  // velocityEnvelope, collision pairs, and encoderZeroOffsets against direct resolution.
  LabConfig directCfg;
  ASSERT_TRUE(LoadLabFile(srcLab.generic_string(), directCfg, err)) << err;
  ComposedLabResolution directRes;
  ASSERT_TRUE(ResolveComposedLab(directCfg, directRes, err)) << err;

  LabConfig bundleCfg;
  ASSERT_TRUE(LoadLabFile(resolvedA, bundleCfg, err)) << err;
  ASSERT_TRUE(bundleCfg.slots.contains("left"));
  EXPECT_EQ(bundleCfg.slots.at("left").controllerModelSource, "golden_bundle");

  ComposedLabResolution bundleRes;
  ASSERT_TRUE(ResolveComposedLab(bundleCfg, bundleRes, err)) << err;
  EXPECT_TRUE(bundleRes.isBundleReload);

  // Bundle-reload guards: (1) mismatched slot JSON is refused; (2) >= 2 independently
  // driven arm slots with cross_arm and no sharedIk.spec are refused on golden_bundle reload.
  {
    LabConfig badSwap = bundleCfg;
    badSwap.slots["right"] = badSwap.slots.at("left");
    ComposedLabResolution swapRes;
    std::string swapErr;
    EXPECT_FALSE(ResolveComposedLab(badSwap, swapRes, swapErr));
    EXPECT_NE(swapErr.find("slot mismatch"), std::string::npos) << swapErr;

    // Compile a valid 2-slot bundle (self-only) so both controller_bundle/{left,right}.json are
    // properly manifest-covered, then assert cross_arm without sharedIk.spec is refused on reload.
    std::filesystem::path const twoSlotSrc = fx.dir / "two_slot_bundle_src.superdex_lab";
    {
      picojson::value srcVal;
      ASSERT_NO_FATAL_FAILURE(ReadJsonObjectFile(srcLab, srcVal));
      auto& rootObj = srcVal.get<picojson::object>();
      auto& slotsObj = rootObj.at("slots").get<picojson::object>();
      slotsObj["right"] = slotsObj.at("left");
      picojson::array acts;
      for (char const* ctrl : {"left.arm", "right.arm"}) {
        acts.emplace_back(
            picojson::object{
                {"controller", picojson::value(ctrl)},
                {"scale", picojson::value(picojson::array{picojson::value(0.1)})}});
      }
      rootObj["actions"] = picojson::value(std::move(acts));
      WriteText(twoSlotSrc, srcVal.serialize(true));
    }
    std::string twoLabOut;
    std::string twoRunOut;
    std::string twoErr;
    ASSERT_TRUE(CompileLabBundle(
        twoSlotSrc.generic_string(),
        (fx.dir / "bundle_two").generic_string(),
        twoLabOut,
        twoRunOut,
        twoErr))
        << twoErr;
    LabConfig badBundle;
    ASSERT_TRUE(LoadLabFile(twoLabOut, badBundle, twoErr)) << twoErr;
    badBundle.collisionPolicy = R"({"include": ["self", "cross_arm"]})";
    badBundle.sharedIk.spec.clear();
    ComposedLabResolution badRes;
    std::string badErr;
    EXPECT_FALSE(ResolveComposedLab(badBundle, badRes, badErr));
    EXPECT_NE(badErr.find("cross_arm"), std::string::npos) << badErr;
    EXPECT_NE(badErr.find("sharedIk.spec"), std::string::npos) << badErr;
  }
  ASSERT_TRUE(bundleRes.slotModels.contains("left"));
  auto const& smDirect = directRes.slotModels.at("left");
  auto const& smBundle = bundleRes.slotModels.at("left");
  EXPECT_DOUBLE_EQ(
      smDirect.model->PinocchioModel().armature[0], smBundle.model->PinocchioModel().armature[0]);
  EXPECT_EQ(smDirect.collisionGeometry->pairs.size(), smBundle.collisionGeometry->pairs.size());
  ASSERT_TRUE(bundleRes.botNominalEncoderOffsets.contains("arm_left"));
  EXPECT_DOUBLE_EQ(bundleRes.botNominalEncoderOffsets.at("arm_left").at("j1"), 0.03);

  superdex::control::ModelWorkspace wsDirect(smDirect.model);
  superdex::control::ModelWorkspace wsBundle(smBundle.model);
  superdex::control::RobotState state;
  state.q = Eigen::VectorXd::Constant(1, 0.35);
  state.dq = Eigen::VectorXd::Constant(1, -0.2);
  EXPECT_EQ(wsDirect.Update(state), superdex::control::Status::Ok);
  EXPECT_EQ(wsBundle.Update(state), superdex::control::Status::Ok);
  EXPECT_LT((wsDirect.MassMatrix() - wsBundle.MassMatrix()).norm(), 1e-12);
  EXPECT_LT((wsDirect.Gravity() - wsBundle.Gravity()).norm(), 1e-12);

  // Spawn & step TaskEnv directly from the reloaded offline bundle.
  Context* const ctx = CreateContext(0);
  ASSERT_NE(ctx, nullptr);
  std::unique_ptr<TaskEnv> env =
      TaskEnv::Create(ctx, bundleCfg, superdex::lab::test::AllKinds(), ExpectOK{});
  ASSERT_NE(env, nullptr);
  env->Reset(7, ExpectOK{});
  std::array<float, 1> const zeroAction{0.0f};
  env->Step(MakeConstSpan(zeroAction), ExpectOK{});
  env.reset();
  DestroyContext(ctx);

  // Verify an offline fleet DR fragment generated by generate_fleet_dr.py ("events" with
  // randomize_field + "dr" with dr/robot/joint_encoder_offset) loads via LoadLabFile and applies
  // cleanly through TaskEnv::Create + Reset + Step.
  std::filesystem::path const fleetLab = fx.dir / "fleet_dr_applied.superdex_lab";
  WriteText(
      fleetLab,
      R"({
        "scene": "unit1_pd.superdex_scene",
        "task": "dummy.superdex_task",
        "controlHz": 50,
        "physicsHz": 200,
        "episodeS": 0.2,
        "collisionPolicy": {"include": ["self", "scene"]},
        "slots": {
          "left": {
            "bot": "arm_left",
            "gravityCompensated": false,
            "endEffectorGravity": false,
            "controllerModelSource": "golden_ir",
            "controllerCalibration": {"mode": "vetted_calibration", "apparentArmature": {"j1": 0.12}},
            "controllerLimits": {"velocityLimits": {"j1": 3.0}, "effortLimits": {"j1": 40.0}}
          }
        },
        "actions": [{"controller": "arm", "scale": [0.1]}],
        "observations": [{"name": "act", "feature": "action"}],
        "dr": [
          {
            "key": "dr/robot/joint_encoder_offset",
            "temporal": "reset",
            "target": "bot/arm_left/joints/j1",
            "distribution": ["uniform", -0.01, 0.01]
          }
        ],
        "events": [
          {
            "name": "dr/fleet/arm_left/root_position",
            "kind": "randomize_field",
            "params": {
              "temporal": "reset",
              "field": "bot.root_position",
              "target": "bot/arm_left",
              "operation": "add",
              "distribution": ["uniform_box", [-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]]
            }
          },
          {
            "name": "dr/fleet/arm_left/joint/j1/friction_viscous",
            "kind": "randomize_field",
            "params": {
              "temporal": "startup",
              "field": "joint_friction.viscous",
              "target": "bot/arm_left/joints/j1",
              "operation": "abs",
              "distribution": ["uniform", 0.4, 0.8]
            }
          },
          {
            "name": "dr/fleet/arm_left/joint/j1/inertia",
            "kind": "randomize_field",
            "params": {
              "temporal": "startup",
              "field": "joint.armature",
              "target": "bot/arm_left/joints/j1",
              "operation": "abs",
              "distribution": ["uniform", 0.11, 0.15]
            }
          }
        ]
      })");
  LabConfig fleetCfg;
  ASSERT_TRUE(LoadLabFile(fleetLab.generic_string(), fleetCfg, err)) << err;
  Context* const ctx2 = CreateContext(0);
  ASSERT_NE(ctx2, nullptr);
  std::unique_ptr<TaskEnv> fleetEnv =
      TaskEnv::Create(ctx2, fleetCfg, superdex::lab::test::AllKinds(), ExpectOK{});
  ASSERT_NE(fleetEnv, nullptr);
  fleetEnv->Reset(11, ExpectOK{});
  fleetEnv->Step(MakeConstSpan(zeroAction), ExpectOK{});
  fleetEnv.reset();
  DestroyContext(ctx2);
}

TEST(ComposedLabTest, CompileLabBundleNestedPrefabSiblingRefsAndCycleDetection) {
  auto outTmp = CreateTempDirectory("bundle_nested_prefab_out", ExpectOK{});
  std::filesystem::path const& outDir = outTmp.Path();
  std::string resolvedLabOut;
  std::string runConfigOut;
  std::string err;
  auto const writeBundleLab = [](std::filesystem::path const& path, std::string const& scene) {
    WriteText(path, std::string(R"({"scene": ")") + scene + R"(",
          "task": "dummy.superdex_task",
          "physicsHz": 200,
          "controlHz": 50,
          "episodeS": 0.2,
          "collisionPolicy": {"include": ["self", "scene"]},
          "actions": [],
          "slots": {
            "left": {
              "bot": "arm_left",
              "gravityCompensated": false,
              "endEffectorGravity": false,
              "controllerModelSource": "golden_ir",
              "controllerCalibration": {"mode": "vetted_calibration", "apparentArmature": {"j1": 0.12}},
              "controllerLimits": {"velocityLimits": {"j1": 3.0}, "effortLimits": {"j1": 40.0}}
            }
          }
        })");
  };

  {
    UnifiedFixture fx;
    std::filesystem::create_directories(fx.dir / "sub");
    // Root mesh holds valid OBJ geometry; decoy in sub/ has the same basename with invalid bytes.
    // Bare "prop.obj" inside sub/nested_prop.mochi_prefab must resolve at the scene root (fx.dir),
    // while "./local_prop.obj" resolves beside the nested prefab in sub/.
    WriteText(fx.dir / "prop.obj", kBoxObj);
    WriteText(fx.dir / "sub" / "prop.obj", "DECOY_NOT_OBJ\n");
    WriteText(fx.dir / "sub" / "local_prop.obj", kBoxObj);
    WriteText(
        fx.dir / "sub" / "nested_prop.mochi_prefab",
        R"({
          "actors": {
            "rigid": [
              {
                "name": "PropRoot",
                "shape": "prop.obj",
                "translation": [0.5, 0.0, 0.2],
                "isStatic": true
              },
              {
                "name": "PropLocal",
                "shape": "./local_prop.obj",
                "translation": [0.7, 0.0, 0.2],
                "isStatic": true
              }
            ]
          }
        })");
    WriteText(
        fx.dir / "base_with_nested.mochi_scene",
        R"({
          "prefabs": [{
            "name": "NestedGroup",
            "path": "./sub/nested_prop.mochi_prefab"
          }]
        })");
    WriteText(
        fx.dir / "station_nested.superdex_scene",
        R"({
          "metadata": {"name": "station_nested"},
          "base": "station_unit1.superdex_scene",
          "overrides": [
            {"at": "scene/baseScene", "value": "base_with_nested.mochi_scene"}
          ]
        })");
    std::filesystem::path const labPath = fx.dir / "nested_bundle.superdex_lab";
    writeBundleLab(labPath, "station_nested.superdex_scene");

    ASSERT_TRUE(CompileLabBundle(
        labPath.generic_string(), outDir.generic_string(), resolvedLabOut, runConfigOut, err))
        << err;
  }
  // `fx` destroyed above — entire original source tree is gone!

  // Verify bundled baseScene and nested prefab both use sibling "./<hash>_..." refs inside assets/
  // and never produce "assets/assets/".
  int checkedBundledPrefabs = 0;
  for (auto const& entry : std::filesystem::directory_iterator(outDir / "assets")) {
    std::string const ext = entry.path().extension().string();
    if (ext == ".mochi_scene" || ext == ".mochi_prefab") {
      auto const bytes = ReadFileBytes(entry.path(), ExpectOK{});
      std::string const content(reinterpret_cast<char const*>(bytes.data()), bytes.size());
      EXPECT_EQ(content.find("assets/"), std::string::npos) << entry.path() << ":\n" << content;
      EXPECT_NE(content.find("\"./"), std::string::npos) << entry.path() << ":\n" << content;
      ++checkedBundledPrefabs;
    } else if (ext == ".obj") {
      auto const bytes = ReadFileBytes(entry.path(), ExpectOK{});
      std::string const content(reinterpret_cast<char const*>(bytes.data()), bytes.size());
      EXPECT_EQ(content.find("DECOY_NOT_OBJ"), std::string::npos)
          << "Bundler copied sub/ decoy instead of root prop.obj: " << entry.path();
    }
  }
  EXPECT_EQ(checkedBundledPrefabs, 2);

  // Reload strictly from the self-contained bundle via LoadBotScene and prove the nested prefab's
  // rigid actor actually spawned from outDir/assets/ after the source tree was deleted.
  LabConfig bundleCfg;
  ASSERT_TRUE(LoadLabFile(resolvedLabOut, bundleCfg, err)) << err;
  ComposedLabResolution reloaded;
  ASSERT_TRUE(ResolveComposedLab(bundleCfg, reloaded, err)) << err;
  ASSERT_TRUE(reloaded.isBundleReload);

  Context* const ctx = CreateContext(0);
  ASSERT_NE(ctx, nullptr);
  MOCHI_DEFER(DestroyContext(ctx));
  RoboticsContext* const rctx = CreateRoboticsContext();
  ASSERT_NE(rctx, nullptr);
  MOCHI_DEFER(DestroyRoboticsContext(rctx));
  Scene* const scene = ctx->CreateScene("bundle_nested_reload");
  ASSERT_NE(scene, nullptr);
  BotScene bs = LoadBotScene(
      scene,
      reloaded.scenePrefab,
      outDir.generic_string(),
      ctx,
      rctx,
      ExpectOK{},
      reloaded.BotLookup(),
      nullptr);
  EXPECT_GE(scene->GetNumActors(), 2);

  // Cycle detection: cyclic A.mochi_prefab <-> B.mochi_prefab must fail with an explicit error
  // rather than overflowing the stack.
  UnifiedFixture cycFx;
  WriteText(
      cycFx.dir / "a.mochi_prefab", R"({"prefabs": [{"name": "b", "path": "./b.mochi_prefab"}]})");
  WriteText(
      cycFx.dir / "b.mochi_prefab", R"({"prefabs": [{"name": "a", "path": "./a.mochi_prefab"}]})");
  WriteText(
      cycFx.dir / "base_cyclic.mochi_scene",
      R"({"prefabs": [{"name": "a", "path": "./a.mochi_prefab"}]})");
  WriteText(
      cycFx.dir / "station_cyclic.superdex_scene",
      R"({
        "metadata": {"name": "station_cyclic"},
        "base": "station_unit1.superdex_scene",
        "overrides": [
          {"at": "scene/baseScene", "value": "base_cyclic.mochi_scene"}
        ]
      })");
  std::filesystem::path const cycLab = cycFx.dir / "cyclic.superdex_lab";
  writeBundleLab(cycLab, "station_cyclic.superdex_scene");
  auto cycOut = CreateTempDirectory("bundle_cyclic_out", ExpectOK{});
  std::string cycLabOut;
  std::string cycRunOut;
  std::string cycErr;
  EXPECT_FALSE(CompileLabBundle(
      cycLab.generic_string(), cycOut.Path().generic_string(), cycLabOut, cycRunOut, cycErr));
  EXPECT_NE(cycErr.find("circular"), std::string::npos) << cycErr;

  // Missing referenced mesh in nested prefab must fail bundling loudly instead of silently
  // producing a broken offline bundle.
  UnifiedFixture missFx;
  WriteText(
      missFx.dir / "missing_mesh.mochi_scene",
      R"({"actors": {"rigid": [{"name": "Broken", "shape": "does_not_exist.obj", "isStatic": true}]}})");
  WriteText(
      missFx.dir / "station_missing.superdex_scene",
      R"({"metadata": {"name": "station_missing"}, "base": "station_unit1.superdex_scene", "overrides": [{"at": "scene/baseScene", "value": "missing_mesh.mochi_scene"}]})");
  std::filesystem::path const missLab = missFx.dir / "missing.superdex_lab";
  writeBundleLab(missLab, "station_missing.superdex_scene");
  auto missOut = CreateTempDirectory("bundle_missing_out", ExpectOK{});
  std::string missLabOut;
  std::string missRunOut;
  std::string missErr;
  EXPECT_FALSE(CompileLabBundle(
      missLab.generic_string(), missOut.Path().generic_string(), missLabOut, missRunOut, missErr));
  EXPECT_NE(missErr.find("does_not_exist.obj"), std::string::npos) << missErr;

  // Content-addressed asset copy must verify pre-existing files and overwrite truncated/corrupt
  // remnants rather than trusting filename existence alone.
  {
    UnifiedFixture corruptFx;
    std::filesystem::path const srcLab = corruptFx.dir / "lab_corrupt_check.superdex_lab";
    writeBundleLab(srcLab, "station_unit1.superdex_scene");
    auto cOut = CreateTempDirectory("bundle_corrupt_out", ExpectOK{});
    std::string cLabOut;
    std::string cRunOut;
    std::string cErr;
    ASSERT_TRUE(CompileLabBundle(
        srcLab.generic_string(), cOut.Path().generic_string(), cLabOut, cRunOut, cErr))
        << cErr;
#if defined(__linux__) && defined(SYS_renameat2) && defined(RENAME_EXCHANGE)
    // Re-compiling into an unmodified verified bundle directory succeeds atomically.
    ASSERT_TRUE(CompileLabBundle(
        srcLab.generic_string(), cOut.Path().generic_string(), cLabOut, cRunOut, cErr))
        << cErr;
#else
    // Without atomic directory exchange (Windows / macOS), CompileLabBundle refuses replacing a
    // non-empty output directory even when its prior manifest verifies cleanly.
    EXPECT_FALSE(CompileLabBundle(
        srcLab.generic_string(), cOut.Path().generic_string(), cLabOut, cRunOut, cErr));
    EXPECT_NE(cErr.find("refusing non-empty directory replacement"), std::string::npos) << cErr;
#endif

    // An unowned file in outputDir must cause CompileLabBundle to refuse without touching it.
    std::filesystem::path const sentinel = cOut.Path() / "unrelated_sentinel.txt";
    WriteText(sentinel, "KEEP_ME_UNTOUCHED");
    EXPECT_FALSE(CompileLabBundle(
        srcLab.generic_string(), cOut.Path().generic_string(), cLabOut, cRunOut, cErr));
    EXPECT_NE(cErr.find("unowned"), std::string::npos) << cErr;
    EXPECT_EQ(mochi::ReadFileString(sentinel, ExpectOK{}), "KEEP_ME_UNTOUCHED");
    std::filesystem::remove(sentinel);

    // Modifying a manifest-owned file fails BOTH overwrite (leaving edits intact) and reload;
    // deleting run_config.json also fails reload (never bypassing digest verification).
    std::filesystem::path bundledMesh;
    for (auto const& entry : std::filesystem::directory_iterator(cOut.Path() / "assets")) {
      if (entry.path().filename().generic_string().ends_with("_mesh.obj")) {
        bundledMesh = entry.path();
        break;
      }
    }
    ASSERT_FALSE(bundledMesh.empty());
    std::string const goodMeshBytes = mochi::ReadFileString(bundledMesh, ExpectOK{});
    WriteText(bundledMesh, "TRUNCATED");
    EXPECT_FALSE(CompileLabBundle(
        srcLab.generic_string(), cOut.Path().generic_string(), cLabOut, cRunOut, cErr));
    EXPECT_NE(cErr.find("digest mismatch"), std::string::npos) << cErr;
    EXPECT_EQ(mochi::ReadFileString(bundledMesh, ExpectOK{}), "TRUNCATED");
    {
      LabConfig badCfg;
      ASSERT_TRUE(LoadLabFile(cLabOut, badCfg, cErr)) << cErr;
      ComposedLabResolution badRes;
      EXPECT_FALSE(ResolveComposedLab(badCfg, badRes, cErr));
      EXPECT_NE(cErr.find("digest mismatch"), std::string::npos) << cErr;
      // Restore mesh bytes so the omitted-key checks below isolate unmanifested-file rejection.
      WriteText(bundledMesh, goodMeshBytes);
      // Omitting any mesh or flattened bot key from run_config.json artifacts must also fail
      // reload (never allowing unmanifested files in bundleDir to bypass digest checks).
      picojson::value origRunVal;
      ASSERT_NO_FATAL_FAILURE(ReadJsonObjectFile(cRunOut, origRunVal));
      for (std::string_view dropPrefix : {"assets/", "bots/"}) {
        picojson::value runVal = origRunVal;
        auto& arts = runVal.get<picojson::object>().at("artifacts").get<picojson::object>();
        std::string droppedKey;
        for (auto const& [k, _] : arts) {
          if (k.starts_with(dropPrefix)) {
            droppedKey = k;
            break;
          }
        }
        ASSERT_FALSE(droppedKey.empty()) << dropPrefix;
        arts.erase(droppedKey);
        WriteText(cRunOut, runVal.serialize(true));
        EXPECT_FALSE(ResolveComposedLab(badCfg, badRes, cErr));
        EXPECT_NE(cErr.find("unowned"), std::string::npos) << cErr;
      }
      std::filesystem::remove(cRunOut);
      EXPECT_FALSE(ResolveComposedLab(badCfg, badRes, cErr));
      EXPECT_NE(cErr.find("run_config.json"), std::string::npos) << cErr;
    }
    // Registry controller JSON specs with relative collision_geometry must bundle and rewrite their
    // companion so the bundled spec resolves self-contained even after removing originals.
    {
      auto const regSrcDir = mochi::CreateTempDirectory("bundle_reg_companion_src", ExpectOK{});
      auto const regOutDir = mochi::CreateTempDirectory("bundle_reg_companion_out", ExpectOK{});
      WriteText(regSrcDir.Path() / "reg_geom.json", R"({"bodies":[],"pairs":[]})");
      WriteText(
          regSrcDir.Path() / "reg_spec.json",
          R"({"kind":"ik_jsc","collision_geometry":"reg_geom.json"})");
      WriteText(
          regSrcDir.Path() / "reg.superdex_robots",
          R"({"assetsRoot":".","arms":[{"name":"a","sides":{"right":{"bot":"b.superdex_bot","joints":["j1"],"baseLink":"base","toolLink":"arm"}},"controllers":{"ik_jsc":"reg_spec.json"}}],"robots":[{"name":"r","arm":"a","side":"right","bots":["b.superdex_bot"]}]})");
      picojson::value labVal;
      ASSERT_NO_FATAL_FAILURE(ReadJsonObjectFile(srcLab, labVal));
      labVal.get<picojson::object>()["robots"] =
          picojson::value((regSrcDir.Path() / "reg.superdex_robots").generic_string());
      std::filesystem::path const regLabPath = srcLab.parent_path() / "reg_companion.superdex_lab";
      WriteText(regLabPath, labVal.serialize(true));
      std::string regLabOut;
      std::string regRunOut;
      ASSERT_TRUE(CompileLabBundle(
          regLabPath.generic_string(),
          regOutDir.Path().generic_string(),
          regLabOut,
          regRunOut,
          cErr))
          << cErr;
      std::filesystem::path bundledSpec;
      for (auto const& e : std::filesystem::directory_iterator(regOutDir.Path() / "assets")) {
        if (e.path().filename().generic_string().ends_with("_reg_spec.json")) {
          bundledSpec = e.path();
          break;
        }
      }
      ASSERT_FALSE(bundledSpec.empty());
      picojson::value bSpec;
      ASSERT_NO_FATAL_FAILURE(ReadJsonObjectFile(bundledSpec, bSpec));
      std::string const cgRel =
          bSpec.get<picojson::object>().at("collision_geometry").get<std::string>();
      EXPECT_NE(cgRel, "reg_geom.json");
      EXPECT_TRUE(std::filesystem::is_regular_file(bundledSpec.parent_path() / cgRel));
    }
  }

  // Mixed labs (golden_bundle + non-bundle slot) must fail loudly instead of silently dropping the
  // non-bundle slot during bundle reload.
  LabConfig mixedCfg;
  std::string mixedErr;
  ASSERT_TRUE(LoadLabFile(resolvedLabOut, mixedCfg, mixedErr)) << mixedErr;
  SlotBot extraSlot;
  extraSlot.bot = "arm_left";
  extraSlot.controllerModelSource = "golden_ir";
  mixedCfg.slots["right"] = extraSlot;
  ComposedLabResolution mixedRes;
  mixedErr.clear();
  EXPECT_FALSE(ResolveComposedLab(mixedCfg, mixedRes, mixedErr));
  EXPECT_NE(mixedErr.find("cannot mix"), std::string::npos) << mixedErr;
}

TEST(ComposedLabTest, CompileLabBundleRefusesReservedAndPathTraversalSlotNames) {
  auto tmp = CreateTempDirectory("bundle_bad_slot_names", ExpectOK{});
  auto const& dir = tmp.Path();
  WriteText(dir / ".superdex_root", "");
  WriteText(
      dir / "arm.superdex_bot",
      R"({
        "name": "arm",
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [-1, -1, -1], "maxLimit": [1, 1, 1]}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0, "centerOfMass": [0, 0, 0], "momentOfInertia": [0.01, 0, 0, 0.01, 0, 0.01]},
          {"name": "l1", "parentLink": 0, "mass": 0.5, "centerOfMass": [0, 0, 0], "momentOfInertia": [0.005, 0, 0, 0.005, 0, 0.005]}
        ]
      })");
  WriteText(dir / "t.superdex_task", R"({"resetState":[]})");

  struct BadNameCase {
    char const* slotName;
    char const* botName;
    char const* tag;
    char const* expected;
  };
  BadNameCase const cases[] = {
      {"shared", "arm", "shared", "reserved or contains a path separator"},
      {"../x", "arm", "traversal", "reserved or contains a path separator"},
      {"C:x", "arm", "drive", "reserved or contains a path separator"},
      {"left", "../arm", "bot_traversal", "contains a path separator"},
      {"left", R"(a\\b)", "bot_backslash", "contains a path separator"},
      {"left", "C:arm", "bot_drive", "contains a path separator"},
  };
  for (BadNameCase const& c : cases) {
    std::string const tag = c.tag;
    WriteText(
        dir / ("st_" + tag + ".superdex_scene"),
        std::string(R"({"metadata":{"name":"st"},"bots":[{"name":")") + c.botName +
            R"(","path":"arm.superdex_bot"}],"slots":[{"name":")" + c.slotName +
            R"(","controlledBots":[")" + c.botName + R"("]}]})");
    auto const labPath = dir / ("lab_" + tag + ".superdex_lab");
    WriteText(
        labPath,
        std::string(R"({"scene":"st_)") + tag +
            R"(.superdex_scene","task":"t.superdex_task","physicsHz":200,"episodeS":5.0,"controlHz":20,"maxSteps":10,"slots":{")" +
            c.slotName + R"(":{"bot":")" + c.botName +
            R"(","controllerModelSource":"golden_ir","gravityCompensated":false,"endEffectorGravity":false,"controllerCalibration":{"mode":"zero"},"controllerLimits":{"velocityLimits":{"j1":3.0},"effortLimits":{"j1":40.0}}}},"actions":[{"controller":")" +
            c.slotName + R"(.arm","scale":[0.1]}]})");
    std::string resolvedOut;
    std::string runCfgOut;
    std::string err;
    auto const outDir = dir / ("out_" + tag);
    EXPECT_FALSE(CompileLabBundle(
        labPath.generic_string(), outDir.generic_string(), resolvedOut, runCfgOut, err))
        << tag;
    EXPECT_NE(err.find(c.expected), std::string::npos) << tag << ": " << err;
    EXPECT_FALSE(std::filesystem::exists(outDir)) << tag;
  }
}

TEST(ComposedLabTest, NativeLabWithoutSuperdexTaskRunsTaskEnvAndCompileLabBundle) {
  UnifiedFixture const fx;
  WriteText(
      fx.dir / "unit1_native_pd.superdex_scene",
      R"({
        "metadata": {"name": "unit1_native_pd"},
        "base": "station_unit1.superdex_scene",
        "overrides": [
          {"at": "bots/arm_left/controllers", "value": [{
            "type": "LAB_JOINT_PD",
            "name": "arm",
            "params": "{\"Kp\": [100.0], \"Kd\": [10.0], \"saturation\": [50.0], \"deadband\": [0.0]}"
          }]}
        ]
      })");
  std::filesystem::path const nativeLab = fx.dir / "native_no_task.superdex_lab";
  WriteText(
      nativeLab,
      R"({
        "scene": "unit1_native_pd.superdex_scene",
        "physicsHz": 200,
        "controlHz": 50,
        "episodeS": 0.2,
        "collisionPolicy": {"include": ["self", "scene"]},
        "observations": [{"name": "act", "feature": "action"}],
        "actions": [{"controller": "arm", "scale": [0.1]}],
        "objects": [],
        "slots": {
          "left": {
            "bot": "arm_left",
            "gravityCompensated": false,
            "endEffectorGravity": false,
            "controllerModelSource": "golden_ir",
            "controllerCalibration": {"mode": "vetted_calibration", "apparentArmature": {"j1": 0.12}},
            "controllerLimits": {"velocityLimits": {"j1": 3.0}, "effortLimits": {"j1": 40.0}}
          }
        }
      })");

  LabConfig cfg;
  std::string err;
  ASSERT_TRUE(LoadLabFile(nativeLab.generic_string(), cfg, err)) << err;
  EXPECT_TRUE(cfg.task.empty());

  mochi::Context* const ctx = mochi::CreateContext(0);
  ASSERT_NE(ctx, nullptr);
  MOCHI_DEFER(mochi::DestroyContext(ctx));

  mochi::Error envErr;
  auto env = TaskEnv::Create(ctx, cfg, superdex::lab::test::AllKinds(), envErr);
  ASSERT_NE(env, nullptr) << envErr.GetDescription();
  env->Reset(0, ExpectOK{});
  std::array<float, 1> const zeroAction{0.0f};
  env->Step(MakeConstSpan(zeroAction), ExpectOK{});
  env.reset();

  auto bundleDir = CreateTempDirectory("native_no_task_bundle", ExpectOK{});
  std::string resolvedOut;
  std::string runCfgOut;
  ASSERT_TRUE(CompileLabBundle(
      nativeLab.generic_string(), bundleDir.Path().generic_string(), resolvedOut, runCfgOut, err))
      << err;
  EXPECT_FALSE(std::filesystem::exists(bundleDir.Path() / "compiled.superdex_task"));
  LabConfig reloaded;
  ASSERT_TRUE(LoadLabFile(resolvedOut, reloaded, err)) << err;
  EXPECT_TRUE(reloaded.task.empty());
  EXPECT_EQ(reloaded.physicsHz, 200);
}

TEST(ComposedLabTest, AnObjectStartsOnARobotsLink) {
  UnifiedFixture const fx;
  WriteText(
      fx.dir / "box.superdex_prefab",
      R"({"actors": {"rigid": [{"name": "box", "shape": "mesh.obj", "mass": 0.1}]}})");
  WriteText(
      fx.dir / "stand.superdex_prefab",
      R"({"actors": {"rigid": [{"name": "stand", "shape": "mesh.obj", "isStatic": true}]}})");
  WriteText(
      fx.dir / "pd.superdex_scene",
      R"({"base": "station_unit1.superdex_scene", "overrides": [
        {"at": "bots/arm_left/controllers", "value": [{"type": "LAB_JOINT_PD", "name": "arm",
          "params": "{\"Kp\": [100.0], \"Kd\": [10.0], \"saturation\": [50.0], \"deadband\": [0.0]}"}]}]})");
  WriteText(
      fx.dir / "station.superdex_lab",
      R"({"scene": "pd.superdex_scene", "physicsHz": 200, "slots": {"left": {
        "bot": "arm_left", "gravityCompensated": false, "endEffectorGravity": false}}})");
  WriteText(
      fx.dir / "control.superdex_lab",
      R"({"controlHz": 50, "actions": [{"controller": "filter.arm", "scale": [0.1]}], "slots": {"filter": {
        "controllerModelSource": "golden_ir", "controllerCalibration": {"mode": "zero"},
        "controllerLimits": {"velocityLimits": {"j1": 3.0}, "effortLimits": {"j1": 40.0}}}}})");
  LabConfig cfg;
  std::string err;
  auto const load =
      [&](std::string const& link, std::string const& top, std::string const& extra = "") {
        WriteText(
            fx.dir / "task.superdex_lab",
            R"({"episodeS": 1.0, "observations": [{"feature": "action"}],
          "taskSpawnablePrefabs": [{"name": "box", "path": "box.superdex_prefab"},
                                   {"name": "stand", "path": "stand.superdex_prefab"}],
          "poseClasses": {"out": {"posX": [0.2, 0.2]}},
          "objects": [
            {"name": "low", "prefabName": "box", "parent": "filter/links/)" +
                link + R"(", "parentFromSpawn": {"translation": [0.3, 0, 0.1]},
             "randomization": [{"PoseRandomization": {"domainRandomizationClass": "out"}}]},
            {"name": ")" +
                top + R"(", "prefabName": "stand", "parent": "low",
             "parentFromSpawn": {"translation": [0, 0, 0.4]}},
            {"name": "filter/groups/box", "prefabName": "box",
             "parentFromSpawn": {"translation": [0, 2, 0]}},
            {"name": "beside", "prefabName": "box", "parent": "filter/groups/box"}]})");
        WriteText(
            fx.dir / "leaf.superdex_lab",
            std::string{R"({"base": "task.superdex_lab", "embodimentBase": "station.superdex_lab",
          "controlBase": "control.superdex_lab", "slotMap": {"filter": "left"})"} +
                extra + "}");
        return LoadLabFile((fx.dir / "leaf.superdex_lab").generic_string(), cfg, err);
      };
  Context* const ctx = CreateContext(0);
  MOCHI_DEFER(DestroyContext(ctx));
  superdex::lab::LabKinds const& kinds = superdex::lab::test::AllKinds();

  ASSERT_TRUE(load("arm", "top")) << err;
  auto env = TaskEnv::Create(ctx, cfg, kinds, ExpectOK{});
  ASSERT_NE(env, nullptr);
  env->Reset(0, ExpectOK{});
  // The arm is turned 0.25 rad about Z, 0.625 m up.
  Real3 const low{0.5_r * std::cos(0.25_r), 0.5_r * std::sin(0.25_r), 0.725_r};
  EXPECT_EQ(env->TaskObjectActors().size(), 4u);
  for (auto const& [actor, object] : env->TaskObjectActors()) {
    Real3 const at = env->PhysicsScene().GetActor(actor)->GetRootTransform().GetTranslation();
    Real3 const expected = object == "low" ? low
        : object == "top"                  ? low + Real3{0_r, 0_r, 0.4_r}
                                           : Real3{0_r, 2_r, 0_r};
    EXPECT_NEAR(Norm(at - expected), 0_r, 1e-6_r) << object;
  }

  auto const suppress = SuppressLogError();
  // The object wouldn't follow a robot that has moved by the episode's start: with its mount, or
  // because it sags while the env settles.
  std::string const sagging =
      R"(, "sceneOverrides": [{"at": "bots/arm_left/parentFromBot",
        "value": {"translation": [0, 0, 0.5], "rotation": [0, 0.5, 0, 0.8660254]}}],
      "slots": {"left": {"botOverrides": [{"at": "links/arm/centerOfMass", "value": [0.1, 0, 0.25]}]}})";
  for (std::string const& moves :
       {std::string{R"(, "basePose": {"radius": [0.01, 0.01]})"},
        sagging + R"(, "settleSteps": 20)",
        sagging + R"(, "resetSettleSteps": 20)"}) {
    ASSERT_TRUE(load("arm", "top", moves)) << err;
    env = TaskEnv::Create(ctx, cfg, kinds, ExpectOK{});
    ASSERT_NE(env, nullptr);
    Error moved;
    env->Reset(0, moved);
    EXPECT_FALSE(moved.IsOK()) << moves;
  }
  ASSERT_TRUE(load("arm", "top", sagging)) << err;
  TaskEnv::Create(ctx, cfg, kinds, ExpectOK{})->Reset(0, ExpectOK{});

  ASSERT_TRUE(load("nail", "top")) << err;
  Error unknown;
  EXPECT_EQ(TaskEnv::Create(ctx, cfg, kinds, unknown), nullptr);
  EXPECT_FALSE(load("arm", "left/links/arm"));
  EXPECT_NE(err.find("such a name is a robot's link's"), std::string::npos) << err;
}

TEST(ComposedLabTest, ValueVerificationEnforcesEvidenceAndOverrideInvalidation) {
  auto dir = CreateTempDirectory("value_verification_test", ExpectOK{});
  auto const p = [&](char const* name) { return dir.Path() / name; };
  auto const findVal = [](LabVerificationReport const& r, std::string_view path) {
    for (auto const& v : r.values) {
      if (v.path == path)
        return v;
    }
    return VerifiedValue{};
  };
  auto const hashOf = [&](LabConfig const& c, std::string_view path) {
    return findVal(EvaluateLabVerification(c), path).valueHash;
  };
  auto const tagJson = [](std::string_view at,
                          std::string_view st,
                          std::string_view h,
                          std::string_view d,
                          std::string_view r) {
    picojson::object o{
        {"at", picojson::value{std::string(at)}}, {"status", picojson::value{std::string(st)}}};
    if (!h.empty())
      o["hash"] = picojson::value{std::string(h)};
    if (!d.empty())
      o["data"] = picojson::value{std::string(d)};
    if (!r.empty())
      o["report"] = picojson::value{std::string(r)};
    return picojson::value{o}.serialize();
  };

  WriteText(p("env.mochi_scene"), "{}");
  WriteText(
      p("other.superdex_bot"),
      R"({"name":"other","links":[{"name":"base","mass":1.0}],"joints":[{"name":"world","type":"Hard"}]})");
  WriteText(
      p("hand.superdex_bot"),
      R"({
        "name": "hand",
        "links": [
          {"name": "base", "mass": 1.0},
          {"name": "wrist", "parentLink": 0, "mass": 0.5,
           "sensors": [{"name": "wrist_cam", "type": "SENSOR_CAMERA", "params": "{}"}]}
        ],
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "friction": {"coulomb": 0.1}}
        ]
      })");
  std::string const baseBody = R"(
    "metadata": {"name": "unit_station"},
    "scene": {"baseScene": "env.mochi_scene"},
    "bots": [{
      "name": "hand", "path": "hand.superdex_bot",
      "overrides": [
        {"at": "links/wrist/sensors/wrist_cam/parentFromSensor", "value": {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1]}},
        {"at": "links/wrist/sensors/wrist_cam/params", "value": "{}"}
      ]
    }, {"name": "hand_r", "path": "hand.superdex_bot"}],
    "sensors": [{"name": "ego_color", "type": "SENSOR_CAMERA"}],
    "sceneCollision": [{
      "name": "table", "group": "scene", "shape": "box",
      "pose": {"translation": [0, 0, 0.5], "rotation": [0, 0, 0, 1]},
      "halfExtents": [0.5, 0.5, 0.02]
    }]
  )";
  WriteText(p("base.superdex_scene"), "{" + baseBody + "}");
  LabConfig cfg;
  cfg.source = p("leaf.superdex_lab").generic_string();
  cfg.botScene = p("base.superdex_scene").generic_string();
  std::string const hTable = hashOf(cfg, "sceneCollision/table");
  std::string const hBase = hashOf(cfg, "scene/baseScene");
  std::string const hBot = hashOf(cfg, "bots/hand/path");
  std::string const hMount = hashOf(cfg, "bots/hand/parentFromBot");
  std::string const hWrist =
      hashOf(cfg, "bots/hand/overrides/links/wrist/sensors/wrist_cam/parentFromSensor");
  std::string const hEgoP = hashOf(cfg, "sensors/ego_color/params");
  ASSERT_FALSE(hTable.empty());

  // Rewrite base scene with verified fingerprints + deliberate evidence/wildcard/hash violations.
  WriteText(
      p("base.superdex_scene"),
      "{\"verification\": [" +
          tagJson("sceneCollision/table", "golden", hTable, "d/m.json", "r/m.html") + "," +
          tagJson("scene/baseScene", "golden", hBase, "d/t.json", "") + "," +
          tagJson("bots/hand/path", "measured", hBot, "   ", "") + "," +
          tagJson("bots/hand/parentFromBot", "golden", hMount, "d/b.json", "r/b.html") + "," +
          tagJson(
              "bots/hand/overrides/links/wrist/sensors/wrist_cam/parentFromSensor",
              "measured",
              hWrist,
              "d/w.json",
              "") +
          "," + tagJson("sensors/ego_color/params", "measured", hEgoP, "d/ego/", "") + "," +
          tagJson("sensors/ego_color/*", "golden", hEgoP, "d/ego/", "r/ego.html") + "]," +
          baseBody + "}");
  LabVerificationReport const baseRep = EvaluateLabVerification(cfg);
  EXPECT_EQ(findVal(baseRep, "sceneCollision/table").status, "golden");
  EXPECT_EQ(findVal(baseRep, "scene/baseScene").status, "measured");
  EXPECT_EQ(findVal(baseRep, "bots/hand/path").status, "placeholder");
  EXPECT_EQ(
      findVal(baseRep, "sensors/ego_color/params").status,
      "placeholder"); // wildcard golden rejected
  EXPECT_EQ(findVal(baseRep, "bots/hand/parentFromBot").status, "golden");
  EXPECT_EQ(
      findVal(baseRep, "bots/hand/overrides/links/wrist/sensors/wrist_cam/params").status,
      "placeholder");

  // Wildcard override changes hash -> placeholder; disabled override preserves hash -> golden.
  WriteText(
      p("wildcard_child.superdex_scene"),
      R"({
        "metadata": {"name": "unit_station"},
        "base": "base.superdex_scene",
        "overrides": [
          {"at": "sceneCollision/*/pose/translation", "value": [0, 0, 0.6]},
          {"at": "bots/hand/parentFromBot/translation", "value": [1, 0, 0], "enabled": false}
        ]
      })");
  cfg.botScene = p("wildcard_child.superdex_scene").generic_string();
  LabVerificationReport const wcRep = EvaluateLabVerification(cfg);
  EXPECT_EQ(findVal(wcRep, "sceneCollision/table").status, "placeholder");
  EXPECT_EQ(findVal(wcRep, "bots/hand/parentFromBot").status, "golden");

  // Re-tagging with the new hash restores measured; descendant placeholder revokes parent cleanly.
  std::string const hTable2 = findVal(wcRep, "sceneCollision/table").valueHash;
  EXPECT_NE(hTable2, hTable);
  WriteText(
      p("retagged.superdex_scene"),
      "{\"metadata\":{\"name\":\"unit_station\"},\"base\":\"wildcard_child.superdex_scene\","
      "\"verification\":[" +
          tagJson("sceneCollision/table", "measured", hTable2, "d/t2.json", "") +
          ",{\"at\":\"bots/*/parentFromBot/translation\",\"status\":\"placeholder\",\"note\":\"revoked\"}]}");
  cfg.botScene = p("retagged.superdex_scene").generic_string();
  LabVerificationReport const rtRep = EvaluateLabVerification(cfg);
  EXPECT_EQ(findVal(rtRep, "sceneCollision/table").status, "measured");
  EXPECT_EQ(findVal(rtRep, "sceneCollision/table").data, "d/t2.json");
  EXPECT_EQ(findVal(rtRep, "bots/hand/parentFromBot").status, "placeholder");

  // Open `abstract` paths stay placeholder even with matching hash + lab golden tag.
  WriteText(
      p("abstract_base.superdex_scene"),
      R"({
        "metadata": {"name": "open_station"},
        "abstract": ["sensors/ego_color/parentFromSensor", "bots/hand/overrides"],
        "bots": [{"name": "hand", "path": "hand.superdex_bot"}],
        "sensors": [{"name": "ego_color", "type": "SENSOR_CAMERA"}]
      })");
  LabConfig absCfg;
  absCfg.botScene = p("abstract_base.superdex_scene").generic_string();
  std::string const hAbsPose = hashOf(absCfg, "sensors/ego_color/parentFromSensor");
  std::string const hAbsPar = hashOf(absCfg, "sensors/ego_color/params");
  absCfg.verification = {
      superdex::robotics::VerificationEntry{
          mochi::DynamicString("sensors/ego_color/parentFromSensor"),
          mochi::DynamicString("golden"),
          mochi::DynamicString(hAbsPose),
          mochi::DynamicString("d"),
          mochi::DynamicString("r"),
          {},
          {}},
      superdex::robotics::VerificationEntry{
          mochi::DynamicString("sensors/ego_color/params"),
          mochi::DynamicString("golden"),
          mochi::DynamicString(hAbsPar),
          mochi::DynamicString("d"),
          mochi::DynamicString("r"),
          {},
          {}}};
  LabVerificationReport const absRep = EvaluateLabVerification(absCfg);
  EXPECT_EQ(findVal(absRep, "sensors/ego_color/parentFromSensor").status, "placeholder");
  EXPECT_EQ(findVal(absRep, "bots/hand/overrides").status, "placeholder");
  EXPECT_EQ(findVal(absRep, "sensors/ego_color/params").status, "golden");

  // Multi-axis lab: slotMap, labOverrides, sceneOverrides, aggregate wildcard botOverrides,
  // variant actuator change, dump/reload, scene swap, softLimitFactor revert, and error
  // diagnostics.
  WriteText(
      p("emb.embodiment.superdex_lab"),
      R"({
        "scene": "base.superdex_scene",
        "integration": {"physicsHz": 200},
        "embodiment": {"slots": {
          "left": {"bot": "hand", "driver": {"gravity": "robot", "totalLimit": [61.0]}, "gravityCompensated": false, "endEffectorGravity": true},
          "right": {"bot": "hand_r", "driver": {"gravity": "robot", "totalLimit": [61.0]}, "gravityCompensated": false, "endEffectorGravity": true}
        }}
      })");
  WriteText(
      p("ctrl.control.superdex_lab"),
      R"({
        "control": {"controlHz": 20, "actions": [
          {"controller": "left.arm", "scale": [1, 1, 1, 1, 1, 1]},
          {"controller": "right.arm", "scale": [1, 1, 1, 1, 1, 1]}
        ]},
        "slots": {
          "left": {"controllers": {"arm": "idc_jsc"}, "controllerModelSource": "golden_ir", "controllerCalibration": {"mode": "zero"}, "controllerLimits": {"effortLimits": {"j1": 10.0}}},
          "right": {"controllers": {"arm": "jsc_v3"}, "controllerModelSource": "golden_ir", "controllerCalibration": {"mode": "zero"}, "controllerLimits": {"effortLimits": {"j1": 10.0}}}
        }
      })");
  WriteText(
      p("probe_plain.superdex_lab"),
      R"({"embodimentBase":"emb.embodiment.superdex_lab","controlBase":"ctrl.control.superdex_lab","slotMap":{"left":"right","right":"left"},"reset":{"episodeS":10.0}})");
  LabConfig plain;
  std::string err;
  ASSERT_TRUE(LoadLabFile(p("probe_plain.superdex_lab").generic_string(), plain, err)) << err;
  std::string const hDrv = hashOf(plain, "slots/left/driver");
  std::string const hLim = hashOf(plain, "slots/right/controllerLimits");
  std::string const hAct = hashOf(plain, "slots/right/actuators");

  WriteText(
      p("emb.embodiment.superdex_lab"),
      "{\"scene\":\"base.superdex_scene\",\"integration\":{\"physicsHz\":200},"
      "\"embodiment\":{\"slots\":{"
      "\"left\":{\"bot\":\"hand\",\"driver\":{\"gravity\":\"robot\",\"totalLimit\":[61.0]},\"gravityCompensated\":false,\"endEffectorGravity\":true},"
      "\"right\":{\"bot\":\"hand_r\",\"driver\":{\"gravity\":\"robot\",\"totalLimit\":[61.0]},\"gravityCompensated\":false,\"endEffectorGravity\":true}}},"
      "\"verification\":[" +
          tagJson("slots/left/driver", "golden", hDrv, "d/drv.json", "r/drv.html") + "," +
          tagJson("slots/right/driver", "golden", hDrv, "d/drv.json", "r/drv.html") + "," +
          tagJson("bots/hand/path", "golden", hBot, "d/bot.json", "r/bot.html") + "]}");
  WriteText(
      p("ctrl.control.superdex_lab"),
      "{\"control\":{\"controlHz\":20,\"actions\":["
      "{\"controller\":\"left.arm\",\"scale\":[1,1,1,1,1,1]},"
      "{\"controller\":\"right.arm\",\"scale\":[1,1,1,1,1,1]}]},"
      "\"verification\":[" +
          tagJson("slots/left/controllerLimits", "golden", hLim, "d/lim.json", "r/lim.html") + "," +
          tagJson("slots/left/actuators", "golden", hAct, "d/act.json", "r/act.html") +
          "],"
          "\"slots\":{"
          "\"left\":{\"controllers\":{\"arm\":\"idc_jsc\"},\"controllerModelSource\":\"golden_ir\",\"controllerCalibration\":{\"mode\":\"zero\"},\"controllerLimits\":{\"effortLimits\":{\"j1\":10.0}}},"
          "\"right\":{\"controllers\":{\"arm\":\"jsc_v3\"},\"controllerModelSource\":\"golden_ir\",\"controllerCalibration\":{\"mode\":\"zero\"},\"controllerLimits\":{\"effortLimits\":{\"j1\":10.0}}}}}");

  WriteText(
      p("leaf.superdex_lab"),
      R"({
        "embodimentBase": "emb.embodiment.superdex_lab",
        "controlBase": "ctrl.control.superdex_lab",
        "slotMap": {"left": "right", "right": "left"},
        "reset": {"episodeS": 10.0},
        "variants": {"use_explicit": {"embodiment": {"actuatorMode": "explicit"}}},
        "verification": [
          {"at": "bots/not-a-bot/overrides/fake", "status": "golden", "hash": "xxh3_64:0", "data": "d", "report": "r"},
          {"at": "bots/hand/overrides/joints/j999/friction/coulomb", "status": "golden", "hash": "xxh3_64:0", "data": "d", "report": "r"}
        ],
        "labOverrides": [
          {"at": "slots/right/driver/totalLimit", "value": [59.0]},
          {"at": "slots/left/softLimitFactor", "value": 0.45},
          {"at": "sceneOverrides", "value": [
            {"at": "bots/hand/parentFromBot/translation", "value": [0.1, 0, 0]},
            {"at": "bots/hand/hasGravity", "value": false},
            {"op": "insert", "at": "sensors/extra_cam", "value": {"name": "extra_cam", "type": "SENSOR_CAMERA"}}
          ]},
          {"at": "slots/left/botOverrides", "value": [
            {"at": "links/wrist/sensors/wrist_cam/parentFromSensor/translation", "value": [0.05, 0, 0]},
            {"at": "joints/j*/friction", "value": {"coulomb": 0.01}}
          ]}
        ]
      })");
  LabConfig merged;
  ASSERT_TRUE(LoadLabFile(p("leaf.superdex_lab").generic_string(), merged, err)) << err;
  LabVerificationReport const labRep = EvaluateLabVerification(merged);
  EXPECT_EQ(findVal(labRep, "slots/right/controllerLimits").status, "golden");
  EXPECT_EQ(findVal(labRep, "slots/left/controllerLimits").status, "placeholder");
  EXPECT_EQ(findVal(labRep, "slots/left/driver").status, "golden");
  EXPECT_EQ(findVal(labRep, "slots/right/driver").status, "placeholder");
  EXPECT_TRUE(findVal(labRep, "slots/left/actuators").path.empty());
  EXPECT_EQ(findVal(labRep, "slots/right/actuators").status, "golden");
  EXPECT_TRUE(findVal(labRep, "bots/not-a-bot/overrides/fake").path.empty());
  EXPECT_TRUE(findVal(labRep, "bots/hand/overrides/joints/j999/friction/coulomb").path.empty());
  EXPECT_EQ(
      findVal(labRep, "bots/hand/overrides/joints/j1/friction/coulomb").status, "placeholder");
  EXPECT_EQ(
      findVal(labRep, "bots/hand/overrides/links/wrist/sensors/wrist_cam/parentFromSensor").status,
      "placeholder");
  EXPECT_EQ(findVal(labRep, "bots/hand/parentFromBot").status, "placeholder");
  EXPECT_EQ(findVal(labRep, "bots/hand/hasGravity").status, "placeholder");
  EXPECT_EQ(findVal(labRep, "sensors/extra_cam/params").status, "placeholder");
  EXPECT_NE(
      findVal(labRep, "slots/right/controllerLimits").sourceFile.find("ctrl.control"),
      std::string::npos);

  LabConfig varMerged;
  ASSERT_TRUE(LoadLabFile(p("leaf.superdex_lab").generic_string(), "use_explicit", varMerged, err))
      << err;
  EXPECT_EQ(
      findVal(EvaluateLabVerification(varMerged), "slots/right/actuators").status, "placeholder");

  // Dump -> reload preserves every invalidation AND still detects in-place file edits.
  WriteText(p("dumped.superdex_lab"), DumpLabConfig(merged));
  LabConfig reloaded;
  ASSERT_TRUE(LoadLabFile(p("dumped.superdex_lab").generic_string(), reloaded, err)) << err;
  LabVerificationReport const reloadRep = EvaluateLabVerification(reloaded);
  EXPECT_EQ(findVal(reloadRep, "bots/hand/parentFromBot").status, "placeholder");
  EXPECT_EQ(
      findVal(reloadRep, "bots/hand/overrides/joints/j1/friction/coulomb").status, "placeholder");
  EXPECT_EQ(findVal(reloadRep, "slots/right/driver").status, "placeholder");
  EXPECT_EQ(findVal(reloadRep, "slots/right/controllerLimits").status, "golden");

  // Reverting softLimitFactor 0.45 -> 1.0 keeps controllerLimits discovered as placeholder.
  WriteText(
      p("soft_base.superdex_lab"),
      R"({"scene":"base.superdex_scene","integration":{"physicsHz":200},"control":{"controlHz":20},"reset":{"episodeS":10.0},"embodiment":{"slots":{"right":{"bot":"hand","softLimitFactor":0.45}}}})");
  LabConfig sb;
  ASSERT_TRUE(LoadLabFile(p("soft_base.superdex_lab").generic_string(), sb, err)) << err;
  WriteText(
      p("soft_base.superdex_lab"),
      "{\"scene\":\"base.superdex_scene\",\"integration\":{\"physicsHz\":200},\"control\":{\"controlHz\":20},\"reset\":{\"episodeS\":10.0},\"embodiment\":{\"slots\":{\"right\":{\"bot\":\"hand\",\"softLimitFactor\":0.45}}},\"verification\":[" +
          tagJson(
              "slots/right/controllerLimits",
              "golden",
              hashOf(sb, "slots/right/controllerLimits"),
              "d",
              "r") +
          "]}");
  WriteText(
      p("soft_rev.superdex_lab"),
      R"({"base":"soft_base.superdex_lab","labOverrides":[{"at":"slots/right/softLimitFactor","value":1.0}]})");
  LabConfig softRev;
  ASSERT_TRUE(LoadLabFile(p("soft_rev.superdex_lab").generic_string(), softRev, err)) << err;
  EXPECT_EQ(
      findVal(EvaluateLabVerification(softRev), "slots/right/controllerLimits").status,
      "placeholder");

  // Scene swap via labOverrides invalidates inherited bot hash; malformed/missing botOverrides
  // report error.
  WriteText(
      p("alt_scene.superdex_scene"),
      R"({"metadata":{"name":"alt"},"bots":[{"name":"hand","path":"other.superdex_bot"}]})");
  WriteText(
      p("swap_scene.superdex_lab"),
      "{\"embodimentBase\":\"emb.embodiment.superdex_lab\",\"controlBase\":\"ctrl.control.superdex_lab\","
      "\"reset\":{\"episodeS\":10.0},\"labOverrides\":[{\"at\":\"scene\",\"value\":\"" +
          p("alt_scene.superdex_scene").generic_string() + "\"}]}");
  LabConfig swapped;
  ASSERT_TRUE(LoadLabFile(p("swap_scene.superdex_lab").generic_string(), swapped, err)) << err;
  EXPECT_EQ(findVal(EvaluateLabVerification(swapped), "bots/hand/path").status, "placeholder");

  WriteText(
      p("bad_bot_ov.superdex_lab"),
      R"({
        "embodimentBase": "emb.embodiment.superdex_lab",
        "controlBase": "ctrl.control.superdex_lab",
        "reset": {"episodeS": 10.0},
        "slots": {
          "left": {"botOverrides": [{"at": "joints/j*/friction", "value": {"typo": 1}}]},
          "right": {"bot": "missing_bot", "botOverrides": [{"at": "joints/j1/friction", "value": {"coulomb": 0.01}}]}
        }
      })");
  LabConfig badBotOv;
  ASSERT_TRUE(LoadLabFile(p("bad_bot_ov.superdex_lab").generic_string(), badBotOv, err)) << err;
  LabVerificationReport const badRep = EvaluateLabVerification(badBotOv);
  VerifiedValue const badLeft = findVal(badRep, "slots/left/botOverrides");
  EXPECT_EQ(badLeft.rawStatus, "error");
  EXPECT_NE(badLeft.note.find("typo"), std::string::npos);
  EXPECT_EQ(findVal(badRep, "slots/right/botOverrides").rawStatus, "error");
  EXPECT_TRUE(findVal(badRep, "bots/missing_bot/overrides/joints/j1/friction").path.empty());

  // Missing referenced file emits exactly ONE error row (no duplicate); disabled botOverrides
  // preserve bot hash; in-place `.superdex_bot` edit invalidates `bots/hand/path` hash.
  LabConfig missSpec = plain;
  missSpec.sharedIk.spec = (dir.Path() / "no-such-spec.json").generic_string();
  LabVerificationReport const missSpecRep = EvaluateLabVerification(missSpec);
  EXPECT_EQ(
      std::count_if(
          missSpecRep.values.begin(),
          missSpecRep.values.end(),
          [](VerifiedValue const& v) { return v.path == "control/sharedIk"; }),
      1);
  EXPECT_EQ(findVal(missSpecRep, "control/sharedIk").rawStatus, "error");

  ASSERT_TRUE(LoadLabFile(p("probe_plain.superdex_lab").generic_string(), plain, err)) << err;
  std::string const botHashBefore = hashOf(plain, "bots/hand/path");
  EXPECT_EQ(findVal(EvaluateLabVerification(plain), "bots/hand/path").status, "golden");
  LabConfig noopOv = plain;
  noopOv.slots["left"].botOverrides = ParseTestOverrides(
      R"([{"at":"joints/j1/friction","value":{"coulomb":0.5},"enabled":false}])");
  EXPECT_EQ(hashOf(noopOv, "bots/hand/path"), botHashBefore);
  WriteText(
      p("hand.superdex_bot"),
      R"({"name":"hand","links":[{"name":"base","mass":1.0},{"name":"wrist","parentLink":0,"mass":0.5,"sensors":[{"name":"wrist_cam","type":"SENSOR_CAMERA","params":"{}"}]}],"joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"friction":{"coulomb":0.2}}]})");
  EXPECT_EQ(findVal(EvaluateLabVerification(plain), "bots/hand/path").status, "placeholder");

  // Labs with zero verification tags stay silent on load while explicit status still lists every
  // value as untagged; adding a single tag activates the summary across all untagged values.
  WriteText(
      p("untagged.superdex_scene"),
      R"({"metadata":{"name":"untagged_station"},"scene":{"baseScene":"env.mochi_scene"},"bots":[{"name":"hand","path":"hand.superdex_bot"}],"slots":[{"name":"left","controlledBots":["hand"]}]})");
  LabConfig untaggedCfg;
  untaggedCfg.botScene = p("untagged.superdex_scene").generic_string();
  LabVerificationReport const untaggedRep = EvaluateLabVerification(untaggedCfg);
  EXPECT_TRUE(untaggedRep.hasStation);
  EXPECT_FALSE(untaggedRep.hasTags);
  EXPECT_GT(untaggedRep.placeholder, 0);
  EXPECT_EQ(untaggedRep.placeholder, untaggedRep.total);
  EXPECT_TRUE(FormatVerificationWarning(untaggedRep, "untagged.superdex_lab").empty());
  EXPECT_NE(
      FormatVerificationTable(untaggedRep, "untagged.superdex_lab")
          .find("untagged (defaults to placeholder)"),
      std::string::npos);
  superdex::robotics::VerificationEntry oneTag;
  oneTag.at = mochi::DynamicString("bots/hand/path");
  oneTag.status = mochi::DynamicString("placeholder");
  untaggedCfg.verification.push_back(std::move(oneTag));
  LabVerificationReport const oneTagRep = EvaluateLabVerification(untaggedCfg);
  EXPECT_TRUE(oneTagRep.hasTags);
  EXPECT_FALSE(FormatVerificationWarning(oneTagRep, "untagged.superdex_lab").empty());

  // Malformed non-array verification rejected; missing scene reports placeholder error.
  WriteText(p("bad_base.superdex_lab"), R"({"verification": {"at": "x"}})");
  WriteText(
      p("good_leaf.superdex_lab"), R"({"base": "bad_base.superdex_lab", "verification": []})");
  LabConfig badCfg;
  EXPECT_FALSE(LoadLabFile(p("good_leaf.superdex_lab").generic_string(), badCfg, err));
  EXPECT_NE(err.find("verification must be a JSON array"), std::string::npos) << err;
  LabConfig missingScene;
  missingScene.botScene = p("missing.superdex_scene").generic_string();
  EXPECT_EQ(
      findVal(EvaluateLabVerification(missingScene), "embodiment/scene").status, "placeholder");
}

VerifiedValue FindVerifiedValue(LabVerificationReport const& r, std::string_view path) {
  for (VerifiedValue const& v : r.values) {
    if (v.path == path) {
      return v;
    }
  }
  return VerifiedValue{};
}

void AddGoldenVerificationTag(LabConfig& c, std::string_view at, std::string_view h) {
  superdex::robotics::VerificationEntry e;
  e.at = mochi::DynamicString(at);
  e.status = mochi::DynamicString("golden");
  e.hash = mochi::DynamicString(h);
  e.data = mochi::DynamicString("d/ok.json");
  e.report = mochi::DynamicString("r/ok.html");
  c.verification.push_back(std::move(e));
}

TEST(ComposedLabTest, ValueVerificationHashesTransitiveDepsAndEndEffector) {
  auto dir = CreateTempDirectory("value_verification_transitive", ExpectOK{});
  auto const p = [&](char const* name) { return dir.Path() / name; };

  WriteText(p("auth.json"), R"({"version":1,"massScale":1.0})");
  WriteText(p("bundle.json"), R"({"schema":"superdex_controller_bundle/1","rev":1})");
  WriteText(
      p("base_hand.superdex_bot"),
      R"({"name":"hand","links":[{"name":"base","mass":1.0},{"name":"wrist","parentLink":0,"mass":0.5}],"joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"friction":{"coulomb":0.1}}]})");
  WriteText(
      p("child_hand.superdex_bot"),
      R"({"name":"hand","base":"base_hand.superdex_bot","modifications":[{"Override":{"entries":[{"at":"joints/j1/friction/coulomb","value":0.25}]}}]})");
  WriteText(
      p("station.superdex_scene"),
      R"({"metadata":{"name":"trans_station"},"slots":[{"name":"left","controlledBots":["hand"]}],"bots":[{"name":"hand","path":"child_hand.superdex_bot"}]})");
  WriteText(
      p("emb.embodiment.superdex_lab"),
      R"({"scene":"station.superdex_scene","integration":{"physicsHz":200},"embodiment":{"slots":{"left":{"bot":"hand","driver":{"gravity":"robot","totalLimit":[61.0]},"gravityCompensated":false,"endEffectorGravity":true}}}})");
  WriteText(
      p("ctrl.control.superdex_lab"),
      R"({"control":{"controlHz":50,"actions":[{"controller":"left.arm","scale":[1,1,1,1,1,1]}]},"slots":{"left":{"controllers":{"arm":"jsc_v3","end_effector":"joint_pd"},"controllerModelSource":"golden_ir","controllerCalibration":{"mode":"vetted_calibration","authorityArtifact":"auth.json","authorityHash":"h1","authorityVersion":"v1"},"controllerLimits":{"effortLimits":{"j1":10.0}}}}})");
  WriteText(
      p("lab.superdex_lab"),
      R"({"embodimentBase":"emb.embodiment.superdex_lab","controlBase":"ctrl.control.superdex_lab","reset":{"episodeS":1.0}})");

  LabConfig cfg;
  std::string err;
  ASSERT_TRUE(LoadLabFile(p("lab.superdex_lab").generic_string(), cfg, err)) << err;
  LabVerificationReport const initial = EvaluateLabVerification(cfg);
  std::string const hBot = FindVerifiedValue(initial, "bots/hand/path").valueHash;
  std::string const hCal = FindVerifiedValue(initial, "slots/left/controllerCalibration").valueHash;
  std::string const hAct = FindVerifiedValue(initial, "slots/left/actuators").valueHash;
  ASSERT_FALSE(hBot.empty());
  ASSERT_FALSE(hCal.empty());
  ASSERT_FALSE(hAct.empty());

  AddGoldenVerificationTag(cfg, "bots/hand/path", hBot);
  AddGoldenVerificationTag(cfg, "slots/left/controllerCalibration", hCal);
  AddGoldenVerificationTag(cfg, "slots/left/actuators", hAct);
  LabVerificationReport const verified = EvaluateLabVerification(cfg);
  EXPECT_EQ(FindVerifiedValue(verified, "bots/hand/path").status, "golden");
  EXPECT_EQ(FindVerifiedValue(verified, "slots/left/controllerCalibration").status, "golden");
  EXPECT_EQ(FindVerifiedValue(verified, "slots/left/actuators").status, "golden");

  // Switch end-effector type.
  LabConfig switched = cfg;
  switched.slots["left"].controllers["end_effector"] = "actuator";
  VerifiedValue const switchedAct =
      FindVerifiedValue(EvaluateLabVerification(switched), "slots/left/actuators");
  EXPECT_EQ(switchedAct.status, "placeholder");
  EXPECT_EQ(switchedAct.downgradeReason, "value changed since it was verified");

  // Edit authority file.
  WriteText(p("auth.json"), R"({"version":2,"massScale":1.25})");
  VerifiedValue const editedAuth =
      FindVerifiedValue(EvaluateLabVerification(cfg), "slots/left/controllerCalibration");
  EXPECT_EQ(editedAuth.status, "placeholder");
  EXPECT_EQ(editedAuth.downgradeReason, "value changed since it was verified");

  // Edit base bot file.
  WriteText(
      p("base_hand.superdex_bot"),
      R"({"name":"hand","links":[{"name":"base","mass":2.5},{"name":"wrist","parentLink":0,"mass":0.5}],"joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"friction":{"coulomb":0.1}}]})");
  VerifiedValue const editedBase =
      FindVerifiedValue(EvaluateLabVerification(cfg), "bots/hand/path");
  EXPECT_EQ(editedBase.status, "placeholder");
  EXPECT_EQ(editedBase.downgradeReason, "value changed since it was verified");

  // Edit bundle file.
  LabConfig bundled = cfg;
  bundled.slots["left"].controllerModelSource = "golden_bundle";
  bundled.slots["left"].controllerBundle = p("bundle.json").generic_string();
  bundled.slots["left"].controllerCalibration.clear();
  bundled.verification.clear();
  LabVerificationReport const bInit = EvaluateLabVerification(bundled);
  std::string const hBCal = FindVerifiedValue(bInit, "slots/left/controllerCalibration").valueHash;
  std::string const hBLim = FindVerifiedValue(bInit, "slots/left/controllerLimits").valueHash;
  AddGoldenVerificationTag(bundled, "slots/left/controllerCalibration", hBCal);
  AddGoldenVerificationTag(bundled, "slots/left/controllerLimits", hBLim);
  EXPECT_EQ(
      FindVerifiedValue(EvaluateLabVerification(bundled), "slots/left/controllerCalibration")
          .status,
      "golden");
  EXPECT_EQ(
      FindVerifiedValue(EvaluateLabVerification(bundled), "slots/left/controllerLimits").status,
      "golden");
  WriteText(p("bundle.json"), R"({"schema":"superdex_controller_bundle/1","rev":2})");
  LabVerificationReport const bAfter = EvaluateLabVerification(bundled);
  EXPECT_EQ(FindVerifiedValue(bAfter, "slots/left/controllerCalibration").status, "placeholder");
  EXPECT_EQ(
      FindVerifiedValue(bAfter, "slots/left/controllerCalibration").downgradeReason,
      "value changed since it was verified");
  EXPECT_EQ(FindVerifiedValue(bAfter, "slots/left/controllerLimits").status, "placeholder");
  EXPECT_EQ(
      FindVerifiedValue(bAfter, "slots/left/controllerLimits").downgradeReason,
      "value changed since it was verified");
}

TEST(ComposedLabTest, ValueVerificationResolvesBundleAgainstSceneDirAndAuthAnchor) {
  auto dir = CreateTempDirectory("value_verification_bundle_anchor", ExpectOK{});
  auto const p = [&](std::string_view rel) { return dir.Path() / rel; };

  WriteText(
      p("base_hand.superdex_bot"),
      R"({"name":"hand","links":[{"name":"base","mass":1.0},{"name":"wrist","parentLink":0,"mass":0.5}],"joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"friction":{"coulomb":0.1}}]})");
  WriteText(
      p("station.superdex_scene"),
      R"({"metadata":{"name":"bundle_station"},"slots":[{"name":"left","controlledBots":["hand"]}],"bots":[{"name":"hand","path":"base_hand.superdex_bot"}]})");
  WriteText(
      p("controller_bundle/left.json"), R"({"schema":"superdex_controller_bundle/1","rev":1})");
  WriteText(p("shared/auth.json"), R"({"version":1,"massScale":1.0})");
  WriteText(p("controls/local_auth.json"), R"({"version":1,"massScale":2.0})");
  WriteText(
      p("labs/emb.embodiment.superdex_lab"),
      R"({"scene":"../station.superdex_scene","integration":{"physicsHz":200},"embodiment":{"slots":{"left":{"bot":"hand","driver":{"gravity":"robot","totalLimit":[61.0]},"gravityCompensated":false,"endEffectorGravity":true}}}})");
  WriteText(
      p("controls/ctrl.control.superdex_lab"),
      R"({"control":{"controlHz":50,"actions":[{"controller":"left.arm","scale":[1,1,1,1,1,1]}]},"slots":{"left":{"controllers":{"arm":"jsc_v3"},"controllerModelSource":"golden_bundle","controllerBundle":"controller_bundle/left.json","controllerLimits":{"effortLimits":{"j1":10.0}}}}})");
  WriteText(
      p("labs/lab.superdex_lab"),
      R"({"embodimentBase":"emb.embodiment.superdex_lab","controlBase":"../controls/ctrl.control.superdex_lab","reset":{"episodeS":1.0}})");

  ASSERT_FALSE(std::filesystem::exists("controller_bundle/left.json"));

  // Bundle in scene dir while lab lives in labs/.
  LabConfig cfg;
  std::string err;
  ASSERT_TRUE(LoadLabFile(p("labs/lab.superdex_lab").generic_string(), cfg, err)) << err;
  LabVerificationReport const bInit = EvaluateLabVerification(cfg);
  std::string const hCal = FindVerifiedValue(bInit, "slots/left/controllerCalibration").valueHash;
  std::string const hLim = FindVerifiedValue(bInit, "slots/left/controllerLimits").valueHash;
  ASSERT_FALSE(hCal.empty());
  ASSERT_FALSE(hLim.empty());
  AddGoldenVerificationTag(cfg, "slots/left/controllerCalibration", hCal);
  AddGoldenVerificationTag(cfg, "slots/left/controllerLimits", hLim);
  LabVerificationReport const bGold = EvaluateLabVerification(cfg);
  EXPECT_EQ(FindVerifiedValue(bGold, "slots/left/controllerCalibration").status, "golden");
  EXPECT_EQ(FindVerifiedValue(bGold, "slots/left/controllerLimits").status, "golden");

  WriteText(
      p("controller_bundle/left.json"), R"({"schema":"superdex_controller_bundle/1","rev":2})");
  LabVerificationReport const bChanged = EvaluateLabVerification(cfg);
  EXPECT_EQ(FindVerifiedValue(bChanged, "slots/left/controllerCalibration").status, "placeholder");
  EXPECT_EQ(
      FindVerifiedValue(bChanged, "slots/left/controllerCalibration").downgradeReason,
      "value changed since it was verified");
  EXPECT_EQ(FindVerifiedValue(bChanged, "slots/left/controllerLimits").status, "placeholder");
  EXPECT_EQ(
      FindVerifiedValue(bChanged, "slots/left/controllerLimits").downgradeReason,
      "value changed since it was verified");

  // Root-prefixed auth path.
  LabConfig memRoot = cfg;
  memRoot.verification.clear();
  memRoot.slots["left"].controllerModelSource = "golden_ir";
  memRoot.slots["left"].controllerBundle.clear();
  memRoot.slots["left"].controllerCalibration =
      R"({"mode":"vetted_calibration","authorityArtifact":"//shared/auth.json","authorityHash":"h1","authorityVersion":"v1"})";
  LabVerificationReport const rInit = EvaluateLabVerification(memRoot);
  std::string const hRoot = FindVerifiedValue(rInit, "slots/left/controllerCalibration").valueHash;
  ASSERT_FALSE(hRoot.empty());
  AddGoldenVerificationTag(memRoot, "slots/left/controllerCalibration", hRoot);
  EXPECT_EQ(
      FindVerifiedValue(EvaluateLabVerification(memRoot), "slots/left/controllerCalibration")
          .status,
      "golden");
  WriteText(p("shared/auth.json"), R"({"version":2,"massScale":1.5})");
  VerifiedValue const rChanged =
      FindVerifiedValue(EvaluateLabVerification(memRoot), "slots/left/controllerCalibration");
  EXPECT_EQ(rChanged.status, "placeholder");
  EXPECT_EQ(rChanged.downgradeReason, "value changed since it was verified");

  // Relative auth path.
  LabConfig memRel = memRoot;
  memRel.verification.clear();
  memRel.slots["left"].controllerCalibration =
      R"({"mode":"vetted_calibration","authorityArtifact":"local_auth.json","authorityHash":"h2","authorityVersion":"v1"})";
  LabVerificationReport const lInit = EvaluateLabVerification(memRel);
  std::string const hLocal = FindVerifiedValue(lInit, "slots/left/controllerCalibration").valueHash;
  ASSERT_FALSE(hLocal.empty());
  AddGoldenVerificationTag(memRel, "slots/left/controllerCalibration", hLocal);
  EXPECT_EQ(
      FindVerifiedValue(EvaluateLabVerification(memRel), "slots/left/controllerCalibration").status,
      "golden");
  WriteText(p("controls/local_auth.json"), R"({"version":2,"massScale":2.5})");
  VerifiedValue const lChanged =
      FindVerifiedValue(EvaluateLabVerification(memRel), "slots/left/controllerCalibration");
  EXPECT_EQ(lChanged.status, "placeholder");
  EXPECT_EQ(lChanged.downgradeReason, "value changed since it was verified");
}

TEST(ComposedLabTest, ValueVerificationHandlesRelativeSceneCwdDecoyAndMissingGoldenBot) {
  auto dir = CreateTempDirectory("value_verification_edge_cases", ExpectOK{});
  auto const p = [&](std::string_view rel) { return dir.Path() / rel; };

  WriteText(
      p("station/base_hand.superdex_bot"),
      R"({"name":"hand","links":[{"name":"base","mass":1.0},{"name":"wrist","parentLink":0,"mass":0.5}],"joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"friction":{"coulomb":0.1}}]})");
  WriteText(
      p("station/child_hand.superdex_bot"),
      R"({"name":"hand","base":"base_hand.superdex_bot","modifications":[{"Override":{"entries":[{"at":"joints/j1/friction/coulomb","value":0.25}]}}]})");
  WriteText(
      p("station/station.superdex_scene"),
      R"({"metadata":{"name":"edge_station"},"slots":[{"name":"left","controlledBots":["hand"]}],"bots":[{"name":"hand","path":"child_hand.superdex_bot"}]})");
  WriteText(
      p("station/controller_bundle/left.json"),
      R"({"schema":"superdex_controller_bundle/1","rev":1})");
  WriteText(p("station/labs/.keep"), "");

  // Relative scene path resolved from config dir.
  LabConfig inMem;
  inMem.directory = p("station/labs").generic_string();
  inMem.botScene = "../station.superdex_scene";
  SlotBot bundleSlot;
  bundleSlot.bot = "hand";
  bundleSlot.controllers["arm"] = "jsc_v3";
  bundleSlot.controllerModelSource = "golden_bundle";
  bundleSlot.controllerBundle = "controller_bundle/left.json";
  inMem.slots["left"] = bundleSlot;
  LabVerificationReport const memInit = EvaluateLabVerification(inMem);
  std::string const hMemCal =
      FindVerifiedValue(memInit, "slots/left/controllerCalibration").valueHash;
  ASSERT_FALSE(hMemCal.empty());
  AddGoldenVerificationTag(inMem, "slots/left/controllerCalibration", hMemCal);
  EXPECT_EQ(
      FindVerifiedValue(EvaluateLabVerification(inMem), "slots/left/controllerCalibration").status,
      "golden");
  LabConfig sourceReloadCfg = inMem;
  sourceReloadCfg.directory.clear();
  sourceReloadCfg.source = p("station/labs/lab.json").generic_string();
  ComposedLabResolution sourceReloadRes;
  std::string sourceReloadErr;
  EXPECT_FALSE(ResolveComposedLab(sourceReloadCfg, sourceReloadRes, sourceReloadErr));
  EXPECT_EQ(
      std::filesystem::weakly_canonical(sourceReloadCfg.botScene),
      std::filesystem::weakly_canonical(p("station/station.superdex_scene")));
  EXPECT_EQ(
      FindVerifiedValue(
          EvaluateLabVerification(sourceReloadCfg), "slots/left/controllerCalibration")
          .valueHash,
      hMemCal);
  WriteText(
      p("station/controller_bundle/left.json"),
      R"({"schema":"superdex_controller_bundle/1","rev":2})");
  EXPECT_EQ(
      FindVerifiedValue(EvaluateLabVerification(inMem), "slots/left/controllerCalibration").status,
      "placeholder");

  // Base bot in scene dir beats CWD decoy.
  WriteText(
      p("cwd/base_hand.superdex_bot"),
      R"({"name":"hand","links":[{"name":"base","mass":99.0},{"name":"wrist","parentLink":0,"mass":0.5}],"joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"friction":{"coulomb":0.1}}]})");
  struct ScopedCwd {
    std::filesystem::path prev;
    explicit ScopedCwd(std::filesystem::path const& next) : prev(std::filesystem::current_path()) {
      std::filesystem::current_path(next);
    }
    ~ScopedCwd() {
      std::error_code ec;
      std::filesystem::current_path(prev, ec);
    }
  };
  LabConfig goldenCfg;
  goldenCfg.directory = p("station/labs").generic_string();
  goldenCfg.botScene = "../station.superdex_scene";
  SlotBot irSlot;
  irSlot.bot = "hand";
  irSlot.controllers["arm"] = "jsc_v3";
  irSlot.controllerModelSource = "golden_ir";
  goldenCfg.slots["left"] = irSlot;
  {
    ScopedCwd const cwdGuard(p("cwd"));
    LabVerificationReport const cwdInit = EvaluateLabVerification(goldenCfg);
    std::string const hBot = FindVerifiedValue(cwdInit, "bots/hand/path").valueHash;
    std::string const hCal =
        FindVerifiedValue(cwdInit, "slots/left/controllerCalibration").valueHash;
    ASSERT_FALSE(hBot.empty());
    ASSERT_FALSE(hCal.empty());
    AddGoldenVerificationTag(goldenCfg, "bots/hand/path", hBot);
    AddGoldenVerificationTag(goldenCfg, "slots/left/controllerCalibration", hCal);
    WriteText(
        p("cwd/base_hand.superdex_bot"),
        R"({"name":"hand","links":[{"name":"base","mass":123.0},{"name":"wrist","parentLink":0,"mass":0.5}],"joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"friction":{"coulomb":0.1}}]})");
    EXPECT_EQ(
        FindVerifiedValue(EvaluateLabVerification(goldenCfg), "bots/hand/path").status, "golden");
    WriteText(
        p("station/base_hand.superdex_bot"),
        R"({"name":"hand","links":[{"name":"base","mass":2.0},{"name":"wrist","parentLink":0,"mass":0.5}],"joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"friction":{"coulomb":0.1}}]})");
    EXPECT_EQ(
        FindVerifiedValue(EvaluateLabVerification(goldenCfg), "bots/hand/path").status,
        "placeholder");

    WriteText(
        p("cwd/controller_bundle/left.json"),
        R"({"schema":"superdex_controller_bundle/1","rev":1})");
    std::filesystem::remove(p("station/controller_bundle/left.json"));
    VerifiedValue const missingBundleCal =
        FindVerifiedValue(EvaluateLabVerification(inMem), "slots/left/controllerCalibration");
    EXPECT_EQ(missingBundleCal.status, "placeholder");
    EXPECT_EQ(missingBundleCal.rawStatus, "error");
    EXPECT_TRUE(missingBundleCal.valueHash.empty());

    std::filesystem::remove(p("station/base_hand.superdex_bot"));
    VerifiedValue const missingBaseBot =
        FindVerifiedValue(EvaluateLabVerification(goldenCfg), "bots/hand/path");
    EXPECT_EQ(missingBaseBot.status, "placeholder");
    EXPECT_EQ(missingBaseBot.rawStatus, "error");
    EXPECT_TRUE(missingBaseBot.valueHash.empty());
    VerifiedValue const missingCal =
        FindVerifiedValue(EvaluateLabVerification(goldenCfg), "slots/left/controllerCalibration");
    EXPECT_EQ(missingCal.status, "placeholder");
    EXPECT_EQ(missingCal.rawStatus, "error");
    EXPECT_TRUE(missingCal.valueHash.empty());

    WriteText(
        p("cwd/child_hand.superdex_bot"),
        R"({"name":"hand","base":"base_hand.superdex_bot","modifications":[]})");
    std::filesystem::remove(p("station/child_hand.superdex_bot"));
    VerifiedValue const missingSceneBot =
        FindVerifiedValue(EvaluateLabVerification(goldenCfg), "bots/hand/path");
    EXPECT_EQ(missingSceneBot.status, "placeholder");
    EXPECT_EQ(missingSceneBot.rawStatus, "error");
    EXPECT_TRUE(missingSceneBot.valueHash.empty());
    WriteText(
        p("station/child_hand.superdex_bot"),
        R"({"name":"hand","base":"base_hand.superdex_bot","modifications":[{"Override":{"entries":[{"at":"joints/j1/friction/coulomb","value":0.25}]}}]})");
  }

  // Bot cycle fails closed.
  WriteText(
      p("station/base_hand.superdex_bot"),
      R"({"name":"hand","base":"child_hand.superdex_bot","modifications":[]})");
  VerifiedValue const cycleCal =
      FindVerifiedValue(EvaluateLabVerification(goldenCfg), "slots/left/controllerCalibration");
  EXPECT_EQ(cycleCal.status, "placeholder");
  EXPECT_EQ(cycleCal.rawStatus, "error");
  EXPECT_TRUE(cycleCal.valueHash.empty());

  // Corrupt mod-bot prefab fails closed.
  WriteText(p("station/child_hand.superdex_bot"), "{not valid json");
  VerifiedValue const corruptCal =
      FindVerifiedValue(EvaluateLabVerification(goldenCfg), "slots/left/controllerCalibration");
  EXPECT_EQ(corruptCal.status, "placeholder");
  EXPECT_EQ(corruptCal.rawStatus, "error");
  EXPECT_TRUE(corruptCal.valueHash.empty());

  // Unresolvable golden_ir slot bot fails closed.
  LabConfig missingSlotBotCfg = goldenCfg;
  missingSlotBotCfg.slots["left"].bot = "nonexistent_bot";
  VerifiedValue const missingSlotBotCal = FindVerifiedValue(
      EvaluateLabVerification(missingSlotBotCfg), "slots/left/controllerCalibration");
  EXPECT_EQ(missingSlotBotCal.status, "placeholder");
  EXPECT_EQ(missingSlotBotCal.rawStatus, "error");
  EXPECT_TRUE(missingSlotBotCal.valueHash.empty());

  // Missing scene for golden_ir slot fails closed.
  LabConfig missingSceneGoldenCfg = goldenCfg;
  missingSceneGoldenCfg.botScene = "../missing.superdex_scene";
  VerifiedValue const missingSceneGoldenCal = FindVerifiedValue(
      EvaluateLabVerification(missingSceneGoldenCfg), "slots/left/controllerCalibration");
  EXPECT_EQ(missingSceneGoldenCal.status, "placeholder");
  EXPECT_EQ(missingSceneGoldenCal.rawStatus, "error");
  EXPECT_TRUE(missingSceneGoldenCal.valueHash.empty());
}

TEST(ComposedLabTest, ValueVerificationFingerprintsArePortableAcrossRoots) {
  auto dirA = CreateTempDirectory("value_verification_portable_a", ExpectOK{});
  auto dirB = CreateTempDirectory("value_verification_portable_b", ExpectOK{});
  auto const buildTree = [](std::filesystem::path const& root, std::string const& goldenTagsJson) {
    auto const p = [&](char const* name) { return root / name; };
    WriteText(p("auth.json"), R"({"version":1,"massScale":1.0})");
    WriteText(p("cam.json"), R"({"width":64,"height":48})");
    WriteText(
        p("base_hand.superdex_bot"),
        R"({"name":"hand","links":[{"name":"base","mass":1.0},{"name":"wrist","parentLink":0,"mass":0.5,"sensors":[{"name":"wrist_cam","type":"SENSOR_CAMERA","params":"cam.json"}]}],"joints":[{"name":"world","type":"Hard"},{"name":"j1","type":"Revolute","axis":[0,0,1],"friction":{"coulomb":0.1}}]})");
    WriteText(
        p("child_hand.superdex_bot"),
        R"({"name":"hand","base":"base_hand.superdex_bot","modifications":[{"Override":{"entries":[{"at":"joints/j1/friction/coulomb","value":0.25}]}}]})");
    WriteText(
        p("alt_hand.superdex_bot"),
        R"({"name":"hand","base":"child_hand.superdex_bot","modifications":[{"Override":{"entries":[{"at":"joints/j1/friction/coulomb","value":0.35}]}}]})");
    WriteText(
        p("station.superdex_scene"),
        std::string(R"({"metadata":{"name":"portable_station"},)") +
            (goldenTagsJson.empty() ? "" : "\"verification\":[" + goldenTagsJson + "],") +
            R"("slots":[{"name":"left","controlledBots":["hand"]}],"bots":[{"name":"hand","path":"child_hand.superdex_bot","overrides":[{"replace":"child_hand.superdex_bot","with":"alt_hand.superdex_bot"},{"at":"joints/j1/friction","value":{"coulomb":0.4}}]}]})");
    WriteText(
        p("emb.embodiment.superdex_lab"),
        R"({"scene":"station.superdex_scene","integration":{"physicsHz":200},"embodiment":{"slots":{"left":{"bot":"hand","driver":{"gravity":"robot","totalLimit":[61.0]},"gravityCompensated":false,"endEffectorGravity":true}}}})");
    WriteText(
        p("ctrl.control.superdex_lab"),
        R"({"control":{"controlHz":50,"actions":[{"controller":"left.arm","scale":[1,1,1,1,1,1]}]},"slots":{"left":{"controllers":{"arm":"jsc_v3"},"controllerModelSource":"golden_ir","controllerCalibration":{"mode":"vetted_calibration","authorityArtifact":"auth.json","authorityHash":"h1","authorityVersion":"v1"},"controllerLimits":{"effortLimits":{"j1":10.0}}}}})");
    WriteText(
        p("lab.superdex_lab"),
        R"({"embodimentBase":"emb.embodiment.superdex_lab","controlBase":"ctrl.control.superdex_lab","reset":{"episodeS":1.0},"labOverrides":[{"at":"slots/left/botOverrides","value":[{"at":"joints/j1/friction/coulomb","value":0.6}]}]})");
    LabConfig cfg;
    std::string err;
    EXPECT_TRUE(LoadLabFile(p("lab.superdex_lab").generic_string(), cfg, err)) << err;
    return cfg;
  };

  LabConfig const cfgA = buildTree(dirA.Path(), "");
  LabVerificationReport const repA = EvaluateLabVerification(cfgA);
  ASSERT_GT(repA.total, 0);

  std::string tags;
  for (VerifiedValue const& v : repA.values) {
    ASSERT_NE(v.rawStatus, "error") << v.path << ": " << v.note;
    ASSERT_FALSE(v.valueHash.empty()) << v.path;
    if (!tags.empty()) {
      tags += ",";
    }
    tags += R"({"at":")" + v.path + R"(","status":"golden","hash":")" + v.valueHash +
        R"(","data":"d/ok.json","report":"r/ok.html"})";
  }
  LabConfig const cfgB = buildTree(dirB.Path(), tags);
  LabVerificationReport const repB = EvaluateLabVerification(cfgB);
  ASSERT_EQ(repB.values.size(), repA.values.size());
  for (std::size_t i = 0; i < repA.values.size(); ++i) {
    EXPECT_EQ(repB.values[i].path, repA.values[i].path);
    EXPECT_EQ(repB.values[i].valueHash, repA.values[i].valueHash)
        << "non-portable hash for " << repA.values[i].path;
    EXPECT_EQ(repB.values[i].status, "golden")
        << "downgraded after root relocation for " << repB.values[i].path << ": "
        << repB.values[i].downgradeReason;
  }
}

TEST(ComposedLabTest, LogVerificationOnceMemoizesByCanonicalConfig) {
  auto dir = CreateTempDirectory("value_verification_memo", ExpectOK{});
  auto const p = [&](char const* name) { return dir.Path() / name; };

  std::vector<std::string> allLogs;
  std::vector<std::string> verifLogs;
  mochi::LogFn const prev = mochi::GetLogCallback();
  mochi::SetLogCallback([&](mochi::LogChannel, char const* msg, char const*, int) {
    if (msg != nullptr) {
      allLogs.emplace_back(msg);
      if (std::string_view(msg).find("superdex_lab: station ") != std::string_view::npos) {
        verifLogs.emplace_back(msg);
      }
    }
  });
  struct RestoreLog {
    mochi::LogFn cb;
    ~RestoreLog() {
      mochi::SetLogCallback(cb);
    }
  } const restore{prev};

  WriteText(
      p("hand.superdex_bot"),
      R"({"name":"hand","links":[{"name":"base","mass":1.0}],"joints":[{"name":"world","type":"Hard"}]})");

  // 1) Untagged scene runs once silently; deleting the file proves the next call hits the memo.
  WriteText(
      p("untagged.superdex_scene"),
      R"({"metadata":{"name":"untagged_station"},"bots":[{"name":"hand","path":"hand.superdex_bot"}]})");
  LabConfig untaggedCfg;
  untaggedCfg.source = p("untagged.superdex_lab").generic_string();
  untaggedCfg.botScene = p("untagged.superdex_scene").generic_string();
  LogVerificationOnce(untaggedCfg);
  EXPECT_TRUE(allLogs.empty());
  std::error_code ec;
  std::filesystem::remove(p("untagged.superdex_scene"), ec);
  LogVerificationOnce(untaggedCfg);
  EXPECT_TRUE(allLogs.empty());

  // 2) Tagged scene logs once; deleting the file proves the next call hits the memo.
  WriteText(
      p("tagged.superdex_scene"),
      R"({"metadata":{"name":"memo_station"},"verification":[{"at":"bots/hand/path","status":"placeholder","note":"todo"}],"bots":[{"name":"hand","path":"hand.superdex_bot"}]})");
  LabConfig taggedCfg;
  taggedCfg.source = p("tagged.superdex_lab").generic_string();
  taggedCfg.botScene = p("tagged.superdex_scene").generic_string();
  LogVerificationOnce(taggedCfg);
  EXPECT_EQ(allLogs.size(), 1u);
  EXPECT_EQ(verifLogs.size(), 1u);
  EXPECT_NE(verifLogs.back().find("memo_station"), std::string::npos);

  std::filesystem::remove(p("tagged.superdex_scene"), ec);
  LogVerificationOnce(taggedCfg);
  EXPECT_EQ(allLogs.size(), 1u);
  EXPECT_EQ(verifLogs.size(), 1u);

  // 3) Changing any config field misses the memo and runs again.
  LabConfig mutatedCfg = taggedCfg;
  mutatedCfg.controlHz = 50;
  superdex::robotics::VerificationEntry extraTag;
  extraTag.at = mochi::DynamicString("bots/hand/parentFromBot");
  extraTag.status = mochi::DynamicString("placeholder");
  mutatedCfg.verification.push_back(std::move(extraTag));
  LogVerificationOnce(mutatedCfg);
  EXPECT_EQ(verifLogs.size(), 2u);
  EXPECT_NE(verifLogs.back().find("embodiment/scene"), std::string::npos);

  // 4) Non-reflected slot flags also change the memo key.
  LabConfig slotFlagCfg;
  slotFlagCfg.source = p("slot_flag.superdex_lab").generic_string();
  slotFlagCfg.metadata.name = "slot_flag_station";
  SlotBot slot;
  slot.hasExplicitGravityCompensated = false;
  slot.hasExplicitEndEffectorGravity = false;
  slotFlagCfg.slots.emplace("left", std::move(slot));
  superdex::robotics::VerificationEntry driverTag;
  driverTag.at = mochi::DynamicString("slots/left/driver");
  driverTag.status = mochi::DynamicString("placeholder");
  slotFlagCfg.verification.push_back(std::move(driverTag));
  size_t const verifBeforeSlotFlag = verifLogs.size();
  LogVerificationOnce(slotFlagCfg);
  EXPECT_EQ(verifLogs.size(), verifBeforeSlotFlag);

  slotFlagCfg.slots["left"].hasExplicitGravityCompensated = true;
  LogVerificationOnce(slotFlagCfg);
  EXPECT_EQ(verifLogs.size(), verifBeforeSlotFlag + 1u);
  EXPECT_NE(verifLogs.back().find("slot_flag_station"), std::string::npos);
  EXPECT_NE(verifLogs.back().find("slots/left/driver (placeholder)"), std::string::npos);

  // 5) Tags from a top-level base scene run and log once.
  WriteText(
      p("base.superdex_scene"),
      R"({
        "metadata": {"name": "inherited_station"},
        "verification": [{"at": "bots/hand/path", "status": "placeholder", "note": "base"}],
        "bots": [{"name": "hand", "path": "hand.superdex_bot"}]
      })");
  WriteText(
      p("wildcard_child.superdex_scene"),
      R"({"metadata":{"name":"inherited_station"},"base":"base.superdex_scene"})");
  LabConfig childCfg;
  childCfg.source = p("child.superdex_lab").generic_string();
  childCfg.botScene = p("wildcard_child.superdex_scene").generic_string();
  size_t const verifBeforeChild = verifLogs.size();
  LogVerificationOnce(childCfg);
  LogVerificationOnce(childCfg);
  EXPECT_EQ(verifLogs.size(), verifBeforeChild + 1u);
  EXPECT_NE(verifLogs.back().find("inherited_station"), std::string::npos);

  // 6) Active snapshots skip the config memo so swapping a pin logs 0 -> 1 -> 1.
  std::filesystem::path const snapRoot = p("snap_root");
  std::filesystem::create_directories(snapRoot, ec);
  WriteText(snapRoot / ".superdex_root", "");
  char const* const kSnapBot =
      R"({"name":"hand","links":[{"name":"base","mass":1.0}],"joints":[{"name":"world","type":"Hard"}]})";
  WriteText(snapRoot / "hand.superdex_bot", kSnapBot);
  WriteText(snapRoot / "hand-v1.superdex_bot", kSnapBot);
  WriteText(
      snapRoot / "logical.superdex_scene",
      R"({"metadata":{"name":"snap_station"},"bots":[{"name":"hand","path":"hand.superdex_bot"}]})");
  WriteText(
      snapRoot / "logical-v1.superdex_scene",
      R"({"metadata":{"name":"snap_station"},"bots":[{"name":"hand","path":"hand.superdex_bot"}]})");
  WriteText(
      snapRoot / "logical-v2.superdex_scene",
      R"({"metadata":{"name":"snap_station"},"verification":[{"at":"bots/hand/path","status":"placeholder","note":"v2"}],"bots":[{"name":"hand","path":"hand.superdex_bot"}]})");
  superdex::robotics::AssetSnapshot snapA;
  snapA.scene = mochi::DynamicString("//logical.superdex_scene");
  snapA.files.push_back(
      {.file = mochi::DynamicString("//logical.superdex_scene"),
       .version = mochi::DynamicString("//logical-v1.superdex_scene")});
  snapA.files.push_back(
      {.file = mochi::DynamicString("//hand.superdex_bot"),
       .version = mochi::DynamicString("//hand-v1.superdex_bot")});
  superdex::robotics::AssetSnapshot snapB = snapA;
  snapB.files[0].version = mochi::DynamicString("//logical-v2.superdex_scene");
  struct ClearSnapshot {
    ~ClearSnapshot() {
      superdex::robotics::ClearAssetSnapshot();
    }
  } const clearSnapshot;

  mochi::DynamicString const snapScene =
      superdex::robotics::ApplyAssetSnapshot(snapA, snapRoot.generic_string(), ExpectOK{});
  LabConfig snapCfg;
  snapCfg.source = p("snap.superdex_lab").generic_string();
  snapCfg.botScene = std::string(snapScene);
  size_t const verifBeforeSwap = verifLogs.size();
  LogVerificationOnce(snapCfg);
  EXPECT_EQ(verifLogs.size(), verifBeforeSwap);

  (void)superdex::robotics::ApplyAssetSnapshot(snapB, snapRoot.generic_string(), ExpectOK{});
  LogVerificationOnce(snapCfg);
  EXPECT_EQ(verifLogs.size(), verifBeforeSwap + 1u);
  EXPECT_NE(verifLogs.back().find("snap_station"), std::string::npos);
  LogVerificationOnce(snapCfg);
  EXPECT_EQ(verifLogs.size(), verifBeforeSwap + 1u);
}

} // namespace
