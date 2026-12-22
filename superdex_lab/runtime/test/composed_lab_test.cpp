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
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/control_lowering.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>

#include <gtest/gtest.h>
#include <mochi_core/utils/log.h>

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

} // namespace
