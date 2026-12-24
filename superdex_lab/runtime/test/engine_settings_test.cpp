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

#include <superdex_lab/engine_settings.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include "engine_settings_test.h"
#include "test_helpers.h"
#include "test_kinds.h"

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <picojson/picojson.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace superdex::lab;

namespace {

using test::EngineSettingsTest;
using test::WujiLab;

// A nominal config drops the startup DR and given values and keeps everything else.
TEST_F(EngineSettingsTest, ANominalConfigDropsTheStartupDr) {
  LabConfig drawn;
  std::string error;
  ASSERT_TRUE(LoadLabFile(WujiLab(), drawn, error)) << error;
  drawn.drValues = std::make_shared<superdex::robotics::DREpisodeList const>();

  LabConfig const nominal = NominalConfig(drawn);

  EXPECT_TRUE(nominal.dropStartupDr);
  EXPECT_EQ(nominal.drValues, nullptr);
  EXPECT_EQ(nominal.dr, drawn.dr);
  EXPECT_EQ(nominal.events.size(), drawn.events.size());
}

TEST_F(EngineSettingsTest, WarnsOncePerPhysicsRateOverride) {
  std::vector<std::string> warnings;
  mochi::LogFn const previous = mochi::GetLogCallback();
  mochi::SetLogCallback(
      [&warnings](mochi::LogChannel channel, char const* message, char const*, int) {
        if (channel == mochi::LogChannel::Warning &&
            std::string_view{message}.starts_with("TaskEnv: physicsHz ")) {
          warnings.emplace_back(message);
        }
      });
  mochi::Error tempErr;
  auto const tempDir = mochi::CreateTempDirectory("engine_settings_rate_warn", tempErr);
  ASSERT_TRUE(tempErr.IsOK()) << tempErr.GetDescription();
  std::filesystem::path const legacyTask =
      tempDir.Path() / "engine_settings_rate_warn.superdex_task";
  {
    std::ofstream{legacyTask}
        << R"({"physicsHz": 200, "timeLimitS": 10.0, "resetState": [)"
        << R"({"name": "cube", "prefabName": "cube", "parentFromSpawn": {"translation": [0.0, 0.06, -0.11]}}]})";
  }
  LabConfig config = _config;
  config.objects.clear();
  config.criteria = {};
  config.task = legacyTask.string();
  for (int const rate : {0, 260, 260, 280}) {
    config.physicsHz = rate;
    mochi::Error error;
    auto const env = TaskEnv::Create(_context.get(), config, test::AllKinds(), error);
    EXPECT_NE(env, nullptr) << error.GetDescription();
  }
  mochi::SetLogCallback(previous);

  ASSERT_EQ(warnings.size(), 2u);
  EXPECT_NE(warnings[0].find("physicsHz 260"), std::string::npos);
  EXPECT_NE(warnings[1].find("physicsHz 280"), std::string::npos);
}

// The settings are sorted, one per key, and the line search's trials are Mochi's default until the
// lab sets them, which makes them the lab's.
TEST_F(EngineSettingsTest, TheLineSearchIsMochisUntilTheLabSetsIt) {
  LabConfig capped = _config;
  capped.lineSearchMaxIter = 3;
  mochi::NonLinearSolverParams const defaults;

  std::vector<EngineSetting> const settings = Settings(_config);
  std::vector<EngineSetting> const pinned = Settings(capped);

  EXPECT_TRUE(std::is_sorted(settings.begin(), settings.end(), [](auto const& a, auto const& b) {
    return a.key < b.key;
  }));
  EXPECT_EQ(
      std::adjacent_find(
          settings.begin(),
          settings.end(),
          [](auto const& a, auto const& b) { return a.key == b.key; }),
      settings.end());
  EXPECT_EQ(
      *Find(settings, "mochi.scene.solver.nonLinearSolver.lineSearchMaxIter"),
      (EngineSetting{
          .key = "mochi.scene.solver.nonLinearSolver.lineSearchMaxIter",
          .value = std::to_string(defaults.lineSearchMaxIter),
          .source = "Mochi default",
          .settable = "lineSearchMaxIter"}));
  EngineSetting const* const set =
      Find(pinned, "mochi.scene.solver.nonLinearSolver.lineSearchMaxIter");
  ASSERT_NE(set, nullptr);
  EXPECT_EQ(set->value, "3");
  EXPECT_EQ(set->source, "lab");
}

// The Newton cap is Mochi's default until the lab sets it, which makes it the lab's.
TEST_F(EngineSettingsTest, TheNewtonCapIsMochisUntilTheLabSetsIt) {
  LabConfig capped = _config;
  capped.newtonMaxIter = 16;
  mochi::NonLinearSolverParams const defaults;

  EngineSetting const kept = *Find(Settings(_config), "mochi.scene.solver.nonLinearSolver.maxIter");
  EngineSetting const set = *Find(Settings(capped), "mochi.scene.solver.nonLinearSolver.maxIter");

  EXPECT_EQ(
      kept,
      (EngineSetting{
          .key = "mochi.scene.solver.nonLinearSolver.maxIter",
          .value = std::to_string(defaults.maxIter),
          .source = "Mochi default",
          .settable = "newtonMaxIter"}));
  EXPECT_EQ(set.value, "16");
  EXPECT_EQ(set.source, "lab");
}

// An empty taskCriteriaAt checks the task's criteria once per decision, the lab's default; a lab
// that names when they are checked sets it.
TEST_F(EngineSettingsTest, TheTaskCriteriaTimingIsTheLabDefaultUntilTheLabSetsIt) {
  LabConfig everySubstep = _config;
  everySubstep.taskCriteriaAt = "substep";

  EngineSetting const kept = *Find(Settings(_config), "superdex.control.taskCriteriaAt");
  EngineSetting const set = *Find(Settings(everySubstep), "superdex.control.taskCriteriaAt");

  EXPECT_EQ(
      kept,
      (EngineSetting{
          .key = "superdex.control.taskCriteriaAt",
          .value = "\"decision\"",
          .source = "lab default",
          .settable = "taskCriteriaAt"}));
  EXPECT_EQ(set.value, "\"substep\"");
  EXPECT_EQ(set.source, "lab");
}

// An unset integration method is the lab default; an unset tolerance is the base profile's.
TEST_F(EngineSettingsTest, DefaultIntegratorAndToleranceHaveDifferentSources) {
  LabConfig config = _config;
  config.integrationMethod.clear();
  config.newtonRelStepTol.reset();

  std::vector<EngineSetting> const settings = Settings(config);

  EXPECT_EQ(
      Find(settings, "mochi.scene.solver.nonLinearSolver.relStepTol")->source,
      "basePhysicsProfile superdex_2026_12");
  EXPECT_EQ(Find(settings, "mochi.scene.solver.integrationMethod")->source, "lab default");
}

// Either side can supply the collider, including the table under the object.
TEST_F(EngineSettingsTest, LiftUsesMatchingSmoothingAndThresholdWithoutAPhysicsProfile) {
  LabConfig config;
  std::string error;
  ASSERT_TRUE(
      LoadLabFile(test::Assets("tasks/lift/lift_fr3_2f85.superdex_lab").string(), config, error))
      << error;
  config = NominalConfig(config);
  config.physicsProfile.clear();
  config.elastoPlasticFriction.reset();
  config.contactDamping.reset();
  auto const env = TaskEnv::Create(_context.get(), config, test::AllKinds(), mochi::ErrorAssert{});
  auto const settings = EngineSettings(*env, config);
  for (auto const* name : {"2f_85_left_finger_tip_link", "cube", "table"}) {
    auto const* actor = env->FindActor(name, mochi::ErrorAssert{});
    ASSERT_NE(actor, nullptr) << name;
    for (auto const* field : {"penaltySmoothingHalfDistance", "penaltyThresholdDefault"}) {
      auto const* row =
          Find(settings, std::string{"mochi.actor."} + actor->GetName() + ".contact." + field);
      ASSERT_NE(row, nullptr) << name << ": " << field;
      EXPECT_EQ(row->source, "basePhysicsProfile superdex_2026_12") << row->key;
    }
    auto const params = actor->GetContactParams(mochi::ErrorAssert{});
    EXPECT_FLOAT_EQ(params.penaltySmoothingHalfDistance, 0.0001f) << name;
    EXPECT_EQ(params.penaltyThresholdDefault, params.penaltySmoothingHalfDistance) << name;
  }
}

TEST_F(EngineSettingsTest, BaseContactOverridesRespectCalibrationAndReportEachSource) {
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      test::Assets("tasks/wuji_reorient/wuji_reorient_skinned.superdex_lab").string(),
      config,
      error))
      << error;
  config = NominalConfig(config);
  config.penaltyThresholdDefault = 0;
  auto const settings = Settings(config);
  for (std::string const name : {"cube", "wuji_hand2_beta1_skinned_right"}) {
    auto const prefix = "mochi.actor." + name + ".contact.";
    auto const* width = Find(settings, prefix + "penaltySmoothingHalfDistance");
    auto const* threshold = Find(settings, prefix + "penaltyThresholdDefault");
    ASSERT_NE(width, nullptr);
    ASSERT_NE(threshold, nullptr);
    EXPECT_EQ(width->source, "basePhysicsProfile superdex_2026_12");
    EXPECT_FLOAT_EQ(std::stof(width->value), 0.0001f);
    EXPECT_EQ(threshold->source, "lab");
    EXPECT_EQ(std::stof(threshold->value), 0);
  }
  config.basePhysicsProfile = "superdex_pre_2026_12";
  config.penaltyThresholdDefault.reset();
  auto const legacy = Settings(config);
  for (auto const& [field, value] : std::vector<std::pair<std::string, float>>{
           {"penaltySmoothingHalfDistance", 0.005f}, {"penaltyThresholdDefault", 0.001f}}) {
    auto const* replay = Find(legacy, "mochi.actor.cube.contact." + field);
    ASSERT_NE(replay, nullptr) << field;
    EXPECT_FLOAT_EQ(std::stof(replay->value), value) << field;
    EXPECT_EQ(replay->source, "basePhysicsProfile superdex_pre_2026_12") << field;
  }

  LabConfig calibrated = _config;
  calibrated.penaltySmoothingHalfDistance = 0.00001f;
  calibrated.penaltyThresholdDefault = 0;
  auto const tuned = Settings(calibrated);
  auto const* cube = Find(tuned, "mochi.actor.cube.contact.penaltySmoothingHalfDistance");
  ASSERT_NE(cube, nullptr);
  EXPECT_EQ(cube->source, "asset");
  EXPECT_FLOAT_EQ(std::stof(cube->value), 0.001f);
}

TEST_F(EngineSettingsTest, PreservesAuthoredSmoothingAndItsMatchingThreshold) {
  auto const env = TaskEnv::Create(_context.get(), _config, test::AllKinds(), mochi::ErrorAssert{});
  auto const* cube = env->FindActor("cube", mochi::ErrorAssert{});
  ASSERT_NE(cube, nullptr);
  auto const params = cube->GetContactParams(mochi::ErrorAssert{});
  EXPECT_FLOAT_EQ(params.penaltySmoothingHalfDistance, 0.001f);
  EXPECT_FLOAT_EQ(params.penaltyThresholdDefault, 0.001f);
  auto const settings = EngineSettings(*env, _config);
  auto const* width = Find(settings, "mochi.actor.cube.contact.penaltySmoothingHalfDistance");
  ASSERT_NE(width, nullptr);
  EXPECT_EQ(width->source, "asset");
}

TEST_F(EngineSettingsTest, ResetSmoothingReportsTheWriterEvenWhenTheValueIsUnchanged) {
  LabConfig config = _config;
  config.events.push_back(
      {"cube_smoothing",
       "randomize_field",
       R"({"field": "contact.penaltySmoothingHalfDistance", "target": "spawn/cube",
           "distribution": ["constant", 0.001], "temporal": "reset"})"});
  auto const env = TaskEnv::Create(_context.get(), config, test::AllKinds(), mochi::ErrorAssert{});
  auto const* cube = env->FindActor("cube", mochi::ErrorAssert{});
  ASSERT_NE(cube, nullptr);
  auto const before = env->ContactSmoothingSources(*cube);
  auto const nominal = cube->GetContactParams(mochi::ErrorAssert{});
  env->Reset(0, mochi::ErrorAssert{});
  auto const after = env->ContactSmoothingSources(*cube);
  EXPECT_EQ(
      nominal.penaltySmoothingHalfDistance,
      cube->GetContactParams(mochi::ErrorAssert{}).penaltySmoothingHalfDistance);
  EXPECT_EQ(before.width, TaskEnv::ContactSource::Original);
  EXPECT_EQ(after.width, TaskEnv::ContactSource::Randomized);
  EXPECT_EQ(after.threshold, TaskEnv::ContactSource::Original);
}

TEST_F(EngineSettingsTest, SkinnedBotGetsLabSmoothingBeforeStartupRandomization) {
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      test::Assets("tasks/wuji_reorient/wuji_reorient_skinned.superdex_lab").string(),
      config,
      error))
      << error;
  config.penaltySmoothingHalfDistance = 0.0004f;
  config.events.push_back(
      {"skin_smoothing",
       "randomize_field",
       R"({"field": "skin_contact.penaltySmoothingHalfDistance", "target": "bot/wuji/links/*",
           "operation": "scale", "distribution": ["constant", 0.5], "temporal": "startup"})"});
  auto const env = TaskEnv::Create(_context.get(), config, test::AllKinds(), mochi::ErrorAssert{});
  auto const* skin = env->FindActor("wuji_hand2_beta1_skinned_right", mochi::ErrorAssert{});
  ASSERT_NE(skin, nullptr);
  auto const nominal = Settings(NominalConfig(config));
  auto const live = EngineSettings(*env, config);
  std::string const prefix = std::string{"mochi.actor."} + skin->GetName() + ".contact.";
  for (std::string const field : {"penaltySmoothingHalfDistance", "penaltyThresholdDefault"}) {
    auto const* before = Find(nominal, prefix + field);
    auto const* after = Find(live, prefix + field);
    ASSERT_NE(before, nullptr);
    ASSERT_NE(after, nullptr);
    EXPECT_EQ(
        before->source,
        field == "penaltySmoothingHalfDistance" ? "lab" : "basePhysicsProfile superdex_2026_12");
    EXPECT_EQ(
        after->source,
        field == "penaltySmoothingHalfDistance" ? "domain randomization"
                                                : "basePhysicsProfile superdex_2026_12");
  }
  auto const params = skin->GetContactParams(mochi::ErrorAssert{});
  EXPECT_FLOAT_EQ(params.penaltySmoothingHalfDistance, 0.0002f);
  EXPECT_FLOAT_EQ(params.penaltyThresholdDefault, 0.0001f);
}

// Every actor with contact parameters, the spawned cube's included, keeps Mochi's elasto-plastic
// friction until the lab's elastoPlasticFriction sets it, either way, which makes it the lab's.
TEST_F(EngineSettingsTest, TheFrictionModeIsMochisUntilTheLabSetsIt) {
  std::unique_ptr<TaskEnv> const kept =
      TaskEnv::Create(_context.get(), _config, test::AllKinds(), mochi::ErrorAssert{});
  std::vector<EngineSetting> const keptSettings = EngineSettings(*kept, _config);
  for (bool const value : {false, true}) {
    LabConfig config = _config;
    config.elastoPlasticFriction = value;
    std::unique_ptr<TaskEnv> const set =
        TaskEnv::Create(_context.get(), config, test::AllKinds(), mochi::ErrorAssert{});
    std::vector<EngineSetting> const setSettings = EngineSettings(*set, config);
    std::string const text = value ? "true" : "false";
    int actors = 0;
    bool cube = false;

    set->PhysicsScene().ForEachActor([&](mochi::Actor const* actor) {
      mochi::Error status;
      mochi::ContactParams const params = actor->GetContactParams(status);
      if (!status.IsOK()) {
        return;
      }
      ++actors;
      std::string const name = actor->GetName();
      cube = cube || name.find("cube") != std::string::npos;
      std::string const key = "mochi.actor." + name + ".contact.preferElastoPlasticFriction";
      EngineSetting const* const before = Find(keptSettings, key);
      EngineSetting const* const after = Find(setSettings, key);
      ASSERT_NE(before, nullptr) << name;
      ASSERT_NE(after, nullptr) << name;
      EXPECT_EQ(params.preferElastoPlasticFriction, value) << name;
      EXPECT_EQ(
          *before,
          (EngineSetting{
              .key = key,
              .value = "true",
              .source = "Mochi default",
              .settable = "elastoPlasticFriction"}));
      EXPECT_EQ(
          *after,
          (EngineSetting{
              .key = key, .value = text, .source = "lab", .settable = "elastoPlasticFriction"}));
    });

    EXPECT_GT(actors, 1) << text;
    EXPECT_TRUE(cube) << text;
  }
}

// The settings report the base profile's tolerance for either integrator, the solver profile's, or
// the lab's own.
TEST_F(EngineSettingsTest, TheStepToleranceRowNamesItsSourceInEveryMode) {
  std::string const key = "mochi.scene.solver.nonLinearSolver.relStepTol";
  LabConfig backwardEuler = _config;
  backwardEuler.integrationMethod = "backward_euler";
  LabConfig bdf2 = _config;
  bdf2.integrationMethod = "bdf2";
  LabConfig profiled = _config;
  profiled.integrationMethod.clear();
  profiled.physicsProfile = "mochi_recommended_2026_11";
  LabConfig own = profiled;
  own.newtonRelStepTol = 1e-9;
  LabConfig replay = backwardEuler;
  replay.basePhysicsProfile = "superdex_pre_2026_12";

  for (auto const& [config, source] : std::vector<std::pair<LabConfig, std::string>>{
           {backwardEuler, "basePhysicsProfile superdex_2026_12"},
           {bdf2, "basePhysicsProfile superdex_2026_12"},
           {replay, "basePhysicsProfile superdex_pre_2026_12"},
           {profiled, "physicsProfile mochi_recommended_2026_11"},
           {own, "lab"}}) {
    std::vector<EngineSetting> const settings = Settings(config);
    EngineSetting const* const row = Find(settings, key);
    ASSERT_NE(row, nullptr) << source;
    EXPECT_EQ(row->source, source);
  }
}

// The Mochi team's profile sets the scene's integrator and two friction flags and damps every
// contact body without its own damping, each value printed with the profile as its source; a key
// the lab sets wins and is the lab's.
TEST_F(EngineSettingsTest, ThePhysicsProfileSetsItsValuesUnderTheLabsKeys) {
  LabConfig profiled = _config;
  profiled.integrationMethod.clear();
  profiled.physicsProfile = "mochi_recommended_2026_11";
  LabConfig overridden = profiled;
  overridden.fittedContactFrictionHessian = true;
  std::unique_ptr<TaskEnv> const env =
      TaskEnv::Create(_context.get(), profiled, test::AllKinds(), mochi::ErrorAssert{});
  std::vector<EngineSetting> const settings = EngineSettings(*env, profiled);
  std::vector<EngineSetting> const own = Settings(overridden);
  std::string const profile = "physicsProfile mochi_recommended_2026_11";
  mochi::SolverParams const solver = env->PhysicsScene().GetSolverParams();
  int damped = 0;

  env->PhysicsScene().ForEachActor([&](mochi::Actor const* actor) {
    mochi::Error status;
    mochi::ContactParams const params = actor->GetContactParams(status);
    if (!status.IsOK()) {
      return;
    }
    std::string const name{actor->GetName()};
    std::string const key = "mochi.actor." + name + ".contact.normalViscousDampingCoefficient";
    ASSERT_NE(Find(settings, key), nullptr) << key;
    if (env->DampedActors().contains(name)) {
      ++damped;
      EXPECT_EQ(params.normalViscousDampingCoefficient, 1) << key;
      EXPECT_EQ(Find(settings, key)->source, profile) << key;
    } else {
      EXPECT_NE(Find(settings, key)->source, profile) << key;
    }
  });

  EXPECT_EQ(solver.integrationMethod, mochi::IntegrationMethod::BDF2);
  EXPECT_TRUE(solver.experimentalEval.implicitNormalForceForDissipation);
  EXPECT_FALSE(solver.experimentalEval.fittedSaturationHessian.contactFriction);
  EXPECT_EQ(solver.nonLinearSolver.relStepTol, mochi::kDefaultRelStepTol);
  EXPECT_EQ(Find(settings, "mochi.scene.solver.nonLinearSolver.relStepTol")->source, profile);
  EXPECT_GT(damped, 1);
  EXPECT_EQ(
      *Find(settings, "superdex.physicsProfile"),
      (EngineSetting{
          .key = "superdex.physicsProfile",
          .value = "\"mochi_recommended_2026_11\"",
          .source = "lab",
          .settable = "physicsProfile"}));
  EXPECT_EQ(
      *Find(settings, "mochi.scene.solver.integrationMethod"),
      (EngineSetting{
          .key = "mochi.scene.solver.integrationMethod",
          .value = "\"bdf2\"",
          .source = profile,
          .settable = "integrationMethod"}));
  EXPECT_EQ(
      *Find(settings, "mochi.scene.solver.experimentalEval.implicitNormalForceForDissipation"),
      (EngineSetting{
          .key = "mochi.scene.solver.experimentalEval.implicitNormalForceForDissipation",
          .value = "true",
          .source = profile,
          .settable = "implicitNormalForceForDissipation"}));
  EXPECT_EQ(
      *Find(
          settings, "mochi.scene.solver.experimentalEval.fittedSaturationHessian.contactFriction"),
      (EngineSetting{
          .key = "mochi.scene.solver.experimentalEval.fittedSaturationHessian.contactFriction",
          .value = "false",
          .source = profile,
          .settable = "fittedContactFrictionHessian"}));
  EngineSetting const* const fitted =
      Find(own, "mochi.scene.solver.experimentalEval.fittedSaturationHessian.contactFriction");
  ASSERT_NE(fitted, nullptr);
  EXPECT_EQ(fitted->value, "true");
  EXPECT_EQ(fitted->source, "lab");
}

// Under the profile a skinned bot's skin, which Mochi builds from the bot's prefab, is damped there
// (the env's record of its prefab edits shows it), unless the skin has a damping of its own (here a
// startup skin_contact entry's), which it keeps.
TEST_F(EngineSettingsTest, TheProfileDampsASkinWithoutItsOwnDamping) {
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      test::Assets("tasks/wuji_reorient/wuji_reorient_skinned.superdex_lab").string(),
      config,
      error))
      << error;
  config = NominalConfig(config);
  config.physicsProfile = "mochi_recommended_2026_11";
  LabConfig own = config;
  own.dropStartupDr = false;
  own.events.push_back(
      {"skin_damping",
       "randomize_field",
       R"({"field": "skin_contact.normalViscousDampingCoefficient", "target": "bot/wuji/links/*",
           "distribution": ["constant", 0.4], "temporal": "startup"})"});
  // The skins' contact damping: the articulated actors with contact parameters.
  auto const skinDamping = [](TaskEnv& env) {
    std::vector<std::pair<std::string, mochi::real>> skins;
    env.PhysicsScene().ForEachActor([&](mochi::Actor const* actor) {
      mochi::Error status;
      mochi::ContactParams const params = actor->GetContactParams(status);
      if (status.IsOK() && actor->GetType() == mochi::ActorType::Articulated) {
        skins.emplace_back(actor->GetName(), params.normalViscousDampingCoefficient);
      }
    });
    return skins;
  };

  std::unique_ptr<TaskEnv> const damped =
      TaskEnv::Create(_context.get(), config, test::AllKinds(), mochi::ErrorAssert{});
  std::unique_ptr<TaskEnv> const kept =
      TaskEnv::Create(_context.get(), own, test::AllKinds(), mochi::ErrorAssert{});
  std::vector<EngineSetting> const settings = EngineSettings(*damped, config);

  auto const dampedSkins = skinDamping(*damped);
  auto const keptSkins = skinDamping(*kept);
  ASSERT_FALSE(dampedSkins.empty());
  ASSERT_EQ(keptSkins.size(), dampedSkins.size());
  for (auto const& [name, value] : dampedSkins) {
    EXPECT_EQ(value, 1) << name;
    EXPECT_TRUE(damped->DampedActors().contains(name)) << name;
    EngineSetting const* const row =
        Find(settings, "mochi.actor." + name + ".contact.normalViscousDampingCoefficient");
    ASSERT_NE(row, nullptr) << name;
    EXPECT_EQ(row->source, "physicsProfile mochi_recommended_2026_11") << name;
  }
  for (auto const& [name, value] : keptSkins) {
    EXPECT_NEAR(value, 0.4, 1e-6) << name;
    EXPECT_FALSE(kept->DampedActors().contains(name)) << name;
  }
  EXPECT_TRUE(std::any_of(damped->BotEdits().begin(), damped->BotEdits().end(), [](auto const& e) {
    return e.second.find("normalViscousDampingCoefficient") != std::string::npos;
  }));
}

// A skinned bot's skin, an articulated actor whose contacts Mochi builds from the bot's prefab,
// takes the lab's friction mode too: the bot's prefab edit writes it into the skin before the skin
// is built, as the env's record of its prefab edits shows.
TEST_F(EngineSettingsTest, ASkinnedBotsSkinTakesTheLabsFrictionMode) {
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      test::Assets("tasks/wuji_reorient/wuji_reorient_skinned.superdex_lab").string(),
      config,
      error))
      << error;
  config = NominalConfig(config);
  config.elastoPlasticFriction = false;
  std::unique_ptr<TaskEnv> const env =
      TaskEnv::Create(_context.get(), config, test::AllKinds(), mochi::ErrorAssert{});
  int skins = 0;

  env->PhysicsScene().ForEachActor([&](mochi::Actor const* actor) {
    mochi::Error status;
    mochi::ContactParams const params = actor->GetContactParams(status);
    if (status.IsOK() && actor->GetType() == mochi::ActorType::Articulated) {
      ++skins;
      EXPECT_FALSE(params.preferElastoPlasticFriction) << actor->GetName();
    }
  });

  EXPECT_GE(skins, 1);
  EXPECT_TRUE(std::any_of(env->BotEdits().begin(), env->BotEdits().end(), [](auto const& edit) {
    return edit.second.find("preferElastoPlasticFriction") != std::string::npos;
  }));
}

// Every actor with contact parameters (one with colliders) has them listed, settable by DR, and the
// table is a JSON object with one entry per setting.
TEST_F(EngineSettingsTest, ListsEveryActorsContactAsAJsonTable) {
  std::unique_ptr<TaskEnv> const env =
      TaskEnv::Create(_context.get(), _config, test::AllKinds(), mochi::ErrorAssert{});
  std::vector<std::string> actors;
  env->PhysicsScene().ForEachActor([&actors](mochi::Actor const* actor) {
    mochi::Error status;
    (void)actor->GetContactParams(status);
    if (status.IsOK()) {
      actors.emplace_back(actor->GetName());
    }
  });
  ASSERT_FALSE(actors.empty());

  std::vector<EngineSetting> const settings = EngineSettings(*env, _config);
  std::string const text = EngineSettingsText(settings);

  for (std::string const& actor : actors) {
    EngineSetting const* const friction =
        Find(settings, "mochi.actor." + actor + ".contact.coulombFrictionCoefficient");
    ASSERT_NE(friction, nullptr) << actor;
    EXPECT_EQ(friction->settable, "randomize_field contact.coulombFrictionCoefficient");
  }
  picojson::value table;
  std::string problem;
  picojson::parse(table, text.begin(), text.end(), &problem);
  ASSERT_EQ(problem, "") << text;
  ASSERT_EQ(table.get<picojson::object>().size(), settings.size());
  picojson::object const& physicsHz =
      table.get<picojson::object>().at("superdex.control.physicsHz").get<picojson::object>();
  EXPECT_EQ(physicsHz.at("value").get<int64_t>(), env->Spec().physicsHz);
  EXPECT_EQ(
      table.get<picojson::object>()
          .at("superdex.control.maxSteps")
          .get<picojson::object>()
          .at("value")
          .get<int64_t>(),
      env->Spec().maxSteps);
}

// The fields a lab's contact pairs set on a task object's pairs read as the lab's.
TEST_F(EngineSettingsTest, AContactPairsFieldsAreTheLabs) {
  LabConfig paired = _config;
  ContactPairSpec spec{.pair = "pair/spawn/cube|bot/wuji/links/*_distal", .params = {}};
  spec.params.coulombFrictionCoefficient = static_cast<mochi::real>(0.7);
  paired.contactPairs = {spec};
  auto const fromLab = [](EngineSetting const& s) {
    return s.key.starts_with("mochi.pair.") && s.source == "lab";
  };

  std::vector<EngineSetting> const settings = Settings(_config);
  std::vector<EngineSetting> const set = Settings(paired);

  EXPECT_FALSE(std::any_of(settings.begin(), settings.end(), fromLab));
  std::vector<EngineSetting> labRows;
  std::copy_if(set.begin(), set.end(), std::back_inserter(labRows), fromLab);
  ASSERT_FALSE(labRows.empty());
  for (EngineSetting const& row : labRows) {
    EXPECT_TRUE(row.key.ends_with(".contact.coulombFrictionCoefficient")) << row.key;
    EXPECT_EQ(row.value, Find(set, row.key)->value);
    EXPECT_FLOAT_EQ(std::stof(row.value), 0.7f) << row.key;
    EXPECT_EQ(row.settable, "contactPairs");
  }
}

} // namespace
