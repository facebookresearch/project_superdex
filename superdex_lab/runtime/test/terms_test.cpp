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

#include "component_test_bed.h"
#include "lift_lab.h"
#include "terms.h"
#include "test_kinds.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/term.h>

#include <mochi_core/utils/path.h>

#include <gtest/gtest.h>
#include <picojson/picojson.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace superdex::lab;

namespace {

TermSpec Spec(std::string name, std::string kind, std::string const& params = "{}") {
  return {.name = std::move(name), .kind = std::move(kind), .params = params};
}

class TermsTest : public testing::Test {
 protected:
  void SetUp() override {
    config = test::LiftLab();
    config.maxSteps = 6;
  }

  LabConfig config;
};

// A reward is weight × value × dt per decision, a metric its value; a weight of 0 gives 0.
TEST_F(TermsTest, RewardIsWeightTimesValueTimesDt) {
  TermSpec reward = Spec("steps", "cube_survival_steps");
  reward.weight = 3.0;
  TermSpec skipped = Spec("skipped", "cube_survival_steps");
  skipped.weight = 0.0;
  config.rewards = {reward, skipped};
  config.metrics = {Spec("survival", "cube_survival_steps")};
  ComponentTestBed bed{config, test::AllKinds()};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  EXPECT_EQ(bed.Terms().rewards, (std::vector<float>{0.0f, 0.0f}));

  bed.Step();
  bed.Step();

  double const dt = bed.Env().Spec().controlDt;
  EXPECT_EQ(bed.Env().Spec().rewards, (std::vector<std::string>{"steps", "skipped"}));
  EXPECT_FLOAT_EQ(bed.Terms().rewards[0], static_cast<float>(3.0 * 2.0 * dt));
  EXPECT_EQ(bed.Terms().rewards[1], 0.0f);
  EXPECT_EQ(bed.Terms().metrics, std::vector<float>{2.0f});
}

// A term's state carries from step to step and starts afresh with each episode.
TEST_F(TermsTest, StateCarriesAcrossStepsAndResetsWithTheEpisode) {
  config.rewards = {Spec("action_rate", "action_rate_combined")};
  config.rewards[0].weight = 1.0;
  ComponentTestBed bed{config, test::AllKinds()};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  int const width = bed.Env().Spec().action.Dim();
  double const dt = bed.Env().Spec().controlDt;
  std::vector<float> const a1(width, 0.1f);
  std::vector<float> const a2(width, 0.3f);
  bed.Reset();

  bed.Step(a1);
  float const first = bed.Terms().rewards[0];
  bed.Step(a2);
  float const second = bed.Terms().rewards[0];
  bed.Reset(1);
  bed.Step(a1);

  // |a1|² + |a1|², then |a2 - a1|² + |a2 - 2 a1|², then the first again.
  EXPECT_NEAR(first, width * (0.01 + 0.01) * dt, 1e-6);
  EXPECT_NEAR(second, width * (0.04 + 0.01) * dt, 1e-6);
  EXPECT_FLOAT_EQ(bed.Terms().rewards[0], first);
}

// A stateful reward at weight 0 still steps its state: its reward is 0, its state is not frozen.
TEST_F(TermsTest, AZeroWeightRewardStillStepsItsState) {
  config.rewards = {Spec("action_rate", "action_rate_combined")};
  config.rewards[0].weight = 0.0;
  config.record = {"action_rate.state"};
  ComponentTestBed bed{config, test::AllKinds()};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  std::vector<float> const action(bed.Env().Spec().action.Dim(), 0.5f);
  bed.Reset();

  bed.Step(action);
  bed.Step(action);

  EXPECT_EQ(bed.Terms().rewards, std::vector<float>{0.0f});
  std::vector<float> const state = bed.Record("action_rate.state");
  EXPECT_NE(state, std::vector<float>(state.size(), 0.0f));
}

// at_goal of a list of commands is 1 only while every command's error is below the threshold.
TEST_F(TermsTest, AtGoalOfSeveralCommandsNeedsEveryOneAtItsGoal) {
  mochi::Real3 cube{};
  {
    ComponentTestBed bed{config, test::AllKinds()};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset();
    cube = bed.Env().PoseFromBase("cube", mochi::ErrorAssert{}).GetTranslation();
  }
  // A position command whose target is the cube's start moved `dx` along x.
  auto const command = [&cube](std::string name, double dx) {
    std::string box;
    for (int i = 0; i < 3; ++i) {
      std::string const at = std::to_string(cube[i] + (i == 0 ? dx : 0.0));
      box += (i == 0 ? "[[" : ", [") + at + ", " + at + "]";
    }
    return CommandSpec{
        .name = std::move(name),
        .kind = "position_command",
        .params = R"({"object": "cube", "targetBox": )" + box + "]}"};
  };
  std::vector<std::vector<float>> metrics;
  for (double const farTarget : {0.2, 0.0}) {
    LabConfig lab = config;
    lab.commands = {command("near", 0.0), command("far", farTarget)};
    lab.metrics = {
        Spec("both_at_goal", "at_goal", R"({"commands": ["near", "far"], "threshold": 0.05})"),
        Spec("near_at_goal", "at_goal", R"({"command": "near", "threshold": 0.05})")};
    ComponentTestBed bed{lab, test::AllKinds()};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset();
    bed.Step();
    metrics.push_back(bed.Terms().metrics);
  }

  EXPECT_EQ(metrics, (std::vector<std::vector<float>>{{0.0f, 1.0f}, {1.0f, 1.0f}}));
}

// At an episode's end each curriculum writes the contribution of the episode it read; before it,
// zeros. A time limit is no early termination.
TEST_F(TermsTest, CurriculaContributeAtTheEpisodesEnd) {
  config.curricula = {
      Spec("reached", "adaptive_episode_curriculum", R"({"targetSteps": 6, "incRate": 0.25})"),
      Spec("short", "adaptive_episode_curriculum", R"({"targetSteps": 12})")};
  ComponentTestBed bed{config, test::AllKinds()};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  bed.Step();
  EXPECT_EQ(bed.Terms().curricula, (std::vector<float>{0.0f, 0.0f}));

  TaskEpisodeResult const result = bed.RunToEnd();

  ASSERT_EQ(result.outcome, TaskOutcome::TimeLimit);
  EXPECT_EQ(bed.Terms().curricula, (std::vector<float>{0.25f, 0.0f}));
}

// Every global takes a new value at once, whether a curriculum sets it or not.
TEST_F(TermsTest, GlobalsApplyAtOnce) {
  config.globals = {{.name = "ramped", .evalValue = 0.0f}, {.name = "plain", .evalValue = 0.0f}};
  config.curricula = {
      Spec("ramp", "linear_progress", R"({"warmupSteps": 100, "rampupSteps": 500})")};
  config.curricula[0].global = "ramped";
  config.metrics = {
      Spec("ramped", "feature", R"({"feature": "global.ramped"})"),
      Spec("plain", "feature", R"({"feature": "global.plain"})")};
  ComponentTestBed bed{config, test::AllKinds()};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  bed.Step();

  bed.SetGlobal("ramped", 0.5f);
  bed.SetGlobal("plain", 0.25f);
  bed.Step();

  EXPECT_EQ(bed.Terms().metrics, (std::vector<float>{0.5f, 0.25f}));
}

// A reward whose weight is a global takes the value a curriculum pools into it at once.
TEST_F(TermsTest, RewardWeightFollowsItsGlobal) {
  config.globals = {{.name = "weight", .evalValue = 0.0f}};
  config.curricula = {Spec(
      "weight",
      "reward_curriculum",
      R"({"stages": [{"step": 0, "weight": 1}, {"step": 9, "weight": 4}]})")};
  config.curricula[0].global = "weight";
  config.rewards = {Spec("steps", "cube_survival_steps")};
  config.rewards[0].weightGlobal = "weight";
  ComponentTestBed bed{config, test::AllKinds()};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  double const dt = bed.Env().Spec().controlDt;
  bed.Reset();
  bed.SetGlobal("weight", 1.0f);
  bed.Step();
  float const before = bed.Terms().rewards[0];

  bed.SetGlobal("weight", 4.0f);
  bed.Step();

  EXPECT_FLOAT_EQ(before, static_cast<float>(1.0 * dt));
  EXPECT_FLOAT_EQ(bed.Terms().rewards[0], static_cast<float>(4.0 * 2.0 * dt));
}

// task_success is 1 on the decision that ends the episode in success, else 0.
TEST(TaskTermsTest, TaskSuccessIsOneOnTheSucceedingDecision) {
  std::string error;
  std::unique_ptr<TermHarness> const harness = TermHarness::Create(
      Spec("success", "task_success"), false, test::AllKinds(), {}, 0.05, error);
  ASSERT_NE(harness, nullptr) << error;

  std::vector<double> values;
  for (TaskOutcome const outcome :
       {TaskOutcome::Running, TaskOutcome::Success, TaskOutcome::Failure, TaskOutcome::TimeLimit}) {
    values.push_back(harness->Evaluate({}, 3, outcome));
  }

  EXPECT_EQ(values, (std::vector<double>{0.0, 1.0, 0.0, 0.0}));
}

// The drive metrics' reductions over a feature's values: the largest magnitude, the root mean
// square, and whether any magnitude reaches its threshold (one for all or one per value).
TEST(TaskTermsTest, FeatureReductionsReadMagnitudes) {
  std::vector<std::vector<float>> const offsets{{0.3f, -0.4f, 0.0f, 0.0f}};
  auto const value = [&](std::string const& kind, std::string const& extra = "") {
    std::string error;
    std::unique_ptr<TermHarness> const harness = TermHarness::Create(
        Spec("drive", kind, R"({"feature": "arm.target_offset")" + extra + "}"),
        false,
        test::AllKinds(),
        {{"arm.target_offset", 4}},
        0.05,
        error);
    EXPECT_NE(harness, nullptr) << error;
    return harness ? harness->Evaluate(offsets, 1, TaskOutcome::Running) : -1.0;
  };

  EXPECT_NEAR(value("feature_abs_max"), 0.4, 1e-6);
  EXPECT_NEAR(value("feature_rms"), 0.25, 1e-6);
  EXPECT_EQ(value("feature_any_above", R"(, "threshold": 0.4)"), 1.0);
  EXPECT_EQ(value("feature_any_above", R"(, "threshold": 0.41)"), 0.0);
  EXPECT_EQ(value("feature_any_above", R"(, "thresholds": [1, 0.4, 1, 1])"), 1.0);
  EXPECT_EQ(value("feature_any_above", R"(, "thresholds": [0.31, 0.41, 1, 1])"), 0.0);
}

class CoreFeatureTermsTest : public testing::Test {
 protected:
  void SetUp() override {
    RegisterCoreKinds(kinds);
  }

  double Value(
      std::string const& kind,
      std::string const& params,
      std::vector<std::vector<float>> const& values) {
    std::vector<std::pair<std::string, int>> features;
    features.reserve(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      features.emplace_back("f" + std::to_string(i), static_cast<int>(values[i].size()));
    }
    std::string error;
    auto harness =
        TermHarness::Create(Spec("value", kind, params), false, kinds, features, 0.05, error);
    EXPECT_NE(harness, nullptr) << error;
    return harness ? harness->Evaluate(values, 1, TaskOutcome::Running)
                   : std::numeric_limits<double>::quiet_NaN();
  }

  LabKinds kinds;
};

TEST_F(CoreFeatureTermsTest, KernelsReduceTheRawVectorBeforeShaping) {
  std::string const norm = R"({"feature":"f0","std":2,"reduce":"norm"})";
  EXPECT_NEAR(Value("feature_tanh", norm, {{-3, -4}}), 1.0 - std::tanh(2.5), 1e-12);
  EXPECT_NEAR(Value("feature_exp", norm, {{-3, -4}}), std::exp(-2.5), 1e-12);
  EXPECT_NEAR(Value("feature_gaussian", norm, {{-3, -4}}), std::exp(-6.25), 1e-12);
  EXPECT_NEAR(
      Value("feature_gaussian", R"({"feature":"f0","std":2,"reduce":"sum"})", {{2, -6}}),
      std::exp(-4.0),
      1e-12);
  EXPECT_NEAR(
      Value("feature_gaussian", R"({"feature":"f0","std":2,"reduce":"mean"})", {{2, -6}}),
      std::exp(-1.0),
      1e-12);
}

TEST_F(CoreFeatureTermsTest, KernelsAndLegacyTermsReadTheSpecifiedSlice) {
  EXPECT_NEAR(
      Value(
          "feature_gaussian",
          R"({"feature":"f0","first":1,"count":2,"std":5,"reduce":"norm"})",
          {{99, -3, 4, 99}}),
      std::exp(-1.0),
      1e-12);
  EXPECT_DOUBLE_EQ(
      Value("feature_l1", R"({"feature":"f0","first":1,"count":2})", {{99, -3, 4, 99}}), 7.0);
  EXPECT_DOUBLE_EQ(
      Value("squared_norm", R"({"feature":"f0","first":1,"count":2})", {{99, -3, 4, 99}}), 25.0);
}

TEST_F(CoreFeatureTermsTest, WeightedSumReducesUnequalWidthsAndAcceptsSignedBroadcastWeights) {
  std::vector<std::vector<float>> const values{{3, 4}, {-1}};
  EXPECT_DOUBLE_EQ(
      Value("weighted_sum", R"({"features":["f0","f1"],"weights":[2,-3],"reduce":"sum"})", values),
      17.0);
  EXPECT_DOUBLE_EQ(
      Value("weighted_sum", R"({"features":["f0","f1"],"weights":[2,-3],"reduce":"norm"})", values),
      7.0);
  EXPECT_DOUBLE_EQ(
      Value("weighted_sum", R"({"features":["f0","f1"],"weights":[2,-3],"reduce":"mean"})", values),
      10.0);
  EXPECT_DOUBLE_EQ(
      Value("weighted_sum", R"({"features":["f0","f1"],"reduce":"sum"})", values), 6.0);
  EXPECT_DOUBLE_EQ(
      Value("weighted_sum", R"({"features":["f0","f1"],"weights":[-2],"reduce":"sum"})", values),
      -12.0);
}

TEST_F(CoreFeatureTermsTest, KernelsRequireStdAndAllNewKindsRequireReduce) {
  for (std::string const kind : {"feature_tanh", "feature_gaussian", "feature_exp"}) {
    SCOPED_TRACE(kind);
    std::string error;
    EXPECT_EQ(
        TermHarness::Create(
            Spec("bad", kind, R"({"feature":"f0","reduce":"norm"})"),
            false,
            kinds,
            {{"f0", 2}},
            0.05,
            error),
        nullptr);
    EXPECT_NE(error.find("missing key 'std'"), std::string::npos) << error;
  }
  for (auto const& [kind, params] : std::vector<std::pair<std::string, std::string>>{
           {"feature_tanh", R"({"feature":"f0","std":1})"},
           {"feature_gaussian", R"({"feature":"f0","std":1})"},
           {"feature_exp", R"({"feature":"f0","std":1})"},
           {"weighted_sum", R"({"features":["f0"]})"}}) {
    SCOPED_TRACE(kind);
    std::string error;
    EXPECT_EQ(
        TermHarness::Create(Spec("bad", kind, params), false, kinds, {{"f0", 2}}, 0.05, error),
        nullptr);
    EXPECT_NE(error.find("missing key 'reduce'"), std::string::npos) << error;
  }
}

TEST_F(CoreFeatureTermsTest, TanhAndExpRejectSignedReductions) {
  for (std::string const kind : {"feature_tanh", "feature_exp"}) {
    for (std::string const params :
         {R"({"feature":"f0","std":1,"reduce":"sum"})",
          R"({"feature":"f0","std":1,"reduce":"mean"})"}) {
      SCOPED_TRACE(kind + " " + params);
      std::string error;
      EXPECT_EQ(
          TermHarness::Create(Spec("bad", kind, params), false, kinds, {{"f0", 2}}, 0.05, error),
          nullptr);
      EXPECT_NE(error.find("reduce must be norm"), std::string::npos) << error;
    }
  }
}

TEST_F(CoreFeatureTermsTest, InvalidKernelParamsAndRangesRefuseBinding) {
  for (std::string const kind : {"feature_tanh", "feature_gaussian", "feature_exp"}) {
    for (std::string const params :
         {R"({"feature":"missing","std":1,"reduce":"norm"})",
          R"({"feature":"f0","std":0,"reduce":"norm"})",
          R"({"feature":"f0","std":-1,"reduce":"norm"})",
          R"({"feature":"f0","std":1e309,"reduce":"norm"})",
          R"({"feature":"f0","std":"bad","reduce":"norm"})",
          R"({"feature":"f0","std":1,"reduce":"rms"})",
          R"({"feature":"f0","std":1,"reduce":"norm","typo":1})",
          R"({"feature":"f0","std":1,"reduce":"norm","first":-1})",
          R"({"feature":"f0","std":1,"reduce":"norm","count":0})",
          R"({"feature":"f0","std":1,"reduce":"norm","first":1,"count":2})",
          R"({"feature":"f0","std":1,"reduce":"norm","first":2147483647,"count":1})",
          R"({"feature":"f0","std":1,"reduce":"norm","count":2147483647})"}) {
      SCOPED_TRACE(kind + " " + params);
      std::string error;
      auto harness =
          TermHarness::Create(Spec("bad", kind, params), false, kinds, {{"f0", 2}}, 0.05, error);
      EXPECT_EQ(harness, nullptr);
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST_F(CoreFeatureTermsTest, InvalidWeightedSumsAndLegacySlicesRefuseBinding) {
  for (std::string const params :
       {R"({"reduce":"sum"})",
        R"({"features":[],"reduce":"sum"})",
        R"({"features":["f0"],"weights":[],"reduce":"sum"})",
        R"({"features":["f0","f1"],"weights":[1,2,3],"reduce":"sum"})",
        R"({"features":["missing"],"reduce":"sum"})",
        R"({"features":["f0"],"reduce":"bad"})",
        R"({"features":["f0"],"weights":["bad"],"reduce":"sum"})"}) {
    std::string error;
    EXPECT_EQ(
        TermHarness::Create(
            Spec("bad", "weighted_sum", params), false, kinds, {{"f0", 2}, {"f1", 1}}, 0.05, error),
        nullptr);
    EXPECT_FALSE(error.empty());
  }
  for (std::string const kind : {"feature_l1", "squared_norm"}) {
    std::string error;
    EXPECT_EQ(
        TermHarness::Create(
            Spec("bad", kind, R"({"feature":"f0","first":2147483647,"count":1})"),
            false,
            kinds,
            {{"f0", 2}},
            0.05,
            error),
        nullptr);
    EXPECT_FALSE(error.empty());
  }
}

TEST_F(CoreFeatureTermsTest, FiniteInputsWithOverscaleSaturateAtZero) {
  float const large = std::numeric_limits<float>::max();
  std::string const tinyScale = R"({"feature":"f0","std":1e-300,"reduce":"norm"})";
  for (std::string const kind : {"feature_tanh", "feature_gaussian", "feature_exp"}) {
    SCOPED_TRACE(kind);
    EXPECT_DOUBLE_EQ(Value(kind, tinyScale, {{-large, large}}), 0.0);
    EXPECT_DOUBLE_EQ(Value(kind, tinyScale, {{0, 0}}), 1.0);
  }
  EXPECT_DOUBLE_EQ(
      Value("feature_gaussian", R"({"feature":"f0","std":1e-300,"reduce":"sum"})", {{-large}}),
      0.0);
}

TEST_F(CoreFeatureTermsTest, NonfiniteFeatureSamplesAreNotHiddenByBoundedKernels) {
  for (float const value :
       {std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()}) {
    for (std::string const kind : {"feature_tanh", "feature_gaussian", "feature_exp"}) {
      EXPECT_TRUE(std::isnan(Value(kind, R"({"feature":"f0","std":1,"reduce":"norm"})", {{value}})))
          << kind;
    }
    EXPECT_TRUE(
        std::isnan(Value(
            "weighted_sum", R"({"features":["f0"],"weights":[0],"reduce":"sum"})", {{value}})));
  }
}

TEST_F(CoreFeatureTermsTest, CompatibilityRegistrarsReuseTheCoreFactories) {
  auto const l1 = kinds.Terms().Find("feature_l1")->make;
  auto const squares = kinds.Terms().Find("squared_norm")->make;
  auto const size = kinds.Terms().All().size();
  RegisterFeatureL1(kinds);
  RegisterSquaredNorm(kinds);
  EXPECT_EQ(kinds.Terms().All().size(), size);
  LabKinds subset;
  RegisterFeatureL1(subset);
  RegisterSquaredNorm(subset);
  EXPECT_EQ(subset.Terms().Find("feature_l1")->make, l1);
  EXPECT_EQ(subset.Terms().Find("squared_norm")->make, squares);
}

TEST_F(TermsTest, GenericKernelRewardsKeepWeightTimesRateTimesDt) {
  std::string const params = R"({"feature":"action","std":2,"reduce":"norm"})";
  config.rewards = {Spec("shape", "feature_tanh", params)};
  config.rewards.front().weight = 3;
  config.metrics = {Spec("shape_metric", "feature_gaussian", params)};
  ComponentTestBed bed{config, test::AllKinds()};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  int const width = bed.Env().Spec().action.Dim();
  bed.Reset();
  bed.Step(std::vector<float>(width, 0.5f));
  double const x = std::sqrt(static_cast<double>(width)) * 0.5 / 2.0;
  EXPECT_NEAR(
      bed.Terms().rewards[0], 3.0 * (1.0 - std::tanh(x)) * bed.Env().Spec().controlDt, 1e-6);
  EXPECT_NEAR(bed.Terms().metrics[0], std::exp(-x * x), 1e-6);
}

// actuator_limits charges each joint's worst value inside its band: a position (its distance past
// the bound, negative inside) from `band` before the bound, linearly by default; a speed or effort
// (a fraction of its limit) from `ratio`, squared by default; nothing in the free zone.
TEST(TaskTermsTest, ActuatorLimitsChargesTheBands) {
  // Two joints: positions, speeds, efforts.
  std::vector<float> const margins{-0.05f, 0.02f, 0.95f, 0.5f, 1.0f, 0.0f};
  auto const value = [](std::string const& params, std::vector<float> const& margins) {
    std::string error;
    std::unique_ptr<TermHarness> const harness = TermHarness::Create(
        Spec("limits", "actuator_limits", params),
        false,
        test::AllKinds(),
        {{"fr3.constraint_margins", 6}},
        0.02,
        error);
    EXPECT_NE(harness, nullptr) << error;
    return harness ? harness->Evaluate({margins}, 1, TaskOutcome::Running) : -1.0;
  };
  std::string const fr3 = R"({"actuator": "fr3")";

  EXPECT_EQ(value(fr3 + "}", {-0.5f, -0.2f, 0.3f, 0.5f, 0.2f, 0.8f}), 0.0);
  EXPECT_EQ(value(fr3 + "}", {-0.1f, -0.1f, 0.9f, 0.9f, 0.9f, 0.9f}), 0.0) << "the band edges";
  EXPECT_NEAR(value(fr3 + "}", margins), 0.05 + 0.12 + 0.05 * 0.05 + 0.1 * 0.1, 1e-6);
  EXPECT_NEAR(
      value(fr3 + R"(, "position": {"kernel": "square"}})", margins),
      0.05 * 0.05 + 0.12 * 0.12 + 0.05 * 0.05 + 0.1 * 0.1,
      1e-6);
  EXPECT_NEAR(value(fr3 + R"(, "position": {"band": 0}})", margins), 0.02 + 0.0125, 1e-6);
  EXPECT_NEAR(
      value(fr3 + R"(, "position": {"weight": 0}, "velocity": {"weight": 2}})", margins),
      2 * 0.05 * 0.05 + 0.1 * 0.1,
      1e-6);
  EXPECT_NEAR(
      value(fr3 + R"(, "velocity": {"ratio": 0.5, "kernel": "linear"}})", margins),
      0.05 + 0.12 + 0.45 + 0.1 * 0.1,
      1e-6);
}

// actuator_limits needs its actuator's margins and takes only its kinds' keys.
TEST(TaskTermsTest, ActuatorLimitsRefusesWhatDoesNotFit) {
  for (auto const& [params, expected] : std::vector<std::pair<std::string, std::string>>{
           {"{}", "needs \"actuator\""},
           {R"({"actuator": "arm"})", "arm.constraint_margins"},
           {R"({"actuator": "fr3", "position": 0.1})", "params"},
           {R"({"actuator": "fr3", "position": {"band": -0.1}})", "position: takes \"band\""},
           {R"({"actuator": "fr3", "velocity": {"band": 0.1}})", "velocity: takes \"ratio\""},
           {R"({"actuator": "fr3", "effort": {"kernel": "cube"}})", "effort: \"kernel\" is linear"},
           {R"({"actuator": "fr3", "acceleration": {}})", "acceleration"},
       }) {
    std::string error;
    std::unique_ptr<TermHarness> const harness = TermHarness::Create(
        Spec("limits", "actuator_limits", params),
        false,
        test::AllKinds(),
        {{"fr3.constraint_margins", 6}},
        0.02,
        error);
    EXPECT_EQ(harness, nullptr) << params;
    EXPECT_NE(error.find(expected), std::string::npos) << error;
  }
}

// feature_gated passes its feature while every require value is at least 0.5; armed, a closed gate
// latches it at 0 until clearedBy, whose own decision stays latched.
TEST(TaskTermsTest, FeatureGatedPaysOnlyThroughAnOpenGate) {
  std::string error;
  std::unique_ptr<TermHarness> const harness = TermHarness::Create(
      Spec(
          "paid",
          "feature_gated",
          R"({"feature": "goal.marks", "require": ["pinch"], "armedBy": "goal.twist",)"
          R"( "armedAbove": 0.1, "clearedBy": "goal.success"})"),
      false,
      test::AllKinds(),
      {{"goal.marks", 1}, {"pinch", 2}, {"goal.twist", 3}, {"goal.success", 1}},
      0.05,
      error);
  ASSERT_NE(harness, nullptr) << error;
  struct Decision {
    float marks;
    std::vector<float> pinch;
    float twist;
    float success;
  };
  std::vector<Decision> const decisions{
      {1, {1, 1}, 0.3f, 0}, // pinched while turning: paid
      {1, {1, 0}, 0.0f, 0}, // one pad, on the lattice: not paid, not latched
      {1, {1, 1}, 0.0f, 0}, // paid
      {1, {0, 1}, 0.3f, 0}, // one pad while turning: latches
      {1, {1, 1}, 0.3f, 0}, // latched
      {1, {1, 1}, 0.0f, 1}, // latched on the clearing decision
      {1, {1, 1}, 0.3f, 0}, // cleared: paid
  };

  std::vector<double> values;
  values.reserve(decisions.size());
  for (Decision const& d : decisions) {
    values.push_back(harness->Evaluate(
        {{d.marks}, d.pinch, {0.0f, d.twist, 0.0f}, {d.success}}, 1, TaskOutcome::Running));
  }

  EXPECT_EQ(values, (std::vector<double>{1, 0, 1, 0, 0, 0, 1}));
}

// mjlab's reward_curriculum: the weight of the last stage the common step counter reached.
TEST(PoolCurriculaTest, RewardCurriculumTakesTheLastReachedStage) {
  std::vector<TermSpec> const curricula{Spec(
      "weight",
      "reward_curriculum",
      R"({"stages": [{"step": 10, "weight": -0.1}, {"step": 20, "weight": -1}]})")};
  std::string error;
  auto const pooled = [&](int64_t step) {
    std::vector<double> values{-0.01};
    EXPECT_TRUE(PoolCurricula(curricula, test::AllKinds(), values, {}, {.commonStep = step}, error))
        << error;
    return values[0];
  };

  EXPECT_EQ(pooled(9), -0.01);
  EXPECT_EQ(pooled(10), -0.1);
  EXPECT_EQ(pooled(25), -1.0);
}

// Pooling follows mjlab's per-step batches: each step's sum over the env count, clamped after
// each step.
TEST(PoolCurriculaTest, PoolsEachStepInOrderAndClamps) {
  std::vector<TermSpec> const curricula{
      Spec("adaptive", "adaptive_episode_curriculum", R"({"minScale": 0.05})"),
      Spec("ramp", "linear_progress", R"({"warmupSteps": 100, "rampupSteps": 500})")};
  // Two steps: the first takes the adaptive value below its minimum, the second adds 0.2.
  std::vector<double> const sums{-4.0, 0.0, 8.0, 0.0};
  std::vector<double> values{0.1, 0.0};
  std::string error;

  ASSERT_TRUE(PoolCurricula(
      curricula, test::AllKinds(), values, sums, {.commonStep = 300, .envs = 40}, error))
      << error;

  EXPECT_DOUBLE_EQ(values[0], 0.05 + 0.2);
  EXPECT_DOUBLE_EQ(values[1], (300.0 - 100.0) / (500.0 - 100.0));
}

// linear_progress ramps on the common step clock alone, whatever the run's length: 0 until
// warmupSteps, then linearly to 1 at rampupSteps. It refuses steps out of order.
TEST(PoolCurriculaTest, LinearProgressRampsOnTheCommonStepClock) {
  std::string error;
  auto const pooled = [&](std::string const& params, int64_t step) {
    std::vector<TermSpec> const curricula{Spec("ramp", "linear_progress", params)};
    std::vector<double> values{0.7};
    bool const pooledOk =
        PoolCurricula(curricula, test::AllKinds(), values, {}, {.commonStep = step}, error);
    return pooledOk ? values[0] : -1.0;
  };
  std::string const ramp = R"({"warmupSteps": 100, "rampupSteps": 500})";

  EXPECT_EQ(pooled(ramp, 0), 0.0);
  EXPECT_EQ(pooled(ramp, 100), 0.0);
  EXPECT_EQ(pooled(ramp, 300), 0.5);
  EXPECT_EQ(pooled(ramp, 500), 1.0);
  EXPECT_EQ(pooled(ramp, 10'000), 1.0);
  EXPECT_EQ(pooled(R"({"warmupSteps": 100, "rampupSteps": 100})", 300), -1.0);
  EXPECT_EQ(pooled(R"({"warmupSteps": -1, "rampupSteps": 100})", 300), -1.0);
  EXPECT_EQ(pooled(R"({"warmupFrac": 0.05, "rampupFrac": 0.8})", 300), -1.0);
}

// The palm-down gravity curriculum: the adaptive rule above a floor that rises from 0 to 1 as the
// common step counter crosses floorSteps; the floor lifts a value below it at the next pooled step.
TEST(PoolCurriculaTest, AnAdaptiveCurriculumsFloorRisesWithTheCommonSteps) {
  std::vector<TermSpec> const curricula{Spec(
      "gravity",
      "adaptive_episode_curriculum",
      R"({"minScale": 0.0, "incRate": 0.05, "decRate": 0.1, "floorSteps": [40000, 240000]})")};
  auto const pooled = [&curricula](double value, double sum, int64_t step) {
    std::vector<double> values{value};
    std::vector<double> const sums{sum};
    std::string error;
    EXPECT_TRUE(PoolCurricula(
        curricula, test::AllKinds(), values, sums, {.commonStep = step, .envs = 10}, error))
        << error;
    return values[0];
  };

  EXPECT_DOUBLE_EQ(pooled(0.0, -1.0, 20000), 0.0);
  EXPECT_DOUBLE_EQ(pooled(0.0, 0.5, 20000), 0.05);
  EXPECT_DOUBLE_EQ(pooled(0.1, -1.0, 140000), 0.5);
  EXPECT_DOUBLE_EQ(pooled(0.7, -1.0, 140000), 0.6);
  EXPECT_DOUBLE_EQ(pooled(0.2, 0.0, 300000), 1.0);

  std::vector<TermSpec> bad = curricula;
  bad[0].params = R"({"floorSteps": [5, 5]})";
  std::vector<double> values{0.0};
  std::string error;
  EXPECT_FALSE(PoolCurricula(bad, test::AllKinds(), values, {}, {}, error));
  EXPECT_NE(error.find("floorSteps"), std::string::npos) << error;
}

// Unknown kinds and params, and features the env lacks, refuse the lab file, naming the term.
TEST_F(TermsTest, RefusesTermsThatDoNotBind) {
  for (TermSpec const& bad :
       {Spec("x", "no_such_kind"),
        Spec("x", "cube_survival_steps", R"({"extra": 1})"),
        Spec("x", "feature", R"({"feature": "no.such.feature"})")}) {
    config.rewards = {bad};
    ComponentTestBed bed{config, test::AllKinds()};
    EXPECT_FALSE(bed.Built()) << bad.kind;
    EXPECT_NE(bed.BuildError().find("term x"), std::string::npos) << bed.BuildError();
  }
}

// A metric whose feature or command the lab does not define refuses the lab, naming the metric and
// what it reads.
TEST_F(TermsTest, RefusesMetricsThatReadWhatTheLabLacks) {
  for (auto const& [bad, missing] :
       {std::pair{
            Spec("lift/episode_success", "feature", R"({"feature": "lift_height.success"})"),
            "lift_height.success"},
        std::pair{
            Spec("lift/at_goal", "at_goal", R"({"command": "gaol", "threshold": 0.05})"), "gaol"},
        std::pair{
            Spec("both/at_goal", "at_goal", R"({"commands": ["gaol"], "threshold": 0.05})"),
            "gaol"}}) {
    config.metrics = {bad};
    ComponentTestBed bed{config, test::AllKinds()};

    EXPECT_FALSE(bed.Built()) << bad.name;
    EXPECT_NE(bed.BuildError().find("term " + bad.name), std::string::npos) << bed.BuildError();
    EXPECT_NE(bed.BuildError().find(missing), std::string::npos) << bed.BuildError();
  }
}

// Lab files list terms by name and kind, with a reward's weight or weight global, a metric's reduce
// and a curriculum's global.
TEST(TermsConfigTest, LoadsTermLists) {
  std::filesystem::path const dir = testing::TempDir();
  std::filesystem::path const file = dir / "terms.superdex_lab";
  std::ofstream{file} << R"({
    "scene": "scene.superdex_scene", "task": "task.superdex_task",
    "slots": {"hand": {"bot": "hand"}},
    "observations": [{"feature": "action"}],
    "actions": [{"controller": "hand"}],
    "globals": [{"name": "g", "default": 0, "eval": 1}, {"name": "s_weight", "default": 3, "eval": 0}],
    "rewards": [{"name": "r", "kind": "cube_survival_steps", "weight": -2.5},
                {"name": "s", "kind": "cube_survival_steps", "weightGlobal": "s_weight"}],
    "metrics": [{"name": "m", "kind": "cube_survival_steps", "reduce": "Last"}],
    "curricula": [{"name": "c", "kind": "linear_progress", "global": "g",
                   "params": {"warmupSteps": 100, "rampupSteps": 500}},
                  {"name": "s_weight", "kind": "reward_curriculum", "global": "s_weight",
                   "params": {"stages": [{"step": 0, "weight": 1}]}}]
  })";
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(file.string(), config, error)) << error;

  ASSERT_EQ(config.rewards.size(), 2u);
  EXPECT_EQ(config.rewards[0].weight, -2.5);
  EXPECT_EQ(config.rewards[0].weightGlobal, "");
  EXPECT_EQ(config.rewards[1].weightGlobal, "s_weight");
  EXPECT_EQ(config.metrics[0].reduce, TermReduce::Last);
  EXPECT_EQ(config.curricula[0].global, "g");
  picojson::value params;
  std::string parseError;
  picojson::parse(
      params, config.curricula[0].params.begin(), config.curricula[0].params.end(), &parseError);
  EXPECT_EQ(params.get<picojson::object>().at("warmupSteps").get<double>(), 100.0);
  EXPECT_EQ(config.curricula[1].global, "s_weight");
}

// Term names are unique over rewards, metrics and curricula. A reward's weight global is a declared
// global, and a reward has a weight or a weight global. A curriculum's global is a declared global
// no other curriculum sets, and a logged-only curriculum is not named like a global.
TEST(TermsConfigTest, RefusesClashingTermNamesAndCurriculumGlobals) {
  std::filesystem::path const file =
      std::filesystem::path{testing::TempDir()} / "clashing_terms.superdex_lab";
  auto const load = [&file](std::string const& terms) {
    std::ofstream{file} << R"({
      "scene": "scene.superdex_scene", "task": "task.superdex_task",
      "slots": {"hand": {"bot": "hand"}},
      "observations": [{"feature": "action"}],
      "actions": [{"controller": "hand"}],
      "globals": [{"name": "push_scale", "eval": 0}],
      )" << terms << "}";
    LabConfig config;
    std::string error;
    return LoadLabFile(file.string(), config, error) ? std::string{} : error;
  };
  std::string const sets = R"({"name": "c", "kind": "linear_progress", "global": "push_scale"})";
  std::string const term = R"({"name": "x", "kind": "cube_survival_steps"})";
  std::vector<std::pair<std::string, std::string>> const refused{
      {R"("curricula": [{"name": "c", "kind": "linear_progress", "global": "push_scael"}])",
       "no global 'push_scael'"},
      {R"("curricula": [)" + sets +
           R"(, {"name": "d", "kind": "linear_progress", "global": "push_scale"}])",
       "another curriculum sets global 'push_scale'"},
      {R"("curricula": [{"name": "push_scale", "kind": "linear_progress"}])",
       "named like a global"},
      {R"("rewards": [)" + term + R"(], "metrics": [)" + term + "]",
       "another reward, metric or curriculum is named 'x'"},
      {R"("rewards": [{"name": "r", "kind": "cube_survival_steps", "weightGlobal": "push_scael"}])",
       "no global 'push_scael'"},
      {R"("rewards": [{"name": "r", "kind": "cube_survival_steps", "weight": 2,
                       "weightGlobal": "push_scale"}])",
       "a reward takes a weight or a weightGlobal, not both"},
      {R"("metrics": [{"name": "m", "kind": "cube_survival_steps", "weightGlobal": "push_scale"}])",
       "weight and weightGlobal are a reward's"}};

  EXPECT_EQ(load(R"("curricula": [)" + sets + "]"), "");
  for (auto const& [terms, problem] : refused) {
    std::string const error = load(terms);
    EXPECT_NE(error.find(problem), std::string::npos) << terms << ": " << error;
  }
}

// A global needs an "eval" value: without one, evaluations would run it at 0.
TEST(TermsConfigTest, RefusesAGlobalWithoutAnEvalValue) {
  std::filesystem::path const file =
      std::filesystem::path{testing::TempDir()} / "global_without_eval.superdex_lab";
  std::ofstream{file} << R"({
    "scene": "scene.superdex_scene", "task": "task.superdex_task",
    "slots": {"hand": {"bot": "hand"}},
    "observations": [{"feature": "action"}],
    "actions": [{"controller": "hand"}],
    "globals": [{"name": "push_scale", "default": 0.05}],
    "metrics": [{"name": "m", "kind": "feature", "params": {"feature": "global.push_scale"}}]})";
  LabConfig config;
  std::string error;

  EXPECT_FALSE(LoadLabFile(file.string(), config, error));
  EXPECT_NE(error.find(R"(globals: 'push_scale' needs an "eval" value)"), std::string::npos)
      << error;
}

// The tolerance curriculum shrinks its scale after a window in which at least `threshold` of the
// ended episodes entered (each contributes 1, plus 2^23 when it entered), never below `min`, and
// keeps it after a window without one.
TEST(PoolCurriculaTest, TheToleranceCurriculumShrinksWhenEnoughEpisodesEnter) {
  std::vector<TermSpec> curricula{Spec(
      "tolerance",
      "tolerance_curriculum",
      R"({"command": "goal", "toleranceScale": "tol", "threshold": 0.5, "shrink": 0.5, "min": 2})")};
  curricula[0].global = "tol";
  auto const pooled = [&](double value, double ended, double entered) {
    std::vector<double> values{value};
    std::vector<double> const sums{0.0, ended + 8388608.0 * entered};
    std::string error;
    EXPECT_TRUE(PoolCurricula(curricula, test::AllKinds(), values, sums, {.envs = 2048}, error))
        << error;
    return values[0];
  };

  EXPECT_DOUBLE_EQ(pooled(50.0, 2048, 1024), 25.0);
  EXPECT_DOUBLE_EQ(pooled(50.0, 2048, 1023), 50.0);
  EXPECT_DOUBLE_EQ(pooled(50.0, 100000, 49999), 50.0);
  EXPECT_DOUBLE_EQ(pooled(50.0, 0, 0), 50.0);
  EXPECT_DOUBLE_EQ(pooled(3.0, 10, 10), 2.0);
}

} // namespace
