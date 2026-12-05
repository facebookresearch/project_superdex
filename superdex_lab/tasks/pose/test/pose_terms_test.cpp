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

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/tasks/pose.h>
#include <superdex_lab/term.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace superdex::lab;

namespace {

TermSpec Metric(std::string name, std::string kind, std::string const& params) {
  return {.name = std::move(name), .kind = std::move(kind), .params = params};
}

class PoseTermsTest : public testing::Test {
 protected:
  void SetUp() override {
    config = test::LiftLab();
    config.maxSteps = 40;
    config.observation = {
        FeatureSpec{"arm.tcp.translation_from_base"},
        FeatureSpec{"arm.tcp.rotation_from_base.quat"},
        FeatureSpec{"arm.joints.normalized"}};
  }

  /* The TCP's pose at reset 0 moved by `offset` (m, base axes), as a goal list. */
  std::string GoalsAtStart(std::vector<double> const& offset) {
    LabConfig plain = config;
    plain.commands = {
        {"goal", "pose_command", R"({"frame": "arm.tcp", "goals": [[0, 0, 0, 0, 0, 0, 1]]})"}};
    std::vector<float> p;
    std::vector<float> q;
    {
      ComponentTestBed bed{plain, kinds};
      EXPECT_TRUE(bed.Built()) << bed.BuildError();
      bed.Reset(0);
      p = bed.Observation("arm.tcp.translation_from_base");
      q = bed.Observation("arm.tcp.rotation_from_base.quat");
    }
    std::ostringstream goal;
    goal.precision(17);
    goal << "[[" << p[0] + offset[0] << ", " << p[1] + offset[1] << ", " << p[2] + offset[2];
    for (float const v : q) {
      goal << ", " << v;
    }
    goal << "]]";
    return goal.str();
  }

  LabKinds const kinds = [] {
    LabKinds pose;
    RegisterPoseKinds(pose);
    return pose;
  }();
  LabConfig config;
};

// A goal 3 mm from the held TCP, same rotation: every keypoint is 3 mm off, so the keypoint
// reward is 1 - tanh(e_p / std) for either keypoint layout.
TEST_F(PoseTermsTest, KeypointRewardOfATranslatedGoalIsItsDistanceKernel) {
  config.commands = {
      {"goal",
       "pose_command",
       R"({"frame": "arm.tcp", "goals": )" + GoalsAtStart({0.003, 0, 0}) + "}"}};
  config.metrics = {
      Metric(
          "kp", "pose_keypoint_reward", R"({"command": "goal", "frame": "arm.tcp", "std": 0.05})"),
      Metric(
          "kp_plain",
          "pose_keypoint_reward",
          R"({"command": "goal", "frame": "arm.tcp", "std": 0.05, "size": 0.30, "centred": false})")};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset(0);

  bed.Step();

  double const expected = 1.0 - std::tanh(bed.Output("goal.error")[0] / 0.05);
  EXPECT_NEAR(bed.Terms().metrics[0], expected, 2e-3);
  EXPECT_NEAR(bed.Terms().metrics[1], expected, 2e-3);
  EXPECT_NEAR(expected, 1.0 - std::tanh(0.003 / 0.05), 2e-3);
}

// norm_hinge on the goal's error e (3 mm): squared, norm and indicator beyond a deadband, and with
// a gate on the same error, open below 1 m and closed below 1 mm.
TEST_F(PoseTermsTest, NormHingeReducesTheExcessAndHoldsWhileItsGateIsShut) {
  config.commands = {
      {"goal",
       "pose_command",
       R"({"frame": "arm.tcp", "goals": )" + GoalsAtStart({0.003, 0, 0}) + "}"}};
  config.metrics = {
      Metric("squared", "norm_hinge", R"({"feature": "goal.error", "deadband": 0.001})"),
      Metric(
          "norm",
          "norm_hinge",
          R"({"feature": "goal.error", "deadband": 0.001, "reduce": "norm"})"),
      Metric(
          "indicator",
          "norm_hinge",
          R"({"feature": "goal.error", "deadband": 0.01, "reduce": "indicator"})"),
      Metric(
          "open",
          "norm_hinge",
          R"({"feature": "goal.error", "reduce": "norm", "gate": "goal.error", "gateBelow": 1})"),
      Metric(
          "shut",
          "norm_hinge",
          R"({"feature": "goal.error", "reduce": "norm", "gate": "goal.error", "gateBelow": 0.001})")};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset(0);

  bed.Step();

  double const e = bed.Output("goal.error")[0];
  ASSERT_GT(e, 0.001);
  std::vector<float> const expected{
      static_cast<float>((e - 0.001) * (e - 0.001)),
      static_cast<float>(e - 0.001),
      0.0f,
      static_cast<float>(e),
      0.0f};
  std::vector<float> const& metrics = bed.Terms().metrics;
  ASSERT_EQ(metrics.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(metrics[i], expected[i], 1e-6) << i;
  }
}

// Moving the TCP away from the goal and back: each progress term is PolicyIK's formula of the
// step's tolerance state (rho, rho_before, best_before), and 0 on the goal's first step.
TEST_F(PoseTermsTest, ProgressTermsFollowTheToleranceState) {
  config.commands = {
      {"goal",
       "pose_command",
       R"({"frame": "arm.tcp", "goals": )" + GoalsAtStart({0.004, 0, 0}) + "}"}};
  config.metrics = {
      Metric("backslide", "tolerance_backslide", R"({"command": "goal"})"),
      Metric("potential", "tolerance_potential", R"({"command": "goal", "gamma": 0.994})"),
      Metric("dwell", "tolerance_dwell", R"({"command": "goal", "rhoMax": 6})"),
      Metric("improvement", "tolerance_improvement", R"({"command": "goal"})"),
      Metric(
          "margin",
          "joint_margin",
          R"({"joints": "arm", "command": "goal", "epsilon": 0.9, "rhoGate": 2})")};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset(0);
  int const width = bed.Env().Spec().action.Dim();
  auto const u = [](double rho) { return 0.5 * (1.0 + std::tanh((1.0 - rho) / 0.5)); };

  int backslides = 0;
  int improvements = 0;
  for (int step = 1; step <= 16; ++step) {
    std::vector<float> action(width, 0.0f);
    // The arm takes TCP pose deltas from the measured pose: 2 mm along x per step, away from the
    // goal and back through it.
    action[0] = step <= 4 ? -0.002f : (step <= 12 ? 0.002f : 0.0f);
    bed.Step(action);
    std::vector<float> const m = bed.Terms().metrics;
    double const rho = bed.Output("goal.rho")[0];
    double const rhoBefore = bed.Output("goal.rho_before")[0];
    double const bestBefore = bed.Output("goal.best_before")[0];
    if (step == 1) {
      EXPECT_EQ(bed.Output("goal.new_goal")[0], 1.0f);
      EXPECT_EQ(m[0], 0.0f);
      EXPECT_EQ(m[1], 0.0f);
      EXPECT_EQ(m[2], 0.0f);
      EXPECT_EQ(m[3], 0.0f);
      continue;
    }
    std::vector<float> const n = bed.Observation("arm.joints.normalized");
    double margin = 0.5;
    for (float const v : n) {
      margin = std::min(margin, 0.5 * (1.0 - std::abs(v)));
    }
    EXPECT_NEAR(m[0], -std::min(3.0, std::max(rho - bestBefore, 0.0)), 1e-5) << step;
    EXPECT_NEAR(m[1], 0.994 * -std::min(50.0, rho) + std::min(50.0, rhoBefore), 1e-4) << step;
    EXPECT_EQ(m[2], rho <= 6.0 ? 1.0f : 0.0f) << step;
    EXPECT_NEAR(m[3], std::max(u(rho) - u(bestBefore), 0.0), 1e-5) << step;
    EXPECT_NEAR(m[4], rho > 2.0 ? std::clamp(1.0 - margin / 0.9, 0.0, 1.0) : 0.0, 1e-5) << step;
    backslides += m[0] < 0.0f ? 1 : 0;
    improvements += m[3] > 0.0f ? 1 : 0;
  }
  EXPECT_GT(backslides, 0) << "moving away slides back";
  EXPECT_GT(improvements, 0) << "coming back improves";
}

// With "toleranceScale", the backslide, dwell and improvement read rho and b over the global's
// value; the potential keeps the true rho.
TEST_F(PoseTermsTest, ScaledProgressTermsReadTheErrorOverTheToleranceScale) {
  config.commands = {
      {"goal",
       "pose_command",
       R"({"frame": "arm.tcp", "goals": )" + GoalsAtStart({0.004, 0, 0}) + "}"}};
  config.globals = {{.name = "tol", .defaultValue = 6.0f, .evalValue = 1.0f}};
  std::string const scaled = R"({"command": "goal", "toleranceScale": "tol"})";
  config.metrics = {
      Metric("backslide", "tolerance_backslide", scaled),
      Metric("dwell", "tolerance_dwell", scaled),
      Metric("improvement", "tolerance_improvement", scaled),
      Metric("potential", "tolerance_potential", R"({"command": "goal", "gamma": 0.994})")};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.SetGlobal("tol", 6.0f);
  bed.Reset(0);
  int const width = bed.Env().Spec().action.Dim();
  auto const u = [](double rho) { return 0.5 * (1.0 + std::tanh((1.0 - rho) / 0.5)); };

  int dwells = 0;
  // Held 4 mm off (rho 4, within a scale of 6), then away and back.
  for (int step = 1; step <= 20; ++step) {
    std::vector<float> action(width, 0.0f);
    action[0] = step <= 4 ? 0.0f : (step <= 8 ? -0.002f : (step <= 16 ? 0.002f : 0.0f));
    bed.Step(action);
    if (step == 1) {
      continue;
    }
    std::vector<float> const m = bed.Terms().metrics;
    double const rho = bed.Output("goal.rho")[0];
    double const rhoBefore = bed.Output("goal.rho_before")[0];
    double const bestBefore = bed.Output("goal.best_before")[0];
    EXPECT_NEAR(m[0], -std::min(3.0, std::max((rho - bestBefore) / 6.0, 0.0)), 1e-5) << step;
    EXPECT_EQ(m[1], rho / 6.0 <= 1.0 ? 1.0f : 0.0f) << step;
    EXPECT_NEAR(m[2], std::max(u(rho / 6.0) - u(bestBefore / 6.0), 0.0), 1e-5) << step;
    EXPECT_NEAR(m[3], 0.994 * -std::min(50.0, rho) + std::min(50.0, rhoBefore), 1e-4) << step;
    dwells += m[1] > 0.0f && rho > 1.0 ? 1 : 0;
  }
  EXPECT_GT(dwells, 0) << "a scale of 6 pays the dwell outside the true tolerance";
}

// At an episode's end the tolerance curriculum counts the episode, plus 2^23 when its goal's best
// rho is within the scale.
TEST_F(PoseTermsTest, ToleranceCurriculumCountsEndedAndEnteredEpisodes) {
  config.commands = {
      {"goal",
       "pose_command",
       R"({"frame": "arm.tcp", "goals": )" + GoalsAtStart({0.004, 0, 0}) + "}"}};
  config.globals = {{.name = "tol", .defaultValue = 50.0f, .evalValue = 1.0f}};
  config.curricula = {Metric(
      "tolerance", "tolerance_curriculum", R"({"command": "goal", "toleranceScale": "tol"})")};
  config.curricula[0].global = "tol";
  for (float const scale : {50.0f, 1.0f}) {
    ComponentTestBed bed{config, kinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.SetGlobal("tol", scale);
    bed.Reset(0);
    TaskEpisodeResult const result = bed.RunToEnd();
    ASSERT_EQ(result.outcome, TaskOutcome::TimeLimit);
    double const best = bed.Output("goal.best")[0];
    ASSERT_GT(best, 1.0) << "the held TCP stays 4 mm off";
    ASSERT_LT(best, 50.0);
    EXPECT_EQ(bed.Terms().curricula[0], scale == 50.0f ? 8388609.0f : 1.0f) << scale;
  }
}

} // namespace
