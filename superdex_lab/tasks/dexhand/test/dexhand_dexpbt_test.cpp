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
#include "superdex_assets.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/tasks/dexhand.h>
#include <superdex_lab/term.h>

#include <mochi_core/utils/error.h>

#include <picojson/picojson.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

using namespace superdex::lab;

namespace {

constexpr int64_t kWindowSteps = 24;

/* The kinds the Regrasp lab binds: the core's terms and the dexhand family's. */
LabKinds Kinds() {
  LabKinds kinds;
  RegisterCoreKinds(kinds);
  RegisterDexhandKinds(kinds);
  return kinds;
}

/* dexpbt_goal's required constants, each refused by name when missing. */
constexpr std::array<std::string_view, 19> kRequiredGoalKeys = {
    "objectSize",
    "keypoints",
    "keypointScale",
    "contactDistance",
    "thumb",
    "tableTop",
    "dropBelow",
    "goalBox",
    "goalOrientation",
    "posTolerance",
    "angTolerance",
    "angTolExponent",
    "holdS",
    "liftClearance",
    "liftShapingMax",
    "tipProgressMax",
    "keypointProgressMax",
    "liftRequiresGrasp",
    "holdRequiresGrasp",
};

/* The shipped Regrasp-Wuji lab (its dexpbt_goal command "goal"), loaded from its file, so that
   TaskEnv's errors name the file; a lab that fails to load has no `source`. */
LabConfig RegraspLab() {
  mochi::Error status;
  std::filesystem::path const assets = test::SuperdexAssets(status);
  EXPECT_TRUE(status.IsOK()) << status.ToString();
  LabConfig config;
  std::string error;
  if (!status.IsOK() ||
      !LoadLabFile(
          (assets / "tasks/regrasp/regrasp_wuji_fixed_h2_wujimap_wuji22.superdex_lab").string(),
          config,
          error)) {
    ADD_FAILURE() << error;
    return {};
  }
  return config;
}

/* `config`'s dexpbt_goal command, or null. */
CommandSpec* GoalCommand(LabConfig& config) {
  auto const goal = std::ranges::find(config.commands, "dexpbt_goal", &CommandSpec::kind);
  return goal == config.commands.end() ? nullptr : &*goal;
}

/* `params`, a JSON object as text, as an object. */
picojson::object ParseObject(std::string const& params) {
  picojson::value json;
  std::string error;
  picojson::parse(json, params.begin(), params.end(), &error);
  if (!error.empty() || !json.is<picojson::object>()) {
    ADD_FAILURE() << "params are no JSON object: " << error << params;
    return {};
  }
  return json.get<picojson::object>();
}

/* `config`, which has a dexpbt_goal command, with `key` removed from that command's params. */
LabConfig WithoutGoalKey(LabConfig config, std::string const& key) {
  CommandSpec& goal = *GoalCommand(config);
  picojson::object params = ParseObject(goal.params);
  EXPECT_EQ(params.erase(key), 1u) << key;
  goal.params = picojson::value{params}.serialize();
  return config;
}

/* Pool one window with its entire contribution on the last row. */
double PoolOnce(double scale, int64_t previousStep, int64_t step, double sum) {
  LabKinds kinds;
  RegisterDexhandKinds(kinds);
  CurriculumKind const* kind = kinds.Curricula().Find("dexpbt_tolerance_curriculum");
  EXPECT_NE(kind, nullptr);
  TermBind bind{
      R"({"successes": "goal.successes", "minMeanSuccesses": 1.0, "intervalSteps": 3000,
          "shrink": 0.9, "min": 1.0})",
      [](std::string_view, int& width, std::string&) {
        width = 1;
        return 0;
      },
      0.02};
  std::unique_ptr<Curriculum> const curriculum = kind->make(bind);
  EXPECT_NE(curriculum, nullptr) << bind.Error();
  std::vector<double> stepSums(kWindowSteps, 0.0);
  stepSums.back() = sum;
  return curriculum->Pool(scale, {stepSums.data(), stepSums.size()}, {previousStep, step, 2});
}

} // namespace

// A 24-row window can advance the common clock by only 16 steps. The last row still counts.
TEST(DexpbtToleranceCurriculumTest, RaggedWindowsCrossOnlyRealBoundaries) {
  EXPECT_DOUBLE_EQ(PoolOnce(2.5, 0, 16, 5.0), 2.5);
  EXPECT_DOUBLE_EQ(PoolOnce(2.5, 2984, 3000, 5.0), 2.25);
  EXPECT_DOUBLE_EQ(PoolOnce(2.25, 3000, 3016, 5.0), 2.25);
}

// Two consecutive qualifying windows inside one interval shrink the scale once, not twice.
TEST(DexpbtToleranceCurriculumTest, ShrinksOncePerInterval) {
  double scale = 2.5;
  scale = PoolOnce(scale, 2976, 3000, 5.0);
  scale = PoolOnce(scale, 3000, 3024, 5.0);

  EXPECT_DOUBLE_EQ(scale, 2.5 * 0.9);
}

// A qualifying window that crosses a multiple of the interval shrinks the scale; one that ends
// short of it, or one whose episodes average below minMeanSuccesses, does not.
TEST(DexpbtToleranceCurriculumTest, ShrinksOnlyWhenAQualifyingWindowCrossesTheInterval) {
  EXPECT_DOUBLE_EQ(PoolOnce(2.5, 2975, 2999, 5.0), 2.5);
  EXPECT_DOUBLE_EQ(PoolOnce(2.5, 5986, 6010, 5.0), 2.5 * 0.9);
  EXPECT_DOUBLE_EQ(PoolOnce(2.5, 5986, 6010, -3.0), 2.5);
}

// The tuning constants have no defaults: a curriculum without them is refused, naming each one.
TEST(DexpbtToleranceCurriculumTest, RefusesMissingConstants) {
  LabKinds kinds;
  RegisterDexhandKinds(kinds);
  TermBind bind{
      R"({"successes": "goal.successes", "shrink": 0.9})",
      [](std::string_view, int& width, std::string&) {
        width = 1;
        return 0;
      },
      0.02};

  EXPECT_EQ(kinds.Curricula().Find("dexpbt_tolerance_curriculum")->make(bind), nullptr);
  EXPECT_EQ(bind.Error(), "needs minMeanSuccesses, intervalSteps, min (required, no defaults)");
}

// The scale stops at min.
TEST(DexpbtToleranceCurriculumTest, StopsAtMin) {
  EXPECT_DOUBLE_EQ(PoolOnce(1.05, 2976, 3000, 5.0), 1.0);
  EXPECT_DOUBLE_EQ(PoolOnce(1.0, 5976, 6000, 5.0), 1.0);
}

// A dexpbt_goal missing any one of its required constants refuses the lab when the env binds it,
// naming the lab file, the command and the key.
TEST(DexpbtGoalTest, RefusesAMissingRequiredKeyNamingTheLabCommandAndKey) {
  LabConfig lab = RegraspLab();
  ASSERT_FALSE(lab.source.empty());
  ASSERT_NE(GoalCommand(lab), nullptr);
  LabKinds const kinds = Kinds();

  for (std::string_view const name : kRequiredGoalKeys) {
    std::string const key{name};
    ComponentTestBed const bed{WithoutGoalKey(lab, key), kinds};

    EXPECT_FALSE(bed.Built()) << key;
    std::string const expected =
        "command goal (dexpbt_goal): params: missing key '" + key + "' (" + lab.source + ")";
    EXPECT_NE(bed.BuildError().find(expected), std::string::npos)
        << key << ": " << bed.BuildError();
  }
}

// The shipped lab, which gives every required key, binds, and draws its goal inside its goalBox.
TEST(DexpbtGoalTest, BindsTheShippedLab) {
  LabConfig config = RegraspLab();
  ASSERT_FALSE(config.source.empty());
  CommandSpec const* const command = GoalCommand(config);
  ASSERT_NE(command, nullptr);
  picojson::object const params = ParseObject(command->params);
  ASSERT_EQ(params.count("goalBox"), 1u);
  picojson::array const goalBox = params.at("goalBox").get<picojson::array>();
  ASSERT_EQ(goalBox.size(), 3u);

  ComponentTestBed bed{config, Kinds()};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  std::vector<float> const goal = bed.Output("goal.goal");
  ASSERT_EQ(goal.size(), 7u);

  for (std::size_t i = 0; i < 3; ++i) {
    picojson::array const& range = goalBox[i].get<picojson::array>();
    EXPECT_GE(goal[i], static_cast<float>(range.at(0).get<double>())) << i;
    EXPECT_LE(goal[i], static_cast<float>(range.at(1).get<double>())) << i;
  }
}
