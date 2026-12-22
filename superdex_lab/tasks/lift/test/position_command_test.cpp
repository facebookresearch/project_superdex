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

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/tasks/lift.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace superdex::lab;

namespace {

constexpr char const* kBox = "[[0.3, 0.5], [-0.2, 0.2], [0.2, 0.4]]";

/* A position command for the cube: a target in `box`, with `extra` params. */
CommandSpec Command(std::string const& extra, std::string const& box = kBox) {
  std::string const params = R"({"object": "cube", "targetBox": )" + box +
      (extra.empty() ? std::string{} : ", " + extra) + "}";
  return {.name = "lift", .kind = "position_command", .params = params};
}

float Distance(std::vector<float> const& a, std::vector<float> const& b) {
  return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

class PositionCommandTest : public testing::Test {
 protected:
  void SetUp() override {
    config = test::LiftLab();
    // Re-placements beside the robot's hand, over the table.
    config.poseClasses["drop"] = PoseClass{.posY = {0.35, 0.35}, .posZ = {0.5, 0.5}};
    config.poseClasses["high"] = PoseClass{.posY = {0.35, 0.35}, .posZ = {3.0, 3.0}};
  }

  /* Each target from `episode`'s reset through `steps` steps. */
  static std::vector<std::vector<float>>
  Targets(ComponentTestBed& bed, int64_t episode, int steps) {
    bed.Reset(episode);
    std::vector<std::vector<float>> targets{bed.Output("lift.target")};
    for (int i = 0; i < steps; ++i) {
      bed.Step();
      targets.push_back(bed.Output("lift.target"));
    }
    return targets;
  }

  LabKinds const kinds = [] {
    LabKinds lift;
    RegisterLiftKinds(lift);
    lift.Register(&RegisterLabControllers);
    return lift;
  }();
  LabConfig config;
};

// At 20 Hz, periods of 0.2 to 0.4 s last 4 to 8 steps; each episode's commands follow its seed.
TEST_F(PositionCommandTest, CommandsLastTheirPeriodsAndFollowTheEpisodeSeed) {
  config.maxSteps = 60;
  config.commands = {Command(R"("periodS": [0.2, 0.4])")};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  std::vector<std::vector<float>> const targets = Targets(bed, 3, 60);

  int last = 0;
  int commands = 1;
  for (int step = 1; step < static_cast<int>(targets.size()); ++step) {
    if (targets[step] != targets[step - 1]) {
      EXPECT_GE(step - last, 4) << step;
      EXPECT_LE(step - last, 8) << step;
      last = step;
      ++commands;
    }
  }
  EXPECT_GE(commands, 60 / 8 + 1);
  std::vector<float> const low{0.3f, -0.2f, 0.2f};
  std::vector<float> const high{0.5f, 0.2f, 0.4f};
  for (std::vector<float> const& target : targets) {
    for (int i = 0; i < 3; ++i) {
      EXPECT_GE(target[i], low[i]);
      EXPECT_LE(target[i], high[i]);
    }
    EXPECT_EQ(
        std::vector<float>(target.begin() + 3, target.end()), (std::vector<float>{0, 0, 0, 1}));
  }
  EXPECT_EQ(Targets(bed, 3, 60), targets);
  EXPECT_NE(Targets(bed, 4, 60), targets);
}

// With fromObject the box holds offsets from where the object is when the command is drawn.
TEST_F(PositionCommandTest, FromObjectTargetsAreOffsetsFromTheObject) {
  config.record = {"cube.translation_from_base"};
  config.commands = {Command(R"("fromObject": true)", "[[0, 0], [0, 0], [0.32, 0.32]]")};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  bed.Reset();

  std::vector<float> const cube = bed.Record("cube.translation_from_base");
  std::vector<float> const target = bed.Output("lift.target");
  EXPECT_NEAR(target[0], cube[0], 1e-6f);
  EXPECT_NEAR(target[1], cube[1], 1e-6f);
  EXPECT_NEAR(target[2], cube[2] + 0.32f, 1e-6f);
  EXPECT_NEAR(bed.Output("lift.error")[0], 0.32f, 1e-6f);
}

// On the step whose period ends, the record measures the error to the target the step was taken
// under; the observation sees the next target.
TEST_F(PositionCommandTest, ResampleStepRecordsTheOldTargetAndObservesTheNewOne) {
  config.record = {"lift.target", "lift.error", "cube.translation_from_base"};
  config.observation.emplace_back("lift.target.translation_from_cube");
  config.commands = {Command(R"("periodS": [0.2, 0.2])")};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  for (int i = 0; i < 3; ++i) {
    bed.Step();
  }
  std::vector<float> const old = bed.Output("lift.target");

  bed.Step();

  std::vector<float> const target = bed.Output("lift.target");
  std::vector<float> const cube = bed.Record("cube.translation_from_base");
  ASSERT_NE(target, old);
  EXPECT_EQ(bed.Record("lift.target"), old);
  EXPECT_NEAR(bed.Record("lift.error")[0], Distance(old, cube), 1e-5f);
  std::vector<float> const observed = bed.Observation("lift.target.translation_from_cube");
  EXPECT_NEAR(Distance(observed, {0, 0, 0}), Distance(target, cube), 1e-5f);
}

// The cube is re-placed at the target and falls: success latches at the first Update within 5 cm
// (the observation sees it at once, the next step's record after it) and holds as the cube falls
// away, until the next command clears it.
TEST_F(PositionCommandTest, SuccessLatchesUntilTheNextCommand) {
  config.maxSteps = 12;
  config.record = {"lift.error", "lift.success"};
  config.observation.emplace_back("lift.success");
  std::string const drop = R"("periodS": [0.25, 0.25], "replacePoseClass": "drop")";
  mochi::Error error;
  mochi::TransformRT dropped{};
  {
    config.commands = {Command(drop)};
    ComponentTestBed probe{config, kinds};
    ASSERT_TRUE(probe.Built()) << probe.BuildError();
    probe.Reset();
    for (int i = 0; i < 5; ++i) {
      probe.Step();
    }
    dropped = probe.Env().ResetPoseFromBase("cube", error);
  }
  mochi::Real3 const& p = dropped.GetTranslation();
  std::string const atDrop = "[[" + std::to_string(p[0]) + ", " + std::to_string(p[0]) + "], [" +
      std::to_string(p[1]) + ", " + std::to_string(p[1]) + "], [" + std::to_string(p[2]) + ", " +
      std::to_string(p[2]) + "]]";
  config.commands = {Command(drop, atDrop)};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  for (int i = 0; i < 5; ++i) {
    bed.Step();
  }
  EXPECT_EQ(bed.Record("lift.success"), std::vector<float>{0});
  EXPECT_LT(bed.Output("lift.error")[0], 1e-3f);
  EXPECT_EQ(bed.Observation("lift.success"), std::vector<float>{0});

  bed.Step();
  EXPECT_LE(bed.Record("lift.error")[0], 0.05f);
  EXPECT_EQ(bed.Record("lift.success"), std::vector<float>{0});
  EXPECT_EQ(bed.Observation("lift.success"), std::vector<float>{1});

  for (int i = 0; i < 3; ++i) {
    bed.Step();
  }
  EXPECT_GT(bed.Record("lift.error")[0], 0.05f);
  EXPECT_EQ(bed.Record("lift.success"), std::vector<float>{1});

  bed.Step();
  EXPECT_EQ(bed.Record("lift.success"), std::vector<float>{1});
  EXPECT_EQ(bed.Observation("lift.success"), std::vector<float>{0});
}

// A re-placement of the YAM lift cube's cube from a pose class that shifts by 5 cm and turns by
// 1 rad moves its center, the cube's pose, by just the shift.
TEST_F(PositionCommandTest, ReplacementPlacesTheSpawnFrameFromThePoseClass) {
  mochi::Error error;
  std::filesystem::path const dir = test::SuperdexAssets(error) / "tasks/yam_lift_cube";
  LabConfig loaded;
  std::string loadErr;
  ASSERT_TRUE(LoadLabFile((dir / "yam_lift_cube.superdex_lab").string(), loaded, loadErr))
      << loadErr;
  LabConfig yam;
  yam.botScene = (dir / "yam_lift_cube.superdex_scene").string();
  yam.objects = loaded.objects;
  yam.physicsHz = loaded.physicsHz;
  yam.episodeS = loaded.episodeS;
  yam.slots["arm"] = {.bot = "yam", .gravityCompensated = false};
  yam.controlHz = 50;
  yam.settleSteps = 1;
  yam.observation = {"arm.joints"};
  yam.actions = {{.controller = "arm"}};
  yam.poseClasses["cube_spawn"] = PoseClass{};
  yam.poseClasses["turned"] = PoseClass{.posX = {0.05, 0.05}, .yaw = {1.0, 1.0}};
  std::string const params = R"({"object": "cube", "targetBox": )" + std::string{kBox} +
      R"(, "periodS": [0.04, 0.04], "replacePoseClass": "turned"})";
  yam.commands = {{"lift", "position_command", params}};
  ComponentTestBed bed{yam, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  mochi::TransformRT const declared = bed.Env().ResetPoseFromBase("cube", error);

  bed.Step();
  bed.Step();

  mochi::TransformRT const placed = bed.Env().ResetPoseFromBase("cube", error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  mochi::Real3 const& before = declared.GetTranslation();
  mochi::Real3 const& after = placed.GetTranslation();
  EXPECT_NEAR(after[0] - before[0], 0.05, 1e-5);
  EXPECT_NEAR(after[1] - before[1], 0.0, 1e-5);
  EXPECT_NEAR(after[2] - before[2], 0.0, 1e-5);
  EXPECT_NEAR(placed.GetRotation().data[2], std::sin(0.5), 1e-5);
  EXPECT_NEAR(placed.GetRotation().data[3], std::cos(0.5), 1e-5);
}

// With fromObject and replacePoseClass, the next target is drawn about where the object is placed.
TEST_F(PositionCommandTest, ReplacementDrawsTheTargetAboutThePlacedObject) {
  config.commands = {Command(
      R"("fromObject": true, "periodS": [0.2, 0.2], "replacePoseClass": "high")",
      "[[0, 0], [0, 0], [0.32, 0.32]]")};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset();
  for (int i = 0; i < 4; ++i) {
    bed.Step();
  }

  std::vector<float> const cube = bed.Observation("cube.translation_from_base");
  std::vector<float> const target = bed.Output("lift.target");
  ASSERT_GT(cube[2], 2.0f);
  EXPECT_NEAR(target[0], cube[0], 1e-5f);
  EXPECT_NEAR(target[1], cube[1], 1e-5f);
  EXPECT_NEAR(target[2], cube[2] + 0.32f, 1e-5f);
}

// Success needs an error below successM, as mjlab's: an error equal to it is none. A reset's
// Update measures the first command's error.
TEST_F(PositionCommandTest, AnErrorEqualToSuccessMIsNoSuccess) {
  auto const reset = [this](std::string const& successM) {
    config.commands = {Command(R"("successM": )" + successM)};
    ComponentTestBed bed{config, kinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset(2);
    return std::pair{bed.Output("lift.error")[0], bed.Output("lift.success")[0]};
  };
  float const error = reset("100").first;
  std::array<char, 32> text{};
  std::snprintf(text.data(), text.size(), "%.17g", static_cast<double>(error));

  auto const [again, success] = reset(text.data());

  ASSERT_EQ(again, error);
  EXPECT_EQ(success, 0.0f);
}

TEST_F(PositionCommandTest, UndefinedPoseClassRefusesTheEnvFile) {
  config.commands = {Command(R"("replacePoseClass": "nowhere")")};

  ComponentTestBed bed{config, kinds};

  EXPECT_FALSE(bed.Built());
  EXPECT_NE(bed.BuildError().find("pose class 'nowhere'"), std::string::npos) << bed.BuildError();
}

} // namespace
