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
#include <superdex_lab/tasks/pose_pool.h>

#include <mochi_core/utils/quaternion_utils.h>

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace superdex::lab;

namespace {

constexpr double kDegree = std::numbers::pi / 180.0;

/* m^T v. */
mochi::Real3 TransposedTimes(mochi::Matrix3x3r const& m, mochi::Real3 const& v) {
  return {
      m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
      m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
      m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]};
}

/* A pose goal as lab-file JSON: [x, y, z, qx, qy, qz, qw]. */
std::string Goal(std::vector<double> const& pose) {
  std::ostringstream text;
  text.precision(17);
  text << "[";
  for (std::size_t i = 0; i < pose.size(); ++i) {
    text << (i ? ", " : "") << pose[i];
  }
  text << "]";
  return text.str();
}

class PoseCommandTest : public testing::Test {
 protected:
  void SetUp() override {
    config = test::LiftLab();
    config.maxSteps = 80;
    config.observation.emplace_back("arm.tcp.rotation_from_base.quat");
  }

  /* The TCP's pose at reset 0, as [x, y, z, qx, qy, qz, qw]. */
  std::vector<double> StartPose() {
    LabConfig plain = config;
    plain.commands = {
        {"goal", "pose_command", R"({"frame": "arm.tcp", "goals": [[0, 0, 0, 0, 0, 0, 1]]})"}};
    ComponentTestBed bed{plain, kinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset(0);
    std::vector<float> const p = bed.Observation("arm.tcp.translation_from_base");
    std::vector<float> const q = bed.Observation("arm.tcp.rotation_from_base.quat");
    return {p[0], p[1], p[2], q[0], q[1], q[2], q[3]};
  }

  /* `pose` moved `dx` (m) along x and turned `angle` (rad) about z, its quaternion negated. */
  static std::vector<double> Offset(std::vector<double> pose, double dx, double angle) {
    mochi::Quaternion const turned = mochi::Quaternion(
                                         mochi::real{0},
                                         mochi::real{0},
                                         static_cast<mochi::real>(std::sin(angle / 2)),
                                         static_cast<mochi::real>(std::cos(angle / 2))) *
        mochi::Quaternion(static_cast<mochi::real>(pose[3]),
                          static_cast<mochi::real>(pose[4]),
                          static_cast<mochi::real>(pose[5]),
                          static_cast<mochi::real>(pose[6]));
    pose[0] += dx;
    pose[3] = -turned.data[0];
    pose[4] = -turned.data[1];
    pose[5] = -turned.data[2];
    pose[6] = -turned.data[3];
    return pose;
  }

  LabKinds const kinds = [] {
    LabKinds pose;
    RegisterPoseKinds(pose);
    return pose;
  }();
  LabConfig config;
};

// The goal 2 mm and 0.1° from the TCP: e_p, e_R and rho = max(2 mm / 1 mm, 0.1° / 0.2°) at reset,
// with the goal's quaternion stored with w >= 0; the first step after it is a new goal.
TEST_F(PoseCommandTest, MeasuresThePoseErrorInToleranceUnits) {
  std::vector<double> const goal = Offset(StartPose(), 0.002, 0.1 * kDegree);
  config.commands = {
      {"goal", "pose_command", R"({"frame": "arm.tcp", "goals": [)" + Goal(goal) + "]}"}};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  bed.Reset(0);

  EXPECT_NEAR(bed.Output("goal.error")[0], 0.002, 1e-6);
  EXPECT_NEAR(bed.Output("goal.rotation_error")[0], 0.1 * kDegree, 1e-5);
  EXPECT_NEAR(bed.Output("goal.rho")[0], 2.0, 1e-3);
  EXPECT_GT(bed.Output("goal.target")[6], 0.0f);
  EXPECT_NEAR(bed.Output("goal.target")[6], -goal[6], 1e-6);
  bed.Step();
  EXPECT_EQ(bed.Output("goal.new_goal")[0], 1.0f);
  EXPECT_EQ(bed.Output("goal.best")[0], bed.Output("goal.rho")[0]);
  bed.Step();
  EXPECT_EQ(bed.Output("goal.new_goal")[0], 0.0f);
}

// At the TCP's own pose, held: strict success, entry and containment once a full window (1 s,
// 20 steps at 20 Hz) has passed, not before; the best error never rises once the first decision
// has drawn the goal (new_goal), which restarts it.
TEST_F(PoseCommandTest, SucceedsAfterAFullWindowWithinTolerance) {
  config.commands = {
      {"goal",
       "pose_command",
       R"({"frame": "arm.tcp", "strictM": 0.003, "strictDeg": 1.0, "goals": [)" +
           Goal(StartPose()) + "]}"}};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset(0);

  float best = bed.Output("goal.best")[0];
  for (int step = 1; step <= 25; ++step) {
    bed.Step();
    EXPECT_EQ(bed.Output("goal.new_goal")[0], step == 1 ? 1.0f : 0.0f) << step;
    if (step > 1) {
      EXPECT_LE(bed.Output("goal.best")[0], best) << step;
    }
    best = bed.Output("goal.best")[0];
    float const expected = step >= 20 ? 1.0f : 0.0f;
    EXPECT_EQ(bed.Output("goal.strict_success")[0], expected) << step;
    EXPECT_EQ(bed.Output("goal.contained")[0], expected) << step;
    EXPECT_EQ(bed.Output("goal.entered")[0], 1.0f) << step;
  }
  EXPECT_LT(bed.Output("goal.window_error")[0], 0.003f);
}

// A 0.2 s period (4 steps): the goal changes every 4 steps, from goals 10 cm apart, and each
// change restarts the tolerance state and the window.
TEST_F(PoseCommandTest, ANewGoalRestartsTheToleranceState) {
  std::vector<double> const start = StartPose();
  config.commands = {
      {"goal",
       "pose_command",
       R"({"frame": "arm.tcp", "periodS": [0.2, 0.2], "goals": [)" + Goal(start) + ", " +
           Goal(Offset(start, 0.1, 0.0)) + "]}"}};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset(2);

  int changes = 0;
  std::vector<float> target = bed.Output("goal.target");
  for (int step = 1; step <= 24; ++step) {
    bed.Step();
    std::vector<float> const now = bed.Output("goal.target");
    if (step % 4 == 0) {
      changes += now != target ? 1 : 0;
      EXPECT_EQ(bed.Output("goal.rho")[0], bed.Output("goal.best_before")[0]) << step;
      EXPECT_EQ(bed.Output("goal.strict_success")[0], 0.0f) << step;
    } else {
      EXPECT_EQ(now, target) << step;
    }
    EXPECT_EQ(bed.Output("goal.new_goal")[0], step % 4 == 1 ? 1.0f : 0.0f) << step;
    target = now;
  }
  EXPECT_GE(changes, 1) << "two goals over six draws";
}

// The goal 3 mm off along base x, and the goal turned 0.5° about base z: PolicyIK's goal
// observations, the keypoint offsets, the frame-axis position and rotation errors and the error
// history.
TEST_F(PoseCommandTest, ObservesTheGoalAsKeypointsAndFrameErrors) {
  std::vector<double> const start = StartPose();
  mochi::real const qx = static_cast<mochi::real>(start[3]);
  mochi::real const qy = static_cast<mochi::real>(start[4]);
  mochi::real const qz = static_cast<mochi::real>(start[5]);
  mochi::real const qw = static_cast<mochi::real>(start[6]);
  mochi::real const n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  mochi::Matrix3x3r const m = mochi::ToMatrix3x3(mochi::Quaternion(qx / n, qy / n, qz / n, qw / n));
  double const angle = 0.5 * kDegree;
  {
    config.commands = {
        {"goal",
         "pose_command",
         R"({"frame": "arm.tcp", "goals": [)" + Goal(Offset(start, 0.003, 0.0)) + "]}"}};
    ComponentTestBed bed{config, kinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset(0);
    std::vector<float> const keypoints = bed.Output("goal.keypoint_offsets");
    for (int i = 0; i < 3; ++i) {
      EXPECT_NEAR(keypoints[3 * i], 0.003, 1e-6) << i;
      EXPECT_NEAR(keypoints[3 * i + 1], 0.0, 1e-6) << i;
      EXPECT_NEAR(keypoints[3 * i + 2], 0.0, 1e-6) << i;
    }
    mochi::Real3 const expected =
        TransposedTimes(m, mochi::Real3{mochi::real(0.003), mochi::real(0), mochi::real(0)});
    std::vector<float> const inFrame = bed.Output("goal.position_error_in_frame");
    for (int i = 0; i < 3; ++i) {
      EXPECT_NEAR(inFrame[i], expected[i], 1e-6) << i;
    }
    EXPECT_EQ(
        bed.Output("goal.error_history"),
        (std::vector<float>{bed.Output("goal.rho")[0] / 20.0f, 0.0f}));
  }
  config.commands = {
      {"goal",
       "pose_command",
       R"({"frame": "arm.tcp", "goals": [)" + Goal(Offset(start, 0.0, angle)) + "]}"}};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset(0);
  // R* = Rz(angle) R, so the rotation of Rᵀ R* is angle about Rᵀ z.
  mochi::Real3 const axis =
      TransposedTimes(m, mochi::Real3{mochi::real(0), mochi::real(0), mochi::real(1)});
  std::vector<float> const rotvec = bed.Output("goal.rotation_error_in_frame");
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(rotvec[i], angle * axis[i], 1e-6) << i;
  }
  EXPECT_LT(std::abs(bed.Output("goal.position_error_in_frame")[0]), 1e-6f);
}

// With "order" "episode" and "firstColumn", episode e's first goal is row e mod rows, its pose from
// that column on.
TEST_F(PoseCommandTest, EpisodeOrderTakesTheEpisodesRow) {
  std::vector<double> const start = StartPose();
  PosePool pool;
  pool.columns = 9;
  for (double const dx : {0.01, 0.02, 0.03}) {
    std::vector<double> const goal = Offset(start, dx, 0.0);
    pool.values.push_back(-1.0f);
    pool.values.push_back(-1.0f);
    pool.values.insert(pool.values.end(), goal.begin(), goal.end());
  }
  std::filesystem::path const path = std::filesystem::temp_directory_path() /
      ("pose_pool_" + std::to_string(std::random_device{}()) + ".pose_pool");
  std::string error;
  ASSERT_FALSE(WritePosePool(path.string(), pool, error).empty()) << error;
  config.commands = {
      {"goal",
       "pose_command",
       R"({"frame": "arm.tcp", "pool": ")" + path.generic_string() +
           R"(", "firstColumn": 2, "order": "episode"})"}};
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();

  for (int episode : {0, 1, 2, 4}) {
    bed.Reset(episode);
    EXPECT_NEAR(bed.Output("goal.target")[0], pool.Row(episode % 3)[2], 1e-6) << episode;
  }
}

// A pool file gives the goals; its hash is checked, as is its width.
TEST_F(PoseCommandTest, ReadsGoalsFromAPoolFile) {
  std::vector<double> const start = StartPose();
  PosePool pool;
  pool.columns = 7;
  pool.values.assign(start.begin(), start.end());
  std::filesystem::path const path = std::filesystem::temp_directory_path() /
      ("pose_pool_" + std::to_string(std::random_device{}()) + ".pose_pool");
  std::string error;
  std::string const hash = WritePosePool(path.string(), pool, error);
  ASSERT_FALSE(hash.empty()) << error;
  auto const command = [&](std::string const& extra) {
    LabConfig c = config;
    c.commands = {
        {"goal",
         "pose_command",
         R"({"frame": "arm.tcp", "pool": ")" + path.generic_string() + "\"" + extra + "}"}};
    return c;
  };

  {
    ComponentTestBed bed{command(R"(, "poolFnv1a64": ")" + hash + "\""), kinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset(0);
    EXPECT_LT(bed.Output("goal.error")[0], 1e-6f);
  }
  {
    ComponentTestBed wrong{command(R"(, "poolFnv1a64": "0000000000000000")"), kinds};
    EXPECT_FALSE(wrong.Built());
    EXPECT_NE(wrong.BuildError().find("hashes to"), std::string::npos) << wrong.BuildError();
  }
  std::string loadError;
  EXPECT_EQ(LoadPosePool(path.string(), "", 6, loadError), nullptr);
  EXPECT_NE(loadError.find("7 columns"), std::string::npos) << loadError;
}

// goalBank names a bank of the robot's bank file (goalBanks), which gives the goals in place of the
// pool params; a bank together with a pool, or an unknown bank, refuses the lab.
TEST_F(PoseCommandTest, ReadsGoalsFromANamedGoalBank) {
  std::vector<double> const start = StartPose();
  PosePool pool;
  pool.columns = 7;
  pool.values.assign(start.begin(), start.end());
  std::filesystem::path const directory = std::filesystem::temp_directory_path() /
      ("goal_banks_" + std::to_string(std::random_device{}()));
  std::filesystem::create_directories(directory);
  std::string error;
  std::string const hash = WritePosePool((directory / "goals.pose_pool").string(), pool, error);
  ASSERT_FALSE(hash.empty()) << error;
  std::filesystem::path const banks = directory / "robot.goal_banks.json";
  std::ofstream{banks} << R"({"banks": {"near": {"goals": "goals.pose_pool", "goalsFnv1a64": ")"
                       << hash << R"(", "evalTasks": "goals.pose_pool", "evalTasksFnv1a64": ")"
                       << hash << R"("}}})";
  auto const command = [&](std::string const& params) {
    LabConfig c = config;
    c.commands = {
        {"goal",
         "pose_command",
         R"({"frame": "arm.tcp", "goalBanks": ")" + banks.generic_string() + "\", " + params +
             "}"}};
    return c;
  };

  {
    ComponentTestBed bed{command(R"("goalBank": "near")"), kinds};
    ASSERT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset(0);
    EXPECT_LT(bed.Output("goal.error")[0], 1e-6f);
  }
  {
    ComponentTestBed both{
        command(
            R"("goalBank": "near", "pool": ")" + (directory / "goals.pose_pool").generic_string() +
            "\""),
        kinds};
    EXPECT_FALSE(both.Built());
    EXPECT_NE(both.BuildError().find("replace"), std::string::npos) << both.BuildError();
  }
  {
    ComponentTestBed unknown{command(R"("goalBank": "far")"), kinds};
    EXPECT_FALSE(unknown.Built());
    EXPECT_NE(unknown.BuildError().find("no bank 'far'"), std::string::npos)
        << unknown.BuildError();
  }
}

} // namespace
