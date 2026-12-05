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

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace superdex::lab;

namespace {

constexpr double kGridS = 0.01;
constexpr int kSamples = 100;
/// The last finite sample: every later one is NaN, a future the observations must not read.
constexpr int kLastKnown = 40;

/* One segment of 18-column samples moving along x and turning about z, NaN after kLastKnown. */
std::string WritePools(std::string& samplesHash, std::string& segmentsHash) {
  PosePool samples;
  samples.columns = 18;
  float const nan = std::numeric_limits<float>::quiet_NaN();
  for (int k = 0; k < kSamples; ++k) {
    double const t = k * kGridS;
    double const half = 0.25 * t;
    std::vector<float> row{static_cast<float>(t)};
    for (double const lead : {0.002, 0.0}) {
      // The recorded target leads the filtered one by `lead` metres.
      for (double const v :
           {0.4 + 0.1 * t + lead, 0.0, 0.4, 0.0, 0.0, std::sin(half), std::cos(half)}) {
        row.push_back(k <= kLastKnown ? static_cast<float>(v) : nan);
      }
    }
    row.insert(row.end(), {0.0f, 0.2f, 0.1f});
    samples.values.insert(samples.values.end(), row.begin(), row.end());
  }
  PosePool segments;
  segments.columns = 18;
  segments.values.assign(18, 0.0f);
  segments.values[1] = kSamples;
  // Forward slashes: the stem goes into JSON strings, where Windows backslashes are escapes.
  std::string const stem = (std::filesystem::temp_directory_path() /
                            ("pose_trajectory_" + std::to_string(std::random_device{}())))
                               .generic_string();
  std::string error;
  samplesHash = WritePosePool(stem + "_samples.pose_pool", samples, error);
  segmentsHash = WritePosePool(stem + "_segments.pose_pool", segments, error);
  EXPECT_FALSE(samplesHash.empty() || segmentsHash.empty()) << error;
  return stem;
}

/* Whether every value of `values` is finite. */
bool Finite(std::vector<float> const& values) {
  for (float const v : values) {
    if (!std::isfinite(v)) {
      return false;
    }
  }
  return true;
}

// With "causal", every output a policy observes stays finite while the samples after the step's
// time are NaN; without it, the central-difference twist reads the next sample.
TEST(PoseTrajectoryTest, CausalObservationsReadNoFutureSample) {
  std::string samplesHash;
  std::string segmentsHash;
  std::string const stem = WritePools(samplesHash, segmentsHash);
  LabKinds kinds;
  RegisterPoseKinds(kinds);
  auto const run = [&](bool causal) {
    LabConfig config = test::LiftLab();
    config.maxSteps = 60;
    config.commands = {
        {"traj",
         "pose_trajectory",
         R"({"frame": "arm.tcp", "samples": ")" + stem +
             R"(_samples.pose_pool", "samplesFnv1a64": ")" + samplesHash + R"(", "segments": ")" +
             stem + R"(_segments.pose_pool", "segmentsFnv1a64": ")" + segmentsHash +
             R"(", "order": "episode", "causal": )" + (causal ? "true" : "false") + "}"}};
    ComponentTestBed bed{config, kinds};
    EXPECT_TRUE(bed.Built()) << bed.BuildError();
    bed.Reset(0);
    // At each step up to the last known sample's time: whether the observed outputs are finite.
    std::vector<bool> finite;
    while (bed.Output("traj.time")[0] <= kLastKnown * kGridS + 1e-6) {
      bool ok = true;
      for (char const* const name :
           {"traj.target",
            "traj.tracking",
            "traj.tracking_history",
            "traj.twist",
            "traj.target_accel",
            "traj.command",
            "traj.command_twist",
            "traj.command_history",
            "traj.preview",
            "traj.singular"}) {
        ok = ok && Finite(bed.Output(name));
      }
      finite.push_back(ok);
      bed.Step();
    }
    return finite;
  };

  std::vector<bool> const causal = run(true);
  ASSERT_GT(causal.size(), 2u);
  EXPECT_EQ(causal, std::vector<bool>(causal.size(), true));
  std::vector<bool> const oracle = run(false);
  ASSERT_FALSE(oracle.empty());
  EXPECT_FALSE(oracle.back());
}

// Segments with a mid-motion start (44 columns) output it as "reset_seed" from each reset.
TEST(PoseTrajectoryTest, SeededSegmentsOutputTheirResetSeed) {
  std::string samplesHash;
  std::string segmentsHash;
  std::string const stem = WritePools(samplesHash, segmentsHash);
  PosePool segments;
  segments.columns = 44;
  segments.values.assign(44, 0.0f);
  segments.values[1] = kSamples;
  std::vector<float> seed(26);
  for (std::size_t i = 0; i < seed.size(); ++i) {
    seed[i] = 0.01f * static_cast<float>(i + 1);
  }
  std::copy(seed.begin(), seed.end(), segments.values.begin() + 18);
  std::string error;
  std::string const seededHash = WritePosePool(stem + "_seeded.pose_pool", segments, error);
  ASSERT_FALSE(seededHash.empty()) << error;
  LabConfig config = test::LiftLab();
  config.commands = {
      {"traj",
       "pose_trajectory",
       R"({"frame": "arm.tcp", "samples": ")" + stem +
           R"(_samples.pose_pool", "samplesFnv1a64": ")" + samplesHash + R"(", "segments": ")" +
           stem + R"(_seeded.pose_pool", "segmentsFnv1a64": ")" + seededHash + R"("})"}};
  LabKinds kinds;
  RegisterPoseKinds(kinds);
  ComponentTestBed bed{config, kinds};
  ASSERT_TRUE(bed.Built()) << bed.BuildError();
  bed.Reset(0);
  EXPECT_EQ(bed.Output("traj.reset_seed"), seed);
}

} // namespace
