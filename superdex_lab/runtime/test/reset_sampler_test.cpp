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

#include <superdex_lab/reset_sampler.h>

#include <superdex_lab/math/pose.h>

#include <superdex_robotics/domain_randomization/derive.h>

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

using namespace superdex::lab;

namespace {

std::unordered_map<std::string, PoseClass> BlockClasses() {
  PoseClass block;
  block.posX = {-0.1, 0.1};
  block.posY = {-0.15, 0.15};
  block.yaw = {-0.785398, 0.785398};
  return {{"block_lift", block}};
}

std::vector<double> Values(superdex::robotics::DREpisodeEntry const& entry) {
  return {entry.value.begin(), entry.value.end()};
}

TEST(ResetSamplerTest, KeysAndEpisodeSeedsFollowTheDrContract) {
  mochi::DynamicArray<superdex::robotics::DREpisodeEntry> values;
  std::string error;
  std::vector<PoseDraw> const draws{{"block", "block_lift"}};
  ASSERT_TRUE(SampleResetValues(1, draws, BlockClasses(), values, error));
  ASSERT_EQ(values.size(), 1u);
  EXPECT_STREQ(values[0].key.c_str(), "dr/spawn/block/block_lift/pose");
  EXPECT_EQ(EpisodeSeed(7, 3), superdex::robotics::Derive(7, "episode", 3));
}

TEST(ResetSamplerTest, OffsetsStayInTheirRangesAndRepeat) {
  std::vector<PoseDraw> const draws{{"block", "block_lift"}};
  for (int64_t episode = 0; episode < 200; ++episode) {
    mochi::DynamicArray<superdex::robotics::DREpisodeEntry> values;
    mochi::DynamicArray<superdex::robotics::DREpisodeEntry> again;
    std::string error;
    ASSERT_TRUE(SampleResetValues(EpisodeSeed(5, episode), draws, BlockClasses(), values, error));
    ASSERT_TRUE(SampleResetValues(EpisodeSeed(5, episode), draws, BlockClasses(), again, error));

    ASSERT_EQ(values.size(), 1u);
    EXPECT_EQ(values[0].key, "dr/spawn/block/block_lift/pose");
    EXPECT_FALSE(values[0].scalar);
    std::vector<double> const v = Values(values[0]);
    ASSERT_EQ(v.size(), 7u);
    EXPECT_EQ(v, Values(again[0]));
    EXPECT_GE(v[0], -0.1);
    EXPECT_LT(v[0], 0.1);
    EXPECT_GE(v[1], -0.15);
    EXPECT_LT(v[1], 0.15);
    EXPECT_EQ(v[2], 0.0);
    // A yaw-only offset: rotation about +Z by at most 45 degrees.
    EXPECT_EQ(v[3], 0.0);
    EXPECT_EQ(v[4], 0.0);
    EXPECT_NEAR(2.0 * std::atan2(v[5], v[6]), 0.0, 0.785399);
  }
}

TEST(ResetSamplerTest, AnObjectsOffsetsDoNotDependOnOtherObjects) {
  std::unordered_map<std::string, PoseClass> classes = BlockClasses();
  classes["cup"] = classes["block_lift"];
  std::vector<PoseDraw> const alone{{"block", "block_lift"}};
  std::vector<PoseDraw> const both{{"cup", "cup"}, {"block", "block_lift"}};
  mochi::DynamicArray<superdex::robotics::DREpisodeEntry> a;
  mochi::DynamicArray<superdex::robotics::DREpisodeEntry> b;
  std::string error;

  ASSERT_TRUE(SampleResetValues(EpisodeSeed(1, 9), alone, classes, a, error));
  ASSERT_TRUE(SampleResetValues(EpisodeSeed(1, 9), both, classes, b, error));

  ASSERT_EQ(b.size(), 2u);
  EXPECT_EQ(b[1].key, a[0].key);
  EXPECT_EQ(Values(b[1]), Values(a[0]));
  EXPECT_NE(Values(b[0]), Values(a[0]));
}

// Roll about +X, then pitch about +Y, then yaw about +Z, all in the parent's frame.
TEST(ResetSamplerTest, RotationsAreExtrinsicXyz) {
  PoseClass fixed;
  fixed.roll = {0.3, 0.3};
  fixed.pitch = {-0.2, -0.2};
  fixed.yaw = {1.1, 1.1};
  std::vector<PoseDraw> const draws{{"screw", "tilted"}};
  mochi::DynamicArray<superdex::robotics::DREpisodeEntry> values;
  std::string error;

  ASSERT_TRUE(SampleResetValues(0, draws, {{"tilted", fixed}}, values, error));

  mochi::Quaternion const expected =
      mochi::Quaternion::FromRotationVector(mochi::Real3{0.0_r, 0.0_r, 1.1_r}) *
      (mochi::Quaternion::FromRotationVector(mochi::Real3{0.0_r, -0.2_r, 0.0_r}) *
       mochi::Quaternion::FromRotationVector(mochi::Real3{0.3_r, 0.0_r, 0.0_r}));
  std::vector<double> const v = Values(values[0]);
  EXPECT_NEAR(v[3], expected.data[0], 1e-6);
  EXPECT_NEAR(v[4], expected.data[1], 1e-6);
  EXPECT_NEAR(v[5], expected.data[2], 1e-6);
  EXPECT_NEAR(v[6], expected.data[3], 1e-6);
}

// Uniform over SO(3): unit quaternions whose rotation matrices average to zero, the same per seed,
// with the translation axes still drawn.
TEST(ResetSamplerTest, UniformRotationsCoverSo3AndRepeat) {
  PoseClass spin;
  spin.posZ = {-0.01, 0.01};
  spin.uniformRotation = true;
  std::unordered_map<std::string, PoseClass> const classes{{"spin", spin}};
  std::vector<PoseDraw> const draws{{"cube", "spin"}};
  constexpr int kEpisodes = 4000;
  mochi::Matrix3x3r mean{};
  for (int64_t episode = 0; episode < kEpisodes; ++episode) {
    mochi::DynamicArray<superdex::robotics::DREpisodeEntry> values;
    mochi::DynamicArray<superdex::robotics::DREpisodeEntry> again;
    std::string error;
    ASSERT_TRUE(SampleResetValues(EpisodeSeed(3, episode), draws, classes, values, error));
    ASSERT_TRUE(SampleResetValues(EpisodeSeed(3, episode), draws, classes, again, error));

    std::vector<double> const v = Values(values[0]);
    ASSERT_EQ(v, Values(again[0]));
    EXPECT_EQ(v[0], 0.0);
    EXPECT_EQ(v[1], 0.0);
    EXPECT_NEAR(v[2], 0.0, 0.01);
    EXPECT_NEAR(v[3] * v[3] + v[4] * v[4] + v[5] * v[5] + v[6] * v[6], 1.0, 1e-5);
    mochi::Matrix3x3r const r = mochi::ToMatrix3x3(
        mochi::Quaternion(
            static_cast<mochi::real>(v[3]),
            static_cast<mochi::real>(v[4]),
            static_cast<mochi::real>(v[5]),
            static_cast<mochi::real>(v[6])));
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        mean[row][col] += r[row][col] / kEpisodes;
      }
    }
  }
  // Each entry of a uniform rotation has mean 0 and variance 1/3: 5 standard errors is 0.046.
  for (mochi::Real3 const& row : mean) {
    for (mochi::real const m : row) {
      EXPECT_LT(std::abs(m), 0.046);
    }
  }
}

TEST(ResetSamplerTest, AnUndefinedClassIsAnError) {
  std::vector<PoseDraw> const draws{{"block", "missing"}};
  mochi::DynamicArray<superdex::robotics::DREpisodeEntry> values;
  std::string error;

  EXPECT_FALSE(SampleResetValues(0, draws, BlockClasses(), values, error));
  EXPECT_NE(error.find("missing"), std::string::npos);
}

} // namespace
