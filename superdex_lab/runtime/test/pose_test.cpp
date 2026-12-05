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

#include <superdex_lab/math/pose.h>

#include "pose_features.h"

#include <gtest/gtest.h>

#include <numbers>
#include <vector>

using namespace superdex::lab;

namespace {

// A base turned 90 degrees about z sees a link one meter along world x at y = -1 in its frame,
// turned -90 degrees.
TEST(PoseTest, RelativePoseIsTheLinkInTheBaseFrame) {
  mochi::TransformRT const base{mochi::Quaternion::FromRotationVector(
      mochi::Real3{0.0_r, 0.0_r, std::numbers::pi_v<mochi::real> / 2})};
  mochi::TransformRT const link{mochi::Real3{1.0_r, 0.0_r, 0.0_r}};

  mochi::TransformRT const relative = RelativePose(base, link);

  EXPECT_NEAR(relative.GetTranslation()[0], 0.0, 1e-6);
  EXPECT_NEAR(relative.GetTranslation()[1], -1.0, 1e-6);
  EXPECT_NEAR(relative.GetRotation().ToRotationVector()[2], -std::numbers::pi / 2, 1e-6);
}

// The relative pose is Mochi's own composition, in its real type, with one quaternion sign.
TEST(PoseTest, RelativePoseIsMochisComposition) {
  mochi::TransformRT const base{
      mochi::Quaternion::FromRotationVector(mochi::Real3{0.3_r, -0.1_r, 2.9_r}),
      mochi::Real3{0.1_r, -0.2_r, 0.3_r}};
  mochi::TransformRT const link{
      mochi::Quaternion::FromRotationVector(mochi::Real3{-0.2_r, 0.4_r, -2.8_r}),
      mochi::Real3{0.4_r, 0.5_r, -0.6_r}};

  mochi::TransformRT const relative = RelativePose(base, link);
  mochi::TransformRT const composed = mochi::Invert(base) * link;

  mochi::Quaternion const q = composed.GetRotation();
  EXPECT_EQ(relative.GetTranslation(), composed.GetTranslation());
  EXPECT_EQ(relative.GetRotation(), q.data[3] < 0 ? -q : q);
  EXPECT_GE(relative.GetRotation().data[3], 0);
}

TEST(PoseTest, WritesTranslationAndQuaternionInXyzwOrder) {
  mochi::TransformRT const pose{
      mochi::Quaternion(0.0_r, 0.0_r, 0.6_r, 0.8_r), mochi::Real3{1.0_r, 2.0_r, 3.0_r}};
  std::vector<float> translation(PoseFeatureWidth(PoseFeature::Translation));
  std::vector<float> quaternion(PoseFeatureWidth(PoseFeature::Quaternion));

  WritePoseFeature(pose, PoseFeature::Translation, translation);
  WritePoseFeature(pose, PoseFeature::Quaternion, quaternion);

  EXPECT_EQ(translation, (std::vector<float>{1.0f, 2.0f, 3.0f}));
  EXPECT_EQ(quaternion, (std::vector<float>{0.0f, 0.0f, 0.6f, 0.8f}));
}

// A rod, light about its shaft (its z axis), lying with the shaft along world x.
BodyMotion LyingRod(mochi::Real3 const& angular) {
  return {
      .mass = 0.2_r,
      .inertiaLocal = mochi::Real6{0.5_r, 0.0_r, 0.0_r, 0.5_r, 0.0_r, 0.1_r},
      .rotation = mochi::Quaternion::FromRotationVector(
          mochi::Real3{0.0_r, std::numbers::pi_v<mochi::real> / 2, 0.0_r}),
      .linear = {},
      .angular = angular};
}

mochi::Real3 const kShaft{1.0_r, 0.0_r, 0.0_r};

TEST(KineticEnergyTest, TranslationIsHalfTheMassTimesTheSpeedSquared) {
  BodyMotion body = LyingRod({});
  body.linear = mochi::Real3{3.0_r, 0.0_r, 4.0_r};

  KineticEnergy const energy = KineticEnergyOf({&body, 1}, kShaft);

  EXPECT_NEAR(energy.translation, 0.5 * 0.2 * 25.0, 1e-6);
  EXPECT_EQ(energy.spin, 0.0);
  EXPECT_EQ(energy.wobble, 0.0);
}

// Turning about the shaft is spin (½ 0.1 2²); tumbling about world y, the rod's own y axis, is
// wobble (½ 0.5 3²); both at once split into the two.
TEST(KineticEnergyTest, SpinIsTheTurnAboutTheAxisAndWobbleTheRest) {
  BodyMotion const turning = LyingRod({2.0_r, 0.0_r, 0.0_r});
  BodyMotion const tumbling = LyingRod({0.0_r, 3.0_r, 0.0_r});
  BodyMotion const both = LyingRod({2.0_r, 3.0_r, 0.0_r});

  KineticEnergy const turn = KineticEnergyOf({&turning, 1}, kShaft);
  KineticEnergy const tumble = KineticEnergyOf({&tumbling, 1}, kShaft);
  KineticEnergy const mixed = KineticEnergyOf({&both, 1}, kShaft);

  EXPECT_NEAR(turn.spin, 0.2, 1e-6);
  EXPECT_NEAR(turn.wobble, 0.0, 1e-6);
  EXPECT_NEAR(tumble.spin, 0.0, 1e-6);
  EXPECT_NEAR(tumble.wobble, 2.25, 1e-5);
  EXPECT_NEAR(mixed.spin, 0.2, 1e-6);
  EXPECT_NEAR(mixed.wobble, 2.25, 1e-5);
}

TEST(KineticEnergyTest, BodiesAddUp) {
  std::vector<BodyMotion> bodies{LyingRod({2.0_r, 0.0_r, 0.0_r}), LyingRod({0.0_r, 3.0_r, 0.0_r})};
  bodies[1].linear = mochi::Real3{1.0_r, 0.0_r, 0.0_r};

  KineticEnergy const energy = KineticEnergyOf({bodies.data(), bodies.size()}, kShaft);

  EXPECT_NEAR(energy.translation, 0.1, 1e-6);
  EXPECT_NEAR(energy.spin, 0.2, 1e-6);
  EXPECT_NEAR(energy.wobble, 2.25, 1e-5);
}

} // namespace
