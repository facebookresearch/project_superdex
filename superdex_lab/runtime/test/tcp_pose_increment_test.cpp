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

#include "actions/action_slice.h"
#include "actions/pose_input.h"

#include <superdex_lab/math/pose.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>
#include <vector>

using namespace superdex::lab;

namespace {

mochi::Real3 const kRoomy{1.0_r, 1.0_r, 1.0_r};
constexpr mochi::real kAnyTilt = 3.0;

/* An arm's pose input that starts at `start`, driven by an anchored pose-delta slice. */
struct Arm {
  std::vector<mochi::real> held;
  mochi::TransformRT start;

  explicit Arm(mochi::TransformRT const& pose) : held(7) {
    WritePoseInput(pose, {held.data(), held.size()});
  }

  void Reset() {
    start = ActionSlice::Anchor({held.data(), held.size()});
  }
  void Apply(ActionSlice const& slice, std::vector<float> const& action) {
    slice.ApplyAnchored({action.data(), action.size()}, start, held);
  }
  mochi::TransformRT Target() const {
    return PoseFromInput({held.data(), held.size()});
  }
};

/* The lab's tcp_pose_increment slice: 1 cm and 0.05 rad per unit action, clipped to [-1, 1]. */
ActionSlice Term(
    mochi::Quaternion const& inputFromFrame = {},
    mochi::Real3 const& workspace = kRoomy,
    mochi::real maxTilt = kAnyTilt) {
  ActionSlice::Params p;
  p.pose = true;
  p.inputWidth = 7;
  p.from = ActionSlice::From::Target;
  p.scale = {0.01, 0.01, 0.01, 0.05, 0.05, 0.05};
  p.clip = 1.0;
  p.anchored = true;
  p.inputFromFrame = inputFromFrame;
  p.workspace = workspace;
  p.maxTilt = maxTilt;
  return ActionSlice{p};
}

mochi::Quaternion AboutZ(mochi::real angle) {
  return mochi::Quaternion::FromRotationVector(mochi::Real3{0_r, 0_r, angle});
}

mochi::Quaternion AboutVector(mochi::real x, mochi::real y, mochi::real z) {
  return mochi::Quaternion::FromRotationVector(mochi::Real3{x, y, z});
}

void ExpectNear(mochi::Real3 const& a, std::array<double, 3> const& b, double tolerance = 1e-6) {
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(a[i], b[i], tolerance) << i;
  }
}

/* Expects rotations `a` and `b` equal up to sign. */
void ExpectSameRotation(mochi::Quaternion const& a, mochi::Quaternion const& b) {
  mochi::real dot = 0;
  for (int i = 0; i < 4; ++i) {
    dot += a.data[i] * b.data[i];
  }
  EXPECT_NEAR(std::abs(dot), 1.0, 1e-6);
}

constexpr std::array<double, 3> kStartTranslation{0.5, -0.1, 0.3};
mochi::TransformRT const kStart{AboutZ(0.4_r), mochi::Real3{0.5_r, -0.1_r, 0.3_r}};

} // namespace

TEST(AnchoredPoseDeltaTest, AZeroActionHoldsTheTarget) {
  ActionSlice const term = Term();
  Arm arm{kStart};
  arm.Reset();

  for (int k = 0; k < 5; ++k) {
    arm.Apply(term, std::vector<float>(6, 0.0f));
  }

  ExpectNear(arm.Target().GetTranslation(), kStartTranslation);
  ExpectSameRotation(arm.Target().GetRotation(), kStart.GetRotation());
}

// Each step adds the scaled translation and pre-multiplies the scaled rotation vector, along the
// base's axes; actions clip to [-1, 1] before scaling.
TEST(AnchoredPoseDeltaTest, ActionsAccumulateOnTheTarget) {
  ActionSlice const term = Term();
  Arm arm{kStart};
  arm.Reset();

  arm.Apply(term, {1.0f, -0.5f, 3.0f, 0.0f, 0.0f, 1.0f});
  arm.Apply(term, {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f});

  ExpectNear(arm.Target().GetTranslation(), {0.52, -0.105, 0.31});
  ExpectSameRotation(arm.Target().GetRotation(), AboutZ(0.4 + 0.1));
}

// The rotation pre-multiplies: about the base's x, not the target's own x.
TEST(AnchoredPoseDeltaTest, TheRotationTurnsAboutTheFramesAxes) {
  ActionSlice const term = Term();
  Arm arm{kStart};
  arm.Reset();

  arm.Apply(term, {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f});

  ExpectSameRotation(
      arm.Target().GetRotation(), AboutVector(0.05_r, 0_r, 0_r) * kStart.GetRotation());
}

// With the world's axes (the base turned 90 degrees about z in the world: inputFromFrame its
// inverse), a step along the world's x is one along the base's -y, and a turn about the world's x
// one about the base's -y.
TEST(AnchoredPoseDeltaTest, TheWorldFrameMovesAlongTheWorldsAxes) {
  ActionSlice const term = Term(AboutZ(-std::numbers::pi / 2));
  Arm arm{kStart};
  arm.Reset();

  arm.Apply(term, {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f});

  ExpectNear(arm.Target().GetTranslation(), {0.5, -0.11, 0.3});
  ExpectSameRotation(
      arm.Target().GetRotation(), AboutVector(0_r, -0.05_r, 0_r) * kStart.GetRotation());
}

// The target stays within the box around its episode-start position, along the frame's axes: in
// the world's, the box's x is the base's y.
TEST(AnchoredPoseDeltaTest, TheTargetStaysInTheWorkspaceBox) {
  ActionSlice const term = Term(AboutZ(-std::numbers::pi / 2), {0.03_r, 0.05_r, 0.05_r});
  Arm arm{kStart};
  arm.Reset();

  for (int k = 0; k < 10; ++k) {
    arm.Apply(term, {1.0f, 1.0f, -1.0f, 0.0f, 0.0f, 0.0f});
  }

  ExpectNear(arm.Target().GetTranslation(), {0.5 + 0.05, -0.1 - 0.03, 0.3 - 0.05});
  arm.Apply(term, {-1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
  ExpectNear(arm.Target().GetTranslation(), {0.5 + 0.05, -0.1 - 0.02, 0.3 - 0.05});
}

// A turn past `maxTilt` from the start rotation is scaled back to it, about the same axis; the
// position is unchanged.
TEST(AnchoredPoseDeltaTest, TheTiltStopsAtMaxTilt) {
  ActionSlice const term = Term({}, kRoomy, 0.2_r);
  Arm arm{kStart};
  arm.Reset();

  for (int k = 0; k < 10; ++k) {
    arm.Apply(term, {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
  }

  mochi::Real3 const tilt =
      (kStart.GetRotation().GetConjugate() * arm.Target().GetRotation()).ToRotationVector();
  EXPECT_NEAR(std::hypot(tilt[0], tilt[1], tilt[2]), 0.2, 1e-5);
  ExpectNear(arm.Target().GetTranslation(), kStartTranslation);
}

// Reset anchors the box and the tilt at the input's pose then.
TEST(AnchoredPoseDeltaTest, ResetMovesTheAnchor) {
  ActionSlice const term = Term({}, {0.02_r, 0.02_r, 0.02_r});
  Arm arm{kStart};
  arm.Reset();
  for (int k = 0; k < 5; ++k) {
    arm.Apply(term, {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
  }
  ASSERT_NEAR(arm.Target().GetTranslation()[0], 0.52, 1e-6);

  arm.Reset();
  for (int k = 0; k < 5; ++k) {
    arm.Apply(term, {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
  }

  EXPECT_NEAR(arm.Target().GetTranslation()[0], 0.54, 1e-6);
}
