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

#include "action_manager.h"
#include "actions/action_slice.h"
#include "actions/pose_input.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

using namespace superdex::lab;
using mochi::Quaternion;
using mochi::real;
using mochi::Real3;

namespace {

/* A two-joint input. */
ActionSlice::Params Joints(ActionSlice::From from = ActionSlice::From::Nothing) {
  ActionSlice::Params p;
  p.inputWidth = 2;
  p.from = from;
  p.scale = {1.0, 1.0};
  p.offset = {0.5, -0.5};
  return p;
}

/* A pose input, as a delta from `from` or absolute. */
ActionSlice::Params Pose(ActionSlice::From from) {
  ActionSlice::Params p;
  p.pose = true;
  p.inputWidth = 7;
  p.from = from;
  p.scale.assign(from == ActionSlice::From::Nothing ? 7 : 6, 1.0);
  return p;
}

std::vector<real> PoseInput(Real3 const& t, Quaternion const& q = {}) {
  std::vector<real> input(7);
  WritePoseInput(mochi::TransformRT{q, t}, {input.data(), input.size()});
  return input;
}

int Apply(
    ActionSlice const& slice,
    std::vector<float> const& action,
    std::vector<real>& held,
    std::vector<real> const& current = {},
    int step = 0) {
  return slice.Apply({action.data(), action.size()}, step, {current.data(), current.size()}, held);
}

/* Calls a shaped slice's ApplyShaped at the episode's first decision. */
void ApplyShaped(
    ActionSlice const& slice,
    std::vector<float> const& action,
    std::vector<real>& held,
    std::vector<real> const& current,
    std::vector<real> const& normals = {}) {
  ASSERT_TRUE(slice.Shaped());
  slice.ApplyShaped(
      {action.data(), action.size()},
      0,
      {current.data(), current.size()},
      held,
      {normals.data(), normals.size()});
}

/* The rotation of a pose input, as a rotation vector. */
Real3 RotationVectorOf(std::vector<real> const& input) {
  return PoseFromInput({input.data(), input.size()}).GetRotation().ToRotationVector();
}

TEST(ActionSliceTest, WidthFollowsTheInput) {
  EXPECT_EQ(ActionSlice{Joints()}.Width(), 2);
  EXPECT_EQ(ActionSlice{Pose(ActionSlice::From::Measured)}.Width(), 6);
  EXPECT_EQ(ActionSlice{Pose(ActionSlice::From::Target)}.Width(), 6);
  EXPECT_EQ(ActionSlice{Pose(ActionSlice::From::Nothing)}.Width(), 7);
}

TEST(ActionSliceTest, AbsoluteJointsAreTheOffsetPlusTheScaledAction) {
  ActionSlice::Params p = Joints();
  p.scale = {2.0, 0.5};
  ActionSlice const slice{p};
  std::vector<real> held{0, 0};

  Apply(slice, {0.25f, 1.0f}, held);

  EXPECT_EQ(held, (std::vector<real>{0.5 + 0.5, -0.5 + 0.5}));
}

TEST(ActionSliceTest, JointsAreClippedClampedAndSmoothed) {
  ActionSlice::Params p = Joints();
  p.clip = 1.0;
  p.lower = {0.0, -1.0};
  p.upper = {1.2, 1.0};
  p.ema = 0.5;
  ActionSlice const slice{p};
  std::vector<real> held{0.2, 0.0};

  // The first value is clipped to 1, then clamped to 1.2; the second is within its bounds.
  Apply(slice, {5.0f, 0.25f}, held);

  EXPECT_FLOAT_EQ(held[0], 0.5 * 1.2 + 0.5 * 0.2);
  EXPECT_FLOAT_EQ(held[1], 0.5 * -0.25);
}

TEST(ActionSliceTest, ClipEachClipsEachValueToItsOwnBound) {
  ActionSlice::Params p = Joints();
  p.scale = {2.0, 2.0};
  p.clipEach = {0.25, 1.0};
  ActionSlice const slice{p};
  std::vector<real> held{0, 0};

  Apply(slice, {-3.0f, 0.75f}, held);

  EXPECT_EQ(held, (std::vector<real>{0.5 - 2.0 * 0.25, -0.5 + 2.0 * 0.75}));
}

// A translationOnly pose delta's clipEach bounds its 3 values; the rotation stays.
TEST(ActionSliceTest, ClipEachBoundsATranslationOnlyDelta) {
  ActionSlice::Params p = Pose(ActionSlice::From::Target);
  p.translationOnly = true;
  p.scale = {1.0, 1.0, 1.0};
  p.clipEach = {0.01, 0.02, 0.03};
  ActionSlice const slice{p};
  std::vector<real> held = PoseInput(Real3{});

  Apply(slice, {1.0f, -1.0f, 0.025f}, held, PoseInput(Real3{}));

  std::vector<real> const expected = PoseInput(Real3{0.01f, -0.02f, 0.025f});
  for (int i = 0; i < 7; ++i) {
    EXPECT_NEAR(held[i], expected[i], 1e-6) << i;
  }
}

// An absolute slice's offset output is read at each decision in place of its offset.
TEST(ActionSliceTest, AnOffsetOutputIsReadAtEachDecision) {
  std::vector<float> reference{1.0f, 2.0f};
  ActionSlice::Params p = Joints();
  p.scale = {0.5, 0.5};
  p.offsetOutput = [&reference] {
    return mochi::Span<float const>{reference.data(), reference.size()};
  };
  ActionSlice const slice{p};
  std::vector<real> held{0, 0};

  Apply(slice, {1.0f, -1.0f}, held);
  EXPECT_EQ(held, (std::vector<real>{1.0 + 0.5, 2.0 - 0.5}));

  reference = {-1.0f, 0.25f};
  Apply(slice, {0.0f, 0.0f}, held);
  EXPECT_EQ(held, (std::vector<real>{-1.0, 0.25}));
}

TEST(ActionSliceTest, WarmupHoldsTheFirstDecisions) {
  ActionSlice::Params p = Joints();
  p.warmupSteps = 2;
  ActionSlice const slice{p};
  std::vector<real> held{0.1, 0.2};

  Apply(slice, {1.0f, 1.0f}, held, {}, 1);
  EXPECT_EQ(held, (std::vector<real>{0.1, 0.2}));

  Apply(slice, {1.0f, 1.0f}, held, {}, 2);
  EXPECT_EQ(held, (std::vector<real>{1.5, 0.5}));
}

TEST(ActionSliceTest, JointDeltasAddToTheTargetOrTheMeasuredJoints) {
  std::vector<real> fromTarget{0.1, 0.2};
  std::vector<real> fromMeasured{0.1, 0.2};
  std::vector<real> const measured{1.0, 2.0};

  Apply(ActionSlice{Joints(ActionSlice::From::Target)}, {0.5f, -0.5f}, fromTarget, measured);
  Apply(ActionSlice{Joints(ActionSlice::From::Measured)}, {0.5f, -0.5f}, fromMeasured, measured);

  EXPECT_EQ(fromTarget, (std::vector<real>{0.1f + 0.5f, 0.2f - 0.5f}));
  EXPECT_EQ(fromMeasured, (std::vector<real>{1.5, 1.5}));
}

// With maxLead, increments past the current joint plus the lead stop there, with or without a
// gain, before the limits; the target follows the joint once it moves.
TEST(ActionSliceTest, JointIncrementsStayWithinMaxLeadOfTheCurrentJoints) {
  for (bool const gained : {false, true}) {
    ActionSlice::Params p = Joints(ActionSlice::From::Target);
    p.maxLead = {0.1, 0.1};
    p.lower = {-1.0, -1.0};
    p.upper = {1.0, 0.0};
    if (gained) {
      p.gain = [] { return 1.0; };
    }
    ActionSlice const slice{p};
    ASSERT_TRUE(slice.ReadsCurrent());
    std::vector<real> held{0.0, 0.0};
    std::vector<real> current{0.2, -0.5};

    Apply(slice, {0.25f, 0.0f}, held, current);
    EXPECT_NEAR(held[0], 0.25, 1e-6) << gained;
    EXPECT_NEAR(held[1], -0.4, 1e-6) << gained;
    Apply(slice, {0.25f, -0.05f}, held, current);
    EXPECT_NEAR(held[0], 0.3, 1e-6) << gained;
    EXPECT_NEAR(held[1], -0.45, 1e-6) << gained;

    current = {0.6, 0.5};
    Apply(slice, {0.0f, 0.5f}, held, current);
    EXPECT_NEAR(held[0], 0.5, 1e-6) << gained;
    EXPECT_NEAR(held[1], 0.0, 1e-6) << "the limit after the lead, " << gained;
  }
}

// Apply counts the values its maxLead band or limits moved, also through the square action map.
TEST(ActionSliceTest, JointIncrementsCountTheValuesTheirBoundsMoved) {
  ActionSlice::Params p = Joints(ActionSlice::From::Target);
  p.lower = {-1.0, -1.0};
  p.upper = {1.0, 1.0};
  ActionSlice const limits{p};
  p.square = true;
  ActionSlice const squared{p};
  p.square = false;
  p.maxLead = {0.1, 0.1};
  ActionSlice const lead{p};
  std::vector<real> const current{0.0, 0.0};
  std::vector<real> held{0.0, 0.0};

  EXPECT_EQ(Apply(lead, {0.05f, 0.0f}, held, current), 0);
  EXPECT_EQ(Apply(lead, {0.5f, -0.5f}, held, current), 2);
  held = {0.9, 0.0};
  EXPECT_EQ(Apply(limits, {0.5f, 0.5f}, held, current), 1);
  held = {0.9, 0.0};
  EXPECT_EQ(Apply(squared, {0.5f, 0.5f}, held, current), 1);
}

TEST(ActionSliceTest, AClosureStaysWithinZeroAndOne) {
  ActionSlice::Params p;
  p.inputWidth = 1;
  p.from = ActionSlice::From::Target;
  p.scale = {1.0};
  p.lower = {0.0};
  p.upper = {1.0};
  ActionSlice const slice{p};
  std::vector<real> held{0.75};

  Apply(slice, {0.5f}, held);
  EXPECT_EQ(held, std::vector<real>{1.0});

  Apply(slice, {-3.0f}, held);
  EXPECT_EQ(held, std::vector<real>{0.0});
}

// A signed closure maps a zero action to its closureCenter, -1 to open and 1 to closed.
TEST(ActionSliceTest, ASignedClosureMapsZeroToItsCenter) {
  ActionSlice::Params p;
  p.inputWidth = 1;
  p.scale = {1.0};
  p.lower = {0.0};
  p.upper = {1.0};
  p.closureMode = ActionSlice::ClosureMode::Signed;
  p.closureCenter = 0.25;
  ActionSlice const slice{p};
  std::vector<real> held{0.0};

  std::vector<real> closures;
  for (float const a : {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f}) {
    Apply(slice, {a}, held);
    closures.push_back(held[0]);
  }

  EXPECT_EQ(closures, (std::vector<real>{0.0, 0.125, 0.25, 0.625, 1.0, 1.0}));
}

// A delta from the measured pose moves at most maxStep: 0.05 m and 0.4 rad here.
TEST(ActionSliceTest, PoseDeltasFromTheMeasuredPoseMoveAtMostMaxStep) {
  ActionSlice::Params p = Pose(ActionSlice::From::Measured);
  p.maxStepTranslation = 0.05;
  p.maxStepRotation = 0.4;
  ActionSlice const slice{p};
  std::vector<real> const measured = PoseInput({0.5f, 0.25f, 0.75f});
  std::vector<real> held = PoseInput({0.0f, 0.0f, 0.0f});

  Apply(slice, {0.3f, 0.4f, 0.0f, 0.0f, 0.0f, 1.0f}, held, measured);

  mochi::TransformRT const target = PoseFromInput({held.data(), held.size()});
  EXPECT_NEAR(target.GetTranslation()[0], 0.5 + 0.03, 1e-6);
  EXPECT_NEAR(target.GetTranslation()[1], 0.25 + 0.04, 1e-6);
  EXPECT_NEAR(target.GetTranslation()[2], 0.75, 1e-6);
  Real3 const turn = target.GetRotation().ToRotationVector();
  EXPECT_NEAR(turn[2], 0.4, 1e-6);
}

// An increment moves the held pose, and stays within maxLead of the measured pose.
TEST(ActionSliceTest, PoseIncrementsStayWithinMaxLeadOfTheMeasuredPose) {
  ActionSlice::Params p = Pose(ActionSlice::From::Target);
  p.maxLeadTranslation = 0.05;
  p.maxLeadRotation = 0.4;
  ActionSlice const slice{p};
  std::vector<real> const measured = PoseInput({0.0f, 0.0f, 0.0f});
  std::vector<real> held = PoseInput({0.01f, 0.0f, 0.0f});

  Apply(slice, {0.01f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f}, held, measured);
  mochi::TransformRT const nearPose = PoseFromInput({held.data(), held.size()});
  EXPECT_NEAR(nearPose.GetTranslation()[0], 0.02, 1e-6);
  EXPECT_NEAR(nearPose.GetRotation().ToRotationVector()[2], 0.1, 1e-6);

  Apply(slice, {0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}, held, measured);
  mochi::TransformRT const farPose = PoseFromInput({held.data(), held.size()});
  EXPECT_NEAR(farPose.GetTranslation()[0], 0.05, 1e-6);
  EXPECT_NEAR(farPose.GetRotation().ToRotationVector()[2], 0.4, 1e-6);
}

// An increment past half a turn writes the rotation with w >= 0 (q and -q are one rotation), and
// many increments keep the input a unit quaternion.
TEST(ActionSliceTest, PoseIncrementsKeepAUnitRotationWithWAtLeastZero) {
  ActionSlice const slice{Pose(ActionSlice::From::Target)};
  std::vector<real> held =
      PoseInput({0.0f, 0.0f, 0.0f}, Quaternion::FromRotationVector(Real3{3.1f, 0.0f, 0.0f}));

  Apply(slice, {0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f}, held);
  std::vector<real> const turned = held;
  for (int i = 0; i < 1000; ++i) {
    Apply(slice, {0.0f, 0.0f, 0.0f, 0.1f, 0.2f, 0.3f}, held);
  }

  // 3.2 rad about x has w = cos(1.6) < 0, so the input is its negation.
  EXPECT_NEAR(turned[3], -std::sin(1.6), 1e-5);
  EXPECT_NEAR(turned[6], -std::cos(1.6), 1e-5);
  EXPECT_GE(held[6], 0);
  EXPECT_NEAR(
      std::sqrt(held[3] * held[3] + held[4] * held[4] + held[5] * held[5] + held[6] * held[6]),
      1.0,
      1e-6);
}

TEST(ActionSliceTest, AnAbsolutePoseIsNormalized) {
  ActionSlice const slice{Pose(ActionSlice::From::Nothing)};
  std::vector<real> held(7);

  Apply(slice, {0.1f, 0.2f, 0.3f, 0.0f, 0.0f, 0.0f, 2.0f}, held);

  EXPECT_EQ(held, PoseInput({0.1f, 0.2f, 0.3f}));
}

// Noise or a pose delta's ema shapes a slice; its noise takes one draw per joint or six per pose.
TEST(ActionSliceTest, NoiseOrAPoseDeltasEmaShapesASlice) {
  ActionSlice::Params joints = Joints(ActionSlice::From::Measured);
  joints.ema = 0.5;
  ActionSlice::Params pose = Pose(ActionSlice::From::Measured);
  EXPECT_FALSE(ActionSlice{joints}.Shaped());
  EXPECT_FALSE(ActionSlice{pose}.Shaped());
  EXPECT_EQ(ActionSlice{joints}.NoiseWidth(), 0);
  pose.ema = 0.5;
  EXPECT_TRUE(ActionSlice{pose}.Shaped());
  EXPECT_EQ(ActionSlice{pose}.NoiseWidth(), 0);

  joints.noiseStd = 0.1;
  pose.noiseStd = 0.1;

  EXPECT_TRUE(ActionSlice{joints}.Shaped());
  EXPECT_EQ(ActionSlice{joints}.NoiseWidth(), 2);
  EXPECT_EQ(ActionSlice{pose}.NoiseWidth(), 6);
}

// Noise joins the measured joints plus the scaled action, before the clamp and the ema.
TEST(ActionSliceTest, JointNoiseComesBeforeTheClampAndTheEma) {
  ActionSlice::Params p = Joints(ActionSlice::From::Measured);
  p.noiseStd = 0.1;
  p.lower = {-1.0, -1.0};
  p.upper = {1.0, 0.55};
  p.ema = 0.5;
  ActionSlice const slice{p};
  std::vector<real> held{0.0, 0.0};

  ApplyShaped(slice, {0.1f, 0.1f}, held, {0.2, 0.5}, {1.0, 2.0});

  // 0.2 + 0.1 + 0.1 = 0.4 is within its bounds; 0.5 + 0.1 + 0.2 = 0.8 is clamped to 0.55.
  EXPECT_NEAR(held[0], 0.5 * 0.4, 1e-6);
  EXPECT_NEAR(held[1], 0.5 * 0.55, 1e-6);
}

// A pose delta's noise moves its new position and adds to its rotation's rotation vector.
TEST(ActionSliceTest, PoseNoiseMovesThePositionAndTheRotationVector) {
  ActionSlice::Params p = Pose(ActionSlice::From::Measured);
  p.noiseStd = 0.01;
  ActionSlice const slice{p};
  std::vector<real> const measured = PoseInput({0.4f, 0.0f, 0.3f});
  std::vector<real> held = measured;

  // A 0.1 rad turn about z from the measured rotation, then noise 0.01 * (0.5, -1, 2).
  ApplyShaped(slice, {0.02f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f}, held, measured, {1, -2, 3, 0.5, -1, 2});

  mochi::TransformRT const target = PoseFromInput({held.data(), held.size()});
  EXPECT_NEAR(target.GetTranslation()[0], 0.4 + 0.02 + 0.01, 1e-6);
  EXPECT_NEAR(target.GetTranslation()[1], -0.02, 1e-6);
  EXPECT_NEAR(target.GetTranslation()[2], 0.3 + 0.03, 1e-6);
  Real3 const turn = RotationVectorOf(held);
  EXPECT_NEAR(turn[0], 0.005, 1e-6);
  EXPECT_NEAR(turn[1], -0.01, 1e-6);
  EXPECT_NEAR(turn[2], 0.1 + 0.02, 1e-6);
}

// A pose delta from the target takes its noise after maxLead: the noise moves the held target,
// which the next decision's delta starts from.
TEST(ActionSliceTest, TargetPoseNoiseMovesTheTargetAfterItsLeadBound) {
  ActionSlice::Params p = Pose(ActionSlice::From::Target);
  p.noiseStd = 0.01;
  p.maxLeadTranslation = 0.05;
  ActionSlice const slice{p};
  std::vector<real> const measured = PoseInput({0.4f, 0.0f, 0.3f});
  std::vector<real> held = measured;

  // 0.2 m along x, pulled back to 0.05 m from the measured pose, then noise 0.01 * (1, -2, 3) and
  // 0.01 * (0.5, -1, 2) on the rotation vector.
  ApplyShaped(slice, {0.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, held, measured, {1, -2, 3, 0.5, -1, 2});

  mochi::TransformRT const target = PoseFromInput({held.data(), held.size()});
  EXPECT_NEAR(target.GetTranslation()[0], 0.4 + 0.05 + 0.01, 1e-6);
  EXPECT_NEAR(target.GetTranslation()[1], -0.02, 1e-6);
  EXPECT_NEAR(target.GetTranslation()[2], 0.3 + 0.03, 1e-6);
  Real3 const turn = RotationVectorOf(held);
  EXPECT_NEAR(turn[0], 0.005, 1e-6);
  EXPECT_NEAR(turn[1], -0.01, 1e-6);
  EXPECT_NEAR(turn[2], 0.02, 1e-6);
}

// With ema, a delta from the measured pose moves its position a fraction of the way from the held
// pose and turns the same fraction of the angle between them.
TEST(ActionSliceTest, PoseDeltasMoveAFractionEmaOfTheWayFromTheHeldPose) {
  ActionSlice::Params p = Pose(ActionSlice::From::Measured);
  p.ema = 0.25;
  ActionSlice const slice{p};
  std::vector<real> const measured =
      PoseInput({0.5f, 0.1f, 0.3f}, Quaternion::FromRotationVector(Real3{0.0f, 0.0f, 0.4f}));
  std::vector<real> held = PoseInput({0.4f, 0.0f, 0.3f});

  // The new pose is at (0.54, 0.1, 0.3), turned 0.6 rad about z from the held pose.
  ApplyShaped(slice, {0.04f, 0.0f, 0.0f, 0.0f, 0.0f, 0.2f}, held, measured);

  mochi::TransformRT const target = PoseFromInput({held.data(), held.size()});
  EXPECT_NEAR(target.GetTranslation()[0], 0.25 * 0.54 + 0.75 * 0.4, 1e-6);
  EXPECT_NEAR(target.GetTranslation()[1], 0.25 * 0.1, 1e-6);
  EXPECT_NEAR(target.GetTranslation()[2], 0.3, 1e-6);
  Real3 const turn = RotationVectorOf(held);
  EXPECT_NEAR(turn[0], 0.0, 1e-6);
  EXPECT_NEAR(turn[1], 0.0, 1e-6);
  EXPECT_NEAR(turn[2], 0.25 * 0.6, 1e-6);
}

// A coupling raises one new joint value to at least slope times another's plus offset, after the
// clamp and before the ema.
TEST(ActionSliceTest, ACouplingFloorsAJointAfterTheClampAndBeforeTheEma) {
  ActionSlice::Params p = Joints(ActionSlice::From::Measured);
  p.lower = {-1.0, -0.2};
  p.upper = {1.0, 1.0};
  p.ema = 0.5;
  p.floors = {{.joint = 1, .reference = 0, .slope = 0.5, .offset = 0.1}};
  ActionSlice const slice{p};
  std::vector<real> held{0.0, 0.0};

  // Joint 0 moves to 0.8; joint 1 to -0.5, clamped to -0.2, then raised to 0.5 * 0.8 + 0.1.
  ApplyShaped(slice, {0.2f, 0.0f}, held, {0.6, -0.5});

  EXPECT_NEAR(held[0], 0.5 * 0.8, 1e-6);
  EXPECT_NEAR(held[1], 0.5 * 0.5, 1e-6);
}

/* A manager of one slice taking two joints' deltas from the measured joints, which stay at
   `measured`. */
struct OneSliceManager {
  explicit OneSliceManager(ActionSlice::Params params, bool substeps = false) {
    manager.AddSlice(ActionSlice{std::move(params)}, 0, substeps);
  }

  void Reset() {
    manager.Reset({inputs.data(), inputs.size()}, {});
  }

  void Process(std::vector<float> const& action, int step) {
    manager.Process(
        {action.data(), action.size()}, step, Current(), {inputs.data(), inputs.size()});
  }

  void Substep(std::vector<float> const& action, int step, int substep) {
    manager.Substep(
        {action.data(), action.size()}, step, Current(), {inputs.data(), inputs.size()}, substep);
  }

  ActionManager::CurrentInputFn Current() const {
    return [this](int /*c*/, std::vector<real>& input) { input = measured; };
  }

  ActionManager manager;
  std::vector<real> measured{0.0, 0.0};
  std::vector<std::vector<real>> inputs{{0.0, 0.0}};
};

// With hold probability 1 every decision after an episode's first keeps the held input; a reset
// starts the next episode with a decision taken.
TEST(ActionManagerTest, AHeldDecisionKeepsTheHeldInputButNeverTheFirst) {
  OneSliceManager m{Joints(ActionSlice::From::Measured)};
  uint64_t const seed = 7;
  m.manager.SetRandomness(seed, "", 1.0);
  m.Reset();

  m.Process({0.1f, 0.2f}, 0);
  EXPECT_FALSE(m.manager.Held());
  m.Process({0.5f, 0.5f}, 1);
  EXPECT_TRUE(m.manager.Held());
  EXPECT_EQ(m.inputs[0], (std::vector<real>{0.1, 0.2}));

  m.Reset();
  m.Process({0.3f, 0.3f}, 0);
  EXPECT_FALSE(m.manager.Held());
  EXPECT_EQ(m.inputs[0], (std::vector<real>{0.3, 0.3}));
}

// A held decision also skips the slices that take the action at every physics step.
TEST(ActionManagerTest, AHeldDecisionSkipsTheSubsteps) {
  OneSliceManager m{Joints(ActionSlice::From::Measured), /*substeps*/ true};
  uint64_t const seed = 7;
  m.manager.SetRandomness(seed, "", 1.0);
  m.Reset();
  m.Process({0.1f, 0.1f}, 0);
  m.Process({0.4f, 0.4f}, 1);

  m.measured = {1.0, 1.0};
  m.Substep({0.4f, 0.4f}, 1, /*substep*/ 1);

  EXPECT_EQ(m.inputs[0], (std::vector<real>{0.1, 0.1}));
}

// Every robot's manager holds the same decisions, whatever its stream prefix.
TEST(ActionManagerTest, EveryRobotHoldsTheSameDecisions) {
  OneSliceManager left{Joints(ActionSlice::From::Measured)};
  OneSliceManager right{Joints(ActionSlice::From::Measured)};
  uint64_t const seed = 11;
  left.manager.SetRandomness(seed, "left.", 0.5);
  right.manager.SetRandomness(seed, "right.", 0.5);
  left.Reset();
  right.Reset();
  int held = 0;

  for (int step = 0; step < 40; ++step) {
    left.Process({0.1f, 0.1f}, step);
    right.Process({0.1f, 0.1f}, step);
    EXPECT_EQ(left.manager.Held(), right.manager.Held()) << step;
    held += left.manager.Held() ? 1 : 0;
  }

  EXPECT_GT(held, 0);
  EXPECT_LT(held, 39);
}

// A slice's noise follows the episode's seed, the decision and the robot's stream prefix.
TEST(ActionManagerTest, NoiseFollowsTheSeedTheDecisionAndTheRobot) {
  ActionSlice::Params p = Joints(ActionSlice::From::Measured);
  p.noiseStd = 0.01;
  uint64_t seed = 3;
  auto const noisy = [&](std::string const& prefix, int step) {
    OneSliceManager m{p};
    m.manager.SetRandomness(seed, prefix, 0.0);
    m.Reset();
    m.Process({0.0f, 0.0f}, step);
    return m.inputs[0];
  };

  std::vector<real> const first = noisy("", 0);
  EXPECT_EQ(noisy("", 0), first);
  EXPECT_NE(noisy("", 1), first);
  EXPECT_NE(noisy("left.", 0), first);
  seed = 4;
  EXPECT_NE(noisy("", 0), first);
  EXPECT_NE(first, (std::vector<real>{0.0, 0.0}));
}

// A settle's noise and holds draw from streams of their own: at the same step its noise is not a
// decision's, its holds fall elsewhere (never at its first step), and the decisions after a settle
// draw as they would without it.
TEST(ActionManagerTest, ASettleDrawsApartFromTheDecisions) {
  ActionSlice::Params p = Joints(ActionSlice::From::Measured);
  p.noiseStd = 0.01;
  uint64_t const seed = 3;
  auto const noisy = [&](bool settling) {
    OneSliceManager m{p};
    m.manager.SetRandomness(seed, "", 0.0);
    m.Reset();
    m.manager.SetSettling(settling);
    m.Process({0.0f, 0.0f}, 0);
    return m.inputs[0];
  };
  auto const holds = [&](bool settling) {
    OneSliceManager m{Joints(ActionSlice::From::Measured)};
    m.manager.SetRandomness(seed, "", 0.5);
    m.Reset();
    m.manager.SetSettling(settling);
    std::vector<bool> held;
    for (int step = 0; step < 40; ++step) {
      m.Process({0.1f, 0.1f}, step);
      held.push_back(m.manager.Held());
    }
    return held;
  };
  OneSliceManager m{p};
  m.manager.SetRandomness(seed, "", 0.0);
  m.Reset();
  m.manager.SetSettling(true);
  m.Process({0.0f, 0.0f}, 0);
  m.manager.SetSettling(false);
  m.Reset();

  m.Process({0.0f, 0.0f}, 0);

  std::vector<real> const decided = noisy(false);
  EXPECT_NE(noisy(true), decided);
  EXPECT_NE(noisy(true), (std::vector<real>{0.0, 0.0}));
  EXPECT_EQ(m.inputs[0], decided);
  std::vector<bool> const settleHolds = holds(true);
  EXPECT_NE(settleHolds, holds(false));
  EXPECT_FALSE(settleHolds.front());
}

} // namespace
