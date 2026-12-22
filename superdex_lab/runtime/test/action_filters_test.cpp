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
#include "robot_setup.h"

#include <superdex/control/ik_reference.h>
#include <superdex/control/joint_qp.h>
#include <superdex/control/joint_trajectory_filter.h>
#include <superdex/control/robot_model.h>

#include <gtest/gtest.h>
#include <mochi_core/utils/file_utils.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace superdex::lab;
using mochi::real;
namespace control = superdex::control;

namespace {

/* A four-DOF robot whose filtered controller drives DOFs 1 and 3. */
std::vector<int> const kDofs{1, 3};
std::vector<real> const kPositions{0.0f, 0.25f, 0.0f, -0.5f};
std::vector<real> const kVelocities{0.0f, 0.1f, 0.0f, -0.2f};

JointState Joints() {
  return {{kPositions.data(), kPositions.size()}, {kVelocities.data(), kVelocities.size()}};
}

control::JointTrajectoryFilterConfig Limits() {
  control::JointTrajectoryFilterConfig limits;
  limits.maxVelocity = Eigen::Vector2d{0.5, 1.0};
  limits.maxAcceleration = Eigen::Vector2d{2.0, 4.0};
  limits.maxJerk = Eigen::Vector2d{20.0, 60.0};
  return limits;
}

/* The controller's targets at decision `k`, which change every decision. */
std::vector<real> Goal(int k) {
  return {0.25f + 0.1f * static_cast<real>(k % 3), -0.5f - 0.15f * static_cast<real>(k % 2)};
}

/* One physics step's reference out of a filter. */
struct Reference {
  std::vector<real> positions = std::vector<real>(2);
  std::vector<real> velocities = std::vector<real>(2);
  std::vector<real> accelerations = std::vector<real>(2);

  JointReferenceOut Out() {
    return {
        {positions.data(), positions.size()},
        {velocities.data(), velocities.size()},
        {accelerations.data(), accelerations.size()}};
  }
};

Eigen::VectorXd Of(mochi::Span<double const> values) {
  return Eigen::Map<Eigen::VectorXd const>(values.data(), static_cast<Eigen::Index>(values.size()));
}

// The lab's Ruckig is superdex control's JointTrajectoryFilter: started at the measured joints,
// planned toward each decision's targets at the decision's first physics step and sampled at each
// step's start, its reference and state are a directly driven filter's samples, bit for bit.
TEST(ActionFiltersTest, RuckigSamplesAreJointTrajectoryFiltersBitForBit) {
  std::unique_ptr<ActionFilter> const lab =
      MakeRuckigFilter(control::JointTrajectoryFilter::Create(Limits()), kDofs);
  std::unique_ptr<control::JointTrajectoryFilter> const direct =
      control::JointTrajectoryFilter::Create(Limits());
  ASSERT_NE(direct, nullptr);
  control::JointReference sample;
  sample.position = Eigen::Vector2d{kPositions[1], kPositions[3]};
  sample.velocity = Eigen::Vector2d{kVelocities[1], kVelocities[3]};
  sample.acceleration = Eigen::Vector2d::Zero();
  direct->Reset(sample, 0.0);
  std::vector<real> const start = Goal(0);
  lab->Reset({start.data(), start.size()}, Joints());

  double const dt = 0.002;
  double time = 0.0;
  double fastest = 0.0;
  Reference out;
  for (int k = 0; k < 40; ++k) {
    std::vector<real> const goal = Goal(k);
    Eigen::Vector2d const target{goal[0], goal[1]};
    ASSERT_EQ(direct->SetGoal(target, time), control::Status::Ok);
    for (int step = 0; step < 10; ++step) {
      lab->Apply({goal.data(), goal.size()}, Joints(), dt, out.Out());
      direct->Sample(time, sample);
      time += dt;
      fastest = std::max(fastest, sample.velocity.cwiseAbs().maxCoeff());
      ActionFilterState const state = lab->State();
      ASSERT_EQ(Of(state.positions), sample.position) << "decision " << k << " step " << step;
      ASSERT_EQ(Of(state.velocities), sample.velocity);
      ASSERT_EQ(Of(state.accelerations), sample.acceleration);
      for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(out.positions[i], static_cast<real>(sample.position[i]));
        ASSERT_EQ(out.velocities[i], static_cast<real>(sample.velocity[i]));
        ASSERT_EQ(out.accelerations[i], static_cast<real>(sample.acceleration[i]));
      }
    }
  }
  EXPECT_GT(fastest, 0.1) << "the reference moves";
}

/* A two-joint arm, both swinging about y, with limits of +-2 rad. */
std::shared_ptr<control::RobotModel const> TwoJointArm() {
  control::RobotModelConfig config;
  config.urdf = R"(<robot name="arm">
  <link name="base"/>
  <link name="upper">
    <inertial><origin xyz="0 0 0.15"/><mass value="1"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <link name="lower">
    <inertial><origin xyz="0 0 0.15"/><mass value="1"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="50" velocity="3"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="lower"/><origin xyz="0 0 0.3"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="50" velocity="3"/>
  </joint>
</robot>)";
  config.controlledJoints = {"shoulder", "elbow"};
  std::string error;
  std::shared_ptr<control::RobotModel const> model = control::RobotModel::Create(config, error);
  EXPECT_NE(model, nullptr) << error;
  return model;
}

/* The QP config of a joint_qp filter on TwoJointArm with Limits() and a 0.1 rad margin, solved
   every 2 ms step; with `obstacle`, a 5 cm ball at (0.101, 0, 0.6) kept 2 cm from a 3 cm ball on
   the arm's tip, which sits at (0, 0, 0.6) with the joints at zero, or with `placed` declared at
   the origin for a pose to place it. */
control::JointQpConfig TwoJointQpConfig(bool obstacle, bool placed) {
  control::JointQpConfig config;
  config.solveRate = 500.0;
  config.maxVelocity = Limits().maxVelocity;
  config.maxAcceleration = Limits().maxAcceleration;
  config.maxJerk = Limits().maxJerk;
  config.positionMargin = Eigen::Vector2d::Constant(0.1);
  if (obstacle) {
    control::DiffIkCollisionConfig& collision = config.collision;
    collision.mode = control::DiffIkCollisionMode::Damper;
    collision.safetyDistance = 0.02;
    collision.influenceDistance = 0.1;
    collision.maxActivePairs = 1;
    Eigen::Vector3d const tip{0.0, 0.0, 0.3};
    Eigen::Vector3d const ahead =
        placed ? Eigen::Vector3d{0.0, 0.0, 0.0} : Eigen::Vector3d{0.101, 0.0, 0.6};
    collision.geometry.bodies = {
        {.name = "tip", .frame = "lower", .start = tip, .end = tip, .radius = 0.03},
        {.name = "obstacle", .frame = "world", .start = ahead, .end = ahead, .radius = 0.05}};
    collision.geometry.pairs = {{"tip", "obstacle"}};
  }
  return config;
}

/* A joint_qp filter on TwoJointArm with the QP config `config`, its obstacle placed by `place`. */
std::unique_ptr<ActionFilter> JointQpFrom(
    control::JointQpConfig const& config,
    std::function<pinocchio::SE3()> place = {},
    bool faultOnPredictedOverlap = false) {
  std::string error;
  std::unique_ptr<control::JointQp> qp = control::JointQp::Create(TwoJointArm(), config, error);
  EXPECT_NE(qp, nullptr) << error;
  std::vector<JointQpBody> bodies;
  if (place) {
    std::optional<int32_t> const body = qp->FindCollisionBody("obstacle");
    EXPECT_TRUE(body.has_value());
    bodies.push_back({.body = body.value_or(-1), .pose = std::move(place)});
  }
  return MakeJointQpFilter(std::move(qp), kDofs, std::move(bodies), faultOnPredictedOverlap);
}

/* A joint_qp filter of TwoJointQpConfig(obstacle); with `place`, the ball is declared at the
   origin and `place` gives its pose. With `faultOnPredictedOverlap`, a solve that predicts an
   overlap faults it. With `maxBrakes`, the QP is in control::JointQpCollisionInfeasible::Brake
   with that many brake steps in a row faulting. `solveFailure` is the QP's
   control::JointQpSolveFailure. With `collisionFault`, the QP is in
   control::JointQpCollisionInfeasible::Fault. */
std::unique_ptr<ActionFilter> JointQp(
    bool obstacle = false,
    std::function<pinocchio::SE3()> place = {},
    bool faultOnPredictedOverlap = false,
    std::optional<int32_t> maxBrakes = std::nullopt,
    control::JointQpSolveFailure solveFailure = control::JointQpSolveFailure::BrakeAndFault,
    bool collisionFault = false) {
  control::JointQpConfig config = TwoJointQpConfig(obstacle, static_cast<bool>(place));
  config.solveFailure = solveFailure;
  if (maxBrakes) {
    config.collisionInfeasible = control::JointQpCollisionInfeasible::Brake;
    config.maxConsecutiveBrakes = *maxBrakes;
  }
  if (collisionFault) {
    config.collisionInfeasible = control::JointQpCollisionInfeasible::Fault;
  }
  return JointQpFrom(config, std::move(place), faultOnPredictedOverlap);
}

// Away from every limit, a joint_qp filter's reference is the lab's Ruckig's to within a small
// tracking error, and its state and anchors are a Ruckig filter's: the stop point at its clock.
TEST(ActionFiltersTest, JointQpTracksRuckigAndGivesItsAnchors) {
  std::unique_ptr<ActionFilter> const qp = JointQp();
  std::unique_ptr<ActionFilter> const ruckig =
      MakeRuckigFilter(control::JointTrajectoryFilter::Create(Limits()), kDofs);
  std::vector<real> const start = Goal(0);
  qp->Reset({start.data(), start.size()}, Joints());
  ruckig->Reset({start.data(), start.size()}, Joints());
  EXPECT_TRUE(qp->Ruckig());

  double deviation = 0.0;
  Reference fromQp;
  Reference fromRuckig;
  for (int k = 0; k < 40; ++k) {
    std::vector<real> const goal = Goal(k);
    qp->Decide();
    ruckig->Decide();
    for (int step = 0; step < 10; ++step) {
      qp->Apply({goal.data(), goal.size()}, Joints(), 0.002, fromQp.Out());
      ruckig->Apply({goal.data(), goal.size()}, Joints(), 0.002, fromRuckig.Out());
      for (int i = 0; i < 2; ++i) {
        deviation = std::max(
            deviation,
            std::abs(static_cast<double>(fromQp.positions[i] - fromRuckig.positions[i])));
      }
      ActionFilterState const state = qp->State();
      std::vector<real> stop(2);
      ASSERT_TRUE(qp->JointAnchor(DeltaAnchor::Stop, {stop.data(), stop.size()}));
      for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(stop[i], static_cast<real>(state.stop[i]));
      }
    }
  }
  EXPECT_LT(deviation, 1e-3);
  EXPECT_FALSE(qp->Failed());
}

// A measured state the solver refuses (a joint velocity that is not finite, as a physics step that
// blew up gives) leaves the filter no reference: it is Failed from then until the next reset, also
// once the measured state is finite again.
TEST(ActionFiltersTest, JointQpFailsUntilTheNextResetAfterARefusedSolve) {
  std::unique_ptr<ActionFilter> const qp = JointQp();
  std::vector<real> const velocities{0.0f, std::numeric_limits<real>::quiet_NaN(), 0.0f, 0.0f};
  JointState const blownUp{
      {kPositions.data(), kPositions.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal = Goal(0);
  qp->Reset({goal.data(), goal.size()}, Joints());
  Reference out;
  qp->Apply({goal.data(), goal.size()}, blownUp, 0.002, out.Out());
  EXPECT_TRUE(qp->Failed());
  for (int step = 0; step < 50; ++step) {
    qp->Apply({goal.data(), goal.size()}, Joints(), 0.002, out.Out());
  }
  EXPECT_TRUE(qp->Failed()) << "the fault holds until the reset";

  std::vector<real> const start = Goal(0);
  qp->Reset({start.data(), start.size()}, Joints());
  qp->Apply({start.data(), start.size()}, Joints(), 0.002, out.Out());
  EXPECT_FALSE(qp->Failed());
}

// A reset into a state no jerk can stop in time (the tip at 0.3 m/s toward the obstacle, 1 mm
// beyond the safety distance) keeps a reference: the filter does not fail, and counts the solves
// whose row braked as hard as the joints allow until the next reset.
TEST(ActionFiltersTest, JointQpBrakesWhenNoJerkStopsInTimeAndCountsItsFallbacks) {
  std::unique_ptr<ActionFilter> const qp = JointQp(true);
  std::vector<real> const positions{0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<real> const velocities{0.0f, 0.5f, 0.0f, 0.0f};
  JointState const fast{
      {positions.data(), positions.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal{0.5f, 0.0f};
  qp->Reset({goal.data(), goal.size()}, fast);
  Reference out;
  qp->Apply({goal.data(), goal.size()}, fast, 0.002, out.Out());
  EXPECT_FALSE(qp->Failed());
  EXPECT_EQ(qp->Fallbacks().unsafePairs, 1U);

  std::vector<real> const start = Goal(0);
  qp->Reset({start.data(), start.size()}, Joints());
  EXPECT_EQ(qp->Fallbacks().unsafePairs, 0U);
}

// With obstacleInfeasible "fault" (control::JointQpCollisionInfeasible::Fault), the same reset
// into a state no jerk can stop in time fails the filter at its first solve, which weakens no row:
// it counts as an unsafe-pair fault, not as an unsafe pair. With solveFailure "brake_and_fault" the
// filter keeps solving, its reference moving on from the measured velocity; with "fault" it holds
// at once, at the joints measured at that step and at rest, and solves no more.
TEST(ActionFiltersTest, JointQpFaultModeFailsOnAnUnmetCertificate) {
  std::vector<real> const positions{0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<real> const velocities{0.0f, 0.5f, 0.0f, 0.0f};
  JointState const fast{
      {positions.data(), positions.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal{0.5f, 0.0f};
  auto const infeasible = static_cast<std::size_t>(control::Status::Infeasible);
  for (control::JointQpSolveFailure const failure :
       {control::JointQpSolveFailure::BrakeAndFault, control::JointQpSolveFailure::Fault}) {
    bool const hold = failure == control::JointQpSolveFailure::Fault;
    std::unique_ptr<ActionFilter> const qp = JointQp(true, {}, false, std::nullopt, failure, true);
    qp->Reset({goal.data(), goal.size()}, fast);
    Reference out;
    qp->Apply({goal.data(), goal.size()}, fast, 0.002, out.Out());
    EXPECT_TRUE(qp->Failed());
    ActionFilterFallbacks const fallbacks = qp->Fallbacks();
    EXPECT_EQ(fallbacks.unsafePairFaults, 1U);
    EXPECT_EQ(fallbacks.conflictFaults, 0U);
    EXPECT_EQ(fallbacks.unsafePairs, 0U);
    EXPECT_EQ(fallbacks.relaxed, 0U);
    EXPECT_EQ(fallbacks.failedSolves[infeasible], 1U);
    if (hold) {
      EXPECT_EQ(out.positions, (std::vector<real>{positions[1], positions[3]}));
      EXPECT_EQ(out.velocities, (std::vector<real>{0.0f, 0.0f}));
      EXPECT_EQ(out.accelerations, (std::vector<real>{0.0f, 0.0f}));
    } else {
      EXPECT_EQ(out.velocities[0], velocities[1]);
    }
    qp->Apply({goal.data(), goal.size()}, fast, 0.002, out.Out());
    EXPECT_EQ(qp->Fallbacks().solves, hold ? 1U : 2U);
  }
}

// A body a task object places takes the object's pose at each reset and keeps it through the
// episode: the object moved onto the tip's path mid-episode holds the arm back only after the next
// reset, and then as JointQp(true)'s obstacle, declared there, does: the same first reference and
// the same unsafe pair.
TEST(ActionFiltersTest, JointQpPlacesItsObjectsBodiesAtEachReset) {
  Eigen::Vector3d where{10.0, 0.0, 0.6};
  std::unique_ptr<ActionFilter> const placed =
      JointQp(true, [&where] { return pinocchio::SE3{Eigen::Matrix3d::Identity(), where}; });
  std::vector<real> const positions{0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<real> const velocities{0.0f, 0.5f, 0.0f, 0.0f};
  JointState const fast{
      {positions.data(), positions.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal{0.5f, 0.0f};
  Reference fromPlaced;
  placed->Reset({goal.data(), goal.size()}, fast);
  placed->Apply({goal.data(), goal.size()}, fast, 0.002, fromPlaced.Out());
  where = {0.101, 0.0, 0.6};
  placed->Apply({goal.data(), goal.size()}, fast, 0.002, fromPlaced.Out());
  EXPECT_EQ(placed->Fallbacks().unsafePairs, 0U) << "the body stays where the reset put it";
  EXPECT_FALSE(placed->Failed());

  std::unique_ptr<ActionFilter> const declared = JointQp(true);
  Reference fromDeclared;
  placed->Reset({goal.data(), goal.size()}, fast);
  declared->Reset({goal.data(), goal.size()}, fast);
  placed->Apply({goal.data(), goal.size()}, fast, 0.002, fromPlaced.Out());
  declared->Apply({goal.data(), goal.size()}, fast, 0.002, fromDeclared.Out());
  EXPECT_EQ(placed->Fallbacks().unsafePairs, 1U);
  EXPECT_EQ(fromPlaced.positions, fromDeclared.positions);
  EXPECT_EQ(fromPlaced.velocities, fromDeclared.velocities);
}

// An object pose that is not finite leaves the body where it was and fails the filter until a
// reset places the body again.
TEST(ActionFiltersTest, JointQpFailsOnAnObjectPoseThatIsNotFinite) {
  Eigen::Vector3d where{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.6};
  std::unique_ptr<ActionFilter> const placed =
      JointQp(true, [&where] { return pinocchio::SE3{Eigen::Matrix3d::Identity(), where}; });
  std::vector<real> const start = Goal(0);
  placed->Reset({start.data(), start.size()}, Joints());
  EXPECT_TRUE(placed->Failed());

  where = {10.0, 0.0, 0.6};
  placed->Reset({start.data(), start.size()}, Joints());
  EXPECT_FALSE(placed->Failed());
}

// A decision's fallbacks are the filter's counts since its Decide: after the same reset, the first
// decision's one solve braked as hard as the joints allow, and the next decision starts from none
// while the counts since the reset stay.
TEST(ActionFiltersTest, JointQpCountsEachDecisionsSolvesAndFallbacks) {
  std::unique_ptr<ActionFilter> const qp = JointQp(true);
  std::vector<real> const positions{0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<real> const velocities{0.0f, 0.5f, 0.0f, 0.0f};
  JointState const fast{
      {positions.data(), positions.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal{0.5f, 0.0f};
  qp->Reset({goal.data(), goal.size()}, fast);
  EXPECT_EQ(qp->DecisionFallbacks(), ActionFilterFallbacks{});
  qp->Decide();
  Reference out;
  qp->Apply({goal.data(), goal.size()}, fast, 0.002, out.Out());
  EXPECT_EQ(qp->DecisionFallbacks(), qp->Fallbacks());
  EXPECT_EQ(qp->DecisionFallbacks().solves, 1U);
  EXPECT_EQ(qp->DecisionFallbacks().unsafePairs, 1U);

  qp->Decide();
  EXPECT_EQ(qp->DecisionFallbacks(), ActionFilterFallbacks{});
  EXPECT_EQ(qp->Fallbacks().unsafePairs, 1U);
}

/* JointQp(true)'s obstacle placed 1 mm (raw) from the tip, at (0.081, 0, 0.6). */
pinocchio::SE3 NextToTheTip() {
  return pinocchio::SE3{Eigen::Matrix3d::Identity(), Eigen::Vector3d{0.081, 0.0, 0.6}};
}

// With faultOnPredictedOverlap, a solve that brakes a pair as hard as the joints allow faults the
// filter once its reference one solve period later has the pair's balls overlapping (their raw
// distance below 0, the 2 cm safety distance aside). The tip moves at 0.3 m/s toward the obstacle
// 1 mm away, so every solve brakes the pair: the first step ends 0.4 mm short of the obstacle,
// which only counts, the second 0.2 mm into it. The reference then holds the joints that step
// measured, at rest, as do the later steps and the stop anchor, the predicted distance is the hold
// point's (0.25 mm from the obstacle), and the QP solves no more. Without the key the same solves
// only count, and the reference keeps moving.
TEST(ActionFiltersTest, JointQpFaultsAndHoldsOnASolveThatPredictsAnOverlap) {
  std::unique_ptr<ActionFilter> const faulting = JointQp(true, NextToTheTip, true);
  std::unique_ptr<ActionFilter> const counting = JointQp(true, NextToTheTip);
  std::vector<real> const positions{0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<real> const moved{0.0f, 0.001f, 0.0f, 0.0005f};
  std::vector<real> const velocities{0.0f, 0.5f, 0.0f, 0.0f};
  JointState const fast{
      {positions.data(), positions.size()}, {velocities.data(), velocities.size()}};
  JointState const later{{moved.data(), moved.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal{0.5f, 0.0f};
  faulting->Reset({goal.data(), goal.size()}, fast);
  counting->Reset({goal.data(), goal.size()}, fast);
  Reference fromFaulting;
  Reference fromCounting;
  faulting->Apply({goal.data(), goal.size()}, fast, 0.002, fromFaulting.Out());
  counting->Apply({goal.data(), goal.size()}, fast, 0.002, fromCounting.Out());
  EXPECT_EQ(faulting->Fallbacks().unsafePairs, 1U);
  EXPECT_NEAR(faulting->PredictedMinDistance().value_or(1.0), 0.0004, 1e-5);
  EXPECT_FALSE(faulting->Failed());

  faulting->Apply({goal.data(), goal.size()}, later, 0.002, fromFaulting.Out());
  counting->Apply({goal.data(), goal.size()}, later, 0.002, fromCounting.Out());
  EXPECT_TRUE(faulting->Failed());
  Reference held;
  held.positions = {moved[1], moved[3]};
  EXPECT_EQ(fromFaulting.positions, held.positions);
  EXPECT_EQ(fromFaulting.velocities, held.velocities);
  EXPECT_EQ(fromFaulting.accelerations, held.accelerations);
  EXPECT_FALSE(counting->Failed());
  EXPECT_EQ(counting->Fallbacks().unsafePairs, 2U);
  EXPECT_GT(fromCounting.velocities[0], 0.4f);

  faulting->Apply({goal.data(), goal.size()}, fast, 0.002, fromFaulting.Out());
  EXPECT_EQ(fromFaulting.positions, held.positions);
  EXPECT_EQ(faulting->Fallbacks().solves, 2U);
  EXPECT_NEAR(faulting->PredictedMinDistance().value_or(-1.0), 0.00025, 1e-5);
  std::vector<real> stop(2);
  ASSERT_TRUE(faulting->JointAnchor(DeltaAnchor::Stop, {stop.data(), stop.size()}));
  EXPECT_EQ(stop, held.positions);
}

/* A brake-mode JointQp(true) filter whose obstacle starts 10 m away, run two steps from the tip
   moving at 0.3 m/s toward +x (the shoulder at 0.5 rad/s), every solve taking a command; then the
   obstacle is moved to `where` through the filter's QP. */
std::unique_ptr<ActionFilter> BrakingAfterTwoSteps(
    int32_t maxBrakes,
    Eigen::Vector3d const& where) {
  std::unique_ptr<ActionFilter> qp = JointQp(
      true,
      [] { return pinocchio::SE3{Eigen::Matrix3d::Identity(), Eigen::Vector3d{10.0, 0.0, 0.6}}; },
      false,
      maxBrakes);
  std::vector<real> const positions{0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<real> const velocities{0.0f, 0.5f, 0.0f, 0.0f};
  JointState const fast{
      {positions.data(), positions.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal{0.5f, 0.0f};
  qp->Reset({goal.data(), goal.size()}, fast);
  Reference out;
  for (int step = 0; step < 2; ++step) {
    qp->Apply({goal.data(), goal.size()}, fast, 0.002, out.Out());
  }
  EXPECT_FALSE(qp->Failed());
  EXPECT_EQ(qp->Fallbacks().brakes, 0U);
  control::JointQp* const solver = qp->Qp();
  std::optional<int32_t> const body = solver->FindCollisionBody("obstacle");
  EXPECT_TRUE(body.has_value());
  EXPECT_EQ(
      solver->SetCollisionBodyPose(
          body.value_or(-1), pinocchio::SE3{Eigen::Matrix3d::Identity(), where}),
      control::Status::Ok);
  return qp;
}

// With obstacleInfeasible "brake", a brake step after which the reference one solve period later
// overlaps the obstacle faults the filter and holds the arm, counted in brakeOverlaps: a backstop
// the tail's check rules out unless the geometry changes, as here, where the obstacle is moved
// onto the moving tip. The next solve brakes, playing back the stored tail, whose next state
// overlaps; the reference then holds the joints that step measured, at rest, as do the later
// steps, and the QP solves no more. Nothing counts as relaxed or as an unsafe pair.
TEST(ActionFiltersTest, JointQpFaultsAndHoldsOnABrakeStepThatPredictsAnOverlap) {
  std::unique_ptr<ActionFilter> const qp = BrakingAfterTwoSteps(10, {0.02, 0.0, 0.6});
  std::vector<real> const moved{0.0f, 0.002f, 0.0f, 0.0f};
  std::vector<real> const velocities{0.0f, 0.5f, 0.0f, 0.0f};
  JointState const later{{moved.data(), moved.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal{0.5f, 0.0f};
  Reference out;
  qp->Apply({goal.data(), goal.size()}, later, 0.002, out.Out());
  EXPECT_TRUE(qp->Failed());
  ActionFilterFallbacks const fallbacks = qp->Fallbacks();
  EXPECT_EQ(fallbacks.brakes, 1U);
  EXPECT_EQ(fallbacks.consecutiveBrakes, 1U);
  EXPECT_EQ(fallbacks.brakeOverlaps, 1U);
  EXPECT_EQ(fallbacks.unsafePairs, 0U);
  EXPECT_EQ(fallbacks.relaxed, 0U);
  Reference held;
  held.positions = {moved[1], moved[3]};
  EXPECT_EQ(out.positions, held.positions);
  EXPECT_EQ(out.velocities, held.velocities);
  EXPECT_EQ(out.accelerations, held.accelerations);

  qp->Apply({goal.data(), goal.size()}, later, 0.002, out.Out());
  EXPECT_EQ(out.positions, held.positions);
  EXPECT_EQ(qp->Fallbacks().solves, 3U);
}

// The obstacleMaxBrakes-th brake step in a row faults the filter and holds the arm. The obstacle is
// moved 1 cm (raw) behind the tip, which moves away from it: inside the 2 cm floor, so no command
// passes the tail's check and each solve brakes, while the stored tail takes the tip away, so no
// brake step predicts an overlap. With a limit of 3, the first two brake steps keep the reference
// moving and the third faults.
TEST(ActionFiltersTest, JointQpFaultsAndHoldsAtItsBrakeLimit) {
  std::unique_ptr<ActionFilter> const qp = BrakingAfterTwoSteps(3, {-0.0888, 0.0, 0.6});
  std::vector<real> const positions{0.0f, 0.002f, 0.0f, 0.0f};
  std::vector<real> const velocities{0.0f, 0.5f, 0.0f, 0.0f};
  JointState const joints{
      {positions.data(), positions.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal{0.5f, 0.0f};
  Reference out;
  for (uint64_t brake = 1; brake <= 2; ++brake) {
    qp->Apply({goal.data(), goal.size()}, joints, 0.002, out.Out());
    EXPECT_FALSE(qp->Failed()) << brake;
    EXPECT_EQ(qp->Fallbacks().consecutiveBrakes, brake);
    EXPECT_GT(out.velocities[0], 0.0f) << brake;
  }
  qp->Apply({goal.data(), goal.size()}, joints, 0.002, out.Out());
  EXPECT_TRUE(qp->Failed());
  ActionFilterFallbacks const fallbacks = qp->Fallbacks();
  EXPECT_EQ(fallbacks.brakes, 3U);
  EXPECT_EQ(fallbacks.consecutiveBrakes, 3U);
  EXPECT_EQ(fallbacks.brakeOverlaps, 0U);
  Reference held;
  held.positions = {positions[1], positions[3]};
  EXPECT_EQ(out.positions, held.positions);
  EXPECT_EQ(out.velocities, held.velocities);
}

// A solve that fails (an unreachable target, the largest double, which the test sets on the QP
// past the filter's input) faults the filter either way and counts once under its status. With
// control::JointQpSolveFailure::Fault the filter holds at once: the reference is the joints
// measured at that step, at rest, and the QP solves no more until the next reset. With
// BrakeAndFault, today's behaviour, it keeps solving: the reference keeps the measured velocity
// at the failed solve, and each further failed solve counts.
TEST(ActionFiltersTest, JointQpWithSolveFailureFaultHoldsAtOnceOnAFailedSolve) {
  std::vector<real> const positions{0.0f, 0.1f, 0.0f, -0.2f};
  std::vector<real> const velocities{0.0f, 0.3f, 0.0f, 0.0f};
  JointState const joints{
      {positions.data(), positions.size()}, {velocities.data(), velocities.size()}};
  // The joints the filter resets at, so the input sets no new target.
  std::vector<real> const input{positions[1], positions[3]};
  auto const invalid = static_cast<std::size_t>(control::Status::InvalidState);
  for (control::JointQpSolveFailure const failure :
       {control::JointQpSolveFailure::BrakeAndFault, control::JointQpSolveFailure::Fault}) {
    bool const fault = failure == control::JointQpSolveFailure::Fault;
    std::unique_ptr<ActionFilter> const qp = JointQp(false, {}, false, std::nullopt, failure);
    qp->Reset({input.data(), input.size()}, joints);
    ASSERT_NE(qp->Qp(), nullptr);
    ASSERT_EQ(
        qp->Qp()->SetTarget(Eigen::Vector2d::Constant(std::numeric_limits<double>::max())),
        control::Status::Ok);
    Reference out;
    for (uint64_t step = 1; step <= 3; ++step) {
      qp->Apply({input.data(), input.size()}, joints, 0.002, out.Out());
      EXPECT_TRUE(qp->Failed()) << step;
      ActionFilterFallbacks const fallbacks = qp->Fallbacks();
      EXPECT_EQ(fallbacks.solves, fault ? 1U : step) << step;
      EXPECT_EQ(fallbacks.failedSolves[invalid], fault ? 1U : step) << step;
      if (fault) {
        EXPECT_EQ(out.positions, input) << step;
        EXPECT_EQ(out.velocities, (std::vector<real>{0.0f, 0.0f})) << step;
        EXPECT_EQ(out.accelerations, (std::vector<real>{0.0f, 0.0f})) << step;
      } else if (step == 1) {
        EXPECT_EQ(out.positions, input);
        EXPECT_EQ(out.velocities[0], velocities[1]);
      }
    }
  }
}

// The fault and the hold last until the next reset, after which the filter tracks its target as a
// new one does: here from rest with the tip 18 cm from the obstacle, beyond every collision row.
TEST(ActionFiltersTest, JointQpPredictedOverlapFaultLastsUntilTheNextReset) {
  std::unique_ptr<ActionFilter> const faulted = JointQp(true, NextToTheTip, true);
  std::vector<real> const positions{0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<real> const velocities{0.0f, 0.5f, 0.0f, 0.0f};
  JointState const fast{
      {positions.data(), positions.size()}, {velocities.data(), velocities.size()}};
  std::vector<real> const goal{0.5f, 0.0f};
  faulted->Reset({goal.data(), goal.size()}, fast);
  Reference fromFaulted;
  for (int step = 0; step < 3; ++step) {
    faulted->Apply({goal.data(), goal.size()}, fast, 0.002, fromFaulted.Out());
  }
  ASSERT_TRUE(faulted->Failed());

  std::unique_ptr<ActionFilter> const fresh = JointQp(true, NextToTheTip, true);
  std::vector<real> const away{0.0f, -0.3f, 0.0f, 0.0f};
  std::vector<real> const still(4, 0.0f);
  JointState const apart{{away.data(), away.size()}, {still.data(), still.size()}};
  std::vector<real> const target{-0.2f, 0.1f};
  Reference fromFresh;
  faulted->Reset({target.data(), target.size()}, apart);
  fresh->Reset({target.data(), target.size()}, apart);
  EXPECT_FALSE(faulted->Failed());
  for (int step = 0; step < 10; ++step) {
    faulted->Apply({target.data(), target.size()}, apart, 0.002, fromFaulted.Out());
    fresh->Apply({target.data(), target.size()}, apart, 0.002, fromFresh.Out());
  }
  EXPECT_FALSE(faulted->Failed());
  EXPECT_EQ(fromFaulted.positions, fromFresh.positions);
  EXPECT_EQ(fromFaulted.velocities, fromFresh.velocities);
  EXPECT_GT(fromFaulted.velocities[0], 0.0f) << "moving toward the target, not held";
}

// Effort rows at 0.1 Nm, below the gravity torque at the measured joints, leave the first solve no
// command. With effortInfeasible "drop" (control::JointQpEffortInfeasible::Drop) the filter drops
// them, keeps its reference and counts the solve in effortDropped; with "fault" it fails, the solve
// counted in effortFaults and as an infeasible one. The decision's counts are the same.
TEST(ActionFiltersTest, JointQpDropsOrFaultsOnEffortRowsThatLeaveNoCommand) {
  auto const infeasible = static_cast<std::size_t>(control::Status::Infeasible);
  std::vector<real> const goal = Goal(0);
  for (control::JointQpEffortInfeasible const mode :
       {control::JointQpEffortInfeasible::Drop, control::JointQpEffortInfeasible::Fault}) {
    bool const fault = mode == control::JointQpEffortInfeasible::Fault;
    control::JointQpConfig config = TwoJointQpConfig(false, false);
    config.effort.lower = Eigen::Vector2d::Constant(-0.1);
    config.effort.upper = Eigen::Vector2d::Constant(0.1);
    config.effortInfeasible = mode;
    std::unique_ptr<ActionFilter> const qp = JointQpFrom(config);
    qp->Reset({goal.data(), goal.size()}, Joints());
    qp->Decide();
    Reference out;
    qp->Apply({goal.data(), goal.size()}, Joints(), 0.002, out.Out());
    EXPECT_EQ(qp->Failed(), fault);
    ActionFilterFallbacks const fallbacks = qp->Fallbacks();
    EXPECT_EQ(fallbacks.effortDropped, fault ? 0U : 1U);
    EXPECT_EQ(fallbacks.effortFaults, fault ? 1U : 0U);
    EXPECT_EQ(fallbacks.failedSolves[infeasible], fault ? 1U : 0U);
    EXPECT_EQ(qp->DecisionFallbacks(), fallbacks);
  }
}

// A reset with a pair inside the safety distance (the obstacle 1 mm from the tip, NextToTheTip):
// with startInsideSafety "hold_gap" (control::JointQpStartInsideSafety::HoldGap) the filter keeps
// its reference; with "fault" its first solve fails it. Either way that solve counts once in
// startInsideSafety, the decision's count too, and the next decision's starts from none.
TEST(ActionFiltersTest, JointQpCountsAStartInsideTheSafetyDistanceAndFailsOnItWithFault) {
  auto const infeasible = static_cast<std::size_t>(control::Status::Infeasible);
  std::vector<real> const still(4, 0.0f);
  JointState const atZero{{still.data(), still.size()}, {still.data(), still.size()}};
  std::vector<real> const goal{0.0f, 0.0f};
  for (control::JointQpStartInsideSafety const mode :
       {control::JointQpStartInsideSafety::HoldGap, control::JointQpStartInsideSafety::Fault}) {
    bool const fault = mode == control::JointQpStartInsideSafety::Fault;
    control::JointQpConfig config = TwoJointQpConfig(true, true);
    config.startInsideSafety = mode;
    std::unique_ptr<ActionFilter> const qp = JointQpFrom(config, NextToTheTip);
    qp->Reset({goal.data(), goal.size()}, atZero);
    qp->Decide();
    Reference out;
    qp->Apply({goal.data(), goal.size()}, atZero, 0.002, out.Out());
    EXPECT_EQ(qp->Failed(), fault);
    EXPECT_EQ(qp->Fallbacks().startInsideSafety, 1U);
    EXPECT_EQ(qp->DecisionFallbacks().startInsideSafety, 1U);
    EXPECT_EQ(qp->Fallbacks().failedSolves[infeasible], fault ? 1U : 0U);
    qp->Decide();
    qp->Apply({goal.data(), goal.size()}, atZero, 0.002, out.Out());
    EXPECT_EQ(qp->DecisionFallbacks().startInsideSafety, 0U);
    EXPECT_EQ(qp->Fallbacks().startInsideSafety, 1U);
  }
}

/* A filter that records the posture offsets and nominals the ActionManager hands it. */
class PostureRecorder final : public ActionFilter {
 public:
  void Reset(mochi::Span<real const> /*input*/, JointState /*joints*/) override {}
  void Apply(
      mochi::Span<real const> /*input*/,
      JointState /*joints*/,
      double /*dt*/,
      JointReferenceOut /*out*/) override {}
  bool SetPostureOffset(mochi::Span<real const> offset, mochi::Span<real const> nominal) override {
    offsets.emplace_back(offset.begin(), offset.end());
    nominals.emplace_back(nominal.begin(), nominal.end());
    return true;
  }
  std::vector<std::vector<real>> offsets;
  std::vector<std::vector<real>> nominals;
};

/* An ActionManager with `recorder` (owned by it) on controller 0, a two-DOF arm whose input is a
   TCP pose. */
ActionManager PostureManager(PostureRecorder*& recorder) {
  ActionManager manager;
  auto filter = std::make_unique<PostureRecorder>();
  recorder = filter.get();
  manager.AddFilter(0, 7, 2, 2, std::move(filter));
  return manager;
}

ActionManager::CurrentInputFn const kNoCurrent = [](int /*c*/, std::vector<real>& /*input*/) {};

// Each decision adds the scaled action to Δ, or with absolute sets Δ to it, and hands Δ to the
// filter when it changed; later physics steps on a still nominal leave it.
TEST(ActionManagerTest, PostureDeltaIntegratesTheActionAtDecisions) {
  std::vector<float> const nominal{0.01f, 2.0f, 1.0f};
  for (bool const absolute : {false, true}) {
    PostureRecorder* recorder = nullptr;
    ActionManager manager = PostureManager(recorder);
    manager.AddPosture(
        0,
        {0.5, 0.25},
        absolute,
        [&nominal] { return mochi::Span<float const>{nominal.data(), nominal.size()}; },
        0.005);
    std::vector<std::vector<real>> inputs{std::vector<real>(7, 0)};
    manager.Reset({inputs.data(), inputs.size()}, Joints());

    std::vector<float> const first{1.0f, -1.0f};
    manager.Process({first.data(), first.size()}, 0, kNoCurrent, {inputs.data(), inputs.size()});
    manager.Substep({first.data(), first.size()}, 0, kNoCurrent, {inputs.data(), inputs.size()}, 1);
    std::vector<float> const second{1.0f, 2.0f};
    manager.Process({second.data(), second.size()}, 1, kNoCurrent, {inputs.data(), inputs.size()});
    manager.Process({second.data(), second.size()}, 2, kNoCurrent, {inputs.data(), inputs.size()});

    ASSERT_EQ(recorder->offsets.size(), absolute ? 2u : 3u)
        << "a decision that leaves Δ hands nothing";
    EXPECT_EQ(recorder->offsets[0], (std::vector<real>{0.5f, -0.25f}));
    EXPECT_EQ(
        recorder->offsets[1], (std::vector<real>{absolute ? 0.5f : 1.0f, absolute ? 0.5f : 0.25f}));
    EXPECT_EQ(recorder->nominals[1], (std::vector<real>{2.0f, 1.0f}));
  }
}

// With a nominal stream, Δ moves only at the decision; the nominal follows the stream before each
// physics step, interpolated between its samples.
TEST(ActionManagerTest, PostureDeltaFollowsTheNominalStreamEachPhysicsStep) {
  constexpr float kGrid = 0.0078125f;
  // Samples (dof 0, dof 1): (2, 1), (6, 3), (10, 5), one grid step apart.
  std::vector<float> const stream{kGrid, 2.0f, 1.0f, 6.0f, 3.0f, 10.0f, 5.0f};
  PostureRecorder* recorder = nullptr;
  ActionManager manager = PostureManager(recorder);
  manager.AddPosture(
      0,
      {0.25, 0.5},
      false,
      [&stream] { return mochi::Span<float const>{stream.data(), stream.size()}; },
      kGrid / 2);
  EXPECT_TRUE(manager.TakesSubsteps());
  std::vector<std::vector<real>> inputs{std::vector<real>(7, 0)};
  manager.Reset({inputs.data(), inputs.size()}, Joints());

  std::vector<float> const action{-1.0f, 1.0f};
  std::vector<real> const delta{-0.25f, 0.5f};
  manager.Process({action.data(), action.size()}, 0, kNoCurrent, {inputs.data(), inputs.size()});
  for (int substep = 1; substep <= 2; ++substep) {
    manager.Substep(
        {action.data(), action.size()}, 0, kNoCurrent, {inputs.data(), inputs.size()}, substep);
  }
  ASSERT_EQ(recorder->offsets.size(), 3u);
  for (std::vector<real> const& offset : recorder->offsets) {
    EXPECT_EQ(offset, delta);
  }
  EXPECT_EQ(recorder->nominals[0], (std::vector<real>{2.0f, 1.0f}));
  EXPECT_NEAR(recorder->nominals[1][0], 4.0f, 1e-6f);
  EXPECT_NEAR(recorder->nominals[1][1], 2.0f, 1e-6f);
  EXPECT_NEAR(recorder->nominals[2][0], 6.0f, 1e-6f);
  EXPECT_NEAR(recorder->nominals[2][1], 3.0f, 1e-6f);
}

// A stream writes its pose before every physics step (in the input's frame through toInput): the
// last pose at or before the step's time.
TEST(ActionManagerTest, AStreamWritesTheTcpPoseEachPhysicsStep) {
  constexpr float kGrid = 0.01f;
  // Two poses one grid step apart: x from 0 to 0.1, the rotation from identity to 90° about z.
  float const s = std::sqrt(0.5f);
  std::vector<float> const stream{
      kGrid, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f, s, s};
  ActionManager manager;
  manager.AddStream(
      0,
      [&stream] { return mochi::Span<float const>{stream.data(), stream.size()}; },
      [](mochi::TransformRT const& pose) {
        return mochi::TransformRT{
            pose.GetRotation(), pose.GetTranslation() + mochi::Real3{0.0f, 0.0f, 1.0f}};
      },
      kGrid / 2);
  EXPECT_TRUE(manager.TakesSubsteps());
  std::vector<std::vector<real>> inputs{std::vector<real>(7, 0)};
  manager.Process({}, 0, kNoCurrent, {inputs.data(), inputs.size()});
  EXPECT_NEAR(inputs[0][2], 1.0f, 1e-6f) << "toInput maps the pose";
  for (int substep = 0; substep <= 2; ++substep) {
    manager.Substep({}, 0, kNoCurrent, {inputs.data(), inputs.size()}, substep);
    bool const second = substep == 2;
    EXPECT_NEAR(inputs[0][0], second ? 0.1f : 0.0f, 1e-6f) << substep;
    EXPECT_NEAR(inputs[0][5], second ? s : 0.0f, 1e-6f) << substep;
    EXPECT_NEAR(inputs[0][6], second ? s : 1.0f, 1e-6f) << substep;
  }
}

// A diff_ik filter whose IK update is refused (a joint position that is not finite, as a physics
// step that blew up gives) holds the last reference at rest, here the reset's joints, instead of
// writing a reference it does not have; the next finite update streams again.
TEST(ActionFiltersTest, ADiffIkHoldsItsReferenceAtRestWhenTheIkRefusesAnUpdate) {
  control::JointSpaceIkConfig config;
  config.ik.solveRate = 500.0;
  control::BindIkTasks(config, {"lower"});
  std::string error;
  std::unique_ptr<control::IkReferenceGenerator> generator =
      control::IkReferenceGenerator::Create(TwoJointArm(), config, error);
  ASSERT_NE(generator, nullptr) << error;
  std::unique_ptr<ActionFilter> const ik =
      MakeDiffIkFilter(std::move(generator), pinocchio::SE3::Identity(), kDofs);
  std::vector<real> const goal{0.1f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f};
  std::vector<real> const positions{0.0f, std::numeric_limits<real>::quiet_NaN(), 0.0f, -0.5f};
  JointState const blownUp{
      {positions.data(), positions.size()}, {kVelocities.data(), kVelocities.size()}};
  ik->Reset({goal.data(), goal.size()}, Joints());

  Reference out;
  ik->Apply({goal.data(), goal.size()}, blownUp, 0.002, out.Out());
  EXPECT_EQ(out.positions, (std::vector<real>{kPositions[1], kPositions[3]}));
  EXPECT_EQ(out.velocities, (std::vector<real>{0.0f, 0.0f}));
  EXPECT_EQ(out.accelerations, (std::vector<real>{0.0f, 0.0f}));

  ik->Apply({goal.data(), goal.size()}, Joints(), 0.002, out.Out());
  for (int i = 0; i < 2; ++i) {
    EXPECT_TRUE(std::isfinite(out.positions[i]) && std::isfinite(out.velocities[i]));
  }
}

// A model with passive joints (e.g. an arm carrying a hand) solves cleanly in both DiffIkFilter
// and JointQpFilter when passiveDofs are bound: solves > 0, failedSolves[InvalidState] == 0,
// ToolPose on finger_link responds to the passive joint (catching wrong passive indices), DiffIK
// moves the arm toward a reachable shifted TCP goal, and wrong passive-DOF counts are refused.
TEST(ActionFiltersTest, DiffIkAndJointQpWithPassiveDofsSolveAndTrack) {
  control::RobotModelConfig modelCfg;
  modelCfg.urdf = R"(<robot name="arm_with_hand">
  <link name="base"/>
  <link name="upper">
    <inertial><origin xyz="0 0 0.15"/><mass value="1"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <link name="lower">
    <inertial><origin xyz="0 0 0.15"/><mass value="1"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <link name="finger_link">
    <inertial><origin xyz="0 0 0.05"/><mass value="0.1"/>
      <inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="50" velocity="3"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="lower"/><origin xyz="0 0 0.3"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="50" velocity="3"/>
  </joint>
  <joint name="finger" type="revolute">
    <parent link="lower"/><child link="finger_link"/><origin xyz="0 0 0.3"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="5" velocity="5"/>
  </joint>
</robot>)";
  modelCfg.controlledJoints = {"shoulder", "elbow"};
  modelCfg.passiveJoints = {"finger"};
  std::string error;
  std::shared_ptr<control::RobotModel const> const model =
      control::RobotModel::Create(modelCfg, error);
  ASSERT_NE(model, nullptr) << error;
  ASSERT_EQ(model->PassiveCount(), 1);
  // Put TCP on finger_link (below the passive finger joint) so wrong passive indices fail!
  std::optional<control::FrameId> const tcp = model->FindFrame("finger_link");
  ASSERT_TRUE(tcp.has_value());

  std::vector<int> const passiveDofs{2};
  std::vector<real> q{0.0f, 0.25f, 0.60f, -0.5f};
  std::vector<real> dq{0.0f, 0.0f, 0.0f, 0.0f};
  JointState const state{{q.data(), q.size()}, {dq.data(), dq.size()}};
  auto const invalid = static_cast<std::size_t>(control::Status::InvalidState);

  // Passive-size mismatches must be refused loudly by BOTH MakeDiffIkFilter and MakeJointQpFilter.
  control::JointSpaceIkConfig ikCfg;
  ikCfg.ik.solveRate = 500.0;
  control::BindIkTasks(ikCfg, {"finger_link"});
  control::JointQpConfig const badQpCfg = TwoJointQpConfig(false, false);
  for (std::vector<int> const& badPassive : {std::vector<int>{}, std::vector<int>{2, 2}}) {
    auto badGen = control::IkReferenceGenerator::Create(model, ikCfg, error);
    ASSERT_NE(badGen, nullptr) << error;
    EXPECT_EQ(
        MakeDiffIkFilter(
            std::move(badGen), pinocchio::SE3::Identity(), kDofs, model, *tcp, badPassive),
        nullptr);
    auto badQp = control::JointQp::Create(model, badQpCfg, error);
    ASSERT_NE(badQp, nullptr) << error;
    EXPECT_EQ(MakeJointQpFilter(std::move(badQp), kDofs, {}, false, badPassive), nullptr);
  }

  // DiffIkFilter with passive DOFs: ToolPose on finger_link responds to q[2], IK solves Ok, and
  // arm moves toward target.
  std::unique_ptr<control::IkReferenceGenerator> gen =
      control::IkReferenceGenerator::Create(model, ikCfg, error);
  ASSERT_NE(gen, nullptr) << error;
  std::unique_ptr<ActionFilter> const diffIk =
      MakeDiffIkFilter(std::move(gen), pinocchio::SE3::Identity(), kDofs, model, *tcp, passiveDofs);
  ASSERT_NE(diffIk, nullptr);

  std::array<real, 7> startPose{};
  ASSERT_TRUE(diffIk->ToolPose({{q.data(), q.size()}, {}}, {startPose.data(), startPose.size()}));
  std::vector<real> qZeroFinger = q;
  qZeroFinger[2] = 0.0f;
  std::array<real, 7> zeroFingerPose{};
  ASSERT_TRUE(diffIk->ToolPose(
      {{qZeroFinger.data(), qZeroFinger.size()}, {}},
      {zeroFingerPose.data(), zeroFingerPose.size()}));
  // Rotating the passive x-axis finger joint by 0.6 rad changes finger_link's quaternion x.
  EXPECT_GT(std::abs(startPose[3] - zeroFingerPose[3]), 0.2f);

  std::vector<real> targetPose(startPose.begin(), startPose.end());
  targetPose[0] += 0.05f;
  diffIk->Reset({startPose.data(), startPose.size()}, state);
  Reference out;
  for (int step = 0; step < 25; ++step) {
    diffIk->Apply({targetPose.data(), targetPose.size()}, state, 0.002, out.Out());
  }
  ActionFilterFallbacks const ikDiag = diffIk->Fallbacks();
  EXPECT_EQ(ikDiag.solves, 25U);
  EXPECT_EQ(ikDiag.failedSolves[invalid], 0U);
  std::optional<IkConditioning> const cond = diffIk->Conditioning();
  ASSERT_TRUE(cond.has_value());
  ASSERT_EQ(cond->sigma.size(), 4U);
  // A 2-DOF arm cannot span 3D translation; its 3rd translational singular value is 0 (never OOB).
  EXPECT_DOUBLE_EQ(cond->sigma[0], 0.0);
  double const move = std::hypot(out.positions[0] - q[1], out.positions[1] - q[3]);
  EXPECT_GT(move, 1e-2) << "DiffIK with passive DOFs must move toward a reachable target";

  // JointQpFilter with passive DOFs: solves Ok and tracks goal without faulting.
  control::JointQpConfig const qpCfg = TwoJointQpConfig(false, false);
  std::unique_ptr<control::JointQp> qp = control::JointQp::Create(model, qpCfg, error);
  ASSERT_NE(qp, nullptr) << error;
  std::unique_ptr<ActionFilter> const qpFilter =
      MakeJointQpFilter(std::move(qp), kDofs, {}, false, passiveDofs);
  ASSERT_NE(qpFilter, nullptr);
  std::vector<real> const qpStart{q[1], q[3]};
  std::vector<real> const qpGoal{q[1] + 0.2f, q[3] - 0.1f};
  qpFilter->Reset({qpStart.data(), qpStart.size()}, state);
  for (int step = 0; step < 50; ++step) {
    qpFilter->Apply({qpGoal.data(), qpGoal.size()}, state, 0.002, out.Out());
  }
  EXPECT_FALSE(qpFilter->Failed());
  EXPECT_GT(qpFilter->Fallbacks().solves, 0U);
  EXPECT_EQ(qpFilter->Fallbacks().failedSolves[invalid], 0U);
  EXPECT_GT(out.positions[0], q[1] + 1e-3f);
}

TEST(ActionFiltersTest, SharedModelCreateArmIkRefusesMissingTcpFrameWhenTcpHasOffset) {
  std::shared_ptr<control::RobotModel const> const model = TwoJointArm();
  auto const tempDir =
      mochi::CreateTempDirectory("superdex_action_filters_ik_spec", mochi::ErrorAssert{});
  std::filesystem::path const specPath = tempDir.Path() / "ik_spec.json";
  {
    std::ofstream out{specPath};
    ASSERT_TRUE(out.is_open());
    out << R"({
      "effort_limit_scale": 0.9, "hold_stiffness": 100, "hold_damping": 20,
      "jsc": {
        "feedback_law": "inverse_dynamics", "kp": 400, "kd": 40,
        "velocity_feed_forward": true, "acceleration_feed_forward": false,
        "setpoint_mode": true,
        "filter": {"max_velocity": 1, "max_acceleration": 2, "max_jerk": 10},
        "ik": {
          "solve_rate": 500, "velocity_hold": "first_order", "damping": 1e-6,
          "gain": 10, "position_weight": [1, 1, 1], "orientation_weight": [0, 0, 0],
          "joint_limits": {"mode": "damper", "margin": 0.1, "influence": 0.1, "stop_distance": 0.0025},
          "reference_velocity_cutoff": 10,
          "target_filter": {
            "max_linear_velocity": [1, 1, 1], "max_linear_acceleration": [5, 5, 5],
            "max_linear_jerk": [200, 200, 200], "max_angular_velocity": [2.5, 2.5, 2.5],
            "max_angular_acceleration": [17, 17, 17], "max_angular_jerk": [1000, 1000, 1000]
          }
        }
      }
    })";
  }

  RobotRoles roles;
  roles.name = "arm";
  roles.baseLink = "base";
  roles.toolLink = "lower";
  roles.armJoints = {"shoulder", "elbow"};
  roles.armControllers["ik_jsc"] = specPath.string();
  roles.tcp = RobotFrame{.link = "lower", .offset = {0.0f, 0.0f, 0.1f}};

  superdex::robotics::BotPrefab emptyPrefab;
  ArmIk armIk;
  std::string err;
  EXPECT_FALSE(CreateArmIk(roles, emptyPrefab, "", 500, armIk, err, model));
  EXPECT_NE(err.find("non-identity TCP"), std::string::npos) << err;

  // With identity TCP offset/rotation, falling back to tcp.link is exact and succeeds.
  roles.tcp = RobotFrame{.link = "lower", .offset = {0.0f, 0.0f, 0.0f}};
  err.clear();
  EXPECT_TRUE(CreateArmIk(roles, emptyPrefab, "", 500, armIk, err, model)) << err;
}

} // namespace
