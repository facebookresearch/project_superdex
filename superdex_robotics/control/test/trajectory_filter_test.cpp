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

#include <superdex/control/joint_trajectory_filter.h>
#include <superdex/control/pose_trajectory_filter.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/explog.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace superdex::control {
namespace {

constexpr double kTick = 1e-3;

JointReference JointRest(Eigen::VectorXd const& position) {
  return {
      position, Eigen::VectorXd::Zero(position.size()), Eigen::VectorXd::Zero(position.size()), {}};
}

TEST(JointTrajectoryFilterTest, SampleSizesTheReferenceToTheJointCount) {
  JointTrajectoryFilterConfig config;
  config.maxVelocity = Eigen::Vector2d::Constant(1.0);
  config.maxAcceleration = Eigen::Vector2d::Constant(3.0);
  config.maxJerk = Eigen::Vector2d::Constant(20.0);
  auto filter = JointTrajectoryFilter::Create(config);
  ASSERT_NE(filter, nullptr);
  filter->Reset(JointRest(Eigen::Vector2d{0.1, -0.2}), 0.0);

  for (Eigen::Index size : {0, 5}) {
    JointReference sample = JointRest(Eigen::VectorXd::Zero(size));
    filter->Sample(1.0, sample);
    EXPECT_TRUE(sample.position.isApprox(Eigen::Vector2d{0.1, -0.2}));
    EXPECT_EQ(sample.velocity.size(), 2);
    EXPECT_EQ(sample.acceleration.size(), 2);
  }
}

TEST(JointTrajectoryFilterTest, RetargetMidMotionStaysContinuousWithinLimitsAndArrives) {
  JointTrajectoryFilterConfig config;
  config.maxVelocity = Eigen::Vector3d{1.0, 0.5, 2.0};
  config.maxAcceleration = Eigen::Vector3d{3.0, 2.0, 4.0};
  config.maxJerk = Eigen::Vector3d{20.0, 10.0, 30.0};
  auto filter = JointTrajectoryFilter::Create(config);
  ASSERT_NE(filter, nullptr);

  filter->Reset(JointRest(Eigen::Vector3d{0.0, 0.2, -0.3}), 0.0);
  ASSERT_EQ(filter->SetGoal(Eigen::Vector3d{1.0, -0.4, 0.5}, 0.0), Status::Ok);
  double const retargetTime = 0.4;
  Eigen::Vector3d const goal{-0.5, 0.3, 0.9};

  JointReference previous = JointRest(Eigen::Vector3d::Zero());
  JointReference sample = previous;
  filter->Sample(0.0, previous);
  TrajectoryId const firstPlan = filter->ActivePlan().id;
  double worstJerkExcess = 0.0;
  for (double t = kTick; t < 6.0; t += kTick) {
    if (std::abs(t - retargetTime) < kTick / 2) {
      ASSERT_EQ(filter->SetGoal(goal, t), Status::Ok);
      EXPECT_NE(filter->ActivePlan().id, firstPlan);
    }
    filter->Sample(t, sample);
    EXPECT_TRUE((sample.velocity.cwiseAbs().array() <= config.maxVelocity.array() + 1e-9).all());
    EXPECT_TRUE(
        (sample.acceleration.cwiseAbs().array() <= config.maxAcceleration.array() + 1e-9).all());
    Eigen::Vector3d const jerk = (sample.acceleration - previous.acceleration) / kTick;
    worstJerkExcess = std::max(worstJerkExcess, (jerk.cwiseAbs() - config.maxJerk).maxCoeff());
    // Continuity, including across the retarget: one tick changes the state by at most what the
    // limits allow.
    EXPECT_LE((sample.position - previous.position).cwiseAbs().maxCoeff(), 2.0 * kTick * 2.0);
    EXPECT_LE((sample.velocity - previous.velocity).cwiseAbs().maxCoeff(), 4.0 * kTick + 1e-9);
    previous = sample;
  }
  EXPECT_LE(worstJerkExcess, 1e-6);
  EXPECT_TRUE(sample.position.isApprox(goal, 1e-9));
  EXPECT_LT(sample.velocity.norm(), 1e-9);
  EXPECT_EQ(sample.trajectoryId, filter->ActivePlan().id);
}

FrameReference PoseRest(pinocchio::SE3 const& pose) {
  FrameReference reference;
  reference.pose = pose;
  return reference;
}

pinocchio::SE3 MakePose(Eigen::Vector3d const& axisAngle, Eigen::Vector3d const& translation) {
  return {pinocchio::exp3(axisAngle), translation};
}

/* How far one axis travels braking from speed v with zero acceleration under the acceleration
   and jerk limits a and j: a symmetric jerk-limited deceleration, v^2 / 2a + v a / 2j when v
   reaches a^2 / j, else v sqrt(v / j) (the acceleration limit never reached). */
double BrakingDistance(double v, double a, double j) {
  return v >= a * a / j ? v * v / (2.0 * a) + v * a / (2.0 * j) : v * std::sqrt(v / j);
}

// The stop point is where the reference comes to rest braking now, each joint on its own: from a
// state moving at 2, -1 and 0.1 rad/s it lies each joint's own braking distance ahead (with and
// without reaching the acceleration limit), and at rest it is the position itself. It is not the
// active goal.
TEST(JointTrajectoryFilterTest, StopPositionIsWhereEachJointComesToRestBrakingNow) {
  JointTrajectoryFilterConfig config;
  config.maxVelocity = Eigen::Vector3d{2.5, 1.5, 1.0};
  config.maxAcceleration = Eigen::Vector3d{5.0, 4.0, 5.0};
  config.maxJerk = Eigen::Vector3d{100.0, 50.0, 100.0};
  auto filter = JointTrajectoryFilter::Create(config);
  ASSERT_NE(filter, nullptr);
  Eigen::Vector3d const position{0.1, -0.2, 0.3};
  Eigen::Vector3d const velocity{2.0, -1.0, 0.1};
  filter->Reset({position, velocity, Eigen::Vector3d::Zero(), {}}, 1.0);

  Eigen::VectorXd stop = Eigen::VectorXd::Zero(3);
  ASSERT_EQ(filter->StopPosition(1.0, stop), Status::Ok);
  EXPECT_NEAR(stop[0], 0.1 + BrakingDistance(2.0, 5.0, 100.0), 1e-9);
  EXPECT_NEAR(stop[1], -0.2 - BrakingDistance(1.0, 4.0, 50.0), 1e-9);
  EXPECT_NEAR(stop[2], 0.3 + BrakingDistance(0.1, 5.0, 100.0), 1e-9);

  filter->Reset(JointRest(position), 2.0);
  ASSERT_EQ(filter->SetGoal(Eigen::Vector3d{3.0, -3.0, 2.0}, 2.0), Status::Ok);
  ASSERT_EQ(filter->StopPosition(2.0, stop), Status::Ok);
  EXPECT_TRUE(stop.isApprox(position, 1e-12));
  ASSERT_EQ(filter->StopPosition(2.5, stop), Status::Ok);
  JointReference now = JointRest(Eigen::Vector3d::Zero());
  filter->Sample(2.5, now);
  EXPECT_TRUE(((stop - now.position).array() * now.velocity.array() > 0.0).all())
      << "ahead of the reference in its direction of motion";
  EXPECT_GT((filter->ActivePlan().targetPosition - stop).cwiseAbs().minCoeff(), 0.5)
      << "not the active goal";
  Eigen::VectorXd wrong = Eigen::VectorXd::Zero(2);
  EXPECT_EQ(filter->StopPosition(2.5, wrong), Status::InvalidGoal);
}

// The stop pose brakes translation along each axis and the rotation vector relative to the
// orientation now, each axis on its own: moving at 0.5 m/s along x while turning at 1 rad/s about
// z, it lies each one's braking distance ahead.
TEST(PoseTrajectoryFilterTest, StopPoseIsWhereThePoseComesToRestBrakingNow) {
  PoseTrajectoryFilterConfig const config;
  auto filter = PoseTrajectoryFilter::Create(config);
  ASSERT_NE(filter, nullptr);
  FrameReference start;
  start.pose.translation() = Eigen::Vector3d{0.1, 0.2, 0.3};
  start.pose.rotation() = pinocchio::exp3(Eigen::Vector3d{0.0, 0.0, 0.4});
  start.twist << 0.5, 0.0, 0.0, 0.0, 0.0, 1.0;
  filter->Reset(start, 0.0);

  pinocchio::SE3 stop;
  ASSERT_EQ(filter->StopPose(0.0, stop), Status::Ok);
  double const linear =
      BrakingDistance(0.5, config.maxLinearAcceleration[0], config.maxLinearJerk[0]);
  double const angular =
      BrakingDistance(1.0, config.maxAngularAcceleration[2], config.maxAngularJerk[2]);
  EXPECT_TRUE(stop.translation().isApprox(Eigen::Vector3d{0.1 + linear, 0.2, 0.3}, 1e-9));
  EXPECT_TRUE(
      pinocchio::log3(start.pose.rotation().transpose() * stop.rotation())
          .isApprox(Eigen::Vector3d{0.0, 0.0, angular}, 1e-9));

  filter->Reset(FrameReference{.pose = start.pose}, 1.0);
  ASSERT_EQ(filter->StopPose(1.0, stop), Status::Ok);
  EXPECT_TRUE(stop.isApprox(start.pose, 1e-12));
}

TEST(PoseTrajectoryFilterTest, FromRestRotationAndTranslationFinishTogetherAlongOneAxis) {
  // Angular limits proportional to the linear ones keep the plan on the straight line and geodesic.
  PoseTrajectoryFilterConfig proportional;
  proportional.maxAngularVelocity = proportional.maxLinearVelocity * 4.0;
  proportional.maxAngularAcceleration = proportional.maxLinearAcceleration * 4.0;
  proportional.maxAngularJerk = proportional.maxLinearJerk * 4.0;
  auto filter = PoseTrajectoryFilter::Create(proportional);
  ASSERT_NE(filter, nullptr);
  pinocchio::SE3 const start = MakePose({0.2, -0.1, 0.3}, {0.4, 0.0, 0.3});
  pinocchio::SE3 const target = MakePose({-0.4, 0.5, 0.1}, {0.5, 0.05, 0.25});
  filter->Reset(PoseRest(start), 0.0);
  ASSERT_EQ(filter->SetGoal(target, 0.0), Status::Ok);
  double const duration = filter->ActivePlan().duration;
  ASSERT_GT(duration, 0.1);

  Eigen::Vector3d const axis =
      pinocchio::log3(start.rotation().transpose() * target.rotation()).normalized();
  FrameReference sample;
  for (double t = kTick; t < duration; t += 0.05) {
    filter->Sample(t, sample);
    // Both components still moving until the end: neither finishes early.
    EXPECT_GT(sample.twist.head<3>().norm(), 1e-6) << t;
    EXPECT_GT(sample.twist.tail<3>().norm(), 1e-6) << t;
    // Rotation stays on the start-to-target geodesic.
    Eigen::Vector3d const theta =
        pinocchio::log3(start.rotation().transpose() * sample.pose.rotation());
    EXPECT_LT(theta.cross(axis).norm(), 1e-9) << t;

    // The reported twist and acceleration are the derivatives of the reported pose.
    double const h = 1e-4;
    FrameReference before;
    FrameReference after;
    filter->Sample(t - h, before);
    filter->Sample(t + h, after);
    Vector6d numericTwist;
    numericTwist << (after.pose.translation() - before.pose.translation()) / (2 * h),
        pinocchio::log3(after.pose.rotation() * before.pose.rotation().transpose()) / (2 * h);
    // The central difference itself errs by up to jerk * h^2 / 6 per axis.
    EXPECT_LT((sample.twist - numericTwist).norm(), proportional.maxAngularJerk.maxCoeff() * h * h)
        << t;
    Vector6d const numericAcceleration = (after.twist - before.twist) / (2 * h);
    EXPECT_LT((sample.acceleration - numericAcceleration).norm(), 1e-4) << t;
  }
  filter->Sample(duration, sample);
  EXPECT_TRUE(sample.pose.isApprox(target, 1e-9));
}

TEST(PoseTrajectoryFilterTest, NewLimitsShapeTheNextGoalAndKeepTheActiveTrajectory) {
  auto filter = PoseTrajectoryFilter::Create(PoseTrajectoryFilterConfig{});
  ASSERT_NE(filter, nullptr);
  pinocchio::SE3 const start = MakePose({0.0, 0.0, 0.0}, {0.4, 0.0, 0.3});
  pinocchio::SE3 const target = MakePose({0.0, 0.0, 0.0}, {0.6, 0.1, 0.3});
  filter->Reset(PoseRest(start), 0.0);
  ASSERT_EQ(filter->SetGoal(target, 0.0), Status::Ok);
  double const duration = filter->ActivePlan().duration;
  FrameReference before;
  filter->Sample(0.5 * duration, before);

  PoseTrajectoryFilterConfig slower;
  slower.maxLinearVelocity /= 2.0;
  ASSERT_EQ(filter->SetLimits(slower), Status::Ok);
  FrameReference after;
  filter->Sample(0.5 * duration, after);
  EXPECT_TRUE(after.pose.isApprox(before.pose, 1e-12)) << "the active trajectory is kept";

  filter->Reset(PoseRest(start), 0.0);
  ASSERT_EQ(filter->SetGoal(target, 0.0), Status::Ok);
  EXPECT_GT(filter->ActivePlan().duration, 1.2 * duration);

  slower.maxLinearJerk[2] = 0.0;
  EXPECT_EQ(filter->SetLimits(slower), Status::InvalidConfig);
}

TEST(PoseTrajectoryFilterTest, RetargetWhileRotatingKeepsTwistAndAccelerationContinuous) {
  auto filter = PoseTrajectoryFilter::Create(PoseTrajectoryFilterConfig{});
  ASSERT_NE(filter, nullptr);
  filter->Reset(PoseRest(MakePose({0.0, 0.0, 0.0}, {0.3, 0.0, 0.3})), 0.0);
  ASSERT_EQ(filter->SetGoal(MakePose({0.0, 0.0, 1.2}, {0.4, 0.1, 0.3}), 0.0), Status::Ok);

  double const retargetTime = 0.5;
  FrameReference beforeRetarget;
  filter->Sample(retargetTime, beforeRetarget);
  ASSERT_GT(beforeRetarget.twist.tail<3>().norm(), 0.1);
  ASSERT_EQ(
      filter->SetGoal(MakePose({0.9, -0.3, 0.2}, {0.35, -0.05, 0.4}), retargetTime), Status::Ok);
  FrameReference afterRetarget;
  filter->Sample(retargetTime, afterRetarget);

  EXPECT_TRUE(afterRetarget.pose.isApprox(beforeRetarget.pose, 1e-12));
  EXPECT_TRUE(afterRetarget.twist.isApprox(beforeRetarget.twist, 1e-9));
  EXPECT_LT((afterRetarget.acceleration - beforeRetarget.acceleration).norm(), 1e-3);
}

PoseTrajectoryFilterConfig UnevenLinearLimits() {
  PoseTrajectoryFilterConfig config;
  config.maxLinearVelocity = Eigen::Vector3d{0.2, 0.8, 0.5};
  config.maxLinearAcceleration = Eigen::Vector3d{1.0, 4.0, 2.5};
  config.maxLinearJerk = Eigen::Vector3d{20.0, 80.0, 50.0};
  return config;
}

TEST(PoseTrajectoryFilterTest, LimitFrameShapesTranslationAsTheFilterWouldInThatFrame) {
  // The filter in the root, limits along the frame's axes, equals the plain filter run in the frame
  // and mapped to the root: pose, twist, acceleration and plan, across a retarget mid-move.
  PoseTrajectoryFilterConfig const config = UnevenLinearLimits();
  pinocchio::SE3 const rootFromFrame(
      pinocchio::exp3(Eigen::Vector3d{0.893, -0.175, 0.463}), Eigen::Vector3d{0.1, -0.4, 0.6});
  auto inFrame = PoseTrajectoryFilter::Create(config);
  auto inRoot = PoseTrajectoryFilter::Create(config, rootFromFrame.rotation());
  ASSERT_NE(inFrame, nullptr);
  ASSERT_NE(inRoot, nullptr);
  pinocchio::SE3 const start = MakePose({0.1, 0.0, -0.2}, {0.4, 0.0, 0.3});
  pinocchio::SE3 const target = MakePose({-0.3, 0.2, 0.1}, {0.55, 0.12, 0.2});
  pinocchio::SE3 const retarget = MakePose({0.2, -0.1, 0.4}, {0.35, -0.08, 0.38});
  inFrame->Reset(PoseRest(start), 0.0);
  inRoot->Reset(PoseRest(rootFromFrame * start), 0.0);
  ASSERT_EQ(inFrame->SetGoal(target, 0.0), Status::Ok);
  ASSERT_EQ(inRoot->SetGoal(rootFromFrame * target, 0.0), Status::Ok);
  double const retargetTime = 0.4;
  ASSERT_EQ(inFrame->SetGoal(retarget, retargetTime), Status::Ok);
  ASSERT_EQ(inRoot->SetGoal(rootFromFrame * retarget, retargetTime), Status::Ok);

  Eigen::Matrix3d const rotation = rootFromFrame.rotation();
  auto const toRoot = [&rotation](Vector6d const& value) {
    Vector6d out;
    out << rotation * value.head<3>(), rotation * value.tail<3>();
    return out;
  };
  PosePlanRecord const& framePlan = inFrame->ActivePlan();
  PosePlanRecord const& rootPlan = inRoot->ActivePlan();
  EXPECT_NEAR(rootPlan.duration, framePlan.duration, 1e-12);
  EXPECT_TRUE(rootPlan.startPose.isApprox(rootFromFrame * framePlan.startPose, 1e-12));
  EXPECT_TRUE(rootPlan.targetPose.isApprox(rootFromFrame * framePlan.targetPose, 1e-12));
  EXPECT_LT((rootPlan.startTwist - toRoot(framePlan.startTwist)).norm(), 1e-12);
  EXPECT_LT((rootPlan.startAcceleration - toRoot(framePlan.startAcceleration)).norm(), 1e-9);

  FrameReference frameSample;
  FrameReference rootSample;
  for (double t = 0.0; t <= retargetTime + framePlan.duration + 0.1; t += 0.01) {
    inFrame->Sample(t, frameSample);
    inRoot->Sample(t, rootSample);
    EXPECT_TRUE(rootSample.pose.isApprox(rootFromFrame * frameSample.pose, 1e-12)) << t;
    EXPECT_LT((rootSample.twist - toRoot(frameSample.twist)).norm(), 1e-12) << t;
    EXPECT_LT((rootSample.acceleration - toRoot(frameSample.acceleration)).norm(), 1e-9) << t;
  }
  EXPECT_TRUE(rootSample.pose.isApprox(rootFromFrame * retarget, 1e-9));
}

TEST(PoseTrajectoryFilterTest, IdentityLimitFrameIsExactlyTheRootFilter) {
  PoseTrajectoryFilterConfig const config = UnevenLinearLimits();
  auto plain = PoseTrajectoryFilter::Create(config);
  auto identity = PoseTrajectoryFilter::Create(config, Eigen::Matrix3d::Identity());
  ASSERT_NE(identity, nullptr);
  for (PoseTrajectoryFilter* filter : {plain.get(), identity.get()}) {
    filter->Reset(PoseRest(MakePose({0.1, 0.0, -0.2}, {0.4, 0.0, 0.3})), 0.0);
    ASSERT_EQ(filter->SetGoal(MakePose({-0.3, 0.2, 0.1}, {0.55, 0.12, 0.2}), 0.0), Status::Ok);
  }
  FrameReference a;
  FrameReference b;
  for (double t = 0.0; t < plain->ActivePlan().duration + 0.05; t += 0.01) {
    plain->Sample(t, a);
    identity->Sample(t, b);
    EXPECT_TRUE(a.pose.translation() == b.pose.translation()) << t;
    EXPECT_TRUE(a.pose.rotation() == b.pose.rotation()) << t;
    EXPECT_TRUE(a.twist == b.twist) << t;
    EXPECT_TRUE(a.acceleration == b.acceleration) << t;
  }
}

TEST(PoseTrajectoryFilterTest, LimitFrameMustBeARotation) {
  PoseTrajectoryFilterConfig const config;
  Eigen::Matrix3d const reflection = Eigen::Vector3d{1.0, 1.0, -1.0}.asDiagonal();
  EXPECT_EQ(PoseTrajectoryFilter::Create(config, 2.0 * Eigen::Matrix3d::Identity()), nullptr);
  EXPECT_EQ(PoseTrajectoryFilter::Create(config, reflection), nullptr);
  Eigen::Matrix3d nonFinite = Eigen::Matrix3d::Identity();
  nonFinite(0, 1) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(PoseTrajectoryFilter::Create(config, nonFinite), nullptr);
}

} // namespace
} // namespace superdex::control
