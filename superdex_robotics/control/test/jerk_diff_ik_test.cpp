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

#include "test_robots.h"

#include <superdex/control/collision_geometry.h>
#include <superdex/control/diff_ik.h>
#include <superdex/control/jerk_diff_ik.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/explog.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::CreateOrFail;
using test::MakeState;

constexpr double kTick = 1e-3;
constexpr double kSolveRate = 200.0;
constexpr double kMaxJerk = 400.0;
constexpr double kMaxAcceleration = 8.0;
constexpr double kMargin = 0.1;

DiffIkConfig JerkConfig(double gain) {
  DiffIkConfig config;
  config.formulation = DiffIkFormulation::Jerk;
  config.solveRate = kSolveRate;
  config.tasks = {{"flange", {1, 1, 1}, {1, 1, 1}, gain}};
  config.damping = 1e-6;
  config.jointLimits.margin = Eigen::Vector3d::Constant(kMargin);
  config.jerk.maxJerk = Eigen::Vector3d::Constant(kMaxJerk);
  config.jerk.maxAcceleration = Eigen::Vector3d::Constant(kMaxAcceleration);
  return config;
}

std::unique_ptr<DiffIk> MakeIk(
    std::shared_ptr<RobotModel const> const& model,
    DiffIkConfig const& config) {
  std::string error;
  auto ik = DiffIk::Create(model, config, error);
  EXPECT_NE(ik, nullptr) << error;
  return ik;
}

pinocchio::SE3 FlangePose(
    std::shared_ptr<RobotModel const> const& model,
    Eigen::Vector3d const& q) {
  ModelWorkspace workspace{model};
  EXPECT_EQ(workspace.Update(MakeState(q, Eigen::Vector3d::Zero(), 0.0, 0.0)), Status::Ok);
  return workspace.FramePose(*model->FindFrame("flange"));
}

TEST(JerkDiffIkTest, SampleJerkSegmentIntegratesConstantJerk) {
  // The sample matches a fine forward integration of q''' = j from the segment's start.
  JerkSegment segment{
      .time = 0.0,
      .position = Eigen::Vector2d{0.3, -1.0},
      .velocity = Eigen::Vector2d{-0.5, 2.0},
      .acceleration = Eigen::Vector2d{4.0, -1.0},
      .jerk = Eigen::Vector2d{-100.0, 30.0}};
  constexpr double kTau = 5e-3;
  constexpr int kSteps = 100000;
  Eigen::VectorXd q = segment.position;
  Eigen::VectorXd v = segment.velocity;
  Eigen::VectorXd a = segment.acceleration;
  double const h = kTau / kSteps;
  for (int step = 0; step < kSteps; ++step) {
    // Exact for a linear a over the step: v gains its mean, q the integral of v.
    q += h * v + (h * h / 2.0) * a + (h * h * h / 6.0) * segment.jerk;
    v += h * a + (h * h / 2.0) * segment.jerk;
    a += h * segment.jerk;
  }
  Eigen::VectorXd position;
  Eigen::VectorXd velocity;
  Eigen::VectorXd acceleration;
  SampleJerkSegment(segment, kTau, position, velocity, acceleration);
  // 1e5 steps of roundoff.
  EXPECT_LT((position - q).norm(), 1e-10);
  EXPECT_LT((velocity - v).norm(), 1e-10);
  EXPECT_LT((acceleration - a).norm(), 1e-10);
}

TEST(JerkDiffIkTest, BrakingExtentIsThePeakOfTheBrakingSteps) {
  // The extent is the largest displacement and velocity of the braking steps sampled every 1 us,
  // and at least the stopping distance v^2 / 2A with unbounded jerk. The last start (FR3's limits)
  // brakes to -A in one step, which rounding must not leave just short of it.
  constexpr double kPeriod = 5e-3;
  constexpr int kSamples = 5000;
  struct Start {
    double v;
    double a;
    double maxAcceleration = 8.0;
    double maxJerk = 400.0;
  };
  for (Start const start : std::vector<Start>{
           {0.01, 0.0},
           {0.3, 0.0},
           {2.0, 0.0},
           {1.0, 6.0},
           {1.0, -6.0},
           {0.02, -6.0},
           {-0.1, 5.0},
           {0.5, -7.9},
           {-0.5, 1.0},
           {0.042209469415, 0.713229981551, 9.0, 4500.0}}) {
    double const kA = start.maxAcceleration;
    double const kJ = start.maxJerk;
    JerkSegment segment{
        .time = 0.0,
        .position = Eigen::VectorXd::Zero(1),
        .velocity = Eigen::VectorXd::Constant(1, start.v),
        .acceleration = Eigen::VectorXd::Constant(1, start.a),
        .jerk = Eigen::VectorXd::Zero(1)};
    double farthest = 0.0;
    double fastest = start.v;
    Eigen::VectorXd q;
    Eigen::VectorXd v;
    Eigen::VectorXd a;
    for (int step = 0; step < 400; ++step) {
      double const acceleration = segment.acceleration[0];
      segment.jerk[0] = acceleration <= -kA ? 0.0 : std::max(-kJ, (-kA - acceleration) / kPeriod);
      for (int sample = 1; sample <= kSamples; ++sample) {
        SampleJerkSegment(segment, kPeriod * sample / kSamples, q, v, a);
        farthest = std::max(farthest, q[0]);
        fastest = std::max(fastest, v[0]);
      }
      segment.position = q;
      segment.velocity = v;
      segment.acceleration = a;
    }
    JerkBrakingExtent const extent = BrakingExtent(start.v, start.a, kA, kJ, kPeriod);
    EXPECT_NEAR(extent.distance, farthest, 1e-9) << "v " << start.v << " a " << start.a;
    EXPECT_NEAR(extent.peakVelocity, fastest, 1e-9) << "v " << start.v << " a " << start.a;
    EXPECT_GE(extent.distance, std::max(start.v, 0.0) * start.v / (2.0 * kA));
  }
}

TEST(JerkDiffIkTest, BrakingJerkLeavesARestingJointAtRestAndSlowsAMovingOne) {
  // A failed solve brakes every joint; one at rest must stay there, not be pushed toward -A. A
  // moving one slows to a small residual motion within the limits, not exact rest (the stopping
  // test is the continuous-time one).
  constexpr double kPeriod = 1.0 / kSolveRate;
  EXPECT_EQ(BrakingJerk(0.0, 0.0, kMaxAcceleration, kMaxJerk, kPeriod), 0.0);
  for (double const sign : {1.0, -1.0}) {
    JerkSegment segment{
        .time = 0.0,
        .position = Eigen::VectorXd::Zero(1),
        .velocity = Eigen::VectorXd::Constant(1, sign * 0.5),
        .acceleration = Eigen::VectorXd::Constant(1, sign * 2.0),
        .jerk = Eigen::VectorXd::Zero(1)};
    Eigen::VectorXd q;
    Eigen::VectorXd v;
    Eigen::VectorXd a;
    for (int step = 0; step < 400; ++step) {
      segment.jerk[0] = BrakingJerk(
          segment.velocity[0], segment.acceleration[0], kMaxAcceleration, kMaxJerk, kPeriod);
      EXPECT_NEAR(segment.jerk[0], 0.0, kMaxJerk);
      SampleJerkSegment(segment, kPeriod, q, v, a);
      segment.position = q;
      segment.velocity = v;
      segment.acceleration = a;
      EXPECT_NEAR(segment.acceleration[0], 0.0, kMaxAcceleration + 1e-9);
    }
    EXPECT_LT(std::abs(segment.velocity[0]), 0.05) << "sign " << sign;
  }
}

TEST(JerkDiffIkTest, StreamsTheSolvedCubicWithinItsLimits) {
  // Chasing targets that jump across and past the workspace with a stiff gain: every solve is
  // feasible; the 1 kHz reference is the solved cubic (its jerk, from third differences, is
  // constant within each 5 ms segment and equals the segment's), continuous in q, v and a across
  // segments; and it never leaves the jerk, acceleration, velocity or margin bounds.
  auto const model = CreateOrFail(ArmConfig());
  auto ik = MakeIk(model, JerkConfig(40.0));
  ASSERT_NE(ik, nullptr);
  JointLimits const& limits = model->Limits();
  std::mt19937 random{7};
  std::uniform_real_distribution<double> uniform{-2.5, 2.5};
  RobotState measured =
      MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  JointReference out;
  std::vector<Eigen::Vector3d> positions;
  double worstJump = 0.0;
  Eigen::Vector3d last = measured.q;
  Eigen::Vector3d lastVelocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d lastAcceleration = Eigen::Vector3d::Zero();
  constexpr int kTicks = 6000;
  for (int tick = 0; tick < kTicks; ++tick) {
    if (tick % 500 == 0) {
      Eigen::Vector3d const goal{uniform(random), uniform(random), uniform(random)};
      ASSERT_EQ(ik->SetTarget(0, FlangePose(model, goal)), Status::Ok);
    }
    measured.time = tick * kTick;
    // The arm tracks the reference exactly, so the command state is never re-anchored.
    ASSERT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
    positions.emplace_back(out.position);
    if (tick > 0) {
      // A 1 ms step of a cubic with bounded v, a and j.
      Eigen::Vector3d const predicted =
          last + kTick * lastVelocity + (kTick * kTick / 2.0) * lastAcceleration;
      worstJump = std::max(
          worstJump, (out.position - predicted).cwiseAbs().maxCoeff() / (kTick * kTick * kTick));
    }
    last = out.position;
    lastVelocity = out.velocity;
    lastAcceleration = out.acceleration;
    EXPECT_TRUE(
        (out.position.array() >= limits.positionLower.array() + kMargin - 1e-9).all() &&
        (out.position.array() <= limits.positionUpper.array() - kMargin + 1e-9).all())
        << "tick " << tick << ": " << out.position.transpose();
    EXPECT_LE(out.velocity.cwiseAbs().maxCoeff(), limits.velocity.maxCoeff() + 1e-6);
    EXPECT_LE(out.acceleration.cwiseAbs().maxCoeff(), kMaxAcceleration + 1e-6);
    measured.q = out.position;
    measured.dq = out.velocity;
  }
  // |q(t + h) - q - h v - h^2/2 a| = h^3/6 |j| <= h^3 j_max / 6.
  EXPECT_LE(worstJump, kMaxJerk / 6.0 * (1.0 + 1e-6));
  int const ticksPerSolve = static_cast<int>(std::lround(1.0 / (kSolveRate * kTick)));
  for (size_t tick = 0; tick + 3 < positions.size(); ++tick) {
    if (tick % ticksPerSolve > static_cast<size_t>(ticksPerSolve) - 4) {
      continue;
    }
    Eigen::Vector3d const jerk = (positions[tick + 3] - 3.0 * positions[tick + 2] +
                                  3.0 * positions[tick + 1] - positions[tick]) /
        (kTick * kTick * kTick);
    ASSERT_LE(jerk.cwiseAbs().maxCoeff(), kMaxJerk * (1.0 + 1e-6) + 1e-3) << "tick " << tick;
  }
  EXPECT_EQ(ik->Diagnostics().infeasibleSolves, 0u);
  EXPECT_EQ(ik->Diagnostics().reanchors, 0u);
}

TEST(JerkDiffIkTest, StaysContinuousAtEpochTimestamps) {
  // At epoch timestamps (rounded to 2.4e-7 s) the 1 kHz reference stays one cubic: each tick's
  // acceleration is within j_max dt of the last, and its velocity is the last plus the trapezoid
  // of the two accelerations (exact for a piecewise linear a) to rounding.
  constexpr double kEpoch = 1.79e9;
  auto const model = CreateOrFail(ArmConfig());
  auto ik = MakeIk(model, JerkConfig(40.0));
  ASSERT_NE(ik, nullptr);
  RobotState measured =
      MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  measured.time = kEpoch;
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  ASSERT_EQ(ik->SetTarget(0, FlangePose(model, Eigen::Vector3d{-0.5, 0.6, -0.4})), Status::Ok);
  JointReference out;
  JointReference last;
  double worstAccelerationStep = 0.0;
  double worstVelocityDefect = 0.0;
  for (int tick = 0; tick < 1000; ++tick) {
    measured.time = kEpoch + tick * kTick;
    ASSERT_EQ(ik->Update(measured, out), Status::Ok);
    if (tick > 0) {
      worstAccelerationStep = std::max(
          worstAccelerationStep, (out.acceleration - last.acceleration).cwiseAbs().maxCoeff());
      Eigen::VectorXd const trapezoid =
          last.velocity + 0.5 * kTick * (last.acceleration + out.acceleration);
      worstVelocityDefect =
          std::max(worstVelocityDefect, (out.velocity - trapezoid).cwiseAbs().maxCoeff());
    }
    last = out;
  }
  // The tick's true duration differs from kTick by the timestamps' rounding.
  EXPECT_LE(worstAccelerationStep, kMaxJerk * (kTick + 5e-7));
  EXPECT_LE(worstVelocityDefect, kMaxAcceleration * 5e-7 + kMaxJerk * kTick * kTick);
}

TEST(JerkDiffIkTest, ConvergesToReachableTarget) {
  // A reachable target is reached (at the command state) within 2 s.
  auto const model = CreateOrFail(ArmConfig());
  auto ik = MakeIk(model, JerkConfig(20.0));
  ASSERT_NE(ik, nullptr);
  Eigen::Vector3d const goal{0.5, 0.3, -0.7};
  pinocchio::SE3 const target = FlangePose(model, goal);
  RobotState measured =
      MakeState(goal + Eigen::Vector3d{0.15, -0.1, 0.2}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  ASSERT_EQ(ik->SetTarget(0, target), Status::Ok);
  JointReference out;
  for (int tick = 0; tick <= 2000; ++tick) {
    measured.time = tick * kTick;
    ASSERT_EQ(ik->Update(measured, out), Status::Ok);
  }
  pinocchio::SE3 const pose = ik->TaskPose(0);
  EXPECT_LT((target.translation() - pose.translation()).norm(), 1e-4);
  EXPECT_LT(pinocchio::log3(target.rotation() * pose.rotation().transpose()).norm(), 1e-3);
  EXPECT_LT(ik->Velocity().norm(), 1e-3);
}

TEST(JerkDiffIkTest, StartingPastAMarginOnlyMovesBack) {
  // From a start inside joint 2's margin with the target further out, every solve stays feasible
  // and joint 2 never moves further toward its limit.
  auto const model = CreateOrFail(ArmConfig());
  auto ik = MakeIk(model, JerkConfig(20.0));
  ASSERT_NE(ik, nullptr);
  double const upper = model->Limits().positionUpper[1];
  Eigen::Vector3d const start{0.3, upper - kMargin / 2.0, 0.2};
  RobotState measured = MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  ASSERT_EQ(
      ik->SetTarget(0, FlangePose(model, Eigen::Vector3d{0.3, upper + 0.3, 0.2})), Status::Ok);
  JointReference out;
  double farthest = start[1];
  for (int tick = 0; tick < 1000; ++tick) {
    measured.time = tick * kTick;
    ASSERT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
    farthest = std::max(farthest, out.position[1]);
    measured.q = out.position;
  }
  // Within the solver's roundoff allowance.
  EXPECT_LE(farthest, start[1] + 1e-9);
}

TEST(JerkDiffIkTest, ReanchorsWhenTheArmTrailsTheCommand) {
  // A measured state held away from the command by more than the threshold moves the command
  // state onto it, and the jump is counted.
  auto const model = CreateOrFail(ArmConfig());
  DiffIkConfig config = JerkConfig(20.0);
  config.jerk.reanchorThreshold = 0.05;
  auto ik = MakeIk(model, config);
  ASSERT_NE(ik, nullptr);
  RobotState measured =
      MakeState(Eigen::Vector3d{0.1, 0.2, 0.3}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  JointReference out;
  ASSERT_EQ(ik->Update(measured, out), Status::Ok);
  measured.q[1] += 0.1;
  measured.time = 1.0 / kSolveRate;
  ASSERT_EQ(ik->Update(measured, out), Status::Ok);
  EXPECT_EQ(ik->Diagnostics().reanchors, 1u);
  EXPECT_LT((out.position - measured.q).norm(), 1e-12);
}

TEST(JerkDiffIkTest, AJointBrakingOntoItsMarginStaysOnIt) {
  // Stiff jerk limits and targets past the joint limits: joint 2 brakes onto its lower margin at
  // 0.9 a_max. Each viability bound is found without the roundoff tolerance, so the step that
  // lands on the margin leaves the next solve its hardest braking jerk; found with it, joint 2
  // ends 1e-9 past the margin and the next solve has no admissible jerk.
  auto const model = CreateOrFail(ArmConfig());
  DiffIkConfig config = JerkConfig(20.0);
  constexpr double kStiffMargin = 0.05;
  config.jointLimits.margin = Eigen::Vector3d::Constant(kStiffMargin);
  config.jerk.maxJerk = Eigen::Vector3d::Constant(5000.0);
  config.jerk.maxAcceleration = Eigen::Vector3d::Constant(10.0);
  config.jerk.targetAccelerationGain = 0.5;
  config.velocityScale = 0.9;
  auto ik = MakeIk(model, config);
  ASSERT_NE(ik, nullptr);
  std::array<Eigen::Vector3d, 3> const goals{
      Eigen::Vector3d{1.08, -1.07, -2.07},
      Eigen::Vector3d{0.60, 2.55, 1.73},
      Eigen::Vector3d{1.58, 1.22, 2.00}};
  double const margin = model->Limits().positionLower[1] + kStiffMargin;
  RobotState measured =
      MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  JointReference out;
  double nearest = std::numeric_limits<double>::infinity();
  for (int tick = 0; tick < 1200; ++tick) {
    if (tick % 400 == 0) {
      ASSERT_EQ(ik->SetTarget(0, FlangePose(model, goals.at(tick / 400))), Status::Ok);
    }
    measured.time = tick * kTick;
    ASSERT_NE(ik->Update(measured, out), Status::InvalidState);
    nearest = std::min(nearest, out.position[1] - margin);
    measured.q = out.position;
    measured.dq = out.velocity;
  }
  EXPECT_EQ(ik->Diagnostics().infeasibleSolves, 0u);
  EXPECT_LT(nearest, 1e-6);
  EXPECT_GE(nearest, 0.0);
}

TEST(JerkDiffIkTest, LateUpdatesKeepTheSegmentOnTheSolveGrid) {
  // A 1 ms loop that misses the tick before some solves calls Update 6 ms after the last solve,
  // with joint 2 pressed against its margin. The command state advances by whole periods only, so
  // the reference never samples a cubic past the period its limits cover: every solve stays
  // feasible and the reference within the margin and the acceleration bound.
  auto const model = CreateOrFail(ArmConfig());
  auto ik = MakeIk(model, JerkConfig(20.0));
  ASSERT_NE(ik, nullptr);
  double const upper = model->Limits().positionUpper[1];
  RobotState measured =
      MakeState(Eigen::Vector3d{0.3, 0.0, 0.2}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  ASSERT_EQ(
      ik->SetTarget(0, FlangePose(model, Eigen::Vector3d{0.3, upper + 0.5, 0.2})), Status::Ok);
  JointReference out;
  double farthest = -std::numeric_limits<double>::infinity();
  double largestAcceleration = 0.0;
  double offGrid = 0.0;
  for (int tick = 0; tick < 3000; ++tick) {
    if (tick % 6 == 5) {
      continue;
    }
    measured.time = tick * kTick;
    ASSERT_NE(ik->Update(measured, out), Status::InvalidState);
    double const periods = ik->Jerk()->Segment().time * kSolveRate;
    offGrid = std::max(offGrid, std::abs(periods - std::round(periods)));
    farthest = std::max(farthest, out.position[1]);
    largestAcceleration = std::max(largestAcceleration, out.acceleration.cwiseAbs().maxCoeff());
    measured.q = out.position;
    measured.dq = out.velocity;
  }
  EXPECT_GT(ik->Diagnostics().lateSolves, 0u);
  EXPECT_LT(offGrid, 1e-6);
  EXPECT_EQ(ik->Diagnostics().infeasibleSolves, 0u);
  EXPECT_GT(farthest, upper - kMargin - 1e-3);
  EXPECT_LE(farthest, upper - kMargin + 1e-9);
  EXPECT_LE(largestAcceleration, kMaxAcceleration + 1e-9);
}

/* A ball on the flange and a world ball at obstacle, as one collision pair. */
TEST(JerkDiffIkTest, JointCouplingKeepsItsMarginInBothFormulations) {
  // Driven at a target past |q2| + |q3| <= 2, joints 2 and 3 stop at the coupling's margin in both
  // formulations; without the coupling they cross the line.
  auto const model = CreateOrFail(ArmConfig());
  DiffIkJointCoupling const coupling{1, 2, 2.0, 1.0, 0.1, 0.3, 1.0};
  pinocchio::SE3 const target = FlangePose(model, Eigen::Vector3d{0.3, 1.3, 1.2});
  auto const closest = [&](DiffIkConfig const& config) {
    auto ik = MakeIk(model, config);
    RobotState measured =
        MakeState(Eigen::Vector3d{0.3, 0.2, 0.2}, Eigen::Vector3d::Zero(), 0.0, 0.0);
    EXPECT_EQ(ik->Reset(measured), Status::Ok);
    EXPECT_EQ(ik->SetTarget(0, target), Status::Ok);
    JointReference out;
    double distance = std::numeric_limits<double>::infinity();
    for (int tick = 0; tick < 3000; ++tick) {
      measured.time = tick * kTick;
      EXPECT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
      distance =
          std::min(distance, EvaluateJointCoupling(coupling, out.position, out.velocity).distance);
      measured.q = out.position;
      measured.dq = out.velocity;
    }
    return distance;
  };
  for (DiffIkFormulation const formulation :
       {DiffIkFormulation::Velocity, DiffIkFormulation::Jerk}) {
    DiffIkConfig config = JerkConfig(20.0);
    config.formulation = formulation;
    EXPECT_LT(closest(config), -0.2);
    config.jointLimits.couplings = {coupling};
    EXPECT_GT(closest(config), coupling.margin - 1e-3);
  }
}

DiffIkConfig CollisionConfig(Eigen::Vector3d const& obstacle, double influence) {
  DiffIkConfig config = JerkConfig(20.0);
  config.collision.mode = DiffIkCollisionMode::Damper;
  config.collision.safetyDistance = 0.02;
  config.collision.influenceDistance = influence;
  config.collision.maxApproachSpeed = 0.5;
  config.collision.maxActivePairs = 4;
  config.collision.geometry.bodies = {
      {.name = "ball", .frame = "flange", .radius = 0.03},
      {.name = "obstacle", .frame = "world", .start = obstacle, .end = obstacle, .radius = 0.05}};
  config.collision.geometry.pairs = {{"ball", "obstacle"}};
  return config;
}

/* The pair's gap at q, from an independent model pass. */
double Gap(
    std::shared_ptr<RobotModel const> const& model,
    Eigen::Vector3d const& q,
    Eigen::Vector3d const& obstacle) {
  pinocchio::SE3 const flange = FlangePose(model, q);
  return PrimitiveDistanceBetween(
             {.start = flange.translation(), .end = flange.translation(), .radius = 0.03},
             {.start = obstacle, .end = obstacle, .radius = 0.05},
             Eigen::Vector3d::UnitX())
      .distance;
}

TEST(JerkDiffIkTest, CollisionRowsMatchFiniteDifferences) {
  // At a moving command state (q, v, a), phi_dot = rate'v and phi_ddot = rate'a + bias match
  // central differences of the gap along q + v t + a t^2 / 2.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const obstacle{0.3, 0.4, 0.5};
  auto ik = MakeIk(model, CollisionConfig(obstacle, 10.0));
  ASSERT_NE(ik, nullptr);
  RobotState measured =
      MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  ASSERT_EQ(ik->SetTarget(0, FlangePose(model, Eigen::Vector3d{-0.6, 0.3, -0.2})), Status::Ok);
  JointReference out;
  for (int tick = 0; tick <= 100; ++tick) {
    measured.time = tick * kTick;
    ASSERT_EQ(ik->Update(measured, out), Status::Ok);
  }
  JerkDiffIk const& jerk = *ik->Jerk();
  ASSERT_EQ(ik->Diagnostics().collision.activePairs, 1);
  JerkSegment const& state = jerk.Segment();
  ASSERT_GT(state.velocity.norm(), 0.1);
  ASSERT_GT(state.acceleration.norm(), 0.1);
  constexpr double kH = 1e-4;
  auto const gap = [&](double t) {
    return Gap(
        model, state.position + t * state.velocity + 0.5 * t * t * state.acceleration, obstacle);
  };
  DiffIkCollisionRow const& row = jerk.CollisionRows()[0];
  double const rate = (gap(kH) - gap(-kH)) / (2.0 * kH);
  double const curvature = (gap(kH) - 2.0 * gap(0.0) + gap(-kH)) / (kH * kH);
  EXPECT_NEAR(row.distance.distance, gap(0.0), 1e-12);
  EXPECT_NEAR(row.rate.dot(state.velocity), rate, 1e-7);
  EXPECT_NEAR(
      row.rate.dot(state.acceleration) + jerk.CollisionBiasAccelerations()[0], curvature, 1e-4);
}

TEST(JerkDiffIkTest, CollisionRowsKeepTheSafetyDistance) {
  // Driven straight at a ball where its target is, the flange ball stops at the safety distance
  // with every solve feasible.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  Eigen::Vector3d const obstacle = FlangePose(model, goal).translation();
  auto ik = MakeIk(model, CollisionConfig(obstacle, 0.1));
  ASSERT_NE(ik, nullptr);
  RobotState measured =
      MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  ASSERT_EQ(ik->SetTarget(0, FlangePose(model, goal)), Status::Ok);
  JointReference out;
  double closest = std::numeric_limits<double>::infinity();
  for (int tick = 0; tick < 3000; ++tick) {
    measured.time = tick * kTick;
    ASSERT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
    closest = std::min(closest, Gap(model, out.position, obstacle));
    measured.q = out.position;
    measured.dq = out.velocity;
  }
  // The barrier holds at the solves, with phi+ predicted to first order in the step.
  EXPECT_GT(closest, 0.02 - 2e-3);
  EXPECT_LT(Gap(model, out.position, obstacle), 0.03);
}

TEST(JerkDiffIkTest, AWorldBodyPlacedByAPoseSolvesAsOneDeclaredThere) {
  // Through DiffIk's jerk formulation, the obstacle declared at the origin and placed by its pose
  // where the target puts the flange streams the reference of a geometry that declares it there,
  // bit for bit, and stops the flange ball at it.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  Eigen::Vector3d const obstacle = FlangePose(model, goal).translation();
  std::array<std::vector<Eigen::Vector3d>, 2> positions;
  for (int placed = 0; placed < 2; ++placed) {
    Eigen::Vector3d const declared = placed == 1 ? Eigen::Vector3d{0.0, 0.0, 0.0} : obstacle;
    auto ik = MakeIk(model, CollisionConfig(declared, 0.1));
    ASSERT_NE(ik, nullptr);
    if (placed == 1) {
      std::optional<int32_t> const body = ik->FindCollisionBody("obstacle");
      ASSERT_TRUE(body.has_value());
      ASSERT_EQ(
          ik->SetCollisionBodyPose(*body, pinocchio::SE3{Eigen::Matrix3d::Identity(), obstacle}),
          Status::Ok);
    }
    RobotState measured =
        MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0);
    ASSERT_EQ(ik->Reset(measured), Status::Ok);
    ASSERT_EQ(ik->SetTarget(0, FlangePose(model, goal)), Status::Ok);
    JointReference out;
    for (int tick = 0; tick < 3000; ++tick) {
      measured.time = tick * kTick;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
      positions[static_cast<size_t>(placed)].emplace_back(out.position);
      measured.q = out.position;
      measured.dq = out.velocity;
    }
  }
  EXPECT_EQ(positions[1], positions[0]);
  EXPECT_LT(Gap(model, positions[1].back(), obstacle), 0.03);
}

TEST(JerkDiffIkTest, BrakingActivationStartsRowsEarlyAndRarelyNeedsTheSlack) {
  // The flange ball rushes at a ball where its target is. Rows are hard; a solve whose rows admit
  // no jerk is solved again with slacks, and counted. Admitting the far pair by its braking
  // distance to the damper's line switches its row on beyond phi_i and needs the slack on fewer
  // solves than the constant margin of xi on the damper; both stop at the safety distance.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  Eigen::Vector3d const obstacle = FlangePose(model, goal).translation();
  std::array<uint64_t, 2> slackSolves{};
  for (int braking = 1; braking >= 0; --braking) {
    DiffIkConfig config = CollisionConfig(obstacle, 0.1);
    config.jerk.brakingActivation = braking == 1;
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    RobotState measured =
        MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0);
    ASSERT_EQ(ik->Reset(measured), Status::Ok);
    ASSERT_EQ(ik->SetTarget(0, FlangePose(model, goal)), Status::Ok);
    JointReference out;
    double closest = std::numeric_limits<double>::infinity();
    double firstRow = -1.0;
    for (int tick = 0; tick < 1500; ++tick) {
      measured.time = tick * kTick;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
      double const gap = Gap(model, out.position, obstacle);
      if (firstRow < 0.0 && ik->Diagnostics().collision.activePairs > 0) {
        firstRow = gap;
      }
      closest = std::min(closest, gap);
      measured.q = out.position;
      measured.dq = out.velocity;
    }
    DiffIkDiagnostics const& diagnostics = ik->Diagnostics();
    EXPECT_GT(firstRow, config.collision.influenceDistance) << "braking " << braking;
    EXPECT_GT(closest, 0.02 - 2e-3) << "braking " << braking;
    EXPECT_GE(diagnostics.collisionRowsRelaxed, diagnostics.collisionSlackSolves);
    slackSolves[braking] = diagnostics.collisionSlackSolves;
  }
  EXPECT_LT(slackSolves[1], slackSolves[0]);
}

TEST(JerkDiffIkTest, AJointWithoutAdmissibleJerkBrakesWhileTheRowsHoldTheGap) {
  // The arm re-anchors onto a measured state with joint 1 above its velocity bound, sweeping the
  // flange ball toward an obstacle; joint 1 brakes slowly (a_max 1), so for about 30 solves its
  // bounds leave it no jerk. Those solves report Infeasible, joint 1 brakes as hard as it can, and
  // the QP still moves the other joints by the collision row: the gap holds and the reported gap is
  // the command state's. Braking every joint without the rows instead lets the ball sweep to 10 mm.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const start{0.2, -0.4, 0.6};
  Eigen::Vector3d const ahead = start + Eigen::Vector3d{0.22, 0.0, 0.0};
  Eigen::Vector3d const obstacle =
      FlangePose(model, ahead).translation() + Eigen::Vector3d{0.0, 0.0, 0.09};
  DiffIkConfig config = CollisionConfig(obstacle, 0.1);
  config.velocityScale = 0.25;
  config.jerk.maxAcceleration = Eigen::Vector3d{1.0, 20.0, 20.0};
  config.jerk.maxJerk = Eigen::Vector3d{100.0, 2000.0, 2000.0};
  config.jerk.reanchorThreshold = 5e-3;
  auto ik = MakeIk(model, config);
  ASSERT_NE(ik, nullptr);
  RobotState measured = MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  measured.q[0] += 0.01;
  measured.dq[0] = 1.2 * config.velocityScale * model->Limits().velocity[0];
  JointReference out;
  double closest = std::numeric_limits<double>::infinity();
  int infeasible = 0;
  for (int tick = 0; tick < 1500; ++tick) {
    measured.time = tick * kTick;
    Status const status = ik->Update(measured, out);
    if (tick % 5 == 0 && status == Status::Infeasible) {
      ++infeasible;
      DiffIkCollisionDiagnostics const& collision = ik->Diagnostics().collision;
      EXPECT_EQ(collision.activePairs, 1) << "tick " << tick;
      EXPECT_NEAR(collision.minDistance, Gap(model, ik->Jerk()->Segment().position, obstacle), 1e-9)
          << "tick " << tick;
    } else {
      ASSERT_EQ(status, Status::Ok) << "tick " << tick;
    }
    closest = std::min(closest, Gap(model, out.position, obstacle));
    measured.q = out.position;
    measured.dq = out.velocity;
  }
  EXPECT_GT(infeasible, 20);
  EXPECT_GT(closest, 0.02);
}

/* Two balls on the flange, kOffset either side of it along the flange's y (like a palm made of two
 * capsules), and a world ball at obstacle; one pair per flange ball, both on the frame pair
 * (flange, world). */
constexpr double kOffset = 0.03;

DiffIkConfig TwoBallConfig(Eigen::Vector3d const& obstacle, bool rowPerFramePair) {
  DiffIkConfig config = CollisionConfig(obstacle, 0.1);
  config.collision.rowPerFramePair = rowPerFramePair;
  config.jerk.closePairRows = true;
  config.collision.geometry.bodies = {
      {.name = "ball_a",
       .frame = "flange",
       .start = Eigen::Vector3d{0.0, kOffset, 0.0},
       .end = Eigen::Vector3d{0.0, kOffset, 0.0},
       .radius = 0.03},
      {.name = "ball_b",
       .frame = "flange",
       .start = Eigen::Vector3d{0.0, -kOffset, 0.0},
       .end = Eigen::Vector3d{0.0, -kOffset, 0.0},
       .radius = 0.03},
      {.name = "obstacle", .frame = "world", .start = obstacle, .end = obstacle, .radius = 0.05}};
  config.collision.geometry.pairs = {{"ball_a", "obstacle"}, {"ball_b", "obstacle"}};
  return config;
}

/* The smaller gap of the two flange balls to the obstacle at q. */
double TwoBallGap(
    std::shared_ptr<RobotModel const> const& model,
    Eigen::Vector3d const& q,
    Eigen::Vector3d const& obstacle) {
  pinocchio::SE3 const flange = FlangePose(model, q);
  double gap = std::numeric_limits<double>::infinity();
  for (double const side : {kOffset, -kOffset}) {
    Eigen::Vector3d const center = flange.act(Eigen::Vector3d{0.0, side, 0.0});
    gap = std::min(
        gap,
        PrimitiveDistanceBetween(
            {.start = center, .end = center, .radius = 0.03},
            {.start = obstacle, .end = obstacle, .radius = 0.05},
            Eigen::Vector3d::UnitX())
            .distance);
  }
  return gap;
}

/* Drives the flange through the obstacle, its target sweeping across it so the two flange balls
 * take turns being the closer; the smallest gap once the rows have engaged, and the most rows a
 * solve had. */
std::pair<double, int32_t> SweepTwoBalls(DiffIkConfig const& config, Eigen::Vector3d const& goal) {
  constexpr double kAmplitude = 0.12; /* [m] along the flange's y */
  constexpr double kFrequency = 2.0; /* [rad/s] */
  auto const model = CreateOrFail(ArmConfig());
  auto ik = MakeIk(model, config);
  EXPECT_NE(ik, nullptr);
  if (ik == nullptr) {
    return {0.0, 0};
  }
  Eigen::Vector3d const obstacle = config.collision.geometry.bodies[2].start;
  RobotState measured =
      MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  EXPECT_EQ(ik->Reset(measured), Status::Ok);
  pinocchio::SE3 const center = FlangePose(model, goal);
  JointReference out;
  double closest = std::numeric_limits<double>::infinity();
  int32_t rows = 0;
  for (int tick = 0; tick < 6000; ++tick) {
    measured.time = tick * kTick;
    if (tick % 5 == 0) {
      pinocchio::SE3 target = center;
      target.translation() += center.rotation() *
          Eigen::Vector3d{0.0, kAmplitude * std::sin(measured.time * kFrequency), 0.0};
      EXPECT_EQ(ik->SetTarget(0, target), Status::Ok);
    }
    EXPECT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
    if (tick > 1000) {
      closest = std::min(closest, TwoBallGap(model, out.position, obstacle));
    }
    rows = std::max(rows, ik->Diagnostics().collision.activePairs);
    measured.q = out.position;
    measured.dq = out.velocity;
  }
  return {closest, rows};
}

TEST(JerkDiffIkTest, TwoBodiesOnAFramePairEachKeepTheirBarrier) {
  // Two balls on the flange pressed onto an obstacle while the target sweeps across it, so they
  // take turns being closer. A single row for the frame pair, passed between the two body pairs,
  // holds neither (the balls went 2 cm into the obstacle); a row each holds the gap at the safety
  // distance whatever rowPerFramePair says.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{0.5, 0.3, -0.7};
  Eigen::Vector3d const obstacle = FlangePose(model, goal).translation();
  for (bool const rowPerFramePair : {true, false}) {
    auto const [closest, rows] = SweepTwoBalls(TwoBallConfig(obstacle, rowPerFramePair), goal);
    EXPECT_GT(closest, 0.02 - 2e-3) << "rowPerFramePair " << rowPerFramePair;
    EXPECT_EQ(rows, 2) << "rowPerFramePair " << rowPerFramePair;
  }
}

TEST(JerkDiffIkTest, ClosePairRowsLeaveSingleBodyFramePairsAsTheyWere) {
  // With one body pair per frame pair, closePairRows changes nothing, bit for bit.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  Eigen::Vector3d const obstacle = FlangePose(model, goal).translation();
  std::array<std::vector<Eigen::Vector3d>, 2> positions;
  for (int fill = 0; fill < 2; ++fill) {
    DiffIkConfig config = CollisionConfig(obstacle, 0.1);
    config.collision.rowPerFramePair = true;
    config.jerk.closePairRows = fill == 1;
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    RobotState measured =
        MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0);
    ASSERT_EQ(ik->Reset(measured), Status::Ok);
    ASSERT_EQ(ik->SetTarget(0, FlangePose(model, goal)), Status::Ok);
    JointReference out;
    for (int tick = 0; tick < 1500; ++tick) {
      measured.time = tick * kTick;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok);
      positions[static_cast<size_t>(fill)].emplace_back(out.position);
      measured.q = out.position;
      measured.dq = out.velocity;
    }
  }
  EXPECT_EQ(positions[0], positions[1]);
}

TEST(JerkDiffIkTest, ClosePairRowsNeverTakeAFramePairsOnlyRow) {
  // Three flange balls close to one obstacle and a finger ball farther from another: two frame
  // pairs, three rows, four close body pairs. The finger's pair is the farthest, but it is its
  // frame pair's closest, so it keeps a row and the flange's farthest ball goes without.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const q{0.2, -0.4, 0.6};
  ModelWorkspace workspace{model};
  ASSERT_EQ(workspace.Update(MakeState(q, Eigen::Vector3d::Zero(), 0.0, 0.0)), Status::Ok);
  pinocchio::SE3 const flange = workspace.FramePose(*model->FindFrame("flange"));
  pinocchio::SE3 const finger = workspace.FramePose(*model->FindFrame("finger"));
  DiffIkConfig config = CollisionConfig(flange.act(Eigen::Vector3d{0.0, 0.0, 0.12}), 0.1);
  config.collision.rowPerFramePair = true;
  config.collision.maxActivePairs = 3;
  config.jerk.closePairRows = true;
  Eigen::Vector3d const fingerObstacle = finger.act(Eigen::Vector3d{0.0, 0.0, -0.15});
  config.collision.geometry.bodies = {
      config.collision.geometry.bodies[1],
      {.name = "finger_obstacle",
       .frame = "world",
       .start = fingerObstacle,
       .end = fingerObstacle,
       .radius = 0.05},
      {.name = "finger_ball", .frame = "finger", .radius = 0.02}};
  config.collision.geometry.pairs.clear();
  for (double const offset : {0.0, 0.03, 0.06}) {
    std::string const name = "ball_" + std::to_string(config.collision.geometry.pairs.size());
    Eigen::Vector3d const center{0.0, offset, 0.0};
    config.collision.geometry.bodies.push_back(
        {.name = name, .frame = "flange", .start = center, .end = center, .radius = 0.02});
    config.collision.geometry.pairs.push_back({name, "obstacle"});
  }
  config.collision.geometry.pairs.push_back({"finger_ball", "finger_obstacle"});
  auto ik = MakeIk(model, config);
  ASSERT_NE(ik, nullptr);
  RobotState const measured = MakeState(q, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(ik->Reset(measured), Status::Ok);
  JointReference out;
  ASSERT_EQ(ik->Update(measured, out), Status::Ok);
  DiffIkCollisionDiagnostics const& collision = ik->Diagnostics().collision;
  ASSERT_EQ(collision.activePairs, 3);
  EXPECT_EQ(collision.pairsDropped, 1);
  std::vector<int32_t> rows;
  rows.reserve(static_cast<size_t>(collision.activePairs));
  for (int32_t row = 0; row < collision.activePairs; ++row) {
    rows.push_back(ik->Jerk()->CollisionRows()[static_cast<size_t>(row)].pair);
  }
  std::ranges::sort(rows);
  EXPECT_EQ(rows, (std::vector<int32_t>{0, 1, 3}));
}

TEST(JerkDiffIkTest, RejectsBoxPairsAndMissizedInfluence) {
  auto const model = CreateOrFail(ArmConfig());
  std::string error;
  DiffIkConfig config = CollisionConfig(Eigen::Vector3d{0.3, 0.4, 0.5}, 0.1);
  for (CollisionBody& body : config.collision.geometry.bodies) {
    body.shape = CollisionShape::Box;
    body.radius = 0.0;
    body.end = body.start;
    body.halfExtents = Eigen::Vector3d::Constant(0.05);
  }
  EXPECT_EQ(DiffIk::Create(model, config, error), nullptr);
  EXPECT_NE(error.find("two boxes"), std::string::npos) << error;
  config = JerkConfig(20.0);
  config.jointLimits.influence = Eigen::Vector2d::Constant(0.1);
  EXPECT_EQ(DiffIk::Create(model, config, error), nullptr);
  EXPECT_NE(error.find("influence"), std::string::npos) << error;
}

TEST(JerkDiffIkTest, LimitDampingSlowsAJointNearItsMarginWithTheDefaultInfluence) {
  // A target that pulls joint 2 toward its upper margin, from 0.05 rad inside it: with limit
  // damping (and the influence left at its default) the joint gains less speed there.
  auto const model = CreateOrFail(ArmConfig());
  double const upper = model->Limits().positionUpper[1] - kMargin;
  Eigen::Vector3d const start{0.3, upper - 0.05, 0.2};
  std::array<double, 2> speeds{};
  for (int damped = 0; damped < 2; ++damped) {
    DiffIkConfig config = JerkConfig(20.0);
    // Loose enough that the cost, not the jerk box, sets the motion.
    config.jerk.maxJerk = Eigen::Vector3d::Constant(1e5);
    config.jerk.maxAcceleration = Eigen::Vector3d::Constant(100.0);
    config.jerk.limitDamping = damped * 10.0;
    auto ik = MakeIk(model, config);
    ASSERT_NE(ik, nullptr);
    RobotState measured = MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0);
    ASSERT_EQ(ik->Reset(measured), Status::Ok);
    ASSERT_EQ(
        ik->SetTarget(0, FlangePose(model, start + Eigen::Vector3d{0.0, 0.5, 0.0})), Status::Ok);
    JointReference out;
    for (int tick = 0; tick < 20; ++tick) {
      measured.time = tick * kTick;
      ASSERT_EQ(ik->Update(measured, out), Status::Ok);
      measured.q = out.position;
    }
    speeds[damped] = out.velocity[1];
  }
  EXPECT_GT(speeds[0], 0.0);
  EXPECT_LT(speeds[1], 0.9 * speeds[0]);
}

TEST(JerkDiffIkTest, RejectsMissingLimitsAndOneStepCollision) {
  auto const model = CreateOrFail(ArmConfig());
  std::string error;
  DiffIkConfig config = JerkConfig(20.0);
  config.jerk.maxJerk.resize(0);
  EXPECT_EQ(DiffIk::Create(model, config, error), nullptr);
  EXPECT_NE(error.find("max_jerk"), std::string::npos) << error;
  config = JerkConfig(20.0);
  config.collision.mode = DiffIkCollisionMode::OneStep;
  EXPECT_EQ(DiffIk::Create(model, config, error), nullptr);
  EXPECT_NE(error.find("collision"), std::string::npos) << error;
}

/* The test arm with position-dependent velocity limits of the given gain, as an FR3's: they shrink
 * toward -2.05 rad, past the URDF's lower limit, and toward 1.6 rad, well inside its upper one, so
 * the envelope rather than the position limit stops a joint driven up. */
std::shared_ptr<RobotModel const> EnvelopeArm(double gain) {
  RobotModelConfig config = ArmConfig();
  config.limitOverrides.velocityEnvelope = {
      .positionLower = Eigen::Vector3d::Constant(-2.05),
      .positionUpper = Eigen::Vector3d::Constant(1.6),
      .gain = Eigen::Vector3d::Constant(gain),
      .offset = Eigen::Vector3d::Constant(0.2)};
  return CreateOrFail(config);
}

/* Drives joint 2 from -1.5 rad toward a target past its upper limit for ticks ms and returns the
 * largest excess of any joint's streamed velocity over scale times envelopeLimits' velocity limits
 * at the streamed position. Every solve must be feasible. */
double LargestEnvelopeExcess(
    std::shared_ptr<RobotModel const> const& model,
    JointLimits const& envelopeLimits,
    double scale,
    int ticks = 3000) {
  DiffIkConfig config = JerkConfig(20.0);
  config.velocityScale = scale;
  auto ik = MakeIk(model, config);
  EXPECT_NE(ik, nullptr);
  if (ik == nullptr) {
    return 0.0;
  }
  double const upper = model->Limits().positionUpper[1];
  RobotState measured = MakeState(Eigen::Vector3d{0.3, -1.5, 0.2}, Eigen::Vector3d::Zero(), 0, 0);
  EXPECT_EQ(ik->Reset(measured), Status::Ok);
  EXPECT_EQ(
      ik->SetTarget(0, FlangePose(model, Eigen::Vector3d{0.3, upper + 0.3, 0.2})), Status::Ok);
  JointReference out;
  double excess = -std::numeric_limits<double>::infinity();
  for (int tick = 0; tick < ticks; ++tick) {
    measured.time = tick * kTick;
    EXPECT_EQ(ik->Update(measured, out), Status::Ok) << "tick " << tick;
    for (Eigen::Index joint = 0; joint < 3; ++joint) {
      double const q = out.position[joint];
      excess = std::max(
          {excess,
           out.velocity[joint] - scale * VelocityUpper(envelopeLimits, joint, q),
           scale * VelocityLower(envelopeLimits, joint, q) - out.velocity[joint]});
    }
    measured.q = out.position;
  }
  return excess;
}

TEST(JerkDiffIkTest, StreamedVelocityStaysInsideTheScaledEnvelope) {
  // Driven hard into joint 2's upper end, the reference never exceeds 0.9 of the envelope at its
  // own position, while the same drive without an envelope does by far, so the envelope is what
  // holds it. With gain 40 the envelope assumes 20 rad/s^2 of braking, more than the IK's 0.9 * 8,
  // so the IK must brake before the envelope would.
  for (double const gain : {8.0, 40.0}) {
    auto const shaped = EnvelopeArm(gain);
    EXPECT_LE(LargestEnvelopeExcess(shaped, shaped->Limits(), 0.9), 1e-6) << "gain " << gain;
    auto const plain = CreateOrFail(ArmConfig());
    EXPECT_GT(LargestEnvelopeExcess(plain, shaped->Limits(), 0.9), 0.1) << "gain " << gain;
  }
}

TEST(JerkDiffIkTest, VelocityScaleCapsTheConstantLimits) {
  // Without an envelope the streamed velocity stays within 0.8 of the URDF's 3 rad/s, while the
  // same drive at scale 1 passes 0.8 * 3 = 2.4 rad/s, so the scale is what holds it. 2 s covers the
  // fast part; later joint 1 comes to rest on its margin, where the IK (also before velocity
  // limits had a scale) reports an infeasible solve.
  auto const model = CreateOrFail(ArmConfig());
  EXPECT_LE(LargestEnvelopeExcess(model, model->Limits(), 0.8, 2000), 1e-6);
  EXPECT_GT(LargestEnvelopeExcess(model, model->Limits(), 1.0, 2000), -0.6);
}

TEST(JerkDiffIkTest, VelocityScaleOutsideItsRangeIsRejected) {
  auto const model = CreateOrFail(ArmConfig());
  for (double const scale : {0.0, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
    DiffIkConfig config = JerkConfig(20.0);
    config.velocityScale = scale;
    std::string error;
    EXPECT_EQ(DiffIk::Create(model, config, error), nullptr);
    EXPECT_NE(error.find("velocity scale"), std::string::npos) << error;
  }
}

} // namespace
} // namespace superdex::control
