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
#include <superdex/control/joint_qp.h>
#include <superdex/control/joint_trajectory_filter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::CreateOrFail;
using test::MakeState;

constexpr double kTick = 1e-3;
constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kMaxVelocity = 2.0;
constexpr double kMaxAcceleration = 8.0;
constexpr double kMaxJerk = 400.0;
constexpr double kMargin = 0.1;
// The test arm's position limits (test_robots.h).
constexpr double kUpper = 2.0;

JointQpConfig Config() {
  JointQpConfig config;
  config.solveRate = 1.0 / kTick;
  config.maxVelocity = Eigen::Vector3d::Constant(kMaxVelocity);
  config.maxAcceleration = Eigen::Vector3d::Constant(kMaxAcceleration);
  config.maxJerk = Eigen::Vector3d::Constant(kMaxJerk);
  config.positionMargin = Eigen::Vector3d::Constant(kMargin);
  return config;
}

std::unique_ptr<JointQp> Make(
    std::shared_ptr<RobotModel const> const& model,
    JointQpConfig config) {
  std::string error;
  auto qp = JointQp::Create(model, config, error);
  EXPECT_NE(qp, nullptr) << error;
  return qp;
}

pinocchio::SE3 FlangePose(
    std::shared_ptr<RobotModel const> const& model,
    Eigen::Vector3d const& q) {
  ModelWorkspace workspace{model};
  EXPECT_EQ(workspace.Update(MakeState(q, Eigen::Vector3d::Zero(), 0.0, 0.0)), Status::Ok);
  return workspace.FramePose(*model->FindFrame("flange"));
}

/* A ball on the flange and an obstacle (a ball, or a box) in the world. */
JointQpConfig CollisionConfig(Eigen::Vector3d const& obstacle, bool box) {
  JointQpConfig config = Config();
  config.collision.mode = DiffIkCollisionMode::Damper;
  config.collision.safetyDistance = 0.02;
  config.collision.influenceDistance = 0.1;
  config.collision.maxActivePairs = 2;
  CollisionBody obstacleBody{
      .name = "obstacle", .frame = "world", .start = obstacle, .end = obstacle};
  if (box) {
    obstacleBody.shape = CollisionShape::Box;
    obstacleBody.halfExtents = Eigen::Vector3d::Constant(0.05);
  } else {
    obstacleBody.radius = 0.05;
  }
  config.collision.geometry.bodies = {
      {.name = "ball", .frame = "flange", .radius = 0.03}, obstacleBody};
  config.collision.geometry.pairs = {{"ball", "obstacle"}};
  return config;
}

double Gap(
    std::shared_ptr<RobotModel const> const& model,
    Eigen::Vector3d const& q,
    Eigen::Vector3d const& obstacle,
    bool box) {
  Eigen::Vector3d const flange = FlangePose(model, q).translation();
  SweptSphere const ball{.start = flange, .end = flange, .radius = 0.03};
  if (box) {
    return SweptSphereBoxDistance(
               ball, {.center = obstacle, .halfExtents = Eigen::Vector3d::Constant(0.05)})
        .distance;
  }
  return PrimitiveDistanceBetween(
             ball, {.start = obstacle, .end = obstacle, .radius = 0.05}, Eigen::Vector3d::UnitX())
      .distance;
}

/* Runs qp toward target from measured for ticks steps, the measured state following the reference
 * exactly; calls check(tick, reference) after each update, which must return Ok. */
template <typename Check>
void Drive(
    JointQp& qp,
    RobotState measured,
    Eigen::Vector3d const& target,
    int ticks,
    Check check) {
  ASSERT_EQ(qp.Reset(measured), Status::Ok);
  ASSERT_EQ(qp.SetTarget(target), Status::Ok);
  JointReference out;
  for (int tick = 0; tick < ticks; ++tick) {
    measured.time = tick * kTick;
    Status const status = qp.Update(measured, out);
    ASSERT_EQ(status, Status::Ok) << "tick " << tick;
    check(tick, out);
    measured.q = out.position;
    measured.dq = out.velocity;
  }
}

TEST(JointQpTest, UnconstrainedItFollowsRuckig) {
  // With no constraint binding, the reference is Ruckig's plan to the target, sampled every tick.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const start{0.2, -0.4, 0.6};
  Eigen::Vector3d const target{-0.6, 0.3, -0.2};
  JointTrajectoryFilterConfig limits{
      .maxVelocity = Eigen::Vector3d::Constant(kMaxVelocity),
      .maxAcceleration = Eigen::Vector3d::Constant(kMaxAcceleration),
      .maxJerk = Eigen::Vector3d::Constant(kMaxJerk)};
  auto ruckig = JointTrajectoryFilter::Create(limits);
  ASSERT_NE(ruckig, nullptr);
  JointReference rest{
      .position = start,
      .velocity = Eigen::Vector3d::Zero(),
      .acceleration = Eigen::Vector3d::Zero()};
  ruckig->Reset(rest, 0.0);
  ASSERT_EQ(ruckig->SetGoal(target, 0.0), Status::Ok);
  auto qp = Make(model, Config());
  ASSERT_NE(qp, nullptr);
  double deviation = 0.0;
  JointReference expected;
  Drive(
      *qp,
      MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0),
      target,
      1500,
      [&](int tick, JointReference const& out) {
        ruckig->Sample(tick * kTick, expected);
        deviation = std::max(deviation, (out.position - expected.position).cwiseAbs().maxCoeff());
      });
  EXPECT_LT(deviation, 1e-4);
  EXPECT_LT((qp->Segment().position - target).cwiseAbs().maxCoeff(), 1e-6);
}

TEST(JointQpTest, KeepsRuckigsPaceWhenTheTargetMovesEveryDecision) {
  // A target that moves every 20 ms, as a policy's decisions do, then stops, under a jerk limit of
  // Tianji's order (100 rad/s^3): the reference stays with Ruckig's for the same targets, tracking
  // the plan critically damped (weights that pulled back too hard left it 0.3 rad off once the
  // target stopped).
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const start{0.2, -0.4, 0.6};
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  constexpr double kLowJerk = 100.0;
  JointTrajectoryFilterConfig const limits{
      .maxVelocity = Eigen::Vector3d::Constant(kMaxVelocity),
      .maxAcceleration = Eigen::Vector3d::Constant(kMaxAcceleration),
      .maxJerk = Eigen::Vector3d::Constant(kLowJerk)};
  auto ruckig = JointTrajectoryFilter::Create(limits);
  ASSERT_NE(ruckig, nullptr);
  ruckig->Reset(
      {.position = start,
       .velocity = Eigen::Vector3d::Zero(),
       .acceleration = Eigen::Vector3d::Zero()},
      0.0);
  JointQpConfig config = Config();
  config.maxJerk = limits.maxJerk;
  auto qp = Make(model, config);
  ASSERT_NE(qp, nullptr);
  RobotState measured = MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(qp->Reset(measured), Status::Ok);
  JointReference out;
  JointReference expected;
  double deviation = 0.0;
  for (int tick = 0; tick < 2000; ++tick) {
    measured.time = tick * kTick;
    if (tick % 20 == 0) {
      Eigen::Vector3d const target = start + std::min(1.0, (tick + 20) / 1000.0) * (goal - start);
      ASSERT_EQ(qp->SetTarget(target), Status::Ok);
      ASSERT_EQ(ruckig->SetGoal(target, measured.time), Status::Ok);
    }
    ASSERT_EQ(qp->Update(measured, out), Status::Ok);
    ruckig->Sample(measured.time, expected);
    deviation = std::max(deviation, (out.position - expected.position).cwiseAbs().maxCoeff());
    measured.q = out.position;
    measured.dq = out.velocity;
  }
  EXPECT_LT(deviation, 1e-4);
}

TEST(JointQpTest, ItStaysWithinItsVelocityAccelerationAndJerkLimits) {
  auto const model = CreateOrFail(ArmConfig());
  auto qp = Make(model, Config());
  ASSERT_NE(qp, nullptr);
  Eigen::Vector3d previousAcceleration = Eigen::Vector3d::Zero();
  double worstVelocity = 0.0;
  double worstAcceleration = 0.0;
  double worstJerk = 0.0;
  Drive(
      *qp,
      MakeState(Eigen::Vector3d{1.5, -1.5, 1.0}, Eigen::Vector3d::Zero(), 0.0, 0.0),
      Eigen::Vector3d{-1.5, 1.5, -1.0},
      2500,
      [&](int tick, JointReference const& out) {
        worstVelocity = std::max(worstVelocity, out.velocity.cwiseAbs().maxCoeff());
        worstAcceleration = std::max(worstAcceleration, out.acceleration.cwiseAbs().maxCoeff());
        if (tick > 0) {
          worstJerk = std::max(
              worstJerk, ((out.acceleration - previousAcceleration) / kTick).cwiseAbs().maxCoeff());
        }
        previousAcceleration = out.acceleration;
      });
  EXPECT_LE(worstVelocity, kMaxVelocity * (1.0 + Config().velocityTolerance));
  EXPECT_LE(worstAcceleration, kMaxAcceleration + 1e-9);
  EXPECT_LE(worstJerk, kMaxJerk * (1.0 + 1e-6));
}

TEST(JointQpTest, ATargetPastALimitStopsTheReferenceInsideTheMargin) {
  // Moving at speed toward a target past its upper limit, joint 1 brakes in time and rests at the
  // margin; Ruckig alone would run to the target.
  auto const model = CreateOrFail(ArmConfig());
  auto qp = Make(model, Config());
  ASSERT_NE(qp, nullptr);
  double highest = -std::numeric_limits<double>::infinity();
  JointReference last;
  Drive(
      *qp,
      MakeState(Eigen::Vector3d{1.0, 0.0, 0.0}, Eigen::Vector3d{1.5, 0.0, 0.0}, 0.0, 0.0),
      Eigen::Vector3d{3.0, 0.0, 0.0},
      2000,
      [&](int, JointReference const& out) {
        highest = std::max(highest, out.position[0]);
        last = out;
      });
  EXPECT_LE(highest, kUpper - kMargin + 1e-6);
  // It stays near the bound without settling: the certificates let it arrive still braking, so
  // it bounces just below (about 1 mm).
  EXPECT_GT(last.position[0], kUpper - kMargin - 0.01);
}

TEST(JointQpTest, TargetsJitteringAcrossALimitNeverLeaveAJointWithoutACommand) {
  // A policy pushes joint 1 against its bound, its target alternating 5 cm past the bound and 1 mm
  // inside it every 30 ms, at FR3's acceleration and jerk limits: the joint brakes and rests at the
  // bound again and again, and every solve finds a command (the certificates' tolerance never puts
  // the joint where no jerk is viable).
  auto const model = CreateOrFail(ArmConfig());
  JointQpConfig config = Config();
  config.maxAcceleration.setConstant(9.0);
  config.maxJerk.setConstant(4500.0);
  auto qp = Make(model, config);
  ASSERT_NE(qp, nullptr);
  double const bound = kUpper - kMargin;
  RobotState measured =
      MakeState(Eigen::Vector3d{1.0, 0.0, 0.0}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(qp->Reset(measured), Status::Ok);
  JointReference out;
  double highest = -std::numeric_limits<double>::infinity();
  for (int tick = 0; tick < 10000; ++tick) {
    double const target = (tick / 30) % 2 == 0 ? bound + 0.05 : bound - 0.001;
    ASSERT_EQ(qp->SetTarget(Eigen::Vector3d{target, 0.0, 0.0}), Status::Ok);
    measured.time = tick * kTick;
    ASSERT_EQ(qp->Update(measured, out), Status::Ok) << "tick " << tick;
    highest = std::max(highest, out.position[0]);
    measured.q = out.position;
    measured.dq = out.velocity;
  }
  EXPECT_LE(highest, bound + 1e-5);
}

TEST(JointQpTest, CollisionRowsKeepTheSafetyDistance) {
  // Driven toward a configuration that puts the flange ball inside an obstacle, the reference stops
  // the ball at the safety distance, for a ball obstacle and a box one, with every solve feasible.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  Eigen::Vector3d const obstacle = FlangePose(model, goal).translation();
  for (bool const box : {false, true}) {
    auto qp = Make(model, CollisionConfig(obstacle, box));
    ASSERT_NE(qp, nullptr);
    double closest = std::numeric_limits<double>::infinity();
    Eigen::Vector3d final = Eigen::Vector3d::Zero();
    Drive(
        *qp,
        MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0),
        goal,
        3000,
        [&](int, JointReference const& out) {
          closest = std::min(closest, Gap(model, out.position, obstacle, box));
          final = out.position;
        });
    // The rows hold at the solves, with the gap predicted to first order in the step.
    EXPECT_GT(closest, 0.02 - 2e-3) << (box ? "box" : "ball");
    EXPECT_LT(Gap(model, final, obstacle, box), 0.03) << (box ? "box" : "ball");
    EXPECT_EQ(qp->Diagnostics().infeasibleSolves, 0U);
  }
}

TEST(JointQpTest, AWorldBodyFollowsItsPose) {
  // The obstacle declared at the world origin keeps the flange ball at the safety distance where
  // its pose puts it, as CollisionRowsKeepTheSafetyDistance's declared there does; placed far off,
  // it leaves the reference free to reach the target. Only world bodies take a pose.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const start{0.2, -0.4, 0.6};
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  Eigen::Vector3d const obstacle = FlangePose(model, goal).translation();
  for (bool const box : {false, true}) {
    auto qp = Make(model, CollisionConfig(Eigen::Vector3d::Zero(), box));
    ASSERT_NE(qp, nullptr);
    std::optional<int32_t> const body = qp->FindCollisionBody("obstacle");
    ASSERT_TRUE(body.has_value());
    ASSERT_EQ(
        qp->SetCollisionBodyPose(*body, pinocchio::SE3{Eigen::Matrix3d::Identity(), obstacle}),
        Status::Ok);
    double closest = kInfinity;
    Eigen::Vector3d final = Eigen::Vector3d::Zero();
    Drive(
        *qp,
        MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0),
        goal,
        3000,
        [&](int, JointReference const& out) {
          closest = std::min(closest, Gap(model, out.position, obstacle, box));
          final = out.position;
        });
    EXPECT_GT(closest, 0.02 - 2e-3) << (box ? "box" : "ball");
    EXPECT_LT(Gap(model, final, obstacle, box), 0.03) << (box ? "box" : "ball");
    EXPECT_EQ(qp->Diagnostics().infeasibleSolves, 0U);

    ASSERT_EQ(
        qp->SetCollisionBodyPose(
            *body, pinocchio::SE3{Eigen::Matrix3d::Identity(), Eigen::Vector3d::Constant(10.0)}),
        Status::Ok);
    Drive(
        *qp,
        MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0),
        goal,
        3000,
        [](int, JointReference const&) {});
    EXPECT_LT((qp->Segment().position - goal).cwiseAbs().maxCoeff(), 1e-6)
        << (box ? "box" : "ball");
  }
  auto qp = Make(model, CollisionConfig(Eigen::Vector3d::Zero(), false));
  ASSERT_NE(qp, nullptr);
  EXPECT_FALSE(qp->FindCollisionBody("ball").has_value());
  EXPECT_FALSE(qp->FindCollisionBody("missing").has_value());
  for (int32_t const index : {-1, 0, 2}) {
    EXPECT_EQ(qp->SetCollisionBodyPose(index, pinocchio::SE3::Identity()), Status::InvalidConfig)
        << index;
  }
}

TEST(JointQpTest, AWorldBodyRefusesAPoseThatIsNotFinite) {
  // A pose with a NaN in its translation or in its rotation is refused and leaves the obstacle
  // where it was: the reference is the one of a QP that never got those poses.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  pinocchio::SE3 const placed{Eigen::Matrix3d::Identity(), FlangePose(model, goal).translation()};
  double const nan = std::numeric_limits<double>::quiet_NaN();
  pinocchio::SE3 nanTranslation = placed;
  nanTranslation.translation().x() = nan;
  pinocchio::SE3 nanRotation = placed;
  nanRotation.rotation()(0, 0) = nan;
  std::vector<std::vector<Eigen::Vector3d>> references;
  for (bool const offered : {false, true}) {
    auto qp = Make(model, CollisionConfig(Eigen::Vector3d::Zero(), false));
    ASSERT_NE(qp, nullptr);
    std::optional<int32_t> const body = qp->FindCollisionBody("obstacle");
    ASSERT_TRUE(body.has_value());
    ASSERT_EQ(qp->SetCollisionBodyPose(*body, placed), Status::Ok);
    if (offered) {
      EXPECT_EQ(qp->SetCollisionBodyPose(*body, nanTranslation), Status::InvalidConfig);
      EXPECT_EQ(qp->SetCollisionBodyPose(*body, nanRotation), Status::InvalidConfig);
    }
    std::vector<Eigen::Vector3d>& positions = references.emplace_back();
    Drive(
        *qp,
        MakeState(Eigen::Vector3d{0.2, -0.4, 0.6}, Eigen::Vector3d::Zero(), 0.0, 0.0),
        goal,
        3000,
        [&](int, JointReference const& out) { positions.emplace_back(out.position); });
  }
  EXPECT_EQ(references[0], references[1]);
}

TEST(JointQpTest, CollisionDistancesAreEachPairsGapAtAConfiguration) {
  // A world ball placed 0.2 m from the flange (along x) at configuration q is 0.2 m less both
  // radii from the flange ball there, and the first solve from q measures the same gap.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const q{0.2, -0.4, 0.6};
  Eigen::Vector3d const flange = FlangePose(model, q).translation();
  auto qp = Make(model, CollisionConfig(Eigen::Vector3d::Zero(), false));
  ASSERT_NE(qp, nullptr);
  std::optional<int32_t> const body = qp->FindCollisionBody("obstacle");
  ASSERT_TRUE(body.has_value());
  ASSERT_EQ(
      qp->SetCollisionBodyPose(
          *body,
          pinocchio::SE3{Eigen::Matrix3d::Identity(), flange + Eigen::Vector3d{0.2, 0.0, 0.0}}),
      Status::Ok);
  std::vector<double> distances;
  ASSERT_EQ(qp->CollisionDistances(q, distances), Status::Ok);
  std::vector<std::pair<std::string, std::string>> const names{{"ball", "obstacle"}};
  EXPECT_EQ(qp->CollisionPairNames(), names);
  ASSERT_EQ(distances.size(), names.size());
  EXPECT_NEAR(distances[0], 0.2 - 0.03 - 0.05, 1e-12);

  RobotState const measured = MakeState(q, Eigen::Vector3d::Zero(), 0.0, 0.0);
  JointReference out;
  ASSERT_EQ(qp->Reset(measured), Status::Ok);
  ASSERT_EQ(qp->Update(measured, out), Status::Ok);
  EXPECT_NEAR(qp->Diagnostics().collision.minDistance, distances[0], 1e-12);
}

TEST(JointQpTest, CollisionDistancesMeasureABoxPairToItsNearestFeature) {
  // A world box (half extents 0.05) placed 0.2 m from the flange along both x and y at
  // configuration q is nearest the flange ball at the edge 0.15 m along both: hypot(0.15, 0.15)
  // less the ball's radius, where a ball the size of the box would give 0.2 * sqrt(2) less both
  // radii.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const q{0.2, -0.4, 0.6};
  Eigen::Vector3d const flange = FlangePose(model, q).translation();
  auto qp = Make(model, CollisionConfig(Eigen::Vector3d::Zero(), true));
  ASSERT_NE(qp, nullptr);
  std::optional<int32_t> const body = qp->FindCollisionBody("obstacle");
  ASSERT_TRUE(body.has_value());
  ASSERT_EQ(
      qp->SetCollisionBodyPose(
          *body,
          pinocchio::SE3{Eigen::Matrix3d::Identity(), flange + Eigen::Vector3d{0.2, 0.2, 0.0}}),
      Status::Ok);
  std::vector<double> distances;
  ASSERT_EQ(qp->CollisionDistances(q, distances), Status::Ok);
  ASSERT_EQ(distances.size(), 1u);
  EXPECT_NEAR(distances[0], std::hypot(0.15, 0.15) - 0.03, 1e-12);
}

TEST(JointQpTest, CollisionDistancesRefuseAConfigurationThatDoesNotFit) {
  // A q of the wrong size or with a NaN is refused, and out keeps what it held.
  auto const model = CreateOrFail(ArmConfig());
  auto qp = Make(model, CollisionConfig(Eigen::Vector3d::Zero(), false));
  ASSERT_NE(qp, nullptr);
  std::vector<double> distances{7.0};
  Eigen::VectorXd const wrongSize = Eigen::VectorXd::Zero(2);
  EXPECT_EQ(qp->CollisionDistances(wrongSize, distances), Status::InvalidState);
  Eigen::VectorXd const notFinite =
      Eigen::Vector3d{0.2, std::numeric_limits<double>::quiet_NaN(), 0.6};
  EXPECT_EQ(qp->CollisionDistances(notFinite, distances), Status::InvalidState);
  EXPECT_EQ(distances, std::vector<double>{7.0});
}

/* A start a little short of `goal`, on the way from {0.2, -0.4, 0.6}, 1 cm from `obstacle` (the
 * flange's position at goal): inside CollisionConfig's 2 cm safety distance. */
Eigen::Vector3d StartInsideTheSafetyDistance(
    std::shared_ptr<RobotModel const> const& model,
    Eigen::Vector3d const& goal,
    Eigen::Vector3d const& obstacle) {
  for (double t = 0.0; t <= 1.0; t += 1e-3) {
    Eigen::Vector3d const q = goal + t * (Eigen::Vector3d{0.2, -0.4, 0.6} - goal);
    if (Gap(model, q, obstacle, false) >= 0.01) {
      return q;
    }
  }
  return goal;
}

TEST(JointQpTest, APairThatStartsInsideTheSafetyDistanceDoesNotCloseFurther) {
  // JointQpStartInsideSafety::HoldGap, the default: the pair keeps its gap at the reset, and the
  // start counts once.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  Eigen::Vector3d const obstacle = FlangePose(model, goal).translation();
  Eigen::Vector3d const start = StartInsideTheSafetyDistance(model, goal, obstacle);
  double const startGap = Gap(model, start, obstacle, false);
  ASSERT_LT(startGap, 0.02);
  EXPECT_EQ(JointQpConfig{}.startInsideSafety, JointQpStartInsideSafety::HoldGap);
  auto qp = Make(model, CollisionConfig(obstacle, false));
  ASSERT_NE(qp, nullptr);
  double closest = std::numeric_limits<double>::infinity();
  Drive(
      *qp,
      MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0),
      goal,
      1000,
      [&](int, JointReference const& out) {
        closest = std::min(closest, Gap(model, out.position, obstacle, false));
      });
  EXPECT_GT(closest, startGap - 1e-3);
  EXPECT_EQ(qp->Diagnostics().infeasibleSolves, 0U);
  EXPECT_EQ(qp->Diagnostics().startInsideSafetySolves, 1U);
}

TEST(JointQpTest, StartInsideSafetyFaultFailsTheFirstSolveAndHoldsNoGap) {
  // The start of APairThatStartsInsideTheSafetyDistanceDoesNotCloseFurther, 1 cm from the obstacle,
  // with JointQpSolveFailure::Fault. Both modes count the start once. HoldGap's first solve takes
  // a command. Fault's returns Infeasible for StartInsideSafety without running the QP (zero jerk,
  // no unsafe pair counted). In brake mode HoldGap stores the rest at the reset joints as the reset
  // tail, which the held gap certifies; Fault stores none, so its first solve is a brake step with
  // no tail stored (SolverFailed). A start outside the safety distance counts nothing and takes a
  // command under Fault. Fault needs collision rows.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const goal{-0.6, 0.3, -0.2};
  Eigen::Vector3d const obstacle = FlangePose(model, goal).translation();
  Eigen::Vector3d const inside = StartInsideTheSafetyDistance(model, goal, obstacle);
  ASSERT_LT(Gap(model, inside, obstacle, false), 0.02);
  Eigen::Vector3d const outside{0.2, -0.4, 0.6};
  ASSERT_GT(Gap(model, outside, obstacle, false), 0.02);
  auto const firstSolve = [&](Eigen::Vector3d const& start,
                              JointQpStartInsideSafety mode,
                              bool brakeMode,
                              Status& status) {
    JointQpConfig config = CollisionConfig(obstacle, false);
    config.startInsideSafety = mode;
    config.solveFailure = JointQpSolveFailure::Fault;
    if (brakeMode) {
      config.collisionInfeasible = JointQpCollisionInfeasible::Brake;
    }
    auto qp = Make(model, config);
    if (qp == nullptr) {
      return qp;
    }
    RobotState const measured = MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0);
    EXPECT_EQ(qp->Reset(measured), Status::Ok);
    EXPECT_EQ(qp->SetTarget(goal), Status::Ok);
    JointReference out;
    status = qp->Update(measured, out);
    return qp;
  };
  for (bool const brakeMode : {false, true}) {
    Status status = Status::Ok;
    auto held = firstSolve(inside, JointQpStartInsideSafety::HoldGap, brakeMode, status);
    ASSERT_NE(held, nullptr);
    EXPECT_EQ(status, Status::Ok) << brakeMode;
    EXPECT_EQ(held->Diagnostics().startInsideSafetySolves, 1U) << brakeMode;
    EXPECT_EQ(held->Diagnostics().infeasibleSolves, 0U) << brakeMode;
    EXPECT_EQ(held->Tail().stored, brakeMode);

    auto faulted = firstSolve(inside, JointQpStartInsideSafety::Fault, brakeMode, status);
    ASSERT_NE(faulted, nullptr);
    JointQpDiagnostics const& diagnostics = faulted->Diagnostics();
    EXPECT_EQ(status, brakeMode ? Status::SolverFailed : Status::Infeasible);
    EXPECT_EQ(diagnostics.startInsideSafetySolves, 1U) << brakeMode;
    EXPECT_EQ(diagnostics.infeasibleSolves, 1U) << brakeMode;
    EXPECT_EQ(diagnostics.failure, JointQpFailure::StartInsideSafety) << brakeMode;
    EXPECT_EQ(diagnostics.failedSolves[static_cast<size_t>(status)], 1U) << brakeMode;
    EXPECT_EQ(diagnostics.unsafePairSolves, 0U) << brakeMode;
    EXPECT_FALSE(faulted->Tail().stored) << brakeMode;
    if (!brakeMode) {
      EXPECT_EQ(faulted->Segment().jerk.cwiseAbs().maxCoeff(), 0.0);
    }
  }
  Status status = Status::Ok;
  auto clear = firstSolve(outside, JointQpStartInsideSafety::Fault, false, status);
  ASSERT_NE(clear, nullptr);
  EXPECT_EQ(status, Status::Ok);
  EXPECT_EQ(clear->Diagnostics().startInsideSafetySolves, 0U);

  std::string error;
  JointQpConfig noRows = Config();
  noRows.startInsideSafety = JointQpStartInsideSafety::Fault;
  EXPECT_EQ(JointQp::Create(model, noRows, error), nullptr);
  EXPECT_NE(error.find("start-inside-safety fault mode needs collision rows"), std::string::npos)
      << error;
}

/* The largest |M a + b| / bound of a reference, per the model at the reference's state. */
double EffortRatio(
    std::shared_ptr<RobotModel const> const& model,
    JointReference const& out,
    double bound) {
  ModelWorkspace workspace{model};
  EXPECT_EQ(workspace.Update(MakeState(out.position, out.velocity, 0.0, 0.0)), Status::Ok);
  Eigen::VectorXd const effort = workspace.MassMatrix() * out.acceleration + workspace.Bias();
  return effort.cwiseAbs().maxCoeff() / bound;
}

TEST(JointQpTest, EffortRowsKeepTheReferenceTorqueInsideTheBound) {
  // A bound at 80% of the torque the free motion needs holds the same motion's torque within it.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const start{1.5, -1.5, 1.0};
  Eigen::Vector3d const target{-1.5, 1.5, -1.0};
  double worstFree = 0.0;
  auto free = Make(model, Config());
  ASSERT_NE(free, nullptr);
  Drive(
      *free,
      MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0),
      target,
      2500,
      [&](int, JointReference const& out) {
        worstFree = std::max(worstFree, EffortRatio(model, out, 1.0));
      });
  double const kBound = 0.8 * worstFree;
  JointQpConfig config = Config();
  config.effort.lower = Eigen::Vector3d::Constant(-kBound);
  config.effort.upper = Eigen::Vector3d::Constant(kBound);
  auto bounded = Make(model, config);
  ASSERT_NE(bounded, nullptr);
  double worstBounded = 0.0;
  bool active = false;
  // The reference at a tick carries the acceleration the previous solve picked.
  bool previousHeld = true;
  Drive(
      *bounded,
      MakeState(start, Eigen::Vector3d::Zero(), 0.0, 0.0),
      target,
      2500,
      [&](int, JointReference const& out) {
        if (previousHeld) {
          worstBounded = std::max(worstBounded, EffortRatio(model, out, kBound));
        }
        previousHeld = !bounded->Diagnostics().effortDropped;
        active = active || bounded->Diagnostics().effortActive;
      });
  // The rows bind at the start of each step; the state then moves on by one step.
  EXPECT_LT(worstBounded, 1.02);
  EXPECT_TRUE(active);
}

TEST(JointQpTest, StopPositionIsRuckigsBrakeFromTheSameState) {
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const q{0.3, -0.2, 0.1};
  Eigen::Vector3d const v{1.2, -0.8, 0.4};
  auto ruckig = JointTrajectoryFilter::Create(
      {.maxVelocity = Eigen::Vector3d::Constant(kMaxVelocity),
       .maxAcceleration = Eigen::Vector3d::Constant(kMaxAcceleration),
       .maxJerk = Eigen::Vector3d::Constant(kMaxJerk)});
  ASSERT_NE(ruckig, nullptr);
  ruckig->Reset({.position = q, .velocity = v, .acceleration = Eigen::Vector3d::Zero()}, 0.0);
  Eigen::VectorXd expected(3);
  ASSERT_EQ(ruckig->StopPosition(0.0, expected), Status::Ok);
  auto qp = Make(model, Config());
  ASSERT_NE(qp, nullptr);
  ASSERT_EQ(qp->Reset(MakeState(q, v, 0.0, 0.0)), Status::Ok);
  Eigen::VectorXd stop(3);
  ASSERT_EQ(qp->StopPosition(0.0, stop), Status::Ok);
  EXPECT_LT((stop - expected).cwiseAbs().maxCoeff(), 1e-12);
}

/* The flange ball moving fast (joints at 1.5 rad/s, or `v`) at an obstacle `beyond` past the safety
   distance along its heading. */
struct FastApproach {
  Eigen::Vector3d q{0.2, -0.4, 0.6};
  Eigen::Vector3d v{1.5, 1.5, 1.5};
  Eigen::Vector3d obstacle;
};

FastApproach MakeFastApproach(
    std::shared_ptr<RobotModel const> const& model,
    double beyond,
    Eigen::Vector3d const& v = FastApproach{}.v) {
  FastApproach setup;
  setup.v = v;
  Eigen::Vector3d const flange = FlangePose(model, setup.q).translation();
  Eigen::Vector3d const heading =
      (FlangePose(model, setup.q + 1e-4 * setup.v).translation() - flange) / 1e-4;
  EXPECT_GT(heading.norm(), 0.3);
  setup.obstacle = flange + (0.03 + 0.05 + 0.02 + beyond) * heading.normalized();
  return setup;
}

/* Per joint, the flange's velocity along n per unit joint velocity (finite differences). */
Eigen::Vector3d NormalRate(
    std::shared_ptr<RobotModel const> const& model,
    Eigen::Vector3d const& q,
    Eigen::Vector3d const& n) {
  Eigen::Vector3d const flange = FlangePose(model, q).translation();
  Eigen::Vector3d rate;
  for (int joint = 0; joint < 3; ++joint) {
    Eigen::Vector3d const step = 1e-6 * Eigen::Vector3d::Unit(joint);
    rate[joint] = n.dot(FlangePose(model, q + step).translation() - flange) / 1e-6;
  }
  return rate;
}

TEST(JointQpTest, AnUnsafePairBrakesAsHardAsTheBoxesAllow) {
  // Beyond the safety distance by what braking along the heading at half the joints' rates needs
  // (u a/j + u^2/a, a and j the full normal acceleration and jerk), braking at the certificate's
  // assumed rate (beta of half) cannot stop the ball in time. The row asks for the hardest braking
  // along the normal instead: every solve has a command, the reference slows at once, and the ball
  // stops short of the obstacle.
  auto const model = CreateOrFail(ArmConfig());
  FastApproach const probe = MakeFastApproach(model, 0.0);
  Eigen::Vector3d const flange = FlangePose(model, probe.q).translation();
  Eigen::Vector3d const heading =
      (FlangePose(model, probe.q + 1e-4 * probe.v).translation() - flange) / 1e-4;
  double const normalRate = NormalRate(model, probe.q, heading.normalized()).cwiseAbs().sum();
  double const speed0 = heading.norm();
  double const a = normalRate * kMaxAcceleration;
  double const j = normalRate * kMaxJerk;
  FastApproach const setup = MakeFastApproach(model, speed0 * a / j + speed0 * speed0 / a);

  RobotState const start = MakeState(setup.q, setup.v, 0.0, 0.0);
  auto qp = Make(model, CollisionConfig(setup.obstacle, false));
  ASSERT_NE(qp, nullptr);
  double closest = std::numeric_limits<double>::infinity();
  double speed = 0.0;
  Drive(*qp, start, setup.q + setup.v, 300, [&](int tick, JointReference const& out) {
    closest = std::min(closest, Gap(model, out.position, setup.obstacle, false));
    if (tick == 1) {
      speed = out.velocity.norm();
    }
  });
  EXPECT_GE(qp->Diagnostics().unsafePairSolves, 1U);
  EXPECT_LT(speed, setup.v.norm());
  EXPECT_GT(closest, 0.0);
}

TEST(JointQpTest, OnePairAloneAlwaysHasACommandInsideTheBoxes) {
  // From the safety distance out to 10 cm past it, the obstacle ahead of a fast approach leaves
  // every solve a command, without relaxing the row: where the certificate binds, where no jerk
  // meets it, and where it needs more normal jerk than the boxes allow (the last joint near its
  // velocity limit, at 9 and 10 cm).
  auto const model = CreateOrFail(ArmConfig());
  std::vector<Eigen::Vector3d> const velocities{
      {1.5, 1.5, 1.5}, {1.2, -1.2, 1.999}, {1.2, 1.2, 1.999}};
  for (Eigen::Vector3d const& v : velocities) {
    for (int step = 0; step <= 50; ++step) {
      double const beyond = 0.002 * step;
      FastApproach const setup = MakeFastApproach(model, beyond, v);
      auto qp = Make(model, CollisionConfig(setup.obstacle, false));
      ASSERT_NE(qp, nullptr);
      Drive(
          *qp,
          MakeState(setup.q, setup.v, 0.0, 0.0),
          setup.q + setup.v,
          300,
          [](int, JointReference const&) {});
      EXPECT_EQ(qp->Diagnostics().infeasibleSolves, 0U) << v.transpose() << ", " << beyond;
      EXPECT_EQ(qp->Diagnostics().collisionRelaxedSolves, 0U) << v.transpose() << ", " << beyond;
    }
  }
}

/* Two obstacles 1 mm past the safety distance on either side of a fast approach, 45 degrees each
 * way of the heading, sideways along the joint column most across it: no jerk in the boxes
 * certifies either pair, and the hardest braking along one normal is not the other's (their rates
 * differ in sign at a joint), so the two rows admit no command together. */
struct TwoObstacles {
  JointQpConfig config;
  RobotState start;
  Eigen::Vector3d target;
  Eigen::Vector3d left;
  Eigen::Vector3d right;
  /* Whether the normals' rates differ in sign at a joint. */
  bool opposed = false;
};

TwoObstacles MakeTwoObstacles(std::shared_ptr<RobotModel const> const& model) {
  FastApproach const probe = MakeFastApproach(model, 0.0);
  Eigen::Vector3d const flange = FlangePose(model, probe.q).translation();
  Eigen::Vector3d const heading = (probe.obstacle - flange).normalized();
  Eigen::Vector3d side = Eigen::Vector3d::Zero();
  double across = 0.0;
  for (int joint = 0; joint < 3; ++joint) {
    Eigen::Vector3d const column =
        (FlangePose(model, probe.q + 1e-6 * Eigen::Vector3d::Unit(joint)).translation() - flange) /
        1e-6;
    Eigen::Vector3d const sideways = column - column.dot(heading) * heading;
    double const ratio = sideways.norm() / (std::abs(column.dot(heading)) + 1e-12);
    if (ratio > across) {
      across = ratio;
      side = sideways.normalized();
    }
  }
  Eigen::Vector3d const toLeft = (heading + side).normalized();
  Eigen::Vector3d const toRight = (heading - side).normalized();
  double const reach = 0.03 + 0.05 + 0.02 + 0.001;
  TwoObstacles setup{
      .config = CollisionConfig(flange + reach * toLeft, false),
      .start = MakeState(probe.q, probe.v, 0.0, 0.0),
      .target = probe.q + probe.v,
      .left = flange + reach * toLeft,
      .right = flange + reach * toRight,
      .opposed = (NormalRate(model, probe.q, toLeft).array() *
                      NormalRate(model, probe.q, toRight).array() <
                  0.0)
                     .any()};
  CollisionBody right = setup.config.collision.geometry.bodies.back();
  right.name = "right";
  right.start = setup.right;
  right.end = setup.right;
  setup.config.collision.geometry.bodies.push_back(right);
  setup.config.collision.geometry.pairs.push_back({"ball", "right"});
  return setup;
}

TEST(JointQpTest, CollisionRowsThatAdmitNoCommandTogetherRelaxToBrakingEveryJoint) {
  // Two obstacles whose rows admit no command together (TwoObstacles): the rows relax to braking
  // every joint, so every solve has a command, and the reference slows at once.
  auto const model = CreateOrFail(ArmConfig());
  TwoObstacles const setup = MakeTwoObstacles(model);
  ASSERT_TRUE(setup.opposed);

  auto qp = Make(model, setup.config);
  ASSERT_NE(qp, nullptr);
  double speed = 0.0;
  Drive(*qp, setup.start, setup.target, 300, [&](int tick, JointReference const& out) {
    if (tick == 1) {
      speed = out.velocity.norm();
    }
  });
  EXPECT_GE(qp->Diagnostics().collisionRelaxedSolves, 1U);
  EXPECT_LT(speed, setup.start.dq.norm());
  EXPECT_EQ(qp->Diagnostics().brakeSolves, 0U);
  EXPECT_FALSE(qp->Tail().stored);
}

TEST(JointQpTest, AMinimumViolationRelaxationFallsShortOfTheRowsLessThanBrakingEveryJoint) {
  // The same two rows that admit no command together (TwoObstacles), relaxed both ways from the
  // same state: the first command falls short of the rows' bounds by less with the minimum-
  // violation relaxation than with braking every joint, and over the approach the ball stays at
  // least as far from both obstacles. Neither faults, and the minimum-violation QP always solves.
  auto const model = CreateOrFail(ArmConfig());
  TwoObstacles const setup = MakeTwoObstacles(model);
  ASSERT_TRUE(setup.opposed);
  struct Outcome {
    double firstShortfall = -1.0;
    double closest = kInfinity;
    JointQpDiagnostics diagnostics;
  };
  auto approach = [&](JointQpCollisionRelaxation relaxation) {
    Outcome outcome;
    JointQpConfig config = setup.config;
    config.collisionRelaxation = relaxation;
    auto qp = Make(model, config);
    if (qp == nullptr) {
      return outcome;
    }
    Drive(*qp, setup.start, setup.target, 300, [&](int tick, JointReference const& out) {
      if (tick == 0) {
        EXPECT_TRUE(qp->Diagnostics().collisionRelaxed);
        outcome.firstShortfall = qp->Diagnostics().collisionViolation;
      }
      outcome.closest = std::min(
          {outcome.closest,
           Gap(model, out.position, setup.left, false),
           Gap(model, out.position, setup.right, false)});
    });
    outcome.diagnostics = qp->Diagnostics();
    return outcome;
  };
  Outcome const braking = approach(JointQpCollisionRelaxation::BrakeEveryJoint);
  Outcome const minimum = approach(JointQpCollisionRelaxation::MinimumViolation);
  EXPECT_GT(braking.firstShortfall, 0.0);
  EXPECT_LT(minimum.firstShortfall, braking.firstShortfall);
  EXPECT_GE(minimum.closest, braking.closest - 1e-9);
  for (Outcome const& outcome : {braking, minimum}) {
    EXPECT_GE(outcome.diagnostics.collisionRelaxedSolves, 1U);
    EXPECT_EQ(outcome.diagnostics.infeasibleSolves, 0U);
  }
  EXPECT_EQ(minimum.diagnostics.relaxationFallbacks, 0U);
}

TEST(JointQpTest, BrakingEachJointClosesWhatTheNormalModelHolds) {
  // A pair whose normal rate is 1 m/rad at each of two joints, one closing it at 1 rad/s and one
  // opening it at 1 rad/s: its closing speed is 0, and the collision rows' normal model (braking
  // along the normal at half of beta sum_j |r_j| a_max_j, BrakingExtent) lets it close no further.
  // Braking each joint on its own at its full limits (BrakingJerk, as Brake() does), the opening
  // joint, with four times the acceleration limit, stops first, and the pair closes by about
  // v^2/2 (1/a_close - 1/a_open) = 9.4 cm.
  double const h = 1e-3;
  double const jMax = 4000.0;
  double const aClose = 4.0;
  double const aOpen = 16.0;
  double const beta = JointQpConfig{}.brakingScale;
  JerkBrakingExtent const normal =
      BrakingExtent(0.0, 0.0, 0.5 * beta * (aClose + aOpen), 0.5 * beta * 2.0 * jMax, h);
  EXPECT_EQ(normal.distance, 0.0);
  // How far a joint at 1 rad/s moves braking on its own until its velocity first reaches zero.
  auto const stop = [&](double aMax) {
    double q = 0.0;
    double v = 1.0;
    double a = 0.0;
    for (int step = 0; step < 10000 && v > 0.0; ++step) {
      double const j = BrakingJerk(v, a, aMax, jMax, h);
      q += h * (v + h * (a / 2.0 + h * j / 6.0));
      v += h * (a + h * j / 2.0);
      a += h * j;
    }
    return q;
  };
  double const closed = stop(aClose) - stop(aOpen);
  EXPECT_NEAR(closed, 0.5 * (1.0 / aClose - 1.0 / aOpen), 0.005);
  EXPECT_GT(closed, normal.distance + 0.05);
}

/* CollisionConfig in JointQpCollisionInfeasible::Brake with a second 5 cm ball in the world, the
 * intruder, declared at the origin for SetCollisionBodyPose to place. */
JointQpConfig BrakeConfig(Eigen::Vector3d const& obstacle) {
  JointQpConfig config = CollisionConfig(obstacle, false);
  config.collision.geometry.bodies.push_back(
      {.name = "intruder", .frame = "world", .radius = 0.05});
  config.collision.geometry.pairs.push_back({"ball", "intruder"});
  config.collisionInfeasible = JointQpCollisionInfeasible::Brake;
  return config;
}

pinocchio::SE3 Placed(Eigen::Vector3d const& where) {
  return pinocchio::SE3{Eigen::Matrix3d::Identity(), where};
}

/* One tick of qp at `tick`, the measured state then following the reference. */
Status Step(JointQp& qp, RobotState& measured, int tick, JointReference& out) {
  measured.time = tick * kTick;
  Status const status = qp.Update(measured, out);
  measured.q = out.position;
  measured.dq = out.velocity;
  return status;
}

/* Resets qp to the fast approach toward its target with the intruder 10 m away, and runs `ticks`
 * ticks, every solve taking a command. */
void Approach(
    JointQp& qp,
    FastApproach const& setup,
    int ticks,
    RobotState& measured,
    JointReference& out) {
  std::optional<int32_t> const intruder = qp.FindCollisionBody("intruder");
  ASSERT_TRUE(intruder.has_value());
  ASSERT_EQ(qp.SetCollisionBodyPose(*intruder, Placed({10.0, 0.0, 0.0})), Status::Ok);
  measured = MakeState(setup.q, setup.v, 0.0, 0.0);
  ASSERT_EQ(qp.Reset(measured), Status::Ok);
  ASSERT_EQ(qp.SetTarget(setup.q + setup.v), Status::Ok);
  for (int tick = 0; tick < ticks; ++tick) {
    ASSERT_EQ(Step(qp, measured, tick, out), Status::Ok) << tick;
    ASSERT_FALSE(qp.Diagnostics().braked) << tick;
  }
}

TEST(JointQpTest, BrakeStepsPlayTheCertifiedTailBack) {
  // In brake mode each solve that takes a command stores its certified tail: its step, then every
  // joint braking at its full limits until it rests, checked on the raw pair distances. An
  // intruder then appears around the ball, so no command keeps its floor and every solve brakes.
  // Each brake step's reference is the stored tail's next state exactly, so the executed
  // reference's raw pair distances at each period are the certificate's (each at or above the 2 cm
  // floor), and the maxConsecutiveBrakes-th brake step faults. Nothing relaxes, and no pair counts
  // as unsafe.
  auto const model = CreateOrFail(ArmConfig());
  FastApproach const setup = MakeFastApproach(model, 0.6);
  JointQpConfig config = BrakeConfig(setup.obstacle);
  config.maxConsecutiveBrakes = 6;
  auto qp = Make(model, config);
  ASSERT_NE(qp, nullptr);
  RobotState measured;
  JointReference out;
  int constexpr kAccepted = 20;
  ASSERT_NO_FATAL_FAILURE(Approach(*qp, setup, kAccepted, measured, out));
  JointQpTail const certified = qp->Tail();
  ASSERT_TRUE(certified.stored);
  ASSERT_EQ(certified.next, 1);
  ASSERT_GT(certified.periods, config.maxConsecutiveBrakes);
  std::vector<double> distances;
  std::vector<std::vector<double>> certifiedDistances;
  for (int k = 1; k <= config.maxConsecutiveBrakes; ++k) {
    ASSERT_EQ(qp->CollisionDistances(certified.position.col(k), distances), Status::Ok);
    for (double const distance : distances) {
      EXPECT_GE(distance, config.collision.safetyDistance) << k;
    }
    certifiedDistances.push_back(distances);
  }

  std::optional<int32_t> const intruder = qp->FindCollisionBody("intruder");
  ASSERT_TRUE(intruder.has_value());
  Eigen::Vector3d const ball = FlangePose(model, out.position).translation();
  ASSERT_EQ(
      qp->SetCollisionBodyPose(*intruder, Placed(ball + Eigen::Vector3d{0.0, 0.0, 0.01})),
      Status::Ok);
  std::vector<Eigen::VectorXd> executed;
  for (int brake = 1; brake <= config.maxConsecutiveBrakes; ++brake) {
    Status const status = Step(*qp, measured, kAccepted + brake - 1, out);
    EXPECT_EQ(status, brake < config.maxConsecutiveBrakes ? Status::Ok : Status::SolverFailed)
        << brake;
    EXPECT_TRUE(qp->Diagnostics().braked) << brake;
    EXPECT_EQ(qp->Diagnostics().consecutiveBrakes, brake);
    EXPECT_TRUE(out.position == certified.position.col(brake)) << brake;
    EXPECT_TRUE(out.velocity == certified.velocity.col(brake)) << brake;
    EXPECT_TRUE(out.acceleration == certified.acceleration.col(brake)) << brake;
    executed.push_back(out.position);
  }
  // Measured with the geometry the certificate had.
  ASSERT_EQ(qp->SetCollisionBodyPose(*intruder, Placed({10.0, 0.0, 0.0})), Status::Ok);
  for (size_t k = 0; k < executed.size(); ++k) {
    ASSERT_EQ(qp->CollisionDistances(executed[k], distances), Status::Ok);
    ASSERT_EQ(distances.size(), certifiedDistances[k].size());
    for (size_t pair = 0; pair < distances.size(); ++pair) {
      EXPECT_NEAR(distances[pair], certifiedDistances[k][pair], 1e-12) << k << ", " << pair;
    }
  }
  JointQpDiagnostics const& diagnostics = qp->Diagnostics();
  EXPECT_EQ(diagnostics.brakeSolves, static_cast<uint64_t>(config.maxConsecutiveBrakes));
  EXPECT_EQ(diagnostics.brakeFaults, 1U);
  EXPECT_EQ(diagnostics.unsafePairSolves, 0U);
  EXPECT_EQ(diagnostics.collisionRelaxedSolves, 0U);
  // The collision brakes return Ok; only the faulting one's SolverFailed counts as failed.
  for (size_t status = 0; status < kJointQpStatusCount; ++status) {
    EXPECT_EQ(
        diagnostics.failedSolves[status],
        status == static_cast<size_t>(Status::SolverFailed) ? 1U : 0U)
        << status;
  }
}

TEST(JointQpTest, AnIntruderAheadRelaxPenetratesWhereBrakePlaysTheTailAndFaults) {
  // The same approach, then an intruder 2 mm (raw) ahead of the ball on its path, which no braking
  // stops it short of. Relax mode brakes the pair as hard as the boxes allow and the ball goes
  // into the intruder, every solve keeping a reference. Brake mode plays the stored tail back,
  // counts each brake step (no pair counts as unsafe, nothing relaxes), and its
  // maxConsecutiveBrakes-th brake step faults.
  auto const model = CreateOrFail(ArmConfig());
  FastApproach const setup = MakeFastApproach(model, 0.6);
  int constexpr kAccepted = 20;
  int constexpr kBrakes = 4;
  for (JointQpCollisionInfeasible const mode :
       {JointQpCollisionInfeasible::Relax, JointQpCollisionInfeasible::Brake}) {
    bool const brakeMode = mode == JointQpCollisionInfeasible::Brake;
    JointQpConfig config = BrakeConfig(setup.obstacle);
    config.collisionInfeasible = mode;
    config.maxConsecutiveBrakes = kBrakes;
    auto qp = Make(model, config);
    ASSERT_NE(qp, nullptr);
    RobotState measured;
    JointReference out;
    ASSERT_NO_FATAL_FAILURE(Approach(*qp, setup, kAccepted, measured, out));
    JointQpTail const certified = qp->Tail();
    EXPECT_EQ(certified.stored, brakeMode);

    Eigen::Vector3d const ball = FlangePose(model, out.position).translation();
    Eigen::Vector3d const heading =
        (FlangePose(model, out.position + 1e-6 * out.velocity).translation() - ball).normalized();
    std::optional<int32_t> const intruder = qp->FindCollisionBody("intruder");
    ASSERT_TRUE(intruder.has_value());
    ASSERT_EQ(
        qp->SetCollisionBodyPose(*intruder, Placed(ball + (0.03 + 0.05 + 0.002) * heading)),
        Status::Ok);
    double closest = kInfinity;
    std::vector<double> distances;
    int const ticks = brakeMode ? kBrakes : 30;
    for (int tick = 0; tick < ticks; ++tick) {
      Status const status = Step(*qp, measured, kAccepted + tick, out);
      ASSERT_EQ(qp->CollisionDistances(out.position, distances), Status::Ok);
      closest = std::min(closest, distances.at(1));
      if (!brakeMode) {
        EXPECT_EQ(status, Status::Ok) << tick;
        continue;
      }
      EXPECT_EQ(status, tick + 1 < kBrakes ? Status::Ok : Status::SolverFailed) << tick;
      EXPECT_TRUE(out.position == certified.position.col(tick + 1)) << tick;
    }
    JointQpDiagnostics const& diagnostics = qp->Diagnostics();
    if (brakeMode) {
      EXPECT_EQ(diagnostics.brakeSolves, static_cast<uint64_t>(kBrakes));
      EXPECT_EQ(diagnostics.brakeFaults, 1U);
      EXPECT_EQ(diagnostics.unsafePairSolves, 0U);
      EXPECT_EQ(diagnostics.collisionRelaxedSolves, 0U);
    } else {
      EXPECT_LT(closest, 0.0);
      EXPECT_GE(diagnostics.unsafePairSolves + diagnostics.collisionRelaxedSolves, 1U);
      EXPECT_EQ(diagnostics.brakeSolves, 0U);
      EXPECT_EQ(diagnostics.infeasibleSolves, 0U);
    }
  }
}

TEST(JointQpTest, EveryFailedSolveInBrakeModePlaysTheTail) {
  // An unreachable target (the largest double) leaves Ruckig without a plan and the PD law's
  // objective without a finite value, so every QP solve fails with Status::InvalidState, which is
  // not Infeasible. Relax mode then brakes each joint afresh (Brake()), which never quite stops.
  // Brake mode plays the reset's certified tail back instead, with either JointQpSolveFailure:
  // each reference is the tail's next state exactly, each solve counts as a brake (not as
  // infeasible) and once as a failed solve with its status, and once the tail has ended the
  // reference rests exactly.
  auto const model = CreateOrFail(ArmConfig());
  FastApproach const setup = MakeFastApproach(model, 0.6);
  Eigen::Vector3d const unreachable = Eigen::Vector3d::Constant(std::numeric_limits<double>::max());
  JointQpConfig config = BrakeConfig(setup.obstacle);
  config.maxConsecutiveBrakes = 1000000;
  auto run = [&](JointQpCollisionInfeasible mode, auto check) {
    JointQpConfig modeConfig = config;
    modeConfig.collisionInfeasible = mode;
    auto qp = Make(model, modeConfig);
    ASSERT_NE(qp, nullptr);
    std::optional<int32_t> const intruder = qp->FindCollisionBody("intruder");
    ASSERT_TRUE(intruder.has_value());
    ASSERT_EQ(qp->SetCollisionBodyPose(*intruder, Placed({10.0, 0.0, 0.0})), Status::Ok);
    RobotState measured = MakeState(setup.q, setup.v, 0.0, 0.0);
    ASSERT_EQ(qp->Reset(measured), Status::Ok);
    ASSERT_EQ(qp->SetTarget(unreachable), Status::Ok);
    check(*qp, measured);
  };
  auto const playsTheTail = [](JointQp& qp, RobotState& measured) {
    JointReference out;
    ASSERT_EQ(Step(qp, measured, 0, out), Status::InvalidState);
    JointQpTail const tail = qp.Tail();
    ASSERT_TRUE(tail.stored);
    EXPECT_EQ(tail.next, 1);
    EXPECT_TRUE(out.position == tail.position.col(0));
    int const ticks = tail.periods + 10;
    for (int tick = 1; tick < ticks; ++tick) {
      EXPECT_EQ(Step(qp, measured, tick, out), Status::InvalidState) << tick;
      int const column = std::min(tick, tail.periods);
      EXPECT_TRUE(out.position == tail.position.col(column)) << tick;
    }
    EXPECT_TRUE((out.velocity.array() == 0.0).all());
    EXPECT_TRUE((out.acceleration.array() == 0.0).all());
    EXPECT_EQ(qp.Diagnostics().brakeSolves, static_cast<uint64_t>(ticks));
    EXPECT_EQ(qp.Diagnostics().infeasibleSolves, 0U);
    EXPECT_EQ(qp.Diagnostics().brakeFaults, 0U);
    for (size_t status = 0; status < kJointQpStatusCount; ++status) {
      EXPECT_EQ(
          qp.Diagnostics().failedSolves[status],
          status == static_cast<size_t>(Status::InvalidState) ? static_cast<uint64_t>(ticks) : 0U)
          << status;
    }
  };
  for (JointQpSolveFailure const failure :
       {JointQpSolveFailure::BrakeAndFault, JointQpSolveFailure::Fault}) {
    config.solveFailure = failure;
    run(JointQpCollisionInfeasible::Brake, playsTheTail);
  }
  config.solveFailure = JointQpSolveFailure::BrakeAndFault;
  run(JointQpCollisionInfeasible::Relax, [](JointQp& qp, RobotState& measured) {
    JointReference out;
    for (int tick = 0; tick < 400; ++tick) {
      EXPECT_EQ(Step(qp, measured, tick, out), Status::InvalidState) << tick;
    }
    EXPECT_GT(out.velocity.norm() + out.acceleration.norm(), 0.0);
    EXPECT_EQ(qp.Diagnostics().brakeSolves, 0U);
    EXPECT_FALSE(qp.Tail().stored);
  });
}

TEST(JointQpTest, AFailedSolveBrakesWithBrakeAndFaultAndStreamsZeroJerkWithFault) {
  // Every solve fails with Status::InvalidState (an unreachable target, as in
  // EveryFailedSolveInBrakeModePlaysTheTail), in relax mode. BrakeAndFault, the default, brakes
  // each joint on its own as before (Brake(): BrakingJerk at the full limits from the command
  // state). Fault does not brake: the segment streams zero jerk, so the command state keeps the
  // velocity and acceleration the segment had. Both return the status, and each failed Update
  // counts once, under its status, an Update refused before any solve (time going back) too.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const q{0.2, -0.4, 0.6};
  Eigen::Vector3d const v{0.5, -0.3, 0.2};
  Eigen::Vector3d const unreachable = Eigen::Vector3d::Constant(std::numeric_limits<double>::max());
  EXPECT_EQ(JointQpConfig{}.solveFailure, JointQpSolveFailure::BrakeAndFault);
  int constexpr kTicks = 5;
  for (JointQpSolveFailure const failure :
       {JointQpSolveFailure::BrakeAndFault, JointQpSolveFailure::Fault}) {
    bool const fault = failure == JointQpSolveFailure::Fault;
    JointQpConfig config = Config();
    config.solveFailure = failure;
    auto qp = Make(model, config);
    ASSERT_NE(qp, nullptr);
    RobotState measured = MakeState(q, v, 0.0, 0.0);
    ASSERT_EQ(qp->Reset(measured), Status::Ok);
    ASSERT_EQ(qp->SetTarget(unreachable), Status::Ok);
    JointReference out;
    Eigen::Vector3d velocity = v;
    for (int tick = 0; tick < kTicks; ++tick) {
      EXPECT_EQ(Step(*qp, measured, tick, out), Status::InvalidState) << tick;
      JerkSegment const& segment = qp->Segment();
      for (Eigen::Index joint = 0; joint < 3; ++joint) {
        double const braking = BrakingJerk(
            segment.velocity[joint],
            segment.acceleration[joint],
            config.maxAcceleration[joint],
            config.maxJerk[joint],
            1.0 / config.solveRate);
        EXPECT_EQ(segment.jerk[joint], fault ? 0.0 : braking) << tick << ", " << joint;
        if (fault) {
          EXPECT_EQ(segment.acceleration[joint], 0.0) << tick << ", " << joint;
          EXPECT_NEAR(segment.velocity[joint], velocity[joint], 1e-12) << tick << ", " << joint;
        }
      }
      velocity = segment.velocity;
    }
    if (!fault) {
      // Braking slowed the fastest joint.
      EXPECT_LT(qp->Segment().velocity.cwiseAbs().maxCoeff(), v.cwiseAbs().maxCoeff());
    }
    for (size_t status = 0; status < kJointQpStatusCount; ++status) {
      EXPECT_EQ(
          qp->Diagnostics().failedSolves[status],
          status == static_cast<size_t>(Status::InvalidState) ? static_cast<uint64_t>(kTicks) : 0U)
          << status;
    }
    EXPECT_EQ(qp->Diagnostics().brakeSolves, 0U);
    ASSERT_EQ(qp->Reset(measured), Status::Ok);
    EXPECT_EQ(qp->Diagnostics().failedSolves[static_cast<size_t>(Status::InvalidState)], 0U);
    // An Update refused before any solve (time going back) counts once too.
    RobotState earlier = measured;
    earlier.time -= 1.0;
    EXPECT_EQ(qp->Update(earlier, out), Status::InvalidState);
    EXPECT_EQ(qp->Diagnostics().failedSolves[static_cast<size_t>(Status::InvalidState)], 1U);
    EXPECT_EQ(qp->Diagnostics().solves, 0U);
  }
}

TEST(JointQpTest, FaultModeMakesAnUnmetCertificateAnInfeasibleSolve) {
  // A reset at the safety distance, approaching fast (as in
  // ABrakeStepWithNoCertifiedTailFaultsAtOnce): the first solve's pair certificate goes unmet.
  // Relax mode lowers the pair's row and takes a command (an unsafe pair). Fault mode weakens no
  // row and plays no tail: the solve returns Status::Infeasible, its cause recorded as for any
  // infeasible solve, counted in unsafePairFaults and not as an unsafe or relaxed solve. With
  // solveFailure BrakeAndFault the reference then brakes each joint on its own (BrakingJerk), with
  // Fault it streams zero jerk. With two pairs whose rows also admit no command together
  // (TwoObstacles), the unmet certificates come first. Fault mode needs collision rows.
  auto const model = CreateOrFail(ArmConfig());
  FastApproach const setup = MakeFastApproach(model, 0.0);
  JointReference out;
  auto const reset = [&](JointQp& qp, RobotState const& start, Eigen::Vector3d const& target) {
    RobotState measured = start;
    EXPECT_EQ(qp.Reset(measured), Status::Ok);
    EXPECT_EQ(qp.SetTarget(target), Status::Ok);
    return measured;
  };
  RobotState const start = MakeState(setup.q, setup.v, 0.0, 0.0);
  {
    auto qp = Make(model, CollisionConfig(setup.obstacle, false));
    ASSERT_NE(qp, nullptr);
    RobotState measured = reset(*qp, start, setup.q + setup.v);
    ASSERT_EQ(Step(*qp, measured, 0, out), Status::Ok);
    ASSERT_EQ(qp->Diagnostics().unsafePairSolves, 1U);
  }
  for (JointQpSolveFailure const failure :
       {JointQpSolveFailure::BrakeAndFault, JointQpSolveFailure::Fault}) {
    JointQpConfig config = CollisionConfig(setup.obstacle, false);
    config.collisionInfeasible = JointQpCollisionInfeasible::Fault;
    config.solveFailure = failure;
    auto qp = Make(model, config);
    ASSERT_NE(qp, nullptr);
    RobotState measured = reset(*qp, start, setup.q + setup.v);
    EXPECT_EQ(Step(*qp, measured, 0, out), Status::Infeasible);
    JointQpDiagnostics const& diagnostics = qp->Diagnostics();
    EXPECT_EQ(diagnostics.unsafePairFaults, 1U);
    EXPECT_EQ(diagnostics.collisionConflictFaults, 0U);
    EXPECT_EQ(diagnostics.unsafePairSolves, 0U);
    EXPECT_EQ(diagnostics.collisionRelaxedSolves, 0U);
    EXPECT_EQ(diagnostics.infeasibleSolves, 1U);
    EXPECT_EQ(diagnostics.failure, JointQpFailure::Collision);
    EXPECT_EQ(diagnostics.failedSolves[static_cast<size_t>(Status::Infeasible)], 1U);
    EXPECT_EQ(diagnostics.brakeSolves, 0U);
    EXPECT_FALSE(qp->Tail().stored);
    JerkSegment const& segment = qp->Segment();
    for (Eigen::Index joint = 0; joint < 3; ++joint) {
      double const braking = BrakingJerk(
          segment.velocity[joint],
          segment.acceleration[joint],
          config.maxAcceleration[joint],
          config.maxJerk[joint],
          1.0 / config.solveRate);
      EXPECT_EQ(segment.jerk[joint], failure == JointQpSolveFailure::Fault ? 0.0 : braking)
          << joint;
    }
  }
  TwoObstacles const two = MakeTwoObstacles(model);
  JointQpConfig twoConfig = two.config;
  twoConfig.collisionInfeasible = JointQpCollisionInfeasible::Fault;
  auto qp = Make(model, twoConfig);
  ASSERT_NE(qp, nullptr);
  RobotState measured = reset(*qp, two.start, two.target);
  EXPECT_EQ(Step(*qp, measured, 0, out), Status::Infeasible);
  EXPECT_EQ(qp->Diagnostics().unsafePairFaults, 1U);
  EXPECT_EQ(qp->Diagnostics().collisionConflictFaults, 0U);
  EXPECT_EQ(qp->Diagnostics().collisionRelaxedSolves, 0U);

  std::string error;
  JointQpConfig noRows = Config();
  noRows.collisionInfeasible = JointQpCollisionInfeasible::Fault;
  EXPECT_EQ(JointQp::Create(model, noRows, error), nullptr);
  EXPECT_NE(error.find("fault mode"), std::string::npos) << error;
}

TEST(JointQpTest, ABrakeStepWithNoCertifiedTailFaultsAtOnce) {
  // A reset at the safety distance, approaching fast: braking every joint from the reset state
  // closes the pair below its floor, so no tail is stored. The first solve brakes (its pair's
  // certificate is unmet), and with no tail that brake faults at once.
  auto const model = CreateOrFail(ArmConfig());
  FastApproach const setup = MakeFastApproach(model, 0.0);
  JointQpConfig config = CollisionConfig(setup.obstacle, false);
  config.collisionInfeasible = JointQpCollisionInfeasible::Brake;
  auto qp = Make(model, config);
  ASSERT_NE(qp, nullptr);
  RobotState measured = MakeState(setup.q, setup.v, 0.0, 0.0);
  ASSERT_EQ(qp->Reset(measured), Status::Ok);
  ASSERT_EQ(qp->SetTarget(setup.q + setup.v), Status::Ok);
  JointReference out;
  EXPECT_EQ(Step(*qp, measured, 0, out), Status::SolverFailed);
  EXPECT_FALSE(qp->Tail().stored);
  EXPECT_EQ(qp->Diagnostics().brakeSolves, 1U);
  EXPECT_EQ(qp->Diagnostics().brakeFaults, 1U);
  EXPECT_EQ(qp->Diagnostics().failedSolves[static_cast<size_t>(Status::SolverFailed)], 1U);
}

/* The least distance a joint moving at speed v with no acceleration travels while it stops within
 * aMax and jMax (continuous time). */
double MinimalStop(double v, double aMax, double jMax) {
  return v <= aMax * aMax / jMax ? v * std::sqrt(v / jMax)
                                 : v * v / (2.0 * aMax) + v * aMax / (2.0 * jMax);
}

/* The tail a brake-mode qp stores at a reset at q moving at v (every joint braking from the reset
 * state), read after a first solve that fails (an unreachable target) and so plays it back. */
JointQpTail ResetTail(
    std::shared_ptr<RobotModel const> const& model,
    JointQpConfig const& config,
    Eigen::Vector3d const& q,
    Eigen::Vector3d const& v) {
  auto qp = Make(model, config);
  if (qp == nullptr) {
    return {};
  }
  std::optional<int32_t> const intruder = qp->FindCollisionBody("intruder");
  EXPECT_TRUE(intruder.has_value());
  if (!intruder.has_value()) {
    return {};
  }
  EXPECT_EQ(qp->SetCollisionBodyPose(*intruder, Placed({10.0, 0.0, 0.0})), Status::Ok);
  RobotState measured = MakeState(q, v, 0.0, 0.0);
  EXPECT_EQ(qp->Reset(measured), Status::Ok);
  EXPECT_EQ(
      qp->SetTarget(Eigen::Vector3d::Constant(std::numeric_limits<double>::max())), Status::Ok);
  JointReference out;
  EXPECT_EQ(Step(*qp, measured, 0, out), Status::InvalidState);
  return qp->Tail();
}

/* A stored tail lands exactly at rest: every period's jerk and the acceleration it reaches within
 * the limits, each column the cubic of the one before (no jump in velocity or acceleration), and
 * rest at its end. */
void ExpectLandsAtRest(JointQpTail const& tail, JointQpConfig const& config) {
  double const h = 1.0 / config.solveRate;
  ASSERT_TRUE(tail.stored);
  ASSERT_GT(tail.periods, 1);
  for (int k = 0; k < tail.periods; ++k) {
    for (Eigen::Index joint = 0; joint < tail.position.rows(); ++joint) {
      double const v = tail.velocity(joint, k);
      double const a = tail.acceleration(joint, k);
      double const j = tail.jerk(joint, k);
      EXPECT_NEAR(j, 0.0, config.maxJerk[joint] * (1.0 + 1e-6)) << k << ", " << joint;
      EXPECT_NEAR(tail.acceleration(joint, k + 1), 0.0, config.maxAcceleration[joint] + 1e-9)
          << k << ", " << joint;
      EXPECT_NEAR(
          tail.position(joint, k + 1),
          tail.position(joint, k) + h * (v + h * (a / 2.0 + h * j / 6.0)),
          1e-12)
          << k << ", " << joint;
      EXPECT_NEAR(tail.velocity(joint, k + 1), v + h * (a + h * j / 2.0), 1e-9)
          << k << ", " << joint;
      EXPECT_NEAR(tail.acceleration(joint, k + 1), a + h * j, 1e-9) << k << ", " << joint;
    }
  }
  EXPECT_TRUE((tail.velocity.col(tail.periods).array() == 0.0).all());
  EXPECT_TRUE((tail.acceleration.col(tail.periods).array() == 0.0).all());
}

TEST(JointQpTest, EveryStoredTailLandsExactlyAtRestWithinTheLimits) {
  // Repeated BrakingJerk never stops a joint (at the O1 bank's limits, 200 Hz, a_max 9 and j_max
  // 4500, a period's braking steps past its ramp's window). Each stored tail's braking lands
  // instead: at the test arm's limits and the O1 bank's, from slow starts (every joint under 0.16
  // rad/s) and from the fast approach, the tail reaches rest exactly, with every jerk and
  // acceleration within the limits and no jump. From zero acceleration each joint's farthest
  // excursion along its velocity is at least its minimal stop, so the tail the check sweeps,
  // period by period to rest, holds the whole stop. Accepted steps' tails (the acceleration not
  // zero) land the same way.
  auto const model = CreateOrFail(ArmConfig());
  FastApproach const setup = MakeFastApproach(model, 0.6);
  JointQpConfig o1 = BrakeConfig(setup.obstacle);
  o1.solveRate = 200.0;
  o1.maxAcceleration = Eigen::Vector3d::Constant(9.0);
  o1.maxJerk = Eigen::Vector3d::Constant(4500.0);
  std::vector<Eigen::Vector3d> const starts{
      {0.15, -0.1, 0.05}, {0.0125, 0.0325, -0.002}, {0.1575, 0.0, -0.159}, setup.v};
  for (JointQpConfig const& config : {BrakeConfig(setup.obstacle), o1}) {
    double const h = 1.0 / config.solveRate;
    for (Eigen::Vector3d const& v : starts) {
      JointQpTail const tail = ResetTail(model, config, setup.q, v);
      ASSERT_NO_FATAL_FAILURE(ExpectLandsAtRest(tail, config)) << v.transpose();
      for (Eigen::Index joint = 0; joint < 3; ++joint) {
        double const side = v[joint] < 0.0 ? -1.0 : 1.0;
        double farthest = 0.0;
        for (int k = 0; k < tail.periods; ++k) {
          for (int sample = 1; sample <= 50; ++sample) {
            double const t = h * sample / 50.0;
            double const q = tail.position(joint, k) +
                t *
                    (tail.velocity(joint, k) +
                     t * (tail.acceleration(joint, k) / 2.0 + t * tail.jerk(joint, k) / 6.0));
            farthest = std::max(farthest, side * (q - tail.position(joint, 0)));
          }
        }
        EXPECT_GE(
            farthest,
            MinimalStop(std::abs(v[joint]), config.maxAcceleration[joint], config.maxJerk[joint]) *
                (1.0 - 1e-3))
            << v.transpose() << ", " << joint;
      }
    }
  }
  JointQpConfig const config = BrakeConfig(setup.obstacle);
  auto qp = Make(model, config);
  ASSERT_NE(qp, nullptr);
  RobotState measured;
  JointReference out;
  for (int ticks : {3, 20}) {
    ASSERT_NO_FATAL_FAILURE(Approach(*qp, setup, ticks, measured, out));
    EXPECT_GT(qp->Tail().acceleration.col(0).norm(), 0.0) << ticks;
    ExpectLandsAtRest(qp->Tail(), config);
  }
}

TEST(JointQpTest, ATailBoundaryBelowTheFloorPassesOnlyWithinTheFloorSlack) {
  // At rest, an intruder appears 0.3 mm inside its pair's 2 cm floor (set at the first solve, with
  // the intruder far): the rows' certificate holds (the pair does not close), and the tail, rest,
  // has every period boundary 0.3 mm below the floor. With tailFloorSlack 0.5 mm the check passes
  // and the solve takes its command; with no slack it fails and the solve brakes.
  auto const model = CreateOrFail(ArmConfig());
  FastApproach const setup = MakeFastApproach(model, 0.6);
  for (double const slack : {0.0005, 0.0}) {
    JointQpConfig config = BrakeConfig(setup.obstacle);
    config.tailFloorSlack = slack;
    auto qp = Make(model, config);
    ASSERT_NE(qp, nullptr);
    std::optional<int32_t> const intruder = qp->FindCollisionBody("intruder");
    ASSERT_TRUE(intruder.has_value());
    ASSERT_EQ(qp->SetCollisionBodyPose(*intruder, Placed({10.0, 0.0, 0.0})), Status::Ok);
    RobotState measured = MakeState(setup.q, Eigen::Vector3d::Zero(), 0.0, 0.0);
    ASSERT_EQ(qp->Reset(measured), Status::Ok);
    ASSERT_EQ(qp->SetTarget(setup.q), Status::Ok);
    JointReference out;
    ASSERT_EQ(Step(*qp, measured, 0, out), Status::Ok);
    ASSERT_FALSE(qp->Diagnostics().braked);
    double const inside = config.collision.safetyDistance - 0.0003;
    Eigen::Vector3d const ball = FlangePose(model, out.position).translation();
    ASSERT_EQ(
        qp->SetCollisionBodyPose(
            *intruder, Placed(ball + (0.03 + 0.05 + inside) * Eigen::Vector3d::UnitZ())),
        Status::Ok);
    std::vector<double> distances;
    ASSERT_EQ(qp->CollisionDistances(out.position, distances), Status::Ok);
    ASSERT_NEAR(distances.at(1), inside, 1e-9);
    EXPECT_EQ(Step(*qp, measured, 1, out), Status::Ok) << slack;
    EXPECT_EQ(qp->Diagnostics().braked, slack == 0.0) << slack;
    EXPECT_EQ(qp->Diagnostics().unsafePairSolves, 0U) << slack;
    EXPECT_EQ(qp->Diagnostics().brakeSolves, slack == 0.0 ? 1U : 0U) << slack;
  }
  // The slack never takes a boundary below 0: a pair 0.2 mm apart at the reset (its floor that
  // gap) that then overlaps by 0.1 mm brakes, though it is within the slack of its floor.
  JointQpConfig config = BrakeConfig(setup.obstacle);
  config.tailFloorSlack = 0.0005;
  auto qp = Make(model, config);
  ASSERT_NE(qp, nullptr);
  std::optional<int32_t> const intruder = qp->FindCollisionBody("intruder");
  ASSERT_TRUE(intruder.has_value());
  Eigen::Vector3d const ball = FlangePose(model, setup.q).translation();
  auto const place = [&](double gap) {
    return qp->SetCollisionBodyPose(
        *intruder, Placed(ball + (0.03 + 0.05 + gap) * Eigen::Vector3d::UnitZ()));
  };
  ASSERT_EQ(place(0.0002), Status::Ok);
  RobotState measured = MakeState(setup.q, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(qp->Reset(measured), Status::Ok);
  ASSERT_EQ(qp->SetTarget(setup.q), Status::Ok);
  JointReference out;
  ASSERT_EQ(Step(*qp, measured, 0, out), Status::Ok);
  ASSERT_FALSE(qp->Diagnostics().braked);
  ASSERT_EQ(place(-0.0001), Status::Ok);
  EXPECT_NE(Step(*qp, measured, 1, out), Status::SolverFailed);
  EXPECT_TRUE(qp->Diagnostics().braked);
}

TEST(JointQpTest, RejectsBrakeModeWithoutCollisionRowsABrakeLimitOrAFloorSlackBelowSafety) {
  auto const model = CreateOrFail(ArmConfig());
  std::string error;
  JointQpConfig noRows = Config();
  noRows.collisionInfeasible = JointQpCollisionInfeasible::Brake;
  EXPECT_EQ(JointQp::Create(model, noRows, error), nullptr);
  EXPECT_NE(error.find("brake mode"), std::string::npos);
  JointQpConfig noLimit = CollisionConfig(Eigen::Vector3d::Zero(), false);
  noLimit.collisionInfeasible = JointQpCollisionInfeasible::Brake;
  noLimit.maxConsecutiveBrakes = 0;
  EXPECT_EQ(JointQp::Create(model, noLimit, error), nullptr);
  // The floor slack is finite, at least 0 and below the safety distance (2 cm here).
  for (double const slack : {-1e-4, std::numeric_limits<double>::quiet_NaN(), 0.02}) {
    JointQpConfig badSlack = CollisionConfig(Eigen::Vector3d::Zero(), false);
    badSlack.collisionInfeasible = JointQpCollisionInfeasible::Brake;
    badSlack.tailFloorSlack = slack;
    EXPECT_EQ(JointQp::Create(model, badSlack, error), nullptr) << slack;
    EXPECT_NE(error.find("tail floor slack"), std::string::npos) << error;
  }
  JointQpConfig withSlack = CollisionConfig(Eigen::Vector3d::Zero(), false);
  withSlack.collisionInfeasible = JointQpCollisionInfeasible::Brake;
  withSlack.tailFloorSlack = 0.0199;
  EXPECT_NE(JointQp::Create(model, withSlack, error), nullptr) << error;
}

TEST(JointQpTest, RejectsMissingLimitsOneStepCollisionAndBoxPairs) {
  auto const model = CreateOrFail(ArmConfig());
  std::string error;
  JointQpConfig noJerk = Config();
  noJerk.maxJerk.resize(0);
  EXPECT_EQ(JointQp::Create(model, noJerk, error), nullptr);
  JointQpConfig oneStep = CollisionConfig(Eigen::Vector3d::Zero(), false);
  oneStep.collision.mode = DiffIkCollisionMode::OneStep;
  EXPECT_EQ(JointQp::Create(model, oneStep, error), nullptr);
  JointQpConfig boxes = CollisionConfig(Eigen::Vector3d::Zero(), true);
  boxes.collision.geometry.bodies[0].shape = CollisionShape::Box;
  boxes.collision.geometry.bodies[0].halfExtents = Eigen::Vector3d::Constant(0.01);
  boxes.collision.geometry.bodies[0].radius = 0.0;
  EXPECT_EQ(JointQp::Create(model, boxes, error), nullptr);
  EXPECT_NE(error.find("two boxes"), std::string::npos);
}

TEST(JointQpTest, EffortRowsThatLeaveNoCommandAreDroppedOrFault) {
  // At rest where gravity needs twice the torque a bound allows, the effort rows admit no command
  // within the jerk box. Drop, the default, solves again without them and takes that command,
  // counted in effortDroppedSolves. Fault keeps them: the solve returns Infeasible for Effort,
  // counted in effortFaults and not as dropped, with zero jerk under JointQpSolveFailure::Fault.
  // With loose effort rows and collision rows that admit no command together on their own
  // (TwoObstacles), Fault relaxes the collision rows with the effort rows kept and counts no effort
  // fault, where Drop drops them. Fault needs effort rows.
  auto const model = CreateOrFail(ArmConfig());
  Eigen::Vector3d const q{0.2, -0.4, 0.6};
  RobotState const rest = MakeState(q, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ModelWorkspace workspace{model};
  ASSERT_EQ(workspace.Update(rest), Status::Ok);
  double const bound = 0.5 * workspace.Bias().cwiseAbs().maxCoeff();
  // From rest a solve moves joint i's M a + b by at most h j_max sum_k |M_ik|, short of the bound.
  double const reach =
      kTick * kMaxJerk * workspace.MassMatrix().cwiseAbs().rowwise().sum().maxCoeff();
  ASSERT_GT(bound, reach);
  EXPECT_EQ(JointQpConfig{}.effortInfeasible, JointQpEffortInfeasible::Drop);
  for (JointQpEffortInfeasible const mode :
       {JointQpEffortInfeasible::Drop, JointQpEffortInfeasible::Fault}) {
    bool const fault = mode == JointQpEffortInfeasible::Fault;
    JointQpConfig config = Config();
    config.effort.lower = Eigen::Vector3d::Constant(-bound);
    config.effort.upper = Eigen::Vector3d::Constant(bound);
    config.effortInfeasible = mode;
    config.solveFailure = JointQpSolveFailure::Fault;
    auto qp = Make(model, config);
    ASSERT_NE(qp, nullptr);
    ASSERT_EQ(qp->Reset(rest), Status::Ok);
    JointReference out;
    EXPECT_EQ(qp->Update(rest, out), fault ? Status::Infeasible : Status::Ok);
    JointQpDiagnostics const& diagnostics = qp->Diagnostics();
    EXPECT_EQ(diagnostics.effortDropped, !fault);
    EXPECT_EQ(diagnostics.effortDroppedSolves, fault ? 0U : 1U);
    EXPECT_EQ(diagnostics.effortFaults, fault ? 1U : 0U);
    EXPECT_EQ(diagnostics.infeasibleSolves, fault ? 1U : 0U);
    EXPECT_EQ(diagnostics.failure, fault ? JointQpFailure::Effort : JointQpFailure::None);
    EXPECT_EQ(diagnostics.failedSolves[static_cast<size_t>(Status::Infeasible)], fault ? 1U : 0U);
    if (fault) {
      EXPECT_EQ(qp->Segment().jerk.cwiseAbs().maxCoeff(), 0.0);
    }
  }

  TwoObstacles const two = MakeTwoObstacles(model);
  ASSERT_EQ(workspace.Update(two.start), Status::Ok);
  double const loose = 10.0 * (1.0 + workspace.Bias().cwiseAbs().maxCoeff());
  for (JointQpEffortInfeasible const mode :
       {JointQpEffortInfeasible::Drop, JointQpEffortInfeasible::Fault}) {
    bool const fault = mode == JointQpEffortInfeasible::Fault;
    JointQpConfig config = two.config;
    config.effort.lower = Eigen::Vector3d::Constant(-loose);
    config.effort.upper = Eigen::Vector3d::Constant(loose);
    config.effortInfeasible = mode;
    auto qp = Make(model, config);
    ASSERT_NE(qp, nullptr);
    ASSERT_EQ(qp->Reset(two.start), Status::Ok);
    ASSERT_EQ(qp->SetTarget(two.target), Status::Ok);
    JointReference out;
    EXPECT_EQ(qp->Update(two.start, out), Status::Ok);
    JointQpDiagnostics const& diagnostics = qp->Diagnostics();
    EXPECT_TRUE(diagnostics.collisionRelaxed);
    EXPECT_EQ(diagnostics.effortFaults, 0U);
    EXPECT_EQ(diagnostics.effortDroppedSolves, fault ? 0U : 1U);
  }

  std::string error;
  JointQpConfig noRows = Config();
  noRows.effortInfeasible = JointQpEffortInfeasible::Fault;
  EXPECT_EQ(JointQp::Create(model, noRows, error), nullptr);
  EXPECT_NE(error.find("effort fault mode needs effort rows"), std::string::npos) << error;
}

} // namespace
} // namespace superdex::control
