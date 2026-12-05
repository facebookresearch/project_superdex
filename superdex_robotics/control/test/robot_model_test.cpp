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

#include <superdex/control/robot_model.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/explog.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::ArmUrdf;
using test::CreateOrFail;
using test::MakeState;

TEST(RobotModelTest, LumpedHandLoadCancelsHandGravityInExcludeActuatorMode) {
  // The actuator owns the bare arm plus the straight finger lumped into one body at the flange,
  // exactly as a libfranka set_load would describe it.
  RobotModelConfig config = ArmConfig();
  config.gravityCompensation = GravityCompensation::ExcludeActuatorModel;
  config.actuator.urdf = ArmUrdf(/*withHand=*/false);
  pinocchio::SE3 const flangeFromFinger{
      Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitX()),
      Eigen::Vector3d{0.05, 0.0, 0.0}};
  config.actuator.load = LumpedLoad{
      .frame = "flange",
      .mass = 0.4,
      .centerOfMass = flangeFromFinger.act(Eigen::Vector3d{0.05, 0.0, 0.0}),
      .inertia = flangeFromFinger.rotation() * Eigen::Vector3d{0.01, 0.02, 0.03}.asDiagonal() *
          flangeFromFinger.rotation().transpose()};
  auto const model = CreateOrFail(config);
  ModelWorkspace workspace{model};

  ASSERT_EQ(
      workspace.Update(MakeState({0.4, -0.7, 1.1}, Eigen::Vector3d::Zero(), 0.0, 0.0)), Status::Ok);
  EXPECT_LT(workspace.Gravity().norm(), 1e-9);
  EXPECT_GT(workspace.ActuatorGravity().norm(), 1.0);

  // Bending the finger moves its mass away from the configured load; only that difference is
  // left for the controller.
  ASSERT_EQ(
      workspace.Update(MakeState({0.4, -0.7, 1.1}, Eigen::Vector3d::Zero(), 1.2, 0.0)), Status::Ok);
  EXPECT_GT(workspace.Gravity().norm(), 1e-3);
}

TEST(RobotModelTest, LumpedLoadInertiaMustBePhysical) {
  RobotModelConfig config = ArmConfig();
  config.gravityCompensation = GravityCompensation::ExcludeActuatorModel;
  config.actuator.urdf = ArmUrdf(/*withHand=*/false);
  config.actuator.load =
      LumpedLoad{.frame = "flange", .mass = 0.4, .inertia = Eigen::Matrix3d::Zero()};
  std::string error;
  EXPECT_NE(RobotModel::Create(config, error), nullptr) << error;

  for (Eigen::Vector3d const& moments :
       {Eigen::Vector3d{0.01, 0.01, 0.05}, Eigen::Vector3d{-0.01, 0.02, 0.02}}) {
    config.actuator.load->inertia = moments.asDiagonal();
    EXPECT_EQ(RobotModel::Create(config, error), nullptr);
    EXPECT_NE(error.find("physical inertia"), std::string::npos) << error;
  }
}

TEST(RobotModelTest, ActuatorGravityIsReportedWhenActuatorCompensatesEverything) {
  // An actuator that compensates everything (e.g. a Franka whose Desk load covers the hand) still
  // adds its gravity after the command, so controllers need it to bound the motor torque.
  RobotModelConfig config = ArmConfig();
  config.gravityCompensation = GravityCompensation::None;
  config.actuator.urdf = ArmUrdf(/*withHand=*/false);
  ModelWorkspace workspace{CreateOrFail(config)};
  ASSERT_EQ(
      workspace.Update(MakeState({0.4, -0.7, 1.1}, Eigen::Vector3d::Zero(), 0.0, 0.0)), Status::Ok);
  EXPECT_EQ(workspace.Gravity(), Eigen::Vector3d::Zero());
  EXPECT_GT(workspace.ActuatorGravity().norm(), 1.0);
}

TEST(RobotModelTest, FullGravityWithActuatorModelIsRejected) {
  RobotModelConfig config = ArmConfig();
  config.gravityCompensation = GravityCompensation::Full;
  config.actuator.urdf = ArmUrdf(/*withHand=*/false);
  std::string error;
  EXPECT_EQ(RobotModel::Create(config, error), nullptr);
}

TEST(RobotModelTest, ActuatorAxisMismatchIsRejected) {
  RobotModelConfig config = ArmConfig();
  // Same joint names and placements but a different joint2 axis is a different robot.
  config.gravityCompensation = GravityCompensation::ExcludeActuatorModel;
  config.actuator.urdf = ArmUrdf(/*withHand=*/false);
  std::string const joint2Axis = "<axis xyz='0 1 0'/>";
  auto const joint2AxisOffset = config.actuator.urdf.find(joint2Axis);
  ASSERT_NE(joint2AxisOffset, std::string::npos);
  config.actuator.urdf.replace(joint2AxisOffset, joint2Axis.size(), "<axis xyz='0 0 1'/>");
  std::string error;
  EXPECT_EQ(RobotModel::Create(config, error), nullptr);
  EXPECT_NE(error.find("joint2"), std::string::npos) << error;
}

TEST(RobotModelTest, OffsetFrameKinematicsMatchFiniteDifferences) {
  RobotModelConfig config = ArmConfig();
  pinocchio::SE3 const offset{
      Eigen::AngleAxisd(0.7, Eigen::Vector3d{1.0, 2.0, 3.0}.normalized()).toRotationMatrix(),
      Eigen::Vector3d{0.02, 0.03, -0.01}};
  config.frames = {{.name = "tool", .parentFrame = "finger", .placement = offset}};
  auto const model = CreateOrFail(config);
  FrameId const tool = *model->FindFrame("tool");
  ModelWorkspace workspace{model};

  // Constant joint velocity (zero joint acceleration) through a generic configuration.
  Eigen::Vector3d const q0{0.3, -0.5, 0.8};
  Eigen::Vector3d const dq{0.7, -1.1, 0.9};
  double const qHand0 = 0.4;
  double const dqHand = -0.6;
  auto poseAndTwist = [&](double t) {
    EXPECT_EQ(
        workspace.Update(MakeState(q0 + t * dq, dq, qHand0 + t * dqHand, dqHand)), Status::Ok);
    return std::pair{workspace.FramePose(tool), workspace.FrameVelocity(tool)};
  };
  double const h = 1e-5;
  auto const [poseMinus, twistMinus] = poseAndTwist(-h);
  auto const [posePlus, twistPlus] = poseAndTwist(h);
  auto const [pose, twist] = poseAndTwist(0.0);

  Vector6d numericTwist;
  numericTwist.head<3>() = (posePlus.translation() - poseMinus.translation()) / (2 * h);
  numericTwist.tail<3>() =
      pinocchio::log3(posePlus.rotation() * poseMinus.rotation().transpose()) / (2 * h);
  EXPECT_TRUE(twist.isApprox(numericTwist, 1e-6)) << twist.transpose() << "\n"
                                                  << numericTwist.transpose();

  Vector6d numericBias;
  numericBias.head<3>() =
      (posePlus.translation() - 2 * pose.translation() + poseMinus.translation()) / (h * h);
  numericBias.tail<3>() = (twistPlus.tail<3>() - twistMinus.tail<3>()) / (2 * h);
  EXPECT_TRUE(workspace.FrameBiasAcceleration(tool).isApprox(numericBias, 1e-4));

  // With the hand still, the controlled-joint Jacobian alone reproduces the frame twist.
  ASSERT_EQ(workspace.Update(MakeState(q0, dq, qHand0, 0.0)), Status::Ok);
  Matrix6Xd jacobian(6, 3);
  workspace.FrameJacobian(tool, jacobian);
  EXPECT_TRUE((jacobian * dq).isApprox(workspace.FrameVelocity(tool), 1e-12));
}

TEST(RobotModelTest, ControlledOrderAndArmatureMapConsistently) {
  RobotModelConfig forward = ArmConfig();
  RobotModelConfig reversed = ArmConfig();
  reversed.controlledJoints = {"joint3", "joint2", "joint1"};
  reversed.armature = Eigen::Vector3d{0.3, 0.2, 0.1};
  auto const forwardModel = CreateOrFail(forward);
  auto const reversedModel = CreateOrFail(reversed);

  // The auxiliary joint is locked out; only controlled and passive joints remain.
  EXPECT_EQ(forwardModel->PinocchioModel().nv, 4);

  ModelWorkspace forwardWorkspace{forwardModel};
  ModelWorkspace reversedWorkspace{reversedModel};
  Eigen::Vector3d const q{0.2, 0.9, -0.4};
  Eigen::Vector3d const dq{-0.5, 0.3, 1.2};
  ASSERT_EQ(forwardWorkspace.Update(MakeState(q, dq, 0.3, 0.8)), Status::Ok);
  ASSERT_EQ(reversedWorkspace.Update(MakeState(q.reverse(), dq.reverse(), 0.3, 0.8)), Status::Ok);

  Eigen::Matrix3d const flip = Eigen::Matrix3d::Identity().rowwise().reverse();
  Eigen::Matrix3d const expectedMass = flip * forwardWorkspace.MassMatrix() * flip +
      Eigen::Vector3d{0.3, 0.2, 0.1}.asDiagonal().toDenseMatrix();
  EXPECT_TRUE(reversedWorkspace.MassMatrix().isApprox(expectedMass, 1e-12));
  // Bias does not depend on armature.
  EXPECT_TRUE(reversedWorkspace.Bias().isApprox(flip * forwardWorkspace.Bias(), 1e-12));
}

TEST(RobotModelTest, PositionLimitOverridesAreAcceptedForDegenerateUrdfLimits) {
  RobotModelConfig config;
  config.urdf =
      "<robot name='degenerate'><link name='base'/><link name='arm'/>"
      "<joint name='joint' type='revolute'><parent link='base'/><child link='arm'/>"
      "<axis xyz='0 0 1'/><limit lower='0' upper='0' velocity='2' effort='10'/>"
      "</joint></robot>";
  config.controlledJoints = {"joint"};
  config.limitOverrides.positionLower = Eigen::VectorXd::Constant(1, -1.2);
  config.limitOverrides.positionUpper = Eigen::VectorXd::Constant(1, 1.2);

  std::string error;
  auto const model = RobotModel::Create(config, error);

  ASSERT_NE(model, nullptr) << error;
  EXPECT_EQ(model->Limits().positionLower[0], -1.2);
  EXPECT_EQ(model->Limits().positionUpper[0], 1.2);
}

/* libfranka's FR3 envelope constants for joints 1, 2 and 6 on the test arm's three joints. */
VelocityEnvelope Fr3Envelope() {
  return {
      .positionLower = Eigen::Vector3d{-2.75010, -1.79180, 0.54092},
      .positionUpper = Eigen::Vector3d{2.75010, 1.79180, 4.52050},
      .gain = Eigen::Vector3d{12.0, 5.17, 11.0},
      .offset = Eigen::Vector3d{0.30, 0.20, 0.35}};
}

TEST(RobotModelTest, VelocityEnvelopeMatchesTheFr3Limits) {
  // libfranka's limits at hand-evaluated positions: the right FR3's J6 at q = 3.123, where it froze
  // on 2026-11-04 (upper -0.35 + sqrt(11 * 1.3975) = 3.5708, lower capped at -4.18); J1 at q = 0
  // capped at 2.62 both ways; J1 2.5 mm from its end has no room left (upper 0).
  RobotModelConfig config = test::ArmConfig();
  config.limitOverrides.velocity = Eigen::Vector3d{2.62, 2.62, 4.18};
  config.limitOverrides.velocityEnvelope = Fr3Envelope();
  auto const model = test::CreateOrFail(config);
  JointLimits const& limits = model->Limits();

  EXPECT_NEAR(VelocityUpper(limits, 2, 3.123), 3.5708, 1e-4);
  EXPECT_DOUBLE_EQ(VelocityLower(limits, 2, 3.123), -4.18);
  EXPECT_DOUBLE_EQ(VelocityUpper(limits, 0, 0.0), 2.62);
  EXPECT_DOUBLE_EQ(VelocityLower(limits, 0, 0.0), -2.62);
  EXPECT_DOUBLE_EQ(VelocityUpper(limits, 0, 2.7476), 0.0);
  // J2 at q = 1.0: -0.2 + sqrt(5.17 * 0.7918) = 1.8233.
  EXPECT_NEAR(VelocityUpper(limits, 1, 1.0), 1.8233, 1e-4);
}

TEST(RobotModelTest, WithoutAnEnvelopeTheVelocityLimitsAreConstant) {
  auto const model = test::CreateOrFail(test::ArmConfig());
  EXPECT_EQ(VelocityUpper(model->Limits(), 1, 1.99), model->Limits().velocity[1]);
  EXPECT_EQ(VelocityLower(model->Limits(), 1, -1.99), -model->Limits().velocity[1]);
}

TEST(RobotModelTest, MalformedVelocityEnvelopesAreRejected) {
  for (auto const& spoil : std::vector<void (*)(VelocityEnvelope&)>{
           [](VelocityEnvelope& envelope) { envelope.gain[1] = 0.0; },
           [](VelocityEnvelope& envelope) { envelope.offset[0] = -0.1; },
           [](VelocityEnvelope& envelope) { envelope.positionLower[2] = 5.0; },
           [](VelocityEnvelope& envelope) { envelope.offset.resize(2); }}) {
    RobotModelConfig config = test::ArmConfig();
    config.limitOverrides.velocityEnvelope = Fr3Envelope();
    spoil(config.limitOverrides.velocityEnvelope);
    std::string error;
    EXPECT_EQ(RobotModel::Create(config, error), nullptr);
    EXPECT_NE(error.find("velocity envelope"), std::string::npos) << error;
  }
}

} // namespace
} // namespace superdex::control
