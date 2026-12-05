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

#include <superdex/control/controller_base.h>
#include <superdex/control/joint_space_controller.h>

#include <Eigen/Cholesky>

#include <gtest/gtest.h>

#include <limits>

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::CreateOrFail;
using test::MakeState;

constexpr double kDt = 1e-3;

JointSpaceControllerConfig JscConfig(CommandMode mode) {
  JointSpaceControllerConfig config;
  config.filter.maxVelocity = Eigen::Vector3d::Constant(1.0);
  config.filter.maxAcceleration = Eigen::Vector3d::Constant(4.0);
  config.filter.maxJerk = Eigen::Vector3d::Constant(40.0);
  config.feedbackLaw = JointFeedbackLaw::FixedGain;
  config.stiffness = Eigen::Vector3d{200.0, 150.0, 50.0};
  config.damping = Eigen::Vector3d{30.0, 20.0, 8.0};
  config.velocityFeedForward = true;
  config.accelerationFeedForward = true;
  config.mode = mode;
  return config;
}

std::unique_ptr<JointSpaceController> MakeJsc(JointSpaceControllerConfig const& config) {
  std::string error;
  auto controller = JointSpaceController::Create(CreateOrFail(ArmConfig()), config, error);
  EXPECT_NE(controller, nullptr) << error;
  return controller;
}

TEST(JointSpaceControllerTest, TracksAGoalInClosedLoopWithTheModelDynamics) {
  auto controller = MakeJsc(JscConfig(CommandMode::Effort));
  RobotState state = MakeState({0.1, -0.2, 0.3}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(controller->Reset(state), Status::Ok);
  Eigen::Vector3d const goal{0.6, 0.4, -0.5};
  ASSERT_EQ(controller->SetGoal(goal, state.time), Status::Ok);

  // The plant is the controller's own model with full gravity: M qdd + h = tau.
  RobotCommand command{3};
  for (int tick = 0; tick < 4000; ++tick) {
    ASSERT_EQ(controller->Update(state, command), Status::Ok);
    ModelWorkspace& model = controller->Workspace();
    Eigen::Vector3d const qdd = model.MassMatrix().ldlt().solve(command.effort - model.Bias());
    state.dq += kDt * qdd;
    state.q += kDt * state.dq;
    state.time += kDt;
  }
  EXPECT_LT((state.q - goal).norm(), 1e-3);
  EXPECT_EQ(command.trajectoryCount, 1);
  EXPECT_FALSE(command.trajectoryIds[0].IsNil());
}

TEST(JointSpaceControllerTest, LiveTuningChangesTheGainsWithoutRestartingTheMotion) {
  auto controller = MakeJsc(JscConfig(CommandMode::Effort));
  RobotState state = MakeState({0.1, -0.2, 0.3}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(controller->Reset(state), Status::Ok);
  ASSERT_EQ(controller->SetGoal(Eigen::Vector3d{0.6, 0.4, -0.5}, 0.0), Status::Ok);
  RobotCommand before{3};
  state.time = 0.2;
  ASSERT_EQ(controller->Update(state, before), Status::Ok);

  JointSpaceControllerConfig tuning = controller->Config();
  tuning.stiffness *= 2.0;
  tuning.filter.maxVelocity *= 0.5;
  ASSERT_EQ(controller->ApplyTuning(tuning), Status::Ok);
  RobotCommand after{3};
  ASSERT_EQ(controller->Update(state, after), Status::Ok);

  // Same reference (no replan), twice the stiffness: the impedance term doubles.
  EXPECT_EQ(after.trajectoryIds[0], before.trajectoryIds[0]);
  EXPECT_EQ(controller->Config().filter.maxVelocity, tuning.filter.maxVelocity);
  EXPECT_GT((after.effort - before.effort).norm(), 1e-3);

  tuning.damping[1] = -1.0;
  EXPECT_EQ(controller->ApplyTuning(tuning), Status::InvalidConfig);
  EXPECT_EQ(controller->Config().damping, JscConfig(CommandMode::Effort).damping);
}

TEST(JointSpaceControllerTest, EffortAndImpedanceModesApplyTheSameTorque) {
  auto effort = MakeJsc(JscConfig(CommandMode::Effort));
  auto impedance = MakeJsc(JscConfig(CommandMode::Impedance));
  RobotState const start = MakeState({0.1, -0.2, 0.3}, Eigen::Vector3d::Zero(), 0.2, 0.0);
  for (JointSpaceController* controller : {effort.get(), impedance.get()}) {
    ASSERT_EQ(controller->Reset(start), Status::Ok);
    ASSERT_EQ(controller->SetGoal(Eigen::Vector3d{0.5, 0.2, -0.1}, 0.0), Status::Ok);
  }

  RobotState const perturbed = MakeState({0.12, -0.25, 0.31}, {0.3, -0.1, 0.2}, 0.2, 0.0);
  RobotState state = perturbed;
  state.time = 0.2;
  RobotCommand effortCommand{3};
  RobotCommand impedanceCommand{3};
  ASSERT_EQ(effort->Update(state, effortCommand), Status::Ok);
  ASSERT_EQ(impedance->Update(state, impedanceCommand), Status::Ok);

  EXPECT_TRUE(effortCommand.stiffness.isZero());
  EXPECT_TRUE(impedanceCommand.stiffness.isApprox(Eigen::Vector3d{200.0, 150.0, 50.0}));
  Eigen::VectorXd applied(3);
  ASSERT_TRUE(ComputeAppliedEffort(impedanceCommand, state.q, state.dq, applied));
  EXPECT_TRUE(applied.isApprox(effortCommand.effort, 1e-12));
}

/* Exposes the base pipeline with a command that fails on demand. */
class FailOnDemandController final : public ControllerBase {
 public:
  FailOnDemandController(std::shared_ptr<RobotModel const> model, ControllerBaseConfig config)
      : ControllerBase(std::move(model), std::move(config)) {}

  [[nodiscard]] CommandMode GetCommandMode() const override {
    return CommandMode::Effort;
  }

  bool fail = false;
  Eigen::Vector3d effort = Eigen::Vector3d::Zero();

 private:
  [[nodiscard]] Status ComputeCommand(RobotState const& /*state*/, RobotCommand& command) override {
    command.effort = effort;
    return fail ? Status::SolverFailed : Status::Ok;
  }
  void OnReset(RobotState const& /*measured*/) override {}
};

TEST(ControllerBaseTest, HoldPositionLatchesABoundedGravityAwareHoldUntilReset) {
  ControllerBaseConfig config;
  config.faultPolicy = FaultPolicy::HoldPosition;
  config.holdStiffness = Eigen::Vector3d::Constant(16.0);
  config.holdDamping = Eigen::Vector3d::Constant(8.0);
  FailOnDemandController controller{CreateOrFail(ArmConfig()), config};
  RobotCommand command{3};

  RobotState const faultState = MakeState({0.3, 0.2, -0.1}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  EXPECT_EQ(controller.Update(faultState, command), Status::FaultLatched)
      << "updating before Reset must fail safe";
  ASSERT_EQ(controller.Reset(faultState), Status::Ok);
  ASSERT_EQ(controller.Update(faultState, command), Status::Ok);

  controller.fail = true;
  ASSERT_EQ(controller.Update(faultState, command), Status::FaultLatched);
  EXPECT_EQ(controller.Diagnostics().faultCause, Status::SolverFailed);
  // At rest at the latched configuration the hold is exactly the gravity it owns.
  EXPECT_TRUE(command.effort.isApprox(controller.Workspace().Gravity(), 1e-12));

  // The latch holds even when the controller would succeed again, and pulls back toward the fault
  // configuration.
  controller.fail = false;
  RobotState displaced = faultState;
  displaced.q[1] += 0.1;
  ASSERT_EQ(controller.Update(displaced, command), Status::FaultLatched);
  Eigen::Vector3d const restoring = command.effort - controller.Workspace().Bias();
  EXPECT_LT(restoring.dot(controller.Workspace().MassMatrix() * Eigen::Vector3d::UnitY()), 0.0);
  EXPECT_TRUE((command.effort.cwiseAbs().array() <= 0.9 * 50.0 + 1e-12).all());

  ASSERT_EQ(controller.Reset(displaced), Status::Ok);
  EXPECT_EQ(controller.Update(displaced, command), Status::Ok);
  EXPECT_FALSE(controller.Diagnostics().faultLatched);
}

TEST(ControllerBaseTest, BrakeReportsTheFailureAndDampsTheMotionWithoutLatching) {
  ControllerBaseConfig config;
  config.faultPolicy = FaultPolicy::Brake;
  config.holdDamping = Eigen::Vector3d::Constant(8.0);
  FailOnDemandController controller{CreateOrFail(ArmConfig()), config};
  controller.effort = Eigen::Vector3d{1.0, 2.0, 3.0};
  RobotCommand command{3};
  RobotState const moving = MakeState({0.3, 0.2, -0.1}, {0.2, -0.1, 0.05}, 0.0, 0.0);
  ASSERT_EQ(controller.Reset(moving), Status::Ok);

  controller.fail = true;
  EXPECT_EQ(controller.Update(moving, command), Status::SolverFailed);
  EXPECT_EQ(controller.Diagnostics().faultCause, Status::SolverFailed);
  EXPECT_FALSE(controller.Diagnostics().faultLatched);
  Eigen::Vector3d const braking = -8.0 * moving.dq;
  EXPECT_TRUE(command.acceleration.isApprox(braking, 1e-12));
  Eigen::VectorXd const expected =
      controller.Workspace().MassMatrix() * braking + controller.Workspace().Bias();
  EXPECT_TRUE(command.effort.isApprox(expected, 1e-12));

  // Nothing latched: the next step that succeeds commands normally.
  controller.fail = false;
  ASSERT_EQ(controller.Update(moving, command), Status::Ok);
  EXPECT_TRUE(command.effort.isApprox(controller.effort, 1e-12));
}

TEST(ControllerBaseTest, HoldPositionUsesLastValidStateWhenModelUpdateFails) {
  ControllerBaseConfig config;
  config.faultPolicy = FaultPolicy::HoldPosition;
  config.holdStiffness = Eigen::Vector3d::Constant(16.0);
  config.holdDamping = Eigen::Vector3d::Constant(8.0);
  FailOnDemandController controller{CreateOrFail(ArmConfig()), config};
  RobotState const state = MakeState({0.3, 0.2, -0.1}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(controller.Reset(state), Status::Ok);

  RobotState invalid = state;
  invalid.q[0] = std::numeric_limits<double>::quiet_NaN();
  RobotCommand command{3};
  EXPECT_EQ(controller.Update(invalid, command), Status::FaultLatched);
  EXPECT_EQ(controller.Diagnostics().faultCause, Status::InvalidState);
  EXPECT_TRUE(command.effort.allFinite());
  EXPECT_TRUE(command.effort.isApprox(controller.Workspace().Gravity(), 1e-12));
  EXPECT_TRUE((command.effort.cwiseAbs().array() <= 0.9 * 50.0 + 1e-12).all());
}

TEST(ControllerBaseTest, FailedWorkspaceRecoveryUsesLastValidGravity) {
  RobotState const state = MakeState({0.3, 0.2, -0.1}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  FailOnDemandController controller{CreateOrFail(ArmConfig()), ControllerBaseConfig{}};
  ASSERT_EQ(controller.Reset(state), Status::Ok);
  Eigen::Vector3d const lastValidGravity = controller.Workspace().Gravity();
  controller.Workspace().SetGravity(
      Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()));

  RobotCommand command{3};
  EXPECT_EQ(controller.Update(state, command), Status::ModelFailure);
  EXPECT_EQ(controller.Diagnostics().faultCause, Status::ModelFailure);
  EXPECT_TRUE(command.effort.allFinite());
  EXPECT_TRUE(command.effort.isApprox(lastValidGravity, 1e-12));
}

TEST(ControllerBaseTest, FailedWorkspaceRecoveryLatchesHoldWithLastValidGravity) {
  ControllerBaseConfig config;
  config.faultPolicy = FaultPolicy::HoldPosition;
  config.holdStiffness = Eigen::Vector3d::Constant(16.0);
  config.holdDamping = Eigen::Vector3d::Constant(8.0);
  RobotState const state = MakeState({0.3, 0.2, -0.1}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  FailOnDemandController controller{CreateOrFail(ArmConfig()), config};
  ASSERT_EQ(controller.Reset(state), Status::Ok);
  Eigen::Vector3d const lastValidGravity = controller.Workspace().Gravity();
  controller.Workspace().SetGravity(
      Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()));

  RobotCommand command{3};
  EXPECT_EQ(controller.Update(state, command), Status::FaultLatched);
  EXPECT_EQ(controller.Diagnostics().faultCause, Status::ModelFailure);
  EXPECT_TRUE(controller.Diagnostics().faultLatched);
  EXPECT_TRUE(command.effort.allFinite());
  EXPECT_TRUE(command.effort.isApprox(lastValidGravity, 1e-12));
}

TEST(ControllerBaseTest, ReturnErrorReportsTheCauseAndCommandsOnlyGravity) {
  FailOnDemandController controller{CreateOrFail(ArmConfig()), ControllerBaseConfig{}};
  RobotState state = MakeState({0.3, 0.2, -0.1}, {0.5, 0.0, 0.0}, 0.0, 0.0);
  ASSERT_EQ(controller.Reset(state), Status::Ok);
  controller.fail = true;
  RobotCommand command{3};
  EXPECT_EQ(controller.Update(state, command), Status::SolverFailed);
  EXPECT_EQ(controller.Diagnostics().faultCause, Status::SolverFailed);
  EXPECT_TRUE(command.effort.isApprox(controller.Workspace().Gravity(), 1e-12));

  state.q[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(controller.Update(state, command), Status::InvalidState);
  EXPECT_TRUE(command.effort.isApprox(controller.Workspace().Gravity(), 1e-12));
}

TEST(ControllerBaseTest, EffortLimitsBoundTheCommandPlusTheActuatorGravity) {
  // The actuator adds the bare arm's gravity after the command, as libfranka does.
  RobotModelConfig modelConfig = ArmConfig();
  modelConfig.gravityCompensation = GravityCompensation::ExcludeActuatorModel;
  modelConfig.actuator.urdf = test::ArmUrdf(/*withHand=*/false);
  FailOnDemandController controller{CreateOrFail(modelConfig), ControllerBaseConfig{}};
  RobotState const state = MakeState({0.3, 0.2, -0.1}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(controller.Reset(state), Status::Ok);
  ASSERT_GT(controller.Workspace().ActuatorGravity().norm(), 1.0);
  RobotCommand command{3};
  Eigen::Vector3d const limit = Eigen::Vector3d::Constant(0.9 * 50.0);

  for (double const sign : {1.0, -1.0}) {
    controller.effort = Eigen::Vector3d::Constant(sign * 1000.0);
    ASSERT_EQ(controller.Update(state, command), Status::Ok);
    Eigen::Vector3d const motorTorque = command.effort + controller.Workspace().ActuatorGravity();
    EXPECT_TRUE(motorTorque.isApprox(sign * limit, 1e-12)) << motorTorque.transpose();
  }
}

} // namespace
} // namespace superdex::control
