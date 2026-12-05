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

#include <superdex/control/acceleration_qp.h>
#include <superdex/control/qp_capture.h>

#include "fr3_qp_captures.h"
#include "tianji_qp_captures.h"

#include <Eigen/Cholesky>

#include <gtest/gtest.h>

#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace superdex::control {
namespace {

QpConfig LooseConfig(QpDimensions dimensions) {
  QpConfig config{dimensions};
  config.effortLower.setConstant(-1.0e6);
  config.effortUpper.setConstant(1.0e6);
  config.velocityLower.setConstant(-100.0);
  config.velocityUpper.setConstant(100.0);
  config.solver.epsAbs = 1.0e-9;
  config.solver.epsRel = 1.0e-9;
  return config;
}

QpInput LooseInput(QpDimensions dimensions) {
  QpInput input{dimensions};
  input.positionLower.setConstant(-10.0);
  input.positionUpper.setConstant(10.0);
  input.dt = 0.01;
  return input;
}

TEST(AccelerationQpTest, UnconstrainedSolutionMatchesNormalEquations) {
  constexpr QpDimensions dims{4, 2};
  QpConfig config = LooseConfig(dims);
  config.taskWeights << 2.0, 3.0;
  config.secondaryWeights << 0.6, 0.3, 0.4, 0.2;
  config.accelerationWeights << 0.7, 0.5, 0.8, 0.6;
  config.effortWeights << 0.2, 0.1, 0.3, 0.4;
  config.effortSmoothingWeights << 0.4, 0.3, 0.2, 0.1;

  QpInput input = LooseInput(dims);
  input.q << 0.2, -0.1, 0.3, -0.4;
  input.dq << 0.1, -0.2, 0.05, 0.3;
  input.massMatrix << 3.0, 0.2, 0.0, 0.1, 0.2, 2.8, 0.15, 0.0, 0.0, 0.15, 2.5, 0.2, 0.1, 0.0, 0.2,
      2.3;
  input.jacobian << 1.0, 0.2, 0.0, 0.1, 0.1, 1.0, 0.2, 0.0;
  input.desiredTaskAcceleration << 0.8, -0.6;
  input.jacobianBias << 0.03, -0.02;
  input.secondaryMatrix << 1.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.1, 0.0, 1.0, 0.1, 0.0, 0.1,
      0.0, 1.0;
  input.secondaryTarget << 0.2, -0.1, 0.3, -0.2;
  input.biasEffort << 1.2, -0.5, 0.9, -0.3;
  input.hasPreviousEffort = true;
  input.previousEffort << 0.9, -0.2, 0.7, -0.1;

  // Stationarity of the objective in the class comment, solved directly.
  Eigen::MatrixXd const wTask = config.taskWeights.asDiagonal();
  Eigen::MatrixXd const wSecondary = config.secondaryWeights.asDiagonal();
  Eigen::MatrixXd const wEffort = config.effortWeights.asDiagonal();
  Eigen::MatrixXd const wSmooth = config.effortSmoothingWeights.asDiagonal();
  Eigen::MatrixXd const& mass = input.massMatrix;
  Eigen::MatrixXd normal = input.jacobian.transpose() * wTask * input.jacobian +
      input.secondaryMatrix.transpose() * wSecondary * input.secondaryMatrix +
      mass.transpose() * (wEffort + wSmooth) * mass;
  normal.diagonal() += config.accelerationWeights;
  Eigen::VectorXd const rhs =
      input.jacobian.transpose() * wTask * (input.desiredTaskAcceleration - input.jacobianBias) +
      input.secondaryMatrix.transpose() * wSecondary * input.secondaryTarget -
      mass.transpose() * wEffort * input.biasEffort +
      mass.transpose() * wSmooth * (input.previousEffort - input.biasEffort);
  Eigen::VectorXd const expected = normal.ldlt().solve(rhs);

  for (bool const activeSet : {true, false}) {
    SCOPED_TRACE(activeSet ? "active set" : "OSQP");
    config.activeSetSolver = activeSet;
    AccelerationQp qp;
    ASSERT_EQ(qp.Configure(config), Status::Ok);
    QpOutput output{dims};
    ASSERT_EQ(qp.Step(input, output), Status::Ok);

    EXPECT_TRUE(output.acceleration.isApprox(expected, 1e-6));
    EXPECT_TRUE(output.effort.isApprox(mass * expected + input.biasEffort, 1e-6));
    EXPECT_FALSE(
        output.diagnostics.effortLimitActive || output.diagnostics.velocityLimitActive ||
        output.diagnostics.positionLimitActive);
  }
}

TEST(AccelerationQpTest, EachHardLimitStopsTheAccelerationExactlyAtItsBound) {
  // Identity dynamics and a strong task pulling every joint to 10 rad/s^2; each joint has one
  // binding limit.
  constexpr QpDimensions dims{4, 4};
  QpConfig config = LooseConfig(dims);
  config.taskWeights.setConstant(1000.0);
  config.accelerationWeights.setConstant(1.0e-6);
  config.effortLower.setConstant(-100.0);
  config.effortUpper.setConstant(100.0);
  config.effortUpper[0] = 0.3;
  config.velocityUpper[1] = 0.2;
  config.positionMargin.setConstant(0.1);
  config.positionPreview = 0.2;

  QpInput input = LooseInput(dims);
  input.jacobian.setIdentity();
  input.desiredTaskAcceleration.setConstant(10.0);
  input.biasEffort << 0.1, 0.0, 0.0, 0.2;
  input.actuatorEffort[0] = 0.05;
  input.dq[1] = 0.19;
  input.positionUpper[2] = 1.0;
  input.q[2] = 0.89;
  input.dt = 0.1;
  input.hasPreviousEffort = true;
  input.previousEffort = input.biasEffort;
  input.limitEffortChange = true;
  input.maxEffortChange.setConstant(100.0);
  input.maxEffortChange[3] = 0.4;

  // Motor-torque limit 0.3 - 0.05 actuator effort - 0.1 bias; velocity (0.2 - 0.19) / 0.1;
  // previewed position 2 (1 - 0.1 - 0.89) / 0.2^2; effort change 0.4.
  Eigen::Vector4d const expected{0.15, 0.1, 0.5, 0.4};
  for (bool const activeSet : {true, false}) {
    SCOPED_TRACE(activeSet ? "active set" : "OSQP");
    config.activeSetSolver = activeSet;
    AccelerationQp qp;
    ASSERT_EQ(qp.Configure(config), Status::Ok);
    QpOutput output{dims};
    ASSERT_EQ(qp.Step(input, output), Status::Ok);

    EXPECT_TRUE(output.acceleration.isApprox(expected, 1e-6)) << output.acceleration.transpose();
    QpDiagnostics const& diagnostics = output.diagnostics;
    EXPECT_TRUE(
        diagnostics.effortLimitActive && diagnostics.velocityLimitActive &&
        diagnostics.positionLimitActive && diagnostics.effortChangeLimitActive);
    EXPECT_LE(diagnostics.maxConstraintViolation, config.solver.constraintViolationTolerance);
  }
}

/* Nearly singular dynamics with tight effort limits: a handful of OSQP iterations cannot
 * converge. */
struct UnconvergedProblem {
  static constexpr QpDimensions kDims{.jointCount = 2, .taskDimension = 2};
  QpConfig config = LooseConfig(kDims);
  QpInput input = LooseInput(kDims);

  UnconvergedProblem() {
    config.activeSetSolver = false;
    config.taskWeights.setConstant(100.0);
    config.accelerationWeights.setConstant(0.001);
    config.effortLower.setConstant(-1.0e-4);
    config.effortUpper.setConstant(1.0e-4);
    config.solver.maxIterations = 5;
    config.solver.adaptiveRho = false;
    config.solver.inaccurateResidualTolerance = 10.0;
    config.solver.constraintViolationTolerance = 10.0;
    input.dt = 0.001;
    input.massMatrix << 1.0, 1.0, 1.0, 1.01;
    input.jacobian.setIdentity();
    input.desiredTaskAcceleration << 30.0, -30.0;
  }
};

TEST(AccelerationQpTest, UnconvergedSolveIsAcceptedOnlyWithinTheResidualTolerance) {
  UnconvergedProblem problem;
  AccelerationQp qp;
  ASSERT_EQ(qp.Configure(problem.config), Status::Ok);
  QpOutput output{UnconvergedProblem::kDims};
  ASSERT_EQ(qp.Step(problem.input, output), Status::Ok);
  EXPECT_EQ(output.diagnostics.quality, QpSolveQuality::MaxIterations);

  // Tightening only the acceptance tolerance keeps the solver setup and rejects the same solve
  // without touching the solution, while the diagnostics still describe the attempt.
  problem.config.solver.inaccurateResidualTolerance = 1.0e-12;
  ASSERT_EQ(qp.Configure(problem.config), Status::Ok);
  qp.Reset();
  output.acceleration.setConstant(17.0);
  output.effort.setConstant(19.0);
  EXPECT_EQ(qp.Step(problem.input, output), Status::SolverFailed);
  EXPECT_EQ(output.acceleration, Eigen::Vector2d::Constant(17.0));
  EXPECT_EQ(output.effort, Eigen::Vector2d::Constant(19.0));
  EXPECT_EQ(output.diagnostics.quality, QpSolveQuality::MaxIterations);
  EXPECT_EQ(output.diagnostics.iterations, 5);
}

TEST(AccelerationQpTest, TheActiveSetSolverSolvesWhatOsqpCouldNot) {
  UnconvergedProblem problem;
  problem.config.activeSetSolver = true;
  AccelerationQp qp;
  ASSERT_EQ(qp.Configure(problem.config), Status::Ok);
  QpOutput output{UnconvergedProblem::kDims};
  ASSERT_EQ(qp.Step(problem.input, output), Status::Ok);
  EXPECT_EQ(output.diagnostics.quality, QpSolveQuality::Solved);
  // Unconstrained, the task's (30, -30) needs effort (0, -0.3). The cost is cheap only along
  // (1, 1) in effort, so the second effort stops at its lower limit and the first rises to its
  // upper one.
  Eigen::Vector2d const effort{1.0e-4, -1.0e-4};
  EXPECT_TRUE(output.effort.isApprox(effort, 1e-9)) << output.effort.transpose();
  EXPECT_TRUE(output.acceleration.isApprox(problem.input.massMatrix.ldlt().solve(effort), 1e-6));
}

/* Task weights of 1e20 on two copies of z0 + z1 swamp the 1e-8 Hessian floor: normalized, the
 * Hessian is exactly [1 1; 1 1], which has no Cholesky factor, so the active-set solve cannot
 * finish. With an identity task Jacobian it solves. */
struct SingularProblem {
  static constexpr QpDimensions kDims{.jointCount = 2, .taskDimension = 2};
  QpConfig config = LooseConfig(kDims);
  QpInput input = LooseInput(kDims);

  SingularProblem() {
    config.taskWeights.setConstant(1.0e20);
    input.jacobian << 1.0, 1.0, 1.0, 1.0;
    input.desiredTaskAcceleration << 3.0, 3.0;
    input.massMatrix << 2.0, 0.0, 0.0, 1.0;
    input.biasEffort << 0.5, -0.25;
    input.dq << 0.02, -0.01;
  }
};

TEST(AccelerationQpTest, ASolveTheActiveSetSolverCannotFinishBrakes) {
  SingularProblem problem;
  AccelerationQp qp;
  ASSERT_EQ(qp.Configure(problem.config), Status::Ok);
  QpOutput output{SingularProblem::kDims};
  ASSERT_EQ(qp.Step(problem.input, output), Status::Ok);
  EXPECT_TRUE(output.diagnostics.braked);
  EXPECT_FALSE(output.diagnostics.osqpFallback);
  EXPECT_EQ(output.diagnostics.quality, QpSolveQuality::Failed);
  EXPECT_EQ(output.diagnostics.consecutiveBrakes, 1);
  EXPECT_EQ(output.diagnostics.totalBrakes, 1);
  // The bounds are loose, so each joint stops within the step, with the effort that does it.
  Eigen::Vector2d const acceleration{-2.0, 1.0};
  EXPECT_TRUE(output.acceleration.isApprox(acceleration)) << output.acceleration.transpose();
  EXPECT_TRUE(output.effort.isApprox(Eigen::Vector2d{-3.5, 0.75})) << output.effort.transpose();
}

TEST(AccelerationQpTest, BrakingClampsTheEffortToItsBounds) {
  SingularProblem problem;
  problem.config.effortLower.setConstant(-1.0);
  problem.config.effortUpper.setConstant(1.0);
  AccelerationQp qp;
  ASSERT_EQ(qp.Configure(problem.config), Status::Ok);
  QpOutput output{SingularProblem::kDims};
  ASSERT_EQ(qp.Step(problem.input, output), Status::Ok);
  EXPECT_TRUE(output.diagnostics.braked);
  EXPECT_TRUE(output.effort.isApprox(Eigen::Vector2d{-1.0, 0.75})) << output.effort.transpose();
}

TEST(AccelerationQpTest, TooManyBrakingStepsInARowFailAndASolvedStepEndsTheRun) {
  SingularProblem problem;
  problem.config.maxConsecutiveBrakes = 2;
  AccelerationQp qp;
  ASSERT_EQ(qp.Configure(problem.config), Status::Ok);
  QpOutput output{SingularProblem::kDims};
  EXPECT_EQ(qp.Step(problem.input, output), Status::Ok);
  EXPECT_EQ(qp.Step(problem.input, output), Status::Ok);
  EXPECT_EQ(qp.Step(problem.input, output), Status::SolverFailed);
  EXPECT_TRUE(output.diagnostics.braked);
  EXPECT_EQ(output.diagnostics.consecutiveBrakes, 3);

  QpInput solvable = problem.input;
  solvable.jacobian.setIdentity();
  ASSERT_EQ(qp.Step(solvable, output), Status::Ok);
  EXPECT_FALSE(output.diagnostics.braked);
  EXPECT_EQ(output.diagnostics.consecutiveBrakes, 0);
  EXPECT_EQ(output.diagnostics.totalBrakes, 3);
  EXPECT_EQ(qp.Step(problem.input, output), Status::Ok);
  EXPECT_EQ(output.diagnostics.consecutiveBrakes, 1);
}

TEST(AccelerationQpTest, NegativeMaxConsecutiveBrakesIsRejected) {
  QpConfig config = LooseConfig(SingularProblem::kDims);
  config.maxConsecutiveBrakes = -1;
  AccelerationQp qp;
  EXPECT_EQ(qp.Configure(config), Status::InvalidConfig);
}

TEST(AccelerationQpTest, ARejectedSolveReplaysWithItsDiagnostics) {
  UnconvergedProblem problem;
  problem.config.solver.inaccurateResidualTolerance = 1.0e-12;
  AccelerationQp qp;
  ASSERT_EQ(qp.Configure(problem.config), Status::Ok);
  QpCapture capture{UnconvergedProblem::kDims};
  capture.config = problem.config;
  capture.input = problem.input;
  ASSERT_EQ(qp.GetWarmStart(capture.warmStart), Status::Ok);
  capture.status = qp.Step(problem.input, capture.output);
  ASSERT_EQ(capture.status, Status::SolverFailed);

  QpOutput replayed{UnconvergedProblem::kDims};
  Status const status = ReplayQpCapture(capture, replayed);
  EXPECT_TRUE(ReproducesQpCapture(capture, status, replayed));

  // A matching failure status alone is not a reproduction.
  capture.output.diagnostics.iterations = 999;
  EXPECT_FALSE(ReproducesQpCapture(capture, status, replayed));
}

TEST(AccelerationQpTest, InvalidConfigurationAndInputLeaveTheActiveSetupIntact) {
  constexpr QpDimensions dims{3, 2};
  QpConfig config = LooseConfig(dims);
  config.accelerationWeights.setOnes();
  QpInput input = LooseInput(dims);
  input.jacobian << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
  input.desiredTaskAcceleration << 2.0, -4.0;

  AccelerationQp qp;
  QpOutput output{dims};
  EXPECT_FALSE(qp.IsConfigured());
  EXPECT_EQ(qp.Config().dimensions, QpDimensions{});
  EXPECT_EQ(qp.Step(input, output), Status::InvalidConfig);
  ASSERT_EQ(qp.Configure(config), Status::Ok);

  QpConfig invalid = config;
  invalid.effortLower[0] = invalid.effortUpper[0] + 1.0;
  EXPECT_EQ(qp.Configure(invalid), Status::InvalidConfig);

  QpInput wrongShape = input;
  wrongShape.desiredTaskAcceleration.conservativeResize(1);
  EXPECT_EQ(qp.Step(wrongShape, output), Status::InvalidState);

  // A limit change applies in place and is honored on the next step.
  QpConfig limited = config;
  limited.effortUpper[0] = 0.7;
  input.desiredTaskAcceleration << 5.0, 0.0;
  ASSERT_EQ(qp.Configure(limited), Status::Ok);
  ASSERT_EQ(qp.Step(input, output), Status::Ok);
  EXPECT_NEAR(output.effort[0], 0.7, 1e-6);
}

/* One joint moving at 0.25 rad/s past its 0.2 rad/s limit, with identity dynamics, an effort limit
 * of 1 Nm, and a task pulling it faster. */
struct OverspeedProblem {
  static constexpr QpDimensions kDims{.jointCount = 1, .taskDimension = 1};
  QpConfig config = LooseConfig(kDims);
  QpInput input = LooseInput(kDims);

  OverspeedProblem() {
    config.taskWeights.setConstant(1000.0);
    config.accelerationWeights.setConstant(1.0e-6);
    config.effortLower.setConstant(-1.0);
    config.effortUpper.setConstant(1.0);
    config.velocityLower.setConstant(-0.2);
    config.velocityUpper.setConstant(0.2);
    input.dt = 0.001;
    input.dq.setConstant(0.25);
    input.jacobian.setIdentity();
    input.desiredTaskAcceleration.setConstant(10.0);
  }

  Status Solve(double velocityHorizon, QpOutput& output) {
    config.velocityHorizon = velocityHorizon;
    AccelerationQp qp;
    EXPECT_EQ(qp.Configure(config), Status::Ok);
    return qp.Step(input, output);
  }
};

TEST(AccelerationQpTest, OneStepVelocityRowPastTheLimitIsInfeasible) {
  // Back to 0.2 rad/s within one 1 ms step needs -50 rad/s^2, 50 Nm against the 1 Nm limit. A
  // horizon shorter than the step is the step.
  OverspeedProblem problem;
  QpOutput output{OverspeedProblem::kDims};
  EXPECT_EQ(problem.Solve(0.0, output), Status::Infeasible);
  EXPECT_EQ(problem.Solve(1.0e-4, output), Status::Infeasible);
}

TEST(AccelerationQpTest, VelocityHorizonBringsTheVelocityBackOverTheHorizon) {
  // Over 0.1 s the same overspeed needs only -0.5 rad/s^2, which binds against the task's +10.
  OverspeedProblem problem;
  QpOutput output{OverspeedProblem::kDims};
  ASSERT_EQ(problem.Solve(0.1, output), Status::Ok);
  EXPECT_NEAR(output.acceleration[0], -0.5, 1e-6);
  EXPECT_TRUE(output.diagnostics.velocityLimitActive);
}

TEST(AccelerationQpTest, InvalidVelocityHorizonIsRejected) {
  OverspeedProblem problem;
  AccelerationQp qp;
  problem.config.velocityHorizon = -0.01;
  EXPECT_EQ(qp.Configure(problem.config), Status::InvalidConfig);
  problem.config.velocityHorizon = std::numeric_limits<double>::infinity();
  EXPECT_EQ(qp.Configure(problem.config), Status::InvalidConfig);
}

TEST(AccelerationQpTest, CaptureKeepsTheVelocityHorizonAndReadsVersionOneAsOneStep) {
  std::string error;
  std::optional<QpCapture> versionOne = DeserializeQpCapture(kTianjiLeftWristCapture, error);
  ASSERT_TRUE(versionOne.has_value()) << error;
  EXPECT_EQ(versionOne->config.velocityHorizon, 0.0);

  QpCapture capture = *versionOne;
  capture.config.velocityHorizon = 0.02;
  std::optional<QpCapture> reread = DeserializeQpCapture(SerializeQpCapture(capture), error);
  ASSERT_TRUE(reread.has_value()) << error;
  EXPECT_EQ(reread->config.velocityHorizon, 0.02);
}

/* Each recorded Tianji failure is infeasible as it ran, for either solver, and solves inside the
 * effort limits once the velocity row spans 20 ms, to the same solution with both. */
void ExpectWristFailureSolvesWithAVelocityHorizon(std::string_view record, Eigen::Index joint) {
  std::string error;
  std::optional<QpCapture> capture = DeserializeQpCapture(record, error);
  ASSERT_TRUE(capture.has_value()) << error;
  QpDimensions const dims = capture->config.dimensions;
  ASSERT_FALSE(capture->config.activeSetSolver);

  QpOutput asRecorded{dims};
  EXPECT_EQ(ReplayQpCapture(*capture, asRecorded), Status::Infeasible);
  EXPECT_EQ(asRecorded.diagnostics.iterations, capture->output.diagnostics.iterations);
  QpCapture exact = *capture;
  exact.config.activeSetSolver = true;
  EXPECT_EQ(ReplayQpCapture(exact, asRecorded), Status::Infeasible);

  capture->config.velocityHorizon = 0.02;
  exact.config.velocityHorizon = 0.02;
  QpOutput spread{dims};
  ASSERT_EQ(ReplayQpCapture(exact, spread), Status::Ok);
  Eigen::VectorXd const motorEffort = spread.effort + capture->input.actuatorEffort;
  EXPECT_TRUE((motorEffort.array() >= capture->config.effortLower.array() - 1e-9).all());
  EXPECT_TRUE((motorEffort.array() <= capture->config.effortUpper.array() + 1e-9).all());
  // The overspeed joint brakes, toward the velocity limit.
  EXPECT_LT(spread.acceleration[joint], 0.0);

  QpOutput admm{dims};
  ASSERT_EQ(ReplayQpCapture(*capture, admm), Status::Ok);
  EXPECT_LE((admm.acceleration - spread.acceleration).lpNorm<Eigen::Infinity>(), 1e-3);
}

TEST(AccelerationQpTest, TianjiLeftWristFailureSolvesWithAVelocityHorizon) {
  ExpectWristFailureSolvesWithAVelocityHorizon(kTianjiLeftWristCapture, 6);
}

TEST(AccelerationQpTest, TianjiRightWristFailureSolvesWithAVelocityHorizon) {
  ExpectWristFailureSolvesWithAVelocityHorizon(kTianjiRightWristCapture, 4);
}

TEST(AccelerationQpTest, StepVelocityBoundsBindWithTheMarginOverTheHorizon) {
  // The step's 0.15 rad/s bound, inside the configured 0.2, binds with its 0.05 margin: from 0.08
  // rad/s over 0.1 s, (0.15 - 0.05 - 0.08) / 0.1 = 0.2 rad/s^2 against the task's +10.
  OverspeedProblem problem;
  problem.config.velocityMargin.setConstant(0.05);
  problem.input.dq.setConstant(0.08);
  problem.input.velocityUpper.setConstant(0.15);
  QpOutput output{OverspeedProblem::kDims};
  ASSERT_EQ(problem.Solve(0.1, output), Status::Ok);
  EXPECT_NEAR(output.acceleration[0], 0.2, 1e-6);
  EXPECT_TRUE(output.diagnostics.velocityLimitActive);
}

TEST(AccelerationQpTest, AStepBoundWithinTheMarginOfZeroHoldsTheJointAtRest) {
  // A 0.03 rad/s bound under the 0.05 margin keeps a resting joint at rest instead of demanding it
  // move away: the task's +10 is held to 0, not pushed below it.
  OverspeedProblem problem;
  problem.config.velocityMargin.setConstant(0.05);
  problem.input.dq.setZero();
  problem.input.velocityUpper.setConstant(0.03);
  QpOutput output{OverspeedProblem::kDims};
  ASSERT_EQ(problem.Solve(0.1, output), Status::Ok);
  EXPECT_NEAR(output.acceleration[0], 0.0, 1e-6);
}

TEST(AccelerationQpTest, StepVelocityBoundsMustBracketZero) {
  OverspeedProblem problem;
  problem.input.velocityUpper.setConstant(-0.1);
  QpOutput output{OverspeedProblem::kDims};
  EXPECT_EQ(problem.Solve(0.1, output), Status::InvalidState);
}

TEST(AccelerationQpTest, CaptureKeepsTheStepVelocityBoundsAndReadsOlderOnesAsUnbounded) {
  std::string error;
  std::optional<QpCapture> older = DeserializeQpCapture(kTianjiLeftWristCapture, error);
  ASSERT_TRUE(older.has_value()) << error;
  EXPECT_TRUE(older->input.velocityUpper.array().isInf().all());
  EXPECT_TRUE(older->input.velocityLower.array().isInf().all());

  QpCapture capture = *older;
  capture.input.velocityUpper.setConstant(1.5);
  capture.input.velocityLower.setConstant(-2.5);
  std::optional<QpCapture> reread = DeserializeQpCapture(SerializeQpCapture(capture), error);
  ASSERT_TRUE(reread.has_value()) << error;
  EXPECT_EQ(reread->input.velocityUpper, capture.input.velocityUpper);
  EXPECT_EQ(reread->input.velocityLower, capture.input.velocityLower);
}

/* The capture solved by the active-set solver and, as the reference, by OSQP run to convergence.
 */
struct CaptureSolutions {
  Status exactStatus = Status::Ok;
  Status referenceStatus = Status::Ok;
  QpOutput exact;
  QpOutput reference;
};

CaptureSolutions SolveCapture(QpCapture const& capture) {
  QpDimensions const dims = capture.config.dimensions;
  CaptureSolutions solutions{.exact = QpOutput{dims}, .reference = QpOutput{dims}};
  QpCapture exact = capture;
  exact.config.activeSetSolver = true;
  solutions.exactStatus = ReplayQpCapture(exact, solutions.exact);
  QpCapture converged = capture;
  converged.config.solver.maxIterations = 20000;
  solutions.referenceStatus = ReplayQpCapture(converged, solutions.reference);
  return solutions;
}

TEST(AccelerationQpTest, EveryCapturedFr3FailureSolvesWithTheActiveSetSolver) {
  for (std::string_view const record : kFr3FailedCaptures) {
    std::string error;
    std::optional<QpCapture> capture = DeserializeQpCapture(record, error);
    ASSERT_TRUE(capture.has_value()) << error;
    SCOPED_TRACE(capture->time);
    QpDimensions const dims = capture->config.dimensions;

    // As recorded, OSQP stops at its iteration limit. Its iterates are not bit-for-bit the same
    // across compilers and architectures, so only the failure is checked.
    QpOutput recorded{dims};
    EXPECT_NE(ReplayQpCapture(*capture, recorded), Status::Ok);

    CaptureSolutions const solutions = SolveCapture(*capture);
    ASSERT_EQ(solutions.exactStatus, Status::Ok);
    ASSERT_EQ(solutions.referenceStatus, Status::Ok);
    QpDiagnostics const& diagnostics = solutions.exact.diagnostics;
    EXPECT_EQ(diagnostics.quality, QpSolveQuality::Solved);
    EXPECT_LE(diagnostics.maxConstraintViolation, 1e-9);
    EXPECT_LE(diagnostics.dualResidual, 1e-9);
    EXPECT_LE(
        (solutions.exact.acceleration - solutions.reference.acceleration).lpNorm<Eigen::Infinity>(),
        1e-3);
  }
}

TEST(AccelerationQpTest, TheActiveSetSolverMatchesAnAcceptedOsqpSolve) {
  std::string error;
  std::optional<QpCapture> capture = DeserializeQpCapture(kFr3AcceptedCapture, error);
  ASSERT_TRUE(capture.has_value()) << error;
  QpOutput recorded{capture->config.dimensions};
  Status const recordedStatus = ReplayQpCapture(*capture, recorded);
  ASSERT_EQ(recordedStatus, Status::Ok);
  EXPECT_EQ(recorded.diagnostics.quality, capture->output.diagnostics.quality);
  EXPECT_NE(recorded.diagnostics.quality, QpSolveQuality::Solved);

  // The accepted solve is within OSQP's residual tolerance of the optimum, which the active-set
  // solver and the converged OSQP solve share.
  CaptureSolutions const solutions = SolveCapture(*capture);
  ASSERT_EQ(solutions.exactStatus, Status::Ok);
  ASSERT_EQ(solutions.referenceStatus, Status::Ok);
  EXPECT_LE((solutions.exact.acceleration - recorded.acceleration).lpNorm<Eigen::Infinity>(), 1e-2);
  EXPECT_LE(
      (solutions.exact.acceleration - solutions.reference.acceleration).lpNorm<Eigen::Infinity>(),
      1e-3);
}

TEST(AccelerationQpTest, CaptureKeepsTheSolverAndReadsOlderOnesAsOsqp) {
  std::string error;
  std::optional<QpCapture> older = DeserializeQpCapture(kFr3AcceptedCapture, error);
  ASSERT_TRUE(older.has_value()) << error;
  EXPECT_FALSE(older->config.activeSetSolver);

  QpCapture capture = *older;
  capture.config.activeSetSolver = true;
  std::optional<QpCapture> reread = DeserializeQpCapture(SerializeQpCapture(capture), error);
  ASSERT_TRUE(reread.has_value()) << error;
  EXPECT_TRUE(reread->config.activeSetSolver);
}

} // namespace
} // namespace superdex::control
