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

#include <superdex/control/osc_qp_controller.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/spatial/explog.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <Eigen/Cholesky>

#include <gtest/gtest.h>

namespace superdex::control {
namespace {

using test::ArmConfig;
using test::CreateOrFail;
using test::MakeState;

constexpr double kDt = 1e-3;

std::shared_ptr<RobotModel const> ArmWithTool() {
  RobotModelConfig config = ArmConfig();
  config.frames = {
      {.name = "tool",
       .parentFrame = "finger",
       .placement = {
           Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitY()).toRotationMatrix(),
           Eigen::Vector3d{0.03, 0.0, 0.01}}}};
  return CreateOrFail(config);
}

OscTaskConfig Task(std::string frame) {
  OscTaskConfig task;
  task.frame = std::move(frame);
  task.stiffness << 400, 400, 400, 121, 121, 121;
  task.damping << 40, 40, 40, 22, 22, 22;
  task.weight << 100, 100, 100, 10, 10, 10;
  return task;
}

OscQpControllerConfig BaseConfig() {
  OscQpControllerConfig config;
  config.posture.target = Eigen::Vector3d{0.2, 0.1, 0.0};
  config.posture.stiffness = Eigen::Vector3d::Constant(16.0);
  config.posture.damping = Eigen::Vector3d::Constant(8.0);
  config.posture.weight = Eigen::Vector3d::Constant(1.0);
  config.nullspaceRegularization = 1e-6;
  config.qp.accelerationWeights = Eigen::Vector3d::Constant(1e-3);
  config.qp.effortWeights = Eigen::Vector3d::Constant(1e-4);
  config.qp.effortSmoothing = Eigen::Vector3d::Constant(1e-6);
  config.qp.positionMargin = Eigen::Vector3d::Constant(0.05);
  config.qp.velocityMargin = Eigen::Vector3d::Constant(0.005);
  config.qp.solver.epsAbs = 1e-9;
  config.qp.solver.epsRel = 1e-9;
  return config;
}

std::unique_ptr<OscQpController> MakeOsc(
    std::shared_ptr<RobotModel const> model,
    OscQpControllerConfig const& config) {
  std::string error;
  auto controller = OscQpController::Create(std::move(model), config, error);
  EXPECT_NE(controller, nullptr) << error;
  return controller;
}

TEST(OscQpControllerTest, CaptureDimensionsMatchTheControllerQp) {
  auto const model = ArmWithTool();
  OscQpControllerConfig config = BaseConfig();
  config.tasks = {Task("flange"), Task("tool")};
  auto controller = MakeOsc(model, config);

  QpDimensions const dimensions = controller->CaptureDimensions();
  EXPECT_EQ(dimensions.jointCount, model->ControlledCount());
  EXPECT_EQ(dimensions.taskDimension, static_cast<int32_t>(6 * config.tasks.size()));
}

TEST(OscQpControllerTest, StackedTasksWithFeedForwardMatchAnIndependentFormulation) {
  auto const model = ArmWithTool();
  OscQpControllerConfig config = BaseConfig();
  config.tasks = {Task("flange"), Task("tool")};
  config.tasks[1].feedForward = {
      .linearVelocity = 0.7,
      .angularVelocity = 0.5,
      .linearAcceleration = 0.3,
      .angularAcceleration = 0.2};
  config.base.logCapacity = 16;
  auto controller = MakeOsc(model, config);

  RobotState state = MakeState({0.3, -0.4, 0.6}, {0.2, -0.1, 0.3}, 0.5, -0.4);
  ASSERT_EQ(controller->Reset(state), Status::Ok);
  pinocchio::SE3 const goal{
      pinocchio::exp3(Eigen::Vector3d{0.1, 0.2, -0.1}), Eigen::Vector3d{0.2, 0.3, 0.5}};
  ASSERT_EQ(controller->SetTaskGoal(1, goal, 0.0), Status::Ok);
  state.time = 0.3;
  RobotCommand command{3};
  ASSERT_EQ(controller->Update(state, command), Status::Ok);
  EXPECT_EQ(command.trajectoryCount, 2);

  // The sampled references the controller used this tick.
  std::array<FrameReference, 2> references;
  for (FrameReferenceRecord record; controller->Log().FrameReferences().TryPop(record);) {
    references.at(record.task) = record.reference;
  }

  // Rebuild the QP input with Pinocchio's per-quantity algorithms, independently of ModelWorkspace.
  pinocchio::Model const& pin = model->PinocchioModel();
  pinocchio::Data data(pin);
  Eigen::VectorXd q = Eigen::VectorXd::Zero(pin.nq);
  Eigen::VectorXd v = Eigen::VectorXd::Zero(pin.nv);
  std::vector<Eigen::Index> columns;
  for (std::string const& name : model->ControlledJointNames()) {
    columns.push_back(pin.joints[pin.getJointId(name)].idx_v());
  }
  Eigen::Index const hand = pin.joints[pin.getJointId("finger_joint")].idx_v();
  for (size_t i = 0; i < columns.size(); ++i) {
    q[columns[i]] = state.q[i];
    v[columns[i]] = state.dq[i];
  }
  q[hand] = state.qPassive[0];
  v[hand] = state.dqPassive[0];
  pinocchio::forwardKinematics(pin, data, q, v, Eigen::VectorXd::Zero(pin.nv));
  pinocchio::computeJointJacobians(pin, data, q);
  pinocchio::updateFramePlacements(pin, data);
  pinocchio::crba(pin, data, q);
  data.M.triangularView<Eigen::StrictlyLower>() =
      data.M.transpose().triangularView<Eigen::StrictlyLower>();
  pinocchio::nonLinearEffects(pin, data, q, v);

  QpInput expected{QpDimensions{.jointCount = 3, .taskDimension = 12}};
  for (int task = 0; task < 2; ++task) {
    auto const frame = pin.getFrameId(config.tasks[task].frame);
    Matrix6Xd fullJacobian = Matrix6Xd::Zero(6, pin.nv);
    pinocchio::getFrameJacobian(pin, data, frame, pinocchio::LOCAL_WORLD_ALIGNED, fullJacobian);
    for (size_t i = 0; i < columns.size(); ++i) {
      expected.jacobian.block<6, 1>(6 * task, static_cast<Eigen::Index>(i)) =
          fullJacobian.col(columns[i]);
    }
    expected.jacobianBias.segment<6>(6 * task) =
        pinocchio::getFrameClassicalAcceleration(pin, data, frame, pinocchio::LOCAL_WORLD_ALIGNED)
            .toVector();
    Vector6d const velocity = fullJacobian * v;
    FrameReference const& reference = references.at(task);
    pinocchio::SE3 const& pose = data.oMf[frame];
    Vector6d error;
    error << reference.pose.translation() - pose.translation(),
        pinocchio::log3(reference.pose.rotation() * pose.rotation().transpose());
    TaskFeedForward const& ff = config.tasks[task].feedForward;
    Vector6d kVel;
    Vector6d kAcc;
    kVel << Eigen::Vector3d::Constant(ff.linearVelocity),
        Eigen::Vector3d::Constant(ff.angularVelocity);
    kAcc << Eigen::Vector3d::Constant(ff.linearAcceleration),
        Eigen::Vector3d::Constant(ff.angularAcceleration);
    expected.desiredTaskAcceleration.segment<6>(6 * task) =
        kAcc.cwiseProduct(reference.acceleration) +
        config.tasks[task].stiffness.cwiseProduct(error) +
        config.tasks[task].damping.cwiseProduct(kVel.cwiseProduct(reference.twist) - velocity);
  }
  for (size_t r = 0; r < columns.size(); ++r) {
    expected.biasEffort[r] = data.nle[columns[r]];
    for (size_t c = 0; c < columns.size(); ++c) {
      expected.massMatrix(r, c) = data.M(columns[r], columns[c]);
    }
  }
  Eigen::MatrixXd const& mass = expected.massMatrix;
  Eigen::MatrixXd const& jacobian = expected.jacobian;
  Eigen::MatrixXd const inverseMassJt = mass.ldlt().solve(jacobian.transpose());
  Eigen::MatrixXd metric = jacobian * inverseMassJt;
  metric.diagonal().array() += config.nullspaceRegularization;
  expected.secondaryMatrix =
      Eigen::MatrixXd::Identity(3, 3) - inverseMassJt * metric.ldlt().solve(jacobian);
  expected.secondaryTarget = expected.secondaryMatrix *
      (config.posture.stiffness.cwiseProduct(config.posture.target - state.q) -
       config.posture.damping.cwiseProduct(state.dq));
  expected.q = state.q;
  expected.dq = state.dq;
  expected.positionLower = model->Limits().positionLower;
  expected.positionUpper = model->Limits().positionUpper;
  expected.dt = config.qp.controlPeriod;

  QpConfig qpConfig{QpDimensions{.jointCount = 3, .taskDimension = 12}};
  for (int task = 0; task < 2; ++task) {
    qpConfig.taskWeights.segment<6>(6 * task) = config.tasks[task].weight;
  }
  qpConfig.secondaryWeights = config.posture.weight;
  qpConfig.accelerationWeights = config.qp.accelerationWeights;
  qpConfig.effortWeights = config.qp.effortWeights;
  qpConfig.effortSmoothingWeights = config.qp.effortSmoothing / config.qp.controlPeriod;
  qpConfig.effortUpper = 0.9 * model->Limits().effort;
  qpConfig.effortLower = -qpConfig.effortUpper;
  qpConfig.velocityUpper = model->Limits().velocity;
  qpConfig.velocityLower = -qpConfig.velocityUpper;
  qpConfig.positionMargin = config.qp.positionMargin;
  qpConfig.velocityMargin = config.qp.velocityMargin;
  qpConfig.solver = config.qp.solver;
  AccelerationQp qp;
  ASSERT_EQ(qp.Configure(qpConfig), Status::Ok);
  QpOutput output{QpDimensions{.jointCount = 3, .taskDimension = 12}};
  ASSERT_EQ(qp.Step(expected, output), Status::Ok);

  EXPECT_TRUE(command.effort.isApprox(output.effort, 1e-7)) << command.effort.transpose() << "\n"
                                                            << output.effort.transpose();
}

TEST(OscQpControllerTest, ReachesAReachablePoseGoalInClosedLoop) {
  auto const model = ArmWithTool();
  OscQpControllerConfig config = BaseConfig();
  config.tasks = {Task("flange")};
  config.base.faultPolicy = FaultPolicy::HoldPosition;
  config.base.holdStiffness = Eigen::Vector3d::Constant(16.0);
  config.base.holdDamping = Eigen::Vector3d::Constant(8.0);
  auto controller = MakeOsc(model, config);

  // A goal the 3-DOF arm can reach exactly: the flange pose at another configuration.
  ModelWorkspace workspace{model};
  ASSERT_EQ(
      workspace.Update(MakeState({0.5, 0.3, -0.4}, Eigen::Vector3d::Zero(), 0.0, 0.0)), Status::Ok);
  FrameId const flange = *model->FindFrame("flange");
  pinocchio::SE3 const goal = workspace.FramePose(flange);

  RobotState state = MakeState({0.1, -0.1, 0.2}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(controller->Reset(state), Status::Ok);
  ASSERT_EQ(controller->SetTaskGoal(0, goal, 0.0), Status::Ok);
  RobotCommand command{3};
  for (int tick = 0; tick < 4000; ++tick) {
    ASSERT_EQ(controller->Update(state, command), Status::Ok) << "tick " << tick;
    ModelWorkspace& plant = controller->Workspace();
    Eigen::Vector3d const qdd = plant.MassMatrix().ldlt().solve(command.effort - plant.Bias());
    state.dq += kDt * qdd;
    state.q += kDt * state.dq;
    state.time += kDt;
  }
  ASSERT_EQ(workspace.Update(state), Status::Ok);
  pinocchio::SE3 const reached = workspace.FramePose(flange);
  EXPECT_LT((reached.translation() - goal.translation()).norm(), 1e-3);
  EXPECT_LT(pinocchio::log3(reached.rotation() * goal.rotation().transpose()).norm(), 1e-2);
  EXPECT_FALSE(controller->Diagnostics().faultLatched);
}

/* Holds the start pose for 0.4 s at control step dt with the given smoothing, starting with the arm
 * moving fast so the controller must brake, and returns the commanded effort every 4 ms. The plant
 * is the controller's own model. */
std::vector<Eigen::Vector3d> BrakingEffort(double dt, double effortSmoothing) {
  auto const model = ArmWithTool();
  OscQpControllerConfig config = BaseConfig();
  config.tasks = {Task("flange")};
  config.qp.effortSmoothing = Eigen::Vector3d::Constant(effortSmoothing);
  config.qp.controlPeriod = dt;
  auto controller = MakeOsc(model, config);
  RobotState state = MakeState({0.1, -0.1, 0.2}, {1.0, -1.0, 1.0}, 0.0, 0.0);
  RobotState const start = MakeState({0.1, -0.1, 0.2}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  EXPECT_EQ(controller->Reset(start), Status::Ok);

  RobotCommand command{3};
  std::vector<Eigen::Vector3d> efforts;
  int const ticks = static_cast<int>(std::lround(0.4 / dt));
  int const stride = static_cast<int>(std::lround(4e-3 / dt));
  for (int tick = 0; tick < ticks; ++tick) {
    EXPECT_EQ(controller->Update(state, command), Status::Ok);
    if (tick % stride == 0) {
      efforts.emplace_back(command.effort);
    }
    ModelWorkspace& plant = controller->Workspace();
    Eigen::Vector3d const qdd = plant.MassMatrix().ldlt().solve(command.effort - plant.Bias());
    state.dq += dt * qdd;
    state.q += dt * state.dq;
    state.time += dt;
  }
  return efforts;
}

/* How much smoothing changes the braking effort at step dt: effort with smoothing minus without. */
std::vector<Eigen::Vector3d> SmoothingEffect(double dt, double effortSmoothing) {
  std::vector<Eigen::Vector3d> effect = BrakingEffort(dt, effortSmoothing);
  std::vector<Eigen::Vector3d> const unsmoothed = BrakingEffort(dt, 0.0);
  for (size_t index = 0; index < effect.size(); ++index) {
    effect[index] -= unsmoothed[index];
  }
  return effect;
}

double Rms(std::vector<Eigen::Vector3d> const& a, std::vector<Eigen::Vector3d> const& b = {}) {
  double sum = 0.0;
  for (size_t index = 0; index < a.size(); ++index) {
    sum += (b.empty() ? a[index] : Eigen::Vector3d(a[index] - b[index])).squaredNorm();
  }
  return std::sqrt(sum / static_cast<double>(a.size()));
}

TEST(OscQpControllerTest, SmoothingLastsTheSameTimeAtAnyControlRate) {
  double const smoothing = 0.1;
  std::vector<Eigen::Vector3d> const fast = SmoothingEffect(1e-3, smoothing);
  std::vector<Eigen::Vector3d> const slow = SmoothingEffect(4e-3, smoothing);
  // The old behavior: the same per-solve weight at both rates, i.e. four times the smoothing per
  // second at the slower rate.
  std::vector<Eigen::Vector3d> const perSolve = SmoothingEffect(4e-3, 4.0 * smoothing);

  ASSERT_GT(Rms(fast), 0.5) << "smoothing must visibly shape the braking effort";
  EXPECT_LT(Rms(fast, slow), 0.25 * Rms(fast, perSolve))
      << Rms(fast) << ": " << Rms(fast, slow) << " vs " << Rms(fast, perSolve);
}

TEST(OscQpControllerTest, LiveTuningChangesTheGainsWithoutRestartingTheMotion) {
  auto const model = ArmWithTool();
  OscQpControllerConfig config = BaseConfig();
  config.tasks = {Task("flange")};
  auto tuned = MakeOsc(model, config);
  auto untuned = MakeOsc(model, config);
  RobotState state = MakeState({0.1, -0.1, 0.2}, {0.1, 0.0, -0.1}, 0.0, 0.0);
  pinocchio::SE3 const goal{
      pinocchio::exp3(Eigen::Vector3d{0.0, 0.1, 0.0}), Eigen::Vector3d{0.3, 0.1, 0.4}};
  RobotCommand tunedCommand{3};
  RobotCommand untunedCommand{3};
  for (auto* controller : {tuned.get(), untuned.get()}) {
    ASSERT_EQ(controller->Reset(state), Status::Ok);
    ASSERT_EQ(controller->SetTaskGoal(0, goal, 0.0), Status::Ok);
  }
  state.time = 0.1;
  ASSERT_EQ(tuned->Update(state, tunedCommand), Status::Ok);
  TrajectoryId const trajectory = tunedCommand.trajectoryIds[0];

  OscQpControllerConfig tuning = tuned->Config();
  tuning.tasks[0].stiffness *= 2.0;
  tuning.posture.damping *= 0.5;
  tuning.qp.effortWeights *= 3.0;
  ASSERT_EQ(tuned->ApplyTuning(tuning), Status::Ok);
  EXPECT_EQ(tuned->Config().tasks[0].stiffness, tuning.tasks[0].stiffness);
  EXPECT_EQ(tuned->Config().posture.damping, tuning.posture.damping);

  // The motion continues on the same trajectory, with the new gains shaping the torque.
  state.time = 0.2;
  ASSERT_EQ(tuned->Update(state, tunedCommand), Status::Ok);
  ASSERT_EQ(untuned->Update(state, untunedCommand), Status::Ok);
  EXPECT_EQ(tunedCommand.trajectoryIds[0], trajectory);
  EXPECT_GT((tunedCommand.effort - untunedCommand.effort).norm(), 1e-3);

  // An invalid tuning is rejected whole.
  OscQpControllerConfig invalid = tuned->Config();
  invalid.tasks[0].stiffness *= 3.0;
  invalid.tasks[0].damping[0] = -1.0;
  EXPECT_EQ(tuned->ApplyTuning(invalid), Status::InvalidConfig);
  EXPECT_EQ(tuned->Config().tasks[0].stiffness, tuning.tasks[0].stiffness);
}

TEST(OscQpControllerTest, UnconvergedSolvesAreCapturedAndReplayExactly) {
  auto const model = ArmWithTool();
  OscQpControllerConfig config = BaseConfig();
  config.tasks = {Task("flange")};
  // OSQP tolerances most solves cannot meet within 40 iterations (one adaptive-rho update), so
  // ticks are captured mid-run, each with the warm start, rho, and scaling left by the previous
  // tick.
  config.qp.activeSetSolver = false;
  config.qp.solver.epsAbs = 1e-15;
  config.qp.solver.epsRel = 1e-15;
  config.qp.solver.maxIterations = 40;
  config.qp.solver.inaccurateResidualTolerance = 1e3;
  config.qp.solver.constraintViolationTolerance = 1e3;
  config.qp.captureCapacity = 4;
  auto controller = MakeOsc(model, config);

  ModelWorkspace workspace{model};
  ASSERT_EQ(
      workspace.Update(MakeState({0.5, 0.3, -0.4}, Eigen::Vector3d::Zero(), 0.0, 0.0)), Status::Ok);
  RobotState state = MakeState({0.1, -0.1, 0.2}, Eigen::Vector3d::Zero(), 0.0, 0.0);
  ASSERT_EQ(controller->Reset(state), Status::Ok);
  ASSERT_EQ(
      controller->SetTaskGoal(0, workspace.FramePose(*model->FindFrame("flange")), 0.0),
      Status::Ok);
  RobotCommand command{3};
  QpCapture captured{QpDimensions{.jointCount = 3, .taskDimension = 6}};
  QpOutput replayed{QpDimensions{.jointCount = 3, .taskDimension = 6}};
  int captureCount = 0;
  for (int tick = 0; tick < 100; ++tick) {
    ASSERT_EQ(controller->Update(state, command), Status::Ok) << "tick " << tick;
    while (controller->QpCaptures().TryPop(captured)) {
      ++captureCount;
      std::string error;
      std::optional<QpCapture> const parsed =
          DeserializeQpCapture(SerializeQpCapture(captured), error);
      ASSERT_TRUE(parsed.has_value()) << error;
      ASSERT_EQ(ReplayQpCapture(*parsed, replayed), Status::Ok);
      EXPECT_EQ(replayed.diagnostics.iterations, captured.output.diagnostics.iterations);
      EXPECT_TRUE((replayed.effort.array() == captured.output.effort.array()).all())
          << "tick " << tick << ": " << replayed.effort.transpose() << " vs "
          << captured.output.effort.transpose();
    }
    ModelWorkspace& plant = controller->Workspace();
    state.dq += kDt * plant.MassMatrix().ldlt().solve(command.effort - plant.Bias());
    state.q += kDt * state.dq;
    state.time += kDt;
  }
  EXPECT_GT(captureCount, 10);
}

} // namespace
} // namespace superdex::control
