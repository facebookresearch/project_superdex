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

#include <superdex/control/osc_qp_controller.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/explog.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <cmath>
#include <optional>
#include <utility>

namespace superdex::control {
namespace {

bool IsJointVector(Eigen::VectorXd const& value, Eigen::Index joints, bool allowNegative = false) {
  return value.size() == joints && value.allFinite() &&
      (allowNegative || (value.array() >= 0.0).all());
}

// The rules for the live-tunable values, shared by Create and ApplyTuning. Allocation-free.
bool IsValidTaskGains(OscTaskConfig const& task) {
  TaskFeedForward const& ff = task.feedForward;
  return task.stiffness.allFinite() && task.damping.allFinite() && task.weight.allFinite() &&
      (task.stiffness.array() >= 0.0).all() && (task.damping.array() >= 0.0).all() &&
      (task.weight.array() >= 0.0).all() && std::isfinite(ff.linearVelocity) &&
      std::isfinite(ff.angularVelocity) && std::isfinite(ff.linearAcceleration) &&
      std::isfinite(ff.angularAcceleration);
}

bool IsValidPosture(PostureConfig const& posture, RobotModel const& model) {
  Eigen::Index const joints = model.ControlledCount();
  return IsJointVector(posture.target, joints, /*allowNegative=*/true) &&
      IsJointVector(posture.stiffness, joints) && IsJointVector(posture.damping, joints) &&
      IsJointVector(posture.weight, joints) &&
      (posture.target.array() >= model.Limits().positionLower.array()).all() &&
      (posture.target.array() <= model.Limits().positionUpper.array()).all();
}

std::string ValidateConfig(OscQpControllerConfig const& config, RobotModel const& model) {
  if (config.tasks.empty() || config.tasks.size() > kMaxTrajectoriesPerCommand) {
    return "Between one and " + std::to_string(kMaxTrajectoriesPerCommand) + " tasks are required";
  }
  for (OscTaskConfig const& task : config.tasks) {
    if (!model.FindFrame(task.frame)) {
      return "Unknown task frame '" + task.frame + "'";
    }
    if (!IsValidTaskGains(task)) {
      return "Task '" + task.frame +
          "' gains, weights, and feed-forward must be finite, and the "
          "gains and weights nonnegative";
    }
  }
  if (!IsValidPosture(config.posture, model)) {
    return "Posture vectors need one finite value per controlled joint, inside the position limits";
  }
  if (!std::isfinite(config.nullspaceRegularization) || config.nullspaceRegularization <= 0.0) {
    return "nullspaceRegularization must be positive";
  }
  return ValidateQpSettings(config.qp, model);
}

QpDimensions Dimensions(RobotModel const& model, size_t tasks) {
  return {.jointCount = model.ControlledCount(), .taskDimension = static_cast<int32_t>(6 * tasks)};
}

} // namespace

std::unique_ptr<OscQpController> OscQpController::Create(
    std::shared_ptr<RobotModel const> model,
    OscQpControllerConfig const& config,
    std::string& error) {
  if (model == nullptr) {
    error = "OscQpController needs a robot model";
    return nullptr;
  }
  if (!IsValid(config.base, *model)) {
    error = "Invalid base configuration: effort limits, effortLimitScale, or hold gains";
    return nullptr;
  }
  if (error = ValidateConfig(config, *model); !error.empty()) {
    return nullptr;
  }
  std::vector<Task> tasks;
  for (OscTaskConfig const& taskConfig : config.tasks) {
    std::optional<FrameId> const frame = model->FindFrame(taskConfig.frame);
    std::unique_ptr<PoseTrajectoryFilter> filter =
        PoseTrajectoryFilter::Create(taskConfig.filter, taskConfig.filterFrame);
    if (!frame || filter == nullptr) {
      error = "Task '" + taskConfig.frame +
          "' filter limits must be finite and positive, and its filter frame a rotation";
      return nullptr;
    }
    tasks.emplace_back(taskConfig, *frame, std::move(filter));
  }
  auto controller = std::unique_ptr<OscQpController>(
      new OscQpController(std::move(model), config, std::move(tasks)));
  if (controller->ConfigureQpWeights(config.qp) != Status::Ok) {
    error = "QP configuration rejected (check weights, margins, and velocity limits)";
    return nullptr;
  }
  return controller;
}

OscQpController::OscQpController(
    std::shared_ptr<RobotModel const> model,
    OscQpControllerConfig config,
    std::vector<Task> tasks)
    : ControllerBase(model, config.base),
      _config(std::move(config)),
      _tasks(std::move(tasks)),
      _qp(Dimensions(*model, _tasks.size()), _config.qp, *model, EffortLimit()),
      _taskWeights(Eigen::VectorXd::Zero(static_cast<Eigen::Index>(6 * _tasks.size()))),
      _taskJacobian(Matrix6Xd::Zero(6, model->ControlledCount())),
      _massFactorization(model->ControlledCount()),
      _taskFactorization(static_cast<Eigen::Index>(6 * _tasks.size())) {
  Eigen::Index const joints = model->ControlledCount();
  auto const taskRows = static_cast<Eigen::Index>(6 * _tasks.size());
  _inverseMassJacobianT.setZero(joints, taskRows);
  _taskMetric.setZero(taskRows, taskRows);
  _taskMetricInverse.setZero(taskRows, taskRows);
  _dynamicallyConsistentInverse.setZero(joints, taskRows);
  _postureAcceleration.setZero(joints);
  SetClampCountTolerance(_config.qp.solver.constraintViolationTolerance);
}

OscQpController::~OscQpController() = default;

OscQpController::Task::Task(
    OscTaskConfig configValue,
    FrameId frameId,
    std::unique_ptr<PoseTrajectoryFilter> owned)
    : config(std::move(configValue)),
      frame(frameId),
      ownedFilter(std::move(owned)),
      filter(*ownedFilter) {}

Status OscQpController::SetTaskGoal(int32_t task, pinocchio::SE3 const& targetPose, double time) {
  if (task < 0 || task >= TaskCount()) {
    return Status::InvalidGoal;
  }
  PoseTrajectoryFilter& filter = _tasks[task].filter;
  Status const status = filter.SetGoal(targetPose, time);
  if (status == Status::Ok) {
    Log().Push(filter.ActivePlan());
  }
  return status;
}

Status OscQpController::SetControlPeriod(double period) {
  Status const status = _qp.SetControlPeriod(period);
  if (status == Status::Ok) {
    _config.qp.controlPeriod = period;
  }
  return status;
}

Status OscQpController::ApplyTuning(OscQpControllerConfig const& tuning) {
  if (tuning.tasks.size() != _tasks.size() || !IsValidPosture(tuning.posture, Model()) ||
      !AreValidQpWeights(tuning.qp, Model().ControlledCount())) {
    return Status::InvalidConfig;
  }
  for (OscTaskConfig const& task : tuning.tasks) {
    if (!IsValidTaskGains(task) || !PoseTrajectoryFilter::IsValid(task.filter)) {
      return Status::InvalidConfig;
    }
  }
  for (size_t index = 0; index < _tasks.size(); ++index) {
    OscTaskConfig const& source = tuning.tasks[index];
    auto copyTunables = [&source](OscTaskConfig& target) {
      target.stiffness = source.stiffness;
      target.damping = source.damping;
      target.weight = source.weight;
      target.feedForward = source.feedForward;
      target.filter = source.filter;
    };
    copyTunables(_tasks[index].config);
    copyTunables(_config.tasks[index]);
    (void)_tasks[index].filter.SetLimits(source.filter);
  }
  _config.posture = tuning.posture;
  if (Status const status = ConfigureQpWeights(tuning.qp); status != Status::Ok) {
    return status;
  }
  _config.qp.accelerationWeights = tuning.qp.accelerationWeights;
  _config.qp.effortWeights = tuning.qp.effortWeights;
  _config.qp.effortSmoothing = tuning.qp.effortSmoothing;
  return Status::Ok;
}

Status OscQpController::ConfigureQpWeights(QpSettings const& weights) {
  for (size_t index = 0; index < _tasks.size(); ++index) {
    _taskWeights.segment<6>(static_cast<Eigen::Index>(6 * index)) = _tasks[index].config.weight;
  }
  return _qp.Configure(weights, _taskWeights, _config.posture.weight);
}

void OscQpController::OnReset(RobotState const& measured) {
  ModelWorkspace& model = Workspace();
  for (Task& task : _tasks) {
    FrameReference start;
    start.pose = model.FramePose(task.frame);
    start.twist = model.FrameVelocity(task.frame);
    task.filter.Reset(start, measured.time);
    Log().Push(task.filter.ActivePlan());
  }
  _qp.Reset();
}

Status OscQpController::BuildQpInput(RobotState const& state) {
  ModelWorkspace& model = Workspace();
  QpInput& input = _qp.Task();
  for (size_t index = 0; index < _tasks.size(); ++index) {
    Task& task = _tasks[index];
    auto const rows = static_cast<Eigen::Index>(6 * index);
    task.filter.Sample(state.time, task.reference);

    pinocchio::SE3 const& pose = model.FramePose(task.frame);
    Vector6d error;
    error << task.reference.pose.translation() - pose.translation(),
        pinocchio::log3(task.reference.pose.rotation() * pose.rotation().transpose());
    TaskFeedForward const& ff = task.config.feedForward;
    Vector6d velocityFeedForward;
    Vector6d accelerationFeedForward;
    velocityFeedForward << ff.linearVelocity * task.reference.twist.head<3>(),
        ff.angularVelocity * task.reference.twist.tail<3>();
    accelerationFeedForward << ff.linearAcceleration * task.reference.acceleration.head<3>(),
        ff.angularAcceleration * task.reference.acceleration.tail<3>();

    input.desiredTaskAcceleration.segment<6>(rows) = accelerationFeedForward +
        task.config.stiffness.cwiseProduct(error) +
        task.config.damping.cwiseProduct(velocityFeedForward - model.FrameVelocity(task.frame));
    model.FrameJacobian(task.frame, _taskJacobian);
    input.jacobian.middleRows<6>(rows) = _taskJacobian;
    input.jacobianBias.segment<6>(rows) = model.FrameBiasAcceleration(task.frame);
  }

  // Dynamically consistent nullspace of the stacked tasks: N = I - M^-1 J^T (J M^-1 J^T + l I)^-1
  // J.
  _massFactorization.compute(model.MassMatrix());
  if (_massFactorization.info() != Eigen::Success || !_massFactorization.isPositive()) {
    return Status::ModelFailure;
  }
  _inverseMassJacobianT = input.jacobian.transpose();
  _massFactorization.solveInPlace(_inverseMassJacobianT);
  _taskMetric.noalias() = input.jacobian * _inverseMassJacobianT;
  _taskMetric.diagonal().array() += _config.nullspaceRegularization;
  _taskFactorization.compute(_taskMetric);
  if (_taskFactorization.info() != Eigen::Success || !_taskFactorization.isPositive()) {
    return Status::ModelFailure;
  }
  _taskMetricInverse.setIdentity();
  _taskFactorization.solveInPlace(_taskMetricInverse);
  _dynamicallyConsistentInverse.noalias() = _inverseMassJacobianT * _taskMetricInverse;
  input.secondaryMatrix.setIdentity();
  input.secondaryMatrix.noalias() -= _dynamicallyConsistentInverse * input.jacobian;

  PostureConfig const& posture = _config.posture;
  _postureAcceleration = posture.stiffness.cwiseProduct(posture.target - state.q) -
      posture.damping.cwiseProduct(state.dq);
  input.secondaryTarget.noalias() = input.secondaryMatrix * _postureAcceleration;
  return Status::Ok;
}

Status OscQpController::ComputeCommand(RobotState const& state, RobotCommand& command) {
  if (Status const status = BuildQpInput(state); status != Status::Ok) {
    _qp.Reset();
    return status;
  }
  if (Status const status = _qp.Solve(Workspace(), state); status != Status::Ok) {
    return status;
  }
  command.effort = _qp.Output().effort;
  command.acceleration = _qp.Output().acceleration;

  for (size_t index = 0; index < _tasks.size(); ++index) {
    command.AddTrajectoryId(_tasks[index].reference.trajectoryId);
    if (Log().Enabled()) {
      _referenceRecord.time = state.time;
      _referenceRecord.task = static_cast<int32_t>(index);
      _referenceRecord.reference = _tasks[index].reference;
      Log().Push(_referenceRecord);
    }
  }
  return Status::Ok;
}

} // namespace superdex::control
