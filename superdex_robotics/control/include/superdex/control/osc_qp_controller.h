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

#pragma once

#include <superdex/control/controller_base.h>
#include <superdex/control/controller_qp.h>
#include <superdex/control/pose_trajectory_filter.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace superdex::control {

/* @brief Gains on the filtered reference's derivatives in the task law, per component. Zero (the
 * default) reproduces a stationary-reference law; set them to ablate feed-forward. */
struct TaskFeedForward {
  double linearVelocity = 0.0;
  double angularVelocity = 0.0;
  double linearAcceleration = 0.0;
  double angularAcceleration = 0.0;
};

/* @brief One operational-space task: track a pose of a model frame. Vectors are [linear; angular].
 */
struct OscTaskConfig {
  /* Any model frame; add offset frames (e.g. a tool point) through RobotModelConfig::frames. */
  std::string frame;
  Vector6d stiffness = Vector6d::Zero(); /* [1/s^2] */
  Vector6d damping = Vector6d::Zero(); /* [1/s] */
  Vector6d weight = Vector6d::Ones(); /* QP task weight */
  TaskFeedForward feedForward;
  PoseTrajectoryFilterConfig filter;
  /* Orientation in the model root of the frame along whose axes filter's translation limits act
   * (see PoseTrajectoryFilter::Create). Set from the binding, like frame. */
  Eigen::Matrix3d filterFrame = Eigen::Matrix3d::Identity();
};

/* @brief Joint-space posture pursued in the dynamically consistent nullspace of all tasks. */
struct PostureConfig {
  Eigen::VectorXd target;
  Eigen::VectorXd stiffness; /* [1/s^2] */
  Eigen::VectorXd damping; /* [1/s] */
  Eigen::VectorXd weight;
};

struct OscQpControllerConfig {
  ControllerBaseConfig base;
  std::vector<OscTaskConfig> tasks;
  PostureConfig posture;
  /* Tikhonov term in the task-space inertia inverse used for the nullspace projector. */
  double nullspaceRegularization = 1e-10;
  /* Objective weights besides the tasks and posture, limit margins, step, and solver. */
  QpSettings qp;
};

/* @brief Constrained operational-space controller.
 *
 * For each task i: a_i = k_acc .* a_ref + stiffness .* e + damping .* (k_vel .* v_ref - v), with
 * e = [p_ref - p; Log(R_ref R^T)] and v the measured frame twist. The stacked tasks, the posture
 * objective projected into their nullspace, and the robot's hard limits go to AccelerationQp, whose
 * effort M qdd + h is the command (CommandMode::Effort). The QP keeps the motor torque (the command
 * plus any gravity the actuator adds) within effortLimitScale times the model limits. */
class OscQpController final : public ControllerBase {
 public:
  /* @brief Returns null and sets error when the configuration does not fit the model. */
  [[nodiscard]] static std::unique_ptr<OscQpController> Create(
      std::shared_ptr<RobotModel const> model,
      OscQpControllerConfig const& config,
      std::string& error);
  ~OscQpController() override;

  [[nodiscard]] CommandMode GetCommandMode() const override {
    return CommandMode::Effort;
  }
  [[nodiscard]] int TaskCount() const {
    return static_cast<int>(_tasks.size());
  }

  /* @brief Plans task toward targetPose (model root frame) from its current reference. Call on the
   * control thread. */
  [[nodiscard]] Status SetTaskGoal(int32_t task, pinocchio::SE3 const& targetPose, double time)
      override;

  /* @brief Changes the control step (see QpSettings::controlPeriod), e.g. when a simulator steps
   * the controller at a different rate. Allocation-free. */
  [[nodiscard]] Status SetControlPeriod(double period);

  /* @brief Live tuning: copies from tuning each task's stiffness, damping, weight, feed-forward,
   * and filter limits, the posture, and the acceleration, effort, and smoothing weights, and
   * ignores every other field. The motion continues; new filter limits shape the next goal. Returns
   * InvalidConfig and changes nothing when a value is invalid or the task count differs. Real-time
   * safe. */
  [[nodiscard]] Status ApplyTuning(OscQpControllerConfig const& tuning);

  /* @brief The configuration in use, including live tuning and the current control period. */
  [[nodiscard]] OscQpControllerConfig const& Config() const {
    return _config;
  }

  [[nodiscard]] QpDiagnostics const& LastQpDiagnostics() const {
    return _qp.Output().diagnostics;
  }
  /* @brief Captured anomalous solves; see ControllerQp::Captures. */
  [[nodiscard]] SpscQueue<QpCapture>& QpCaptures() {
    return _qp.Captures();
  }
  [[nodiscard]] QpDimensions CaptureDimensions() const {
    return _qp.Output().dimensions;
  }
  /* @brief Reference the task tracked in the last update. */
  [[nodiscard]] FrameReference const& TaskReference(int task) const {
    return _tasks.at(task).reference;
  }
  /* @brief The plan the task's filter follows: where it started and the goal it plans toward. */
  [[nodiscard]] PosePlanRecord const& TaskPlan(int task) const {
    return _tasks.at(task).filter.ActivePlan();
  }

 private:
  struct Task {
    Task(OscTaskConfig configValue, FrameId frameId, std::unique_ptr<PoseTrajectoryFilter> owned);

    OscTaskConfig config;
    FrameId frame;
    std::unique_ptr<PoseTrajectoryFilter> ownedFilter;
    PoseTrajectoryFilter& filter;
    FrameReference reference;
  };

  OscQpController(
      std::shared_ptr<RobotModel const> model,
      OscQpControllerConfig config,
      std::vector<Task> tasks);

  [[nodiscard]] Status ComputeCommand(RobotState const& state, RobotCommand& command) override;
  void OnReset(RobotState const& measured) override;
  [[nodiscard]] Status BuildQpInput(RobotState const& state);
  /* Applies the task and posture weights of _config with weights' objective weights;
   * allocation-free. */
  [[nodiscard]] Status ConfigureQpWeights(QpSettings const& weights);

  OscQpControllerConfig _config;
  std::vector<Task> _tasks;
  ControllerQp _qp;
  Eigen::VectorXd _taskWeights;

  Matrix6Xd _taskJacobian;
  Eigen::LDLT<Eigen::MatrixXd> _massFactorization;
  Eigen::LDLT<Eigen::MatrixXd> _taskFactorization;
  Eigen::MatrixXd _inverseMassJacobianT;
  Eigen::MatrixXd _taskMetric;
  Eigen::MatrixXd _taskMetricInverse;
  Eigen::MatrixXd _dynamicallyConsistentInverse;
  Eigen::VectorXd _postureAcceleration;
  FrameReferenceRecord _referenceRecord;
};

} // namespace superdex::control
