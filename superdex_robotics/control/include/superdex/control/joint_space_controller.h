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
#include <superdex/control/ik_reference.h>
#include <superdex/control/joint_trajectory_filter.h>

#include <Eigen/Core>

#include <cstdint>
#include <memory>
#include <optional>

namespace superdex::control {

/* @brief The joint-space feedback law; JointSpaceController documents both. */
enum class JointFeedbackLaw : uint8_t {
  FixedGain,
  InverseDynamics,
};

struct JointSpaceControllerConfig {
  ControllerBaseConfig base;
  /* Shapes joint goals; empty (no limits) only in setpointMode, which does not filter. */
  JointTrajectoryFilterConfig filter;
  JointFeedbackLaw feedbackLaw = JointFeedbackLaw::FixedGain;
  /* FixedGain only: physical joint impedance, positive. [Nm/rad], [Nms/rad] */
  Eigen::VectorXd stiffness;
  Eigen::VectorXd damping;
  /* InverseDynamics only: closed-loop acceleration gains, positive: kp = wn^2 [1/s^2],
   * kd = 2 zeta wn [1/s]. Use one value for every joint; unequal values make the physical stiffness
   * M kp asymmetric. */
  Eigen::VectorXd kp;
  Eigen::VectorXd kd;
  /* k_vel and k_acc: whether the law uses the reference velocity and acceleration (1) or treats the
   * reference as stationary (0). Acceleration feed-forward requires velocity feed-forward. */
  bool velocityFeedForward = false;
  bool accelerationFeedForward = false;
  /* Skips the filter: SetGoal holds a goal (dq_ref = ddq_ref = 0) and SetReference tracks a
   * streamed reference, e.g. from DiffIk. */
  bool setpointMode = false;
  /* Makes the controller pose-driven: SetTaskGoal takes task-frame goals and differential IK
   * streams the reference (see IkReferenceGenerator). Needs setpointMode; SetGoal and
   * SetReference are then rejected. */
  std::optional<JointSpaceIkConfig> ik;
  /* InverseDynamics in Effort mode only: solve the law through AccelerationQp so that the hard
   * limits shape it. With every weight zero (the recommended setting) and no limit binding, the QP
   * returns exactly the law's acceleration; nonzero weights pull the acceleration away from it and
   * change the effective gains. */
  std::optional<QpSettings> qp;
  /* Effort: the controller closes the feedback and sends torque. Impedance (FixedGain without qp
   * only): it sends the reference and gains and the actuator closes stiffness .* e + damping .*
   * (k_vel dq_ref - dq) at its servo rate. That feedback is added after the effort limits, so in
   * Impedance mode they bound only the gravity and feed-forward part of the motor torque. */
  CommandMode mode = CommandMode::Effort;
};

/* @brief Joint-space controller tracking a time-optimal joint trajectory (or a setpoint).
 *
 * With e = q_ref - q and q, dq measured:
 *
 * InverseDynamics (computed torque), Effort mode only:
 *   a* = k_acc ddq_ref + kp .* e + kd .* (k_vel dq_ref - dq),   tau = M(q) a* + C(q, dq) dq + g
 * With an exact model the closed loop is ddot(e) + kd dot(e) + kp e = -M^-1 tau_ext in every pose.
 * M is evaluated at the measured q.
 *
 * FixedGain (PD with gravity compensation, plus the PD+ feed-forward):
 *   tau = g + stiffness .* e + damping .* (k_vel dq_ref - dq) + k_acc M ddq_ref + k_vel C dq_ref
 * The feed-forward uses C(q, dq) times the reference velocity (from
 * pinocchio::computeCoriolisMatrix), so the closed loop is M ddot(e) + (C + damping) dot(e) +
 * stiffness e = 0 and tracking is globally stable; without feed-forward, regulation is.
 *
 * g is the gravity this controller owns (see GravityCompensation). Passive joints (a
 * position-servoed hand) enter at their measured position and velocity: M is the controlled block
 * and C dq includes their motion; only their acceleration's reaction is neglected. With qp, the
 * InverseDynamics acceleration goes to AccelerationQp, which returns a* exactly when no limit binds
 * and the feasible acceleration closest to a* when one does. */
class JointSpaceController final : public ControllerBase {
 public:
  /* @brief Returns null and sets error when the configuration does not fit the model. */
  [[nodiscard]] static std::unique_ptr<JointSpaceController> Create(
      std::shared_ptr<RobotModel const> model,
      JointSpaceControllerConfig const& config,
      std::string& error);
  ~JointSpaceController() override;

  [[nodiscard]] CommandMode GetCommandMode() const override {
    return _config.mode;
  }

  /* @brief Plans toward targetPosition from the current reference, or holds it in setpoint mode.
   * Call on the control thread. */
  [[nodiscard]] Status SetGoal(Eigen::VectorXd const& targetPosition, double time);

  /* @brief With ik only: pose goal for task in the model root frame. The target filter (when
   * configured) plans from time; the IK follows it from the next Update. Call on the control
   * thread. Real-time safe. */
  [[nodiscard]] Status SetTaskGoal(int32_t task, pinocchio::SE3 const& pose, double time) override;

  /* @brief Setpoint mode only: tracks reference (position, velocity, and acceleration, weighted by
   * the feed-forward switches) from a reference generator such as DiffIk, until the next SetGoal
   * or SetReference. Call on the control thread before Update. Real-time safe. */
  [[nodiscard]] Status SetReference(JointReference const& reference);

  /* @brief Changes the QP's control step (see QpSettings::controlPeriod); without qp it only
   * validates period. Allocation-free. */
  [[nodiscard]] Status SetControlPeriod(double period);

  /* @brief Live tuning: copies the active law's gains, the filter limits, the feed-forward
   * switches and, with ik, the IK gain (tuning.ik's first task) from tuning, and ignores every
   * other field. The motion continues; new filter limits
   * shape the next goal. Returns InvalidConfig and changes nothing when a value is invalid.
   * Real-time safe. */
  [[nodiscard]] Status ApplyTuning(JointSpaceControllerConfig const& tuning);

  /* @brief The configuration in use, including live tuning. */
  [[nodiscard]] JointSpaceControllerConfig const& Config() const {
    return _config;
  }
  /* @brief With ik, its reference generator (IK diagnostics, collision rows, task poses); null
   * without. */
  [[nodiscard]] IkReferenceGenerator const* Ik() const {
    return _ik.get();
  }
  /* @brief Reference tracked in the last update. */
  [[nodiscard]] JointReference const& Reference() const {
    return _reference;
  }
  /* @brief With qp: the last solve's diagnostics and |qdd - a*|, the distance the limits moved the
   * acceleration from the law (zero when none binds). */
  [[nodiscard]] QpDiagnostics const& LastQpDiagnostics() const;
  [[nodiscard]] double LastQpDeviation() const {
    return _qpDeviation;
  }
  /* @brief With qp, the captured anomalous solves (see ControllerQp::Captures); null without. */
  [[nodiscard]] SpscQueue<QpCapture>* QpCaptures() {
    return _qp != nullptr ? &_qp->Captures() : nullptr;
  }

 private:
  JointSpaceController(
      std::shared_ptr<RobotModel const> model,
      JointSpaceControllerConfig config,
      std::unique_ptr<JointTrajectoryFilter> filter,
      std::unique_ptr<IkReferenceGenerator> ik);

  [[nodiscard]] Status ComputeCommand(RobotState const& state, RobotCommand& command) override;
  void OnReset(RobotState const& measured) override;

  JointSpaceControllerConfig _config;
  std::unique_ptr<JointTrajectoryFilter> _filter;
  std::unique_ptr<ControllerQp> _qp;
  std::unique_ptr<IkReferenceGenerator> _ik;
  TrajectoryIdGenerator _setpointIds;
  JointReference _reference;
  JointReferenceRecord _referenceRecord;
  Eigen::VectorXd _referenceVelocity;
  Eigen::VectorXd _acceleration;
  double _qpDeviation = 0.0;
};

} // namespace superdex::control
