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

#include <superdex/control/diff_ik.h>
#include <superdex/control/pose_trajectory_filter.h>
#include <superdex/control/reference.h>
#include <superdex/control/robot_model.h>

#include <Eigen/Core>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace superdex::control {

/* @brief How pose goals become a joint reference: a jsc spec's optional "ik" section.
 *
 * Every task shares ik.tasks[0]'s weights and gain; the host names the task frames (see
 * BindIkTasks).
 *
 * Settings and the evidence for them, from bimanual FR3 + Wuji bag replays (experiment names in
 * parentheses); the bimanual FR3 specs use them:
 * - velocity_hold "first_order": the zero-order hold steps the reference velocity at every solve,
 *   which reaches the law's damping term as torque steps. The first-order hold cuts the samples
 *   over the FR3's 1000 Nm/s torque rate about 3x for 0.03 mm of tracking
 * (2026-10-09_diffik_update).
 * - joint_limits "damper", influence 0.1 rad, stop 2.5 mrad: joints slow down over the last 0.1 rad
 *   instead of stopping within one solve. With the first-order hold it needs
 *   solve_rate >= v_max / (0.343 (influence - stop)): 200 Hz for the FR3, or an influence of about
 *   0.16 rad at 100 Hz.
 * - solve_rate 200 Hz: faster solves changed nothing; at 100 Hz the samples over 1000 Nm/s grew
 *   about 9x (2026-10-09_diffik_update/dq_ref_ablation).
 * - reference_velocity_cutoff 10 Hz: the reference velocity carries the motion's 5-40 Hz content
 *   into the law's feed-forward. Without feed-forward the arm lags twice as much; low-passing it at
 *   10 Hz cuts the torque-rate RMS by a third and the peak torque rate from 3.2k to 1.8k Nm/s for
 *   6% more tracking error. Scaling the feed-forward instead did worse at every level
 *   (2026-10-09_diffik_update/dq_ref_ablation).
 * - target_filter with the OSC's limits: without it a 72 Hz teleop stream reaches the controller as
 *   velocity steps (2026-10-09_ik_jsc).
 * - collision off unless asked for. When on, "damper" holds the safety distance in contact;
 *   "one_step" with the first-order hold can pass it by dt |phi_dot| / 2
 *   (2026-10-09_diffik_update/osqp_contact).
 * - The OSQP tolerances (1e-6) are DiffIk's defaults; see DiffIkConfig::solver. */
struct JointSpaceIkConfig {
  DiffIkConfig ik;
  /* Shapes every goal with a jerk-limited trajectory filter whose pose the IK tracks, with the
   * filter's twist as feed-forward; empty passes goals straight to the IK. */
  std::optional<PoseTrajectoryFilterConfig> targetFilter;
  /* Per IK task, the orientation in the model root of the frame along whose axes the target
   * filter's translation limits act (see PoseTrajectoryFilter::Create); empty uses the model root
   * for every task. Set from the binding, like the task frames. */
  std::vector<Eigen::Matrix3d> targetFilterFrames;
  /* First-order low-pass cutoff [Hz] on the IK's reference velocity before the joint-space law
   * feeds it forward; the reference acceleration becomes the filtered velocity's derivative. 0
   * disables it. */
  double referenceVelocityCutoff = 10.0;
  /* The posture pursued in the tasks' nullspace (with ik.posture's weight), per controlled joint;
   * empty pursues the configuration at reset. */
  Eigen::VectorXd postureTarget;
  /* [rad/s] With a posture target, the pursued target moves from the configuration at reset to it
   * at this peak joint speed (a quintic in time, all joints together); 0 pursues it at once. */
  double postureTargetSpeed = 0.0;
  /* [m] With a posture target, the move toward it starts only once a task goal is this far from
   * the task's pose at reset; until then the configuration at reset is pursued. 0 starts at reset.
   * A target far from what the arm can reach with its hand where it was activated drags the hand.
   */
  double postureEngageDistance = 0.0;
};

/* @brief One task per frame, each with the weights and gain of config.ik.tasks[0]. */
void BindIkTasks(JointSpaceIkConfig& config, std::vector<std::string> const& frames);

/* @brief The state an IkReferenceGenerator restarts in when it resets in mid-motion: the command
 * state's joint velocity and acceleration (empty: at rest; acceleration empty: zero), and each
 * task's target filter reference in the model root frame (empty: holding the frame's pose). */
struct ReferenceSeed {
  Eigen::VectorXd velocity;
  Eigen::VectorXd acceleration;
  std::vector<FrameReference> tasks;
};

/* @brief Turns task-frame pose goals into the streamed joint reference of a joint-space controller:
 * each goal goes through its target filter (when configured), DiffIk follows the filtered poses,
 * and the reference velocity is low-passed. Real-time safe and allocation-free after Create. */
class IkReferenceGenerator {
 public:
  /* @brief Returns null and sets error when the configuration does not fit the model. */
  [[nodiscard]] static std::unique_ptr<IkReferenceGenerator> Create(
      std::shared_ptr<RobotModel const> model,
      JointSpaceIkConfig const& config,
      std::string& error);
  ~IkReferenceGenerator();
  IkReferenceGenerator(IkReferenceGenerator const&) = delete;
  IkReferenceGenerator& operator=(IkReferenceGenerator const&) = delete;
  IkReferenceGenerator(IkReferenceGenerator&&) = delete;
  IkReferenceGenerator& operator=(IkReferenceGenerator&&) = delete;

  /* @brief Restarts at measured: q_d = q, every task holds its frame's current pose, the posture
   * target is Config().postureTarget (or q), and the next Update primes the velocity low-pass.
   * Returns InvalidState when measured does not fit. */
  [[nodiscard]] Status Reset(RobotState const& measured);
  /* @brief As Reset, in mid-motion from seed (jerk formulation only for a moving seed): the IK's
   * command state moves at seed.velocity and seed.acceleration, each target filter starts at
   * seed.tasks, and the velocity low-pass is primed at seed.velocity. Returns InvalidState when
   * seed has an acceleration without a velocity, or its task references are not one finite
   * reference per task. */
  [[nodiscard]] Status Reset(RobotState const& measured, ReferenceSeed const& seed);

  /* @brief Pose goal for task in the model root frame, at time (the filter plans from it). */
  [[nodiscard]] Status SetTaskGoal(int32_t task, pinocchio::SE3 const& pose, double time);
  /* @brief Every task's IK gain (DiffIk::SetGain). Real-time safe. */
  [[nodiscard]] Status SetGain(double gain);
  /* @brief The jerk IK's command state (DiffIk::RestartCommand); the target filters and posture
   * move continue. Real-time safe. */
  [[nodiscard]] Status RestartCommand(
      Eigen::VectorXd const& position,
      Eigen::VectorXd const& velocity,
      Eigen::VectorXd const& acceleration,
      Eigen::Array<bool, Eigen::Dynamic, 1> const& locked);
  /* @brief The posture the IK pursues in the tasks' nullspace from the next solve
   * (DiffIk::SetPostureTarget), until the next call or Reset. Real-time safe. */
  [[nodiscard]] Status SetPostureTarget(Eigen::VectorXd const& position);

  /* @brief The reference at measured.time. An IK solve failure is not returned: the reference then
   * holds q_d with zero velocity, which is safe to track, and IkStatus reports it. Returns
   * InvalidState only when measured does not fit or precedes the last update. */
  [[nodiscard]] Status Update(RobotState const& measured, JointReference& out);

  /* @brief Status of the last IK update; Ok when it solved. */
  [[nodiscard]] Status IkStatus() const;
  /* @brief The target filter's reference for task at the last Update, which DiffIk followed; null
   * without a target filter. */
  [[nodiscard]] FrameReference const* FilteredTaskReference(int32_t task) const;
  /* @brief The plan task's target filter follows; null without a target filter. */
  [[nodiscard]] PosePlanRecord const* TaskPlan(int32_t task) const;
  [[nodiscard]] DiffIk const& Ik() const;
  [[nodiscard]] JointSpaceIkConfig const& Config() const;

 private:
  struct Impl;
  explicit IkReferenceGenerator(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> _impl;
};

} // namespace superdex::control
