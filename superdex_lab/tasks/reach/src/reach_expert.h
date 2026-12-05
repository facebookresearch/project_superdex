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

#include <superdex_lab/scripted_policy.h>

#include <mochi_core/utils/error.h>

#include <memory>
#include <string>

namespace superdex::lab {

/// The scripted Reach policy: damped least squares on the TCP's position Jacobian, as joint
/// motions: steps (rad) for deltas measured at the decision, velocities (rad/s) for deltas measured
/// at every physics step.
struct ReachExpertConfig {
  /// The position command whose target ("<command>.target") the TCP goes to.
  std::string command = "goal";
  /// The joint controller the action drives (its measured joint deltas), whose "<controller>.tcp"
  /// the TCP is, and its joint motion per unit action.
  std::string controller = "arm";
  double actionScale = 0.05;
  /// The fraction of the TCP's error a motion corrects (per second for velocities), the
  /// least-squares damping (m), and the largest joint motion.
  double gain = 1.0;
  double damping = 0.05;
  double maxStep = 0.05;
};

/// A ReachExpert factory: binds to an env whose registry robot has a TCP and whose only action is
/// `controller`'s measured joint deltas, or, in a lab of several slots, to the slot's robot whose
/// name `controller` starts with ("left.arm"), writing that robot's slice of the action alone. The
/// Jacobian is the geometric one of the revolute and prismatic joints on the chain from the TCP's
/// link up to the base link, read from the live robot.
[[nodiscard]] std::shared_ptr<ScriptedPolicyFactory const> MakeReachExpert(
    ReachExpertConfig config);

/// The scripted pose-reaching policy, PolicyIK's tasks' reference: damped least squares on the
/// TCP's full (6-D) geometric Jacobian toward a pose command's target, as the joint targets of
/// joint deltas from the target. Each decision it moves the joint targets by dq = Jᵀ (J Jᵀ +
/// damping² I)⁻¹ (rate e), each joint's step clamped to maxStep, e the TCP's position error (m) and
/// rotation vector to the goal (rad), both in the base frame, and keeps each target within maxLead
/// of its measured joint; the action is the targets' move divided by the slice's scale and its
/// error gain (see ActionSpec::gainCommand). Each step starts from the slice's anchor
/// (TaskEnv::Anchor). By default that is the targets as last commanded, which then accumulate the
/// steps, as PolicyIK's reference does, so a residual error keeps moving them (integral action)
/// until a joint's friction yields, where targets reset to the measured joints would stall inside
/// its dead band; the lead bounds the wind-up while the arm lags a moving target.
struct PoseExpertConfig {
  std::string command = "goal";
  std::string controller = "arm";
  /// The fraction of the pose error a decision corrects, the least-squares damping, and the
  /// largest joint step (rad) per decision.
  double rate = 0.3;
  double damping = 0.01;
  double maxStep = 0.04;
  double maxLead = 0.05;
  /// An oracle's goal joints: a `.pose_pool` (relative to the policy file) whose last columns are
  /// the controller's joints at each episode's goal (row = episode, as eval tasks hold them). With
  /// it, the expert first moves the targets straight to those joints in joint space, maxStep per
  /// decision, then switches to the pose least squares once every joint is within `handover`
  /// (rad): a check that the goals are reachable from the starts with this drive, apart from the
  /// local method's limits.
  std::string jointGoals;
  double handover = 0.05;
};

/// A pose expert factory: binds to an env whose only action is `controller`'s joint deltas from
/// the target (the chain as MakeReachExpert's). `directory` is where a relative jointGoals path
/// starts; null with `error` set when that file does not load.
[[nodiscard]] std::shared_ptr<ScriptedPolicyFactory const>
MakePoseExpert(PoseExpertConfig config, std::string const& directory, mochi::Error& error);

} // namespace superdex::lab
