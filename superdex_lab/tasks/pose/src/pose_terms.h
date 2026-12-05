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

namespace superdex::lab {

class LabKinds;

/// Registers PolicyIK's reward terms (`simulation/policyik_sim/tasks/mdp.py`; adapted, Apache 2.0),
/// on a `pose_command` (`command`) and its tolerance state: rho, the error in units of the strict
/// tolerance, and b, the best rho since the goal was set (see RegisterPoseComponents). The progress
/// terms
/// are 0 on a goal's first step (`new_goal`), as PolicyIK's are on its `reset` flag.
/// - `pose_keypoint_reward` {"command", "frame", "std", "size": 0.45, "centred": true}:
///   1 − tanh(ε / std), ε the mean over i = 1..3 of |(p + R k_i) − (p* + R* k_i)|, p, R the frame's
///   pose and p*, R* the goal's, k_i = size e_i, or with centred size (e_i − (1, 1, 1) / 3)
///   (PolicyIK's zero_sum keypoints).
/// - `tolerance_backslide` {"command", "cap": 3}: −min(cap, max(rho − b_before, 0)).
/// - `tolerance_potential` {"command", "gamma", "cap": 50}: γ Φ(rho) − Φ(rho_before), Φ(x) =
///   −min(cap, x): potential-based shaping, gamma the learner's discount.
/// - `tolerance_dwell` {"command", "rhoMax": 1}: 1 while rho <= rhoMax.
/// - `tolerance_improvement` {"command", "beta": 0.5}: max(U(rho) − U(b_before), 0), U(x) =
///   (1 + tanh((1 − x) / beta)) / 2: pays only for a new best error.
/// - `joint_margin` {"joints", "command", "epsilon": 0.05, "rhoGate": 10}: clip(1 − min_j m_j /
///   epsilon, 0, 1) while rho > rhoGate, else 0; m_j = min(q − lo, hi − q) / (hi − lo) over the
///   joint group's limits (its soft limits with the robot's softLimitFactor).
/// - `norm_hinge` {"feature", "first" (0), "count" (the rest), "deadband" (0), "reduce"
///   ("squared"), "gate", "gateFirst" (0), "gateCount" (the rest), "gateBelow"}: max(0, n −
///   deadband)², or with "reduce" "indicator" 1 while n > deadband, or with "norm" max(0, n −
///   deadband), n the norm of the feature's values first .. first + count − 1 (say, a posture
///   offset or a null-space speed). With a "gate" feature the term is 0 unless the norm of its
///   values gateFirst .. gateFirst + gateCount − 1 is below "gateBelow" (e.g. the null-space speed
///   only while the recorded target is still).
///
/// `tolerance_backslide`, `tolerance_dwell` and `tolerance_improvement` also take
/// "toleranceScale", a global's name: with it they read rho and b in units of the scaled
/// tolerance, divided by the global's value (at least 1), as a `tolerance_curriculum` sets it. The
/// potential, the joint margin, the command's own outputs and its success metrics keep the true
/// tolerance.
///
/// Curriculum `tolerance_curriculum` {"command", "toleranceScale", "threshold": 0.5, "shrink": 0.7,
/// "min": 1}, whose curriculum `global` is the scale global "toleranceScale" names (its start is
/// that global's default): an ended episode entered when the best rho of its last goal is within
/// the scale s; after each window in which at least `threshold` of the ended episodes entered, s
/// becomes max(min, s × shrink). It never grows back.
void RegisterPoseTerms(LabKinds& kinds);

} // namespace superdex::lab
