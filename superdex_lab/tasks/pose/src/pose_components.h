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

/// Registers the components of pose-reaching tasks (adapted from PolicyIK, Apache 2.0):
/// - `pose_command` {"frame", "goals" or "pool" (+ "poolFnv1a64"), "periodS" (default [4, 4]),
///   "strictM" (0.001), "strictDeg" (0.2), "coarseM" (0.01), "coarseDeg" (2), "windowS" (1),
///   "keypointSize" (0.30), "historyScale" (20), "firstColumn" (0), "order" ("random"),
///   "goalJointMargin", "goalJoints" (+ "goalJointsFnv1a64"), "goalBank" + "goalBanks", "rowKey"}:
///   commands a full pose for a frame such as the robot's TCP ("arm.tcp", any pose feature name),
///   drawn uniformly from a list of poses in the env's base frame: "goals", a list of
///   [x, y, z, qx, qy, qz, qw], or "pool", a 7-column `.pose_pool` file (see PosePool) relative to
///   the lab file, its pose in the 7 columns from "firstColumn" (with it, the pool may hold more
///   columns, as an eval's tasks do; without it, exactly 7). A new goal is drawn at reset and after
///   each period (s, drawn from periodS); goals after the first start wherever the last one left
///   the frame. With "order" "episode", goal k of episode e is row (e + k) mod rows instead of a
///   uniform draw: an eval's fixed tasks. With "rowKey" (see below), every goal of an episode is
///   its rowKey row's (row e mod rows in episode order): a goal drawn after a period keeps the
///   row's pose. With "goalJointMargin" (rad), only the goals whose
///   joints are all at least that far inside joint controller "arm"'s limits (the simulated
///   robot's) are drawn: "goalJoints" (+ "goalJointsFnv1a64") is a `.pose_pool` of each goal's
///   joints, row for row with the goals, from its first column, e.g. the configuration a goal pose
///   was built from. A goalJointMargin less than that
///   controller's action filter margin (a joint_qp filter's positionMargin; BindContext::
///   FilterMargins) refuses the lab, since its goals could lie where the filter keeps the joints
///   out. An eval's tasks drop the filter.
///   "goalBank" names a bank of "goalBanks", the robot's bank file (see GoalBank), which sets the
///   pool, its goal joints and margin in place of "goals", "pool", "goalJoints" and
///   "goalJointMargin" (with any of them, the lab is refused); superdex_eval then runs the bank's
///   eval tasks unless given --tasks.
///
///   It keeps PolicyIK's tolerance state: e_p, the frame's distance to the goal (m), e_R, the angle
///   between their rotations (rad), and rho = max(e_p / strictM, e_R / strictDeg), the error in
///   units of the strict tolerance, with b the best rho since the goal was set. Sense (after the
///   step's physics, before the terms) updates it; on the first Sense after a goal is set, b
///   restarts at rho and "new_goal" is 1, which zeroes the progress terms that step. Update draws
///   the next goal when the period is over and measures it at once, so the observation never sees
///   the previous goal's state (unlike PolicyIK's one-step-stale error history).
///
///   Outputs: "target" (pose); "error" (e_p) and "rotation_error" (e_R); "rho", "rho_before"
///   (rho at the previous Sense of this goal), "best", "best_before" (b before this Sense) and
///   "new_goal"; over the current goal's last windowS of steps, "window_error" and
///   "window_rotation_error" (mean e_p, e_R), "strict_success" and "coarse_success" (a full window
///   whose means are within the strict or coarse tolerances), "entered" (rho <= 1 at a step since
///   the goal was set) and "contained" (a full window with rho <= 1 at every step). PolicyIK's
///   observations of the goal: "keypoint_offsets" (9: for i = 1..3, (p* + R* k_i) − (p + R k_i)
///   in base axes, k_i = keypointSize e_i), "position_error_in_frame" (Rᵀ (p* − p)),
///   "rotation_error_in_frame" (the rotation vector of Rᵀ R*, shortest path) and "error_history"
///   ([b_before, rho − b_before] / historyScale, clipped to [0, 1]); a lab file zooms the frame
///   errors with an observation's clip and scale.
/// - `joint_pool_reset` (reset event) {"joints", "pool" (+ "poolFnv1a64"), "firstColumn" (0),
///   "order" ("random"), "rowKey"}: starts each episode at a row drawn uniformly from "pool" (with
///   "order" "episode", row e mod rows of episode e; with "rowKey", see below, its rowKey row), a
///   `.pose_pool` whose columns from "firstColumn" hold one value per joint of joint controller
///   "joints" (such as "arm"), relative to the lab file: the joints at rest there, and their
///   controller's input the row, so that the episode starts holding it. Events reset before
///   commands, so a pose_command measures its first goal from the row.
/// - `pose_pool_objects` (reset event) {"pool" (+ "poolFnv1a64"), "firstColumn" (0), "order"
///   ("random"), "rowKey", "objects", "park"}: places task objects at each reset from a row of
///   "pool" drawn as joint_pool_reset draws one: object i of "objects" (task object names, at least
///   one) reads the 4 columns from firstColumn + 4 i, (x, y, z, active), a point in the env's base
///   frame (with "firstColumn" the pool may hold more columns; without it, exactly 4 per object).
///   An object whose active is above 0.5 is placed there, else at "park" (required, a finite
///   [x, y, z] in the base frame, such as a point out of the robot's way), as StepContext::Place
///   places it: at rest, its frame at the point with the base frame's rotation. A static object
///   (its prefab's actor static) is placed too, and stays put: a lab's fixed obstacles. With
///   "activeLimitGlobal", a lab global's name (a curriculum's, such as a reward_curriculum's), each
///   reset places only the first k of the row's active objects, in the order of "objects", k the
///   global's value then rounded down, and parks the others as inactive ones are: a k of 0 parks
///   them all, and a k of at least the row's active objects places them all, as without the key. A
///   value below 0 or not finite fails the reset.
/// - `pose_pool_path` {"joints", "paths" (+ "pathsFnv1a64"), "order" ("random"), "rowKey"}: how
///   far joint controller "joints" (such as "arm") has come along a row's joint-space path, such as
///   a planner's collision-free path from the row's start to its goal. "paths" is a JSON-lines file
///   relative to the lab file, line i {"row": i, "path": [[joint values], ...], ...} (other keys
///   ignored), each path at least 2 waypoints of one value per joint. Each reset draws a row as
///   joint_pool_reset draws one (with "rowKey", see below, its rowKey row: the file must have as
///   many rows as the others' pools). Outputs, at the reset and after each step's physics (Sense),
///   from the measured joints q (the "<joints>.joints" feature) and the row's polyline, lengths
///   Euclidean in joint space (rad): "progress", the arc length along the polyline to its point
///   nearest q (the first, should several be nearest); "remaining", the polyline's length after
///   that point plus q's distance to it (0 only at the last waypoint); "progress_delta", the
///   decision's decrease of remaining, 0 at the first decision after a reset. Since remaining is a
///   function of q alone, progress_delta is potential-based: its sum over decisions is the
///   decrease of remaining between their ends, whatever the joints did between (leaving the path
///   and coming back, or the nearest point jumping between two parts of the path, pays nothing in
///   the end).
/// - `pose_trajectory` {"frame", "samples" (+ "samplesFnv1a64"), "segments" (+ "segmentsFnv1a64"),
///   "order" ("random"), "joints", "rewardRotationM" (0), "causal" (false)}: streams a recorded
///   TCP pose trajectory for a frame such as "tcp", one segment per episode
///   then held at its last pose for 0.5 s. "samples" is an 18-column `.pose_pool` of the
///   segments' samples, one row every 0.01 s (100 Hz): [t, the recorded target (x,
///   y, z, qx, qy, qz, qw), the target through the robot's target filter (the same 7), singular
///   (0/1), σ_pos, σ_w6], or 25 columns with a posture target (7 joints) last; "segments" an
///   18-column `.pose_pool` with a row per segment: [first sample row, sample count, q0 (7), qd0
///   (7), crosses a singularity (0/1), the segment's index], or 44 with a mid-motion start last:
///   [qdd0 (7), the target filter's pose (7), twist (6) and acceleration (6), base frame], output
///   as "reset_seed" (which a diff_ik filter's seedCommand restarts from). Each reset draws a
///   segment row uniformly (with "order" "episode", row e mod rows of episode e) and, with "joints"
///   (a 7-joint group, a diff_ik arm's too), puts the joints at q0 moving at qd0. Times between
///   samples interpolate (the position linearly, the rotation by normalized lerp). Outputs, at the
///   control step's time t: "stream" ([0.01, then the recorded target at t, t + 0.01, ... to the
///   next decision], which an action slice's "stream" streams into a diff_ik arm); with a posture
///   target, "posture_stream" (the same for it, which a posture slice with this command as its
///   "stream" offsets); "target" and "raw_target" (poses: the filtered and the recorded target);
///   "tracking" (target − frame: the position along the target's direction of motion, its last
///   above 2 cm/s, and two lateral axes, then the rotation vector in the frame's axes),
///   "tracking_history" (the same 6 at 1, 2, 4, 8, 16 and 32 decisions ago, the episode's first
///   before then), "error", "lateral_error" and "rotation_error" (their norms), "tracking_reward"
///   (1 − tanh(√(e_along² + 2 e_lateral² + (rewardRotationM θ)²) / 0.02 m), θ the rotation error:
///   about 1 on the target, lateral error twice); "preview" (0.1, 0.2, 0.4, 0.6, 0.8 and 1 s ahead,
///   the filtered target then relative to the frame now, in its axes: position, rotation vector);
///   "twist" and "target_accel" (the filtered target's linear and angular velocity and
///   acceleration, base axes); "command_twist" (the recorded target's twist, base axes, by backward
///   differences over its last 2 and last 4 samples, read at or before t in either mode); "command"
///   and "command_history" (the recorded target now and 0.02, 0.04, 0.08, 0.16, 0.32 and 0.64 s
///   ago, relative to the frame now, in its axes); with "causal" every output a policy observes
///   reads only samples at or before t: the latest sample held in place of interpolation, backward
///   differences for twist and target_accel, and "preview" zero; "singular" (the sample's flag),
///   "segment_singular", "segment", "time" (t) and "done" (1 once t is past the segment and its
///   hold).
///
/// A "rowKey" (a non-empty name) shares the row of joint_pool_reset, pose_command,
/// pose_pool_objects and pose_pool_path: every component of the env naming it draws from one random
/// stream keyed by the name alone (BindContext::SharedRandom), and so reads the same row of its
/// pool each episode, e.g. the start, the goal and the obstacles of one combined pool's row from
/// their firstColumns.
/// The components of a rowKey must draw alike, from pools of as many rows and in one order (a
/// pose_command counts its goals after goalJointMargin), or the lab is refused. Without a rowKey,
/// each component draws its own row.
void RegisterPoseComponents(LabKinds& kinds);

} // namespace superdex::lab
