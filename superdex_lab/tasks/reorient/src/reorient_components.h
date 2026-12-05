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

/// Registers the in-hand reorientation family's components (see ComponentKind), ported from
/// SuperDex Lab's Wuji palm-up reorientation. Poses, positions and vectors are in the env's base
/// frame; `object` names a task object, read through its features
/// (`<object>.translation_from_base`,
/// `<object>.rotation_from_base.quat`). Randomness is keyed by episode and step
/// (StepContext::Random).
///
/// - `orientation_goal` {"object", "threshold": 0.2 rad, "holdSteps": 5, "switchDelay": 20,
///   "updateInSense": false}: a uniform random goal orientation, the first drawn at reset:
///   wuji-mjlab's `InHandReorientCommand`. Each step's update scores the object against the goal
///   (see reorient::GoalTracker) and, when the window after a reached goal ends, draws the next
///   goal at once. By default Update does it, after the step's terms, records and Advance events,
///   so the terms and records read the state the previous step's update left and the observation
///   the new one. Outputs: `pose` (pose output: the object's position with the goal orientation),
///   `error` (rad, to the goal the update scored against, before any switch, as mjlab's command
///   metric before its update), `hold_progress` (hold count / holdSteps), `window_progress`
///   (window step / switchDelay), `reach_count`, and wuji-mjlab's command state:
///   `in_success_window`, `within_threshold` (0 or 1), `reward_hold_counter`, `goal_timer`.
///   With "updateInSense": true, Sense does each step's update instead, right after the physics
///   and before the terms, so the rewards, metrics and curricula read this step's update: the same
///   sequence one step earlier. On a switch step `pose` holds the new goal and `error` the old
///   one's. The update after a reset stays in Update. Records and terminations, which the env
///   reads before Sense, still see the previous step's outputs, and the update reads the object's
///   pose before the step's Advance events (an `interval_push`) move it.
/// - `in_grasp_orientation_goal` {"object", "threshold", "holdSteps", "switchDelay", "tcps": [2
///   pose names], "firstFromBase": [2 x (x, y, z, qx, qy, qz, qw)], "fingers": [2 joint
///   features], "holdBand": [0.39, 0.59] rad, "holdDistance": 0.03 m, "releaseAngle": 0.25 rad,
///   "releaseDistance": 0.06 m, "relativeGrasps": [[x, z], ...], "approachScale": 0.1 m,
///   "firstHolder": 1}: a handover goal for two grippers: the object's
///   orientation in a named holder's TCP frame, one of the 24 face-aligned orientations drawn
///   uniformly, the first at reset naming holder `firstHolder`, each later goal naming the other.
///   `firstFromBase[h]` is holder h's base in the env's base frame (a lab of several slots keeps
///   each robot's poses in its own base). A gripper holds the object when it lies within
///   holdDistance of its TCP with every finger angle (|joint|) in holdBand; it has let go when
///   every finger angle is under releaseAngle or the object lies beyond releaseDistance. The
///   tracker (reorient::GoalTracker) scores the error while the named holder holds and the other
///   has let go, else pi. Outputs: orientation_goal's (`pose` is the target rotation while the
///   named holder alone holds, else half a turn from the object's, so the reorientation terms
///   score the gated error), plus `display_pose` (the target at the named TCP), `gated_error`,
///   `holder` (one-hot), `pinch` (holds) and `touch` (has not let go), per holder,
///   `object_in_grasp` (per holder: the object's position and rotation rows 0-1 in its TCP frame,
///   9 values), `error_rotation` (rows 0-1 of the in-grasp error rotation), `nearest_distance`
///   (m, from the object to the nearer TCP), `named_distance` (m, to the named holder's TCP),
///   `alone` (1 while the named holder holds and the other has let go), `handover` (1 on the
///   first step of a goal that `alone` holds), `approach` (1 - tanh(named_distance /
///   approachScale) while not `alone`, else 0), `both_pinch` (1 while both grippers hold) and
///   `hover` (1 while `approach` > 0.5). With `relativeGrasps` (each the named holder's TCP
///   axes as signed axes of the current holder's TCP frame: [x, z], 1..3), a goal is one a single
///   pass reaches: R^T O, O the object's orientation in the current holder's grasp snapped to the
///   nearest face-aligned one; without, any of the 24. "updateInSense" (default false) as
///   orientation_goal's, except that a switch step scores the new goal again, so `error`,
///   `gated_error` and `pose` all hold the new goal.
/// - `interval_push` {"object", "intervalS": [0.6, 1.8], "startS": 3.0, "minSpeed": 0.05 m/s,
///   "maxSpeedIncrease": 0.10 m/s, "ramp": feature, "scale": feature}: an interval event: in
///   Advance (after the step's terms, also on the episode's last step), every
///   U(intervalS) seconds of the episode (the first interval drawn at reset), from startS on,
///   pushes the object: a velocity of a uniformly random direction and speed ramp * scale *
///   U(minSpeed, minSpeed + maxSpeedIncrease), so a zero curriculum pushes nothing. ramp and scale
///   are read at the push (each the first value of its feature, typically a global; 1 when absent).
///   Outputs: `direction` (3) and `velocity` (6: m/s, then three zeros, as wuji-mjlab's
///   `pert_velocity` twist): the last push's.
/// - `palm_tilt` {"pitch": [-0.4, 0.1] rad, "axis": [1, 0, 0], "gravity": 9.81 m/s², "scale":
///   feature, "object", "pivot": [x, y, z] m, "root": [x, y, z, w], "keepOnRestore",
///   "restoredBy"}: at reset, draws a pitch of the
///   hand about `axis` and applies it the other way to the world: gravity becomes R(axis, pitch)ᵀ
///   times the scene's own gravity direction, `gravity` times `scale` long (`scale`'s first value
///   at the reset, typically a curriculum's global; 1 when absent), and the object (with a pivot)
///   is placed at R(axis, pitch)ᵀ (p - pivot) + pivot, keeping its orientation. Outputs: `pitch`
///   (rad), `rotation` (rows 2 and 3 of R(root)·R(axis, pitch), 6 values: the tilted hand root's
///   orientation when `root` (identity by default) is the untilted one, as wuji-mjlab's
///   `palm_rot_6d`). With "keepOnRestore": true (default false), a reset that restored a frame
///   from a bank (StepContext::Restored) keeps that frame's tilt instead: the gravity becomes the
///   recorded one (StepContext::RestoredGravity; a restored episode recorded without it fails the
///   reset), the outputs are the pitch that turns the scene's own gravity direction into it, and
///   the object is not moved. The restoring event, "restoredBy" (default "demo_start"), must be
///   listed before palm_tilt: palm_tilt binds its `time` output.
/// - `object_support_fadeout` {"object", "steps": 10}: a reset event, a hand placing the object: a
///   force holding up the object's whole weight at the reset, a fraction 1 - k / steps of it after
///   the episode's k-th step, none from step `steps` on (StepContext::Support). Output: `fraction`.
/// - `pose_from_start` {"object"}: a reset event recording a pose's world pose at the reset (any
///   pose: the TCP, its target, a link); each step's Sense then writes its pose relative to that
///   start, before the terms read it, as an arm reorientation task observes its arm:
///   `translation` (the position minus the start's, in world axes), `rotation` (rows 2 and 3 of
///   Sᵀ R, S and R the start's and the current world rotations, row-major) and `angle` (Sᵀ R's
///   angle, rad, in [0, π]).
/// - `constraint_scale` {"object", "scale": feature}: a reset event setting the stiffness of each
///   constraint between two of the object's actors or links (a puzzle cube's detent springs) to
///   `scale`'s first value at the reset (typically a curriculum's global; positive) times its
///   stiffness when the env was built (StepContext::ScaleConstraints). Output: `scale`.
void RegisterReorientComponents(LabKinds& kinds);

} // namespace superdex::lab
