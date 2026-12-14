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

/// Registers the DexPBT tabletop kinds of the dexterous-hand family: mjlab_hand's
/// `DexPBTTaskCommand` (tasks_common/tracker.py) and the terms and curriculum around it, which its
/// Regrasp and Object-Reorientation tasks share. Positions are in the env's base frame; "up" is
/// against the scene's gravity (`gravity_from_base`).
///
/// - `dexpbt_goal` (command) {"object", "objectSize" [3] m, "keypoints" [[x, y, z], ...] ([[0, 0,
///   0]]: the center; the corners [[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]] for
///   reorientation), "keypointScale", "tips" [fingertip translation features], "handDistance"
///   (signed surface distances of the hand's links to the object, e.g.
///   `links:<glob>.surface_distance_to_<entity>`: any value at most contactDistance is hand-object
///   contact), "tipDistances" [one such feature per fingertip], "contactDistance" (m), "thumb" (the
///   thumb's index in tipDistances), "tableTop" (m, the table top's height along up), "dropBelow"
///   (m: the `dropped` output is 1 while the object's center is this far below tableTop), "goalBox"
///   [[lo, hi] x 3] m, "goalOrientation", "posTolerance" (m), "angTolerance" (rad),
///   "angTolExponent", "toleranceScale" (a global scaling both tolerances, the angle's to the power
///   angTolExponent; none: 1), "holdS", "liftClearance" (m), "liftShapingMax" (m), "tipProgressMax"
///   (m), "keypointProgressMax" (m), "liftRequiresGrasp", "holdRequiresGrasp". Every key named so
///   far but tipDistances and toleranceScale is required (a lab that omits one is refused, naming
///   the first missing key in this order, with object, tips and handDistance last); mjlab_hand's
///   tracker values are keypointScale 1.5, posTolerance 0.03, angTolerance 0.2, angTolExponent 1,
///   holdS 0.5, liftClearance 0.05, liftShapingMax 0.5, tipProgressMax 10, keypointProgressMax 100,
///   both grasp gates false (contactDistance 0.002 and dropBelow 0.1 are this port's). Optional:
///   "replacePoseClass" (none: only the goal is redrawn on success, as
///   Object-Reorientation; else the object is also placed from this pose class, as Regrasp), "palm"
///   (a palm translation feature, for the palm-relative outputs), "goalFrom" (a pose feature of a
///   component listed before this one, read as the goal at every step instead of drawing goals from
///   goalBox, e.g. a throw's bucket target), "successFrom" (a one-wide feature of a component
///   listed before this one: the goal is reached on a step where it is at least 0.5, in place of
///   the hold rule, e.g. a throw's landing)}.
///
///   State per episode, as DexPBTTaskCommand.update after each step's physics (Sense): the
///   fingertips' and the keypoints' best distances so far (-1 until the first step after a reset or
///   a new goal), the sticky `lifted` flag (the object's lowest point more than liftClearance above
///   the table top, with the thumb and another fingertip on it under liftRequiresGrasp), the
///   consecutive hold (within both tolerances, lifted, and the hand touching the object, with the
///   thumb grasp under holdRequiresGrasp) and the per-goal time. A goal is reached when the hold
///   lasts holdS. Its compute (Update) then counts the success, draws the next goal and clears the
///   goal's state (the keypoints' best distance, the hold, the goal time); with replacePoseClass it
///   also places the object again and clears `lifted` and the fingertips' best distances.
///
///   Outputs (one value unless noted): the per-step reward values `tip_progress` (sum over tips of
///   clip(best - distance, 0, tipProgressMax), while not lifted before this step), `lift_shaping`
///   (clip(clearance, 0, liftShapingMax) while not lifted before this step, and grasped under
///   liftRequiresGrasp), `grasp` (thumb and another fingertip on the object while not lifted before
///   this step), `lift_bonus` (1 on the step lifted turns on), `keypoint_progress` (clip(best -
///   distance, 0, keypointProgressMax) of the keypoints' largest distance to the goal's, while
///   lifted), `near_goal` (1 while holding), `success` (1 on the step the goal is reached); the
///   state `lifted`, `successes` (this episode's, the step's success included), `pos_error` (m),
///   `ang_error` (rad), `keypoint_distance` (m), `clearance` (m), `hold_time` (s), `goal_time` (s
///   since the goal was drawn), `tip_max_distance` (m, the farthest fingertip from the object),
///   `contact` (1 while the hand touches the object), `dropped` (1 while the object's center
///   lies more than "dropBelow" (0.1 m) below the table top: mjlab_hand's object_dropped),
///   `tolerance_scale`; the observations `keypoints` (3 per keypoint), `keypoints_from_goal` (3 per
///   keypoint: the object's less the goal's), `rotation_from_goal` (4, the object's rotation times
///   the goal's inverse, x, y, z, w), `progress` (the keypoints' best distance, each fingertip's,
///   lifted, log(goal steps / 10 + 1), log(successes + 1)); with "palm", `keypoints_from_palm` and
///   `tips_from_palm` (3 per point, base axes); and the pose output `goal`.
///
///   Deviations from mjlab_hand: contact is geometric (a surface within contactDistance), since
///   commands cannot read contact features, where mjlab reads its contact sensors; the success of
///   the step a goal is reached is counted in that step's `successes` (mjlab counts it in the
///   command's compute, so its max_successes termination sees it one step later); the dexpbt
///   lift-shaping mode (centre height above a reference) and the throw and dual-hand stages are not
///   ported.
///
/// - `dexpbt_tolerance_curriculum` (curriculum) {"successes" (the command's `successes` output),
///   "minMeanSuccesses", "intervalSteps", "shrink", "min"; all required, mjlab_hand's values are 3,
///   3000, 0.9 and 1}: mjlab_hand's tolerance_curriculum. A window that crosses a multiple of
///   intervalSteps decisions per env on the common clock, and whose ended episodes average at least
///   minMeanSuccesses successes, multiplies the global it sets by shrink, down to min. Deviations:
///   mjlab checks at every step once intervalSteps have passed since the scale last changed,
///   averaging each env's last finished episode; this checks once per interval (the runtime binds a
///   fresh curriculum for each window, so it keeps no state), averaging the episodes that ended in
///   that window.
///
/// - Core's `feature_l1` (reward or metric) {"feature", "first" 0, "count" (default: the rest)}:
///   the sum of absolute values of a feature slice. The family keeps a compatibility registration
///   for callers that have not registered the core.
void RegisterDexpbtKinds(LabKinds& kinds);

} // namespace superdex::lab
