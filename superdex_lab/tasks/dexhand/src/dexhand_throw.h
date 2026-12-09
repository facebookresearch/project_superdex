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

/// Registers the dexterous-hand family's throw components (see ComponentKind). Positions are in the
/// env's base frame, which must be fixed in the world, with up against the scene's gravity along
/// base z.
///
/// - `throw_stages` (command) {"object", "objectSize" [3] m, "bucket" (a static task object whose
///   origin is its bottom centre), "bucketBox" [[lo, hi] x 3] m, "goalHeight" 0.05 m,
///   "handDistance", "tipDistances" [...], "thumb" 0, "contactDistance" 0.002 m, "tableTop" m,
///   "tableBox" [[lo, hi] x 2] m (the table top's x and y extent), "liftClearance" 0.05 m,
///   "bucketFloorTop" 0.010 m, "bucketFloorRadius" 0.070 m, "bucketRimRadius" 0.103 m,
///   "bucketHeight" 0.198 m, "bucketMargin" 0.005 m, "dropBelow" 0.1 m, and, required with no
///   default, "liftRequiresGrasp", "graspMinTips", "releaseDebounceS" s, "minFlightS" s,
///   "minFlightM" m, "settleSpeed" m/s and "landedHoldS" s (mjlab_hand: true, 2, 0.06, 0.12, 0.15,
///   0.3, 0.1)}: mjlab_hand's throw stages (`tasks_common/tracker.py`
///   DexPBTTaskCommand._update_throw and _sample_goal, `tasks_common/mdp.py` throw_failed,
///   object_dropped, throw_stage). List it before the `dexpbt_goal` command that takes its `goal`
///   (goalFrom) and `landed` (successFrom).
///
///   Reset, and Update after a step that landed the object, draw the bucket's position uniformly
///   from bucketBox and place the bucket there; the goal is goalHeight above it. Contact is
///   geometric, as `dexpbt_goal`'s: the hand touches the object when any value of handDistance (the
///   hand's links' signed surface distances to the object) is at most contactDistance, a fingertip
///   when its tipDistances feature is; the object is on the table when its lowest point (its box of
///   objectSize, posed) is within contactDistance of tableTop inside tableBox. Sense, after the
///   step's physics, tracks: `grasped` (sticky: the thumb and graspMinTips - 1 other tips touch the
///   object off the table); `lifted` (sticky: the lowest point more than liftClearance above the
///   table, while grasped now under liftRequiresGrasp); `released` (once grasped and lifted, the
///   hand off the object for releaseDebounceS; touching it again cancels it); `flight_time` (s in
///   the air since the release, outside the bucket and off the table); `in_bucket` (the object's
///   centre inside the bucket's flared inner cone, less bucketMargin); `landed` (in the bucket
///   after a valid flight, at least minFlightS and minFlightM across from the release point, the
///   hand off it and its speed at most settleSpeed, for landedHoldS in a row, mjlab_hand's
///   hold_time_s: the step's success); `throw_failed` (released,
///   and on the table or below min(bucket - 0.02, tableTop - 0.1) or z 0.05 outside the bucket);
///   `dropped` (not released and below tableTop - dropBelow). Outputs those (1 or 0, flight_time
///   in s), `bucket` (its position, 3), `stage` (grasped, released, in_bucket, flight_time, bucket:
///   7, mjlab_hand's throw_stage observation) and the pose output `goal` (identity rotation).
///
///   Deviations from mjlab_hand: contact is geometric, where mjlab reads its contact sensors; the
///   stages clear on the landing step's Update (mjlab clears them when its tracker re-places the
///   object, which `dexpbt_goal` does here right after).
void RegisterDexhandThrowKinds(LabKinds& kinds);

} // namespace superdex::lab
