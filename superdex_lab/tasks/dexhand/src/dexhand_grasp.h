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

/// Registers the dexterous-hand family's grasp components (see ComponentKind). Positions are in the
/// env's base frame, which must be fixed in the world (a floating hand's mount, not its palm).
///
/// - `grasp_progress` {"object", "keypoints", "goal", "jointVelocities", and, required with no
///   default, "liftThreshold" m, "goalTolerance" m, "goalBonus", "goalProgressScale" and
///   "liftBonus" (mjlab_hand Grasp-Wuji: 0.05, 0.03, 10, 500, 10)}: mjlab_hand grasp's episodic
///   progress terms (`grasp/mdp/rewards.py`: EpisodicApproachReward, LiftReward,
///   GoalProgressReward, smoothness_reward). `object` is a task object; `keypoints` a feature of
///   keypoint positions (3 values each, e.g.
///   `end_effector.fingers.*.groups.distal.translation_from_base`); `goal` a feature of the goal
///   position (3 values, e.g. a `position_command`'s
///   `<command>.target.translation_from_base`); `jointVelocities` features of joint velocities (a
///   list). Reset takes each keypoint's distance to the object as its closest so far, the object's
///   height against the scene's gravity (`gravity_from_base`) as its start height, and the object's
///   distance to the goal as its closest so far. Sense, after the step's physics, outputs:
///   `approach`, the sum over keypoints of how much closer each came than its closest so far
///   (clamped to [0, 10] m), 0 once the object was lifted; `lifted`, 1 from the first step the
///   object stood more than liftThreshold above its start height to the episode's end, else 0;
///   `lift`, LiftReward (lift_scale 1): the object's height above its start clamped to
///   [0, liftThreshold] until it is lifted, liftBonus on the step it is first lifted, then 0;
///   `goal_progress`, goalProgressScale times how much closer the object came to the goal than its
///   closest so far, plus goalBonus while it lies within goalTolerance of it (a new goal restarts
///   the closest distance); `near_goal`, 1 within goalTolerance, else 0; `goal_distance` (m);
///   `lift_height`, the object's height above its start (m); `joint_velocity_l1`, the sum of the
///   joint speeds over the jointVelocities features.
///   Deviations from mjlab_hand: the closest distances and the start height are taken at reset,
///   where mjlab takes them in the first step's reward (after its physics).
void RegisterDexhandGraspKinds(LabKinds& kinds);

} // namespace superdex::lab
