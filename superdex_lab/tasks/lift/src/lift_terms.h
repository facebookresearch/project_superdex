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

/// Registers the lift family's reward, metric and curriculum terms (see Term, Curriculum):
/// mjlab 1.6.0's
/// (`tasks/manipulation/mdp/rewards.py`, `envs/mdp/{rewards,curriculums}.py` and the metrics of
/// `LiftingCommand`), one kind per function, named as the function. Params name the features a term
/// reads: `object` a task object, `command` a `position_command` component, `site` a frame of the
/// robot, `joints` a joint group (the bot's name for all of its joints). Distances are frame-free.
///
/// Rewards and metrics:
/// - `staged_position_reward` {"object", "command", "site", "reachingStd", "bringingStd"}:
///   r (1 + b), r = exp(−|object − site|² / reachingStd²), b = exp(−|target − object|² /
///   bringingStd²).
/// - `bring_object_reward` {"object", "command", "std", "kernel": "gaussian"}: exp(−|target −
///   object|² / std²) (mjlab's lift), or with "kernel" "tanh", 1 − tanh(|target − object| / std)
///   (mjlab_manipulation's reach).
/// - mjlab_manipulation's lift (`tasks/lift/env_cfgs.py`), with `site` the end-effector frame and
///   `contact` a feature of the object's contact force from what it rests on (e.g.
///   `cube.contact_force.scene/table/table`); lifted = the contact is 0 and |object − site| <
///   graspM (default 0.06), and with "minHeightM" the object's height in the task root's frame (as
///   `object_height` reads it without an offset) is at least minHeightM (unset: no height check):
///   - `object_ee_distance` {"object", "site", "std", "clamp": 1}: min(1 − tanh(|object − site| /
///     std), clamp).
///   - `object_is_lifted` {"object", "site", "contact", "graspM", "minHeightM"}: lifted.
///   - `object_goal_distance` {"object", "command", "site", "contact", "graspM", "minHeightM",
///     "std"}: lifted × (1 − tanh(|target − object| / std)).
/// - `action_rate_l2` {}: |a − a₁|² of the policy's raw actions (`action`, `action.previous`).
/// - `joint_pos_limits` {"joints"}: the summed distance of the joints outside their soft limits
///   (the robot's softLimitFactor).
/// - `joint_velocity_hinge_penalty` {"joints", "maxVel"}: Σ max(|v| − maxVel, 0)².
/// - `object_height` {"object", "offset": 0}: the object's height in the task root's frame (the
///   world), minus offset (e.g. a cube's half size, for the height of its bottom).
/// - `at_goal` {"command" or "commands", "threshold": 0.05}: 1 while the command's error is below
///   threshold; with a list of commands, while every one's is (both arms at their goals).
/// - `object_target_distance` {"command", "object"}: the object's distance to the position
/// command's
///   target (m), e.g. a robot's `arm.registry_tcp` where the command's error reads a pose
///   controller's measured tool.
/// - `object_at_target` {"command", "object", "threshold": 0.05}: 1 while that distance is below
///   the threshold (m), else 0.
///
/// Curricula:
/// - `reward_curriculum` {"stages": [{"step", "weight"}, ...]}: a reward weight, the value of the
///   global the curriculum sets (a reward's `weightGlobal`): that of the last stage whose step the
///   common step counter reached, else the value unchanged; stages in nondecreasing step order.
void RegisterLiftTerms(LabKinds& kinds);

} // namespace superdex::lab
