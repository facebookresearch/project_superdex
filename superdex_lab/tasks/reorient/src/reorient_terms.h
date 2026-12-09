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

/// Registers the in-hand reorientation family's reward, metric and curriculum terms (see Term,
/// Curriculum): wuji-mjlab's (`tasks/reorient/mdp/{rewards,cage,metrics,curriculums}.py`),
/// one kind per function, named as the function in snake case. Params name
/// the features a term reads: `object` a task object (`<object>.translation_from_base`, ...),
/// `command` an `orientation_goal` component, `joints` a joint group, `links` a link glob (or, for
/// `cage_escape_penalty`, a link set's feature such as `end_effector.groups.cage`).
/// Positions and velocities are in the env's base frame, which the cage and the palm height take
/// as the palm's. Defaults are wuji-mjlab's unless noted.
///
/// Rewards and metrics:
/// - `orientation_alignment` {"object", "command", "bound": 0.2, "margin": 3.14159}: 1 within
///   `bound` rad of the goal, falling linearly to 0 over `margin` beyond (mjlab's
///   quat_error_magnitude to `<command>.pose`).
/// - `hand_pose_penalty` {"joints"}: Σ (q − q_initial)².
/// - `action_rate_combined` {}: |a − a₁|² + |a − 2a₁ + a₂|² over the policy's action and the two
///   before it in the episode (zero before its start). State: [a₁, a₂], each the action's width.
/// - `action_high_freq_penalty` {"joints"}: |c − 2c₁ + c₂|² of the joint targets once two are
///   kept, else 0. State: [c₁, c₂, count], c the joints' width.
/// - `torque_penalty` {"joints"}: Σ effort² (mjlab 1.6.0 has no effort limits to divide by).
/// - Core's `squared_norm` {"feature", "first": 0, "count": the rest}: Σ v² over a feature slice.
///   The family keeps a compatibility registration for callers that have not registered the core.
/// - `tip_slide_penalty` {"tips": link glob, "object", "contacts": [one feature per tip],
///   "contactThreshold": 0}: Σ over tips in contact of |v_tip − v_object|.
/// - `cage_escape_penalty` {"object", "links", "upAxis", "margin": 0.01, "upMargin": 0.03,
///   "maxOutsideSteps": 10, "dropScale": 4, "counterDecayRate": 0.5, "maxCount": 15}: keeps
///   wuji-mjlab's leaky counter of steps outside the box around the links; while outside,
///   counter / maxOutsideSteps × dropScale. State: [counter], which terminations, metrics and
///   observations read as `<term>.state`.
/// - `finger_self_collision_penalty` {"contacts": [features]}: the sum of the contact counts.
/// - `hold_escalation` {"command"}: in_success_window × within_threshold × reward_hold_counter.
/// - `palm_detach_reward`, `palm_detach_frequency` {"palm", "distal"}: 1 when the distal feature
///   touches and the palm feature does not.
/// - `curriculum_progress` {"command"}: the goals reached so far.
/// - `cage_escape_frequency` {"counter"}: 1 while the cage counter feature is above 0.
/// - `action_delta_rms` {}: RMS of a − a₁ (`action`, `action.previous`).
/// - `cube_survival_steps` {}: the episode's decisions.
/// - `finger_collision_frequency` {"contacts"}: 1 when any contact count is above 0.
/// - `fingertip_contact_count` {"contacts"}: how many of the features are above 0.
/// - `joint_vel_rms` {"joints"}: RMS of the joint velocities.
/// - `success_interval` {"command"}: steps since the goal was drawn.
/// - `cube_height_above_palm` {"object", "upAxis"}: the object's position along the palm normal.
///
/// Curricula (pooled over every env between windows, see Curriculum):
/// - `adaptive_episode_curriculum` {"targetSteps": 800, "incRate": 0.1, "decRate": 0.2,
///   "minScale": 0.05, "dropGamma": 1, "floorSteps": [start, end]}: an episode of at least
///   targetSteps decisions adds incRate; one terminated earlier (not at its time limit) subtracts
///   decRate (1 − steps / targetSteps)^γ; each step's sum over envs divided by the env count,
///   within [minScale, 1]. With floorSteps, the lower bound also rises from 0 to 1 as the common
///   step counter goes from start to end (the palm-down gravity curriculum's floor).
/// - `reorient_success_curriculum` {"command", "countThreshold": 3, "deltaPerLoop": 0.01}: ±
///   deltaPerLoop as the episode reached countThreshold goals or not, over the env count, within
///   [0, 1].
/// - `linear_progress` {"warmupSteps", "rampupSteps"}: wuji-mjlab's push time ramp on the common
///   step clock (decisions per env over all ranks): 0 until warmupSteps, rising linearly to 1 at
///   rampupSteps, so a resumed or shorter run ramps at the same steps. wuji-mjlab gives them as
///   fractions of the planned run.
void RegisterReorientTerms(LabKinds& kinds);

} // namespace superdex::lab
