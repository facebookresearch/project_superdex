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

/// Registers the in-hand rotation task's kinds (mjlab_hand's InHand-Rotation-<Hand>).
///
/// - `rotation_alignment` reward {"feature": an orientation error in rad, e.g. an
///   `orientation_goal`'s `<command>.error`, "rotEps"}: 1 / (|error| + rotEps), mjlab_hand's
///   `rotation_alignment_reward` (in_hand_rotation/mdp/rewards.py). An `orientation_goal`'s `error`
///   is written in its Update, after the step's terms, so this reads the previous step's error.
/// - `live_rotation_alignment` reward {"object", "command", "rotEps"}: the same, from the
///   angle between `<object>.rotation_from_base.quat` and the rotation of the command's `pose`
///   output, read when the terms run, after the step's physics, as mjlab_hand computes it. For
///   goals that hold still between Updates (an `orientation_goal` that does not switch).
/// - `live_reach_goal_bonus` reward {"object", "command", "tolerance"}: 1 when that live angle
///   is at most `tolerance`, else 0 (mjlab_hand's `reach_goal_bonus` over its bonus).
/// - `fixed_point` component {"point": [x, y, z] m in the base frame}: a pose output `point`
/// (identity
///   rotation) written at reset, for live pose features such as
///   `<object>.distance_from_<name>.point`: mjlab_hand rotation's drop check (`object_dropped`,
///   distance from the goal point). (A distance computed in the component's own Sense would read
///   the step's features one step late.)
/// `rotEps`, `tolerance` and `point` have no defaults: each lab sets them (mjlab_hand's are 0.1 and
/// 0.1).
void RegisterDexhandRotationKinds(LabKinds& kinds);

} // namespace superdex::lab
