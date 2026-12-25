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

/// Registers the 2x2 puzzle cube chain env's kinds besides cube_solve_plan:
///
/// - `seated_orientation_goal` (command) {"object", "threshold": 0.2 rad, "holdSteps": 5,
///   "switchDelay": 20, "seatedBy" (a feature; its first value is the cube's lattice error, e.g. a
///   cube_skill_goal's `lattice_error`, from a command listed before), "seatedTol": 0.2 rad}:
///   orientation_goal (the same goals, draws and outputs) whose goal counts as held only while the
///   cube is also seated on its lattice (seatedBy below seatedTol), as the solve env's
///   reorientation goals count as reached. The `error` output stays the orientation error.
/// - `layer_settle` (reward) {"twist" (a feature of 3 values: each half's twist off the lattice
///   about each cube axis, a cube_skill_goal's `twist`), "turnAxis" (optional feature: the cube
///   axis a turn goal is turning, negative for none)}: the sum of |twist| over the halves, without
///   the one being turned. Weight -10 charges a 0.1 rad twist held for 1 s with 1.
/// - `plan_progress` (reward) {"left" (a feature: primitives to solved, a cube_solve_plan's
///   `left`)}: 1 at each step the count reaches a new low for the episode (the first step only
///   records it), so a goal reached that brings the cube no nearer solved, or undoes a wrong move,
///   pays nothing. Weight 200 pays 10 per primitive.
/// - `scramble_depth_curriculum` (curriculum; its global is cube_solve_plan's `scramble_depth`)
///   {"depths": [1, 2, 3, 5, 8], "bars" (one solve rate per depth), "deadlineSteps" (one common
///   step per depth, the decisions per env so far), "window": 1000 episodes, "drawn":
///   "goal.curriculum_draw", "solved": "goal.solved"}: the scramble depth steps through `depths`,
///   then uniform (-1). After each window it updates the solve rate of the episodes drawn at the
///   current depth (an exponential average over about `window` of them) and moves to the next depth
///   once that rate reaches the depth's bar, or once the common step reaches its deadline. The
///   rate rides in the global's fraction (below 0.25), which cube_solve_plan drops, so a resumed
///   run keeps it. The global's default is the first depth.
/// - `cube_skill_teacher` (scripted policy, the chain env's DAgger teacher) {"reorient", "turn"
/// (two
///   experts' .superdex_policy files, relative to the policy file) or "experts" (one per skill, ""
///   for a skill that no step uses), "skill": "goal.skill"}: acts with the expert for the planner's
///   skill; with two, the reorientation expert acts for skill 0, else the turn expert. An input
///   that the env's observation lacks comes from its critic.
void RegisterCubeChainKinds(LabKinds& kinds);

} // namespace superdex::lab
