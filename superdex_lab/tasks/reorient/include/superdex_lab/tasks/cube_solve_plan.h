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

/// Registers `cube_solve_plan`, a command for scramble-solve on the 2x2 puzzle cube: a
/// cube_skill_goal in external mode with the optimal planner of cube_plan.h choosing its goals.
///
/// At each reset it scrambles the puzzle (the corner links turned about the cube's center to a
/// state `scramble_depth` half turns from solved, or a uniform state for -1, none for 0); then,
/// after every primitive ends (success, wrong move, timeout), it replans from the cube's state as
/// read then: a +90 deg turn about the vertical cube axis or a reorientation bringing another axis
/// vertical. A new goal is preceded by one decision of no goal, so a repeated move restarts. While
/// a layer is off the lattice (0.2 rad) between primitives it holds the last goal, and after more
/// than 1 s of that it reports `stuck`. With the goal's `recover` (turn recovery), it plans at once
/// from the corners' nearest lattice rotations when a primitive ends off the lattice and they form
/// a puzzle state it can solve from, holding (with the 1 s rule) only when they don't, and reports
/// `stuck` after three primitives in a row end off the lattice. The same decisions at the same
/// steps as the scramble-solve driver superdex_cube_solve (with --recover 1 for recover), which ran
/// this loop outside the env.
///
/// Params: exactly cube_skill_goal's, with `mode` `external` and `externalGoal`
/// "<instance>.plan_move"; name the command `goal`, and every `goal.*` output a cube_skill_goal
/// gives is the same. Globals it reads: `scramble_depth` (half turns, its integer part: a depth
/// curriculum, scramble_depth_curriculum, keeps its progress in the fraction; negative: a uniform
/// state; 0: none), `scramble_seed` (>= 0: the scramble is drawn as superdex_cube_solve draws it
/// from its --seed and the episode; negative: from the command's random stream) and
/// `scramble_random_share` (drawing from its stream, this share of the episodes takes a uniform
/// state whatever the depth).
///
/// Outputs besides cube_skill_goal's: `plan_move` (the goal's external input), `move` (the last
/// decided primitive's move, from the decision on, while plan_move still holds the gap), `skill`
/// (the skill to act: 0 reorientation, 1 +90 deg turn), `phase` (0 deciding, 1 the no-goal
/// decision, 2 the goal's first step, 3 running, 4 holding off the lattice), `left` (primitives to
/// solved at the last decision), `solved` and `stuck` (from the decision that found them to the
/// reset; `left` is 0 once solved), `stuck_reason` (1: held off the lattice for 1 s, 2: three
/// primitives in a row ended off it), `start_snapped` and `end_snapped` (whether the last
/// primitive started and ended on the lattice), `scramble` (the puzzle state index drawn), `depth`
/// (its half turns from solved), `fault` (1 at a wrong move, but for the goal's at the first step,
/// which flags the scramble: the goal's hold starts on the solved cube), `turn_axis` (the cube axis
/// of the turn primitive whose goal is set, else -1) and `curriculum_draw` (1 when the episode's
/// scramble came from scramble_depth, not the random share).
///
/// Also registers `cube_solve_plan_arms` (opt-in): the same command with planner v2 (cube_plan.h's
/// NextArmStep: superdex_cube_solve's --arm planner with --align turn) over the per-move turn arms
/// of global `plan_arms` (a bit mask, cube::plan::ArmsOfMask: 1 y+90, 2 y-90, 4 x+90, 8 x-90, 16
/// z+90, 32 z-90), read at the first reset; `skill` is then the arm's (cube::plan::ArmSkill: 1
/// y+90, 2 y-90, 3 x+90, 4 x-90, 5 z+90, 6 z-90) and 0 for a reorientation (a swap of the cube axes
/// along two base axes, or a re-seat).
void RegisterCubeSolvePlan(LabKinds& kinds);

} // namespace superdex::lab
