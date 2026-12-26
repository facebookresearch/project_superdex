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

/// Registers `cube_solve_plan` and `cube_solve_plan_arms`, commands that scramble the 2x2 puzzle
/// cube and have a planner (cube_planner.h) choose a cube_skill_goal's goals until it's solved.
///
/// At each reset the command scrambles the cube, by turning the corner links about the cube's
/// center. Then it plans one step at a time, a turn or a reorientation, each from the cube as the
/// last one left it, whatever its outcome. One decision without a goal comes before each step, so a
/// repeated move starts afresh. While a layer is off the lattice (0.2 rad) between steps, the last
/// goal holds. After more than 1 s of that, the episode is `stuck`. With the goal's `recover`, a
/// step that ends off the lattice doesn't wait: the next one is planned from the corners' nearest
/// places if they form a cube that can be solved, and three such endings in a row are `stuck`.
///
/// `cube_solve_plan` plans with +90 deg turns about the vertical axis only, `cube_solve_plan_arms`
/// with the turns in global `plan_arms` (a bit mask, cube::plan::ArmsOfMask: 1 y+90, 2 y-90, 4
/// x+90, 8 x-90, 16 z+90, 32 z-90), read at the first reset.
///
/// With the goal's `moves`, both plan with that list instead, for whichever hands make those moves,
/// and the cube may lie any way when it's solved. A move that fails isn't tried again at once: the
/// plan starts with another one, until one works. `skill` is then the place of the move that is on
/// now in the list, -1 without one.
///
/// With the goal's `state`, it plans from the cube as that source shows it, and between two steps
/// only while the source is `confident`: a fast turn may hide the arrangement for a moment, so a
/// step under way goes on. After more than the goal's `maxUnsureS` (1 s) without a confident look
/// between steps, or 1 s without a `valid` one at any time, the episode is `stuck`. While the
/// source isn't sure, it may ask for a move of the list that would show it more (`look`), which
/// then comes first. If that fails, it's the source that asks for it again or for another one. The
/// wait starts anew after each move. The scramble and every score are the true cube's. `move`,
/// `skill`, `phase`, `left`, `stuck`, `stuck_reason`, `start_snapped` and `end_snapped` say what
/// the loop made of the source.
///
/// When the source's `revision` changes, the step under way ends and the next one is planned from
/// the new reading. With `moves`, the step goes on instead, as if it had begun on the cube that the
/// source shows now: the hands may need the order to get back into the hold. So does a `look` when
/// the source shows another cube, with or without `revision`. But a source must not do that in a
/// reading in which a layer or the whole cube has turned by more than 40 deg since the last one,
/// errors included: nobody can tell then how far it has turned, and the move may be asked for
/// again.
///
/// Params: cube_skill_goal's; `mode` and `externalGoal` have no effect. Name the command `goal`.
/// Globals: `scramble_depth` (half turns, its integer part: scramble_depth_curriculum keeps its
/// progress in the fraction; negative: a uniform state; 0: none), `scramble_seed` (from 0 on: the
/// scramble follows from the seed and the episode, as cube::plan::Tables::DrawScramble draws it;
/// negative: from the command's random stream) and `scramble_random_share` (drawing from that
/// stream, this share of the episodes takes a uniform state whatever the depth).
///
/// Outputs besides cube_skill_goal's: `move` (the last decided step as an external goal), `skill`
/// (what acts: 0 a reorientation, else the turn's cube::plan::ArmSkill), `phase` (0 deciding, 1 the
/// decision without a goal, 2 the goal's first step, 3 running, 4 holding off the lattice), `left`
/// (the steps to solved at the last decision, that one included), `left_low` (1 at a decision when
/// the true cube has fewer steps left than ever before in the episode), `solved` (the planner says
/// so, and the true cube is), `false_solved` (it says so, and the true cube isn't), `stuck`,
/// `stuck_reason` (1 held off the lattice for too long, 2 three endings off it, 3 no plan, 4 the
/// source isn't sure), `start_snapped` and `end_snapped` (whether the last step started and ended
/// on the lattice), `scramble` (the state drawn, an index), `depth` (its half turns from solved),
/// `curriculum_draw` (1 when it came from scramble_depth, not the random share), `fault` (1 at a
/// wrong move, except the first step's, which is the scramble itself), `turn_axis` (the cube axis
/// of the turn under way, else -1) and `settle_twist` (rad: the layers' twists off the lattice,
/// without the one being turned).
void RegisterCubeSolvePlan(LabKinds& kinds);

} // namespace superdex::lab
