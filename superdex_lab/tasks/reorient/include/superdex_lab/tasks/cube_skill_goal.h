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

#include <string_view>

namespace superdex::lab {

class LabKinds;

/// Registers `cube_skill_goal`, the 2x2 puzzle cube's goal command (see cube_math.h for the cube
/// state): each goal is a turn of one half of the cube, a reorientation of the whole cube, or a
/// hold of the puzzle state (for labs whose orientation goal is another component's, e.g.
/// `orientation_goal` on the cube), scored from the cube's corner rotations alone.
///
/// Params: `object` (the cube task object, for the pose output's position), `corners` (8 pose
/// names, e.g. entity roles of the corner links, the reference corner first), `mode` (`sequence`: a
/// success, a wrong move or a timeout starts the next goal in the episode, from the cube's first
/// snapped state when the outcome left it off the lattice (no outcome is scored meanwhile);
/// `single`: the same, for labs that end the episode on `success`; `external`: goals come from
/// feature `externalGoal`, and after an outcome the goal holds the puzzle state at once until that
/// feature changes, the state the cube first snaps into when the outcome left it off the lattice,
/// as does a move that arrives before then: it restarts from that state), `skillWeights` ([turn,
/// reorient, hold] draw weights, [1, 0, 0]), `turnAxes` (directions in the base frame a turn may be
/// about, the cube axis best aligned with a drawn one turning; empty: any axis), `turnAnglesDeg`
/// ([90, -90, 180]), `reorientGoals` (`quarter`: a quarter turn of the cube's frame-aligned
/// orientation about a base axis; `uniform`: any rotation), `latticeTol` (0.2 rad: every corner
/// this close to a lattice rotation counts as snapped), `turnTol` (0.2 rad), `orientTol` (0.3 rad),
/// `holdSteps` (3), `goalTimeoutS` (0: none), `turnMarkDeg` (0: none; the spacing of the turn's
/// marks, see `marks`), `externalGoal` (a feature whose first value is a move: 0..8 the turns, axis
/// i / 3 by {+90, -90, 180} degrees [i % 3], 9..32 the 24 frame-aligned orientations; negative for
/// none), `recover` (false; turn recovery: in sequence and single modes the next goal starts at
/// once after an outcome off the lattice, from the corners' nearest lattice rotations when they put
/// one corner in each slot, its turn measured from there; and any goal started off the lattice lets
/// its most twisted half settle into either neighbouring detent, until the cube first snaps,
/// without a wrong move, a reorientation or hold taking that state as its own).
///
/// `state` names a cube_state source (cube_state.h) that shows the cube to the policy, by default
/// the poses in `corners`. `goal`, `seen_twist`, `turn_layer` and `pose` then follow the cube as
/// the source shows it. Everything else, so what rewards, metrics and the critic should read, stays
/// the true cube's.
///
/// Outputs: `goal` (16: skill one-hot [turn, reorient, hold], the turn axis in the base frame, sin
/// and cos of the goal angle and of the remaining turn, rot6d of the orientation error), `error`
/// (rad), `progress` (the drop in error since the last step, 0 at a goal's first step), `success`,
/// `wrong_move` (1 at the step it happens: the cube snapped into a state the goal does not allow; a
/// half turn may pass either quarter turn), `status` (that step's outcome: 0 none, 1 success, 2
/// wrong move, 3 timeout), `off_axis` (rad: corner rotation other than the measured turn), `drift`
/// (rad: how far the whole cube has turned since a turn goal started), `lattice_error` (rad),
/// `twist` (3: each half's twist off the lattice about each cube axis), `seen_twist` (3: the same
/// as the source shows it), `turn` (rad, the measured turn), `turn_layer` (which side of its axis
/// turns: -1 by the measured turn, 1 by minus it; 0 without a turn goal), `state` (16: the corners'
/// slots, then their orientations), `reach_count`, `wrong_count`, `marks` (the marks every
/// `turnMarkDeg` toward the turn goal, short of it, that the turn passed for the first time in this
/// goal at this step: a reward on it pays each mark once, so twists that spring back earn nothing
/// more) and `pose` (pose output: the cube's position with the goal orientation, its current
/// orientation for a turn or hold).
void RegisterCubeSkillGoal(LabKinds& kinds);

} // namespace superdex::lab
