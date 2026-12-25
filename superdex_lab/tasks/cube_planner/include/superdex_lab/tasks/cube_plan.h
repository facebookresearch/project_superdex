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

#include <superdex_lab/tasks/cube_math.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

/// An optimal scramble-solve planner for the 2x2 puzzle cube held with one axis vertical: the
/// primitives are a +90 deg turn (and, with `neg`, a -90 deg turn) of the free half about the cube
/// axis nearest the palm normal, or a reorientation of the whole cube to bring another cube axis to
/// the palm normal, each counting one. A breadth-first table over the puzzle states times the 3
/// vertical axes gives the primitives left to solved; the next primitive is one that lowers it.
namespace superdex::lab::cube::plan {

inline constexpr int kPerms = 5040; // 7!
inline constexpr int kTwists = 2187; // 3^7
/// Indices of the encoding (7! slot orders x 3^7 twists); 3,674,160 of them are reachable.
inline constexpr int kStates = kPerms * kTwists;
inline constexpr uint8_t kUnseen = 255;
/// A cube axis counts as vertical when its direction is this close to the palm normal (cos 25 deg).
inline constexpr double kVertical = 0.906;
/// Each corner's outward diagonal in its own frame.
inline constexpr Vec3 kDiagonal{1.0, 1.0, 1.0};

/// Puzzle states as indices: the slots of corners 2..8 as a permutation of the 7 slots without the
/// reference's, and each one's twist (which of the 3 rotations putting its diagonal in its slot).
class Indexer {
 public:
  Indexer();
  [[nodiscard]] int Encode(State const& state) const;
  [[nodiscard]] State Decode(int index) const;

 private:
  std::array<int, kRotations> _slot{};
  std::array<int, kRotations> _twist{};
  std::array<std::array<int, 3>, kCorners> _orientation{};
  std::array<int, kCorners> _rank{};
  std::array<int, 7> _slotOfRank{};
  int _referenceSlot = 0;
};

/// The tables for one solved state, built once per process (about 2 s) and shared read-only:
/// `halfTurns` is each state's half-turn-metric distance to solved, `primitives` each (state,
/// vertical axis)'s primitives to solved at index state * 3 + axis (kUnseen: unreachable).
struct Tables {
  Indexer indexer;
  int solved = 0;
  bool neg = false;
  std::vector<uint8_t> halfTurns;
  std::vector<uint8_t> primitives;

  [[nodiscard]] int Primitives(int state, int axis) const {
    return primitives[static_cast<std::size_t>(state) * 3 + static_cast<std::size_t>(axis)];
  }
  /// The states at exactly `depth` half turns from solved, or every reachable state for depth < 0,
  /// in index order; built once per depth and shared.
  [[nodiscard]] std::shared_ptr<std::vector<int> const> AtDepth(int depth) const;
  /// A scramble drawn uniformly from AtDepth(depth) with std::mt19937_64 seeded
  /// `seed * 1000003 + episode`; -1 when there is none.
  [[nodiscard]] int DrawScramble(int depth, uint64_t seed, int64_t episode) const;
};

/// The shared tables for solved state `solved` (an index: the puzzle as the cube asset reads at
/// rest, whose corner frames need not be aligned), with -90 deg turns as primitives or not.
[[nodiscard]] std::shared_ptr<Tables const> SharedTables(int solved, bool neg);
/// The same without `primitives`: enough to draw scrambles and for SharedArmTables.
[[nodiscard]] std::shared_ptr<Tables const> SharedScrambleTables(int solved);

/// The state after turn `turn` (0..8: axis turn / 3, angle {+90, -90, 180}[turn % 3]).
[[nodiscard]] int Turn(Indexer const& indexer, int index, int turn);

/// The cube axis nearest the palm normal (base y) and how close it is (|cos|), for the cube's
/// orientation `cubeInBase` (the reference corner's).
[[nodiscard]] std::pair<int, double> VerticalAxis(Mat3 const& cubeInBase);

/// The frame-aligned orientation (external goal index 9..32) with cube axis `axis` vertical
/// nearest `cubeInBase`.
[[nodiscard]] int ReorientMove(Mat3 const& cubeInBase, int axis);

/// The next primitive from puzzle state `state` (snapped, not solved) held as `cubeInBase`.
struct Step {
  /// 1 a reorientation, 2 a turn.
  int kind = 1;
  /// The external goal index (cube_skill_goal's externalGoal).
  int move = -1;
  /// The skill that acts: 0 the reorientation, 1 the +90 deg turn, 2 the -90 deg turn.
  int skill = 0;
  /// The primitives left from here, this one included.
  int left = 0;
};
[[nodiscard]] Step NextStep(Tables const& tables, int state, Mat3 const& cubeInBase);

/// Planner v2, opt-in: per-move turn arms, each a +90 or -90 deg turn about the cube axis nearest
/// one base axis (x, y the palm normal, or z, either sign of alignment, as the per-move labs
/// train), and reorientations that swap the cube axes along two base axes. The planner works over
/// (state, which cube axis lies along each base axis), each primitive counting one.
struct Arm {
  /// The base axis whose cube axis the arm turns: 0 x, 1 y, 2 z.
  int role = 1;
  /// 0 for +90, 1 for -90 deg (the turn index remainder).
  int sign = 0;
};
/// The skill that acts for each arm (the `skill` output and the teacher's expert index): 1 y+90,
/// 2 y-90, 3 x+90, 4 x-90, 5 z+90, 6 z-90 (0 is the reorientation).
[[nodiscard]] int ArmSkill(Arm const& arm);
/// The arms of a bit mask: bit ArmSkill(arm) - 1 set for each arm (1 y+90 ... 32 z-90).
[[nodiscard]] std::vector<Arm> ArmsOfMask(int mask);
inline constexpr int kFullArmMask = 63;
/// An in-palm (x or z) arm's axis must be this close to its base axis to turn (cos 35 deg).
inline constexpr double kInPalm = 0.819;
/// The 6 assignments of cube axes to the base axes x, y, z (role -> cube axis).
inline constexpr std::array<std::array<int, 3>, 6> kRolePerms{
    {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};
/// Which cube axis lies along each base axis for `cubeInBase` (-1 when two base axes share one),
/// and in `alignment` the smallest |cos| between a base axis and its cube axis.
[[nodiscard]] int CurrentPerm(Mat3 const& cubeInBase, double& alignment);
/// The perm of `cubeInBase`, or of its nearest frame-aligned orientation when it has none.
[[nodiscard]] int PermOf(Mat3 const& cubeInBase);

/// Planner v2's table for one solved state and arm set, built once per process and shared:
/// primitives to solved at index state * 6 + perm (kUnseen: unreachable).
struct ArmTables {
  Tables const* base = nullptr;
  int mask = 0;
  std::vector<Arm> arms;
  std::vector<uint8_t> plan;

  [[nodiscard]] int Primitives(int state, int perm) const {
    return plan[static_cast<std::size_t>(state) * 6 + static_cast<std::size_t>(perm)];
  }
};
[[nodiscard]] std::shared_ptr<ArmTables const> SharedArmTables(Tables const& base, int mask);

/// Planner v2's next primitive from puzzle state `state` (snapped or plannable, not solved) held as
/// `cubeInBase`: an arm's turn that lowers the count when its axis is aligned (within kVertical for
/// y, kInPalm for x and z), else a re-seat in the current perm (only when the best turn's axis is
/// not aligned) or a swap, whichever is nearest solved. Step::skill is ArmSkill's for a turn, 0 for
/// a reorientation.
[[nodiscard]] Step NextArmStep(ArmTables const& tables, int state, Mat3 const& cubeInBase);

} // namespace superdex::lab::cube::plan
