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

#include <memory>
#include <vector>

/// Plans how to solve a puzzle cube in a hand, one step at a time. In go the cube as it is now and
/// how it's held; out come the next step and how many are left. The caller looks at the cube again
/// after each step, so a step that went wrong needs nothing special. Knows neither a simulator nor
/// a lab, so a robot's program can use it as it is.
namespace superdex::lab::cube {

struct HeldCube {
  /// Each piece's orientation in the cube's frame, an index of Rotations(): the corners, then any
  /// other pieces. A 2x2's frame is its first corner's, whose orientation is 0.
  std::vector<int> pieces;
  /// The cube's frame in the hold's: base x and z in the palm's plane, y its normal.
  Mat3 rotation{};
};

struct CubeStep {
  enum class Kind {
    Unknown, ///< The planner has no plan from here: these are no cube's pieces, or it found none.
    Solved,
    Turn, ///< The cube's two sides along its axis `axis` turn against each other by `angle`.
    Reorient, ///< The whole cube turns to orientation `orientation`, an index of Rotations().
  };
  Kind kind = Kind::Unknown;
  int axis = -1;
  /// How far the side at -axis turns about +axis against the side at +axis [rad]. A hand that turns
  /// the side at +axis turns that by -angle.
  double angle = 0.0;
  /// The side to turn, -1 or 1 along `axis`; 0 when either will do, as on a 2x2.
  int layer = 0;
  int orientation = -1;
  /// The skill that makes the step: 0 a reorientation, else as plan::ArmSkill numbers the turns.
  int skill = 0;
  /// The steps to solved, this one included. On a 2x2, a reorientation that only straightens the
  /// cube before a turn isn't counted.
  int left = 0;
};

class CubePlanner {
 public:
  virtual ~CubePlanner() = default;
  /// Forgets the plan so far, for another cube.
  virtual void Reset() {}
  /// The next step for a cube at rest.
  [[nodiscard]] virtual CubeStep Next(HeldCube const& held) = 0;
  /// Whether `held` is solved, or the planner has a plan for it. Leaves the plan so far as it is.
  [[nodiscard]] virtual bool CanSolve(HeldCube const& held) const = 0;
};

/// A 2x2 in one hand, solved in the fewest steps. `solved`: HeldCube::pieces of the solved cube;
/// the pieces' own frames need not be aligned. `arms`: the turns that the hand can make
/// (plan::ArmsOfMask); 0 for only +90 deg about the axis nearest the palm's normal. The first
/// planner in a process builds tables for some seconds; later ones share them. Throws
/// std::invalid_argument for a `solved` that is no cube, or for other arms.
[[nodiscard]] std::unique_ptr<CubePlanner> MakeCube2Planner(
    std::vector<int> const& solved,
    int arms);

} // namespace superdex::lab::cube
