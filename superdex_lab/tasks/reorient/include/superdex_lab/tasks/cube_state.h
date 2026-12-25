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

#include <superdex_lab/component.h>

#include <mochi_core/utils/transform_rt.h>

#include <string>
#include <string_view>
#include <vector>

/// What a lab knows of a puzzle cube, whatever it knows it from. A lab names one source as the
/// command `cube_state`; its policy, planner and goal read only that, so that one entry swaps the
/// simulator's true state for a camera's estimate. Scrambles, rewards and success don't: they are
/// about the real cube.
namespace superdex::lab {

class LabKinds;

/// The names of a cube's pieces, in the order of CubeState: core, from `size` 2 on corner1 to
/// corner8, and for 3 edge1 to edge12 and face1 to face6. A 2x2's core is the frame in which its
/// corners lie straight when its layers rest; which of the 24 such frames is up to the source.
[[nodiscard]] std::vector<std::string> CubePieces(int size);

struct CubeState {
  /// Each piece as it was at the exposure, `age` ago, in the env's base frame as it is now.
  std::vector<mochi::TransformRT> pieces;
  /// Per piece: 1 seen in that picture, 0.5 known from before, 0 unknown.
  std::vector<float> seen;
  /// Whether there is an estimate at all; without one, the rest means nothing.
  bool valid = true;
  /// Whether the arrangement is known, now. A fast turn may hide it for a moment.
  bool confident = true;
  /// How many arrangements are still possible; 0 from a source that doesn't count them.
  int possible = 1;
  /// Goes up when an earlier arrangement turns out to have been wrong.
  int revision = 0;
  /// The planner's move that would show the most, by its index; -1 for none.
  int look = -1;
  /// Since the exposure [s].
  double age = 0.0;
};

/// Publishes a source's states as its outputs: a pose per piece, `seen` in the pieces' order, and
/// `valid`, `confident`, `possible`, `revision`, `look` and `age`.
class CubeStatePublisher {
 public:
  /// `object`: the simulated cube, whose base frame the poses are in.
  CubeStatePublisher(BindContext& ctx, int size, std::string_view object);

  /// Without a valid estimate, the poses, `seen` and `age` keep their last values.
  void Publish(StepContext& ctx, CubeState const& state) const;

 private:
  std::vector<int> _pieces;
  int _seen = -1;
  int _valid = -1;
  int _confident = -1;
  int _possible = -1;
  int _revision = -1;
  int _look = -1;
  int _age = -1;
};

/// Registers `true_cube_state` (command) {"object": "cube", "size": 1 to 3, "core" (a pose; the
/// object's by default)}: the simulator's cube, whose other pieces are the poses corner1, edge1 and
/// so on of the lab's `entities`, exact and at once.
void RegisterCubeStateKinds(LabKinds& kinds);

} // namespace superdex::lab
