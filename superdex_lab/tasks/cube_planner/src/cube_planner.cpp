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

#include <superdex_lab/tasks/cube_planner.h>

#include <superdex_lab/tasks/cube_plan.h>

#include <array>
#include <optional>
#include <stdexcept>
#include <utility>

namespace superdex::lab::cube {
namespace {

/* The index of the puzzle's state, or nothing if these are no cube's pieces: eight orientations
   that each put a corner into a slot of its own, the first one's being the cube's. */
std::optional<int> Encode(plan::Indexer const& indexer, std::vector<int> const& pieces) {
  State state;
  if (pieces.size() != state.orientation.size() || pieces[0] != 0) {
    return std::nullopt;
  }
  std::array<bool, kCorners> taken{};
  for (int k = 0; k < kCorners; ++k) {
    int const orientation = pieces[k];
    if (orientation < 0 || orientation >= kRotations ||
        std::exchange(taken[SlotOf(orientation, plan::kDiagonal)], true)) {
      return std::nullopt;
    }
    state.orientation[k] = orientation;
  }
  return indexer.Encode(state);
}

class Cube2Planner final : public CubePlanner {
 public:
  Cube2Planner(int solved, int arms)
      : _tables{
            arms == 0 ? plan::SharedTables(solved, /*neg*/ false)
                      : plan::SharedScrambleTables(solved)} {
    if (arms != 0) {
      _arms = plan::SharedArmTables(*_tables, arms);
    }
  }

  CubeStep Next(HeldCube const& held) override {
    if (!CanSolve(held)) {
      return {};
    }
    int const state = *Encode(_tables->indexer, held.pieces);
    if (state == _tables->solved) {
      return {.kind = CubeStep::Kind::Solved};
    }
    plan::Step const step = _arms != nullptr ? plan::NextArmStep(*_arms, state, held.rotation)
                                             : plan::NextStep(*_tables, state, held.rotation);
    CubeStep next{.skill = step.skill, .left = step.left};
    if (step.move < kTurns) {
      next.kind = CubeStep::Kind::Turn;
      next.axis = step.move / 3;
      next.angle = TurnAngle(step.move);
    } else {
      next.kind = CubeStep::Kind::Reorient;
      next.orientation = step.move - kTurns;
    }
    return next;
  }

  [[nodiscard]] bool CanSolve(HeldCube const& held) const override {
    std::optional<int> const state = Encode(_tables->indexer, held.pieces);
    if (!state) {
      return false;
    }
    int const left = _arms != nullptr
        ? _arms->Primitives(*state, plan::PermOf(held.rotation))
        : _tables->Primitives(*state, plan::VerticalAxis(held.rotation).first);
    return left != plan::kUnseen;
  }

 private:
  std::shared_ptr<plan::Tables const> _tables;
  std::shared_ptr<plan::ArmTables const> _arms;
};

} // namespace

std::unique_ptr<CubePlanner> MakeCube2Planner(std::vector<int> const& solved, int arms) {
  std::optional<int> const state = Encode(plan::Indexer{}, solved);
  if (!state || arms < 0 || arms > plan::kFullArmMask) {
    throw std::invalid_argument("needs a 2x2's pieces and a mask of the six turns");
  }
  return std::make_unique<Cube2Planner>(*state, arms);
}

} // namespace superdex::lab::cube
