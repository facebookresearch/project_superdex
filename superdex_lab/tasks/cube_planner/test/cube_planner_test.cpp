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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace superdex::lab::cube {
namespace {

using Kind = CubeStep::Kind;

std::vector<int> Pieces(int state) {
  State const s = plan::Indexer{}.Decode(state);
  return {s.orientation.begin(), s.orientation.end()};
}

/* What a hand that does as it's told makes of the cube. */
HeldCube After(CubeStep const& step, HeldCube held) {
  if (step.kind == Kind::Reorient) {
    held.rotation = Rotations()[step.orientation];
  } else {
    State state;
    std::ranges::copy(held.pieces, state.orientation.begin());
    state = Turned(state, /*reference*/ 0, step.axis, step.angle, plan::kDiagonal);
    held.pieces.assign(state.orientation.begin(), state.orientation.end());
  }
  return held;
}

TEST(CubePlannerTest, SolvesRandomCubesInAsManyStepsAsItSays) {
  auto const scrambles = plan::SharedScrambleTables(/*solved*/ 0);
  for (int const arms : {0, 60, 63}) {
    auto const planner = MakeCube2Planner(Pieces(0), arms);
    for (int episode = 0; episode < 50; ++episode) {
      HeldCube held{
          .pieces = Pieces(scrambles->DrawScramble(/*depth*/ -1, /*seed*/ 7, episode)),
          .rotation = Rotations()[episode % kRotations]};
      CubeStep step = planner->Next(held);
      for (int left = step.left; left > 0; --left) {
        ASSERT_EQ(step.left, left) << "arms " << arms << ", episode " << episode;
        held = After(step, held);
        step = planner->Next(held);
      }
      EXPECT_EQ(step.kind, Kind::Solved);
    }
  }
}

/* `held` after a hand turns whole layers of it, corner by corner. */
HeldCube After(HandMove const& move, HeldCube const& held) {
  Mat3 const turn = AxisRotation(move.axis, 0.5 * std::numbers::pi * move.quarters);
  std::array<Mat3, kCorners> corners{};
  for (int k = 0; k < kCorners; ++k) {
    corners[k] = Multiply(held.rotation, Rotations()[held.pieces[k]]);
    int const layer = Apply(corners[k], plan::kDiagonal)[move.axis] > 0.0 ? 1 : -1;
    if (std::ranges::count(move.layers, layer) > 0) {
      corners[k] = Multiply(turn, corners[k]);
    }
  }
  Reading const reading = Read(corners, /*reference*/ 0, plan::kDiagonal);
  return {
      .pieces = {reading.state.orientation.begin(), reading.state.orientation.end()},
      .rotation = corners[0]};
}

/* Two hands turn the top, the right and the left side, the top a little faster. */
std::vector<HandMove> TwoHands() {
  std::vector<HandMove> moves;
  for (auto const& [axis, layer] : {std::pair{2, 1}, std::pair{0, 1}, std::pair{0, -1}}) {
    for (int const quarters : {1, -1}) {
      moves.push_back(
          {.axis = axis,
           .layers = {layer},
           .quarters = quarters,
           .cost = 11 - layer * (axis == 2)});
    }
  }
  return moves;
}

TEST(CubePlannerTest, AListOfMovesSolvesRandomCubesHoweverTheyLie) {
  auto const scrambles = plan::SharedScrambleTables(/*solved*/ 0);
  std::vector<HandMove> const moves = TwoHands();
  auto const planner = MakeCube2Planner(Pieces(0), moves);
  for (int episode = 0; episode < 100; ++episode) {
    HeldCube held{
        .pieces = Pieces(scrambles->DrawScramble(/*depth*/ -1, /*seed*/ 7, episode)),
        .rotation = Rotations()[episode % kRotations]};
    CubeStep step = planner->Next(held);
    for (int left = step.left; left > 0; --left) {
      ASSERT_EQ(step.left, left) << episode;
      held = After(moves[step.skill], held);
      step = planner->Next(held);
    }
    EXPECT_EQ(step.kind, Kind::Solved) << episode;
  }
}

/* One quarter turn from solved: the turn back is best, and if that just failed, turning the other
   side the same way comes to the same. */
TEST(CubePlannerTest, AMoveThatJustFailedIsAvoided) {
  std::vector<HandMove> const moves = TwoHands();
  auto const planner = MakeCube2Planner(Pieces(0), moves);
  HeldCube held = After(moves[2], {.pieces = Pieces(0), .rotation = Rotations()[0]});
  EXPECT_EQ(planner->Next(held).skill, 3);
  EXPECT_EQ(planner->Next(held).left, 1);
  held.avoid = {3};
  EXPECT_EQ(planner->Next(held).skill, 4);
  held.avoid = {0, 1, 2, 4, 5, 3};
  EXPECT_NE(planner->Next(held).skill, 3) << "all are blocked, so only the latest counts";
  EXPECT_NE(planner->Next(held).kind, Kind::Unknown);
}

TEST(CubePlannerTest, RefusesMovesThatAreNoTurn) {
  for (HandMove const& move :
       {HandMove{.axis = 3, .layers = {1}},
        HandMove{.axis = 0, .layers = {}},
        HandMove{.axis = 0, .layers = {0}},
        HandMove{.axis = 0, .layers = {1, 1}},
        HandMove{.axis = 0, .layers = {1}, .quarters = 2},
        HandMove{.axis = 0, .layers = {1}, .cost = 0},
        HandMove{.axis = 0, .layers = {1}, .cost = 1001}}) {
    EXPECT_THROW((void)MakeCube2Planner(Pieces(0), std::vector{move}), std::invalid_argument);
  }
  std::vector<HandMove> const twice{{.axis = 0, .layers = {-1, 1}}, {.axis = 0, .layers = {1, -1}}};
  EXPECT_THROW((void)MakeCube2Planner(Pieces(0), twice), std::invalid_argument);
  HandMove const good{.axis = 0, .layers = {1}};
  EXPECT_TRUE(InCube(good, 2, 0));
  for (auto const& [size, orientation] : {std::pair{1, 0}, {4, 0}, {2, -1}, {2, kRotations}}) {
    EXPECT_FALSE(InCube(good, size, orientation)) << size << " " << orientation;
  }
}

/* One side turned by 90 deg and the whole cube tilted by 45 deg about the same axis: against the
   hold, all corners are 45 deg off, one half each way. Against each other, they show the turn. */
TEST(CubePlannerTest, ATiltedCubeIsStillReadRight) {
  std::array<Mat3, kCorners> corners{};
  for (int k = 0; k < kCorners; ++k) {
    corners[k] = Rotations()[Pieces(0)[k]];
    bool const isTop = Apply(corners[k], plan::kDiagonal)[2] > 0.0;
    corners[k] = Multiply(AxisRotation(2, (isTop ? 0.25 : -0.25) * std::numbers::pi), corners[k]);
  }
  Reading const reading = Read(corners, /*reference*/ 0, plan::kDiagonal);
  HeldCube const held{
      .pieces = {reading.state.orientation.begin(), reading.state.orientation.end()},
      .rotation = corners[0]};
  EXPECT_LT(reading.maxLatticeError, 1e-6);
  // One hand turns sides only about y, so it turns the whole cube first.
  EXPECT_EQ(MakeCube2Planner(Pieces(0), /*arms*/ 0)->Next(held).left, 2);
  EXPECT_EQ(MakeCube2Planner(Pieces(0), TwoHands())->Next(held).left, 1);
}

TEST(CubePlannerTest, RefusesPiecesThatAreNoCube) {
  std::vector<int> const solved = Pieces(0);
  auto const planner = MakeCube2Planner(solved, /*arms*/ 63);
  auto const listed = MakeCube2Planner(solved, TwoHands());
  EXPECT_EQ(planner->Next({solved, Rotations()[0]}).kind, Kind::Solved);
  std::vector<std::vector<int>> bad(4, solved);
  bad[0][0] = 7; // Not in the first corner's frame.
  bad[1][5] = solved[4]; // Two corners in one place, as a bad picture may show.
  bad[2][5] = kRotations;
  bad[3].pop_back();
  for (std::vector<int> const& pieces : bad) {
    EXPECT_FALSE(planner->CanSolve({pieces, Rotations()[0]}));
    EXPECT_EQ(planner->Next({pieces, Rotations()[0]}).kind, Kind::Unknown);
    EXPECT_EQ(listed->Next({pieces, Rotations()[0]}).kind, Kind::Unknown);
    EXPECT_THROW((void)MakeCube2Planner(pieces, 63), std::invalid_argument);
  }
}

} // namespace
} // namespace superdex::lab::cube
