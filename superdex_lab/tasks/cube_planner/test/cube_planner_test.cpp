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
#include <stdexcept>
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

TEST(CubePlannerTest, RefusesPiecesThatAreNoCube) {
  std::vector<int> const solved = Pieces(0);
  auto const planner = MakeCube2Planner(solved, /*arms*/ 63);
  EXPECT_EQ(planner->Next({solved, Rotations()[0]}).kind, Kind::Solved);
  std::vector<std::vector<int>> bad(4, solved);
  bad[0][0] = 7; // Not in the first corner's frame.
  bad[1][5] = solved[4]; // Two corners in one place, as a bad picture may show.
  bad[2][5] = kRotations;
  bad[3].pop_back();
  for (std::vector<int> const& pieces : bad) {
    EXPECT_FALSE(planner->CanSolve({pieces, Rotations()[0]}));
    EXPECT_EQ(planner->Next({pieces, Rotations()[0]}).kind, Kind::Unknown);
    EXPECT_THROW((void)MakeCube2Planner(pieces, 63), std::invalid_argument);
  }
}

} // namespace
} // namespace superdex::lab::cube
