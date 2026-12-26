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

#include <superdex_lab/tasks/cube_goal_track.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>
#include <vector>

namespace superdex::lab {
namespace {

using Track = CubeGoalTrack<Cube2Rules>;
using Status = Track::GoalStatus;

/* A solved cube, tilted, whose half without corner 1 has turned by `degrees` about its x axis. */
void Show(Track& track, double degrees) {
  track.rotation = cube::AxisRotation(2, 0.4);
  cube::Mat3 const turn = cube::AxisRotation(0, degrees * std::numbers::pi / 180.0);
  std::array<cube::Mat3, cube::kCorners> corners{};
  for (int k = 0; k < cube::kCorners; ++k) {
    // Corner k starts in octant k, seen from corner 1's: turned there from (1, 1, 1).
    int orientation = 0;
    while (cube::SlotOf(orientation, cube::plan::kDiagonal) != 7 - k) {
      ++orientation;
    }
    cube::Mat3 const home = cube::Rotations()[orientation];
    bool const turns = cube::Apply(home, cube::plan::kDiagonal)[0] < 0.0;
    corners[k] = cube::Multiply(track.rotation, turns ? cube::Multiply(turn, home) : home);
  }
  track.reading = Cube2Rules::Read(track.rotation, corners);
}

constexpr Track::Goal kQuarter{
    .skill = Track::Skill::Turn,
    .axis = 0,
    .angle = 0.5 * std::numbers::pi};

/* How `kQuarter` ends when the half goes to `degrees` and stays there, 15 degrees a step. */
Status Play(double degrees, bool isReady, int& steps, int& marks) {
  Track track;
  Show(track, 0.0);
  Track::Params const p{.goalTimeoutS = 1.0, .turnMarkDeg = 30.0};
  track.Begin(p, kQuarter, false);
  steps = marks = 0;
  while (track.status == Status::Pending) {
    ++steps;
    double const now = std::min(15.0 * steps, std::abs(degrees));
    Show(track, std::copysign(now, degrees));
    track.Step(p, steps % 2 == 0 ? 0.04 : 0.06, isReady); // 0.05 s on average
    marks += track.newMarks;
  }
  return track.status;
}

TEST(CubeGoalTrackTest, SaysHowATurnEnds) {
  int steps = 0;
  int marks = 0;
  EXPECT_EQ(Play(90.0, true, steps, marks), Status::Reached);
  EXPECT_EQ(steps, 8); // There after 6, still there 2 later.
  EXPECT_EQ(marks, 2); // At 30 and 60.
  EXPECT_EQ(Play(-90.0, true, steps, marks), Status::WrongMove);
  EXPECT_EQ(marks, 0);
  // Stuck halfway, or the hands not back: it isn't done, and time runs out.
  EXPECT_EQ(Play(45.0, true, steps, marks), Status::Timeout);
  EXPECT_EQ(Play(90.0, false, steps, marks), Status::Timeout);
  EXPECT_EQ(steps, 21);
}

TEST(CubeGoalTrackTest, OneGoalFollowsAnother) {
  Track::Params const p{.holdSteps = 1};
  Track track;
  for (double const start : {0.0, 90.0, 180.0}) {
    Show(track, start);
    track.Begin(p, kQuarter, false);
    EXPECT_NEAR(track.Features()[9], 0.0f, 1e-6f); // All of the turn is left.
    Show(track, start + 90.0);
    track.Step(p, 0.05, true);
    EXPECT_EQ(track.status, Status::Reached) << start;
    EXPECT_NEAR(track.Features()[9], 1.0f, 1e-6f);
    track.Rest();
    EXPECT_EQ(track.status, Status::Pending);
  }
  EXPECT_EQ(track.reachCount, 3);
}

} // namespace
} // namespace superdex::lab
