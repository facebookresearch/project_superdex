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

#include "finite_state.h"

#include <gtest/gtest.h>

#include <limits>
#include <vector>

using namespace superdex::lab;

namespace {

/* A robot, a rigid block and a passive two-joint articulation (a task object with moving links on
   a static anchor), all at rest at the origin. */
std::vector<ActorStateSnapshot> Scene() {
  ActorStateSnapshot robot;
  robot.root = {0, 0, 0, 1, 0, 0, 0};
  robot.jointPositions.assign(9, 0.1f);
  robot.jointVelocities.assign(9, 0.0f);
  ActorStateSnapshot block;
  block.root = {0, 0, 0, 1, 0.5f, 0, 0.02f};
  ActorStateSnapshot drawer;
  drawer.root = {0, 0, 0, 1, 0.8f, 0, 0};
  drawer.jointPositions = {0.05f, 0.3f};
  drawer.jointVelocities = {0.0f, 0.0f};
  return {robot, block, drawer};
}

} // namespace

TEST(FiniteStateTest, AFiniteSceneIsFinite) {
  std::vector<ActorStateSnapshot> const scene = Scene();

  EXPECT_TRUE(StatesFinite({scene.data(), scene.size()}));
}

// A non-finite value anywhere is caught, including a passive articulation's joints, which no task
// pose reads.
TEST(FiniteStateTest, AnyNonFiniteValueMakesTheSceneNonFinite) {
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInf = std::numeric_limits<float>::infinity();
  std::vector<void (*)(std::vector<ActorStateSnapshot>&)> const corruptions{
      [](std::vector<ActorStateSnapshot>& s) { s[2].jointVelocities[1] = kNan; },
      [](std::vector<ActorStateSnapshot>& s) { s[2].jointPositions[0] = kInf; },
      [](std::vector<ActorStateSnapshot>& s) { s[1].velocity[4] = kNan; },
      [](std::vector<ActorStateSnapshot>& s) { s[1].root[3] = -kInf; },
      [](std::vector<ActorStateSnapshot>& s) { s[0].jointVelocities[8] = kNan; },
  };
  for (std::size_t c = 0; c < corruptions.size(); ++c) {
    std::vector<ActorStateSnapshot> scene = Scene();
    corruptions[c](scene);

    EXPECT_FALSE(StatesFinite({scene.data(), scene.size()})) << "corruption " << c;
  }
}

TEST(FiniteStateTest, SpeedsUpToTheBoundAreWithin) {
  std::vector<ActorStateSnapshot> scene = Scene();
  scene[1].velocity = {1.0f, 0, 0, 0, 0, 5.0f};
  scene[0].jointVelocities[3] = -2.0f;

  EXPECT_TRUE(SpeedsWithin({scene.data(), scene.size()}, 6.0));
}

// A tool's vertical speed in a simulation blow-up.
TEST(FiniteStateTest, ASpeedAboveTheBoundIsOut) {
  std::vector<void (*)(std::vector<ActorStateSnapshot>&)> const speedings{
      [](std::vector<ActorStateSnapshot>& s) { s[1].velocity[2] = 2.7e5f; },
      [](std::vector<ActorStateSnapshot>& s) { s[1].velocity[3] = -60.0f; },
      [](std::vector<ActorStateSnapshot>& s) { s[0].jointVelocities[8] = 60.0f; },
      [](std::vector<ActorStateSnapshot>& s) { s[2].jointVelocities[0] = -60.0f; },
  };
  for (std::size_t c = 0; c < speedings.size(); ++c) {
    std::vector<ActorStateSnapshot> scene = Scene();
    speedings[c](scene);

    EXPECT_FALSE(SpeedsWithin({scene.data(), scene.size()}, 50.0)) << "speeding " << c;
  }
}

// The tool 12 km up, as in that blow-up.
TEST(FiniteStateTest, APositionFartherFromItsStartThanTheBoundIsOut) {
  std::vector<mochi::Real3> const start{{0.5f, 0.0f, 0.02f}, {0.8f, 0.0f, 0.0f}};
  std::vector<mochi::Real3> const moved{{0.5f, 0.3f, 0.4f}, {0.8f, 0.0f, 0.0f}};
  std::vector<mochi::Real3> const flung{{0.5f, 0.0f, 1.2e4f}, {0.8f, 0.0f, 0.0f}};

  EXPECT_TRUE(PositionsWithin({moved.data(), moved.size()}, {start.data(), start.size()}, 2.0));
  EXPECT_FALSE(PositionsWithin({flung.data(), flung.size()}, {start.data(), start.size()}, 2.0));
}
