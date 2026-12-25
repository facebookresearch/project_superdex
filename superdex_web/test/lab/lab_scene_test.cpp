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

#include "lab_scene.h"

#include "scene_simulation.h"

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

namespace superdex::web {
namespace {

using mochi::operator""_r;

std::string ReachLab() {
  return mochi::test::GetAssetPath("tasks/reach/reach_fr3.superdex_lab");
}

int FindBody(TunerScene const& scene, std::string const& suffix) {
  auto const& bodies = scene.GetBodies();
  for (int i = 0; i < static_cast<int>(bodies.size()); ++i) {
    if (bodies[i].name.ends_with(suffix)) {
      return i;
    }
  }
  return -1;
}

TEST(LabScene, PlaysALabAtTheScenesPace) {
  std::string error;
  std::unique_ptr<TunerScene> scene = LoadLabScene(ReachLab(), "", "train", error);
  ASSERT_NE(scene, nullptr) << error;
  EXPECT_GE(FindBody(*scene, "/fr3_link5"), 0);
  for (int i = 0; i < 30; ++i) {
    scene->Step();
  }
  EXPECT_NEAR(scene->GetSimulationTime(), 30 * scene->GetTimeStep(), 1e-9);
}

// Until the next step, each frame finds a physics step within half a step of its time, also as an
// episode ends: reach steps physics at 500 Hz, and its episodes last 1 s.
TEST(LabScene, RecordsThePhysicsStepsAroundEachFrame) {
  std::string error;
  std::unique_ptr<TunerScene> scene = LoadLabScene(ReachLab(), "", "play", error);
  ASSERT_NE(scene, nullptr) << error;
  FrameQueue frames;
  scene->SetFrameSink([&frames](SceneFrame&& frame) { frames.Push(std::move(frame)); });
  double const timeStep = scene->GetTimeStep();
  while (scene->GetSimulationTime() < 1.5) {
    scene->Step();
    frames.ForgetBefore(scene->GetSimulationTime());
    for (double const sinceStep : {0.0, 0.5 * timeStep, 0.99 * timeStep}) {
      double const time = scene->GetSimulationTime() + sinceStep;
      SceneFrame const* frame = frames.Find(time);
      ASSERT_NE(frame, nullptr);
      EXPECT_NEAR(frame->time, time, 0.001 + 1e-9);
    }
  }
}

TEST(LabScene, HoldsANamedFailureBeforeResumingPhysics) {
  // End every episode after one 20 ms decision, regardless of the controller state.
  auto const path = std::filesystem::path(testing::TempDir()) / "end_early.superdex_lab";
  std::ofstream(path) << R"({"base": ")" << std::filesystem::path(ReachLab()).generic_string()
                      << R"(", "terminations": [{"name":"stop", "feature":"arm.fault",
                            "compare":"Above", "threshold":-1}]})";
  std::string error;
  LabPlayback playback;
  playback.physicsHz = 250;
  playback.failureHoldS = {{"stop", 2}};
  // Lab reports the override of the task's 500 Hz as a warning.
  auto const quiet = mochi::test::SuppressLogWarning();
  auto scene = LoadLabScene(path.string(), "", "play", error, "none", playback);
  ASSERT_NE(scene, nullptr) << error;
  FrameQueue frames;
  scene->SetFrameSink([&frames](SceneFrame&& frame) { frames.Push(std::move(frame)); });
  while (scene->GetSimulationTime() < 2.05) {
    scene->Step();
  }
  // Only decision boundaries during the hold. Physics resumes at 2.02 s.
  EXPECT_NEAR(frames.Find(0.004)->time, 0.004, 1e-8);
  EXPECT_NEAR(frames.Find(1.004)->time, 1.0, 1e-8);
  EXPECT_NEAR(frames.Find(2.004)->time, 2.0, 1e-8);
  EXPECT_NEAR(frames.Find(2.024)->time, 2.024, 1e-8);
}

// The next episode starts as the env left it, with no drag pulling on it. Reach's episodes last at
// most 1 s.
TEST(LabScene, LetsGoOfADragWhenAnEpisodeEnds) {
  std::string error;
  std::unique_ptr<TunerScene> scene = LoadLabScene(ReachLab(), "", "play", error);
  ASSERT_NE(scene, nullptr) << error;
  int const forearm = FindBody(*scene, "/fr3_link5");
  ASSERT_GE(forearm, 0);
  mochi::Real3 const start = scene->GetBodyPose(forearm).GetTranslation();
  scene->SetDrag(forearm, mochi::Real3{0_r, 0_r, 0_r}, start + mochi::Real3{0_r, 0_r, 0.2_r});
  mochi::Real3 attachment;
  mochi::Real3 hand;
  ASSERT_TRUE(scene->GetDrag(attachment, hand));
  while (scene->GetDrag(attachment, hand) && scene->GetSimulationTime() < 1.5) {
    scene->Step();
  }
  EXPECT_FALSE(scene->GetDrag(attachment, hand));
  EXPECT_LT(mochi::Norm(scene->GetBodyPose(forearm).GetTranslation() - start), 1e-3_r);
}

// The goal replays draw: a copy of the goal's object, where the object's pose is on the goal.
// Reach's goal has no object.
TEST(LabScene, DrawsTheLabsGoal) {
  std::string error;
  std::unique_ptr<TunerScene> reach = LoadLabScene(ReachLab(), "", "play", error);
  ASSERT_NE(reach, nullptr) << error;
  mochi::TransformRT pose;
  EXPECT_FALSE(reach->GetGoal(pose));
  EXPECT_EQ(reach->GetGoalBody(), -1);
  // Lift's robot registry has gripper rows its controller does not use, which Lab warns about.
  auto const quiet = mochi::test::SuppressLogWarning();
  std::unique_ptr<TunerScene> lift = LoadLabScene(
      mochi::test::GetAssetPath("tasks/lift/lift_fr3_2f85.superdex_lab"), "", "play", error);
  ASSERT_NE(lift, nullptr) << error;
  ASSERT_GE(lift->GetGoalBody(), 0);
  EXPECT_EQ(lift->GetBodies()[lift->GetGoalBody()].name, "cube/cube");
  EXPECT_TRUE(lift->GetGoal(pose));
  // Lift's goal is a point above the table, apart from the cube.
  EXPECT_GT(
      mochi::Norm(pose.GetTranslation() - lift->GetBodyPose(lift->GetGoalBody()).GetTranslation()),
      0.05_r);
}

// An in-hand reorientation's goal is a target orientation at the cube itself, where its copy would
// hide inside the cube: as replays draw it, the copy is lifted 2.5 cube sizes against gravity (this
// lab's is along -Y, so up is +Y), and framed with the bodies.
TEST(LabScene, DrawsAGoalOnItsObjectBesideIt) {
  std::string error;
  // Lab warns once about the hand's controller as it builds it.
  auto const quiet = mochi::test::SuppressLogWarning();
  std::unique_ptr<TunerScene> scene = LoadLabScene(
      mochi::test::GetAssetPath("tasks/wuji_reorient/wuji_reorient_skinned.superdex_lab"),
      "",
      "play",
      error);
  ASSERT_NE(scene, nullptr) << error;
  int const cube = scene->GetGoalBody();
  ASSERT_GE(cube, 0);
  mochi::TransformRT goal;
  ASSERT_TRUE(scene->GetGoal(goal));
  mochi::Aabb const box = scene->GetBodyBoundsLocal(cube);
  mochi::Real3 const extent = box.GetMax() - box.GetMin();
  mochi::real const size = std::max({extent[0], extent[1], extent[2]});
  ASSERT_GT(size, 0_r);
  mochi::Real3 const apart = goal.GetTranslation() - scene->GetBodyPose(cube).GetTranslation();
  EXPECT_NEAR(apart[0], 0_r, 1e-4_r);
  EXPECT_NEAR(apart[1], 2.5_r * size, 1e-4_r);
  EXPECT_NEAR(apart[2], 0_r, 1e-4_r);
  mochi::Aabb const bounds = scene->GetBounds();
  for (int axis = 0; axis < 3; ++axis) {
    EXPECT_LE(bounds.GetMin()[axis], goal.GetTranslation()[axis]);
    EXPECT_GE(bounds.GetMax()[axis], goal.GetTranslation()[axis]);
  }
}

// The robot's root, not a task object's, such as the speed cube labs' articulated cube, which comes
// first among the bodies.
TEST(LabScene, FollowsTheRobotsRoot) {
  std::string error;
  std::unique_ptr<TunerScene> reach = LoadLabScene(ReachLab(), "", "play", error);
  ASSERT_NE(reach, nullptr) << error;
  ASSERT_GE(reach->GetFollowBody(), 0);
  EXPECT_EQ(reach->GetBodies()[reach->GetFollowBody()].name, "fr3_v2/base");
  if (!MOCHI_INTERNAL) {
    return; // The speed cube labs are internal.
  }
  // The cube's hand has Lab controllers with joints it does not drive, which Lab warns about.
  auto const quiet = mochi::test::SuppressLogWarning();
  std::unique_ptr<TunerScene> cube = LoadLabScene(
      mochi::test::GetAssetPath(
          "tasks/internal/cube2x2/wuji_speed_cube_reorient_be100.superdex_lab"),
      "",
      "play",
      error);
  ASSERT_NE(cube, nullptr) << error;
  int const body = cube->GetFollowBody();
  ASSERT_GE(body, 0);
  EXPECT_EQ(cube->GetBodies()[body].link, 0);
  EXPECT_EQ(cube->GetBodies()[body].name.find("cube"), std::string::npos)
      << cube->GetBodies()[body].name;
}

// A release lab is drawn in the room its replays are drawn in (replay/README.md, "Scenes"): the
// room's 26 models and the lab's two props: a table that stands in for the lab's own, which draws
// nothing, and the arm's stand.
TEST(LabScene, DrawsTheRoomItsReplaysAreDrawnIn) {
  std::string error;
  std::unique_ptr<TunerScene> reach = LoadLabScene(ReachLab(), "", "play", error);
  ASSERT_NE(reach, nullptr) << error;
  EXPECT_EQ(reach->GetRoom().size(), 28u);
  int hidden = 0;
  for (TunerBody const& body : reach->GetBodies()) {
    if (body.hidden) {
      ++hidden;
      EXPECT_NE(body.name.find("table"), std::string::npos) << body.name;
    }
  }
  EXPECT_GT(hidden, 0);
  int const link = FindBody(*reach, "/fr3_link5");
  ASSERT_GE(link, 0);
  EXPECT_FALSE(reach->GetBodies()[link].hidden);
}

// "none" asks for a barebones render: no room, and the lab's own table.
TEST(LabScene, DrawsNoRoomWhenAskedForNone) {
  std::string error;
  std::unique_ptr<TunerScene> reach = LoadLabScene(ReachLab(), "", "play", error, "none");
  ASSERT_NE(reach, nullptr) << error;
  EXPECT_TRUE(reach->GetRoom().empty());
  for (TunerBody const& body : reach->GetBodies()) {
    EXPECT_FALSE(body.hidden) << body.name;
  }
}

// A lab the table does not stage (its room would stand on the robot's base) draws no room.
TEST(LabScene, DrawsNoRoomForALabTheTableDoesNotStage) {
  // Lift's gripper has registry actuator rows its width controller leaves out, which Lab warns
  // about.
  auto const quiet = mochi::test::SuppressLogWarning();
  std::string error;
  std::unique_ptr<TunerScene> lift = LoadLabScene(
      mochi::test::GetAssetPath("tasks/lift/lift_fr3_2f85.superdex_lab"), "", "play", error);
  ASSERT_NE(lift, nullptr) << error;
  EXPECT_TRUE(lift->GetRoom().empty());
  for (TunerBody const& body : lift->GetBodies()) {
    EXPECT_FALSE(body.hidden) << body.name;
  }
}

TEST(LabScene, RefusesAMissingLabOrPolicy) {
  std::string error;
  EXPECT_EQ(LoadLabScene("/missing.superdex_lab", "", "train", error), nullptr);
  EXPECT_NE(error.find("/missing.superdex_lab"), std::string::npos) << error;
  error.clear();
  EXPECT_EQ(LoadLabScene(ReachLab(), "/missing.superdex_policy", "train", error), nullptr);
  EXPECT_NE(error.find("/missing.superdex_policy"), std::string::npos) << error;
}

TEST(LabScene, RefusesAPolicyThatDoesNotFitTheLab) {
  std::filesystem::path const path =
      std::filesystem::path(testing::TempDir()) / "one_input.superdex_policy";
  std::ofstream(path) << R"({"inputs": [{"name": "x", "width": 1}],
      "outputs": [{"name": "y", "width": 1}],
      "layers": [{"weight": [[0]], "bias": [0]}]})";
  // Lab logs each feature that differs.
  auto const quiet = mochi::test::SuppressLogError();
  std::string error;
  EXPECT_EQ(LoadLabScene(ReachLab(), path.string(), "train", error), nullptr);
  EXPECT_NE(error.find("observation features"), std::string::npos) << error;
}

// Lab evaluates such a variant with a fresh env for each episode.
TEST(LabScene, RefusesAVariantWhoseEpisodesCarryState) {
  // Lift's robot registry has gripper rows its controller does not use, which Lab warns about.
  auto const quiet = mochi::test::SuppressLogWarning();
  std::string const lift = mochi::test::GetAssetPath("tasks/lift/lift_fr3_2f85.superdex_lab");
  std::string error;
  EXPECT_EQ(LoadLabScene(lift, "", "train", error), nullptr);
  EXPECT_NE(error.find("carriesEpisodeState"), std::string::npos) << error;
  error.clear();
  EXPECT_NE(LoadLabScene(lift, "", "play", error), nullptr) << error;
}

} // namespace
} // namespace superdex::web
