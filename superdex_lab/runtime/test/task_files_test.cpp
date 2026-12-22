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

#include "superdex_assets.h"

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/core/context.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/scene/bot_task.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/span.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace robotics = superdex::robotics;
using namespace superdex::lab;

namespace {

/* A task's data files under assets/tasks, and what loading them gives. */
struct TaskFiles {
  char const* name = nullptr;
  char const* scene = nullptr;
  char const* lab = nullptr;
  char const* bot = nullptr;
  int dofs = 0;
  int transmissions = 0;
  /* Transmission 0's displacement in the initial pose, if the bot has transmissions. */
  double transmission0 = 0.0;
  double cubeMass = 0.0;
  /* Where the cube's center comes to rest, relative to its nominal spawn, within
     `restTolerance`. */
  mochi::Real3 restOffset{};
  double restTolerance = 0.0;
  /* A layer the scene keeps from touching the cube's layer "Object", or null. */
  char const* noCubeContactLayer = nullptr;
  std::vector<std::string> controllers;
};

std::string Path(char const* file) {
  mochi::Error error;
  std::filesystem::path const assets = superdex::lab::test::SuperdexAssets(error);
  return error.IsOK() ? (assets / "tasks" / file).string() : std::string{};
}

std::string_view ToView(mochi::DynamicString const& text) {
  return {text.c_str(), text.size()};
}

class TaskFilesTest : public testing::TestWithParam<TaskFiles> {
 protected:
  void SetUp() override {
    if (!std::filesystem::exists(Path(GetParam().scene))) {
      GTEST_SKIP() << "needs the SuperDex assets";
    }
    _context = mochi::CreateContext(0);
    _robotics = robotics::CreateRoboticsContext();
    superdex::lab::RegisterLabControllers(*_robotics);
  }

  void TearDown() override {
    if (_robotics != nullptr) {
      robotics::DestroyRoboticsContext(_robotics);
    }
    if (_context != nullptr) {
      mochi::DestroyContext(_context);
    }
  }

  mochi::Context* _context = nullptr;
  robotics::RoboticsContext* _robotics = nullptr;
};

// The scene, its bot and the task's cube load without the scene's controller entries, and with
// the bot held still the cube comes to rest where the task places it (on the ground, or in the
// palm).
TEST_P(TaskFilesTest, LoadsTheSceneAndSettlesTheCubeWithoutControllers) {
  TaskFiles const& files = GetParam();
  std::string const scenePath = Path(files.scene);
  robotics::BotScenePrefab prefab =
      robotics::LoadBotScenePrefabFromFile(scenePath, mochi::ErrorAssert{});
  ASSERT_EQ(prefab.bots.size(), 1u);
  robotics::BotEntry& entry = prefab.bots.front();
  entry.controllers.clear();
  robotics::BotPrefab bot =
      robotics::LoadBotPrefabFromFile(ToView(entry.path), mochi::ErrorAssert{});
  // Without its controllers the bot is held still: weightless, and stiffly damped.
  for (robotics::BotLinkPrefab& link : bot.links) {
    link.hasGravity = false;
  }
  for (robotics::BotJointPrefab& joint : bot.joints) {
    joint.friction.viscous = 1e3f;
  }
  mochi::Scene* const scene = _context->CreateScene(files.name);
  std::optional<robotics::BotScene> bots;
  bots.emplace(
      robotics::LoadBotScene(
          scene,
          prefab,
          robotics::GetBotSceneBaseRoot(scenePath, ToView(prefab.scene.baseScene)),
          _context,
          _robotics,
          mochi::ErrorAssert{},
          [&](std::string_view) { return &bot; },
          /*loader*/ nullptr));

  mochi::Actor* const actor = bots->GetBot(files.bot)->GetArticulatedActor();
  ASSERT_EQ(actor->GetNumDofs(), files.dofs);
  std::vector<mochi::real> pose(files.dofs);
  actor->GetArticulatedPose({pose.data(), pose.size()}, mochi::ErrorAssert{});
  std::vector<mochi::real> const initial(entry.initialPose.begin(), entry.initialPose.end());
  EXPECT_EQ(pose, initial);
  if (files.transmissions > 0) {
    EXPECT_NEAR(
        mochi::experimental::GetTransmissionDisplacement(actor, 0, mochi::ErrorAssert{}),
        files.transmission0,
        1e-6);
  }
  mochi::Error beyond;
  std::ignore =
      mochi::experimental::GetTransmissionDisplacement(actor, files.transmissions, beyond);
  EXPECT_FALSE(beyond.IsOK()) << "more than " << files.transmissions << " transmissions";
  if (files.noCubeContactLayer != nullptr) {
    EXPECT_FALSE(scene->IsLayerContactEnabled(files.noCubeContactLayer, "Object"));
  }

  LabConfig labConfig;
  std::string labErr;
  ASSERT_TRUE(LoadLabFile(Path(files.lab), labConfig, labErr)) << labErr;
  robotics::BotTaskPrefab task;
  int physicsHz = 0;
  double episodeS = 0.0;
  ASSERT_TRUE(ResolveLabTaskSpec(labConfig, task, physicsHz, episodeS, labErr)) << labErr;
  auto const resolved = robotics::ResolveResetState(task, {}, mochi::ErrorAssert{});
  ASSERT_EQ(resolved.size(), 1u);
  auto const cubes = bots->SpawnPrefabInstance(
      ToView(resolved[0].name),
      ToView(resolved[0].prefabName),
      resolved[0].worldFromSpawn,
      mochi::ErrorAssert{});
  ASSERT_EQ(cubes.size(), 1u);
  mochi::Actor* const cube = scene->GetActor(cubes[0]);
  mochi::Real3 const spawn = resolved[0].worldFromSpawn.GetTranslation();
  EXPECT_NEAR(cube->GetMass(mochi::ErrorAssert{}), files.cubeMass, 1e-4 * files.cubeMass);
  EXPECT_LT(
      mochi::Norm(cube->GetCenterOfMassTransform(mochi::ErrorAssert{}).GetTranslation() - spawn),
      1e-5);

  // A second of physics: the cube comes to rest on what the task puts it on.
  mochi::Real3 before{};
  for (int step = 0; step < task.physicsHz; ++step) {
    if (step == task.physicsHz - task.physicsHz / 10) {
      before = cube->GetCenterOfMassTransform(mochi::ErrorAssert{}).GetTranslation();
    }
    scene->Step(1.0 / task.physicsHz);
  }
  mochi::Real3 const rest = cube->GetCenterOfMassTransform(mochi::ErrorAssert{}).GetTranslation();
  EXPECT_LT(mochi::Norm(rest - before), 1e-3) << "the cube still moves";
  EXPECT_LT(mochi::Norm(rest - (spawn + files.restOffset)), files.restTolerance);
  bots.reset();
  _context->DestroyScene(scene);
}

// The scene loads its bot with the bot's controller entries (LAB_JOINT_PD with params and
// initArgs.joints) through LoadBotScene's botsToInitialize overload.
TEST_P(TaskFilesTest, LoadsTheBotWithItsControllers) {
  TaskFiles const& files = GetParam();
  mochi::Scene* const scene = _context->CreateScene(files.name);
  MOCHI_DEFER(_context->DestroyScene(scene));
  std::array<std::string_view, 1> const bots = {files.bot};

  robotics::BotScene const loaded = robotics::LoadBotScene(
      scene,
      Path(files.scene),
      mochi::MakeConstSpan(bots),
      _context,
      _robotics,
      mochi::ErrorAssert{});

  for (std::string const& name : files.controllers) {
    EXPECT_TRUE(loaded.GetControllerHandle(std::string{files.bot} + "/" + name).IsValid()) << name;
  }
}

INSTANTIATE_TEST_SUITE_P(
    Tasks,
    TaskFilesTest,
    testing::Values(
        TaskFiles{
            .name = "YamLiftCube",
            .scene = "yam_lift_cube/yam_lift_cube.superdex_scene",
            .lab = "yam_lift_cube/yam_lift_cube.superdex_lab",
            .bot = "yam",
            .dofs = 8,
            .transmissions = 1,
            .transmission0 = 0.0,
            .cubeMass = 780.0 * 0.04 * 0.04 * 0.04,
            .restOffset = {0.0f, 0.0f, -0.015f},
            .restTolerance = 3e-3,
            .noCubeContactLayer = nullptr,
            .controllers = {"arm", "right_finger"}},
        TaskFiles{
            .name = "WujiReorient",
            .scene = "wuji_reorient/wuji_reorient.superdex_scene",
            .lab = "wuji_reorient/wuji_reorient.superdex_lab",
            .bot = "wuji",
            .dofs = 20,
            .transmissions = 0,
            .transmission0 = 0.0,
            .cubeMass = 0.12,
            .restOffset = {0.0f, 0.0f, 0.0f},
            .restTolerance = 3e-2,
            .noCubeContactLayer = "WujiLink1",
            .controllers = {"hand"}}),
    [](testing::TestParamInfo<TaskFiles> const& info) { return std::string{info.param.name}; });

} // namespace
