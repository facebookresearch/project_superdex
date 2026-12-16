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

#include <superdex_recorder/episode_reader.h>
#include <superdex_recorder/physics_recorder.h>
#include <superdex_recorder/render_models.h>
#include <superdex_recorder/robotics_recorder.h>

#include <superdex_robotics/core/context.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace superdex::recorder {
namespace {

class TemporaryDirectory final {
 public:
  TemporaryDirectory() {
    auto const suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    _path = std::filesystem::temp_directory_path() /
        ("superdex_render_models_test_" + std::to_string(suffix) + "_" +
         std::to_string(std::random_device{}()));
    std::filesystem::create_directories(_path);
  }

  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(_path, error);
  }

  [[nodiscard]] std::filesystem::path const& Path() const {
    return _path;
  }

 private:
  std::filesystem::path _path;
};

/* A base and a link on a revolute joint; the link draws the model `file`, offset and scaled. */
robotics::BotPrefab MakeRobotPrefab(std::string const& file, Error& error) {
  robotics::BotPrefab prefab;
  prefab.name = "robot";
  prefab.links.resize(2);
  prefab.links[0].name = "base";
  prefab.links[0].parentLink = robotics::kIndexNone;
  prefab.links[1].name = "link";
  prefab.links[1].parentLink = 0;
  prefab.links[1].renderModelFile = file.c_str();
  prefab.links[1].renderModelTranslation = {0.1_r, 0_r, 0_r};
  prefab.links[1].renderModelScale = {2_r, 2_r, 2_r};
  for (auto& link : prefab.links) {
    link.mass = 1_r;
    link.momentOfInertia = Real6{0.01_r, 0.01_r, 0.01_r, 0_r, 0_r, 0_r};
  }
  prefab.joints.resize(2);
  prefab.joints[0].name = "base_joint";
  prefab.joints[0].type = ArticulatedJointType::Hard;
  prefab.joints[1].name = "joint";
  prefab.joints[1].type = ArticulatedJointType::Revolute;
  prefab.joints[1].axis = {0_r, 0_r, 1_r};
  robotics::RebuildBotData(prefab, error);
  return prefab;
}

/* An episode of one frame of `prefab` as a bot scene's only bot, recorded by a PhysicsRecorder and
 * the bot's RoboticsRecorder, beside a ground plane and a wall plane with the render model
 * `wallModel`, with an overlay of the bot; and its base's and link's entity paths. */
struct Recorded {
  std::filesystem::path file;
  std::string basePath;
  std::string linkPath;
};

Recorded Record(
    std::filesystem::path const& directory,
    robotics::BotPrefab const& prefab,
    std::optional<RenderModelParams> const& wallModel = std::nullopt) {
  Error error;
  Context* const context = CreateContext(0);
  robotics::RoboticsContext* const roboticsContext = robotics::CreateRoboticsContext();
  Scene* const scene = context->CreateScene("render models test");
  robotics::BotScenePrefab scenePrefab;
  scenePrefab.bots.emplace_back();
  scenePrefab.bots.back().name = "robot";
  scenePrefab.bots.back().path = "robot.superdex_bot";
  Recorded recorded;
  {
    robotics::BotScene const bots = robotics::LoadBotScene(
        scene,
        scenePrefab,
        directory.generic_string(),
        context,
        roboticsContext,
        error,
        [&prefab](std::string_view) { return &prefab; },
        nullptr);
    RigidActorParams ground;
    ground.name = "ground";
    ground.shape = context->CreatePlaneShape({0_r, 0_r, 1_r}, 0_r, error);
    ground.isStatic = true;
    scene->CreateRigidActor(ground, error);
    RigidActorParams wall;
    wall.name = "wall";
    wall.shape = context->CreatePlaneShape({1_r, 0_r, 0_r}, 1_r, error);
    wall.isStatic = true;
    wall.renderModel = wallModel;
    scene->CreateRigidActor(wall, error);
    auto episode = Recorder{{.outputDirectory = directory}}.BeginEpisode({}, error);
    if (episode != nullptr) {
      {
        PhysicsRecorder physics{*episode, *scene, error};
        RoboticsRecorder const robotics{*episode, *bots.GetBot("robot"), error};
        for (RecordedBody const& body : physics.GetBodies()) {
          recorded.basePath = body.linkName == "base" ? body.entityPath : recorded.basePath;
          recorded.linkPath = body.linkName == "link" ? body.entityPath : recorded.linkPath;
        }
        WriteOverlay(*episode, "goals/robot", "world/robot", error);
        physics.Record({.frame = 0, .simulationTimeSec = 0.0}, error);
      }
      episode->CommitSync(error);
      recorded.file = episode->GetOutputPath();
    }
  }
  context->DestroyScene(scene);
  robotics::DestroyRoboticsContext(roboticsContext);
  DestroyContext(context);
  EXPECT_TRUE(error.IsOK()) << error.ToString();
  return recorded;
}

constexpr char kRobotPath[] = "data/robotics/robots/robot";

TEST(RenderModelsTest, PhysicsRecorderWritesEachBodysRenderModelOnItsEntity) {
  TemporaryDirectory directory;
  // A model inside an asset's own assets root, as nested scene assets have, in a SuperDex folder
  // that itself sits in a folder named assets.
  std::filesystem::path const superdex = directory.Path() / "assets/superdex";
  std::filesystem::path const file =
      superdex / "assets/tasks/t/scene/assets/prefabs/link/render/link.glb";
  std::filesystem::create_directories(superdex / "assets/tasks/t/scene/assets/prefabs");
  std::ofstream{superdex / "assets/tasks/.superdex_root"};
  std::ofstream{superdex / "assets/tasks/t/scene/assets/prefabs/.superdex_root"};
  Error error;
  robotics::BotPrefab const prefab = MakeRobotPrefab(file.generic_string(), error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  RenderModelParams wallModel;
  wallModel.file = (superdex / "assets/tasks/t/wall.glb").generic_string().c_str();
  wallModel.actorFromModel = TransformRT(Real3{0_r, 0_r, 0.5_r});
  wallModel.scale = {1_r, 2_r, 3_r};

  Recorded const recorded = Record(directory.Path(), prefab, wallModel);

  auto const reader = EpisodeReader::Open(recorded.file, error);
  ASSERT_NE(reader, nullptr) << error.ToString();
  std::string const& link = recorded.linkPath;
  // The link names its model relative to the SuperDex folder, offset and scaled.
  EXPECT_EQ(
      reader->ReadStaticTexts(link, "superdex.render.model_file", error),
      std::vector<std::string>{"assets/tasks/t/scene/assets/prefabs/link/render/link.glb"});
  EXPECT_EQ(
      reader->ReadStaticScalars(link, "superdex.render.model_translation_xyz", error),
      (std::vector<double>{0.1f, 0, 0}));
  EXPECT_EQ(
      reader->ReadStaticScalars(link, "superdex.render.model_quaternion_xyzw", error),
      (std::vector<double>{0, 0, 0, 1}));
  EXPECT_EQ(
      reader->ReadStaticScalars(link, "superdex.render.model_scale_xyz", error),
      (std::vector<double>{2, 2, 2}));
  // A rigid actor created with a render model has it too.
  EXPECT_EQ(
      reader->ReadStaticTexts("world/wall", "superdex.render.model_file", error),
      std::vector<std::string>{"assets/tasks/t/wall.glb"});
  EXPECT_EQ(
      reader->ReadStaticScalars("world/wall", "superdex.render.model_translation_xyz", error),
      (std::vector<double>{0, 0, 0.5}));
  EXPECT_EQ(
      reader->ReadStaticScalars("world/wall", "superdex.render.model_scale_xyz", error),
      (std::vector<double>{1, 2, 3}));
  EXPECT_EQ(
      reader->ReadStaticTexts("goals/robot", "superdex.render.body", error),
      std::vector<std::string>{"world/robot"});
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  // Bodies without a render model have none: the ground draws its collision mesh, and the robot
  // hides its base.
  EXPECT_FALSE(reader->HasComponent(recorded.basePath, "superdex.render.model_file", true));
  EXPECT_FALSE(reader->HasComponent("world/ground", "superdex.render.model_file", true));
  EXPECT_EQ(
      reader->ReadStaticTexts(kRobotPath, "superdex.render.hidden_links", error),
      std::vector<std::string>{"base"});
  EXPECT_FALSE(reader->HasComponent(kRobotPath, "superdex.render.skin_file", true));
  EXPECT_TRUE(error.IsOK()) << error.ToString();
}

TEST(RenderModelsTest, RoboticsRecorderWritesTheSkinAndHidesTheLinksNotRendered) {
  TemporaryDirectory directory;
  Error error;
  std::filesystem::create_directories(directory.Path() / "assets/bots");
  std::ofstream{directory.Path() / "assets/bots/.superdex_root"};
  robotics::BotPrefab prefab =
      MakeRobotPrefab((directory.Path() / "assets/bots/robot/render/link.glb").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  // A render-only skin over both links, its model offset in the root link's frame.
  prefab.skin.emplace();
  prefab.skin->renderModelFile =
      (directory.Path() / "assets/bots/robot/render/skin.glb").generic_string().c_str();
  prefab.skin->renderModelTranslation = {0_r, 0_r, 0.2_r};
  for (auto& link : prefab.links) {
    link.isRendered = false;
  }

  Recorded const recorded = Record(directory.Path(), prefab);

  auto const reader = EpisodeReader::Open(recorded.file, error);
  ASSERT_NE(reader, nullptr) << error.ToString();
  EXPECT_EQ(
      reader->ReadStaticTexts(kRobotPath, "superdex.render.skin_file", error),
      std::vector<std::string>{"assets/bots/robot/render/skin.glb"});
  EXPECT_EQ(
      reader->ReadStaticScalars(kRobotPath, "superdex.render.skin_translation_xyz", error),
      (std::vector<double>{0, 0, 0.2f}));
  // One bone per link, each named by its link, with its rest pose.
  EXPECT_EQ(
      reader->ReadStaticTexts(kRobotPath, "superdex.render.skin_bones", error),
      (std::vector<std::string>{"base", "link"}));
  EXPECT_EQ(
      reader->ReadStaticScalars(kRobotPath, "superdex.render.skin_bone_translations_xyz", error)
          .size(),
      6U);
  EXPECT_EQ(
      reader->ReadStaticScalars(kRobotPath, "superdex.render.skin_bone_quaternions_xyzw", error)
          .size(),
      8U);
  // The links that are not rendered draw nothing, though the link keeps its own render model.
  EXPECT_EQ(
      reader->ReadStaticTexts(kRobotPath, "superdex.render.hidden_links", error),
      (std::vector<std::string>{"base", "link"}));
  EXPECT_TRUE(reader->HasComponent(recorded.linkPath, "superdex.render.model_file", true));
  EXPECT_FALSE(reader->HasComponent("world/robot", "superdex.render.skin_file", true));
  EXPECT_TRUE(error.IsOK()) << error.ToString();
}

TEST(RenderModelsTest, RoboticsRecorderHidesTheLinksNotRenderedWithoutASkin) {
  TemporaryDirectory directory;
  Error error;
  std::filesystem::create_directories(directory.Path() / "assets/bots");
  std::ofstream{directory.Path() / "assets/bots/.superdex_root"};
  robotics::BotPrefab prefab =
      MakeRobotPrefab((directory.Path() / "assets/bots/robot/render/link.glb").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.ToString();
  prefab.links[1].isRendered = false;

  Recorded const recorded = Record(directory.Path(), prefab);

  auto const reader = EpisodeReader::Open(recorded.file, error);
  ASSERT_NE(reader, nullptr) << error.ToString();
  EXPECT_EQ(
      reader->ReadStaticTexts(kRobotPath, "superdex.render.hidden_links", error),
      (std::vector<std::string>{"base", "link"}));
  EXPECT_TRUE(error.IsOK()) << error.ToString();
}

} // namespace
} // namespace superdex::recorder
