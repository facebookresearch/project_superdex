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

#include <mochi_renderer/windows_compat.h>

#include "assets/bot_asset.h"
#include "assets/scene_asset.h"
#include "rendering/scene_stage.h"

#include <mochi_core/mochi_init.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

using namespace superdex::studio;
using namespace superdex::robotics;
using namespace mochi;

namespace {

void WriteTextFile(std::filesystem::path const& path, std::string_view text) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(out.is_open()) << path;
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  ASSERT_TRUE(out.good()) << path;
}

TEST(
    AbstractBotStagingTest,
    SceneStageDisplaysGoldenComboAndIncompleteFitWhileCheckSpawnableRefuses) {
  Initialize();
  MOCHI_DEFER(ShutDown());

  Context* mochiContext = CreateContext(0);
  ASSERT_NE(mochiContext, nullptr);
  MOCHI_DEFER(DestroyContext(mochiContext));

  RoboticsContext* botsContext = CreateRoboticsContext();
  ASSERT_NE(botsContext, nullptr);
  MOCHI_DEFER(DestroyRoboticsContext(botsContext));

  auto const tempDir = CreateTempDirectory("studio_abstract_staging", ErrorAssert{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteTextFile(dir / ".bots_root", "");

  // 1) Flat golden bot declaring explicit abstract path list.
  std::filesystem::path const goldenArm = dir / "arm_golden.superdex_bot";
  WriteTextFile(
      goldenArm,
      R"({
        "name": "arm_golden",
        "abstract": [
          "joints/j1/friction/coulomb",
          "links/l1/contact/coulombFrictionCoefficient"
        ],
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [0, 0, -1], "maxLimit": [0, 0, 1]}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0},
          {"name": "l1", "parentLink": 0, "mass": 0.5}
        ]
      })");

  // 2) Golden combo attaching the golden arm onto a torso.
  std::filesystem::path const torso = dir / "torso.superdex_bot";
  WriteTextFile(
      torso,
      R"({
        "name": "torso",
        "joints": [{"name": "world", "type": "Hard"}],
        "links": [{"name": "torso_base", "parentLink": -1, "mass": 3.0}]
      })");
  std::filesystem::path const goldenCombo = dir / "combo_golden.superdex_bot";
  WriteTextFile(
      goldenCombo,
      R"({
        "name": "combo_golden",
        "base": "torso.superdex_bot",
        "modifications": [
          {"AttachBot": {
            "name": "arm",
            "parentLinkName": "torso_base",
            "prefix": "R_",
            "path": "arm_golden.superdex_bot",
            "joint": {"name": "mount", "type": "Hard"}
          }}
        ]
      })");

  FileBotLoader loader;
  Error hashErr;
  ComposeBotResults goldenRes;
  BotPrefab const goldenBot =
      ComposeBot(goldenArm.generic_string(), loader, /*validate=*/true, &goldenRes, hashErr);
  ASSERT_TRUE(hashErr.IsOK()) << hashErr.GetDescription();
  DynamicArray<std::string> goldenAbsPaths;
  for (auto const& p : goldenRes.declaredAbstractPaths) {
    goldenAbsPaths.emplace_back(p.c_str(), p.size());
  }
  std::string const goldenHash(ComputePhysicsBotHash(goldenBot, goldenAbsPaths, hashErr).c_str());
  ASSERT_TRUE(hashErr.IsOK()) << hashErr.GetDescription();

  // 3) Incompletely fitted bot (fits joint j1 only, leaving links/l1/contact/... unsatisfied).
  std::filesystem::path const incompleteFit = dir / "arm_partial.superdex_bot";
  WriteTextFile(
      incompleteFit,
      std::string(R"({
        "name": "arm_partial",
        "base": "arm_golden.superdex_bot",
        "modifications": [{"Override": {
          "fit": {"method": "sysid", "baseHash": ")") +
          goldenHash + R"("},
          "entries": [{"at": "joints/j1/friction/coulomb", "value": 0.25}]
        }}]
      })");

  // 4) Completely fitted concrete bot.
  std::filesystem::path const completeFit = dir / "arm_fitted.superdex_bot";
  WriteTextFile(
      completeFit,
      std::string(R"({
        "name": "arm_fitted",
        "base": "arm_golden.superdex_bot",
        "modifications": [{"Override": {
          "fit": {"method": "sysid", "baseHash": ")") +
          goldenHash + R"("},
          "entries": [
            {"at": "joints/j1/friction/coulomb", "value": 0.25},
            {"at": "links/l1/contact/coulombFrictionCoefficient", "value": 0.9}
          ]
        }}]
      })");

  auto const verifyStaged = [&](std::filesystem::path const& path, bool expectSpawnable) {
    ComposeBotResults res;
    Error composeErr;
    BotPrefab const bot =
        ComposeBot(path.generic_string(), loader, /*validate=*/true, &res, composeErr);
    ASSERT_TRUE(composeErr.IsOK()) << path << ": " << composeErr.GetDescription();
    // Incompleteness stays in ComposeBotResults, never on the composed BotPrefab.
    EXPECT_TRUE(bot.abstract.empty()) << path;
    EXPECT_EQ(res.IsSpawnable(), expectSpawnable) << path;

    Error spawnErr;
    std::string detail;
    CheckSpawnable(res, detail, spawnErr);
    EXPECT_EQ(spawnErr.IsOK(), expectSpawnable) << path << ": " << detail;

    SceneStage stage(mochiContext, botsContext, &loader, "AbstractBotStagingTest");
    EXPECT_TRUE(stage.StageBot(
        bot, StageType::RenderModelFallbackToMochiModel, /*hideSkinCoveredLinks=*/false))
        << path;
    EXPECT_FALSE(stage.IsEmpty()) << path;
    EXPECT_EQ(stage.GetActors().size(), bot.links.size()) << path;
  };

  verifyStaged(goldenArm, /*expectSpawnable=*/false);
  verifyStaged(goldenCombo, /*expectSpawnable=*/false);
  verifyStaged(incompleteFit, /*expectSpawnable=*/false);
  verifyStaged(completeFit, /*expectSpawnable=*/true);
}

// Mirrors SuperDexStudioBotLoader::LoadBotPrefab (src/io/bot_loader.cpp:44), which re-enters
// asset->Rebuild(*this) whenever ComposeBot resolves a regular BotPrefab through the loader.
struct ReentrantStudioBotLoader final : superdex::robotics::IBotLoader {
  superdex::robotics::FileBotLoader fileLoader;
  BotAsset* asset = nullptr;
  std::string assetPath;
  mutable int reenterDepth = 0;

  superdex::robotics::BotFileType GetBotFileType(std::string_view path, mochi::Error& error)
      const override {
    if (path == assetPath && asset != nullptr) {
      return asset->GetBotFileType();
    }
    return fileLoader.GetBotFileType(path, error);
  }

  superdex::robotics::BotPrefab LoadBotPrefab(std::string_view path, mochi::Error& error)
      const override {
    if (path == assetPath && asset != nullptr &&
        asset->GetBotFileType() == superdex::robotics::BotFileType::BotPrefab) {
      if (reenterDepth >= 2) {
        ADD_FAILURE() << "Reentrant BotAsset::Rebuild loop detected via LoadBotPrefab";
        MOCHI_ERROR_SET(error, "reentrant Rebuild loop detected via LoadBotPrefab");
        return {};
      }
      ++reenterDepth;
      MOCHI_DEFER(--reenterDepth);
      asset->Rebuild(*this);
      return asset->GetBotPrefab();
    }
    return fileLoader.LoadBotPrefab(path, error);
  }

  superdex::robotics::ModBotPrefab LoadModBotPrefab(std::string_view path, mochi::Error& error)
      const override {
    return fileLoader.LoadModBotPrefab(path, error);
  }

  mochi::ShapeHandle LoadShape(
      std::string_view path,
      mochi::Real3 const& bakeScale,
      mochi::TransformRT const& bakeTransform,
      mochi::Context* context,
      mochi::Error& error) const override {
    return fileLoader.LoadShape(path, bakeScale, bakeTransform, context, error);
  }
};

TEST(AbstractBotStagingTest, RegularBotRebuildThroughStudioBotLoaderDoesNotRecurseAndTracksEdits) {
  Initialize();
  MOCHI_DEFER(ShutDown());

  auto const tempDir = CreateTempDirectory("studio_bot_rebuild_no_recurse", ErrorAssert{});
  auto const& dir = tempDir.Path();
  WriteTextFile(dir / ".superdex_root", "");
  std::filesystem::path const botPath = dir / "flat_arm.superdex_bot";
  WriteTextFile(
      botPath,
      R"({
        "name": "flat_arm",
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0},
          {"name": "l1", "parentLink": 0, "mass": 0.5}
        ]
      })");

  auto asset = BotAsset::Create("flat_arm", mochi::Path{botPath.generic_string()}, nullptr);
  ASSERT_NE(asset, nullptr);
  EXPECT_TRUE(asset->IsSpawnable());

  ReentrantStudioBotLoader studioLoader;
  studioLoader.asset = asset.get();
  studioLoader.assetPath = asset->GetPath().ToString();

  bool buildOk = false;
  asset->Rebuild(studioLoader, &buildOk);
  EXPECT_TRUE(buildOk);
  EXPECT_TRUE(asset->IsSpawnable());

  Error loadErr;
  BotPrefab const loaded = studioLoader.LoadBotPrefab(studioLoader.assetPath, loadErr);
  ASSERT_TRUE(loadErr.IsOK()) << loadErr.GetDescription();
  EXPECT_EQ(loaded.links.size(), 2u);

  // Unsaved in-memory edits to _botPrefab.abstract must immediately flip IsSpawnable().
  asset->GetBotPrefab().abstract.push_back(DynamicString{"joints/j1/inertia"});
  asset->Rebuild(studioLoader, &buildOk);
  EXPECT_TRUE(buildOk);
  EXPECT_FALSE(asset->IsSpawnable());

  // Malformed in-memory abstract pattern must fail closed (IsSpawnable() == false).
  asset->GetBotPrefab().abstract.clear();
  asset->GetBotPrefab().abstract.push_back(DynamicString{"joints/nonexistent/inertia"});
  asset->Rebuild(studioLoader, &buildOk);
  EXPECT_FALSE(asset->IsSpawnable());
}

std::filesystem::path WriteAbstractBotArchive(std::filesystem::path const& dir) {
  WriteTextFile(dir / ".superdex_root", "");
  std::filesystem::path const botPath = dir / "abstract_arm.superdex_bot";
  WriteTextFile(
      botPath,
      R"({
        "name": "abstract_arm",
        "abstract": ["joints/j1/inertia"],
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1]}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0},
          {"name": "l1", "parentLink": 0, "mass": 0.5}
        ]
      })");
  std::filesystem::path const archivePath = dir / "abstract_arm.superdex_bot_archive";
  Error archErr;
  superdex::robotics::ArchiveParams archParams;
  archParams.src = botPath.generic_string();
  archParams.dst = archivePath.generic_string();
  superdex::robotics::ArchiveBot(archParams, archErr);
  EXPECT_TRUE(archErr.IsOK()) << archErr.GetDescription();
  return archivePath;
}

TEST(AbstractBotStagingTest, ArchivedAbstractBotReportsNotSpawnable) {
  Initialize();
  MOCHI_DEFER(ShutDown());

  auto const tempDir = CreateTempDirectory("studio_bot_archive_spawnability", ErrorAssert{});
  std::filesystem::path const archivePath = WriteAbstractBotArchive(tempDir.Path());

  auto asset = BotAsset::Create("abstract_arm", mochi::Path{archivePath.generic_string()}, nullptr);
  ASSERT_NE(asset, nullptr);
  EXPECT_FALSE(asset->IsSpawnable());
  EXPECT_FALSE(asset->GetSpawnBlockReason().empty());

  // Rebuilding an archived abstract bot must re-compose from its extracted source, not the
  // flattened abstract-cleared preview copy.
  bool buildOk = false;
  bool validateOk = false;
  asset->Rebuild(&buildOk, &validateOk);
  EXPECT_TRUE(buildOk);
  EXPECT_FALSE(asset->IsSpawnable());
  EXPECT_FALSE(asset->GetSpawnBlockReason().empty());
}

TEST(AbstractBotStagingTest, SceneWithArchivedAbstractBotHonorsInstanceFittingOverrides) {
  Initialize();
  MOCHI_DEFER(ShutDown());

  auto const tempDir = CreateTempDirectory("studio_scene_archive_overrides", ErrorAssert{});
  auto const& dir = tempDir.Path();
  (void)WriteAbstractBotArchive(dir);

  // 1) Scene referencing the archived abstract bot WITHOUT fitting overrides must be unspawnable.
  std::filesystem::path const unfittedScenePath = dir / "unfitted.superdex_scene";
  WriteTextFile(
      unfittedScenePath,
      R"({
        "metadata": {"name": "unfitted"},
        "bots": [
          {"name": "arm", "path": "abstract_arm.superdex_bot_archive"}
        ]
      })");
  auto unfittedScene =
      SceneAsset::Create("unfitted", mochi::Path{unfittedScenePath.generic_string()}, nullptr);
  ASSERT_NE(unfittedScene, nullptr);
  EXPECT_FALSE(unfittedScene->IsSpawnable());
  EXPECT_FALSE(unfittedScene->GetSpawnBlockReason().empty());

  // 2) Scene referencing the same archive WITH a fitting instance override must be spawnable.
  std::filesystem::path const fittedScenePath = dir / "fitted.superdex_scene";
  WriteTextFile(
      fittedScenePath,
      R"({
        "metadata": {"name": "fitted"},
        "bots": [
          {
            "name": "arm",
            "path": "abstract_arm.superdex_bot_archive",
            "overrides": [
              {"at": "joints/j1/inertia", "value": 0.05}
            ]
          }
        ]
      })");
  auto fittedScene =
      SceneAsset::Create("fitted", mochi::Path{fittedScenePath.generic_string()}, nullptr);
  ASSERT_NE(fittedScene, nullptr);
  EXPECT_TRUE(fittedScene->IsSpawnable()) << fittedScene->GetSpawnBlockReason();
}

} // namespace
