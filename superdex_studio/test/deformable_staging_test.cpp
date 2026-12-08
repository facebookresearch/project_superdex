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

#include "app/app.h"
#include "assets/asset_manager.h"
#include "assets/mochi_model_asset.h"
#include "rendering/rod_visualization.h"
#include "rendering/scene_stage.h"
#include "rendering/stats.h"
#include "simulation/deformable_actor_sim_sync.h"

#include <mochi_core/geometry/model_utils.h>
#include <mochi_core/mochi_init.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_physics/utils/mochi_prefab.h>
#include <mochi_renderer/mesh.h>
#include <mochi_renderer/mochi_renderer.h>
#include <mochi_renderer/scene.h>
#include <mochi_renderer/type_conversions.h>

#include <gtest/gtest.h>
#include <imgui.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace superdex::studio;
using namespace mochi;

namespace {

class StagingStudio : public SuperDexStudio {
 public:
  StagingStudio() {
    _persistSettings = false;
    ImGui::GetIO().IniFilename = nullptr;
    _mochiRenderer = mochi_renderer::MochiRenderer::Create();
    _mochiContext = CreateContext(0);
    _assetManager = AssetManager::Create(this);
  }

  ~StagingStudio() override {
    _assetManager.reset();
    DestroyContext(_mochiContext);
    _mochiContext = nullptr;
  }

  mochi_renderer::Scene* RenderScene() const {
    return _mochiRenderer->GetScene();
  }
};

TEST(RodStagingTest, NestedScaleReuseColliderChangesAndPoseReset) {
  Initialize();
  MOCHI_DEFER(ShutDown());
  auto directory = CreateTempDirectory("studio_rod_staging", ErrorAssert{});
  ModelData model;
  auto& mesh = model.mesh.emplace();
  mesh.nodesPerElement = 2;
  mesh.coordinates = {0_r, 0_r, 0_r, 0.1_r, 0_r, 0_r, 0.18_r, 0.06_r, 0_r};
  auto const path = (directory.Path() / "rod.mochi.json").string();
  model::SaveToFile(model, path, FileFormat::JSON, ErrorAssert{});

  prefab::ScenePrefab prefab;
  auto nested = std::make_shared<prefab::ScenePrefab>();
  auto& reference = prefab.prefabs.push_back();
  reference.prefab = nested;
  reference.name = "nested";
  reference.scale = 3_r;
  auto& rod = nested->actors.rod.push_back();
  rod.name = "rod";
  rod.shapeFile = path;
  rod.scale = {2_r, -2_r, 2_r};
  rod.shapeRotation = Quaternion::FromAxisAngle(Real3{1_r, 0_r, 0_r}, 0.6_r);
  rod.shapeTranslation = {0.2_r, 0.1_r, -0.1_r};
  rod.colliderType = ColliderType::PointCloud;
  rod.pointCloudCollider.radius = 0.01_r;
  rod.pointCloudCollider.colliderSegmentElementType = ActorSegmentElementType::P1Q2;

  StagingStudio studio;
  SceneStage stage(&studio, "rod_staging_test");
  stage.BindRenderScene(studio.RenderScene());
  constexpr StageType kCollider = StageType::SdfFallbackToMochiModel;
  ASSERT_TRUE(stage.StagePrefab(prefab, directory.Path().string(), kCollider));
  ASSERT_EQ(stage.GetActors().size(), 1);

  auto checkNativeCollider = [&] {
    auto* context = studio.GetMochiContext();
    auto* scene = context->CreateScene("native_rod_staging_test");
    MOCHI_DEFER(context->DestroyScene(scene));
    prefab::LoadShapes(prefab, directory.Path().string(), context, ErrorAssert{});
    auto const actors = prefab::AddToScene(prefab, scene, {}, ErrorAssert{});
    ASSERT_EQ(actors.Filter(ActorType::Rod).size(), 1);
    auto& draw = scene->GetDebugDraw();
    draw.Enable(true);
    draw.EnableFeature(draw.FindFeature("Point Cloud Collider"), true);
    auto const spheres = draw.GatherData().spheres;
    auto const& staged = stage.GetActors()[0];
    ASSERT_TRUE(staged.pointCloudCollider.has_value());
    auto const& collider = *staged.pointCloudCollider;
    auto const samples = ComputeRodColliderSamples(
        MakeConstSpan(collider.nodes),
        MakeConstSpan(collider.connectivity),
        collider.params.colliderSegmentElementType);
    ASSERT_EQ(samples.size(), spheres.positions.size());
    for (size_t i = 0; i < samples.size(); ++i) {
      auto const world = staged.worldTransform.TransformPoint(samples[i]);
      EXPECT_LT(Norm(world - spheres.positions[i]), 1e-5_r);
      EXPECT_NEAR(collider.params.radius, spheres.radii[i], 1e-6_r);
    }
  };
  checkNativeCollider();
  auto* colliderMesh = stage.GetActors()[0].pointCloudColliderMesh;
  ASSERT_NE(colliderMesh, nullptr);
  auto const initialBox = colliderMesh->GetAABB();

  rod.scale *= 0.5_r;
  rod.shape = {};
  rod.pointCloudCollider.radius *= 2_r;
  EXPECT_FALSE(stage.StagePrefab(prefab, directory.Path().string(), kCollider));
  EXPECT_EQ(stage.GetActors()[0].pointCloudColliderMesh, colliderMesh);
  checkNativeCollider();
  EXPECT_NE(initialBox.center, colliderMesh->GetAABB().center);

  auto const restBox = colliderMesh->GetAABB();
  DeformableMeshUpdate update;
  update.stagedIndex = 0;
  update.name = stage.GetActors()[0].name;
  update.worldTransform = stage.GetActors()[0].worldTransform;
  update.rodPose = stage.GetActors()[0].rod->pose;
  for (size_t i = 1; i < update.rodPose.nodes.size(); i += 3) {
    update.rodPose.nodes[i] += 0.4_r;
  }
  update.nodes = update.rodPose.nodes;
  auto const& converter = studio.GetEditorToRendererSpaceConverter();
  stage.ApplyDeformableMeshUpdates(Span<DeformableMeshUpdate const>{&update, 1}, converter);
  EXPECT_NE(restBox.center, colliderMesh->GetAABB().center);
  stage.ResetWorldTransforms(converter);
  EXPECT_EQ(restBox.center, colliderMesh->GetAABB().center);
  EXPECT_EQ(restBox.halfExtent, colliderMesh->GetAABB().halfExtent);

  rod.pointCloudCollider.colliderSegmentElementType.reset();
  EXPECT_TRUE(stage.StagePrefab(prefab, directory.Path().string(), kCollider));
  checkNativeCollider();
  rod.colliderType = ColliderType::None;
  EXPECT_TRUE(stage.StagePrefab(prefab, directory.Path().string(), kCollider));
  EXPECT_EQ(stage.GetActors()[0].pointCloudColliderMesh, nullptr);
  rod.colliderType = ColliderType::Auto;
  EXPECT_FALSE(stage.StagePrefab(prefab, directory.Path().string(), kCollider));
  EXPECT_NE(stage.GetActors()[0].pointCloudColliderMesh, nullptr);
  checkNativeCollider();

  // Reversing the nodes keeps their count, so only the reload's new data generation rebuilds.
  mesh.coordinates = {0.18_r, 0.06_r, 0_r, 0.1_r, 0_r, 0_r, 0_r, 0_r, 0_r};
  model::SaveToFile(model, path, FileFormat::JSON, ErrorAssert{});
  auto* asset = studio.GetAssetManager().LoadMochiModelAsset(stage.GetActors()[0].shape.modelFile);
  ASSERT_NE(asset, nullptr);
  ASSERT_TRUE(asset->ReloadFromDisk());
  EXPECT_TRUE(stage.StagePrefab(prefab, directory.Path().string(), kCollider));
  ASSERT_EQ(stage.GetActors().size(), 1);
  EXPECT_FALSE(stage.StagePrefab(prefab, directory.Path().string(), kCollider));
}

TEST(RodStagingTest, SimulatedRodsFollowTheirStagedIndicesWhateverTheirNames) {
  Initialize();
  MOCHI_DEFER(ShutDown());
  auto directory = CreateTempDirectory("studio_rod_sim_sync", ErrorAssert{});
  ModelData model;
  auto& mesh = model.mesh.emplace();
  mesh.nodesPerElement = 2;
  mesh.coordinates = {0_r, 0_r, 0_r, 0.1_r, 0_r, 0_r, 0.18_r, 0.06_r, 0_r};
  auto const path = (directory.Path() / "rod.mochi.json").string();
  model::SaveToFile(model, path, FileFormat::JSON, ErrorAssert{});
  prefab::ScenePrefab prefab;
  for (char const* name : {"rod", ""}) {
    auto& rod = prefab.actors.rod.push_back();
    rod.name = name;
    rod.shapeFile = path;
  }

  StagingStudio studio;
  SceneStage stage(&studio, "rod_sim_sync_test");
  stage.BindRenderScene(studio.RenderScene());
  stage.StagePrefab(prefab, directory.Path().string(), StageType::MochiModelOnly);
  ASSERT_EQ(stage.GetActors().size(), 2);
  auto* context = studio.GetMochiContext();
  auto* scene = context->CreateScene("rod_sim_sync_native");
  MOCHI_DEFER(context->DestroyScene(scene));
  prefab::LoadShapes(prefab, directory.Path().string(), context, ErrorAssert{});
  // Simulated under a prefab name the stage was not built with, so no simulated actor shares its
  // staged actor's name.
  prefab::PrefabParams params;
  params.name = "scene";
  auto const actors = prefab::AddToScene(prefab, scene, params, ErrorAssert{});
  ASSERT_EQ(actors.actors.size(), 2);

  auto const& converter = studio.GetEditorToRendererSpaceConverter();
  std::vector<DeformableMeshUpdate> updates(2);
  for (int i = 0; i < 2; ++i) {
    auto& actor = *actors.actors[i];
    auto const& staged = stage.GetActors()[i];
    EXPECT_NE(staged.name, actor.GetName());
    std::vector<real> displacements(staged.rod->restPose.nodes.size());
    std::vector<real> frameAxes(staged.rod->restPose.frameAxes.size());
    actor.GetRodPose(MakeSpan(displacements), MakeSpan(frameAxes), ErrorAssert{});
    displacements[1] += real(i + 1);
    actor.SetRodPose(MakeConstSpan(displacements), MakeConstSpan(frameAxes), ErrorAssert{});
    DeformableActorSimSync sync;
    ASSERT_TRUE(sync.Track(actor, staged.deformableSurfaces, i, staged.name));
    sync.Produce(actor, converter, updates[i]);
    sync.Untrack(scene);
  }
  stage.ApplyDeformableMeshUpdates(MakeConstSpan(updates), converter);
  for (int i = 0; i < 2; ++i) {
    auto const& rod = *stage.GetActors()[i].rod;
    EXPECT_NEAR(rod.pose.nodes[1] - rod.restPose.nodes[1], real(i + 1), 1e-5_r);
  }
}

// A unit square of two triangles: an open surface, as a shell's.
std::string SaveSquareSurface(std::filesystem::path const& directory) {
  ModelData model;
  auto& mesh = model.mesh.emplace();
  mesh.nodesPerElement = 3;
  mesh.coordinates = {0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 1_r, 1_r, 0_r, 0_r, 1_r, 0_r};
  mesh.connectivity = {0, 1, 2, 0, 2, 3};
  auto const path = (directory / "sheet.mochi.json").string();
  model::SaveToFile(model, path, FileFormat::JSON, ErrorAssert{});
  return path;
}

TEST(ShellStagingTest, ShellsStageTheirSurfaceAndColliderAndFollowTheirSimulation) {
  Initialize();
  MOCHI_DEFER(ShutDown());
  auto directory = CreateTempDirectory("studio_shell_staging", ErrorAssert{});
  prefab::ScenePrefab prefab;
  auto& shell = prefab.actors.shell.push_back();
  shell.name = "sheet";
  shell.shapeFile = SaveSquareSurface(directory.Path());
  shell.scale = {2_r, 2_r, 2_r};
  shell.pointCloudCollider.colliderTriangleElementType = ActorBoundaryElementType::P1Q3;

  StagingStudio studio;
  SceneStage stage(&studio, "shell_staging_test");
  stage.BindRenderScene(studio.RenderScene());
  ASSERT_TRUE(
      stage.StagePrefab(prefab, directory.Path().string(), StageType::SdfFallbackToMochiModel));
  ASSERT_EQ(stage.GetActors().size(), 1);
  auto const& staged = stage.GetActors()[0];
  EXPECT_EQ(staged.source, StagedActorSource::Shell);
  EXPECT_EQ(staged.sourceActorIndex, 0);
  EXPECT_EQ(staged.deformableSurfaces, DeformableSurfaces{});
  EXPECT_EQ(staged.deformableMeshVertexCount, 4);
  ASSERT_NE(staged.dynamicSolidMesh, nullptr);
  ASSERT_NE(staged.dynamicWireframeMesh, nullptr);
  EXPECT_EQ(staged.shape.sceneObject, staged.dynamicWireframeMesh);
  auto* asset = studio.GetAssetManager().LoadMochiModelAsset(staged.shape.modelFile);
  ASSERT_NE(asset, nullptr);
  EXPECT_FALSE(asset->IsClosed());

  auto* context = studio.GetMochiContext();
  auto* scene = context->CreateScene("native_shell_staging_test");
  MOCHI_DEFER(context->DestroyScene(scene));
  prefab::LoadShapes(prefab, directory.Path().string(), context, ErrorAssert{});
  auto const actors = prefab::AddToScene(prefab, scene, {}, ErrorAssert{});
  ASSERT_EQ(actors.Filter(ActorType::Shell).size(), 1);
  auto& actor = *actors.actors[0];
  // The staged collider spheres are the ones Mochi places.
  ASSERT_TRUE(staged.pointCloudCollider.has_value());
  ASSERT_NE(staged.pointCloudColliderMesh, nullptr);
  auto const& collider = *staged.pointCloudCollider;
  EXPECT_NEAR(collider.params.radius, 2_r * shell.pointCloudCollider.radius, 1e-6_r);
  auto& draw = scene->GetDebugDraw();
  draw.Enable(true);
  draw.EnableFeature(draw.FindFeature("Point Cloud Collider"), true);
  auto const spheres = draw.GatherData().spheres;
  auto const samples = ComputeShellColliderSamples(
      MakeConstSpan(collider.nodes),
      MakeConstSpan(collider.connectivity),
      collider.params.colliderTriangleElementType);
  ASSERT_EQ(samples.size(), spheres.positions.size());
  for (size_t i = 0; i < samples.size(); ++i) {
    EXPECT_LT(
        Norm(staged.worldTransform.TransformPoint(samples[i]) - spheres.positions[i]), 1e-5_r);
  }

  std::vector<real> displacements(12, 0_r);
  for (size_t i = 2; i < displacements.size(); i += 3) {
    displacements[i] = 0.5_r;
  }
  actor.SetDisplacements(MakeConstSpan(displacements), ErrorAssert{});
  DeformableActorSimSync sync;
  ASSERT_TRUE(sync.Track(actor, staged.deformableSurfaces, 0, staged.name));
  scene->Step(0.0);
  DeformableMeshUpdate update;
  auto const& converter = studio.GetEditorToRendererSpaceConverter();
  sync.Produce(actor, converter, update);
  sync.Untrack(scene);
  ASSERT_EQ(update.positions.size(), 12);
  ASSERT_EQ(update.nodes.size(), 12);

  auto const restBox = staged.dynamicSolidMesh->GetAABB();
  auto const restColliderBox = staged.pointCloudColliderMesh->GetAABB();
  stage.ApplyDeformableMeshUpdates(Span<DeformableMeshUpdate const>{&update, 1}, converter);
  EXPECT_NE(restBox.center, staged.dynamicSolidMesh->GetAABB().center);
  EXPECT_NE(restColliderBox.center, staged.pointCloudColliderMesh->GetAABB().center);
  stage.ResetWorldTransforms(converter);
  EXPECT_EQ(restBox.center, staged.dynamicSolidMesh->GetAABB().center);
  EXPECT_EQ(restColliderBox.center, staged.pointCloudColliderMesh->GetAABB().center);
}

TEST(ShellStagingTest, OnlyATriangleSurfaceStagesAsAShell) {
  Initialize();
  MOCHI_DEFER(ShutDown());
  auto directory = CreateTempDirectory("studio_shell_element_type", ErrorAssert{});
  ModelData polyline;
  auto& mesh = polyline.mesh.emplace();
  mesh.nodesPerElement = 2;
  mesh.coordinates = {0_r, 0_r, 0_r, 0.1_r, 0_r, 0_r};
  auto const polylinePath = (directory.Path() / "rod.mochi.json").string();
  model::SaveToFile(polyline, polylinePath, FileFormat::JSON, ErrorAssert{});
  prefab::ScenePrefab prefab;
  prefab.actors.shell.push_back().shapeFile = polylinePath;
  prefab.actors.rod.push_back().shapeFile = SaveSquareSurface(directory.Path());

  StagingStudio studio;
  SceneStage stage(&studio, "shell_element_type_test");
  stage.BindRenderScene(studio.RenderScene());
  stage.StagePrefab(prefab, directory.Path().string(), StageType::MochiModelOnly);
  EXPECT_TRUE(stage.IsEmpty());
}

TEST(ShellStagingTest, OnlyOpenModelsOfNonShellsAreAWatertightError) {
  Initialize();
  MOCHI_DEFER(ShutDown());
  auto directory = CreateTempDirectory("studio_shell_watertight", ErrorAssert{});
  std::string const square = SaveSquareSurface(directory.Path());
  prefab::ScenePrefab prefab;
  auto nested = std::make_shared<prefab::ScenePrefab>();
  nested->actors.shell.push_back().shapeFile = square;
  auto& reference = prefab.prefabs.push_back();
  reference.prefab = nested;
  reference.name = "nested";

  StagingStudio studio;
  SceneStage stage(&studio, "shell_watertight_test");
  stage.BindRenderScene(studio.RenderScene());
  // Remove the rigid's wireframe before the studio unloads its material.
  MOCHI_DEFER(stage.Clear());
  auto const watertightRow = [&] {
    stage.StagePrefab(prefab, directory.Path().string(), StageType::MochiModelOnly);
    StageStats const stats = ComputeStageStats(
        stage, studio.GetAssetManager(), studio.GetRendererToEditorSpaceConverter());
    auto const lines = StatsText().AddCollision(stats.collision).Lines();
    auto const row = std::ranges::find_if(
        lines, [](StatsText::Line const& line) { return line.text.starts_with("Watertight"); });
    EXPECT_NE(row, lines.end());
    return row != lines.end() ? *row : StatsText::Line{};
  };

  StatsText::Line const shellOnly = watertightRow();
  ASSERT_EQ(stage.GetActors().size(), 1);
  EXPECT_EQ(stage.GetActors()[0].source, StagedActorSource::NestedPrefab);
  EXPECT_TRUE(shellOnly.text.ends_with("No (1/1 Open Shells)")) << shellOnly.text;
  EXPECT_FALSE(shellOnly.error);

  prefab.actors.rigid.push_back().shapeFile = square;
  StatsText::Line const withRigid = watertightRow();
  EXPECT_TRUE(withRigid.text.ends_with("No (1/2 Open, 1/2 Open Shells)")) << withRigid.text;
  EXPECT_TRUE(withRigid.error);
}

} // namespace
