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

#include "rendering/soft_render_link.h"

#include "meshing/loop_subdivision_skinning.h"

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/quaternion.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/utils/mochi_model_utils.h>
#include <mochi_renderer/deformable_mesh.h>
#include <mochi_renderer/render_space.h>
#include <mochi_renderer/utils.h>

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace superdex::studio;
using mochi_renderer::DeformableMeshView;

namespace {

struct RenderMesh {
  std::vector<float> positions = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1};
  std::vector<int> indices = {0, 1, 2, 3, 4, 5, 3, 5, 6};

  [[nodiscard]] DeformableMeshView View() const {
    return {
        .restPositions = mochi::MakeConstSpan(positions),
        .triangleIndices = mochi::MakeConstSpan(indices)};
  }
};

RenderMesh RenderModel() {
  return {};
}

// Maps @p point from the actor frame back into the frame @p placement places it from.
mochi::Real3 Unplace(ModelPlacement const& placement, mochi::Real3 const& point) {
  return placement.transform.TransformPointInverse(point) / placement.scale;
}

// @p renderMesh authored as the Model Editor's embedded visual mesh: converted to Mochi's axes,
// placed by @p render and mapped back through @p shape.
mochi::MeshData Embedded(
    DeformableMeshView renderMesh,
    ModelPlacement const& render = {},
    ModelPlacement const& shape = {}) {
  mochi::CoordinateSpaceConverter const renderToMochi(
      mochi_renderer::RenderSpace(), mochi::CoordinateSpace::Default());
  mochi::MeshData mesh;
  mesh.nodesPerElement = 3;
  mesh.skinning.emplace();
  for (size_t i = 0; i < renderMesh.restPositions.size(); i += 3) {
    mochi::Real3 const point = Unplace(
        shape,
        render.transform.TransformPoint(
            render.scale *
            renderToMochi.TranslationToOutput(
                mochi::Real3{
                    renderMesh.restPositions[i],
                    renderMesh.restPositions[i + 1],
                    renderMesh.restPositions[i + 2]})));
    for (mochi::real const coordinate : point) {
      mesh.coordinates.push_back(coordinate);
    }
  }
  mesh.connectivity.assign(renderMesh.triangleIndices.begin(), renderMesh.triangleIndices.end());
  return mesh;
}

// A non-uniformly scaled, rotated and translated placement.
ModelPlacement Placement() {
  return {
      .scale = {2.0f, 0.5f, 1.5f},
      .transform = mochi::TransformRT(
          mochi::Quaternion::FromAxisAngle(
              mochi::Real3{0.0f, 0.0f, 1.0f}, std::numbers::pi_v<float> / 3.0f),
          mochi::Real3{0.3f, -0.2f, 1.0f})};
}

TEST(SoftRenderLinkTest, TheEmbeddedRenderModelIsLinked) {
  RenderMesh const renderMesh = RenderModel();
  RenderModelLink const link =
      CheckRenderModelLink(renderMesh.View(), Embedded(renderMesh.View()), {}, {});
  EXPECT_TRUE(link.linked) << link.reason;
  EXPECT_EQ(link.reason, "");
}

TEST(SoftRenderLinkTest, MatchingRenderAndShapePlacementsStayLinked) {
  RenderMesh const renderMesh = RenderModel();
  ModelPlacement const placement = Placement();
  RenderModelLink const link =
      CheckRenderModelLink(renderMesh.View(), Embedded(renderMesh.View()), placement, placement);
  EXPECT_TRUE(link.linked) << link.reason;
}

TEST(SoftRenderLinkTest, AnEmbeddingUnderDifferentPlacementsIsLinkedUnderThem) {
  RenderMesh const renderMesh = RenderModel();
  ModelPlacement const render = Placement();
  ModelPlacement const shape{.scale = {1.0f, 3.0f, 1.0f}};
  RenderModelLink const link = CheckRenderModelLink(
      renderMesh.View(), Embedded(renderMesh.View(), render, shape), render, shape);
  EXPECT_TRUE(link.linked) << link.reason;
}

TEST(SoftRenderLinkTest, RoundOffAtAFarPartsDistanceStaysLinked) {
  RenderMesh const renderMesh = RenderModel();
  ModelPlacement const render{
      .scale = {1e-3f, 1e-3f, 1e-3f},
      .transform = mochi::TransformRT(mochi::Real3{100.0f, -50.0f, 20.0f})};
  mochi::MeshData visualMesh = Embedded(renderMesh.View(), render);
  // One float step at the part's distance from the origin, as either file may round it.
  for (mochi::real& coordinate : visualMesh.coordinates) {
    coordinate = std::nextafter(coordinate, std::numeric_limits<mochi::real>::max());
  }
  RenderModelLink const link = CheckRenderModelLink(renderMesh.View(), visualMesh, render, {});
  EXPECT_TRUE(link.linked) << link.reason;
}

TEST(SoftRenderLinkTest, AMovedRenderModelIsNotLinked) {
  RenderMesh const renderMesh = RenderModel();
  ModelPlacement const moved{.transform = mochi::TransformRT(mochi::Real3{0.01f, 0.0f, 0.0f})};
  RenderModelLink const link =
      CheckRenderModelLink(renderMesh.View(), Embedded(renderMesh.View()), moved, {});
  EXPECT_FALSE(link.linked);
  EXPECT_NE(link.reason.find("offset or scale"), std::string::npos) << link.reason;
}

TEST(SoftRenderLinkTest, AnEditedRenderModelIsNotLinked) {
  RenderMesh renderMesh = RenderModel();
  mochi::MeshData const visualMesh = Embedded(renderMesh.View());
  renderMesh.positions[16] += 0.01f;
  EXPECT_FALSE(CheckRenderModelLink(renderMesh.View(), visualMesh, {}, {}).linked);
}

TEST(SoftRenderLinkTest, ADifferentVertexCountIsNotLinked) {
  RenderMesh const renderMesh = RenderModel();
  RenderMesh const fewer{.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0}, .indices = {0, 1, 2}};
  RenderModelLink const link =
      CheckRenderModelLink(fewer.View(), Embedded(renderMesh.View()), {}, {});
  EXPECT_FALSE(link.linked);
  EXPECT_NE(link.reason.find("has 3 vertices, but the visual mesh has 7"), std::string::npos)
      << link.reason;
}

TEST(SoftRenderLinkTest, DifferentTrianglesAreNotLinked) {
  RenderMesh renderMesh = RenderModel();
  mochi::MeshData const visualMesh = Embedded(renderMesh.View());
  renderMesh.indices = {0, 1, 2, 3, 4, 6, 4, 5, 6};
  RenderModelLink const link = CheckRenderModelLink(renderMesh.View(), visualMesh, {}, {});
  EXPECT_FALSE(link.linked);
  EXPECT_NE(link.reason.find("triangles"), std::string::npos) << link.reason;
}

TEST(SoftRenderLinkTest, NoVisualMeshIsNotLinked) {
  RenderMesh const renderMesh = RenderModel();
  RenderModelLink const link =
      CheckRenderModelLink(renderMesh.View(), mochi::MeshDataView{}, {}, {});
  EXPECT_FALSE(link.linked);
  EXPECT_NE(link.reason.find("no visual mesh"), std::string::npos) << link.reason;
}

TEST_IF(MOCHI_USE_HDF5, SoftRenderLinkTest, AnExportedNestedSoftActorKeepsItsRenderModelLinked) {
  using namespace mochi;
  test::ExpectOK error;
  auto const directory = CreateTempDirectory("soft_render_link_export", error);
  // A tetrahedron whose visual mesh is its own surface
  ModelData tet;
  tet.mesh.emplace();
  tet.mesh->nodesPerElement = 4;
  tet.mesh->coordinates = {0_r, 0_r, 0_r, 0.1_r, 0_r, 0_r, 0_r, 0.1_r, 0_r, 0_r, 0_r, 0.1_r};
  tet.mesh->connectivity = {0, 1, 2, 3};
  tet.constrainedNodes = {{0}};
  MeshData& visualMesh = tet.visualMesh.emplace();
  visualMesh.nodesPerElement = 3;
  visualMesh.coordinates = tet.mesh->coordinates;
  visualMesh.connectivity = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};
  visualMesh.skinning.emplace();
  visualMesh.skinning->weightsPerNode = 1;
  visualMesh.skinning->indices = {0, 1, 2, 3};
  visualMesh.skinning->weights = {1_r, 1_r, 1_r, 1_r};
  model_utils::SaveToFile(
      tet, (directory.Path() / "tet.mochi.json").string(), FileFormat::JSON, error);

  // A pad on a rotated, offset link, with its render model placed differently from its shape
  prefab::ScenePrefab authored;
  prefab::ArticulatedActorPrefab& skeleton = authored.actors.softSkinned.push_back().skeletonParams;
  skeleton.name = "bot";
  skeleton.joints.resize(2);
  skeleton.joints[0].type = ArticulatedJointType::Free;
  skeleton.joints[0].parentLinkFromJoint = TransformRT(Real3{0_r, 0.05_r, 0_r});
  skeleton.joints[1].type = ArticulatedJointType::Revolute;
  skeleton.joints[1].parentLinkFromJoint =
      TransformRT(Quaternion::RotationZ(0.7_r), Real3{0.1_r, 0_r, 0_r});
  skeleton.joints[1].axis = {0_r, 0_r, 1_r};
  skeleton.links.resize(2);
  for (int i = 0; i < 2; ++i) {
    skeleton.links[i].name = i == 0 ? "base" : "tip";
    skeleton.links[i].parentLink = i - 1;
    skeleton.links[i].shapeFile = "tet.mochi.json";
    skeleton.links[i].colliderType = ColliderType::None;
  }
  prefab::NestedSoftActorPrefab& pad = authored.actors.softSkinned[0].softParams.push_back();
  pad.name = "pad";
  pad.link = "tip";
  pad.shapeFile = "tet.mochi.json";
  pad.renderModelFile = "pad.glb";
  pad.scale = {1.5_r, 1.5_r, 1.5_r};
  pad.shapeRotation = Quaternion::RotationX(0.5_r);
  pad.shapeTranslation = {0.01_r, 0_r, 0_r};
  pad.renderModelScale = {2_r, 0.5_r, 1_r};
  pad.renderModelRotation = Quaternion::RotationZ(-0.3_r);
  pad.renderModelTranslation = {0_r, 0.02_r, 0_r};
  ModelPlacement const render = prefab::GetRenderModelPlacement(pad, 1_r);
  ModelPlacement const shape = prefab::GetShapePlacement(pad, 1_r);
  CoordinateSpaceConverter const mochiToRender(
      CoordinateSpace::Default(), mochi_renderer::RenderSpace());
  RenderMesh renderMesh{.positions = {}, .indices = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3}};
  for (size_t i = 0; i < visualMesh.coordinates.size(); i += 3) {
    Real3 const point = mochiToRender.TranslationToOutput(Unplace(
        render,
        shape.transform.TransformPoint(
            shape.scale *
            Real3{
                visualMesh.coordinates[i],
                visualMesh.coordinates[i + 1],
                visualMesh.coordinates[i + 2]})));
    renderMesh.positions.insert(renderMesh.positions.end(), point.begin(), point.end());
  }
  ASSERT_TRUE(CheckRenderModelLink(renderMesh.View(), visualMesh, render, shape).linked);

  // Export the scene, then place the render model as the bot editor's export does
  auto const authoredPath = (directory.Path() / "bot.mochi_scene").string();
  prefab::SaveToJsonFile(authored, authoredPath, error);
  Context* const context = CreateContext(0);
  MOCHI_DEFER(DestroyContext(context));
  Scene* const scene = context->CreateScene("soft render link export");
  prefab::AddToScene(
      prefab::LoadFromFile(authoredPath, directory.Path().string(), context, error), scene, error);
  auto const exportDir = directory.Path() / "export";
  prefab::ExportScene(scene, "bot", exportDir.string(), error);
  auto const exportedPath = exportDir / "bot" / "bot.mochi_scene";
  prefab::ScenePrefab const exported =
      prefab::LoadFromFile(exportedPath.string(), exportDir.string(), context, error);
  ASSERT_EQ(isize(exported.actors.softSkinned), 1);
  prefab::NestedSoftActorPrefab exportedPad = exported.actors.softSkinned[0].softParams[0];
  ModelData const exportedModel = model_utils::LoadFromFile(
      (exportedPath.parent_path() / exportedPad.shapeFile.c_str()).string(), error);
  PlaceExportedRenderModel(pad, exportedPad);

  RenderModelLink const link = CheckRenderModelLink(
      renderMesh.View(),
      exportedModel.visualMesh.has_value() ? MeshDataView(*exportedModel.visualMesh)
                                           : MeshDataView{},
      prefab::GetRenderModelPlacement(exportedPad, 1_r),
      prefab::GetShapePlacement(exportedPad, 1_r));
  EXPECT_TRUE(link.linked) << link.reason;
}

// The Model Editor saves an Embed Visual Mesh stage's output as a .glb of its mesh, vertex for
// vertex, in renderer space. Saved from a Loop subdivision, the .glb is the visual mesh, crease
// copies and all, while the surface it subdivides is not.
TEST(SoftRenderLinkTest, ASavedLoopSubdividedVisualMeshIsLinked) {
  // A sheet folded along its middle column, as a shell's triangle surface.
  mochi::MeshData host;
  host.nodesPerElement = 3;
  for (float const y : {0.0f, 1.0f, 2.0f}) {
    for (float const coordinate : {0.0f, y, 1.0f, 0.0f, y, 0.0f, 1.0f, y, 0.0f}) {
      host.coordinates.push_back(coordinate);
    }
  }
  host.connectivity = {0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 3, 4, 7, 3, 7, 6, 4, 5, 8, 4, 8, 7};
  mochi::MeshData const visualMesh = GenerateLoopSubdivisionSkinMesh(
      host, {.numLevels = 2, .creaseAngle = 45.0f, .splitCreases = true}, mochi::test::ExpectOK{});
  mochi::TempDirCleanup const dir =
      mochi::CreateTempDirectory("soft_render_link_test", mochi::test::ExpectOK{});
  mochi::CoordinateSpaceConverter const mochiToRender(
      mochi::CoordinateSpace::Default(), mochi_renderer::RenderSpace());
  auto const saveAndReload = [&](mochi::MeshData const& mesh, char const* name) {
    mochi_renderer::MeshSection section;
    for (int node = 0; node < mesh.GetNumNodes(); ++node) {
      mochi::Real3 const p = mochiToRender.TranslationToOutput(
          mochi::Real3{
              mesh.coordinates[3 * node],
              mesh.coordinates[3 * node + 1],
              mesh.coordinates[3 * node + 2]});
      section.positions.insert(section.positions.end(), p.begin(), p.end());
    }
    section.indices.assign(mesh.connectivity.begin(), mesh.connectivity.end());
    std::string const path = (dir.Path() / name).string();
    EXPECT_TRUE(mochi_renderer::WriteGlbToFile(path.c_str(), {section}));
    std::vector<mochi_renderer::MeshSection> sections =
        mochi_renderer::ReadGlbFromFile(path.c_str());
    EXPECT_EQ(sections.size(), 1u);
    return sections.empty() ? mochi_renderer::MeshSection{} : std::move(sections.front());
  };
  auto const view = [](mochi_renderer::MeshSection const& section) {
    return DeformableMeshView{
        .restPositions = mochi::MakeConstSpan(section.positions),
        .triangleIndices = mochi::MakeConstSpan(section.indices)};
  };

  mochi_renderer::MeshSection const subdivided = saveAndReload(visualMesh, "visual.glb");
  mochi_renderer::MeshSection const unsubdivided = saveAndReload(host, "host.glb");

  RenderModelLink const link = CheckRenderModelLink(view(subdivided), visualMesh, {}, {});
  EXPECT_TRUE(link.linked) << link.reason;
  EXPECT_FALSE(CheckRenderModelLink(view(unsubdivided), visualMesh, {}, {}).linked);
}

} // namespace
