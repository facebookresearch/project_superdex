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

// Runs processing pipelines headlessly (app/process_command.h) on a cube written by the test, and
// checks the files they export. The SDF and tetrahedral stages need the superdex_mesh_cli helper,
// which the test target points SUPERDEX_MESH_CLI_PATH at.

#include "app/process_command.h"
#include "meshing/processing_modifiers/processing_mesh_utils.h"
#include "meshing/processing_modifiers/processing_serialization.h"

#include <mochi_core/geometry/model_data.h>
#include <mochi_core/geometry/model_utils.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_mesh/tetrahedralization.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/utils/mochi_model_utils.h>
#include <mochi_renderer/render_space.h>
#include <mochi_renderer/utils.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace superdex::studio;
namespace fs = std::filesystem;

namespace {

constexpr float kHalfSide = 0.05f; // a 10 cm cube centered on the origin
constexpr int kCubeTriangles = 12;
constexpr double kFileSizeEstimateTolerance = 0.1;

// The cube's corners, indexed as bit 0 = x, 1 = y, 2 = z.
constexpr std::array<std::array<float, 3>, 8> kCorner{{
    {-kHalfSide, -kHalfSide, -kHalfSide},
    {kHalfSide, -kHalfSide, -kHalfSide},
    {-kHalfSide, kHalfSide, -kHalfSide},
    {kHalfSide, kHalfSide, -kHalfSide},
    {-kHalfSide, -kHalfSide, kHalfSide},
    {kHalfSide, -kHalfSide, kHalfSide},
    {-kHalfSide, kHalfSide, kHalfSide},
    {kHalfSide, kHalfSide, kHalfSide},
}};

// The cube's sides (-x, +x, -y, +y, -z, +z) as outward-wound corner quads.
constexpr std::array<std::array<int, 4>, 6> kSide{{
    {0, 4, 6, 2},
    {1, 3, 7, 5},
    {0, 1, 5, 4},
    {2, 6, 7, 3},
    {0, 2, 3, 1},
    {4, 5, 7, 6},
}};

// Writes a binary STL of the cube, outward-wound.
void WriteCubeStl(
    fs::path const& path,
    std::array<float, 3> const& center = std::array<float, 3>{}) {
  fs::create_directories(path.parent_path());
  auto corner = kCorner;
  for (auto& position : corner) {
    for (int axis = 0; axis < 3; ++axis) {
      position[axis] += center[axis];
    }
  }
  std::ofstream out(path, std::ios::binary);
  std::array<char, 80> const header{};
  out.write(header.data(), header.size());
  uint32_t const count = kCubeTriangles;
  out.write(reinterpret_cast<char const*>(&count), sizeof(count));
  auto writeTriangle = [&](int a, int b, int c) {
    std::array<float, 3> const normal{};
    out.write(reinterpret_cast<char const*>(normal.data()), sizeof(normal));
    for (int const i : {a, b, c}) {
      out.write(reinterpret_cast<char const*>(corner[i].data()), sizeof(corner[i]));
    }
    uint16_t const attribute = 0;
    out.write(reinterpret_cast<char const*>(&attribute), sizeof(attribute));
  };
  for (auto const& quad : kSide) {
    writeTriangle(quad[0], quad[1], quad[2]);
    writeTriangle(quad[0], quad[2], quad[3]);
  }
}

// Writes the cube as a .glb of two primitives, the x sides and the other four, each with its own
// copy of the corners, as a render model split by material would be. Returns the primitives.
std::vector<mochi_renderer::MeshSection> WriteCubeGlb(fs::path const& path) {
  fs::create_directories(path.parent_path());
  std::vector<mochi_renderer::MeshSection> primitives(2);
  for (mochi_renderer::MeshSection& primitive : primitives) {
    for (auto const& corner : kCorner) {
      primitive.positions.insert(primitive.positions.end(), corner.begin(), corner.end());
    }
  }
  for (std::size_t s = 0; s < kSide.size(); ++s) {
    auto const& quad = kSide[s];
    std::vector<int>& indices = primitives[s < 2 ? 0 : 1].indices;
    indices.insert(indices.end(), {quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]});
  }
  EXPECT_TRUE(mochi_renderer::WriteGlbToFile(path.string().c_str(), primitives));
  return primitives;
}

// A pipeline: a CAD source, a mesh export, and an SDF export with 1 cm voxels. The mesh export
// passes its input on; the SDF export's own output is the SDF's reconstructed surface.
void WritePipeline(fs::path const& path, std::string const& source) {
  fs::create_directories(path.parent_path());
  std::ofstream(path) << R"({
  "version": 1,
  "modifiers": [
    )" << source << R"(,
    {"modifier": "Export Mesh File", "method": "Mesh File", "enabled": true, "collapsed": true,
     "properties": {"color": [0.2, 0.4, 0.6]}},
    {"modifier": "Export Mochi Model", "method": "SDF", "enabled": true, "collapsed": true,
     "properties": {"sdf": {"resolutionMode": "Explicit", "resolutionDelta": [0.01, 0.01, 0.01],
                            "boundaryPaddingDist": 0.01, "minGridResolution": [6, 6, 6]}}}
  ]
})";
}

constexpr char const* kSourceFromModelViewer =
    R"({"modifier": "Source from CAD Model", "method": "From Model Viewer", "enabled": true,
        "collapsed": true, "properties": {}})";

// Coarse, so the cube meshes quickly, and reordered for locality, as a new Tetrahedralize is.
constexpr char const* kTetrahedralize =
    R"({"modifier": "Tetrahedralize", "method": "Delaunay Refinement", "enabled": true,
        "collapsed": true, "properties": {"edgeSize": 0.5, "reorderForLocality": true}})";

// Coarse, as kTetrahedralize. It doesn't store reorderForLocality, so it keeps the mesher's
// numbering.
constexpr char const* kConstrainedTetrahedralize =
    R"({"modifier": "Tetrahedralize", "method": "Constrained Delaunay", "enabled": true,
        "collapsed": true, "properties": {"edgeSize": 0.5}})";

constexpr char const* kExtractSurface =
    R"({"modifier": "Extract Surface", "method": "Boundary", "enabled": true, "collapsed": true,
        "properties": {}})";

constexpr char const* kMakeWatertight =
    R"({"modifier": "Refine Mesh", "method": "Make Watertight", "enabled": true,
        "collapsed": true, "properties": {}})";

// Embed the source surface (the cube) as the contact skin or the visual mesh.
constexpr char const* kEmbedSourceAsContactSkin =
    R"({"modifier": "Embed Contact Skin", "method": "Upstream Surface", "enabled": true,
        "collapsed": true, "properties": {"referenceIndex": 0}})";

constexpr char const* kEmbedSourceAsVisualMesh =
    R"({"modifier": "Embed Visual Mesh", "method": "Upstream Surface", "enabled": true,
        "collapsed": true, "properties": {"referenceIndex": 0}})";

constexpr char const* kRenderSourceFromModelViewer =
    R"({"modifier": "Source from Render Model", "method": "From Model Viewer", "enabled": true,
        "collapsed": true, "properties": {}})";

constexpr char const* kSdfExport =
    R"({"modifier": "Export Mochi Model", "method": "SDF", "enabled": true, "collapsed": true,
        "properties": {"sdf": {"resolutionMode": "Explicit", "resolutionDelta": [0.01, 0.01, 0.01],
                               "boundaryPaddingDist": 0.01, "minGridResolution": [6, 6, 6]}}})";

constexpr char const* kZeroAxisSrt =
    R"({"modifier": "Apply SRT Transformation", "method": "SRT Transform", "enabled": true,
        "collapsed": true, "properties": {"scale": [1, 0, 1]}})";

constexpr char const* kMirroredSrt =
    R"({"modifier": "Apply SRT Transformation", "method": "SRT Transform", "enabled": true,
        "collapsed": true, "properties": {"scale": [-2, 1, 1]}})";

constexpr char const* kTranslatedSrt =
    R"({"modifier": "Apply SRT Transformation", "method": "SRT Transform", "enabled": true,
        "collapsed": true, "properties": {"translation": [0.01, 0.02, 0.03]}})";

// The translation is outside the range of float, so loading the properties fails.
constexpr char const* kOutOfRangeSrt =
    R"({"modifier": "Apply SRT Transformation", "method": "SRT Transform", "enabled": true,
        "collapsed": true, "properties": {"translation": [1e39, 0, 0]}})";

constexpr char const* kNoSdfExport =
    R"({"modifier": "Export Mochi Model", "method": "SDF", "enabled": true, "collapsed": true,
        "properties": {"bakeSdf": false}})";

constexpr char const* kMochiSourceFromModelViewer =
    R"({"modifier": "Source from Mochi Model", "method": "From Model Viewer", "enabled": true,
        "collapsed": true, "properties": {}})";

// Doubles the size and moves by renderer-space (0.01, 0.02, 0.03), which is Mochi-space
// (0.01, -0.03, 0.02).
constexpr char const* kScaledAndTranslatedSrt =
    R"({"modifier": "Apply SRT Transformation", "method": "SRT Transform", "enabled": true,
        "collapsed": true, "properties": {"scale": [2, 2, 2], "translation": [0.01, 0.02, 0.03]}})";

constexpr char const* kRodExport =
    R"({"modifier": "Export Mochi Model", "method": "SDF", "enabled": true, "collapsed": true,
        "properties": {"exportPath": "rod_out.mochi.h5"}})";

// Writes a pipeline of @p modifiers, each a JSON object, in order.
void WriteModifiers(fs::path const& path, std::vector<std::string> const& modifiers) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path);
  out << R"({"version": 1, "modifiers": [)";
  for (std::size_t i = 0; i < modifiers.size(); ++i) {
    out << (i > 0 ? ",\n" : "\n") << modifiers[i];
  }
  out << "]}";
}

mochi::Real3 NodePosition(mochi::MeshData const& mesh, int node) {
  return {
      mesh.coordinates[3 * node], mesh.coordinates[3 * node + 1], mesh.coordinates[3 * node + 2]};
}

mochi::real TetSignedVolume(mochi::MeshData const& mesh, int tet) {
  int const* const nodes = &mesh.connectivity[4 * tet];
  mochi::Real3 const origin = NodePosition(mesh, nodes[0]);
  return mochi::Dot(
             NodePosition(mesh, nodes[1]) - origin,
             mochi::Cross(
                 NodePosition(mesh, nodes[2]) - origin, NodePosition(mesh, nodes[3]) - origin)) /
      mochi::real{6};
}

// A rod centerline in Mochi space, with authored frame axes and a tubular contact skin.
mochi::ModelData RodModel() {
  mochi::ModelData model;
  model.mesh.emplace();
  model.mesh->nodesPerElement = 2;
  for (mochi::real const coordinate : {0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.2f, 0.05f, 0.0f}) {
    model.mesh->coordinates.push_back(coordinate);
  }
  model.mesh->connectivity = {0, 1, 1, 2};
  model.elementFrameAxes = mochi::DynamicArray<mochi::real>{0, 0, 1, 0, 0, 1};
  model.contactSkinMesh = mochi::model::GenerateTubularSkinMesh(
      mochi::Unflatten<mochi::Real3 const>(mochi::MakeConstSpan(model.mesh->coordinates)),
      mochi::Unflatten<mochi::Real3 const>(mochi::MakeConstSpan(*model.elementFrameAxes)),
      /*isClosedLoop=*/false,
      0.01f,
      4,
      mochi::test::ExpectOK{});
  return model;
}

// A 3x3 grid of nodes, 5 cm apart, folded by 90 degrees along its middle column: an open shell
// surface with a crease, in Mochi space.
mochi::ModelData FoldedSheetModel() {
  mochi::ModelData model;
  model.mesh.emplace();
  model.mesh->nodesPerElement = 3;
  for (int row = 0; row < 3; ++row) {
    float const y = 0.05f * static_cast<float>(row);
    for (float const coordinate : {0.0f, y, 0.05f, 0.0f, y, 0.0f, 0.05f, y, 0.0f}) {
      model.mesh->coordinates.push_back(coordinate);
    }
  }
  for (int row = 0; row < 2; ++row) {
    for (int column = 0; column < 2; ++column) {
      int const n = 3 * row + column;
      for (int const node : {n, n + 1, n + 4, n, n + 4, n + 3}) {
        model.mesh->connectivity.push_back(node);
      }
    }
  }
  return model;
}

class ProcessCommandTest : public ::testing::Test {
 protected:
  static void ExpectCubeSdf(mochi::ModelData const& model, mochi::Int3 const& expectedDims) {
    ASSERT_TRUE(model.sdf.has_value());
    EXPECT_EQ(model.sdf->dims, expectedDims);
    std::size_t const expectedValueCount = static_cast<std::size_t>(expectedDims[0]) *
        static_cast<std::size_t>(expectedDims[1]) * static_cast<std::size_t>(expectedDims[2]);
    ASSERT_EQ(model.sdf->values.size(), expectedValueCount);
    auto const [lowest, highest] =
        std::minmax_element(model.sdf->values.begin(), model.sdf->values.end());
    EXPECT_LT(*lowest, -0.8f * kHalfSide); // deep inside, near the center
    EXPECT_GT(*highest, 0.0f); // the padding outside
  }

  // Checks the .mochi.h5 holds the triangle cube and its grid SDF.
  static void ExpectCubeModel(fs::path const& path, mochi::Int3 const& expectedDims) {
    mochi::Error error;
    mochi::ModelData const model = mochi::model_utils::LoadFromFile(path.string(), error);
    ASSERT_TRUE(error.IsOK()) << error.GetDescription();
    ASSERT_TRUE(model.mesh.has_value());
    EXPECT_EQ(model.mesh->nodesPerElement, 3);
    EXPECT_EQ(model.mesh->GetNumElements(), kCubeTriangles);
    ExpectCubeSdf(model, expectedDims);
  }

  static int GlbTriangles(fs::path const& path) {
    int triangles = 0;
    for (mochi_renderer::MeshSection const& section :
         mochi_renderer::ReadGlbFromFile(path.string().c_str())) {
      triangles += static_cast<int>(section.indices.size() / 3);
    }
    return triangles;
  }

  mochi::TempDirCleanup _rootCleanup =
      mochi::CreateTempDirectory("process_command_test", mochi::test::ExpectOK{});
  fs::path _root = _rootCleanup.Path();
};

} // namespace

TEST_F(ProcessCommandTest, ExportsNextToTheAssetThatOwnsThePipeline) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WritePipeline(pipeline, kSourceFromModelViewer);

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
  EXPECT_TRUE(fs::equivalent(report.slots.cadPath, _root / "cad" / "cube.stl"));
  ASSERT_EQ(report.stages.size(), 3u);
  EXPECT_EQ(report.stages[0].triangles, kCubeTriangles);
  EXPECT_TRUE(fs::equivalent(report.stages[1].exportedPath, _root / "render" / "cube.glb"));
  ASSERT_TRUE(report.stages[2].sdfGrid.has_value());
  EXPECT_TRUE(fs::equivalent(report.stages[2].exportedPath, _root / "collision" / "cube.mochi.h5"));
  ExpectCubeModel(_root / "collision" / "cube.mochi.h5", *report.stages[2].sdfGrid);
  EXPECT_EQ(GlbTriangles(_root / "render" / "cube.glb"), kCubeTriangles);
}

TEST_F(ProcessCommandTest, NoSdfExportOfATriangleMeshWritesOnlyTheMesh) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(pipeline, {kSourceFromModelViewer, kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
  fs::path const modelPath = _root / "collision" / "cube.mochi.h5";
  ASSERT_EQ(report.stages.size(), 2u);
  EXPECT_EQ(report.stages[0].triangles, kCubeTriangles);
  EXPECT_EQ(report.stages[1].triangles, kCubeTriangles);
  EXPECT_TRUE(fs::equivalent(report.stages[1].exportedPath, modelPath));
  EXPECT_FALSE(report.stages[1].tetMesh.has_value());
  mochi::ModelData const model = mochi::model_utils::LoadFromFile(modelPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  EXPECT_EQ(model.mesh->nodesPerElement, 3);
  EXPECT_EQ(model.mesh->GetNumElements(), kCubeTriangles);
  EXPECT_FALSE(model.sdf.has_value());
}

TEST_F(ProcessCommandTest, ShippedSoftModelPresetProducesASoftActorAndAccurateVtkEstimate) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  char const* const presetsDir = std::getenv("SUPERDEX_STUDIO_PRESETS_PATH");
  ASSERT_NE(presetsDir, nullptr);
  fs::path const preset = fs::path(presetsDir) / "STEP_to_Soft_Mochi_Model.json";
  ASSERT_TRUE(fs::is_regular_file(preset));

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = preset.string(),
       .slots = {.cadPath = (_root / "cad" / "cube.stl").string()}},
      error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 6u);
  for (ProcessStageReport const& stage : report.stages) {
    EXPECT_TRUE(stage.succeeded) << stage.label << ": " << stage.error;
  }
  for (std::size_t stage = 0; stage < 4; ++stage) {
    EXPECT_GT(report.stages[stage].triangles, 0) << report.stages[stage].label;
    EXPECT_FALSE(report.stages[stage].tetMesh.has_value()) << report.stages[stage].label;
  }
  ASSERT_TRUE(report.stages[4].tetMesh.has_value());
  EXPECT_EQ(report.stages[5].tetMesh, report.stages[4].tetMesh);
  fs::path const modelPath = _root / "collision" / "cube.mochi.h5";
  EXPECT_TRUE(fs::equivalent(report.stages[5].exportedPath, modelPath));

  mochi::ModelData const model = mochi::model_utils::LoadFromFile(modelPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  EXPECT_EQ(model.mesh->nodesPerElement, 4);
  EXPECT_EQ(model.mesh->GetNumElements(), (*report.stages[4].tetMesh)[1]);
  EXPECT_FALSE(model.sdf.has_value());

  mochi::Context* const context = mochi::CreateContext(0);
  MOCHI_DEFER(mochi::DestroyContext(context));
  mochi::Scene* const scene = context->CreateScene("preset_tetrahedral_export");
  MOCHI_DEFER(context->DestroyScene(scene));
  mochi::SoftActorParams params;
  params.shape = context->LoadShapeFromFile(modelPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  MOCHI_DEFER(context->ReleaseShape(params.shape));
  EXPECT_NE(scene->CreateSoftActor(params, error), nullptr);
  EXPECT_TRUE(error.IsOK()) << error.GetDescription();

  fs::path const vtkPath = _root / "cube.vtk";
  processing::WriteVtkFile(vtkPath.string(), *model.mesh, error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  auto const actualSize = static_cast<double>(fs::file_size(vtkPath));
  auto const estimatedSize = static_cast<double>(processing::EstimateVtkSizeBytes(*model.mesh));
  EXPECT_NEAR(estimatedSize, actualSize, kFileSizeEstimateTolerance * actualSize)
      << "estimated " << estimatedSize << " bytes for a " << actualSize << "-byte file";
}

TEST_F(ProcessCommandTest, ZeroAxisSrtFailsOnlyForTetrahedralMeshes) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const surfacePipeline = _root / "surface" / "cube.StudioProcessing.json";
  WriteModifiers(surfacePipeline, {kSourceFromModelViewer, kZeroAxisSrt});
  fs::path const tetPipeline = _root / "tet" / "cube.StudioProcessing.json";
  WriteModifiers(tetPipeline, {kSourceFromModelViewer, kTetrahedralize, kZeroAxisSrt});
  PipelineModelSlots const slots{.cadPath = (_root / "cad" / "cube.stl").string()};

  mochi::Error surfaceError;
  ProcessReport const surface = RunProcessingPipeline(
      {.pipelinePath = surfacePipeline.string(), .slots = slots}, surfaceError);
  mochi::Error tetError;
  ProcessReport const tet =
      RunProcessingPipeline({.pipelinePath = tetPipeline.string(), .slots = slots}, tetError);

  ASSERT_TRUE(surfaceError.IsOK()) << surfaceError.GetDescription();
  ASSERT_TRUE(tetError.IsOK()) << tetError.GetDescription();
  ASSERT_TRUE(surface.succeeded);
  ASSERT_EQ(surface.stages.size(), 2u);
  EXPECT_TRUE(surface.stages[1].succeeded);
  EXPECT_EQ(surface.stages[1].triangles, kCubeTriangles);
  EXPECT_FALSE(tet.succeeded);
  ASSERT_EQ(tet.stages.size(), 3u);
  EXPECT_TRUE(tet.stages[1].succeeded);
  EXPECT_FALSE(tet.stages[2].succeeded);
  EXPECT_NE(tet.stages[2].error.find("finite, nonzero"), std::string::npos) << tet.stages[2].error;
}

TEST_F(ProcessCommandTest, OutOfRangeTetSrtFailsItsStage) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(pipeline, {kSourceFromModelViewer, kTetrahedralize, kOutOfRangeSrt});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 3u);
  EXPECT_TRUE(report.stages[1].succeeded);
  EXPECT_FALSE(report.stages[2].succeeded);
  EXPECT_NE(
      report.stages[2].error.find("translation/0: Number 1e+39 is outside the range of float"),
      std::string::npos)
      << report.stages[2].error;
}

TEST_F(ProcessCommandTest, MirroredTetSrtRestoresPositiveOrientation) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(pipeline, {kSourceFromModelViewer, kTetrahedralize, kMirroredSrt, kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 4u);
  ASSERT_TRUE(report.stages[2].tetMesh.has_value());
  mochi::ModelData const model =
      mochi::model_utils::LoadFromFile((_root / "collision" / "cube.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  ASSERT_EQ(model.mesh->nodesPerElement, 4);
  mochi::real maxAbsX = 0;
  for (int tet = 0; tet < model.mesh->GetNumElements(); ++tet) {
    EXPECT_GT(TetSignedVolume(*model.mesh, tet), mochi::real{0}) << "tetrahedron " << tet;
  }
  for (int node = 0; node < model.mesh->GetNumNodes(); ++node) {
    maxAbsX = std::max(maxAbsX, std::abs(NodePosition(*model.mesh, node)[0]));
  }
  EXPECT_NEAR(maxAbsX, 2 * kHalfSide, 1e-5f);
}

TEST_F(ProcessCommandTest, NoSdfExportEmbedsAContactSkinInTheTetMesh) {
  std::array<float, 3> const center{0.01f, 0.02f, 0.03f};
  WriteCubeStl(_root / "cad" / "cube.stl", center);
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(
      pipeline, {kSourceFromModelViewer, kTetrahedralize, kEmbedSourceAsContactSkin, kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
  fs::path const modelPath = _root / "collision" / "cube.mochi.h5";
  mochi::ModelData const model = mochi::model_utils::LoadFromFile(modelPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  EXPECT_EQ(model.mesh->nodesPerElement, 4);
  ASSERT_TRUE(model.contactSkinMesh.has_value());
  EXPECT_EQ(model.contactSkinMesh->GetNumElements(), kCubeTriangles);
  ASSERT_TRUE(model.contactSkinMesh->skinning.has_value());
  EXPECT_EQ(
      model.contactSkinMesh->skinning->indices.size(),
      4 * static_cast<std::size_t>(model.contactSkinMesh->GetNumNodes()));
  for (int axis = 0; axis < 3; ++axis) {
    mochi::real lowest = std::numeric_limits<mochi::real>::max();
    mochi::real highest = std::numeric_limits<mochi::real>::lowest();
    for (int node = 0; node < model.contactSkinMesh->GetNumNodes(); ++node) {
      mochi::real const coordinate = NodePosition(*model.contactSkinMesh, node)[axis];
      lowest = std::min(lowest, coordinate);
      highest = std::max(highest, coordinate);
    }
    EXPECT_NEAR((lowest + highest) / 2, center[axis], 1e-6f);
  }
  mochi::ModelData meshOnly = model;
  meshOnly.contactSkinMesh.reset();
  EXPECT_GT(
      processing::EstimateMochiH5SizeBytes(model), processing::EstimateMochiH5SizeBytes(meshOnly));

  mochi::Context* const context = mochi::CreateContext(0);
  MOCHI_DEFER(mochi::DestroyContext(context));
  mochi::Scene* const scene = context->CreateScene("contact_skin_export");
  MOCHI_DEFER(context->DestroyScene(scene));
  mochi::SoftActorParams params;
  params.shape = context->LoadShapeFromFile(modelPath.string(), error);
  params.useContactSkin = true;
  MOCHI_DEFER(context->ReleaseShape(params.shape));
  EXPECT_NE(scene->CreateSoftActor(params, error), nullptr);
  EXPECT_TRUE(error.IsOK()) << error.GetDescription();
}

// The usual soft-model pipeline: the wrapped surface, embedded in the tetrahedral mesh that fills
// it, as its contact skin.
TEST_F(ProcessCommandTest, AWrappedSurfaceIsEmbeddedInItsTetrahedralization) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kSourceFromModelViewer,
       R"({"modifier": "Wrap Mesh", "method": "Alpha Wrap", "enabled": true, "collapsed": true,
           "properties": {}})",
       R"({"modifier": "Tetrahedralize", "method": "Delaunay Refinement", "enabled": true,
           "collapsed": true, "properties": {"reorderForLocality": true}})",
       R"({"modifier": "Embed Contact Skin", "method": "Upstream Surface", "enabled": true,
           "collapsed": true, "properties": {"referenceIndex": 1}})",
       kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  for (ProcessStageReport const& stage : report.stages) {
    EXPECT_TRUE(stage.succeeded) << stage.label << ": " << stage.error;
  }
  mochi::ModelData const model =
      mochi::model_utils::LoadFromFile((_root / "collision" / "cube.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(model.contactSkinMesh.has_value());
}

TEST_F(ProcessCommandTest, SdfExportEmbedsAContactSkinInTheTetMesh) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(
      pipeline, {kSourceFromModelViewer, kTetrahedralize, kEmbedSourceAsContactSkin, kSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  mochi::ModelData const model =
      mochi::model_utils::LoadFromFile((_root / "collision" / "cube.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(model.sdf.has_value());
  EXPECT_TRUE(model.contactSkinMesh.has_value());
}

TEST_F(ProcessCommandTest, AnSrtBelowAnEmbedIsRejected) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kSourceFromModelViewer,
       kTetrahedralize,
       kEmbedSourceAsContactSkin,
       kTranslatedSrt,
       kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 5u);
  EXPECT_TRUE(report.stages[2].succeeded) << report.stages[2].error;
  EXPECT_FALSE(report.stages[3].succeeded);
  EXPECT_NE(report.stages[3].error.find("embedded"), std::string::npos) << report.stages[3].error;
}

TEST_F(ProcessCommandTest, AContactSkinAndAVisualMeshAreEmbeddedTogether) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kSourceFromModelViewer,
       kTetrahedralize,
       kEmbedSourceAsContactSkin,
       kEmbedSourceAsVisualMesh,
       kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  mochi::ModelData const model =
      mochi::model_utils::LoadFromFile((_root / "collision" / "cube.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  ASSERT_TRUE(model.contactSkinMesh.has_value());
  ASSERT_TRUE(model.visualMesh.has_value());
  EXPECT_EQ(model.visualMesh->coordinates, model.contactSkinMesh->coordinates);
  // Each node of an embedded mesh is the weighted sum of the tetrahedral nodes it is skinned to,
  // which renumbering the tetrahedral mesh after embedding would break.
  for (mochi::MeshData const* embedded : {&*model.contactSkinMesh, &*model.visualMesh}) {
    ASSERT_TRUE(embedded->skinning.has_value());
    mochi::SkinningData const& skinning = *embedded->skinning;
    for (int node = 0; node < embedded->GetNumNodes(); ++node) {
      mochi::Real3 skinned{};
      for (int k = node * skinning.weightsPerNode; k < (node + 1) * skinning.weightsPerNode; ++k) {
        skinned += skinning.weights[k] * NodePosition(*model.mesh, skinning.indices[k]);
      }
      EXPECT_NEAR_EQ(skinned, NodePosition(*embedded, node));
    }
  }
}

TEST_F(ProcessCommandTest, AMeshIsEmbeddedOnlyOncePerRole) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kSourceFromModelViewer,
       kTetrahedralize,
       kEmbedSourceAsContactSkin,
       kEmbedSourceAsContactSkin,
       kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 5u);
  EXPECT_FALSE(report.stages[3].succeeded);
  EXPECT_NE(report.stages[3].error.find("already"), std::string::npos) << report.stages[3].error;
}

TEST_F(ProcessCommandTest, AContactSkinNeedsATetMesh) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(pipeline, {kSourceFromModelViewer, kEmbedSourceAsContactSkin, kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 3u);
  EXPECT_FALSE(report.stages[1].succeeded);
  EXPECT_NE(report.stages[1].error.find("Tetrahedralize"), std::string::npos)
      << report.stages[1].error;
}

// The render model's own source, ahead of the CAD source the tetrahedral mesh is built from,
// provides the surface to embed vertex for vertex in file order.
TEST_F(ProcessCommandTest, AnUpstreamRenderModelIsEmbeddedVertexForVertex) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  std::vector<mochi_renderer::MeshSection> const primitives =
      WriteCubeGlb(_root / "render" / "cube.glb");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kRenderSourceFromModelViewer,
       kSourceFromModelViewer,
       kTetrahedralize,
       kEmbedSourceAsVisualMesh,
       kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
  fs::path const modelPath = _root / "collision" / "cube.mochi.h5";
  mochi::ModelData const model = mochi::model_utils::LoadFromFile(modelPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.visualMesh.has_value());
  // The render model's vertices, in file order, converted from its Y-up space to Mochi's.
  mochi::CoordinateSpaceConverter const renderToMochi(
      mochi_renderer::RenderSpace(), mochi::CoordinateSpace::Default());
  std::vector<mochi::real> coordinates;
  std::vector<int> connectivity;
  for (mochi_renderer::MeshSection const& primitive : primitives) {
    int const base = static_cast<int>(coordinates.size() / 3);
    for (std::size_t i = 0; i < primitive.positions.size(); i += 3) {
      mochi::Real3 const p = renderToMochi.TranslationToOutput(
          mochi::Real3{
              primitive.positions[i], primitive.positions[i + 1], primitive.positions[i + 2]});
      coordinates.insert(coordinates.end(), p.begin(), p.end());
    }
    for (int const index : primitive.indices) {
      connectivity.push_back(base + index);
    }
  }
  EXPECT_EQ(
      std::vector<int>(
          model.visualMesh->connectivity.begin(), model.visualMesh->connectivity.end()),
      connectivity);
  ASSERT_EQ(model.visualMesh->coordinates.size(), coordinates.size());
  for (std::size_t i = 0; i < coordinates.size(); ++i) {
    EXPECT_NEAR(model.visualMesh->coordinates[i], coordinates[i], 1e-6f) << i;
  }
  ASSERT_TRUE(model.visualMesh->skinning.has_value());
  EXPECT_EQ(model.visualMesh->skinning->indices.size(), coordinates.size() / 3 * 4);

  mochi::Context* const context = mochi::CreateContext(0);
  MOCHI_DEFER(mochi::DestroyContext(context));
  mochi::Scene* const scene = context->CreateScene("visual_mesh_export");
  MOCHI_DEFER(context->DestroyScene(scene));
  mochi::SoftActorParams params;
  params.shape = context->LoadShapeFromFile(modelPath.string(), error);
  MOCHI_DEFER(context->ReleaseShape(params.shape));
  EXPECT_NE(scene->CreateSoftActor(params, error), nullptr);
  EXPECT_TRUE(error.IsOK()) << error.GetDescription();
}

TEST_F(ProcessCommandTest, SdfExportOfATetMeshWritesBoth) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(pipeline, {kSourceFromModelViewer, kTetrahedralize, kSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 3u);
  ASSERT_TRUE(report.stages[1].tetMesh.has_value());
  ASSERT_TRUE(report.stages[2].sdfGrid.has_value());
  mochi::ModelData const model =
      mochi::model_utils::LoadFromFile((_root / "collision" / "cube.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  EXPECT_EQ(model.mesh->nodesPerElement, 4);
  EXPECT_EQ(model.mesh->GetNumNodes(), (*report.stages[1].tetMesh)[0]);
  EXPECT_EQ(model.mesh->GetNumElements(), (*report.stages[1].tetMesh)[1]);
  ExpectCubeSdf(model, *report.stages[2].sdfGrid);
}

TEST_F(ProcessCommandTest, ConstrainedTetrahedralizeFillsTheCube) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(pipeline, {kSourceFromModelViewer, kConstrainedTetrahedralize, kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 3u);
  ASSERT_TRUE(report.stages[1].tetMesh.has_value());
  mochi::ModelData const model =
      mochi::model_utils::LoadFromFile((_root / "collision" / "cube.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  ASSERT_EQ(model.mesh->nodesPerElement, 4);
  mochi::MeshData const source = processing::ToMochiSpace(
      processing::LoadRenderMesh((_root / "cad" / "cube.stl").string(), error));
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_GE(model.mesh->coordinates.size(), source.coordinates.size());
  for (std::size_t i = 0; i < source.coordinates.size(); ++i) {
    EXPECT_EQ(model.mesh->coordinates[i], source.coordinates[i]) << i;
  }
  mochi::real volume = 0;
  for (int tet = 0; tet < model.mesh->GetNumElements(); ++tet) {
    volume += TetSignedVolume(*model.mesh, tet);
  }
  mochi::real const side = 2 * kHalfSide;
  EXPECT_NEAR(volume, side * side * side, 1e-8f);
}

// Tetrahedralize keeps the mesher's numbering when its stored properties lack reorderForLocality or
// turn it off, and renumbers the mesh as mochi::model_utils::ReorderForLocality does when on.
TEST_F(ProcessCommandTest, ReorderForLocalityRenumbersTheTetrahedralMesh) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  StageMesh const cube{
      .mesh = processing::LoadRenderMesh(
          (_root / "cad" / "cube.stl").string(), mochi::test::ExpectOK{})};

  // Each method and what its mesher makes from the cube, at the edge size the stages store.
  std::vector<std::pair<std::string, mochi::MeshData>> const methods{
      {"Delaunay Refinement",
       mochi::mesh::Tetrahedralize(cube.mesh, {.edgeSize = 0.5}, mochi::test::ExpectOK{})},
      {"Constrained Delaunay",
       mochi::mesh::TetrahedralizeConstrained(
           cube.mesh, {.edgeSize = 0.5}, mochi::test::ExpectOK{})},
  };

  // Each method with reorderForLocality not stored, off, then on, and the mesh it must make.
  std::vector<std::string> modifiers;
  std::vector<mochi::MeshData> expected;
  for (auto const& [name, meshed] : methods) {
    mochi::MeshData reordered = meshed;
    mochi::model_utils::ReorderForLocality(reordered, mochi::test::ExpectOK{});
    EXPECT_NE(reordered, meshed);
    std::string const entry = R"({"modifier": "Tetrahedralize", "method": ")" + name +
        R"(", "properties": {"edgeSize": 0.5)";
    modifiers.insert(
        modifiers.end(),
        {entry + "}}",
         entry + R"(, "reorderForLocality": false}})",
         entry + R"(, "reorderForLocality": true}})"});
    expected.insert(expected.end(), {meshed, meshed, reordered});
  }

  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(pipeline, modifiers);
  LoadedPipeline loaded;
  ASSERT_TRUE(LoadProcessingPipeline(pipeline.string(), pipeline, loaded, mochi::test::ExpectOK{}));
  ASSERT_EQ(loaded.modifiers.size(), modifiers.size());

  for (std::size_t i = 0; i < modifiers.size(); ++i) {
    EXPECT_EQ(loaded.modifiers[i]->Run(cube, {}, mochi::test::ExpectOK{}).mesh, expected[i]);
  }
}

TEST_F(ProcessCommandTest, ASurfaceStepAfterTetrahedralizeFailsItsStage) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(pipeline, {kSourceFromModelViewer, kTetrahedralize, kMakeWatertight});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 3u);
  EXPECT_TRUE(report.stages[1].succeeded);
  EXPECT_FALSE(report.stages[2].succeeded);
  EXPECT_NE(report.stages[2].error.find("Tetrahedralize"), std::string::npos)
      << report.stages[2].error;
}

TEST_F(ProcessCommandTest, ExtractSurfaceLetsASurfaceStepFollowTetrahedralize) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kSourceFromModelViewer, kTetrahedralize, kExtractSurface, kMakeWatertight, kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_EQ(report.stages.size(), 5u);
  for (ProcessStageReport const& stage : report.stages) {
    EXPECT_TRUE(stage.succeeded) << stage.label << ": " << stage.error;
  }
  // The tet stage reports its boundary, which the extracted surface must match.
  ASSERT_TRUE(report.stages[1].tetMesh.has_value());
  EXPECT_FALSE(report.stages[2].tetMesh.has_value());
  EXPECT_EQ(report.stages[2].vertices, report.stages[1].vertices);
  EXPECT_EQ(report.stages[2].triangles, report.stages[1].triangles);
  mochi::ModelData const model =
      mochi::model_utils::LoadFromFile((_root / "collision" / "cube.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  EXPECT_EQ(model.mesh->nodesPerElement, 3);
  EXPECT_EQ(model.mesh->GetNumElements(), report.stages[3].triangles);
}

TEST_F(ProcessCommandTest, ExtractSurfaceOfATriangleSurfaceFailsItsStage) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(pipeline, {kSourceFromModelViewer, kExtractSurface});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 2u);
  EXPECT_TRUE(report.stages[0].succeeded);
  EXPECT_FALSE(report.stages[1].succeeded);
  EXPECT_NE(report.stages[1].error.find("Tetrahedralize"), std::string::npos)
      << report.stages[1].error;
}

TEST_F(ProcessCommandTest, OutDirCollectsTheExports) {
  WriteCubeStl(_root / "asset" / "cad" / "cube.stl");
  fs::path const pipeline = _root / "asset" / "intermediates" / "cube.StudioProcessing.json";
  WritePipeline(pipeline, kSourceFromModelViewer);
  fs::path const out = _root / "out";

  mochi::Error error;
  ProcessReport const report =
      RunProcessingPipeline({.pipelinePath = pipeline.string(), .outDir = out.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
  EXPECT_TRUE(fs::is_regular_file(out / "cube.mochi.h5"));
  EXPECT_TRUE(fs::is_regular_file(out / "cube.glb"));
  ASSERT_EQ(report.stages.size(), 3u);
  EXPECT_EQ(
      report.stages[1].pipelineExportPath, (_root / "asset" / "render" / "cube.glb").string());
  EXPECT_EQ(
      report.stages[2].pipelineExportPath,
      (_root / "asset" / "collision" / "cube.mochi.h5").string());
  EXPECT_FALSE(fs::exists(_root / "asset" / "collision"));
  EXPECT_FALSE(fs::exists(_root / "asset" / "render"));
}

TEST_F(ProcessCommandTest, ExportsThatWouldWriteTheSameFileAreRefused) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  // Two mesh exports with different folders but the same file name.
  fs::create_directories(pipeline.parent_path());
  std::ofstream(pipeline) << R"({
  "version": 1,
  "modifiers": [
    )" << kSourceFromModelViewer
                          << R"(,
    {"modifier": "Export Mesh File", "method": "Mesh File", "enabled": true, "collapsed": true,
     "properties": {"color": [0.2, 0.4, 0.6]}},
    {"modifier": "Export Mesh File", "method": "Mesh File", "enabled": true, "collapsed": true,
     "properties": {"path": "../preview/cube.glb", "color": [0.2, 0.4, 0.6]}}
  ]
})";
  fs::path const out = _root / "out";

  mochi::Error separateError;
  ProcessReport const separate =
      RunProcessingPipeline({.pipelinePath = pipeline.string()}, separateError);
  mochi::Error collectedError;
  ProcessReport const collected = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .outDir = out.string()}, collectedError);

  ASSERT_TRUE(separateError.IsOK()) << separateError.GetDescription();
  EXPECT_TRUE(separate.succeeded);
  EXPECT_TRUE(separate.collidingExportPaths.empty());
  EXPECT_TRUE(fs::is_regular_file(_root / "render" / "cube.glb"));
  EXPECT_TRUE(fs::is_regular_file(_root / "preview" / "cube.glb"));
  EXPECT_FALSE(collectedError.IsOK());
  EXPECT_TRUE(collected.stages.empty());
  EXPECT_EQ(collected.collidingExportPaths, std::vector<std::string>{(out / "cube.glb").string()});
  EXPECT_FALSE(fs::exists(out));
}

TEST_F(ProcessCommandTest, OverrideLetsTheLaterOfTwoCollidingExportsWin) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  // Two mesh exports to the same file, the second with a color the first does not use.
  fs::create_directories(pipeline.parent_path());
  std::ofstream(pipeline) << R"({
  "version": 1,
  "modifiers": [
    )" << kSourceFromModelViewer
                          << R"(,
    {"modifier": "Export Mesh File", "method": "Mesh File", "enabled": true, "collapsed": true,
     "properties": {"path": "../render/cube.glb", "color": [0.2, 0.4, 0.6]}},
    {"modifier": "Export Mesh File", "method": "Mesh File", "enabled": true, "collapsed": true,
     "properties": {"path": "../render/cube.glb", "color": [0.9, 0.1, 0.1]}}
  ]
})";

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .allowCollidingExports = true}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
  ASSERT_EQ(report.collidingExportPaths.size(), 1u);
  EXPECT_TRUE(fs::equivalent(report.collidingExportPaths[0], _root / "render" / "cube.glb"));
  std::vector<mochi_renderer::MeshSection> const sections =
      mochi_renderer::ReadGlbFromFile((_root / "render" / "cube.glb").string().c_str());
  ASSERT_EQ(sections.size(), 1u);
  EXPECT_NEAR(sections[0].baseColor[0], 0.9f, 1e-3f);
}

TEST_F(ProcessCommandTest, CadOptionSuppliesAModelNamedDifferentlyFromThePipeline) {
  WriteCubeStl(_root / "cad" / "part_link.stl");
  fs::path const pipeline = _root / "intermediates" / "link.StudioProcessing.json";
  WritePipeline(pipeline, kSourceFromModelViewer);

  mochi::Error unresolved;
  ProcessReport const withoutCad =
      RunProcessingPipeline({.pipelinePath = pipeline.string()}, unresolved);
  EXPECT_FALSE(unresolved.IsOK());
  EXPECT_TRUE(withoutCad.stages.empty());

  mochi::Error error;
  ProcessReport const withCad = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(),
       .slots = {.cadPath = (_root / "cad" / "part_link.stl").string()}},
      error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(withCad.succeeded);
  // Auto exports are named after the model the source read, not after the pipeline.
  EXPECT_TRUE(fs::is_regular_file(_root / "collision" / "part_link.mochi.h5"));
}

TEST_F(ProcessCommandTest, AFailedSourceFailsEveryStageAndWritesNothing) {
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WritePipeline(
      pipeline,
      R"({"modifier": "Source from CAD Model", "method": "From File", "enabled": true,
          "collapsed": true, "properties": {"path": "../cad/missing.stl"}})");

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 3u);
  for (ProcessStageReport const& stage : report.stages) {
    EXPECT_FALSE(stage.succeeded) << stage.label;
    EXPECT_FALSE(stage.error.empty()) << stage.label;
  }
  EXPECT_FALSE(fs::exists(_root / "collision"));
  EXPECT_FALSE(fs::exists(_root / "render"));
}

TEST_F(ProcessCommandTest, AnExportThatCannotBeWrittenFailsOnlyItsStage) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WritePipeline(pipeline, kSourceFromModelViewer);
  std::ofstream(_root / "render") << "a file where the mesh export's folder should be";

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 3u);
  EXPECT_TRUE(report.stages[0].succeeded);
  EXPECT_FALSE(report.stages[1].succeeded);
  EXPECT_TRUE(report.stages[1].exportedPath.empty());
  EXPECT_FALSE(report.stages[1].error.empty());
  EXPECT_NE(report.stages[1].error, "produced no mesh");
  EXPECT_TRUE(report.stages[2].succeeded);
  EXPECT_TRUE(fs::is_regular_file(_root / "collision" / "cube.mochi.h5"));
}

constexpr char const* kMeshExportOnAuto =
    R"({"modifier": "Export Mesh File", "method": "Mesh File", "enabled": true,
        "collapsed": true, "properties": {"color": [0.2, 0.4, 0.6]}})";

TEST_F(ProcessCommandTest, AnUnrecognizedModifierStopsTheRun) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kSourceFromModelViewer,
       R"({"modifier": "Frobnicate Mesh", "method": "Wobble", "enabled": true,
           "collapsed": true, "properties": {"amount": 3}})",
       kMeshExportOnAuto});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  EXPECT_FALSE(error.IsOK());
  EXPECT_EQ(report.unrecognizedModifiers, std::vector<std::string>{"Frobnicate Mesh / Wobble"});
  EXPECT_TRUE(report.stages.empty());
  EXPECT_FALSE(fs::exists(_root / "render"));
}

TEST_F(ProcessCommandTest, AnExportWithNoFilePathFailsItsStage) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  // Auto exports are named after the first modifier's model; this asset has no mochi model.
  WriteModifiers(
      pipeline,
      {R"({"modifier": "Source from Mochi Model", "method": "From Model Viewer",
           "enabled": false, "collapsed": true, "properties": {}})",
       kSourceFromModelViewer,
       kMeshExportOnAuto});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 2u);
  EXPECT_TRUE(report.stages[0].succeeded);
  EXPECT_FALSE(report.stages[1].succeeded);
  EXPECT_NE(report.stages[1].error.find("no file path"), std::string::npos)
      << report.stages[1].error;
}

TEST_F(ProcessCommandTest, ExportsOutsideTheChainDoNotCollide) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  // The first segment's source is off, so its export never runs.
  WriteModifiers(
      pipeline,
      {R"({"modifier": "Source from CAD Model", "method": "From Model Viewer", "enabled": false,
           "collapsed": true, "properties": {}})",
       kMeshExportOnAuto,
       kSourceFromModelViewer,
       kMeshExportOnAuto});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline({.pipelinePath = pipeline.string()}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 2u);
  EXPECT_TRUE(fs::equivalent(report.stages[1].exportedPath, _root / "render" / "cube.glb"));
}

TEST_F(ProcessCommandTest, OutRefusesAPipelineWhoseSourceReadsAnEarlierExport) {
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const pipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  // A first run leaves render/cube.glb, which the second segment's source then reads.
  WriteModifiers(pipeline, {kSourceFromModelViewer, kMeshExportOnAuto});
  mochi::Error firstError;
  ASSERT_TRUE(RunProcessingPipeline({.pipelinePath = pipeline.string()}, firstError).succeeded)
      << firstError.GetDescription();
  WriteModifiers(
      pipeline,
      {kSourceFromModelViewer,
       kMeshExportOnAuto,
       R"({"modifier": "Source from Render Model", "method": "From Model Viewer",
           "enabled": true, "collapsed": true, "properties": {}})",
       R"({"modifier": "Export Mesh File", "method": "Mesh File", "enabled": true,
           "collapsed": true, "properties": {"path": "../preview/cube.glb"}})"});
  fs::path const out = _root / "out";

  mochi::Error collectedError;
  ProcessReport const collected = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .outDir = out.string()}, collectedError);
  mochi::Error inPlaceError;
  ProcessReport const inPlace =
      RunProcessingPipeline({.pipelinePath = pipeline.string()}, inPlaceError);

  EXPECT_FALSE(collectedError.IsOK());
  EXPECT_TRUE(fs::equivalent(collected.outConflictPath, _root / "render" / "cube.glb"));
  EXPECT_FALSE(fs::exists(out));
  ASSERT_TRUE(inPlaceError.IsOK()) << inPlaceError.GetDescription();
  EXPECT_TRUE(inPlace.succeeded);
  EXPECT_TRUE(fs::is_regular_file(_root / "preview" / "cube.glb"));
}

TEST_F(ProcessCommandTest, AnAssetInAFolderNamedLikeARoleFolderFindsItsOwnModels) {
  // The asset sits in a folder named "cad"; a stray model beside its role folders must not win.
  fs::path const asset = _root / "cad" / "part";
  WriteCubeStl(asset / "cad" / "cube.stl");
  WriteCubeStl(asset / "cube.stl");
  fs::path const pipeline = asset / "intermediates" / "cube.StudioProcessing.json";
  WritePipeline(pipeline, kSourceFromModelViewer);

  PipelineModelSlots const slots = FindPipelineModelSlots(pipeline);

  EXPECT_TRUE(fs::equivalent(slots.cadPath, asset / "cad" / "cube.stl")) << slots.cadPath;
}

TEST_F(ProcessCommandTest, ShadowedModelPipelineFillsOnlyThatModelsSlot) {
  fs::path const model = _root / "render" / "internal" / "part.glb";
  fs::create_directories(model.parent_path());
  std::ofstream(model) << "glb";
  fs::create_directories(_root / "cad");
  std::ofstream(_root / "cad" / "part.step") << "step";

  PipelineModelSlots const slots = FindPipelineModelSlots(
      _root / "intermediates" / "render" / "internal" / "part.glb.StudioProcessing.json");

  EXPECT_TRUE(fs::equivalent(slots.renderPath, model));
  EXPECT_EQ(slots.cadPath, "");
  EXPECT_EQ(slots.mochiPath, "");
}

// The rod starts from its bare polyline: the transform moves its nodes and keeps its frame axes,
// and the export writes both without an SDF, leaving out the source model's contact skin.
TEST_F(ProcessCommandTest, APolylineIsTransformedAndExportedWithItsFrameAxes) {
  fs::path const source = _root / "rods" / "rod.mochi.h5";
  mochi::ModelData const rod = RodModel();
  mochi::model_utils::SaveToFile(
      rod, source.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const pipeline = _root / "intermediates" / "rod.StudioProcessing.json";
  WriteModifiers(pipeline, {kMochiSourceFromModelViewer, kScaledAndTranslatedSrt, kRodExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .slots = {.mochiPath = source.string()}}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 3u);
  EXPECT_EQ(report.stages[0].polyline, (mochi::Int2{3, 2}));
  EXPECT_EQ(report.stages[1].polyline, (mochi::Int2{3, 2}));
  mochi::ModelData const exported = mochi::model_utils::LoadFromFile(
      (_root / "intermediates" / "rod_out.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(exported.mesh.has_value());
  EXPECT_EQ(exported.mesh->nodesPerElement, 2);
  EXPECT_EQ(exported.mesh->connectivity, rod.mesh->connectivity);
  mochi::Real3 const translation{0.01f, -0.03f, 0.02f};
  for (int node = 0; node < 3; ++node) {
    mochi::Real3 const expected = 2.0f * NodePosition(*rod.mesh, node) + translation;
    EXPECT_TRUE(mochi::NearEqual(NodePosition(*exported.mesh, node), expected, 1e-6f))
        << "node " << node;
  }
  ASSERT_TRUE(exported.elementFrameAxes.has_value());
  EXPECT_EQ(*exported.elementFrameAxes, *rod.elementFrameAxes);
  EXPECT_FALSE(exported.contactSkinMesh.has_value());
  EXPECT_FALSE(exported.sdf.has_value());
}

// An open triangle surface, such as a shell's, has no inside, so it exports without an SDF even
// with Bake SDF on.
TEST_F(ProcessCommandTest, AnOpenSurfaceIsExportedWithoutAnSdf) {
  fs::path const source = _root / "shells" / "sheet.mochi.h5";
  mochi::ModelData sheet;
  sheet.mesh.emplace();
  sheet.mesh->nodesPerElement = 3;
  sheet.mesh->coordinates = {
      0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.0f, 0.0f, 0.1f, 0.0f};
  sheet.mesh->connectivity = {0, 1, 2, 0, 2, 3};
  mochi::model_utils::SaveToFile(
      sheet, source.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const pipeline = _root / "intermediates" / "sheet.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kMochiSourceFromModelViewer,
       R"({"modifier": "Export Mochi Model", "method": "SDF", "enabled": true, "collapsed": true,
           "properties": {"exportPath": "sheet_out.mochi.h5"}})"});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .slots = {.mochiPath = source.string()}}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 2u);
  EXPECT_FALSE(report.stages[1].sdfGrid.has_value());
  mochi::ModelData const exported = mochi::model_utils::LoadFromFile(
      (_root / "intermediates" / "sheet_out.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(exported.mesh.has_value());
  EXPECT_EQ(exported.mesh->nodesPerElement, 3);
  EXPECT_EQ(exported.mesh->GetNumElements(), 2);
  EXPECT_FALSE(exported.sdf.has_value());
}

// Under a rotation and a non-uniform scale, the frame axes transform as Mochi bakes a transform
// into a polyline model (as normals), so they stay orthogonal to the stretched elements.
TEST_F(ProcessCommandTest, APolylinesFrameAxesTransformWithItsNodes) {
  constexpr char const* kRotatedAndStretchedSrt =
      R"({"modifier": "Apply SRT Transformation", "method": "SRT Transform", "enabled": true,
          "collapsed": true,
          "properties": {"scale": [1, 3, 0.5], "rotation": [0.3826834, 0, 0, 0.9238795]}})";
  fs::path const source = _root / "rods" / "rod.mochi.h5";
  mochi::ModelData rod = RodModel();
  rod.contactSkinMesh.reset();
  mochi::model_utils::SaveToFile(
      rod, source.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const pipeline = _root / "intermediates" / "rod.StudioProcessing.json";
  WriteModifiers(pipeline, {kMochiSourceFromModelViewer, kRotatedAndStretchedSrt, kRodExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .slots = {.mochiPath = source.string()}}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  mochi::ModelData const exported = mochi::model_utils::LoadFromFile(
      (_root / "intermediates" / "rod_out.mochi.h5").string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  // The SRT applies in the stack's renderer space.
  mochi::ModelData expected = rod;
  mochi::model_utils::BakeCoordinateSpaceTransform(
      expected, mochi::CoordinateSpace::Default(), mochi_renderer::RenderSpace(), error);
  mochi::model_utils::BakeTransform(
      expected,
      mochi::Real3{1.0f, 3.0f, 0.5f},
      mochi::Quaternion{0.3826834f, 0.0f, 0.0f, 0.9238795f},
      mochi::Real3{},
      error);
  mochi::model_utils::BakeCoordinateSpaceTransform(
      expected, mochi_renderer::RenderSpace(), mochi::CoordinateSpace::Default(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(exported.mesh.has_value());
  ASSERT_TRUE(exported.elementFrameAxes.has_value());
  ASSERT_EQ(exported.mesh->coordinates.size(), expected.mesh->coordinates.size());
  for (std::size_t i = 0; i < expected.mesh->coordinates.size(); ++i) {
    EXPECT_NEAR(exported.mesh->coordinates[i], expected.mesh->coordinates[i], 1e-6f) << i;
  }
  ASSERT_EQ(exported.elementFrameAxes->size(), expected.elementFrameAxes->size());
  for (std::size_t i = 0; i < expected.elementFrameAxes->size(); ++i) {
    EXPECT_NEAR((*exported.elementFrameAxes)[i], (*expected.elementFrameAxes)[i], 1e-5f) << i;
  }
  // The rotation moved the axes, so this is not their identity transform.
  EXPECT_FALSE(
      mochi::NearEqual(
          mochi::Real3{
              (*exported.elementFrameAxes)[0],
              (*exported.elementFrameAxes)[1],
              (*exported.elementFrameAxes)[2]},
          mochi::Real3{
              (*rod.elementFrameAxes)[0], (*rod.elementFrameAxes)[1], (*rod.elementFrameAxes)[2]}));
}

TEST_F(ProcessCommandTest, APolylineFailsAStageThatTakesOnlySurfaces) {
  fs::path const source = _root / "rods" / "rod.mochi.h5";
  mochi::model_utils::SaveToFile(
      RodModel(), source.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const pipeline = _root / "intermediates" / "rod.StudioProcessing.json";
  WriteModifiers(pipeline, {kMochiSourceFromModelViewer, kMakeWatertight});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .slots = {.mochiPath = source.string()}}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_FALSE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 2u);
  EXPECT_TRUE(report.stages[0].succeeded);
  EXPECT_FALSE(report.stages[1].succeeded);
  EXPECT_NE(report.stages[1].error.find("polyline"), std::string::npos) << report.stages[1].error;
}

TEST_F(ProcessCommandTest, APolylineModelGetsATubularContactSkinAndVisualMesh) {
  constexpr char const* kTubeContactSkin =
      R"({"modifier": "Embed Contact Skin", "method": "Tube", "enabled": true, "collapsed": true,
          "properties": {"radius": 0.005, "numCrossSectionSegments": 8}})";
  constexpr char const* kTubeVisualMesh =
      R"({"modifier": "Embed Visual Mesh", "method": "Tube", "enabled": true, "collapsed": true,
          "properties": {"radius": 0.005, "numCrossSectionSegments": 16}})";
  mochi::ModelData const rod = RodModel();
  fs::path const modelPath = _root / "rod.mochi.h5";
  mochi::model_utils::SaveToFile(
      rod, modelPath.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const pipeline = _root / "intermediates" / "rod.StudioProcessing.json";
  WriteModifiers(
      pipeline, {kMochiSourceFromModelViewer, kTubeContactSkin, kTubeVisualMesh, kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .slots = {.mochiPath = modelPath.string()}}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 4u);
  fs::path const exportedPath = report.stages[3].exportedPath;
  mochi::ModelData const model = mochi::model_utils::LoadFromFile(exportedPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  EXPECT_EQ(model.mesh->nodesPerElement, 2);
  EXPECT_EQ(model.mesh->GetNumNodes(), 3);
  EXPECT_SPAN_EQ(model.mesh->coordinates, rod.mesh->coordinates);
  EXPECT_EQ(model.mesh->connectivity, rod.mesh->connectivity);
  ASSERT_TRUE(model.elementFrameAxes.has_value());
  EXPECT_SPAN_EQ(*model.elementFrameAxes, *rod.elementFrameAxes);
  // Two element rings, two end rings, and two cap nodes.
  ASSERT_TRUE(model.contactSkinMesh.has_value());
  EXPECT_EQ(model.contactSkinMesh->GetNumNodes(), 8 * 4 + 2);
  ASSERT_TRUE(model.visualMesh.has_value());
  EXPECT_EQ(model.visualMesh->GetNumNodes(), 16 * 4 + 2);
  mochi::Real3 const firstTubeNode{0.0f, 0.0f, 0.005f};
  EXPECT_NEAR_EQ(NodePosition(*model.contactSkinMesh, 0), firstTubeNode);
  EXPECT_NEAR_EQ(NodePosition(*model.visualMesh, 0), firstTubeNode);
  EXPECT_FALSE(model.sdf.has_value());

  mochi::Context* const context = mochi::CreateContext(0);
  MOCHI_DEFER(mochi::DestroyContext(context));
  mochi::Scene* const scene = context->CreateScene("rod_tube_export");
  MOCHI_DEFER(context->DestroyScene(scene));
  mochi::RodActorParams params;
  params.shape = context->LoadShapeFromFile(exportedPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  MOCHI_DEFER(context->ReleaseShape(params.shape));
  params.useContactSkin = true;
  EXPECT_NE(scene->CreateRodActor(params, error), nullptr);
  EXPECT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_EQ(context->GetShapeVisualMesh(params.shape, error).GetNumNodes(), 16 * 4 + 2);
}

// Tube embeds only in a polyline, and Upstream Surface embeds only a triangle surface.
TEST_F(ProcessCommandTest, EachEmbedMethodNeedsItsKindOfMesh) {
  constexpr char const* kTubeContactSkin =
      R"({"modifier": "Embed Contact Skin", "method": "Tube", "enabled": true, "collapsed": true,
          "properties": {"radius": 0.01}})";
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const surfacePipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(surfacePipeline, {kSourceFromModelViewer, kTubeContactSkin});
  fs::path const polylinePipeline = _root / "rods" / "intermediates" / "rod.StudioProcessing.json";
  fs::path const source = _root / "rods" / "rod.mochi.h5";
  mochi::model_utils::SaveToFile(
      RodModel(), source.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  WriteModifiers(polylinePipeline, {kMochiSourceFromModelViewer, kEmbedSourceAsContactSkin});

  mochi::Error surfaceError;
  ProcessReport const surface =
      RunProcessingPipeline({.pipelinePath = surfacePipeline.string()}, surfaceError);
  mochi::Error polylineError;
  ProcessReport const polyline = RunProcessingPipeline(
      {.pipelinePath = polylinePipeline.string(), .slots = {.mochiPath = source.string()}},
      polylineError);

  ASSERT_TRUE(surfaceError.IsOK()) << surfaceError.GetDescription();
  ASSERT_EQ(surface.stages.size(), 2u);
  EXPECT_FALSE(surface.stages[1].succeeded);
  EXPECT_NE(surface.stages[1].error.find("polyline"), std::string::npos) << surface.stages[1].error;
  ASSERT_TRUE(polylineError.IsOK()) << polylineError.GetDescription();
  ASSERT_EQ(polyline.stages.size(), 2u);
  EXPECT_FALSE(polyline.stages[1].succeeded);
  EXPECT_NE(polyline.stages[1].error.find("triangle surface"), std::string::npos)
      << polyline.stages[1].error;
}

// A render model's own source, ahead of the polyline's, provides the surface to embed in the
// polyline vertex for vertex, as the visual mesh a rod actor deforms.
TEST_F(ProcessCommandTest, AnUpstreamRenderModelIsEmbeddedInAPolyline) {
  fs::path const renderPath = _root / "render" / "cube.glb";
  WriteCubeGlb(renderPath);
  fs::path const rodPath = _root / "rods" / "rod.mochi.h5";
  mochi::model_utils::SaveToFile(
      RodModel(), rodPath.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const pipeline = _root / "rods" / "intermediates" / "rod.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kRenderSourceFromModelViewer,
       kMochiSourceFromModelViewer,
       kEmbedSourceAsVisualMesh,
       kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(),
       .slots = {.renderPath = renderPath.string(), .mochiPath = rodPath.string()}},
      error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 4u);
  fs::path const exportedPath = report.stages[3].exportedPath;
  mochi::ModelData const model = mochi::model_utils::LoadFromFile(exportedPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  EXPECT_EQ(model.mesh->nodesPerElement, 2);
  // Both primitives' copies of the cube's corners, each skinned to both of the rod's two elements.
  ASSERT_TRUE(model.visualMesh.has_value());
  EXPECT_EQ(model.visualMesh->GetNumNodes(), 2 * 8);
  ASSERT_TRUE(model.visualMesh->skinning.has_value());
  EXPECT_EQ(model.visualMesh->skinning->weightsPerNode, 2);

  mochi::Context* const context = mochi::CreateContext(0);
  MOCHI_DEFER(mochi::DestroyContext(context));
  mochi::Scene* const scene = context->CreateScene("rod_render_model_export");
  MOCHI_DEFER(context->DestroyScene(scene));
  mochi::RodActorParams params;
  params.shape = context->LoadShapeFromFile(exportedPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  MOCHI_DEFER(context->ReleaseShape(params.shape));
  EXPECT_NE(scene->CreateRodActor(params, error), nullptr);
  EXPECT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_EQ(context->GetShapeVisualMesh(params.shape, error).GetNumNodes(), 2 * 8);
}

// Around a closed loop, the tube has a ring per element and no caps.
TEST_F(ProcessCommandTest, ATubeAroundAClosedLoopHasARingPerElement) {
  constexpr char const* kTubeContactSkin =
      R"({"modifier": "Embed Contact Skin", "method": "Tube", "enabled": true, "collapsed": true,
          "properties": {"radius": 0.01, "numCrossSectionSegments": 6}})";
  mochi::ModelData rod;
  rod.mesh.emplace();
  rod.mesh->nodesPerElement = 2;
  rod.mesh->coordinates = {0, 0, 0, 0.1f, 0, 0, 0.1f, 0.1f, 0, 0, 0.1f, 0};
  rod.mesh->connectivity = {0, 1, 1, 2, 2, 3, 3, 0};
  rod.elementFrameAxes = mochi::DynamicArray<mochi::real>{0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
  fs::path const modelPath = _root / "ring.mochi.h5";
  mochi::model_utils::SaveToFile(
      rod, modelPath.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const pipeline = _root / "intermediates" / "ring.StudioProcessing.json";
  WriteModifiers(pipeline, {kMochiSourceFromModelViewer, kTubeContactSkin, kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .slots = {.mochiPath = modelPath.string()}}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 3u);
  mochi::ModelData const model =
      mochi::model_utils::LoadFromFile(report.stages[2].exportedPath, error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  EXPECT_EQ(model.mesh->GetNumElements(), 4);
  ASSERT_TRUE(model.contactSkinMesh.has_value());
  EXPECT_EQ(model.contactSkinMesh->GetNumNodes(), 6 * 4);
  EXPECT_EQ(model.contactSkinMesh->GetNumElements(), 2 * 6 * 4);
}

// A shell's contact skin and visual mesh are subdivisions of its triangle surface, each skinned to
// the surface itself rather than to the other: the visual mesh, two levels deep, is not a
// subdivision of the one-level contact skin above it.
TEST_F(ProcessCommandTest, AShellGetsLoopSubdividedContactSkinAndVisualMesh) {
  constexpr char const* kLoopContactSkin =
      R"({"modifier": "Embed Contact Skin", "method": "Loop Subdivision", "enabled": true,
          "collapsed": true, "properties": {"numLevels": 1}})";
  constexpr char const* kLoopVisualMesh =
      R"({"modifier": "Embed Visual Mesh", "method": "Loop Subdivision", "enabled": true,
          "collapsed": true, "properties": {"numLevels": 2, "preserveCreases": true,
                                            "creaseAngle": 45, "splitCreases": true}})";
  mochi::ModelData const sheet = FoldedSheetModel();
  fs::path const source = _root / "shells" / "sheet.mochi.h5";
  mochi::model_utils::SaveToFile(
      sheet, source.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const pipeline = _root / "shells" / "intermediates" / "sheet.StudioProcessing.json";
  WriteModifiers(
      pipeline,
      {kMochiSourceFromModelViewer,
       kLoopContactSkin,
       kLoopVisualMesh,
       R"({"modifier": "Export Mochi Model", "method": "SDF", "enabled": true, "collapsed": true,
           "properties": {"exportPath": "sheet_out.mochi.h5"}})"});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .slots = {.mochiPath = source.string()}}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(report.succeeded);
  ASSERT_EQ(report.stages.size(), 4u);
  fs::path const exportedPath = report.stages[3].exportedPath;
  mochi::ModelData const model = mochi::model_utils::LoadFromFile(exportedPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ASSERT_TRUE(model.mesh.has_value());
  EXPECT_SPAN_EQ(model.mesh->coordinates, sheet.mesh->coordinates);
  EXPECT_EQ(model.mesh->connectivity, sheet.mesh->connectivity);
  EXPECT_FALSE(model.sdf.has_value());
  // The sheet's 8 triangles have 16 edges: one level adds a node on each.
  ASSERT_TRUE(model.contactSkinMesh.has_value());
  EXPECT_EQ(model.contactSkinMesh->GetNumNodes(), 9 + 16);
  EXPECT_EQ(model.contactSkinMesh->GetNumElements(), 8 * 4);
  ASSERT_TRUE(model.visualMesh.has_value());
  EXPECT_EQ(model.visualMesh->GetNumElements(), 8 * 16);
  for (mochi::MeshData const* embedded : {&*model.contactSkinMesh, &*model.visualMesh}) {
    ASSERT_TRUE(embedded->skinning.has_value());
    mochi::SkinningData const& skinning = *embedded->skinning;
    for (int node = 0; node < embedded->GetNumNodes(); ++node) {
      mochi::Real3 skinned{};
      for (int k = node * skinning.weightsPerNode; k < (node + 1) * skinning.weightsPerNode; ++k) {
        ASSERT_LT(skinning.indices[k], model.mesh->GetNumNodes());
        skinned += skinning.weights[k] * NodePosition(*model.mesh, skinning.indices[k]);
      }
      EXPECT_NEAR_EQ(skinned, NodePosition(*embedded, node));
    }
  }

  mochi::Context* const context = mochi::CreateContext(0);
  MOCHI_DEFER(mochi::DestroyContext(context));
  mochi::Scene* const scene = context->CreateScene("shell_loop_export");
  MOCHI_DEFER(context->DestroyScene(scene));
  mochi::ShellActorParams params;
  params.shape = context->LoadShapeFromFile(exportedPath.string(), error);
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  MOCHI_DEFER(context->ReleaseShape(params.shape));
  params.useContactSkin = true;
  EXPECT_NE(scene->CreateShellActor(params, error), nullptr);
  EXPECT_TRUE(error.IsOK()) << error.GetDescription();
}

// Loop Subdivision subdivides the triangle surface it receives, so it fails on a polyline or a
// tetrahedral mesh instead of reaching for a surface elsewhere in the pipeline.
TEST_F(ProcessCommandTest, LoopSubdivisionEmbedsOnlyInATriangleSurface) {
  constexpr char const* kLoopVisualMesh =
      R"({"modifier": "Embed Visual Mesh", "method": "Loop Subdivision", "enabled": true,
          "collapsed": true, "properties": {}})";
  WriteCubeStl(_root / "cad" / "cube.stl");
  fs::path const tetPipeline = _root / "intermediates" / "cube.StudioProcessing.json";
  WriteModifiers(tetPipeline, {kSourceFromModelViewer, kTetrahedralize, kLoopVisualMesh});
  fs::path const rodPath = _root / "rods" / "rod.mochi.h5";
  mochi::model_utils::SaveToFile(
      RodModel(), rodPath.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const rodPipeline = _root / "rods" / "intermediates" / "rod.StudioProcessing.json";
  WriteModifiers(rodPipeline, {kMochiSourceFromModelViewer, kLoopVisualMesh});

  mochi::Error tetError;
  ProcessReport const tet = RunProcessingPipeline({.pipelinePath = tetPipeline.string()}, tetError);
  mochi::Error rodError;
  ProcessReport const rod = RunProcessingPipeline(
      {.pipelinePath = rodPipeline.string(), .slots = {.mochiPath = rodPath.string()}}, rodError);

  ASSERT_TRUE(tetError.IsOK()) << tetError.GetDescription();
  ASSERT_EQ(tet.stages.size(), 3u);
  EXPECT_TRUE(tet.stages[1].succeeded);
  EXPECT_FALSE(tet.stages[2].succeeded);
  EXPECT_NE(tet.stages[2].error.find("triangle surface"), std::string::npos) << tet.stages[2].error;
  ASSERT_TRUE(rodError.IsOK()) << rodError.GetDescription();
  ASSERT_EQ(rod.stages.size(), 2u);
  EXPECT_FALSE(rod.stages[1].succeeded);
  EXPECT_NE(rod.stages[1].error.find("triangle surface"), std::string::npos) << rod.stages[1].error;
}

TEST_F(ProcessCommandTest, UnknownPropertyFieldWarnsWithoutFailingStage) {
  constexpr char const* kTubeWithRetiredField =
      R"({"modifier": "Embed Contact Skin", "method": "Tube", "enabled": true, "collapsed": true,
          "properties": {"radius": 0.01, "numCrossSectionSegments": 6, "retiredField": 42}})";
  mochi::ModelData rod;
  rod.mesh.emplace();
  rod.mesh->nodesPerElement = 2;
  rod.mesh->coordinates = {0, 0, 0, 0.1f, 0, 0, 0.1f, 0.1f, 0, 0, 0.1f, 0};
  rod.mesh->connectivity = {0, 1, 1, 2, 2, 3, 3, 0};
  rod.elementFrameAxes = mochi::DynamicArray<mochi::real>{0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
  fs::path const modelPath = _root / "ring_unknown.mochi.h5";
  mochi::model_utils::SaveToFile(
      rod, modelPath.string(), mochi::FileFormat::H5, mochi::test::ExpectOK{});
  fs::path const pipeline = _root / "intermediates" / "ring_unknown.StudioProcessing.json";
  WriteModifiers(pipeline, {kMochiSourceFromModelViewer, kTubeWithRetiredField, kNoSdfExport});

  mochi::Error error;
  ProcessReport const report = RunProcessingPipeline(
      {.pipelinePath = pipeline.string(), .slots = {.mochiPath = modelPath.string()}}, error);

  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  EXPECT_TRUE(report.succeeded);
}
