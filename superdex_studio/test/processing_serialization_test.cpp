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

// Loading and saving pipeline files (meshing/processing_modifiers/processing_serialization.h) with
// the real modifiers.

#include "meshing/processing_modifiers/processing_modifier.h"
#include "meshing/processing_modifiers/processing_serialization.h"
#include "meshing/processing_modifiers/processing_stack.h"

#include <mochi_core/geometry/model_utils.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/nd_array_utils.h>

#include <picojson/picojson.h>

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace superdex::studio;
namespace fs = std::filesystem;

namespace {

class ProcessingSerializationTest : public ::testing::Test {
 protected:
  // Writes @p document as a pipeline file and loads it.
  LoadedPipeline Load(std::string const& document) {
    fs::create_directories(_path.parent_path());
    std::ofstream(_path) << document;
    LoadedPipeline loaded;
    mochi::Error error;
    EXPECT_TRUE(LoadProcessingPipeline(_path.string(), _path, loaded, error))
        << error.GetDescription();
    return loaded;
  }

  // The document Studio saves for @p loaded.
  [[nodiscard]] picojson::object Save(LoadedPipeline const& loaded) const {
    std::string const text =
        SerializeProcessingPipeline(loaded.modifiers, loaded.editorState, {}, _path);
    picojson::value saved;
    std::string parseError;
    picojson::parse(saved, text.begin(), text.end(), &parseError);
    EXPECT_EQ(parseError, "");
    return saved.get<picojson::object>();
  }

  static picojson::object const& Modifier(picojson::object const& document, int modifier) {
    return document.at("modifiers").get<picojson::array>().at(modifier).get<picojson::object>();
  }

  static picojson::object const& Properties(picojson::object const& document, int modifier) {
    return Modifier(document, modifier).at("properties").get<picojson::object>();
  }

  mochi::TempDirCleanup _rootCleanup =
      mochi::CreateTempDirectory("processing_serialization_test", mochi::test::ExpectOK{});
  fs::path _path = _rootCleanup.Path() / "intermediates" / "part.StudioProcessing.json";
};

// A 3x3 grid of nodes folded by 90 degrees along its middle column: 8 triangles and 16 edges.
StageMesh FoldedSheet() {
  StageMesh sheet;
  sheet.mesh.nodesPerElement = 3;
  for (float const y : {0.0f, 1.0f, 2.0f}) {
    for (float const coordinate : {0.0f, y, 1.0f, 0.0f, y, 0.0f, 1.0f, y, 0.0f}) {
      sheet.mesh.coordinates.push_back(coordinate);
    }
  }
  for (int row = 0; row < 2; ++row) {
    for (int column = 0; column < 2; ++column) {
      int const n = 3 * row + column;
      for (int const node : {n, n + 1, n + 4, n, n + 4, n + 3}) {
        sheet.mesh.connectivity.push_back(node);
      }
    }
  }
  return sheet;
}

} // namespace

// Before the STEP mesher's rewrite the Isotropic backend was called CadMesher, and bodySelection
// chose the bodies to mesh, 0 for all of them, which is what combineTouchingSolids now defaults to.
TEST_F(ProcessingSerializationTest, ReadsCadSourcesSavedBeforeTheStepMesherRewrite) {
  LoadedPipeline const loaded = Load(R"({
  "version": 1,
  "modifiers": [
    {"modifier": "Source from CAD Model", "method": "From Model Viewer", "enabled": true,
     "collapsed": true,
     "properties": {"backend": "CadMesher", "bodySelection": 0, "linearDeflection": 0.02}},
    {"modifier": "Source from CAD Model", "method": "From File", "enabled": false,
     "collapsed": true,
     "properties": {"path": "../cad/part.step",
                    "step": {"backend": "CadMesher", "bodySelection": 0}}}
  ]
})");
  picojson::object const saved = Save(loaded);

  EXPECT_EQ(loaded.issues, std::vector<std::string>{});
  picojson::object const& viewer = Properties(saved, 0);
  EXPECT_EQ(viewer.at("backend").get<std::string>(), "Isotropic");
  EXPECT_TRUE(viewer.at("combineTouchingSolids").get<bool>());
  EXPECT_EQ(viewer.count("bodySelection"), 0u);
  EXPECT_DOUBLE_EQ(viewer.at("linearDeflection").get<double>(), 0.02);
  picojson::object const& step = Properties(saved, 1).at("step").get<picojson::object>();
  EXPECT_EQ(step.at("backend").get<std::string>(), "Isotropic");
  EXPECT_TRUE(step.at("combineTouchingSolids").get<bool>());
  EXPECT_EQ(step.count("bodySelection"), 0u);
}

TEST_F(ProcessingSerializationTest, TetrahedralizeAndNoSdfExportRoundTrip) {
  LoadedPipeline loaded = Load(R"({
  "version": 1,
  "modifiers": [
    {"modifier": "Tetrahedralize", "method": "Delaunay Refinement", "enabled": true,
     "collapsed": true,
     "properties": {"edgeSize": 0.25, "relativeToMeshSize": false,
                    "facetDistanceBound": 0.04, "facetAngleBound": 24,
                    "cellRadiusEdgeRatio": 2.5, "detectFeatures": false,
                    "sharpFeatureAngle": 45, "perturb": false, "exude": false, "odt": true}},
    {"modifier": "Embed Visual Mesh", "method": "Upstream Surface", "enabled": true,
     "collapsed": true, "properties": {"referenceIndex": 0}},
    {"modifier": "Export Mochi Model", "method": "SDF", "enabled": true, "collapsed": true,
     "properties": {"bakeSdf": false}}
  ]
})");
  fs::path const source = _rootCleanup.Path() / "cad" / "part.step";
  RefreshAutoExportPaths(loaded.modifiers, source.string());
  picojson::object const saved = Save(loaded);

  EXPECT_EQ(loaded.issues, std::vector<std::string>{});
  ASSERT_EQ(loaded.modifiers.size(), 3u);
  EXPECT_EQ(Modifier(saved, 0).at("modifier").get<std::string>(), "Tetrahedralize");
  EXPECT_EQ(Modifier(saved, 0).at("method").get<std::string>(), "Delaunay Refinement");
  picojson::object const& tet = Properties(saved, 0);
  EXPECT_DOUBLE_EQ(tet.at("edgeSize").get<double>(), 0.25);
  EXPECT_DOUBLE_EQ(tet.at("facetDistanceBound").get<double>(), 0.04);
  EXPECT_DOUBLE_EQ(tet.at("facetAngleBound").get<double>(), 24.0);
  EXPECT_DOUBLE_EQ(tet.at("cellRadiusEdgeRatio").get<double>(), 2.5);
  EXPECT_FALSE(tet.at("relativeToMeshSize").get<bool>());
  EXPECT_FALSE(tet.at("detectFeatures").get<bool>());
  EXPECT_DOUBLE_EQ(tet.at("sharpFeatureAngle").get<double>(), 45.0);
  EXPECT_FALSE(tet.at("perturb").get<bool>());
  EXPECT_FALSE(tet.at("exude").get<bool>());
  EXPECT_TRUE(tet.at("odt").get<bool>());
  EXPECT_EQ(Modifier(saved, 1).at("modifier").get<std::string>(), "Embed Visual Mesh");
  EXPECT_EQ(Modifier(saved, 1).at("method").get<std::string>(), "Upstream Surface");
  EXPECT_EQ(Properties(saved, 1).at("referenceIndex").get<double>(), 0.0);
  EXPECT_EQ(Modifier(saved, 2).at("modifier").get<std::string>(), "Export Mochi Model");
  EXPECT_EQ(Modifier(saved, 2).at("method").get<std::string>(), "SDF");
  EXPECT_FALSE(Properties(saved, 2).at("bakeSdf").get<bool>());
  EXPECT_EQ(
      loaded.modifiers[2]->ExportPath(),
      (_rootCleanup.Path() / "collision" / "part.mochi.h5").string());
  EXPECT_EQ(Properties(saved, 2).count("exportPath"), 0u);
}

TEST_F(ProcessingSerializationTest, ConstrainedTetrahedralizeRoundTrip) {
  LoadedPipeline const loaded = Load(R"({
  "version": 1,
  "modifiers": [
    {"modifier": "Tetrahedralize", "method": "Constrained Delaunay", "enabled": true,
     "collapsed": true,
     "properties": {"edgeSize": 0.25, "relativeToMeshSize": false, "iterations": 7,
                    "strict": true}}
  ]
})");
  picojson::object const saved = Save(loaded);

  EXPECT_EQ(loaded.issues, std::vector<std::string>{});
  ASSERT_EQ(loaded.modifiers.size(), 1u);
  EXPECT_EQ(Modifier(saved, 0).at("modifier").get<std::string>(), "Tetrahedralize");
  EXPECT_EQ(Modifier(saved, 0).at("method").get<std::string>(), "Constrained Delaunay");
  picojson::object const& tet = Properties(saved, 0);
  EXPECT_DOUBLE_EQ(tet.at("edgeSize").get<double>(), 0.25);
  EXPECT_FALSE(tet.at("relativeToMeshSize").get<bool>());
  EXPECT_EQ(tet.at("iterations").get<double>(), 7.0);
  EXPECT_TRUE(tet.at("strict").get<bool>());
}

// A Tetrahedralize reorders for locality unless the method it is loaded with has stored properties
// that don't turn reorderForLocality on; its other method reorders either way. A malformed value
// counts as an issue.
TEST_F(ProcessingSerializationTest, TetrahedralizeReordersUnlessLoadedWithItOff) {
  // An entry's properties, if it has any, whether it reorders, and how many issues it reports. An
  // entry without properties loads like a stage the editor adds.
  struct Row {
    std::string properties;
    bool reorders;
    std::size_t issues;
  };
  std::vector<Row> const rows{
      {"", true, 0},
      {R"(, "properties": {})", false, 0},
      {R"(, "properties": {"edgeSize": 0.25})", false, 0},
      {R"(, "properties": {"reorderForLocality": false})", false, 0},
      {R"(, "properties": {"reorderForLocality": true})", true, 0},
      {R"(, "properties": {"reorderForLocality": "true"})", false, 1},
  };

  std::vector<bool> expected;
  std::vector<bool> reorders;
  std::vector<std::size_t> expectedIssues;
  std::vector<std::size_t> issues;

  auto const savedReorders = [this](LoadedPipeline const& pipeline) {
    return Properties(Save(pipeline), 0).at("reorderForLocality").get<bool>();
  };

  std::unique_ptr<MeshProcessingModifier> const tetrahedralize =
      MakeProcessingModifier("Tetrahedralize");
  for (std::unique_ptr<MeshProcessingMethod> const& method : tetrahedralize->Methods()) {
    std::string const entry =
        std::string{R"({"modifier": "Tetrahedralize", "method": ")"} + method->Name() + '"';
    for (Row const& row : rows) {
      LoadedPipeline loaded =
          Load(R"({"version": 1, "modifiers": [)" + entry + row.properties + "}]}");
      ASSERT_EQ(loaded.modifiers.size(), 1u);
      expectedIssues.push_back(row.issues);
      issues.push_back(loaded.issues.size());

      // As loaded, then with the stage's other method, whose properties the pipeline doesn't store,
      // then with the loaded method again.
      MeshProcessingModifier& stage = *loaded.modifiers.front();
      expected.insert(expected.end(), {row.reorders, true, row.reorders});
      reorders.push_back(savedReorders(loaded));
      stage.SelectMethod(1 - stage.ActiveMethodIndex());
      reorders.push_back(savedReorders(loaded));
      stage.SelectMethod(1 - stage.ActiveMethodIndex());
      reorders.push_back(savedReorders(loaded));
    }
  }

  EXPECT_EQ(reorders, expected);
  EXPECT_EQ(issues, expectedIssues);
}

TEST_F(ProcessingSerializationTest, ListsWhatItCannotReadAndLoadsTheRest) {
  LoadedPipeline const loaded = Load(R"({
  "version": 1,
  "colour": "red",
  "editorState": {"cadScale": [1, 1, 1], "cadTilt": 0},
  "modifiers": [
    {"modifier": "Source from CAD Model", "method": "From Model Viewer", "enabeld": true,
     "properties": {"backend": "Quadric", "linearDeflexion": 0.02}},
    {"modifier": "Refine Mesh", "method": "Make It Nice", "enabled": true, "properties": {}},
    {"modifier": "Sharpen Mesh", "method": "Unsharp", "enabled": true, "properties": {}}
  ]
})");

  std::vector<std::string> const expected{
      "unknown field 'colour'",
      "editorState: 1 unreadable field",
      "modifiers[0] (Source from CAD Model: From Model Viewer): unknown field 'enabeld'",
      "modifiers[0] (Source from CAD Model: From Model Viewer): 2 unreadable properties",
      "modifiers[1] (Refine Mesh: Make It Nice): unknown method 'Make It Nice'",
      "modifiers[2] (Sharpen Mesh: Unsharp): unknown modifier 'Sharpen Mesh'",
  };
  EXPECT_EQ(loaded.issues, expected);
  EXPECT_EQ(loaded.modifiers.size(), 3u);
}

TEST_F(ProcessingSerializationTest, ListsValuesOfTheWrongType) {
  LoadedPipeline const loaded = Load(R"({
  "version": 1,
  "editorState": {"cadScale": "big"},
  "modifiers": [
    {"modifier": "Source from CAD Model", "method": "From Model Viewer", "enabled": "yes",
     "collapsed": 3, "properties": {"linearDeflection": "fine"}}
  ]
})");

  std::vector<std::string> const expected{
      "editorState: 1 unreadable field",
      "modifiers[0] (Source from CAD Model: From Model Viewer): 2 unreadable fields",
      "modifiers[0] (Source from CAD Model: From Model Viewer): 1 unreadable property",
  };
  EXPECT_EQ(loaded.issues, expected);
}

TEST_F(ProcessingSerializationTest, TubeEmbeddingRejectsMalformedPolyline) {
  for (char const* role : {"Embed Contact Skin", "Embed Visual Mesh"}) {
    SCOPED_TRACE(role);
    LoadedPipeline const loaded = Load(
        std::string{R"({"version": 1, "modifiers": [{"modifier": ")"} + role +
        R"(", "method": "Tube", "enabled": true, "properties": {}}]})");
    ASSERT_EQ(loaded.modifiers.size(), 1);
    StageMesh input;
    input.mesh.nodesPerElement = 2;
    input.mesh.coordinates = {0, 0, 0, 1};
    input.mesh.connectivity = {0, 1};
    mochi::Error error;

    StageMesh const output = loaded.modifiers.front()->Run(input, {}, error);

    EXPECT_FALSE(error.IsOK());
    EXPECT_NE(std::string{error.GetDescription()}.find("multiple of three"), std::string::npos);
    EXPECT_TRUE(output.mesh.coordinates.empty());
    EXPECT_TRUE(output.embedded.IsEmpty());

    input.mesh.coordinates = {0, 0, 0, 1, 0, 0};
    StageMesh const missingAxes =
        loaded.modifiers.front()->Run(input, {}, mochi::test::ExpectNotOK{});
    EXPECT_TRUE(missingAxes.mesh.coordinates.empty());
    EXPECT_TRUE(missingAxes.embedded.IsEmpty());

    input.elementFrameAxes = mochi::DynamicArray<mochi::real>{0, 1, 0, 0};
    StageMesh const malformedAxes =
        loaded.modifiers.front()->Run(input, {}, mochi::test::ExpectNotOK{});
    EXPECT_TRUE(malformedAxes.mesh.coordinates.empty());
    EXPECT_TRUE(malformedAxes.embedded.IsEmpty());
  }
}

TEST_F(ProcessingSerializationTest, TubeEmbeddingFollowsTransformedFrameAxes) {
  for (char const* role : {"Embed Contact Skin", "Embed Visual Mesh"}) {
    SCOPED_TRACE(role);
    LoadedPipeline const loaded = Load(std::string{R"({"version": 1, "modifiers": [
          {"modifier": "Apply SRT Transformation", "method": "SRT Transform", "enabled": true,
           "properties": {"rotation": [0.5, 0.5, 0.5, 0.5]}},
          {"modifier": ")"} + role + R"(", "method": "Tube", "enabled": true,
           "properties": {"radius": 0.125, "numCrossSectionSegments": 4}}]})");
    ASSERT_EQ(loaded.modifiers.size(), 2);
    StageMesh input;
    input.mesh.nodesPerElement = 2;
    input.mesh.coordinates = {0, 0, 0, 1, 0, 0, 2, 0, 0};
    input.mesh.connectivity = {0, 1, 1, 2};
    input.elementFrameAxes = mochi::DynamicArray<mochi::real>{0, 1, 0, 0, 0, 1};
    StageMesh const transformed = loaded.modifiers[0]->Run(input, {}, mochi::test::ExpectOK{});
    mochi::DynamicArray<mochi::real> const expectedAxes = {0, 0, 1, 1, 0, 0};
    ASSERT_TRUE(transformed.elementFrameAxes.has_value());
    EXPECT_SPAN_EQ(*transformed.elementFrameAxes, expectedAxes);

    for (StageMesh const& polyline : {input, transformed}) {
      StageMesh const output = loaded.modifiers[1]->Run(polyline, {}, mochi::test::ExpectOK{});
      EmbeddedMeshRole const meshRole = std::string{role} == "Embed Contact Skin"
          ? EmbeddedMeshRole::ContactSkin
          : EmbeddedMeshRole::VisualMesh;
      auto const& tube = output.embedded.Mesh(meshRole);
      ASSERT_TRUE(tube.has_value());
      ASSERT_TRUE(output.elementFrameAxes.has_value());
      EXPECT_SPAN_EQ(*output.elementFrameAxes, *polyline.elementFrameAxes);
      auto const nodes =
          mochi::Unflatten<mochi::Real3 const>(mochi::MakeConstSpan(polyline.mesh.coordinates));
      auto const axes =
          mochi::Unflatten<mochi::Real3 const>(mochi::MakeConstSpan(*polyline.elementFrameAxes));
      auto const positions =
          mochi::Unflatten<mochi::Real3 const>(mochi::MakeConstSpan(tube->coordinates));
      ASSERT_EQ(tube->GetNumNodes(), 18);
      for (int ring = 0; ring < 4; ++ring) {
        int const element = ring < 2 ? 0 : 1;
        mochi::Real3 const center = ring == 0 ? nodes[0]
            : ring == 3                       ? nodes[2]
                        : mochi::real{0.5} * (nodes[element] + nodes[element + 1]);
        EXPECT_NEAR_EQ(positions[4 * ring], center + mochi::real{0.125} * axes[element]);
      }
    }
  }
}

TEST_F(ProcessingSerializationTest, LoopSubdivisionRoundTrip) {
  LoadedPipeline const loaded = Load(R"({
  "version": 1,
  "modifiers": [
    {"modifier": "Embed Visual Mesh", "method": "Loop Subdivision", "enabled": true,
     "collapsed": true,
     "properties": {"numLevels": 2, "pinBoundaryCorners": true, "boundaryCornerAngle": 60,
                    "preserveCreases": true, "creaseAngle": 45, "splitCreases": true,
                    "maxWeightsPerNode": 24}}
  ]
})");
  picojson::object const saved = Save(loaded);

  EXPECT_EQ(loaded.issues, std::vector<std::string>{});
  EXPECT_EQ(Modifier(saved, 0).at("method").get<std::string>(), "Loop Subdivision");
  picojson::object const& loop = Properties(saved, 0);
  EXPECT_EQ(loop.at("numLevels").get<double>(), 2.0);
  EXPECT_TRUE(loop.at("pinBoundaryCorners").get<bool>());
  EXPECT_DOUBLE_EQ(loop.at("boundaryCornerAngle").get<double>(), 60.0);
  EXPECT_TRUE(loop.at("preserveCreases").get<bool>());
  EXPECT_DOUBLE_EQ(loop.at("creaseAngle").get<double>(), 45.0);
  EXPECT_TRUE(loop.at("splitCreases").get<bool>());
  EXPECT_EQ(loop.at("maxWeightsPerNode").get<double>(), 24.0);
}

// Consecutive Loop Subdivision embeddings both subdivide the unchanged surface they pass on, and
// each keeps the other's embedding.
TEST_F(ProcessingSerializationTest, LoopSubdivisionsEmbedInTheSurfaceTheyReceive) {
  LoadedPipeline const loaded = Load(R"({
  "version": 1,
  "modifiers": [
    {"modifier": "Embed Contact Skin", "method": "Loop Subdivision", "enabled": true,
     "properties": {"numLevels": 1}},
    {"modifier": "Embed Visual Mesh", "method": "Loop Subdivision", "enabled": true,
     "properties": {"numLevels": 2}}
  ]
})");
  ASSERT_EQ(loaded.modifiers.size(), 2u);
  StageMesh const sheet = FoldedSheet();

  StageMesh const skinned = loaded.modifiers[0]->Run(sheet, {}, mochi::test::ExpectOK{});
  StageMesh const output = loaded.modifiers[1]->Run(skinned, {}, mochi::test::ExpectOK{});

  EXPECT_EQ(output.mesh.coordinates, sheet.mesh.coordinates);
  EXPECT_EQ(output.mesh.connectivity, sheet.mesh.connectivity);
  ASSERT_TRUE(output.embedded.contactSkinMesh.has_value());
  ASSERT_TRUE(output.embedded.visualMesh.has_value());
  EXPECT_EQ(output.embedded.contactSkinMesh->GetNumNodes(), 9 + 16);
  EXPECT_EQ(output.embedded.contactSkinMesh->GetNumElements(), 8 * 4);
  EXPECT_EQ(output.embedded.visualMesh->GetNumElements(), 8 * 16);
  for (mochi::MeshData const* embedded :
       {&*output.embedded.contactSkinMesh, &*output.embedded.visualMesh}) {
    mochi::model::ValidateSkinning(
        *embedded->skinning,
        embedded->GetNumNodes(),
        sheet.mesh.GetNumNodes(),
        mochi::test::ExpectOK{});
  }
}

TEST_F(ProcessingSerializationTest, LoopSubdivisionRejectsOtherMeshesAndTooManyLevels) {
  LoadedPipeline const loaded = Load(R"({
  "version": 1,
  "modifiers": [
    {"modifier": "Embed Contact Skin", "method": "Loop Subdivision", "enabled": true,
     "properties": {}},
    {"modifier": "Embed Contact Skin", "method": "Loop Subdivision", "enabled": true,
     "properties": {"numLevels": 5}}
  ]
})");
  ASSERT_EQ(loaded.modifiers.size(), 2u);
  StageMesh polyline;
  polyline.mesh.nodesPerElement = 2;
  polyline.mesh.coordinates = {0, 0, 0, 1, 0, 0};
  polyline.mesh.connectivity = {0, 1};
  polyline.elementFrameAxes = mochi::DynamicArray<mochi::real>{0, 1, 0};
  StageMesh tetrahedral;
  tetrahedral.mesh.nodesPerElement = 4;
  tetrahedral.mesh.coordinates = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  tetrahedral.mesh.connectivity = {0, 1, 2, 3};

  for (StageMesh const& input : {polyline, tetrahedral}) {
    mochi::Error error;
    StageMesh const output = loaded.modifiers[0]->Run(input, {}, error);
    EXPECT_NE(std::string{error.GetDescription()}.find("triangle surface"), std::string::npos)
        << error.GetDescription();
    EXPECT_TRUE(output.embedded.IsEmpty());
  }
  mochi::Error error;
  StageMesh const tooDeep = loaded.modifiers[1]->Run(FoldedSheet(), {}, error);
  EXPECT_NE(std::string{error.GetDescription()}.find("at most 4"), std::string::npos)
      << error.GetDescription();
  EXPECT_TRUE(tooDeep.embedded.IsEmpty());
}
