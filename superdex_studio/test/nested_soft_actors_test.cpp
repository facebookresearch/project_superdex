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

#include "editors/nested_soft_actors.h"

#include "assets/prefab_constraints.h"

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/group_rw.h>
#include <mochi_physics/utils/mochi_model_utils.h>

#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

using namespace superdex::studio;
using mochi::real;
using mochi::operator""_r;

TEST(NestedSoftActorsTest, SelectsTheNodesNearTheLink) {
  mochi::Context* const context = mochi::CreateContext(0);
  mochi::Scene* const scene = context->CreateScene("nested soft actors test");
  mochi::test::ExpectOK error;
  // A 10 cm box link at the origin, and a soft model with nodes along z
  mochi::RigidActorParams box;
  constexpr real h = 0.05_r;
  std::array<real, 24> const corners = {-h, -h, -h, h, -h, -h, -h, h, -h, h, h, -h,
                                        -h, -h, h,  h, -h, h,  -h, h, h,  h, h, h};
  std::array<int, 36> const triangles = {0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 5, 0, 5, 4,
                                         2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5};
  box.shape = context->CreateTriMeshShape(corners, triangles, error);
  box.colliderType = mochi::ColliderType::Box;
  box.isStatic = true;
  mochi::Actor* const link = scene->CreateRigidActor(box, error);
  mochi::ModelData model;
  model.mesh.emplace();
  model.mesh->coordinates = {0_r, 0_r, 0_r, 0_r, 0_r, 0.05_r, 0_r, 0_r, 0.06_r, 0_r, 0_r, 0.08_r};
  mochi::prefab::NestedSoftActorPrefab soft;
  mochi::prefab::NestedSoftActorPrefab raised;
  raised.shapeTranslation = {0_r, 0_r, 0.03_r};

  std::vector<int> const inside =
      SelectSoftNodesNearLink(*link, *link, soft, model, 1_r, 1e-5_r, error);
  std::vector<int> const nearby =
      SelectSoftNodesNearLink(*link, *link, soft, model, 1_r, 0.02_r, error);
  std::vector<int> const raisedInside =
      SelectSoftNodesNearLink(*link, *link, raised, model, 1_r, 1e-5_r, error);

  EXPECT_EQ(inside, (std::vector<int>{0, 1}));
  EXPECT_EQ(nearby, (std::vector<int>{0, 1, 2}));
  EXPECT_EQ(raisedInside, (std::vector<int>{0}));
  context->DestroyScene(scene);
  mochi::DestroyContext(context);
}

// A hierarchy lists a nested soft actor under its link, or else the link its skinning weighs most,
// through the bot's bone links when it has them.
TEST(NestedSoftActorsTest, ListsUnderTheLinkThatMovesIt) {
  mochi::ModelData model;
  auto& skinning = model.mesh.emplace().skinning.emplace();
  skinning.weightsPerNode = 2;
  skinning.indices = {0, 1, 1, 2, 1, 0};
  skinning.weights = {0.4_r, 0.6_r, 0.5_r, 0.5_r, 0.3_r, 0.7_r};
  auto const linkName = [](int bone) { return "link" + std::to_string(bone); };
  mochi::prefab::NestedSoftActorPrefab soft;
  std::array<mochi::DynamicString, 3> const boneLinks = {"a", "b", "c"};

  std::string const byWeight = NestedSoftActorLink(soft, &model, {}, linkName);
  std::string const byBoneLink =
      NestedSoftActorLink(soft, &model, mochi::MakeConstSpan(boneLinks), linkName);
  std::string const unloaded = NestedSoftActorLink(soft, nullptr, {}, linkName);
  soft.link = "tip";
  std::string const byLink = NestedSoftActorLink(soft, &model, {}, linkName);

  EXPECT_EQ("link1", byWeight);
  EXPECT_EQ("b", byBoneLink);
  EXPECT_EQ("", unloaded);
  EXPECT_EQ("tip", byLink);
}

// A nested soft actor with a link is constrained to it at its model's constrained nodes.
TEST(NestedSoftActorsTest, ConstrainedNodeSetsComeFromTheModel) {
  mochi::prefab::NestedSoftActorPrefab soft;
  soft.link = "tip";
  mochi::ModelData model;
  model.constrainedNodes = mochi::DynamicArray<int>{2, 5};

  EXPECT_EQ(
      (std::vector<ConstrainedNodeSet>{{.link = "tip", .nodes = {2, 5}}}),
      CurrentConstrainedNodeSets(soft, &model, {}));
}

// Without a link, each skinning bone that fully weighs constrained nodes holds a set of them, in
// bone order, whatever influence slot the bone is in.
TEST(NestedSoftActorsTest, ConstrainedNodeSetsComeFromTheSkinningWithoutALink) {
  mochi::ModelData model;
  model.constrainedNodes = mochi::DynamicArray<int>{0, 1, 2};
  auto& skinning = model.mesh.emplace().skinning.emplace();
  skinning.weightsPerNode = 2;
  skinning.indices = {1, 3, 3, 1, 1, 3, 3, 1};
  skinning.weights = {1_r, 0_r, 1_r, 0_r, 1_r, 0_r, 0.5_r, 0.5_r};

  EXPECT_EQ(
      (std::vector<ConstrainedNodeSet>{
          {.link = "a", .bone = 1, .nodes = {0, 2}}, {.link = "c", .bone = 3, .nodes = {1}}}),
      CurrentConstrainedNodeSets({}, &model, {"r", "a", "b", "c"}));
}

// Writing two constrained node sets into a model gives it their nodes, and skinning where each
// set's link alone skins its nodes and both skin the others by inverse squared distance, keeping
// its mesh. A node may be constrained to one link only.
TEST(NestedSoftActorsTest, WritesConstrainedNodesIntoTheModel) {
  mochi::ModelData model;
  auto& mesh = model.mesh.emplace();
  mesh.nodesPerElement = 4;
  mesh.coordinates = {0_r, 0_r, 0_r, 1_r, 1_r, 0_r, 3_r, 0_r, 1_r, 4_r, 0_r, 0_r};
  mesh.connectivity = {0, 1, 2, 3};
  std::string const path =
      (std::filesystem::path(testing::TempDir()) / "constrained.mochi.h5").string();
  mochi::model_utils::SaveToFile(model, path, mochi::FileFormat::H5, mochi::test::ExpectOK{});
  std::vector<ConstrainedNodeSet> sets = {
      {.link = "a", .bone = 5, .nodes = {0}}, {.link = "b", .bone = 2, .nodes = {3}}};

  WriteConstrainedNodes(path, sets, mochi::test::ExpectOK{});

  mochi::ModelData const written = mochi::model_utils::LoadFromFile(path, mochi::test::ExpectOK{});
  EXPECT_EQ(mochi::DynamicArray<int>({0, 3}), written.constrainedNodes);
  ASSERT_TRUE(written.mesh->skinning.has_value());
  EXPECT_EQ(2, written.mesh->skinning->weightsPerNode);
  EXPECT_EQ((mochi::DynamicArray<int>{5, 2, 5, 2, 5, 2, 5, 2}), written.mesh->skinning->indices);
  // Node 1 is at squared distances 2 and 10, node 2 at 10 and 2
  std::array<mochi::real, 8> const expected = {
      1_r, 0_r, 5_r / 6_r, 1_r / 6_r, 1_r / 6_r, 5_r / 6_r, 0_r, 1_r};
  for (int i = 0; i < 8; ++i) {
    EXPECT_NEAR(expected[i], written.mesh->skinning->weights[i], 1e-6_r);
  }
  EXPECT_EQ(mesh.coordinates, written.mesh->coordinates);

  sets[1].nodes = {0};
  WriteConstrainedNodes(path, sets, mochi::test::ExpectNotOK{});
}

static std::string ReadFile(std::string const& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), {}};
}

// Writes a one-tetrahedron Mochi model to @p path, with a ROM when @p rom.
static void WriteTetrahedronModel(std::string const& path, bool rom) {
  auto const writer = mochi::CreateGroupWriterHDF5(path, mochi::test::ExpectOK{});
  {
    auto const mesh = writer->EnterGroup("mesh", mochi::test::ExpectOK{});
    std::array<mochi::real, 12> const coordinates = {
        0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 0_r, 1_r, 0_r, 0_r, 0_r, 1_r};
    std::array<int, 4> const connectivity = {0, 1, 2, 3};
    std::array<size_t, 2> const coordinatesDims = {4, 3};
    std::array<size_t, 2> const connectivityDims = {1, 4};
    writer->AddDataSet(
        "coordinates",
        mochi::MakeConstSpan(coordinates),
        mochi::MakeConstSpan(coordinatesDims),
        mochi::test::ExpectOK{});
    writer->AddDataSet(
        "connectivity",
        mochi::MakeConstSpan(connectivity),
        mochi::MakeConstSpan(connectivityDims),
        mochi::test::ExpectOK{});
  }
  if (rom) {
    auto const romGroup = writer->EnterGroup("rom", mochi::test::ExpectOK{});
  }
}

// Constrained nodes that are not one non-empty set per link bone, or a model whose ROM rewriting it
// would drop, fail and leave the model file as it was.
TEST(NestedSoftActorsTest, RejectedConstrainedNodesLeaveTheModelUnchanged) {
  std::string const path =
      (std::filesystem::path(testing::TempDir()) / "rejected.mochi.h5").string();
  WriteTetrahedronModel(path, false);
  std::string const original = ReadFile(path);
  std::vector<std::vector<ConstrainedNodeSet>> const invalid = {
      {},
      {{.link = "a", .bone = 0, .nodes = {}}},
      {{.link = "a", .bone = -1, .nodes = {0}}, {.link = "b", .bone = 2, .nodes = {1}}}};
  for (auto const& sets : invalid) {
    WriteConstrainedNodes(path, sets, mochi::test::ExpectNotOK{});
    EXPECT_EQ(original, ReadFile(path));
  }
  std::vector<ConstrainedNodeSet> const valid = {{.link = "a", .bone = 0, .nodes = {0}}};
  WriteConstrainedNodes(path, valid, mochi::test::ExpectOK{});
  EXPECT_FALSE(
      std::filesystem::exists(
          std::filesystem::path(testing::TempDir()) / ".tmp.rejected.mochi.h5"));

  WriteTetrahedronModel(path, true);
  std::string const withRom = ReadFile(path);
  WriteConstrainedNodes(path, valid, mochi::test::ExpectNotOK{});
  EXPECT_EQ(withRom, ReadFile(path));
}

// Writing the constrained nodes of several models writes none while one of them cannot be written,
// leaving no file behind, and all of them once they can be.
TEST(NestedSoftActorsTest, WritesNoModelUnlessItCanWriteThemAll) {
  std::filesystem::path const dir = std::filesystem::path(testing::TempDir()) / "write_all";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  std::string const a = (dir / "a.mochi.h5").string();
  std::string const b = (dir / "b.mochi.h5").string();
  WriteTetrahedronModel(a, false);
  WriteTetrahedronModel(b, false);
  std::string const original = ReadFile(a);
  // Both of b's links constrain node 0
  std::map<std::string, std::vector<ConstrainedNodeSet>> models = {
      {a, {{.link = "a", .bone = 0, .nodes = {1}}}},
      {b, {{.link = "a", .bone = 0, .nodes = {0}}, {.link = "b", .bone = 1, .nodes = {0}}}}};

  std::vector<std::string> const failed = WriteConstrainedNodes(models, mochi::test::ExpectNotOK{});
  std::string const afterFailure = ReadFile(a);
  auto const filesAfterFailure = std::distance(std::filesystem::directory_iterator(dir), {});
  models[b][1].nodes = {3};
  std::vector<std::string> const written = WriteConstrainedNodes(models, mochi::test::ExpectOK{});

  EXPECT_TRUE(failed.empty());
  EXPECT_EQ(original, afterFailure);
  EXPECT_EQ(2, filesAfterFailure);
  EXPECT_EQ((std::vector<std::string>{a, b}), written);
  EXPECT_EQ(
      mochi::DynamicArray<int>({1}),
      mochi::model_utils::LoadFromFile(a, mochi::test::ExpectOK{}).constrainedNodes);
  EXPECT_EQ(
      mochi::DynamicArray<int>({0, 3}),
      mochi::model_utils::LoadFromFile(b, mochi::test::ExpectOK{}).constrainedNodes);
  EXPECT_EQ(2, std::distance(std::filesystem::directory_iterator(dir), {}));
}

// The first nested soft actor of an articulated actor makes it a soft-skinned actor, listed after
// the articulated ones, and removing its last, with its constraints, makes it articulated again.
TEST(NestedSoftActorsTest, NestedSoftActorsMoveTheirActorBetweenArticulatedAndSoftSkinned) {
  mochi::prefab::ScenePrefab prefab;
  auto& actors = prefab.actors;
  actors.articulated.push_back().name = "arm";
  actors.articulated.push_back().name = "hand";
  mochi::prefab::NestedSoftActorPrefab pad;
  pad.name = "pad";

  int const arm = AddNestedSoftActor(actors, 0, pad);
  AppendConstraint(prefab.constraints, mochi::ConstraintType::DeformableNodeToRigid);
  prefab.constraints.deformableNodeToRigid[0].deformableActorName = mochi::DynamicString{"arm/pad"};

  EXPECT_EQ(1, arm);
  EXPECT_EQ("hand", std::string(ArticulatedActorAt(actors, 0)->name));
  EXPECT_EQ("arm", std::string(ArticulatedActorAt(actors, arm)->name));
  EXPECT_EQ(1, mochi::isize(NestedSoftActorsAt(actors, arm)));

  RemoveNestedSoftActor(prefab, arm, 0);
  MakeEmptySoftSkinnedActorsArticulated(actors);

  EXPECT_TRUE(actors.softSkinned.empty());
  EXPECT_EQ("arm", std::string(ArticulatedActorAt(actors, 1)->name));
  EXPECT_TRUE(CollectConstraints(prefab.constraints).empty());
}
