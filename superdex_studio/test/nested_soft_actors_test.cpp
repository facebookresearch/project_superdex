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
#include <string>
#include <vector>

using namespace superdex::studio;
using mochi::operator""_r;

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
