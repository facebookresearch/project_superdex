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

#include "meshing/loop_subdivision_skinning.h"

#include <mochi_core/geometry/model_utils.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array_utils.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

using namespace mochi;
using namespace superdex::studio;

namespace {

using Row = std::map<int, double>;
using Point = std::array<real, 3>;

MeshData TriangleMesh(std::vector<Point> const& nodes, std::vector<int> const& triangles) {
  MeshData mesh;
  mesh.nodesPerElement = 3;
  for (Point const& node : nodes) {
    mesh.coordinates.append(node);
  }
  mesh.connectivity.assign(triangles.begin(), triangles.end());
  return mesh;
}

Span<Real3 const> Nodes(MeshData const& mesh) {
  return Unflatten<Real3 const>(MakeConstSpan(mesh.coordinates));
}

// A unit square of two triangles.
MeshData Square() {
  return TriangleMesh({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, {0, 1, 2, 0, 2, 3});
}

// Node 0 surrounded by six triangles, whose rim nodes 1-6 lie on the unit circle at heights @p z.
MeshData HexFan(std::array<real, 6> const& z = {}) {
  std::vector<Point> nodes{{0, 0, 0}};
  std::vector<int> triangles;
  for (int k = 0; k < 6; ++k) {
    real const angle = static_cast<real>(k) * kPI / 3_r;
    nodes.push_back({Cos(angle), Sin(angle), z[k]});
    triangles.insert(triangles.end(), {0, 1 + k, 1 + (k + 1) % 6});
  }
  return TriangleMesh(nodes, triangles);
}

// A closed surface whose nodes all have three neighbors.
MeshData Tetrahedron() {
  return TriangleMesh(
      {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}}, {0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2});
}

// A closed surface whose nodes all have four neighbors.
MeshData Octahedron() {
  return TriangleMesh(
      {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}},
      {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5});
}

// The surface of the cube [-1, 1]^3, two triangles per side, wound outward. Node i is the corner
// whose x, y, z are positive where bits 0, 1, 2 of i are set.
MeshData Cube() {
  constexpr int kNumCorners = 8;
  std::vector<Point> nodes;
  nodes.reserve(kNumCorners);
  for (int i = 0; i < kNumCorners; ++i) {
    nodes.push_back({i & 1 ? 1_r : -1_r, i & 2 ? 1_r : -1_r, i & 4 ? 1_r : -1_r});
  }
  constexpr std::array<std::array<int, 4>, 6> kSides{{
      {0, 4, 6, 2},
      {1, 3, 7, 5},
      {0, 1, 5, 4},
      {2, 6, 7, 3},
      {0, 2, 3, 1},
      {4, 5, 7, 6},
  }};
  std::vector<int> triangles;
  for (auto const& q : kSides) {
    triangles.insert(triangles.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
  }
  return TriangleMesh(nodes, triangles);
}

// A 3x3 grid of nodes (index 3 * row + column) folded by 90 degrees along its middle column: column
// 0 lies in the plane x = 0 and column 2 in the plane z = 0. Node 4 is interior to the fold, and
// nodes 1 and 7 end it on the boundary.
MeshData FoldedSheet() {
  std::vector<Point> nodes;
  for (int row = 0; row < 3; ++row) {
    real const y = static_cast<real>(row);
    nodes.insert(nodes.end(), {{0, y, 1}, {0, y, 0}, {1, y, 0}});
  }
  std::vector<int> triangles;
  for (int row = 0; row < 2; ++row) {
    for (int column = 0; column < 2; ++column) {
      int const n = 3 * row + column;
      triangles.insert(triangles.end(), {n, n + 1, n + 4, n, n + 4, n + 3});
    }
  }
  return TriangleMesh(nodes, triangles);
}

// A hex fan with a ridge along the edge from node 0 to rim node 4: the triangles beside it slope
// down at 45 degrees on either side, so their normals differ by 90 degrees. The other interior
// edges fold by at most 45 degrees, so with a cutoff between the two, node 0 has a single crease.
MeshData Dart() {
  real const ridgeSlope = -std::sqrt(3_r) / 2_r;
  return HexFan({0, 0, ridgeSlope, 0, ridgeSlope, 0});
}

// The nonzero skinning weights of @p node, by host node.
Row SkinningRow(MeshData const& mesh, int node) {
  SkinningData const& skinning = *mesh.skinning;
  Row row;
  for (int k = node * skinning.weightsPerNode; k < (node + 1) * skinning.weightsPerNode; ++k) {
    if (skinning.weights[k] != 0_r) {
      row[skinning.indices[k]] += skinning.weights[k];
    }
  }
  return row;
}

void ExpectRow(MeshData const& mesh, int node, Row const& expected) {
  Row const row = SkinningRow(mesh, node);
  ASSERT_EQ(row.size(), expected.size()) << "node " << node;
  for (auto const& [index, weight] : expected) {
    ASSERT_EQ(row.count(index), 1u) << "node " << node << " lacks host node " << index;
    EXPECT_NEAR(row.at(index), weight, 1e-6) << "node " << node << ", host node " << index;
  }
}

// The positions of @p mesh's nodes when skinned to host nodes at @p hostNodes.
std::vector<Real3> Skin(MeshData const& mesh, Span<Real3 const> hostNodes) {
  std::vector<Real3> positions;
  for (int node = 0; node < mesh.GetNumNodes(); ++node) {
    Real3 position{};
    for (auto const& [index, weight] : SkinningRow(mesh, node)) {
      position += static_cast<real>(weight) * hostNodes[index];
    }
    positions.push_back(position);
  }
  return positions;
}

// The node of @p mesh at @p position.
int FindNode(MeshData const& mesh, Real3 const& position) {
  Span<Real3 const> const nodes = Nodes(mesh);
  for (int node = 0; node < isize(nodes); ++node) {
    if (NearEqual(nodes[node], position, 1e-5_r)) {
      return node;
    }
  }
  ADD_FAILURE() << "No node at the expected position.";
  return 0;
}

// Undirected edges of @p mesh's triangles, with the number of triangles each belongs to.
std::map<std::pair<int, int>, int> EdgeTriangleCounts(MeshData const& mesh) {
  std::map<std::pair<int, int>, int> counts;
  for (int t = 0; t < mesh.GetNumElements(); ++t) {
    for (int i = 0; i < 3; ++i) {
      int const a = mesh.connectivity[3 * t + i];
      int const b = mesh.connectivity[3 * t + (i + 1) % 3];
      ++counts[{Min(a, b), Max(a, b)}];
    }
  }
  return counts;
}

int CountBoundaryEdges(MeshData const& mesh) {
  int count = 0;
  for (auto const& [edge, triangles] : EdgeTriangleCounts(mesh)) {
    count += triangles == 1 ? 1 : 0;
  }
  return count;
}

int CountDistinctPositions(MeshData const& mesh) {
  std::set<std::array<real, 3>> positions;
  for (Real3 const& node : Nodes(mesh)) {
    positions.insert({node[0], node[1], node[2]});
  }
  return static_cast<int>(positions.size());
}

// Checks what GenerateLoopSubdivisionSkinMesh promises of every @p mesh it generates from @p host.
void ExpectValidSkinMesh(MeshData const& host, MeshData const& mesh) {
  ASSERT_EQ(mesh.nodesPerElement, 3);
  ASSERT_TRUE(mesh.skinning.has_value());
  model::ValidateSkinning(*mesh.skinning, mesh.GetNumNodes(), host.GetNumNodes(), test::ExpectOK{});
  SkinningData const& skinning = *mesh.skinning;
  for (int node = 0; node < mesh.GetNumNodes(); ++node) {
    // Each row lists its host nodes in increasing order, then repeats the last with zero weight.
    bool padding = false;
    int previousIndex = -1;
    for (int k = node * skinning.weightsPerNode; k < (node + 1) * skinning.weightsPerNode; ++k) {
      real const weight = skinning.weights[k];
      EXPECT_GE(weight, 0_r);
      if (weight == 0_r) {
        EXPECT_EQ(skinning.indices[k], previousIndex);
        padding = true;
      } else {
        EXPECT_FALSE(padding) << "node " << node << " has a weight after its padding";
        EXPECT_GT(skinning.indices[k], previousIndex);
        previousIndex = skinning.indices[k];
      }
    }
  }
  std::vector<Real3> const skinned = Skin(mesh, Nodes(host));
  for (int node = 0; node < mesh.GetNumNodes(); ++node) {
    EXPECT_NEAR_TOL(skinned[node], Nodes(mesh)[node], 1e-5_r) << "node " << node;
  }
  std::vector<bool> isReferenced(mesh.GetNumNodes(), false);
  for (int const node : mesh.connectivity) {
    isReferenced[node] = true;
  }
  EXPECT_EQ(std::count(isReferenced.begin(), isReferenced.end(), false), 0);
}

MeshData Subdivide(MeshData const& host, LoopSubdivisionParams const& params = {}) {
  MeshData mesh = GenerateLoopSubdivisionSkinMesh(host, params, test::ExpectOK{});
  ExpectValidSkinMesh(host, mesh);
  return mesh;
}

} // namespace

TEST(GenerateLoopSubdivisionSkinMesh, SplitsATriangleIntoFourWoundLikeIt) {
  MeshData const host = TriangleMesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {0, 1, 2});

  MeshData const mesh = Subdivide(host);

  // Host nodes keep their indices, and edges (0, 1), (0, 2), (1, 2) add nodes 3, 4, 5.
  DynamicArray<int> const expectedConnectivity = {0, 3, 4, 3, 1, 5, 4, 5, 2, 3, 5, 4};
  EXPECT_EQ(mesh.connectivity, expectedConnectivity);
  // Every node is on the boundary, so moves along it.
  ExpectRow(mesh, 0, {{0, 0.75}, {1, 0.125}, {2, 0.125}});
  ExpectRow(mesh, 3, {{0, 0.5}, {1, 0.5}});
  for (int t = 0; t < mesh.GetNumElements(); ++t) {
    Real3 const& a = Nodes(mesh)[mesh.connectivity[3 * t]];
    Real3 const& b = Nodes(mesh)[mesh.connectivity[3 * t + 1]];
    Real3 const& c = Nodes(mesh)[mesh.connectivity[3 * t + 2]];
    EXPECT_GT(Cross(b - a, c - a)[2], 0_r) << "triangle " << t;
  }
}

TEST(GenerateLoopSubdivisionSkinMesh, InteriorNodesAndEdgesUseLoopWeights) {
  MeshData const host = HexFan();

  MeshData const mesh = Subdivide(host);

  // A node with six neighbors keeps 5/8 and takes 1/16 from each.
  ExpectRow(
      mesh,
      0,
      {{0, 5.0 / 8.0},
       {1, 1.0 / 16.0},
       {2, 1.0 / 16.0},
       {3, 1.0 / 16.0},
       {4, 1.0 / 16.0},
       {5, 1.0 / 16.0},
       {6, 1.0 / 16.0}});
  // The node on interior edge (0, 1) takes 3/8 from its ends and 1/8 from the opposite nodes 2, 6.
  Span<Real3 const> const hostNodes = Nodes(host);
  Real3 const spokeNode =
      0.375_r * (hostNodes[0] + hostNodes[1]) + 0.125_r * (hostNodes[2] + hostNodes[6]);
  ExpectRow(mesh, FindNode(mesh, spokeNode), {{0, 0.375}, {1, 0.375}, {2, 0.125}, {6, 0.125}});
  // A boundary node keeps 3/4 and takes 1/8 from each boundary neighbor.
  ExpectRow(mesh, 1, {{1, 0.75}, {2, 0.125}, {6, 0.125}});
}

TEST(GenerateLoopSubdivisionSkinMesh, ExtraordinaryNodesUseLoopsOriginalWeights) {
  // Loop's weight per neighbor is (5/8 - (3/8 + cos(2 pi / n) / 4)^2) / n for n neighbors.
  MeshData const tetrahedron = Subdivide(Tetrahedron());
  MeshData const octahedron = Subdivide(Octahedron());

  ExpectRow(tetrahedron, 0, {{0, 7.0 / 16.0}, {1, 3.0 / 16.0}, {2, 3.0 / 16.0}, {3, 3.0 / 16.0}});
  ExpectRow(
      octahedron,
      4,
      {{4, 132.0 / 256.0},
       {0, 31.0 / 256.0},
       {1, 31.0 / 256.0},
       {2, 31.0 / 256.0},
       {3, 31.0 / 256.0}});
}

TEST(GenerateLoopSubdivisionSkinMesh, CountsFollowTheLevelsForOpenClosedAndDisconnectedSurfaces) {
  // A closed tetrahedron (4 nodes, 6 edges) beside an open triangle (3 nodes, 3 edges).
  MeshData const host = TriangleMesh(
      {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}, {3, 0, 0}, {4, 0, 0}, {3, 1, 0}},
      {0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2, 4, 5, 6});

  MeshData const mesh = Subdivide(host, {.numLevels = 2});

  // Level 1 adds 9 edge nodes and has 33 edges (each splits, and each triangle adds 3); level 2
  // adds a node on each of those.
  EXPECT_EQ(mesh.GetNumNodes(), 7 + 9 + 33);
  EXPECT_EQ(mesh.GetNumElements(), 5 * 16);
  // The components stay separate.
  for (int node = 0; node < mesh.GetNumNodes(); ++node) {
    Row const row = SkinningRow(mesh, node);
    bool const inTriangle = row.begin()->first >= 4;
    EXPECT_EQ(row.rbegin()->first >= 4, inTriangle) << "node " << node;
  }
}

TEST(GenerateLoopSubdivisionSkinMesh, ReproducesAffineMotionsOfTheHost) {
  MeshData const host = FoldedSheet();
  MeshData const mesh =
      Subdivide(host, {.numLevels = 3, .boundaryCornerAngle = 45_r, .creaseAngle = 30_r});
  auto const move = [](Real3 const& p) {
    return Real3{
        1.5_r * p[0] + 0.2_r * p[1] - 0.3_r * p[2] + 0.5_r,
        0.1_r * p[0] + 0.8_r * p[1] + 0.4_r * p[2] - 1_r,
        -0.2_r * p[0] + 0.3_r * p[1] + 1.1_r * p[2] + 2_r};
  };
  std::vector<Real3> movedHost;
  for (Real3 const& node : Nodes(host)) {
    movedHost.push_back(move(node));
  }

  std::vector<Real3> const skinned = Skin(mesh, MakeConstSpan(movedHost));

  for (int node = 0; node < mesh.GetNumNodes(); ++node) {
    EXPECT_NEAR_TOL(skinned[node], move(Nodes(mesh)[node]), 1e-5_r) << "node " << node;
  }
}

TEST(GenerateLoopSubdivisionSkinMesh, BoundaryCornersStayPinnedAboveTheirCutoff) {
  MeshData const host = Square();

  MeshData const pinned = Subdivide(host, {.numLevels = 3, .boundaryCornerAngle = 80_r});
  MeshData const smooth = Subdivide(host, {.numLevels = 1, .boundaryCornerAngle = 100_r});

  for (int corner = 0; corner < 4; ++corner) {
    ExpectRow(pinned, corner, {{corner, 1.0}});
    EXPECT_EQ(Nodes(pinned)[corner], Nodes(host)[corner]);
  }
  ExpectRow(smooth, 0, {{0, 0.75}, {1, 0.125}, {3, 0.125}});
}

TEST(GenerateLoopSubdivisionSkinMesh, AStraightBoundaryIsNoCornerEvenAtAZeroCutoff) {
  // Two unit squares side by side; nodes 1 and 4 continue the boundary straight.
  MeshData const host = TriangleMesh(
      {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0}, {1, 1, 0}, {2, 1, 0}},
      {0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4});

  MeshData const mesh = Subdivide(host, {.boundaryCornerAngle = 0_r});

  ExpectRow(mesh, 0, {{0, 1.0}});
  ExpectRow(mesh, 1, {{1, 0.75}, {0, 0.125}, {2, 0.125}});
}

TEST(GenerateLoopSubdivisionSkinMesh, CreasesAboveTheirCutoffStaySharp) {
  MeshData const host = FoldedSheet();

  MeshData const creased = Subdivide(host, {.creaseAngle = 89_r});
  MeshData const smooth = Subdivide(host, {.creaseAngle = 91_r});

  // Node 4 has two creases, so moves along them.
  ExpectRow(creased, 4, {{4, 0.75}, {1, 0.125}, {7, 0.125}});
  // Nodes 1 and 7 join the crease to the boundary, which pins them.
  ExpectRow(creased, 1, {{1, 1.0}});
  ExpectRow(creased, 7, {{7, 1.0}});
  // The crease's halves meet at its midpoint.
  Span<Real3 const> const hostNodes = Nodes(host);
  ExpectRow(
      creased, FindNode(creased, 0.5_r * (hostNodes[1] + hostNodes[4])), {{1, 0.5}, {4, 0.5}});
  EXPECT_EQ(SkinningRow(smooth, 4).size(), 7u);
}

TEST(GenerateLoopSubdivisionSkinMesh, AFlatEdgeIsNoCreaseEvenAtAZeroCutoff) {
  MeshData const mesh = Subdivide(HexFan(), {.creaseAngle = 0_r});

  EXPECT_EQ(SkinningRow(mesh, 0).size(), 7u);
}

TEST(GenerateLoopSubdivisionSkinMesh, ADartIsSmoothedLikeAnInteriorNode) {
  MeshData const host = Dart();

  MeshData const mesh = Subdivide(host, {.creaseAngle = 60_r});

  ExpectRow(
      mesh,
      0,
      {{0, 5.0 / 8.0},
       {1, 1.0 / 16.0},
       {2, 1.0 / 16.0},
       {3, 1.0 / 16.0},
       {4, 1.0 / 16.0},
       {5, 1.0 / 16.0},
       {6, 1.0 / 16.0}});
  Span<Real3 const> const hostNodes = Nodes(host);
  ExpectRow(mesh, FindNode(mesh, 0.5_r * (hostNodes[0] + hostNodes[4])), {{0, 0.5}, {4, 0.5}});
  ExpectRow(mesh, 4, {{4, 1.0}});
}

TEST(GenerateLoopSubdivisionSkinMesh, CreasesAndCornersKeepACubeExactThroughLevels) {
  MeshData const host = Cube();

  MeshData const creased = Subdivide(host, {.numLevels = 3, .creaseAngle = 45_r});
  MeshData const smooth = Subdivide(host, {.numLevels = 3});

  EXPECT_EQ(creased.GetNumElements(), 12 * 64);
  // Three creases pin each corner, the cube's edges subdivide as straight creases, and its sides
  // stay flat, so every node stays on the cube.
  for (int corner = 0; corner < 8; ++corner) {
    ExpectRow(creased, corner, {{corner, 1.0}});
  }
  for (Real3 const& node : Nodes(creased)) {
    EXPECT_NEAR(Max(Abs(node[0]), Max(Abs(node[1]), Abs(node[2]))), 1_r, 1e-5_r);
  }
  EXPECT_LT(Norm(Nodes(smooth)[7]), 0.9_r * Norm(Nodes(host)[7]));
}

TEST(GenerateLoopSubdivisionSkinMesh, SplittingCreasesGivesEachSideItsOwnNodes) {
  MeshData const host = Cube();

  MeshData const mesh = Subdivide(host, {.creaseAngle = 45_r, .splitCreases = true});

  // Each side becomes its own patch of 9 nodes (2 triangles' corners and 5 edges), bounded by the
  // halves of its 4 cube edges. Copies share their originals' positions and skinning.
  EXPECT_EQ(mesh.GetNumNodes(), 6 * 9);
  EXPECT_EQ(mesh.GetNumElements(), 12 * 4);
  EXPECT_EQ(CountBoundaryEdges(mesh), 6 * 8);
  EXPECT_EQ(CountDistinctPositions(mesh), 8 + 18);
}

TEST(GenerateLoopSubdivisionSkinMesh, SplittingCreasesLeavesTheTipOfADartWhole) {
  MeshData const host = Dart();

  MeshData const unsplit = Subdivide(host, {.creaseAngle = 60_r});
  MeshData const split = Subdivide(host, {.creaseAngle = 60_r, .splitCreases = true});

  // The crease's midpoint and its boundary end are copied; its tip is not.
  EXPECT_EQ(split.GetNumNodes(), unsplit.GetNumNodes() + 2);
  EXPECT_EQ(CountBoundaryEdges(split), CountBoundaryEdges(unsplit) + 4);
}

TEST(GenerateLoopSubdivisionSkinMesh, RejectsNodesNeedingMoreWeightsThanAllowed) {
  // The hex fan's center needs 7 weights after one level.
  MeshData const host = HexFan();

  MeshData const tooFew =
      GenerateLoopSubdivisionSkinMesh(host, {.maxWeightsPerNode = 6}, test::ExpectNotOK{});
  MeshData const enough = Subdivide(host, {.maxWeightsPerNode = 7});

  EXPECT_TRUE(tooFew.IsEmpty());
  EXPECT_EQ(enough.skinning->weightsPerNode, 7);
}

TEST(GenerateLoopSubdivisionSkinMesh, RejectsNodesNeedingMoreWeightsAtALaterLevel) {
  int const firstLevelWeights = Subdivide(Cube()).skinning->weightsPerNode;
  int const secondLevelWeights = Subdivide(Cube(), {.numLevels = 2}).skinning->weightsPerNode;
  ASSERT_GT(secondLevelWeights, firstLevelWeights);

  EXPECT_TRUE(
      GenerateLoopSubdivisionSkinMesh(
          Cube(), {.numLevels = 2, .maxWeightsPerNode = firstLevelWeights}, test::ExpectNotOK{})
          .IsEmpty());
}

TEST(GenerateLoopSubdivisionSkinMesh, RejectsInvalidParameters) {
  real const nan = std::numeric_limits<real>::quiet_NaN();
  real const infinity = std::numeric_limits<real>::infinity();
  std::vector<LoopSubdivisionParams> const invalid = {
      {.numLevels = 0},
      {.boundaryCornerAngle = -1_r},
      {.boundaryCornerAngle = 181_r},
      {.boundaryCornerAngle = nan},
      {.creaseAngle = infinity},
      {.splitCreases = true},
      {.maxWeightsPerNode = 0},
  };
  for (LoopSubdivisionParams const& params : invalid) {
    EXPECT_TRUE(GenerateLoopSubdivisionSkinMesh(Square(), params, test::ExpectNotOK{}).IsEmpty());
  }
}

TEST(GenerateLoopSubdivisionSkinMesh, RejectsInvalidHosts) {
  MeshData tetrahedral = Square();
  tetrahedral.nodesPerElement = 4;
  tetrahedral.connectivity = {0, 1, 2, 3};
  MeshData partialNode = Square();
  partialNode.coordinates.push_back(0_r);
  MeshData partialTriangle = Square();
  partialTriangle.connectivity.push_back(1);
  MeshData noTriangles = Square();
  noTriangles.connectivity.clear();
  MeshData outOfRange = Square();
  outOfRange.connectivity[5] = 4;
  MeshData nonFinite = Square();
  nonFinite.coordinates[4] = std::numeric_limits<real>::infinity();
  MeshData unreferencedNode = Square();
  for (real const coordinate : {2_r, 2_r, 0_r}) {
    unreferencedNode.coordinates.push_back(coordinate);
  }
  // Each host, and a word of the error it should fail with.
  std::vector<std::pair<MeshData, char const*>> const invalid = {
      {tetrahedral, "triangle mesh"},
      {partialNode, "multiple of 3"},
      {partialTriangle, "three indices"},
      {noTriangles, "at least one triangle"},
      {outOfRange, "out-of-bounds"},
      {nonFinite, "non-finite"},
      {unreferencedNode, "belong to a triangle"},
      {TriangleMesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {0, 0, 1}), "distinct nodes"},
      {TriangleMesh({{0, 0, 0}, {1, 0, 0}, {2, 0, 0}}, {0, 1, 2}), "nonzero area"},
      {TriangleMesh({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, {0, 1, 2, 0, 3, 2}),
       "consistently wound"},
      {TriangleMesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {0, 1, 2, 0, 2, 1}), "duplicate triangles"},
      {TriangleMesh(
           {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}}, {0, 1, 2, 1, 0, 3, 0, 1, 4}),
       "at most two triangles per edge"},
      {TriangleMesh({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {-1, 0, 0}, {-1, -1, 0}}, {0, 1, 2, 0, 3, 4}),
       "single fan"},
  };
  for (auto const& [host, reason] : invalid) {
    Error error;
    EXPECT_TRUE(GenerateLoopSubdivisionSkinMesh(host, {}, error).IsEmpty());
    ASSERT_FALSE(error.IsOK()) << reason;
    EXPECT_NE(std::string_view{error.GetDescription()}.find(reason), std::string_view::npos)
        << error.GetDescription();
  }
}

TEST(GenerateLoopSubdivisionSkinMesh, RejectsOversizedOutputBeforeSubdividing) {
  MeshData const host = TriangleMesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {0, 1, 2});

  for (int const numLevels : {16, INT_MAX}) {
    EXPECT_TRUE(GenerateLoopSubdivisionSkinMesh(host, {.numLevels = numLevels}, test::ExpectNotOK{})
                    .IsEmpty());
  }
}

TEST(GenerateLoopSubdivisionSkinMesh, PreservesAnExistingError) {
  Error error;
  MOCHI_ERROR_SET(error, "Earlier error");

  MeshData const mesh = GenerateLoopSubdivisionSkinMesh(Square(), {}, error);

  EXPECT_TRUE(mesh.IsEmpty());
  EXPECT_STREQ(error.GetDescription(), "Earlier error");
}
