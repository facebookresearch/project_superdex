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

// Covers the geometry the Section tool is built on (rendering/section_geometry.h): face adjacency,
// and the element-by-element split.

#include "rendering/section_geometry.h"

#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array_utils.h>

#include <gtest/gtest.h>

#include <map>
#include <optional>
#include <utility>
#include <vector>

using namespace superdex::studio;

using mochi::Int3;
using mochi::Int4;
using mochi::real;
using mochi::Real3;
using mochi::operator""_r; // real-valued literals (0_r, -1_r, ...)

namespace {

template <typename Element>
mochi::MeshData MakeMesh(mochi::Span<Real3 const> nodes, mochi::Span<Element const> elements) {
  mochi::MeshData mesh;
  mesh.nodesPerElement = Element::size();
  mochi::Append(mesh.coordinates, mochi::Flatten(nodes));
  mochi::Append(mesh.connectivity, mochi::Flatten(elements));
  return mesh;
}

mochi::Span<Real3 const> Nodes(mochi::MeshData const& mesh) {
  return mochi::Unflatten<Real3 const>(mochi::MakeConstSpan(mesh.coordinates));
}

// The plane `Dot(normal, x) = distance`, scaled to a unit normal.
mochi::Plane MakePlane(Real3 const& normal, real distance) {
  real const scale = 1_r / mochi::Norm(normal);
  return {normal * scale, distance * scale};
}

// Two tetrahedra sharing the face (0, 1, 2) in the z = 0 plane, one above it and one below.
mochi::MeshData MakeTwoTets() {
  std::vector<Real3> const nodes = {
      {0_r, 0_r, 0_r}, {1_r, 0_r, 0_r}, {0_r, 1_r, 0_r}, {0_r, 0_r, 1_r}, {0_r, 0_r, -1_r}};
  std::vector<Int4> const tets = {{0, 1, 2, 3}, {0, 2, 1, 4}};
  return MakeMesh<Int4>(nodes, tets);
}

// The unit cube as 2 x 2 x 2 cells of five tetrahedra each, with an interior node.
mochi::MeshData MakeCubeTets() {
  auto const [nodes, tets] = mochi::UniformCubeTetMeshData({2, 2, 2});
  return MakeMesh<Int4>(nodes, tets);
}

// The volume enclosed by @p triangles over @p mesh's nodes, positive when they face outward, or
// nullopt unless they form a closed surface: every directed edge matched by its reverse.
std::optional<real> EnclosedVolume(
    mochi::MeshData const& mesh,
    std::vector<Int3> const& triangles) {
  mochi::Span<Real3 const> const nodes = Nodes(mesh);
  std::map<std::pair<int, int>, int> edgeBalance;
  real volume = 0;
  for (Int3 const& t : triangles) {
    volume += mochi::Dot(nodes[t[0]], mochi::Cross(nodes[t[1]], nodes[t[2]])) / 6;
    for (int k = 0; k < 3; ++k) {
      int const a = t[k];
      int const b = t[(k + 1) % 3];
      ++edgeBalance[{a, b}];
      --edgeBalance[{b, a}];
    }
  }
  for (auto const& [edge, balance] : edgeBalance) {
    if (balance != 0) {
      return std::nullopt;
    }
  }
  return volume;
}

// Checks that each half of @p split is a closed surface facing out of the tetrahedra whose centroid
// is on its side of @p plane, and enclosing exactly their volume. Together these mean every
// boundary face lands in one half, facing outward, and the cap closes both halves.
void ExpectClosedHalves(
    mochi::MeshData const& mesh,
    mochi::Plane const& plane,
    SectionSplit const& split) {
  mochi::Span<Real3 const> const nodes = Nodes(mesh);
  real solidVolume = 0;
  real frontVolume = 0;
  int numFront = 0;
  for (Int4 const& tet : mochi::Unflatten<Int4 const>(mochi::MakeConstSpan(mesh.connectivity))) {
    Real3 const& a = nodes[tet[0]];
    Real3 const centroid = (a + nodes[tet[1]] + nodes[tet[2]] + nodes[tet[3]]) / 4_r;
    real const volume = mochi::Abs(
        mochi::Dot(nodes[tet[3]] - a, mochi::Cross(nodes[tet[1]] - a, nodes[tet[2]] - a)));
    bool const front = mochi::Dot(plane.normal, centroid) > plane.distance;
    (front ? frontVolume : solidVolume) += volume / 6;
    numFront += front ? 1 : 0;
  }
  EXPECT_EQ(split.numFrontElements, numFront);
  EXPECT_EQ(split.numSolidElements, mesh.GetNumElements() - numFront);

  std::vector<Int3> solid = split.solidSurface;
  std::vector<Int3> front = split.frontSurface;
  for (Int3 const& cap : split.solidCap) {
    solid.push_back(cap);
    front.emplace_back(cap[0], cap[2], cap[1]);
  }
  std::optional<real> const solidEnclosed = EnclosedVolume(mesh, solid);
  std::optional<real> const frontEnclosed = EnclosedVolume(mesh, front);
  ASSERT_TRUE(solidEnclosed.has_value());
  ASSERT_TRUE(frontEnclosed.has_value());
  EXPECT_NEAR_EQ(*solidEnclosed, solidVolume);
  EXPECT_NEAR_EQ(*frontEnclosed, frontVolume);
}

} // namespace

TEST(SectionGeometryTest, AdjacentTetsAreNeighborsAcrossTheirSharedFace) {
  // The shared face (0, 1, 2) is face 0 (the one without corner 3) of both tets.
  std::vector<Int4> const expected = {{1, -1, -1, -1}, {0, -1, -1, -1}};
  EXPECT_EQ(BuildTetFaceNeighbors(MakeTwoTets()), expected);
}

TEST(SectionGeometryTest, FaceSharedByThreeTetsIsBoundary) {
  // Three tets on the same face (0, 1, 2), which no valid mesh has.
  std::vector<Real3> const nodes = {
      {0_r, 0_r, 0_r},
      {1_r, 0_r, 0_r},
      {0_r, 1_r, 0_r},
      {0_r, 0_r, 1_r},
      {0_r, 0_r, -1_r},
      {1_r, 1_r, 1_r}};
  std::vector<Int4> const tets = {{0, 1, 2, 3}, {0, 2, 1, 4}, {0, 1, 2, 5}};

  std::vector<Int4> const expected(3, Int4{-1, -1, -1, -1});
  EXPECT_EQ(BuildTetFaceNeighbors(MakeMesh<Int4>(nodes, tets)), expected);
}

TEST(SectionGeometryTest, PlaneBetweenTwoTetsCapsTheSolidOneWithTheirSharedFace) {
  mochi::MeshData const mesh = MakeTwoTets();
  mochi::Plane const plane = MakePlane({0_r, 0_r, 1_r}, 0_r);

  SectionSplit const split = SplitAtPlane(mesh, BuildTetFaceNeighbors(mesh), plane);

  EXPECT_EQ(split.solidCap.size(), 1u);
  ExpectClosedHalves(mesh, plane, split);
}

TEST(SectionGeometryTest, HalvesAreClosedAroundTheirTets) {
  mochi::MeshData const rest = MakeCubeTets();
  std::vector<Int4> const neighbors = BuildTetFaceNeighbors(rest);
  // Mirrored in x, which turns every tetrahedron inside out; split with the rest neighbors.
  mochi::MeshData mirrored = rest;
  for (Real3& node : mochi::Unflatten<Real3>(mochi::MakeSpan(mirrored.coordinates))) {
    node[0] = 1_r - node[0];
  }
  struct Case {
    char const* name;
    mochi::MeshData const* mesh;
    mochi::Plane plane;
  };
  std::vector<Case> const cases = {
      {"all behind", &rest, MakePlane({0_r, 0_r, 1_r}, 10_r)},
      {"all in front", &rest, MakePlane({0_r, 0_r, 1_r}, -10_r)},
      {"x = 0.5", &rest, MakePlane({1_r, 0_r, 0_r}, 0.5_r)},
      {"-y = -0.5", &rest, MakePlane({0_r, -1_r, 0_r}, -0.5_r)},
      {"z = 0.3", &rest, MakePlane({0_r, 0_r, 1_r}, 0.3_r)},
      {"x + y = 1.1", &rest, MakePlane({1_r, 1_r, 0_r}, 1.1_r)},
      {"oblique", &rest, MakePlane({-1_r, 2_r, 0.5_r}, 0.4_r)},
      {"inverted tets", &mirrored, MakePlane({1_r, 1_r, 0_r}, 1.1_r)},
  };
  for (Case const& c : cases) {
    SCOPED_TRACE(c.name);
    ExpectClosedHalves(*c.mesh, c.plane, SplitAtPlane(*c.mesh, neighbors, c.plane));
  }
}

TEST(SectionGeometryTest, TrianglesSplitByCentroidKeepingTheirWinding) {
  mochi::TriangularMesh const cube =
      mochi::CreateBoundaryMesh(mochi::TetrahedralMesh(mochi::UniformCubeTetMeshData({1, 1, 1})));
  mochi::MeshData const mesh =
      MakeMesh<Int3>(cube.GetNodeCoordinates(), cube.GetElementConnectivity());
  mochi::Plane const plane = MakePlane({1_r, 0_r, 0_r}, 0.5_r);

  SectionSplit const split = SplitAtPlane(mesh, {}, plane);

  // The +x side's 2 triangles, plus one of each other side's two except -x.
  EXPECT_EQ(split.numFrontElements, 6);
  EXPECT_EQ(split.numSolidElements, 6);
  EXPECT_TRUE(split.solidCap.empty());
  mochi::Span<Real3 const> const nodes = Nodes(mesh);
  for (auto const& [triangles, front] :
       {std::pair{&split.frontSurface, true}, std::pair{&split.solidSurface, false}}) {
    for (Int3 const& t : *triangles) {
      EXPECT_EQ(nodes[t[0]][0] + nodes[t[1]][0] + nodes[t[2]][0] > 1.5_r, front);
    }
  }
  // Together the halves are the original closed, outward surface.
  std::vector<Int3> all = split.frontSurface;
  all.insert(all.end(), split.solidSurface.begin(), split.solidSurface.end());
  std::optional<real> const volume = EnclosedVolume(mesh, all);
  ASSERT_TRUE(volume.has_value());
  EXPECT_NEAR_EQ(*volume, 1_r);
}
