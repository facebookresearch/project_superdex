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

#include <mochi_core/contact/contact_utils.h>
#include <mochi_core/geometry/grid_sdf.h>
#include <mochi_core/geometry/tetrahedral_map.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/vmatrix.h>

#include <gtest/gtest.h>

#include <array>
#include <numeric>
#include <utility>

using namespace mochi;

static std::pair<DynamicArray<Real3>, DynamicArray<int>> CreateTestData() {
  static constexpr int kNumPointsSide = 11;
  static constexpr real kNumPointsSideR = static_cast<real>(kNumPointsSide);
  static constexpr int kNumPoints = kNumPointsSide * kNumPointsSide * kNumPointsSide;
  DynamicArray<Real3> points(kNumPoints);

  // The sample points are on a grid that encloses the mesh, whose nodes span from 0 to 1 in each
  // dimension. Each axis has its own offset, chosen so that no point is equidistant from two faces,
  // where float rounding decides the closest face, and so the normal.
  Real3 minPoint = {-1.1_r, -1.08_r, -1.06_r};
  real delta = 3.0_r / kNumPointsSideR;
  for (int i = 0, p = 0; i < kNumPointsSide; i++) {
    for (int j = 0; j < kNumPointsSide; j++) {
      for (int k = 0; k < kNumPointsSide; k++, p++) {
        auto coord = StaticCast<Real3>(Int3{i, j, k});
        points[p] = minPoint + coord * delta;
      }
    }
  }

  DynamicArray<int> inds(kNumPoints);
  std::iota(inds.begin(), inds.end(), 0);

  return {points, inds};
}

TEST(TetrahedralMap, TetrahedralMap) {
  // Create meshes
  auto&& [coords, tetConnectivity] = test::CreateMinimalTetMeshUnitCube();
  auto&& [coordsDummy, triConnectivity] = test::CreateMinimalTriMeshUnitCube();
  auto tets = std::make_shared<TetrahedralMesh>(coords, tetConnectivity);
  auto tris = std::make_shared<TriangularMesh>(coords, triConnectivity);

  // Create a mesh collider from the surface mesh
  MeshCollider collider(tris);
  collider.Initialize();

  // Create the mapping
  TetrahedralMap tetMap(tets);

  // Define a grid of points
  auto [points, inds] = CreateTestData();

  // Query collision against the mesh collider directly
  ContactDetectionParams params;
  params.tolerance = 0_r;
  ContactDetectionResult collResult;
  FindPointContactsT(
      points,
      &collider,
      params,
      ContactQueryFrame{},
      collResult.sampleIndices,
      collResult.posColliding,
      collResult.sdfInfo,
      collResult.isSdfGradUnitary);

  // Map points
  ContactDetectionResult mappedResult;
  DynamicArray<int> indsPoints;
  DynamicArray<Real3> pointsMapped;
  tetMap.MapPoints(
      points,
      inds,
      pointsMapped,
      indsPoints,
      &mappedResult.jacColliderFromWorld,
      &mappedResult.jacWorldFromDofs);

  // Query collision against the mapped collider
  FindPointContactsT(
      pointsMapped,
      &collider,
      params,
      ContactQueryFrame{},
      mappedResult.sampleIndices,
      mappedResult.posColliding,
      mappedResult.sdfInfo,
      mappedResult.isSdfGradUnitary);
  BaseMap::ReindexResult(
      indsPoints,
      mappedResult.sampleIndices,
      &mappedResult.jacColliderFromWorld,
      &mappedResult.jacWorldFromDofs);
  mappedResult.isSdfGradUnitary = false;

  // Test if the colliding points are the same and have the same distance and normal.
  EXPECT_EQ(collResult.sampleIndices.size(), mappedResult.sampleIndices.size());
  if (collResult.sampleIndices.size() == mappedResult.sampleIndices.size()) {
    for (int i = 0; i < collResult.sampleIndices.size(); ++i) {
      EXPECT_EQ(collResult.sampleIndices[i], mappedResult.sampleIndices[i]);
      EXPECT_NEAR_EQ(collResult.sdfInfo.val[i], mappedResult.sdfInfo.val[i]);
      real normalDot = Dot(collResult.sdfInfo.grad[i], mappedResult.sdfInfo.grad[i]);
      EXPECT_NEAR(1_r, normalDot, 1e-9_r);
    }
  }

  // Move the meshes
  TransformRT transform(
      Quaternion::FromRotationVector(Vec4r(0.3_r, 0.2_r, 0.6_r)), Real3(-0.3_r, 0.5_r, 0.1_r));
  DynamicArray<Real3> disp(coords.size());
  for (int i = 0, j = 0; i < coords.size(); i++, j += 3) {
    disp[i] = coords[i];
    coords[i] = transform.TransformPoint(coords[i]);
    disp[i] = coords[i] - disp[i];
  }

  // Recompute the mesh collider
  auto tris2 = std::make_shared<TriangularMesh>(coords, triConnectivity);
  MeshCollider collider2(tris2);
  collider2.Initialize();

  // Update the map
  auto dofs = Flatten(MakeSpan(disp));
  tetMap.UpdateMap(dofs);

  // Query collision against the new mesh collider
  collResult = {};
  FindPointContactsT(
      points,
      &collider2,
      params,
      ContactQueryFrame{},
      collResult.sampleIndices,
      collResult.posColliding,
      collResult.sdfInfo,
      collResult.isSdfGradUnitary);

  // Query collision against the mapped mesh collider
  mappedResult = {};
  indsPoints = {};
  pointsMapped = {};
  tetMap.MapPoints(
      points,
      inds,
      pointsMapped,
      indsPoints,
      &mappedResult.jacColliderFromWorld,
      &mappedResult.jacWorldFromDofs);
  FindPointContactsT(
      pointsMapped,
      &collider,
      params,
      ContactQueryFrame{},
      mappedResult.sampleIndices,
      mappedResult.posColliding,
      mappedResult.sdfInfo,
      mappedResult.isSdfGradUnitary);
  // Gradients are expressed in the local frame. Map them to match the result.
  for (int i = 0; i < mappedResult.sampleIndices.size(); i++) {
    int originalIndex = mappedResult.sampleIndices[i];
    mappedResult.sdfInfo.grad[i] = ToReal3(DotVecMat3x3(
        ToSimd(mappedResult.sdfInfo.grad[i]), mappedResult.jacColliderFromWorld[originalIndex]));
  }
  BaseMap::ReindexResult(
      indsPoints,
      mappedResult.sampleIndices,
      &mappedResult.jacColliderFromWorld,
      &mappedResult.jacWorldFromDofs);
  mappedResult.isSdfGradUnitary = false;

  // Test if the colliding points are the same and have the same distance and normal.
  EXPECT_EQ(collResult.sampleIndices.size(), mappedResult.sampleIndices.size());
  if (collResult.sampleIndices.size() == mappedResult.sampleIndices.size()) {
    for (int i = 0; i < collResult.sampleIndices.size(); ++i) {
      EXPECT_EQ(collResult.sampleIndices[i], mappedResult.sampleIndices[i]);
      EXPECT_NEAR_EQ(collResult.sdfInfo.val[i], mappedResult.sdfInfo.val[i]);
      real normalDot = Dot(collResult.sdfInfo.grad[i], mappedResult.sdfInfo.grad[i]);
      EXPECT_NEAR(1_r, normalDot, 1e-6_r);
    }
  }
}

TEST(TetrahedralMap, MapPointsDeduplicatesSharedFaceHits) {
  auto&& [coords, tetConnectivity] = test::CreateMinimalTetMeshTwoShareFace();
  auto tets = std::make_shared<TetrahedralMesh>(coords, tetConnectivity);
  TetrahedralMap tetMap(tets);

  // This point lies exactly on the shared face: x + y + z = 1.
  DynamicArray<Real3> const points = {Real3{0.5_r, 0.25_r, 0.25_r}};
  DynamicArray<int> const inds = {42};
  DynamicArray<Real3> mappedPoints;
  DynamicArray<int> mappedInds;
  DynamicArray<VMatrix3x3r> mapJac;
  DynamicArray<ColliderJacDofs> dofsJac;
  tetMap.MapPoints(points, inds, mappedPoints, mappedInds, &mapJac, &dofsJac);

  EXPECT_EQ(1, mapJac.size());
  EXPECT_EQ(1, dofsJac.size());
  EXPECT_SPAN_EQ(inds, mappedInds);
  ASSERT_EQ(1, mappedPoints.size());
  EXPECT_NEAR_EQ(points[0], mappedPoints[0]);
}

// Contacts are exactly at the mapped points, although the grid evaluates them through its own
// transform: friction takes any difference between both for slip. The map doubles the tetrahedron,
// so mapped points differ from the queried ones. Only the third point touches: the first misses the
// map, and the others miss the SDF.
TEST(TetrahedralMap, MappedContactsAreAtMappedPoints) {
  auto&& [coords, tetConnectivity] = test::CreateMinimalTetMeshSingleTet();
  TetrahedralMap tetMap(std::make_shared<TetrahedralMesh>(coords, tetConnectivity));
  tetMap.UpdateMap(Flatten(MakeConstSpan(coords)));

  Real3 const hit{1_r, 0.2_r, 0.5_r};
  DynamicArray<Real3> mappedPoints;
  DynamicArray<int> mappedInds;
  tetMap.MapPoints(
      MakeSingletonConstSpan(hit),
      std::array{0},
      mappedPoints,
      mappedInds,
      /*outMapJac=*/nullptr,
      /*outDofsJac=*/nullptr);

  Aabb const bounds{Real3{-2_r, -2_r, -2_r}, Real3{2_r, 2_r, 2_r}};
  auto grid = std::make_shared<DenseGrid3D<real>>(Int3{2, 2, 2}, bounds, bounds);
  for (int i = 0; i < 8; ++i) {
    (*grid)(i / 4, (i / 2) % 2, i % 2) = i < 4 ? 1_r : -1_r;
  }
  GridSdf const gridSdf{grid, ToVMatrix4x4(TransformRT{Real3{0.25_r, -1_r, 0_r}})};
  MappedSdfCollider const collider{.shape = &gridSdf, .mapping = &tetMap};
  ContactDetectionResult contacts;
  Real3 const miss{0.1_r, 0.1_r, 0.1_r};
  FindPointContactsMapped(
      std::array{Real3{-1_r, 0_r, 0_r}, miss, hit, miss},
      &collider,
      ContactDetectionParams{.tolerance = 0_r},
      PreciseTransformRT{},
      AnyShape{Sphere{Real3{}, kInf}},
      contacts.sampleIndices,
      contacts.posColliding,
      &contacts.sdfInfo,
      contacts.isSdfGradUnitary,
      /*outNDofs=*/nullptr,
      /*outMapJac=*/nullptr,
      /*outDofsJac=*/nullptr);
  EXPECT_SPAN_EQ(std::array{2}, contacts.sampleIndices);
  EXPECT_SPAN_EQ(mappedPoints, contacts.posColliding);
}
