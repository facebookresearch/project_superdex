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

#include <mochi_core/geometry/box_tree.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/rand_utils.h>
#include <mochi_core/utils/task_scheduler.h>

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <type_traits>

using namespace mochi;
using namespace mochi::test;

namespace {

class BoxTree16Test : public testing::TestWithParam<int> {};

// A mesh: node coordinates and the nodes of each element.
struct Mesh {
  DynamicArray<real> coordinates;
  DynamicArray<int> connectivity;
  int numNodesPerElement = 3;

  int GetNumElements() const {
    return isize(connectivity) / numNodesPerElement;
  }

  Vec4r GetPosition(int node) const {
    return {coordinates[3 * node], coordinates[3 * node + 1], coordinates[3 * node + 2], 0_r};
  }

  Aabb GetBox(int element) const {
    Vec4r boxMin(std::numeric_limits<real>::max());
    Vec4r boxMax(std::numeric_limits<real>::lowest());
    for (int k = 0; k < numNodesPerElement; ++k) {
      Vec4r const p = GetPosition(connectivity[element * numNodesPerElement + k]);
      boxMin = Min(boxMin, p);
      boxMax = Max(boxMax, p);
    }
    return Aabb{boxMin, boxMax};
  }

  BoxTree16 BuildTree(int maxPerLeaf) const {
    return BoxTree16::FromMesh(coordinates, connectivity, numNodesPerElement, maxPerLeaf);
  }
};

// Moves every node to a random position in [-scale, scale]^3.
template <typename Engine>
void SetRandomPositions(Engine& rng, real scale, Mesh& mesh) {
  for (real& coordinate : mesh.coordinates) {
    SetRandom(rng, -scale, scale, coordinate);
  }
}

// Random elements: element i has nodes i, i + 1, ... and random ones, so that neighbors share
// nodes, at random positions in [-scale, scale]^3.
template <typename Engine>
Mesh MakeRandomMesh(Engine& rng, int numElements, real scale, int numNodesPerElement) {
  Mesh mesh;
  mesh.numNodesPerElement = numNodesPerElement;
  int const numNodes = numElements + numNodesPerElement;
  mesh.coordinates.resize(3 * numNodes);
  SetRandomPositions(rng, scale, mesh);
  for (int i = 0; i < numElements; ++i) {
    mesh.connectivity.push_back(i);
    mesh.connectivity.push_back(i + 1);
    for (int k = 2; k < numNodesPerElement; ++k) {
      mesh.connectivity.push_back(RandomUniformValue(rng, 0, numNodes - 1));
    }
  }
  return mesh;
}

// Calls check(mesh, tree) on mutable trees of 0 to 149 random segments, triangles and tetrahedra at
// three scales; on 100 triangles at the same position, which no spatial split separates; on 300
// points at 24 exponentially spaced positions on a line, which split unevenly; and on 20 triangles
// at a scale below the smallest normal float.
template <typename CheckFn>
void ForEachTestTree(int maxPerLeaf, CheckFn const& check) {
  auto rng = RandomGenerator(42);
  for (int numNodesPerElement : {2, 3, 4}) {
    for (int numElements = 0; numElements < 150; ++numElements) {
      for (real scale : {0.01_r, 1_r, 100_r}) {
        Mesh mesh = MakeRandomMesh(rng, numElements, scale, numNodesPerElement);
        BoxTree16 tree = mesh.BuildTree(maxPerLeaf);
        check(mesh, tree);
      }
    }
  }
  Mesh coincident;
  coincident.coordinates = {0_r, 0_r, 0_r, 1_r, 1_r, 1_r, 2_r, 2_r, 2_r};
  for (int i = 0; i < 100; ++i) {
    coincident.connectivity.append(std::array{0, 1, 2});
  }
  BoxTree16 tree = coincident.BuildTree(maxPerLeaf);
  check(coincident, tree);
  Mesh skewed;
  skewed.numNodesPerElement = 1;
  for (int i = 0; i < 300; ++i) {
    skewed.coordinates.append(std::array{std::ldexp(1_r, i % 24 - 12), 0_r, 0_r});
    skewed.connectivity.push_back(i);
  }
  BoxTree16 skewedTree = skewed.BuildTree(maxPerLeaf);
  check(skewed, skewedTree);
  Mesh subnormal = MakeRandomMesh(rng, 20, 1e-40_r, 3);
  BoxTree16 subnormalTree = subnormal.BuildTree(maxPerLeaf);
  check(subnormal, subnormalTree);
}

// The stored box of every leaf, indexed by leaf (leaf 0 is the placeholder empty leaf):
// ForEachNodeBox visits the leaves breadth first, the order in which they are numbered.
DynamicArray<Aabb> GetLeafBoxes(BoxTree16 const& tree) {
  DynamicArray<Aabb> leafBoxes(1);
  tree.ForEachNodeBox([&](Aabb const& box, int, bool isLeaf) {
    if (isLeaf) {
      leafBoxes.push_back(box);
    }
  });
  return leafBoxes;
}

// Checks the tree's invariants for the mesh at its current node positions, the leaf size, and that
// each leaf's box is the box of its elements, rounded outward to float in double builds.
void ExpectValidTree(BoxTree16 const& tree, Mesh const& mesh, int maxPerLeaf) {
  tree.AssertTreeIsValid(mesh.coordinates, mesh.connectivity, mesh.numNodesPerElement);
  DynamicArray<Aabb> const leafBoxes = GetLeafBoxes(tree);
  for (int leaf = 1; leaf < tree.GetNumLeaves(); ++leaf) {
    auto const elements = tree.GetElementIndicesInLeaf(leaf);
    EXPECT_LE(isize(elements), maxPerLeaf);
    Aabb box = mesh.GetBox(elements[0]);
    for (int const element : elements) {
      box = GetAabb(box, mesh.GetBox(element));
    }
    Real3 boxMin = box.GetMin();
    Real3 boxMax = box.GetMax();
    if constexpr (MOCHI_USE_DOUBLE_PRECISION) {
      constexpr float kInfinity = std::numeric_limits<float>::infinity();
      for (int axis = 0; axis < 3; ++axis) {
        boxMin[axis] = std::nextafter(static_cast<float>(boxMin[axis]), -kInfinity);
        boxMax[axis] = std::nextafter(static_cast<float>(boxMax[axis]), kInfinity);
      }
    }
    EXPECT_EQ(leafBoxes[leaf], (Aabb{boxMin, boxMax}));
  }
}

// Every box of the tree, in the order ForEachNodeBox visits them.
DynamicArray<Aabb> GetAllBoxes(BoxTree16 const& tree) {
  DynamicArray<Aabb> boxes;
  tree.ForEachNodeBox([&](Aabb const& box, int, bool) { boxes.push_back(box); });
  return boxes;
}

// Built trees are valid, refits follow the nodes, with or without displacements, queries after a
// refit find sampled elements, and refitting back to the build positions restores every box.
TEST_P(BoxTree16Test, BuildsAndRefitsValidTrees) {
  int const maxPerLeaf = GetParam();
  auto rng = RandomGenerator(7);
  ForEachTestTree(maxPerLeaf, [&](Mesh& mesh, BoxTree16& tree) {
    ExpectValidTree(tree, mesh, maxPerLeaf);
    DynamicArray<real> const buildCoordinates = mesh.coordinates;
    DynamicArray<Aabb> const buildBoxes = GetAllBoxes(tree);

    SetRandomPositions(rng, 3_r, mesh);
    tree.Refit(mesh.coordinates);
    ExpectValidTree(tree, mesh, maxPerLeaf);

    // New positions, given as rest coordinates plus displacements.
    DynamicArray<real> displacements = mesh.coordinates;
    SetRandomPositions(rng, 1_r, mesh);
    DynamicArray<real> const restCoordinates = mesh.coordinates;
    for (int i = 0; i < isize(displacements); ++i) {
      mesh.coordinates[i] = restCoordinates[i] + displacements[i];
    }
    tree.Refit(restCoordinates, displacements);
    ExpectValidTree(tree, mesh, maxPerLeaf);
    DynamicArray<int> found;
    int const numElements = mesh.GetNumElements();
    for (int element = 0; element < numElements; element += Max(1, numElements / 3)) {
      tree.FindIntersectingElements(mesh.GetBox(element), found);
      EXPECT_NE(std::ranges::find(found, element), found.end());
    }

    mesh.coordinates = buildCoordinates;
    tree.Refit(mesh.coordinates);
    EXPECT_EQ(GetAllBoxes(tree), buildBoxes);
  });
}

// Leaf-order candidates must include every overlapping element, with no duplicates, for every
// query shape.
TEST_P(BoxTree16Test, FindsTheElementsOfTheLeavesOverlappingTheQuery) {
  auto rng = RandomGenerator(11);
  ForEachTestTree(GetParam(), [&](Mesh const& mesh, BoxTree16 const& tree) {
    DynamicArray<Aabb> const leafBoxes = GetLeafBoxes(tree);
    ASSERT_EQ(isize(leafBoxes), tree.GetNumLeaves());
    Mesh queries = MakeRandomMesh(rng, 5, 1_r, 3);
    DynamicArray<int> found;
    auto const check = [&](auto const& query) {
      tree.FindIntersectingElements(query, found);
      DynamicArray<int> expected;
      for (int leaf = 1; leaf < tree.GetNumLeaves(); ++leaf) {
        if (HasOverlap(query, leafBoxes[leaf])) {
          expected.append(tree.GetElementIndicesInLeaf(leaf));
        }
      }
      if constexpr (std::is_same_v<std::decay_t<decltype(query)>, Obb>) {
        // The batched Obb test skips the edge-edge axes, so an Obb query may find more leaves, in
        // order and without repeats, but only leaves near the Obb's world box.
        DynamicArray<int> nearWorldBox;
        for (int leaf = 1; leaf < tree.GetNumLeaves(); ++leaf) {
          if (HasOverlap(ExpandShape(GetAabb(query), 1e-3_r), leafBoxes[leaf])) {
            nearWorldBox.append(tree.GetElementIndicesInLeaf(leaf));
          }
        }
        auto* next = found.begin();
        for (int const element : expected) {
          next = std::find(next, found.end(), element);
          ASSERT_NE(next, found.end());
          ++next;
        }
        DynamicArray<int> sortedFound = found;
        std::ranges::sort(sortedFound);
        EXPECT_EQ(std::ranges::adjacent_find(sortedFound), sortedFound.end());
        for (int const element : found) {
          EXPECT_NE(std::ranges::find(nearWorldBox, element), nearWorldBox.end());
        }
      } else {
        EXPECT_EQ(found, expected);
      }
      for (int element = 0; element < mesh.GetNumElements(); ++element) {
        if (HasOverlap(query, mesh.GetBox(element))) {
          EXPECT_NE(std::ranges::find(found, element), found.end());
        }
      }
    };
    for (int q = 0; q < 5; ++q) {
      Aabb const box = queries.GetBox(q);
      check(box);
      check(Sphere{box.VGetCenter(), 0.5_r * Norm(box.GetSize())});
      check(
          Obb{TransformRT{
                  Quaternion::RotationX(0.7_r) * Quaternion::RotationZ(0.3_r), box.GetCenter()},
              box.GetHalfExtents()});
      check(Plane{Normalize(box.GetCenter() + Real3{0.1_r, 0.2_r, 0.3_r}), box.GetMin()[1]});
    }
    tree.FindIntersectingElements(tree.GetBounds(), found);
    std::ranges::sort(found);
    DynamicArray<int> all(mesh.GetNumElements());
    std::iota(all.begin(), all.end(), 0);
    EXPECT_EQ(found, all);
  });
}

INSTANTIATE_TEST_SUITE_P(
    BoxTree16,
    BoxTree16Test,
    testing::Values(1, 5, 16, 17, std::numeric_limits<int>::max()));

// A leaf's box comes from full-width loads, except of its largest node: refitting a leaf that holds
// the mesh's last node, from arrays with no spare capacity, must not read past their ends (caught
// by ASan). Leaves of 1 to 9 nodes, whose lists are padded or not.
TEST(BoxTree16, RefitsLeavesWithTheLastMeshNode) {
  int constexpr kNoLeafLimit = std::numeric_limits<int>::max();
  auto rng = RandomGenerator(17);
  for (int numNodes = 1; numNodes <= 9; ++numNodes) {
    SCOPED_TRACE(numNodes);
    Mesh mesh;
    mesh.numNodesPerElement = 1;
    mesh.coordinates = DynamicArray<real>(3 * numNodes);
    SetRandomPositions(rng, 1_r, mesh);
    mesh.connectivity.resize(numNodes);
    std::iota(mesh.connectivity.begin(), mesh.connectivity.end(), 0);
    BoxTree16 tree = mesh.BuildTree(kNoLeafLimit);
    ASSERT_EQ(tree.GetNumLeaves(), 2); // The placeholder and one leaf.
    ExpectValidTree(tree, mesh, kNoLeafLimit);

    DynamicArray<real> const coordinates = mesh.coordinates;
    SetRandomPositions(rng, 1_r, mesh);
    DynamicArray<real> const displacements = mesh.coordinates;
    ASSERT_EQ(coordinates.capacity(), coordinates.size());
    ASSERT_EQ(displacements.capacity(), displacements.size());
    for (int i = 0; i < isize(displacements); ++i) {
      mesh.coordinates[i] = coordinates[i] + displacements[i];
    }
    tree.Refit(coordinates, displacements);
    ExpectValidTree(tree, mesh, kNoLeafLimit);
  }
}

// Exceeds the refit task size to exercise parallel work, and 256 leaves to pack two node levels. A
// far triangle makes a leaf child of the root.
TEST_IF(MOCHI_HAS_THREADS, BoxTree16, RefitsInParallelTasksLikeSerially) {
  TaskScheduler scheduler(3);
  auto rng = RandomGenerator(13);
  Mesh mesh = MakeRandomMesh(rng, 10000, 1_r, 3);
  int const farNode = isize(mesh.coordinates) / 3;
  mesh.coordinates.append(std::array{100_r, 0_r, 0_r, 100_r, 1_r, 0_r, 100_r, 0_r, 1_r});
  mesh.connectivity.append(std::array{farNode, farNode + 1, farNode + 2});
  BoxTree16 tree = mesh.BuildTree(16);
  int numRootLeaves = 0;
  tree.ForEachNodeBox([&](Aabb const&, int depth, bool isLeaf) {
    if (depth == 1 && isLeaf) {
      ++numRootLeaves;
    }
  });
  ASSERT_GT(numRootLeaves, 0);

  SetRandomPositions(rng, 3_r, mesh);
  tree.Refit(mesh.coordinates, {}, /*useParallel*/ true);
  ExpectValidTree(tree, mesh, 16);
  DynamicArray<Aabb> const parallelBoxes = GetAllBoxes(tree);
  Aabb const parallelBounds = tree.GetBounds();
  tree.Refit(mesh.coordinates);
  EXPECT_EQ(GetAllBoxes(tree), parallelBoxes);
  EXPECT_EQ(tree.GetBounds(), parallelBounds);

  // The same with displacements.
  Mesh displacements = mesh;
  SetRandomPositions(rng, 1_r, displacements);
  tree.Refit(mesh.coordinates, displacements.coordinates, /*useParallel*/ true);
  DynamicArray<Aabb> const displacedBoxes = GetAllBoxes(tree);
  Aabb const displacedBounds = tree.GetBounds();
  tree.Refit(mesh.coordinates, displacements.coordinates);
  EXPECT_EQ(GetAllBoxes(tree), displacedBoxes);
  EXPECT_EQ(tree.GetBounds(), displacedBounds);
}

// In double builds, a node at 1 + 2^-25 rounds down to 1 when stored in float; rounding the stored
// boxes outward keeps a point query at the refit node inside its element's leaf box.
TEST(BoxTree16, FindsElementsAtNodesThatRoundDownInFloat) {
  DynamicArray<real> coordinates = {0_r, 0_r, 0_r, 1_r, 0_r, 0_r};
  DynamicArray<int> const connectivity = {0, 1};
  BoxTree16 tree = BoxTree16::FromMesh(coordinates, connectivity, 2);
  coordinates[3] = 1_r + std::ldexp(1_r, -25);
  tree.Refit(coordinates);
  Vec4r const node{coordinates[3], 0_r, 0_r, 0_r};
  DynamicArray<int> found;
  tree.FindIntersectingElements(Aabb{node, node}, found);
  DynamicArray<int> const expected = {0};
  EXPECT_EQ(found, expected);
}

// 320 points evenly spaced on a line make 32 leaves of 10 (20 points split into two leaves of 10),
// which packing puts under two nodes of 16 leaves instead of 16 nodes of 2.
TEST(BoxTree16, ForEachNodeBoxVisitsPackedNodesBreadthFirst) {
  DynamicArray<real> coordinates;
  DynamicArray<int> connectivity;
  for (int i = 0; i < 320; ++i) {
    coordinates.append(std::array{StaticCast<real>(i), 0_r, 0_r});
    connectivity.push_back(i);
  }
  BoxTree16 const tree = BoxTree16::FromMesh(coordinates, connectivity, 1, 16);
  tree.AssertTreeIsValid(coordinates, connectivity, 1);

  std::array<int, 3> internalCounts{};
  std::array<int, 3> leafCounts{};
  int previousDepth = 0;
  tree.ForEachNodeBox([&](Aabb const&, int depth, bool isLeaf) {
    ASSERT_GE(depth, previousDepth);
    ASSERT_LT(static_cast<size_t>(depth), internalCounts.size());
    previousDepth = depth;
    ++(isLeaf ? leafCounts : internalCounts)[static_cast<size_t>(depth)];
  });
  std::array<int, 3> const expectedInternalCounts{1, 2, 0};
  std::array<int, 3> const expectedLeafCounts{0, 0, 32};
  EXPECT_EQ(internalCounts, expectedInternalCounts);
  EXPECT_EQ(leafCounts, expectedLeafCounts);
}

} // namespace
