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

#include <mochi_core/geometry/tree_utils.h>
#include <mochi_core/memory/aligned_allocator.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/task_scheduler.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <ranges>
#include <utility>

using namespace mochi;

namespace {

// The position [m] of the mesh node whose values start at [offset], 3 times its index: its
// coordinates, plus its displacement if [displacements] is not empty. Loads kNumLanes values per
// array: with 4, lane 3 holds the next value, so the node must not be the last mesh node.
template <int kNumLanes>
MOCHI_FORCE_INLINE Vec4r
GetNodePosition(Span<real const> coordinates, Span<real const> displacements, int offset) {
  Vec4r const position = Load<kNumLanes, Vec4r>(&coordinates[offset]);
  if (displacements.empty()) {
    return position;
  }
  return position + Load<kNumLanes, Vec4r>(&displacements[offset]);
}

// The float next to [f] toward +infinity if kUp, else toward -infinity, per lane.
template <bool kUp>
MOCHI_FORCE_INLINE Vec4f NextAfter(Vec4f f) {
  constexpr int kSign = std::numeric_limits<int>::min();
  auto bits = ReinterpretCast<Vec4i>(f);
  bits = Select(VEqual(bits, Vec4i{kUp ? kSign : 0}), Vec4i{kUp ? 0 : kSign}, bits);
  auto const step = ShiftRight<31>(bits) | Vec4i{1};
  return ReinterpretCast<Vec4f>(kUp ? bits + step : bits - step);
}

// A node whose children are still to be built, and the half-open range [begin, end) it splits among
// them.
struct NodeRange {
  int node = 0;
  int begin = 0;
  int end = 0;
};

// Builds the nodes, leaves and element order from the element box centers [elementCenters],
// breadth first, replacing the contents of [outChildren], [outLeaves] and [outElements] (BoxTree's
// _children, _leafElementRanges and _elements; see the index diagram in box_tree.h); boxes come
// from Refit. details::PartitionPow2 cuts each node's elements into up to N non-empty child ranges,
// without cutting a range that already fits in a leaf. With N = maxPerLeaf = 16, 20 centers evenly
// spaced on a line give two leaves of 10. Breadth-first order gives every node a larger index than
// its parent and numbers the leaves in the order a breadth-first query finds them.
template <int N>
void BuildTreeFromCenters(
    Span<Real3 const> elementCenters,
    int maxPerLeaf,
    DynamicArray<NdArray<int, N>>& outChildren,
    DynamicArray<Int2>& outLeaves,
    DynamicArray<int>& outElements) {
  MOCHI_ASSERT(elementCenters.size() < std::numeric_limits<int>::max(), "Too many elements");
  MOCHI_ASSERT(maxPerLeaf > 0, "maxPerLeaf must be positive");

  int const numElements = isize(elementCenters);
  outElements.resize_noinit(numElements);
  std::iota(outElements.begin(), outElements.end(), 0);

  // Node 0 is the root. Leaf 0 is a placeholder empty leaf, so that child index 0 means no child
  // and -l (l >= 1) names leaf l.
  outChildren.clear();
  outChildren.resize(1);
  outLeaves.clear();
  outLeaves.resize(1);

  std::deque<NodeRange> workQueue;
  workQueue.push_back({0, 0, numElements});
  while (!workQueue.empty()) {
    NodeRange const item = workQueue.front();
    workQueue.pop_front();
    auto const childRanges =
        details::PartitionPow2<N>(elementCenters, outElements, item.begin, item.end, maxPerLeaf);
    // Each child range gets a child index (see box_tree.h): 0 if empty, -l for a new leaf l if it
    // holds at most maxPerLeaf elements, else n for a new node n, queued to be split in turn.
    NdArray<int, N> childIndices{};
    for (int c = 0; c < N; ++c) {
      int const begin = childRanges[c][0];
      int const end = childRanges[c][1];
      if (end == begin) {
        childIndices[c] = 0;
      } else if (end - begin <= maxPerLeaf) {
        childIndices[c] = -isize(outLeaves);
        outLeaves.push_back(Int2{begin, end});
      } else {
        childIndices[c] = isize(outChildren);
        workQueue.push_back({isize(outChildren), begin, end});
        outChildren.push_back();
      }
    }
    outChildren[item.node] = childIndices;
  }
}

// Rebuilds the nodes of a tree from BuildTreeFromCenters over its leaf centers so that internal
// nodes are fuller: a node of more than N leaves cuts them with midpoint splits, aiming for child
// ranges of at most the largest power of N below the leaf count (larger ranges become nodes and
// are split again), and a node of at most N leaves takes each as a child. Leaves keep their
// elements but are renumbered breadth first, with [outElements] reordered to match. Trees of at
// most N leaves stay as built.
template <int N>
void PackInternalNodes(
    Span<Real3 const> elementCenters,
    DynamicArray<NdArray<int, N>>& outChildren,
    DynamicArray<Int2>& outLeaves,
    DynamicArray<int>& outElements) {
  int const numLeaves = isize(outLeaves) - 1;
  if (numLeaves <= N) {
    return;
  }
  DynamicArray<Real3> leafCenters(numLeaves);
  for (int l = 0; l < numLeaves; ++l) {
    Int2 const r = outLeaves[l + 1];
    leafCenters[l] = CalcAabbWithSortedIndices(
                         elementCenters, MakeConstSpan(outElements).subspan(r[0], r[1] - r[0]))
                         .GetCenter();
    MOCHI_ASSERT_VERBOSE(IsFinite(leafCenters[l]), "Leaf centers must be finite (see FromMesh)");
  }

  DynamicArray<Int2> const rawLeaves = std::exchange(outLeaves, DynamicArray<Int2>{});
  DynamicArray<int> const rawElements = std::exchange(outElements, DynamicArray<int>{});
  outChildren.clear();
  outChildren.resize(1);
  outLeaves.resize(1);
  outElements.reserve(isize(rawElements));
  // Appends the elements of input leaf l + 1 as a new leaf, and returns its child index.
  auto const addLeaf = [&](int l) {
    Int2 const r = rawLeaves[l + 1];
    int const begin = isize(outElements);
    outElements.append(MakeConstSpan(rawElements).subspan(r[0], r[1] - r[0]));
    outLeaves.push_back(Int2{begin, isize(outElements)});
    return -(isize(outLeaves) - 1);
  };

  // The input leaves (l for leaf l + 1), reordered by details::PartitionPow2.
  DynamicArray<int> leafOrder(numLeaves);
  std::iota(leafOrder.begin(), leafOrder.end(), 0);
  std::deque<NodeRange> workQueue;
  workQueue.push_back({0, 0, numLeaves});
  while (!workQueue.empty()) {
    NodeRange const item = workQueue.front();
    workQueue.pop_front();
    NdArray<int, N> childIndices{};
    if (item.end - item.begin <= N) {
      for (int c = 0; c < item.end - item.begin; ++c) {
        childIndices[c] = addLeaf(leafOrder[item.begin + c]);
      }
    } else {
      int64_t subCap = 1;
      while (subCap * N < item.end - item.begin) {
        subCap *= N;
      }
      auto const childRanges = details::PartitionPow2<N>(
          leafCenters, leafOrder, item.begin, item.end, static_cast<int>(subCap));
      for (int c = 0; c < N; ++c) {
        int const begin = childRanges[c][0];
        int const end = childRanges[c][1];
        if (end - begin == 1) {
          childIndices[c] = addLeaf(leafOrder[begin]);
        } else if (end - begin > 1) {
          childIndices[c] = isize(outChildren);
          workQueue.push_back({isize(outChildren), begin, end});
          outChildren.push_back();
        }
      }
    }
    outChildren[item.node] = childIndices;
  }
}

// The box [m] of the nodes of element [element], as its min and max corners.
MOCHI_FORCE_INLINE std::array<Vec4r, 2> CalcElementBox(
    Span<real const> coordinates,
    Span<int const> connectivity,
    int numNodesPerElement,
    int element) {
  Vec4r boxMin(std::numeric_limits<real>::max());
  Vec4r boxMax(std::numeric_limits<real>::lowest());
  for (int k = 0; k < numNodesPerElement; ++k) {
    Vec4r const p =
        GetNodePosition<3>(coordinates, {}, 3 * connectivity[element * numNodesPerElement + k]);
    boxMin = Min(boxMin, p);
    boxMax = Max(boxMax, p);
  }
  return {boxMin, boxMax};
}

} // namespace

template <int N>
BoxTree<N>::BoxTree() : _boxes(GetCacheAlignedAllocator()), _children(GetCacheAlignedAllocator()) {}

template <int N>
BoxTree<N> BoxTree<N>::FromMesh(
    Span<real const> coordinates,
    Span<int const> connectivity,
    int numNodesPerElement,
    int maxPerLeaf) {
  MOCHI_ASSERT(numNodesPerElement > 0, "numNodesPerElement must be positive");
  MOCHI_ASSERT(
      isize(connectivity) % numNodesPerElement == 0,
      "connectivity must hold numNodesPerElement nodes per element");
  int const numElements = isize(connectivity) / numNodesPerElement;
  DynamicArray<Real3> centers;
  centers.resize_noinit(numElements);
  for (int element = 0; element < numElements; ++element) {
    auto const [boxMin, boxMax] =
        CalcElementBox(coordinates, connectivity, numNodesPerElement, element);
    centers[element] = ToReal3(0.5_r * (boxMax + boxMin));
  }
  BoxTree tree;
  BuildTreeFromCenters<N>(
      centers, maxPerLeaf, tree._children, tree._leafElementRanges, tree._elements);
  PackInternalNodes<N>(centers, tree._children, tree._leafElementRanges, tree._elements);
  // Initialize values past the end of tree._elements so that FindIntersectingElements can copy them
  // using full size SIMD operations without UB (see details::CoalesceLeafElements).
  tree._elements.resize(tree._elements.size() + Simd<int>::kSize, 0);
  tree._elements.resize(tree._elements.size() - Simd<int>::kSize);
  for (Int2 const& leaf : tree._leafElementRanges) {
    tree._maxPerLeaf = Max(tree._maxPerLeaf, leaf[1] - leaf[0]);
  }
  // Refit computes the boxes of non-empty children. Empty children keep a zero box, which queries
  // test but ignore.
  tree._boxes.resize(isize(tree._children), NodeBoxes{});
  tree.ListLeafNodes(connectivity, numNodesPerElement);
  tree.Refit(coordinates);
  return tree;
}

template <int N>
void BoxTree<N>::ListLeafNodes(Span<int const> connectivity, int numNodesPerElement) {
  int const numLeaves = GetNumLeaves();
  _leafVertexOffsets.resize_noinit(numLeaves + 1);
  for (int leaf = 0; leaf < numLeaves; ++leaf) {
    int const begin = isize(_leafVertices);
    _leafVertexOffsets[leaf] = begin;
    for (int const element : GetElementIndicesInLeaf(leaf)) {
      _leafVertices.append(connectivity.subspan(element * numNodesPerElement, numNodesPerElement));
    }
    auto const leafNodes =
        std::ranges::subrange(_leafVertices.begin() + begin, _leafVertices.end());
    std::ranges::sort(leafNodes, std::ranges::greater{});
    _leafVertices.erase(std::ranges::unique(leafNodes).begin(), _leafVertices.end());
    // Repeat the smallest node if the nodes after the largest don't fill pairs (see CalcLeafBox).
    if (int const numNodes = isize(_leafVertices) - begin; numNodes > 0 && numNodes % 2 == 0) {
      int const smallest = _leafVertices.back();
      _leafVertices.push_back(smallest);
    }
  }
  _leafVertexOffsets[numLeaves] = isize(_leafVertices);
  _leafVertices.shrink_to_fit();
  // Store where each node's values start, so that Refit doesn't multiply.
  for (int& vertex : _leafVertices) {
    vertex *= 3;
  }
}

template <int N>
void BoxTree<N>::Refit(
    Span<real const> coordinates,
    Span<real const> displacements,
    bool useParallel) {
  MOCHI_ASSERT_VERBOSE(displacements.empty() || displacements.size() == coordinates.size());
  if (_elements.empty()) {
    return;
  }
  int constexpr kMinLeavesPerRefitTask = 256;
  int const numLeaves = GetNumLeaves() - 1;
  AlignedAabb box{
      Vec4r(std::numeric_limits<real>::max()), Vec4r(std::numeric_limits<real>::lowest())};
  if (useParallel && numLeaves > kMinLeavesPerRefitTask) {
    auto const& children = _children[0];
    int const numChildren =
        static_cast<int>(std::find(children.begin(), children.end(), 0) - children.begin());
    int const minChildrenPerTask = Max(1, numChildren * kMinLeavesPerRefitTask / numLeaves);
    // Each task refits a disjoint subtree. Only the caller updates the root's packet, in the order
    // RefitNode(0) uses.
    std::array<AlignedAabb, kNodeSize> childBoxes{};
    ParallelForN("RefitBoxTreeChildren", numChildren, minChildrenPerTask, [&](int c) {
      childBoxes[c] = children[c] > 0 ? RefitNode(children[c], coordinates, displacements)
                                      : CalcLeafBox(-children[c], coordinates, displacements);
    });
    for (int c = 0; c < numChildren; ++c) {
      StoreChildBox(_boxes[0], c, childBoxes[c]);
      box = AlignedAabb{Min(box.min, childBoxes[c].min), Max(box.max, childBoxes[c].max)};
    }
  } else {
    box = RefitNode(0, coordinates, displacements);
  }
  _bounds = Aabb{box.min, box.max};
}

template <int N>
typename BoxTree<N>::AlignedAabb
BoxTree<N>::RefitNode(int iNode, Span<real const> coordinates, Span<real const> displacements) {
  AlignedAabb box{
      Vec4r(std::numeric_limits<real>::max()), Vec4r(std::numeric_limits<real>::lowest())};
  auto const& children = _children[iNode];
  MOCHI_ASSERT_VERBOSE(
      children[0] != 0, "Every node that is not a leaf must contain at least one non-empty child.");
  NodeBoxes& boxes = _boxes[iNode];
  for (int c = 0; c < kNodeSize && children[c] != 0; ++c) {
    AlignedAabb childBox{};
    if (children[c] > 0) {
      childBox = RefitNode(children[c], coordinates, displacements);
    } else {
      childBox = CalcLeafBox(-children[c], coordinates, displacements);
    }
    StoreChildBox(boxes, c, childBox);
    box = AlignedAabb{Min(box.min, childBox.min), Max(box.max, childBox.max)};
  }
  return box;
}

template <int N>
void BoxTree<N>::StoreChildBox(NodeBoxes& boxes, int c, AlignedAabb const& box) {
#if MOCHI_USE_DOUBLE_PRECISION
  // Round outward to float, so the stored box contains the double box.
  Vec4f const boxMin = NextAfter<false>(StaticCast<Vec4f>(box.min));
  Vec4f const boxMax = NextAfter<true>(StaticCast<Vec4f>(box.max));
#else
  Vec4f const boxMin = box.min;
  Vec4f const boxMax = box.max;
#endif
  MOCHI_ASSERT_VERBOSE(
      AllTrue<3>(VIsFinite(boxMin) && VIsFinite(boxMax)),
      "BoxTree boxes must be finite and within the finite float range.");
  for (int axis = 0; axis < 3; ++axis) {
    boxes.min[axis][c] = boxMin[axis];
    boxes.max[axis][c] = boxMax[axis];
  }
}

template <int N>
typename BoxTree<N>::AlignedAabb BoxTree<N>::CalcLeafBox(
    int leaf,
    Span<real const> coordinates,
    Span<real const> displacements) const {
  // Lane 3 is unused, so positions load 4 lanes, except the leaf's largest node (its first), which
  // may be the mesh's last.
  int const begin = _leafVertexOffsets[leaf];
  int const end = _leafVertexOffsets[leaf + 1];
  Vec4r const first = GetNodePosition<3>(coordinates, displacements, _leafVertices[begin]);
  // Each half of the vectors bounds half of the vertices.
  Vec8r boxMin{first, first};
  Vec8r boxMax = boxMin;
  for (int i = begin + 1; i < end; i += 2) {
    Vec8r const p{
        GetNodePosition<4>(coordinates, displacements, _leafVertices[i]),
        GetNodePosition<4>(coordinates, displacements, _leafVertices[i + 1])};
    boxMin = Min(boxMin, p);
    boxMax = Max(boxMax, p);
  }
  return AlignedAabb{
      Min(GetHalf<0>(boxMin), GetHalf<1>(boxMin)), Max(GetHalf<0>(boxMax), GetHalf<1>(boxMax))};
}

template <int N>
void BoxTree<N>::AssertTreeIsValid(
    [[maybe_unused]] Span<real const> coordinates,
    [[maybe_unused]] Span<int const> connectivity,
    [[maybe_unused]] int numNodesPerElement) const {
#if MOCHI_ASSERT_ENABLED
  int const numElements = isize(connectivity) / numNodesPerElement;
  DynamicArray<Aabb> elementBoxes;
  elementBoxes.reserve(numElements);
  for (int element = 0; element < numElements; ++element) {
    auto const [boxMin, boxMax] =
        CalcElementBox(coordinates, connectivity, numNodesPerElement, element);
    elementBoxes.push_back(Aabb{boxMin, boxMax});
  }
  auto const contains = [](Aabb const& outer, Aabb const& inner) {
    return ContainsPoint(outer, inner.GetMin()) && ContainsPoint(outer, inner.GetMax());
  };
  auto const childBox = [&](int iNode, int c) {
    NodeBoxes const& boxes = _boxes[iNode];
    return Aabb{
        Real3{boxes.min[0][c], boxes.min[1][c], boxes.min[2][c]},
        Real3{boxes.max[0][c], boxes.max[1][c], boxes.max[2][c]}};
  };
  MOCHI_ASSERT(isize(_boxes) == isize(_children), "Size mismatch");
  details::AssertTreeIsValid<kNodeSize>(
      isize(_boxes),
      _leafElementRanges,
      _elements,
      numElements,
      _maxPerLeaf,
      /*minRootChildren*/ Min(2, GetNumLeaves() - 1),
      _bounds,
      [&](int iNode) -> auto const& { return _children[iNode]; },
      childBox,
      [&](Aabb const& bounds, int element) { return contains(bounds, elementBoxes[element]); });
  // Queries test the child boxes down from the root, so each box must contain its children's.
  for (int iNode = 0; iNode < isize(_boxes); ++iNode) {
    for (int c = 0; c < kNodeSize; ++c) {
      int const child = _children[iNode][c];
      for (int k = 0; child > 0 && k < kNodeSize; ++k) {
        MOCHI_ASSERT(
            _children[child][k] == 0 || contains(childBox(iNode, c), childBox(child, k)),
            "A child box must contain the boxes of its children");
      }
    }
  }
#endif // MOCHI_ASSERT_ENABLED
}

// Explicit instantiation
namespace mochi {
template class BoxTree<16>;
} // namespace mochi
