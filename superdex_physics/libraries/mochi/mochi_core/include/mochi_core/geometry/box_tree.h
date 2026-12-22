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

#pragma once

#include <mochi_core/geometry/aabb.h>
#include <mochi_core/geometry/batch_aabb.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/tree_utils.h>
#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/mochi_config.h>
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>

#include <array>
#include <type_traits>

namespace mochi {

/**
 * @brief Refittable bounding-box tree over the elements of a mesh (segments, triangles or
 * tetrahedra).
 *
 * @details Each node has up to N children, each a node or a leaf; a leaf owns a range of at most
 * maxPerLeaf (see @ref FromMesh) elements. Construction groups elements by the centers of their
 * bounding boxes. Queries may run concurrently with each other, but not with a refit of the same
 * tree.
 *
 * @tparam N Number of child slots per node (the branching factor).
 */
template <int N>
class BoxTree {
 public:
  /**
   * @brief Number of children per node (the branching factor), and the default maximum number of
   * elements per leaf.
   */
  static constexpr int kNodeSize = N;

  static_assert(kNodeSize == 16, "BoxTree currently only supports 16-ary trees (kNodeSize == 16).");
  static_assert(Simd<real, kNodeSize>::kIsSupported);
  static_assert(Simd<int, kNodeSize>::kIsSupported);

  MOCHI_DECLARE_MOVE_ONLY(BoxTree);
  ~BoxTree() = default;

  /**
   * @brief Builds a tree over the elements of a mesh, at the given node coordinates.
   *
   * @param[in] coordinates Node coordinates [m], x, y, z per node: finite, with magnitudes well
   * below FLT_MAX / 4, so that leaf boxes and their centers and extents stay finite in
   * single precision (also for later refits and queries).
   * @param[in] connectivity Node indices of each element, @p numNodesPerElement per element, each a
   * valid node of @p coordinates.
   * @param[in] numNodesPerElement Nodes per element: 2 for segments, 3 for triangles, 4 for
   * tetrahedra. Must be positive.
   * @param[in] maxPerLeaf Maximum number of elements per leaf. Must be positive.
   * @return The constructed tree.
   */
  static BoxTree FromMesh(
      Span<real const> coordinates,
      Span<int const> connectivity,
      int numNodesPerElement,
      int maxPerLeaf = kNodeSize);

  /**
   * @brief Recomputes every box from new node positions, keeping the tree's structure. Each leaf
   * box is the exact box of its nodes; in double builds, stored boxes are rounded outward to float.
   *
   * @param[in] coordinates Node coordinates [m] of the mesh the tree was built from, as for @ref
   * FromMesh.
   * @param[in] displacements Node displacements [m], added to @p coordinates; as many values as
   * @p coordinates, or empty.
   * @param[in] useParallel Lets Refit split the work into parallel tasks, for trees of more than
   * 256 leaves.
   */
  void Refit(
      Span<real const> coordinates,
      Span<real const> displacements = {},
      bool useParallel = false);

  /**
   * @brief Lists the elements of every leaf whose box overlaps @p bv: every element that overlaps
   * @p bv, up to rounding where boxes touch (callers pad the query to be conservative). Leaves come
   * in ascending order, and elements ascend within a leaf.
   *
   * @param[in] bv Query volume: any type with @ref HasOverlap overloads for @ref Aabb and @ref
   * BatchAabb, found by argument-dependent lookup (built in: @ref Aabb, @ref Sphere, @ref Plane,
   * @ref Obb).
   * @param[out] outElements Replaced with the candidate element indices.
   */
  template <class Bv>
  void FindIntersectingElements(Bv const& bv, DynamicArray<int>& outElements) const;

  /**
   * @brief Visits the box of every node and leaf, for drawing and tests: the root box (depth 0),
   * then the boxes of non-empty children in breadth-first order.
   *
   * @param[in] visit Callable invoked as visit(@ref Aabb const&, int depth, bool isLeaf).
   */
  template <typename VisitFn>
  void ForEachNodeBox(VisitFn const& visit) const;

  /**
   * @brief Asserts that the tree is valid for the mesh it was built from when assertions are
   * enabled: every box contains the boxes of its elements.
   *
   * @param[in] coordinates Node coordinates [m] of the last build or refit, displacements added.
   * @param[in] connectivity The connectivity the tree was built from.
   * @param[in] numNodesPerElement The number of nodes per element the tree was built from.
   */
  void AssertTreeIsValid(
      Span<real const> coordinates,
      Span<int const> connectivity,
      int numNodesPerElement) const;

  /**
   * @brief Return the number of elements indexed by this tree.
   */
  int GetNumElements() const {
    return isize(_elements);
  }

  /**
   * @brief Return the box around every element of the tree, at the last build or refit.
   */
  Aabb const& GetBounds() const {
    return _bounds;
  }

  /**
   * @brief Return the number of leaves, including the placeholder empty leaf 0.
   */
  int GetNumLeaves() const {
    return isize(_leafElementRanges);
  }

  /**
   * @brief Return the indices of the elements of leaf @p leaf, in ascending order.
   */
  Span<int const> GetElementIndicesInLeaf(int leaf) const {
    return MakeConstSpan(_elements).subspan(
        _leafElementRanges[leaf][0], _leafElementRanges[leaf][1] - _leafElementRanges[leaf][0]);
  }

 private:
  BoxTree();

  // One box in SIMD registers for Refit's reductions (BatchAabb holds one box per lane). Uses
  // Vec4r members because storing Real4 significantly slows down refits.
  struct AlignedAabb {
    Vec4r min;
    Vec4r max;
  };

  // Lists the distinct nodes of each leaf's elements.
  void ListLeafNodes(Span<int const> connectivity, int numNodesPerElement);

  // Refit a node's children and return their union.
  AlignedAabb RefitNode(int iNode, Span<real const> coordinates, Span<real const> displacements);

  struct NodeBoxes;

  // Stores box in lane c of a node's packet, as float; double builds round it outward.
  static void StoreChildBox(NodeBoxes& boxes, int c, AlignedAabb const& box);

  // The box of the nodes of leaf [leaf].
  AlignedAabb CalcLeafBox(int leaf, Span<real const> coordinates, Span<real const> displacements)
      const;

  using VF = Simd<float, kNodeSize>;
  using VI = Simd<int, kNodeSize>;

  // Every node stores the boxes of its kNodeSize children as one packet of single-precision arrays,
  // which a query tests with one batched HasOverlap call.
  //
  // Which index points into what (n: node, c: child, l: leaf):
  //
  //   _children[n][c] = k: child c of node n is node k if k > 0, else leaf -k (k = 0: no child)
  //   _boxes[n].min[axis][c], _boxes[n].max[axis][c]: the box of child c of node n
  //   _leafElementRanges[l] = {b, e}: leaf l holds the elements _elements[b], ..., _elements[e - 1]
  //   _leafVertexOffsets[l] = b, _leafVertexOffsets[l + 1] = e: the vertices of leaf l's elements
  //   are
  //       _leafVertices[b], ..., _leafVertices[e - 1]
  //
  // Node 0 is the root. Leaf 0 is a placeholder empty leaf, so k = 0 can mean no child. Non-empty
  // children come first.

  // For each node, the boxes of its children, one lane per child. Empty children hold a zero box,
  // which queries test and ignore. Double builds round the float boxes outward.
  struct NodeBoxes {
    NdArray<float, 3, kNodeSize> min;
    NdArray<float, 3, kNodeSize> max;
  };
  DynamicArray<NodeBoxes> _boxes;

  // For each node, the index k of each child, as in the diagram above.
  DynamicArray<NdArray<int, kNodeSize>> _children;

  // For each leaf, its range [begin, end) of _elements.
  DynamicArray<Int2> _leafElementRanges;

  // The elements (indices into the connectivity's elements), grouped by leaf, ascending within a
  // leaf.
  DynamicArray<int> _elements;

  // The most elements of any leaf, which bounds a query's output per hit leaf.
  int _maxPerLeaf = 0;

  // The distinct vertices (mesh nodes) of each leaf's elements, leaf after leaf, as offsets into
  // the coordinates (3 * node), descending within a leaf. A leaf may repeat its last offset (see
  // ListLeafNodes).
  DynamicArray<int> _leafVertices;

  // Leaf l's vertices are [_leafVertexOffsets[l], _leafVertexOffsets[l + 1]) of _leafVertices.
  DynamicArray<int> _leafVertexOffsets;

  // The box around every element, at the last build or refit.
  Aabb _bounds{};
};

/// @brief Sixteen-way @ref BoxTree specialization.
using BoxTree16 = BoxTree<16>;
extern template class BoxTree<16>;

template <int N>
template <class Bv>
void BoxTree<N>::FindIntersectingElements(Bv const& bv, DynamicArray<int>& outElements) const {
  outElements.clear();
  if (_elements.empty() || !HasOverlap(bv, _bounds)) {
    return;
  }
  // 32 KiB fits worker fiber stacks; larger queries spill to heap pages.
  MOCHI_FILO_STACK_ALLOCATOR(filoAlloc, sizeof(int) * 8 * 1024);
  DynamicArray<int> hitLeaves(&filoAlloc);
  size_t const numLeavesHit = details::FindOverlappingLeaves<kNodeSize>(
      _boxes.size(),
      _leafElementRanges.size(),
      [&](int iNode) MOCHI_FORCE_INLINE_LAMBDA { return Load<VI>(_children[iNode].data()); },
      [&](int iNode) MOCHI_FORCE_INLINE_LAMBDA {
        NodeBoxes const& boxes = _boxes[iNode];
        return std::array<VF, 6>{
            Load<VF>(&boxes.min[0][0]),
            Load<VF>(&boxes.min[1][0]),
            Load<VF>(&boxes.min[2][0]),
            Load<VF>(&boxes.max[0][0]),
            Load<VF>(&boxes.max[1][0]),
            Load<VF>(&boxes.max[2][0])};
      },
      [&](auto const& rows) MOCHI_FORCE_INLINE_LAMBDA {
        constexpr int kWidth = std::decay_t<decltype(rows[0])>::kSize;
        return HasOverlap(
            bv, BatchAabb<kWidth, float>{{rows[0], rows[1], rows[2]}, {rows[3], rows[4], rows[5]}});
      },
      /*queue*/ outElements,
      hitLeaves);
  details::CoalesceLeafElements(
      _leafElementRanges,
      _elements,
      _maxPerLeaf,
      Span<int const>(hitLeaves.data(), numLeavesHit),
      outElements);
}

template <int N>
template <typename VisitFn>
void BoxTree<N>::ForEachNodeBox(VisitFn const& visit) const {
  int const numNodes = isize(_boxes);
  if (numNodes == 0) {
    return;
  }

  // The root bounding box is depth 0.
  // The child boxes stored in node i are at depth nodeDepth[i] + 1.
  visit(_bounds, /*depth*/ 0, /*isLeaf*/ false);

  // Nodes are created in BFS order, so a parent always has a smaller index than its children.
  DynamicArray<int> nodeDepth;
  nodeDepth.resize_noinit(numNodes);
  nodeDepth[0] = 0;
  for (int iNode = 0; iNode < numNodes; ++iNode) {
    int const childDepth = nodeDepth[iNode] + 1;
    NodeBoxes const& boxes = _boxes[iNode];
    for (int c = 0; c < kNodeSize; ++c) {
      int const child = _children[iNode][c];
      if (child == 0) {
        continue;
      }
      if (child > 0) {
        nodeDepth[child] = childDepth;
      }
      Real3 const boxMin{boxes.min[0][c], boxes.min[1][c], boxes.min[2][c]};
      Real3 const boxMax{boxes.max[0][c], boxes.max[1][c], boxes.max[2][c]};
      visit(Aabb{boxMin, boxMax}, childDepth, /*isLeaf*/ child < 0);
    }
  }
}

} // namespace mochi
