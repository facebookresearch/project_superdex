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

// BoxTree construction, validation and query helpers.
// TODO(T294245965): Make SphereTree use these helpers too; they originate from SphereTree's code.

#include <mochi_core/mochi_config.h>
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mochi::details {

// Partitions indices[begin, end), sorted ascending, for one tree node in log2(N) rounds of binary
// splits: each round cuts every range of more than maxUnsplitSize points at the midpoint of the
// longest axis of its points' bounds (or at its middle index if all points fall on one side).
// Returns N half-open ranges into indices: the non-empty ones in increasing start order, each still
// sorted, then [end, end) slots. A range can still exceed maxUnsplitSize after the last round.
// Defined in tree_utils.cpp for N = 16.
template <int N>
NdArray<int, N, 2>
PartitionPow2(Span<Real3 const> points, Span<int> indices, int begin, int end, int maxUnsplitSize);

/**
 * @brief Runs a breadth-first query on a @ref BoxTree and writes the ids of the leaves whose boxes
 * overlap the query (as @p hasOverlap decides) to the front of @p outLeaves, in the order the walk
 * finds them.
 *
 * @details Child k of a node is node k if k > 0, leaf -k if k < 0 and empty if k = 0 (leaf 0 is
 * the placeholder empty leaf); node 0 is the root. Each @p hasOverlap call tests the children of
 * one node, or of two nodes where twice the node width is a native SIMD width, in child-slot order.
 * The tree must not be empty.
 *
 * @param[in] numNodes Number of nodes.
 * @param[in] numLeaves Number of leaves, including the placeholder empty leaf 0.
 * @param[in] children Returns a node's children as Simd<int, kNodeSize>.
 * @param[in] childRows Returns the bounding volumes of a node's children as a std::array of float
 * Simd rows, one lane per child.
 * @param[in] hasOverlap Takes rows of W lanes and returns a mask of W reals, all bits set in the
 * lanes whose bounds overlap the query.
 * @param[out] queue Scratch for the breadth-first queue, distinct from @p outLeaves; its contents
 * are overwritten.
 * @param[out] outLeaves Resized to fit every leaf plus SIMD padding, and keeps that padded size;
 * only its first (returned count) entries are valid: the ids of the overlapping leaves (usually
 * backed by a caller-owned FILO stack page).
 * @return The number of hit leaves.
 */
template <int kNodeSize, typename ChildrenFn, typename ChildRowsFn, typename HasOverlapFn>
[[nodiscard]] MOCHI_FORCE_INLINE size_t FindOverlappingLeaves(
    size_t numNodes,
    size_t numLeaves,
    ChildrenFn const& children,
    ChildRowsFn const& childRows,
    HasOverlapFn const& hasOverlap,
    DynamicArray<int>& queue,
    DynamicArray<int>& outLeaves) {
  outLeaves.clear();
  constexpr int kNumRows = std::tuple_size_v<decltype(childRows(0))>;

  // Integer with the same width as real.
  using IR = std::conditional_t<MOCHI_USE_DOUBLE_PRECISION, int64_t, int>;
  static_assert(sizeof(IR) == sizeof(real));

  // The children of this many queued nodes fill one native SIMD test.
  constexpr int kNodesPerTest = Max(1, kSimdDefaultSize<real> / kNodeSize);
  static_assert(kNodesPerTest <= 2);
  constexpr int kBatchSize = kNodesPerTest * kNodeSize;

  // Allocate outLeaves before the queue grows so the compiler still sees the caller's allocator
  // and inlines the allocation.
  outLeaves.resize_noinit(numLeaves + kBatchSize); // Padding for SIMD writes
  queue.resize_noinit(numNodes + kBatchSize); // Padding for SIMD writes
  size_t queueEnd = 1;
  size_t numLeavesHit = 0;
  queue[0] = 0;

  // Queues the hit nodes and leaves of a batch of children, given which of their bounding volumes
  // overlap the query.
  auto const queueHits = [&](auto const& overlap,
                             auto const& batchChildren) MOCHI_FORCE_INLINE_LAMBDA {
    using VBI = std::decay_t<decltype(batchChildren)>;
    auto const hitMask = StaticCast<VBI>(ReinterpretCast<Simd<IR, VBI::kSize>>(overlap));
    auto const nodeHits = hitMask & (batchChildren > 0);
    auto const leafHits = hitMask & (batchChildren < 0);
    queueEnd += StoreSelected(queue.data() + queueEnd, nodeHits, batchChildren);
    numLeavesHit += StoreSelected(outLeaves.data() + numLeavesHit, leafHits, -batchChildren);
  };

  // Level by level: pairs of queued nodes where two nodes fill a test, then any remaining node.
  for (size_t queueBegin = 0; queueBegin < queueEnd;) {
    size_t const prevEnd = queueEnd;
    size_t i = queueBegin;
    if constexpr (kNodesPerTest == 2) {
      for (; i + 1 < prevEnd; i += 2) {
        int const iNode0 = queue[i];
        int const iNode1 = queue[i + 1];
        auto const rows0 = childRows(iNode0);
        auto const rows1 = childRows(iNode1);
        std::array<Simd<float, 2 * kNodeSize>, kNumRows> rows;
        for (int r = 0; r < kNumRows; ++r) {
          rows[r] = Simd<float, 2 * kNodeSize>{rows0[r], rows1[r]};
        }
        queueHits(hasOverlap(rows), Simd<int, 2 * kNodeSize>{children(iNode0), children(iNode1)});
      }
    }
    for (; i < prevEnd; ++i) {
      queueHits(hasOverlap(childRows(queue[i])), children(queue[i]));
    }
    queueBegin = prevEnd;
  }
  return numLeavesHit;
}

/**
 * @brief Replaces @p outIndices with the element indices of the leaves @p leafIds, leaf by leaf,
 * copying each run of adjacent leaf ranges at once with SIMD loads and stores.
 *
 * @param[in] leaves Leaf l holds @p indices [leaves[l][0], leaves[l][1]).
 * @param[in] indices The element indices, grouped by leaf, with Simd<int>::kSize initialized
 * entries of capacity past the end.
 * @param[in] maxPerLeaf At least the most indices in any leaf, which sizes the output.
 * @param[in] leafIds Valid, distinct leaves to copy, in output order.
 * @param[out] outIndices Replaced with the element indices of the leaves; must not alias
 * @p indices or @p leafIds.
 */
MOCHI_FORCE_INLINE void CoalesceLeafElements(
    DynamicArray<Int2> const& leaves,
    DynamicArray<int> const& indices,
    int maxPerLeaf,
    Span<int const> leafIds,
    DynamicArray<int>& outIndices) {
  // Resize once to avoid a memmove and growth check for every leaf. Clearing first avoids copying
  // the now-unused queue if this resize grows the allocation.
  size_t const maxNumOutputIndices =
      Min(indices.size(), leafIds.size() * static_cast<size_t>(maxPerLeaf));
  outIndices.clear();
  if (leafIds.empty()) {
    return;
  }
  outIndices.resize_noinit(maxNumOutputIndices + Simd<int>::kSize);

  // SIMD copies may load up to Simd<int>::kSize - 1 lanes past indices.size(), but remain within
  // the capacity reserved during tree construction. Extra lanes are never counted. A later store
  // overwrites them, or the final resize discards them.
  MOCHI_ASSERT_VERBOSE(
      indices.capacity() >= indices.size() + Simd<int>::kSize,
      "Tree index storage must retain its SIMD guard region.");
  size_t outIndex = 0;
  size_t i = 0;
  while (i < leafIds.size()) {
    // Merge adjacent ranges so each run has at most one padded tail store.
    Int2 const& leafRange = leaves[leafIds[i]];
    int const begin = leafRange[0];
    int end = leafRange[1];
    ++i;
    while (i < leafIds.size()) {
      Int2 const& nextRange = leaves[leafIds[i]];
      if (nextRange[0] != end) {
        break;
      }
      end = nextRange[1];
      ++i;
    }

    int j = begin;
    for (; end - j >= Simd<int>::kSize; j += Simd<int>::kSize) {
      Store(&outIndices[outIndex], Load<Simd<int>>(&indices[j]));
      outIndex += Simd<int>::kSize;
    }
    if (j < end) {
      auto const inds = Load<Simd<int>>(&indices[j]);
      int const count = end - j;
      Store(&outIndices[outIndex], inds);
      outIndex += count;
    }
  }

  outIndices.resize_noinit(outIndex);
}

/**
 * @brief Asserts what a valid @ref BoxTree satisfies: array sizes, that
 * @p indices is a permutation, child indices in range, at least 2 non-empty children per node
 * (@p minRootChildren at the root), non-empty sorted leaves of at most @p maxPerLeaf indices, and
 * that every bounding volume from @p bounds down contains the elements below it.
 *
 * @details Child indices are as in @ref FindOverlappingLeaves. The walk from the root assumes
 * acyclic child links and leaf ranges within @p indices. Called only when assertions are enabled.
 *
 * @param[in] numNodes Number of nodes.
 * @param[in] leaves Leaf l holds @p indices [leaves[l][0], leaves[l][1]); leaf 0 is the
 * placeholder empty leaf.
 * @param[in] indices The element indices, grouped by leaf.
 * @param[in] numElements Number of elements the tree was built over.
 * @param[in] maxPerLeaf Most indices a leaf may hold.
 * @param[in] minRootChildren Fewest non-empty children the root may have.
 * @param[in] bounds Bounding volume of the whole tree.
 * @param[in] children Returns a node's kNodeSize child indices.
 * @param[in] childBounds Returns the bounding volume of child c of a node, as fn(node, c).
 * @param[in] contains Returns whether a bounding volume contains an element, as fn(bv, element).
 */
template <int kNodeSize, typename Bv, typename ChildrenFn, typename BoundsFn, typename ContainsFn>
void AssertTreeIsValid(
    int numNodes,
    DynamicArray<Int2> const& leaves,
    DynamicArray<int> const& indices,
    int numElements,
    int maxPerLeaf,
    int minRootChildren,
    Bv const& bounds,
    ChildrenFn const& children,
    BoundsFn const& childBounds,
    ContainsFn const& contains) {
  int const numLeaves = isize(leaves);

  // Check array sizes
  MOCHI_ASSERT(numNodes >= 1, "Tree must have at least one node");
  MOCHI_ASSERT(numLeaves >= 1, "Tree must have at least one leaf node (the empty leaf)");
  MOCHI_ASSERT(leaves[0][0] == leaves[0][1], "The first leaf node should always be empty");
  MOCHI_ASSERT(isize(indices) == numElements, "Size mismatch");

  if (numElements > 0) {
    // Check element indices
    DynamicArray<int> sortedIndices = indices;
    std::ranges::sort(sortedIndices);
    for (int i = 0; i < numElements; ++i) {
      MOCHI_ASSERT(sortedIndices[i] == i, "Indices should be unique");
    }

    // Check child indices
    for (int iNode = 0; iNode < numNodes; ++iNode) {
      for (int c = 0; c < kNodeSize; ++c) {
        int const child = children(iNode)[c];
        MOCHI_ASSERT(child < numNodes, "Node index out-of-range");
        MOCHI_ASSERT(child > -numLeaves, "Leaf node index out-of-range");
      }
    }
  } else {
    MOCHI_ASSERT(numNodes == 1, "An empty tree should still have one node");
    for (int c = 0; c < kNodeSize; ++c) {
      MOCHI_ASSERT(children(0)[c] == 0, "All children of an empty node should have index 0");
    }
  }

  // Check partitioning recursively
  DynamicArray<Bv> parentBounds;
  parentBounds.reserve(32);
  parentBounds.push_back(bounds);
  auto const assertNodeIsValid = [&](auto const& self, int iNode) -> void {
    if (iNode >= 0) {
      // A positive child index maps to a node
      int numNonEmptyChildren = 0;
      for (int c = 0; c < kNodeSize; ++c) {
        int const iChild = children(iNode)[c];
        if (iChild != 0) { // If not the empty leaf
          ++numNonEmptyChildren;
          parentBounds.push_back(childBounds(iNode, c));
          self(self, iChild);
          parentBounds.pop_back();
        }
      }
      MOCHI_ASSERT(
          numNonEmptyChildren >= (iNode == 0 ? minRootChildren : 2),
          "A valid node should always have at least 2 non-empty children (except the root of a tree with less than 2 leaves)");
    } else {
      // A negative child index maps to a non-empty leaf
      int const leafBegin = leaves[-iNode][0];
      int const leafEnd = leaves[-iNode][1];
      MOCHI_ASSERT(leafEnd > leafBegin, "Expected a non-empty leaf node.");
      MOCHI_ASSERT(
          (leafEnd - leafBegin) <= maxPerLeaf,
          "Leaf contains too many indices. It should have been split further.");
      MOCHI_ASSERT(
          std::is_sorted(indices.begin() + leafBegin, indices.begin() + leafEnd),
          "Indices within a leaf node should be sorted in ascending order.");
      for (int i = leafBegin; i < leafEnd; ++i) {
        for (Bv const& parent : parentBounds) {
          MOCHI_ASSERT(
              contains(parent, indices[i]),
              "An element in a leaf node must be contained within bounds of all of its parents, up to the root");
        }
      }
    }
  };
  assertNodeIsValid(assertNodeIsValid, 0);
}

} // namespace mochi::details
