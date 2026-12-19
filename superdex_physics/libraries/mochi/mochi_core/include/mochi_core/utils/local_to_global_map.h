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

#include <mochi_core/linear_algebra/sparse_matrix.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/graph.h>
#include <mochi_core/utils/interval.h>
#include <mochi_core/utils/span.h>

#include <cstddef>

namespace mochi {

/**
 * Utility class mapping eles of local indices (elements) onto a unique global
 * indexing. Local indices are assumed to be in the interval [0, elementSize).
 * Several local indices may be mapped onto the same global index. No assumption
 * is made about the range, order, and/or sparsity of the global indices.
 */
class Local2GlobalMap {
 public:
  /**
   * Creates an empty map.
   */
  Local2GlobalMap() = default;

  /**
   * Initializes the map to represent the connectivity of the given mesh and vertex fields.
   */
  template <typename MeshT>
  void InitializeFromMesh(MeshT const* mesh, int numFields);

  /**
   * Initializes the map from an arbitrary connectivity of nodes for each element. The connectivity
   * type must produce an int when indexed into twice, e.g., connectivity[elementIndex][nodeIndex]
   * will be an integer. E.g., both Span<NdArray<int, kNumNodes>> and Graph<int,int> would satisfy
   * this requirement.
   */
  template <typename ConnectivityType>
  void InitializeFromElementNodeConnectivity(
      ConnectivityType const& nodalConnectivity,
      int numFields);

  /**
   * Initializes the map to represent the connectivity of the given mesh, assuming the
   * specified interpolation basis and number of store fields in the mesh. Mesh number
   * of nodes per element MUST match basis vertex nodes.
   *
   * TODO@Anybody: Basis with edge, face, or interior nodes are not implemented yet.
   */
  template <typename MeshT, typename BasisT>
  void InitializeFromMeshAndBasis(MeshT const* mesh, BasisT const& basis, int numFields);

  /**
   * @brief For problems requiring it, we can pass a mapping from local DoFs to positions in a
   * stencil, represented as a Graph.
   *
   * @warning Must be called after the primary initialization.
   */
  void InitializeStencilIndices(Graph<int, int> const& nodalStencilIndices);

  /** @brief Returns the total number of mapped indices. */
  [[nodiscard]] MOCHI_FORCE_INLINE int GetNumIndices() const {
    return isize(_indices);
  }

  /** @brief Returns the total number of mapped elements. */
  [[nodiscard]] MOCHI_FORCE_INLINE int GetNumElements() const {
    return isize(_eleSizes);
  }

  /** @brief Returns the range [min(globalIndices), max(globalIndices)). */
  [[nodiscard]] MOCHI_FORCE_INLINE Interval<int> GetGlobalRange() const {
    return _globalRange;
  }

  /** @brief Returns the range [min(eleGlobalIndices), max(eleGlobalIndices)) */
  [[nodiscard]] Interval<int> GetGlobalRange(int eleIdx) const;

  /** @brief Returns a span containing the sizes of the elements. */
  [[nodiscard]] MOCHI_FORCE_INLINE Span<int const> GetElementSizes() const {
    return _eleSizes;
  }

  /** @brief Returns a span containing the offsets of the elements. */
  [[nodiscard]] MOCHI_FORCE_INLINE Span<int const> GetElementOffsets() const {
    return _eleOffsets;
  }

  /** @brief Returns a span containing all global indices. */
  [[nodiscard]] MOCHI_FORCE_INLINE Span<int const> GetGlobalIndices() const {
    return _indices;
  }

  /** @brief Returns the number of indices of an element. */
  [[nodiscard]] MOCHI_FORCE_INLINE int GetElementSize(int eleIdx) const {
    MOCHI_ASSERT_VERBOSE(eleIdx < isize(_eleSizes), "Invalid element index");
    return _eleSizes[eleIdx];
  }

  /** @brief Returns the starting offset of an element. */
  [[nodiscard]] MOCHI_FORCE_INLINE int GetElementOffset(int eleIdx) const {
    MOCHI_ASSERT_VERBOSE(eleIdx < isize(_eleOffsets), "Invalid element index");
    return _eleOffsets[eleIdx];
  }

  /** @brief Returns a span with the global indices of an element. */
  [[nodiscard]] MOCHI_FORCE_INLINE Span<int const> GetGlobalIndices(int eleIdx) const {
    MOCHI_ASSERT_VERBOSE(eleIdx < isize(_eleSizes), "Invalid element index");
    return {_indices.data() + _eleOffsets[eleIdx], static_cast<size_t>(_eleSizes[eleIdx])};
  }

  /**
   * @brief Returns the stencil indices of each local DoF for an element. Requires @ref
   * InitializeStencilIndices, which macro-element stencils (e.g., bending stiffness in shells) use.
   * Maps without them, as in standard FEM, implicitly use [0, ..., (# of local DoFs) - 1].
   */
  [[nodiscard]] MOCHI_FORCE_INLINE Span<int const> GetStencilIndices(int eleIdx) const {
    MOCHI_ASSERT_VERBOSE(eleIdx >= 0 && eleIdx < isize(_eleSizes), "Invalid element index");
    MOCHI_ASSERT_VERBOSE(!_stencilIndices.empty(), "Stencil indices not initialized");
    return {_stencilIndices.data() + _eleOffsets[eleIdx], static_cast<size_t>(_eleSizes[eleIdx])};
  }

  /** @brief Gets the global nodes of an element. */
  void GetElementNodes(int eleIdx, Span<int> outNodes) const;

  /** @brief Returns the global index of a specific local index. */
  [[nodiscard]] MOCHI_FORCE_INLINE int GetGlobalIndex(int eleIdx, int localIdx) const {
    return GetGlobalIndices(eleIdx)[localIdx];
  }

  /**
   * @brief Builds a uniform-stride copy of the flat index array, padding short elements.
   *
   * @details For each element, the padded array reserves @p stride entries. The element's real
   * DoFs are written into those entries either sequentially (when no stencil is set) or at the
   * positions given by @ref GetStencilIndices (when @ref InitializeStencilIndices has been
   * called). All remaining (padded) entries are filled with a repeating copy of the per-field DoF
   * indices of the element's local node 0 — that is, if node 0's global DoFs are
   * `g0, g1, ..., g(numFields - 1)`, the padded entries cycle through that same sequence.
   *
   * Aliasing the padded entries onto node-0's DoFs avoids introducing spurious global connections:
   * a downstream scatter that writes zero into every padded entry leaves the global state
   * unchanged. It is the consumer's responsibility to treat padded entries as zero-contribution
   * slots (or, equivalently, to ensure that any value scattered into them is zero).
   *
   * @param[in] stride  Number of padded entries per element. Must be `>=` every element's size.
   *
   * @warning Must be called after the primary initialization. If a stencil is needed, @ref
   * InitializeStencilIndices must also be called before this method.
   *
   * @see GetPaddedGlobalIndices, HasPaddedIndices, GetPaddedStride, InitializeStencilIndices,
   * BuildPaddedConnectivity, BuildPaddedNodalBasedStructure
   */
  void InitializePaddedIndices(int stride);

  /** @brief Returns the padded flat index array. Requires @ref InitializePaddedIndices to have been
   * called.
   */
  [[nodiscard]] MOCHI_FORCE_INLINE Span<int const> GetPaddedGlobalIndices() const {
    MOCHI_ASSERT_VERBOSE(HasPaddedIndices(), "Padded indices not initialized.");
    return _paddedIndices;
  }

  /** @brief Returns true if padded indices have been initialized. */
  [[nodiscard]] MOCHI_FORCE_INLINE bool HasPaddedIndices() const {
    MOCHI_ASSERT_VERBOSE(
        (_paddedStride == 0) == _paddedIndices.empty(), "Inconsistent internal state.");
    return !_paddedIndices.empty();
  }

  /** @brief Returns the padded stride (entries per element). Requires @ref InitializePaddedIndices
   * to have been called. */
  [[nodiscard]] MOCHI_FORCE_INLINE int GetPaddedStride() const {
    MOCHI_ASSERT_VERBOSE(HasPaddedIndices(), "Padded indices not initialized.");
    return _paddedStride;
  }

 private:
  Interval<int> _globalRange;
  DynamicArray<int> _eleSizes;
  DynamicArray<int> _eleOffsets;
  DynamicArray<int> _indices;
  DynamicArray<int> _stencilIndices;
  DynamicArray<int> _paddedIndices;
  int _paddedStride = 0;
  int _numFields = 0;
};

template <typename ConnectivityType>
void Local2GlobalMap::InitializeFromElementNodeConnectivity(
    ConnectivityType const& nodalConnectivity,
    int numFields) {
  MOCHI_ASSERT(
      _eleSizes.empty() && _eleOffsets.empty() && _indices.empty(),
      "Local2GlobalMap has already been initialized.");
  _numFields = numFields;
  // -1 means no node has been observed, so empty connectivity keeps _globalRange empty.
  int maxNodeIndex = -1;
  int const numElements = isize(nodalConnectivity);
  _eleSizes.reserve(numElements);
  _eleOffsets.reserve(numElements);
  int nodesSoFar = 0;
  for (int elementIndex = 0; elementIndex < numElements; elementIndex++) {
    auto const& elementConnectivity = nodalConnectivity[elementIndex];
    _eleSizes.push_back(numFields * isize(elementConnectivity));
    _eleOffsets.push_back(nodesSoFar * numFields);
    for (int globalNodeIndex : elementConnectivity) {
      nodesSoFar++;
      maxNodeIndex = std::max(maxNodeIndex, globalNodeIndex);
      for (int field = 0; field < numFields; field++) {
        int const indexValue = globalNodeIndex * numFields + field;
        _indices.push_back(indexValue);
      }
    }
  }
  _globalRange = Interval<int>{0, numFields * (maxNodeIndex + 1)};
}

template <typename MeshT>
void Local2GlobalMap::InitializeFromMesh(MeshT const* mesh, int numFields) {
  MOCHI_ASSERT(numFields > 0, "At least one mesh field required");
  InitializeFromElementNodeConnectivity(mesh->GetElementConnectivity(), numFields);
}

template <typename MeshT, typename BasisT>
void Local2GlobalMap::InitializeFromMeshAndBasis(
    MeshT const* mesh,
    BasisT const& basis,
    int numFields) {
  static_assert(BasisT::kPolyOrder == 1, "higher order polynomials not implemented");
  static_assert(MeshT::kNodesPerElement == BasisT::kVertexDof, "Element size mismatch");
  MOCHI_ASSERT(numFields > 0, "At least one mesh field required");
  MOCHI_ASSERT(
      _eleSizes.empty() && _eleOffsets.empty() && _indices.empty(),
      "Local2GlobalMap has already been initialized.");
  _numFields = numFields;

  int const numElems = mesh->GetNumElements();
  int const numTotalNodes = mesh->GetNumNodes();
  int const numEleNodes = basis.kNumDofs;
  int const numEleDofs = numEleNodes * numFields;
  int const numGloDofs = numTotalNodes * numFields;
  int const numLocDofs = numEleDofs * numElems;

  // Initialize element sizes and offsets
  _eleSizes.resize_noinit(numElems);
  _eleOffsets.resize_noinit(numElems);
  for (int i = 0; i < numElems; ++i) {
    _eleSizes[i] = numEleDofs;
    _eleOffsets[i] = i * numEleDofs;
  }

  // Initialize global indices vector
  Span<int const> topology = mesh->GetFlatConnectivity();
  _globalRange = Interval<int>{0, numGloDofs};
  _indices.reserve(numLocDofs);
  for (int n : topology) {
    for (int f = 0; f < numFields; ++f) {
      _indices.push_back(n * numFields + f);
    }
  }
}

} // namespace mochi
