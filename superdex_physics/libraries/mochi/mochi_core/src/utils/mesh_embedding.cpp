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

#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/utils/mesh_embedding.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/time.h>

#include <climits>
#include <type_traits>

namespace mochi {

/*************************************************************************************************/

LinearMeshEmbedding::LinearMeshEmbedding(
    size_t entriesPerValue,
    Span<int const> indices,
    Span<real const> weights) {
  MOCHI_ASSERT_VERBOSE(entriesPerValue > 0);
  MOCHI_ASSERT_VERBOSE(indices.size() > 0 && indices.size() % entriesPerValue == 0);
  MOCHI_ASSERT_VERBOSE(indices.size() == weights.size());

  _entriesPerValue = entriesPerValue;
  _expectedDstSize = indices.size() / entriesPerValue;
  _indices.reserve(indices.size());
  _weights.reserve(weights.size());
  _indices.insert(_indices.end(), indices.begin(), indices.end());
  _weights.insert(_weights.end(), weights.begin(), weights.end());

  bool hasNegativeIndices = false;
  for (auto& i : _indices) {
    if (i < 0) {
      hasNegativeIndices = true;
      i = 0; // Wrong but safe
    }
  }
  if (hasNegativeIndices) {
    MOCHI_LOG_WARNING("LinearMeshEmbedding detected negative indices. Clamping to zero.");
  }
}

// Returns initial plus the weighted sum of the source vectors of an embedded node. CountT is int,
// or std::integral_constant<int, N> to let the compiler unroll the loop.
template <typename CountT>
[[nodiscard]] static MOCHI_FORCE_INLINE Vec4r AddWeightedSum(
    Vec4r initial,
    Span<int const> indices,
    Span<real const> weights,
    CountT weightsPerNode,
    Span<Real3 const> src,
    int node) {
  Vec4r sum = initial;
  for (int influence = 0; influence < weightsPerNode; ++influence) {
    int const embeddingIndex = node * weightsPerNode + influence;
    int const sourceNode = indices[embeddingIndex];
    MOCHI_ASSERT_VERBOSE(sourceNode >= 0 && sourceNode < isize(src));
    sum += weights[embeddingIndex] * Load<3, Vec4r>(src[sourceNode].data());
  }
  return sum;
}

// Updates the embedded nodes in [begin, end). The spans are passed by value: read through captured
// references, they would be reloaded after every store that may alias them. With four lanes, the
// loads from offsets and the stores to dst also reach the first lane of the next node.
template <bool kHasOffsets, int kNumLanes, typename CountT>
static void UpdateNodes(
    Span<int const> indices,
    Span<real const> weights,
    CountT weightsPerNode,
    Span<Real3 const> src,
    Span<Real3 const> offsets,
    Span<Real3> dst,
    int begin,
    int end) {
  for (int node = begin; node < end; ++node) {
    Vec4r const initial = kHasOffsets ? Load<kNumLanes, Vec4r>(offsets[node].data()) : Vec4r{};
    Store<kNumLanes>(
        dst[node].data(), AddWeightedSum(initial, indices, weights, weightsPerNode, src, node));
  }
}

// An embedded node has 3 weights in a triangle and 4 in a tetrahedron. In a skin made by Loop
// subdivision, it has up to 12 if no vertex of the source mesh has more than 6 neighbors.
// For larger counts, the runtime loop can be slower than using a single running index into both
// arrays across all nodes.
static constexpr int kMaxUnrolledWeights = 12;

// Returns fn(std::integral_constant<int, N>{}) if the count N is in [1, kMaxUnrolledWeights], and
// fn(count) otherwise.
template <int kCandidate = 1, typename FnT>
static auto CallWithConstantCount(int count, FnT const& fn) {
  if constexpr (kCandidate > kMaxUnrolledWeights) {
    return fn(count);
  } else if (count == kCandidate) {
    return fn(std::integral_constant<int, kCandidate>{});
  } else {
    return CallWithConstantCount<kCandidate + 1>(count, fn);
  }
}

template <bool kHasOffsets>
static void UpdateAllNodes(
    LinearMeshEmbedding const& embedding,
    Span<Real3 const> src,
    Span<Real3 const> offsets,
    Span<Real3> dst) {
  int const weightsPerNode = static_cast<int>(embedding.GetNumSkinningWeightsPerEntry());
  Span<int const> const indices = embedding.GetIndices();
  Span<real const> const weights = embedding.GetWeights();
  int const numNodes = isize(dst);
  MOCHI_ASSERT_VERBOSE(isize(indices) == numNodes * weightsPerNode);
  MOCHI_ASSERT_VERBOSE(!kHasOffsets || isize(offsets) == numNodes);

  int constexpr kMinPerTask = 128;
  ParallelForRange(
      "LinearMeshEmbedding", 0, numNodes, kMinPerTask, INT_MAX, [&](int begin, int end) {
        CallWithConstantCount(weightsPerNode, [&](auto constantOrRuntimeCount) {
          auto const updateRange = [&](auto numLanes, int rangeBegin, int rangeEnd) {
            UpdateNodes<kHasOffsets, decltype(numLanes)::value>(
                indices, weights, constantOrRuntimeCount, src, offsets, dst, rangeBegin, rangeEnd);
          };

          // Four lanes are cheaper to load and store than three. The fourth lane falls on the next
          // node, which is stored later, so every node of the range but the last can use it. A
          // vector of two registers keeps three lanes: both widths take two loads or stores, and
          // four lanes move more data.
          if constexpr (Vec4r::kIsComposite) {
            updateRange(std::integral_constant<int, 3>{}, begin, end);
          } else {
            int const lastNode = Max(begin, end - 1);
            updateRange(std::integral_constant<int, 4>{}, begin, lastNode);
            updateRange(std::integral_constant<int, 3>{}, lastNode, end);
          }
        });
      });
}

void LinearMeshEmbedding::Update(Span<Real3 const> src, Span<Real3> dst) const {
  MOCHI_PROFILE_SCOPE();
  UpdateAllNodes</*kHasOffsets*/ false>(*this, src, /*offsets*/ {}, dst);
}

void LinearMeshEmbedding::UpdateWithOffsets(
    Span<Real3 const> src,
    Span<Real3 const> offsets,
    Span<Real3> dst) const {
  MOCHI_PROFILE_SCOPE();
  UpdateAllNodes</*kHasOffsets*/ true>(*this, src, offsets, dst);
}

real LinearMeshEmbedding::ComputeMaxNorm(Span<Real3 const> src) const {
  auto const weightsPerNode = static_cast<int>(_entriesPerValue);
  auto const numNodes = static_cast<int>(_expectedDstSize);
  Span<int const> const indices = GetIndices();
  Span<real const> const weights = GetWeights();
  return Sqrt(CallWithConstantCount(weightsPerNode, [&](auto constantOrRuntimeCount) {
    real maxNormSqr = 0_r;
    for (int node = 0; node < numNodes; ++node) {
      Vec4r const sum =
          AddWeightedSum(Vec4r{}, indices, weights, constantOrRuntimeCount, src, node);
      maxNormSqr = Max(maxNormSqr, NormSqr<3>(sum));
    }
    return maxNormSqr;
  }));
}

/*************************************************************************************************/
} // namespace mochi
