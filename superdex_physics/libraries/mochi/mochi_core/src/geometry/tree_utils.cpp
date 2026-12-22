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

#include <mochi_core/geometry/tree_utils.h>

#include <mochi_core/geometry/aabb.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/utils/math_utils.h>

#include <algorithm>

namespace mochi::details {

// TODO(T294245965): sphere_tree.cpp still has its own copy of this partition; make SphereTree call
// this one.
template <int N>
NdArray<int, N, 2>
PartitionPow2(Span<Real3 const> points, Span<int> indices, int begin, int end, int maxUnsplitSize) {
  static_assert(N > 0 && (N & (N - 1)) == 0, "N must be a power of two");

  NdArray<int, N + 1> boundaries;
  boundaries[0] = begin;
  boundaries[N] = end;

  auto splitRange = [&](int rBegin, int rEnd) -> int {
    MOCHI_ASSERT_VERBOSE(rEnd >= rBegin);
    int const rCount = rEnd - rBegin;
    // Small enough: keep the range whole (all points in the first half, second half empty).
    if (rCount <= maxUnsplitSize) {
      return rEnd;
    }

    // Find the midpoint of the longest axis of the AABB containing these points. This heuristic
    // efficiently partitions the volume, which is more important for collision detection than
    // having a perfectly balanced tree. Early rejection of non-overlapping volumes is key.
    Aabb aabb = CalcAabbWithSortedIndices(points, indices.subspan(rBegin, rEnd - rBegin));
    auto const axis = ArgMax(aabb.GetSize());
    real const pivot = 0.5_r * (aabb.GetMin()[axis] + aabb.GetMax()[axis]);

    // Partition indices, keeping each half in sorted order. This ensures consistent node
    // ordering across different toolchains (unlike std::partition).
    auto mid =
        std::stable_partition(indices.begin() + rBegin, indices.begin() + rEnd, [&](int idx) {
          return points[idx][axis] < pivot;
        });

    int result = static_cast<int>(mid - indices.begin());

    // If the spatial partition failed to split (all points on one side due to coincident
    // coordinates), fall back to splitting at the index midpoint. This guarantees progress and
    // prevents infinite loops during tree construction.
    if (result == rBegin || result == rEnd) {
      result = rBegin + (rEnd - rBegin) / 2;
    }

    return result;
  };

  // Perform log2(N) levels of binary splitting.
  // Each level halves the stride, doubling the number of ranges:
  //   Level 0: 1 split  -> 2 ranges   (stride = N/2)
  //   Level 1: 2 splits -> 4 ranges   (stride = N/4)
  //   ...
  //   Level log2(N)-1: N/2 splits -> N ranges (stride = 1)
  for (int stride = N / 2; stride >= 1; stride /= 2) {
    for (int j = stride; j < N; j += 2 * stride) {
      boundaries[j] = splitRange(boundaries[j - stride], boundaries[j + stride]);
    }
  }

  // Output the N ranges, compacting non-empty ranges to the front.
  NdArray<int, N, 2> outRanges;
  int writeIdx = 0;
  for (int c = 0; c < N; ++c) {
    if (boundaries[c] != boundaries[c + 1]) {
      outRanges[writeIdx][0] = boundaries[c];
      outRanges[writeIdx][1] = boundaries[c + 1];
      MOCHI_ASSERT_VERBOSE(
          std::is_sorted(
              indices.begin() + outRanges[writeIdx][0], indices.begin() + outRanges[writeIdx][1]),
          "Indices were sorted at the start and they should stay sorted as we partition them.");
      ++writeIdx;
    }
  }

  // Any trailing ranges must be empty
  for (; writeIdx < N; ++writeIdx) {
    outRanges[writeIdx][0] = outRanges[writeIdx][1] = end;
  }

  return outRanges;
}

template NdArray<int, 16, 2> PartitionPow2<16>(Span<Real3 const>, Span<int>, int, int, int);

} // namespace mochi::details
