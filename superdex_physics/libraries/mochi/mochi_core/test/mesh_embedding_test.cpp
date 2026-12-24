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

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/mesh_embedding.h>

#include <array>
#include <cstddef>
#include <initializer_list>

using namespace mochi;

// The updates unroll up to 12 weights per node, and treat the last node of a range apart.
TEST(LinearMeshEmbedding, EmbedsNodesWithAnyNumberOfWeights) {
  std::array const src{Real3{1_r, -2_r, 3_r}, Real3{-4_r, 5_r, 6_r}, Real3{7_r, 8_r, -9_r}};

  for (int numNodes : {1, 2, 5}) {
    for (int weightsPerNode = 1; weightsPerNode <= 14; ++weightsPerNode) {
      DynamicArray<int> indices;
      DynamicArray<real> weights;
      DynamicArray<Real3> offsets(numNodes);
      DynamicArray<Real3> expected;
      real expectedMaxNorm = 0_r;

      for (int node = 0; node < numNodes; ++node) {
        // The last of two nodes has the largest weights, and the fourth of five.
        int const firstWeight = 1 + (3 * node) % 5;
        Real3 sum{};
        for (int influence = 0; influence < weightsPerNode; ++influence) {
          indices.push_back((node + influence) % isize(src));
          weights.push_back(0.125_r * static_cast<real>(firstWeight + influence));
          sum += weights.back() * src[indices.back()];
        }
        offsets[node] = Real3{0.5_r, 1_r, -1.5_r} * static_cast<real>(node + 1);
        expected.push_back(sum);
        expectedMaxNorm = Max(expectedMaxNorm, Norm(sum));
      }
      LinearMeshEmbedding const embedding{static_cast<size_t>(weightsPerNode), indices, weights};

      // A four-lane store at the last node would overwrite the guard's first component.
      Real3 const guard{0.1_r, 0.2_r, 0.3_r};
      DynamicArray<Real3> dst(numNodes + 1, guard);
      DynamicArray<Real3> dstWithOffsets(numNodes + 1, guard);
      embedding.Update(MakeConstSpan(src), MakeSpan(dst).subspan(0, numNodes));
      embedding.UpdateWithOffsets(
          MakeConstSpan(src),
          MakeConstSpan(offsets),
          MakeSpan(dstWithOffsets).subspan(0, numNodes));

      for (int node = 0; node < numNodes; ++node) {
        EXPECT_NEAR_EQ(expected[node], dst[node]);
        EXPECT_NEAR_EQ(offsets[node] + expected[node], dstWithOffsets[node]);
      }
      EXPECT_EQ(guard, dst.back());
      EXPECT_EQ(guard, dstWithOffsets.back());
      EXPECT_NEAR_EQ(expectedMaxNorm, embedding.ComputeMaxNorm(MakeConstSpan(src)));
    }
  }
}
