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

#include "simulation/grab_cluster.h"

#include <gtest/gtest.h>

#include <vector>

using namespace superdex::studio;
using mochi::real;
using mochi::Real3;

namespace {

TEST(GrabClusterTest, AGrabClusterIsTheNearestNodeThenItsNeighborsWithinTheRadius) {
  // Ten nodes 0.1 apart: the diagonal is 0.9, so a 0.25 fraction reaches 0.225 from the grab.
  std::vector<Real3> nodes;
  nodes.reserve(10);
  for (int i = 0; i < 10; ++i) {
    nodes.emplace_back(0.1f * static_cast<real>(i), 0.0f, 0.0f);
  }

  std::vector<int> const cluster =
      SelectGrabCluster(mochi::MakeConstSpan(nodes), {0.41f, 0.0f, 0.0f}, 0.25f, 10);

  EXPECT_EQ(cluster, (std::vector<int>{4, 5, 3, 6, 2}));
}

TEST(GrabClusterTest, AGrabClusterKeepsTheAnchorWhenCappedOrTheRadiusIsTooSmall) {
  std::vector<Real3> const nodes = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}};

  EXPECT_EQ(
      SelectGrabCluster(mochi::MakeConstSpan(nodes), {1.9f, 0.0f, 0.0f}, 0.0f, 10),
      (std::vector<int>{2}));
  EXPECT_EQ(
      SelectGrabCluster(mochi::MakeConstSpan(nodes), {1.1f, 0.0f, 0.0f}, 1.0f, 2),
      (std::vector<int>{1, 2}));
  EXPECT_TRUE(SelectGrabCluster({}, {0.0f, 0.0f, 0.0f}, 1.0f, 10).empty());
}

} // namespace
