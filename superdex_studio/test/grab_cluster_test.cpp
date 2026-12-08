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

// Ten nodes 0.1 apart along x: the diagonal is 0.9, so a 0.25 fraction reaches 0.225.
std::vector<Real3> StraightStripNodes() {
  std::vector<Real3> nodes;
  nodes.reserve(10);
  for (int i = 0; i < 10; ++i) {
    nodes.emplace_back(0.1f * static_cast<real>(i), 0.0f, 0.0f);
  }
  return nodes;
}

TEST(GrabClusterTest, AGrabClusterIsTheNearestNodeThenItsNeighborsWithinTheRadius) {
  std::vector<Real3> const nodes = StraightStripNodes();
  auto const span = mochi::MakeConstSpan(nodes);

  EXPECT_EQ(
      SelectGrabCluster(span, span, {0.02f, 0.0f, 0.0f}, 0.25f, 10), (std::vector<int>{0, 1, 2}));
}

TEST(GrabClusterTest, AGrabClusterMeasuresItsRadiusInTheReferenceNodes) {
  // The strip folded in half: nodes 5-9 lie 0.01 above nodes 4-0, so node 9 rests on node 0.
  std::vector<Real3> const reference = StraightStripNodes();
  std::vector<Real3> folded = reference;
  for (int i = 5; i < 10; ++i) {
    folded[i] = {0.9f - 0.1f * static_cast<real>(i), 0.01f, 0.0f};
  }

  EXPECT_EQ(
      SelectGrabCluster(
          mochi::MakeConstSpan(folded),
          mochi::MakeConstSpan(reference),
          {0.0f, 0.011f, 0.0f},
          0.25f,
          10),
      (std::vector<int>{9, 8, 7}));
}

TEST(GrabClusterTest, AGrabClusterKeepsTheAnchorWhenCappedOrTheRadiusIsTooSmall) {
  std::vector<Real3> const nodes = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {3.0f, 0.0f, 0.0f}};
  auto const span = mochi::MakeConstSpan(nodes);

  EXPECT_EQ(SelectGrabCluster(span, span, {2.9f, 0.0f, 0.0f}, 0.0f, 10), (std::vector<int>{2}));
  EXPECT_EQ(SelectGrabCluster(span, span, {1.1f, 0.0f, 0.0f}, 1.0f, 2), (std::vector<int>{1, 0}));
  EXPECT_TRUE(SelectGrabCluster({}, {}, {0.0f, 0.0f, 0.0f}, 1.0f, 10).empty());
}

} // namespace
