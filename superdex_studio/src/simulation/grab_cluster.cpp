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

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/math_utils.h>

#include <algorithm>
#include <utility>

namespace superdex::studio {

using mochi::real;
using mochi::Real3;

std::vector<int> SelectGrabCluster(
    mochi::Span<Real3 const> nodes,
    Real3 const& grabPoint,
    real radiusFraction,
    int maxNodes) {
  if (nodes.empty()) {
    return {};
  }
  Real3 boundsMin = nodes[0];
  Real3 boundsMax = nodes[0];
  std::vector<std::pair<real, int>> byDistance;
  byDistance.reserve(nodes.size());
  for (int i = 0; i < mochi::isize(nodes); ++i) {
    boundsMin = mochi::Min(boundsMin, nodes[i]);
    boundsMax = mochi::Max(boundsMax, nodes[i]);
    byDistance.emplace_back(mochi::NormSqr(nodes[i] - grabPoint), i);
  }
  std::sort(byDistance.begin(), byDistance.end());
  real const radiusSq = mochi::Sqr(radiusFraction * mochi::Norm(boundsMax - boundsMin));
  // The nearest node always, then the rest in order while within the radius and the cap.
  std::vector<int> cluster = {byDistance[0].second};
  for (int k = 1; k < mochi::isize(byDistance) && mochi::isize(cluster) < maxNodes &&
       byDistance[k].first <= radiusSq;
       ++k) {
    cluster.push_back(byDistance[k].second);
  }
  return cluster;
}

} // namespace superdex::studio
