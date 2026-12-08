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
    mochi::Span<Real3 const> referenceNodes,
    Real3 const& grabPoint,
    real radiusFraction,
    int maxNodes) {
  MOCHI_ASSERT_VERBOSE(referenceNodes.size() == nodes.size());
  if (nodes.empty()) {
    return {};
  }
  int anchor = 0;
  real anchorDistanceSq = mochi::NormSqr(nodes[0] - grabPoint);
  for (int i = 1; i < mochi::isize(nodes); ++i) {
    real const distanceSq = mochi::NormSqr(nodes[i] - grabPoint);
    if (distanceSq < anchorDistanceSq) {
      anchor = i;
      anchorDistanceSq = distanceSq;
    }
  }
  Real3 boundsMin = referenceNodes[0];
  Real3 boundsMax = referenceNodes[0];
  std::vector<std::pair<real, int>> byDistance;
  byDistance.reserve(referenceNodes.size() - 1);
  for (int i = 0; i < mochi::isize(referenceNodes); ++i) {
    boundsMin = mochi::Min(boundsMin, referenceNodes[i]);
    boundsMax = mochi::Max(boundsMax, referenceNodes[i]);
    if (i != anchor) {
      byDistance.emplace_back(mochi::NormSqr(referenceNodes[i] - referenceNodes[anchor]), i);
    }
  }
  std::sort(byDistance.begin(), byDistance.end());
  real const radiusSq = mochi::Sqr(radiusFraction * mochi::Norm(boundsMax - boundsMin));
  // The anchor always, then the rest in order while within the radius and the cap.
  std::vector<int> cluster = {anchor};
  for (int k = 0; k < mochi::isize(byDistance) && mochi::isize(cluster) < maxNodes &&
       byDistance[k].first <= radiusSq;
       ++k) {
    cluster.push_back(byDistance[k].second);
  }
  return cluster;
}

} // namespace superdex::studio
