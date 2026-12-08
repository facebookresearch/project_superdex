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

// The pure geometry of grabbing deformable actors by their nodes. No renderer, so it runs anywhere.

#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/span.h>

#include <vector>

namespace superdex::studio {

// The nodes a grab at @p grabPoint springs: the node of @p nodes nearest @p grabPoint (the anchor,
// first), then, nearest the anchor first, every node whose @p referenceNodes position is within
// @p radiusFraction of their bounding-box diagonal from the anchor's, at most @p maxNodes in all.
// @p referenceNodes holds the same nodes as @p nodes, in the same order. Empty when there are no
// nodes.
std::vector<int> SelectGrabCluster(
    mochi::Span<mochi::Real3 const> nodes,
    mochi::Span<mochi::Real3 const> referenceNodes,
    mochi::Real3 const& grabPoint,
    mochi::real radiusFraction,
    int maxNodes);

} // namespace superdex::studio
