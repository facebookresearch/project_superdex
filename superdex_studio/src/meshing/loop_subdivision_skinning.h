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

#include <mochi_core/geometry/mesh_data.h>
#include <mochi_core/mochi_config.h>
#include <mochi_core/utils/error.h>

#include <optional>

namespace superdex::studio {

// Parameters of @ref GenerateLoopSubdivisionSkinMesh.
struct LoopSubdivisionParams {
  // Number of uniform subdivision levels, each quadrupling the triangle count. Must be at least 1.
  int numLevels = 1;
  // Pin boundary nodes where the boundary turns by strictly more than this angle [deg].
  //
  // The turn is the angle between the boundary edges entering and leaving the node, so a straight
  // boundary turns by 0. Must be finite and in [0, 180]. nullopt pins no boundary node.
  std::optional<mochi::real> boundaryCornerAngle = std::nullopt;
  // Keep interior edges sharp where the normals of their two triangles differ by strictly more than
  // this angle [deg].
  //
  // Must be finite and in [0, 180]. nullopt keeps no interior edge sharp. Angles are measured in
  // floating point, so a cutoff of 0 also catches edges whose triangles are coplanar only up to
  // rounding.
  std::optional<mochi::real> creaseAngle = std::nullopt;
  // Give each fan of triangles that sharp interior edges separate around a node its own copy of the
  // node, so normals computed per node are discontinuous across those edges. Requires
  // @ref creaseAngle.
  bool splitCreases = false;
  // Most host nodes any generated node may be skinned to. Must be at least 1.
  //
  // The skinning is sized for this many weights per node when checking that the generated mesh
  // fits, so a larger limit also lowers the largest mesh accepted.
  int maxWeightsPerNode = 32;
};

// @brief Generate a Loop subdivision surface of a triangle mesh, skinned to the mesh's nodes.
//
// Each level splits every triangle into four, adding a node on each edge, and then sets every node
// to a fixed weighted average of its neighbors in the previous level, with Loop's original weights.
// Boundary edges and creases are sharp. A sharp edge is subdivided as a curve, and a node with two
// sharp edges moves only along them. A node with three or more sharp edges, or a boundary corner,
// stays fixed. A node with a single crease (a dart) is smoothed like any interior node. Corners and
// creases are detected once on @p host and kept through all levels.
//
// Composing the levels' weights makes each generated node a fixed convex combination of host nodes,
// which is stored as its skinning. The generated mesh therefore deforms linearly with @p host and
// reproduces its affine motions up to rounding. Its coordinates are computed from the stored
// weights. It can be the mochi::ModelData::contactSkinMesh or mochi::ModelData::visualMesh of a
// triangle model whose mesh is @p host. Host nodes keep their indices, followed by the nodes added
// on edges and then any copies made by @ref LoopSubdivisionParams::splitCreases. Each triangle's
// children keep its winding.
//
// @param[in] host Triangle mesh (nodesPerElement == 3) with finite coordinates, distinct
//            nonzero-area triangles, consistent winding, at most two triangles per edge, and a
//            single fan of triangles around each node. Every node must belong to a triangle.
//            Open, closed and disconnected surfaces are supported.
// @param[in] params Subdivision parameters.
// @param[in,out] error Set if @p host or @p params is invalid, a generated node would be skinned to
//                more than @ref LoopSubdivisionParams::maxWeightsPerNode host nodes, or the
//                generated mesh would be larger than Mochi supports.
// @return Triangle mesh with mochi::MeshData::skinning whose indices refer to @p host nodes, or an
//         empty mesh on error.
[[nodiscard]] mochi::MeshData GenerateLoopSubdivisionSkinMesh(
    mochi::MeshDataView const& host,
    LoopSubdivisionParams const& params,
    mochi::Error& error);

} // namespace superdex::studio
