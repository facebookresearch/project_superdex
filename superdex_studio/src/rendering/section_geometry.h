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

// The geometry behind the viewport Section tool (@ref SectionTool), split out from it so it can be
// tested on its own: this unit touches no Filament, ImGui, or file I/O. Everything here works in
// one object's LOCAL space, the space its mesh is stored in.
//
// A mesh is split whole element by whole element: each tetrahedron (or triangle) goes to the side
// of the plane its centroid is on, so the cut face is made of the elements' own faces rather than
// of a planar slice through them.

#include <mochi_core/geometry/mesh_data.h>
#include <mochi_core/geometry/plane.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/span.h>

#include <vector>

namespace superdex::studio {

// For each tetrahedron of @p tets, for each face in @ref mochi::TetFaces::kIndices order, the
// tetrahedron on the other side of that face, or -1 where the face is on the mesh's boundary. A
// face shared by more than two tetrahedra is treated as boundary for all of them. Depends only on
// the connectivity, so a mesh whose nodes move can be split again without rebuilding it.
std::vector<mochi::Int4> BuildTetFaceNeighbors(mochi::MeshDataView const& tets);

// The surfaces of the two halves of a split mesh, as triangles over the split mesh's nodes, each
// facing away from its element.
struct SectionSplit {
  // The original boundary of the elements behind the plane: for a triangle mesh, those triangles.
  std::vector<mochi::Int3> solidSurface;
  // The faces between elements behind the plane and elements in front of it, facing the front.
  // Always empty for a triangle mesh.
  std::vector<mochi::Int3> solidCap;
  // The original boundary of the elements in front of the plane. It leaves out the faces it shares
  // with the solid half, which would otherwise sit exactly on top of @ref solidCap.
  std::vector<mochi::Int3> frontSurface;
  int numSolidElements = 0;
  int numFrontElements = 0;
};

// Splits a triangle or tetrahedral @p mesh along @p plane. Elements whose centroid lies on the side
// the plane's normal points to are in front of it; the rest, including those exactly on it, are
// behind it. @p tetNeighbors is @ref BuildTetFaceNeighbors of a tetrahedral mesh, and empty for a
// triangle mesh.
SectionSplit SplitAtPlane(
    mochi::MeshDataView const& mesh,
    mochi::Span<mochi::Int4 const> tetNeighbors,
    mochi::Plane const& plane);

} // namespace superdex::studio
