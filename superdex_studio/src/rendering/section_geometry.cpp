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

#include "rendering/section_geometry.h"

#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array_utils.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

namespace superdex::studio {

using mochi::Int3;
using mochi::Int4;
using mochi::real;
using mochi::Real3;

namespace {

constexpr int kFacesPerTet = 4;

} // namespace

std::vector<Int4> BuildTetFaceNeighbors(mochi::MeshDataView const& tets) {
  MOCHI_ASSERT_VERBOSE(tets.nodesPerElement == 4, "Not a tetrahedral mesh.");
  mochi::Span<Int4 const> const elements = mochi::Unflatten<Int4 const>(tets.connectivity);

  // Sorting the faces by their (sorted) nodes brings the two sides of each interior face together.
  struct Face {
    std::array<int, 3> nodes;
    int tet;
    int face;
  };
  std::vector<Face> faces;
  faces.reserve(kFacesPerTet * elements.size());
  for (std::size_t tet = 0; tet < elements.size(); ++tet) {
    for (int face = 0; face < kFacesPerTet; ++face) {
      Int3 const& corners = mochi::TetFaces::kIndices[face];
      std::array<int, 3> nodes = {
          elements[tet][corners[0]], elements[tet][corners[1]], elements[tet][corners[2]]};
      std::ranges::sort(nodes);
      faces.push_back({nodes, static_cast<int>(tet), face});
    }
  }
  std::ranges::sort(faces, {}, &Face::nodes);

  std::vector<Int4> neighbors(elements.size(), Int4{-1, -1, -1, -1});
  for (std::size_t first = 0; first < faces.size();) {
    std::size_t last = first + 1;
    while (last < faces.size() && faces[last].nodes == faces[first].nodes) {
      ++last;
    }
    if (last - first == 2) {
      Face const& a = faces[first];
      Face const& b = faces[first + 1];
      neighbors[a.tet][a.face] = b.tet;
      neighbors[b.tet][b.face] = a.tet;
    }
    first = last;
  }
  return neighbors;
}

SectionSplit SplitAtPlane(
    mochi::MeshDataView const& mesh,
    mochi::Span<Int4 const> tetNeighbors,
    mochi::Plane const& plane) {
  int const nodesPerElement = mesh.nodesPerElement;
  auto const numElements = static_cast<std::size_t>(mesh.GetNumElements());
  MOCHI_ASSERT_VERBOSE(
      (nodesPerElement == 3 && tetNeighbors.empty()) ||
          (nodesPerElement == 4 && tetNeighbors.size() == numElements),
      "Expected a triangle mesh, or a tetrahedral mesh with its face neighbors.");
  mochi::Span<Real3 const> const nodes = mochi::Unflatten<Real3 const>(mesh.coordinates);

  SectionSplit split;
  std::vector<bool> inFront(numElements);
  real const inverseNodes = real(1) / static_cast<real>(nodesPerElement);
  for (std::size_t element = 0; element < numElements; ++element) {
    Real3 centroid = {real(0), real(0), real(0)};
    for (int corner = 0; corner < nodesPerElement; ++corner) {
      centroid += nodes[mesh.connectivity[(element * nodesPerElement) + corner]];
    }
    bool const front = mochi::Dot(plane.normal, centroid * inverseNodes) > plane.distance;
    inFront[element] = front;
    ++(front ? split.numFrontElements : split.numSolidElements);
  }

  if (nodesPerElement == 3) {
    split.frontSurface.reserve(split.numFrontElements);
    split.solidSurface.reserve(split.numSolidElements);
    mochi::Span<Int3 const> const triangles = mochi::Unflatten<Int3 const>(mesh.connectivity);
    for (std::size_t triangle = 0; triangle < numElements; ++triangle) {
      (inFront[triangle] ? split.frontSurface : split.solidSurface).push_back(triangles[triangle]);
    }
    return split;
  }

  mochi::Span<Int4 const> const tets = mochi::Unflatten<Int4 const>(mesh.connectivity);
  for (std::size_t tet = 0; tet < numElements; ++tet) {
    Int4 const& corners = tets[tet];
    bool const front = inFront[tet];
    // Decided from the positions rather than assumed, so an inverted element still faces outward.
    Real3 const& origin = nodes[corners[0]];
    bool const inverted =
        mochi::Dot(
            nodes[corners[3]] - origin,
            mochi::Cross(nodes[corners[1]] - origin, nodes[corners[2]] - origin)) < 0;
    for (int face = 0; face < kFacesPerTet; ++face) {
      int const neighbor = tetNeighbors[tet][face];
      // Skip faces inside one half, and the front side of the cap.
      if (neighbor >= 0 && (front || !inFront[neighbor])) {
        continue;
      }
      Int3 const& local = mochi::TetFaces::kIndices[face];
      Int3 triangle = {corners[local[0]], corners[local[1]], corners[local[2]]};
      if (inverted) {
        std::swap(triangle[1], triangle[2]);
      }
      std::vector<Int3>& out = neighbor >= 0 ? split.solidCap
          : front                            ? split.frontSurface
                                             : split.solidSurface;
      out.push_back(triangle);
    }
  }
  return split;
}

} // namespace superdex::studio
