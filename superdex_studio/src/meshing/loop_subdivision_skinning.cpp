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

#include "meshing/loop_subdivision_skinning.h"

#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/nd_array_utils.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>

namespace superdex::studio {

using namespace mochi;

namespace {

// Half-edge h = 3 * t + i runs from corner i of triangle t to its next corner, so it shares its
// index with the corner it starts at.
int Next(int h) {
  return h - h % 3 + (h + 1) % 3;
}
int Prev(int h) {
  return h - h % 3 + (h + 2) % 3;
}

// The undirected edges of a triangle mesh, sorted by their node pairs.
struct EdgeTable {
  DynamicArray<Int2> nodes; // per edge: its lower and higher node
  DynamicArray<Int2> halfEdges; // per edge: its half-edges, the second -1 on a boundary
  DynamicArray<int> edgeOf; // per half-edge: its edge

  [[nodiscard]] int GetNumEdges() const {
    return isize(nodes);
  }
  [[nodiscard]] bool IsBoundary(int edge) const {
    return halfEdges[edge][1] < 0;
  }
  // The half-edge running the other way along @p halfEdge's edge, or -1 on a boundary.
  [[nodiscard]] int Opposite(int halfEdge) const {
    Int2 const& pair = halfEdges[edgeOf[halfEdge]];
    return pair[0] == halfEdge ? pair[1] : pair[0];
  }
  // The edge joining nodes @p a and @p b, or -1 if there is none.
  [[nodiscard]] int Find(int a, int b) const {
    Int2 const key{Min(a, b), Max(a, b)};
    auto const it = std::ranges::lower_bound(nodes, key, Int2Less{});
    return it != nodes.end() && *it == key ? static_cast<int>(it - nodes.begin()) : -1;
  }
};

// Builds the edges of the distinct triangles in @p connectivity. Each edge can have at most two
// triangles, traversing it in opposite directions.
EdgeTable BuildEdgeTable(Span<int const> connectivity, Error& error) {
  struct KeyedHalfEdge {
    int64_t key;
    int halfEdge;
  };
  int const numHalfEdges = isize(connectivity);
  DynamicArray<KeyedHalfEdge> keyed;
  keyed.resize_noinit(numHalfEdges);
  for (int h = 0; h < numHalfEdges; ++h) {
    int const a = connectivity[h];
    int const b = connectivity[Next(h)];
    keyed[h] = {(static_cast<int64_t>(Min(a, b)) << 32) | Max(a, b), h};
  }
  std::ranges::sort(keyed, [](KeyedHalfEdge const& x, KeyedHalfEdge const& y) {
    return x.key < y.key || (x.key == y.key && x.halfEdge < y.halfEdge);
  });

  EdgeTable edges;
  edges.edgeOf.resize_noinit(numHalfEdges);
  for (int i = 0; i < numHalfEdges;) {
    int j = i + 1;
    while (j < numHalfEdges && keyed[j].key == keyed[i].key) {
      ++j;
    }
    int const h0 = keyed[i].halfEdge;
    int const h1 = j - i == 2 ? keyed[i + 1].halfEdge : -1;
    int const a = connectivity[h0];
    int const b = connectivity[Next(h0)];
    if (j - i > 2) {
      MOCHI_ERROR_SET(error, "Loop subdivision requires at most two triangles per edge.");
      return {};
    }
    if (h1 >= 0 && connectivity[h1] == a) {
      MOCHI_ERROR_SET(error, "Loop subdivision requires consistently wound triangles.");
      return {};
    }
    if (h1 >= 0 && connectivity[Prev(h0)] == connectivity[Prev(h1)]) {
      MOCHI_ERROR_SET(error, "Loop subdivision requires a mesh without duplicate triangles.");
      return {};
    }
    int const edge = edges.GetNumEdges();
    edges.nodes.push_back(Int2{Min(a, b), Max(a, b)});
    edges.halfEdges.push_back(Int2{h0, h1});
    edges.edgeOf[h0] = edge;
    if (h1 >= 0) {
      edges.edgeOf[h1] = edge;
    }
    i = j;
  }
  return edges;
}

// Groups the triangle corners at each node into fans: corners joined across the interior edges
// for which @p joins is true. Returns the group of each corner, identified by one of its corners.
template <typename Joins>
DynamicArray<int> GroupCornersIntoFans(EdgeTable const& edges, int numCorners, Joins const& joins) {
  DynamicArray<int> fan(numCorners, 0);
  std::iota(fan.begin(), fan.end(), 0);
  auto const findRoot = [&](int corner) {
    while (fan[corner] != corner) {
      fan[corner] = fan[fan[corner]];
      corner = fan[corner];
    }
    return corner;
  };
  auto const unite = [&](int x, int y) {
    int const rootX = findRoot(x);
    int const rootY = findRoot(y);
    fan[Max(rootX, rootY)] = Min(rootX, rootY);
  };
  for (int edge = 0; edge < edges.GetNumEdges(); ++edge) {
    if (edges.IsBoundary(edge) || !joins(edge)) {
      continue;
    }
    // The corners at either end of the edge are at the same node in both its triangles.
    Int2 const& halfEdges = edges.halfEdges[edge];
    unite(halfEdges[0], Next(halfEdges[1]));
    unite(Next(halfEdges[0]), halfEdges[1]);
  }
  for (int corner = 0; corner < numCorners; ++corner) {
    fan[corner] = findRoot(corner);
  }
  return fan;
}

// Checks that the triangles around each node form a single fan, as Loop's node rules assume.
void ValidateNodeFans(
    Span<int const> connectivity,
    int numNodes,
    EdgeTable const& edges,
    Error& error) {
  DynamicArray<int> const fan =
      GroupCornersIntoFans(edges, isize(connectivity), [](int /*edge*/) { return true; });
  DynamicArray<int> fanOfNode(numNodes, -1);
  for (int corner = 0; corner < isize(connectivity); ++corner) {
    int& nodeFan = fanOfNode[connectivity[corner]];
    MOCHI_ERROR_IF(
        nodeFan >= 0 && nodeFan != fan[corner],
        error,
        "Loop subdivision requires the triangles around each node to form a single fan.");
    nodeFan = fan[corner];
  }
  MOCHI_ERROR_IF(
      Contains(fanOfNode, -1),
      error,
      "Loop subdivision requires every node to belong to a triangle.");
}

// The angle between @p u and @p v [deg], accurate even when they are nearly parallel.
double AngleDegrees(Double3 const& u, Double3 const& v) {
  return std::atan2(Norm(Cross(u, v)), Dot(u, v)) * (180.0 / std::numbers::pi);
}

// Loop's weight for each neighbor of a smooth node with @p valence neighbors.
double LoopBeta(int valence) {
  double const n = valence;
  double const c = 3.0 / 8.0 + 0.25 * std::cos(2.0 * std::numbers::pi / n);
  return (5.0 / 8.0 - c * c) / n;
}

// Rows of a sparse matrix whose columns are host nodes, sorted by host node within each row.
struct SparseRows {
  DynamicArray<int> offsets; // row i is [offsets[i], offsets[i + 1])
  DynamicArray<int> indices;
  DynamicArray<double> weights;

  [[nodiscard]] int GetNumRows() const {
    return isize(offsets) - 1;
  }
  [[nodiscard]] int RowSize(int row) const {
    return offsets[row + 1] - offsets[row];
  }
};

struct WeightedIndex {
  int index;
  double weight;
};

// Appends to @p out the sum of the rows of @p rows that @p stencil weights. Returns its size.
int AppendCombinedRow(
    SparseRows const& rows,
    Span<WeightedIndex const> stencil,
    DynamicArray<WeightedIndex>& scratch,
    SparseRows& out) {
  scratch.clear();
  for (WeightedIndex const& term : stencil) {
    for (int k = rows.offsets[term.index]; k < rows.offsets[term.index + 1]; ++k) {
      scratch.push_back({rows.indices[k], term.weight * rows.weights[k]});
    }
  }
  std::ranges::sort(scratch, {}, &WeightedIndex::index);
  int const rowStart = isize(out.indices);
  for (WeightedIndex const& entry : scratch) {
    if (isize(out.indices) > rowStart && out.indices.back() == entry.index) {
      out.weights.back() += entry.weight;
    } else {
      out.indices.push_back(entry.index);
      out.weights.push_back(entry.weight);
    }
  }
  out.offsets.push_back(isize(out.indices));
  return isize(out.indices) - rowStart;
}

// The state of the subdivision after some number of levels.
struct Level {
  DynamicArray<int> connectivity;
  EdgeTable edges;
  DynamicArray<bool> isCrease; // per edge
  SparseRows rows; // per node, in host nodes
};

// Subdivides @p level once. Fails if a row would exceed @p maxWeightsPerNode entries.
Level Subdivide(
    Level const& level,
    Span<bool const> isPinned,
    int maxWeightsPerNode,
    Error& error) {
  int const numNodes = level.rows.GetNumRows();
  int const numEdges = level.edges.GetNumEdges();
  EdgeTable const& edges = level.edges;
  auto const isSharp = [&](int edge) { return edges.IsBoundary(edge) || level.isCrease[edge]; };

  DynamicArray<int> neighborOffsets(numNodes + 1, 0);
  DynamicArray<int> numSharpEdges(numNodes, 0);
  DynamicArray<Int2> sharpNeighbors(numNodes, Int2{-1, -1});
  for (int edge = 0; edge < numEdges; ++edge) {
    Int2 const& ab = edges.nodes[edge];
    ++neighborOffsets[ab[0] + 1];
    ++neighborOffsets[ab[1] + 1];
    if (isSharp(edge)) {
      for (int side = 0; side < 2; ++side) {
        int const node = ab[side];
        if (numSharpEdges[node] < 2) {
          sharpNeighbors[node][numSharpEdges[node]] = ab[1 - side];
        }
        ++numSharpEdges[node];
      }
    }
  }
  std::partial_sum(neighborOffsets.begin(), neighborOffsets.end(), neighborOffsets.begin());
  DynamicArray<int> neighbors;
  neighbors.resize_noinit(neighborOffsets[numNodes]);
  DynamicArray<int> cursor(neighborOffsets.begin(), neighborOffsets.end() - 1);
  for (Int2 const& ab : edges.nodes) {
    neighbors[cursor[ab[0]]++] = ab[1];
    neighbors[cursor[ab[1]]++] = ab[0];
  }

  Level next;
  next.rows.offsets.reserve(numNodes + numEdges + 1);
  next.rows.offsets.push_back(0);
  DynamicArray<WeightedIndex> stencil;
  DynamicArray<WeightedIndex> scratch;
  auto const appendRow = [&]() {
    int const size = AppendCombinedRow(level.rows, MakeConstSpan(stencil), scratch, next.rows);
    MOCHI_ERROR_IF(
        size > maxWeightsPerNode,
        error,
        "Loop subdivision would skin a node to more host nodes than the maximum allowed.");
  };

  // Existing nodes are repositioned by the node rules.
  for (int node = 0; node < numNodes; ++node) {
    stencil.clear();
    bool const pinned = node < isize(isPinned) && isPinned[node];
    if (pinned || numSharpEdges[node] >= 3) {
      stencil.push_back({node, 1.0});
    } else if (numSharpEdges[node] == 2) {
      stencil.push_back({node, 3.0 / 4.0});
      stencil.push_back({sharpNeighbors[node][0], 1.0 / 8.0});
      stencil.push_back({sharpNeighbors[node][1], 1.0 / 8.0});
    } else {
      int const valence = neighborOffsets[node + 1] - neighborOffsets[node];
      double const beta = LoopBeta(valence);
      stencil.push_back({node, 1.0 - valence * beta});
      for (int k = neighborOffsets[node]; k < neighborOffsets[node + 1]; ++k) {
        stencil.push_back({neighbors[k], beta});
      }
    }
    appendRow();
    MOCHI_ERROR_RETURN(error, {});
  }

  // A node is added on each edge by the edge rules.
  for (int edge = 0; edge < numEdges; ++edge) {
    Int2 const& ab = edges.nodes[edge];
    stencil.clear();
    if (isSharp(edge)) {
      stencil.push_back({ab[0], 0.5});
      stencil.push_back({ab[1], 0.5});
    } else {
      Int2 const& halfEdges = edges.halfEdges[edge];
      stencil.push_back({ab[0], 3.0 / 8.0});
      stencil.push_back({ab[1], 3.0 / 8.0});
      stencil.push_back({level.connectivity[Prev(halfEdges[0])], 1.0 / 8.0});
      stencil.push_back({level.connectivity[Prev(halfEdges[1])], 1.0 / 8.0});
    }
    appendRow();
    MOCHI_ERROR_RETURN(error, {});
  }

  // Each triangle is replaced by its corner triangles and its middle triangle, all wound as it is.
  int const numTriangles = isize(level.connectivity) / 3;
  next.connectivity.resize_noinit(12 * numTriangles);
  for (int t = 0; t < numTriangles; ++t) {
    int const a = level.connectivity[3 * t];
    int const b = level.connectivity[3 * t + 1];
    int const c = level.connectivity[3 * t + 2];
    int const abNode = numNodes + edges.edgeOf[3 * t];
    int const bcNode = numNodes + edges.edgeOf[3 * t + 1];
    int const caNode = numNodes + edges.edgeOf[3 * t + 2];
    std::array<int, 12> const children = {
        a, abNode, caNode, abNode, b, bcNode, caNode, bcNode, c, abNode, bcNode, caNode};
    std::ranges::copy(children, next.connectivity.begin() + 12 * t);
  }

  next.edges = BuildEdgeTable(MakeConstSpan(next.connectivity), ErrorAssert{});
  // Each half of a crease is a crease.
  next.isCrease = DynamicArray<bool>(next.edges.GetNumEdges(), false);
  for (int edge = 0; edge < numEdges; ++edge) {
    if (level.isCrease[edge]) {
      Int2 const& ab = edges.nodes[edge];
      for (int const end : ab) {
        int const half = next.edges.Find(end, numNodes + edge);
        MOCHI_ASSERT_VERBOSE(half >= 0);
        next.isCrease[half] = true;
      }
    }
  }
  return next;
}

// Gives each fan of triangles around a node that creases separate from its others its own copy of
// the node, in @p level's connectivity. Returns the node each copy was made of, in order.
DynamicArray<int> SplitCreases(Level& level) {
  int const numCorners = isize(level.connectivity);
  int const numNodes = level.rows.GetNumRows();
  DynamicArray<int> const fan = GroupCornersIntoFans(
      level.edges, numCorners, [&](int edge) { return !level.isCrease[edge]; });

  DynamicArray<int> nodeOfRoot(numCorners, -1);
  DynamicArray<bool> isNodeTaken(numNodes, false);
  DynamicArray<int> copiedNodes;
  for (int corner = 0; corner < numCorners; ++corner) {
    int const root = fan[corner];
    if (nodeOfRoot[root] < 0) {
      int const node = level.connectivity[corner];
      if (isNodeTaken[node]) {
        nodeOfRoot[root] = numNodes + isize(copiedNodes);
        copiedNodes.push_back(node);
      } else {
        nodeOfRoot[root] = node;
        isNodeTaken[node] = true;
      }
    }
    level.connectivity[corner] = nodeOfRoot[root];
  }
  return copiedNodes;
}

void ValidateHost(MeshDataView const& host, Error& error) {
  MOCHI_ERROR_IF(
      host.nodesPerElement != 3, error, "Loop subdivision requires a triangle mesh to subdivide.");
  MOCHI_ERROR_IF(
      host.coordinates.size() > INT_MAX || host.connectivity.size() > INT_MAX,
      error,
      "Loop subdivision host mesh is larger than what Mochi currently supports.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      isize(host.coordinates) % kMeshDataSpaceDim != 0,
      error,
      "Mesh coordinates array must be a multiple of 3 (the spatial dimension).");
  MOCHI_ERROR_IF(
      host.connectivity.empty() || isize(host.connectivity) % 3 != 0,
      error,
      "Loop subdivision requires at least one triangle, with three indices each.");
  MOCHI_ERROR_IF(
      !IsFinite(host.coordinates), error, "Mesh coordinates array contains non-finite values.");
  MOCHI_ERROR_RETURN(error);
  auto const [minIndex, maxIndex] = MinMax(host.connectivity);
  MOCHI_ERROR_IF(
      minIndex < 0 || maxIndex >= host.GetNumNodes(),
      error,
      "Mesh connectivity array contains one or more indices that are out-of-bounds.");
  MOCHI_ERROR_RETURN(error);
  for (int t = 0; t < host.GetNumElements(); ++t) {
    int const a = host.connectivity[3 * t];
    int const b = host.connectivity[3 * t + 1];
    int const c = host.connectivity[3 * t + 2];
    if (a == b || b == c || c == a) {
      MOCHI_ERROR_SET(error, "Loop subdivision requires three distinct nodes per triangle.");
      return;
    }
  }
}

void ValidateParams(LoopSubdivisionParams const& params, Error& error) {
  auto const isValidAngle = [](std::optional<real> const& angle) {
    return !angle.has_value() || (IsFinite(*angle) && *angle >= 0_r && *angle <= 180_r);
  };
  MOCHI_ERROR_IF(params.numLevels < 1, error, "Loop subdivision requires at least one level.");
  MOCHI_ERROR_IF_NOT(
      isValidAngle(params.boundaryCornerAngle),
      error,
      "Boundary corner angle must be finite and in [0, 180] degrees.");
  MOCHI_ERROR_IF_NOT(
      isValidAngle(params.creaseAngle),
      error,
      "Crease angle must be finite and in [0, 180] degrees.");
  MOCHI_ERROR_IF(
      params.splitCreases && !params.creaseAngle.has_value(),
      error,
      "Splitting creases requires a crease angle.");
  MOCHI_ERROR_IF(
      params.maxWeightsPerNode < 1,
      error,
      "Loop subdivision requires at least one weight per node.");
}

} // namespace

MeshData GenerateLoopSubdivisionSkinMesh(
    MeshDataView const& host,
    LoopSubdivisionParams const& params,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  ValidateHost(host, error);
  ValidateParams(params, error);
  MOCHI_ERROR_RETURN(error, {});
  int const numHostNodes = host.GetNumNodes();
  int const numHostTriangles = host.GetNumElements();

  Level level;
  level.connectivity.assign(host.connectivity.begin(), host.connectivity.end());
  level.edges = BuildEdgeTable(host.connectivity, error);
  MOCHI_ERROR_RETURN(error, {});
  ValidateNodeFans(host.connectivity, numHostNodes, level.edges, error);
  MOCHI_ERROR_RETURN(error, {});

  // Each level adds a node per edge, splits each edge in two, and adds three edges inside each
  // triangle as it becomes four.
  {
    int64_t numNodes = numHostNodes;
    int64_t numEdges = level.edges.GetNumEdges();
    int64_t numTriangles = numHostTriangles;
    for (int i = 0; i < params.numLevels; ++i) {
      numNodes += numEdges;
      numEdges = 2 * numEdges + 3 * numTriangles;
      numTriangles *= 4;
      MOCHI_ERROR_IF(
          numTriangles > INT_MAX / 3 || numNodes * params.maxWeightsPerNode > INT_MAX,
          error,
          "Loop subdivision would generate a mesh larger than what Mochi currently supports. "
          "Reduce the number of levels or the maximum weights per node.");
      MOCHI_ERROR_RETURN(error, {});
    }
  }

  auto const hostNodes = Unflatten<Real3 const>(host.coordinates);
  auto const hostNode = [&](int node) { return StaticCast<Double3>(hostNodes[node]); };
  DynamicArray<Double3> normals;
  normals.resize_noinit(numHostTriangles);
  for (int t = 0; t < numHostTriangles; ++t) {
    Double3 const a = hostNode(host.connectivity[3 * t]);
    normals[t] = Cross(
        hostNode(host.connectivity[3 * t + 1]) - a, hostNode(host.connectivity[3 * t + 2]) - a);
    if (NormSqr(normals[t]) == 0.0) {
      MOCHI_ERROR_SET(error, "Loop subdivision requires triangles of nonzero area.");
      return {};
    }
  }

  DynamicArray<bool> isPinned(numHostNodes, false);
  level.isCrease = DynamicArray<bool>(level.edges.GetNumEdges(), false);
  for (int edge = 0; edge < level.edges.GetNumEdges(); ++edge) {
    Int2 const& halfEdges = level.edges.halfEdges[edge];
    if (level.edges.IsBoundary(edge)) {
      // The boundary runs along the triangle's winding, so it turns at the end of this edge by the
      // angle between this edge and the next boundary edge from there.
      if (params.boundaryCornerAngle.has_value()) {
        int const from = host.connectivity[halfEdges[0]];
        int const node = host.connectivity[Next(halfEdges[0])];
        int h = Next(halfEdges[0]);
        while (level.edges.Opposite(h) >= 0) {
          h = Next(level.edges.Opposite(h));
        }
        int const to = host.connectivity[Next(h)];
        double const turn =
            AngleDegrees(hostNode(node) - hostNode(from), hostNode(to) - hostNode(node));
        isPinned[node] = turn > *params.boundaryCornerAngle;
      }
    } else if (params.creaseAngle.has_value()) {
      double const angle = AngleDegrees(normals[halfEdges[0] / 3], normals[halfEdges[1] / 3]);
      level.isCrease[edge] = angle > *params.creaseAngle;
    }
  }

  level.rows.offsets.resize_noinit(numHostNodes + 1);
  std::iota(level.rows.offsets.begin(), level.rows.offsets.end(), 0);
  level.rows.indices.resize_noinit(numHostNodes);
  std::iota(level.rows.indices.begin(), level.rows.indices.end(), 0);
  level.rows.weights = DynamicArray<double>(numHostNodes, 1.0);
  for (int i = 0; i < params.numLevels; ++i) {
    level = Subdivide(level, MakeConstSpan(isPinned), params.maxWeightsPerNode, error);
    MOCHI_ERROR_RETURN(error, {});
  }

  DynamicArray<int> const copiedNodes =
      params.splitCreases ? SplitCreases(level) : DynamicArray<int>{};
  int const numSubdividedNodes = level.rows.GetNumRows();
  int64_t const numNodes = numSubdividedNodes + isize(copiedNodes);
  int weightsPerNode = 0;
  for (int node = 0; node < numSubdividedNodes; ++node) {
    weightsPerNode = Max(weightsPerNode, level.rows.RowSize(node));
  }
  MOCHI_ERROR_IF(
      numNodes * Max(weightsPerNode, kMeshDataSpaceDim) > INT_MAX,
      error,
      "Loop subdivision would generate a mesh larger than what Mochi currently supports. "
      "Reduce the number of levels.");
  MOCHI_ERROR_RETURN(error, {});

  MeshData mesh;
  mesh.nodesPerElement = 3;
  mesh.connectivity = std::move(level.connectivity);
  mesh.coordinates.resize_noinit(kMeshDataSpaceDim * numNodes);
  SkinningData& skinning = mesh.skinning.emplace();
  skinning.weightsPerNode = weightsPerNode;
  skinning.indices.resize_noinit(numNodes * weightsPerNode);
  skinning.weights = DynamicArray<real>(numNodes * weightsPerNode, 0_r);
  auto const coordinates = Unflatten<Real3>(MakeSpan(mesh.coordinates));
  for (int node = 0; node < numNodes; ++node) {
    int const row = node < numSubdividedNodes ? node : copiedNodes[node - numSubdividedNodes];
    int const first = level.rows.offsets[row];
    int const rowSize = level.rows.RowSize(row);
    int const offset = node * weightsPerNode;
    Double3 position{};
    for (int k = 0; k < rowSize; ++k) {
      int const index = level.rows.indices[first + k];
      real const weight = static_cast<real>(level.rows.weights[first + k]);
      skinning.indices[offset + k] = index;
      skinning.weights[offset + k] = weight;
      position += static_cast<double>(weight) * hostNode(index);
    }
    std::fill(
        skinning.indices.begin() + offset + rowSize,
        skinning.indices.begin() + offset + weightsPerNode,
        level.rows.indices[first + rowSize - 1]);
    coordinates[node] = StaticCast<Real3>(position);
  }
  return mesh;
}

} // namespace superdex::studio
