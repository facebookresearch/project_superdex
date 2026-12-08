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

// Exact geometry for the reset depenetration's exact checks (bodyExact, selfExact): triangle-box
// separating axes, triangle-triangle, point in closed mesh, Mochi plane shapes. Double precision
// throughout.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <picojson/picojson.h>

namespace superdex::lab::depen_geometry {

using V3 = std::array<double, 3>;

inline V3 Sub(V3 const& a, V3 const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline V3 Add(V3 const& a, V3 const& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
inline V3 Scale(V3 const& a, double s) {
  return {a[0] * s, a[1] * s, a[2] * s};
}
inline double Dot(V3 const& a, V3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline V3 Cross(V3 const& a, V3 const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

/* Whether triangle (a, b, c) intersects the axis-aligned box centred at `center` with half
   extents `half` (all positive): the separating-axis test on 13 axes (the 3 box normals, the
   triangle normal, the 9 edge cross products). Touching counts as intersecting. */
inline bool TriBoxOverlap(V3 const& center, V3 const& half, V3 const& a, V3 const& b, V3 const& c) {
  V3 const v0 = Sub(a, center);
  V3 const v1 = Sub(b, center);
  V3 const v2 = Sub(c, center);
  V3 const e[3] = {Sub(v1, v0), Sub(v2, v1), Sub(v0, v2)};
  V3 const v[3] = {v0, v1, v2};
  auto const separated = [&](V3 const& axis) {
    double const len = Dot(axis, axis);
    if (len < 1e-30) {
      return false; // degenerate axis: no information
    }
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (V3 const& p : v) {
      double const d = Dot(p, axis);
      lo = std::min(lo, d);
      hi = std::max(hi, d);
    }
    double const r =
        half[0] * std::abs(axis[0]) + half[1] * std::abs(axis[1]) + half[2] * std::abs(axis[2]);
    return lo > r || hi < -r;
  };
  // 9 edge x box-axis cross products.
  V3 const boxAxes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (V3 const& edge : e) {
    for (V3 const& axis : boxAxes) {
      if (separated(Cross(edge, axis))) {
        return false;
      }
    }
  }
  // 3 box normals.
  for (V3 const& axis : boxAxes) {
    if (separated(axis)) {
      return false;
    }
  }
  // Triangle normal.
  return !separated(Cross(e[0], e[1]));
}

/* The largest shrink s in [s0, sMax] (per side, from the box with half extents `half`) at which the
   triangle still intersects the shrunk box, by bisection to `tolerance`; -1 if it misses at s0. */
inline double BoxDepth(
    V3 const& center,
    V3 const& half,
    V3 const& a,
    V3 const& b,
    V3 const& c,
    double s0,
    double tolerance = 1e-5) {
  auto const hits = [&](double s) {
    V3 const h{half[0] - s, half[1] - s, half[2] - s};
    if (h[0] <= 0 || h[1] <= 0 || h[2] <= 0) {
      return false;
    }
    return TriBoxOverlap(center, h, a, b, c);
  };
  if (!hits(s0)) {
    return -1.0;
  }
  double lo = s0;
  double hi = std::min({half[0], half[1], half[2]});
  if (hits(hi)) {
    return hi;
  }
  while (hi - lo > tolerance) {
    double const mid = 0.5 * (lo + hi);
    (hits(mid) ? lo : hi) = mid;
  }
  return lo;
}

/* Signed volume orientation helper for the triangle-triangle test. */
inline double Orient(V3 const& a, V3 const& b, V3 const& c, V3 const& d) {
  return Dot(Sub(d, a), Cross(Sub(b, a), Sub(c, a)));
}

/* Whether segment (p, q) crosses triangle (a, b, c) (inclusive). */
inline bool SegmentTriangle(V3 const& p, V3 const& q, V3 const& a, V3 const& b, V3 const& c) {
  V3 const d = Sub(q, p);
  V3 const e1 = Sub(b, a);
  V3 const e2 = Sub(c, a);
  V3 const h = Cross(d, e2);
  double const det = Dot(e1, h);
  if (std::abs(det) < 1e-20) {
    return false;
  }
  double const inv = 1.0 / det;
  V3 const s = Sub(p, a);
  double const u = inv * Dot(s, h);
  if (u < 0.0 || u > 1.0) {
    return false;
  }
  V3 const qq = Cross(s, e1);
  double const w = inv * Dot(d, qq);
  if (w < 0.0 || u + w > 1.0) {
    return false;
  }
  double const t = inv * Dot(e2, qq);
  return t >= 0.0 && t <= 1.0;
}

/* Whether triangles (a0, a1, a2) and (b0, b1, b2) intersect: an edge of either crosses the other
   (exact for non-coplanar triangles; coplanar overlaps are not reported). */
inline bool TriTriIntersect(
    V3 const& a0,
    V3 const& a1,
    V3 const& a2,
    V3 const& b0,
    V3 const& b1,
    V3 const& b2) {
  double const da0 = Orient(b0, b1, b2, a0);
  double const da1 = Orient(b0, b1, b2, a1);
  double const da2 = Orient(b0, b1, b2, a2);
  if ((da0 > 0 && da1 > 0 && da2 > 0) || (da0 < 0 && da1 < 0 && da2 < 0)) {
    return false;
  }
  double const db0 = Orient(a0, a1, a2, b0);
  double const db1 = Orient(a0, a1, a2, b1);
  double const db2 = Orient(a0, a1, a2, b2);
  if ((db0 > 0 && db1 > 0 && db2 > 0) || (db0 < 0 && db1 < 0 && db2 < 0)) {
    return false;
  }
  V3 const A[3] = {a0, a1, a2};
  V3 const B[3] = {b0, b1, b2};
  for (int i = 0; i < 3; ++i) {
    if (SegmentTriangle(A[i], A[(i + 1) % 3], b0, b1, b2) ||
        SegmentTriangle(B[i], B[(i + 1) % 3], a0, a1, a2)) {
      return true;
    }
  }
  return false;
}

/* A triangle mesh in some frame: vertex positions and index triples. */
struct Mesh {
  std::vector<V3> v;
  std::vector<std::array<int, 3>> t;
};

/* The signed volume a closed triangle mesh encloses (the divergence theorem; its sign follows the
   winding). */
inline double MeshVolume(Mesh const& m) {
  double six = 0.0;
  for (auto const& t : m.t) {
    six += Dot(m.v[t[0]], Cross(m.v[t[1]], m.v[t[2]]));
  }
  return six / 6.0;
}

/* The squared distance from p to triangle (a, b, c) (Ericson's closest point). */
inline double PointTriangleDistance2(V3 const& p, V3 const& a, V3 const& b, V3 const& c) {
  V3 const ab = Sub(b, a);
  V3 const ac = Sub(c, a);
  V3 const ap = Sub(p, a);
  double const d1 = Dot(ab, ap);
  double const d2 = Dot(ac, ap);
  V3 closest;
  if (d1 <= 0 && d2 <= 0) {
    closest = a;
  } else {
    V3 const bp = Sub(p, b);
    double const d3 = Dot(ab, bp);
    double const d4 = Dot(ac, bp);
    V3 const cp = Sub(p, c);
    double const d5 = Dot(ab, cp);
    double const d6 = Dot(ac, cp);
    double const vc = d1 * d4 - d3 * d2;
    double const vb = d5 * d2 - d1 * d6;
    double const va = d3 * d6 - d5 * d4;
    if (d3 >= 0 && d4 <= d3) {
      closest = b;
    } else if (vc <= 0 && d1 >= 0 && d3 <= 0) {
      closest = Add(a, Scale(ab, d1 / (d1 - d3)));
    } else if (d6 >= 0 && d5 <= d6) {
      closest = c;
    } else if (vb <= 0 && d2 >= 0 && d6 <= 0) {
      closest = Add(a, Scale(ac, d2 / (d2 - d6)));
    } else if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
      closest = Add(b, Scale(Sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    } else {
      double const denom = 1.0 / (va + vb + vc);
      closest = Add(a, Add(Scale(ab, vb * denom), Scale(ac, vc * denom)));
    }
  }
  V3 const d = Sub(p, closest);
  return Dot(d, d);
}

/* The parity of a ray from p along `dir` (10 m) through the closed mesh: true when p is inside. */
inline bool RayParity(Mesh const& m, V3 const& p, V3 const& dir) {
  V3 const end = Add(p, Scale(dir, 10.0));
  int crossings = 0;
  for (auto const& tri : m.t) {
    if (SegmentTriangle(p, end, m.v[tri[0]], m.v[tri[1]], m.v[tri[2]])) {
      ++crossings;
    }
  }
  return (crossings % 2) == 1;
}

/* Whether p lies inside the closed mesh: the majority of three ray parities along fixed skew
   directions. A split vote (a ray through an edge or vertex) adds 1 to `*disagreements`. */
inline bool Inside(Mesh const& m, V3 const& p, int* disagreements = nullptr) {
  static V3 const dirs[3] = {
      {0.5773502691896258, 0.5774080042165448, 0.5772348000624599},
      {-0.6246950475544243, 0.4685212856658182, 0.6246950475544243},
      {0.2672612419124244, -0.8017837257372732, 0.5345224838248488}};
  int votes = 0;
  for (V3 const& dir : dirs) {
    votes += RayParity(m, p, dir) ? 1 : 0;
  }
  if (disagreements != nullptr && votes != 0 && votes != 3) {
    ++*disagreements;
  }
  return votes >= 2;
}

/* The depth of p inside closed mesh m (distance to its surface), or 0 when outside. */
inline double DepthInside(Mesh const& m, V3 const& p, int* disagreements = nullptr) {
  if (!Inside(m, p, disagreements)) {
    return 0.0;
  }
  double best = std::numeric_limits<double>::infinity();
  for (auto const& tri : m.t) {
    best = std::min(best, PointTriangleDistance2(p, m.v[tri[0]], m.v[tri[1]], m.v[tri[2]]));
  }
  return std::sqrt(best);
}

/* Points on triangle (a, b, c) at most `spacing` apart (barycentric grid, vertices included). */
inline std::vector<V3> SampleTriangle(V3 const& a, V3 const& b, V3 const& c, double spacing) {
  double const longest = std::max(
      {std::sqrt(Dot(Sub(b, a), Sub(b, a))),
       std::sqrt(Dot(Sub(c, b), Sub(c, b))),
       std::sqrt(Dot(Sub(a, c), Sub(a, c)))});
  int const n = std::max(1, static_cast<int>(std::ceil(longest / spacing)));
  std::vector<V3> out;
  for (int i = 0; i <= n; ++i) {
    for (int j = 0; j <= n - i; ++j) {
      double const u = static_cast<double>(i) / n;
      double const w = static_cast<double>(j) / n;
      out.push_back(Add(a, Add(Scale(Sub(b, a), u), Scale(Sub(c, a), w))));
    }
  }
  return out;
}

/* Self-pair audit of two closed meshes in one frame: whether any triangle pair intersects, and the
   deepest point inside the other mesh over the intersecting triangles' points (spacing 0.05 mm). */
struct PairDepth {
  /// Whether any triangle pair intersects, or a vertex of one lies inside the other.
  bool intersects = false;
  double depth = 0.0;
  /// Point-in-mesh tests whose three rays split (see Inside).
  int disagreements = 0;
};

inline PairDepth MeshPairDepth(Mesh const& a, Mesh const& b, double spacing = 5e-5) {
  PairDepth out;
  auto bounds = [](Mesh const& m) {
    V3 lo{1e9, 1e9, 1e9};
    V3 hi{-1e9, -1e9, -1e9};
    for (V3 const& p : m.v) {
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], p[k]);
        hi[k] = std::max(hi[k], p[k]);
      }
    }
    return std::array<V3, 2>{lo, hi};
  };
  auto const ba = bounds(a);
  auto const bb = bounds(b);
  for (int k = 0; k < 3; ++k) {
    if (ba[1][k] < bb[0][k] || bb[1][k] < ba[0][k]) {
      return out;
    }
  }
  // Only triangles whose box meets the meshes' common box can intersect.
  V3 lo;
  V3 hi;
  for (int k = 0; k < 3; ++k) {
    lo[k] = std::max(ba[0][k], bb[0][k]);
    hi[k] = std::min(ba[1][k], bb[1][k]);
  }
  auto const inCommonBox = [&lo, &hi](Mesh const& m) {
    std::vector<int> out;
    for (std::size_t i = 0; i < m.t.size(); ++i) {
      bool keep = true;
      for (int k = 0; k < 3 && keep; ++k) {
        double const tlo = std::min({m.v[m.t[i][0]][k], m.v[m.t[i][1]][k], m.v[m.t[i][2]][k]});
        double const thi = std::max({m.v[m.t[i][0]][k], m.v[m.t[i][1]][k], m.v[m.t[i][2]][k]});
        keep = thi >= lo[k] && tlo <= hi[k];
      }
      if (keep) {
        out.push_back(static_cast<int>(i));
      }
    }
    return out;
  };
  std::vector<int> const nearA = inCommonBox(a);
  std::vector<int> const nearB = inCommonBox(b);
  std::vector<int> hitA;
  std::vector<int> hitB;
  for (int const i : nearA) {
    auto const& ta = a.t[i];
    V3 const& a0 = a.v[ta[0]];
    V3 const& a1 = a.v[ta[1]];
    V3 const& a2 = a.v[ta[2]];
    for (int const j : nearB) {
      auto const& tb = b.t[j];
      if (TriTriIntersect(a0, a1, a2, b.v[tb[0]], b.v[tb[1]], b.v[tb[2]])) {
        hitA.push_back(i);
        hitB.push_back(j);
      }
    }
  }
  // Triangles near the common box with a vertex inside the other mesh (a triangle wholly inside
  // crosses nothing), deduplicated per vertex.
  auto const insideVertices =
      [&out, &lo, &hi](
          Mesh const& m, std::vector<int> const& tris, Mesh const& other, std::vector<int>& hits) {
        std::vector<signed char> state(m.v.size(), -1);
        for (int const i : tris) {
          for (int k = 0; k < 3; ++k) {
            int const v = m.t[i][k];
            bool inBox = true;
            for (int c = 0; c < 3 && inBox; ++c) {
              inBox = m.v[v][c] >= lo[c] && m.v[v][c] <= hi[c];
            }
            if (!inBox) {
              continue; // outside the common box, so outside the other mesh
            }
            if (state[v] < 0) {
              state[v] = Inside(other, m.v[v], &out.disagreements) ? 1 : 0;
            }
            if (state[v] == 1) {
              hits.push_back(i);
              break;
            }
          }
        }
      };
  insideVertices(a, nearA, b, hitA);
  insideVertices(b, nearB, a, hitB);
  if (hitA.empty() && hitB.empty()) {
    return out;
  }
  out.intersects = true;
  std::sort(hitA.begin(), hitA.end());
  hitA.erase(std::unique(hitA.begin(), hitA.end()), hitA.end());
  std::sort(hitB.begin(), hitB.end());
  hitB.erase(std::unique(hitB.begin(), hitB.end()), hitB.end());
  for (int i : hitA) {
    for (V3 const& p : SampleTriangle(a.v[a.t[i][0]], a.v[a.t[i][1]], a.v[a.t[i][2]], spacing)) {
      out.depth = std::max(out.depth, DepthInside(b, p, &out.disagreements));
    }
  }
  for (int j : hitB) {
    for (V3 const& p : SampleTriangle(b.v[b.t[j][0]], b.v[b.t[j][1]], b.v[b.t[j][2]], spacing)) {
      out.depth = std::max(out.depth, DepthInside(a, p, &out.disagreements));
    }
  }
  return out;
}

/* A Mochi plane shape: unit outward normal and signed distance from the shape origin along it
   (mochi::Plane; the points x with dot(normal, x) = distance). */
struct PlaneShape {
  V3 normal{0.0, 1.0, 0.0};
  double distance = 0.0;
};

/* A plane shape file's plane ({"plane": {"normal": [x, y, z], "distance": d}}, Mochi's defaults
   normal +y and distance 0 for a missing member); nullopt when it is no plane or the normal is not
   unit length within 1e-6. */
inline std::optional<PlaneShape> ParsePlaneShape(std::string const& json) {
  picojson::value root;
  std::string problem;
  picojson::parse(root, json.begin(), json.end(), &problem);
  if (!problem.empty() || !root.is<picojson::object>()) {
    return std::nullopt;
  }
  picojson::object const& top = root.get<picojson::object>();
  auto const plane = top.find("plane");
  if (plane == top.end() || !plane->second.is<picojson::object>()) {
    return std::nullopt;
  }
  picojson::object const& o = plane->second.get<picojson::object>();
  PlaneShape out;
  if (auto const n = o.find("normal"); n != o.end()) {
    if (!n->second.is<picojson::array>() || n->second.get<picojson::array>().size() != 3) {
      return std::nullopt;
    }
    for (int k = 0; k < 3; ++k) {
      picojson::value const& c = n->second.get<picojson::array>()[k];
      if (!c.is<double>()) {
        return std::nullopt;
      }
      out.normal[k] = c.get<double>();
    }
  }
  if (auto const d = o.find("distance"); d != o.end()) {
    if (!d->second.is<double>()) {
      return std::nullopt;
    }
    out.distance = d->second.get<double>();
  }
  if (std::abs(std::sqrt(Dot(out.normal, out.normal)) - 1.0) > 1e-6) {
    return std::nullopt;
  }
  return out;
}

/* How far the deepest corner of the box (centre, half extents) lies below the plane through
   `point` with unit outward normal `normal`, all in the box's frame (<= 0 when none is below). */
inline double PlaneBoxDepth(V3 const& center, V3 const& half, V3 const& point, V3 const& normal) {
  double deepest = -std::numeric_limits<double>::infinity();
  for (int corner = 0; corner < 8; ++corner) {
    V3 const p{
        center[0] + ((corner & 1) ? half[0] : -half[0]) - point[0],
        center[1] + ((corner & 2) ? half[1] : -half[1]) - point[1],
        center[2] + ((corner & 4) ? half[2] : -half[2]) - point[2]};
    deepest = std::max(deepest, -Dot(p, normal));
  }
  return deepest;
}

} // namespace superdex::lab::depen_geometry
