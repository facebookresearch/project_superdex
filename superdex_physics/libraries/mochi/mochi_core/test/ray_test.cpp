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

#include <mochi_core/geometry/ray.h>

#include <mochi_core/test/mochi_test_helpers.h>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <random>

using namespace mochi;

// Coordinates and connectivity for a box
constexpr std::array<Real3, 8> const kCoordinates = {
    Real3{-1.0_r, -1.0_r, -1.0_r}, // 0
    Real3{1.0_r, -1.0_r, -1.0_r}, // 1
    Real3{-1.0_r, 1.0_r, -1.0_r}, // 2
    Real3{1.0_r, 1.0_r, -1.0_r}, // 3
    Real3{-1.0_r, -1.0_r, 1.0_r}, // 4
    Real3{1.0_r, -1.0_r, 1.0_r}, // 5
    Real3{-1.0_r, 1.0_r, 1.0_r}, // 6
    Real3{1.0_r, 1.0_r, 1.0_r}, // 7
};
constexpr std::array<Int3, 12> const kConnectivity = {
    Int3{1, 3, 5}, // +x face
    Int3{3, 7, 5},
    Int3{5, 7, 4}, // +z face
    Int3{7, 6, 4},
    Int3{4, 6, 0}, // -x face
    Int3{6, 2, 0},
    Int3{0, 2, 1}, // -z face
    Int3{2, 3, 1},
    Int3{2, 6, 3}, // +y face
    Int3{6, 7, 3},
    Int3{4, 0, 5}, // -y face
    Int3{0, 1, 5},
};

static TriangleSoup BoxTriangleSoup() {
  TriangleSoup soup;
  std::ranges::transform(kConnectivity, std::back_inserter(soup.triangles), [&](Int3 const& idx) {
    return Triangle{kCoordinates[idx[0]], kCoordinates[idx[1]], kCoordinates[idx[2]]};
  });
  return soup;
}

TEST(Ray, RayTriangleIntersection) {
  // Scaling the whole ray cast by a power of two is exact, so hits must scale exactly, from metre
  // to micrometre triangles.
  Real3 const target{0.25_r, 0.25_r, 0.0_r};
  for (real const scale : {1.0_r, 0x1p-10_r, 0x1p-20_r}) {
    auto const tri = Triangle{
        Real3{0.0_r, 0.0_r, 0.0_r},
        scale * Real3{1.0_r, 0.0_r, 0.0_r},
        scale * Real3{0.0_r, 1.0_r, 0.0_r}};

    // Normal incidence, and grazing incidence 2⁻²⁰ rad from parallel
    for (Real3 const& direction : {Real3{0.0_r, 0.0_r, -1.0_r}, Real3{1.0_r, 0.0_r, -0x1p-20_r}}) {
      auto const hit = RayCast(Ray{scale * (target - direction), scale * direction}, tri);
      ASSERT_TRUE(hit.has_value());
      EXPECT_EQ(hit->t, 1.0_r);
      EXPECT_EQ(ToReal3(hit->intersection), scale * target);
    }

    // A ray in the triangle's plane is parallel to it and misses
    auto const inPlane = Ray{scale * Real3{-1.0_r, 0.25_r, 0.0_r}, Real3{1.0_r, 0.0_r, 0.0_r}};
    EXPECT_FALSE(RayCast(inPlane, tri).has_value());
  }
}

TEST(Ray, RayHitsTriangleEdge) {
  real constexpr kEpsilon = std::numeric_limits<real>::epsilon();
  Real3 const down{0_r, 0_r, -1_r};

  auto const checkEdge = [&](real side, real x, real y) {
    std::array<Real3, 3> const corners = {Real3{}, Real3{side, 0_r, 0_r}, Real3{0_r, side, 0_r}};
    Ray const onEdge{Real3{x, y, 1_r}, down};
    Ray const outside{Real3{x, y * (1_r + kEpsilon), 1_r}, down};
    // Every vertex labelling, so the hit lies on each edge in both windings
    std::array<int, 3> labels = {0, 1, 2};
    do {
      Triangle const tri{corners[labels[0]], corners[labels[1]], corners[labels[2]]};
      auto const hit = RayCast(onEdge, tri);
      ASSERT_TRUE(hit.has_value());
      EXPECT_EQ(hit->t, 1_r);
      EXPECT_EQ(ToReal3(hit->intersection), (Real3{x, y, 0_r}));
      EXPECT_FALSE(RayCast(outside, tri).has_value());
    } while (std::ranges::next_permutation(labels).found);
  };

  checkEdge(5_r, 4_r, 1_r);
  checkEdge(65_r, 16_r, 49_r);
  checkEdge(0.1_r, 0.05_r, 0.05_r);

  // A slanted ray onto an edge, where the rounded intersection point lands outside
  Triangle const slanted{Real3{1_r, 0_r, 0_r}, Real3{0_r, 2_r, 0_r}, Real3{}};
  EXPECT_TRUE(RayCast(Ray{Real3{-27_r, 1_r, 27_r}, Real3{49_r, 0_r, -49_r}}, slanted).has_value());

  // A ray through an edge that two triangles share hits at least one of them, flat or tilted
  auto const hitsEither = [](Ray const& ray, Triangle const& a, Triangle const& b) {
    return RayCast(ray, a).has_value() || RayCast(ray, b).has_value();
  };

  Real3 const corner{0.1_r, 0.1_r, 0_r};
  EXPECT_TRUE(hitsEither(
      Ray{Real3{0.05_r, 0.05_r, 1_r}, down},
      Triangle{Real3{}, corner, Real3{0_r, 0.1_r, 0_r}},
      Triangle{Real3{}, Real3{0.1_r, 0_r, 0_r}, corner}));

  Real3 const u{0.1_r, 0.2_r, 0.1_r};
  Real3 const v{0.1_r, 0.3_r, 0.3_r};
  EXPECT_TRUE(hitsEither(
      Ray{0.5_r * (u + v) - down, down}, Triangle{Real3{}, u + v, v}, Triangle{Real3{}, u, u + v}));

  // The ends of the shared edge, in either order, are equally far from a ray through its midpoint
  Real3 const direction{0.1_r, 0_r, -1.1_r};
  std::array<Real3, 2> const ends = {Real3{8_r, -8_r, 0_r}, Real3{-7_r, 6_r, 0_r}};
  for (int const first : {0, 1}) {
    Real3 const& p = ends[first];
    Real3 const& q = ends[1 - first];
    EXPECT_TRUE(hitsEither(
        Ray{0.5_r * (p + q) - direction, direction},
        Triangle{p, q, Real3{2_r, -7_r, 0_r}},
        Triangle{q, p, Real3{4_r, 5_r, 0_r}}));
  }

  // An oblique ray through a vertex hits every triangle around it
  Real3 const origin{0.7_r, 0.7_r, 1.1_r};
  std::array<Real3, 4> const rim = {
      Real3{3_r, 0_r, 0_r}, Real3{0_r, 5_r, 0_r}, Real3{-5_r, 0_r, 0_r}, Real3{0_r, -3_r, 0_r}};
  for (int i = 0; i < 4; ++i) {
    Triangle const tri{Real3{}, rim[i], rim[(i + 1) % 4]};
    EXPECT_TRUE(RayCast(Ray{origin, -origin}, tri).has_value());
  }

  // A triangle within rounding of degenerate misses, and so does a tiny one far from the ray
  Triangle const sliver{Real3{}, Real3{1_r, 0_r, 0_r}, Real3{2_r, kEpsilon, 0_r}};
  EXPECT_FALSE(RayCast(Ray{Real3{1_r, kEpsilon / 4_r, 1_r}, down}, sliver).has_value());
  Triangle const tiny{Real3{}, Real3{kEpsilon, 0_r, 0_r}, Real3{0_r, kEpsilon, 0_r}};
  EXPECT_FALSE(RayCast(Ray{Real3{8_r, 8_r, 1_r}, down}, tiny).has_value());
}

TEST(Ray, BarycentricCoordinates) {
  // Needle with tip angle α = √ε, where an error of order ε / α² would leave no correct digit
  real constexpr kEpsilon = std::numeric_limits<real>::epsilon();
  real const angle = Sqrt(kEpsilon);
  Real3 const axis = Normalize(Real3{1.0_r, 2.0_r, 3.0_r});
  Real3 const halfWidth = 0.5_r * angle * Normalize(Cross(axis, Real3{0.0_r, 0.0_r, 1.0_r}));
  std::array<Real3, 3> const needle = {Real3{}, axis + halfWidth, axis - halfWidth};
  Real3 const weights{0.2_r, 0.3_r, 0.5_r};
  Vec4r const point =
      ToSimd(weights[0] * needle[0] + weights[1] * needle[1] + weights[2] * needle[2]);

  // The tip at each vertex label
  for (int tip = 0; tip < 3; ++tip) {
    auto const label = [tip](int i) { return (i + 3 - tip) % 3; };
    auto const tri = Triangle{needle[label(0)], needle[label(1)], needle[label(2)]};
    Real3 const expected{weights[label(0)], weights[label(1)], weights[label(2)]};
    EXPECT_NEAR_TOL(ToReal3(BarycentricCoordinates(tri, point)), expected, 8_r * kEpsilon / angle);
  }

  // Degenerate triangles get all-negative coordinates, even when rounding leaves a nonzero normal
  auto const collinear =
      Triangle{Real3{0.0_r, 0.0_r, 0.0_r}, Real3{0.1_r, 0.2_r, 0.3_r}, Real3{0.2_r, 0.4_r, 0.6_r}};
  EXPECT_EQ(
      ToReal3(BarycentricCoordinates(collinear, collinear.v2)), (Real3{-1.0_r, -1.0_r, -1.0_r}));
}

TEST(Ray, RayBoxIntersection) {
  // Ray origin outside the box
  auto aabb = Aabb{Real3{-1.0_r, -1.0_r, -1.0_r}, Real3{1.0_r, 1.0_r, 1.0_r}};

  auto ray1 = Ray{Real3{-2.0_r, -2.0_r, -2.0_r}, Real3{1.0_r, 1.0_r, 1.0_r}};
  auto ray2 = Ray{Real3{-2.0_r, 0.0_r, 0.0_r}, Real3{1.0_r, 0.0_r, 0.0_r}};
  auto ray3 = Ray{Real3{-2.0_r, 0.0_r, 0.0_r}, Real3{0.0_r, 1.0_r, 0.0_r}};

  auto rayResult1 = RayCast(ray1, aabb);
  auto rayResult2 = RayCast(ray2, aabb);
  auto rayResult3 = RayCast(ray3, aabb);

  ASSERT_TRUE(rayResult1.has_value());
  EXPECT_NEAR_EQ(rayResult1->t, 1.0_r);
  EXPECT_NEAR_EQ(ToReal3(rayResult1->intersection), (Real3{-1.0_r, -1.0_r, -1.0_r}));

  ASSERT_TRUE(rayResult2.has_value());
  EXPECT_NEAR_EQ(rayResult2->t, 1.0_r);
  EXPECT_NEAR_EQ(ToReal3(rayResult2->intersection), (Real3{-1.0_r, 0.0_r, 0.0_r}));

  EXPECT_FALSE(rayResult3.has_value());

  // Rays along the two faces normal to y
  for (real const y : {-1.0_r, 1.0_r}) {
    auto const hit = RayCast(Ray{Real3{-2.0_r, y, 0.0_r}, Real3{1.0_r, 0.0_r, 0.0_r}}, aabb);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->t, 1.0_r);
    EXPECT_EQ(ToReal3(hit->intersection), (Real3{-1.0_r, y, 0.0_r}));
  }

  // Ray origin inside the box
  auto ray4 = Ray{Real3{0.0_r, 0.0_r, 0.0_r}, Real3{1.0_r, 0.0_r, 0.0_r}};
  EXPECT_TRUE(RayCast(ray4, aabb).has_value());

  auto ray5 = Ray{Real3{0.0_r, 0.0_r, 0.0_r}, Real3{0.0_r, 0.0_r, -1.0_r}};
  EXPECT_TRUE(RayCast(ray5, aabb).has_value());

  auto ray6 = Ray{Real3{0.5_r, -0.5_r, 0.3_r}, Normalize(Real3{1.0_r, 1.0_r, 1.0_r})};
  EXPECT_TRUE(RayCast(ray6, aabb).has_value());

  // Ray origin on the surface of the box
  auto ray7 = Ray{Real3{-1.0_r, 0.0_r, 0.0_r}, Real3{1.0_r, 0.0_r, 0.0_r}};
  auto result7 = RayCast(ray7, aabb);
  ASSERT_TRUE(result7.has_value());
  EXPECT_NEAR_EQ(result7->t, 0.0_r);

  auto ray8 = Ray{Real3{1.0_r, 1.0_r, 1.0_r}, Normalize(Real3{-1.0_r, -1.0_r, -1.0_r})};
  auto result8 = RayCast(ray8, aabb);
  ASSERT_TRUE(result8.has_value());
  EXPECT_NEAR_EQ(result8->t, 0.0_r);
}

TEST(Ray, RayTriangleSoupIntersection) {
  // Test against three triangles
  {
    auto tri1 = Triangle{
        Real3{0.0_r, 0.0_r, -2.0_r}, Real3{1.0_r, 0.0_r, -2.0_r}, Real3{0.0_r, 1.0_r, -2.0_r}};
    auto tri2 = Triangle{
        Real3{0.0_r, 0.0_r, -1.0_r}, Real3{1.0_r, 0.0_r, -1.0_r}, Real3{0.0_r, 1.0_r, -1.0_r}};
    auto tri3 = Triangle{
        Real3{0.0_r, 0.0_r, 0.0_r}, Real3{1.0_r, 0.0_r, 0.0_r}, Real3{0.0_r, 1.0_r, 0.0_r}};

    auto triangleSoup = TriangleSoup{{tri1, tri2, tri3}};

    auto ray1 = Ray{Real3{0.2_r, 0.2_r, 1.0_r}, Real3{0.0_r, 0.0_r, -1.0_r}};
    auto ray2 = Ray{Real3{0.0_r, 0.0_r, 1.0_r}, Real3{1.0_r, 0.0_r, 0.0_r}};

    auto rayResult1 = RayCast(ray1, triangleSoup);
    auto rayResult2 = RayCast(ray2, triangleSoup);

    EXPECT_TRUE(rayResult1.has_value());
    EXPECT_NEAR_EQ(rayResult1->t, 1.0_r);
    EXPECT_NEAR_EQ(ToReal3(rayResult1->intersection), (Real3{0.2_r, 0.2_r, 0.0_r}));

    EXPECT_FALSE(rayResult2.has_value());
  }

  // Test against a box
  {
    auto boxTriangleSoup = BoxTriangleSoup();

    auto ray1 = Ray{Real3{-2.0_r, -2.0_r, -2.0_r}, Real3{1.0_r, 1.0_r, 1.0_r}};
    auto ray2 = Ray{Real3{-2.0_r, 0.0_r, 0.0_r}, Real3{1.0_r, 0.0_r, 0.0_r}};
    auto ray3 = Ray{Real3{-2.0_r, 0.0_r, 0.0_r}, Real3{0.0_r, 1.0_r, 0.0_r}};

    auto rayResult1 = RayCast(ray1, boxTriangleSoup);
    auto rayResult2 = RayCast(ray2, boxTriangleSoup);
    auto rayResult3 = RayCast(ray3, boxTriangleSoup);

    EXPECT_TRUE(rayResult1.has_value());
    EXPECT_NEAR_EQ(rayResult1->t, 1.0_r);
    EXPECT_NEAR_EQ(ToReal3(rayResult1->intersection), (Real3{-1.0_r, -1.0_r, -1.0_r}));

    EXPECT_TRUE(rayResult2.has_value());
    EXPECT_NEAR_EQ(rayResult2->t, 1.0_r);
    EXPECT_NEAR_EQ(ToReal3(rayResult2->intersection), (Real3{-1.0_r, 0.0_r, 0.0_r}));

    EXPECT_FALSE(rayResult3.has_value());
  }
}

TEST(Ray, RayBvhIntersection) {
  int constexpr kKumTests = 100;
  auto boxTriangleSoup = BoxTriangleSoup();
  std::default_random_engine generator(100);

  BvhTreeParams params;
  params.maxElementsPerLeaf = 2;
  AabbTree tree(&boxTriangleSoup, params);

  // Random rays from outside the box — compare BVH vs brute force
  std::normal_distribution<real> directionDist(0.0, 1.0);
  auto generateRandomUnitVector = [&]() {
    Real3 v{directionDist(generator), directionDist(generator), directionDist(generator)};
    return Normalize(v);
  };

  for (int i = 0; i < kKumTests; ++i) {
    auto v = 10.0_r * generateRandomUnitVector();

    Ray ray{v, -v};
    auto bvhRay = RayCast(ray, tree, boxTriangleSoup);
    auto bruteForceRay = RayCast(ray, boxTriangleSoup);

    EXPECT_TRUE(bvhRay.has_value() == bruteForceRay.has_value());
    if (bvhRay && bruteForceRay) {
      EXPECT_NEAR_EQ(bvhRay->t, bruteForceRay->t);
      EXPECT_NEAR_EQ(bvhRay->intersection, bruteForceRay->intersection);
      EXPECT_EQ(bvhRay->index, bruteForceRay->index);
    }
  }

  // Origin at center of the box, shooting along +x
  {
    auto ray = Ray{Real3{0.0_r, 0.0_r, 0.0_r}, Real3{1.0_r, 0.0_r, 0.0_r}};
    auto bvhResult = RayCast(ray, tree, boxTriangleSoup);
    auto bruteForceResult = RayCast(ray, boxTriangleSoup);

    ASSERT_TRUE(bruteForceResult.has_value());
    ASSERT_TRUE(bvhResult.has_value());
    EXPECT_NEAR_EQ(bvhResult->t, bruteForceResult->t);
    EXPECT_NEAR_EQ(bvhResult->intersection, bruteForceResult->intersection);
    EXPECT_EQ(bvhResult->index, bruteForceResult->index);
  }

  // Random rays from inside the box — compare BVH vs brute force
  std::uniform_real_distribution<real> positionDist(-0.9_r, 0.9_r);
  for (int i = 0; i < kKumTests; ++i) {
    Real3 origin{positionDist(generator), positionDist(generator), positionDist(generator)};
    Real3 direction = Normalize(
        Real3{directionDist(generator), directionDist(generator), directionDist(generator)});

    Ray ray{origin, direction};
    auto bvhResult = RayCast(ray, tree, boxTriangleSoup);
    auto bruteForceResult = RayCast(ray, boxTriangleSoup);

    EXPECT_EQ(bvhResult.has_value(), bruteForceResult.has_value());
    if (bvhResult && bruteForceResult) {
      EXPECT_NEAR_EQ(bvhResult->t, bruteForceResult->t);
      EXPECT_NEAR_EQ(bvhResult->intersection, bruteForceResult->intersection);
      EXPECT_EQ(bvhResult->index, bruteForceResult->index);
    }
  }
}
