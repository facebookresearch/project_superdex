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

#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/transform_rt.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace mochi;

static constexpr int kTestSizes[] = {0,  1,  2,  3,  4,  5,   6,   7,   8,   9,  10, 11,
                                     12, 13, 14, 15, 16, 17,  18,  19,  20,  21, 22, 23,
                                     24, 25, 47, 48, 49, 127, 128, 129, 255, 256};
static constexpr int kLen = 256;

static void TestArrayPlusEqualsOrMinusEquals(bool add, bool aligned) {
  constexpr real kEps = 1e-5_r;
  alignas(alignof(Vec4r)) real buf1[kLen + 2];
  alignas(alignof(Vec4r)) real buf2[kLen + 2];
  real* arr1 = aligned ? buf1 : (buf1 + 1);
  real* arr2 = aligned ? buf2 : (buf2 + 1);

  // sentinel values
  arr1[kLen] = 1.23_r;
  arr2[kLen] = 4.56_r;

  // Repeat for various numbers of values
  for (int count = 0; count < kLen; ++count) {
    // Fill with values
    for (int i = 0; i < count; ++i) {
      arr1[i] = (real)(i);
      arr2[i] = (real)(2 * i);
    }

    if (add) {
      // arr1[i] += arr2[i]
      ArrayPlusEquals(Span<real>(arr1, count), Span<real const>(arr2, count));
      for (int i = 0; i < count; ++i) {
        EXPECT_NEAR(arr1[i], (real)(3 * i), kEps); // sum
        EXPECT_NEAR(arr2[i], (real)(2 * i), kEps); // unchanged
      }
    } else {
      // arr1[i] += arr2[i]
      ArrayMinusEquals(Span<real>(arr1, count), Span<real const>(arr2, count));
      for (int i = 0; i < count; ++i) {
        EXPECT_NEAR(arr1[i], (real)(-1 * i), kEps); // difference
        EXPECT_NEAR(arr2[i], (real)(2 * i), kEps); // unchanged
      }
    }

    // Check for overruns
    EXPECT_NEAR(1.23_r, arr1[kLen], kEps);
    EXPECT_NEAR(4.56_r, arr2[kLen], kEps);
  }
}

static void TestArrayPlusEqualsOrMinusEquals(bool add) {
  TestArrayPlusEqualsOrMinusEquals(add, true);
  TestArrayPlusEqualsOrMinusEquals(add, false);
}

TEST(ArrayUtils, ArrayPlusEquals) {
  // Single threaded
  TestArrayPlusEqualsOrMinusEquals(true);

  // Multithreded if a TaskScheduler is bound
  TaskScheduler scheduler(Min(2, TaskScheduler::GetNumSupportedLogicalProcessors() - 1));
  TestArrayPlusEqualsOrMinusEquals(true);
}

TEST(ArrayUtils, ArrayMinusEquals) {
  // Single threaded
  TestArrayPlusEqualsOrMinusEquals(false);

  // Multithreded if a TaskScheduler is bound
  TaskScheduler scheduler(Min(2, TaskScheduler::GetNumSupportedLogicalProcessors() - 1));
  TestArrayPlusEqualsOrMinusEquals(false);
}

static void TestArrayAddOrSub(bool add, bool aligned) {
  constexpr real kEps = 1e-5_r;
  alignas(alignof(Vec4r)) real buf1[kLen + 2];
  alignas(alignof(Vec4r)) real buf2[kLen + 2];
  alignas(alignof(Vec4r)) real buf3[kLen + 2];
  real* arr1 = aligned ? buf1 : (buf1 + 1);
  real* arr2 = aligned ? buf2 : (buf2 + 1);
  real* arr3 = aligned ? buf3 : (buf3 + 1);

  // sentinel values
  arr1[kLen] = 1.23_r;
  arr2[kLen] = 4.56_r;
  arr3[kLen] = 7.89_r;

  // Repeat for various numbers of values
  for (int count : kTestSizes) {
    EXPECT_TRUE(count <= kLen);

    Span<real> span1(arr1, count);
    Span<real const> span2(arr2, count);
    Span<real const> span3(arr3, count);

    // Fill with values
    for (int i = 0; i < count; ++i) {
      arr2[i] = (real)(2 * i);
      arr3[i] = (real)(3 * i);
    }

    if (add) {
      // arr1[i] = arr2[i] + arr3[i]
      ArrayAdd(span1, span2, span3);
      for (int i = 0; i < count; ++i) {
        EXPECT_NEAR(arr1[i], (real)(5 * i), kEps); // sum
        EXPECT_NEAR(arr2[i], (real)(2 * i), kEps); // unchanged
        EXPECT_NEAR(arr3[i], (real)(3 * i), kEps); // unchanged
      }
    } else {
      // arr1[i] = arr2[i] - arr3[i]
      ArraySub(span1, span2, span3);
      for (int i = 0; i < count; ++i) {
        EXPECT_NEAR(arr1[i], (real)(-1 * i), kEps); // difference
        EXPECT_NEAR(arr2[i], (real)(2 * i), kEps); // unchanged
        EXPECT_NEAR(arr3[i], (real)(3 * i), kEps); // unchanged
      }
    }

    // Check for overruns
    EXPECT_NEAR(1.23_r, arr1[kLen], kEps);
    EXPECT_NEAR(4.56_r, arr2[kLen], kEps);
    EXPECT_NEAR(7.89_r, arr3[kLen], kEps);
  }
}

static void TestArrayAddOrSub(bool add) {
  TestArrayAddOrSub(add, true);
  TestArrayAddOrSub(add, false);
}

static void TestArrayInverts(bool aligned) {
  constexpr real kEps = 1e-5_r;
  alignas(alignof(Vec4r)) real buf1[kLen + 2];
  real* arr1 = aligned ? buf1 : (buf1 + 1);

  // sentinel values
  arr1[kLen] = 1.23_r;

  // Repeat for various numbers of values
  for (int count : kTestSizes) {
    EXPECT_TRUE(count <= kLen);

    // Fill with values
    for (int i = 0; i < count; ++i) {
      arr1[i] = (real)(2 * (i + 1));
    }

    // arr1[i] *= arr2[i]
    ArrayInverts(Span<real>(arr1, count));
    for (int i = 0; i < count; ++i) {
      EXPECT_NEAR(arr1[i], (real)(1) / real(2 * (i + 1)), kEps);
    }

    // Check for overruns
    EXPECT_NEAR(1.23_r, arr1[kLen], kEps);
  }
}

static void TestArrayScales(bool aligned) {
  constexpr real kEps = 1e-5_r;
  alignas(alignof(Vec4r)) real buf1[kLen + 2];
  real* arr1 = aligned ? buf1 : (buf1 + 1);

  // sentinel values
  arr1[kLen] = 1.23_r;

  // scaling factor
  auto alpha = static_cast<real>(1.414213562);

  // Repeat for various numbers of values
  for (int count : kTestSizes) {
    EXPECT_TRUE(count <= kLen);

    // Fill with values
    for (int i = 0; i < count; ++i) {
      arr1[i] = (real)(i + 1);
    }

    // arr1[i] *= alpha
    ArrayMulEquals(Span<real>(arr1, count), alpha);
    for (int i = 0; i < count; ++i) {
      EXPECT_NEAR(arr1[i], (real)(i + 1) * alpha, kEps);
    }

    // Check for overruns
    EXPECT_NEAR(1.23_r, arr1[kLen], kEps);
  }
}

static void TestArrayMul(bool aligned) {
  constexpr real kEps = 1e-5_r;
  alignas(alignof(Vec4r)) real buf1[kLen + 2];
  alignas(alignof(Vec4r)) real buf2[kLen + 2];
  real* arr1 = aligned ? buf1 : (buf1 + 1);
  real* arr2 = aligned ? buf2 : (buf2 + 1);

  // sentinel values
  arr1[kLen] = 1.23_r;
  arr2[kLen] = 4.56_r;

  // Repeat for various numbers of values
  for (int count : kTestSizes) {
    EXPECT_TRUE(count <= kLen);

    // Fill with values
    for (int i = 0; i < count; ++i) {
      arr1[i] = (real)(2 * (i + 1));
      arr2[i] = (real)(3 * (i + 1));
    }

    // arr1[i] *= arr2[i]
    ArrayMulEquals(Span<real>(arr1, count), Span<real const>(arr2, count));
    for (int i = 0; i < count; ++i) {
      EXPECT_NEAR(arr1[i], (real)(6 * (i + 1) * (i + 1)), kEps);
      EXPECT_NEAR(arr2[i], (real)(3 * (i + 1)), kEps); // unchanged
    }

    // Check for overruns
    EXPECT_NEAR(1.23_r, arr1[kLen], kEps);
    EXPECT_NEAR(4.56_r, arr2[kLen], kEps);
  }
}

static void TestArrayAddCoord(bool aligned) {
  alignas(alignof(Vec4r)) Real3 buf1[kLen + 2];
  alignas(alignof(Vec4r)) Real3 buf2[kLen + 2];
  Real3* arr1 = aligned ? buf1 : (buf1 + 1);
  Real3* arr2 = aligned ? buf2 : (buf2 + 1);

  // sentinel values
  Real3 sentinel = Real3{1.23_r, 2.34_r, 3.45_r};
  arr1[kLen] = sentinel;

  // Repeat for various numbers of values
  for (int numCoords : kTestSizes) {
    EXPECT_TRUE(numCoords <= kLen);

    // Fill with values
    for (int i = 0; i < numCoords; ++i) {
      arr2[i][0] = (real)(2 * i);
      arr2[i][1] = (real)(3 * i);
      arr2[i][2] = (real)(4 * i);
    }

    arr1[numCoords] = sentinel;
    arr2[numCoords] = sentinel;

    // arr1[i] = arr2[i] + coord
    Real3 coord{1.1_r, 2.2_r, 3.3_r};
    ArrayAdd(Span{arr1, size_t(numCoords)}, Span<Real3 const>{arr2, size_t(numCoords)}, coord);
    for (int i = 0; i < numCoords; ++i) {
      EXPECT_NEAR_EQ(arr1[i], arr2[i] + coord);
      EXPECT_NEAR_EQ(arr2[i], Real3(2_r * i, 3_r * i, 4_r * i)); // unchanged
    }

    // Check for overruns
    EXPECT_NEAR_EQ(sentinel, arr1[numCoords]);
    EXPECT_NEAR_EQ(sentinel, arr2[numCoords]);

    // arr1[i] = arr1[i] - coord
    ArrayAdd(Span{arr1, size_t(numCoords)}, Span<Real3 const>{arr1, size_t(numCoords)}, -coord);
    for (int i = 0; i < numCoords; ++i) {
      EXPECT_TRUE(NearEqual(arr1[i], arr2[i], 5e-5_r));
    }

    // Check for overruns
    EXPECT_NEAR_EQ(sentinel, arr1[numCoords]);
    EXPECT_NEAR_EQ(sentinel, arr2[numCoords]);
  }
  EXPECT_NEAR_EQ(sentinel, arr1[kLen]);
}

static void TestArrayAddCoord() {
  TestArrayAddCoord(true);
  TestArrayAddCoord(false);
}

TEST(ArrayUtils, ArrayAdd) {
  // Single threaded
  TestArrayAddOrSub(true);
  TestArrayAddCoord();

  // Multithreded if a TaskScheduler is bound
  TaskScheduler scheduler(Min(2, TaskScheduler::GetNumSupportedLogicalProcessors() - 1));
  TestArrayAddOrSub(true);
  TestArrayAddCoord();
}

TEST(ArrayUtils, ArraySub) {
  // Single threaded
  TestArrayAddOrSub(false);

  // Multithreaded if a TaskScheduler is bound
  TaskScheduler scheduler(Min(2, TaskScheduler::GetNumSupportedLogicalProcessors() - 1));
  TestArrayAddOrSub(false);
}

TEST(ArrayUtils, ArrayMul) {
  TestArrayMul(true);
  TestArrayMul(false);

  // Multithreaded if a TaskScheduler is bound
  TaskScheduler scheduler(Min(2, TaskScheduler::GetNumSupportedLogicalProcessors() - 1));
  TestArrayMul(true);
  TestArrayMul(false);
}

TEST(ArrayUtils, ArrayInverts) {
  TestArrayInverts(true);
  TestArrayInverts(false);

  // Multithreaded if a TaskScheduler is bound
  TaskScheduler scheduler(Min(2, TaskScheduler::GetNumSupportedLogicalProcessors() - 1));
  TestArrayInverts(true);
  TestArrayInverts(false);
}

TEST(ArrayUtils, ArrayScales) {
  TestArrayScales(true);
  TestArrayScales(false);

  // Multithreaded if a TaskScheduler is bound
  TaskScheduler scheduler(Min(2, TaskScheduler::GetNumSupportedLogicalProcessors() - 1));
  TestArrayScales(true);
  TestArrayScales(false);
}

template <bool kSingleThreaded>
static void TestArrayTransformPoints() {
  // Generate several arbitrary points
  int constexpr kNumPoints = 101;
  DynamicArray<Real3> points;
  points.resize(kNumPoints);
  for (int i = 0; i < kNumPoints; ++i) {
    points[i] = Real3{(real)(i % 7), -1.23_r * (real)(i % 13), 2.34_r * (real)(i % 19)};
  }

  // Generate an arbitrary transform with both rotation and translation
  TransformRT const transform{
      Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, 3_r}), kPI / 4_r),
      Real3{0.1_r, 0.2_r, 0.3_r}};

  Real3 const sentinel{911_r, 911_r, 911_r};
  real constexpr kEpsilon = 1e-5_r;

  // Helper function verifies that:
  //  results[i] == transform.TransformPoint(points[i]); // whatever that may be
  auto expectResults = [&](Span<Real3 const> results, int count) {
    EXPECT_LE(count, isize(points));
    EXPECT_LE(count, isize(results));
    for (int i = 0; i < count; ++i) {
      Real3 expectedResult = transform.TransformPoint(points[i]);
      EXPECT_TRUE(NearEqual(expectedResult, results[i], kEpsilon));
    }
  };

  // zero points
  {
    DynamicArray<Real3> results;
    ArrayTransformPoints<kSingleThreaded>(
        MakeSpan(results), Span<Real3 const>{points.data(), 0}, transform); // don't crash
  }

  // 1 point
  {
    DynamicArray<Real3> results;
    results.resize(2);
    results[1] = sentinel;
    ArrayTransformPoints<kSingleThreaded>(
        Span<Real3>{results.data(), 1}, Span<Real3 const>{points.data(), 1}, transform);
    expectResults(results, 1);
    EXPECT_NEAR_EQ(sentinel, results[1]); // expect no change
  }

  // many points
  for (size_t count = 1; count < points.size(); ++count) {
    DynamicArray<Real3> results;
    results.resize(count + 1, sentinel);
    ArrayTransformPoints<kSingleThreaded>(
        Span<Real3>{results.data(), count}, Span<Real3 const>{points.data(), count}, transform);
    expectResults(results, (int)count);
    EXPECT_NEAR_EQ(sentinel, results[count]); // expect no change
  }

  // in-place
  {
    DynamicArray<Real3> results = points;
    ArrayTransformPoints<kSingleThreaded>(
        Span<Real3>{results}, Span<Real3 const>{results}, transform);
    expectResults(results, isize(points));
  }
}

TEST(ArrayUtils, ArrayTransformPoints) {
  TestArrayTransformPoints<false>();
  TestArrayTransformPoints<true>();
}

template <bool kSingleThreaded>
static void TestArrayTransformDisplacements() {
  // Generate several arbitrary displacements
  int constexpr kNumPoints = 101;
  DynamicArray<Real3> displacements;
  displacements.resize(kNumPoints);
  for (int i = 0; i < kNumPoints; ++i) {
    displacements[i] = Real3{(real)(i % 7), -1.23_r * (real)(i % 13), 2.34_r * (real)(i % 19)};
  }

  // Generate an equal number of arbitrary coordinates (our reference mesh)
  DynamicArray<Real3> refCoords;
  refCoords.resize(kNumPoints);
  for (int i = 0; i < kNumPoints; ++i) {
    refCoords[i] = Real3{(real)(i % 9), 1.45_r * (real)(i % 27), -2.56_r * (real)(i % 31)};
  }

  // Generate an arbitrary transform with both rotation and translation
  TransformRT const transform{
      Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, 3_r}), kPI / 4_r),
      Real3{0.1_r, 0.2_r, 0.3_r}};

  Real3 const sentinel{911_r, 911_r, 911_r};
  real constexpr kEpsilon = 1e-5_r;

  // Helper function verifies that:
  //  results[i] == (transform.TransformPoint(refCooords[i] + displacements[i]) - refCoords[i])
  auto expectResults = [&](Span<Real3 const> results, int count) {
    EXPECT_LE(count, isize(displacements));
    EXPECT_LE(count, isize(results));
    EXPECT_LE(count, isize(refCoords));
    for (int i = 0; i < count; ++i) {
      Real3 expectedResult =
          transform.TransformPoint(refCoords[i] + displacements[i]) - refCoords[i];
      EXPECT_TRUE(NearEqual(expectedResult, results[i], kEpsilon));
    }
  };

  // zero points
  {
    DynamicArray<Real3> results;
    ArrayTransformDisplacements<kSingleThreaded>(
        Span<Real3>{results},
        Span<Real3 const>{displacements.data(), 0},
        Span<Real3 const>{refCoords.data(), 0},
        transform); // don't crash
  }

  // 1 point
  {
    DynamicArray<Real3> results;
    results.resize(2);
    results[1] = sentinel;
    ArrayTransformDisplacements<kSingleThreaded>(
        Span<Real3>{results.data(), 1},
        Span<Real3 const>{displacements.data(), 1},
        Span<Real3 const>{refCoords.data(), 1},
        transform);
    expectResults(results, 1);
    EXPECT_NEAR_EQ(sentinel, results[1]); // expect no change
  }

  // many points
  for (size_t count = 1; count < displacements.size(); ++count) {
    DynamicArray<Real3> results;
    results.resize(count + 1, sentinel);
    ArrayTransformDisplacements<kSingleThreaded>(
        Span<Real3>{results.data(), count},
        Span<Real3 const>{displacements.data(), count},
        Span<Real3 const>{refCoords.data(), count},
        transform);
    expectResults(results, (int)count);
    EXPECT_NEAR_EQ(sentinel, results[count]); // expect no change
  }

  // in-place
  {
    DynamicArray<Real3> results = displacements;
    ArrayTransformDisplacements<kSingleThreaded>(
        Span<Real3>{results}, Span<Real3 const>{results}, Span<Real3 const>{refCoords}, transform);
    expectResults(results, isize(displacements));
  }
}

TEST(ArrayUtils, ArrayTransformDisplacements) {
  TestArrayTransformDisplacements<false>();
  TestArrayTransformDisplacements<true>();
}

template <bool kSingleThreaded>
static void TestArrayRotateVectors() {
  // Generate several arbitrary points
  int constexpr kNumPoints = 101;
  DynamicArray<Real3> points;
  points.resize(kNumPoints);
  for (int i = 0; i < kNumPoints; ++i) {
    points[i] = Real3{(real)(i % 7), -1.23_r * (real)(i % 13), 2.34_r * (real)(i % 19)};
  }

  // Generate an arbitrary transform with both rotation and translation
  Quaternion const rotation = Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, 3_r}), kPI / 4_r);
  Real3 const sentinel{911_r, 911_r, 911_r};
  real constexpr kEpsilon = 1e-5_r;

  // Helper function verifies that:
  //  results[i] == rotation * points[i]; // whatever that may be
  auto expectResults = [&](Span<Real3 const> results, int count) {
    EXPECT_LE(count, isize(points));
    EXPECT_LE(count, isize(results));
    for (int i = 0; i < count; ++i) {
      Real3 expectedResult = rotation * points[i];
      EXPECT_TRUE(NearEqual(expectedResult, results[i], kEpsilon));
    }
  };

  // zero points
  {
    DynamicArray<Real3> results;
    ArrayRotateVectors<kSingleThreaded>(
        Span<Real3>{results}, Span<Real3 const>{points.data(), 0}, rotation); // don't crash
  }

  // 1 point
  {
    DynamicArray<Real3> results;
    results.resize(2);
    results[1] = sentinel;
    ArrayRotateVectors<kSingleThreaded>(
        Span<Real3>{results.data(), 1}, Span<Real3 const>{points.data(), 1}, rotation);
    expectResults(results, 1);
    EXPECT_NEAR_EQ(sentinel, results[1]); // expect no change
  }

  // many points
  for (size_t count = 1; count < points.size(); ++count) {
    DynamicArray<Real3> results;
    results.resize(count + 1, sentinel);
    ArrayRotateVectors<kSingleThreaded>(
        Span<Real3>{results.data(), count}, Span<Real3 const>{points.data(), count}, rotation);
    expectResults(results, (int)count);
    EXPECT_NEAR_EQ(sentinel, results[count]); // expect no change
  }

  // in-place
  {
    DynamicArray<Real3> results = points;
    ArrayRotateVectors<kSingleThreaded>(Span<Real3>{results}, Span<Real3 const>{results}, rotation);
    expectResults(results, isize(points));
  }
}

TEST(ArrayUtils, ArrayRotateVectors) {
  TestArrayRotateVectors<false>();
  TestArrayRotateVectors<true>();
}

// Expects all copies of a point in an array to be transformed with identical bits, whether they
// fall in a full SIMD batch, the tail, or a multithreaded partition.
// transform(singleThreaded, dst, src) transforms src into dst.
template <class TransformFn>
static void ExpectIndependentOfPosition(Real3 const& point, TransformFn const& transform) {
  int constexpr kBatchSize = Simd<real>::kSize;
  // Large enough that multithreaded partitions are not batch-aligned, so they have their own tails.
  int constexpr kLargeCount = 7 * 8 * 1024 + 1;
  auto check = [&](auto singleThreaded) {
    for (int base : {0, kLargeCount}) {
      for (int count = base + 1; count <= base + 2 * kBatchSize; ++count) {
        DynamicArray<Real3> const src(count, point);
        DynamicArray<Real3> dst(count);
        transform(singleThreaded, MakeSpan(dst), MakeConstSpan(src));
        EXPECT_EQ(count, std::ranges::count(dst, dst[0]))
            << "count=" << count << " singleThreaded=" << singleThreaded();
      }
    }
  };
  check(std::true_type{});
  TaskScheduler scheduler(Min(2, TaskScheduler::GetNumSupportedLogicalProcessors() - 1));
  check(std::false_type{});
}

TEST(ArrayUtils, ArrayTransformsIndependentOfPosition) {
  // Large values with full mantissas, so fused and unfused multiply-adds round differently.
  Real3 const point{1234.5678_r, -8765.4321_r, 3141.5927_r};
  Real3 const refPoint{-54321.987_r, 12345.678_r, 98765.432_r};
  Quaternion const rotation = Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, 3_r}), kPI / 4_r);
  Real3 const translation{1e5_r, -2e5_r, 3e5_r};
  TransformSRT const transformSRT{1.37_r, rotation, translation};
  TransformRT const transformRT{rotation, translation};

  ExpectIndependentOfPosition(
      point, [&](auto singleThreaded, Span<Real3> dst, Span<Real3 const> pts) {
        ArrayTransformPoints<singleThreaded>(dst, pts, transformSRT);
      });
  ExpectIndependentOfPosition(
      point, [&](auto singleThreaded, Span<Real3> dst, Span<Real3 const> pts) {
        DynamicArray<Real3> const refs(pts.size(), refPoint);
        ArrayTransformDisplacements<singleThreaded>(dst, pts, MakeConstSpan(refs), transformRT);
      });
  ExpectIndependentOfPosition(
      point, [&](auto singleThreaded, Span<Real3> dst, Span<Real3 const> pts) {
        ArrayRotateVectors<singleThreaded>(dst, pts, rotation);
      });
}

// Full batches and every tail must match the scalar MulAdd exactly. WebAssembly has no
// fused multiply-add instruction, so both paths are always unfused there.
TEST(ArrayUtils, ArrayTransformsMatchScalarReference) {
  // Full-mantissa values far from the origin, so fused and unfused multiply-adds round differently.
  std::mt19937 rng(5);
  std::uniform_real_distribution<real> unit(-1_r, 1_r);
  auto randomReal3 = [&](real scale) { return Real3{unit(rng), unit(rng), unit(rng)} * scale; };
  VMatrix4x4r matT;
  for (int row = 0; row < 4; ++row) {
    matT[row] = ToSimd(randomReal3(row < 3 ? 1_r : 32_r), 0_r);
  }
  auto rotate = [&](Real3 const& v) {
    Real3 result;
    for (int j = 0; j < 3; ++j) {
      result[j] = MulAdd(v[2], matT[2][j], MulAdd(v[0], matT[0][j], v[1] * matT[1][j]));
    }
    return result;
  };
  auto transform = [&](Real3 const& p) { return rotate(p) + ToReal3(matT[3]); };
  auto matches = [](Span<Real3 const> dst, Span<Real3 const> expected) {
    for (size_t i = 0; i < dst.size(); ++i) {
      for (int j = 0; j < 3; ++j) {
        if (dst[i][j] != expected[i][j]) {
          return testing::AssertionFailure() << "element " << i << ", component " << j;
        }
      }
    }
    return testing::AssertionSuccess();
  };

  // Cover full batches followed by every tail size.
  for (int count = 0; count < 3 * Simd<real>::kSize; ++count) {
    DynamicArray<Real3> src(count), refs(count), dst(count), expected(count);
    for (int i = 0; i < count; ++i) {
      src[i] = randomReal3(32_r);
      refs[i] = randomReal3(32_r);
    }

    for (int i = 0; i < count; ++i) {
      expected[i] = transform(src[i]);
    }
    ArrayTransformPoints_MatT<true>(MakeSpan(dst), MakeConstSpan(src), matT);
    EXPECT_TRUE(matches(dst, expected)) << "TransformPoints, count=" << count;

    for (int i = 0; i < count; ++i) {
      expected[i] = transform(src[i] + refs[i]) - refs[i];
    }
    ArrayTransformDisplacements_MatT<true>(
        MakeSpan(dst), MakeConstSpan(src), MakeConstSpan(refs), matT);
    EXPECT_TRUE(matches(dst, expected)) << "TransformDisplacements, count=" << count;

    for (int i = 0; i < count; ++i) {
      expected[i] = rotate(src[i]);
    }
    ArrayRotateVectors_MatT<true>(MakeSpan(dst), MakeConstSpan(src), matT);
    EXPECT_TRUE(matches(dst, expected)) << "RotateVectors, count=" << count;
  }
}

template <typename T>
static void TestMinMax() {
  // Cover every tail size more than once, for blocks of up to 64 elements (e.g. 4 x Vec16r).
  int constexpr kMaxCount = 129;
  for (int count = 1; count <= kMaxCount; ++count) {
    // Make each element the smallest and the largest in turn, so every SIMD lane is checked.
    for (int i = 0; i < count; ++i) {
      for (T const other : {T(-9), T(-5), T(5), T(9)}) {
        DynamicArray<T> values(count, other);
        auto const span = MakeConstSpan(values);

        T const min = other - T(7);
        values[i] = min;
        EXPECT_EQ(min, Min(span));
        EXPECT_EQ(std::pair(min, count == 1 ? min : other), MinMax(span));

        T const max = other + T(7);
        values[i] = max;
        EXPECT_EQ(max, Max(span));
        EXPECT_EQ(std::pair(count == 1 ? max : other, max), MinMax(span));
      }
    }
  }
}

TEST(ArrayUtils, MinMax) {
  TestMinMax<real>();
  TestMinMax<int>();
}

TEST(ArrayUtils, MaxAbs) {
  for (int sz : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33}) {
    DynamicArray<real> vec(sz, 0_r);
    EXPECT_EQ(0_r, MaxAbs(MakeConstSpan(vec)));
    for (int i = 0; i < sz; ++i) {
      for (int j = 0; j < sz; ++j) {
        if (i != j) {
          auto previ = vec[i];
          auto prevj = vec[j];
          // Introduce a small difference at index i
          vec[i] -= 0.1_r;
          EXPECT_NEAR_EQ(0.1_r, MaxAbs(MakeConstSpan(vec)));
          // Introduce a larger difference at index j
          vec[j] += 0.2_r;
          EXPECT_NEAR_EQ(0.2_r, MaxAbs(MakeConstSpan(vec)));
          // Revert
          vec[i] = previ;
          vec[j] = prevj;
          EXPECT_EQ(0_r, MaxAbs(MakeConstSpan(vec)));
        }
      }
    }
  }
}

template <int kStride>
static void TestMaxPackedVector3Norm() {
  // Cover every tail size more than once, for batches of up to 64 points (e.g. 4 x Vec16r).
  int constexpr kMaxCount = 129;
  std::mt19937 rng(123);
  std::uniform_real_distribution<real> dist(-1_r, 1_r);
  DynamicArray<real> values;
  for (int count = 0; count <= kMaxCount; ++count) {
    values.resize(count * kStride);
    for (int i = 0; i < count * kStride; ++i) {
      // Extra components beyond the 3D vector must be ignored.
      values[i] = (i % kStride < 3) ? dist(rng) : 1000_r;
    }
    // Make each point the largest in turn, so every SIMD lane, including tail lanes, is checked.
    for (int iMax = 0; iMax < count; ++iMax) {
      DynamicArray<real> modified = values;
      modified[iMax * kStride + 0] = 2_r;
      modified[iMax * kStride + 1] = -3_r;
      modified[iMax * kStride + 2] = 6_r;
      EXPECT_NEAR_EQ(7_r, MaxPackedVector3Norm<kStride>(MakeConstSpan(modified)))
          << "count=" << count << " iMax=" << iMax;
    }
  }
}

TEST(ArrayUtils, MaxPackedVector3Norm) {
  EXPECT_EQ(0_r, MaxPackedVector3Norm<3>({}));
  EXPECT_EQ(0_r, MaxPackedVector3Norm<4>({}));

  std::array<real, 9> const packed3 = {1_r, 2_r, 2_r, 0_r, 0_r, 0_r, 3_r, -4_r, 0_r};
  EXPECT_NEAR_EQ(5_r, MaxPackedVector3Norm<3>(MakeConstSpan(packed3)));

  std::array<real, 8> const packed4 = {1_r, 2_r, 2_r, 1000_r, 3_r, -4_r, 0_r, -1000_r};
  EXPECT_NEAR_EQ(5_r, MaxPackedVector3Norm<4>(MakeConstSpan(packed4)));

  TestMaxPackedVector3Norm<3>();
  TestMaxPackedVector3Norm<4>();
  TestMaxPackedVector3Norm<5>();
}

TEST(ArrayUtils, HSum) {
  ColumnVector<real> values(256);
  values.SetRandom(123, -1_r, 1_r);
  real expectedSum = 0_r;
  EXPECT_NEAR_EQ(expectedSum, HSum(Span<real const>{})); // empty span
  for (size_t i = 0; i < values.size(); ++i) {
    expectedSum += values[i];
    auto reportedSum = HSum(Span<real const>{values.data(), i + 1});
    auto tolerance = kDefaultNearEqualEpsilon<real> * i; // Increases with i
    EXPECT_NEAR_TOL(expectedSum, reportedSum, tolerance);
  }
}

TEST(ArrayUtils, ArgSort) {
  {
    // Already sorted array
    DynamicArray<int> data = {1, 2, 3, 4, 5};
    auto result = ArgSort(MakeConstSpan(data));
    EXPECT_SPAN_EQ(result, (DynamicArray<size_t>{0, 1, 2, 3, 4}));
  }

  {
    // Reverse sorted array
    DynamicArray<int> data = {5, 4, 3, 2, 1};
    auto result = ArgSort(MakeConstSpan(data));
    EXPECT_SPAN_EQ(result, (DynamicArray<size_t>{4, 3, 2, 1, 0}));
  }

  {
    // Array with negative numbers
    DynamicArray<int> data = {-10, 0, 5, -3, 2};
    auto result = ArgSort(MakeConstSpan(data));
    EXPECT_SPAN_EQ(result, (DynamicArray<size_t>{0, 3, 1, 4, 2}));
  }

  {
    // Empty array
    DynamicArray<int> data = {};
    auto result = ArgSort(MakeConstSpan(data));
    EXPECT_TRUE(result.empty());
  }

  {
    // Single-element array
    DynamicArray<int> data = {42};
    auto result = ArgSort(MakeConstSpan(data));
    EXPECT_SPAN_EQ(result, (DynamicArray<size_t>{0}));
  }

  {
    // Large randomly shuffled array
    DynamicArray<int> data(100000);
    std::iota(data.begin(), data.end(), 0);
    std::mt19937 rng(42); // Fixed seed for reproducibility
    std::shuffle(data.begin(), data.end(), rng);

    auto result = ArgSort(MakeConstSpan(data));

    // Reconstruct the data in sorted order using argsort result
    // This should yield a sorted sequence from the shuffled input
    DynamicArray<int> sorted;
    sorted.reserve(data.size());
    for (auto idx : result) {
      sorted.push_back(data[idx]);
    }
    EXPECT_TRUE(std::ranges::is_sorted(sorted));

    // Check that result is a valid permutation: no duplicates or missing indices
    DynamicArray<size_t> expected(result.size());
    std::iota(expected.begin(), expected.end(), 0);
    std::ranges::sort(result);
    EXPECT_SPAN_EQ(result, expected);
  }
}

TEST(ArrayUtils, InversePermutation) {
  std::vector<int> const perm = {2, 0, 3, 1};
  EXPECT_SPAN_EQ(InversePermutation(perm), (DynamicArray<int>{1, 3, 0, 2}));
  EXPECT_TRUE(InversePermutation({}).empty());
}

TEST(ArrayUtils, SortAndRemoveDuplicates) {
  {
    DynamicArray<int> v{1, 2, 3, 4};
    DynamicArray<int> const expected{1, 2, 3, 4};
    SortAndRemoveDuplicates(v);
    EXPECT_SPAN_EQ(v, expected);
  }

  {
    DynamicArray<int> v{3, 1, 2, 2, 3, 1};
    DynamicArray<int> const expected{1, 2, 3};
    SortAndRemoveDuplicates(v);
    EXPECT_SPAN_EQ(v, expected);
  }

  {
    DynamicArray<int> v{7, 7, 7, 7, 7};
    DynamicArray<int> const expected{7};
    SortAndRemoveDuplicates(v);
    EXPECT_SPAN_EQ(v, expected);
  }

  {
    DynamicArray<int> v{};
    DynamicArray<int> const expected{};
    SortAndRemoveDuplicates(v);
    EXPECT_SPAN_EQ(v, expected);
  }

  {
    DynamicArray<std::string> v{"b", "a", "a", "c", "b"};
    DynamicArray<std::string> const expected{"a", "b", "c"};
    SortAndRemoveDuplicates(v);
    EXPECT_SPAN_EQ(v, expected);
  }
}

TEST(ArrayUtils, IsUnique) {
  auto const isUnique = [](DynamicArray<int> const& v) { return IsUnique(MakeConstSpan(v)); };
  EXPECT_TRUE(isUnique({}));
  EXPECT_TRUE(isUnique({3}));
  EXPECT_TRUE(isUnique({-1, 0, 2, 5}));
  EXPECT_TRUE(isUnique({5, 2, 0, -1}));
  EXPECT_TRUE(isUnique({0, 2, 1, 3}));
  EXPECT_FALSE(isUnique({0, 1, 1, 2}));
  EXPECT_FALSE(isUnique({0, 1, 2, 0}));

  // Test descending arrays up to a size that needs several hash set sizes, without duplicates and
  // with every element replaced by an earlier one.
  for (int size = 2; size <= 200; ++size) {
    DynamicArray<int> array(size);
    std::iota(array.begin(), array.end(), -100);
    std::ranges::reverse(array);
    EXPECT_TRUE(isUnique(array));
    for (int i = 1; i < size; ++i) {
      int const element = std::exchange(array[i], array[i / 2]);
      EXPECT_FALSE(isUnique(array));
      array[i] = element;
    }
  }
}

TEST(ArrayUtils, IsFinite) {
  using Limits = std::numeric_limits<real>;
  constexpr int kMaxTestSize = 10 * Simd<real>::kSize;
  DynamicArray<real> array{
      Limits::min(), -Limits::min(), Limits::max(), -Limits::max(), Limits::denorm_min(), 0_r};
  while (isize(array) <= kMaxTestSize) {
    array.push_back(static_cast<real>(array.size()));
  }

  // Test every size with non-finite values at every index, in spans with a non-default size type.
  // An infinity right after the span must not count.
  for (int size = 0; size <= kMaxTestSize; ++size) {
    Span<real, int> const span{array.data(), size};
    real const valueAfterSpan = std::exchange(array[size], Limits::infinity());
    EXPECT_TRUE(IsFinite(span));
    for (real& x : span) {
      real const finiteValue = x;
      for (real const value :
           {Limits::infinity(),
            -Limits::infinity(),
            Limits::quiet_NaN(),
            Limits::signaling_NaN()}) {
        x = value;
        EXPECT_FALSE(IsFinite(span));
      }
      x = finiteValue;
    }
    array[size] = valueAfterSpan;
  }

  // Test nested NdArrays.
  Matrix3x3r matrices[2] = {};
  Span<Matrix3x3r const, int> const matrixSpan{matrices, 2};
  EXPECT_TRUE(IsFinite(matrixSpan));
  matrices[1][2][2] = Limits::infinity();
  EXPECT_FALSE(IsFinite(matrixSpan));

  // Test a type without SIMD support.
  DynamicArray<TransformRT> transformArray(3, TransformRT{});
  EXPECT_TRUE(IsFinite(MakeSpan(transformArray)));
  transformArray[0].SetTranslation(Real3{0_r, 0_r, Limits::infinity()});
  EXPECT_FALSE(IsFinite(MakeSpan(transformArray)));
}

TEST(ArrayUtils, Fill) {
  auto testFill = [](size_t sz, auto const& value, auto const& sentinel) {
    using T = std::remove_const_t<std::decay_t<decltype(value)>>;
    DynamicArray<T> arr(sz + 1, sentinel);
    auto span = Span{arr.data(), sz};
    Fill(span, value);
    for (auto const& x : span) {
      EXPECT_EQ(value, x);
    }
    EXPECT_EQ(sentinel, arr[sz]); // no change
  };

  for (size_t sz = 0; sz < 20; ++sz) {
    // real (4 or 8 bytes) uses std::fill
    testFill(sz, 42_r, 911_r);

    // int (4 bytes) uses std::fill
    testFill(sz, 42, 911);

    // NdArray<real, 3> is 12 or 24 bytes, uses NdArray specialization
    testFill(sz, Real3{1_r, 2_r, 3_r}, Real3{911_r, 911_r, 911_r});

    // NdArray<int, 4> is 16 bytes, uses NdArray specialization
    testFill(sz, Int4{1, 2, 3, 4}, Int4{911, 911, 911, 911});

    // std::array<uint8_t, 3> is 3 bytes, uses std::fill
    testFill(sz, std::array<uint8_t, 3>{1, 2, 3}, std::array<uint8_t, 3>{42, 42, 42});

    // std::array<uint8_t, 4> is 4 bytes, uses specialization for trivially copyable types
    testFill(sz, std::array<uint8_t, 4>{1, 2, 3, 4}, std::array<uint8_t, 4>{42, 42, 42, 42});

    // std::array<real, 6> is 24 or 48 bytes, uses specialization for trivially copyable types
    testFill(
        sz,
        std::array<real, 6>{1_r, 2_r, 3_r, 4_r, 5_r, 6_r},
        std::array<real, 6>{911_r, 911_r, 911_r, 911_r, 911_r, 911_r});

    // std::string is not trivially copyable, uses std::fill
    testFill(sz, std::string("woot"), std::string("nope"));
  }
}
