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

#include "sensors/rotation_6d.h"

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/matrix_utils.h>
#include <mochi_core/utils/quaternion.h>
#include <mochi_core/utils/quaternion_utils.h>
#include <mochi_core/utils/rand_utils.h>

#include <gtest/gtest.h>

#include <array>
#include <initializer_list>
#include <limits>

using namespace mochi;
using namespace superdex::lab;

namespace {

real constexpr kTol = 100_r * std::numeric_limits<real>::epsilon();

// A matrix no 6D rotation maps to, to check that a refusal leaves the output as it was.
Matrix3x3r const kUntouched{Real3{9_r, 9_r, 9_r}, Real3{9_r, 9_r, 9_r}, Real3{9_r, 9_r, 9_r}};

// Rotations about the coordinate axes and an oblique one, by `angle` [rad].
std::array<Quaternion, 4> AboutAxes(real angle) {
  return {
      Quaternion::FromAxisAngle(kReal3XAxis, angle),
      Quaternion::FromAxisAngle(kReal3YAxis, angle),
      Quaternion::FromAxisAngle(kReal3ZAxis, angle),
      Quaternion::FromAxisAngle(Normalize(Real3{1_r, 2_r, -3_r}), angle)};
}

Quaternion RandomRotation(mochi_default_random_engine& rng) {
  Real3 axis{};
  SetRandom(rng, -1_r, 1_r, axis);
  return Quaternion::FromAxisAngle(Normalize(axis), RandomUniformValue(rng, -kPI, kPI));
}

// The matrix of a 6D rotation, which the test expects to exist.
Matrix3x3r MatrixOf(Real6 const& rotation6d) {
  Matrix3x3r matrix = kUntouched;
  EXPECT_TRUE(MatrixFromRotation6d(rotation6d, matrix));
  return matrix;
}

// Whether `rotation6d` is refused, leaving the output unchanged.
bool Refused(Real6 const& rotation6d) {
  Matrix3x3r matrix = kUntouched;
  bool const accepted = MatrixFromRotation6d(rotation6d, matrix);
  return !accepted && matrix == kUntouched;
}

// Expects the matrix of `q` back from its 6D representation.
void ExpectRoundTrip(Quaternion const& q) {
  Matrix3x3r const matrix = ToMatrix3x3(q);
  EXPECT_NEAR_TOL(MatrixOf(Rotation6dFromMatrix(matrix)), matrix, kTol);
}

} // namespace

static_assert(Rotation6dFromMatrix(kSecondOrderIdentity) == Real6{1_r, 0_r, 0_r, 0_r, 1_r, 0_r});

TEST(Rotation6dTest, IsTheFirstTwoRowsRowMajor) {
  // A quarter turn about z maps x to y and y to -x.
  Matrix3x3r const quarterTurn = ToMatrix3x3(Quaternion::RotationZ(0.5_r * kPI));

  Real6 const rotation6d = Rotation6dFromMatrix(quarterTurn);

  EXPECT_NEAR_TOL(rotation6d, (Real6{0_r, -1_r, 0_r, 1_r, 0_r, 0_r}), kTol);
  EXPECT_NEAR_TOL(MatrixOf(rotation6d), quarterTurn, kTol);
}

TEST(Rotation6dTest, RoundTripsRandomRotations) {
  auto rng = RandomGenerator(42);
  for (int i = 0; i < 1000; ++i) {
    SCOPED_TRACE(i);
    ExpectRoundTrip(RandomRotation(rng));
  }
}

TEST(Rotation6dTest, GivesOrthonormalRightHandedMatrices) {
  auto rng = RandomGenerator(7);
  for (int i = 0; i < 1000; ++i) {
    SCOPED_TRACE(i);
    Real6 rotation6d{};
    SetRandom(rng, -1_r, 1_r, rotation6d);

    Matrix3x3r const matrix = MatrixOf(rotation6d);

    EXPECT_NEAR_TOL(Dot(matrix, Transpose(matrix)), kSecondOrderIdentity, kTol);
    EXPECT_NEAR_TOL(Det(matrix), 1_r, kTol);
    EXPECT_NEAR_TOL(matrix[0], Normalize(Real3{rotation6d[0], rotation6d[1], rotation6d[2]}), kTol);
  }
}

TEST(Rotation6dTest, KeepsTheFirstRowsDirectionAndOrthogonalizesTheSecond) {
  EXPECT_NEAR_TOL(MatrixOf({2_r, 0_r, 0_r, 1_r, 3_r, 0_r}), kSecondOrderIdentity, kTol);
  Matrix3x3r const expected{Real3{0_r, 0_r, 1_r}, Real3{0_r, 1_r, 0_r}, Real3{-1_r, 0_r, 0_r}};
  EXPECT_NEAR_TOL(MatrixOf({0_r, 0_r, 5_r, 0_r, 4_r, 4_r}), expected, kTol);
}

TEST(Rotation6dTest, IgnoresPositiveRowScales) {
  auto rng = RandomGenerator(3);
  // Large scales overflow when squared in single precision unless the rows are scaled first.
  std::array<real, 6> const scales = {1e-5_r, 1e-3_r, 0.5_r, 7_r, 1e3_r, 1e20_r};
  for (int i = 0; i < 10; ++i) {
    Matrix3x3r const matrix = ToMatrix3x3(RandomRotation(rng));
    Real6 const rotation6d = Rotation6dFromMatrix(matrix);
    for (real const scale0 : scales) {
      for (real const scale1 : scales) {
        Real6 scaled = rotation6d;
        for (int k = 0; k < 3; ++k) {
          scaled[k] *= scale0;
          scaled[3 + k] *= scale1;
        }

        EXPECT_NEAR_TOL(MatrixOf(scaled), matrix, kTol) << scale0 << " " << scale1;
      }
    }
  }
}

TEST(Rotation6dTest, RefusesAZeroRow) {
  EXPECT_TRUE(Refused({0_r, 0_r, 0_r, 0_r, 1_r, 0_r}));
  EXPECT_TRUE(Refused({1_r, 0_r, 0_r, 0_r, 0_r, 0_r}));
}

TEST(Rotation6dTest, AcceptsTinyRows) {
  real constexpr kTiny = std::numeric_limits<real>::min();
  EXPECT_NEAR_TOL(MatrixOf({kTiny, 0_r, 0_r, 0_r, kTiny, 0_r}), kSecondOrderIdentity, kTol);
}

TEST(Rotation6dTest, RefusesParallelRows) {
  EXPECT_TRUE(Refused({1_r, 0_r, 0_r, 2_r, 0_r, 0_r}));
  EXPECT_TRUE(Refused({1_r, 0_r, 0_r, -3_r, 0_r, 0_r}));
  EXPECT_TRUE(Refused({1_r, 2_r, 3_r, 2_r, 4_r, 6_r}));
  // Nearly parallel: the sine of the rows' angle is at most kRotation6dMinSine.
  EXPECT_TRUE(Refused({1_r, 0_r, 0_r, 1_r, 0.5_r * kRotation6dMinSine, 0_r}));
  EXPECT_TRUE(Refused({1_r, 0_r, 0_r, -1_r, 0_r, 0.9_r * kRotation6dMinSine}));
}

TEST(Rotation6dTest, GivesOrthonormalMatricesForNearlyParallelRows) {
  auto rng = RandomGenerator(11);
  for (int i = 0; i < 100; ++i) {
    SCOPED_TRACE(i);
    // Oblique rows, so that the second row's part along the first leaves rounding error.
    Matrix3x3r const frame = ToMatrix3x3(RandomRotation(rng));
    for (real const tilt : {2_r, 4_r, 10_r, 100_r}) {
      SCOPED_TRACE(tilt);
      Real3 const row1 = frame[0] + tilt * kRotation6dMinSine * frame[1];
      Real6 const rotation6d{frame[0][0], frame[0][1], frame[0][2], row1[0], row1[1], row1[2]};

      Matrix3x3r const matrix = MatrixOf(rotation6d);

      EXPECT_NEAR_TOL(Dot(matrix, Transpose(matrix)), kSecondOrderIdentity, kTol);
      EXPECT_NEAR_TOL(Det(matrix), 1_r, kTol);
      EXPECT_NEAR_TOL(matrix[0], frame[0], kTol);
      EXPECT_NEAR_TOL(matrix[1], frame[1], kRotation6dMinSine);
    }
  }
}

TEST(Rotation6dTest, RefusesNonFiniteValues) {
  real constexpr kNaN = std::numeric_limits<real>::quiet_NaN();
  EXPECT_TRUE(Refused({kNaN, 0_r, 0_r, 0_r, 1_r, 0_r}));
  EXPECT_TRUE(Refused({5_r, kNaN, 3_r, 0_r, 1_r, 0_r}));
  EXPECT_TRUE(Refused({1_r, 0_r, 0_r, 0_r, 1_r, kNaN}));
  EXPECT_TRUE(Refused({kInf, 0_r, 0_r, 0_r, 1_r, 0_r}));
  EXPECT_TRUE(Refused({1_r, 0_r, 0_r, 0_r, -kInf, 0_r}));
}

TEST(Rotation6dTest, RecoversRotationsNearIdentityAndHalfTurns) {
  for (real const angle : {0_r, 1e-8_r, 1e-6_r, 1e-4_r, kPI - 1e-4_r, kPI - 1e-6_r, kPI}) {
    SCOPED_TRACE(angle);
    for (Quaternion const& q : AboutAxes(angle)) {
      ExpectRoundTrip(q);
    }
  }
}
