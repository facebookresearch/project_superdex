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

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/precise_transform_rt.h>
#include <mochi_core/utils/transform_rt.h>

#include <limits>

using namespace mochi;

// The relative pose of two poses far from the origin keeps the precision of their offset, not of
// their distance from the origin.
TEST(PreciseTransformRT, FarFromOrigin) {
  // RotateNormalized keeps double precision for far vectors, though the quarter turn isn't unit:
  // its x and w are equal, so it is exact once normalized.
  Quaternion const quarterX{0.5_r * kSqrt2, 0_r, 0_r, 0.5_r * kSqrt2};
  EXPECT_LT(
      Norm(
          RotateNormalized(quarterX, Double3{0.0, 65536.0001, 0.0}) -
          Double3{0.0, 0.0, 65536.0001}),
      1e-9);

  // Translations with detail below the float spacing at 1000 m.
  PreciseTransformRT const a{
      .rotation = Quaternion::FromRotationVector(Real3{0.3_r, -0.2_r, 0.5_r}),
      .translation = Double3{1000.3000001, -999.7000002, 1000.1000003}};
  PreciseTransformRT const b{
      .rotation = Quaternion::FromRotationVector(Real3{-0.1_r, 0.4_r, 0.2_r}),
      .translation = Double3{1000.6000005, -1000.1000007, 1000.3000009}};
  Double3 const offset = b.translation - a.translation;
  EXPECT_EQ((TransformRT{b.rotation, StaticCast<Real3>(offset)}), ToTransformRT(b, a.translation));

  // The relative translation doesn't round, and the rotation is unit and rounds once. Composing it
  // in real would double the error at the point.
  PreciseTransformRT const aInvB = InvertAndCompose(a, b);
  EXPECT_LT(Norm(a.TransformPoint(aInvB.translation) - b.translation), 1e-9);
  EXPECT_LT(Norm(a.TransformPointInverse(b.translation) - aInvB.translation), 1e-9);
  EXPECT_NEAR_TOL(1_r, Norm(aInvB.rotation), 4_r * std::numeric_limits<real>::epsilon());
  Double3 const p{0.3, -0.5, 0.4};
  EXPECT_LT(
      Norm(a.TransformPoint(aInvB.TransformPoint(p)) - b.TransformPoint(p)),
      0.13 * std::numeric_limits<real>::epsilon() + 1e-12);
}
