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

// Fuzz tests of the bounds that let DiffIk skip exact work without changing its rows.

#include <superdex/control/collision_geometry.h>
#include <superdex/control/diff_ik.h>
#include <superdex/control/jerk_diff_ik.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>

namespace superdex::control {
namespace {

constexpr int32_t kCases = 10000;

Eigen::Vector3d RandomVector(std::mt19937_64& random, double scale) {
  std::uniform_real_distribution<double> uniform(-scale, scale);
  return {uniform(random), uniform(random), uniform(random)};
}

/* Capsules (or spheres, a third of them) with lengths and radii from 0 to 0.2 m, within 0.5 m. */
SweptSphere RandomCapsule(std::mt19937_64& random) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  Eigen::Vector3d const start = RandomVector(random, 0.5);
  Eigen::Vector3d const end =
      unit(random) < 1.0 / 3.0 ? start : Eigen::Vector3d(start + RandomVector(random, 0.2));
  return {.start = start, .end = end, .radius = 0.2 * unit(random)};
}

double Extent(SweptSphere const& capsule) {
  return 0.5 * (capsule.end - capsule.start).norm() + capsule.radius;
}

TEST(CollisionBoundsTest, SweptSphereBoundsNeverExceedTheDistance) {
  std::mt19937_64 random(7);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  int32_t tight = 0;
  for (int32_t index = 0; index < kCases; ++index) {
    SweptSphere const a = RandomCapsule(random);
    SweptSphere const b = RandomCapsule(random);
    double const distance = PrimitiveDistanceBetween(a, b, Eigen::Vector3d::UnitX()).distance;
    double const bound = SweptSphereDistanceBound(
        0.5 * (a.start + a.end), Extent(a), 0.5 * (b.start + b.end), Extent(b));
    ASSERT_LE(bound, distance + 1e-12) << "case " << index;
    tight += bound > distance - 0.01 ? 1 : 0;
  }
  EXPECT_GT(tight, kCases / 20);
}

TEST(CollisionBoundsTest, SweptSphereBoxBoundsNeverExceedTheDistance) {
  std::mt19937_64 random(11);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (int32_t index = 0; index < kCases; ++index) {
    SweptSphere const capsule = RandomCapsule(random);
    Eigen::Quaterniond rotation(
        unit(random) - 0.5, unit(random) - 0.5, unit(random) - 0.5, unit(random) - 0.5);
    rotation.normalize();
    OrientedBox const box{
        .center = RandomVector(random, 0.3),
        .rotation = rotation.toRotationMatrix(),
        .halfExtents = Eigen::Vector3d(
            0.01 + 0.3 * unit(random), 0.01 + 0.3 * unit(random), 0.01 + 0.3 * unit(random))};
    double const distance = SweptSphereBoxDistance(capsule, box).distance;
    double const bound =
        SweptSphereBoxDistanceBound(0.5 * (capsule.start + capsule.end), Extent(capsule), box);
    ASSERT_LE(bound, distance + 1e-12) << "case " << index;
  }
}

/* JerkDiffIk's Admitted (the exact answer from the pair's rate r). */
bool Admitted(
    Eigen::VectorXd const& rate,
    double gap,
    double closing,
    double w,
    DiffIkJerkConfig const& jerk) {
  if (closing <= 0.0) {
    return false;
  }
  double const scale = 0.5 * jerk.brakingScale;
  double const aBrake = scale * rate.cwiseAbs().dot(jerk.maxAcceleration);
  double const jBrake = scale * rate.cwiseAbs().dot(jerk.maxJerk);
  if (!(aBrake > 0.0) || !(jBrake > 0.0)) {
    return true;
  }
  double const distance = closing * closing / (2.0 * aBrake) + closing * aBrake / (2.0 * jBrake) +
      aBrake / (2.0 * w * w) + jerk.fastApproachMargin;
  return gap <= distance;
}

TEST(CollisionBoundsTest, BoundedBrakingAdmissionGivesTheExactAnswerOrNone) {
  // Rates perturbed by up to the promised 1e-12 scale, gaps from far off to right at the braking
  // distance: a decided answer is always Admitted's.
  std::mt19937_64 random(13);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  constexpr Eigen::Index kJoints = 14;
  DiffIkJerkConfig jerk;
  jerk.maxAcceleration = Eigen::VectorXd::Constant(kJoints, 1.0);
  jerk.maxJerk = Eigen::VectorXd::Constant(kJoints, 1.0);
  Eigen::VectorXd rate(kJoints);
  Eigen::VectorXd scale(kJoints);
  Eigen::VectorXd estimate(kJoints);
  int32_t decided = 0;
  for (int32_t index = 0; index < kCases; ++index) {
    for (Eigen::Index joint = 0; joint < kJoints; ++joint) {
      jerk.maxAcceleration[joint] = 1.0 + 20.0 * unit(random);
      jerk.maxJerk[joint] = 50.0 + 5000.0 * unit(random);
      rate[joint] = unit(random) < 0.3 ? 0.0 : 2.0 * (unit(random) - 0.5);
      scale[joint] = std::abs(rate[joint]) + 2.0 * unit(random);
      estimate[joint] = rate[joint] + (2.0 * unit(random) - 1.0) * 1e-12 * scale[joint];
    }
    jerk.brakingScale = 0.2 + 0.8 * unit(random);
    jerk.fastApproachMargin = 0.01 * unit(random);
    double const w = 5.0 + 20.0 * unit(random);
    double const closing = unit(random) < 0.05 ? 0.0 : 2.0 * unit(random);
    // The exact braking distance, then a gap around it: half of the cases within 1e-5 of it.
    double const half = 0.5 * jerk.brakingScale;
    double const aBrake = half * rate.cwiseAbs().dot(jerk.maxAcceleration);
    double const jBrake = half * rate.cwiseAbs().dot(jerk.maxJerk);
    double const reach = aBrake > 0.0 && jBrake > 0.0 ? closing * closing / (2.0 * aBrake) +
            closing * aBrake / (2.0 * jBrake) + aBrake / (2.0 * w * w) + jerk.fastApproachMargin
                                                      : 1.0;
    double const gap = unit(random) < 0.5 ? reach * (1.0 + 2e-5 * (unit(random) - 0.5))
                                          : reach * 4.0 * unit(random);
    std::optional<bool> const answer =
        BoundedBrakingAdmission(estimate, scale, gap, closing, w, jerk);
    if (answer) {
      ++decided;
      ASSERT_EQ(*answer, Admitted(rate, gap, closing, w, jerk)) << "case " << index;
    }
  }
  // Away from the braking distance the bounds decide.
  EXPECT_GT(decided, kCases * 4 / 10);
}

} // namespace
} // namespace superdex::control
