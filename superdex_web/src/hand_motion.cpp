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

#include "hand_motion.h"

#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/quaternion_utils.h>

#include <algorithm>
#include <array>

namespace superdex::web {

namespace {

using mochi::real;
using mochi::Real3;

// Joint positions of the OpenXR right hand bot from recordings of a tracked hand opening and
// closing, and pinching: thumb (spherical, 2 revolute), index, middle and
// ring fingers (spherical, 2 revolute each), little finger (revolute, spherical, 2 revolute).
constexpr int kNumJoints = 26;
constexpr std::array<real, kNumJoints> kOpen = {
    0.32_r, 0.02_r, -0.09_r, 0.16_r, -0.22_r, 0.23_r, 0.19_r, -0.02_r, 0.07_r,
    0.07_r, 0.22_r, -0.03_r, 0.00_r, 0.04_r,  0.08_r, 0.19_r, 0.01_r,  0.00_r,
    0.04_r, 0.05_r, 0.00_r,  0.18_r, -0.14_r, 0.02_r, 0.04_r, 0.04_r};
constexpr std::array<real, kNumJoints> kFist = {
    -0.22_r, 0.18_r,  0.09_r,  0.86_r,  0.62_r, -0.90_r, -0.07_r, -0.01_r, 1.87_r,
    1.32_r,  -1.12_r, -0.06_r, -0.04_r, 1.79_r, 1.42_r,  -1.20_r, 0.00_r,  0.01_r,
    1.73_r,  1.25_r,  0.00_r,  -1.30_r, 0.01_r, -0.05_r, 1.63_r,  1.14_r};
constexpr std::array<real, kNumJoints> kPinch = {
    -0.07_r, 0.18_r,  0.04_r,  0.80_r, 0.54_r,  -0.61_r, -0.05_r, 0.00_r, 1.27_r,
    0.77_r,  -0.15_r, -0.04_r, 0.00_r, 0.47_r,  0.30_r,  0.07_r,  0.07_r, 0.00_r,
    0.37_r,  0.21_r,  0.00_r,  0.33_r, -0.04_r, 0.02_r,  0.26_r,  0.10_r};
// How far the thumb's metacarpal joint (a rotation vector) turns to turn the thumb out of the
// palm's plane, the way a hand opens to take a cylinder from the side.
constexpr std::array<real, 3> kThumbOut = {-0.6_r, 0.8_r, 0_r};

// The OpenXR wrist frame: the fingers point along -Z and the back of the hand faces +Y.
mochi::Quaternion WristRotation(Real3 const& fingers, Real3 const& back) {
  Real3 const z = -mochi::Normalize(fingers);
  Real3 const y = mochi::Normalize(back - mochi::Dot(back, z) * z);
  Real3 const x = mochi::Cross(y, z);
  mochi::Matrix3x3r rotation;
  for (int i = 0; i < 3; ++i) {
    rotation[i][0] = x[i];
    rotation[i][1] = y[i];
    rotation[i][2] = z[i];
  }
  return mochi::QuaternionFromMatrix(rotation);
}

void Pose(HandKey const& key, TrackedHand& outHand) {
  outHand.worldFromWrist = mochi::TransformRT(WristRotation(key.fingers, key.back), key.wrist);
  outHand.joints.resize(kNumJoints);
  for (int i = 0; i < kNumJoints; ++i) {
    outHand.joints[i] =
        kOpen[i] + key.grip * (kFist[i] - kOpen[i]) + key.pinch * (kPinch[i] - kOpen[i]);
  }
  for (int i = 0; i < static_cast<int>(kThumbOut.size()); ++i) {
    outHand.joints[i] += key.thumbOut * kThumbOut[i];
  }
}

} // namespace

HandMotion::HandMotion(std::vector<HandKey> keys) : _keys(std::move(keys)) {
  std::stable_sort(_keys.begin(), _keys.end(), [](HandKey const& a, HandKey const& b) {
    return a.time < b.time;
  });
}

void HandMotion::Sample(double time, TrackedHand& outHand) const {
  if (_keys.empty()) {
    return;
  }
  auto const next = std::upper_bound(
      _keys.begin(), _keys.end(), time, [](double t, HandKey const& key) { return t < key.time; });
  if (next == _keys.begin() || next == _keys.end()) {
    Pose(next == _keys.end() ? _keys.back() : _keys.front(), outHand);
    return;
  }
  HandKey const& a = *(next - 1);
  HandKey const& b = *next;
  // Eased in and out, as a hand moves from one pose to the next.
  double const u = (time - a.time) / (b.time - a.time);
  real const s = static_cast<real>(u * u * (3.0 - 2.0 * u));
  HandKey key;
  key.wrist = a.wrist + s * (b.wrist - a.wrist);
  key.grip = a.grip + s * (b.grip - a.grip);
  key.pinch = a.pinch + s * (b.pinch - a.pinch);
  key.thumbOut = a.thumbOut + s * (b.thumbOut - a.thumbOut);
  Pose(key, outHand);
  outHand.worldFromWrist = mochi::TransformRT(
      mochi::Slerp(WristRotation(a.fingers, a.back), WristRotation(b.fingers, b.back), s),
      key.wrist);
}

double HandMotion::GetDuration() const {
  return _keys.empty() ? 0.0 : _keys.back().time;
}

} // namespace superdex::web
