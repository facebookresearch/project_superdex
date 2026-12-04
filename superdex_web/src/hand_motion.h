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

#include <mochi_core/utils/transform_rt.h>
#include <superdex_physics.h>

#include <vector>

namespace superdex::web {

/* @brief A tracked right hand, as a hand-tracking headset reports it: the wrist in the world and
 * the joint positions of the OpenXR hand bot (`bots/hands/openxr`), whose links are the OpenXR
 * hand joints. */
struct TrackedHand {
  mochi::TransformRT worldFromWrist = mochi::TransformRT::Identity();
  /* @brief The bot's joint positions [rad], root excluded: a rotation vector for each spherical
   * joint, an angle for each revolute joint. */
  std::vector<mochi::real> joints;
};

/* @brief A key of scripted hand motion: where the wrist is and how the hand is shaped. */
struct HandKey {
  double time = 0.0; // [s]
  mochi::Real3 wrist = {}; // [m]
  /* @brief Where the fingers point and where the back of the hand faces, in the world. */
  mochi::Real3 fingers = {1_r, 0_r, 0_r};
  mochi::Real3 back = {0_r, 0_r, 1_r};
  /* @brief How far the hand closes into a fist, and into a pinch of the thumb and index finger:
   * 0 is open, 1 closed. */
  mochi::real grip = 0_r;
  mochi::real pinch = 0_r;
  /* @brief How far the thumb is turned out of the palm's plane, toward where the palm faces, so
   * that it can close on what the fingers wrap around: 0 as in the open hand, 1 turned out. */
  mochi::real thumbOut = 0_r;
};

/* @brief Tracked hand motion scripted by keys and eased between them. A hand's shape blends an
 * open hand, a fist and a pinch, each recorded from a tracked hand, with its thumb turned out. */
class HandMotion {
 public:
  HandMotion() = default;
  explicit HandMotion(std::vector<HandKey> keys);

  /* @brief The tracked hand at @p time [s]: the first key before the first, the last after the
   * last. */
  void Sample(double time, TrackedHand& outHand) const;

  /* @brief The time of the last key [s]. */
  [[nodiscard]] double GetDuration() const;

  [[nodiscard]] bool IsEmpty() const {
    return _keys.empty();
  }

 private:
  std::vector<HandKey> _keys;
};

} // namespace superdex::web
