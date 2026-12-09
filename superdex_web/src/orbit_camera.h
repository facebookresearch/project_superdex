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

#include <superdex_physics.h>

#include <cmath>

namespace superdex::web {

/* @brief The camera orbits a target point; yaw is about Z, from X, and pitch is above the XY
 * plane. */
struct OrbitCamera {
  double yaw = 0.9; // [rad]
  double pitch = 0.35; // [rad]
  double distance = 1.6; // [m]
  mochi::Real3 target = {0.35_r, 0_r, 0.35_r}; // [m]
};

/* @brief Slides the camera without turning it: moves the target @p right and @p up [m] along the
 * view's right and up axes. */
inline void PanOrbitCamera(OrbitCamera& camera, double right, double up) {
  double const sinYaw = std::sin(camera.yaw);
  double const cosYaw = std::cos(camera.yaw);
  double const sinPitch = std::sin(camera.pitch);
  camera.target = camera.target +
      mochi::Real3{
          static_cast<mochi::real>(-right * sinYaw - up * sinPitch * cosYaw),
          static_cast<mochi::real>(right * cosYaw - up * sinPitch * sinYaw),
          static_cast<mochi::real>(up * std::cos(camera.pitch))};
}

} // namespace superdex::web
