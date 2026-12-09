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

#include "orbit_camera.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

namespace superdex::web {
namespace {

// A camera looking along +Y from the side (yaw -90 degrees, level): its right is +X and up is +Z.
OrbitCamera SideCamera() {
  OrbitCamera camera;
  camera.yaw = -0.5 * std::numbers::pi;
  camera.pitch = 0.0;
  camera.distance = 2.0;
  camera.target = {0_r, 0_r, 0_r};
  return camera;
}

TEST(OrbitCameraTest, PanSlidesTheTargetAlongTheViewsRightAndUp) {
  OrbitCamera camera = SideCamera();
  PanOrbitCamera(camera, 0.1, 0.2);
  EXPECT_NEAR(camera.target[0], 0.1, 1e-6);
  EXPECT_NEAR(camera.target[1], 0.0, 1e-6);
  EXPECT_NEAR(camera.target[2], 0.2, 1e-6);
  EXPECT_EQ(camera.distance, 2.0);

  // Looking down at 45 degrees, up tilts toward the view direction and keeps unit length.
  camera = SideCamera();
  camera.pitch = 0.25 * std::numbers::pi;
  PanOrbitCamera(camera, 0.0, 1.0);
  EXPECT_NEAR(camera.target[1], std::sqrt(0.5), 1e-6);
  EXPECT_NEAR(camera.target[2], std::sqrt(0.5), 1e-6);
}

} // namespace
} // namespace superdex::web
