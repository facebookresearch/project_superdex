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
#include <superdex_robotics/sensors/sensor_camera.h>

#include <gtest/gtest.h>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

TEST(SensorCameraExposureTest, LoadsExposureAndKeepsDefaults) {
  SensorCamera const plain(
      nullptr,
      R"({"width": 64, "height": 48, "fx": 50, "fy": 50, "cx": 32, "cy": 24, "nearClip": 0.01,)"
      R"( "farClip": 10})",
      ExpectOK{});
  EXPECT_EQ(plain.GetParams().exposure.method, CameraExposureMethod::Manual);
  EXPECT_EQ(plain.GetParams().exposure.compensationEv, 0_r);
  SensorCamera const exposed(
      nullptr,
      R"({"width": 64, "height": 48, "fx": 50, "fy": 50, "cx": 32, "cy": 24, "nearClip": 0.01,)"
      R"( "farClip": 10, "exposure": {"method": "AutoHistogram", "compensationEv": -0.56,)"
      R"( "toneCurve": "Aces", "vignette": 0.4}})",
      ExpectOK{});
  SensorCameraExposure const& e = exposed.GetParams().exposure;
  EXPECT_EQ(e.method, CameraExposureMethod::AutoHistogram);
  EXPECT_FLOAT_EQ(e.compensationEv, -0.56f);
  EXPECT_EQ(e.toneCurve, CameraToneCurve::Aces);
  EXPECT_FLOAT_EQ(e.vignette, 0.4f);
  EXPECT_FLOAT_EQ(e.meteringHigh, 0.98f);
}

} // namespace
