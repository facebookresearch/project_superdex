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
#include <superdex_robotics/sensors/sensor_base.h>

#include <mochi_core/utils/reflection.h>

#include <cstdint>

namespace superdex::robotics {

/* @brief How a camera meters its exposure. */
enum class CameraExposureMethod {
  /* A fixed exposure: compensationEv, or with physical, shutter, ISO and f-number. */
  Manual,
  /* Meters the frame's mean luminance and adapts toward its target. */
  AutoAverage,
  /* Meters the luminance between two histogram percentiles and adapts toward it. */
  AutoHistogram,
};

/* @brief When an auto-exposed camera takes its metered target at once instead of adapting. */
enum class CameraAdaptationSnap {
  /* Always adapts from the previous exposure, except after a reset of its history. */
  Off,
  /* Takes the metered target on every frame. */
  Every,
  /* Takes the metered target on the first frame after each reset, then adapts. */
  Reset,
};

/* @brief The curve a camera maps exposed scene luminance to display values with. */
enum class CameraToneCurve {
  /* Clamps the exposed value. */
  Linear,
  /* The ACES filmic curve. */
  Aces,
};

} // namespace superdex::robotics

/* Hand-written rather than generated: SensorCameraExposure reflects fields of these enum types,
 * which instantiates the trait, so the specializations have to precede it. */
MOCHI_ENUM_BEGIN(superdex::robotics::CameraExposureMethod)
MOCHI_ENUM_ITEM(Manual)
MOCHI_ENUM_ITEM(AutoAverage)
MOCHI_ENUM_ITEM(AutoHistogram)
MOCHI_ENUM_END()

MOCHI_ENUM_BEGIN(superdex::robotics::CameraAdaptationSnap)
MOCHI_ENUM_ITEM(Off)
MOCHI_ENUM_ITEM(Every)
MOCHI_ENUM_ITEM(Reset)
MOCHI_ENUM_END()

MOCHI_ENUM_BEGIN(superdex::robotics::CameraToneCurve)
MOCHI_ENUM_ITEM(Linear)
MOCHI_ENUM_ITEM(Aces)
MOCHI_ENUM_END()

namespace superdex::robotics {

/* @brief How a camera exposes, meters, adapts and tone-maps, in renderer-neutral terms. A renderer
 * translates these fields to its own and refuses what it cannot render. The defaults are a manual
 * exposure at compensation 0 with a linear curve and no vignette. */
struct SensorCameraExposure {
  CameraExposureMethod method = CameraExposureMethod::Manual;
  CameraAdaptationSnap snap = CameraAdaptationSnap::Every;
  /* Exposure compensation [EV]: positive is brighter. */
  real compensationEv = 0_r;
  /* A manual exposure set by shutter speed, ISO and f-number rather than compensation alone. */
  bool physical = false;
  /* Shutter speed [1/s], ISO and f-number of a physical manual exposure. */
  real shutterPerS = 60_r;
  real iso = 100_r;
  real fNumber = 4_r;
  /* The scene luminance exposed to middle grey. */
  real calibrationMiddleGrey = 0.18_r;
  /* The exposures an auto-exposed camera may take [EV100]. */
  real autoMinEv100 = -10_r;
  real autoMaxEv100 = 20_r;
  /* Adaptation toward a darker and a brighter scene [EV/s]; a negative rate takes the metered
   * target at once in its direction. */
  real adaptDownEvPerS = 1_r;
  real adaptUpEvPerS = 3_r;
  /* The luminance histogram's fractions AutoHistogram meters between, in [0, 1]. */
  real meteringLow = 0.8_r;
  real meteringHigh = 0.98_r;
  CameraToneCurve toneCurve = CameraToneCurve::Linear;
  /* Local contrast: 1 keeps the exposed image's contrast. */
  real localContrast = 1_r;
  /* Vignette strength, from 0 (none) to 1, relative to the full sensor frame. */
  real vignette = 0_r;

  MOCHI_STRUCT_BEGIN(superdex::robotics::SensorCameraExposure)
  MOCHI_FIELD(method) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(snap) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(compensationEv) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(physical) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(shutterPerS) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(Units("1/s"));
  MOCHI_FIELD(iso) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(fNumber) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(calibrationMiddleGrey) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(autoMinEv100) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(autoMaxEv100) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(adaptDownEvPerS) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(adaptUpEvPerS) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(meteringLow) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(meteringHigh) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(toneCurve) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(localContrast) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(vignette) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief Image size, pinhole intrinsics and clip planes of a rectified camera (no distortion).
 *
 * The sensor's frame is the camera's optical frame (OpenCV/ROS): +Z looks forward, +X points right
 * in the image and +Y down. Its parentFromSensor places that frame on its link (a bot sensor) or in
 * the scene root (a scene sensor). An optical-frame point (x, y, z) with z > 0 projects to
 * u = fx x / z + cx, v = fy y / z + cy [px], measured from the image's top-left corner: pixel
 * (i, j) covers [i, i + 1) x [j, j + 1) and its center is (i + 0.5, j + 0.5). A centered principal
 * point is (width / 2, height / 2); an OpenCV or ROS calibration, whose pixel centers are at whole
 * numbers, has cx and cy 0.5 smaller. A crop of a larger image is the same camera with the crop's
 * width and height, and cx, cy less the crop's top-left corner.
 *
 * The default params (all zero) are an unconfigured camera: it loads, but renderers refuse it.
 * Other params need positive width, height, fx and fy, finite cx and cy, and
 * 0 < nearClip < farClip. `exposure` is how the camera exposes (see SensorCameraExposure). */
struct SensorCameraParams {
  int width = 0;
  int height = 0;
  real fx = 0_r;
  real fy = 0_r;
  real cx = 0_r;
  real cy = 0_r;
  real nearClip = 0_r;
  real farClip = 0_r;
  SensorCameraExposure exposure;

  MOCHI_STRUCT_BEGIN(superdex::robotics::SensorCameraParams)
  MOCHI_FIELD(width) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(height) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(fx) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(fy) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(cx) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(cy) MOCHI_ATTRIBUTE(Units("px"));
  MOCHI_FIELD(nearClip) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(farClip) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(exposure) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief A camera: its params and its pose, for renderers, and in a sensor graph the scene capture
 * it shows.
 *
 * In a graph, a camera takes one PoseList input (see SensorSceneState), usually through a
 * SensorDelayLine: its capture clock. It publishes each new input sample unchanged, with the
 * input's capture time, as what to render: the scene as it was at that capture. Its pose at the
 * capture is its link's row in the same sample times parentFromSensor (so a bot camera's input
 * must capture its link), or parentFromSensor for a scene camera. A camera outside a graph, or
 * never stepped, publishes nothing; renderers then draw the scene as it is, from
 * GetWorldTransform(). */
// NOLINTNEXTLINE(cppcoreguidelines-virtual-class-destructor)
class MOCHI_API SensorCamera : public SensorBase {
 public:
  /* @brief Registration type name for this sensor (see RoboticsContext::RegisterSensorType).
   * @return This sensor's registration type name. */
  static constexpr std::string_view TypeName() {
    return "SENSOR_CAMERA";
  }

  [[nodiscard]] std::string_view GetTypeName() const override {
    return TypeName();
  }

  SensorStepResult Step(StepTime const& now, superdex::Error& error) override;

  using Params = SensorCameraParams;

  /* @brief Construct from @p paramArgs: a params file path or inline JSON; empty is an unconfigured
   * camera, and other params must set width, height, fx, fy, cx, cy, nearClip and farClip. Params
   * in the retired pre-intrinsics form (imageWidth, fovVerticalDeg, lookAt, ...) load as an
   * unconfigured camera, with a verbose log line. This is the factory
   * RoboticsContext::RegisterSensor uses. */
  SensorCamera(Actor* linkActor, std::string_view paramArgs, superdex::Error& error);

  /* @brief Construct from params (programmatic construction). */
  SensorCamera(Actor* linkActor, Params const& params, superdex::Error& error);

  /* @brief The params; all zero for an unconfigured camera. */
  [[nodiscard]] Params const& GetParams() const {
    return _params;
  }

  /* @brief Set the params; invalid params set @p error and keep the current ones. */
  void SetParams(Params const& params, superdex::Error& error);

  /* @brief Whether the camera has params (it is not the default, unconfigured camera). */
  [[nodiscard]] bool IsConfigured() const;

  /* @brief A world point's pixel coordinates and depth (u, v, z): u and v [px] as
   * SensorCameraParams defines them, z [m] along the optical axis. Meaningful for z > 0. */
  [[nodiscard]] Real3 ProjectWorldPoint(Real3 const& worldPoint) const;

 private:
  void ResetSensor() override;

  SensorFormat InitSensor(SensorScope const& scope, superdex::Error& error) override;

  Params _params;
  int64_t _lastInputPublishedStep = -1;
};

} // namespace superdex::robotics
