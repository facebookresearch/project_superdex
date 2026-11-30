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

#include <superdex_robotics/sensors/sensor_camera.h>

#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/reflection_utils.h>

#include <algorithm>
#include <array>
#include <string>
#include <string_view>

using namespace mochi;
using namespace superdex::robotics;

namespace {

/* The fields of the retired camera params, which placed the camera with look-at hints and gave a
 * field of view instead of intrinsics. Assets that still carry them load as unconfigured cameras.
 */
constexpr std::array<std::string_view, 9> kRetiredFields = {
    "name",
    "imageWidth",
    "imageHeight",
    "fovVerticalDeg",
    "lookAt",
    "offsetLocal",
    "forwardAxis",
    "upAxisLocal",
    "lookDistance",
};

/* The fields every configured camera's params give: no default stands in for an intrinsic. */
constexpr std::array<std::string_view, 8> kRequiredFields = {
    "width",
    "height",
    "fx",
    "fy",
    "cx",
    "cy",
    "nearClip",
    "farClip",
};

bool IsUnconfiguredCamera(SensorCameraParams const& p) {
  return p.width == 0 && p.height == 0 && p.fx == 0_r && p.fy == 0_r && p.cx == 0_r &&
      p.cy == 0_r && p.nearClip == 0_r && p.farClip == 0_r;
}

void ValidateExposure(SensorCameraExposure const& e, Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(e.compensationEv) && IsFinite(e.autoMinEv100) && IsFinite(e.autoMaxEv100) &&
          IsFinite(e.adaptDownEvPerS) && IsFinite(e.adaptUpEvPerS),
      error,
      "SENSOR_CAMERA exposure EVs and adaptation rates must be finite");
  MOCHI_ERROR_IF_NOT(
      e.shutterPerS > 0_r && e.iso > 0_r && e.fNumber > 0_r && IsFinite(e.shutterPerS) &&
          IsFinite(e.iso) && IsFinite(e.fNumber),
      error,
      "SENSOR_CAMERA exposure shutterPerS, iso and fNumber must be positive and finite");
  MOCHI_ERROR_IF_NOT(
      e.autoMinEv100 < e.autoMaxEv100,
      error,
      "SENSOR_CAMERA exposure needs autoMinEv100 < autoMaxEv100");
  MOCHI_ERROR_IF_NOT(
      e.meteringLow >= 0_r && e.meteringLow < e.meteringHigh && e.meteringHigh <= 1_r,
      error,
      "SENSOR_CAMERA exposure metering needs 0 <= meteringLow < meteringHigh <= 1");
  MOCHI_ERROR_IF_NOT(
      e.calibrationMiddleGrey > 0_r && IsFinite(e.calibrationMiddleGrey) && e.localContrast > 0_r &&
          IsFinite(e.localContrast),
      error,
      "SENSOR_CAMERA exposure calibrationMiddleGrey and localContrast must be positive and finite");
  MOCHI_ERROR_IF_NOT(
      e.vignette >= 0_r && e.vignette <= 1_r,
      error,
      "SENSOR_CAMERA exposure vignette must be in [0, 1]");
}

void ValidateCameraParams(SensorCameraParams const& p, Error& error) {
  ValidateExposure(p.exposure, error);
  MOCHI_ERROR_RETURN(error);
  if (IsUnconfiguredCamera(p)) {
    return;
  }
  MOCHI_ERROR_IF_NOT(
      p.width > 0 && p.height > 0, error, "SENSOR_CAMERA width and height must be positive");
  MOCHI_ERROR_IF_NOT(
      p.fx > 0_r && p.fy > 0_r && IsFinite(p.fx) && IsFinite(p.fy),
      error,
      "SENSOR_CAMERA fx and fy must be positive and finite");
  MOCHI_ERROR_IF_NOT(
      IsFinite(p.cx) && IsFinite(p.cy), error, "SENSOR_CAMERA cx and cy must be finite");
  MOCHI_ERROR_IF_NOT(
      p.nearClip > 0_r && p.nearClip < p.farClip && IsFinite(p.farClip),
      error,
      "SENSOR_CAMERA clip planes need 0 < nearClip < farClip");
}

/* Params from a file path or inline JSON, which must give every required field. The retired form
 * loads as an unconfigured camera; mixing retired and current fields is an error. */
SensorCameraParams LoadCameraParams(std::string_view paramArgs, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  if (paramArgs.empty()) {
    return {};
  }
  picojson::value const json = IsInlineJson(paramArgs)
      ? ParseJsonFromString(Span<char const>{paramArgs.data(), paramArgs.size()}, error)
      : ParseJsonFromFile(paramArgs, error);
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF_NOT(
      json.is<picojson::object>(), error, "SENSOR_CAMERA params must be a JSON object");
  MOCHI_ERROR_RETURN(error, {});
  bool retired = false;
  bool current = false;
  for (auto const& [key, value] : json.get<picojson::object>()) {
    if (std::find(kRetiredFields.begin(), kRetiredFields.end(), key) != kRetiredFields.end()) {
      retired = true;
    } else if (key != "nearClip" && key != "farClip") {
      current = true;
    }
  }
  if (retired) {
    MOCHI_ERROR_IF(
        current, error, "SENSOR_CAMERA params mix retired fields (lookAt, ...) with intrinsics");
    MOCHI_ERROR_RETURN(error, {});
    MOCHI_LOG_VERBOSE(
        "SENSOR_CAMERA params '%.*s' are in the retired form (imageWidth, fovVerticalDeg, lookAt, "
        "...): the camera loads unconfigured. Give width, height, fx, fy, cx, cy, nearClip and "
        "farClip, and place its optical frame with parentFromSensor.",
        static_cast<int>(paramArgs.size()),
        paramArgs.data());
    return {};
  }
  SensorCameraParams params;
  SReflect::IssueList issues;
  bool const loaded =
      SReflect::FromJsonValue(params, json, SReflect::DeserializeFlags::Default, &issues);
  if (!issues.empty()) {
    LogDeserializationWarnings("SENSOR_CAMERA params:", issues);
  }
  MOCHI_ERROR_IF(
      !loaded || !issues.empty(),
      error,
      "SENSOR_CAMERA params have unrecognized or invalid fields");
  picojson::object const& fields = json.get<picojson::object>();
  MOCHI_ERROR_IF_NOT(
      std::ranges::all_of(
          kRequiredFields, [&](std::string_view key) { return fields.contains(std::string{key}); }),
      error,
      "SENSOR_CAMERA params need width, height, fx, fy, cx, cy, nearClip and farClip");
  MOCHI_ERROR_RETURN(error, {});
  return params;
}

} // namespace

SensorCamera::SensorCamera(Actor* linkActor, SensorCamera::Params const& params, Error& error)
    : SensorBase(linkActor, error) {
  SetParams(params, error);
}

SensorCamera::SensorCamera(Actor* linkActor, std::string_view paramArgs, Error& error)
    : SensorBase(linkActor, error) {
  SetParams(LoadCameraParams(paramArgs, error), error);
}

void SensorCamera::SetParams(Params const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);
  ValidateCameraParams(params, error);
  MOCHI_ERROR_RETURN(error);
  _params = params;
}

bool SensorCamera::IsConfigured() const {
  return !IsUnconfiguredCamera(_params);
}

Real3 SensorCamera::ProjectWorldPoint(Real3 const& worldPoint) const {
  Real3 const p = GetWorldTransform().TransformPointInverse(worldPoint);
  return {_params.fx * p[0] / p[2] + _params.cx, _params.fy * p[1] / p[2] + _params.cy, p[2]};
}

SensorFormat SensorCamera::InitSensor(SensorScope const& /*scope*/, Error& error) {
  MOCHI_ERROR_IF_NOT(
      Inputs().size() == 1 && Inputs()[0]->GetFormat().kind == kSensorFormatKindPoseList,
      error,
      "SensorCamera takes one PoseList input: the scene capture it shows (a SensorSceneState, "
      "often through a SensorDelayLine)");
  MOCHI_ERROR_RETURN(error, {});
  SensorFormat const& input = Inputs()[0]->GetFormat();
  if (Actor const* const link = GetActor()) {
    Span<DynamicString const> const rows = MakeConstSpan(input.axes[0].labels);
    if (std::find(rows.begin(), rows.end(), DynamicString(link->GetName())) == rows.end()) {
      MOCHI_LOG_ERROR(
          "SensorCamera '%.*s': its input does not capture its link '%s'",
          static_cast<int>(GetName().size()),
          GetName().data(),
          link->GetName());
      MOCHI_ERROR_SET(error, "SensorCamera's input must capture the camera's link; see the log");
      return {};
    }
  }
  ResetSensor();
  return input;
}

void SensorCamera::ResetSensor() {
  _lastInputPublishedStep = -1;
}

SensorStepResult SensorCamera::Step(StepTime const& now, Error& error) {
  MOCHI_ERROR_RETURN(error, SensorStepResult::NoUpdate);
  SensorSample const source = Inputs()[0]->Latest();
  if (source.publishedStep < 0 || source.publishedStep == _lastInputPublishedStep) {
    return SensorStepResult::NoUpdate;
  }
  _lastInputPublishedStep = source.publishedStep;
  return PublishSample(now, source.Floats(), error, &source) ? SensorStepResult::Published
                                                             : SensorStepResult::NoUpdate;
}
