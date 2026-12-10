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

#include <superdex_recorder/recorder.h>

#include <superdex_robotics/controllers/controller_base.h>
#include <superdex_robotics/controllers/controller_recording.h>
#include <superdex_robotics/superdex_robotics.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::recorder {

namespace detail {

struct ScalarBinding {
  std::string name;
  std::vector<std::string> fieldNames;
  /* Reused to avoid allocating the per-field views on every sample. */
  std::vector<mochi::Span<mochi::real const>> valueSpans;
  ScalarSeries* series = nullptr;
};

struct TransformBinding {
  std::string name;
  ScalarSeries* series = nullptr;
};

class ControllerSink final : public robotics::ControllerRecordingSink {
 public:
  ControllerSink(Episode& episode, std::string controllerPath);

  void SetTime(SampleTime time);

  void WriteConstantScalars(
      std::string_view name,
      mochi::Span<mochi::real const> values,
      mochi::Error& error) override;
  void WriteConstantTransform(
      std::string_view name,
      mochi::TransformRT const& value,
      mochi::Error& error) override;
  void WriteScalars(
      std::string_view seriesName,
      mochi::Span<robotics::ControllerScalarValues const> fields,
      mochi::Error& error) override;
  void WriteTransform(
      std::string_view seriesName,
      mochi::TransformRT const& value,
      mochi::Error& error) override;

 private:
  Episode& _episode;
  std::string _controllerPath;
  std::optional<SampleTime> _time;
  std::vector<ScalarBinding> _scalarBindings;
  std::vector<TransformBinding> _transformBindings;
};

struct Controller {
  Controller(robotics::ControllerHandle handle, ControllerSink&& sink);

  robotics::ControllerHandle handle;
  ControllerSink sink;
};

} // namespace detail

/** @brief Records the controllers owned by one SuperDex robot and its applied joint effort.
 * The episode and the robot's RoboticsContext must outlive this recorder. Controllers are selected
 * at construction. Construction fails if the episode already records a robot with the same
 * articulated actor name; @ref Record fails if the robot or a recorded controller is destroyed. */
class SUPERDEX_RECORDER_API RoboticsRecorder final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(RoboticsRecorder)

 public:
  /** @brief Registers the robot's current controllers and buffers their constant settings. */
  RoboticsRecorder(Episode& episode, robotics::Bot& robot, mochi::Error& error);
  ~RoboticsRecorder();

  /** @brief Writes controller targets and outputs, and currently applied external joint efforts.
   * Mochi keeps external forces until replaced, so call after applying the effort for the next
   * step. Use the frame and simulation time of the current physics state. Record each frame once,
   * with increasing frame numbers. */
  void Record(SampleTime time, mochi::Error& error);

 private:
  robotics::RoboticsContext& _context;
  robotics::BotHandle _robotHandle;
  size_t _numDofs = 0;
  std::vector<detail::Controller> _controllers;
  ScalarSeries* _appliedEffortSeries = nullptr;
  std::vector<mochi::real> _appliedEffort;
  /* The frame of the last Record that succeeded. */
  std::optional<uint64_t> _lastFrame;
};

} // namespace superdex::recorder
