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

#include <superdex/control/collision_geometry.h>
#include <superdex/control/controller_base.h>
#include <superdex/control/controller_spec.h>
#include <superdex/control/robot_model.h>

#include <Eigen/Core>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {

/* @brief How one host binds a controller spec: everything a controller needs besides the spec. */
struct ControllerBinding {
  /* URDF, joints, frames, gravity ownership, and actuator model. Its armature and limitOverrides
   * are preserved where the spec leaves them empty; spec entries take precedence when provided. */
  RobotModelConfig model;
  /* The model frames the controller's tasks track: exactly one for an OSC; one IK task per frame
   * for a joint-space spec with ik; unused otherwise. */
  std::vector<std::string> taskFrames;
  /* Per task frame, the orientation in the model root of the frame along whose axes the task's
   * pose filter limits translation (e.g. the arm base, when the model root is not); empty uses the
   * model root for every task. */
  std::vector<Eigen::Matrix3d> taskFilterFrames;
  /* The collision geometry document the spec's collision_geometry names, resolved by the host
   * (see LoadSpecCollisionGeometry). Required when the spec's IK keeps bodies apart. */
  std::optional<CollisionGeometry> collisionGeometry;
  FaultPolicy faultPolicy = FaultPolicy::ReturnError;
  double controlPeriod = 1e-3; /* [s] */
  size_t logCapacity = 0;
  size_t qpCaptureCapacity = 0;
};

/* @brief Everything needed to build one controller: what it does (spec) and where it runs
 * (binding). Hosts build controllers through CreateController and log SerializeControllerSetup, so
 * a logged setup recreates the same controller. */
struct ControllerSetup {
  ControllerSpec spec;
  ControllerBinding binding;
};

/* @brief Builds the robot model and the spec's controller (an OscQpController, a
 * JointSpaceController or an extension controller). Returns null and sets error when either is
 * rejected. */
[[nodiscard]] std::unique_ptr<ControllerBase> CreateController(
    ControllerSetup const& setup,
    std::string& error);

/* @brief The two steps of CreateController, for hosts that share the model with something else
 * (e.g. DiffIk): the robot model of setup (binding model plus the spec's armature and limits), and
 * the spec's controller on it. */
[[nodiscard]] std::shared_ptr<RobotModel const> CreateRobotModel(
    ControllerSetup const& setup,
    std::string& error);
[[nodiscard]] std::unique_ptr<ControllerBase> CreateController(
    ControllerSetup const& setup,
    std::shared_ptr<RobotModel const> model,
    std::string& error);

/* @brief The collision geometry document spec names, read relative to specPath. Returns nullopt
 * with an empty error when the spec names none, and nullopt with error set when the document
 * cannot be read or parsed. */
[[nodiscard]] std::optional<CollisionGeometry> LoadSpecCollisionGeometry(
    ControllerSpec const& spec,
    std::string const& specPath,
    std::string& error);

/* @brief Writes setup as self-contained JSON: {"spec": <spec document>, "binding": {...}} with the
 * URDFs and collision geometry inline. ParseControllerSetup reads it back unchanged. */
[[nodiscard]] std::string SerializeControllerSetup(ControllerSetup const& setup);

/* @brief Reads JSON written by SerializeControllerSetup. Unknown keys are errors. Returns nullopt
 * and sets error when the document is malformed. */
[[nodiscard]] std::optional<ControllerSetup> ParseControllerSetup(
    std::string_view json,
    std::string& error);

} // namespace superdex::control
