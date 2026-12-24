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

#include <superdex/control/controller_base.h>
#include <superdex/control/robot_model.h>

#include "json_fields.h"

#include <Eigen/Core>

#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace superdex::control::detail {

/* A pose-driven controller that a build adds to the library, selected by its own spec section. */
struct ExtensionController {
  std::string_view section;
  /* Throws SpecError when contents, the section of a spec for joints controlled joints, does not
   * match the controller's schema. */
  void (*check)(Fields contents, Eigen::Index joints);
  /* Builds the controller of a checked section; returns null and sets error when it does not fit
   * the model. */
  std::unique_ptr<ControllerBase> (*create)(
      std::shared_ptr<RobotModel const> model,
      ControllerBaseConfig const& base,
      std::string const& taskFrame,
      Fields contents,
      std::string& error);
};

/* This build's extension controllers. A build that has some compiles the library with
 * SUPERDEX_CONTROL_EXTENSION_CONTROLLERS and a source that defines this function. */
std::span<ExtensionController const> ExtensionControllers();

} // namespace superdex::control::detail
