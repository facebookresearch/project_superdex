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

#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>

namespace superdex::lab {

/// A controller whose input doesn't say where it holds the robot, such as one that adds a path of
/// its own to it. It says so itself, for recordings and viewers
/// (TaskEnv::CommandedEndEffectors).
class TargetSource {
 public:
  virtual ~TargetSource() = default;
  /// Writes the positions [rad or m] it holds its joints at into `pose`, one value per robot DOF;
  /// the other DOFs' stay. With `plan`, where its own path alone would hold them.
  ///
  /// Returns the identity, or, for a controller that holds a tool instead of the arm's joints, the
  /// motion from where the tool is now to where it holds it, in the articulation root frame. The
  /// tool carries the robot's one end effector, and no other controller of the robot places it.
  [[nodiscard]] virtual mochi::TransformRT WriteTargets(mochi::Span<mochi::real> pose, bool plan)
      const = 0;
};

} // namespace superdex::lab
