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

namespace superdex::lab {

class LabKinds;

/// Registers the components of lift tasks (see ComponentKind):
/// - `position_command` {"object" or "frame", "targetBox": [[x0, x1], [y0, y1], [z0, z1]],
///   "periodS": [lo, hi] (default [8, 12]), "replacePoseClass" or "placeBox" (optional, objects
///   only), "placeYaw" (default [0, 0]), "successM" (default 0.05), "fromObject" (default false)}:
///   commands a position for a task object, or for a frame such as the robot's TCP ("arm.tcp", any
///   pose feature name), drawn uniformly from the box in the env's base frame (with fromObject,
///   offsets from where the object is when the command is drawn), and draws a new one after each
///   period (s), drawn uniformly from periodS. A new command also re-places the object, at rest,
///   at a pose drawn from the lab file's pose class replacePoseClass, when given; or, with
///   placeBox, at reset and at each new command, at a position drawn uniformly from placeBox and a
///   yaw (about the base's z axis) from placeYaw, both of the object's frame in the base frame
///   (mjlab_manipulation's LiftingCommand). Its outputs: "target", a pose output at the commanded
///   position with the identity rotation; "error", the distance (m) from the object
///   (`<object>.translation_from_base`) to the target; "success", 1 once the error was below
///   successM after a step under the current command, else 0. Reset draws the first command. Update
///   (the command's compute, after the step's terms) measures the error, counts the period down
///   and, when it is over, draws the next command, so records see the command the step was taken
///   under and the next observation the new one.
void RegisterLiftComponents(LabKinds& kinds);

} // namespace superdex::lab
