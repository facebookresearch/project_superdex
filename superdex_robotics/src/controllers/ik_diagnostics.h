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

#include <superdex_robotics/controllers/joint_space_ik_controller.h>

#include <superdex/control/diff_ik.h>

#include <algorithm>
#include <limits>

namespace superdex::robotics {

/* After this many updates in a row without a path to a target, a controller logs a warning. */
constexpr int kUnplannedUpdatesToReport = 10;

/* @brief Counts one more update in a row without a path; true once per row, when it is long enough
 * to report. */
inline bool CountUnplannedUpdate(int& inARow) {
  return inARow < kUnplannedUpdatesToReport && ++inARow == kUnplannedUpdatesToReport;
}

/* @brief source in host units; infinite distances become the largest real. */
inline JointSpaceIkDiagnostics ToJointSpaceIkDiagnostics(
    superdex::control::DiffIkDiagnostics const& source) {
  auto const clamped = [](double value) {
    return static_cast<real>(
        std::min(value, static_cast<double>(std::numeric_limits<real>::max())));
  };
  return {
      .solves = source.solves,
      .iterations = source.iterations,
      .maxPositionError = static_cast<real>(source.maxPositionError),
      .maxOrientationError = static_cast<real>(source.maxOrientationError),
      .commandDeviation = static_cast<real>(source.commandDeviation),
      .jointBoundActive = source.jointBoundActive,
      .minSingularValue = clamped(source.minSingularValue),
      .minCollisionDistance = clamped(source.collision.minDistance),
      .collisionMarginViolated = source.collision.marginViolated,
      .activePairs = source.collision.activePairs,
      .pairsDropped = source.collision.pairsDropped,
      .collisionScale = static_cast<real>(source.collision.scale),
      .droppedBelowSafety = source.collision.droppedBelowSafety,
      .trackingError = static_cast<real>(source.collision.trackingError),
      .trackingExceedsSafety = source.collision.trackingExceedsSafety,
      .collisionSeconds = static_cast<real>(source.collision.seconds),
      .qpSeconds = static_cast<real>(source.qpSeconds)};
}

} // namespace superdex::robotics
