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
#include <superdex_robotics/superdex_robotics.h>

#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/span.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace superdex::recorder {

/** @brief Identity, topology and appearance of a keypoint visualization shadow. */
struct SkeletonShadowConfig {
  /** @brief Non-empty ID, unique among robot and skeleton shadows of this robot. */
  std::string id;
  /** @brief Viewer label; empty uses the ID. */
  std::string label;
  /** @brief Non-empty, unique keypoint names in @ref SkeletonShadow::Record order.
   * At least one is required. */
  std::vector<std::string> keypointNames;
  /** @brief One parent per keypoint: a lower keypoint index, or -1 for no parent. */
  std::vector<int32_t> parentIndices;
  /** @brief Red, green, blue and alpha channels, each in the range 0 to 255. */
  std::array<uint8_t, 4> colorRgba{242, 140, 38, 255};
  /** @brief Keypoint radius [m]; must be finite and positive. */
  float keypointRadiusMeters = 0.004f;
};

/** @brief Records a keypoint skeleton as a visualization shadow, not simulated geometry.
 * The viewer draws each keypoint and a line to its parent. The episode must outlive this shadow;
 * the robot supplies its name only at construction. Construction fails for invalid configuration
 * or an ID already used by a robot or skeleton shadow of the same articulated actor name. */
class SUPERDEX_RECORDER_API SkeletonShadow final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(SkeletonShadow)

 public:
  /** @brief Validates the skeleton topology and registers its constant viewer annotations. */
  SkeletonShadow(
      Episode& episode,
      robotics::Bot& robot,
      SkeletonShadowConfig const& config,
      mochi::Error& error);
  ~SkeletonShadow();

  /** @brief Records one finite world position [m] per keypoint, in configuration order.
   * Repeated positions are not stored, but frame numbers must still increase. */
  void Record(SampleTime time, mochi::Span<mochi::Real3 const> worldKeypoints, mochi::Error& error);

  /** @brief Hides the skeleton with an empty point sample until the next @ref Record. */
  void RecordUntracked(SampleTime time, mochi::Error& error);

 private:
  void Append(SampleTime time, mochi::Span<mochi::Real3 const> keypoints, mochi::Error& error);

  size_t _numKeypoints = 0;
  /* Null unless construction succeeded. */
  Points3DSeries* _series = nullptr;
};

} // namespace superdex::recorder
