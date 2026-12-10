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

#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::recorder {

/** @brief Topology and appearance of an application-provided keypoint skeleton. */
struct SourceSkeletonConfig {
  /** @brief Viewer label; empty uses the source ID. */
  std::string label;
  /** @brief Non-empty, unique keypoint names in @ref SourceRecorder::RecordSkeleton order.
   * At least one is required. */
  std::vector<std::string> keypointNames;
  /** @brief One parent per keypoint: a lower keypoint index, or -1 for no parent. */
  std::vector<int32_t> parentIndices;
  /** @brief Red, green, blue and alpha channels, each in the range 0 to 255. */
  std::array<uint8_t, 4> colorRgba{242, 140, 38, 255};
  /** @brief Keypoint radius [m]; must be finite and positive. */
  float keypointRadiusMeters = 0.004f;
};

/** @brief Records application-provided transforms, keypoints, events and scalars.
 * Transforms and skeletons appear under `world/sources`, texts under `data/events`, and scalar
 * lists under `data/scalars`, keyed by their stream names. Names must not be empty. Transform,
 * text and scalar series are created on first use; skeletons must be declared first. Each stream
 * follows @ref SampleTime ordering: a frame can repeat at a later simulation time. The episode
 * must outlive this recorder. */
class SUPERDEX_RECORDER_API SourceRecorder final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(SourceRecorder)

 public:
  /** @brief Associates application streams with an existing episode. */
  explicit SourceRecorder(Episode& episode);
  ~SourceRecorder();

  /** @brief Declares a uniquely named skeleton before its first sample; invalid topology fails. */
  void AddSkeleton(std::string_view id, SourceSkeletonConfig const& config, mochi::Error& error);

  /** @brief Records one finite world position [m] per declared keypoint, in configuration order. */
  void RecordSkeleton(
      SampleTime time,
      std::string_view id,
      mochi::Span<mochi::Real3 const> worldKeypoints,
      mochi::Error& error);

  /** @brief Hides a declared skeleton until its next @ref RecordSkeleton. */
  void RecordSkeletonUntracked(SampleTime time, std::string_view id, mochi::Error& error);

  /** @brief Records a source's world transform, with translation [m]. */
  void RecordTransform(
      SampleTime time,
      std::string_view id,
      mochi::TransformRT const& worldTransform,
      mochi::Error& error);

  /** @brief Records all texts of one frame on a named event stream; an empty batch is allowed. */
  void RecordTexts(
      SampleTime time,
      std::string_view stream,
      mochi::Span<std::string const> texts,
      mochi::Error& error);

  /** @brief Records one application-defined scalar as a one-element scalar list. */
  void RecordScalar(SampleTime time, std::string_view name, mochi::real value, mochi::Error& error);

  /** @brief Records an application-defined scalar list in the supplied order.
   * List length may vary between samples; the recorder assigns no units or meaning to values. */
  void RecordScalars(
      SampleTime time,
      std::string_view name,
      mochi::Span<mochi::real const> values,
      mochi::Error& error);

 private:
  struct Skeleton {
    size_t numKeypoints = 0;
    Points3DSeries* series = nullptr;
  };

  Episode& _episode;
  std::map<std::string, Skeleton, std::less<>> _skeletons;
  std::map<std::string, TransformSeries*, std::less<>> _transforms;
  std::map<std::string, TextSeries*, std::less<>> _texts;
  std::map<std::string, ScalarSeries*, std::less<>> _scalars;
};

} // namespace superdex::recorder
