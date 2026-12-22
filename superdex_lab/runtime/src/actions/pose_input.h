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
#include <mochi_physics/mochi_physics.h>

namespace superdex::lab {

inline constexpr int kPoseWidth = 7;

/* A pose input as a transform, its rotation normalized. */
inline mochi::TransformRT PoseFromInput(mochi::Span<mochi::real const> input) {
  return mochi::TransformRT{
      mochi::Normalize(mochi::Quaternion(input[3], input[4], input[5], input[6])),
      mochi::Real3{input[0], input[1], input[2]}};
}

/* Writes `pose` as a pose input. q and -q are one rotation: the input keeps w >= 0. */
inline void WritePoseInput(mochi::TransformRT const& pose, mochi::Span<mochi::real> input) {
  mochi::Real3 const translation = pose.GetTranslation();
  mochi::Quaternion const& rotation = pose.GetRotation();
  mochi::real const sign = rotation.data[3] < 0 ? -1 : 1;
  for (int i = 0; i < 3; ++i) {
    input[i] = translation[i];
  }
  for (int i = 0; i < 4; ++i) {
    input[3 + i] = sign * rotation.data[i];
  }
}

} // namespace superdex::lab
