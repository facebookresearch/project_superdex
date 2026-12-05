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

#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/transform_rt.h>

namespace superdex::lab {

using mochi::operator""_r; // real-valued literals (0_r, -9.81_r, ...)

/// A linear (m/s) and angular (rad/s) velocity.
struct Twist {
  mochi::Real3 linear{};
  mochi::Real3 angular{};
};

/// `link`'s pose in `base`'s frame, composed natively in Mochi's real (Invert(base) * link), its
/// quaternion with a non-negative w.
inline mochi::TransformRT RelativePose(
    mochi::TransformRT const& base,
    mochi::TransformRT const& link) {
  mochi::TransformRT relative = mochi::Invert(base) * link;
  if (relative.GetRotation().data[3] < 0) {
    relative.SetRotation(-relative.GetRotation());
  }
  return relative;
}

} // namespace superdex::lab
