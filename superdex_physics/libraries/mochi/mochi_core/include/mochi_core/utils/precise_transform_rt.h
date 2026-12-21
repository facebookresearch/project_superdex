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

#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/transform_rt.h>

namespace mochi {

// Re-expresses `p`, a position relative to `from`, relative to `to`. The origins are subtracted
// first, in double, so that `p` doesn't round at their scale; the result rounds to real.
[[nodiscard]] MOCHI_FORCE_INLINE Real3
Rebase(Real3 const& p, Double3 const& from, Double3 const& to) {
  return StaticCast<Real3>((from - to) + StaticCast<Double3>(p));
}

// Rebases the translation of a pose.
[[nodiscard]] MOCHI_FORCE_INLINE TransformRT
Rebase(TransformRT pose, Double3 const& from, Double3 const& to) {
  pose.SetTranslation(Rebase(pose.GetTranslation(), from, to));
  return pose;
}

// A rigid transform whose translation is in double, for poses far from the world origin.
struct PreciseTransformRT {
  Quaternion rotation{};
  Double3 translation{};

  [[nodiscard]] MOCHI_FORCE_INLINE Double3 TranslationRounding() const {
    return translation - StaticCast<Double3>(StaticCast<Real3>(translation));
  }

  MOCHI_STRUCT_BEGIN(mochi::PreciseTransformRT)
  MOCHI_FIELD(rotation)
  MOCHI_FIELD(translation)
  MOCHI_STRUCT_END()
};

[[nodiscard]] MOCHI_FORCE_INLINE PreciseTransformRT ToPreciseTransformRT(TransformRT const& pose) {
  return {
      .rotation = pose.GetRotation(), .translation = StaticCast<Double3>(pose.GetTranslation())};
}

// Inverse of ToTransformRT, given the TranslationRounding that it lost.
[[nodiscard]] MOCHI_FORCE_INLINE PreciseTransformRT
ToPreciseTransformRT(TransformRT const& rounded, Double3 const& translationRounding) {
  return {
      .rotation = rounded.GetRotation(),
      .translation = StaticCast<Double3>(rounded.GetTranslation()) + translationRounding};
}

[[nodiscard]] MOCHI_FORCE_INLINE TransformRT ToTransformRT(PreciseTransformRT const& pose) {
  return TransformRT{pose.rotation, StaticCast<Real3>(pose.translation)};
}

// Rounds the pose relative to `origin`, in the same axes: only the relative translation rounds.
[[nodiscard]] MOCHI_FORCE_INLINE TransformRT
ToTransformRT(PreciseTransformRT const& pose, Double3 const& origin) {
  return TransformRT{pose.rotation, StaticCast<Real3>(pose.translation - origin)};
}

// Rotates a double vector by a unit quaternion, normalized in double first: a float unit quaternion
// is unit only to float precision, which would otherwise distort a far vector by as much.
[[nodiscard]] MOCHI_FORCE_INLINE Double3
RotateNormalized(Quaternion const& rotation, Double3 const& v) {
  // Quaternion::operator*(Vec4r)'s formula, with the normalization folded into its factor 2.
  Double3 const q{rotation.data[0], rotation.data[1], rotation.data[2]};
  auto const w = static_cast<double>(rotation.data[3]);
  return v + (2.0 / (Dot(q, q) + w * w)) * Cross(q, Cross(q, v) + w * v);
}

[[nodiscard]] MOCHI_FORCE_INLINE PreciseTransformRT
operator*(PreciseTransformRT const& a, TransformRT const& b) {
  return {
      .rotation = a.rotation * b.GetRotation(),
      .translation =
          a.translation + RotateNormalized(a.rotation, StaticCast<Double3>(b.GetTranslation()))};
}

// Returns `a⁻¹·b`. Only the difference of the translations needs double: rotating it after
// rounding adds an error relative to its size, like rounding the result.
[[nodiscard]] MOCHI_FORCE_INLINE TransformRT
InvertAndCompose(PreciseTransformRT const& a, PreciseTransformRT const& b) {
  Quaternion const aInv = a.rotation.GetConjugate();
  return TransformRT{aInv * b.rotation, aInv * StaticCast<Real3>(b.translation - a.translation)};
}

} // namespace mochi
