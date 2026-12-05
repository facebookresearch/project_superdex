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

#include <mochi_core/mochi_config.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array.h>

namespace superdex::lab {

/// MatrixFromRotation6d refuses rows whose angle has a sine at most this: the square root of
/// float's machine epsilon.
inline constexpr mochi::real kRotation6dMinSine = static_cast<mochi::real>(3.4526698300124393e-4);

namespace details {

/// Divides a row by its largest magnitude, so that squaring it can neither overflow nor underflow,
/// then normalizes it. Returns false for a row that is not finite or is zero.
[[nodiscard]] inline bool NormalizeRotation6dRow(mochi::Real3 const& row, mochi::Real3& outRow) {
  if (!mochi::IsFinite(row)) {
    return false;
  }
  mochi::real const peak = mochi::Max(mochi::Abs(row[0]), mochi::Abs(row[1]), mochi::Abs(row[2]));
  if (peak == 0) {
    return false;
  }
  // Not row * (1 / peak): the reciprocal of a subnormal peak overflows.
  outRow = mochi::Normalize(row / peak);
  return true;
}

} // namespace details

/// The 6D form of a rotation (Zhou et al., CVPR 2019): the matrix's first two rows; the third row
/// is their cross product. (Zhou et al. take columns.)
[[nodiscard]] constexpr mochi::Real6 Rotation6dFromMatrix(mochi::Matrix3x3r const& rotation) {
  return mochi::Real6{
      rotation[0][0],
      rotation[0][1],
      rotation[0][2],
      rotation[1][0],
      rotation[1][1],
      rotation[1][2]};
}

/// The rotation whose first two rows are `rotation6d` made orthonormal (Gram-Schmidt); the third
/// row is their cross product. Returns false, leaving `outRotation` unchanged, when a row is zero
/// or not finite, or the sine of the rows' angle is at most kRotation6dMinSine.
[[nodiscard]] inline bool MatrixFromRotation6d(
    mochi::Real6 const& rotation6d,
    mochi::Matrix3x3r& outRotation) {
  mochi::Real3 row0{};
  mochi::Real3 row1{};
  if (!details::NormalizeRotation6dRow({rotation6d[0], rotation6d[1], rotation6d[2]}, row0) ||
      !details::NormalizeRotation6dRow({rotation6d[3], rotation6d[4], rotation6d[5]}, row1)) {
    return false;
  }
  mochi::Real3 const orthogonal = row1 - mochi::Dot(row1, row0) * row0;
  mochi::real const sine = mochi::Norm(orthogonal);
  if (sine <= kRotation6dMinSine) {
    return false;
  }
  // Normalizing would magnify the rounding `orthogonal` keeps along row0, so remove it again.
  row1 = mochi::Normalize(orthogonal - mochi::Dot(orthogonal, row0) * row0);
  outRotation = mochi::Matrix3x3r{row0, row1, mochi::Cross(row0, row1)};
  return true;
}

} // namespace superdex::lab
