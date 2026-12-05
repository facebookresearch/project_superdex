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

#include <superdex_lab/math/pose.h>

#include <mochi_core/mochi_config.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/quaternion.h>
#include <mochi_core/utils/span.h>

namespace mochi {
class Actor;
} // namespace mochi

namespace superdex::lab {

/// The world velocity of point `pointLocal` (in the actor's frame) of a dynamic rigid actor or
/// articulated link, and the actor's angular velocity, as of the last physics step. Mochi reports
/// the center of mass's velocity; this moves it to the point.
[[nodiscard]] Twist ReadWorldTwist(mochi::Actor const* actor, mochi::Real3 const& pointLocal);

/// The kinetic energy (J) of bodies that move together, split into translation, rotation about an
/// axis (spin, about a tool's shaft) and the rest of the rotation (wobble).
struct KineticEnergy {
  double translation = 0.0;
  double spin = 0.0;
  double wobble = 0.0;
};

/// A body's mass, its moment of inertia about its center of mass in its own axes (xx, xy, xz, yy,
/// yz, zz, as Mochi's GetRigidMomentOfInertiaLocal), its axes in the world, and its center of
/// mass's velocity and its angular velocity in the world.
struct BodyMotion {
  mochi::real mass = 0;
  mochi::Real6 inertiaLocal{};
  mochi::Quaternion rotation{};
  mochi::Real3 linear{};
  mochi::Real3 angular{};
};

/// The bodies' kinetic energy: the sums of each body's ½ m |v|², ½ ω_sᵀ I ω_s with
/// ω_s = (ω · axis) axis, and ½ ωᵀ I ω less that, I its inertia in world axes; `axis` is a unit
/// vector in the world.
[[nodiscard]] KineticEnergy KineticEnergyOf(
    mochi::Span<BodyMotion const> bodies,
    mochi::Real3 const& axis);

/// The kinetic energy of dynamic rigid actors or articulated links as of the last physics step,
/// spin about the first one's local z axis (a tool's shaft); zero without bodies.
[[nodiscard]] KineticEnergy ReadKineticEnergy(mochi::Span<mochi::Actor const* const> bodies);

/// Which part of a pose a pose feature writes.
enum class PoseFeature : uint8_t {
  Translation, // x, y, z
  Quaternion, // x, y, z, w
  QuaternionUnique, // x, y, z, w with w >= 0 (mjlab's quat_unique)
  Rotation6d, // first two rows of the rotation matrix (see Rotation6dFromMatrix)
};

/// Writes `feature` of `pose` as floats; `out` must hold `PoseFeatureWidth(feature)` values.
void WritePoseFeature(mochi::TransformRT const& pose, PoseFeature feature, mochi::Span<float> out);

[[nodiscard]] int PoseFeatureWidth(PoseFeature feature);

} // namespace superdex::lab
