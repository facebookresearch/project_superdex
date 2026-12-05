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

#include "pose_features.h"

#include "sensors/rotation_6d.h"

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/quaternion_utils.h>
#include <mochi_physics/mochi_physics.h>

namespace superdex::lab {

Twist ReadWorldTwist(mochi::Actor const* actor, mochi::Real3 const& pointLocal) {
  mochi::Real3 const com = actor->GetRigidCenterOfMassLocal(mochi::ErrorAssert{});
  mochi::Real3 const lever = actor->GetRootTransform().TransformDirection(pointLocal - com);
  mochi::Real3 const angular = actor->GetAngularVelocity(mochi::ErrorAssert{});
  return {
      .linear = actor->GetLinearVelocity(mochi::ErrorAssert{}) + mochi::Cross(angular, lever),
      .angular = angular};
}

namespace {

/* wᵀ I w for a symmetric I given as xx, xy, xz, yy, yz, zz. */
double InertiaForm(mochi::Real6 const& inertia, mochi::Real3 const& w) {
  double const x = w[0];
  double const y = w[1];
  double const z = w[2];
  return inertia[0] * x * x + inertia[3] * y * y + inertia[5] * z * z +
      2.0 * (inertia[1] * x * y + inertia[2] * x * z + inertia[4] * y * z);
}

} // namespace

KineticEnergy KineticEnergyOf(mochi::Span<BodyMotion const> bodies, mochi::Real3 const& axis) {
  KineticEnergy energy;
  for (BodyMotion const& body : bodies) {
    mochi::Real3 const spin = mochi::Dot(body.angular, axis) * axis;
    // ωᵀ (R I Rᵀ) ω is (Rᵀ ω)ᵀ I (Rᵀ ω): the forms in the body's own axes.
    mochi::TransformRT const worldFromBody{body.rotation};
    double const whole =
        InertiaForm(body.inertiaLocal, worldFromBody.TransformDirectionInverse(body.angular));
    double const about =
        InertiaForm(body.inertiaLocal, worldFromBody.TransformDirectionInverse(spin));
    energy.translation += 0.5 * body.mass * mochi::Dot(body.linear, body.linear);
    energy.spin += 0.5 * about;
    energy.wobble += 0.5 * (whole - about);
  }
  return energy;
}

KineticEnergy ReadKineticEnergy(mochi::Span<mochi::Actor const* const> bodies) {
  if (bodies.empty()) {
    return {};
  }
  std::vector<BodyMotion> motions;
  motions.reserve(bodies.size());
  for (mochi::Actor const* actor : bodies) {
    motions.push_back(
        {.mass = actor->GetMass(mochi::ErrorAssert{}),
         .inertiaLocal = actor->GetRigidMomentOfInertiaLocal(mochi::ErrorAssert{}),
         .rotation = actor->GetRootTransform().GetRotation(),
         .linear = actor->GetLinearVelocity(mochi::ErrorAssert{}),
         .angular = actor->GetAngularVelocity(mochi::ErrorAssert{})});
  }
  mochi::Real3 const axis =
      bodies[0]->GetRootTransform().TransformDirection(mochi::Real3{0.0f, 0.0f, 1.0f});
  return KineticEnergyOf({motions.data(), motions.size()}, axis);
}

int PoseFeatureWidth(PoseFeature feature) {
  switch (feature) {
    case PoseFeature::Translation:
      return 3;
    case PoseFeature::Quaternion:
    case PoseFeature::QuaternionUnique:
      return 4;
    case PoseFeature::Rotation6d:
      return 6;
  }
  return 0;
}

void WritePoseFeature(mochi::TransformRT const& pose, PoseFeature feature, mochi::Span<float> out) {
  switch (feature) {
    case PoseFeature::Translation:
      for (int i = 0; i < 3; ++i) {
        out[i] = static_cast<float>(pose.GetTranslation()[i]);
      }
      return;
    case PoseFeature::Quaternion:
      out[0] = static_cast<float>(pose.GetRotation().data[0]);
      out[1] = static_cast<float>(pose.GetRotation().data[1]);
      out[2] = static_cast<float>(pose.GetRotation().data[2]);
      out[3] = static_cast<float>(pose.GetRotation().data[3]);
      return;
    case PoseFeature::QuaternionUnique: {
      mochi::Quaternion const q = pose.GetRotation();
      float const sign = q.data[3] < 0 ? -1.0f : 1.0f;
      for (int i = 0; i < 4; ++i) {
        out[i] = sign * static_cast<float>(q.data[i]);
      }
      return;
    }
    case PoseFeature::Rotation6d: {
      mochi::Real6 const r = Rotation6dFromMatrix(mochi::ToMatrix3x3(pose.GetRotation()));
      for (int i = 0; i < 6; ++i) {
        out[i] = static_cast<float>(r[i]);
      }
      return;
    }
  }
}

} // namespace superdex::lab
