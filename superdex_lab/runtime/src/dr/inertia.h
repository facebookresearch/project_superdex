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

#include <array>

namespace superdex::lab::dr {

using Vec3d = std::array<double, 3>;

/* A body's mass properties; inertia is Mochi's upper triangle [ixx, ixy, ixz, iyy, iyz, izz] at
 * the center of mass, in the body frame. */
struct MassProperties {
  double mass = 0.0;
  Vec3d com{};
  std::array<double, 6> inertia{};
};

/* A pseudo-inertia perturbation without shear (Rucker & Wensing 2022, mjlab's
 * `dr.pseudo_inertia`): `alpha` scales mass and inertia by exp(2 alpha), `d` stretches the body
 * along its axes and `t` shifts its center of mass [m]. */
struct PseudoInertiaPerturbation {
  double alpha = 0.0;
  Vec3d d{};
  Vec3d t{};
};

/* The body's mass properties after the perturbation, physically valid for any perturbation
 * (mjlab's `dr.pseudo_inertia`); false when the body's pseudo-inertia is not positive definite. */
bool Perturb(
    MassProperties const& body,
    PseudoInertiaPerturbation const& perturbation,
    MassProperties& out);

} // namespace superdex::lab::dr
