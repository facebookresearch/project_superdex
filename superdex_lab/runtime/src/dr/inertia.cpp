/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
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

// The pseudo-inertia perturbation follows Rucker and Wensing (2022) in the steps of mjlab's
// dr.pseudo_inertia (https://github.com/mujocolab/mjlab, src/mjlab/envs/mdp/dr/body.py), licensed
// under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// Copyright 2025, The mjlab Developers.
// Modified by Meta Platforms, Inc. and affiliates.

#include "dr/inertia.h"

#include <cmath>

namespace superdex::lab::dr {
namespace {

using Mat3d = std::array<double, 9>;
using Mat4d = std::array<std::array<double, 4>, 4>;

/* The lower Cholesky factor of a symmetric matrix; false when it is not positive definite. */
bool Cholesky(Mat4d const& a, Mat4d& lower) {
  lower = {};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = a[i][j];
      for (int k = 0; k < j; ++k) {
        sum -= lower[i][k] * lower[j][k];
      }
      if (i == j) {
        if (!(sum > 0.0)) {
          return false;
        }
        lower[i][i] = std::sqrt(sum);
      } else {
        lower[i][j] = sum / lower[j][j];
      }
    }
  }
  return true;
}

/* The inertia at the origin of a body with `inertia` at its center of mass `com`, or back with
 * `sign` = -1 (the parallel axis theorem). */
Mat3d ShiftInertia(Mat3d inertia, double mass, Vec3d const& com, double sign) {
  double const cc = com[0] * com[0] + com[1] * com[1] + com[2] * com[2];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      inertia[r * 3 + c] += sign * mass * ((r == c ? cc : 0.0) - com[r] * com[c]);
    }
  }
  return inertia;
}

} // namespace

bool Perturb(
    MassProperties const& body,
    PseudoInertiaPerturbation const& perturbation,
    MassProperties& out) {
  Mat3d const ic{
      body.inertia[0],
      body.inertia[1],
      body.inertia[2],
      body.inertia[1],
      body.inertia[3],
      body.inertia[4],
      body.inertia[2],
      body.inertia[4],
      body.inertia[5]};
  Mat3d const io = ShiftInertia(ic, body.mass, body.com, 1.0);
  double const halfTrace = 0.5 * (io[0] + io[4] + io[8]);
  Mat4d j{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      j[r][c] = (r == c ? halfTrace : 0.0) - io[r * 3 + c];
    }
    j[r][3] = j[3][r] = body.mass * body.com[r];
  }
  j[3][3] = body.mass;
  Mat4d lower;
  if (!Cholesky(j, lower)) {
    return false;
  }

  Vec3d const& d = perturbation.d;
  Vec3d const& t = perturbation.t;
  double const scale = std::exp(perturbation.alpha);
  Mat4d const u{{
      {scale * std::exp(d[0]), 0.0, 0.0, scale * t[0]},
      {0.0, scale * std::exp(d[1]), 0.0, scale * t[1]},
      {0.0, 0.0, scale * std::exp(d[2]), scale * t[2]},
      {0.0, 0.0, 0.0, scale},
  }};
  Mat4d f{};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      for (int k = 0; k < 4; ++k) {
        f[r][c] += u[r][k] * lower[k][c];
      }
    }
  }
  Mat4d jp{};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      for (int k = 0; k < 4; ++k) {
        jp[r][c] += f[r][k] * f[c][k];
      }
    }
  }

  out.mass = jp[3][3];
  out.com = {jp[0][3] / out.mass, jp[1][3] / out.mass, jp[2][3] / out.mass};
  double const trace = jp[0][0] + jp[1][1] + jp[2][2];
  Mat3d origin{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      origin[r * 3 + c] = (r == c ? trace : 0.0) - jp[r][c];
    }
  }
  Mat3d const com = ShiftInertia(origin, out.mass, out.com, -1.0);
  out.inertia = {com[0], com[1], com[2], com[4], com[5], com[8]};
  return true;
}

} // namespace superdex::lab::dr
