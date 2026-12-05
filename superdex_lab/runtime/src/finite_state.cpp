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

#include "finite_state.h"

#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <utility>

namespace superdex::lab {

namespace {

template <typename Values>
std::optional<std::size_t> FirstNonFiniteIn(Values const& values) {
  auto const it = std::find_if(
      std::begin(values), std::end(values), [](mochi::real v) { return !std::isfinite(v); });
  if (it == std::end(values)) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(std::distance(std::begin(values), it));
}

double SquaredNorm(double x, double y, double z) {
  return x * x + y * y + z * z;
}

} // namespace

bool CaptureStates(
    mochi::Span<mochi::Actor const* const> actors,
    std::vector<ActorStateSnapshot>& states) {
  states.resize(actors.size());
  mochi::Error status;
  for (std::size_t a = 0; a < actors.size(); ++a) {
    mochi::Actor const* const actor = actors[a];
    ActorStateSnapshot& state = states[a];
    mochi::TransformRT const root = actor->GetRootTransform();
    mochi::Real4 const q = root.GetRotation().ToReal4();
    mochi::Real3 const p = root.GetTranslation();
    state.root = {q[0], q[1], q[2], q[3], p[0], p[1], p[2]};
    if (actor->GetType() == mochi::ActorType::Articulated) {
      auto const dofs = static_cast<std::size_t>(actor->GetNumDofs());
      state.jointPositions.resize(dofs);
      state.jointVelocities.resize(dofs);
      actor->GetArticulatedPose(
          mochi::Span<mochi::real>{state.jointPositions.data(), dofs}, status);
      actor->GetArticulatedJointVelocities(
          mochi::Span<mochi::real>{state.jointVelocities.data(), dofs}, status);
    } else if (!actor->IsStatic()) {
      mochi::Real3 const linear = actor->GetLinearVelocity(status);
      mochi::Real3 const angular = actor->GetAngularVelocity(status);
      state.velocity = {linear[0], linear[1], linear[2], angular[0], angular[1], angular[2]};
    }
  }
  return status.IsOK();
}

std::optional<NonFiniteValue> FirstNonFinite(mochi::Span<ActorStateSnapshot const> states) {
  using Part = NonFiniteValue::Part;
  for (std::size_t a = 0; a < states.size(); ++a) {
    ActorStateSnapshot const& state = states[a];
    std::pair<Part, std::optional<std::size_t>> const parts[] = {
        {Part::Root, FirstNonFiniteIn(state.root)},
        {Part::Velocity, FirstNonFiniteIn(state.velocity)},
        {Part::JointPosition, FirstNonFiniteIn(state.jointPositions)},
        {Part::JointVelocity, FirstNonFiniteIn(state.jointVelocities)}};
    for (auto const& [part, index] : parts) {
      if (index) {
        return NonFiniteValue{.actor = a, .part = part, .index = *index};
      }
    }
  }
  return std::nullopt;
}

bool StatesFinite(mochi::Span<ActorStateSnapshot const> states) {
  return !FirstNonFinite(states).has_value();
}

bool SpeedsWithin(mochi::Span<ActorStateSnapshot const> states, double maxSpeed) {
  double const limit = maxSpeed * maxSpeed;
  return std::all_of(states.begin(), states.end(), [&](ActorStateSnapshot const& state) {
    std::array<mochi::real, 6> const& v = state.velocity;
    return SquaredNorm(v[0], v[1], v[2]) <= limit && SquaredNorm(v[3], v[4], v[5]) <= limit &&
        std::all_of(
               state.jointVelocities.begin(),
               state.jointVelocities.end(),
               [maxSpeed](mochi::real q) { return std::abs(q) <= maxSpeed; });
  });
}

bool PositionsWithin(
    mochi::Span<mochi::Real3 const> now,
    mochi::Span<mochi::Real3 const> start,
    double maxDistance) {
  for (std::size_t i = 0; i < now.size(); ++i) {
    mochi::Real3 const d = now[i] - start[i];
    if (SquaredNorm(d[0], d[1], d[2]) > maxDistance * maxDistance) {
      return false;
    }
  }
  return true;
}

} // namespace superdex::lab
