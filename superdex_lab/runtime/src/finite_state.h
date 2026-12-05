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
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/span.h>

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace mochi {
class Actor;
} // namespace mochi

namespace superdex::lab {

/// One bound scene actor's state at the end of a control step, as the env's finite check reads it.
struct ActorStateSnapshot {
  /// The root pose: rotation xyzw, then translation xyz.
  std::array<mochi::real, 7> root{};
  /// A rigid actor's linear and angular velocity; zero for other kinds.
  std::array<mochi::real, 6> velocity{};
  /// An articulated actor's joint positions and velocities (the robot's, or a passive
  /// articulation's links); empty for other kinds.
  std::vector<mochi::real> jointPositions;
  std::vector<mochi::real> jointVelocities;
};

/// Reads each actor's state into `states`, one per actor: its root pose, a dynamic rigid actor's
/// velocities, and an articulated actor's joint positions and velocities. Returns false when Mochi
/// cannot read one.
[[nodiscard]] bool CaptureStates(
    mochi::Span<mochi::Actor const* const> actors,
    std::vector<ActorStateSnapshot>& states);

/// Where a snapshot holds a value that is not finite: the actor's index in the snapshots, the part
/// and the value's index in it.
struct NonFiniteValue {
  enum class Part { Root, Velocity, JointPosition, JointVelocity };
  std::size_t actor = 0;
  Part part = Part::Root;
  std::size_t index = 0;
};

/// The first value of `states` that is not finite, in snapshot order and then root, velocity,
/// joint positions and joint velocities; nothing when all are finite.
[[nodiscard]] std::optional<NonFiniteValue> FirstNonFinite(
    mochi::Span<ActorStateSnapshot const> states);

/// Whether every value of every snapshot is finite. TaskEnv ends an episode as NonFinite, before
/// judging it, when this is false for its bound actors.
[[nodiscard]] bool StatesFinite(mochi::Span<ActorStateSnapshot const> states);

/// Whether every speed of every snapshot is at most `maxSpeed`: a rigid actor's linear and angular
/// speed and each joint speed of an articulated actor (see StateBounds).
[[nodiscard]] bool SpeedsWithin(mochi::Span<ActorStateSnapshot const> states, double maxSpeed);

/// Whether each position of `now` lies at most `maxDistance` from the position of `start` at its
/// index.
[[nodiscard]] bool PositionsWithin(
    mochi::Span<mochi::Real3 const> now,
    mochi::Span<mochi::Real3 const> start,
    double maxDistance);

} // namespace superdex::lab
