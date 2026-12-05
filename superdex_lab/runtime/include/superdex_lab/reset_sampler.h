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

#include <superdex_robotics/domain_randomization/domain_randomization_episode.h>

#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/span.h>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace superdex::lab {

/// Not a pose: the ranges a task object's pose offset is drawn from, uniform per axis: translation
/// (m), then yaw, roll and pitch (rad). It is a DR pose class, as
/// `robotics::PoseRandomization::domainRandomizationClass` names it (PoseClass). A range [v, v]
/// offsets its axis by exactly v; the default [0, 0] leaves it alone.
/// With `uniformRotation` the rotation is uniform over SO(3) instead, and yaw, roll and pitch
/// must stay [0, 0].
struct PoseClass {
  std::array<double, 2> posX{};
  std::array<double, 2> posY{};
  std::array<double, 2> posZ{};
  std::array<double, 2> yaw{};
  std::array<double, 2> roll{};
  std::array<double, 2> pitch{};
  bool uniformRotation = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::PoseClass)
  MOCHI_FIELD(posX) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(posY) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(posZ) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(yaw) MOCHI_ATTRIBUTE(Units("rad"));
  MOCHI_FIELD(roll) MOCHI_ATTRIBUTE(Units("rad"));
  MOCHI_FIELD(pitch) MOCHI_ATTRIBUTE(Units("rad"));
  MOCHI_FIELD(uniformRotation);
  MOCHI_STRUCT_END()
};

/// A task object whose pose offset is drawn from a named pose class.
struct PoseDraw {
  std::string object;
  std::string poseClass;
};

/// An episode's seed from a run's seed: Derive(seed, "episode", episode).
[[nodiscard]] uint64_t EpisodeSeed(uint64_t seed, int64_t episode);

/// Draws one episode's pose offsets: for each draw, the value [tx, ty, tz, qx, qy, qz, qw] under
/// robotics::SpawnPoseDRKey, where reset-state resolution reads it, its rotation the extrinsic XYZ
/// rotation of (roll, pitch, yaw), or a uniform random rotation (Shoemake's method) for a class
/// with `uniformRotation`. Reset-state resolution pre-multiplies the spawn's rotation by it, which
/// keeps a uniform rotation uniform.
///
/// Each key's draws come from its own stream, seeded by Derive(episodeSeed, key), so adding or
/// removing an object leaves every other object's offsets unchanged. The six axes are drawn in
/// the order x, y, z, yaw, roll, pitch and zero-width axes still take a draw; a
/// uniform rotation takes three draws after the translation's in place of the three angles'. The
/// streams are SplitMix64.
///
/// Returns false and sets `error` when a draw names a class `classes` lacks.
[[nodiscard]] bool SampleResetValues(
    uint64_t episodeSeed,
    mochi::Span<PoseDraw const> draws,
    std::unordered_map<std::string, PoseClass> const& classes,
    mochi::DynamicArray<robotics::DREpisodeEntry>& values,
    std::string& error);

} // namespace superdex::lab
