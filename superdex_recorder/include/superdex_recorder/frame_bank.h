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
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/dynamic_string.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/span.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>

namespace superdex::recorder {

class EpisodeReader;

/** @brief Filename extension used for packed frame banks. */
inline constexpr std::string_view kFrameBankExtension = ".superdex_framebank";

/** @brief Controller target fields retained in a bank for inspection.
 * These fields are distinct from the actor pose-controller targets that @ref EpisodeRestorer
 * applies. */
inline constexpr std::array<std::string_view, 4> kBankTargetFields{
    "joint_position_target",
    "target_translation_xyz",
    "target_quaternion_xyzw",
    "closure_target",
};

/** @brief A recorded actor's state in flat, frame-major arrays.
 * Static actors have only pose data, with one row if the pose never changed. Unused or
 * unrecorded fields are empty. Joint values follow actor degree-of-freedom order; rod
 * displacements store XYZ per node. */
struct BankActor {
  /** @brief Recorded data path used to identify this actor. */
  mochi::DynamicString path{};
  /** @brief Original scene actor name used for binding. */
  mochi::DynamicString runtimeName{};
  /** @brief Optional task spawn name used for binding; empty when none was recorded. */
  mochi::DynamicString spawnName{};
  /** @brief Recorded type: rigid, articulated, soft or rod. */
  mochi::DynamicString type{};
  /** @brief Whether only pose data is stored, with one row if the actor never moved. */
  bool isStatic = false;
  /** @brief XYZW quaternion for every stored pose, including dynamic rigid actors. */
  mochi::DynamicArray<mochi::real> rootRotations{},
      rootTranslations{}; /**< @brief XYZ root translation [m].
                           * Empty for dynamic rigid actors, which use @ref comTranslations. */
  /** @brief Dynamic rigid state: XYZ center of mass [m], linear [m/s] and angular [rad/s] velocity.
   */
  mochi::DynamicArray<mochi::real> comTranslations{}, linearVelocities{}, angularVelocities{};
  /** @brief Articulated positions and velocities, one value per degree of freedom per frame. */
  mochi::DynamicArray<mochi::real> jointPositions{}, jointVelocities{};
  /** @brief Optional articulated pose-controller targets and applied joint efforts. */
  mochi::DynamicArray<mochi::real> controllerTargets{}, jointEfforts{};
  /** @brief Local soft/rod displacements and node velocities.
   * Rod displacements are XYZ per node. */
  mochi::DynamicArray<mochi::real> displacements{}, nodeVelocities{};
  /** @brief Rod frame axes, XYZ per element per frame. */
  mochi::DynamicArray<mochi::real> elementFrameAxes{};
};

/** @brief Returns the row for `frameIndex`, or 0 for a static actor that never moved.
 */
inline size_t GetBankRow(BankActor const& actor, size_t frameIndex) {
  return actor.isStatic && actor.rootTranslations.size() == 3 ? 0 : frameIndex;
}

/** @brief One recorded controller target, held at each frame from its latest sample. */
struct BankTarget {
  /** @brief One of @ref kBankTargetFields. */
  mochi::DynamicString name{};
  /** @brief Number of scalar values per frame. */
  int32_t width = 0;
  /** @brief Frame-major values, width per frame; NaN before the first sample. */
  mochi::DynamicArray<mochi::real> values{};
};

/** @brief Target fields of one recorded robotics controller, retained for inspection. */
struct BankController {
  /** @brief Index of the controller's articulated robot in @ref BankEpisode::actors. */
  int32_t robotActor = -1;
  /** @brief Recorded controller ID within its robot. */
  mochi::DynamicString id{};
  /** @brief Recorded target fields; these do not contain the controller's internal state. */
  mochi::DynamicArray<BankTarget> targets{};
};

/** @brief One application-provided episode property. */
struct BankProperty {
  /** @brief Original string key and value. */
  mochi::DynamicString key{}, value{};
};

/** @brief Recorded state and selected controller targets from one episode. */
struct BankEpisode {
  /** @brief Source recording relative to the common recordings directory, or absolute if needed.
   */
  mochi::DynamicString source{};
  /** @brief Application-provided episode properties. */
  mochi::DynamicArray<BankProperty> properties{};
  /** @brief Recorded frame numbers, indexed by the restorer's zero-based frame index. */
  mochi::DynamicArray<int64_t> frames{};
  /** @brief Scene time and last time-step duration [s], one value per frame. */
  mochi::DynamicArray<double> simulationTimesSec{}, stepDtsSec{};
  /** @brief Recorded actors sorted by path. */
  mochi::DynamicArray<BankActor> actors{};
  /** @brief Selected robotics controller targets, not reapplied by @ref EpisodeRestorer. */
  mochi::DynamicArray<BankController> controllers{};
};

/** @brief Episodes packed into one file for repeated frame restoration without reading RRDs. */
struct FrameBank {
  /** @brief Episodes in packing order. */
  mochi::DynamicArray<BankEpisode> episodes{};
};

/** @brief Reads restore state, episode properties and recorded @ref kBankTargetFields.
 * Efforts and targets hold from their latest sample. Requires valid physics frames and actor state
 * at each required frame; returns an empty episode on failure. This and @ref PackFrameBank are in
 * `superdex_recorder_physics`; the other bank operations need only `superdex_recorder_banks`. */
BankEpisode ReadBankEpisode(EpisodeReader const& recording, mochi::Error& error);

/** @brief Reads a non-empty list of recordings into a bank in the supplied order.
 * Source paths are relative to their common directory. This does not require identical actors
 * across episodes; @ref EpisodeRestorer checks that when binding. Returns an empty bank on failure.
 */
FrameBank PackFrameBank(mochi::Span<std::filesystem::path const> recordings, mochi::Error& error);

/** @brief Writes a bank's binary data and layout hash, replacing any existing file at path.
 * The same bank writes the same bytes. The parent directory must already exist; encoding and
 * file-write failures set error. */
void SaveFrameBank(FrameBank const& bank, std::filesystem::path const& path, mochi::Error& error);

/** @brief Loads a non-empty bank into shared ownership; returns nullptr on failure.
 * Rejects corrupt files, trailing bytes, incompatible struct layouts and other Mochi precision;
 * re-pack incompatible banks from their recordings. Earlier hashes of the same layout are
 * accepted. */
std::shared_ptr<FrameBank const> LoadFrameBank(
    std::filesystem::path const& path,
    mochi::Error& error);

} // namespace superdex::recorder
