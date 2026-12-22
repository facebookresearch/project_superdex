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

#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <string>
#include <string_view>

#if MOCHI_USE_REFLECTION
#include <picojson/picojson.h>
#endif

namespace superdex::robotics {

constexpr int kMaxOverrideEntries = 10000; ///< Entries in one @ref Override.
constexpr int kMaxOverridePathBytes = 4096; ///< Length of a @ref BotOverrideEntry::at.
constexpr int kMaxOverridePathSteps = 64; ///< Steps in a @ref BotOverrideEntry::at.
constexpr int kMaxOverrideGlobBytes = 256; ///< Length of a glob step (each side of a pair).
constexpr int kMaxOverrideGlobAlternatives = 64; ///< Patterns a glob's `{a,b}` groups expand to.

/* @brief Apply override entries to a composed bot (the engine behind the @ref Override mod).
 *
 * @details Entries are a set. In order: removes, inserts (by key), sets, @ref RebuildBotData,
 * then each joint's default pose restored by name (zeros for a joint whose DOF count changed),
 * `defaultPose/<joint>` entries and a rebuild that clamps the pose to the joint limits. Then a
 * transmission or tendon on a joint whose DOF count changed, or a sensor reading a removed
 * sensor, fails the entries that caused it.
 *
 * Paths use JSON field names and element keys. A struct value sets the members it lists; at an
 * absent optional it engages it with defaults plus those members. `null` clears an optional.
 * Fixed-size and unkeyed arrays, matrices and inline-JSON fields are set whole. Index references in
 * values are written as link or joint names. File paths in values resolve against @p file
 * (unchanged if it is empty).
 *
 * Keyed steps may be globs (`*`, `?`, `{a,b}`); a quoted step is literal. A glob skips matches
 * the rest of its path does not resolve in. A literal entry shadows glob entries on the same
 * value, its parts and what holds it; other overlaps fail every entry involved. Contact pairs
 * are `contactOverrides/<a>|<b>` in either order, with `@skin` for the skin; a set on a missing
 * pair creates it.
 *
 * @param[in,out] botPrefab A rebuilt bot (see @ref RebuildBotData).
 * @param[in] entries The entries; disabled ones and `replace` entries (applied by @ref ComposeBot)
 * are skipped.
 * @param[in] file The file that declares the entries, for file paths in values and messages.
 * @param[in,out] results Optional: reads @ref ComposeBotResults::reportOverrides, adds to its
 * issues and sets its overrideEntries. When nullptr, issues are logged.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @param[in] legacyContactOverrides The recipe's legacy @ref ModBotPrefab::contactOverrides: an
 * entry on one of those pairs fails. */
MOCHI_API void ApplyBotOverrides(
    BotPrefab& botPrefab,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    superdex::Error& error,
    Span<BotContactOverride const> legacyContactOverrides = {});

namespace details {

/* @brief Check that an entry has one shape: `at` (with `value`, `op`, `was`) or `replace` and
 * `with`, the latter naming one file each.
 *
 * @return Empty if fine, else the problem. */
[[nodiscard]] std::string CheckOverrideEntry(BotOverrideEntry const& entry);

} // namespace details

#if MOCHI_USE_REFLECTION
namespace details {

/* @brief Check what reflection cannot in a mod bot file's JSON: every modification has a known
 * type, and each @ref Override entry has only known keys and a known `op`.
 *
 * @return Empty if fine, else the problem. */
[[nodiscard]] MOCHI_API std::string CheckModBotJson(picojson::value const& modBotJson);

/* @brief Call @p visit with every file path an entry's value names, as written, with the field
 * that holds it. The value's type comes from the entry's path alone, so this works on an
 * uncomposed file. */
void ForEachOverrideFilePath(
    BotOverrideEntry const& entry,
    SReflect::detail::FunctionRef<
        void(std::string const& path, SReflect::FieldTypeInfo const& field)> visit);

} // namespace details
#endif // MOCHI_USE_REFLECTION

} // namespace superdex::robotics
