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

/* @brief Apply override entries to a composed bot (the engine behind the @ref Override mod).
 *
 * @details Removes apply first, then inserts, then sets, then @ref RebuildBotData. Paths use JSON
 * field names and element keys. A struct value sets the members it lists; at an absent optional it
 * engages it with defaults plus those members. `null` clears an optional. Fixed-size and unkeyed
 * arrays, matrices and inline-JSON fields are set whole. Index references in values are written as
 * link or joint names. File paths in values resolve against @p file (unchanged if it is empty).
 *
 * @param[in,out] botPrefab A rebuilt bot (see @ref RebuildBotData).
 * @param[in] entries The entries; disabled ones are skipped.
 * @param[in] file The file that declares the entries, for file paths in values and messages.
 * @param[out] results Optional: issues are added to its @ref ComposeBotResults::issues. When
 * nullptr, they are logged.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success. */
MOCHI_API void ApplyBotOverrides(
    BotPrefab& botPrefab,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    superdex::Error& error);

#if MOCHI_USE_REFLECTION
namespace details {

/* @brief Check what reflection cannot in a mod bot file's JSON: every modification has a known
 * type, and each @ref Override entry has only known keys and a known `op`.
 *
 * @return Empty if fine, else the problem. */
[[nodiscard]] MOCHI_API std::string CheckModBotJson(picojson::value const& modBotJson);

} // namespace details
#endif // MOCHI_USE_REFLECTION

} // namespace superdex::robotics
