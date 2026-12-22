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

#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>

#if MOCHI_USE_REFLECTION
#include <picojson/picojson.h>
#include <simple_reflection/simple_reflection.h>
#endif

namespace superdex::robotics {

constexpr int kMaxOverrideEntries = 10000; ///< Entries in one @ref Override.
constexpr int kMaxOverridePathBytes = 4096; ///< Length of a @ref BotOverrideEntry::at.
constexpr int kMaxOverridePathSteps = 64; ///< Steps in a @ref BotOverrideEntry::at.
constexpr int kMaxOverrideGlobBytes = 256; ///< Length of a glob step (each side of a pair).
constexpr int kMaxOverrideGlobAlternatives = 64; ///< Patterns a glob's `{a,b}` groups expand to.

/* @brief Optional hooks for @ref ApplyOverrides on domain root types that support `replace`/`with`
 * entries. */
struct OverrideOptions {
  /* @brief Apply one `replace`/`with` entry to @p root during the apply phase. Returns the number
   * of matched targets (> 0 on success); on failure, sets @p problem and returns 0. When unset and
   * @ref callerHandlesReplace is false, any `replace`/`with` entry fails loudly instead of being
   * silently skipped. */
  std::function<int(void* root, BotOverrideEntry const& entry, std::string& problem)> applyReplace;
  /* @brief Set true only when the caller itself already handles `replace`/`with` entries (such as
   * @ref ComposeBot). Default false so callers that omit @ref applyReplace fail loudly on
   * `replace`/`with` entries instead of dropping them silently. */
  bool callerHandlesReplace = false;
};

/* @brief Apply reflection-driven @ref BotOverrideEntry edits to any reflected root object.
 *
 * @details Runs the single unified override engine shared by bots, scenes, prefabs and labs:
 * keyed-array globs (`*`, `?`, `{a,b}`), literal-shadows-glob and non-shadowed overlap detection,
 * keyed-array insert/remove on @ref mochi::attribute::OverrideInsertable fields, partial struct
 * merges, optional engage/null-clear, `FilePath` resolution relative to @p file, `NotOverridable`
 * and key-field refusal, report mode (`results->reportOverrides`), per-entry results
 * (`results->overrideEntries`) and structured diagnostics (`results->issues`) with typo hints.
 *
 * Bot-specific rules (`defaultPose/<joint>`, contact pairs, `IndexRef` names, `RebuildBotData`
 * and `fit` provenance) apply only through @ref ApplyBotOverrides. */
#if MOCHI_USE_REFLECTION
MOCHI_API void ApplyOverrides(
    void* root,
    SReflect::TypeInfo const& rootType,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    superdex::Error& error,
    OverrideOptions const& options = {});

/* @brief Typed convenience wrapper over @ref ApplyOverrides. */
template <typename T>
void ApplyOverrides(
    T& root,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    superdex::Error& error,
    OverrideOptions const& options = {}) {
  ApplyOverrides(&root, SReflect::GetTypeInfo<T>(), entries, file, results, error, options);
}
#endif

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
 * @param[in] entries The entries; disabled ones are skipped. Enabled `replace`/`with` entries are
 * refused on direct calls (only @ref ComposeBot resolves file replacements).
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
    Span<BotContactOverride const> legacyContactOverrides = {},
    BotFitProvenance const* fit = nullptr,
    Span<DynamicString const> declaredAbstractPaths = {},
    Span<DynamicString const> unsatisfiedAbstractPaths = {});

/* @brief The values an entry writes in @p botPrefab, as @ref ApplyBotOverrides plans them: each
 * leaf a struct value sets, every match of a glob (pairs in either order, `@skin`, the glob limits)
 * whether or not the value changes, and only the `defaultPose` joints whose DOF count fits the
 * value. Paths are canonical: keys by name, fields by their current name, pair keys sorted with the
 * skin's name for `@skin`. A `replace` entry has none; a disabled entry is planned as if enabled.
 *
 * @param[in] botPrefab The bot the entry applies to: for a child, the bot before its block. For a
 * `defaultPose` glob, pass the bot after the block's other entries (the composed bot will do),
 * since the engine matches pose globs after the block's joint-type changes.
 * @param[in] entry The entry.
 * @param[out] problem Why the entry fails to plan, or empty.
 * @return The paths, sorted and without duplicates. */
[[nodiscard]] MOCHI_API DynamicArray<std::string> ResolveBotOverrideTargets(
    BotPrefab const& botPrefab,
    BotOverrideEntry const& entry,
    std::string& problem);

/* @brief Whether a step of @p at is a glob (unquoted, with `*`, `?` or `{`), as the engine reads
 * it. */
[[nodiscard]] MOCHI_API bool IsBotOverrideGlob(std::string_view at);

/* @brief The key of the contact pair of parties @p a and @p b in @p bot, as override paths name it:
 * `<a>|<b>` sorted, with the skin's name for `@skin`; empty if a party is empty (`@skin` on a bot
 * without a skin). */
[[nodiscard]] MOCHI_API std::string
BotContactPairKey(BotPrefab const& bot, std::string_view a, std::string_view b);

/* @brief @p path as planning walks it in @p bot, without a value: keys by name, fields by their
 * current name, pair keys sorted with the skin's name for `@skin`. Steps inside a value an entry
 * sets whole (fixed and unkeyed arrays, matrices, inline JSON) or below `defaultPose/<joint>` are
 * kept as written.
 *
 * @return The canonical path, or empty if a step does not resolve in @p bot (a missing field or
 * element, an unset optional on the way, any glob step); a contact pair the block would create
 * resolves when its parties exist, set whole or by one member. A malformed pair step (no `|`, an
 * empty party, `@skin` on a bot without a skin) does not resolve. */
[[nodiscard]] MOCHI_API std::string CanonicalBotOverridePath(
    BotPrefab const& bot,
    std::string_view path);

/* @brief The longest prefix of @p path (canonical, see @ref CanonicalBotOverridePath) an override
 * entry may target in @p bot: it stops at a value set whole, at `defaultPose/<joint>`, and at an
 * optional unset in @p bot (an entry may end at it, never pass through it).
 *
 * @return The prefix, or empty if the path does not resolve, the policy refuses a field on it
 * (e.g. a name or `skinBoneLinks`), it ends at a value set member by member (e.g. `links`, or an
 * unset `skin`), or names a joint without degrees of freedom under `defaultPose`. */
[[nodiscard]] MOCHI_API std::string AddressableBotOverridePath(
    BotPrefab const& bot,
    std::string_view path);

/* @brief The override entries that turn @p nominal into @p edited, for a child of @p nominal
 * declared in @p declaringFile: the inverse of @ref ApplyBotOverrides.
 *
 * @details Paths name elements by key and the default pose per joint; index references in values
 * are written as link or joint names, file paths relative to @p declaringFile (left absolute if it
 * is empty), and the skin's side of a contact pair as `@skin`. The child names itself, so
 * @p edited's name is taken as given. Both bots are compared as a child holds them, with a flat
 * skinned bot's bone bindings recorded by link name. A difference no entry may express (e.g. a
 * new link, which the override policy refuses) is left out and reported, as is a result that
 * still differs from @p edited.
 *
 * @param[in] nominal The bot the entries apply to, rebuilt (see @ref RebuildBotData) and unscaled.
 * @param[in] edited The bot they make, rebuilt.
 * @param[in] declaringFile The file that declares the entries.
 * @param[out] issues Optional: what the entries leave out. When nullptr, it is logged.
 * @return The entries, sorted by path. */
[[nodiscard]] MOCHI_API DynamicArray<BotOverrideEntry> DiffBotOverrides(
    BotPrefab const& nominal,
    BotPrefab const& edited,
    std::string_view declaringFile,
    DynamicArray<BotComposeIssue>* issues = nullptr);

#if MOCHI_USE_REFLECTION
/* @brief Expand a document's `abstract` path patterns (using Override glob syntax) against @p root
 * (e.g. a @ref BotPrefab or @ref BotScenePrefab) into canonical target paths.
 *
 * A pattern that matches nothing or targets a structural field (limits, axes, link/joint tree,
 * shapes, render models) fails with @p problem set. Returned paths are sorted and deduplicated. */
[[nodiscard]] MOCHI_API DynamicArray<std::string> ResolveAbstractPatterns(
    void const* root,
    SReflect::TypeInfo const& rootType,
    Span<DynamicString const> patterns,
    std::string& problem);

/* @brief Backstop lint: returns an error message if @p canonicalPath names a structural field
 * (joint limits/axes/type/tree, link tree/shapes/colliders/render models, root structural fields)
 * that should never be listed as abstract; empty string if permitted. */
[[nodiscard]] MOCHI_API std::string ValidateAbstractPathNotStructural(
    SReflect::TypeInfo const& rootType,
    std::string_view canonicalPath);
#endif // MOCHI_USE_REFLECTION

/* @brief True when @p candidate equals @p prefix or lies strictly beneath @p prefix (separated by
 * `/`). Used to check abstract-path satisfaction (ancestor or exact match) and fit-entry scope. */
[[nodiscard]] MOCHI_API bool IsPathAtOrUnder(std::string_view candidate, std::string_view prefix);

namespace details {

/* @brief Append @p issue to @p issues, or log it at its severity when @p issues is nullptr. */
void ReportIssue(BotComposeIssue issue, DynamicArray<BotComposeIssue>* issues);

/* @brief Check that an entry has one shape: `at` (with `value`, `op`, `was`) or `replace` and
 * `with`, the latter naming one file each.
 *
 * @return Empty if fine, else the problem. */
[[nodiscard]] std::string CheckOverrideEntry(BotOverrideEntry const& entry);

/* @brief Apply an Override block whose `replace`/`with` entries were already processed by a
 * composer (only composers may call this; public ApplyBotOverrides rejects enabled replace/with).
 */
void ApplyComposedBotOverrides(
    BotPrefab& botPrefab,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    superdex::Error& error,
    Span<BotContactOverride const> legacyContactOverrides = {},
    BotFitProvenance const* fit = nullptr,
    Span<DynamicString const> declaredAbstractPaths = {},
    Span<DynamicString const> unsatisfiedAbstractPaths = {});

#if MOCHI_USE_REFLECTION
/* @brief Update per-declaration abstract coverage after a batch of committed non-dropped leaf
 * override writes.
 *
 * A whole replacement (exact or ancestor path) satisfies a pending path immediately. A partial
 * child write under a pending reflected struct lazily expands that struct into its serialized
 * non-internal leaf paths in @p pendingAggregateLeaves and removes the written leaves across
 * successive override blocks, clearing @p pending from @p unresolvedPaths once all required leaves
 * have been written AFTER declaration. Never credits writes made before declaration, and never
 * expands arrays or variants as structs. */
MOCHI_API void UpdateAbstractCoverage(
    void const* root,
    SReflect::TypeInfo const& rootType,
    Span<DynamicString const> appliedPaths,
    std::set<std::string>& unresolvedPaths,
    std::map<std::string, std::set<std::string>>& pendingAggregateLeaves);
#endif // MOCHI_USE_REFLECTION

void ApplyBotOverridesPreResolved(
    BotPrefab& botPrefab,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    superdex::Error& error,
    Span<BotContactOverride const> legacyContactOverrides = {},
    BotFitProvenance const* fit = nullptr,
    Span<DynamicString const> declaredAbstractPaths = {},
    Span<DynamicString const> unsatisfiedAbstractPaths = {});

} // namespace details

#if MOCHI_USE_REFLECTION
/* @brief Check what reflection cannot in a mod bot file's JSON: every modification has a known
 * type, and each @ref Override entry has only known keys, a known `op` and one shape.
 *
 * @return Empty if fine, else the problem. */
[[nodiscard]] MOCHI_API std::string CheckModBotJson(picojson::value const& modBotJson);

/* @brief Call @p visit with every file path an entry's value names, as written, with the field
 * that holds it. The value's type comes from the entry's path alone, so this works on an
 * uncomposed file. */
MOCHI_API void ForEachOverrideFilePath(
    BotOverrideEntry const& entry,
    SReflect::detail::FunctionRef<
        void(std::string const& path, SReflect::FieldTypeInfo const& field)> visit);

/* @brief @ref ForEachOverrideFilePath that rewrites: each file path the entry's value names is
 * replaced by what @p rewrite returns for it, unless that is empty. */
MOCHI_API void RewriteOverrideFilePaths(
    BotOverrideEntry& entry,
    SReflect::detail::FunctionRef<
        std::string(std::string const& path, SReflect::FieldTypeInfo const& field)> rewrite);

/* @brief Like @ref RewriteOverrideFilePaths, resolving @p entry.at against any reflected @p
 * rootType (such as @ref BotScenePrefab or @ref BotPrefab) via canonical @c SReflect::ParsePath. */
MOCHI_API void RewriteOverrideFilePaths(
    BotOverrideEntry& entry,
    SReflect::TypeInfo const& rootType,
    SReflect::detail::FunctionRef<
        std::string(std::string const& path, SReflect::FieldTypeInfo const& field)> rewrite);
#endif // MOCHI_USE_REFLECTION

} // namespace superdex::robotics
