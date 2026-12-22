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
#include <superdex_physics.h>
#include <superdex_robotics/superdex_robotics.h>

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>

namespace superdex::robotics {

struct IBotLoader;

/**
 * @brief Add a new link and connecting joint as a child to an existing link.
 *
 * @param[in,out] botPrefab Bot parameters to modify.
 * @param[in] parentLinkIdx The parent link to attach the new child link to.
 * @param[in] baseName The base name used for naming the new link and joint; actual names may
 * differ.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API int
AddLink(BotPrefab& botPrefab, int parentLinkIdx, std::string_view baseName, superdex::Error& error);

/**
 * @brief Remove a link and all of its descendants from a bot.
 *
 * @param[in,out] botPrefab Bot parameters to modify.
 * @param[in] linkIdx Index of the link to remove.
 * @param[in] keepParentJoint If true, the parent joint of the remove link will be kept.
 * @param[in] loader Bot loader, to read the skinning of nested soft actors without a link.
 * @param[out] outNewParentIdx Index of the removed link's parent after removal.
 * @param[out] outConnectingJoint Joint that connected the removed link to its parent.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void RemoveLinkAndDescendants(
    BotPrefab& botPrefab,
    int linkIdx,
    bool keepParentJoint,
    IBotLoader const& loader,
    int& outNewParentIdx,
    BotJointPrefab& outConnectingJoint,
    superdex::Error& error);

/**
 * @brief Remove a link, its parent joint, and all of its descendants from a bot.
 *
 * @param[in,out] botPrefab Bot parameters to modify.
 * @param[in] linkIdx Index of the link to remove.
 * @param[in] loader Bot loader, to read the skinning of nested soft actors without a link.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void RemoveLinkAndDescendants(
    BotPrefab& botPrefab,
    int linkIdx,
    IBotLoader const& loader,
    superdex::Error& error);

/**
 * @brief Apply an @ref AttachLink modification to a bot, resolving parent link by name.
 *
 * @param[in,out] botPrefab Bot parameters to modify.
 * @param[in] mod The @ref AttachLink modification to apply.
 * @param[in] loader Bot loader.
 * @param[in] validate Unused.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void ApplyMod(
    BotPrefab& botPrefab,
    AttachLink const& mod,
    IBotLoader const& loader,
    bool validate,
    superdex::Error& error);

/**
 * @brief Apply an @ref AttachBot modification to a bot, resolving parent link by name.
 *
 * @param[in,out] botPrefab Bot parameters to modify.
 * @param[in] mod The @ref AttachBot modification to apply.
 * @param[in] loader Bot loader.
 * @param[in] validate Validate the attached bot when it is loaded.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void ApplyMod(
    BotPrefab& botPrefab,
    AttachBot const& mod,
    IBotLoader const& loader,
    bool validate,
    superdex::Error& error);

/**
 * @brief Apply a @ref ReplaceLink modification to a bot.
 *
 * @param[in,out] botPrefab Bot parameters to modify.
 * @param[in] mod The @ref ReplaceLink modification to apply.
 * @param[in] loader Bot loader.
 * @param[in] validate Unused.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void ApplyMod(
    BotPrefab& botPrefab,
    ReplaceLink const& mod,
    IBotLoader const& loader,
    bool validate,
    superdex::Error& error);

/**
 * @brief Apply a @ref ReplaceLinkWithBot modification to a bot.
 *
 * @param[in,out] botPrefab  Bot parameters to modify.
 * @param[in] mod The @ref ReplaceLinkWithBot modification to apply.
 * @param[in] loader Bot loader.
 * @param[in] validate Validate the attached bot when it is loaded.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void ApplyMod(
    BotPrefab& botPrefab,
    ReplaceLinkWithBot const& mod,
    IBotLoader const& loader,
    bool validate,
    superdex::Error& error);

/**
 * @brief Apply an @ref AttachSkin modification to a bot, setting its deformable skin.
 *
 * The skin's baked bone indices are treated as identity-by-name against the bot's current links
 * (recorded in @ref BotPrefab::_skinBoneLinks), so they survive later re-sorts and nested
 * composition. Errors if the bot already has a skin (a bot supports at most one).
 *
 * @param[in,out] botPrefab Bot parameters to modify.
 * @param[in] mod The @ref AttachSkin modification to apply.
 * @param[in] loader Bot loader (unused).
 * @param[in] validate Unused.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void ApplyMod(
    BotPrefab& botPrefab,
    AttachSkin const& mod,
    IBotLoader const& loader,
    bool validate,
    superdex::Error& error);

/**
 * @brief Apply an @ref AttachNestedSoftActor modification to a bot, adding a nested soft actor
 * attached to its links, which must exist.
 *
 * @param[in,out] botPrefab Bot parameters to modify.
 * @param[in] mod The @ref AttachNestedSoftActor modification to apply.
 * @param[in] loader Bot loader, to read the skinning of a nested soft actor without a link.
 * @param[in] validate Unused.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void ApplyMod(
    BotPrefab& botPrefab,
    AttachNestedSoftActor const& mod,
    IBotLoader const& loader,
    bool validate,
    superdex::Error& error);

/* @brief The key composition identifies a bot file by: its canonical path (symlinks resolved),
 * else the lexically normal one. Two spellings of one file have the same key. */
[[nodiscard]] MOCHI_API std::string CanonicalBotFileKey(std::string_view path);

/* @brief The bot files @p recipe itself references that composing it reads, in order: its `base`,
 * the paths of enabled AttachBot and ReplaceLinkWithBot modifications, and the `with` of enabled
 * replace entries in enabled Override blocks (not their `replace`, which names a file to swap out).
 * Direct references only, as stored: the files those reference are not listed. An Override block
 * that is not the last modification fails composition; its entries are listed anyway. */
[[nodiscard]] MOCHI_API DynamicArray<std::string> GetReferencedBotFiles(ModBotPrefab const& recipe);

/* @brief Whether @p withPath descends from @p replacePath through its `base` chain, as a
 * `replace`/`with` entry needs.
 *
 * @param[out] reason Empty if it does, else why not (a file that does not load, or not a child). */
[[nodiscard]] MOCHI_API bool IsBotDescendantOf(
    IBotLoader const& loader,
    std::string_view withPath,
    std::string_view replacePath,
    std::string& reason);

/* @brief The default-pose values of a joint type, as @ref RebuildBotData lays them out: Mochi's DOF
 * count, except a Free (root) joint, which has none. */
[[nodiscard]] MOCHI_API int GetBotJointNumDofs(ArticulatedJointType type);

/* @brief A default pose by joint name. */
using BotPoseByJoint = std::map<std::string, DynamicArray<real>>;

/* @brief Each joint's default-pose values of a rebuilt bot, by name (joints without DOFs absent).
 */
[[nodiscard]] MOCHI_API BotPoseByJoint GetBotPoseByJoint(BotPrefab const& botPrefab);

/* @brief Write @p pose into a rebuilt bot's default pose by joint name: a joint whose values in
 * @p pose have its DOF count takes them, any other gets zeros. */
MOCHI_API void SetBotPoseByJoint(BotPrefab& botPrefab, BotPoseByJoint const& pose);

/* @brief Apply a @ref RemoveLink modification to a bot. What it drops is logged as warnings
 * (@ref ComposeBot reports them as issues instead).
 *
 * @param[in,out] botPrefab A rebuilt bot (see @ref RebuildBotData).
 * @param[in] mod The @ref RemoveLink modification to apply.
 * @param[in] loader Unused.
 * @param[in] validate Unused.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success; the problem is logged. */
MOCHI_API void ApplyMod(
    BotPrefab& botPrefab,
    RemoveLink const& mod,
    IBotLoader const& loader,
    bool validate,
    superdex::Error& error);

/* @brief Apply a @ref RenameLinks modification to a bot.
 *
 * @param[in,out] botPrefab Bot parameters to modify.
 * @param[in] mod The @ref RenameLinks modification to apply.
 * @param[in] loader Unused.
 * @param[in] validate Unused.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success; the problem is logged. */
MOCHI_API void ApplyMod(
    BotPrefab& botPrefab,
    RenameLinks const& mod,
    IBotLoader const& loader,
    bool validate,
    superdex::Error& error);

/* @brief Rename @p value if @p names (old to new) maps it. */
MOCHI_API void RenameIfMapped(
    std::map<std::string, std::string> const& names,
    DynamicString& value);

/* @brief Rename links by @p names (old to new) and every reference to them by name: contact
 * pairs, the skin's link lists and bone bindings, and sensor inputs (`../link/sensor`). Joints are
 * not renamed. The new names must be free. */
MOCHI_API void RenameBotLinks(
    BotPrefab& botPrefab,
    std::map<std::string, std::string> const& names);

/**
 * @brief Build a @ref ModBotPrefab recipe into a flat @ref BotPrefab by resolving base and
 * child paths. Same as @ref ComposeBot for a recipe with no file path and without its results.
 *
 * @param buildParams The ModBotPrefab recipe to build the bot form.
 * @param loader The IBotLoader implementation used to load nested bots.
 * @param validate If true, validation checks will be performed after each modification is applied.
 * If a modification loads another bot, it will be validated as well. Note that is entirely possible
 * that BuildBot could result in a valid bot even if some intermediates are invalid. However, it is
 * best practice to validate the entire chain of modifications.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
[[nodiscard]] MOCHI_API BotPrefab BuildBot(
    ModBotPrefab const& buildParams,
    IBotLoader const& loader,
    bool validate,
    superdex::Error& error);

/* @brief The most bot files one composition nests: a file, its base or attached bot, and so on. */
constexpr int kMaxBotFileNesting = 32;

/* @brief How bad a @ref BotComposeIssue is. */
enum class BotComposeSeverity {
  Warning, ///< Composition went on; the intent is met or the problem is harmless.
  Error, ///< Composition failed, or in report mode the entry was skipped.
};

/* @brief One file in the chain of files that led to another (see @ref ComposeBot). */
struct BotChainLink {
  DynamicString file;
  DynamicString step; ///< The step of the previous file that referenced it; empty for the first.
};

/* @brief What a @ref BotComposeIssue is about, for tools that act on a kind of issue. */
enum class BotComposeIssueReason : uint8_t {
  Other, ///< Anything else; read the message.
  GlobMatchesNothing, ///< An enabled glob entry matched nothing (a warning).
};

/* @brief A problem found while composing a bot, in an @ref Override entry (@ref entry >= 0) or
 * in the file as a whole (e.g. its legacy @ref ModBotPrefab::contactOverrides). */
struct BotComposeIssue {
  BotComposeSeverity severity = BotComposeSeverity::Error;
  BotComposeIssueReason reason = BotComposeIssueReason::Other;
  DynamicString file; ///< The file that declares the entry; empty for an in-memory recipe.
  int entry = -1; ///< Index of the entry in its block, or -1.
  DynamicString path; ///< The entry's path as written.
  int step = -1; ///< Index of the failing step of @ref path, or -1.
  int offset = -1; ///< Byte offset of the failing step in @ref path, or -1.
  DynamicString message;
  DynamicString hint; ///< E.g. similar names for a key that does not exist.
  /* @brief The files that led to @ref file (see @ref ComposeBot), the top file first, if nested
   * (@ref FormatBotChain writes them). */
  DynamicArray<BotChainLink> chainLinks;
};

/* @brief A chain of files as logs show it: `<file> -> (<step>) <file> ...`. */
[[nodiscard]] MOCHI_API std::string FormatBotChain(Span<BotChainLink const> links);

/* @brief Format an issue for a log or an error message: the file, entry and message, the path
 * with a caret under the failing step, and the hint and chain if any. */
[[nodiscard]] MOCHI_API std::string FormatBotComposeIssue(BotComposeIssue const& issue);

/* @brief What became of one @ref BotOverrideEntry. */
enum class BotOverrideStatus {
  Applied, ///< Applied, or nothing to do (a remove of an absent element, a glob with no match).
  Failed, ///< Not applied; see the issues.
  Disabled, ///< Disabled, or in a disabled @ref Override.
};

/* @brief A `replace`/`with` entry that applied while composing a bot. */
struct BotReplacement {
  DynamicString replace; ///< The file the recipe referenced.
  DynamicString with; ///< The file loaded instead.
  DynamicString file; ///< The file whose @ref Override declares the entry.
  int entry = -1; ///< Index of the entry in that block.
  /* @brief Where it first applied: the files that led to @ref replace, ending at it. */
  DynamicArray<BotChainLink> chainLinks;
};

/* @brief Where a link of a composed bot and its joint come from in the top file. The two indices
 * mean different things: @ref modification is the modification that added the link, and
 * @ref jointModification the one whose body holds the joint. */
struct BotLinkSource {
  DynamicString link;
  /* @brief The top file's modification that added the link (an AttachBot for every link of the
   * bot it attaches, though that bot's file holds them), or -1 for its base chain. */
  int modification = -1;
  /* @brief The top file's modification whose body holds the link's joint, or -1 if none does: the
   * base chain, or an attached bot's own file for every joint of it but an AttachBot's mount joint.
   * A ReplaceLink keeps the replaced link's joint, and its holder. */
  int jointModification = -1;
};

/* @brief Status of one @ref BotOverrideEntry. */
struct BotOverrideEntryResult {
  BotOverrideStatus status = BotOverrideStatus::Applied;
  int matches = 0; ///< Values the path resolved to: one for a literal, each match for a glob.
};

/* @brief One component bot's controller collision source tracked through @ref ComposeBot.
 *
 * @details Preserves the mapping from each leaf component link name (the key stored in
 * `*.golden_collision.json`) to its final link name in the composed @ref BotPrefab after all
 * @ref AttachBot / @ref ReplaceLinkWithBot prefixes and @ref RenameLinks renames, omitting any
 * link removed by @ref RemoveLink / @ref ReplaceLink. */
struct BotCollisionSource {
  DynamicString botPath;
  DynamicString controllerCollision;
  DynamicString linkPrefix;
  DynamicArray<BotRename> linkMap;
  DynamicArray<DynamicString> removedLeafLinks;
};

/* @brief One effective golden or fitted part encountered during @ref ComposeBot (in traversal
 * order, preserved across cache hits and scoped replacements). */
struct BotPartLineage {
  DynamicString role; ///< "golden" or "fitted".
  DynamicString file; ///< Source bot file path.
  DynamicString hash; ///< Abstract-stripped physics hash (golden) or fit baseHash (fitted).
};

/* @brief Options and diagnostics of @ref ComposeBot. */
struct ComposeBotResults {
  /* @brief [in] Compose every @ref Override in report mode (Studio): failures become issues
   * instead of an error, and the block applies without the entries that failed. */
  bool reportOverrides = false;
  /* @brief [in] Keep the composed bot before the top file's @ref Override in @ref inheritedBot. */
  bool keepInheritedBot = false;
  /* @brief [in] Skip Override blocks that carry a `fit` record so only golden values and plain
   * overrides apply (used by controller lowering to keep fitted plant parameters out of the
   * controller model). */
  bool skipFitBlocks = false;
  /* @brief [in] Populate @ref partLineage with golden physics hashes and fitted provenance (opt-in
   * so Studio preview never hashes every golden bot unnecessarily). */
  bool collectPartLineage = false;

  /* @brief Empty on success. Otherwise the file and step (base or modification index and name)
   * that failed, and the chain of files that led to it. */
  DynamicString errorMessage;
  /* @brief Warnings from every file, the error in full, and the override errors report mode
   * skipped. */
  DynamicArray<BotComposeIssue> issues;
  /* @brief The status of each entry of the top file's @ref Override; empty if it has none. */
  DynamicArray<BotOverrideEntryResult> overrideEntries;
  /* @brief With @ref keepInheritedBot, the top file's bot before its @ref Override. */
  std::optional<BotPrefab> inheritedBot;
  /* @brief The `replace`/`with` entries of every file that applied, once each. */
  DynamicArray<BotReplacement> replacements;
  /* @brief For each link of the composed bot, in order, the top file's modification that added it
   * and the one whose body holds its joint (renames keep both; a replaced link is added again).
   * Empty for a flat top file or on failure. */
  DynamicArray<BotLinkSource> linkSources;
  /* @brief The top file's modification whose body holds the skin (an AttachSkin) or that attaches
   * the skinned bot holding it (an AttachBot or ReplaceLinkWithBot), or -1 for its base chain or no
   * skin. */
  int skinModification = -1;
  /* @brief Canonical abstract paths declared anywhere in the composition chain, renamed to composed
   * link/joint names. */
  DynamicArray<DynamicString> declaredAbstractPaths;
  /* @brief Canonical abstract paths that were not satisfied by any later override entry in the
   * chain. Empty iff @ref IsSpawnable() is true. */
  DynamicArray<DynamicString> unresolvedAbstractPaths;
  /* @brief Remaining leaf paths for partially-satisfied aggregate abstract declarations (keyed by
   * the declared aggregate parent path). Allows downstream consumers (Lab / chained fits) to
   * continue aggregate satisfaction without duplicating or reopening already-fitted leaves. */
  std::map<std::string, std::set<std::string>> pendingAbstractLeaves;
  /* @brief Canonical paths written by applied override entries in this block/chain. */
  DynamicArray<DynamicString> appliedPaths;
  /* @brief Canonical paths written by applied `fit` Override blocks during composition. */
  DynamicArray<DynamicString> fittedPaths;
  /* @brief Canonical paths written by plain (non-fit) Override blocks outside
   * @ref declaredAbstractPaths (golden deviations recorded for audit). */
  DynamicArray<DynamicString> goldenDeviations;
  /* @brief Component controller collision sources collected during composition, with each leaf link
   * name mapped to its final composed link name (omitting removed links). */
  DynamicArray<BotCollisionSource> controllerCollisionSources;
  /* @brief Composed names of meshed inline links added by AttachLink/ReplaceLink that are not
   * covered by a node-level controllerCollision file. */
  DynamicArray<DynamicString> uncoveredMeshedLinks;
  /* @brief Effective golden/fitted parts used during composition (including scoped replacements and
   * cache hits), in traversal order. */
  DynamicArray<BotPartLineage> partLineage;

  /* @brief True iff every declared abstract path in the composition chain has been satisfied. */
  [[nodiscard]] bool IsSpawnable() const {
    return unresolvedAbstractPaths.empty();
  }
};

/* @brief Fail @p error with a detailed message in @p detail if @p results represents an abstract or
 * incompletely fitted bot. Studio opens, stages, and edits bots via @ref ComposeBot and
 * @ref RoboticsContext::CreateBot without calling this (it uses @ref CheckSpawnable only to disable
 * Play and show a banner); simulation, Lab, and teleop spawn call this at entry. */
MOCHI_API void
CheckSpawnable(ComposeBotResults const& results, std::string& detail, superdex::Error& error);

/* @brief Convenience overload of @ref CheckSpawnable without a separate detail string. */
MOCHI_API void CheckSpawnable(ComposeBotResults const& results, superdex::Error& error);

/* @brief Compose the bot in a .superdex_bot file. A flat bot is loaded as is; a mod bot's base and
 * attached bots are composed recursively, then its modifications are applied in order, then its
 * legacy @ref ModBotPrefab::contactOverrides, then its @ref Override (see @ref ApplyBotOverrides).
 *
 * @details Each file is identified by its canonical path and composed once per call, or once per
 * set of `replace`/`with` entries in effect for it (@ref BotOverrideEntry::replace): while a file
 * is composed, its entries load another file wherever its base chain and mods reference the
 * replaced one, the outermost file's entry winning. A file that references itself, or a chain
 * deeper than @ref kMaxBotFileNesting, is an error.
 *
 * @param[in] path Path to the .superdex_bot file.
 * @param[in] loader Loader used to read files.
 * @param[in] validate Validate each loaded bot, each base and the bot after each modification.
 * @param[in,out] results Optional options and diagnostics. When nullptr, warnings and failures
 * inside a mod bot (those with a step or chain) are logged; other failures are reported only in
 * @p error.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return The composed bot, or default-constructed on failure (a flat bot that fails validation is
 * still returned). */
[[nodiscard]] MOCHI_API BotPrefab ComposeBot(
    std::string_view path,
    IBotLoader const& loader,
    bool validate,
    ComposeBotResults* results,
    superdex::Error& error);

/* @brief @ref ComposeBot for a mod bot recipe already in memory. @p path is the file the recipe
 * came from (empty if none); a reference back to it is a cycle. */
[[nodiscard]] MOCHI_API BotPrefab ComposeBot(
    ModBotPrefab const& modBotPrefab,
    std::string_view path,
    IBotLoader const& loader,
    bool validate,
    ComposeBotResults* results,
    superdex::Error& error);

/// Structured output from @ref Validate collecting per-element issues.
struct ValidateResults {
  /// If true, suppress MOCHI_LOG_WARNING calls during validation.
  bool suppressWarnings = false;

  /// Structural issues not tied to a specific link or joint.
  DynamicArray<DynamicString> botIssues;

  /// Per-link issues, indexed by link index (sized to numLinks by @ref Validate).
  DynamicArray<DynamicArray<DynamicString>> linkIssues;

  /// Per-joint issues, indexed by joint index (sized to numJoints by @ref Validate).
  DynamicArray<DynamicArray<DynamicString>> jointIssues;
};

/**
 * @brief Check a bot for errors (e.g. mismatch link/joint array sizes, missing names, etc.)
 *
 * @param[in] botPrefab The bot to check.
 * @param[out] results Optional structured output collecting validation issues. Can be nullptr.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void
Validate(BotPrefab const& botPrefab, ValidateResults* results, superdex::Error& error);

/**
 * @brief Rebuild computed internal link data from the raw link and joint definitions.
 *
 * @details First sorts the incoming data via @ref SortBotPrefab to ensure canonical ordering
 * (parents before children, siblings in alphanumeric order), then recomputes all internal data
 *
 * @param[in,out] botPrefab The bot parameters to rebuild (modified in place).
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void RebuildBotData(BotPrefab& botPrefab, superdex::Error& error);

/**
 * @brief Sort bot link/joint/defaultPose data so that children follow their parents and siblings
 * are ordered by alphanumeric (natural) comparison of link names.
 *
 * @details Performs a DFS pre-order traversal of the link tree, visiting siblings in alphanumeric
 * order. The resulting permutation is applied to @ref BotPrefab::links, @ref BotPrefab::joints,
 * and @ref BotPrefab::defaultPose. Does NOT recompute internal fields; the caller should follow
 * with a call to @ref RebuildBotData.
 *
 * @note Called automatically by @ref RebuildBotData.
 *
 * @param[in,out] botPrefab Bot parameters to sort (modified in place).
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void SortBotPrefab(BotPrefab& botPrefab, superdex::Error& error);

/**
 * @brief Build @ref ArticulatedActorParams from a @ref BotPrefab for constructing an articulated
 * actor. Shapes are loaded via the provided @ref IBotLoader, allowing custom asset resolution
 * (e.g., loading from Unreal Engine assets instead of the filesystem).
 *
 * @param[in] botPrefab Bot parameters describing the articulation.
 * @param[in] loader Bot loader used to load shape assets.
 * @param[in] context Mochi context (used for loading link shapes).
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return Constructed @ref ArticulatedActorParams ready for actor creation.
 */
[[nodiscard]] MOCHI_API ArticulatedActorParams BuildArticulatedActorParams(
    BotPrefab const& botPrefab,
    IBotLoader const& loader,
    Context* context,
    superdex::Error& error);

/**
 * @brief Create an articulated actor from @ref BotPrefab and add it to a scene. Shapes are loaded
 * via the provided @ref IBotLoader, allowing custom asset resolution (e.g., loading from Unreal
 * Engine assets instead of the filesystem).
 *
 * @param[in] botPrefab Bot parameters describing the articulation.
 * @param[in] scene Target scene.
 * @param[in] loader Bot loader used to load shape assets.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return Pointer to the created @ref Actor, or nullptr on failure.
 */
[[nodiscard]] MOCHI_API Actor* AddToScene(
    BotPrefab const& botPrefab,
    Scene* scene,
    IBotLoader const& loader,
    superdex::Error& error);

/**
 * @brief Create an articulated actor from @ref BotPrefab and add it to a scene. Convenience
 * overload that uses @ref FileBotLoader for filesystem-based shape loading.
 *
 * @param[in] botPrefab  Bot parameters describing the articulation.
 * @param[in] scene Target scene.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return Pointer to the created @ref Actor, or nullptr on failure.
 */
[[nodiscard]] MOCHI_API Actor*
AddToScene(BotPrefab const& botPrefab, Scene* scene, superdex::Error& error);

/**
 * @brief Find the index of a link by name.
 *
 * @param[in] bot Bot parameters to search.
 * @param[in] name Name of the link to find.
 * @return Index of the link, or @ref kIndexNone if not found.
 */
int MOCHI_API FindLinkIndexByName(BotPrefab const& bot, std::string_view name);

/**
 * @brief Find the links that move a nested soft actor of a bot, as @ref CreateBot binds them: its
 * link, or for one without a link, the link each bone of its shape's skinning binds to (see
 * @ref BotPrefab::_nestedSoftBoneLinks).
 *
 * @param[in] botPrefab Bot parameters.
 * @param[in] softIndex Index of the nested soft actor in @ref BotPrefab::nestedSoftActors.
 * @param[in] loader Loads the shape of a soft whose bones index the bot's links.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return One link index per bone (one in all for a soft with a link), @ref kIndexNone for a bone
 * that skins no node.
 */
[[nodiscard]] MOCHI_API DynamicArray<int> FindNestedSoftBoneLinks(
    BotPrefab const& botPrefab,
    int softIndex,
    IBotLoader const& loader,
    superdex::Error& error);

/**
 * @brief Resolve the name used to reference a bot's skin in contact overrides.
 *
 * The skin has no independent actor in Mochi: it is folded into the bot's top-level articulated
 * actor and shares that actor's handle. It is therefore referenced by the top-level actor's name,
 * which is @ref BotPrefab::name.
 *
 * @param[in] botPrefab Bot to query.
 * @return @ref BotPrefab::name when the bot has a skin, or an empty view when it has no skin.
 */
[[nodiscard]] MOCHI_API std::string_view GetBotSkinName(BotPrefab const& botPrefab);

/**
 * @brief Map each bone of a bot's skin to the index of the link it binds to.
 *
 * @details For a composed bot, @ref BotPrefab::_skinBoneLinks names the link each skin bone binds
 * to. When it is empty (a standalone skinned bot), skin bone b binds to link b.
 *
 * @param[in] botPrefab Bot whose skin to map.
 * @param[in] linkNames Link names, in the order the returned indices refer to.
 * @return One link index per skin bone, or @ref kIndexNone for a bone whose link is not in
 * @p linkNames. When @ref BotPrefab::_skinBoneLinks is non-empty, entry b corresponds to its entry
 * b, which names the unresolved link. Empty if the bot has no skin.
 */
[[nodiscard]] MOCHI_API DynamicArray<int> ComputeSkinBoneLinkIndices(
    BotPrefab const& botPrefab,
    Span<DynamicString const> linkNames);

/**
 * @brief Find the links whose collision a bot's skin stands in for: those that are not colliding
 * (see @ref ArticulatedLinkParams::isColliding). A collision view or exporter should omit their
 * rigid collision geometry.
 *
 * @param[in] botPrefab Bot whose skin to query.
 * @param[in] linkNames Link names, in the order of the returned flags.
 * @return One flag per entry of @p linkNames, true for a covered link. All false if the bot has no
 * skin or its skin has no collision shape.
 */
[[nodiscard]] MOCHI_API DynamicArray<bool> ComputeSkinCoveredLinks(
    BotPrefab const& botPrefab,
    Span<DynamicString const> linkNames);

/**
 * @brief Find the indices of all leaf links (links that are not referenced as a parent by any
 * other link).
 *
 * @details A link is a leaf iff no other link lists it as its @ref BotLinkPrefab::parentLink.
 * Computed directly from @ref BotLinkPrefab::parentLink, so it is valid on a freshly built prefab
 * without requiring internal child-index data to be populated.
 *
 * @param[in] botPrefab Bot parameters to search.
 * @return Leaf link indices in ascending order.
 */
[[nodiscard]] MOCHI_API DynamicArray<int> FindLeafLinkIndices(BotPrefab const& botPrefab);

/**
 * @brief Compute link transforms for a given pose (joint configuration).
 *
 * @details Composes each link as Mochi's articulated body does: parent-from-link =
 * joint.parentLinkFromJoint * joint motion * link.parentJointFromLink, where the joint motion is a
 * rotation of the revolute angle about the joint axis, a translation of the prismatic position
 * along the unit joint axis, or the rotation of a spherical joint's rotation vector. Any finite
 * revolute angle works, including several turns. Transforms are in nominal (unscaled) bot space:
 * @ref BotPrefab::scale is not applied. The root link's transform is the identity.
 *
 * @param[in] botPrefab Bot parameters describing the articulation structure, prepared by
 * @ref RebuildBotData (not rechecked here, as this is meant to run every frame).
 * @param[in] pose Joint angles (revolute) [rad], linear positions (prismatic) [m] and rotation
 * vectors (spherical) [rad], in bot space: one entry per bot-space DOF, excluding any root-joint
 * DOFs.
 * @param[out] outLinkTransforms Output array for computed transforms (will be resized).
 * @param[in] transformSpace Whether to output link-to-parent or link-to-root transforms.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @param[in] finalLinkIndex If >= 0, only compute up to this link index; -1 computes all.
 */
void MOCHI_API ComputeLinkTransformsFromPose(
    BotPrefab const& botPrefab,
    Span<real const> pose,
    DynamicArray<TransformRT>& outLinkTransforms,
    LinkTransformSpace transformSpace,
    superdex::Error& error,
    int finalLinkIndex = -1);

/**
 * @brief What a link's transform holds that its joint can't produce: the part
 * @ref ComputePoseFromLinkTransforms discards.
 */
struct LinkPoseResidual {
  /** Angle [rad] of the rotation left after the joint's DOFs: the swing off a revolute axis, the
   * whole rotation of a prismatic or Hard joint, 0 for a spherical joint. */
  real rotation = 0;
  /** Length, in nominal bot units, of the translation left after the joint's DOFs: the whole
   * translation of a rotational or Hard joint, the part off the axis of a prismatic joint. Only
   * meaningful when the link transforms carry translations. */
  real translation = 0;
};

/**
 * @brief Compute the pose (joint configuration) of given link transforms: the inverse of
 * @ref ComputeLinkTransformsFromPose.
 *
 * @details Each joint's DOFs are read from its link's transform relative to the link's parent as
 * given (in either space), measured in the joint frame, and limited to what the joint can do: a
 * revolute angle is the twist of the joint motion about the joint axis (the nearest rotation about
 * the axis), a prismatic position is the joint motion's translation along the unit joint axis, and
 * a spherical joint is the rotation vector of the joint motion (norm <= pi). Anything else (swing
 * off a revolute axis, translation of a rotational joint, rotation or off-axis translation of a
 * prismatic joint, any motion of a Hard joint) is discarded, and measured in @p outResiduals if
 * given, so transforms that come from @ref ComputeLinkTransformsFromPose round-trip, and an error
 * in one link's transform only affects its own joint. Translations only matter for prismatic
 * joints, so a bot without them can be posed from link rotations alone. In RootFromParent space
 * only relative transforms are used, so link-to-world transforms work too.
 *
 * A link's transform can't tell revolute angles 2 pi apart. Each is the one nearest to its entry in
 * @p referencePose if given, such as the previous frame's pose, so a joint tracked through several
 * turns stays continuous; else the one in [-pi, pi].
 *
 * @param[in] botPrefab Bot parameters, as for @ref ComputeLinkTransformsFromPose.
 * @param[in] linkTransforms One transform per link, with unit rotations, in nominal bot space, in
 * @p transformSpace.
 * @param[out] outPose Output pose (will be resized): one entry per bot-space DOF, excluding any
 * root-joint DOFs, as @ref ComputeLinkTransformsFromPose takes it.
 * @param[in] transformSpace Whether @p linkTransforms are link-to-parent or link-to-root.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @param[in] referencePose Empty, or a pose (one entry per bot-space DOF) whose revolute angles
 * choose the turn of the output's.
 * @param[out] outResiduals Null, or resized to one entry per link: what each link's transform
 * holds that its joint can't produce (zero for the root link). Transforms that fit the bot only
 * leave rounding error; larger residuals mean they don't fit it.
 */
void MOCHI_API ComputePoseFromLinkTransforms(
    BotPrefab const& botPrefab,
    Span<TransformRT const> linkTransforms,
    DynamicArray<real>& outPose,
    LinkTransformSpace transformSpace,
    superdex::Error& error,
    Span<real const> referencePose = {},
    DynamicArray<LinkPoseResidual>* outResiduals = nullptr);

/**
 * @brief Compute and bake mass properties (centerOfMass, momentOfInertia) for links that specify
 * mass or density but are missing explicit inertial data.
 *
 * @details For each link with a shape and mass/density but without centerOfMass or momentOfInertia,
 * creates a temporary rigid actor to compute inertial properties from the mesh geometry. For
 * density-only links, also computes mass = density * volume.
 *
 * @param[in,out] botPrefab Bot parameters to modify (mass properties written in place).
 * @param[in] context Mochi context (used for shape loading and actor creation).
 * @param[in] loader Bot loader used to load shape assets.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void BakeMassProperties(
    BotPrefab& botPrefab,
    Context* context,
    IBotLoader const& loader,
    superdex::Error& error);

/**
 * @brief Compute and bake mass properties for the links introduced by a mod bot recipe.
 *
 * @details Applies the same per-link baking as the @ref BotPrefab overload to the embedded link of
 * every @ref AttachLink and @ref ReplaceLink modification. Other modification types are left
 * untouched.
 *
 * @param[in,out] modBotPrefab Mod bot recipe to modify (mass properties written in place).
 * @param[in] context Mochi context (used for shape loading and actor creation).
 * @param[in] loader Bot loader used to load shape assets.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 */
MOCHI_API void BakeMassProperties(
    ModBotPrefab& modBotPrefab,
    Context* context,
    IBotLoader const& loader,
    superdex::Error& error);

/**
 * @brief Collect the pairs of links whose contact Mochi's articulated actor creation disables by
 * default (see @ref Scene::CreateArticulatedActor).
 *
 * @details Contact is implicitly disabled between two links iff both have a shape file
 * (@ref BotLinkPrefab::shapeFile) AND one reaches the other through the joints (including
 * @ref BotPrefab::cycles), either directly or through links that are shape-less or entered through
 * a @ref ArticulatedJointType::Hard joint (Mochi's articulated::CollectDefaultNoContactLinkPairs).
 * Link indices are in the bot's spawn order (@ref SortBotPrefab).
 *
 * @param[in] botPrefab Bot describing the articulation.
 * @return Pairs of link indices, each once as (min, max), in sorted order. Empty, with an error
 * logged, if the bot does not have one joint per link or a link reference is invalid.
 */
[[nodiscard]] MOCHI_API DynamicArray<std::pair<int, int>> CollectImplicitlyDisabledContactPairs(
    BotPrefab const& botPrefab);

/**
 * @brief Whether MuJoCo's default contact filter (filterparent) leaves two links of the bot apart,
 * the rule @ref SelfContactFilter::Mujoco spawns: links on one weld (joined by hard joints) and a
 * weld and its parent weld do not collide. Two deviations from plain MuJoCo, which MJCF models make
 * by hand with exclusions: the bot's root is its own weld, not the world's, so a fixed-base arm's
 * base and first link stay apart; and links joined by a cycle joint (@ref BotPrefab::cycles), which
 * MuJoCo models as an equality constraint, do not collide.
 *
 * Returns false if either link is out of range, or both are one link. Shapes are not considered.
 *
 * @param[in] botPrefab Bot describing the articulation.
 * @param[in] linkA First link index.
 * @param[in] linkB Second link index.
 * @return True if MuJoCo's rule disables contact between the two links.
 */
[[nodiscard]] MOCHI_API bool
MujocoFiltersSelfContact(BotPrefab const& botPrefab, int linkA, int linkB);

/**
 * @brief Convert a bot-space pose to an articulated-actor pose.
 *
 * @details Bot DOFs never include the root joint's, whether or not the articulation has any: a
 * Free root contributes 6 actor DOFs that bot space excludes, and a Hard root contributes none.
 * The two spaces therefore share an order and differ only by that leading offset, so this copies
 * @p srcPose to @c pose[i + numBaseDofs] and zero-fills the base DOFs, producing the actor-DOF
 * layout @ref Actor::SetArticulatedPoseFromJoints expects. It never permutes.
 *
 * @param[in] botPrefab Bot describing the articulation.
 * @param[in] srcPose Bot-space pose (must have one entry per bot-space DOF).
 * @param[in] numActorDofs The actor's DOF count (@ref Actor::GetNumDofs).
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return Pose in actor-DOF layout, sized to @p numActorDofs.
 */
[[nodiscard]] MOCHI_API DynamicArray<real> BuildArticulatedPoseFromBotPose(
    BotPrefab const& botPrefab,
    Span<real const> srcPose,
    int numActorDofs,
    superdex::Error& error);

/// The kind of pose @ref MakeBotPose should produce.
enum class MakeBotPoseType {
  Zero, ///< All DOFs set to 0, then clamped to the joint's limits if present.
  Min, ///< @c minLimit when present; otherwise the Random-fallback low (revolute/spherical 0,
       ///< prismatic -1).
  Max, ///< @c maxLimit when present; otherwise the Random-fallback high (revolute/spherical 2pi,
       ///< prismatic +1).
  Mid, ///< Midpoint `(lo+hi)/2` when both limits exist; otherwise 0 clamped to whichever side
       ///< exists.
  Random, ///< Uniform sample within `[lo, hi]`; fallback range when a limit is missing is
          ///< [0, 2pi] for Revolute/Spherical and [-1, +1] for Prismatic.
};

/**
 * @brief Produce a pose sized to the bot-space DOF count.
 *
 * @details For Revolute/Prismatic joints the scalar limit is computed via @c Dot(*limit, axis);
 * for Spherical joints limits are treated per-component. See @ref MakeBotPoseType for the
 * per-DOF rule each kind applies.
 *
 * @param[in] botPrefab The bot. @ref RebuildBotData should have been called first.
 * @param[in] type Which kind of pose to produce.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return Pose vector with one entry per DOF, in the same order as @ref BotPrefab::defaultPose.
 */
[[nodiscard]] MOCHI_API DynamicArray<real>
MakeBotPose(BotPrefab const& botPrefab, MakeBotPoseType type, superdex::Error& error);

/**
 * @brief Extract a per-DOF effort-limit array from a bot: one entry per DOF in bot-space order
 * (bot-space is mochi's DOF space excluding the base link's free DOFs, if present; a Spherical
 * joint's @c effortLimit repeats across its 3 DOFs).
 *
 * @details Values follow @ref BotJointPrefab::effortLimit semantics: a negative value (default
 * @ref kEffortUnbounded) is unbounded, @c 0 is non-actuated, and a positive value is a finite
 * limit. Finite limits are those of the instantiated bot: they are scaled by
 * @ref details::JointEffortScale for @ref BotPrefab::scale. Errors only if the prefab has not been
 * rebuilt with @ref RebuildBotData. To
 * source limits from a bot file, call @ref LoadBotPrefabFromFile first and pass the resulting
 * prefab.
 *
 * @param[in] botPrefab A bot whose data has been rebuilt with @ref RebuildBotData.
 * @param[in,out] error Error status.
 * @return Per-DOF effort limits, or an empty array on error.
 */
[[nodiscard]] MOCHI_API DynamicArray<real> GetEffortLimitsPerDof(
    BotPrefab const& botPrefab,
    superdex::Error& error);

namespace details {

/* @brief Factor by which @ref BotPrefab::scale scales a joint's stiffness, damping and inertia for
 * dynamic similarity (lengths scaled at constant density, time scale unchanged): scale^3 for a
 * prismatic joint, scale^5 for a rotational one. */
[[nodiscard]] inline real JointGainScale(ArticulatedJointType type, real scale) {
  real const s3 = scale * scale * scale;
  return type == ArticulatedJointType::Prismatic ? s3 : s3 * scale * scale;
}

/* @brief Factor by which @ref BotPrefab::scale scales a joint's forces (prismatic, scale^4) or
 * torques (rotational, scale^5) for dynamic similarity. */
[[nodiscard]] inline real JointEffortScale(ArticulatedJointType type, real scale) {
  real const s4 = scale * scale * scale * scale;
  return type == ArticulatedJointType::Prismatic ? s4 : s4 * scale;
}

/* @brief Make a composed base bot what a child file named @p name starts from: the skin's bone
 * bindings recorded by link name, contact pairs with the skin renamed with the bot, and the name.
 */
void InheritAsChild(BotPrefab& bot, DynamicString const& name);

BotPrefab ComposeBotWithPreResolvedOverrides(
    ModBotPrefab const& modBotPrefab,
    std::string_view path,
    IBotLoader const& loader,
    bool validate,
    ComposeBotResults* results,
    superdex::Error& error);

} // namespace details
} // namespace superdex::robotics
