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
#include <mochi_physics/mochi_physics.h>
#include <superdex_physics.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_overrides.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace mochi::prefab {
struct ScenePrefab;
} // namespace mochi::prefab

namespace superdex::robotics {

class SensorGraph;
struct SensorGraphNodeView;

/**
 * @brief Human-readable metadata for a .superdex_scene file. Not consumed by the runtime.
 */
struct BotSceneMetadata {
  /// Human-readable scene name, e.g. "T3 Shapefilter Station".
  DynamicString name;

  /// Longer description of the scene purpose.
  DynamicString description;

  /// Schema version, e.g. "1.0".
  DynamicString version;

  /// Author name or unixname.
  DynamicString author;

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotSceneMetadata)
  MOCHI_FIELD(name)
  MOCHI_FIELD(description)
  MOCHI_FIELD(version)
  MOCHI_FIELD(author)
  MOCHI_STRUCT_END()
};

/**
 * @brief A named reference to a spawnable scene, prefab, bot, or bot archive.
 */
struct PrefabEntry {
  /// Unique name for this prefab instance (used for runtime lookup).
  DynamicString name;

  /** @brief Relative path to a .mochi_scene or .mochi_prefab file to load as a prefab, or a
   * .superdex_bot or .superdex_bot_archive file to instantiate as a bot. */
  DynamicString path;

  MOCHI_STRUCT_BEGIN(superdex::robotics::PrefabEntry)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_FIELD(name)
  MOCHI_FIELD(path) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_STRUCT_END()
};

/**
 * @brief Scene definition within a .superdex_scene.
 *
 * The base_scene is optional — a scene under construction may not have one yet. When present it is
 * the authoritative source for all simulation physics parameters (gravity, solver config, contact
 * filtering, collision layers, etc.); when absent the scene keeps its default parameters.
 */
struct BaseSceneParams {
  /// Path to a .mochi_scene file. Defines the scene foundation. Empty means no base scene.
  DynamicString baseScene;

  /// Prefabs that can be loaded/destroyed on demand at runtime (e.g. task objects spawned each
  /// episode).
  DynamicArray<PrefabEntry> spawnablePrefabs;

  /// Where this scene's task frame (the nominal table top) is in the world. Every task's root-level
  /// spawns are placed onto it, through @ref BotTaskPrefab::taskRootOffset when the task declares
  /// one; see @ref ComputeWorldFromTask. Unset leaves every task where its own coordinates put it.
  std::optional<TransformRT> taskRoot;

  MOCHI_STRUCT_BEGIN(superdex::robotics::BaseSceneParams)
  MOCHI_FIELD(baseScene) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_FIELD(spawnablePrefabs)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(taskRoot) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/**
 * @brief A controller instance to create and attach to a bot.
 */
struct ControllerEntry {
  /// Controller type identifier (registered string), e.g. "BASIC_OSC_PD", "BASIC_JSC_PD".
  DynamicString type;

  /// Instance name for runtime lookup.
  DynamicString name;

  /// Controller-specific parameters as a raw JSON string. Omit to use defaults.
  DynamicString params;

  /* The controller's init args as a serialized JSON object -- the contents of the scene entry's
   * nested "initArgs" object (e.g. {"baseLinkName":..,"eeLinkName":..} for link-resolved
   * controllers, or a model path for a learned controller). Passed verbatim to
   * ControllerBase::ConfigureFromSceneEntry, which deserializes it into a controller-specific
   * struct, so the scene loader never needs to know a controller's fields. Reflected with the
   * JsonString attribute: on load the nested "initArgs" object is captured into this string, and on
   * save it is re-emitted as a nested object (round-trip identity), so no bespoke parsing is
   * needed. May also be set or modified directly (e.g. from Python) before LoadBotScene. Defaults
   * to an empty object ("{}"), which NoSerializeDefaults omits from the saved file. (Legacy scenes
   * that interleave flat controller fields instead of a nested "initArgs" object are folded into
   * this string at load time -- see LoadBotScenePrefabFromFile; new scenes and all saves use the
   * nested form.) */
  DynamicString initArgs = DynamicString("{}");

  // IgnoreExtraneousFields lets legacy scenes -- which interleave controller-specific keys (e.g.
  // baseLinkName/eeLinkName) as flat siblings -- load without tripping strict extraneous-field
  // validation; those keys are folded into initArgs at load time.
  MOCHI_STRUCT_BEGIN(superdex::robotics::ControllerEntry)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_ATTRIBUTE(IgnoreExtraneousFields);
  MOCHI_FIELD(type)
  MOCHI_FIELD(name)
  MOCHI_FIELD(params) MOCHI_ATTRIBUTE(FilePath(true));
  MOCHI_FIELD(initArgs) MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief One nominal per-joint encoder zero offset on a @ref BotEntry, keyed by @ref joint so
 * reflection overrides can address `bots/<bot>/encoderZeroOffsets/<joint>/value` individually. */
struct EncoderZeroOffsetEntry {
  DynamicString joint;
  double value = 0.0;
  double tolerance = 0.0;

  MOCHI_STRUCT_BEGIN(superdex::robotics::EncoderZeroOffsetEntry)
  MOCHI_ATTRIBUTE(ArrayKey("joint"));
  MOCHI_FIELD(joint)
  MOCHI_FIELD(value) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(tolerance) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief One Layer-2 static station controller collider on @ref BotScenePrefab, keyed by @ref name
 * so reflection overrides can address `sceneCollision/<name>/...` individually. */
struct SceneColliderEntry {
  DynamicString name;
  DynamicString group = "scene";
  /* Primitive shape: "box" | "sphere" | "capsule". */
  DynamicString shape;
  /* Station world pose for "box" (center + orientation) or "sphere" center. */
  TransformRT pose = TransformRT::Identity();
  Real3 halfExtents = {};
  Real3 p0 = {};
  Real3 p1 = {};
  real radius = 0.0_r;

  MOCHI_STRUCT_BEGIN(superdex::robotics::SceneColliderEntry)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_FIELD(name)
  MOCHI_FIELD(group) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(shape)
  MOCHI_FIELD(pose) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(halfExtents) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(p0) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(p1) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(radius) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/**
 * @brief A bot (robot) to instantiate in the scene.
 */
struct BotEntry {
  /// Unique instance name (used for runtime lookup via GetBot(name)).
  DynamicString name;

  /** @brief Path to a .superdex_bot or .superdex_bot_archive file (self-contained or mod bot). */
  DynamicString path;

  /// Bot placement relative to the scene root (aFromB convention: maps bot-frame coordinates into
  /// the scene frame). Default: identity.
  TransformRT parentFromBot;

  /// Initial joint angles (length = total DOFs of the bot).
  DynamicArray<real> initialPose;

  /// False builds every link of the bot without gravity, as for a robot whose own controller
  /// compensates gravity; the scene's other actors keep theirs.
  bool hasGravity = true;

  /// Controllers to create and attach to this bot.
  DynamicArray<ControllerEntry> controllers;

  /// Key naming the teleoperator rig that drives this bot; the consumer maps it to a concrete
  /// class. Empty means use the consumer's default for the slot this bot fills.
  DynamicString roboperatorClass;

  /* Optional explicit root-joint authority for this station bot: true welds the root joint
   * (ArticulatedJointType::Hard), false makes it Free; unset preserves the bot's own root joint. */
  std::optional<bool> weldRoot;

  /* Optional nominal per-joint encoder zero offsets, keyed by joint name so reflection overrides
   * can address individual joints (`bots/<bot>/encoderZeroOffsets/<joint>/value`). */
  DynamicArray<EncoderZeroOffsetEntry> encoderZeroOffsets;

  /* Optional per-bot-instance reflection overrides applied once via @ref ComposeBotEntry (supports
   * `replace`/`with` leaf substitution, globs, and field overrides). */
  DynamicArray<BotOverrideEntry> overrides;

  // --- LEGACY (remove once all .mochi_bot_scene assets carry `parentFromBot`) ---
  // Older assets stored placement as separate flat `translation`/`rotation` keys. These capture
  // them on load; LoadBotScenePrefabFromFile folds them into `parentFromBot` and clears them (so
  // re-saves omit them). TODO(superdex): delete these fields, the MOCHI_FIELD_NAME lines, and the
  // fold.
  Real3 _legacyTranslation = {};
  Quaternion _legacyRotation = {};

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotEntry)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_FIELD(name)
  MOCHI_FIELD(path) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_FIELD(parentFromBot) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(initialPose) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(hasGravity) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(controllers)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(roboperatorClass) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(weldRoot) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(encoderZeroOffsets)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(overrides) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD_NAME(_legacyTranslation, "translation") MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD_NAME(_legacyRotation, "rotation") MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/**
 * @brief One slot a scene offers, and the bots eligible to fill it.
 */
struct SlotEntry {
  /* Unique slot name within the scene, e.g. "right". Names a role, not a bot. */
  DynamicString name;

  /* Names of @ref BotEntry entries that may fill this slot. A consumer picks at most one per
   * slot; superdex validates that each named bot exists and is listed once, and nothing else.
   * Which slots a scene has, and what they mean, is the scene's business, not superdex's. */
  DynamicArray<DynamicString> controlledBots;

  MOCHI_STRUCT_BEGIN(superdex::robotics::SlotEntry)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_FIELD(name)
  MOCHI_FIELD(controlledBots)
  MOCHI_STRUCT_END()
};

/**
 * @brief A scene-level sensor (not attached to any bot).
 *
 * Useful for environment-level observations such as overhead cameras, force plates,
 * or proximity sensors mounted on fixtures.
 */
struct SceneSensorEntry {
  /// Sensor type identifier (registered string), e.g. "SENSOR_CAMERA".
  DynamicString type;

  /// Unique instance name for runtime lookup.
  DynamicString name;

  /* Sensor graph inputs. Bot-owned inputs use their complete "bot/link/sensor" graph name. */
  DynamicArray<DynamicString> inputs;

  /// Sensor pose relative to the scene root (aFromB convention: maps sensor-frame coordinates into
  /// the parent scene frame). Chain to world via SensorBase::GetWorldTransform. Default: identity.
  TransformRT parentFromSensor;

  /** @brief Sensor-specific parameters: a path to a .superdex_sensor JSON file, an inline JSON
   * object, or empty to use the sensor type defaults. JsonString: a scene file writes inline params
   * as a nested object (an escaped JSON string also loads), and saving writes them back as one. */
  DynamicString params;

  // --- LEGACY (remove once all .mochi_bot_scene assets carry `parentFromSensor`) ---
  // Older assets stored the pose as separate flat `translation`/`rotation` keys plus a
  // now-vestigial `attachTo` string. These two fields capture the flat keys on load;
  // LoadBotScenePrefabFromFile folds them into `parentFromSensor` and clears them (so re-saves omit
  // them). `attachTo` is absorbed by IgnoreExtraneousFields and dropped. TODO(superdex): delete
  // these fields, the MOCHI_FIELD_NAME lines, IgnoreExtraneousFields, and the fold in
  // LoadBotScenePrefabFromFile.
  Real3 _legacyTranslation = {};
  Quaternion _legacyRotation = {};

  MOCHI_STRUCT_BEGIN(superdex::robotics::SceneSensorEntry)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_ATTRIBUTE(IgnoreExtraneousFields);
  MOCHI_FIELD(type)
  MOCHI_FIELD(name)
  MOCHI_FIELD(inputs) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(parentFromSensor) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(params)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(FilePath(true));
  MOCHI_FIELD_NAME(_legacyTranslation, "translation") MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD_NAME(_legacyRotation, "rotation") MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief Per-candidate authoring data for a @ref PrefabSelection or @ref PrefabCandidateSet. */
struct PrefabCandidate {
  DynamicString prefabName;
  std::optional<TransformRT> parentFromSpawn;
  DynamicString poseClass;
  std::optional<Real3> objectFrame;

  MOCHI_STRUCT_BEGIN(superdex::robotics::PrefabCandidate)
  MOCHI_ATTRIBUTE(ArrayKey("prefabName"))
  MOCHI_FIELD(prefabName)
  MOCHI_FIELD(parentFromSpawn) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(poseClass) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(objectFrame) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief Named generic-object candidate set authored once on a scene and shared across labs. */
struct PrefabCandidateSet {
  DynamicString name;
  DynamicArray<PrefabCandidate> candidates{};

  MOCHI_STRUCT_BEGIN(superdex::robotics::PrefabCandidateSet)
  MOCHI_ATTRIBUTE(ArrayKey("name"))
  MOCHI_FIELD(name)
  MOCHI_FIELD(candidates) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_STRUCT_END()
};

/* @brief Verification status for a path or glob of values in a `.superdex_scene` or
 * `.superdex_lab`. Status vocabulary: `"placeholder"` (default when untagged), `"measured"`
 * (requires non-empty `data` and exact path + `hash`), or `"golden"` (requires `data`, `report`,
 * and exact path + `hash`). */
struct VerificationEntry {
  DynamicString at;
  DynamicString status;
  DynamicString hash;
  DynamicString data;
  DynamicString report;
  DynamicString note;

  /// Non-reflected declaring file path stamped at load time for display/attribution.
  DynamicString _sourceFile;

  MOCHI_STRUCT_BEGIN(superdex::robotics::VerificationEntry)
  MOCHI_FIELD(at)
  MOCHI_FIELD(status)
  MOCHI_FIELD(hash) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(data) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(report) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(note) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/**
 * @brief Complete parameter set for a .superdex_scene file.
 *
 * A .superdex_scene is a JSON config that serves as the single source of truth for a complete
 * simulation environment. It unifies scene geometry, robots, controllers, and sensors.
 */
struct BotScenePrefab {
  /// Human-readable metadata. Not consumed by the runtime.
  BotSceneMetadata metadata;

  /// Scene definition. The base_scene is optional.
  BaseSceneParams scene;

  /// Robots to instantiate.
  DynamicArray<BotEntry> bots;

  /// Scene-level sensors (not attached to any bot).
  DynamicArray<SceneSensorEntry> sensors;

  /* Slots this scene offers, and which bots may fill each. A map in meaning, an array of named
   * entries in the file, as every other named collection in this schema is. Empty means the
   * scene declares no slots and offers no choice: consumers instantiate its bots as they find
   * them. */
  DynamicArray<SlotEntry> slots;

  /* Optional parent .superdex_scene file to inherit from before applying @ref overrides. */
  DynamicString base;

  /* Path-addressed overrides (and bot `replace`/`with` entries) applied on top of @ref base using
   * the same reflection override schema as `.superdex_bot`. */
  DynamicArray<BotOverrideEntry> overrides;

  /* Path patterns (same syntax and glob rules as Override entries) declaring per-unit calibrations
   * that concrete derived scenes must supply before spawning. Empty means concrete. Preview
   * primitives (@ref ComposeBotScenePrefab, @ref LoadBotScene, @ref RoboticsContext::CreateBot)
   * open and stage abstract scenes freely for Studio viewport display; incompleteness is reported
   * in @ref BotSceneComposeResults and enforced via @ref CheckSpawnable by simulation/runtime
   * entry points (`TaskEnv`, `ResolveComposedLab`, bundle reload, Unreal runtime spawn, and Studio
   * Play). */
  DynamicArray<DynamicString> abstract;

  /* Optional Layer-2 static station controller collision bodies, keyed by name so reflection
   * overrides can address individual colliders (`sceneCollision/<name>/...`). */
  DynamicArray<SceneColliderEntry> sceneCollision;

  /* Named candidate sets for generic-object PrefabSelection, composable across scenes and shared
   * across task families without duplicating candidate lists in labs. */
  DynamicArray<PrefabCandidateSet> prefabCandidateSets{};

  /* Optional verification tags for values owned or composed by this station scene. Untagged values
   * default to `"placeholder"`; child overrides without a matching new entry drop inherited tags.
   */
  DynamicArray<VerificationEntry> verification{};

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotScenePrefab)
  MOCHI_FIELD(metadata) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(scene)
  MOCHI_FIELD(bots) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(sensors) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(slots) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(base)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(FilePath) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_FIELD(overrides) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_FIELD(abstract) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_FIELD(sceneCollision)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(prefabCandidateSets)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(verification) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_STRUCT_END()

  // [Internal] Non-reflected producer-side spawnability proof stamped by ComposeBotScenePrefab when
  // unresolved abstract paths remain after composition (because ComposeBotScenePrefab clears
  // `abstract` on the flattened output). Travels with the composed BotScenePrefab across in-memory
  // LoadBotScene handoffs.
  bool _hasUnresolvedAbstractPaths = false;
};

/* @brief Build @ref OverrideOptions for applying @ref BotOverrideEntry blocks to a
 * @ref BotScenePrefab through the unified @ref ApplyOverrides engine (enabling bot `replace`/`with`
 * entries with optional `scope` matching `BotEntry::name`). */
[[nodiscard]] MOCHI_API OverrideOptions MakeBotSceneOverrideOptions(std::string_view declaringFile);

/* @brief Diagnostics and spawnability state produced by @ref ComposeBotScenePrefab.
 * Incompleteness lives here, never on the returned composed @ref BotScenePrefab. */
struct BotSceneComposeResults {
  /* @brief Canonical abstract paths declared across the scene inheritance chain. */
  DynamicArray<DynamicString> declaredAbstractPaths;
  /* @brief Canonical abstract paths not satisfied by any later override entry in the chain. Empty
   * iff @ref IsSpawnable() is true. */
  DynamicArray<DynamicString> unresolvedAbstractPaths;
  /* @brief Remaining leaf paths for partially-satisfied aggregate abstract declarations (keyed by
   * the declared aggregate parent path), enabling Lab to continue partial scene coverage cleanly.
   */
  std::map<std::string, std::set<std::string>> pendingAbstractLeaves;
  /* @brief Canonical scene paths written by derived overrides outside @ref declaredAbstractPaths
   * (recorded for audit, matching @ref ComposeBotResults::goldenDeviations). */
  DynamicArray<DynamicString> goldenDeviations;
  /* @brief When true, bad override entries are reported in @ref issues and skipped instead of
   * failing the load (same report mode as @ref ComposeBotResults::reportOverrides). */
  bool reportOverrides = false;
  /* @brief Structured override issues (path, step, offset, typo hints, unmatched-glob warnings). */
  DynamicArray<BotComposeIssue> issues;
  /* @brief Per-entry outcome for the top-level scene's overrides (in entry order). */
  DynamicArray<BotOverrideEntryResult> overrideEntries;

  [[nodiscard]] bool IsSpawnable() const {
    return unresolvedAbstractPaths.empty();
  }
};

/* @brief Fail @p error with a detailed message in @p detail if @p results represents an abstract
 * scene. Enforced by simulation/runtime entry points (`TaskEnv`, `ResolveComposedLab`, bundle
 * reload, Unreal runtime spawn, Studio Play, and selected runtime @ref LoadBotScene overloads).
 * Explicit preview @ref LoadBotScene(std::string_view, ...) and @ref RoboticsContext::CreateBot
 * permit Studio to stage abstract scenes. */
MOCHI_API void
CheckSpawnable(BotSceneComposeResults const& results, std::string& detail, superdex::Error& error);

/* @brief Convenience overload of @ref CheckSpawnable without a separate detail string. */
MOCHI_API void CheckSpawnable(BotSceneComposeResults const& results, superdex::Error& error);

/**
 * @brief Compose bot scene parameters from a .superdex_scene JSON file, optionally recording
 * composition diagnostics and spawnability in @p results.
 */
MOCHI_API BotScenePrefab ComposeBotScenePrefab(
    std::string_view path,
    BotSceneComposeResults* results,
    superdex::Error& error);

/**
 * @brief Load bot scene parameters from a .superdex_scene JSON file.
 *
 * Deserializes the file, validates that bot, controller, and spawnable-prefab names are non-empty
 * and unique, and resolves relative paths to absolute. A scene with no base scene and no bots is
 * valid — that is the state of a newly created scene.
 *
 * @param[in] path File path to the .superdex_scene file.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return Loaded @ref BotScenePrefab, or default-constructed on failure.
 */
MOCHI_API BotScenePrefab LoadBotScenePrefabFromFile(std::string_view path, superdex::Error& error);

/**
 * @brief Returns an already-loaded @ref BotPrefab for a bot entry's path, or nullptr to have it
 * loaded from file. The returned prefab must stay valid until the call it was passed to returns.
 */
using BotPrefabLookup = std::function<BotPrefab const*(std::string_view botPath)>;

/**
 * @brief Changes a spawnable prefab as its file declares it, before its nested prefabs and shapes
 * load (e.g. an actor's shape scale). An edit that sets @p error spawns nothing.
 */
using SpawnPrefabEdit =
    std::function<void(mochi::prefab::ScenePrefab& prefab, superdex::Error& error)>;

/**
 * @brief Changes a declared bot's prefab after it loads, placed and posed as its scene entry
 * declares, and before the bot is created (e.g. its links' gravity or mass). It sees the bot's
 * entry, so entries that share one bot file can be changed differently. An edit that sets
 * @p error stops the bot from being created.
 */
using BotPrefabEdit =
    std::function<void(BotEntry const& entry, BotPrefab& prefab, superdex::Error& error)>;

/**
 * @brief The fields an edit changed in a prefab, as a JSON object: @p edited's fields that differ
 * from @p original's. An array of named objects (links, joints, actors) becomes an object of each
 * changed element's changed fields, keyed by its name. Numbers keep every bit, so a recording that
 * carries the result rebuilds what the edit made (see @ref LoadBotScene and
 * @ref BotScene::SpawnPrefabInstance, which take it). Empty when nothing differs.
 */
MOCHI_API DynamicString DiffPrefab(BotPrefab const& original, BotPrefab const& edited);
MOCHI_API DynamicString
DiffPrefab(mochi::prefab::ScenePrefab const& original, mochi::prefab::ScenePrefab const& edited);

struct BotComposeIssue;
struct BotOverrideEntry;

/* @brief The override entries, declared in @p declaringFile, that make what @p edit, a
 * @ref DiffPrefab result, makes of @p nominal (see @ref DiffBotOverrides), e.g. to save an
 * episode's bot as a child. @p issues (optional, else logged) names what they leave out; @p error
 * is set if the edit does not fit @p nominal. */
[[nodiscard]] MOCHI_API DynamicArray<BotOverrideEntry> PrefabEditToBotOverrides(
    BotPrefab const& nominal,
    std::string_view edit,
    std::string_view declaringFile,
    DynamicArray<BotComposeIssue>* issues,
    superdex::Error& error);

/* @brief The @ref DiffPrefab edit that makes what @p entries make of @p nominal (see
 * @ref ApplyBotOverrides). It fails when Lab's replay of the edit (@ref LoadBotScene) would not
 * make the same bot, e.g. for an entry that clears an optional, naming the first value that
 * differs, and for a `replace` entry, which acts while a bot file is composed.
 *
 * @param[in] declaringFile The file that declares the entries, for file paths in values.
 * @param[out] issues Optional: what failed and why. When nullptr, it is logged.
 * @return The edit, empty when the entries change nothing. */
[[nodiscard]] MOCHI_API DynamicString BotOverridesToPrefabEdit(
    BotPrefab const& nominal,
    Span<BotOverrideEntry const> entries,
    std::string_view declaringFile,
    DynamicArray<BotComposeIssue>* issues,
    superdex::Error& error);

/* @brief Returns the first reflection path where @p replayed differs from @p edited under
 * `SReflect::Diff`, or empty if they match. */
[[nodiscard]] MOCHI_API std::string FirstBotReplayMismatchPath(
    BotPrefab const& replayed,
    BotPrefab const& edited);

struct BotTaskPrefab;
struct TerminationOutcome;

/* @brief World pose of one task object, and its own extents, as termination criteria read it. */
struct TaskObjectPose {
  Real3 position = {};
  Quaternion rotation = Quaternion::Identity();
  /* @brief The object's bounding box in its own local frame, or nullopt for an object that
   * carries no bounding volume. Read only by criteria that opt into it. */
  std::optional<Aabb> localBounds = std::nullopt;
  /* @brief Whether the object is a rod. The rod fields below stay empty when its shape cannot be
   * read. */
  bool isRod = false;
  /* @brief A rod's node positions in the world frame, in the order of its mesh; empty for an
   * object that is not a rod. Read only by criteria that need a rod's shape. */
  DynamicArray<Real3> rodNodes;
  /* @brief How far each of a rod's elements is stretched: its length over its rest length, minus
   * one, in the order of the mesh's elements; empty for an object that is not a rod. */
  DynamicArray<real> rodElementStrains;
  /* @brief Whether a rod is a closed loop (its last element joins its last node to its first);
   * false for an object that is not a rod. */
  bool rodClosedLoop = false;
};

/**
 * @brief A render model (e.g. a .glb) drawn for one actor or articulated link, in place of its
 * collision shape.
 */
struct ActorRenderModel {
  /// Absolute path of the render model file.
  DynamicString file;
  /// Pose of the model in the actor's (or link's) frame.
  TransformRT actorFromModel;
  /// Scale of the model along its own axes, including any prefab and actor scale.
  Real3 scale = {1_r, 1_r, 1_r};
};

/**
 * @brief The render model of a bot's deformable skin, skinned over the bot's links.
 *
 * @details The model's vertices are posed by linear blend skinning: bone b carries a vertex from
 * its rest pose to rootFromBone_b(current) * inverse(rootFromBoneRest[b]). Rest poses are those of
 * the bot's links at the zero pose, the convention the skin is authored in; the model's own
 * inverse-bind matrices are not used.
 */
struct ActorSkinRenderModel {
  /// Absolute path of the skinned render model file.
  DynamicString file;
  /// Pose of the model in the bot's root frame at the rest pose.
  TransformRT rootFromModel;
  /// Scale of the model along its own axes.
  Real3 scale = {1_r, 1_r, 1_r};
  /// Per skin bone (joint of the model's skin, in order): the link actor it binds to, or an invalid
  /// handle if the bone names a link the bot does not have.
  DynamicArray<ActorHandle> boneLinks;
  /// Per skin bone: the rest pose of its link in the bot's root frame (identity for an invalid
  /// bone).
  DynamicArray<TransformRT> rootFromBoneRest;
  /// Link actors that are not rendered (see ArticulatedLinkPrefab::isRendered).
  DynamicArray<ActorHandle> hiddenLinks;
};

/* @brief The render model of @p bot's skin, skinned over its links (see ActorSkinRenderModel).
 * @return Empty if the bot has no skin render model or no skin bones, or if its articulated actor's
 *         links do not match the bot's. */
[[nodiscard]] MOCHI_API std::optional<ActorSkinRenderModel> MakeSkinRenderModel(Bot const& bot);

/**
 * @brief Runtime representation of a loaded .superdex_scene.
 *
 * Owns the physics scene and provides named lookup for bots, controllers, sensors, actuators, and
 * spawnable prefabs. This is NOT a prefab — it composes data from both the physics and robotics
 * libraries.
 */
class MOCHI_API BotScene {
 public:
  ~BotScene();

  /* Non-copyable, movable. */
  BotScene(BotScene const&) = delete;
  BotScene& operator=(BotScene const&) = delete;
  BotScene(BotScene&&) noexcept;
  BotScene& operator=(BotScene&&) noexcept;

  /* @brief Get the physics scene.
   * @return Physics scene, or nullptr if it is unavailable. */
  [[nodiscard]] Scene* GetScene() const;

  /* @brief Get the Mochi context.
   * @return Mochi context, or nullptr if this BotScene is moved from. */
  [[nodiscard]] Context* GetMochiContext() const;

  /* @brief Get the robotics context (bot/controller/sensor/actuator resource owner).
   * @return Robotics context, or nullptr if unavailable. */
  [[nodiscard]] RoboticsContext* GetRoboticsContext() const;

  /* @brief Get the scene's borrowed sensor graph. Graph access and membership changes must be
   * serialized on the physics stepping thread. */
  [[nodiscard]] SensorGraph* GetSensorGraph() const;

  /* @brief Reset the built graph and its acquisition clock; samples await the next physics step. */
  void ResetSensors(superdex::Error& error);

  /* @brief Reconstruct the declared graph, select caller-supplied outputs and reset acquisition.
   * Use for an explicit acquisition restart. Failure leaves the graph unbuilt.
   * This does not reset physics, controllers or task state. */
  void RebuildSensorGraph(Span<DynamicString const> outputs, superdex::Error& error);

  /* @brief Surface any error captured by the native post-physics sensor callback. */
  void CheckSensorGraph(superdex::Error& error) const;

  /* @brief Look up a bot by the name declared in the .superdex_scene file.
   * @param name Exact declared bot name.
   * @return Loaded bot, or nullptr if the name is not found or this BotScene is moved from. */
  [[nodiscard]] Bot* GetBot(std::string_view name) const;

  /* Get (loading on first use) a bot for a spawnable prefab whose path is a
   * .superdex_bot_archive / .superdex_bot, by the name declared in the
   * .superdex_scene file's spawnablePrefabs. Unlike SpawnPrefabInstance (which
   * places a named instance), this instantiates the spawnable once per name
   * as an articulated Bot (CreateBot) so callers can access its articulated
   * actor (e.g. for FK). The bot is created at identity root; callers that need
   * placement set the actor pose themselves. Cached per name and owned by this
   * BotScene. Returns nullptr and sets error if the name is unknown or its
   * prefab is not a bot archive.
   * @param name Spawnable-prefab name declared in this scene.
   * @param error Error status.
   * @return Cached or newly instantiated articulated bot, or nullptr on error. */
  Bot* GetOrLoadSpawnableBot(std::string_view name, superdex::Error& error);

  /* @brief Spawn a spawnable prefab under an instance name at a world pose. The same prefab may be
   * spawned any number of times under distinct instance names. A .superdex_bot /
   * .superdex_bot_archive spawnable is instantiated as an articulated Bot named after the instance
   * and rooted at worldFromInstance; the instance owns it.
   * @param instanceName Unique instance name; must not already be live.
   * @param prefabName Spawnable-prefab name declared in this scene.
   * @param worldFromInstance Instance root pose in world space.
   * @param error Error status.
   * @return Actor handles in prefab::AddToScene order (for a bot, its articulated actor), or empty
   *         on error. Valid until the instance is destroyed. */
  Span<ActorHandle const> SpawnPrefabInstance(
      std::string_view instanceName,
      std::string_view prefabName,
      TransformRT const& worldFromInstance,
      superdex::Error& error);

  /* @brief Register a resolved spawnable prefab path at runtime (e.g. for task-injected spawnables
   * during recording replay) without mutating the scene file on disk. Idempotent when @p name is
   * already registered with the same path; fails if @p name is empty, @p path is empty/missing, or
   * @p name is already mapped to a different path. */
  void
  RegisterSpawnablePrefab(std::string_view name, std::string_view path, superdex::Error& error);

  /* @brief Like the overload above, with @p edit, a @ref DiffPrefab result, set in the prefab
   * before its shapes load, e.g. to rebuild a recorded spawn. An empty edit changes nothing; one
   * that does not fit the prefab spawns nothing. */
  Span<ActorHandle const> SpawnPrefabInstance(
      std::string_view instanceName,
      std::string_view prefabName,
      TransformRT const& worldFromInstance,
      std::string_view edit,
      superdex::Error& error);

  /* @brief Like @ref SpawnPrefabInstance, with @p edit applied to the prefab before its nested
   * prefabs and shapes load (see @ref SpawnPrefabEdit). A bot-file spawnable is not a prefab, so it
   * refuses an edit. C++ only. */
  Span<ActorHandle const> SpawnEditedPrefabInstance(
      std::string_view instanceName,
      std::string_view prefabName,
      TransformRT const& worldFromInstance,
      SpawnPrefabEdit const& edit,
      superdex::Error& error);

  /* @brief Destroy a prefab instance created by @ref SpawnPrefabInstance.
   * @param instanceName Name of a currently live instance.
   * @param error Error status. */
  void DestroyPrefabInstance(std::string_view instanceName, superdex::Error& error);

  /* Destroy every live prefab instance. Used for episode reset, where the caller
   * wants a clean slate without tracking which spawns succeeded. */
  void DestroyAllPrefabInstances();

  /* @brief Get the actor handles of a live prefab instance.
   * @param instanceName Instance name passed to @ref SpawnPrefabInstance.
   * @return Actor handles in prefab::AddToScene order, or empty if not live. */
  [[nodiscard]] Span<ActorHandle const> GetPrefabInstanceActors(
      std::string_view instanceName) const;

  /* @brief Get the names of every live prefab instance, in creation order. Hidden instances are
   * omitted; an instance aliased by a logical name is reported under its logical name. */
  [[nodiscard]] DynamicArray<DynamicString> GetPrefabInstanceNames() const;

  /* @brief Hide or unhide a live prefab instance from @ref GetPrefabInstanceNames (used for parked
   * pooled candidates so renderers and recorders see only the active candidate). C++ only. */
  void SetPrefabInstanceHidden(std::string_view instanceName, bool hidden);

  /* @brief Alias logical spawn name @p logicalName to live instance @p targetInstanceName so
   * @ref GetPrefabInstanceActors, @ref GetPrefabInstanceNames, and @ref ResolveTaskObjectPose
   * resolve @p logicalName to the active pooled candidate. Clears cached termination actor
   * resolutions so criteria follow the active candidate immediately. C++ only. */
  void SetPrefabInstanceAlias(std::string_view logicalName, std::string_view targetInstanceName);

  /* @brief Remove a logical alias registered by @ref SetPrefabInstanceAlias. C++ only. */
  void ClearPrefabInstanceAlias(std::string_view logicalName);

  /* Retire a bot loaded from the .superdex_scene: destroy its controllers, actuators, sensors,
   * and articulated actor (actuators and sensors hold link-actor pointers, so they are destroyed
   * before the actor), then erase it from the bot registry so scene teardown does not
   * double-destroy it. Prunes its sensor nodes and downstream dependants before destruction,
   * destroying dependent scene sensor instances and preserving unrelated sensors, enabled outputs
   * and the acquisition clock. Unrelated sensors neither belong to that bot nor depend on its
   * sensors, directly or indirectly. Scene declarations remain available for later initialization.
   * Errors if no bot named `name` is loaded.
   * @param name Exact declared name of the loaded bot to remove.
   * @param error Error status. */
  void RemoveBot(std::string_view name, superdex::Error& error);

  /* @brief Read and edit selected bot prefabs, then validate their sensor DAG without loading bots.
   * Unselected alternatives are not read. Every input must resolve in the selected graph.
   * Changing selection requires removing loaded bots first, and rebuilds/resets the graph.
   * Preparing the same selection again does nothing. Prefabs are cached per entry.
   * @param selectedBotNames Complete selection, including dependencies that will load later.
   * @param error Error status. */
  void PrepareBots(Span<DynamicString const> selectedBotNames, superdex::Error& error);

  /* Instantiate a prepared, selected bot that is not loaded, together with its controllers.
   * Uses the cached edited prefab; file changes require loading a new scene. Binds existing graph
   * nodes without resetting unrelated sensors or changing output selections. Ready scene sensors
   * are constructed and bound too. Errors if the bot is not selected, already loaded, or fails
   * construction. Removed selected bots may be initialized again from the same snapshot.
   * @param name Exact declared name of the selected bot to initialize.
   * @param error Error status.
   * @return The loaded bot, or nullptr on error. */
  Bot* InitializeBot(std::string_view name, superdex::Error& error);

  /* @brief Enable canonical graph output names and initialize their newly active dependencies.
   * Existing sensor state and selections survive; an empty list does nothing.
   * @param sensor_outputs Canonical names of existing graph nodes to select.
   * @param error Error status. */
  void AddSensorOutputs(Span<DynamicString const> sensor_outputs, superdex::Error& error);

  /* @brief Enumerate the graph's current selected outputs in dependency order.
   * Borrowed view invalidated by graph mutation or destruction; empty while unbuilt. */
  [[nodiscard]] Span<SensorGraphNodeView const> GetSensorOutputs() const;

  /* @brief Get the original parameters this BotScene was loaded from.
   * @return Original scene parameters, or an empty prefab if this BotScene is moved from. */
  [[nodiscard]] BotScenePrefab const& GetBotScenePrefab() const;

  /* @brief Get a controller handle by key (borrowed reference).
   * The BotScene retains ownership — the handle remains valid as long as
   * the BotScene is alive. Access the concrete controller via
   * GetRoboticsContext()->GetController(handle) and downcast.
   * @param key Controller key in "botName/controllerName" format.
   * @return The controller handle, or an invalid handle if not found. */
  [[nodiscard]] ControllerHandle GetControllerHandle(std::string_view key) const;

  /* @brief Find controllers in the associated @ref RoboticsContext whose instance name equals
   * @p name. This includes components from any other BotScene sharing the context.
   * @param name Exact instance name to match.
   * @return Handles of every match in creation order; empty if none or the context is unavailable.
   */
  [[nodiscard]] DynamicArray<ControllerHandle> FindControllersByName(std::string_view name) const;

  /* @brief Find controllers in the associated @ref RoboticsContext whose registered type name
   * equals @p typeName. This includes components from any other BotScene sharing the context.
   * @param typeName Exact registered type name to match.
   * @return Handles of every match in creation order; empty if none or the context is unavailable.
   */
  [[nodiscard]] DynamicArray<ControllerHandle> FindControllersByType(
      std::string_view typeName) const;

  /* @brief Find sensors in the associated @ref RoboticsContext whose instance name equals
   * @p name. This includes components from any other BotScene sharing the context.
   * @param name Exact instance name to match.
   * @return Handles of every match in creation order; empty if none or the context is unavailable.
   */
  [[nodiscard]] DynamicArray<SensorHandle> FindSensorsByName(std::string_view name) const;

  /* @brief Find sensors in the associated @ref RoboticsContext whose registered type name equals
   * @p typeName. This includes components from any other BotScene sharing the context.
   * @param typeName Exact registered type name to match.
   * @return Handles of every match in creation order; empty if none or the context is unavailable.
   */
  [[nodiscard]] DynamicArray<SensorHandle> FindSensorsByType(std::string_view typeName) const;

  /* @brief Find actuators in the associated @ref RoboticsContext whose instance name equals
   * @p name. This includes components from any other BotScene sharing the context.
   * @param name Exact instance name to match.
   * @return Handles of every match in creation order; empty if none or the context is unavailable.
   */
  [[nodiscard]] DynamicArray<ActuatorHandle> FindActuatorsByName(std::string_view name) const;

  /* @brief Find actuators in the associated @ref RoboticsContext whose registered type name equals
   * @p typeName. This includes components from any other BotScene sharing the context.
   * @param typeName Exact registered type name to match.
   * @return Handles of every match in creation order; empty if none or the context is unavailable.
   */
  [[nodiscard]] DynamicArray<ActuatorHandle> FindActuatorsByType(std::string_view typeName) const;

  /* Get the base-scene actor handles created from the base ScenePrefab, in
   * prefab::AddToScene order. Does not include bot actors. Valid for the
   * lifetime of this BotScene. */
  [[nodiscard]] Span<ActorHandle const> GetBaseSceneActorHandles() const;

  /* @brief Resolve a termination criterion's task-object reference to its current world pose.
   *
   * Resolution keys off Mochi actor names, which every task spawner derives from the spawn name:
   * `<spawn>.<sub>` is the actor named exactly `<spawn>/<sub>` (a prefab companion, or a bot's
   * link); a bare `<spawn>` is the actor named `<spawn>` (a bot's articulated actor) or else the
   * spawn's first `<spawn>/...` actor. A spawn registered through @ref SpawnPrefabInstance is
   * looked up in that registry first. A reference starting with @ref kExternalTaskObjectPrefix
   * resolves the rest by actor name alone, skipping the registry. An articulated actor's pose is
   * its root frame where link 0 has carried it, not where the actor was placed.
   * @param ref Task-object reference as written in a criterion.
   * @return World pose, or nullopt if the reference does not resolve. */
  [[nodiscard]] std::optional<TaskObjectPose> ResolveTaskObjectPose(std::string_view ref) const;

  /* @brief Begin deciding @p task's termination criteria from episode time zero, replacing any
   * already in progress.
   *
   * The criteria are evaluated after every physics step of this scene, on the stepping thread,
   * against episode time summed from the step sizes. Every consumer therefore gets the same
   * decisions at the same simulated instants, however often it reads them. After the next step,
   * every controller of this scene's bots gets ControllerBase::BeginEpisode with the task's
   * ComputeTaskEpisodeSeed, on the stepping thread. Safe to call from any thread.
   * @param task The task whose spawns were applied to this scene. Its criteria are copied. */
  void StartTermination(BotTaskPrefab const& task);

  /* @brief Stop deciding termination criteria. Safe to call from any thread; no evaluation is in
   * progress once it returns. */
  void StopTermination();

  /* @brief Clear progress toward the criteria — held results, latches, dwell — without restarting
   * the episode clock, for task objects that were just re-placed. Safe to call from any thread. */
  void RestartTerminationProgress();

  /* @brief The outcome of the criteria begun by @ref StartTermination.
   *
   * Sticky: the first step on which success or failure is reached is frozen, with the interim
   * criteria's statuses, until the next start or stop, so a consumer reading less often than the
   * scene steps cannot miss an outcome that held only briefly. With no criteria in progress,
   * nothing is authored. Safe to call from any thread.
   * @return Both outcomes and every authored interim criteria group's status. */
  [[nodiscard]] TerminationOutcome GetTerminationOutcome() const;

  /* @brief Get the render model of an actor this BotScene created: a base-scene or prefab-instance
   * actor, an articulated link of one, or a bot link.
   * @param actor Actor handle; for articulated actors, the handle of a nested link actor.
   * @return The render model, or nullptr if the actor has none or was not created by this BotScene.
   *         Valid until the actor is destroyed. */
  [[nodiscard]] ActorRenderModel const* FindRenderModel(ActorHandle actor) const;

  /* @brief Get the skin render model of a bot this BotScene created.
   * @param actor Handle of the bot's articulated actor.
   * @return The skin render model, or nullptr if the bot has no skin with a render model, its skin
   *         cannot be mapped onto its links, or the actor is not a bot of this BotScene. Valid
   * until the bot is destroyed. */
  [[nodiscard]] ActorSkinRenderModel const* FindSkinRenderModel(ActorHandle actor) const;

  /* Opaque implementation; defined in the .cpp. The forward declaration is public so the internal
   * population helper in the .cpp can name the type. */
  struct Impl;

 private:
  friend MOCHI_API BotScene LoadBotScene(
      std::string_view path,
      Context* context,
      RoboticsContext* botsCtx,
      superdex::Error& error);
  friend MOCHI_API BotScene LoadBotScene(
      std::string_view path,
      DynamicArray<DynamicString> const& bots,
      std::string_view edits,
      Context* context,
      RoboticsContext* botsCtx,
      superdex::Error& error);
  friend MOCHI_API BotScene LoadBotScene(
      Scene* scene,
      BotScenePrefab const& prefab,
      std::string_view rootPath,
      Context* context,
      RoboticsContext* botsCtx,
      superdex::Error& error);
  friend MOCHI_API BotScene LoadBotScene(
      Scene* scene,
      BotScenePrefab const& prefab,
      std::string_view rootPath,
      Context* context,
      RoboticsContext* botsCtx,
      superdex::Error& error,
      BotPrefabLookup const& findBotPrefab,
      IBotLoader const* loader);
  friend MOCHI_API BotScene LoadBotScene(
      Scene* scene,
      std::string_view path,
      Context* context,
      RoboticsContext* botsCtx,
      superdex::Error& error);
  friend MOCHI_API BotScene LoadBotScene(
      Scene* scene,
      std::string_view path,
      Span<std::string_view const> botsToInitialize,
      BotPrefabEdit const& edit,
      Context* context,
      RoboticsContext* botsCtx,
      superdex::Error& error);
  friend MOCHI_API BotScene LoadBotScene(
      Scene* scene,
      BotScenePrefab const& prefab,
      std::string_view rootPath,
      Span<std::string_view const> botsToInitialize,
      BotPrefabEdit const& edit,
      Context* context,
      RoboticsContext* botsCtx,
      superdex::Error& error);
  friend MOCHI_API BotScene LoadBotScene(
      Scene* scene,
      BotScenePrefab const& prefab,
      std::string_view rootPath,
      Span<std::string_view const> botsToInitialize,
      BotPrefabLookup const& findBotPrefab,
      BotPrefabEdit const& edit,
      Context* context,
      RoboticsContext* botsCtx,
      superdex::Error& error);
  BotScene();

  std::unique_ptr<Impl> impl_;
};

/**
 * @brief Load a .superdex_scene file and instantiate all scene objects (preview primitive).
 *
 * Like @ref CreateBot, this is a preview primitive: it opens abstract or partially-fitted scenes
 * for inspection and Studio staging without refusing spawn completeness. Simulation and runtime
 * entry points (@ref ResolveComposedLab, `TaskEnv`, bundle reload, Unreal runtime spawn, Studio
 * Play) call @ref CheckSpawnable on @ref ComposeBotScenePrefab results before spawning.
 *
 * Creates the physics scene from the base_scene, instantiates all bots with placement and
 * initial pose, and creates controllers via the provided RoboticsContext.
 *
 * @param[in] path File path to the .superdex_scene file.
 * @param[in] context Mochi context.
 * @param[in] botsCtx RoboticsContext for controller creation and lifetime management.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return The loaded BotScene.
 */
MOCHI_API BotScene LoadBotScene(
    std::string_view path,
    Context* context,
    RoboticsContext* botsCtx,
    superdex::Error& error);

/**
 * @brief Like @ref LoadBotScene(std::string_view, Context*, RoboticsContext*, superdex::Error&),
 * but instantiates only the declared bots named in @p bots, each with its edit in @p edits set in
 * its prefab before the bot is created, e.g. to rebuild the bots a recording was made with. @p
 * edits is a JSON object of @ref DiffPrefab results by bot name, or empty for none. The rest stay
 * declared, and @ref BotScene::InitializeBot brings them up unedited. Errors if @p bots names a bot
 * the scene does not declare, or an edit is for a bot not in @p bots or does not fit its bot.
 */
MOCHI_API BotScene LoadBotScene(
    std::string_view path,
    DynamicArray<DynamicString> const& bots,
    std::string_view edits,
    Context* context,
    RoboticsContext* botsCtx,
    superdex::Error& error);

/**
 * @brief Load a bot scene into a caller-provided scene from an already-loaded prefab.
 *
 * Like @ref LoadBotScene(std::string_view, Context*, RoboticsContext*, superdex::Error&) but does
 * not create or own the scene: bots and controllers are created in @p scene and the base @p prefab
 * (already loaded and path-resolved, e.g. by an asset) is added directly. The returned @ref
 * BotScene destroys the bots and controllers it created but leaves @p scene intact (the caller
 * retains ownership of the scene).
 *
 * @param[in] scene Caller-owned scene to populate.
 * @param[in] prefab Already-loaded, path-resolved bot scene parameters.
 * @param[in] rootPath Root directory used to resolve the base scene's relative shape/prefab paths.
 * @param[in] context Mochi context.
 * @param[in] botsCtx RoboticsContext for controller creation and lifetime management.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return The loaded BotScene (non-owning of @p scene).
 */
MOCHI_API BotScene LoadBotScene(
    Scene* scene,
    BotScenePrefab const& prefab,
    std::string_view rootPath,
    Context* context,
    RoboticsContext* botsCtx,
    superdex::Error& error);

/**
 * @brief Like @ref LoadBotScene(Scene*, BotScenePrefab const&, std::string_view, Context*,
 * RoboticsContext*, superdex::Error&), but takes bot prefabs from @p findBotPrefab (e.g. in-memory
 * assets with unsaved edits) and loads from file only the bots it does not provide. Bot shapes are
 * loaded through @p loader, or from file when it is nullptr. C++ only.
 */
MOCHI_API BotScene LoadBotScene(
    Scene* scene,
    BotScenePrefab const& prefab,
    std::string_view rootPath,
    Context* context,
    RoboticsContext* botsCtx,
    superdex::Error& error,
    BotPrefabLookup const& findBotPrefab,
    IBotLoader const* loader);

/**
 * @brief Load a bot scene into a caller-provided scene from a file or archive path.
 *
 * Like the prefab overload but loads and validates the @ref BotScenePrefab
 * through @ref LoadBotScenePrefabFromFile so archive extraction remains transparent.
 * The base-scene-relative root is derived analogously to the path overload
 * (bots root with a resolved base-scene fallback), then delegates to the prefab
 * overload. The returned @ref BotScene owns the bots, controllers, and
 * base-scene actors it added but leaves the caller-owned @ref Scene intact.
 *
 * @param[in] scene Caller-owned scene to populate.
 * @param[in] path File path to the .superdex_scene file or .superdex_scene_archive.
 * @param[in] context Mochi context.
 * @param[in] botsCtx RoboticsContext for controller creation and lifetime management.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return The loaded BotScene (non-owning of @p scene).
 */
MOCHI_API BotScene LoadBotScene(
    Scene* scene,
    std::string_view path,
    Context* context,
    RoboticsContext* botsCtx,
    superdex::Error& error);

/**
 * @brief Like @ref LoadBotScene(Scene*, std::string_view, Context*, RoboticsContext*,
 * superdex::Error&), but instantiates only the declared bots named in @p botsToInitialize. The
 * rest remain unselected. An empty list defers selection to @ref BotScene::PrepareBots, allowing
 * selected dependencies to be prepared together and loaded later with @ref BotScene::InitializeBot.
 * Errors if
 * @p botsToInitialize names a bot the scene does not declare. C++ only.
 */
MOCHI_API BotScene LoadBotScene(
    Scene* scene,
    std::string_view path,
    Span<std::string_view const> botsToInitialize,
    Context* context,
    RoboticsContext* botsCtx,
    superdex::Error& error);

/**
 * @brief Like @ref LoadBotScene(Scene*, std::string_view, Span<std::string_view const>, Context*,
 * RoboticsContext*, superdex::Error&), with @p edit changing each bot's prefab before the bot is
 * prepared: the bots in @p botsToInitialize, and those selected later with
 * @ref BotScene::PrepareBots. The BotScene keeps @p edit for that, so whatever it refers to must
 * outlive the BotScene. C++ only.
 */
MOCHI_API BotScene LoadBotScene(
    Scene* scene,
    std::string_view path,
    Span<std::string_view const> botsToInitialize,
    BotPrefabEdit const& edit,
    Context* context,
    RoboticsContext* botsCtx,
    superdex::Error& error);

/**
 * @brief Like the overload above, from an already-loaded, path-resolved @p prefab whose base scene
 * resolves against @p rootPath, as @ref LoadBotScene(Scene*, BotScenePrefab const&,
 * std::string_view, Context*, RoboticsContext*, superdex::Error&) takes them. A caller that changes
 * entries themselves (e.g. their controllers) does so in @p prefab, which
 * @ref BotScene::GetBotScenePrefab then returns. C++ only.
 */
MOCHI_API BotScene LoadBotScene(
    Scene* scene,
    BotScenePrefab const& prefab,
    std::string_view rootPath,
    Span<std::string_view const> botsToInitialize,
    BotPrefabEdit const& edit,
    Context* context,
    RoboticsContext* botsCtx,
    superdex::Error& error);

/**
 * @brief Maximum `.superdex_scene` `base` inheritance chain depth accepted by scene loading and
 * archive dependency collection.
 */
inline constexpr int kMaxBotSceneNesting = 16;

/* @brief Composes a @ref BotEntry into a @ref BotPrefab, applying @ref BotEntry::overrides
 * (including `replace`/`with` leaf substitution, globs, and field overrides) and @ref
 * BotEntry::weldRoot exactly once. */
[[nodiscard]] MOCHI_API BotPrefab ComposeBotEntry(
    BotEntry const& botEntry,
    std::string_view scenePath,
    IBotLoader const& loader,
    bool validate,
    ComposeBotResults* results,
    superdex::Error& error);

/* @brief Convenience overload of @ref ComposeBotEntry using @ref FileBotLoader. */
[[nodiscard]] MOCHI_API BotPrefab ComposeBotEntry(
    BotEntry const& botEntry,
    std::string_view scenePath,
    bool validate,
    ComposeBotResults* results,
    superdex::Error& error);

/* @brief Collects every `.superdex_bot` file referenced while composing @p botEntry, including
 * leaf files bound by `replace`/`with` entries in @ref BotEntry::overrides. */
[[nodiscard]] MOCHI_API DynamicArray<DynamicString>
CollectBotEntryFiles(BotEntry const& botEntry, std::string_view scenePath, superdex::Error& error);

/* @brief Like the overload above, taking already-composed in-memory bot prefabs from @p
 * findBotPrefab before falling back to @ref ComposeBotEntry, while selecting @p botsToInitialize
 * and applying @p edit. Callers returning a prefab from @p findBotPrefab own applying @ref
 * BotEntry::overrides and @ref BotEntry::weldRoot (via @ref ComposeBotEntry); LoadBotScene does
 * not re-apply them. C++ only. */
MOCHI_API BotScene LoadBotScene(
    Scene* scene,
    BotScenePrefab const& prefab,
    std::string_view rootPath,
    Span<std::string_view const> botsToInitialize,
    BotPrefabLookup const& findBotPrefab,
    BotPrefabEdit const& edit,
    Context* context,
    RoboticsContext* botsCtx,
    superdex::Error& error);

namespace details {

/* @brief Resolves file paths inside any `bots[].overrides[].value` written by an override block
 * against @p declaringFile, touching only override entries whose whole entry or `value` subfield
 * appears in @p appliedPaths (so toggling e.g. `enabled` on an inherited entry never re-resolves
 * its already-absolute file path). Shared by scene composition and Lab `sceneOverrides`. */
MOCHI_API void ResolveSceneBotEntryOverrideValueFilePaths(
    BotScenePrefab& scene,
    Span<DynamicString const> appliedPaths,
    std::string_view declaringFile,
    superdex::Error& error);

} // namespace details

} // namespace superdex::robotics
