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

#include "scene/prefab_edit.h"

#include <mochi_core/geometry/mesh_data_utils.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/guarded.h>
#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/reflection_utils.h>
#include <mochi_physics/utils/mochi_prefab.h>
#include <simple_reflection/simple_reflection_path.h>
#include <superdex_robotics/controllers/controller_base.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/scene/bot_task.h>
#include <superdex_robotics/sensors/sensor_graph.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_overrides.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if !MOCHI_USE_REFLECTION
#error Reflection is required for the mochi_bots library internals.
#endif

using namespace mochi;
using namespace superdex::robotics;

// ---------------------------------------------------------------------------
// Validation (unchanged from Diff 2)
// ---------------------------------------------------------------------------

namespace {

void ValidateBotScenePrefab(BotScenePrefab const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);

  std::unordered_set<std::string> botNames;
  for (auto const& bot : params.bots) {
    MOCHI_ERROR_IF(bot.name.empty(), error, "BotScenePrefab: bot entry has empty name");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(bot.path.empty(), error, "BotScenePrefab: bot entry has empty path");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        !botNames.insert(std::string(bot.name)).second,
        error,
        "BotScenePrefab: duplicate bot name");
    MOCHI_ERROR_RETURN(error);

    std::unordered_set<std::string> controllerNames;
    for (auto const& ctrl : bot.controllers) {
      MOCHI_ERROR_IF(ctrl.type.empty(), error, "BotScenePrefab: controller entry has empty type");
      MOCHI_ERROR_RETURN(error);
      MOCHI_ERROR_IF(ctrl.name.empty(), error, "BotScenePrefab: controller entry has empty name");
      MOCHI_ERROR_RETURN(error);
      MOCHI_ERROR_IF(
          !controllerNames.insert(std::string(ctrl.name)).second,
          error,
          "BotScenePrefab: duplicate controller name within bot");
      MOCHI_ERROR_RETURN(error);
    }
  }

  std::unordered_set<std::string> prefabNames;
  for (auto const& prefab : params.scene.spawnablePrefabs) {
    MOCHI_ERROR_IF(
        prefab.name.empty(), error, "BotScenePrefab: spawnable prefab entry has empty name");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        prefab.path.empty(), error, "BotScenePrefab: spawnable prefab entry has empty path");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        !prefabNames.insert(std::string(prefab.name)).second,
        error,
        "BotScenePrefab: duplicate spawnable prefab name");
    MOCHI_ERROR_RETURN(error);
  }

  std::unordered_set<std::string> candidateSetNames;
  for (auto const& set : params.prefabCandidateSets) {
    MOCHI_ERROR_IF(
        set.name.empty(), error, "BotScenePrefab: prefabCandidateSets entry has empty name");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        !candidateSetNames.insert(std::string(set.name)).second,
        error,
        "BotScenePrefab: duplicate prefabCandidateSets name");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        set.candidates.empty(),
        error,
        "BotScenePrefab: prefabCandidateSets entry needs at least one candidate");
    MOCHI_ERROR_RETURN(error);
    std::unordered_set<std::string_view> seenCandidates;
    for (auto const& cand : set.candidates) {
      std::string_view const candName = cand.prefabName;
      MOCHI_ERROR_IF(
          candName.empty() || !seenCandidates.insert(candName).second,
          error,
          "BotScenePrefab: prefabCandidateSets candidate prefabName must be non-empty and unique");
      MOCHI_ERROR_RETURN(error);
      MOCHI_ERROR_IF(
          !prefabNames.contains(std::string(candName)),
          error,
          "BotScenePrefab: prefabCandidateSets candidate prefabName not in spawnablePrefabs");
      MOCHI_ERROR_RETURN(error);
      std::string_view const candPose = cand.poseClass;
      MOCHI_ERROR_IF(
          candPose.find('/') != std::string_view::npos,
          error,
          "BotScenePrefab: PrefabCandidate poseClass may not contain '/'");
      MOCHI_ERROR_RETURN(error);
    }
  }

  std::unordered_set<std::string> sensorNames;
  for (auto const& sensor : params.sensors) {
    MOCHI_ERROR_IF(sensor.type.empty(), error, "BotScenePrefab: sensor entry has empty type");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(sensor.name.empty(), error, "BotScenePrefab: sensor entry has empty name");
    MOCHI_ERROR_RETURN(error);
    if (!sensorNames.insert(std::string(sensor.name)).second) {
      // Error stores only a static message; log the duplicate name separately.
      MOCHI_LOG_WARNING("BotScenePrefab: duplicate sensor name '%s'", sensor.name.c_str());
      MOCHI_ERROR_SET(error, "BotScenePrefab: duplicate sensor name");
      return;
    }
  }

  // Structural validation only: superdex is a carrier for the slot map. It guarantees that slot
  // names are non-empty and unique, that a slot offers at least one bot, that no bot is listed
  // twice in one slot, and that every bot named actually exists. It knows nothing about what a
  // slot means, and does not require that every bot belong to one -- a scene may hold bots that
  // are always present rather than selectable.
  std::unordered_set<std::string> slotNames;
  for (auto const& slot : params.slots) {
    MOCHI_ERROR_IF(slot.name.empty(), error, "BotScenePrefab: slot entry has empty name");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        !slotNames.insert(std::string(slot.name)).second,
        error,
        "BotScenePrefab: duplicate slot name");
    MOCHI_ERROR_RETURN(error);
    // A slot nothing can fill can only ever fail at selection time, so reject it here instead.
    MOCHI_ERROR_IF(
        slot.controlledBots.empty(), error, "BotScenePrefab: slot entry names no controlled bots");
    MOCHI_ERROR_RETURN(error);

    std::unordered_set<std::string> slotBots;
    for (auto const& botName : slot.controlledBots) {
      MOCHI_ERROR_IF(
          !slotBots.insert(std::string(botName)).second,
          error,
          "BotScenePrefab: duplicate controlled bot within slot");
      MOCHI_ERROR_RETURN(error);
      MOCHI_ERROR_IF(
          botNames.find(std::string(botName)) == botNames.end(),
          error,
          "BotScenePrefab: slot names a controlled bot that is not in the scene");
      MOCHI_ERROR_RETURN(error);
    }
  }
}

void ResolveBotEntryOverrideValueFilePaths(
    BotOverrideEntry& ov,
    std::filesystem::path const& basePath,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  RewriteOverrideFilePaths(ov, [&](std::string const& filePath, SReflect::FieldTypeInfo const&) {
    DynamicString resolved(filePath);
    MakePathAbsolute(resolved, basePath, kBotPathMaxParentDepth, error);
    return error.IsOK() ? std::string(resolved) : std::string{};
  });
}

void ResolveBotEntryOverrideEntryPaths(
    BotOverrideEntry& ov,
    std::filesystem::path const& basePath,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MakePathAbsolute(ov.replace, basePath, kBotPathMaxParentDepth, error);
  MakePathAbsolute(ov.with, basePath, kBotPathMaxParentDepth, error);
  ResolveBotEntryOverrideValueFilePaths(ov, basePath, error);
}

void ResolvePaths(BotScenePrefab& params, std::filesystem::path const& basePath, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MakePathAbsolute(params.scene.baseScene, basePath, kBotPathMaxParentDepth, error);
  for (auto& prefab : params.scene.spawnablePrefabs) {
    MakePathAbsolute(prefab.path, basePath, kBotPathMaxParentDepth, error);
  }
  for (auto& bot : params.bots) {
    MakePathAbsolute(bot.path, basePath, kBotPathMaxParentDepth, error);
    for (auto& ov : bot.overrides) {
      ResolveBotEntryOverrideEntryPaths(ov, basePath, error);
      MOCHI_ERROR_RETURN(error);
    }
    for (auto& ctrl : bot.controllers) {
      MakeParamsPathAbsolute(ctrl.params, basePath, error);
      // NOTE: ctrl.initArgs is intentionally NOT path-resolved here. Today its only fields are link
      // names (BASIC_OSC_PD baseLinkName/eeLinkName), which are not paths. If a future controller
      // puts a FILE PATH in its init args, resolve it here (and add the symmetric MakePathRelative
      // in SaveToFile(BotScenePrefab)) so it round-trips like ctrl.params.
    }
  }
  for (auto& sensor : params.sensors) {
    MakeParamsPathAbsolute(sensor.params, basePath, error);
  }
}

/* LEGACY ONLY: older scenes interleave the controller-specific fields as flat siblings of
 * type/name/params (e.g. baseLinkName/eeLinkName) instead of nesting them under "initArgs". For
 * backwards compatibility, fold those siblings into initArgs for any controller that lacks a nested
 * "initArgs" object -- new scenes carry that object, which the JsonString-tagged ControllerEntry
 * field captures directly during reflection (so there is nothing to do for them here). Saving
 * always emits the nested form, so a loaded legacy scene is rewritten on save. Do not rely on or
 * extend this. Matched to the deserialized structs by array position (SReflect preserves array
 * order). */
void ApplyLegacyControllerInitArgs(BotScenePrefab& params, picojson::value const& rawRoot) {
  if (!rawRoot.is<picojson::object>()) {
    return;
  }
  picojson::object const& rootObj = rawRoot.get<picojson::object>();
  auto const botsIt = rootObj.find("bots");
  if (botsIt == rootObj.end() || !botsIt->second.is<picojson::array>()) {
    return;
  }
  picojson::array const& rawBots = botsIt->second.get<picojson::array>();
  for (int b = 0; b < isize(params.bots); ++b) {
    if (b >= isize(rawBots) || !rawBots[b].is<picojson::object>()) {
      continue;
    }
    picojson::object const& rawBot = rawBots[b].get<picojson::object>();
    auto const ctrlsIt = rawBot.find("controllers");
    if (ctrlsIt == rawBot.end() || !ctrlsIt->second.is<picojson::array>()) {
      continue;
    }
    picojson::array const& rawCtrls = ctrlsIt->second.get<picojson::array>();
    for (int c = 0; c < isize(params.bots[b].controllers); ++c) {
      if (c >= isize(rawCtrls) || !rawCtrls[c].is<picojson::object>()) {
        continue;
      }
      picojson::object const& rawCtrl = rawCtrls[c].get<picojson::object>();
      if (rawCtrl.find("initArgs") != rawCtrl.end()) {
        // New format: the nested "initArgs" object was already captured by reflection.
        continue;
      }
      // Gather the interleaved controller-specific siblings (everything except the framework fields
      // type/name/params) into an initArgs object so old scenes still configure their controllers.
      picojson::object legacyInitArgs;
      for (auto const& [key, value] : rawCtrl) {
        if (key != "type" && key != "name" && key != "params") {
          legacyInitArgs.emplace(key, value);
        }
      }
      if (!legacyInitArgs.empty()) {
        params.bots[b].controllers[c].initArgs =
            DynamicString(picojson::value(legacyInitArgs).serialize());
      }
    }
  }
}

/* LEGACY ONLY: older scenes stored a scene sensor's pose as separate flat "translation"/"rotation"
 * keys (captured by SceneSensorEntry::_legacyTranslation/_legacyRotation during reflection) plus a
 * now-vestigial "attachTo" (absorbed and dropped via IgnoreExtraneousFields). Fold those into
 * parentFromSensor when it was not explicitly provided, then clear the legacy fields so a re-save
 * emits only parentFromSensor. Remove together with the legacy fields on SceneSensorEntry. */
void ApplyLegacySensorTransforms(BotScenePrefab& params) {
  for (auto& sensor : params.sensors) {
    TransformRT legacyTransform;
    legacyTransform.SetTranslation(sensor._legacyTranslation);
    legacyTransform.SetRotation(sensor._legacyRotation);
    // Only fold a real legacy pose, and never override an explicitly-provided parentFromSensor.
    if (!(legacyTransform == TransformRT{}) && sensor.parentFromSensor == TransformRT{}) {
      sensor.parentFromSensor = legacyTransform;
    }
    sensor._legacyTranslation = {};
    sensor._legacyRotation = {};
  }
}

/* LEGACY ONLY: older scenes stored a bot's placement as separate flat "translation"/"rotation" keys
 * (captured by BotEntry::_legacyTranslation/_legacyRotation during reflection). Fold those into
 * parentFromBot when it was not explicitly provided, then clear the legacy fields so a re-save
 * emits only parentFromBot. Remove together with the legacy fields on BotEntry. */
void ApplyLegacyBotEntryTransforms(BotScenePrefab& params) {
  for (auto& bot : params.bots) {
    TransformRT legacyTransform;
    legacyTransform.SetTranslation(bot._legacyTranslation);
    legacyTransform.SetRotation(bot._legacyRotation);
    // Only fold a real legacy pose, and never override an explicitly-provided parentFromBot.
    if (!(legacyTransform == TransformRT{}) && bot.parentFromBot == TransformRT{}) {
      bot.parentFromBot = legacyTransform;
    }
    bot._legacyTranslation = {};
    bot._legacyRotation = {};
  }
}

/* The file a bot scene actually loads from: an archive's extracted target, else `path` itself. Root
 * paths must be derived from this, not from the archive's own location, or references inside the
 * archive resolve against whatever tree the archive happens to sit in. */
std::string ResolveBotSceneFile(std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string pathStr(path);
  if (!IsSceneArchivePath(path)) {
    return pathStr;
  }
  // A missing archive is reported as "not found" rather than falling through to an extraction
  // error, which would misleadingly blame the archive format.
  if (!std::filesystem::is_regular_file(pathStr)) {
    MOCHI_LOG_ERROR("Bot scene archive not found (or not a regular file): '%s'", pathStr.c_str());
    MOCHI_ERROR_SET(error, "Bot scene archive not found (or not a regular file)");
    return {};
  }
  auto const extractedDir = ExtractBotSceneArchiveToCache(path, error);
  MOCHI_ERROR_RETURN(error, {});
  auto const targetPath = GetExtractedBotSceneArchiveTarget(extractedDir, error);
  MOCHI_ERROR_RETURN(error, {});
  return std::string(targetPath.c_str(), targetPath.size());
}

/* prefab::AddToScene is not transactional: on failure it can leave behind the actors and
 * constraints it reports in `result`. Destroy those, constraints first since they reference the
 * actors. Contact-filter changes it may have applied are not reported and are not undone. */
void DestroyAddedToScene(Scene* scene, prefab::AddToSceneResult const& result) {
  // Take handles up front: destroying an actor can invalidate pointers into the result.
  DynamicArray<ConstraintHandle> constraints;
  for (auto* constraint : result.constraints) {
    constraints.push_back(constraint->GetHandle());
  }
  DynamicArray<ActorHandle> actors;
  for (auto* actor : result.actors) {
    actors.push_back(actor->GetHandle());
  }
  for (auto handle : constraints) {
    if (scene->GetConstraint(handle) != nullptr) {
      scene->DestroyConstraint(handle);
    }
  }
  for (auto handle : actors) {
    if (scene->GetActor(handle) != nullptr) {
      scene->DestroyActor(handle);
    }
  }
}

using ActorRenderModelMap = std::unordered_map<uint64_t, ActorRenderModel>;
using ActorSkinRenderModelMap = std::unordered_map<uint64_t, ActorSkinRenderModel>;

/* Pairs the actors prefab::AddToScene created from a loaded prefab with their render models, one
 * actor type at a time. prefab::AddToSceneResult::Filter lists a type's actors in the prefab's
 * order, nested prefabs depth-first before their parent's own actors, which is the order Collect
 * gathers each type's prefab entries in. Articulated actors get one model per link, in nested-link
 * order. A deformable actor's render model is drawn on its deforming visual mesh, so only its file
 * is used. A soft-skinned actor's skeleton and nested soft actors get theirs like an articulated
 * actor's.
 * Models are placed by prefab::GetRenderModelPlacement, the way Mochi bakes shapes. */
class PrefabRenderModelRecorder {
 public:
  PrefabRenderModelRecorder(
      std::string_view rootPath,
      prefab::AddToSceneResult const& result,
      ActorRenderModelMap& models,
      DynamicArray<ActorHandle>& recorded)
      : _rootPath(rootPath), _result(result), _models(models), _recorded(recorded) {}

  /* Pairing is by position within each type, so a type whose created actors and prefab entries
   * differ in number would hand models to the wrong actors. Rather than mis-pair, such a prefab
   * gets no render models. */
  void Record(prefab::ScenePrefab const& prefab) {
    Collect(prefab, 1_r);
    // Filter reports soft-skinned actors as articulated, in the order _articulated has them
    DynamicArray<Actor*> const articulated = _result.Filter(ActorType::Articulated);
    DynamicArray<Actor*> const rigid = _result.Filter(ActorType::Rigid);
    DynamicArray<Actor*> const soft = _result.Filter(ActorType::Soft);
    DynamicArray<Actor*> const rod = _result.Filter(ActorType::Rod);
    DynamicArray<Actor*> const shell = _result.Filter(ActorType::Shell);

    bool inStep = true;
    auto const checkCount = [&](char const* type, int numCreated, int numEntries) {
      if (numCreated != numEntries) {
        MOCHI_LOG_ERROR(
            "prefab::AddToScene created %d %s actors for the prefab's %d; dropping its render "
            "models.",
            numCreated,
            type,
            numEntries);
        inStep = false;
      }
    };
    checkCount("articulated", isize(articulated), isize(_articulated));
    checkCount("rigid", isize(rigid), isize(_rigid));
    checkCount("soft", isize(soft), isize(_soft));
    checkCount("rod", isize(rod), isize(_rod));
    checkCount("shell", isize(shell), isize(_shell));
    if (!inStep) {
      return;
    }

    for (int i = 0; i < isize(articulated); ++i) {
      Entry<prefab::ArticulatedActorPrefab> const& entry = _articulated[i];
      real const scale = entry.actor->scale * entry.prefabScale;
      Span<ActorHandle const> const links = articulated[i]->GetNestedLinkActors(ErrorAssert{});
      for (int j = 0; j < Min(isize(links), isize(entry.actor->links)); ++j) {
        auto const& link = entry.actor->links[j];
        if (!link.isRendered) {
          continue;
        }
        Add(links[j],
            *entry.prefab,
            link.renderModelFile,
            prefab::GetRenderModelPlacement(link, scale));
      }
      Span<ActorHandle const> const softs = articulated[i]->GetNestedSoftActors(ErrorAssert{});
      for (int j = 0; j < Min(isize(softs), isize(entry.nestedSoftActors)); ++j) {
        auto const& softPrefab = entry.nestedSoftActors[j];
        Add(softs[j],
            *entry.prefab,
            softPrefab.renderModelFile,
            prefab::GetRenderModelPlacement(softPrefab, scale));
      }
    }
    AddActors(rigid, _rigid);
    AddActors(soft, _soft);
    AddActors(rod, _rod);
    AddActors(shell, _shell);
  }

 private:
  /* A prefab actor entry, with the prefab that declares it and the scale of its enclosing nested
   * prefabs. */
  template <typename ActorPrefab>
  struct Entry {
    prefab::ScenePrefab const* prefab = nullptr;
    ActorPrefab const* actor = nullptr;
    real prefabScale = 1_r;
    // A soft-skinned actor's, with its skeleton as the actor
    Span<prefab::NestedSoftActorPrefab const> nestedSoftActors;
  };

  void Collect(prefab::ScenePrefab const& prefab, real prefabScale) {
    for (auto const& nested : prefab.prefabs) {
      if (nested.prefab) {
        Collect(*nested.prefab, prefabScale * nested.scale);
      }
    }
    Append(prefab, prefab.actors.articulated, prefabScale, _articulated);
    // Soft-skinned actors are created after the articulated ones
    for (auto const& skinned : prefab.actors.softSkinned) {
      _articulated.push_back(
          {.prefab = &prefab,
           .actor = &skinned.skeletonParams,
           .prefabScale = prefabScale,
           .nestedSoftActors = skinned.softParams});
    }
    Append(prefab, prefab.actors.rigid, prefabScale, _rigid);
    Append(prefab, prefab.actors.soft, prefabScale, _soft);
    Append(prefab, prefab.actors.rod, prefabScale, _rod);
    Append(prefab, prefab.actors.shell, prefabScale, _shell);
  }

  template <typename ActorPrefab>
  static void Append(
      prefab::ScenePrefab const& prefab,
      DynamicArray<ActorPrefab> const& actors,
      real prefabScale,
      DynamicArray<Entry<ActorPrefab>>& entries) {
    for (auto const& actor : actors) {
      entries.push_back({.prefab = &prefab, .actor = &actor, .prefabScale = prefabScale});
    }
  }

  /* Pairs each created actor with the render model of the entry at the same position. */
  template <typename ActorPrefab>
  void AddActors(
      DynamicArray<Actor*> const& created,
      DynamicArray<Entry<ActorPrefab>> const& entries) {
    for (int i = 0; i < isize(created); ++i) {
      Entry<ActorPrefab> const& entry = entries[i];
      Add(created[i]->GetHandle(),
          *entry.prefab,
          entry.actor->renderModelFile,
          prefab::GetRenderModelPlacement(*entry.actor, entry.prefabScale));
    }
  }

  void Add(
      ActorHandle actor,
      prefab::ScenePrefab const& prefab,
      DynamicString const& file,
      prefab::ModelPlacement const& placement) {
    if (file.empty()) {
      return;
    }
    std::string_view const prefabFile =
        prefab.sourceFilePath.has_value() ? std::string_view(*prefab.sourceFilePath) : "";
    ActorRenderModel& model = _models[actor.value];
    model.file = prefab::GetPrefabFullPath(file, _rootPath, prefabFile);
    model.actorFromModel = placement.transform;
    model.scale = placement.scale;
    _recorded.push_back(actor);
  }

  std::string_view _rootPath;
  prefab::AddToSceneResult const& _result;
  ActorRenderModelMap& _models;
  DynamicArray<ActorHandle>& _recorded;
  DynamicArray<Entry<prefab::ArticulatedActorPrefab>> _articulated;
  DynamicArray<Entry<prefab::RigidActorPrefab>> _rigid;
  DynamicArray<Entry<prefab::SoftActorPrefab>> _soft;
  DynamicArray<Entry<prefab::RodActorPrefab>> _rod;
  DynamicArray<Entry<prefab::ShellActorPrefab>> _shell;
};

/* A bot's link actors are in BotPrefab::links order (see BuildArticulatedActorParams). Link models
 * are placed by prefab::GetRenderModelPlacement at the bot's scale, as the links' shapes are. */
void RecordBotRenderModels(
    Bot const& bot,
    ActorRenderModelMap& models,
    ActorSkinRenderModelMap& skinModels) {
  Actor* const actor = bot.GetArticulatedActor();
  if (actor == nullptr) {
    return;
  }
  Span<ActorHandle const> const links = actor->GetNestedLinkActors(ErrorAssert{});
  auto const& botPrefab = bot.GetBotPrefab();
  auto const& prefabLinks = botPrefab.links;
  for (int i = 0; i < Min(isize(links), isize(prefabLinks)); ++i) {
    auto const& link = prefabLinks[i];
    if (link.renderModelFile.empty() || !link.isRendered) {
      continue;
    }
    prefab::ModelPlacement const placement = prefab::GetRenderModelPlacement(link, botPrefab.scale);
    models[links[i].value] = ActorRenderModel{
        .file = link.renderModelFile,
        .actorFromModel = placement.transform,
        .scale = placement.scale};
  }
  // Nested soft actors follow BotPrefab::nestedSoftActors
  auto const softs = actor->GetNestedSoftActors(ErrorAssert{});
  for (int i = 0; i < Min(isize(softs), isize(botPrefab.nestedSoftActors)); ++i) {
    auto const& soft = botPrefab.nestedSoftActors[i];
    if (!soft.renderModelFile.empty()) {
      models[softs[i].value] = ActorRenderModel{
          .file = soft.renderModelFile,
          .actorFromModel = TransformRT(soft.renderModelRotation, soft.renderModelTranslation),
          .scale = soft.renderModelScale * soft.scale};
    }
  }
  if (auto skinModel = MakeSkinRenderModel(bot)) {
    skinModels[actor->GetHandle().value] = std::move(*skinModel);
  }
}

void EraseBotRenderModels(
    Bot const& bot,
    ActorRenderModelMap& models,
    ActorSkinRenderModelMap& skinModels) {
  if (Actor* const actor = bot.GetArticulatedActor()) {
    for (ActorHandle const link : actor->GetNestedLinkActors(ErrorAssert{})) {
      models.erase(link.value);
    }
    for (ActorHandle const soft : actor->GetNestedSoftActors(ErrorAssert{})) {
      models.erase(soft.value);
    }
    skinModels.erase(actor->GetHandle().value);
  }
}

} // namespace

/* Placed as Studio places it: through the rest pose of the link skin bone 0 binds to. Rest poses
 * are the actor's own link frames at zero pose, so they include joint-to-link offsets and the bot's
 * scale; the model's offset and scale carry the bot's scale too. An error is logged if the actor's
 * links do not match the bot's. */
std::optional<ActorSkinRenderModel> superdex::robotics::MakeSkinRenderModel(Bot const& bot) {
  Actor const* const actorPtr = bot.GetArticulatedActor();
  BotPrefab const& botPrefab = bot.GetBotPrefab();
  if (actorPtr == nullptr || !botPrefab.skin.has_value() ||
      botPrefab.skin->renderModelFile.empty()) {
    return std::nullopt;
  }
  Actor const& actor = *actorPtr;
  Span<ActorHandle const> const links = actor.GetNestedLinkActors(ErrorAssert{});
  if (isize(links) != isize(botPrefab.links)) {
    return std::nullopt;
  }
  auto const& skin = *botPrefab.skin;
  Error error;
  ArticulatedShapeInfo const info = actor.GetArticulatedShapeInfo(error);
  if (error.IsOK() && isize(info.rootFromLinksAtRest) != isize(links)) {
    MOCHI_ERROR_SET(error, "the articulated actor's links do not match the bot's");
  }
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR(
        "Cannot map the skin of bot '%s' onto its links (%s); drawing the links instead of the "
        "skin.",
        botPrefab.name.c_str(),
        error.ToString().c_str());
    return std::nullopt;
  }
  DynamicArray<DynamicString> linkNames;
  for (auto const& link : botPrefab.links) {
    linkNames.push_back(link.name);
  }
  DynamicArray<int> const boneLinks =
      ComputeSkinBoneLinkIndices(botPrefab, MakeConstSpan(linkNames));
  if (boneLinks.empty()) {
    return std::nullopt;
  }

  real const scale = botPrefab.scale;
  ActorSkinRenderModel model;
  model.file = skin.renderModelFile;
  int const rootLink = boneLinks[0] != kIndexNone ? boneLinks[0] : 0;
  model.rootFromModel = info.rootFromLinksAtRest[rootLink] *
      TransformRT(skin.renderModelRotation, skin.renderModelTranslation * scale);
  model.scale = skin.renderModelScale * scale;
  for (int const linkIndex : boneLinks) {
    bool const valid = linkIndex != kIndexNone;
    model.boneLinks.push_back(valid ? links[linkIndex] : ActorHandle{});
    model.rootFromBoneRest.push_back(
        valid ? info.rootFromLinksAtRest[linkIndex] : TransformRT::Identity());
  }
  for (int i = 0; i < isize(links); ++i) {
    if (!botPrefab.links[i].isRendered) {
      model.hiddenLinks.push_back(links[i]);
    }
  }
  return model;
}

// ---------------------------------------------------------------------------
// Unified scene override hook & ComposeBotScenePrefab (with base inheritance)
// ---------------------------------------------------------------------------

namespace {

struct SceneAbstractState {
  std::set<std::string> declared;
  std::set<std::string> unresolved;
  std::map<std::string, std::set<std::string>> pendingAggregateLeaves;
  std::set<std::string> goldenDeviations;
};

void AddSceneAbstractPatterns(
    BotScenePrefab const& scene,
    Span<DynamicString const> patterns,
    std::string_view filePath,
    SceneAbstractState& abstractState,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (patterns.empty()) {
    return;
  }
  std::string problem;
  DynamicArray<std::string> const resolved =
      ResolveAbstractPatterns(&scene, SReflect::GetTypeInfo<BotScenePrefab>(), patterns, problem);
  if (!problem.empty()) {
    MOCHI_LOG_ERROR(
        "BotScenePrefab '%.*s': invalid abstract pattern: %s",
        static_cast<int>(filePath.size()),
        filePath.data(),
        problem.c_str());
    MOCHI_ERROR_SET(error, "BotScenePrefab: invalid abstract path pattern");
    return;
  }
  for (std::string const& p : resolved) {
    abstractState.declared.insert(p);
    abstractState.unresolved.insert(p);
    abstractState.pendingAggregateLeaves.erase(p);
  }
}

void MarkSceneAppliedPaths(
    BotScenePrefab const& scene,
    Span<DynamicString const> appliedPaths,
    SceneAbstractState& abstractState,
    bool recordDeviations) {
  for (DynamicString const& raw : appliedPaths) {
    std::string_view const written(raw.c_str(), raw.size());
    if (recordDeviations) {
      bool const underDeclared = std::ranges::any_of(
          abstractState.declared,
          [&](std::string const& decl) { return IsPathAtOrUnder(written, decl); });
      if (!underDeclared) {
        abstractState.goldenDeviations.insert(std::string(written));
      }
    }
  }
  superdex::robotics::details::UpdateAbstractCoverage(
      &scene,
      SReflect::GetTypeInfo<BotScenePrefab>(),
      appliedPaths,
      abstractState.unresolved,
      abstractState.pendingAggregateLeaves);
}

void ApplySceneBlockOverrides(
    BotScenePrefab& scene,
    Span<BotOverrideEntry const> entries,
    std::string_view declaringFile,
    bool isTopLevel,
    bool recordDeviations,
    SceneAbstractState& abstractState,
    BotSceneComposeResults* results,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  // Capture bot paths before overrides so successful replace/with entries also satisfy any
  // `bots/<name>/path` abstract requirement.
  std::unordered_map<std::string, std::string> botPathsBefore;
  for (BotEntry const& b : scene.bots) {
    botPathsBefore.emplace(std::string(b.name), std::string(b.path));
  }
  ComposeBotResults ovResults;
  ovResults.reportOverrides = results != nullptr && results->reportOverrides;
  ApplyOverrides(
      scene, entries, declaringFile, &ovResults, error, MakeBotSceneOverrideOptions(declaringFile));
  if (results != nullptr) {
    for (BotComposeIssue& issue : ovResults.issues) {
      results->issues.push_back(std::move(issue));
    }
    if (isTopLevel) {
      results->overrideEntries = std::move(ovResults.overrideEntries);
    }
  } else {
    for (BotComposeIssue const& issue : ovResults.issues) {
      superdex::robotics::details::ReportIssue(issue, nullptr);
    }
  }
  MOCHI_ERROR_RETURN(error);
  superdex::robotics::details::ResolveSceneBotEntryOverrideValueFilePaths(
      scene, MakeConstSpan(ovResults.appliedPaths), declaringFile, error);
  MOCHI_ERROR_RETURN(error);
  MarkSceneAppliedPaths(scene, ovResults.appliedPaths, abstractState, recordDeviations);
  for (BotEntry const& b : scene.bots) {
    auto const it = botPathsBefore.find(std::string(b.name));
    if (it != botPathsBefore.end() && it->second != std::string(b.path)) {
      DynamicString const replacedPath("bots/" + std::string(b.name) + "/path");
      MarkSceneAppliedPaths(
          scene, MakeSingletonConstSpan(replacedPath), abstractState, /*recordDeviations=*/false);
    }
  }
  ApplyLegacySensorTransforms(scene);
  ApplyLegacyBotEntryTransforms(scene);
}

BotScenePrefab LoadBotScenePrefabRecursive(
    std::string_view requestedPath,
    std::vector<std::string>& activeFiles,
    SceneAbstractState& abstractState,
    BotSceneComposeResults* results,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  // Error descriptions must be string literals (Error stores a non-owning char const*), so the
  // offending path is surfaced via MOCHI_LOG_ERROR.
  std::string const pathStr = RemapBotFilePath(requestedPath, error);
  MOCHI_ERROR_RETURN(error, {});
  std::string_view const path(pathStr);

  // Transparent archive support: load from the extracted copy.
  if (IsSceneArchivePath(path)) {
    auto const targetPath = ResolveBotSceneFile(path, error);
    MOCHI_ERROR_RETURN(error, {});
    return LoadBotScenePrefabRecursive(targetPath, activeFiles, abstractState, results, error);
  }

  if (!IsBotScenePath(path)) {
    MOCHI_LOG_ERROR(
        "Unsupported bot-scene file '%s': expected a '.superdex_scene' or "
        "'.superdex_scene_archive' file",
        pathStr.c_str());
    MOCHI_ERROR_SET(
        error,
        "Unsupported bot-scene file format; expected .superdex_scene or "
        ".superdex_scene_archive");
    return {};
  }

  if (!std::filesystem::is_regular_file(pathStr)) {
    MOCHI_LOG_ERROR("Bot scene file not found (or not a regular file): '%s'", pathStr.c_str());
    MOCHI_ERROR_SET(error, "Bot scene file not found (or not a regular file)");
    return {};
  }

  std::string const canonicalKey = CanonicalBotFileKey(pathStr);
  if (Contains(activeFiles, canonicalKey)) {
    MOCHI_LOG_ERROR("BotScenePrefab: inheritance cycle detected at '%s'", pathStr.c_str());
    MOCHI_ERROR_SET(error, "BotScenePrefab: scene inheritance cycle detected");
    return {};
  }
  if (isize(activeFiles) >= kMaxBotSceneNesting) {
    MOCHI_LOG_ERROR("BotScenePrefab: scene inheritance nests deeper than %d", kMaxBotSceneNesting);
    MOCHI_ERROR_SET(error, "BotScenePrefab: scene inheritance nests too deeply");
    return {};
  }
  activeFiles.push_back(canonicalKey);
  bool const isTopLevel = activeFiles.size() == 1;
  MOCHI_DEFER(activeFiles.pop_back());

  // Parse the scene JSON once; the same tree drives both struct deserialization and legacy
  // initArgs extraction below, avoiding reading and parsing the file twice.
  picojson::value const rawRoot = ParseJsonFromFile(pathStr, error);
  MOCHI_ERROR_RETURN(error, {});

  // Deserialize with strict DeserializeFlags::Default (warn on extraneous keys). ControllerEntry
  // carries IgnoreExtraneousFields so legacy scenes (interleaved flat controller keys) still load
  // cleanly while typos elsewhere in the scene are still flagged.
  BotScenePrefab params;
  SReflect::IssueList issues;
  bool const parsedOk =
      SReflect::FromJsonValue(params, rawRoot, SReflect::DeserializeFlags::Default, &issues);
  if (!issues.empty()) {
    LogDeserializationWarnings(
        Format("Issues detected while loading a bot scene from JSON file '%s':", pathStr.c_str()),
        issues);
  }
  if (!parsedOk) {
    // Reject hard type/value deserialization errors (e.g. `"abstract": 42`) while keeping
    // extraneous/unknown-field notices as warnings for legacy compatibility (matches loader.cpp).
    BotScenePrefab strictParams;
    SReflect::IssueList hardIssues;
    if (!SReflect::FromJsonValue(
            strictParams, rawRoot, SReflect::DeserializeFlags::None, &hardIssues)) {
      MOCHI_LOG_ERROR("Failed to parse BotScenePrefab JSON file '%s'", pathStr.c_str());
      MOCHI_ERROR_SET(error, "Failed to parse BotScenePrefab JSON file");
      return {};
    }
  }

  // Stamp declaring file on this layer's authored verification entries.
  for (VerificationEntry& v : params.verification) {
    v._sourceFile = DynamicString(pathStr);
  }

  // Inherited scene: compose parent first, merge metadata + abstract flag, then apply overrides.
  if (!params.base.empty()) {
    // Validate authored top-level keys against the allowed child-header set so newly added body
    // fields (such as prefabCandidateSets) cannot slip past an incomplete non-empty check.
    bool hasDisallowedKey = false;
    if (rawRoot.is<picojson::object>()) {
      for (auto const& [k, _] : rawRoot.get<picojson::object>()) {
        if (k != "base" && k != "metadata" && k != "abstract" && k != "overrides" &&
            k != "verification") {
          hasDisallowedKey = true;
          break;
        }
      }
    }
    if (hasDisallowedKey) {
      MOCHI_LOG_ERROR(
          "BotScenePrefab '%s': a scene with 'base' may only set metadata, abstract, overrides, "
          "and verification (use overrides to edit bots, sensors, slots, or scene)",
          pathStr.c_str());
      MOCHI_ERROR_SET(
          error,
          "BotScenePrefab: a scene with base may only set metadata, abstract, overrides, and "
          "verification");
      return {};
    }
    std::string const basePath =
        ResolveBotPath(std::string_view(params.base), path, kBotPathMaxParentDepth, error)
            .generic_string();
    MOCHI_ERROR_RETURN(error, {});
    BotScenePrefab composed =
        LoadBotScenePrefabRecursive(basePath, activeFiles, abstractState, results, error);
    MOCHI_ERROR_RETURN(error, {});

    if (!params.metadata.name.empty()) {
      composed.metadata.name = params.metadata.name;
    }
    if (!params.metadata.description.empty()) {
      composed.metadata.description = params.metadata.description;
    }
    if (!params.metadata.version.empty()) {
      composed.metadata.version = params.metadata.version;
    }
    if (!params.metadata.author.empty()) {
      composed.metadata.author = params.metadata.author;
    }
    if (!params.overrides.empty()) {
      bool const recordDeviations = !abstractState.declared.empty();
      ApplySceneBlockOverrides(
          composed,
          params.overrides,
          path,
          isTopLevel,
          recordDeviations,
          abstractState,
          results,
          error);
      MOCHI_ERROR_RETURN(error, {});
    }
    for (VerificationEntry v : params.verification) {
      if (v._sourceFile.empty()) {
        v._sourceFile = DynamicString(pathStr);
      }
      composed.verification.push_back(std::move(v));
    }
    if (!params.abstract.empty()) {
      AddSceneAbstractPatterns(composed, params.abstract, path, abstractState, error);
      MOCHI_ERROR_RETURN(error, {});
    }
    composed.base.clear();
    composed.overrides.clear();
    composed.abstract.clear();
    ValidateBotScenePrefab(composed, error);
    MOCHI_ERROR_RETURN(error, {});
    return composed;
  }

  ValidateBotScenePrefab(params, error);
  MOCHI_ERROR_RETURN(error, {});

  ResolvePaths(params, path, error);
  MOCHI_ERROR_RETURN(error, {});

  ApplyLegacyControllerInitArgs(params, rawRoot);
  ApplyLegacySensorTransforms(params);
  ApplyLegacyBotEntryTransforms(params);

  if (!params.overrides.empty()) {
    bool const recordDeviations = !abstractState.declared.empty();
    ApplySceneBlockOverrides(
        params,
        params.overrides,
        path,
        isTopLevel,
        recordDeviations,
        abstractState,
        results,
        error);
    MOCHI_ERROR_RETURN(error, {});
    params.overrides.clear();
    ValidateBotScenePrefab(params, error);
    MOCHI_ERROR_RETURN(error, {});
  }
  if (!params.abstract.empty()) {
    AddSceneAbstractPatterns(params, params.abstract, path, abstractState, error);
    MOCHI_ERROR_RETURN(error, {});
  }
  for (VerificationEntry& v : params.verification) {
    if (v._sourceFile.empty()) {
      v._sourceFile = DynamicString(pathStr);
    }
  }
  params.abstract.clear();
  return params;
}

} // namespace

void superdex::robotics::details::ResolveSceneBotEntryOverrideValueFilePaths(
    BotScenePrefab& scene,
    Span<DynamicString const> appliedPaths,
    std::string_view declaringFile,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (declaringFile.empty()) {
    return;
  }
  std::filesystem::path const declaringPath{std::string(declaringFile)};
  for (BotEntry& bot : scene.bots) {
    std::string const botPath = "bots/" + std::string(bot.name);
    std::string const ovPrefix = botPath + "/overrides";
    bool resolveAllOverrides = false;
    std::set<size_t> indicesToResolve;
    for (DynamicString const& applied : appliedPaths) {
      std::string_view const p(applied);
      if (p == "bots" || p == botPath || p == ovPrefix) {
        resolveAllOverrides = true;
        break;
      }
      if (p.starts_with(ovPrefix + "/")) {
        std::string_view const rest = p.substr(ovPrefix.size() + 1);
        size_t const slash = rest.find('/');
        std::string_view const idxStr =
            slash == std::string_view::npos ? rest : rest.substr(0, slash);
        std::string_view const subField =
            slash == std::string_view::npos ? std::string_view{} : rest.substr(slash + 1);
        // Only resolve when this block wrote the whole override entry or its `value` subfield;
        // toggling `enabled`/`note`/`was` on an inherited entry must not re-resolve its already-
        // absolute file path.
        if (!subField.empty() && subField != "value" && !subField.starts_with("value/")) {
          continue;
        }
        size_t idx = 0;
        bool ok = !idxStr.empty();
        for (char const c : idxStr) {
          if (c < '0' || c > '9') {
            ok = false;
            break;
          }
          idx = idx * 10 + static_cast<size_t>(c - '0');
        }
        if (ok && idx < static_cast<size_t>(isize(bot.overrides))) {
          indicesToResolve.insert(idx);
        } else {
          resolveAllOverrides = true;
          break;
        }
      }
    }
    if (resolveAllOverrides) {
      for (BotOverrideEntry& ov : bot.overrides) {
        ResolveBotEntryOverrideValueFilePaths(ov, declaringPath, error);
        MOCHI_ERROR_RETURN(error);
      }
    } else {
      for (size_t const idx : indicesToResolve) {
        ResolveBotEntryOverrideValueFilePaths(
            bot.overrides[static_cast<int>(idx)], declaringPath, error);
        MOCHI_ERROR_RETURN(error);
      }
    }
  }
}

OverrideOptions superdex::robotics::MakeBotSceneOverrideOptions(std::string_view declaringFile) {
  std::string const fileCopy(declaringFile);
  OverrideOptions options;
  options.applyReplace =
      [fileCopy](void* root, BotOverrideEntry const& entry, std::string& problem) -> int {
    auto& scene = *static_cast<BotScenePrefab*>(root);
    Error resolveErr;
    std::string const replacePath = fileCopy.empty()
        ? std::string(entry.replace)
        : ResolveBotPath(
              std::string_view(entry.replace), fileCopy, kBotPathMaxParentDepth, resolveErr)
              .generic_string();
    if (!resolveErr.IsOK()) {
      problem = std::string("failed to resolve replace path '") + std::string(entry.replace) +
          "': " + resolveErr.GetDescription();
      return 0;
    }
    std::string const withPath = fileCopy.empty()
        ? std::string(entry.with)
        : ResolveBotPath(std::string_view(entry.with), fileCopy, kBotPathMaxParentDepth, resolveErr)
              .generic_string();
    if (!resolveErr.IsOK()) {
      problem = std::string("failed to resolve replace 'with' path '") + std::string(entry.with) +
          "': " + resolveErr.GetDescription();
      return 0;
    }
    if (!fileCopy.empty()) {
      if (!std::filesystem::is_regular_file(replacePath)) {
        problem = "replace target '" + replacePath + "' not found";
        return 0;
      }
      if (!std::filesystem::is_regular_file(withPath)) {
        problem = "replace 'with' file '" + withPath + "' not found";
        return 0;
      }
    }
    if (std::filesystem::is_regular_file(replacePath) &&
        std::filesystem::is_regular_file(withPath)) {
      FileBotLoader const botLoader;
      std::string reason;
      if (!IsBotDescendantOf(botLoader, withPath, replacePath, reason)) {
        problem = "'" + withPath + "' is not a descendant of '" + replacePath + "': " + reason;
        return 0;
      }
    }
    std::string const replaceKey = CanonicalBotFileKey(replacePath);
    int matched = 0;
    for (BotEntry& bot : scene.bots) {
      if (!entry.scope.empty() && bot.name != entry.scope) {
        continue;
      }
      if (CanonicalBotFileKey(std::string_view(bot.path)) == replaceKey) {
        bot.path = DynamicString(withPath);
        ++matched;
      }
    }
    if (matched == 0) {
      problem = "replace '" + replacePath + "' (scope '" + std::string(entry.scope) +
          "') matched no bot in scene";
    }
    return matched;
  };
  return options;
}

void superdex::robotics::CheckSpawnable(
    BotSceneComposeResults const& results,
    std::string& detail,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (results.IsSpawnable()) {
    detail.clear();
    return;
  }
  std::string msg = "Scene cannot be spawned: unsatisfied abstract paths=[";
  for (int i = 0; i < isize(results.unresolvedAbstractPaths); ++i) {
    if (i > 0) {
      msg += ", ";
    }
    msg += std::string(results.unresolvedAbstractPaths[i]);
  }
  msg += "]";
  detail = std::move(msg);
  MOCHI_ERROR_SET(error, "Cannot spawn an abstract scene");
}

void superdex::robotics::CheckSpawnable(BotSceneComposeResults const& results, Error& error) {
  std::string detail;
  CheckSpawnable(results, detail, error);
}

BotScenePrefab superdex::robotics::ComposeBotScenePrefab(
    std::string_view requestedPath,
    BotSceneComposeResults* results,
    Error& error) {
  if (results != nullptr) {
    bool const reportOverrides = results->reportOverrides;
    *results = {};
    results->reportOverrides = reportOverrides;
  }
  std::vector<std::string> activeFiles;
  SceneAbstractState abstractState;
  BotScenePrefab composed =
      LoadBotScenePrefabRecursive(requestedPath, activeFiles, abstractState, results, error);
  MOCHI_ERROR_RETURN(error, {});
  if (results != nullptr) {
    results->declaredAbstractPaths.clear();
    for (std::string const& p : abstractState.declared) {
      results->declaredAbstractPaths.push_back(DynamicString(p));
    }
    results->unresolvedAbstractPaths.clear();
    for (std::string const& p : abstractState.unresolved) {
      results->unresolvedAbstractPaths.push_back(DynamicString(p));
    }
    results->pendingAbstractLeaves = abstractState.pendingAggregateLeaves;
    results->goldenDeviations.clear();
    for (std::string const& p : abstractState.goldenDeviations) {
      results->goldenDeviations.push_back(DynamicString(p));
    }
  }
  // Incompleteness lives in BotSceneComposeResults (and the non-reflected producer stamp), never in
  // the serialized BotScenePrefab::abstract list.
  composed._hasUnresolvedAbstractPaths = !abstractState.unresolved.empty();
  composed.abstract.clear();
  return composed;
}

BotScenePrefab superdex::robotics::LoadBotScenePrefabFromFile(
    std::string_view requestedPath,
    Error& error) {
  return ComposeBotScenePrefab(requestedPath, nullptr, error);
}

// ---------------------------------------------------------------------------
// BotScene implementation
// ---------------------------------------------------------------------------

namespace {

/* @brief Where an actor is now, in the frame @ref Actor::GetRootTransform reports.
 *
 * On an articulated actor @ref Actor::GetRootTransform is where it was placed, not where it is, so
 * this carries the root frame along with link 0 instead. Link 0's rest transform in the root frame
 * need not be the identity. */
TransformRT WorldFromActor(Actor const& actor) {
  if (actor.GetType() != ActorType::Articulated) {
    return actor.GetRootTransform();
  }
  Error error;
  ArticulatedShapeInfo const info = actor.GetArticulatedShapeInfo(error);
  DynamicArray<TransformRT> worldFromLinks;
  if (error.IsOK()) {
    worldFromLinks.resize(isize(info.rootFromLinksAtRest));
    actor.GetArticulatedLinkTransforms(MakeSpan(worldFromLinks), error);
  }
  if (!error.IsOK() || worldFromLinks.empty()) {
    MOCHI_LOG_ERROR(
        "Cannot read the links of articulated actor '%s' (%s); using its placement.",
        actor.GetName(),
        error.ToString().c_str());
    return actor.GetRootTransform();
  }
  return worldFromLinks[0] * Invert(info.rootFromLinksAtRest[0]);
}

/* @brief A rod's node positions in the world frame and its element strains, into @p pose (see
 * TaskObjectPose). */
void ReadRodShape(Actor const& actor, TransformRT const& worldFromActor, TaskObjectPose& pose) {
  MeshDataView const mesh = actor.GetMesh();
  if (mesh.nodesPerElement != 2) {
    return;
  }
  Span<Real3 const> const restNodes = Unflatten<Real3 const>(mesh.coordinates);
  int const numElements = isize(mesh.connectivity) / 2;
  DynamicArray<real> displacements(3 * restNodes.size());
  DynamicArray<real> elementFrameAxes(3 * numElements);
  mochi::Error error;
  actor.GetRodPose(MakeSpan(displacements), MakeSpan(elementFrameAxes), error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR(
        "Cannot read the pose of rod actor '%s': %s", actor.GetName(), error.ToString().c_str());
    return;
  }
  pose.rodClosedLoop = IsPolylineClosedLoop(mesh);
  Span<Real3 const> const nodeDisplacements = Unflatten<Real3 const>(MakeConstSpan(displacements));
  DynamicArray<Real3> localNodes(restNodes.size());
  pose.rodNodes.reserve(restNodes.size());
  for (int i = 0; i < isize(restNodes); ++i) {
    localNodes[i] = restNodes[i] + nodeDisplacements[i];
    pose.rodNodes.push_back(worldFromActor.TransformPoint(localNodes[i]));
  }
  pose.rodElementStrains.reserve(numElements);
  for (int e = 0; e < numElements; ++e) {
    int const a = mesh.connectivity[2 * e];
    int const b = mesh.connectivity[2 * e + 1];
    real const restLength = Norm(restNodes[b] - restNodes[a]);
    pose.rodElementStrains.push_back(
        restLength > 0.0_r ? Norm(localNodes[b] - localNodes[a]) / restLength - 1.0_r : 0.0_r);
  }
}

std::optional<TaskObjectPose> PoseOf(Actor const* actor) {
  if (actor == nullptr) {
    return std::nullopt;
  }
  TransformRT const worldFromActor = WorldFromActor(*actor);
  TaskObjectPose pose;
  pose.position = worldFromActor.GetTranslation();
  pose.rotation = worldFromActor.GetRotation();
  mochi::Error boundsError;
  Aabb const localBounds = actor->GetAabbLocal(boundsError);
  if (boundsError.IsOK()) {
    pose.localBounds = localBounds;
  }
  if (actor->GetType() == ActorType::Rod) {
    pose.isRod = true;
    ReadRodShape(*actor, worldFromActor, pose);
  }
  return pose;
}

/* @brief Split a task-object reference into its spawn and optional sub-actor parts. */
std::pair<std::string_view, std::string_view> SplitTaskObjectRef(std::string_view ref) {
  auto const dot = ref.find('.');
  if (dot == std::string_view::npos) {
    return {ref, {}};
  }
  return {ref.substr(0, dot), ref.substr(dot + 1)};
}

/* @brief Resolve by actor name alone, for spawns that are not in the prefab-instance registry.
 *
 * A bare spawn falls back to the first `<spawn>/...` actor in scene order, which is creation order
 * and so the same root prefab::AddToScene returned first. */
Actor const* FindActorByName(Scene const& scene, std::string_view spawn, std::string_view sub) {
  std::string const exact =
      sub.empty() ? std::string(spawn) : std::string(spawn) + "/" + std::string(sub);
  std::string const prefix = std::string(spawn) + "/";
  Actor const* exactMatch = nullptr;
  Actor const* firstPrefixed = nullptr;
  scene.ForEachActor([&](Actor const* actor) {
    if (exactMatch != nullptr || actor == nullptr) {
      return;
    }
    std::string_view const name = actor->GetName();
    if (name == exact) {
      exactMatch = actor;
    } else if (sub.empty() && firstPrefixed == nullptr && name.starts_with(prefix)) {
      firstPrefixed = actor;
    }
  });
  return exactMatch != nullptr ? exactMatch : firstPrefixed;
}

void DestroySceneSensors(BotScene::Impl& impl);

} // namespace

struct BotScene::Impl {
  Impl() = default;
  Impl(Impl const&) = delete;
  Impl& operator=(Impl const&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  /* Invoked (via the RegisterOnDestroy callback) when the owning RoboticsContext is destroyed
   * first. Drop our back-reference so ~Impl does not touch the freed context or the
   * bots/controllers it releases. Release the mochi Scene now too: the physics Context may be
   * destroyed right after (superdex.physics.shutdown), before this BotScene. */
  void OnRoboticsContextDestroyed() {
    CancelTerminationCallback();
    CancelSensorStepCallback();
    sensorGraph.Clear();
    sceneSensors.clear();
    ReleaseScene();
    botsCtx = nullptr;
  }

  BotScenePrefab params;
  /* Changes a selected bot's prefab once, before declaring or constructing its sensors. */
  BotPrefabEdit editBot;
  std::string scenePath;
  struct PreparedBot {
    DynamicString path;
    BotPrefab prefab;
  };
  std::unordered_map<std::string, PreparedBot> preparedBots;
  std::optional<DynamicArray<DynamicString>> selectedBots;
  Context* context = nullptr;
  RoboticsContext* botsCtx = nullptr;
  /* Token for our RoboticsContext teardown callback (see RegisterOnDestroy); cancelled in ~Impl
   * when this BotScene is destroyed before its context. */
  RoboticsContextCallbackHandle onDestroyHandle;
  /* Owning scene held as a stale-safe handle (resolved via @ref ResolveScene) rather than a raw
   * Scene*, so a BotScene that outlives its mochi Scene never dereferences a dangling pointer. */
  SceneHandle sceneHandle;
  bool ownsScene = true;

  /* Resolve the owning scene from its handle. Returns nullptr once the scene has been destroyed. */
  [[nodiscard]] Scene* ResolveScene() const {
    return context != nullptr ? context->GetScene(sceneHandle) : nullptr;
  }

  /* Base-scene actor handles (from the base ScenePrefab), in prefab::AddToScene order. */
  DynamicArray<ActorHandle> baseSceneActors;

  /* Render models of the actors and links this BotScene created, keyed by actor handle. Entries are
   * erased with their actors, since handles are recycled. */
  ActorRenderModelMap renderModels;

  /* Skin render models of the bots this BotScene created, keyed by articulated actor handle. Erased
   * with their bots. */
  ActorSkinRenderModelMap skinRenderModels;

  /* Bots keyed by their declared name. */
  std::unordered_map<std::string, Bot*> bots;

  /* Spawnable prefabs instantiated as articulated bots (via GetOrLoadSpawnableBot),
   * keyed by spawnable name. Owned here; destroyed in ~Impl. */
  std::unordered_map<std::string, Bot*> spawnableBots;

  /* Spawnable prefab absolute paths keyed by declared name. */
  std::unordered_map<std::string, std::string> spawnablePrefabPaths;

  struct PrefabInstance {
    std::string instanceName;
    DynamicArray<ActorHandle> actors;
    /* Actors and links of this instance that have an entry in renderModels. */
    DynamicArray<ActorHandle> renderModelActors;
    /* Set when the spawnable is a bot file: the instance is this bot, and actors holds its
     * articulated actor. Owned by botsCtx; destroyed with the instance. */
    Bot* bot = nullptr;
    /* When true, omitted from GetPrefabInstanceNames (parked pooled candidate). */
    bool hidden = false;
  };

  /* Every live spawnable-prefab instance, in creation order so GetPrefabInstanceNames is
   * deterministic. Instance counts are small, so lookup is linear. */
  std::vector<PrefabInstance> prefabInstances;

  /* Logical spawn name -> active target instance name (for pooled PerEpisode PrefabSelection). */
  std::unordered_map<std::string, std::string> prefabInstanceAliases;

  [[nodiscard]] std::string_view ResolveInstanceAlias(std::string_view name) const {
    auto const it = prefabInstanceAliases.find(std::string(name));
    return it != prefabInstanceAliases.end() ? std::string_view(it->second) : name;
  }

  [[nodiscard]] PrefabInstance* FindInstance(std::string_view instanceName) {
    std::string_view const resolved = ResolveInstanceAlias(instanceName);
    for (auto& instance : prefabInstances) {
      if (instance.instanceName == resolved) {
        return &instance;
      }
    }
    return nullptr;
  }

  [[nodiscard]] PrefabInstance const* FindInstance(std::string_view instanceName) const {
    std::string_view const resolved = ResolveInstanceAlias(instanceName);
    for (auto const& instance : prefabInstances) {
      if (instance.instanceName == resolved) {
        return &instance;
      }
    }
    return nullptr;
  }

  void DestroyInstanceActors(PrefabInstance const& instance) {
    if (instance.bot != nullptr) {
      /* Without botsCtx the RoboticsContext was destroyed first and already released the bot. */
      if (botsCtx != nullptr) {
        EraseBotRenderModels(*instance.bot, renderModels, skinRenderModels);
        DestroyBot(ResolveScene(), instance.bot);
      }
      return;
    }
    for (auto handle : instance.renderModelActors) {
      renderModels.erase(handle.value);
    }
    /* If the scene has already been destroyed, its actors went with it. */
    if (Scene* const scene = ResolveScene()) {
      for (auto handle : instance.actors) {
        scene->DestroyActor(handle);
      }
    }
  }

  /* Controller handles keyed by "botName/controllerName".
   * Lifetime is managed by the RoboticsContext — handles are destroyed in ~Impl. */
  std::unordered_map<std::string, ControllerHandle> controllers;

  /* Instantiated scene sensors keyed by their declaration name. They have no link actor and are
   * posed relative to the scene root. RemoveBot destroys detached dependants; ~Impl releases the
   * remainder. Declarations awaiting inputs live only in params.sensors. */
  std::unordered_map<std::string, SensorHandle> sceneSensors;

  /* True for simulation-entry LoadBotScene overloads (guards both immediate and deferred
   * PrepareBots/InitializeBot/spawnable activation); false only for 4-arg preview LoadBotScene. */
  bool enforceBotSpawnability = true;

  /* The termination criteria being decided, written by any thread and evaluated on the stepping
   * thread; see StartTermination. */
  struct Termination {
    std::optional<TerminationMonitor> monitor;
    double timeS = 0.0;
    TerminationOutcome outcome;
    /* Resolved actors by reference, each re-checked by name on use: a respawned or recycled
     * handle that no longer names the same actor is resolved again rather than trusted. */
    std::unordered_map<std::string, std::pair<ActorHandle, std::string>> resolved;
    /* The seed of an episode StartTermination began, until the stepping thread hands it to the
     * controllers. */
    std::optional<uint64_t> pendingEpisodeSeed;
  };
  mochi::Guarded<Termination> termination;
  CallbackHandle terminationCallback;

  [[nodiscard]] Actor const* ResolveTaskObjectActor(std::string_view ref) const {
    Scene const* const scene = ResolveScene();
    if (scene == nullptr) {
      return nullptr;
    }
    // An object already in the scene is never one of the task's registered spawns.
    if (ref.starts_with(kExternalTaskObjectPrefix)) {
      auto const [object, sub] = SplitTaskObjectRef(ref.substr(kExternalTaskObjectPrefix.size()));
      return FindActorByName(*scene, object, sub);
    }
    auto const [spawn, sub] = SplitTaskObjectRef(ref);
    // A registered prefab instance already knows its actors and its root.
    if (PrefabInstance const* const instance = FindInstance(spawn)) {
      if (instance->actors.empty()) {
        return nullptr;
      }
      if (sub.empty()) {
        return scene->GetActor(instance->actors[0]);
      }
      std::string const wanted = instance->instanceName + "/" + std::string(sub);
      for (auto const& handle : instance->actors) {
        Actor const* const actor = scene->GetActor(handle);
        if (actor != nullptr && std::string_view(actor->GetName()) == wanted) {
          return actor;
        }
      }
      // The links of an articulated actor are not instance actors themselves, but carry the
      // instance prefix; a free-root articulated object's moving body is only addressable this way.
      return FindActorByName(*scene, instance->instanceName, sub);
    }
    return FindActorByName(*scene, spawn, sub);
  }

  [[nodiscard]] Actor const*
  ResolveTerminationActor(Termination& state, Scene const& scene, std::string_view ref) {
    std::string key(ref);
    auto const it = state.resolved.find(key);
    if (it != state.resolved.end()) {
      Actor const* const actor = scene.GetActor(it->second.first);
      if (actor != nullptr && std::string_view(actor->GetName()) == it->second.second) {
        return actor;
      }
    }
    Actor const* const actor = ResolveTaskObjectActor(ref);
    if (actor != nullptr) {
      state.resolved[std::move(key)] = {actor->GetHandle(), std::string(actor->GetName())};
    } else if (it != state.resolved.end()) {
      state.resolved.erase(it);
    }
    return actor;
  }

  void EvaluateTermination(double timeStepS) {
    std::optional<uint64_t> episodeSeed;
    termination.Mutate([&](Termination& state) {
      episodeSeed = std::exchange(state.pendingEpisodeSeed, std::nullopt);
      if (!state.monitor.has_value() || state.outcome.success || state.outcome.failure) {
        return;
      }
      Scene const* const scene = ResolveScene();
      if (scene == nullptr) {
        return;
      }
      state.timeS += timeStepS;
      state.outcome = state.monitor->Update(
          [&](std::string_view ref) { return PoseOf(ResolveTerminationActor(state, *scene, ref)); },
          static_cast<real>(state.timeS));
    });
    // Outside the lock: a controller may read the scene back.
    if (episodeSeed.has_value() && botsCtx != nullptr) {
      for (auto const& [key, handle] : controllers) {
        if (ControllerBase* const controller = botsCtx->GetController(handle)) {
          controller->BeginEpisode(*episodeSeed);
        }
      }
    }
  }

  /* Registered for the BotScene's whole life, on the thread that loads it — the scene's own
   * thread — and cancelled from ~Impl on the thread that destroys it, the same one; registering
   * per episode would put that on whichever thread starts the episode. */
  void RegisterTerminationCallback(Scene& scene) {
    terminationCallback = scene.RegisterPostStepCallback(
        "superdex::robotics::BotScene::EvaluateTermination",
        [this](StepInfo const& info) { EvaluateTermination(info.timeStepSec); });
  }

  SensorGraph sensorGraph;
  CallbackHandle sensorStepCallback;
  Error sensorStepError;
  double sensorEpisodeTime = 0.0;
  int64_t sensorFrame = 0;

  void InstallSensorStepCallback(Scene& scene, Error& error);
  void ResetSensors(Error& error);

  void CancelSensorStepCallback() {
    Scene* const resolvedScene = ResolveScene();
    if (resolvedScene != nullptr && sensorStepCallback.IsValid()) {
      resolvedScene->CancelCallback(sensorStepCallback);
    }
    sensorStepCallback = {};
  }

  void CancelTerminationCallback() {
    Scene* const resolvedScene = ResolveScene();
    if (resolvedScene != nullptr && terminationCallback.IsValid()) {
      resolvedScene->CancelCallback(terminationCallback);
    }
    terminationCallback = {};
  }

  void ReleaseScene() {
    Scene* const resolvedScene = ResolveScene();
    /* Destroy base-scene and prefab-instance actors regardless of scene ownership; only the
     * Scene itself is conditional on ownsScene. This ensures an externally-owned scene
     * (ownsScene==false) does not leak its actors when the BotScene is destroyed. */
    if (resolvedScene != nullptr) {
      for (auto handle : baseSceneActors) {
        resolvedScene->DestroyActor(handle);
      }
      for (auto& instance : prefabInstances) {
        if (instance.bot != nullptr) {
          continue;
        }
        for (auto handle : instance.actors) {
          resolvedScene->DestroyActor(handle);
        }
      }
      if (ownsScene) {
        context->DestroyScene(resolvedScene);
      }
    }
    context = nullptr;
  }

  ~Impl() {
    Scene* const resolvedScene = ResolveScene();
    CancelTerminationCallback();
    CancelSensorStepCallback();
    sensorGraph.Clear();
    /* Normal order (BotScene destroyed before its RoboticsContext): detach from the context, then
     * release our controllers and bots through it. DestroyBot resolves each bot's owning scene
     * through a handle and skips actor teardown once the scene is gone, so the Bot objects (owned
     * by botsCtx) are still released without touching a dead scene. */
    if (botsCtx != nullptr) {
      botsCtx->CancelOnDestroy(onDestroyHandle);
      for (auto& [key, handle] : controllers) {
        botsCtx->DestroyController(handle);
      }
      DestroySceneSensors(*this);
      for (auto& [name, bot] : bots) {
        DestroyBot(resolvedScene, bot);
      }
      for (auto& [name, bot] : spawnableBots) {
        DestroyBot(resolvedScene, bot);
      }
      for (auto& instance : prefabInstances) {
        if (instance.bot != nullptr) {
          DestroyBot(resolvedScene, instance.bot);
        }
      }
    }
    /* If botsCtx is null the RoboticsContext was destroyed first and already released our bots,
     * controllers and scene (see OnRoboticsContextDestroyed); skip that work. */
    ReleaseScene();
  }
};

BotScene::BotScene() : impl_(std::make_unique<Impl>()) {}
BotScene::~BotScene() = default;
BotScene::BotScene(BotScene&&) noexcept = default;
BotScene& BotScene::operator=(BotScene&&) noexcept = default;

Scene* BotScene::GetScene() const {
  return impl_ ? impl_->ResolveScene() : nullptr;
}

Context* BotScene::GetMochiContext() const {
  return impl_ ? impl_->context : nullptr;
}

RoboticsContext* BotScene::GetRoboticsContext() const {
  return impl_ ? impl_->botsCtx : nullptr;
}

SensorGraph* BotScene::GetSensorGraph() const {
  return impl_ ? &impl_->sensorGraph : nullptr;
}

void BotScene::ResetSensors(Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!impl_, error, "BotScene is not initialized");
  MOCHI_ERROR_RETURN(error);
  impl_->ResetSensors(error);
}

void BotScene::CheckSensorGraph(Error& error) const {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!impl_, error, "BotScene is not initialized");
  MOCHI_ERROR_RETURN(error);
  if (!impl_->sensorStepError.IsOK()) {
    error = impl_->sensorStepError.Copy();
  }
}

void BotScene::Impl::InstallSensorStepCallback(Scene& scene, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (sensorStepCallback.IsValid()) {
    return;
  }
  sensorStepCallback =
      scene.RegisterPostStepCallback("BotScene::SensorGraph", [this](StepInfo const& step) {
        if (!sensorStepError.IsOK()) {
          return;
        }
        sensorEpisodeTime += step.timeStepSec;
        ++sensorFrame;
        sensorGraph.Step(
            {.t = sensorEpisodeTime, .dt = step.timeStepSec, .step = sensorFrame}, sensorStepError);
        if (!sensorStepError.IsOK()) {
          MOCHI_LOG_ERROR(
              "BotScene sensor graph failed during post-step: %s",
              sensorStepError.ToString().c_str());
          CancelSensorStepCallback();
        }
      });
  MOCHI_ERROR_IF_NOT(
      sensorStepCallback.IsValid(), error, "BotScene could not register its sensor step callback");
}

void BotScene::Impl::ResetSensors(Error& error) {
  MOCHI_ERROR_RETURN(error);
  sensorEpisodeTime = 0.0;
  sensorFrame = 0;
  sensorStepError = {};
  sensorGraph.Reset(error);
  MOCHI_ERROR_RETURN(error);
  Scene* const scene = ResolveScene();
  if (scene == nullptr) {
    MOCHI_ERROR_SET(error, "BotScene sensor graph has no live scene");
    return;
  }
  InstallSensorStepCallback(*scene, error);
}

namespace {

BotSensorPrefab const* FindBotSensorPrefab(
    BotPrefab const& prefab,
    std::string_view linkName,
    std::string_view sensorName) {
  for (BotLinkPrefab const& link : prefab.links) {
    if (std::string_view(link.name.c_str(), link.name.size()) != linkName) {
      continue;
    }
    for (BotSensorPrefab const& sensor : link.sensors) {
      if (std::string_view(sensor.name.c_str(), sensor.name.size()) == sensorName) {
        return &sensor;
      }
    }
  }
  return nullptr;
}

DynamicString MakeBotSensorNodeName(
    std::string_view botName,
    std::string_view linkName,
    std::string_view sensorName) {
  DynamicString name;
  name.reserve(botName.size() + linkName.size() + sensorName.size() + 2);
  name.append(botName).append("/").append(linkName).append("/").append(sensorName);
  return name;
}

/* @brief Resolve one declared bot-sensor input against its owner `bot/link`. A relative input has
 * exactly one of two shapes: `./<sensor>` (same link) or `../<link>/<sensor>` (same bot). Any other
 * input starting with `.` is rejected; other inputs are returned unchanged and resolved by the
 * graph as complete node names. */
DynamicString ResolveBotSensorInput(
    std::string_view botName,
    std::string_view linkName,
    std::string_view input,
    Error& error) {
  auto const isName = [](std::string_view part) {
    return !part.empty() && part != "." && part != ".." && part.find('/') == std::string_view::npos;
  };
  if (input.starts_with("./")) {
    std::string_view const sensor = input.substr(2);
    if (isName(sensor)) {
      return MakeBotSensorNodeName(botName, linkName, sensor);
    }
  } else if (input.starts_with("../")) {
    std::string_view const rest = input.substr(3);
    size_t const slash = rest.find('/');
    if (slash != std::string_view::npos && isName(rest.substr(0, slash)) &&
        isName(rest.substr(slash + 1))) {
      return MakeBotSensorNodeName(botName, rest.substr(0, slash), rest.substr(slash + 1));
    }
  } else if (!input.starts_with(".")) {
    return DynamicString(input);
  }
  MOCHI_LOG_ERROR(
      "Bot sensor input '%.*s' on '%.*s/%.*s' is not './<sensor>', '../<link>/<sensor>' or complete",
      static_cast<int>(input.size()),
      input.data(),
      static_cast<int>(botName.size()),
      botName.data(),
      static_cast<int>(linkName.size()),
      linkName.data());
  MOCHI_ERROR_SET(error, "Bot sensor input is not './<sensor>', '../<link>/<sensor>' or complete");
  return {};
}

/* @brief Graph node names are `bot/link/sensor`; each part must therefore be free of '/'. */
void ValidateNodeNamePart(std::string_view kind, std::string_view part, Error& error) {
  if (part.find('/') != std::string_view::npos) {
    MOCHI_LOG_ERROR(
        "BotScene %.*s name '%.*s' must not contain '/'",
        static_cast<int>(kind.size()),
        kind.data(),
        static_cast<int>(part.size()),
        part.data());
    MOCHI_ERROR_SET(error, "BotScene bot, link and sensor names must not contain '/'");
  }
}

void CollectBotSensorNodes(
    BotScene::Impl& impl,
    std::string_view botName,
    Bot const& bot,
    std::vector<SensorGraphNode>& nodes,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (SensorHandle const handle : bot.GetSensorHandles()) {
    SensorBase* const sensor = impl.botsCtx->GetSensor(handle);
    if (sensor == nullptr) {
      MOCHI_ERROR_SET(error, "BotScene contains an invalid bot sensor handle");
      return;
    }
    char const* const linkName = bot.GetSensorLinkName(handle, error);
    MOCHI_ERROR_RETURN(error);
    if (linkName == nullptr) {
      MOCHI_ERROR_SET(error, "BotScene sensor has no owning link name");
      return;
    }
    BotSensorPrefab const* const entry =
        FindBotSensorPrefab(bot.GetBotPrefab(), linkName, sensor->GetName());
    if (entry != nullptr) {
      ValidateNodeNamePart("bot", botName, error);
      ValidateNodeNamePart("link", linkName, error);
      ValidateNodeNamePart("sensor", sensor->GetName(), error);
      MOCHI_ERROR_RETURN(error);
      DynamicString name = MakeBotSensorNodeName(botName, linkName, sensor->GetName());
      DynamicArray<DynamicString> inputs;
      inputs.reserve(entry->inputs.size());
      for (DynamicString const& input : entry->inputs) {
        inputs.push_back(ResolveBotSensorInput(
            botName, linkName, std::string_view(input.c_str(), input.size()), error));
        MOCHI_ERROR_RETURN(error);
      }
      nodes.push_back({std::move(name), handle, sensor, std::move(inputs)});
    }
  }
}

SensorGraphNode
GetOrCreateSceneSensorNode(BotScene::Impl& impl, SceneSensorEntry const& entry, Error& error) {
  std::string name(entry.name);
  auto handle = impl.sceneSensors.find(name);
  if (handle == impl.sceneSensors.end()) {
    SensorHandle const created = impl.botsCtx->CreateSensor(
        std::string_view(entry.type.c_str(), entry.type.size()),
        /*linkActor=*/nullptr,
        name,
        std::string_view(entry.params.c_str(), entry.params.size()),
        error);
    MOCHI_ERROR_RETURN(error, {});
    handle = impl.sceneSensors.emplace(std::move(name), created).first;
  }
  SensorBase* const sensor = impl.botsCtx->GetSensor(handle->second);
  if (sensor == nullptr) {
    MOCHI_ERROR_SET(error, "BotScene contains an invalid scene sensor handle");
    return {};
  }
  sensor->SetParentFromSensor(entry.parentFromSensor);
  return {entry.name, handle->second, sensor, entry.inputs};
}

/* Bind bot-owned instances, including consumers detached when another bot was removed. */
void BindLoadedBotSensors(BotScene::Impl& impl, Error& error) {
  for (auto const& [botName, bot] : impl.bots) {
    std::vector<SensorGraphNode> nodes;
    CollectBotSensorNodes(impl, botName, *bot, nodes, error);
    MOCHI_ERROR_RETURN(error);
    for (SensorGraphNode const& node : nodes) {
      impl.sensorGraph.BindNode(node, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
}

/* Construct ready scene sensors in the graph's declaration order. */
void BindSceneSensors(BotScene::Impl& impl, Error& error) {
  for (std::string_view name : impl.sensorGraph.GetDependencyOrder()) {
    if (!impl.sensorGraph.InputsReady(name) || impl.sensorGraph.Find(name) != nullptr) {
      continue;
    }
    auto const entry = std::ranges::find_if(impl.params.sensors, [&](SceneSensorEntry const& item) {
      return std::string_view(item.name.c_str(), item.name.size()) == name;
    });
    if (entry != impl.params.sensors.end()) {
      SensorGraphNode const node = GetOrCreateSceneSensorNode(impl, *entry, error);
      MOCHI_ERROR_RETURN(error);
      impl.sensorGraph.BindNode(node, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
}

/* Release scene sensor instances whose graph borrows have been removed. */
void DestroySceneSensors(BotScene::Impl& impl) {
  for (auto sensor = impl.sceneSensors.begin(); sensor != impl.sceneSensors.end();) {
    if (impl.sensorGraph.Find(sensor->first) == nullptr) {
      impl.botsCtx->DestroySensor(sensor->second);
      sensor = impl.sceneSensors.erase(sensor);
    } else {
      ++sensor;
    }
  }
}

BotEntry const* FindBotEntry(BotScenePrefab const& params, std::string_view name) {
  for (auto const& botEntry : params.bots) {
    if (std::string_view(botEntry.name.c_str(), botEntry.name.size()) == name) {
      return &botEntry;
    }
  }
  return nullptr;
}

/* Cache the entry-specific prefab shared by graph declaration and bot construction. */
BotPrefab const* PrepareBotPrefab(
    BotScene::Impl& impl,
    BotEntry const& botEntry,
    Error& error,
    BotPrefabLookup const& findBotPrefab = {},
    IBotLoader const* loader = nullptr) {
  MOCHI_ERROR_RETURN(error, nullptr);
  std::string const name(botEntry.name);
  if (auto const cached = impl.preparedBots.find(name); cached != impl.preparedBots.end()) {
    if (cached->second.path != botEntry.path) {
      MOCHI_LOG_ERROR("BotScene: path changed after preparing bot '%s'", name.c_str());
      MOCHI_ERROR_SET(error, "Bot path changed after preparation; load a new BotScene");
      return nullptr;
    }
    return &cached->second.prefab;
  }
  std::string_view const botPath(botEntry.path.c_str(), botEntry.path.size());
  BotPrefab const* const loadedPrefab = findBotPrefab ? findBotPrefab(botPath) : nullptr;
  FileBotLoader const defaultLoader;
  BotPrefab botPrefab;
  if (loadedPrefab != nullptr) {
    if (impl.enforceBotSpawnability &&
        (loadedPrefab->_hasUnresolvedAbstractPaths || !loadedPrefab->abstract.empty())) {
      MOCHI_LOG_ERROR("BotScene: cannot instantiate abstract bot '%s'", name.c_str());
      MOCHI_ERROR_SET(error, "Cannot spawn an abstract or incompletely fitted bot");
      return nullptr;
    }
    botPrefab = *loadedPrefab;
  } else {
    ComposeBotResults botResults;
    botPrefab = ComposeBotEntry(
        botEntry,
        impl.scenePath,
        loader != nullptr ? *loader : defaultLoader,
        /*validate=*/true,
        &botResults,
        error);
    MOCHI_ERROR_RETURN(error, nullptr);
    if (impl.enforceBotSpawnability) {
      std::string spawnDetail;
      CheckSpawnable(botResults, spawnDetail, error);
      if (!error.IsOK()) {
        MOCHI_LOG_ERROR(
            "BotScene: bot '%s' is not spawnable: %s", name.c_str(), spawnDetail.c_str());
        return nullptr;
      }
    }
  }

  // The bot is placed at parentFromBot relative to the scene root (identity scene root == world
  // for now, until scene spawn transforms are supported).
  botPrefab.worldFromRoot = botEntry.parentFromBot;
  if (!botEntry.initialPose.empty()) {
    botPrefab.defaultPose = botEntry.initialPose;
  }
  if (!botEntry.hasGravity) {
    for (BotLinkPrefab& link : botPrefab.links) {
      link.hasGravity = false;
    }
  }
  if (impl.editBot) {
    impl.editBot(botEntry, botPrefab, error);
    MOCHI_ERROR_RETURN(error, nullptr);
  }
  return &impl.preparedBots
              .emplace(name, BotScene::Impl::PreparedBot{botEntry.path, std::move(botPrefab)})
              .first->second.prefab;
}

void BuildSensorGraph(BotScene::Impl& impl, Error& error, Span<DynamicString const> outputs = {}) {
  MOCHI_ERROR_RETURN(error);
  if (impl.botsCtx == nullptr) {
    MOCHI_ERROR_SET(error, "BotScene sensor graph has no robotics context");
    return;
  }
  /* Start a full reconstruction, releasing the previous graph's sensor borrows. */
  auto const episodeSeed = impl.sensorGraph.GetEpisodeSeed();
  impl.sensorGraph.Clear();
  if (episodeSeed) {
    impl.sensorGraph.SetEpisodeSeed(*episodeSeed);
  }

  // Only selected bots contribute declarations; unchosen slot alternatives stay unread.
  Span<DynamicString const> const selectedBots =
      impl.selectedBots ? MakeConstSpan(*impl.selectedBots) : Span<DynamicString const>{};
  for (DynamicString const& selected : selectedBots) {
    std::string_view const botName(selected.c_str(), selected.size());
    BotEntry const* const entry = FindBotEntry(impl.params, botName);
    if (entry == nullptr) {
      MOCHI_ERROR_SET(error, "Selected bot is no longer declared; load a new BotScene");
      return;
    }
    BotPrefab const* const prefab = PrepareBotPrefab(impl, *entry, error);
    MOCHI_ERROR_RETURN(error);
    for (BotLinkPrefab const& link : prefab->links) {
      for (BotSensorPrefab const& sensor : link.sensors) {
        if (!impl.botsCtx->IsSensorTypeRegistered(sensor.type)) {
          continue;
        }
        ValidateNodeNamePart("bot", botName, error);
        ValidateNodeNamePart("link", link.name, error);
        ValidateNodeNamePart("sensor", sensor.name, error);
        MOCHI_ERROR_RETURN(error);
        SensorGraphNode node;
        node.name = MakeBotSensorNodeName(botName, link.name, sensor.name);
        for (DynamicString const& input : sensor.inputs) {
          node.inputs.push_back(ResolveBotSensorInput(botName, link.name, input, error));
          MOCHI_ERROR_RETURN(error);
        }
        impl.sensorGraph.AddNode(node.name, node.inputs, error);
        MOCHI_ERROR_RETURN(error);
      }
    }
  }
  if (impl.selectedBots) {
    for (SceneSensorEntry const& entry : impl.params.sensors) {
      /* A scene authored against a build with extra sensor types still loads. */
      if (!impl.botsCtx->IsSensorTypeRegistered(entry.type)) {
        MOCHI_LOG_WARNING("BotScene: unknown sensor type '%s'; skipping", entry.type.c_str());
        continue;
      }
      impl.sensorGraph.AddNode(entry.name, entry.inputs, error);
      MOCHI_ERROR_RETURN(error);
    }
  }

  // Validate all declaration edges before binding any instances.
  SensorScope const scope{.scene = impl.ResolveScene(), .robotics = impl.botsCtx};
  impl.sensorGraph.Build(scope, error);
  MOCHI_ERROR_RETURN(error);
  BindLoadedBotSensors(impl, error);
  MOCHI_ERROR_RETURN(error);
  BindSceneSensors(impl, error);
  MOCHI_ERROR_RETURN(error);
  /* Enable only the caller's requested outputs; an empty list is valid. */
  for (DynamicString const& output : outputs) {
    impl.sensorGraph.SetOutputEnabled(output, true, error);
    MOCHI_ERROR_RETURN(error);
  }
  impl.sensorGraph.Build(scope, error);
}

/* Prepare one complete selection, without constructing its bots. */
void PrepareSelectedBots(
    BotScene::Impl& impl,
    Span<DynamicString const> names,
    Error& error,
    BotPrefabLookup const& lookup = {},
    IBotLoader const* loader = nullptr) {
  MOCHI_ERROR_RETURN(error);
  DynamicArray<DynamicString> selection;
  std::unordered_set<std::string_view> unique;
  for (std::string_view const name : names) {
    if (FindBotEntry(impl.params, name) == nullptr || !unique.insert(name).second) {
      MOCHI_LOG_ERROR(
          "BotScene: invalid or duplicate selected bot '%.*s'", int(name.size()), name.data());
      MOCHI_ERROR_SET(error, "BotScene selection requires unique declared bot names");
      return;
    }
    selection.push_back(DynamicString(name));
  }
  if (impl.selectedBots && impl.selectedBots->size() == selection.size() &&
      std::all_of(
          impl.selectedBots->begin(),
          impl.selectedBots->end(),
          [&unique](DynamicString const& name) {
            return unique.contains(std::string_view(name));
          })) {
    for (std::string_view const name : names) {
      PrepareBotPrefab(impl, *FindBotEntry(impl.params, name), error, lookup, loader);
      MOCHI_ERROR_RETURN(error);
    }
    return;
  }
  if (!impl.bots.empty()) {
    MOCHI_ERROR_SET(error, "Remove loaded bots before changing the bot selection");
    return;
  }
  for (std::string_view const name : names) {
    PrepareBotPrefab(impl, *FindBotEntry(impl.params, name), error, lookup, loader);
    MOCHI_ERROR_RETURN(error);
  }
  impl.CancelSensorStepCallback();
  auto const episodeSeed = impl.sensorGraph.GetEpisodeSeed();
  impl.sensorGraph.Clear();
  if (episodeSeed) {
    impl.sensorGraph.SetEpisodeSeed(*episodeSeed);
  }
  DestroySceneSensors(impl);
  impl.selectedBots = std::move(selection);
  BuildSensorGraph(impl, error);
  if (!error.IsOK()) {
    impl.sensorGraph.Clear();
    DestroySceneSensors(impl);
    impl.selectedBots.reset();
    impl.sensorStepError = error.Copy();
    return;
  }
  impl.ResetSensors(error);
}

} // namespace

void BotScene::PrepareBots(Span<DynamicString const> selectedBotNames, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!impl_) {
    MOCHI_ERROR_SET(error, "BotScene is not initialized");
    return;
  }
  PrepareSelectedBots(*impl_, selectedBotNames, error);
}

void BotScene::RebuildSensorGraph(Span<DynamicString const> outputs, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!impl_) {
    MOCHI_ERROR_SET(error, "BotScene is not initialized");
    return;
  }
  impl_->CancelSensorStepCallback();
  BuildSensorGraph(*impl_, error, outputs);
  if (error.IsOK()) {
    impl_->ResetSensors(error);
  }
  if (!error.IsOK()) {
    impl_->sensorGraph.Clear();
    impl_->sensorStepError = error.Copy();
  }
}

Bot* BotScene::GetBot(std::string_view name) const {
  if (!impl_) {
    return nullptr;
  }
  auto it = impl_->bots.find(std::string(name));
  return it != impl_->bots.end() ? it->second : nullptr;
}

Bot* BotScene::GetOrLoadSpawnableBot(std::string_view name, Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF(!impl_, error, "BotScene is not initialized");
  MOCHI_ERROR_RETURN(error, nullptr);

  std::string nameStr(name);

  /* Return the cached bot if this spawnable was already instantiated. */
  auto cached = impl_->spawnableBots.find(nameStr);
  if (cached != impl_->spawnableBots.end()) {
    return cached->second;
  }

  auto pathIt = impl_->spawnablePrefabPaths.find(nameStr);
  MOCHI_ERROR_IF(
      pathIt == impl_->spawnablePrefabPaths.end(),
      error,
      "BotScene: unknown spawnable prefab name");
  MOCHI_ERROR_RETURN(error, nullptr);

  /* Only bot archives can be instantiated as articulated bots. Rigid
   * .mochi_scene spawnables must go through SpawnPrefabInstance instead. */
  std::string const& path = pathIt->second;
  MOCHI_ERROR_IF(
      !(IsBotArchivePath(path) || IsBotPath(path)),
      error,
      "BotScene: spawnable prefab is not a bot archive (.superdex_bot_archive/.superdex_bot)");
  MOCHI_ERROR_RETURN(error, nullptr);

  /* Compose the spawnable bot and enforce spawnability before instantiation. */
  std::string resolvedBotPath = path;
  if (IsBotArchivePath(path)) {
    DynamicString const extractedDir = ExtractBotArchiveToCache(path, error);
    MOCHI_ERROR_RETURN(error, nullptr);
    resolvedBotPath = std::string(GetExtractedBotArchiveTarget(extractedDir, error));
    MOCHI_ERROR_RETURN(error, nullptr);
  }
  FileBotLoader const spawnLoader;
  ComposeBotResults spawnResults;
  BotPrefab botPrefab =
      ComposeBot(resolvedBotPath, spawnLoader, /*validate=*/true, &spawnResults, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  std::string spawnDetail;
  CheckSpawnable(spawnResults, spawnDetail, error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR(
        "BotScene: spawnable bot '%s' is not spawnable: %s", nameStr.c_str(), spawnDetail.c_str());
    return nullptr;
  }

  Scene* const scene = impl_->ResolveScene();
  MOCHI_ERROR_IF(scene == nullptr, error, "BotScene: scene is not available");
  MOCHI_ERROR_RETURN(error, nullptr);

  Bot* bot = CreateBot(scene, botPrefab, impl_->botsCtx, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  RecordBotRenderModels(*bot, impl_->renderModels, impl_->skinRenderModels);

  impl_->sensorGraph.MarkSceneActorsChanged();
  impl_->spawnableBots[nameStr] = bot;
  return bot;
}

BotScenePrefab const& BotScene::GetBotScenePrefab() const {
  static BotScenePrefab const empty{};
  return impl_ ? impl_->params : empty;
}

ControllerHandle BotScene::GetControllerHandle(std::string_view key) const {
  if (!impl_) {
    return {};
  }
  auto it = impl_->controllers.find(std::string(key));
  return it != impl_->controllers.end() ? it->second : ControllerHandle{};
}

Span<ActorHandle const> BotScene::GetBaseSceneActorHandles() const {
  if (!impl_) {
    return {};
  }
  return MakeConstSpan(impl_->baseSceneActors);
}

ActorRenderModel const* BotScene::FindRenderModel(ActorHandle actor) const {
  if (!impl_) {
    return nullptr;
  }
  auto const it = impl_->renderModels.find(actor.value);
  return it != impl_->renderModels.end() ? &it->second : nullptr;
}

ActorSkinRenderModel const* BotScene::FindSkinRenderModel(ActorHandle actor) const {
  if (!impl_) {
    return nullptr;
  }
  auto const it = impl_->skinRenderModels.find(actor.value);
  return it != impl_->skinRenderModels.end() ? &it->second : nullptr;
}

void BotScene::RegisterSpawnablePrefab(std::string_view name, std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!impl_, error, "BotScene is not initialized");
  MOCHI_ERROR_IF(name.empty(), error, "BotScene::RegisterSpawnablePrefab: name is empty");
  MOCHI_ERROR_IF(path.empty(), error, "BotScene::RegisterSpawnablePrefab: path is empty");
  MOCHI_ERROR_RETURN(error);
  std::string const key(name);
  std::string const resolved(path);
  auto const existing = impl_->spawnablePrefabPaths.find(key);
  if (existing != impl_->spawnablePrefabPaths.end()) {
    if (existing->second != resolved) {
      MOCHI_ERROR_SET(
          error, "BotScene::RegisterSpawnablePrefab: conflicting path for existing prefab name");
    }
    return;
  }
  impl_->spawnablePrefabPaths.emplace(key, resolved);
}

Span<ActorHandle const> BotScene::SpawnPrefabInstance(
    std::string_view instanceName,
    std::string_view prefabName,
    TransformRT const& worldFromInstance,
    Error& error) {
  return SpawnEditedPrefabInstance(instanceName, prefabName, worldFromInstance, {}, error);
}

Span<ActorHandle const> BotScene::SpawnPrefabInstance(
    std::string_view instanceName,
    std::string_view prefabName,
    TransformRT const& worldFromInstance,
    std::string_view edit,
    Error& error) {
  SpawnPrefabEdit apply;
  if (!edit.empty()) {
    apply = [edit](prefab::ScenePrefab& prefab, Error& editError) {
      ApplyPrefabEdit(edit, prefab, editError);
    };
  }
  return SpawnEditedPrefabInstance(instanceName, prefabName, worldFromInstance, apply, error);
}

Span<ActorHandle const> BotScene::SpawnEditedPrefabInstance(
    std::string_view instanceName,
    std::string_view prefabName,
    TransformRT const& worldFromInstance,
    SpawnPrefabEdit const& edit,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(!impl_, error, "BotScene is not initialized");
  MOCHI_ERROR_RETURN(error, {});

  MOCHI_ERROR_IF(instanceName.empty(), error, "BotScene: prefab instance name is empty");
  MOCHI_ERROR_IF(
      impl_->FindInstance(instanceName) != nullptr,
      error,
      "BotScene: prefab instance name already live");
  auto pathIt = impl_->spawnablePrefabPaths.find(std::string(prefabName));
  MOCHI_ERROR_IF(
      pathIt == impl_->spawnablePrefabPaths.end(),
      error,
      "BotScene: unknown spawnable prefab name");
  Scene* const scene = impl_->ResolveScene();
  MOCHI_ERROR_IF(scene == nullptr, error, "BotScene: scene is not available");
  MOCHI_ERROR_RETURN(error, {});

  /* A bot file is not a ScenePrefab: it becomes an articulated Bot named after the instance, so its
   * link actors carry the instance prefix like an articulated prefab's. */
  std::string const& path = pathIt->second;
  if (IsBotArchivePath(path) || IsBotPath(path)) {
    MOCHI_ERROR_IF(!impl_->botsCtx, error, "BotScene: bots context is not initialized");
    MOCHI_ERROR_IF(edit, error, "BotScene: a bot-file spawnable cannot take a prefab edit");
    MOCHI_ERROR_RETURN(error, {});
    std::string resolvedBotPath = path;
    if (IsBotArchivePath(path)) {
      DynamicString const extractedDir = ExtractBotArchiveToCache(path, error);
      MOCHI_ERROR_RETURN(error, {});
      resolvedBotPath = std::string(GetExtractedBotArchiveTarget(extractedDir, error));
      MOCHI_ERROR_RETURN(error, {});
    }
    FileBotLoader const spawnLoader;
    ComposeBotResults spawnResults;
    BotPrefab botPrefab =
        ComposeBot(resolvedBotPath, spawnLoader, /*validate=*/true, &spawnResults, error);
    MOCHI_ERROR_RETURN(error, {});
    std::string spawnDetail;
    CheckSpawnable(spawnResults, spawnDetail, error);
    if (!error.IsOK()) {
      MOCHI_LOG_ERROR(
          "BotScene: spawnable bot '%.*s' is not spawnable: %s",
          static_cast<int>(instanceName.size()),
          instanceName.data(),
          spawnDetail.c_str());
      return {};
    }
    botPrefab.name = DynamicString(instanceName);
    botPrefab.worldFromRoot = worldFromInstance;
    Bot* const bot = CreateBot(scene, botPrefab, impl_->botsCtx, error);
    MOCHI_ERROR_RETURN(error, {});
    RecordBotRenderModels(*bot, impl_->renderModels, impl_->skinRenderModels);

    Impl::PrefabInstance& instance = impl_->prefabInstances.emplace_back();
    instance.instanceName = std::string(instanceName);
    instance.bot = bot;
    instance.actors.push_back(bot->GetArticulatedActor()->GetHandle());
    impl_->sensorGraph.MarkSceneActorsChanged();
    return MakeConstSpan(instance.actors);
  }

  /* PrefabParams::name prefixes the created actor names, so two instances of one prefab stay
   * distinguishable in the scene. An instance must not replace the base scene's gravity or solver
   * configuration. */
  prefab::PrefabParams prefabParams;
  prefabParams.name = DynamicString(instanceName);
  prefabParams.rotation = worldFromInstance.GetRotation();
  prefabParams.translation = worldFromInstance.GetTranslation();
  prefabParams.applySceneSettings = false;

  std::string const rootPath = std::filesystem::path(pathIt->second).parent_path().string();
  /* Loaded here rather than by the path overload of AddToScene so the render models can be read
   * from the same prefab the actors were created from; the steps are prefab::LoadFromFile's. */
  prefab::ScenePrefab loaded = prefab::ShallowLoadFromFile(pathIt->second, error);
  if (edit && error.IsOK()) {
    edit(loaded, error);
  }
  prefab::LoadNestedPrefabs(loaded, rootPath, error);
  prefab::LoadShapes(loaded, rootPath, scene->GetContext(), error);
  auto const result = prefab::AddToScene(loaded, scene, prefabParams, error);
  if (!error.IsOK()) {
    DestroyAddedToScene(scene, result);
    return {};
  }

  Impl::PrefabInstance& instance = impl_->prefabInstances.emplace_back();
  instance.instanceName = std::string(instanceName);
  for (auto* actor : result.actors) {
    instance.actors.push_back(actor->GetHandle());
  }
  PrefabRenderModelRecorder(rootPath, result, impl_->renderModels, instance.renderModelActors)
      .Record(loaded);
  impl_->sensorGraph.MarkSceneActorsChanged();
  return MakeConstSpan(instance.actors);
}

void BotScene::DestroyPrefabInstance(std::string_view instanceName, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!impl_, error, "BotScene is not initialized");
  MOCHI_ERROR_RETURN(error);

  auto it = std::find_if(
      impl_->prefabInstances.begin(),
      impl_->prefabInstances.end(),
      [instanceName](Impl::PrefabInstance const& instance) {
        return instance.instanceName == instanceName;
      });
  MOCHI_ERROR_IF(
      it == impl_->prefabInstances.end(), error, "BotScene: prefab instance is not live");
  MOCHI_ERROR_RETURN(error);

  impl_->DestroyInstanceActors(*it);
  impl_->prefabInstances.erase(it);
  impl_->sensorGraph.MarkSceneActorsChanged();
}

void BotScene::DestroyAllPrefabInstances() {
  if (!impl_ || impl_->prefabInstances.empty()) {
    return;
  }
  for (auto const& instance : impl_->prefabInstances) {
    impl_->DestroyInstanceActors(instance);
  }
  impl_->prefabInstances.clear();
  impl_->prefabInstanceAliases.clear();
  impl_->sensorGraph.MarkSceneActorsChanged();
}

Span<ActorHandle const> BotScene::GetPrefabInstanceActors(std::string_view instanceName) const {
  if (!impl_) {
    return {};
  }
  Impl::PrefabInstance const* instance = impl_->FindInstance(instanceName);
  return instance != nullptr ? MakeConstSpan(instance->actors) : Span<ActorHandle const>{};
}

std::optional<TaskObjectPose> BotScene::ResolveTaskObjectPose(std::string_view ref) const {
  return impl_ ? PoseOf(impl_->ResolveTaskObjectActor(ref)) : std::nullopt;
}

void BotScene::StartTermination(BotTaskPrefab const& task) {
  if (!impl_) {
    return;
  }
  uint64_t const episodeSeed = ComputeTaskEpisodeSeed(task);
  impl_->termination.Mutate([&](Impl::Termination& state) {
    state.pendingEpisodeSeed = episodeSeed;
    state.timeS = 0.0;
    state.resolved.clear();
    state.monitor.reset();
    state.outcome = TerminationOutcome{};
    if (IsAuthored(task.terminationCriteria)) {
      state.monitor.emplace(task.terminationCriteria);
      state.outcome = state.monitor->GetOutcome();
    }
  });
}

void BotScene::StopTermination() {
  if (!impl_) {
    return;
  }
  impl_->termination.Mutate([](Impl::Termination& state) {
    state.monitor.reset();
    state.outcome = TerminationOutcome{};
    state.resolved.clear();
  });
}

void BotScene::RestartTerminationProgress() {
  if (!impl_) {
    return;
  }
  impl_->termination.Mutate([](Impl::Termination& state) {
    if (state.monitor.has_value()) {
      state.monitor->Reset();
    }
    state.resolved.clear();
  });
}

TerminationOutcome BotScene::GetTerminationOutcome() const {
  if (!impl_) {
    return {};
  }
  return impl_->termination.LoadMemberObject(&Impl::Termination::outcome);
}

DynamicArray<DynamicString> BotScene::GetPrefabInstanceNames() const {
  DynamicArray<DynamicString> names;
  if (!impl_) {
    return names;
  }
  std::unordered_map<std::string_view, std::string_view> targetToLogical;
  for (auto const& [logical, target] : impl_->prefabInstanceAliases) {
    targetToLogical.emplace(target, logical);
  }
  names.reserve(impl_->prefabInstances.size());
  for (auto const& instance : impl_->prefabInstances) {
    if (instance.hidden) {
      continue;
    }
    auto const aliasIt = targetToLogical.find(instance.instanceName);
    if (aliasIt != targetToLogical.end()) {
      names.push_back(DynamicString(aliasIt->second));
    } else {
      names.push_back(DynamicString(instance.instanceName));
    }
  }
  return names;
}

void BotScene::SetPrefabInstanceHidden(std::string_view instanceName, bool hidden) {
  if (!impl_) {
    return;
  }
  for (auto& instance : impl_->prefabInstances) {
    if (instance.instanceName == instanceName) {
      instance.hidden = hidden;
      return;
    }
  }
}

void BotScene::SetPrefabInstanceAlias(
    std::string_view logicalName,
    std::string_view targetInstanceName) {
  if (!impl_) {
    return;
  }
  impl_->prefabInstanceAliases[std::string(logicalName)] = std::string(targetInstanceName);
  impl_->termination.Mutate([](Impl::Termination& state) { state.resolved.clear(); });
}

void BotScene::ClearPrefabInstanceAlias(std::string_view logicalName) {
  if (!impl_) {
    return;
  }
  impl_->prefabInstanceAliases.erase(std::string(logicalName));
  impl_->termination.Mutate([](Impl::Termination& state) { state.resolved.clear(); });
}

void BotScene::RemoveBot(std::string_view name, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!impl_, error, "BotScene is not initialized");
  MOCHI_ERROR_RETURN(error);

  std::string nameStr(name);
  auto it = impl_->bots.find(nameStr);
  MOCHI_ERROR_IF(it == impl_->bots.end(), error, "BotScene: bot not currently loaded");
  MOCHI_ERROR_RETURN(error);

  /* A registered bot implies botsCtx and scene are set; guard the invariant so a
   * partially-initialized BotScene raises rather than dereferencing null (as ~Impl
   * defensively guards its teardown). The scene is resolved from its handle and may be null if the
   * mochi Scene was already destroyed; DestroyBot below tolerates that (it skips actor teardown).
   */
  MOCHI_ERROR_IF(!impl_->botsCtx, error, "BotScene: bots context is not initialized");
  MOCHI_ERROR_RETURN(error);
  Scene* const scene = impl_->ResolveScene();

  auto const sensorHandles = it->second->GetSensorHandles();
  impl_->sensorGraph.UnbindNode(sensorHandles, error);
  MOCHI_ERROR_RETURN(error);
  DestroySceneSensors(*impl_);

  /* Destroy this bot's controllers first, mirroring ~Impl's controllers-then-bot
   * teardown order. They are created via RoboticsContext::CreateController and tracked
   * here by "botName/controllerName" key, so DestroyBot does not own them. */
  std::string const keyPrefix = nameStr + "/";
  for (auto cit = impl_->controllers.begin(); cit != impl_->controllers.end();) {
    if (cit->first.starts_with(keyPrefix)) {
      impl_->botsCtx->DestroyController(cit->second);
      cit = impl_->controllers.erase(cit);
    } else {
      ++cit;
    }
  }

  /* DestroyBot destroys the bot's sensors before its articulated actor (see
   * RoboticsContext::DestroyBot), the ordering that makes retiring a seed-sensor
   * bot safe — the crash this method exists to prevent. */
  EraseBotRenderModels(*it->second, impl_->renderModels, impl_->skinRenderModels);
  DestroyBot(scene, it->second);
  impl_->bots.erase(it);
  impl_->sensorGraph.MarkSceneActorsChanged();
}

/* Scene-wide Find forwarders: delegate to the context-wide RoboticsContext finders (scope =
 * nullptr), which span every bot in this scene plus any scene-level components.
 * GetRoboticsContext() is null on an uninitialized/moved-from BotScene or once the owning
 * RoboticsContext has been destroyed; in that state there are no components to find, so each
 * forwarder logs a warning and returns an empty result rather than dereferencing null. These
 * forwarders take no Error& (matching every other no-Error lookup accessor here, e.g. GetBot); the
 * warning surfaces the likely misuse — querying a scene whose context is gone — without forcing an
 * error argument on callers. */
DynamicArray<ControllerHandle> BotScene::FindControllersByName(std::string_view name) const {
  RoboticsContext* const botsCtx = GetRoboticsContext();
  if (botsCtx == nullptr) {
    MOCHI_LOG_WARNING(
        "BotScene::FindControllersByName: scene has no context (uninitialized, moved-from, or context destroyed); returning empty.");
    return {};
  }
  return botsCtx->FindControllersByName(name, /*scope*/ nullptr);
}

DynamicArray<ControllerHandle> BotScene::FindControllersByType(std::string_view typeName) const {
  RoboticsContext* const botsCtx = GetRoboticsContext();
  if (botsCtx == nullptr) {
    MOCHI_LOG_WARNING(
        "BotScene::FindControllersByType: scene has no context (uninitialized, moved-from, or context destroyed); returning empty.");
    return {};
  }
  return botsCtx->FindControllersByType(typeName, /*scope*/ nullptr);
}

DynamicArray<SensorHandle> BotScene::FindSensorsByName(std::string_view name) const {
  RoboticsContext* const botsCtx = GetRoboticsContext();
  if (botsCtx == nullptr) {
    MOCHI_LOG_WARNING(
        "BotScene::FindSensorsByName: scene has no context (uninitialized, moved-from, or context destroyed); returning empty.");
    return {};
  }
  return botsCtx->FindSensorsByName(name, /*scope*/ nullptr);
}

DynamicArray<SensorHandle> BotScene::FindSensorsByType(std::string_view typeName) const {
  RoboticsContext* const botsCtx = GetRoboticsContext();
  if (botsCtx == nullptr) {
    MOCHI_LOG_WARNING(
        "BotScene::FindSensorsByType: scene has no context (uninitialized, moved-from, or context destroyed); returning empty.");
    return {};
  }
  return botsCtx->FindSensorsByType(typeName, /*scope*/ nullptr);
}

DynamicArray<ActuatorHandle> BotScene::FindActuatorsByName(std::string_view name) const {
  RoboticsContext* const botsCtx = GetRoboticsContext();
  if (botsCtx == nullptr) {
    MOCHI_LOG_WARNING(
        "BotScene::FindActuatorsByName: scene has no context (uninitialized, moved-from, or context destroyed); returning empty.");
    return {};
  }
  return botsCtx->FindActuatorsByName(name, /*scope*/ nullptr);
}

DynamicArray<ActuatorHandle> BotScene::FindActuatorsByType(std::string_view typeName) const {
  RoboticsContext* const botsCtx = GetRoboticsContext();
  if (botsCtx == nullptr) {
    MOCHI_LOG_WARNING(
        "BotScene::FindActuatorsByType: scene has no context (uninitialized, moved-from, or context destroyed); returning empty.");
    return {};
  }
  return botsCtx->FindActuatorsByType(typeName, /*scope*/ nullptr);
}

/* ---------------------------------------------------------------------------
 * Controller factory: create and configure any controller from a ControllerEntry.
 * --------------------------------------------------------------------------- */

/* Create and configure a controller from a scene entry. Fully generic: @c ctrlEntry.type is the
 * registered controller name (legacy scene spellings resolve via the backwards-compat aliases in
 * RegisterLegacyControllerTypes), and each controller configures itself from its params and its
 * verbatim JSON object (@c ctrlEntry.initArgs) through ControllerBase::ConfigureFromSceneEntry --
 * so there is no per-type code here. Unknown types (e.g. an internal-only type referenced by a
 * scene loaded in a public build) are skipped with a warning; the caller then records no handle, so
 * GetControllerHandle later returns an invalid handle for it. */
static ControllerHandle CreateControllerFromEntry(
    ControllerEntry const& ctrlEntry,
    BotPrefab const* prefab,
    Actor* actor,
    RoboticsContext* botsCtx,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  std::string_view const type(ctrlEntry.type.c_str(), ctrlEntry.type.size());

  if (!botsCtx->IsControllerTypeRegistered(type)) {
    MOCHI_LOG_WARNING(
        "BotScene: unknown controller type '%s'; skipping", std::string(ctrlEntry.type).c_str());
    return {};
  }

  /* Pass the bot's prefab so model-derived config (e.g. the per-joint effort limits consumed by
   * BASIC_OSC_PD's torque normalization) is harvested; the actor alone leaves them unpopulated.
   * The scene-authored instance name is applied here so the controller is findable via
   * FindControllersByName from the moment it exists. */
  ControllerHandle const handle = botsCtx->CreateController(
      type, prefab, actor, std::string_view(ctrlEntry.name.c_str(), ctrlEntry.name.size()), error);
  MOCHI_ERROR_RETURN(error, {});
  bool committed = false;
  auto guard = Defer([&]() {
    if (!committed) {
      botsCtx->DestroyController(handle);
    }
  });

  auto* const controller = botsCtx->GetController(handle);
  MOCHI_ERROR_IF(controller == nullptr, error, "Created controller handle is invalid");
  MOCHI_ERROR_RETURN(error, {});
  controller->ConfigureFromSceneEntry(
      std::string_view(ctrlEntry.params.c_str(), ctrlEntry.params.size()),
      std::string_view(ctrlEntry.initArgs.c_str(), ctrlEntry.initArgs.size()),
      error);
  MOCHI_ERROR_RETURN(error, {});

  committed = true;
  return handle;
}

/* Instantiate one declared bot and its controllers, registering both under the bot's declared name.
 * A bot registered before a later step fails stays registered, so the caller decides whether to
 * unwind it. */
static Bot* InstantiateBot(
    BotScene::Impl& impl,
    Scene* scene,
    BotEntry const& botEntry,
    RoboticsContext* botsCtx,
    Error& error,
    BotPrefabLookup const& findBotPrefab = {},
    IBotLoader const* loader = nullptr) {
  MOCHI_ERROR_RETURN(error, nullptr);

  BotPrefab const* const botPrefab = PrepareBotPrefab(impl, botEntry, error, findBotPrefab, loader);
  MOCHI_ERROR_RETURN(error, nullptr);
  Bot* bot = loader != nullptr ? botsCtx->CreateBot(scene, *botPrefab, *loader, error)
                               : CreateBot(scene, *botPrefab, botsCtx, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  RecordBotRenderModels(*bot, impl.renderModels, impl.skinRenderModels);

  impl.bots[std::string(botEntry.name)] = bot;
  Actor* actor = bot->GetArticulatedActor();

  for (auto const& ctrlEntry : botEntry.controllers) {
    std::string controllerKey = std::string(botEntry.name) + "/" + std::string(ctrlEntry.name);
    ControllerHandle handle =
        CreateControllerFromEntry(ctrlEntry, &bot->GetBotPrefab(), actor, botsCtx, error);
    MOCHI_ERROR_RETURN(error, nullptr);
    if (handle.IsValid()) {
      impl.controllers[controllerKey] = handle;
    }
  }
  return bot;
}

void BotScene::AddSensorOutputs(Span<DynamicString const> sensor_outputs, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!impl_, error, "BotScene is not initialized");
  MOCHI_ERROR_RETURN(error);
  impl_->sensorGraph.AddOutputs(sensor_outputs, error);
}

Span<SensorGraphNodeView const> BotScene::GetSensorOutputs() const {
  return impl_ ? impl_->sensorGraph.GetEnabledNodes() : Span<SensorGraphNodeView const>{};
}

Bot* BotScene::InitializeBot(std::string_view name, Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF(!impl_, error, "BotScene is not initialized");
  MOCHI_ERROR_RETURN(error, nullptr);

  BotEntry const* const botEntry = FindBotEntry(impl_->params, name);
  if (botEntry == nullptr) {
    MOCHI_LOG_ERROR("BotScene: no bot named '%s' is declared", std::string(name).c_str());
  }
  MOCHI_ERROR_IF(botEntry == nullptr, error, "BotScene: bot is not declared in the scene");
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF(impl_->bots.contains(std::string(name)), error, "BotScene: bot is already loaded");
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF(!impl_->botsCtx, error, "BotScene: bots context is not initialized");
  MOCHI_ERROR_RETURN(error, nullptr);
  Scene* const scene = impl_->ResolveScene();
  MOCHI_ERROR_IF(scene == nullptr, error, "BotScene: scene is not available");
  MOCHI_ERROR_RETURN(error, nullptr);

  bool const selected = impl_->selectedBots &&
      std::any_of(impl_->selectedBots->begin(),
                  impl_->selectedBots->end(),
                  [name](DynamicString const& entry) { return std::string_view(entry) == name; });
  if (!selected) {
    MOCHI_ERROR_SET(error, "InitializeBot requires a selected bot; call PrepareBots first");
    return nullptr;
  }

  Bot* const bot = InstantiateBot(*impl_, scene, *botEntry, impl_->botsCtx, error);
  if (error.IsOK()) {
    BindLoadedBotSensors(*impl_, error);
    if (error.IsOK()) {
      BindSceneSensors(*impl_, error);
    }
  }
  if (!error.IsOK()) {
    // A bot left half-built -- its articulated actor without all its controllers -- would be
    // simulated but not drivable, so take back whatever was created.
    if (impl_->bots.contains(std::string(name))) {
      RemoveBot(name, ErrorLog{});
    }
    return nullptr;
  }
  impl_->sensorGraph.MarkSceneActorsChanged();
  return bot;
}

// ---------------------------------------------------------------------------
// Shared population: add the base scene + bots + controllers into `scene`.
// `impl.params` must already be set (with absolute paths). Does not create or
// destroy `scene`.
// ---------------------------------------------------------------------------

static void PopulateBotScene(
    BotScene::Impl& impl,
    Scene* scene,
    std::string const& baseRootPath,
    RoboticsContext* botsCtx,
    Error& error,
    BotPrefabLookup const& findBotPrefab = {},
    IBotLoader const* loader = nullptr,
    std::optional<Span<std::string_view const>> botsToInitialize = std::nullopt) {
  MOCHI_ERROR_RETURN(error);
  if (scene == nullptr || botsCtx == nullptr) {
    MOCHI_ERROR_SET(error, "PopulateBotScene requires a scene and robotics context");
    return;
  }
  BotScenePrefab const& params = impl.params;

  // The scene may be caller-owned and outlive a failed load, so a failure at any step restores
  // what the base scene's settings overwrote.
  Real3 const gravityBefore = scene->GetGravity();
  SolverParams const solverBefore = scene->GetSolverParams();
  auto restoreSettings = Defer([&]() {
    if (!error.IsOK()) {
      scene->SetGravity(gravityBefore);
      scene->SetSolverParams(solverBefore, ErrorLog{});
    }
  });

  /* 1. Load the base_scene prefab into the scene and capture its actor handles. A scene under
        construction may not have a base scene yet, in which case nothing is loaded. */
  impl.baseSceneActors.clear();
  impl.renderModels.clear();
  impl.skinRenderModels.clear();
  if (!params.scene.baseScene.empty()) {
    prefab::PrefabParams prefabParams;
    prefabParams.name = DynamicString("scene");
    prefabParams.applySceneSettings = true;
    // Loaded here rather than by the path overload of AddToScene so the render models can be read
    // from the same prefab the actors were created from.
    prefab::ScenePrefab const basePrefab = prefab::LoadFromFile(
        std::string_view(params.scene.baseScene.c_str(), params.scene.baseScene.size()),
        baseRootPath,
        scene->GetContext(),
        error);
    auto const result = prefab::AddToScene(basePrefab, scene, prefabParams, error);
    if (!error.IsOK()) {
      DestroyAddedToScene(scene, result);
      return;
    }
    for (auto* actor : result.actors) {
      impl.baseSceneActors.push_back(actor->GetHandle());
    }
    DynamicArray<ActorHandle> recorded;
    PrefabRenderModelRecorder(baseRootPath, result, impl.renderModels, recorded).Record(basePrefab);
  }

  /* 2. Register spawnable prefab paths for lazy loading. */
  for (auto const& prefabEntry : params.scene.spawnablePrefabs) {
    impl.spawnablePrefabPaths[std::string(prefabEntry.name)] =
        std::string(prefabEntry.path.c_str(), prefabEntry.path.size());
  }

  /* 3. Validate the selected declarations before constructing any bots. An explicit empty
   * initialization list leaves selection to the caller, as in the Unreal slot workflow. */
  DynamicArray<DynamicString> selection;
  for (BotEntry const& entry : params.bots) {
    std::string_view const name(entry.name);
    if (!botsToInitialize || Contains(*botsToInitialize, name)) {
      selection.push_back(entry.name);
    }
  }
  if (!selection.empty() || params.bots.empty() || !botsToInitialize) {
    PrepareSelectedBots(impl, MakeConstSpan(selection), error, findBotPrefab, loader);
  } else {
    SensorScope const scope{.scene = scene, .robotics = botsCtx};
    impl.sensorGraph.Build(scope, error);
  }
  MOCHI_ERROR_RETURN(error);

  /* 4. Load and instantiate each bot the caller asked for, then its controllers. */
  for (auto const& botEntry : params.bots) {
    std::string_view const botName(botEntry.name.c_str(), botEntry.name.size());
    if (botsToInitialize && !Contains(*botsToInitialize, botName)) {
      continue;
    }
    InstantiateBot(impl, scene, botEntry, botsCtx, error, findBotPrefab, loader);
    MOCHI_ERROR_RETURN(error);
  }

  /* 5. Instantiate ready scene-level sensors through the graph. They have no link actor:
   * they belong to no bot, outlive any individual one, and are posed relative to the scene root.
   * An unregistered type is skipped with a warning, matching CreateControllerFromEntry, so a scene
   * authored against a build that has extra sensor types still loads. */
  BindLoadedBotSensors(impl, error);
  MOCHI_ERROR_RETURN(error);
  BindSceneSensors(impl, error);
  MOCHI_ERROR_RETURN(error);
  impl.ResetSensors(error);
  MOCHI_ERROR_RETURN(error);
}

/* Attach `impl` to the caller-owned `scene` and populate it from the validated, path-resolved
 * `prefab`, instantiating every declared bot unless `botsToInitialize` names the ones to. */
static void PopulateCallerOwnedBotScene(
    BotScene::Impl& impl,
    Scene* scene,
    BotScenePrefab const& prefab,
    std::string const& rootPath,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error,
    BotPrefabLookup const& findBotPrefab,
    IBotLoader const* loader,
    std::optional<Span<std::string_view const>> botsToInitialize) {
  MOCHI_ERROR_RETURN(error);
  if (prefab._hasUnresolvedAbstractPaths || !prefab.abstract.empty()) {
    MOCHI_LOG_ERROR("LoadBotScene: cannot instantiate abstract scene");
    MOCHI_ERROR_SET(error, "Cannot spawn an abstract scene");
    return;
  }
  impl.context = context;
  impl.botsCtx = botsCtx;
  impl.onDestroyHandle = botsCtx->RegisterOnDestroy(
      [implementation = &impl]() { implementation->OnRoboticsContextDestroyed(); });
  impl.sceneHandle = scene->GetHandle();
  impl.ownsScene = false;
  // A file-loaded prefab already carries each controller's initArgs (captured from the raw scene
  // JSON in LoadBotScenePrefabFromFile). A prefab built directly in memory must set ControllerEntry
  // initArgs itself for controllers that need them (see ControllerBase::ConfigureFromSceneEntry).
  impl.params = prefab;
  if (impl.scenePath.empty() && !rootPath.empty()) {
    impl.scenePath = (std::filesystem::path(rootPath) / "<scene>").generic_string();
  }

  PopulateBotScene(impl, scene, rootPath, botsCtx, error, findBotPrefab, loader, botsToInitialize);
  MOCHI_ERROR_RETURN(error);
  impl.RegisterTerminationCallback(*scene);
}

// ---------------------------------------------------------------------------
// LoadBotScene
// ---------------------------------------------------------------------------

/* Fails, naming it, if botsToInitialize names a bot the scene does not declare. */
static void CheckBotsDeclared(
    BotScenePrefab const& prefab,
    Span<std::string_view const> botsToInitialize,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (std::string_view const name : botsToInitialize) {
    if (FindBotEntry(prefab, name) == nullptr) {
      MOCHI_LOG_ERROR(
          "LoadBotScene: botsToInitialize names '%s', which the scene does not declare",
          std::string(name).c_str());
      MOCHI_ERROR_SET(
          error, "LoadBotScene: botsToInitialize names a bot the scene does not declare");
      return;
    }
  }
}

/* Loads the .superdex_scene file at path into a scene impl creates and owns. */
static void PopulateOwnedBotScene(
    BotScene::Impl& impl,
    std::string_view path,
    std::optional<Span<std::string_view const>> botsToInitialize,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(context == nullptr, error, "LoadBotScene: context must not be null");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(botsCtx == nullptr, error, "LoadBotScene: botsCtx must not be null");
  MOCHI_ERROR_RETURN(error);

  /* 1. Load and validate the .superdex_scene file. */
  std::string const scenePath = ResolveBotSceneFile(path, error);
  MOCHI_ERROR_RETURN(error);
  BotSceneComposeResults sceneResults;
  BotScenePrefab params = ComposeBotScenePrefab(scenePath, &sceneResults, error);
  MOCHI_ERROR_RETURN(error);
  if (impl.enforceBotSpawnability) {
    std::string spawnDetail;
    CheckSpawnable(sceneResults, spawnDetail, error);
    if (!error.IsOK()) {
      MOCHI_LOG_ERROR("LoadBotScene: %s", spawnDetail.c_str());
      return;
    }
  }
  if (botsToInitialize) {
    CheckBotsDeclared(params, *botsToInitialize, error);
  }
  MOCHI_ERROR_RETURN(error);

  /* 2. Resolve the base scene root and create an owned scene. */
  std::string rootPath = GetBotSceneBaseRoot(
      scenePath, std::string_view(params.scene.baseScene.c_str(), params.scene.baseScene.size()));

  std::string sceneName = params.metadata.name.empty()
      ? "bot_scene"
      : std::string(params.metadata.name.c_str(), params.metadata.name.size());

  impl.context = context;
  impl.botsCtx = botsCtx;
  impl.onDestroyHandle =
      botsCtx->RegisterOnDestroy([implPtr = &impl]() { implPtr->OnRoboticsContextDestroyed(); });
  Scene* const createdScene = context->CreateScene(sceneName);
  if (createdScene == nullptr) {
    MOCHI_ERROR_SET(error, "LoadBotScene: failed to create scene");
    return;
  }
  impl.sceneHandle = createdScene->GetHandle();
  impl.ownsScene = true;
  impl.params = std::move(params);
  impl.scenePath = scenePath;

  PopulateBotScene(impl, createdScene, rootPath, botsCtx, error, {}, nullptr, botsToInitialize);
  MOCHI_ERROR_RETURN(error);
  impl.RegisterTerminationCallback(*createdScene);
}

BotScene superdex::robotics::LoadBotScene(
    std::string_view path,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotScene botScene;
  botScene.impl_->enforceBotSpawnability = false;
  PopulateOwnedBotScene(*botScene.impl_, path, std::nullopt, context, botsCtx, error);
  MOCHI_ERROR_RETURN(error, {});
  return botScene;
}

BotScene superdex::robotics::LoadBotScene(
    std::string_view path,
    DynamicArray<DynamicString> const& bots,
    std::string_view edits,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::vector<std::string_view> names;
  for (DynamicString const& bot : bots) {
    names.emplace_back(bot.c_str(), bot.size());
  }
  // Each bot's edit as its own JSON text, by bot name.
  std::unordered_map<std::string, std::string> byBot;
  if (!edits.empty()) {
    picojson::value const parsed = ParseJsonFromString({edits.data(), edits.size()}, error);
    MOCHI_ERROR_IF(!parsed.is<picojson::object>(), error, "LoadBotScene: edits must be an object");
    MOCHI_ERROR_RETURN(error, {});
    for (auto const& [name, edit] : parsed.get<picojson::object>()) {
      if (std::find(names.begin(), names.end(), name) == names.end()) {
        MOCHI_LOG_ERROR("LoadBotScene: an edit is for bot '%s', which is not built", name.c_str());
        MOCHI_ERROR_SET(error, "LoadBotScene: an edit is for a bot that is not built");
        return {};
      }
      byBot.emplace(name, edit.serialize());
    }
  }
  BotScene botScene;
  if (!byBot.empty()) {
    botScene.impl_->editBot = [byBot = std::move(byBot)](
                                  BotEntry const& entry, BotPrefab& prefab, Error& editError) {
      auto const found = byBot.find(std::string(entry.name.c_str(), entry.name.size()));
      if (found != byBot.end()) {
        ApplyPrefabEdit(found->second, prefab, editError);
      }
    };
  }
  PopulateOwnedBotScene(*botScene.impl_, path, MakeConstSpan(names), context, botsCtx, error);
  MOCHI_ERROR_RETURN(error, {});
  return botScene;
}

BotScene superdex::robotics::LoadBotScene(
    Scene* scene,
    BotScenePrefab const& prefab,
    std::string_view rootPath,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error) {
  return LoadBotScene(scene, prefab, rootPath, context, botsCtx, error, {}, nullptr);
}

BotScene superdex::robotics::LoadBotScene(
    Scene* scene,
    BotScenePrefab const& prefab,
    std::string_view rootPath,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error,
    BotPrefabLookup const& findBotPrefab,
    IBotLoader const* loader) {
  MOCHI_ERROR_RETURN(error, {});
  if (scene == nullptr || context == nullptr || botsCtx == nullptr) {
    MOCHI_ERROR_SET(error, "LoadBotScene requires a scene, context, and robotics context");
    return {};
  }

  /* The prefab is already loaded and path-resolved (e.g. by an asset); validate it before
   * PopulateCallerOwnedBotScene enforces scene & bot spawnability. */
  ValidateBotScenePrefab(prefab, error);
  MOCHI_ERROR_RETURN(error, {});

  BotScene botScene;
  if (botScene.impl_ == nullptr) {
    MOCHI_ERROR_SET(error, "LoadBotScene: failed to allocate implementation");
    return {};
  }
  PopulateCallerOwnedBotScene(
      *botScene.impl_,
      scene,
      prefab,
      std::string(rootPath),
      context,
      botsCtx,
      error,
      findBotPrefab,
      loader,
      std::nullopt);
  MOCHI_ERROR_RETURN(error, {});
  return botScene;
}

BotPrefab superdex::robotics::ComposeBotEntry(
    BotEntry const& botEntry,
    std::string_view scenePath,
    IBotLoader const& loader,
    bool validate,
    ComposeBotResults* results,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotPrefab composed;
  DynamicString baseBotPath = botEntry.path;
  if (IsBotArchivePath(baseBotPath)) {
    DynamicString const extractedDir = ExtractBotArchiveToCache(baseBotPath, error);
    MOCHI_ERROR_RETURN(error, {});
    baseBotPath = GetExtractedBotArchiveTarget(extractedDir, error);
    MOCHI_ERROR_RETURN(error, {});
  }
  if (botEntry.overrides.empty()) {
    composed = ComposeBot(std::string_view(baseBotPath), loader, validate, results, error);
  } else {
    // Anchor wrapper file paths against scenePath when given, otherwise a synthetic sibling path
    // so relative paths work without creating a false self-cycle on botEntry.path.
    std::string const anchor = !scenePath.empty()
        ? std::string(scenePath)
        : (std::filesystem::path(std::string(botEntry.path)).parent_path() / "<bot_entry>")
              .generic_string();
    ModBotPrefab wrapper;
    wrapper.base = baseBotPath;
    {
      Error nameErr;
      auto const baseDoc = loader.LoadBotFile(std::string_view(baseBotPath), nameErr, nullptr);
      if (nameErr.IsOK()) {
        std::visit([&](auto const& b) { wrapper.name = b.name; }, baseDoc);
      }
      if (wrapper.name.empty()) {
        wrapper.name = !botEntry.name.empty() ? botEntry.name : DynamicString("bot_entry");
      }
    }
    Override ov;
    ov.name = "BotEntryOverrides";
    ov.entries = botEntry.overrides;
    wrapper.modifications.push_back(std::move(ov));
    composed = superdex::robotics::details::ComposeBotWithPreResolvedOverrides(
        wrapper, anchor, loader, validate, results, error);
  }
  MOCHI_ERROR_RETURN(error, {});
  if (botEntry.weldRoot.has_value() && !composed.joints.empty()) {
    composed.joints[0].type =
        *botEntry.weldRoot ? ArticulatedJointType::Hard : ArticulatedJointType::Free;
  }
  return composed;
}

BotPrefab superdex::robotics::ComposeBotEntry(
    BotEntry const& botEntry,
    std::string_view scenePath,
    bool validate,
    ComposeBotResults* results,
    Error& error) {
  return ComposeBotEntry(botEntry, scenePath, FileBotLoader{}, validate, results, error);
}

DynamicArray<DynamicString> superdex::robotics::CollectBotEntryFiles(
    BotEntry const& botEntry,
    std::string_view scenePath,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::set<std::filesystem::path> allFiles;
  auto addBotTree = [&](std::string_view p) {
    if (p.empty()) {
      return;
    }
    std::filesystem::path const raw{std::string(p)};
    bool const isOsAbs = !p.starts_with("//") && raw.is_absolute();
    std::filesystem::path const resolved = (isOsAbs || scenePath.empty())
        ? raw
        : ResolveBotPath(
              p, std::filesystem::path(std::string(scenePath)), kBotPathMaxParentDepth, error);
    MOCHI_ERROR_RETURN(error);
    std::set<std::filesystem::path> const sub = CollectBotFiles(resolved, error);
    MOCHI_ERROR_RETURN(error);
    allFiles.insert(sub.begin(), sub.end());
  };
  addBotTree(std::string_view(botEntry.path));
  MOCHI_ERROR_RETURN(error, {});
  for (BotOverrideEntry const& ov : botEntry.overrides) {
    if (!ov.enabled) {
      continue;
    }
    if (!ov.with.empty()) {
      addBotTree(std::string_view(ov.with));
      MOCHI_ERROR_RETURN(error, {});
    }
    ForEachOverrideFilePath(ov, [&](std::string const& filePath, SReflect::FieldTypeInfo const&) {
      if (!error.IsOK() || filePath.empty()) {
        return;
      }
      std::filesystem::path const raw{filePath};
      bool const isOsAbs =
          !filePath.starts_with("//") && !filePath.starts_with("@") && raw.is_absolute();
      std::filesystem::path const resolved = (isOsAbs || scenePath.empty())
          ? raw
          : ResolveBotPath(
                filePath,
                std::filesystem::path(std::string(scenePath)),
                kBotPathMaxParentDepth,
                error);
      if (!error.IsOK()) {
        return;
      }
      if (IsBotPath(resolved.generic_string())) {
        addBotTree(resolved.generic_string());
      } else {
        allFiles.insert(NormalizeBotPath(resolved.generic_string()));
      }
    });
    MOCHI_ERROR_RETURN(error, {});
  }
  DynamicArray<DynamicString> out;
  out.reserve(allFiles.size());
  for (std::filesystem::path const& f : allFiles) {
    out.push_back(DynamicString(f.generic_string()));
  }
  return out;
}

BotScene superdex::robotics::LoadBotScene(
    Scene* scene,
    BotScenePrefab const& prefab,
    std::string_view rootPath,
    Span<std::string_view const> botsToInitialize,
    BotPrefabLookup const& findBotPrefab,
    BotPrefabEdit const& edit,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(scene == nullptr, error, "LoadBotScene: scene must not be null");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(context == nullptr, error, "LoadBotScene: context must not be null");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(botsCtx == nullptr, error, "LoadBotScene: botsCtx must not be null");
  MOCHI_ERROR_RETURN(error, {});
  ValidateBotScenePrefab(prefab, error);
  CheckBotsDeclared(prefab, botsToInitialize, error);
  MOCHI_ERROR_RETURN(error, {});

  BotScene botScene;
  botScene.impl_->editBot = edit;
  PopulateCallerOwnedBotScene(
      *botScene.impl_,
      scene,
      prefab,
      std::string(rootPath),
      context,
      botsCtx,
      error,
      findBotPrefab,
      nullptr,
      botsToInitialize);
  MOCHI_ERROR_RETURN(error, {});
  return botScene;
}

BotScene superdex::robotics::LoadBotScene(
    Scene* scene,
    std::string_view path,
    Span<std::string_view const> botsToInitialize,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error) {
  return LoadBotScene(scene, path, botsToInitialize, {}, context, botsCtx, error);
}

BotScene superdex::robotics::LoadBotScene(
    Scene* scene,
    std::string_view path,
    Span<std::string_view const> botsToInitialize,
    BotPrefabEdit const& edit,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string const scenePath = ResolveBotSceneFile(path, error);
  MOCHI_ERROR_RETURN(error, {});
  BotSceneComposeResults sceneComposeRes;
  BotScenePrefab const prefab = ComposeBotScenePrefab(scenePath, &sceneComposeRes, error);
  MOCHI_ERROR_RETURN(error, {});
  std::string sceneSpawnDetail;
  CheckSpawnable(sceneComposeRes, sceneSpawnDetail, error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("LoadBotScene: %s", sceneSpawnDetail.c_str());
    return {};
  }
  std::string const rootPath = GetBotSceneBaseRoot(
      scenePath, std::string_view(prefab.scene.baseScene.c_str(), prefab.scene.baseScene.size()));
  MOCHI_ERROR_IF(scene == nullptr, error, "LoadBotScene: scene must not be null");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(context == nullptr, error, "LoadBotScene: context must not be null");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(botsCtx == nullptr, error, "LoadBotScene: botsCtx must not be null");
  MOCHI_ERROR_RETURN(error, {});
  ValidateBotScenePrefab(prefab, error);
  CheckBotsDeclared(prefab, botsToInitialize, error);
  MOCHI_ERROR_RETURN(error, {});

  BotScene botScene;
  botScene.impl_->editBot = edit;
  botScene.impl_->scenePath = scenePath;
  PopulateCallerOwnedBotScene(
      *botScene.impl_,
      scene,
      prefab,
      rootPath,
      context,
      botsCtx,
      error,
      {},
      nullptr,
      botsToInitialize);
  MOCHI_ERROR_RETURN(error, {});
  return botScene;
}

BotScene superdex::robotics::LoadBotScene(
    Scene* scene,
    BotScenePrefab const& prefab,
    std::string_view rootPath,
    Span<std::string_view const> botsToInitialize,
    BotPrefabEdit const& edit,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(scene == nullptr, error, "LoadBotScene: scene must not be null");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(context == nullptr, error, "LoadBotScene: context must not be null");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(botsCtx == nullptr, error, "LoadBotScene: botsCtx must not be null");
  MOCHI_ERROR_RETURN(error, {});
  ValidateBotScenePrefab(prefab, error);
  CheckBotsDeclared(prefab, botsToInitialize, error);
  MOCHI_ERROR_RETURN(error, {});

  BotScene botScene;
  botScene.impl_->editBot = edit;
  PopulateCallerOwnedBotScene(
      *botScene.impl_,
      scene,
      prefab,
      std::string(rootPath),
      context,
      botsCtx,
      error,
      {},
      nullptr,
      botsToInitialize);
  MOCHI_ERROR_RETURN(error, {});
  return botScene;
}

BotScene superdex::robotics::LoadBotScene(
    Scene* scene,
    std::string_view path,
    Context* context,
    RoboticsContext* botsCtx,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(scene == nullptr, error, "LoadBotScene: scene must not be null");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(context == nullptr, error, "LoadBotScene: context must not be null");
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(botsCtx == nullptr, error, "LoadBotScene: botsCtx must not be null");
  MOCHI_ERROR_RETURN(error, {});

  // Load and validate through LoadBotScenePrefabFromFile, which also path-resolves the prefab
  // entries. An archive loads from, and takes its root from, its extracted copy.
  std::string const scenePath = ResolveBotSceneFile(path, error);
  MOCHI_ERROR_RETURN(error, {});
  BotSceneComposeResults sceneComposeRes;
  BotScenePrefab prefab = ComposeBotScenePrefab(scenePath, &sceneComposeRes, error);
  MOCHI_ERROR_RETURN(error, {});
  std::string sceneSpawnDetail;
  CheckSpawnable(sceneComposeRes, sceneSpawnDetail, error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("LoadBotScene: %s", sceneSpawnDetail.c_str());
    return {};
  }

  std::string const rootPath = GetBotSceneBaseRoot(
      scenePath, std::string_view(prefab.scene.baseScene.c_str(), prefab.scene.baseScene.size()));
  ValidateBotScenePrefab(prefab, error);
  MOCHI_ERROR_RETURN(error, {});

  BotScene botScene;
  botScene.impl_->scenePath = scenePath;
  PopulateCallerOwnedBotScene(
      *botScene.impl_, scene, prefab, rootPath, context, botsCtx, error, {}, nullptr, std::nullopt);
  MOCHI_ERROR_RETURN(error, {});
  return botScene;
}
