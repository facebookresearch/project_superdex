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

#include <mochi_core/utils/decomposition_utils.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/math_utils.h>
#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/scene/bot_task.h>
#include <superdex_robotics/utils/file_utils.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#if !MOCHI_USE_REFLECTION
#error Reflection is required for the mochi_bots library internals.
#endif

using namespace mochi;
using namespace superdex::robotics;

namespace superdex::robotics {

namespace {

/* @brief Resolve the spawn a criterion's task-object reference names.
 *
 * A reference is either a spawn name ("m8_knob") or a sub-actor address of one
 * ("m8_knob.knob" — an articulation link, or a companion actor of a multi-actor prefab). Only the
 * spawn part is checkable here: which sub-actors a prefab produces is not known until the task is
 * applied to a scene, matching how @ref SpawnEntry::prefabName is loosely bound. */
std::string_view SpawnOfTaskObjectRef(std::string_view ref) {
  auto const dot = ref.find('.');
  return dot == std::string_view::npos ? ref : ref.substr(0, dot);
}

/* @brief The spawn name @ref kExternalTaskObjectPrefix reserves: the prefix without its dot. */
constexpr std::string_view ExternalSpawnName() {
  return kExternalTaskObjectPrefix.substr(0, kExternalTaskObjectPrefix.size() - 1);
}

void ValidateTaskObjectRef(
    std::unordered_set<std::string> const& spawnNames,
    std::string_view fieldName,
    std::string_view value,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (value.empty()) {
    MOCHI_LOG_ERROR(
        "BotTaskPrefab: termination criterion %s is empty", std::string(fieldName).c_str());
    MOCHI_ERROR_IF(true, error, "BotTaskPrefab: termination criterion has an empty task object");
    return;
  }
  if (value.starts_with(kExternalTaskObjectPrefix)) {
    // Which scene objects exist is not known until the task is applied to a scene.
    if (SpawnOfTaskObjectRef(value.substr(kExternalTaskObjectPrefix.size())).empty()) {
      MOCHI_LOG_ERROR(
          "BotTaskPrefab: termination criterion %s names no scene object after '%s': '%s'",
          std::string(fieldName).c_str(),
          std::string(kExternalTaskObjectPrefix).c_str(),
          std::string(value).c_str());
      MOCHI_ERROR_IF(
          true, error, "BotTaskPrefab: termination criterion names an empty external object");
    }
    return;
  }
  auto const spawn = SpawnOfTaskObjectRef(value);
  if (spawnNames.find(std::string(spawn)) == spawnNames.end()) {
    MOCHI_LOG_ERROR(
        "BotTaskPrefab: termination criterion %s references unknown task object '%s'; prefix an "
        "object already in the scene with '%s'",
        std::string(fieldName).c_str(),
        std::string(value).c_str(),
        std::string(kExternalTaskObjectPrefix).c_str());
    MOCHI_ERROR_IF(
        true, error, "BotTaskPrefab: termination criterion references unknown task object");
  }
}

/* @brief Two references may not name the same BODY. Sub-actor addresses of the same spawn are
 * distinct bodies, so they are allowed — "m8_knob.knob" vs "m8_knob.screw" is a real comparison. */
void ValidateDistinct(std::string_view kind, std::string_view a, std::string_view b, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (a == b) {
    MOCHI_LOG_ERROR(
        "BotTaskPrefab: %s references the same task object '%s' on both sides",
        std::string(kind).c_str(),
        std::string(a).c_str());
    MOCHI_ERROR_IF(true, error, "BotTaskPrefab: criterion requires distinct task objects");
  }
}

real EvaluationRateS(TerminationCriterion const& criterion) {
  return std::visit([](auto const& c) { return c.evaluationRateS; }, criterion);
}

void ValidateEvaluationRate(std::string_view kind, real rateS, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!(rateS >= 0.0_r)) {
    MOCHI_LOG_ERROR("BotTaskPrefab: %s evaluationRateS must be >= 0", std::string(kind).c_str());
    MOCHI_ERROR_IF(true, error, "BotTaskPrefab: evaluationRateS must be >= 0");
  }
}

void ValidateCriterion(
    SphericalProximity const& c,
    std::unordered_set<std::string> const& spawnNames,
    Error& error) {
  ValidateTaskObjectRef(spawnNames, "taskObjectA", c.taskObjectA, error);
  ValidateTaskObjectRef(spawnNames, "taskObjectB", c.taskObjectB, error);
  ValidateDistinct("SphericalProximity", c.taskObjectA, c.taskObjectB, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      !(c.thresholdM >= 0.0_r), error, "BotTaskPrefab: SphericalProximity thresholdM must be >= 0");
  ValidateEvaluationRate("SphericalProximity", c.evaluationRateS, error);
}

void ValidateCriterion(
    RelativeBounds const& c,
    std::unordered_set<std::string> const& spawnNames,
    Error& error) {
  ValidateTaskObjectRef(spawnNames, "targetTaskObject", c.targetTaskObject, error);
  ValidateTaskObjectRef(spawnNames, "taskObject", c.taskObject, error);
  ValidateDistinct("RelativeBounds", c.targetTaskObject, c.taskObject, error);
  MOCHI_ERROR_RETURN(error);
  // Only absolute ranges are ordered. As offsets onto the target's box an inverted pair insets
  // that face, and whether it inverts the result depends on extents unknown until runtime.
  if (!c.useTargetBounds) {
    MOCHI_ERROR_IF(
        c.xRangeM[0] > c.xRangeM[1] || c.yRangeM[0] > c.yRangeM[1] || c.zRangeM[0] > c.zRangeM[1],
        error,
        "BotTaskPrefab: RelativeBounds range has min > max");
  }
  ValidateEvaluationRate("RelativeBounds", c.evaluationRateS, error);
}

void ValidateCriterion(
    AxisAlignment const& c,
    std::unordered_set<std::string> const& spawnNames,
    Error& error) {
  ValidateTaskObjectRef(spawnNames, "taskObjectA", c.taskObjectA, error);
  ValidateTaskObjectRef(spawnNames, "taskObjectB", c.taskObjectB, error);
  MOCHI_ERROR_RETURN(error);
  // Unlike the other two, the objects MAY coincide: aligning two axes of one body is meaningful.
  MOCHI_ERROR_IF(
      Dot(c.axisALocal, c.axisALocal) <= 0.0_r || Dot(c.axisBLocal, c.axisBLocal) <= 0.0_r,
      error,
      "BotTaskPrefab: AxisAlignment axes must be non-zero");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      !(c.maxErrorThreshold >= 0.0_r),
      error,
      "BotTaskPrefab: AxisAlignment maxErrorThreshold must be >= 0");
  ValidateEvaluationRate("AxisAlignment", c.evaluationRateS, error);
}

void ValidateCriterion(
    RingAround const& c,
    std::unordered_set<std::string> const& spawnNames,
    Error& error) {
  ValidateTaskObjectRef(spawnNames, "ringTaskObject", c.ringTaskObject, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      c.memberTaskObjects.empty(), error, "BotTaskPrefab: RingAround needs at least one member");
  std::unordered_set<std::string> members;
  for (DynamicString const& member : c.memberTaskObjects) {
    ValidateTaskObjectRef(spawnNames, "memberTaskObjects", member, error);
    ValidateDistinct("RingAround", c.ringTaskObject, member, error);
    MOCHI_ERROR_IF(
        !members.insert(std::string(member)).second,
        error,
        "BotTaskPrefab: RingAround names a member twice");
  }
  if (c.minMemberHeightM > 0.0_r) {
    ValidateTaskObjectRef(
        spawnNames, "heightReferenceTaskObject", c.heightReferenceTaskObject, error);
  }
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      Dot(c.memberAxisLocal, c.memberAxisLocal) <= 0.0_r,
      error,
      "BotTaskPrefab: RingAround memberAxisLocal must be non-zero");
  MOCHI_ERROR_IF(
      !(c.endMarginM >= 0.0_r) || !(c.maxStrain >= 0.0_r) || !(c.togetherM >= 0.0_r) ||
          !(c.maxNodeDistanceM >= 0.0_r) || !(c.maxRingDistanceM >= 0.0_r) ||
          !(c.minMemberHeightM >= 0.0_r),
      error,
      "BotTaskPrefab: RingAround distances and maxStrain must be >= 0");
  MOCHI_ERROR_IF(
      c.togetherM > 0.0_r && c.memberTaskObjects.size() < 2,
      error,
      "BotTaskPrefab: RingAround togetherM needs at least two members");
  ValidateEvaluationRate("RingAround", c.evaluationRateS, error);
}

void ValidateCriterion(
    Group const& c,
    std::unordered_set<std::string> const& spawnNames,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(c.criteria.empty(), error, "BotTaskPrefab: Group has no criteria");
  for (LeafCriterion const& leaf : c.criteria) {
    std::visit([&](auto const& l) { ValidateCriterion(l, spawnNames, error); }, leaf);
    MOCHI_ERROR_RETURN(error);
    // The group decides when its leaves are evaluated and latches their combined result.
    MOCHI_ERROR_IF(
        std::visit([](auto const& l) { return l.latch; }, leaf),
        error,
        "BotTaskPrefab: a criterion inside a Group cannot latch; latch the Group");
  }
  ValidateEvaluationRate("Group", c.evaluationRateS, error);
}

/* @brief Validate one criteria group. @p path names it in messages (`success`,
 * `interimCriteria.lid_open`); @p interimKey is its key in @p interim, empty for an outcome. */
void ValidateCriteriaGroup(
    std::string_view path,
    std::string_view interimKey,
    CriteriaGroup const& group,
    CriteriaGroupMap const& interim,
    std::unordered_set<std::string> const& spawnNames,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!IsAuthored(group)) {
    return;
  }
  std::string const pathStr(path);
  if (!group.latchGroup && interimKey.empty()) {
    MOCHI_LOG_ERROR(
        "BotTaskPrefab: terminationCriteria.%s ends the episode, so it cannot set latchGroup false",
        pathStr.c_str());
    MOCHI_ERROR_IF(true, error, "BotTaskPrefab: success and failure must latch");
    return;
  }
  if (!(group.validationTimeS >= 0.0_r)) {
    MOCHI_LOG_ERROR(
        "BotTaskPrefab: terminationCriteria.%s.validationTimeS must be >= 0", pathStr.c_str());
    MOCHI_ERROR_IF(true, error, "BotTaskPrefab: validationTimeS must be >= 0");
    return;
  }
  std::unordered_set<std::string_view> seen;
  for (DynamicString const& prerequisite : group.prerequisiteCriteria) {
    std::string_view const prerequisiteKey = prerequisite;
    auto const it = interim.find(prerequisite);
    char const* problem = nullptr;
    if (prerequisiteKey == interimKey) {
      problem = "names its own group";
    } else if (!seen.insert(prerequisiteKey).second) {
      problem = "is listed twice";
    } else if (it == interim.end() || !IsAuthored(it->second)) {
      problem = "names no authored interim criteria";
    }
    if (problem != nullptr) {
      MOCHI_LOG_ERROR(
          "BotTaskPrefab: terminationCriteria.%s prerequisite criteria '%s' %s",
          pathStr.c_str(),
          prerequisite.c_str(),
          problem);
      MOCHI_ERROR_IF(true, error, "BotTaskPrefab: invalid prerequisite criteria");
      return;
    }
  }
  real slowestRateS = 0.0_r;
  for (auto const& criterion : group.criteria) {
    std::visit([&](auto const& c) { ValidateCriterion(c, spawnNames, error); }, criterion);
    MOCHI_ERROR_RETURN(error);
    slowestRateS = std::max(slowestRateS, EvaluationRateS(criterion));
  }
  if (group.validationTimeS > 0.0_r && slowestRateS > group.validationTimeS) {
    MOCHI_LOG_WARNING(
        "BotTaskPrefab: terminationCriteria.%s.validationTimeS (%g s) is shorter than a "
        "criterion's evaluationRateS (%g s), so the dwell elapses before that criterion is "
        "evaluated again",
        pathStr.c_str(),
        static_cast<double>(group.validationTimeS),
        static_cast<double>(slowestRateS));
  }
}

/* @brief The keys of the authored groups of @p interim, ordered so that every group follows its
 * prerequisites; ties are broken by key. Groups on a prerequisite cycle, or gated by one, are left
 * out, so a result shorter than the number of authored groups means there is a cycle. Prerequisites
 * that name unauthored or unknown groups are ignored here; @ref ValidateCriteriaGroup rejects them.
 */
std::vector<std::string_view> OrderInterimCriteria(CriteriaGroupMap const& interim) {
  std::vector<std::string_view> keys;
  for (auto const& [key, group] : interim) {
    if (IsAuthored(group)) {
      keys.push_back(key);
    }
  }
  std::ranges::sort(keys);

  // Kahn's algorithm: repeatedly take the first group, by key, whose prerequisites are all placed.
  std::vector<std::string_view> ordered;
  std::unordered_set<std::string_view> placed;
  std::vector<bool> done(keys.size(), false);
  bool progressed = true;
  while (progressed) {
    progressed = false;
    for (size_t i = 0; i < keys.size(); ++i) {
      if (done[i]) {
        continue;
      }
      auto const& prerequisites = interim.find(DynamicString(keys[i]))->second.prerequisiteCriteria;
      bool const ready = std::ranges::all_of(prerequisites, [&](DynamicString const& p) {
        auto const it = interim.find(p);
        return placed.contains(std::string_view(p)) || it == interim.end() ||
            !IsAuthored(it->second);
      });
      if (ready) {
        ordered.push_back(keys[i]);
        placed.insert(keys[i]);
        done[i] = true;
        progressed = true;
        break;
      }
    }
  }
  return ordered;
}

void ValidateTerminationCriteria(
    TerminationCriteria const& criteria,
    std::unordered_set<std::string> const& spawnNames,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  CriteriaGroupMap const& interim = criteria.interimCriteria;
  ValidateCriteriaGroup("success", {}, criteria.success, interim, spawnNames, error);
  ValidateCriteriaGroup("failure", {}, criteria.failure, interim, spawnNames, error);
  size_t authored = 0;
  for (auto const& [key, group] : interim) {
    std::string_view const keyView = key;
    MOCHI_ERROR_IF(
        keyView.empty() || keyView == "success" || keyView == "failure",
        error,
        "BotTaskPrefab: an interim criteria key is empty, `success` or `failure`");
    ValidateCriteriaGroup(
        "interimCriteria." + std::string(keyView), keyView, group, interim, spawnNames, error);
    MOCHI_ERROR_RETURN(error);
    authored += IsAuthored(group) ? 1 : 0;
  }
  MOCHI_ERROR_IF(
      OrderInterimCriteria(interim).size() != authored,
      error,
      "BotTaskPrefab: terminationCriteria prerequisite criteria form a cycle");
}

void ValidateRandomization(SpawnEntry const& spawn, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (spawn.randomization.empty()) {
    return;
  }
  // The DR keys embed the spawn name and DR class as path segments.
  MOCHI_ERROR_IF(
      std::string_view(spawn.name).find('/') != std::string_view::npos,
      error,
      "BotTaskPrefab: a randomized spawn's name may not contain '/'");
  MOCHI_ERROR_RETURN(error);
  int poseCount = 0;
  int selectionCount = 0;
  for (auto const& randomization : spawn.randomization) {
    if (auto const* pose = std::get_if<PoseRandomization>(&randomization)) {
      ++poseCount;
      std::string_view const drClass = pose->domainRandomizationClass;
      MOCHI_ERROR_IF(
          drClass.empty() || drClass.find('/') != std::string_view::npos,
          error,
          "BotTaskPrefab: PoseRandomization needs a domainRandomizationClass without '/'");
      MOCHI_ERROR_RETURN(error);
    } else if (auto const* selection = std::get_if<PrefabSelection>(&randomization)) {
      ++selectionCount;
      MOCHI_ERROR_IF(
          selection->prefabNames.empty() && selection->candidates.empty() &&
              selection->candidateSet.empty(),
          error,
          "BotTaskPrefab: PrefabSelection needs prefabNames, candidates, or candidateSet");
      MOCHI_ERROR_RETURN(error);
      MOCHI_ERROR_IF(
          !selection->candidateSet.empty() &&
              (!selection->prefabNames.empty() || !selection->candidates.empty()),
          error,
          "BotTaskPrefab: PrefabSelection candidateSet may not be combined with prefabNames or "
          "candidates");
      MOCHI_ERROR_RETURN(error);
      std::unordered_set<std::string_view> seenNames;
      for (auto const& prefabName : selection->prefabNames) {
        MOCHI_ERROR_IF(
            prefabName.empty() || !seenNames.insert(std::string_view(prefabName)).second,
            error,
            "BotTaskPrefab: PrefabSelection prefab names must be non-empty and distinct");
        MOCHI_ERROR_RETURN(error);
      }
      std::unordered_set<std::string_view> seenCandidates;
      for (auto const& candidate : selection->candidates) {
        std::string_view const candName = candidate.prefabName;
        MOCHI_ERROR_IF(
            candName.empty() || !seenCandidates.insert(candName).second,
            error,
            "BotTaskPrefab: PrefabSelection candidate prefab names must be non-empty and distinct");
        MOCHI_ERROR_RETURN(error);
        MOCHI_ERROR_IF(
            !seenNames.empty() && !seenNames.contains(candName),
            error,
            "BotTaskPrefab: PrefabSelection candidate prefabName must appear in prefabNames");
        MOCHI_ERROR_RETURN(error);
        std::string_view const candPose = candidate.poseClass;
        MOCHI_ERROR_IF(
            candPose.find('/') != std::string_view::npos,
            error,
            "BotTaskPrefab: PrefabCandidate poseClass may not contain '/'");
        MOCHI_ERROR_RETURN(error);
      }
    }
  }
  if (poseCount > 1 || selectionCount > 1) {
    MOCHI_LOG_ERROR(
        "BotTaskPrefab: spawn '%s' declares more than one randomization of a type",
        spawn.name.c_str());
    MOCHI_ERROR_IF(true, error, "BotTaskPrefab: at most one randomization of each type per spawn");
  }
}

} // namespace

void ValidateBotTaskPrefab(BotTaskPrefab const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);

  MOCHI_ERROR_IF(params.physicsHz < 0, error, "BotTaskPrefab: physicsHz is negative");
  MOCHI_ERROR_IF(
      !(params.timeLimitS >= 0.0_r) || !std::isfinite(params.timeLimitS),
      error,
      "BotTaskPrefab: timeLimitS is negative or not finite");
  MOCHI_ERROR_RETURN(error);

  std::unordered_set<std::string> spawnNames;
  std::unordered_map<std::string, std::string> nameToParent;
  for (auto const& spawn : params.resetState) {
    MOCHI_ERROR_IF(spawn.name.empty(), error, "BotTaskPrefab: spawn entry has empty name");
    MOCHI_ERROR_RETURN(error);
    if (std::string_view(spawn.name) == kTaskRootParentName) {
      MOCHI_LOG_ERROR(
          "BotTaskPrefab: spawn name '%s' is reserved for the task root frame", spawn.name.c_str());
      MOCHI_ERROR_IF(true, error, "BotTaskPrefab: spawn name conflicts with reserved task_root");
      return;
    }
    MOCHI_ERROR_IF(
        std::string_view(spawn.name) == ExternalSpawnName(),
        error,
        "BotTaskPrefab: spawn name 'external' is reserved for references to scene objects");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        spawn.prefabName.empty(), error, "BotTaskPrefab: spawn entry has empty prefabName");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        !spawnNames.insert(std::string(spawn.name)).second,
        error,
        "BotTaskPrefab: duplicate spawn name");
    MOCHI_ERROR_RETURN(error);
    ValidateRandomization(spawn, error);
    MOCHI_ERROR_RETURN(error);
    nameToParent.emplace(std::string(spawn.name), std::string(spawn.parent));
  }

  // Validate parent references and reject cycles. Each spawn has at most one
  // parent, so cycles can only show up as a closed chain — walk the chain from
  // each spawn until we hit the root (empty / "task_root"), bail on revisit.
  for (auto const& spawn : params.resetState) {
    std::unordered_set<std::string> visited;
    visited.insert(std::string(spawn.name));
    std::string_view current = spawn.parent;
    while (!current.empty() && current != kTaskRootParentName) {
      if (spawnNames.find(std::string(current)) == spawnNames.end()) {
        MOCHI_LOG_ERROR(
            "BotTaskPrefab: spawn '%s' references unknown parent '%s'",
            spawn.name.c_str(),
            std::string(current).c_str());
        MOCHI_ERROR_IF(true, error, "BotTaskPrefab: spawn references unknown parent");
        return;
      }
      if (!visited.insert(std::string(current)).second) {
        MOCHI_LOG_ERROR("BotTaskPrefab: parent cycle involving spawn '%s'", spawn.name.c_str());
        MOCHI_ERROR_IF(true, error, "BotTaskPrefab: parent cycle");
        return;
      }
      current = nameToParent.at(std::string(current));
    }
  }

  ValidateTerminationCriteria(params.terminationCriteria, spawnNames, error);
}

/* LEGACY ONLY: older tasks named the reset-state entries `spawns` (captured by
 * BotTaskPrefab::_legacySpawns). Move them into resetState and clear the legacy field so a re-save
 * emits only resetState. A file carrying both keys is ambiguous and rejected rather than merged.
 * Remove together with the legacy field. */
static void ApplyLegacySpawns(BotTaskPrefab& params, Error& error) {
  if (params._legacySpawns.empty()) {
    return;
  }
  MOCHI_ERROR_IF(
      !params.resetState.empty(),
      error,
      "BotTaskPrefab: declares both `resetState` and the legacy `spawns`; keep only `resetState`");
  MOCHI_ERROR_RETURN(error);
  params.resetState = std::move(params._legacySpawns);
  params._legacySpawns.clear();
}

/* LEGACY ONLY: older tasks named a pose DR class in a flat `domainRandomizationClass` key
 * (captured by SpawnEntry::_legacyDomainRandomizationClass). Fold it into a PoseRandomization
 * entry and clear it so a re-save emits only `randomization`. An entry carrying both is ambiguous
 * and rejected rather than merged. Remove together with the legacy field. */
static void ApplyLegacyDomainRandomizationClasses(BotTaskPrefab& params, Error& error) {
  for (auto& spawn : params.resetState) {
    if (spawn._legacyDomainRandomizationClass.empty()) {
      continue;
    }
    bool const hasPose = std::ranges::any_of(spawn.randomization, [](auto const& randomization) {
      return std::holds_alternative<PoseRandomization>(randomization);
    });
    MOCHI_ERROR_IF(
        hasPose,
        error,
        "BotTaskPrefab: a spawn declares both a PoseRandomization and the legacy "
        "`domainRandomizationClass`; keep only the PoseRandomization");
    MOCHI_ERROR_RETURN(error);
    spawn.randomization.push_back(
        PoseRandomization{std::move(spawn._legacyDomainRandomizationClass)});
    spawn._legacyDomainRandomizationClass = {};
  }
}

/* LEGACY ONLY: older tasks stored a spawn's pose as separate flat "translation"/"rotation" keys
 * (captured by SpawnEntry::_legacyTranslation/_legacyRotation during reflection). Fold those into
 * parentFromSpawn when it was not explicitly provided, then clear the legacy fields so a re-save
 * emits only parentFromSpawn. Remove together with the legacy fields on SpawnEntry. */
static void ApplyLegacySpawnTransforms(BotTaskPrefab& params) {
  for (auto& spawn : params.resetState) {
    TransformRT legacyTransform;
    legacyTransform.SetTranslation(spawn._legacyTranslation);
    legacyTransform.SetRotation(spawn._legacyRotation);
    // Only fold a real legacy pose, and never override an explicitly-provided parentFromSpawn.
    if (!(legacyTransform == TransformRT{}) && spawn.parentFromSpawn == TransformRT{}) {
      spawn.parentFromSpawn = legacyTransform;
    }
    spawn._legacyTranslation = {};
    spawn._legacyRotation = {};
  }
}

BotTaskPrefab LoadBotTaskPrefabFromFile(std::string_view requestedPath, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string const pathStr = RemapBotFilePath(requestedPath, error);
  MOCHI_ERROR_RETURN(error, {});
  std::string_view const path(pathStr);

  MOCHI_ERROR_IF(!IsBotTaskPath(path), error, "Unsupported file format; expected .superdex_task");
  MOCHI_ERROR_RETURN(error, {});

  // allowPartial: optional fields (e.g. parentFromSpawn) keep their defaults when omitted instead
  // of failing the load.
  auto params = LoadParamsFromFile<BotTaskPrefab>(path, error, /*allowPartial=*/true);
  MOCHI_ERROR_RETURN(error, {});

  // LEGACY: fold the old `spawns` key into resetState, then each entry's old flat
  // translation/rotation into parentFromSpawn and old flat DR class into a PoseRandomization.
  ApplyLegacySpawns(params, error);
  MOCHI_ERROR_RETURN(error, {});
  ApplyLegacySpawnTransforms(params);
  ApplyLegacyDomainRandomizationClasses(params, error);
  MOCHI_ERROR_RETURN(error, {});

  ValidateBotTaskPrefab(params, error);
  MOCHI_ERROR_RETURN(error, {});

  return params;
}

BotTask::BotTask() : _prefab(std::make_unique<BotTaskPrefab>()) {}
BotTask::BotTask(BotTaskPrefab prefab)
    : _prefab(std::make_unique<BotTaskPrefab>(std::move(prefab))) {}
BotTask::~BotTask() = default;
BotTask::BotTask(BotTask&&) noexcept = default;
BotTask& BotTask::operator=(BotTask&&) noexcept = default;

BotTaskPrefab const& BotTask::GetPrefab() const {
  return *_prefab;
}

BotTask LoadBotTask(std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotTaskPrefab prefab = LoadBotTaskPrefabFromFile(path, error);
  MOCHI_ERROR_RETURN(error, {});
  return BotTask(std::move(prefab));
}

DynamicString SpawnPoseDRKey(
    std::string_view spawnName,
    std::string_view domainRandomizationClass) {
  std::string key = "dr/spawn/";
  key.append(spawnName).append("/").append(domainRandomizationClass).append("/pose");
  return DynamicString(std::string_view(key));
}

DynamicString SpawnPrefabDRKey(std::string_view spawnName) {
  std::string key = "dr/spawn/";
  key.append(spawnName).append("/prefab");
  return DynamicString(std::string_view(key));
}

DynamicString GetPoseRandomizationClass(SpawnEntry const& entry) {
  for (auto const& randomization : entry.randomization) {
    if (auto const* pose = std::get_if<PoseRandomization>(&randomization)) {
      return pose->domainRandomizationClass;
    }
  }
  return {};
}

DynamicArray<DynamicString> GetPrefabSelection(SpawnEntry const& entry) {
  for (auto const& randomization : entry.randomization) {
    if (auto const* selection = std::get_if<PrefabSelection>(&randomization)) {
      if (!selection->prefabNames.empty()) {
        return selection->prefabNames;
      }
      DynamicArray<DynamicString> names;
      names.reserve(selection->candidates.size());
      for (auto const& candidate : selection->candidates) {
        names.push_back(candidate.prefabName);
      }
      return names;
    }
  }
  return {};
}

PrefabSelectionMode GetPrefabSelectionMode(SpawnEntry const& entry) {
  for (auto const& randomization : entry.randomization) {
    if (auto const* selection = std::get_if<PrefabSelection>(&randomization)) {
      return selection->mode;
    }
  }
  return PrefabSelectionMode::PerEnv;
}

DynamicArray<PrefabCandidate> GetPrefabSelectionCandidates(SpawnEntry const& entry) {
  for (auto const& randomization : entry.randomization) {
    if (auto const* selection = std::get_if<PrefabSelection>(&randomization)) {
      return selection->candidates;
    }
  }
  return {};
}

DynamicString GetPrefabSelectionCandidateSet(SpawnEntry const& entry) {
  for (auto const& randomization : entry.randomization) {
    if (auto const* selection = std::get_if<PrefabSelection>(&randomization)) {
      return selection->candidateSet;
    }
  }
  return {};
}

void ExpandPrefabCandidateSets(BotTaskPrefab& task, BotScenePrefab const& scene, Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (SpawnEntry& entry : task.resetState) {
    for (SpawnRandomization& randomization : entry.randomization) {
      auto* const selection = std::get_if<PrefabSelection>(&randomization);
      if (selection == nullptr || selection->candidateSet.empty()) {
        continue;
      }
      MOCHI_ERROR_IF(
          !selection->prefabNames.empty() || !selection->candidates.empty(),
          error,
          "PrefabSelection: candidateSet may not be combined with prefabNames or candidates");
      MOCHI_ERROR_RETURN(error);
      std::string_view const setName = selection->candidateSet;
      PrefabCandidateSet const* matched = nullptr;
      for (PrefabCandidateSet const& set : scene.prefabCandidateSets) {
        if (std::string_view(set.name) == setName) {
          matched = &set;
          break;
        }
      }
      MOCHI_ERROR_IF(
          matched == nullptr || matched->candidates.empty(),
          error,
          "PrefabSelection: unknown or empty scene candidateSet");
      MOCHI_ERROR_RETURN(error);
      selection->candidates = matched->candidates;
      selection->candidateSet.clear();
    }
  }
}

uint64_t ComputeTaskEpisodeSeed(BotTaskPrefab const& task) {
  std::string key;
  auto addText = [&key](std::string_view text) {
    key.append(text);
    key.push_back('\x1f');
  };
  // Bit patterns rather than printed numbers: equal tasks hash equally on every platform.
  auto addReal = [&key](real value) {
    auto const bits = std::bit_cast<uint64_t>(static_cast<double>(value));
    for (int shift = 60; shift >= 0; shift -= 4) {
      key.push_back("0123456789abcdef"[(bits >> shift) & 0xf]);
    }
    key.push_back('\x1f');
  };
  for (auto const& entry : task.resetState) {
    addText(entry.name);
    addText(entry.prefabName);
    addText(entry.parent);
    Real3 const t = entry.parentFromSpawn.GetTranslation();
    Real4 const q = entry.parentFromSpawn.GetRotation().ToReal4();
    for (real const value : {t[0], t[1], t[2], q[0], q[1], q[2], q[3]}) {
      addReal(value);
    }
    addText(GetPoseRandomizationClass(entry));
    for (auto const& prefab : GetPrefabSelection(entry)) {
      addText(prefab);
    }
    if (DynamicString const setName = GetPrefabSelectionCandidateSet(entry); !setName.empty()) {
      addText(setName);
    }
    for (auto const& cand : GetPrefabSelectionCandidates(entry)) {
      addText(cand.prefabName);
      if (cand.parentFromSpawn.has_value()) {
        Real3 const ct = cand.parentFromSpawn->GetTranslation();
        Real4 const cq = cand.parentFromSpawn->GetRotation().ToReal4();
        for (real const value : {ct[0], ct[1], ct[2], cq[0], cq[1], cq[2], cq[3]}) {
          addReal(value);
        }
      }
      if (!cand.poseClass.empty()) {
        addText(cand.poseClass);
      }
      if (cand.objectFrame.has_value()) {
        for (real const value :
             {(*cand.objectFrame)[0], (*cand.objectFrame)[1], (*cand.objectFrame)[2]}) {
          addReal(value);
        }
      }
    }
    if (GetPrefabSelectionMode(entry) == PrefabSelectionMode::PerEpisode) {
      addText("PerEpisode");
    }
    key.push_back('\x1e');
  }
  return Derive(0, key);
}

namespace {

/* Below this an offset quaternion has no direction to renormalize to. Matches the Python
 * DR pipeline's reference implementation. */
constexpr real kOffsetQuaternionNormEpsilon = 1e-12_r;

/* @brief Apply a `[tx, ty, tz, qx, qy, qz, qw]` offset in the parent's frame: translation added,
 * rotation renormalized and pre-multiplied. The norm is an explicit fixed-order sum of squares, as
 * in the Python DR pipeline's pose-offset reference, so both stay bit-for-bit on its goldens. */
TransformRT
ApplyPoseOffset(TransformRT const& parentFromSpawn, DREpisodeEntry const& offset, Error& error) {
  MOCHI_ERROR_IF(
      offset.value.size() != 7,
      error,
      "ResolveResetState: a spawn pose value must be [tx, ty, tz, qx, qy, qz, qw]");
  MOCHI_ERROR_RETURN(error, parentFromSpawn);
  real const qx = offset.value[3];
  real const qy = offset.value[4];
  real const qz = offset.value[5];
  real const qw = offset.value[6];
  real const norm = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  MOCHI_ERROR_IF(
      !(norm >= kOffsetQuaternionNormEpsilon),
      error,
      "ResolveResetState: a spawn pose value carries a degenerate rotation");
  MOCHI_ERROR_RETURN(error, parentFromSpawn);
  Quaternion const rotation(qx / norm, qy / norm, qz / norm, qw / norm);
  Real3 const translation{offset.value[0], offset.value[1], offset.value[2]};
  return TransformRT(
      rotation * parentFromSpawn.GetRotation(), parentFromSpawn.GetTranslation() + translation);
}

/* @brief The candidate a `[index]` prefab value selects. */
DynamicString
SelectPrefab(PrefabSelection const& selection, DREpisodeEntry const& index, Error& error) {
  size_t const count =
      !selection.prefabNames.empty() ? selection.prefabNames.size() : selection.candidates.size();
  bool const valid = index.value.size() == 1 && index.value[0] >= 0.0_r &&
      std::floor(index.value[0]) == index.value[0] && index.value[0] < static_cast<real>(count);
  MOCHI_ERROR_IF(
      !valid,
      error,
      "ResolveResetState: a spawn prefab value must be an index into its PrefabSelection");
  MOCHI_ERROR_RETURN(error, {});
  auto const idx = static_cast<size_t>(index.value[0]);
  return !selection.prefabNames.empty() ? selection.prefabNames[idx]
                                        : selection.candidates[idx].prefabName;
}

PrefabCandidate const* FindCandidate(
    PrefabSelection const& selection,
    std::string_view prefabName) {
  for (auto const& cand : selection.candidates) {
    if (std::string_view(cand.prefabName) == prefabName) {
      return &cand;
    }
  }
  return nullptr;
}

} // namespace

TransformRT ComputeWorldFromTask(BaseSceneParams const& scene, BotTaskPrefab const& task) {
  if (!scene.taskRoot.has_value()) {
    return TransformRT::Identity();
  }
  return *scene.taskRoot * task.taskRootOffset.value_or(TransformRT::Identity());
}

DynamicArray<ResolvedSpawn> ResolveResetState(
    BotTaskPrefab const& task,
    DynamicArray<DREpisodeEntry> const& values,
    Error& error) {
  return ResolveResetState(task, values, TransformRT::Identity(), error);
}

DynamicArray<ResolvedSpawn> ResolveResetState(
    BotTaskPrefab const& task,
    DynamicArray<DREpisodeEntry> const& values,
    TransformRT const& worldFromTask,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::unordered_map<std::string_view, DREpisodeEntry const*> valueByKey;
  for (auto const& value : values) {
    valueByKey.emplace(std::string_view(value.key), &value);
  }
  auto const valueOf = [&](DynamicString const& key) -> DREpisodeEntry const* {
    auto const it = valueByKey.find(std::string_view(key));
    return it == valueByKey.end() ? nullptr : it->second;
  };

  // Each entry's own randomized state, in declaration order.
  std::vector<ResolvedSpawn> entries;
  entries.reserve(task.resetState.size());
  for (auto const& spawn : task.resetState) {
    ResolvedSpawn& entry = entries.emplace_back();
    entry.name = spawn.name;
    entry.prefabName = spawn.prefabName;
    entry.parent = spawn.parent;
    entry.parentFromSpawn = spawn.parentFromSpawn;
    // Resolve PrefabSelection first so candidate-specific parentFromSpawn and poseClass take effect
    // before PoseRandomization applies the pose offset.
    DynamicString poseClassOverride;
    for (auto const& randomization : spawn.randomization) {
      if (auto const* selection = std::get_if<PrefabSelection>(&randomization)) {
        if (auto const* index = valueOf(SpawnPrefabDRKey(spawn.name))) {
          entry.prefabName = SelectPrefab(*selection, *index, error);
          MOCHI_ERROR_RETURN(error, {});
        }
        if (auto const* cand = FindCandidate(*selection, std::string_view(entry.prefabName))) {
          if (cand->parentFromSpawn.has_value()) {
            entry.parentFromSpawn = *cand->parentFromSpawn;
          }
          if (!cand->poseClass.empty()) {
            poseClassOverride = cand->poseClass;
          }
        }
      }
    }
    if (!poseClassOverride.empty()) {
      if (auto const* offset = valueOf(SpawnPoseDRKey(spawn.name, poseClassOverride))) {
        entry.parentFromSpawn = ApplyPoseOffset(entry.parentFromSpawn, *offset, error);
        MOCHI_ERROR_RETURN(error, {});
      }
    } else {
      for (auto const& randomization : spawn.randomization) {
        if (auto const* pose = std::get_if<PoseRandomization>(&randomization)) {
          if (auto const* offset =
                  valueOf(SpawnPoseDRKey(spawn.name, pose->domainRandomizationClass))) {
            entry.parentFromSpawn = ApplyPoseOffset(entry.parentFromSpawn, *offset, error);
          }
        }
        MOCHI_ERROR_RETURN(error, {});
      }
    }
  }

  // Compose through the parent chain in repeated passes; a child later in the list resolves in the
  // same pass as its parent, so the order matches the Unreal loader's.
  std::unordered_map<std::string, TransformRT> worldByName;
  std::vector<bool> placed(entries.size(), false);
  DynamicArray<ResolvedSpawn> resolved;
  resolved.reserve(entries.size());
  while (resolved.size() < entries.size()) {
    size_t const before = resolved.size();
    for (size_t i = 0; i < entries.size(); ++i) {
      if (placed[i]) {
        continue;
      }
      ResolvedSpawn& entry = entries[i];
      std::string_view const parent = entry.parent;
      TransformRT worldFromParent = worldFromTask;
      if (!parent.empty() && parent != kTaskRootParentName) {
        auto const it = worldByName.find(std::string(parent));
        if (it == worldByName.end()) {
          continue;
        }
        worldFromParent = it->second;
      }
      entry.worldFromSpawn = worldFromParent * entry.parentFromSpawn;
      worldByName.emplace(std::string(entry.name), entry.worldFromSpawn);
      placed[i] = true;
      resolved.push_back(entry);
    }
    MOCHI_ERROR_IF(
        resolved.size() == before,
        error,
        "ResolveResetState: a spawn's parent does not resolve (unknown name or cycle)");
    MOCHI_ERROR_RETURN(error, {});
  }
  return resolved;
}

} // namespace superdex::robotics

namespace superdex::robotics {

namespace {

/* Guards the divide when an authored axis is not unit length. The validator rejects a strictly
 * zero axis, so this only rescues near-zero ones. */
Real3 NormalizedOrZero(Real3 const& v) {
  real const norm = std::sqrt(Dot(v, v));
  return norm > 0.0_r ? Real3{v[0] / norm, v[1] / norm, v[2] / norm} : Real3{};
}

bool CompareProximity(ProximityComparator comparator, real distance, real threshold) {
  switch (comparator) {
    case ProximityComparator::LessThan:
      return distance < threshold;
    case ProximityComparator::LessEqual:
      return distance <= threshold;
    case ProximityComparator::GreaterThan:
      return distance > threshold;
    case ProximityComparator::GreaterEqual:
      return distance >= threshold;
  }
  return false;
}

bool EvaluateOne(SphericalProximity const& c, TaskObjectPoseLookup const& poseLookup) {
  auto const a = poseLookup(c.taskObjectA);
  auto const b = poseLookup(c.taskObjectB);
  if (!a.has_value() || !b.has_value()) {
    return false;
  }
  if (c.horizontal) {
    Real3 const offset = a->position - b->position;
    return CompareProximity(
        c.comparator, std::sqrt(offset[0] * offset[0] + offset[1] * offset[1]), c.thresholdM);
  }
  Real3 const delta = a->position - b->position;
  return CompareProximity(c.comparator, std::sqrt(Dot(delta, delta)), c.thresholdM);
}

bool EvaluateOne(RelativeBounds const& c, TaskObjectPoseLookup const& poseLookup) {
  auto const target = poseLookup(c.targetTaskObject);
  auto const object = poseLookup(c.taskObject);
  if (!target.has_value() || !object.has_value()) {
    return false;
  }
  Real3 lo{c.xRangeM[0], c.yRangeM[0], c.zRangeM[0]};
  Real3 hi{c.xRangeM[1], c.yRangeM[1], c.zRangeM[1]};
  if (c.useTargetBounds) {
    // Before the comparator, so a target carrying no box cannot report Outside.
    if (!target->localBounds.has_value()) {
      return false;
    }
    lo = lo + target->localBounds->GetMin();
    hi = hi + target->localBounds->GetMax();
  }
  // Into the target's local frame, so the box travels with it.
  Real3 const local = target->rotation.GetConjugate() * (object->position - target->position);
  bool const inside = local[0] >= lo[0] && local[0] <= hi[0] && local[1] >= lo[1] &&
      local[1] <= hi[1] && local[2] >= lo[2] && local[2] <= hi[2];
  switch (c.comparator) {
    case BoundsComparator::Inside:
      return inside;
    case BoundsComparator::Outside:
      return !inside;
  }
  return false;
}

bool EvaluateOne(AxisAlignment const& c, TaskObjectPoseLookup const& poseLookup) {
  auto const a = poseLookup(c.taskObjectA);
  auto const b = poseLookup(c.taskObjectB);
  if (!a.has_value() || !b.has_value()) {
    return false;
  }
  Real3 const axisAWorld = NormalizedOrZero(a->rotation * c.axisALocal);
  Real3 const axisBWorld = NormalizedOrZero(b->rotation * c.axisBLocal);
  real const cosAngle = Dot(axisAWorld, axisBWorld);
  if (c.perpendicular) {
    return std::abs(cosAngle) < c.maxErrorThreshold;
  }
  // 1 - cos(angle): 0 when parallel, 2 when antiparallel. Deliberately NOT symmetric about
  // antiparallel — an axis pointing the wrong way is not aligned.
  return (1.0_r - cosAngle) < c.maxErrorThreshold;
}

/* @brief The plane that best fits a ring's nodes: through their centroid, normal to the direction
 * in which they spread least, with two axes in the plane. */
struct RingPlane {
  Real3 centroid;
  Real3 normal;
  Real3 axisU;
  Real3 axisV;
};

std::optional<RingPlane> FitRingPlane(Span<Real3 const> ring) {
  Real3 centroid{};
  for (Real3 const& node : ring) {
    centroid += node;
  }
  centroid = centroid * (1.0_r / static_cast<real>(ring.size()));
  Matrix3x3r spread{};
  for (Real3 const& node : ring) {
    Real3 const d = node - centroid;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        spread[i][j] += d[i] * d[j];
      }
    }
  }
  Real3 eigenvalues;
  Matrix3x3r eigenvectors; // One per row.
  AnalyticalEigendecompSym(spread, eigenvalues, &eigenvectors, /*transpose=*/true);
  Real3 const normal = NormalizedOrZero(eigenvectors[ArgMin(eigenvalues)]);
  if (Dot(normal, normal) <= 0.0_r) {
    return std::nullopt;
  }
  Real3 const axisU = NormalizedOrZero(OrthogonalVector(normal));
  return RingPlane{centroid, normal, axisU, Cross(normal, axisU)};
}

/* @brief How many times the ring, seen along its plane's normal, winds around @p point. */
int WindingNumber(Span<Real3 const> ring, RingPlane const& plane, Real3 const& point) {
  auto const angle = [&](Real3 const& node) {
    Real3 const d = node - point;
    return std::atan2(Dot(d, plane.axisV), Dot(d, plane.axisU));
  };
  real constexpr kTurn = 2.0_r * kPI;
  real turned = 0.0_r;
  real previous = angle(ring[ring.size() - 1]);
  for (Real3 const& node : ring) {
    real const current = angle(node);
    turned += std::remainder(current - previous, kTurn);
    previous = current;
  }
  return static_cast<int>(std::lround(turned / kTurn));
}

real PolylineLength(Span<Real3 const> line) {
  real length = 0.0_r;
  for (size_t i = 1; i < line.size(); ++i) {
    length += Norm(line[i] - line[i - 1]);
  }
  return length;
}

/* @brief Where @p member crosses the ring's plane inside the ring, as the distance along the
 * member from its nearer end, taking the crossing farthest from both ends when it crosses more
 * than once; nullopt when it crosses nowhere inside. */
std::optional<real>
RingCrossing(Span<Real3 const> ring, RingPlane const& plane, Span<Real3 const> member) {
  real const length = PolylineLength(member);
  std::optional<real> deepest;
  real along = 0.0_r;
  for (size_t i = 1; i < member.size(); ++i) {
    Real3 const segment = member[i] - member[i - 1];
    real const segmentLength = Norm(segment);
    real const a = Dot(member[i - 1] - plane.centroid, plane.normal);
    real const b = Dot(member[i] - plane.centroid, plane.normal);
    if ((a <= 0.0_r && b >= 0.0_r) || (a >= 0.0_r && b <= 0.0_r)) {
      real const t = a != b ? a / (a - b) : 0.0_r;
      if (WindingNumber(ring, plane, member[i - 1] + segment * t) != 0) {
        real const fromStart = along + t * segmentLength;
        real const fromEnd = std::min(fromStart, length - fromStart);
        deepest = std::max(deepest.value_or(fromEnd), fromEnd);
      }
    }
    along += segmentLength;
  }
  return deepest;
}

/* @brief A member's centreline in the world frame: a rod's nodes, or for any other object the
 * segment along @p axisLocal through the center of its local bounding box, spanning that box.
 * Empty for a rod whose shape could not be read and for an object without bounds. */
DynamicArray<Real3> MemberCentreline(TaskObjectPose const& member, Real3 const& axisLocal) {
  if (member.isRod) {
    return member.rodNodes;
  }
  DynamicArray<Real3> line;
  if (!member.localBounds.has_value()) {
    return line;
  }
  Real3 const axis = NormalizedOrZero(axisLocal);
  Real3 const lo = member.localBounds->GetMin();
  Real3 const hi = member.localBounds->GetMax();
  Real3 const center = (lo + hi) * 0.5_r;
  real const halfSpan = 0.5_r *
      (std::abs(axis[0]) * (hi[0] - lo[0]) + std::abs(axis[1]) * (hi[1] - lo[1]) +
       std::abs(axis[2]) * (hi[2] - lo[2]));
  TransformRT const worldFromMember(member.rotation, member.position);
  line.push_back(worldFromMember.TransformPoint(center - axis * halfSpan));
  line.push_back(worldFromMember.TransformPoint(center + axis * halfSpan));
  return line;
}

/* @brief The point halfway along a polyline. */
Real3 Midpoint(Span<Real3 const> line) {
  real remaining = 0.5_r * PolylineLength(line);
  for (size_t i = 1; i < line.size(); ++i) {
    Real3 const segment = line[i] - line[i - 1];
    real const segmentLength = Norm(segment);
    if (segmentLength > 0.0_r && segmentLength >= remaining) {
      return line[i - 1] + segment * (remaining / segmentLength);
    }
    remaining -= segmentLength;
  }
  return line[line.size() - 1];
}

real DistanceToPolyline(Real3 const& point, Span<Real3 const> line) {
  real nearest = std::numeric_limits<real>::max();
  for (size_t i = 1; i < line.size(); ++i) {
    Real3 const segment = line[i] - line[i - 1];
    real const lengthSqr = Dot(segment, segment);
    real const t = lengthSqr > 0.0_r
        ? std::clamp(Dot(point - line[i - 1], segment) / lengthSqr, 0.0_r, 1.0_r)
        : 0.0_r;
    nearest = std::min(nearest, Norm(line[i - 1] + segment * t - point));
  }
  return nearest;
}

/* @brief The world height of the highest corner of an object's local bounding box. */
real TopOf(TaskObjectPose const& object) {
  Real3 const lo = object.localBounds->GetMin();
  Real3 const hi = object.localBounds->GetMax();
  TransformRT const worldFromObject(object.rotation, object.position);
  real top = std::numeric_limits<real>::lowest();
  for (int corner = 0; corner < 8; ++corner) {
    Real3 const local{
        (corner & 1) != 0 ? hi[0] : lo[0],
        (corner & 2) != 0 ? hi[1] : lo[1],
        (corner & 4) != 0 ? hi[2] : lo[2]};
    top = std::max(top, worldFromObject.TransformPoint(local)[2]);
  }
  return top;
}

bool EvaluateOne(RingAround const& c, TaskObjectPoseLookup const& poseLookup) {
  auto const ring = poseLookup(c.ringTaskObject);
  if (!ring.has_value() || !ring->rodClosedLoop || ring->rodNodes.size() < 3) {
    return false;
  }
  if (c.maxStrain > 0.0_r &&
      std::ranges::any_of(ring->rodElementStrains, [&](real s) { return s > c.maxStrain; })) {
    return false;
  }
  auto const plane = FitRingPlane(ring->rodNodes);
  if (!plane.has_value()) {
    return false;
  }
  DynamicArray<DynamicArray<Real3>> members;
  for (DynamicString const& ref : c.memberTaskObjects) {
    auto const member = poseLookup(ref);
    if (!member.has_value()) {
      return false;
    }
    members.push_back(MemberCentreline(*member, c.memberAxisLocal));
    if (members.back().size() < 2) {
      return false;
    }
  }
  for (auto const& member : members) {
    std::optional<real> const crossing = RingCrossing(ring->rodNodes, *plane, member);
    bool const around = crossing.has_value() &&
        (c.comparator == BoundsComparator::Outside || *crossing >= c.endMarginM);
    if (around != (c.comparator == BoundsComparator::Inside)) {
      return false;
    }
  }
  if (c.togetherM > 0.0_r) {
    for (size_t i = 0; i < members.size(); ++i) {
      Real3 const midpoint = Midpoint(members[i]);
      real nearest = std::numeric_limits<real>::max();
      for (size_t j = 0; j < members.size(); ++j) {
        if (j != i) {
          nearest = std::min(nearest, DistanceToPolyline(midpoint, members[j]));
        }
      }
      if (nearest > c.togetherM) {
        return false;
      }
    }
  }
  if (c.maxNodeDistanceM > 0.0_r) {
    for (Real3 const& node : ring->rodNodes) {
      real nearest = std::numeric_limits<real>::max();
      for (auto const& member : members) {
        nearest = std::min(nearest, DistanceToPolyline(node, member));
      }
      if (nearest > c.maxNodeDistanceM) {
        return false;
      }
    }
  }
  if (c.maxRingDistanceM > 0.0_r) {
    Real3 membersCenter{};
    for (auto const& member : members) {
      membersCenter += Midpoint(member);
    }
    membersCenter = membersCenter * (1.0_r / static_cast<real>(members.size()));
    Real3 const offset = plane->centroid - membersCenter;
    if (offset[0] * offset[0] + offset[1] * offset[1] > Sqr(c.maxRingDistanceM)) {
      return false;
    }
  }
  if (c.minMemberHeightM > 0.0_r) {
    auto const reference = poseLookup(c.heightReferenceTaskObject);
    if (!reference.has_value() || !reference->localBounds.has_value()) {
      return false;
    }
    real const top = TopOf(*reference);
    for (auto const& member : members) {
      if (Midpoint(member)[2] - top < c.minMemberHeightM) {
        return false;
      }
    }
  }
  return true;
}

bool EvaluateOne(Group const& c, TaskObjectPoseLookup const& poseLookup) {
  auto const holds = [&](LeafCriterion const& leaf) {
    return std::visit([&](auto const& l) { return EvaluateOne(l, poseLookup); }, leaf);
  };
  return c.combinator == CriteriaCombinator::Any ? std::ranges::any_of(c.criteria, holds)
                                                 : std::ranges::all_of(c.criteria, holds);
}

} // namespace

bool EvaluateTerminationCriterion(
    TerminationCriterion const& criterion,
    TaskObjectPoseLookup const& poseLookup) {
  return std::visit([&](auto const& c) { return EvaluateOne(c, poseLookup); }, criterion);
}

} // namespace superdex::robotics

namespace superdex::robotics {

namespace {

/* Absorbs the rounding of a clock summed from step sizes, so a step landing a hair before a
 * multiple of the rate takes that evaluation rather than slipping one step later. */
constexpr real kScheduleToleranceS = 1e-6_r;

bool IsLatched(TerminationCriterion const& criterion) {
  return std::visit([](auto const& c) { return c.latch; }, criterion);
}

/* @brief The next point after @p timeS on the episode's evaluation grid for @p rateS. */
real NextEvaluationS(real timeS, real rateS) {
  if (rateS <= 0.0_r) {
    return timeS;
  }
  return (std::floor((timeS + kScheduleToleranceS) / rateS) + 1.0_r) * rateS;
}

/* @brief Apply a group's dwell: report true only once @p satisfied has held continuously for
 * @ref CriteriaGroup::validationTimeS. One unsatisfied update restarts the clock. */
bool Held(CriteriaGroup const& group, bool satisfied, std::optional<real>& heldSince, real timeS) {
  if (!satisfied) {
    heldSince.reset();
    return false;
  }
  if (!heldSince.has_value()) {
    heldSince = timeS;
  }
  return timeS - *heldSince >= group.validationTimeS;
}

} // namespace

TerminationMonitor::TerminationMonitor(TerminationCriteria const& criteria)
    : _successAuthored(IsAuthored(criteria.success)),
      _failureAuthored(IsAuthored(criteria.failure)) {
  CriteriaGroupMap const& interim = criteria.interimCriteria;
  // Keys point into `interim`, which outlives the construction.
  std::unordered_map<std::string_view, size_t> indexByKey;
  // Appends a group, unless one of its prerequisites is an authored group left out on a cycle.
  auto const add = [&](std::string_view key, CriteriaGroup const& group) -> std::optional<size_t> {
    GroupState state;
    for (DynamicString const& prerequisite : group.prerequisiteCriteria) {
      if (auto const it = indexByKey.find(std::string_view(prerequisite)); it != indexByKey.end()) {
        state.prerequisites.push_back(it->second);
      } else if (auto const known = interim.find(prerequisite);
                 known != interim.end() && IsAuthored(known->second)) {
        return std::nullopt;
      }
    }
    state.name = DynamicString(key);
    state.group = group;
    state.criteria.assign(group.criteria.size(), CriterionState{});
    _groups.push_back(std::move(state));
    return _groups.size() - 1;
  };
  for (std::string_view const key : OrderInterimCriteria(interim)) {
    // Ordered after its prerequisites, so always added.
    indexByKey.emplace(key, *add(key, interim.find(DynamicString(key))->second));
  }
  _interimReportOrder.resize(_groups.size());
  std::iota(_interimReportOrder.begin(), _interimReportOrder.end(), size_t{0});
  std::ranges::sort(_interimReportOrder, {}, [&](size_t const index) {
    return std::string_view(_groups[index].name);
  });
  if (_successAuthored) {
    _success = add({}, criteria.success);
  }
  if (_failureAuthored) {
    _failure = add({}, criteria.failure);
  }
  size_t const authored =
      static_cast<size_t>(std::ranges::count_if(
          interim, [](auto const& entry) { return IsAuthored(entry.second); })) +
      (_successAuthored ? 1 : 0) + (_failureAuthored ? 1 : 0);
  if (_groups.size() != authored) {
    MOCHI_LOG_ERROR(
        "TerminationMonitor: %zu criteria group(s) on or gated by a prerequisite cycle are never "
        "evaluated",
        authored - _groups.size());
  }
}

bool TerminationMonitor::UpdateGroup(
    GroupState& state,
    TaskObjectPoseLookup const& poseLookup,
    real timeS) {
  // A group with only prerequisites is satisfied once its gate opens.
  if (state.group.criteria.empty()) {
    return Held(state.group, true, state.heldSince, timeS);
  }
  // No short-circuit: under `All`, a stage listed after a criterion that does not hold yet must
  // still get its evaluation, or it could never latch.
  bool anyPassed = false;
  bool allPassed = true;
  for (size_t i = 0; i < state.group.criteria.size(); ++i) {
    TerminationCriterion const& criterion = state.group.criteria[i];
    CriterionState& criterionState = state.criteria[i];
    if (!criterionState.latched && timeS + kScheduleToleranceS >= criterionState.nextEvaluationS) {
      criterionState.held = EvaluateTerminationCriterion(criterion, poseLookup);
      criterionState.latched = criterionState.held && IsLatched(criterion);
      criterionState.nextEvaluationS = NextEvaluationS(timeS, EvaluationRateS(criterion));
    }
    bool const passes = criterionState.latched || criterionState.held;
    anyPassed = anyPassed || passes;
    allPassed = allPassed && passes;
  }
  bool const satisfied = state.group.combinator == CriteriaCombinator::Any ? anyPassed : allPassed;
  return Held(state.group, satisfied, state.heldSince, timeS);
}

void TerminationMonitor::Gate(GroupState& state) {
  for (CriterionState& criterionState : state.criteria) {
    criterionState.held = false;
    // Due again as soon as the gate reopens.
    criterionState.nextEvaluationS = 0.0_r;
  }
  state.heldSince.reset();
}

TerminationOutcome TerminationMonitor::Update(TaskObjectPoseLookup const& poseLookup, real timeS) {
  if (timeS < _timeS) {
    Reset();
  }
  _timeS = timeS;

  // Prerequisites precede their dependents, so each gate reads this update's results.
  for (GroupState& state : _groups) {
    if (state.latched) {
      continue;
    }
    bool const gateOpen = std::ranges::all_of(
        state.prerequisites, [&](size_t const index) { return _groups[index].met; });
    if (!gateOpen) {
      Gate(state);
      state.met = false;
      continue;
    }
    state.met = UpdateGroup(state, poseLookup, timeS);
    state.latched = state.met && state.group.latchGroup;
  }
  return GetOutcome();
}

TerminationOutcome TerminationMonitor::GetOutcome() const {
  TerminationOutcome outcome;
  outcome.successAuthored = _successAuthored;
  outcome.success = _success.has_value() && _groups[*_success].met;
  outcome.failureAuthored = _failureAuthored;
  outcome.failure = _failure.has_value() && _groups[*_failure].met;
  outcome.interimCriteria.reserve(_interimReportOrder.size());
  for (size_t const index : _interimReportOrder) {
    GroupState const& state = _groups[index];
    outcome.interimCriteria.push_back(CriteriaGroupStatus{.name = state.name, .met = state.met});
  }
  return outcome;
}

void TerminationMonitor::Reset() {
  for (GroupState& state : _groups) {
    std::ranges::fill(state.criteria, CriterionState{});
    state.heldSince.reset();
    state.met = false;
    state.latched = false;
  }
}

bool IsAuthored(CriteriaGroup const& group) {
  return !group.criteria.empty() || !group.prerequisiteCriteria.empty();
}

bool IsAuthored(TerminationCriteria const& criteria) {
  return IsAuthored(criteria.success) || IsAuthored(criteria.failure) ||
      std::ranges::any_of(
             criteria.interimCriteria, [](auto const& entry) { return IsAuthored(entry.second); });
}

} // namespace superdex::robotics
