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

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/overload_visitor.h>
#include <mochi_core/utils/path.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <simple_reflection/simple_reflection.h>

#define XXH_INLINE_ALL
#include "xxhash.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <filesystem>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

// The file paths of a bot as the hand-written lists before ForEachFilePath named them, plus the
// actuator params those lists missed. `isParams` marks a field that may hold inline JSON instead.
template <typename F>
void RefForEachLinkPath(BotLinkPrefab& link, F const& f) {
  f(link.renderModelFile, false);
  f(link.shapeFile, false);
  for (auto& sensor : link.sensors) {
    f(sensor.params, true);
  }
  for (auto& actuator : link.actuators) {
    f(actuator.params, true);
  }
}

template <typename F>
void RefForEachSkinPath(mochi::prefab::ArticulatedSkinPrefab& skin, F const& f) {
  f(skin.renderModelFile, false);
  f(skin.shapeFile, false);
}

template <typename F>
void RefForEachPath(BotPrefab& botPrefab, F const& f) {
  for (auto& link : botPrefab.links) {
    RefForEachLinkPath(link, f);
  }
  if (botPrefab.skin.has_value()) {
    RefForEachSkinPath(*botPrefab.skin, f);
  }
  for (auto& soft : botPrefab.nestedSoftActors) {
    f(soft.renderModelFile, false);
    f(soft.flowFile, false);
    f(soft.shapeFile, false);
  }
}

template <typename F>
void RefForEachPath(ModBotPrefab& modBotPrefab, F const& f) {
  f(modBotPrefab.base, false);
  for (auto& mod : modBotPrefab.modifications) {
    std::visit(
        OverloadVisitor{
            [&](AttachBot& m) { f(m.path, false); },
            [&](ReplaceLinkWithBot& m) { f(m.path, false); },
            [&](AttachLink& m) { RefForEachLinkPath(m.link, f); },
            [&](ReplaceLink& m) { RefForEachLinkPath(m.link, f); },
            [&](AttachSkin& m) { RefForEachSkinPath(m.skin, f); },
            [&](AttachNestedSoftActor& m) {
              f(m.nestedSoftActor.shapeFile, false);
              f(m.nestedSoftActor.flowFile, false);
              f(m.nestedSoftActor.renderModelFile, false);
            },
            [&](Override& m) {
              for (auto& entry : m.entries) {
                f(entry.replace, false);
                f(entry.with, false);
              }
            },
            [&](RemoveLink&) {},
            [&](RenameLinks&) {},
        },
        mod);
  }
}

template <typename T>
void RefMakePathsAbsolute(T& bot, std::filesystem::path const& basePath, Error& error) {
  RefForEachPath(bot, [&](DynamicString& path, bool isParams) {
    if (isParams) {
      MakeParamsPathAbsolute(path, basePath, error);
    } else {
      MakePathAbsolute(path, basePath, kBotPathMaxParentDepth, error);
    }
  });
}

template <typename T>
void RefMakePathsRelative(T& bot, std::filesystem::path const& basePath, Error& error) {
  RefForEachPath(bot, [&](DynamicString& path, bool isParams) {
    if (isParams) {
      MakeParamsPathRelative(path, basePath, error);
    } else {
      MakePathRelative(path, basePath, kBotPathMaxParentDepth, error);
    }
  });
}

// Bot composition as it was before ComposeBot: file loading, LoadBotPrefab and BuildBot recursing
// into each other, and AttachBot / ReplaceLinkWithBot loading their child. Kept frozen, calling
// only functions ComposeBot left unchanged, as the reference ComposeBot must match on every file.

BotPrefab FrozenLoadBotPrefab(std::string_view path, bool validate, Error& error);

bool FrozenIsModBot(std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, false);
  picojson::value const root = ParseJsonFromFile(path, error);
  MOCHI_ERROR_RETURN(error, false);
  MOCHI_ERROR_IF(!root.is<picojson::object>(), error, "Failed to load .superdex_bot (JSON) file");
  MOCHI_ERROR_RETURN(error, false);
  return root.get<picojson::object>().contains("base");
}

// A bot file as written, with its paths unresolved.
BotPrefab FrozenReadRawBotPrefab(std::string const& path, Error& error) {
  BotPrefab botPrefab;
  SReflect::IssueList issues;
  MOCHI_ERROR_IF(
      !SReflect::LoadFromJsonFile(
          botPrefab, path.c_str(), SReflect::DeserializeFlags::Default, &issues),
      error,
      "Failed to load BotPrefab .mochi_bot (JSON) file");
  MOCHI_ERROR_RETURN(error, {});
  ApplyLegacyBotJointTypes(botPrefab);
  ApplyLegacyBotSensorFields(botPrefab);
  RebuildBotData(botPrefab, error);
  return botPrefab;
}

ModBotPrefab FrozenReadRawModBotPrefab(std::string const& path, Error& error) {
  ModBotPrefab modBotPrefab;
  SReflect::IssueList issues;
  MOCHI_ERROR_IF(
      !SReflect::LoadFromJsonFile(
          modBotPrefab, path.c_str(), SReflect::DeserializeFlags::Default, &issues),
      error,
      "Failed to load ModBotPrefab from .mochi_bot (JSON) file");
  MOCHI_ERROR_RETURN(error, {});
  ApplyLegacyBotJointTypes(modBotPrefab);
  ApplyLegacyBotSensorFields(modBotPrefab);
  return modBotPrefab;
}

BotPrefab FrozenReadBotPrefab(std::string const& path, Error& error) {
  BotPrefab botPrefab = FrozenReadRawBotPrefab(path, error);
  RefMakePathsAbsolute(botPrefab, path, error);
  MOCHI_ERROR_RETURN(error, {});
  return botPrefab;
}

ModBotPrefab FrozenReadModBotPrefab(std::string const& path, Error& error) {
  ModBotPrefab modBotPrefab = FrozenReadRawModBotPrefab(path, error);
  RefMakePathsAbsolute(modBotPrefab, path, error);
  MOCHI_ERROR_RETURN(error, {});
  return modBotPrefab;
}

void FrozenAttachBot(BotPrefab& botPrefab, AttachBot const& mod, bool validate, Error& error) {
  MOCHI_ERROR_RETURN(error);
  int const parentLinkIdx = FindLinkIndexByName(botPrefab, mod.parentLinkName);
  MOCHI_ERROR_IF(parentLinkIdx == kIndexNone, error, "Parent link not found");
  MOCHI_ERROR_RETURN(error);
  BotPrefab child = FrozenLoadBotPrefab(mod.path, validate, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      child.scale != 1_r, error, "BotPrefab::scale is not supported for bots attached by mods");
  MOCHI_ERROR_RETURN(error);
  if (child.links.empty()) {
    MOCHI_LOG_WARNING("BuiltBot: Child bot '%s' has no links", mod.path.c_str());
    MOCHI_ERROR_SET(error, "Child bot has no links");
    MOCHI_ERROR_RETURN(error);
  }
  MOCHI_ERROR_IF(
      child.selfContactFilter && botPrefab.selfContactFilter &&
          *child.selfContactFilter != *botPrefab.selfContactFilter,
      error,
      "Cannot attach a bot whose selfContactFilter differs from the bot's (a combo has one rule).");
  MOCHI_ERROR_RETURN(error);
  if (!botPrefab.selfContactFilter) {
    botPrefab.selfContactFilter = child.selfContactFilter;
  }
  MOCHI_ERROR_IF(
      child.skin.has_value() && botPrefab.skin.has_value(),
      error,
      "Cannot attach a skinned bot onto a bot that already has a skin (a bot supports at most one skin).");
  MOCHI_ERROR_RETURN(error);
  if (mod.attachLinearTransmissions) {
    for (auto const& transmission : child.linearTransmissions) {
      for (int jointIdx : transmission.jointIndices) {
        MOCHI_ERROR_IF(
            jointIdx <= 0 || jointIdx >= isize(child.joints),
            error,
            "AttachBot::attachLinearTransmissions: a linear transmission of the attached bot names a "
            "joint index that is out of range or is its world joint (0)");
        MOCHI_ERROR_RETURN(error);
      }
    }
  }
  int const linkOffset = isize(botPrefab.links);
  int const jointOffset = isize(botPrefab.joints);
  for (int iJoint = 0; iJoint < isize(child.joints); ++iJoint) {
    BotJointPrefab prefixedJoint;
    if (iJoint == 0) {
      prefixedJoint = mod.joint;
    } else {
      prefixedJoint = child.joints[iJoint];
      prefixedJoint.name = mod.prefix + child.joints[iJoint].name;
    }
    botPrefab.joints.push_back(prefixedJoint);
  }
  for (int iLink = 0; iLink < isize(child.links); ++iLink) {
    BotLinkPrefab prefixedLink = child.links[iLink];
    prefixedLink.name = mod.prefix + child.links[iLink].name;
    if (iLink == 0) {
      prefixedLink.parentLink = parentLinkIdx;
      prefixedLink._parentFromLink = mod.joint.parentLinkFromJoint;
    } else {
      prefixedLink.parentLink = child.links[iLink].parentLink + linkOffset;
    }
    prefixedLink._childrenIndices.clear();
    for (int childIdx : child.links[iLink]._childrenIndices) {
      prefixedLink._childrenIndices.push_back(childIdx + linkOffset);
    }
    prefixedLink._index = linkOffset + iLink;
    botPrefab.links.push_back(prefixedLink);
  }
  for (real pos : child.defaultPose) {
    botPrefab.defaultPose.push_back(pos);
  }
  std::string_view const childSkinName =
      child.skin.has_value() ? GetBotSkinName(child) : std::string_view{};
  for (auto const& over : child.contactOverrides) {
    BotContactOverride prefixed = over;
    if (!childSkinName.empty() && std::string_view(over.linkA) == childSkinName) {
      prefixed.linkA = botPrefab.name;
    } else {
      prefixed.linkA = mod.prefix + over.linkA;
    }
    if (!childSkinName.empty() && std::string_view(over.linkB) == childSkinName) {
      prefixed.linkB = botPrefab.name;
    } else {
      prefixed.linkB = mod.prefix + over.linkB;
    }
    botPrefab.contactOverrides.push_back(std::move(prefixed));
  }
  int const childNumLinks = isize(child.links);
  for (auto const& cycle : child.cycles) {
    ArticulatedCycleJointParams offsetCycle = cycle;
    if (cycle.parentLink >= 0 && cycle.parentLink < childNumLinks) {
      offsetCycle.parentLink += linkOffset;
    }
    if (cycle.childLink >= 0 && cycle.childLink < childNumLinks) {
      offsetCycle.childLink += linkOffset;
    }
    botPrefab.cycles.push_back(offsetCycle);
  }
  if (mod.attachLinearTransmissions) {
    for (auto const& transmission : child.linearTransmissions) {
      BotLinearTransmissionPrefab offsetTransmission = transmission;
      offsetTransmission.name = mod.prefix + transmission.name;
      for (int& jointIdx : offsetTransmission.jointIndices) {
        jointIdx += jointOffset;
      }
      botPrefab.linearTransmissions.push_back(std::move(offsetTransmission));
    }
  }
  if (child.skin.has_value()) {
    botPrefab.skin = child.skin;
    botPrefab._skinBoneLinks.clear();
    if (!child._skinBoneLinks.empty()) {
      for (auto const& name : child._skinBoneLinks) {
        botPrefab._skinBoneLinks.push_back(mod.prefix + name);
      }
    } else {
      for (int iLink = 0; iLink < childNumLinks; ++iLink) {
        botPrefab._skinBoneLinks.push_back(mod.prefix + child.links[iLink].name);
      }
    }
  }
}

void FrozenReplaceLinkWithBot(
    BotPrefab& botPrefab,
    ReplaceLinkWithBot const& mod,
    bool validate,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  int newParentIdx = 0;
  BotJointPrefab connectingJoint;
  auto linkIdx = FindLinkIndexByName(botPrefab, mod.linkToReplace);
  MOCHI_ERROR_IF(linkIdx == kIndexNone, error, "Link to replace not found");
  FileBotLoader const rmLoader;
  RemoveLinkAndDescendants(
      botPrefab, linkIdx, true, rmLoader, newParentIdx, connectingJoint, error);
  MOCHI_ERROR_RETURN(error);
  AttachBot attachMod;
  attachMod.path = mod.path;
  attachMod.prefix = mod.prefix;
  attachMod.parentLinkName = botPrefab.links[newParentIdx].name;
  attachMod.joint = connectingJoint;
  FrozenAttachBot(botPrefab, attachMod, validate, error);
}

BotPrefab FrozenBuildBot(ModBotPrefab const& buildParams, bool validate, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotPrefab botPrefab;
  if (!buildParams.base.empty()) {
    botPrefab = FrozenLoadBotPrefab(buildParams.base, validate, error);
    MOCHI_ERROR_IF(
        botPrefab.scale != 1_r,
        error,
        "BotPrefab::scale is not supported for bots composed with mods");
    MOCHI_ERROR_RETURN(error, {});
    if (validate) {
      Validate(botPrefab, nullptr, error);
      MOCHI_ERROR_RETURN(error, {});
    }
  }
  RebuildBotData(botPrefab, error);
  MOCHI_ERROR_RETURN(error, {});
  if (botPrefab.skin.has_value() && botPrefab._skinBoneLinks.empty()) {
    for (auto const& link : botPrefab.links) {
      botPrefab._skinBoneLinks.push_back(link.name);
    }
  }
  if (botPrefab.skin.has_value()) {
    std::string_view const baseName(botPrefab.name);
    for (auto& over : botPrefab.contactOverrides) {
      for (DynamicString* party : {&over.linkA, &over.linkB}) {
        if (std::string_view(*party) == baseName) {
          *party = buildParams.name;
        }
      }
    }
  }
  botPrefab.name = buildParams.name;
  FileBotLoader const unusedLoader;
  for (auto const& mod : buildParams.modifications) {
    std::visit(
        [&](auto const& m) {
          if (!m.enabled) {
            return;
          }
          using Mod = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<Mod, AttachBot>) {
            FrozenAttachBot(botPrefab, m, validate, error);
          } else if constexpr (std::is_same_v<Mod, ReplaceLinkWithBot>) {
            FrozenReplaceLinkWithBot(botPrefab, m, validate, error);
          } else if constexpr (!std::is_same_v<Mod, Override>) {
            ApplyMod(botPrefab, m, unusedLoader, validate, error);
          }
        },
        mod);
    MOCHI_ERROR_RETURN(error, {});
    if (validate) {
      Validate(botPrefab, nullptr, error);
      MOCHI_ERROR_RETURN(error, {});
    }
    RebuildBotData(botPrefab, error);
    MOCHI_ERROR_RETURN(error, {});
  }
  if (!buildParams.contactOverrides.empty()) {
    auto& composed = botPrefab.contactOverrides;
    for (auto const& over : buildParams.contactOverrides) {
      std::string_view const a(over.linkA);
      std::string_view const b(over.linkB);
      composed.erase(
          std::remove_if(
              composed.begin(),
              composed.end(),
              [&](BotContactOverride const& existing) {
                std::string_view const ea(existing.linkA);
                std::string_view const eb(existing.linkB);
                return (ea == a && eb == b) || (ea == b && eb == a);
              }),
          composed.end());
      composed.push_back(over);
    }
    RebuildBotData(botPrefab, error);
    MOCHI_ERROR_RETURN(error, {});
  }
  for (auto const& over : buildParams.linkOverrides) {
    int const link = FindLinkIndexByName(botPrefab, over.link);
    if (link != kIndexNone) {
      botPrefab.links[link].isColliding =
          over.isColliding.value_or(botPrefab.links[link].isColliding);
      botPrefab.links[link].isRendered = over.isRendered.value_or(botPrefab.links[link].isRendered);
      continue;
    }
    auto const soft = std::ranges::find(
        botPrefab.nestedSoftActors, over.link, &prefab::NestedSoftActorPrefab::name);
    MOCHI_ERROR_IF(
        soft == botPrefab.nestedSoftActors.end(),
        error,
        "A link override names a link or nested soft actor the bot does not have.");
    MOCHI_ERROR_IF(
        over.isRendered.has_value(), error, "A nested soft actor's link override sets isRendered.");
    MOCHI_ERROR_RETURN(error, {});
    soft->isColliding = over.isColliding.value_or(soft->isColliding);
  }
  return botPrefab;
}

BotPrefab FrozenLoadBotPrefab(std::string_view path, bool validate, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(!IsBotPath(path), error, "Unsupported file format; expected .superdex_bot");
  bool const isModBot = FrozenIsModBot(path, error);
  MOCHI_ERROR_RETURN(error, {});
  std::string const pathStr(path);
  if (isModBot) {
    return FrozenBuildBot(FrozenReadModBotPrefab(pathStr, error), validate, error);
  }
  BotPrefab botPrefab = FrozenReadBotPrefab(pathStr, error);
  if (validate) {
    Validate(botPrefab, nullptr, error);
  }
  return botPrefab;
}

// The files ArchiveBot collected before ForEachFilePath, plus actuator params files: bot files
// recursively, the files they name, and every string in a params file that resolves to a file.
// Counts the files that are missing or cannot be parsed in `missing`.
void RefCollectBotFiles(
    std::string const& path,
    std::set<std::filesystem::path>& files,
    int& missing,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!files.insert(NormalizeBotPath(path)).second) {
    return;
  }
  auto const collect = [&](DynamicString& file, bool isParams) {
    if (file.empty() || (isParams && IsInlineJson(std::string_view(file)))) {
      return;
    }
    if (IsBotPath(std::string_view(file))) {
      RefCollectBotFiles(std::string(file), files, missing, error);
      return;
    }
    auto const filePath = NormalizeBotPath(std::string(file));
    if (!std::filesystem::exists(filePath)) {
      ++missing;
      return;
    }
    files.insert(filePath);
    if (!isParams) {
      return;
    }
    Error parseError;
    std::vector<picojson::value> pending{ParseJsonFromFile(filePath.generic_string(), parseError)};
    missing += parseError.IsOK() ? 0 : 1;
    while (parseError.IsOK() && !pending.empty()) {
      picojson::value const value = pending.back();
      pending.pop_back();
      if (value.is<picojson::object>()) {
        for (auto const& entry : value.get<picojson::object>()) {
          pending.push_back(entry.second);
        }
      } else if (value.is<picojson::array>()) {
        for (auto const& element : value.get<picojson::array>()) {
          pending.push_back(element);
        }
      } else if (value.is<std::string>()) {
        Error resolveError;
        auto const candidate = ResolveBotPath(
            value.get<std::string>(), filePath, kBotPathMaxParentDepth, resolveError);
        if (resolveError.IsOK() && !candidate.empty() &&
            std::filesystem::is_regular_file(candidate)) {
          files.insert(candidate);
        }
      }
    }
  };
  if (FrozenIsModBot(path, error)) {
    ModBotPrefab modBotPrefab = FrozenReadModBotPrefab(path, error);
    MOCHI_ERROR_RETURN(error);
    RefForEachPath(modBotPrefab, collect);
  } else {
    BotPrefab botPrefab = FrozenReadBotPrefab(path, error);
    MOCHI_ERROR_RETURN(error);
    RefForEachPath(botPrefab, collect);
  }
}

// HashBotFile as it was before ForEachFilePath, also hashing params files.
std::string RefHashBotFile(std::string const& path, Error& error) {
  BotPrefab botPrefab = LoadBotPrefabFromFile(path, error);
  MOCHI_ERROR_RETURN(error, {});
  XXH3_state_t* state = XXH3_createState();
  XXH3_64bits_reset(state);
  auto const hashMesh = [&](DynamicString const& file) {
    if (file.empty() || !std::filesystem::exists(std::string(file))) {
      return;
    }
    auto const data = ReadFileBytes(std::filesystem::path(std::string(file)), error);
    XXH3_64bits_update(state, data.data(), data.size());
  };
  for (auto const& link : botPrefab.links) {
    hashMesh(link.renderModelFile);
    hashMesh(link.shapeFile);
  }
  if (botPrefab.skin.has_value()) {
    hashMesh(botPrefab.skin->renderModelFile);
    hashMesh(botPrefab.skin->shapeFile);
  }
  for (auto const& soft : botPrefab.nestedSoftActors) {
    hashMesh(soft.renderModelFile);
    hashMesh(soft.shapeFile);
  }
  auto const botsRoot = FindBotsRoot(path);
  MOCHI_ERROR_IF_NOT(botsRoot.has_value(), error, "No .superdex_root");
  if (error.IsOK()) {
    RefMakePathsRelative(botPrefab, *botsRoot / kRootMarkerFile, error);
  }
  auto const json = WriteToJsonString(botPrefab, error);
  XXH3_64bits_update(state, json.c_str(), json.size());
  std::array<char, 17> hex{};
  std::snprintf(hex.data(), hex.size(), "%016" PRIx64, XXH3_64bits_digest(state));
  XXH3_freeState(state);
  MOCHI_ERROR_RETURN(error, {});
  return hex.data();
}

template <typename T>
void ExpectPathsMatchReference(T const& raw, std::string const& path) {
  T walked = raw;
  T reference = raw;
  Error walkedError;
  Error referenceError;
  MakePathsAbsolute(walked, path, walkedError);
  RefMakePathsAbsolute(reference, path, referenceError);
  EXPECT_STREQ(walkedError.GetDescription(), referenceError.GetDescription());
  EXPECT_EQ(SReflect::ToJsonString(walked, true), SReflect::ToJsonString(reference, true));
  MakePathsRelative(walked, path, walkedError);
  RefMakePathsRelative(reference, path, referenceError);
  EXPECT_STREQ(walkedError.GetDescription(), referenceError.GetDescription());
  EXPECT_EQ(SReflect::ToJsonString(walked, true), SReflect::ToJsonString(reference, true));
}

// Returns true iff a bot file (or any transitive base / attached child / replace-with target) uses
// v10 unified config features (`abstract`, `controllerCollision`, `Override.fit`,
// `Override.baseHash`, or `Override.entries[*].scope`) that the frozen pre-ComposeBot reference
// below did not support.
bool UsesUnifiedConfigFeatures(std::string const& path, std::set<std::string>& visited) {
  std::string const canon = NormalizeBotPath(path).generic_string();
  if (!visited.insert(canon).second) {
    return false;
  }
  Error parseError;
  picojson::value const root = ParseJsonFromFile(path, parseError);
  if (!parseError.IsOK() || !root.is<picojson::object>()) {
    return false;
  }
  auto const& obj = root.get<picojson::object>();
  if (obj.contains("abstract") || obj.contains("controllerCollision")) {
    return true;
  }
  auto const checkChild = [&](std::string const& rel) -> bool {
    if (rel.empty()) {
      return false;
    }
    Error resErr;
    auto const resolved = ResolveBotPath(rel, path, kBotPathMaxParentDepth, resErr);
    return resErr.IsOK() && !resolved.empty() && std::filesystem::exists(resolved) &&
        UsesUnifiedConfigFeatures(resolved.generic_string(), visited);
  };
  if (auto const it = obj.find("base"); it != obj.end() && it->second.is<std::string>()) {
    if (checkChild(it->second.get<std::string>())) {
      return true;
    }
  }
  if (auto const it = obj.find("modifications");
      it != obj.end() && it->second.is<picojson::array>()) {
    for (auto const& modVal : it->second.get<picojson::array>()) {
      if (!modVal.is<picojson::object>()) {
        continue;
      }
      auto const& mo = modVal.get<picojson::object>();
      if (auto const ov = mo.find("Override");
          ov != mo.end() && ov->second.is<picojson::object>()) {
        auto const& ovo = ov->second.get<picojson::object>();
        if (ovo.contains("fit") || ovo.contains("baseHash")) {
          return true;
        }
        if (auto const ent = ovo.find("entries");
            ent != ovo.end() && ent->second.is<picojson::array>()) {
          for (auto const& ev : ent->second.get<picojson::array>()) {
            if (!ev.is<picojson::object>()) {
              continue;
            }
            auto const& eo = ev.get<picojson::object>();
            if (eo.contains("scope")) {
              return true;
            }
            for (char const* k : {"replace", "with"}) {
              if (auto const rk = eo.find(k); rk != eo.end() && rk->second.is<std::string>()) {
                if (checkChild(rk->second.get<std::string>())) {
                  return true;
                }
              }
            }
          }
        }
      }
      for (char const* mk : {"AttachBot", "ReplaceLinkWithBot"}) {
        if (auto const m = mo.find(mk); m != mo.end() && m->second.is<picojson::object>()) {
          auto const& sub = m->second.get<picojson::object>();
          if (auto const p = sub.find("path"); p != sub.end() && p->second.is<std::string>()) {
            if (checkChild(p->second.get<std::string>())) {
              return true;
            }
          }
        }
      }
    }
  }
  return false;
}

bool UsesUnifiedConfigFeatures(std::string const& path) {
  std::set<std::string> visited;
  return UsesUnifiedConfigFeatures(path, visited);
}

DynamicArray<std::filesystem::path> FindAllAssetBotFiles(std::filesystem::path const& assetsDir) {
  DynamicArray<std::filesystem::path> files;
  // Scan bots/, prefabs/, and tasks/ using Windows extended-length paths when needed so Windows
  // MAX_PATH on deeply nested asset subtrees never aborts the corpus scan.
  for (char const* sub : {"bots", "prefabs", "tasks"}) {
    std::filesystem::path const subDir = assetsDir / sub;
#if MOCHI_INTERNAL
    EXPECT_TRUE(std::filesystem::is_directory(subDir)) << "Missing required asset root: " << sub;
    if (!std::filesystem::is_directory(subDir)) {
      continue;
    }
#else
    if (!std::filesystem::exists(subDir)) {
      continue;
    }
#endif
#ifdef _WIN32
    std::filesystem::path scanRoot = std::filesystem::absolute(subDir).lexically_normal();
    scanRoot.make_preferred();
    std::wstring const scanStr = scanRoot.wstring();
    if (!scanStr.starts_with(L"\\\\?\\") && !scanStr.starts_with(L"\\\\")) {
      scanRoot = std::filesystem::path(L"\\\\?\\" + scanStr);
    }
#else
    std::filesystem::path const& scanRoot = subDir;
#endif
    for (auto const& rel :
         mochi::path::ScanDirectoryForFiles(scanRoot, ".superdex_bot", true, ExpectOK{})) {
      files.push_back(std::filesystem::path(sub) / rel);
    }
  }
#ifndef _WIN32
  for (auto const& top : std::filesystem::directory_iterator(assetsDir)) {
    std::string const name = top.path().filename().string();
    if (name == "bots" || name == "prefabs" || name == "tasks") {
      continue;
    }
    if (top.is_directory()) {
      auto const stray =
          mochi::path::ScanDirectoryForFiles(top.path(), ".superdex_bot", true, ExpectOK{});
      EXPECT_TRUE(stray.empty()) << "Found .superdex_bot outside {bots, prefabs, tasks}: "
                                 << (top.path() / stray.front()).generic_string();
    } else if (top.is_regular_file() && top.path().extension() == ".superdex_bot") {
      ADD_FAILURE() << "Found top-level .superdex_bot outside {bots, prefabs, tasks}: "
                    << top.path().generic_string();
    }
  }
#endif
  return files;
}

} // namespace

// Every bot file in the assets composes to exactly what it composed to before ComposeBot, and
// fails with the same error where it failed before.
TEST(ComposeAllBotsTest, MatchesFrozenComposition) {
  std::filesystem::path const assetsDir(GetAssetsDir());
  DynamicArray<std::filesystem::path> const files = FindAllAssetBotFiles(assetsDir);
  ASSERT_FALSE(files.empty());

  auto const suppressWarnings = SuppressLogWarning();
  auto const suppressErrors = SuppressLogError();
  FileBotLoader const loader;
  int legacyChecked = 0;
  for (auto const& file : files) {
    std::string const path = (assetsDir / file).generic_string();
    SCOPED_TRACE(path);
    Error composedError;
    BotPrefab const composed = LoadBotPrefab(path, loader, /*validate=*/true, composedError);
    if (UsesUnifiedConfigFeatures(path)) {
      EXPECT_TRUE(composedError.IsOK()) << composedError.GetDescription();
      continue;
    }
    ++legacyChecked;
    Error frozenError;
    BotPrefab const frozen = FrozenLoadBotPrefab(path, /*validate=*/true, frozenError);

    EXPECT_STREQ(composedError.GetDescription(), frozenError.GetDescription());
    EXPECT_EQ(SReflect::ToJsonString(composed, true), SReflect::ToJsonString(frozen, true));
  }
#if MOCHI_INTERNAL
  EXPECT_GE(legacyChecked, 319);
#else
  EXPECT_GT(legacyChecked, 0);
#endif
}

// Every bot file's paths resolve, relativize, archive and hash exactly as the hand-written lists
// did, plus the actuator params and params files those lists missed.
TEST(ComposeAllBotsTest, FilePathsMatchReferenceLists) {
  std::filesystem::path const assetsDir(GetAssetsDir());
  DynamicArray<std::filesystem::path> const files = FindAllAssetBotFiles(assetsDir);
  ASSERT_FALSE(files.empty());

  auto const suppressWarnings = SuppressLogWarning();
  auto const suppressErrors = SuppressLogError();
  int legacyChecked = 0;
  for (auto const& file : files) {
    std::string const path = (assetsDir / file).generic_string();
    SCOPED_TRACE(path);
    if (UsesUnifiedConfigFeatures(path)) {
      // Pre-ForEachFilePath reference lists predate controllerCollision/fit/scope; verify the live
      // walker still collects and hashes these files cleanly.
      Error collectError;
      std::set<std::filesystem::path> const collected = CollectBotFiles(path, collectError);
      EXPECT_TRUE(collectError.IsOK()) << collectError.GetDescription();
      EXPECT_FALSE(collected.empty());
      Error hashError;
      DynamicString const hash = HashBotFile(path, hashError);
      EXPECT_TRUE(hashError.IsOK()) << hashError.GetDescription();
      EXPECT_FALSE(hash.empty());
      continue;
    }
    ++legacyChecked;
    Error readError;
    if (FrozenIsModBot(path, readError)) {
      ModBotPrefab const raw = FrozenReadRawModBotPrefab(path, readError);
      if (readError.IsOK()) {
        ExpectPathsMatchReference(raw, path);
      }
    } else {
      BotPrefab const raw = FrozenReadRawBotPrefab(path, readError);
      if (readError.IsOK()) {
        ExpectPathsMatchReference(raw, path);
      }
    }

    Error collectError;
    std::set<std::filesystem::path> const collected = CollectBotFiles(path, collectError);
    Error referenceError;
    std::set<std::filesystem::path> referenceFiles;
    int missing = 0;
    RefCollectBotFiles(path, referenceFiles, missing, referenceError);
    EXPECT_EQ(collectError.IsOK(), referenceError.IsOK() && missing == 0);
    if (collectError.IsOK()) {
      EXPECT_EQ(collected, referenceFiles);
    }

    Error hashError;
    DynamicString const hash = HashBotFile(path, hashError);
    Error referenceHashError;
    std::string const referenceHash = RefHashBotFile(path, referenceHashError);
    EXPECT_STREQ(hashError.GetDescription(), referenceHashError.GetDescription());
    EXPECT_EQ(std::string(hash), referenceHash);
  }
#if MOCHI_INTERNAL
  EXPECT_GE(legacyChecked, 319);
#else
  EXPECT_GT(legacyChecked, 0);
#endif
}
