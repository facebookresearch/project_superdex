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
#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/path.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <simple_reflection/simple_reflection.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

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

BotPrefab FrozenReadBotPrefab(std::string const& path, Error& error) {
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
  MakePathsAbsolute(botPrefab, path, error);
  MOCHI_ERROR_RETURN(error, {});
  return botPrefab;
}

ModBotPrefab FrozenReadModBotPrefab(std::string const& path, Error& error) {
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
  MakePathsAbsolute(modBotPrefab, path, error);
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
          } else {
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
  for (auto const& file : files) {
    std::string const path = (assetsDir / file).generic_string();
    SCOPED_TRACE(path);
    Error frozenError;
    BotPrefab const frozen = FrozenLoadBotPrefab(path, /*validate=*/true, frozenError);
    Error composedError;
    BotPrefab const composed = LoadBotPrefab(path, loader, /*validate=*/true, composedError);

    EXPECT_STREQ(composedError.GetDescription(), frozenError.GetDescription());
    EXPECT_EQ(SReflect::ToJsonString(composed, true), SReflect::ToJsonString(frozen, true));
  }
}
