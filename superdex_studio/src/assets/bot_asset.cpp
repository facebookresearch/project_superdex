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

#include "assets/bot_asset.h"
#include "assets/asset_manager.h"

#include <mochi_renderer/resource_manager.h>

#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_overrides.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <variant>

#include "editors/bot_editor.h"

namespace superdex::studio {

std::unique_ptr<BotAsset>
BotAsset::Create(std::string const& name, mochi::Path const& path, AssetManager* manager) {
  mochi::ErrorLog error;
  superdex::robotics::FileBotLoader loader;

  // Path 1: bot archive (.superdex_bot_archive)
  if (superdex::robotics::IsBotArchivePath(path.ToString())) {
    auto extractedDir = superdex::robotics::ExtractBotArchiveToCache(path.ToString(), error);
    auto targetPath = superdex::robotics::GetExtractedBotArchiveTarget(extractedDir, error);
    // first load the bot from the unzipped target path so that it is also a valid asset
    if (manager != nullptr) {
      manager->LoadBotAsset(targetPath);
    }
    // now continue to internalize the archived bot as a valid asset too
    superdex::robotics::ComposeBotResults composeResults;
    mochi::Error composeErr;
    auto botPrefab =
        superdex::robotics::ComposeBot(targetPath, loader, false, &composeResults, composeErr);
    if (!composeErr.IsOK()) {
      // Match plain-prefab staging: if the archive's target is a readable plain BotPrefab whose
      // ComposeBot checks failed (e.g., invalid abstract patterns or collision provenance), still
      // open it read-only in Studio and record the compose Error so Play stays blocked.
      mochi::Error loadErr;
      botPrefab = loader.LoadBotPrefab(targetPath, loadErr);
      if (!loadErr.IsOK()) {
        MOCHI_LOG_ERROR("Failed to load bot from: %s", path.ToString().c_str());
        return nullptr;
      }
      MOCHI_LOG_WARNING(
          "BotAsset: ComposeBot failed for archived '%s': %s",
          path.ToString().c_str(),
          composeErr.GetDescription());
      composeResults.unresolvedAbstractPaths = botPrefab.abstract;
      composeResults.issues.push_back(
          {.severity = superdex::robotics::BotComposeSeverity::Error,
           .file = mochi::DynamicString(path.ToString()),
           .message = mochi::DynamicString(composeErr.GetDescription())});
    }
    if (manager != nullptr) {
      for (auto& link : botPrefab.links) {
        if (!link.renderModelFile.empty()) {
          if (auto* a = manager->LoadRenderModelAsset(link.renderModelFile)) {
            a->SetReadOnly(true);
          }
        }
        if (!link.shapeFile.empty()) {
          if (auto* a = manager->LoadMochiModelAsset(link.shapeFile)) {
            a->SetReadOnly(true);
          }
        }
      }
    }
    auto asset = std::unique_ptr<BotAsset>(new BotAsset(name, path, AssetType::Bot, manager));
    asset->_botType = superdex::robotics::BotFileType::BotPrefab;
    asset->_botPrefab = std::move(botPrefab);
    asset->_composeResults = std::move(composeResults);
    asset->UpdateSpawnability();
    asset->_isArchive = true;
    asset->_archiveTargetPath = std::string(targetPath);
    asset->SetReadOnly(true);
    asset->_lastSavedHash = superdex::robotics::HashBotFile(targetPath, mochi::ErrorLog{});
    if (manager != nullptr) {
      manager->RegisterReferencer(asset.get());
    }
    return asset;
  }

  // Path 2: Mod Bot (.superdex_bot)
  auto type = loader.GetBotFileType(path.ToString(), error);
  if (type == superdex::robotics::BotFileType::ModBotPrefab) {
    auto modBotPrefab = loader.LoadModBotPrefab(path.ToString(), error);
    if (!error.IsOK()) {
      MOCHI_LOG_ERROR("Failed to load bot from: %s", path.ToString().c_str());
      return nullptr;
    }
    if (manager != nullptr) {
      if (!modBotPrefab.base.empty()) {
        manager->LoadBotAsset(modBotPrefab.base);
      }
      for (auto& mod : modBotPrefab.modifications) {
        std::visit(
            [manager](auto&& m) {
              using T = std::decay_t<decltype(m)>;
              if constexpr (
                  std::is_same_v<T, superdex::robotics::AttachBot> ||
                  std::is_same_v<T, superdex::robotics::ReplaceLinkWithBot>) {
                manager->LoadBotAsset(m.path);
              } else if constexpr (
                  std::is_same_v<T, superdex::robotics::AttachLink> ||
                  std::is_same_v<T, superdex::robotics::ReplaceLink>) {
                if (!m.link.renderModelFile.empty()) {
                  manager->LoadRenderModelAsset(m.link.renderModelFile);
                }
                if (!m.link.shapeFile.empty()) {
                  manager->LoadMochiModelAsset(m.link.shapeFile);
                }
              } else if constexpr (std::is_same_v<T, superdex::robotics::AttachSkin>) {
                if (!m.skin.renderModelFile.empty()) {
                  manager->LoadRenderModelAsset(m.skin.renderModelFile);
                }
                if (!m.skin.shapeFile.empty()) {
                  manager->LoadMochiModelAsset(m.skin.shapeFile);
                }
              } else if constexpr (std::is_same_v<T, superdex::robotics::AttachNestedSoftActor>) {
                if (!m.nestedSoftActor.renderModelFile.empty()) {
                  manager->LoadRenderModelAsset(m.nestedSoftActor.renderModelFile);
                }
                if (!m.nestedSoftActor.shapeFile.empty()) {
                  manager->LoadMochiModelAsset(m.nestedSoftActor.shapeFile);
                }
              }
            },
            mod);
      }
    }
    superdex::robotics::ComposeBotResults composeResults;
    auto botPrefab = superdex::robotics::ComposeBot(
        modBotPrefab, path.ToString(), loader, false, &composeResults, error);
    if (!error.IsOK()) {
      MOCHI_LOG_ERROR("Failed to build bot from: %s", path.ToString().c_str());
      return nullptr;
    }
    auto asset = std::unique_ptr<BotAsset>(new BotAsset(name, path, AssetType::Bot, manager));
    asset->_botType = superdex::robotics::BotFileType::ModBotPrefab;
    asset->_botPrefab = std::move(botPrefab);
    asset->_modBotPrefab = std::move(modBotPrefab);
    asset->_composeResults = std::move(composeResults);
    asset->UpdateSpawnability();
    asset->_lastSavedHash = superdex::robotics::HashBotFile(path.ToString(), mochi::ErrorLog{});
    if (manager != nullptr) {
      manager->RegisterReferencer(asset.get());
    }
    return asset;
  }

  // Path 3. Regular bot (.superdex_bot)
  auto botPrefab = loader.LoadBotPrefab(path.ToString(), error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("Failed to load bot from: %s", path.ToString().c_str());
    return nullptr;
  }
  if (manager != nullptr) {
    for (auto& link : botPrefab.links) {
      if (!link.renderModelFile.empty()) {
        manager->LoadRenderModelAsset(link.renderModelFile);
      }
      if (!link.shapeFile.empty()) {
        manager->LoadMochiModelAsset(link.shapeFile);
      }
    }
  }
  auto asset = std::unique_ptr<BotAsset>(new BotAsset(name, path, AssetType::Bot, manager));
  asset->_botType = superdex::robotics::BotFileType::BotPrefab;
  asset->_botPrefab = std::move(botPrefab);
  {
    mochi::Error composeErr;
    superdex::robotics::ComposeBotResults composeResults;
    (void)superdex::robotics::ComposeBot(
        path.ToString(), loader, false, &composeResults, composeErr);
    if (composeErr.IsOK()) {
      asset->_composeResults = std::move(composeResults);
    } else {
      MOCHI_LOG_WARNING(
          "BotAsset: ComposeBot failed for '%s': %s",
          path.ToString().c_str(),
          composeErr.GetDescription());
      asset->_composeResults = std::move(composeResults);
      asset->_composeResults.unresolvedAbstractPaths = asset->_botPrefab.abstract;
      asset->_composeResults.issues.push_back(
          {.severity = superdex::robotics::BotComposeSeverity::Error,
           .file = mochi::DynamicString(path.ToString()),
           .message = mochi::DynamicString(composeErr.GetDescription())});
    }
  }
  asset->UpdateSpawnability();
  asset->_lastSavedHash = superdex::robotics::HashBotFile(path.ToString(), mochi::ErrorLog{});
  if (manager != nullptr) {
    manager->RegisterReferencer(asset.get());
  }
  return asset;
}

unsigned int BotAsset::GetColor() const {
  return Asset::GetColor();
}

char const* BotAsset::GetTypeLabel() const {
  return _isArchive                                               ? "Bot Archive"
      : _botType == superdex::robotics::BotFileType::ModBotPrefab ? "Mod Bot"
                                                                  : "Bot";
}

bool BotAsset::RendersThumbnail() const {
  return true;
}

superdex::robotics::BotPrefab const& BotAsset::GetBotPrefab() const {
  return _botPrefab;
}

superdex::robotics::BotPrefab& BotAsset::GetBotPrefab() {
  return _botPrefab;
}

superdex::robotics::ModBotPrefab const& BotAsset::GetModBotPrefab() const {
  return _modBotPrefab;
}

superdex::robotics::ModBotPrefab& BotAsset::GetModBotPrefab() {
  return _modBotPrefab;
}

mochi::DynamicString const& BotAsset::GetBotName() const {
  if (_botType == superdex::robotics::BotFileType::ModBotPrefab) {
    return _modBotPrefab.name;
  }
  return _botPrefab.name;
}

mochi::DynamicString& BotAsset::GetBotName() {
  if (_botType == superdex::robotics::BotFileType::ModBotPrefab) {
    return _modBotPrefab.name;
  }
  return _botPrefab.name;
}

mochi::DynamicString const& BotAsset::GetBotHash() const {
  return _lastSavedHash;
}

void BotAsset::Rebuild(bool* buildOk, bool* validateOk) {
  superdex::robotics::FileBotLoader loader;
  Rebuild(loader, buildOk, validateOk);
}

void BotAsset::Rebuild(
    superdex::robotics::IBotLoader const& loader,
    bool* buildOk,
    bool* validateOk) {
  mochi::ErrorLog e;
  auto ensureComposeError = [&](superdex::robotics::ComposeBotResults& res,
                                std::string const& filePath,
                                std::string const& fallbackMsg) {
    for (auto const& issue : res.issues) {
      if (issue.severity == superdex::robotics::BotComposeSeverity::Error) {
        return;
      }
    }
    res.issues.push_back(
        {.severity = superdex::robotics::BotComposeSeverity::Error,
         .file = mochi::DynamicString(filePath),
         .message = mochi::DynamicString(fallbackMsg)});
  };

  auto const commitCompose = [&](superdex::robotics::BotPrefab&& built,
                                 superdex::robotics::ComposeBotResults&& composeResults) {
    // Keep the retained viewport _botPrefab on failure so Studio stays rendered, while replacing
    // _composeResults with the failed build's diagnostics so UpdateSpawnability blocks Play.
    _composeResults = std::move(composeResults);
    if (e.IsOK()) {
      _botPrefab = std::move(built);
    } else {
      ensureComposeError(_composeResults, GetPath().ToString(), "ComposeBot failed");
    }
  };

  if (_isArchive && !_archiveTargetPath.empty()) {
    // Re-compose from the extracted archive source (never from the flattened, abstract-cleared
    // preview copy) so abstract status and diagnostics survive Rebuild().
    superdex::robotics::ComposeBotResults composeResults;
    superdex::robotics::BotPrefab built =
        superdex::robotics::ComposeBot(_archiveTargetPath, loader, false, &composeResults, e);
    commitCompose(std::move(built), std::move(composeResults));
  } else if (_botType == superdex::robotics::BotFileType::ModBotPrefab) {
    superdex::robotics::ComposeBotResults composeResults;
    superdex::robotics::BotPrefab built = superdex::robotics::ComposeBot(
        _modBotPrefab, GetPath().ToString(), loader, false, &composeResults, e);
    commitCompose(std::move(built), std::move(composeResults));
  } else {
    superdex::robotics::RebuildBotData(_botPrefab, e);
    _composeResults = {};
    if (!e.IsOK()) {
      ensureComposeError(_composeResults, GetPath().ToString(), "RebuildBotData failed");
    } else {
      // Run the exact same ComposeBot checks as Create() against the in-memory _botPrefab so
      // Create-time compose errors (e.g. invalid abstract lint or collision provenance) stay
      // enforced across edits/rebuilds until actually fixed.
      struct InMemoryPlainBotLoader final : superdex::robotics::IBotLoader {
        std::string targetPath;
        superdex::robotics::BotPrefab const& prefab;
        superdex::robotics::IBotLoader const& fallback;
        InMemoryPlainBotLoader(
            std::string path,
            superdex::robotics::BotPrefab const& p,
            superdex::robotics::IBotLoader const& fb)
            : targetPath(std::move(path)), prefab(p), fallback(fb) {}
        superdex::robotics::BotFileType GetBotFileType(std::string_view p, mochi::Error& err)
            const override {
          if (p == targetPath) {
            return superdex::robotics::BotFileType::BotPrefab;
          }
          return fallback.GetBotFileType(p, err);
        }
        superdex::robotics::BotPrefab LoadBotPrefab(std::string_view p, mochi::Error& err)
            const override {
          if (p == targetPath) {
            return prefab;
          }
          return fallback.LoadBotPrefab(p, err);
        }
        superdex::robotics::ModBotPrefab LoadModBotPrefab(std::string_view p, mochi::Error& err)
            const override {
          return fallback.LoadModBotPrefab(p, err);
        }
        superdex::robotics::BotFileContent
        LoadBotFile(std::string_view p, mochi::Error& err, std::string* detail) const override {
          if (p == targetPath) {
            return prefab;
          }
          return fallback.LoadBotFile(p, err, detail);
        }
        mochi::ShapeHandle LoadShape(
            std::string_view p,
            mochi::Real3 const& bakeScale,
            mochi::TransformRT const& bakeTransform,
            mochi::Context* context,
            superdex::Error& err) const override {
          return fallback.LoadShape(p, bakeScale, bakeTransform, context, err);
        }
      };
      std::string const selfPath = GetPath().ToString();
      InMemoryPlainBotLoader const memLoader(selfPath, _botPrefab, loader);
      mochi::Error composeErr;
      superdex::robotics::ComposeBotResults composeResults;
      (void)superdex::robotics::ComposeBot(selfPath, memLoader, false, &composeResults, composeErr);
      _composeResults = std::move(composeResults);
      if (!composeErr.IsOK()) {
        ensureComposeError(_composeResults, selfPath, composeErr.GetDescription());
      }
    }
  }
  _lastBuildOk = e.IsOK();
  // Refresh validation of whatever prefab is currently retained. Use a fresh
  // error so a failed build above does not suppress validation of the good prefab.
  // Issues are surfaced in the UI (asset browser badge + editor issue list), so they are not
  // also logged here.
  mochi::Error validateError;
  _lastValidateResults = {};
  _lastValidateResults.suppressWarnings = true;
  superdex::robotics::Validate(_botPrefab, &_lastValidateResults, validateError);
  UpdateSpawnability();
  if (buildOk != nullptr) {
    *buildOk = _lastBuildOk;
  }
  if (validateOk != nullptr) {
    *validateOk = IsValidateOk();
  }
}

superdex::robotics::ValidateResults const& BotAsset::GetValidateResults() const {
  return _lastValidateResults;
}

superdex::robotics::ComposeBotResults const& BotAsset::GetComposeResults() const {
  return _composeResults;
}

bool BotAsset::IsSpawnable() const {
  return _spawnBlockReason.empty();
}

std::string const& BotAsset::GetSpawnBlockReason() const {
  return _spawnBlockReason;
}

void BotAsset::UpdateSpawnability() {
  mochi::Error spawnErr;
  _spawnBlockReason.clear();
  superdex::robotics::CheckSpawnable(_composeResults, _spawnBlockReason, spawnErr);
  if (!spawnErr.IsOK() && _spawnBlockReason.empty()) {
    _spawnBlockReason = spawnErr.GetDescription();
  }
  if (_spawnBlockReason.empty()) {
    for (auto const& issue : _composeResults.issues) {
      if (issue.severity == superdex::robotics::BotComposeSeverity::Error) {
        _spawnBlockReason = issue.message.empty() ? std::string("Bot composition failed")
                                                  : std::string(issue.message);
        break;
      }
    }
  }
  if (_spawnBlockReason.empty() && !IsValidateOk()) {
    _spawnBlockReason = "Bot validation failed";
  }
}

bool BotAsset::IsValidateOk() const {
  if (!_lastValidateResults.botIssues.empty()) {
    return false;
  }
  for (auto const& issues : _lastValidateResults.linkIssues) {
    if (!issues.empty()) {
      return false;
    }
  }
  for (auto const& issues : _lastValidateResults.jointIssues) {
    if (!issues.empty()) {
      return false;
    }
  }
  return true;
}

bool BotAsset::IsBuildOk() const {
  return _lastBuildOk;
}

void BotAsset::StageThumbnailScene(mochi_renderer::Scene& scene) {
  SceneStage stage(_manager->GetStudio(), "BotThumbnailStage");
  stage.BindRenderScene(&scene);
  stage.StageBot(GetBotPrefab(), StageType::RenderModelOnly, /*hideSkinCoveredLinks=*/true);
}

bool BotAsset::IsSavable() const {
  return !IsReadOnly();
}

bool BotAsset::Save() {
  mochi::ErrorLog e;
  if (IsReadOnly()) {
    MOCHI_LOG_ERROR("Attempting to save read-only Mochi Bot");
    return false;
  }
  auto pathStr = _path.ToString();
  if (_botType == superdex::robotics::BotFileType::ModBotPrefab) {
    superdex::robotics::SaveToFile(_modBotPrefab, pathStr, e);
  } else {
    superdex::robotics::SaveToFile(_botPrefab, pathStr, e);
  }
  if (e.IsOK()) {
    _lastSavedHash = superdex::robotics::HashBotFile(pathStr, mochi::ErrorLog{});
    return true;
  }
  return false;
}

void BotAsset::ShowAssetTileTooltipItems() const {
  ImGui::Text("Bot Hash: %s", GetBotHash().c_str());
}

std::unique_ptr<AssetEditor> BotAsset::CreateEditor(SuperDexStudio* studio) {
  return std::make_unique<BotEditor>(studio, this);
}

std::string const& BotAsset::GetReferencerName() const {
  return GetName();
}

superdex::robotics::BotFileType BotAsset::GetBotFileType() const {
  return _botType;
}

//--------------------------------------------------------------------------------------------------
// REFERENCE TRACKING
//--------------------------------------------------------------------------------------------------

namespace {

// Visit every referenced path in a BotPrefab.
template <typename Fn>
void ForEachPathInBotPrefab(superdex::robotics::BotPrefab const& prefab, Fn const& fn) {
  for (auto const& link : prefab.links) {
    if (!link.shapeFile.empty()) {
      fn(mochi::Path{link.shapeFile.c_str()});
    }
    if (!link.renderModelFile.empty()) {
      fn(mochi::Path{link.renderModelFile.c_str()});
    }
  }
  if (prefab.skin.has_value()) {
    if (!prefab.skin->shapeFile.empty()) {
      fn(mochi::Path{prefab.skin->shapeFile.c_str()});
    }
    if (!prefab.skin->renderModelFile.empty()) {
      fn(mochi::Path{prefab.skin->renderModelFile.c_str()});
    }
  }
  for (auto const& soft : prefab.nestedSoftActors) {
    for (auto const* file : {&soft.shapeFile, &soft.renderModelFile}) {
      if (!file->empty()) {
        fn(mochi::Path{file->c_str()});
      }
    }
  }
}

// Visit every referenced path in a ModBotPrefab.
template <typename Fn>
void ForEachPathInModBotPrefab(superdex::robotics::ModBotPrefab const& params, Fn const& fn) {
  if (!params.base.empty()) {
    fn(mochi::Path{params.base.c_str()});
  }
  for (auto const& mod : params.modifications) {
    std::visit(
        [&](auto const& m) {
          using T = std::decay_t<decltype(m)>;
          if constexpr (
              std::is_same_v<T, superdex::robotics::AttachBot> ||
              std::is_same_v<T, superdex::robotics::ReplaceLinkWithBot>) {
            if (!m.path.empty()) {
              fn(mochi::Path{m.path.c_str()});
            }
          } else if constexpr (
              std::is_same_v<T, superdex::robotics::AttachLink> ||
              std::is_same_v<T, superdex::robotics::ReplaceLink>) {
            if (!m.link.shapeFile.empty()) {
              fn(mochi::Path{m.link.shapeFile.c_str()});
            }
            if (!m.link.renderModelFile.empty()) {
              fn(mochi::Path{m.link.renderModelFile.c_str()});
            }
          } else if constexpr (std::is_same_v<T, superdex::robotics::AttachSkin>) {
            if (!m.skin.shapeFile.empty()) {
              fn(mochi::Path{m.skin.shapeFile.c_str()});
            }
            if (!m.skin.renderModelFile.empty()) {
              fn(mochi::Path{m.skin.renderModelFile.c_str()});
            }
          } else if constexpr (std::is_same_v<T, superdex::robotics::AttachNestedSoftActor>) {
            if (!m.nestedSoftActor.shapeFile.empty()) {
              fn(mochi::Path{m.nestedSoftActor.shapeFile.c_str()});
            }
            if (!m.nestedSoftActor.renderModelFile.empty()) {
              fn(mochi::Path{m.nestedSoftActor.renderModelFile.c_str()});
            }
          }
        },
        mod);
  }
}

// Rewrite a single path field if it matches `oldPath` after normalization.
bool MaybeRewrite(
    mochi::DynamicString& field,
    mochi::Path const& oldPath,
    mochi::Path const& newPath) {
  if (field.empty()) {
    return false;
  }
  if (mochi::Path{field.c_str()} == oldPath) {
    field = newPath.ToString();
    return true;
  }
  return false;
}

} // namespace

void BotAsset::ForEachReferencedPath(
    std::function<void(mochi::Path const&)> const& callback) const {
  ForEachPathInBotPrefab(_botPrefab, callback);
  if (_botType == superdex::robotics::BotFileType::ModBotPrefab) {
    ForEachPathInModBotPrefab(_modBotPrefab, callback);
  }
}

bool BotAsset::RewriteReferencedPath(mochi::Path const& oldPath, mochi::Path const& newPath) {
  bool changed = false;
  for (auto& link : _botPrefab.links) {
    changed |= MaybeRewrite(link.shapeFile, oldPath, newPath);
    changed |= MaybeRewrite(link.renderModelFile, oldPath, newPath);
  }
  if (_botPrefab.skin.has_value()) {
    changed |= MaybeRewrite(_botPrefab.skin->shapeFile, oldPath, newPath);
    changed |= MaybeRewrite(_botPrefab.skin->renderModelFile, oldPath, newPath);
  }
  for (auto& soft : _botPrefab.nestedSoftActors) {
    changed |= MaybeRewrite(soft.shapeFile, oldPath, newPath);
    changed |= MaybeRewrite(soft.renderModelFile, oldPath, newPath);
  }
  if (_botType == superdex::robotics::BotFileType::ModBotPrefab) {
    changed |= MaybeRewrite(_modBotPrefab.base, oldPath, newPath);
    for (auto& mod : _modBotPrefab.modifications) {
      std::visit(
          [&](auto& m) {
            using T = std::decay_t<decltype(m)>;
            if constexpr (
                std::is_same_v<T, superdex::robotics::AttachBot> ||
                std::is_same_v<T, superdex::robotics::ReplaceLinkWithBot>) {
              changed |= MaybeRewrite(m.path, oldPath, newPath);
            } else if constexpr (
                std::is_same_v<T, superdex::robotics::AttachLink> ||
                std::is_same_v<T, superdex::robotics::ReplaceLink>) {
              changed |= MaybeRewrite(m.link.shapeFile, oldPath, newPath);
              changed |= MaybeRewrite(m.link.renderModelFile, oldPath, newPath);
            } else if constexpr (std::is_same_v<T, superdex::robotics::AttachSkin>) {
              changed |= MaybeRewrite(m.skin.shapeFile, oldPath, newPath);
              changed |= MaybeRewrite(m.skin.renderModelFile, oldPath, newPath);
            } else if constexpr (std::is_same_v<T, superdex::robotics::AttachNestedSoftActor>) {
              changed |= MaybeRewrite(m.nestedSoftActor.shapeFile, oldPath, newPath);
              changed |= MaybeRewrite(m.nestedSoftActor.renderModelFile, oldPath, newPath);
            }
          },
          mod);
    }
  }
  if (changed) {
    SetDirty(true);
  }
  return changed;
}

} // namespace superdex::studio
