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

#include "bot_path_resolution.h"
#include "mjcf_utils.h"
#include "urdf_utils.h"

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/json_utils.h>
#include <mochi_physics/utils/mochi_path_remap.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#define XXH_INLINE_ALL
#include "xxhash.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cinttypes>
#include <sstream>
#include <variant>

#if !MOCHI_USE_REFLECTION
#error Reflection is required for the mochi_bots library internals. Please define `MOCHI_USE_REFLECTION=1` in your build system.
#endif

using namespace mochi;
using namespace superdex::robotics;

bool superdex::robotics::IsBotPath(std::string_view path) {
  if (path.ends_with(kBotExtension)) {
    return true;
  }
#if MOCHI_INTERNAL
  if (path.ends_with(kBotExtensionLegacy)) {
    return true;
  }
#endif
  return false;
}

bool superdex::robotics::IsBotScenePath(std::string_view path) {
  if (path.ends_with(kBotSceneExtension)) {
    return true;
  }
#if MOCHI_INTERNAL
  if (path.ends_with(kBotSceneExtensionLegacy)) {
    return true;
  }
#endif
  return false;
}

bool superdex::robotics::IsBotTaskPath(std::string_view path) {
  if (path.ends_with(kBotTaskExtension)) {
    return true;
  }
#if MOCHI_INTERNAL
  if (path.ends_with(kBotTaskExtensionLegacy)) {
    return true;
  }
#endif
  return false;
}

static std::filesystem::path GetDirectoryPath(std::filesystem::path const& path) {
  return path.parent_path();
}

void superdex::robotics::EnsureDirectoriesCreated(std::filesystem::path const& path, Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto parentDir = std::filesystem::path(path).parent_path();
  if (!parentDir.empty() && !std::filesystem::exists(parentDir)) {
    std::error_code ec;
    std::filesystem::create_directories(parentDir, ec);
    MOCHI_ERROR_IF(ec, error, "Failed to create directory path for saving.");
    MOCHI_ERROR_RETURN(error);
  }
}

std::optional<std::filesystem::path> superdex::robotics::FindRootMarker(
    std::filesystem::path const& dir) {
  auto const canonical = dir / kRootMarkerFile;
  if (std::filesystem::exists(canonical)) {
    return canonical;
  }
#if MOCHI_INTERNAL
  auto const legacy = dir / kRootMarkerFileLegacy;
  if (std::filesystem::exists(legacy)) {
    return legacy;
  }
#endif
  return std::nullopt;
}

std::filesystem::path superdex::robotics::NormalizeBotPath(std::filesystem::path const& path) {
  auto normalized = std::filesystem::absolute(path).lexically_normal();
  // "a/b/" normalizes with a trailing separator, which would make an otherwise equal path compare
  // unequal; filename() is empty exactly in that case.
  if (!normalized.has_filename()) {
    normalized = normalized.parent_path();
  }
  return normalized;
}

bool superdex::robotics::IsAssetRoleSubdirName(std::string_view name) {
  return std::ranges::any_of(kAssetRoleSubdirs, [name](std::string_view subdir) {
    return EqualsCaseInsensitive(name, subdir);
  });
}

std::filesystem::path superdex::robotics::FindAssetBaseFolder(
    std::filesystem::path const& originDir) {
  auto dir = NormalizeBotPath(originDir);
  // Ascend to the nearest role-folder ancestor and take its parent, so a file partitioned into a
  // subfolder of one (`cad/internal/`) still anchors on the asset rather than on the subfolder.
  for (auto current = dir;;) {
    auto parent = current.parent_path();
    if (parent.empty() || parent == current) {
      break; // filesystem root: no role folder on the way up
    }
    if (IsAssetRoleSubdirName(current.filename().string())) {
      return parent;
    }
    current = std::move(parent);
  }
  return dir;
}

AssetFolderLayout superdex::robotics::DetectAssetFolderLayout(
    std::filesystem::path const& originDir) {
  auto const dir = NormalizeBotPath(originDir);
  // FindAssetBaseFolder moves off `dir` exactly when it found a role-folder ancestor, so this is
  // the same walk asking "are we inside a role folder", subfolders included.
  if (FindAssetBaseFolder(dir) != dir) {
    return AssetFolderLayout::RoleSubdirs;
  }
  std::error_code ec;
  for (auto const& subdir : kAssetRoleSubdirs) {
    if (std::filesystem::is_directory(dir / std::filesystem::path(subdir), ec)) {
      return AssetFolderLayout::RoleSubdirs;
    }
  }
  return AssetFolderLayout::Flat;
}

std::filesystem::path superdex::robotics::AssetRoleFolderForWrite(
    std::filesystem::path const& originDir,
    std::string_view roleSubdir) {
  auto base = FindAssetBaseFolder(originDir);
  if (roleSubdir.empty()) {
    return base;
  }
  if (EqualsCaseInsensitive(roleSubdir, kIntermediatesSubdir) ||
      DetectAssetFolderLayout(originDir) == AssetFolderLayout::RoleSubdirs) {
    return base / std::filesystem::path(roleSubdir);
  }
  return base;
}

std::optional<std::filesystem::path> superdex::robotics::FindBotsRoot(
    std::filesystem::path const& startPath) {
  auto dir = NormalizeBotPath(startPath);
  if (!std::filesystem::is_directory(dir)) {
    dir = dir.parent_path();
  }
  while (!dir.empty()) {
    if (FindRootMarker(dir).has_value()) {
      return dir;
    }
    auto parent = dir.parent_path();
    if (parent == dir) {
      break;
    }
    dir = parent;
  }
  return std::nullopt;
}

std::string superdex::robotics::GetBotSceneBaseRoot(
    std::string_view sceneFilePath,
    std::string_view baseScenePath) {
  if (auto botsRoot = FindBotsRoot(std::filesystem::path(std::string(sceneFilePath)))) {
    return botsRoot->string();
  }
  return std::filesystem::path(std::string(baseScenePath)).parent_path().string();
}

// Returns true if `name` is a valid tag identifier (the part after the leading '@').
// Identifier rules: every character must be a letter, digit, or underscore.
static bool IsValidTagIdentifier(std::string_view name) {
  if (name.empty()) {
    return false;
  }
  auto isAllowed = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
  for (char c : name) {
    if (!isAllowed(c)) {
      return false;
    }
  }
  return true;
}

// Returns the number of path components that are exactly "..".
// Backslashes are normalized to forward slashes so behavior is consistent on POSIX
// (where std::filesystem treats only '/' as a separator) and Windows. Leading
// separators are stripped so that prefixes like "//" don't get parsed as a Windows
// UNC root-name (which would hide a following ".." from the iterator).
static int CountParentDirComponents(std::string_view path) {
  std::string normalized(path);
  std::ranges::replace(normalized, '\\', '/');
  size_t const firstNonSlash = normalized.find_first_not_of('/');
  normalized.erase(0, firstNonSlash == std::string::npos ? normalized.size() : firstNonSlash);
  int count = 0;
  for (auto const& component : std::filesystem::path{normalized}) {
    if (component == "..") {
      ++count;
    }
  }
  return count;
}

// Returns true if any path component is exactly "..".
static bool ContainsParentDirComponent(std::string_view path) {
  return CountParentDirComponents(path) > 0;
}

// Used to determine of a .superdex_root file should be parsed.
static bool IsWhitespaceOnly(std::string_view s) {
  return std::ranges::all_of(s, [](unsigned char c) { return std::isspace(c) != 0; });
}

ParsedRootFile superdex::robotics::ParseRootFile(
    std::filesystem::path const& rootFilePath,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string contents = ReadFileString(rootFilePath, error);
  MOCHI_ERROR_RETURN(error, {});

  ParsedRootFile result;
  result.rootDir = rootFilePath.parent_path();

  if (contents.empty() || IsWhitespaceOnly(contents)) {
    return result;
  }

  std::unordered_map<std::string, std::string> rawTags;
  bool const success =
      SReflect::FromJsonString(rawTags, contents, SReflect::DeserializeFlags::Default);
  if (!success) {
    MOCHI_ERROR_SET(
        error, "Failed to deserialize .superdex_root JSON (expected object of @tag : path).");
    return {};
  }

  for (auto const& [key, valueStr] : rawTags) {
    if (key.empty() || key.front() != '@' ||
        !IsValidTagIdentifier(std::string_view(key).substr(1))) {
      MOCHI_LOG_ERROR(
          "Invalid tag key '%s' in .superdex_root: must start with '@' followed by only letters, digits, or underscores.",
          key.c_str());
      MOCHI_ERROR_SET(error, "Invalid tag key in .superdex_root.");
      return {};
    }
    std::filesystem::path tagPath(valueStr);
    if (tagPath.is_relative()) {
      tagPath = result.rootDir / tagPath;
    }
    auto const resolved = NormalizeBotPath(tagPath);
    if (!FindRootMarker(resolved).has_value()) {
      /* Tag target directory has no .superdex_root marker. Log a warning
       * but still store the tag — it may never be referenced at runtime
       * if the environment does not use that tag. */
      MOCHI_LOG_WARNING(
          "Tag '%s' in .superdex_root targets '%s' which has no '%s' marker — "
          "will fail if this tag is actually referenced.",
          key.c_str(),
          resolved.generic_string().c_str(),
          std::string(kRootMarkerFile).c_str());
    }
    result.tags.emplace(key, resolved);
  }

  return result;
}

/* @brief The path to load for a resolved bot path, through the path remap table when one is
 * installed. Empty when an applied asset snapshot refuses it (see @ref ApplyAssetSnapshot). */
static std::filesystem::path RemapResolvedPath(std::filesystem::path const& resolved) {
  if (!IsPathRemapActive()) {
    return resolved;
  }
  return std::string(RemapPath(resolved.generic_string()));
}

/* @brief @ref ResolveBotPath without its failure log. */
static std::filesystem::path ResolveBotPathUnlogged(
    std::string_view input,
    std::filesystem::path const& basePath,
    int maxParentDepth,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  if (input.empty()) {
    return {};
  }

  // A file-relative path may ascend at most maxParentDepth parent directories (0 = descendant-only,
  // the default for bots). // and @tag remainders remain strictly descendant (checked per-branch).
  if (CountParentDirComponents(input) > maxParentDepth) {
    MOCHI_ERROR_SET(
        error, "Bot path ascends beyond the permitted number of parent ('..') directories.");
    return {};
  }

  if (input.starts_with(kTagPrefix)) {
    // Find the end of the tag (first '/' or '\\').
    size_t const slashPos = input.find_first_of("/\\");
    std::string_view tagName =
        slashPos == std::string_view::npos ? input : input.substr(0, slashPos);
    std::string_view remainder =
        slashPos == std::string_view::npos ? std::string_view{} : input.substr(slashPos + 1);

    auto rootDir = FindBotsRoot(basePath);
    if (!rootDir) {
      MOCHI_ERROR_SET(error, "No .superdex_root marker found for tagged path.");
      return {};
    }
    auto parsed = ParseRootFile(*FindRootMarker(*rootDir), error);
    MOCHI_ERROR_RETURN(error, {});
    auto it = parsed.tags.find(std::string(tagName));
    if (it == parsed.tags.end()) {
      MOCHI_ERROR_SET(error, "Tag is not defined in .superdex_root.");
      return {};
    }
    if (remainder.empty()) {
      return it->second;
    }
    if (std::filesystem::path(remainder).is_absolute()) {
      MOCHI_ERROR_SET(error, "Tagged-path remainder must not be an absolute path.");
      return {};
    }
    // maxParentDepth relaxes only the file-relative form; a @tag reference stays descendant-only.
    if (ContainsParentDirComponent(remainder)) {
      MOCHI_ERROR_SET(error, "Tagged-path remainder must not contain '..' components.");
      return {};
    }
    return NormalizeBotPath(it->second / remainder);
  }

  if (input.starts_with(kRootPrefix)) {
    auto rootDir = FindBotsRoot(basePath);
    if (!rootDir) {
      MOCHI_ERROR_SET(error, "Path uses // prefix but no marker found");
      return {};
    }
    auto remainder = input.substr(kRootPrefix.size());
    if (std::filesystem::path(remainder).is_absolute()) {
      MOCHI_ERROR_SET(error, "// root-prefixed path remainder must not be an absolute path.");
      return {};
    }
    // maxParentDepth relaxes only the file-relative form; a // reference stays descendant-only.
    if (ContainsParentDirComponent(remainder)) {
      MOCHI_ERROR_SET(error, "// root-prefixed path remainder must not contain '..' components.");
      return {};
    }
    return NormalizeBotPath(*rootDir / remainder);
  }

  std::filesystem::path inputAsPath(input);
  if (inputAsPath.is_absolute()) {
    MOCHI_ERROR_SET(
        error, "Absolute bot paths are not allowed; use //, @tag/, or a file-relative path.");
    return {};
  }

  // Plain relative path; join with basePath's directory.
  auto const dir = GetDirectoryPath(basePath);
  return NormalizeBotPath(dir / inputAsPath);
}

std::filesystem::path superdex::robotics::ResolveBotPath(
    std::string_view input,
    std::filesystem::path const& basePath,
    int maxParentDepth,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  auto const resolved = ResolveBotPathUnlogged(input, basePath, maxParentDepth, error);
  if (!error.IsOK()) {
    MOCHI_LOG_ERROR("Error resolving bot path: %s", std::string(input).c_str());
    return {};
  }
  auto remapped = RemapResolvedPath(resolved);
  MOCHI_ERROR_IF(
      !resolved.empty() && remapped.empty(),
      error,
      "The applied asset snapshot does not pin this file.");
  return remapped;
}

std::string superdex::robotics::RemapBotFilePath(std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string remapped(RemapPath(path));
  MOCHI_ERROR_IF(
      remapped.empty() && !path.empty(),
      error,
      "The applied asset snapshot does not pin this file.");
  return remapped;
}

std::optional<std::filesystem::path> superdex::robotics::TryResolveBotPath(
    std::string_view input,
    std::filesystem::path const& basePath,
    int maxParentDepth) {
  Error error;
  auto const resolved = ResolveBotPathUnlogged(input, basePath, maxParentDepth, error);
  if (!error.IsOK()) {
    return std::nullopt;
  }
  auto remapped = RemapResolvedPath(resolved);
  if (!resolved.empty() && remapped.empty()) {
    return std::nullopt;
  }
  return remapped;
}

// UnresolveBotPath, with rule 1 (the file-relative form) optional for UnresolveBotPathFromRoot.
static DynamicString UnresolveBotPathImpl(
    std::filesystem::path const& absPath,
    std::filesystem::path const& basePath,
    int maxParentDepth,
    bool allowFileRelative,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  // Empty input -> empty output.
  if (absPath.empty()) {
    return {};
  }
  // Defensive: an already-relative input has no canonical form to derive; pass through.
  if (!absPath.is_absolute()) {
    return DynamicString{absPath.generic_string()};
  }

  // Normalized, not canonicalized: a bot may name a file this build does not have, and that
  // reference has to anchor to the same text from the source tree as from an extracted archive.
  auto const canonical = NormalizeBotPath(absPath);

  // Helper: compute a relative form against `dir` if it ascends at most `allowedParentDepth`
  // parent directories (0 = descendant-only).
  auto tryRelative = [&canonical](
                         std::filesystem::path const& dir,
                         int allowedParentDepth) -> std::optional<std::string> {
    if (dir.empty()) {
      return std::nullopt;
    }
    /* Lexical, to match: std::filesystem::relative would canonicalize both operands and undo it. */
    auto rel = canonical.lexically_relative(NormalizeBotPath(dir));
    if (rel.empty()) {
      return std::nullopt;
    }
    auto s = rel.generic_string();
    if (CountParentDirComponents(s) > allowedParentDepth) {
      return std::nullopt;
    }
    return s;
  };

  // The // and @tag forms can never encode a parent ('..') hop, so they resolve descendant-only for
  // every caller -- independent of maxParentDepth, which governs only the file-relative form (rule
  // 1) below.
  constexpr int kDescendantOnly = 0;

  // Rule 1: file-relative to basePath's parent directory, ascending at most maxParentDepth levels.
  // Normalized the same way as `canonical` above, so both sides of the comparison agree on what a
  // path means; see NormalizeBotPath for why that normalization does not resolve symlinks.
  if (allowFileRelative) {
    auto const baseDir = NormalizeBotPath(GetDirectoryPath(basePath));
    if (auto rel = tryRelative(baseDir, maxParentDepth)) {
      return DynamicString{*rel};
    }
  }

  // Locate the nearest .superdex_root for rules 2 and 3.
  auto const rootDirOpt = FindBotsRoot(basePath);

  // Rule 2: //root-prefixed descendant of the nearest bots root (always descendant-only).
  if (rootDirOpt) {
    if (auto rel = tryRelative(*rootDirOpt, kDescendantOnly)) {
      return DynamicString{std::string(kRootPrefix) + *rel};
    }
  }

  // Rule 3: @tag/... — pick the most specific tag whose directory is an
  // ancestor of the absolute path. Specificity is path-component count of the
  // tag's target directory (semantic depth). std::map iteration is sorted by
  // tag name, so equal-depth ties are broken by lexicographically smallest
  // name (and the strict `>` keeps the first one seen).
  if (rootDirOpt) {
    auto const parsed = ParseRootFile(*FindRootMarker(*rootDirOpt), error);
    MOCHI_ERROR_RETURN(error, {});
    std::string bestTag;
    std::string bestRel;
    size_t bestDepth = 0;
    for (auto const& [tagName, tagDir] : parsed.tags) {
      // A @tag reference is always descendant-only, regardless of maxParentDepth.
      auto rel = tryRelative(tagDir, kDescendantOnly);
      if (!rel) {
        continue;
      }
      auto const depth = static_cast<size_t>(std::distance(tagDir.begin(), tagDir.end()));
      if (bestTag.empty() || depth > bestDepth) {
        bestTag = tagName;
        bestRel = std::move(*rel);
        bestDepth = depth;
      }
    }
    if (!bestTag.empty()) {
      // bestRel may be "." when the path equals the tag directory itself.
      if (bestRel == ".") {
        return DynamicString{bestTag};
      }
      return DynamicString{bestTag + "/" + bestRel};
    }
  }

  // No relative form available. Absolute bot paths are not allowed.
  MOCHI_LOG_ERROR(
      "Cannot express path as a bot-relative reference: %s", canonical.generic_string().c_str());
  MOCHI_ERROR_SET(
      error,
      "Path is not reachable via the base file directory, the //-root, or any @tag; absolute bot paths are not allowed.");
  return {};
}

DynamicString superdex::robotics::UnresolveBotPath(
    std::filesystem::path const& absPath,
    std::filesystem::path const& basePath,
    int maxParentDepth,
    Error& error) {
  return UnresolveBotPathImpl(absPath, basePath, maxParentDepth, /*allowFileRelative=*/true, error);
}

DynamicString superdex::robotics::UnresolveBotPathFromRoot(
    std::filesystem::path const& absPath,
    std::filesystem::path const& basePath,
    Error& error) {
  return UnresolveBotPathImpl(
      absPath, basePath, kBotPathMaxParentDepth, /*allowFileRelative=*/false, error);
}

void superdex::robotics::MakePathRelative(
    DynamicString& path,
    std::filesystem::path const& basePath,
    int maxParentDepth,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (path.empty()) {
    return;
  }
  std::string_view const pathView(path.c_str(), path.size());
  if (pathView.starts_with(kRootPrefix) || pathView.starts_with(kTagPrefix)) {
    return;
  }
  std::filesystem::path fsPath(path.c_str());
  if (!fsPath.is_absolute()) {
    return;
  }
  auto const result = UnresolveBotPath(fsPath, basePath, maxParentDepth, error);
  MOCHI_ERROR_RETURN(error);
  path = result;
}

void superdex::robotics::MakePathAbsolute(
    DynamicString& path,
    std::filesystem::path const& basePath,
    int maxParentDepth,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (path.empty()) {
    return;
  }
  std::string_view pathView(path.c_str(), path.size());
  auto resolved = ResolveBotPath(pathView, basePath, maxParentDepth, error);
  MOCHI_ERROR_RETURN(error);
  if (resolved.empty()) {
    return;
  }
  path = DynamicString(resolved.generic_string());
}

void superdex::robotics::MakeParamsPathRelative(
    DynamicString& params,
    std::filesystem::path const& basePath,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  // A `params` field is path-or-inline-JSON; only resolve the path form (inline JSON has no path).
  if (IsInlineJson(std::string_view(params.c_str(), params.size()))) {
    return;
  }
  MakePathRelative(params, basePath, kBotPathMaxParentDepth, error);
}

void superdex::robotics::MakeParamsPathAbsolute(
    DynamicString& params,
    std::filesystem::path const& basePath,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  // A `params` field is path-or-inline-JSON; only resolve the path form (inline JSON has no path).
  if (IsInlineJson(std::string_view(params.c_str(), params.size()))) {
    return;
  }
  MakePathAbsolute(params, basePath, kBotPathMaxParentDepth, error);
}

namespace {
template <typename T>
void MakeFilePathsRelative(T& obj, std::filesystem::path const& basePath, Error& error) {
  MOCHI_ERROR_RETURN(error);
  ForEachFilePath(obj, [&](DynamicString& path, SReflect::FieldTypeInfo const&, void const*) {
    MakePathRelative(path, basePath, kBotPathMaxParentDepth, error);
  });
}

template <typename T>
void MakeFilePathsAbsolute(T& obj, std::filesystem::path const& basePath, Error& error) {
  MOCHI_ERROR_RETURN(error);
  ForEachFilePath(obj, [&](DynamicString& path, SReflect::FieldTypeInfo const&, void const*) {
    MakePathAbsolute(path, basePath, kBotPathMaxParentDepth, error);
  });
}
} // namespace

void superdex::robotics::MakePathsRelative(
    BotPrefab& botPrefab,
    std::filesystem::path const& basePath,
    Error& error) {
  MakeFilePathsRelative(botPrefab, basePath, error);
}

void superdex::robotics::MakePathsAbsolute(
    BotPrefab& botPrefab,
    std::filesystem::path const& basePath,
    Error& error) {
  MakeFilePathsAbsolute(botPrefab, basePath, error);
}

void superdex::robotics::MakePathsRelative(
    ModBotPrefab& modBotPrefab,
    std::filesystem::path const& basePath,
    Error& error) {
  MakeFilePathsRelative(modBotPrefab, basePath, error);
}

void superdex::robotics::MakePathsAbsolute(
    ModBotPrefab& modBotPrefab,
    std::filesystem::path const& basePath,
    Error& error) {
  MakeFilePathsAbsolute(modBotPrefab, basePath, error);
}

BotPrefab superdex::robotics::LoadBotPrefabFromUrdfFile(std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotPrefab botPrefab;
  UrdfImportInfo info;
  LoadBotPrefabFromUrdfFile(botPrefab, path, info, error);
  ExpandUrdfGeomLinks(botPrefab, info, error);
  MOCHI_ERROR_RETURN(error, {});
  return botPrefab;
}

BotPrefab superdex::robotics::LoadBotPrefabFromUrdfFile(
    std::string_view path,
    UrdfImportInfo& info,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotPrefab botPrefab;
  LoadBotPrefabFromUrdfFile(botPrefab, path, info, error);
  MOCHI_ERROR_RETURN(error, {});
  return botPrefab;
}

// Assigns mesh geoms and contact rules to a freshly parsed MJCF prefab. Primitive geoms have no
// file to point at, so they are reported rather than assigned.
static void FinishMjcfPrefab(BotPrefab& botPrefab, MjcfImportInfo const& info, Error& error) {
  ExpandMjcfGeomLinks(botPrefab, info, error);
  MOCHI_ERROR_RETURN(error);
  ApplyMjcfContactFilter(botPrefab, info);
  int numPrimitives = 0;
  for (auto const& body : info.bodies) {
    for (auto const& geom : body.geoms) {
      numPrimitives += IsPrimitiveGeom(geom.type) && (geom.isCollision || geom.isVisual) ? 1 : 0;
    }
  }
  if (numPrimitives > 0) {
    MOCHI_LOG_WARNING(
        "MJCF import: %d primitive geoms (box, capsule, cylinder, ellipsoid, sphere) were not "
        "assigned; only mesh geoms are loaded at runtime. Import the MJCF in SuperDex Studio to "
        "convert them.",
        numPrimitives);
  }
}

BotPrefab superdex::robotics::LoadBotPrefabFromMjcfFile(std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotPrefab botPrefab;
  MjcfImportInfo info;
  LoadBotPrefabFromMjcfFile(botPrefab, path, info, error);
  FinishMjcfPrefab(botPrefab, info, error);
  MOCHI_ERROR_RETURN(error, {});
  return botPrefab;
}

BotPrefab superdex::robotics::LoadBotPrefabFromMjcfFile(
    std::string_view path,
    MjcfImportInfo& info,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotPrefab botPrefab;
  LoadBotPrefabFromMjcfFile(botPrefab, path, info, error);
  MOCHI_ERROR_RETURN(error, {});
  return botPrefab;
}

BotPrefab superdex::robotics::LoadBotPrefabFromMjcfString(
    std::string_view xmlString,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotPrefab botPrefab;
  MjcfImportInfo info;
  LoadBotPrefabFromMjcfXml(botPrefab, xmlString, info, error);
  FinishMjcfPrefab(botPrefab, info, error);
  MOCHI_ERROR_RETURN(error, {});
  return botPrefab;
}

void superdex::robotics::SaveToFile(
    BotPrefab const& botPrefab,
    std::string_view path,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (IsBotPath(path)) {
    EnsureDirectoriesCreated(path, error);
    MOCHI_ERROR_RETURN(error);
    auto temp = botPrefab;
    MakePathsRelative(temp, path, error);
    MOCHI_ERROR_RETURN(error);
    bool const success = SReflect::SaveToJsonFile(temp, std::string(path).c_str());
    if (!success) {
      MOCHI_LOG_ERROR("Failed to save BotPrefab to: %s", std::string(path).c_str());
    }
    MOCHI_ERROR_IF(!success, error, "Failed to save BotPrefab to .superdex_bot (JSON) file");
  } else {
    MOCHI_LOG_ERROR("Failed to save BotPrefab to: %s", std::string(path).c_str());
    MOCHI_ERROR_SET(error, "Unsupported file extension; expected .superdex_bot");
  }
}

DynamicString superdex::robotics::WriteToJsonString(BotPrefab const& botPrefab, Error& error) {
  MOCHI_ERROR_RETURN(error, "");
  auto json = SReflect::ToJsonString(botPrefab, true);
  return DynamicString{json.c_str(), json.size()};
}

namespace {
// Leave out an override entry's absent `value` or `was`, and one whose text is not JSON (so it
// reloads as missing, never as null); an explicit null is kept.
void OmitAbsentOverrideValues(DynamicArray<BotMod> const& mods, picojson::value& modsJson) {
  auto const isAbsent = [](BotJsonValue const& value) {
    picojson::value parsed;
    return value.text.empty() || !SReflect::FromJsonString(parsed, std::string(value.text));
  };
  auto& modsArr = modsJson.get<picojson::array>();
  for (size_t m = 0; m < mods.size() && m < modsArr.size(); ++m) {
    auto const* block = std::get_if<Override>(&mods[m]);
    if (block == nullptr) {
      continue;
    }
    auto& override = modsArr[m].get<picojson::object>()["Override"];
    auto& entries = override.get<picojson::object>()["entries"].get<picojson::array>();
    for (size_t i = 0; i < block->entries.size() && i < entries.size(); ++i) {
      auto& entry = entries[i].get<picojson::object>();
      if (isAbsent(block->entries[i].value)) {
        entry.erase("value");
      }
      if (isAbsent(block->entries[i].was)) {
        entry.erase("was");
      }
    }
  }
}

std::string ModBotJsonText(ModBotPrefab const& modBotPrefab) {
  picojson::value json;
  SReflect::ToJsonValue(modBotPrefab, json);
  if (!modBotPrefab.modifications.empty()) {
    OmitAbsentOverrideValues(
        modBotPrefab.modifications, json.get<picojson::object>()["modifications"]);
  }
  return json.serialize(true);
}
} // namespace

DynamicString superdex::robotics::WriteToJsonString(
    ModBotPrefab const& modBotPrefab,
    Error& error) {
  MOCHI_ERROR_RETURN(error, "");
  std::string const json = ModBotJsonText(modBotPrefab);
  return {json.c_str(), json.size()};
}

DynamicString superdex::robotics::WriteToJsonString(
    DynamicArray<BotMod> const& mods,
    Error& error) {
  MOCHI_ERROR_RETURN(error, "");
  picojson::value json;
  SReflect::ToJsonValue(mods, json);
  OmitAbsentOverrideValues(mods, json);
  std::string const text = json.serialize(true);
  return DynamicString{text.c_str(), text.size()};
}

bool superdex::robotics::IsInlineJson(std::string_view value) {
  for (char const c : value) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      continue;
    }
    return c == '{' || c == '[';
  }
  return false; // empty or all-whitespace -> treat as (empty) path, not inline JSON
}

namespace {
bool MayHoldFilePaths(SReflect::TypeInfo const& type) {
  using SReflect::CoreType;
  return type._coreType == CoreType::CT_struct || type._coreType == CoreType::CT_array ||
      type._coreType == CoreType::CT_optional || type._coreType == CoreType::CT_variant;
}

// Returns true if visit changed the path.
bool VisitFilePath(
    void* value,
    SReflect::FieldTypeInfo const& field,
    mochi::attribute::FilePath const& filePath,
    void const* owner,
    FilePathVisitor visit) {
  auto const& stringType = static_cast<SReflect::StringTypeInfo const&>(*field._innerTypeInfo);
  std::string_view const original = stringType.GetString(value);
  if (original.empty() || (filePath._allowsInlineJson && IsInlineJson(original))) {
    return false;
  }
  DynamicString path{original.data(), original.size()};
  visit(path, field, owner);
  if (std::string_view(path) == original) {
    return false;
  }
  stringType.SetString(value, path);
  return true;
}

// Returns true if a path was changed.
bool VisitFilePaths(void* obj, SReflect::TypeInfo const& type, FilePathVisitor visit) {
  using SReflect::CoreType;
  bool changed = false;
  if (type._coreType == CoreType::CT_struct) {
    auto const& structType = static_cast<SReflect::StructTypeInfo const&>(type);
    for (SReflect::FieldTypeInfo const* field : structType._fields) {
      SReflect::TypeInfo const& inner = *field->_innerTypeInfo;
      auto const* filePath = inner._coreType == CoreType::CT_string
          ? field->GetAttribute<mochi::attribute::FilePath>()
          : nullptr;
      if (filePath == nullptr && !MayHoldFilePaths(inner)) {
        continue;
      }
      // ModifyValue writes a property back only when the callback returns true.
      field->ModifyValue(obj, [&](void* value) {
        bool const fieldChanged = filePath != nullptr
            ? VisitFilePath(value, *field, *filePath, obj, visit)
            : VisitFilePaths(value, inner, visit);
        changed |= fieldChanged;
        return fieldChanged;
      });
    }
  } else if (type._coreType == CoreType::CT_array) {
    auto const& arrayType = static_cast<SReflect::ArrayTypeInfo const&>(type);
    if (MayHoldFilePaths(*arrayType._innerTypeInfo)) {
      size_t const size = arrayType.GetNumElements(obj);
      for (size_t i = 0; i < size; ++i) {
        changed |= VisitFilePaths(arrayType.GetElement(obj, i), *arrayType._innerTypeInfo, visit);
      }
    }
  } else if (type._coreType == CoreType::CT_optional) {
    auto const& optionalType = static_cast<SReflect::OptionalTypeInfo const&>(type);
    if (void* value = optionalType.GetOptionalValue(obj)) {
      changed = VisitFilePaths(value, *optionalType._innerTypeInfo, visit);
    }
  } else if (type._coreType == CoreType::CT_variant) {
    auto const& variantType = static_cast<SReflect::VariantTypeInfo const&>(type);
    std::size_t const index = variantType.GetInnerTypeIndex(obj);
    if (index < variantType._innerTypes.size()) {
      changed =
          VisitFilePaths(variantType.GetInnerObject(obj), *variantType._innerTypes[index], visit);
    }
  }
  return changed;
}
} // namespace

void superdex::robotics::ForEachFilePath(
    void* obj,
    SReflect::TypeInfo const& type,
    FilePathVisitor visit) {
  VisitFilePaths(obj, type, visit);
}

namespace {
// Fold each sensor's legacy typeName/paramsFile keys into type/params and clear the legacy fields.
void ApplyLegacyFieldsToSensors(DynamicArray<BotSensorPrefab>& sensors) {
  for (auto& sensor : sensors) {
    if (sensor.type.empty() && !sensor._legacyTypeName.empty()) {
      sensor.type = sensor._legacyTypeName;
    }
    if (sensor.params.empty() && !sensor._legacyParamsFile.empty()) {
      sensor.params = sensor._legacyParamsFile;
    }
    sensor._legacyTypeName = {};
    sensor._legacyParamsFile = {};
  }
}
} // namespace

void superdex::robotics::ApplyLegacyBotSensorFields(BotPrefab& botPrefab) {
  for (auto& link : botPrefab.links) {
    ApplyLegacyFieldsToSensors(link.sensors);
  }
}

void superdex::robotics::ApplyLegacyBotSensorFields(ModBotPrefab& modBotPrefab) {
  // Mod bots carry inline links (with sensors) via AttachLink/ReplaceLink modifications; fold their
  // legacy sensor fields exactly as for a base bot. AttachBot/ReplaceLinkWithBot instead reference
  // external .superdex_bot files, whose sensors are folded when those files are loaded.
  for (auto& mod : modBotPrefab.modifications) {
    if (auto* attach = std::get_if<AttachLink>(&mod)) {
      ApplyLegacyFieldsToSensors(attach->link.sensors);
    } else if (auto* replace = std::get_if<ReplaceLink>(&mod)) {
      ApplyLegacyFieldsToSensors(replace->link.sensors);
    }
  }
}

namespace {
// Restore the pre-migration default for a legacy joint. BotJointPrefab::type used to default to
// ArticulatedJointType::Hard but now defaults to ArticulatedJointType::Invalid, so files authored
// before the change omit "type" and deserialize as Invalid.
void ApplyLegacyJointTypeDefault(BotJointPrefab& joint) {
  if (joint.type == ArticulatedJointType::Invalid) {
    joint.type = ArticulatedJointType::Hard;
  }
}
} // namespace

void superdex::robotics::ApplyLegacyBotJointTypes(BotPrefab& botPrefab) {
  for (auto& joint : botPrefab.joints) {
    ApplyLegacyJointTypeDefault(joint);
  }
}

void superdex::robotics::ApplyLegacyBotJointTypes(ModBotPrefab& modBotPrefab) {
  // Mod bots carry inline connecting joints via AttachLink/AttachBot modifications; default their
  // type exactly as for a base bot's joints. BuildBot pushes these joints into the assembled bot
  // as-is, so without this a legacy mod's connecting joint stays Invalid. ReplaceLink /
  // ReplaceLinkWithBot carry no joint.
  for (auto& mod : modBotPrefab.modifications) {
    if (auto* attach = std::get_if<AttachLink>(&mod)) {
      ApplyLegacyJointTypeDefault(attach->joint);
    } else if (auto* attachBot = std::get_if<AttachBot>(&mod)) {
      ApplyLegacyJointTypeDefault(attachBot->joint);
    }
  }
}

BotPrefab superdex::robotics::ReadFromJsonString(std::string_view json, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotPrefab outBotPrefab;
  bool const success = SReflect::FromJsonString(
      outBotPrefab, std::string(json), SReflect::DeserializeFlags::Default);
  MOCHI_ERROR_IF(!success, error, "Failed to deserialize BotPrefab from JSON string");
  MOCHI_ERROR_RETURN(error, {});
  ApplyLegacyBotSensorFields(outBotPrefab);
  RebuildBotData(outBotPrefab, error);
  return outBotPrefab;
}

void superdex::robotics::SaveToFile(
    ModBotPrefab const& modBotPrefab,
    std::string_view path,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (IsBotPath(path)) {
    EnsureDirectoriesCreated(path, error);
    MOCHI_ERROR_RETURN(error);
    auto temp = modBotPrefab;
    MakePathsRelative(temp, path, error);
    MOCHI_ERROR_RETURN(error);
    std::string const json = ModBotJsonText(temp);
    WriteFile(std::string(path), Span<char const>(json.data(), json.size()), error);
    if (!error.IsOK()) {
      MOCHI_LOG_ERROR("Failed to save ModBotPrefab to: %s", std::string(path).c_str());
    }
  } else {
    MOCHI_LOG_ERROR("Failed to save ModBotPrefab to: %s", std::string(path).c_str());
    MOCHI_ERROR_SET(error, "Unsupported file extension; expected .superdex_bot");
  }
}

void superdex::robotics::SaveToFile(
    BotScenePrefab const& scenePrefab,
    std::string_view path,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!IsBotScenePath(path), error, "Unsupported file format; expected .superdex_scene");
  MOCHI_ERROR_RETURN(error);
  EnsureDirectoriesCreated(std::filesystem::path(std::string(path)), error);
  MOCHI_ERROR_RETURN(error);
  // Convert any absolute in-memory paths back to the on-disk relative form (//, @tag/, or
  // file-relative), mirroring the resolution done by LoadBotScenePrefabFromFile (ResolvePaths).
  // Symmetric with SaveToFile(BotPrefab) / SaveToFile(ModBotPrefab). MakePathRelative is a
  // no-op on paths that are already relative.
  auto temp = scenePrefab;
  std::filesystem::path const basePath{std::string(path)};
  MakePathRelative(temp.scene.baseScene, basePath, kBotPathMaxParentDepth, error);
  for (auto& prefab : temp.scene.spawnablePrefabs) {
    MakePathRelative(prefab.path, basePath, kBotPathMaxParentDepth, error);
  }
  for (auto& bot : temp.bots) {
    MakePathRelative(bot.path, basePath, kBotPathMaxParentDepth, error);
    for (auto& ctrl : bot.controllers) {
      MakeParamsPathRelative(ctrl.params, basePath, error);
    }
  }
  for (auto& sensor : temp.sensors) {
    MakeParamsPathRelative(sensor.params, basePath, error);
  }
  MOCHI_ERROR_RETURN(error);
  // Each controller's initArgs is a JsonString-tagged field, so plain SReflect serialization emits
  // it as a nested "initArgs" object (empty ones omitted via NoSerializeDefaults). No bespoke
  // splicing needed.
  SaveParamsToFile(temp, path, error);
}

static void HashFileIntoState(XXH3_state_t* state, std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const data = mochi::ReadFileBytes(std::filesystem::path(path), error);
  MOCHI_ERROR_RETURN(error);
  XXH3_64bits_update(state, data.data(), data.size());
}

DynamicString superdex::robotics::HashBotFile(std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  XXH3_state_t* state = XXH3_createState();
  MOCHI_DEFER(XXH3_freeState(state));
  XXH3_64bits_reset(state);
  std::string botPath = std::string(path);
  // 1. If this is a .mochi_bot_archive file, we need to modify path to
  // point to the target .mochi_bot file inside the archive.
  if (IsBotArchivePath(path) && std::filesystem::is_regular_file(std::string(path))) {
    auto extractedDir = ExtractBotArchiveToCache(path, error);
    botPath = GetExtractedBotArchiveTarget(extractedDir, error);
  }
  // 2. Load the flattened BotPrefab.
  //
  // For base bots (BotPrefab) this is a no-op (load -> serialize round-trip).
  //
  // For mod bots (ModBotPrefab), LoadBotPrefabFromFile calls BuildBot
  // which resolves the base reference, applies all modifications (AttachBot,
  // AttachLink, ReplaceLink, etc.), and returns a fully flattened BotPrefab.
  // Hashing the flattened result means we only capture the *effective* bot
  // configuration — the one actually used at runtime — rather than recursively
  // hashing every referenced .mochi_bot in the mod bot chain.
  //
  // Trade-off: a mod bot's .mochi_bot file could change (e.g. reordering
  // operations) without changing the hash, as long as the resulting BotPrefab is
  // identical. This is desirable — it avoids unnecessary UE reimports when mod bot
  // operations are reordered but produce the same effective result.
  auto botPrefab = LoadBotPrefabFromFile(botPath, error);
  MOCHI_ERROR_RETURN(error, {});
  // 3. Hash the files the bot references (uses absolute paths from LoadBotPrefabFromFile)
  /* A file the tree does not have contributes nothing and warns, rather than failing the hash. A
   * bot may name an asset that is absent -- the open-source export strips some -- and such a tree
   * must still be hashable and archivable, since archiving hashes the bot for its metadata. The
   * resulting hash differs from a tree where the file is present, which is correct: they are
   * different trees. */
  auto const hashFileIfPresent = [&](DynamicString const& file) {
    if (file.empty()) {
      return;
    }
    if (!std::filesystem::exists(std::string(file))) {
      MOCHI_LOG_WARNING(
          "HashBotFile: '%s' does not exist; hashing without its contents", file.c_str());
      return;
    }
    HashFileIntoState(state, file, error);
  };
  /* Hash only each struct's mesh files (`renderModelFile` before `shapeFile`): the exact input set
   * and order stored Unreal `SourceFileHash` values use, so existing imported bots never spuriously
   * reimport when params or flow files are present. */
  for (auto const& link : botPrefab.links) {
    hashFileIfPresent(link.renderModelFile);
    MOCHI_ERROR_RETURN(error, {});
    hashFileIfPresent(link.shapeFile);
    MOCHI_ERROR_RETURN(error, {});
  }
  if (botPrefab.skin.has_value()) {
    hashFileIfPresent(botPrefab.skin->renderModelFile);
    MOCHI_ERROR_RETURN(error, {});
    hashFileIfPresent(botPrefab.skin->shapeFile);
    MOCHI_ERROR_RETURN(error, {});
  }
  for (auto const& soft : botPrefab.nestedSoftActors) {
    hashFileIfPresent(soft.renderModelFile);
    MOCHI_ERROR_RETURN(error, {});
    hashFileIfPresent(soft.shapeFile);
    MOCHI_ERROR_RETURN(error, {});
  }
  /* 4. Convert link asset paths back to relative for the JSON we hash.
   *
   *    Anchor at the bots root, NOT at botPath: anchoring at botPath would embed the
   *    mod bot's depth in the bots tree (e.g. "../../../arms/fr3/...") into the
   *    hashed JSON, so moving a bot would change its hash even when its content didn't.
   *    Anchoring at the bots root yields short, location-independent paths like
   *    "arms/fr3/collision/fr3_link0.mochi.h5", and matches what ArchiveBot writes into
   *    the zip layout. We pass `botsRoot / kRootMarkerFile` so MakePathsRelative's
   *    internal parent_path() recovers the root directory.
   *
   *    Fail loudly if no marker is reachable: a hash that can't be compared across
   *    processes/hosts is worse than no hash. */
  auto const botsRoot = FindBotsRoot(botPath);
  MOCHI_ERROR_IF_NOT(
      botsRoot.has_value(),
      error,
      "HashBotFile requires a .superdex_root marker reachable from the bot file.");
  MOCHI_ERROR_RETURN(error, {});
  MakePathsRelative(botPrefab, *botsRoot / kRootMarkerFile, error);
  MOCHI_ERROR_RETURN(error, {});
  // 5. Reserialize BotPrefab; hash the JSON string.
  auto json = WriteToJsonString(botPrefab, error);
  MOCHI_ERROR_RETURN(error, {});
  XXH3_64bits_update(state, json.c_str(), json.size());
  XXH64_hash_t const hash = XXH3_64bits_digest(state);
  std::array<char, 17> hex{};
  std::snprintf(hex.data(), hex.size(), "%016" PRIx64, hash);
  return DynamicString{hex.data()};
}

DynamicString superdex::robotics::HashGenericFile(std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  XXH3_state_t* state = XXH3_createState();
  MOCHI_DEFER(XXH3_freeState(state));
  XXH3_64bits_reset(state);
  HashFileIntoState(state, path, error);
  MOCHI_ERROR_RETURN(error, {});
  XXH64_hash_t const hash = XXH3_64bits_digest(state);
  std::array<char, 17> hex{};
  std::snprintf(hex.data(), hex.size(), "%016" PRIx64, hash);
  return DynamicString{hex.data()};
}

void superdex::robotics::SaveToUrdfFile(
    BotPrefab const& botPrefab,
    std::string_view path,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  ExportBotPrefabToUrdfFile(botPrefab, path, error);
}

DynamicString superdex::robotics::SaveToUrdfString(BotPrefab const& botPrefab, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string str = ExportBotPrefabToUrdfXml(botPrefab, error);
  return DynamicString{str};
}

BotPrefab superdex::robotics::LoadBotPrefabFromUrdfString(
    std::string_view xmlString,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BotPrefab botPrefab;
  LoadBotPrefabFromUrdfXml(botPrefab, xmlString, error);
  MOCHI_ERROR_RETURN(error, {});
  return botPrefab;
}
