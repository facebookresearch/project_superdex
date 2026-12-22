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

#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_overrides.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/reflection_utils.h>

#include <mochi_physics/utils/mochi_path_remap.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include <miniz.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <variant>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;

bool superdex::robotics::IsBotArchivePath(std::string_view path) {
  if (path.ends_with(kBotArchiveExtension)) {
    return true;
  }
#if MOCHI_INTERNAL
  if (path.ends_with(kBotArchiveExtensionLegacy)) {
    return true;
  }
#endif
  return false;
}

// One entry in the output archive. Either srcFile or data is the bytes source:
//   srcFile non-empty: read content from this file on disk via miniz's add_file.
//   srcFile empty:     write `data` via minz's add_mem (can be empty, as in the case of
//                      .superdex_root
struct ZipEntry {
  std::string archivePath;
  std::filesystem::path srcFile;
  std::string data;
};

static void ZipEntries(
    std::vector<ZipEntry> const& entries,
    std::filesystem::path const& dstZipFile,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  // Remove any pre-existing destination file so miniz starts from a clean slate.
  std::error_code ec;
  std::filesystem::remove(dstZipFile, ec);
  MOCHI_ERROR_IF(ec, error, "Failed to remove pre-existing destination file.");
  MOCHI_ERROR_RETURN(error);
  // Init zip.
  mz_zip_archive zip{};
  if (!mz_zip_writer_init_file(&zip, dstZipFile.string().c_str(), 0)) {
    MOCHI_ERROR_SET(error, "Failed to initialize zip writer.");
    return;
  }
  MOCHI_DEFER(mz_zip_writer_end(&zip));
  // Add entries to zip.
  for (auto const& entry : entries) {
    bool ok = false;
    if (!entry.srcFile.empty()) {
      auto const srcStr = entry.srcFile.string();
      ok = mz_zip_writer_add_file(
               &zip,
               entry.archivePath.c_str(),
               srcStr.c_str(),
               /*pComment=*/nullptr,
               /*comment_size=*/0,
               MZ_BEST_COMPRESSION) != 0;
    } else {
      ok = mz_zip_writer_add_mem(
               &zip,
               entry.archivePath.c_str(),
               entry.data.data(),
               entry.data.size(),
               MZ_BEST_COMPRESSION) != 0;
    }
    if (!ok) {
      MOCHI_LOG_ERROR("Failed to add %s to zip", entry.archivePath.c_str());
      MOCHI_ERROR_SET(error, "Failed to add entry to zip archive.");
      return;
    }
  }
  // Wrap things up.
  if (!mz_zip_writer_finalize_archive(&zip)) {
    MOCHI_ERROR_SET(error, "Failed to finalize zip archive.");
  }
}

// Convert a path to a form that bypasses the Windows legacy MAX_PATH (260-char)
// limit during file I/O. On Windows this returns an absolute, normalized path
// prefixed with the extended-length marker (\\?\); miniz's extraction and
// std::filesystem then operate without the length cap. A no-op elsewhere.
static std::filesystem::path MakeLongPath(std::filesystem::path const& p) {
#if MOCHI_PLATFORM_WINDOWS
  std::error_code ec;
  std::filesystem::path abs = std::filesystem::absolute(p, ec);
  if (ec) {
    abs = p;
  }
  std::wstring native = abs.lexically_normal().native();
  // Only plain drive paths (C:\...) need the prefix; leave existing \\?\ and
  // UNC (\\server\...) paths untouched.
  if (native.size() < 2 || native[0] != L'\\' || native[1] != L'\\') {
    native.insert(0, LR"(\\?\)");
  }
  return std::filesystem::path(native);
#else
  return p;
#endif
}

static void UnzipToDirectory(std::string_view srcZipFile, std::string_view dstDir, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!std::filesystem::exists(srcZipFile)) {
    MOCHI_ERROR_SET(error, "Source zip file does not exist.");
    return;
  }
  std::error_code ec;
  // Wipe any pre-existing destination directory so we extract into a clean state.
  if (std::filesystem::exists(dstDir)) {
    std::filesystem::remove_all(dstDir, ec);
    MOCHI_ERROR_IF(ec, error, "Failed to remove pre-existing destination directory.");
    MOCHI_ERROR_RETURN(error);
  }
  std::filesystem::create_directories(MakeLongPath(dstDir), ec);
  MOCHI_ERROR_IF(ec, error, "Failed to create destination directory.");
  MOCHI_ERROR_RETURN(error);

  mz_zip_archive zip{};
  if (!mz_zip_reader_init_file(&zip, std::string(srcZipFile).c_str(), 0)) {
    MOCHI_ERROR_SET(error, "Failed to open zip archive.");
    return;
  }
  MOCHI_DEFER(mz_zip_reader_end(&zip));

  auto const numEntries = mz_zip_reader_get_num_files(&zip);
  for (mz_uint i = 0; i < numEntries; ++i) {
    mz_zip_archive_file_stat stat{};
    if (!mz_zip_reader_file_stat(&zip, i, &stat)) {
      MOCHI_ERROR_SET(error, "Failed to stat zip entry.");
      return;
    }
    auto const entryPath = dstDir / std::filesystem::path(stat.m_filename);
    if (mz_zip_reader_is_file_a_directory(&zip, i)) {
      std::filesystem::create_directories(MakeLongPath(entryPath), ec);
      MOCHI_ERROR_IF(ec, error, "Failed to create directory entry.");
      MOCHI_ERROR_RETURN(error);
      continue;
    }
    auto const parent = entryPath.parent_path();
    if (!parent.empty()) {
      std::filesystem::create_directories(MakeLongPath(parent), ec);
      MOCHI_ERROR_IF(ec, error, "Failed to create parent directory.");
      MOCHI_ERROR_RETURN(error);
    }
    if (!mz_zip_reader_extract_to_file(&zip, i, MakeLongPath(entryPath).string().c_str(), 0)) {
      MOCHI_LOG_ERROR("Failed to extract %s", stat.m_filename);
      MOCHI_ERROR_SET(error, "Failed to extract zip entry.");
      return;
    }
  }
}

static DynamicString GetCurrentDateString() {
  auto const now = std::chrono::system_clock::now();
  auto const tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
#ifdef _WIN32
  gmtime_s(&tm, &tt);
#else
  gmtime_r(&tt, &tm);
#endif
  std::array<char, 32> buf{};
  std::strftime(buf.data(), buf.size(), "%Y-%m-%d", &tm);
  return DynamicString{buf.data()};
}

#ifdef MOCHI_BOTS_WITH_MECURIAL
static DynamicString GetSourceCommitHash() {
#ifdef _WIN32
  FILE* pipe = _popen("hg id -i 2>NUL", "r");
#else
  FILE* pipe = popen("hg id -i 2>/dev/null", "r");
#endif
  if (pipe == nullptr) {
    return DynamicString{};
  }
  std::string out;
  std::array<char, 128> buffer{};
  while (std::fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
    out += buffer.data();
  }
#ifdef _WIN32
  _pclose(pipe);
#else
  pclose(pipe);
#endif
  while (!out.empty() &&
         (out.back() == '\n' || out.back() == '\r' || out.back() == ' ' || out.back() == '+')) {
    out.pop_back();
  }
  return DynamicString{out.c_str(), out.size()};
}
#else
static DynamicString GetSourceCommitHash() {
  // TODO: Implement this for non-Meta internal builds assuming git.
  return DynamicString{};
}
#endif // MOCHI_BOTS_WITH_MECURIAL

/* Record an asset the source tree could not supply, and say so in the log. Both, deliberately: the
 * log serves whoever is watching the build, the record travels inside the archive for whoever picks
 * it up later. */
static void NoteMissingAsset(DynamicArray<DynamicString>& warnings, std::string const& message) {
  MOCHI_LOG_WARNING("ArchiveBot: %s", message.c_str());
  warnings.push_back(DynamicString(message));
}

/* @brief Collect files referenced from within a sensor's params (.superdex_sensor) or a
 * controller's params file. Params reference companion assets by bot path, resolved against
 * the params file -- a learned sensor naming its weights file, or a controller its model, say --
 * and without these, a sensor or controller declared in the archive cannot load. We walk the params
 * JSON and collect any string that resolves, as a bot path from the params file, to an existing
 * file. This is type-agnostic, so it covers every sensor type (including those whose params struct
 * lives in a library the archiver does not link) without per-type knowledge here. It reads only
 * this file: what the files it finds name (a controller spec's collision geometry, a bot's
 * geometry) is not collected.
 *
 * Limitation, acceptable in practice: any string that happens to resolve to an
 * existing file is collected, so an incidental value could be over-collected —
 * harmless (extra bytes only).
 *
 * A params file that cannot be parsed warns and contributes nothing rather than
 * failing the archive. The archive's job is to mirror the assets it was built
 * from, broken ones included: the file itself is still bundled by the caller, so
 * loading from the archive fails exactly where loading from the source tree
 * does, at the same parse. Failing here instead would make a repo that loads
 * badly impossible to archive at all, and the two would stop agreeing. */
static void CollectParamsReferences(
    std::filesystem::path const& paramsFile,
    std::set<std::filesystem::path>& collectedFiles,
    DynamicArray<DynamicString>& warnings,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  Error parseError;
  auto const json = ParseJsonFromFile(paramsFile.generic_string(), parseError);
  if (!parseError.IsOK()) {
    NoteMissingAsset(
        warnings,
        "params '" + paramsFile.generic_string() +
            "' cannot be parsed; archived as-is without its companion assets");
    return;
  }

  std::vector<picojson::value const*> pending{&json};
  while (!pending.empty()) {
    picojson::value const* const value = pending.back();
    pending.pop_back();
    if (value->is<picojson::object>()) {
      for (auto const& entry : value->get<picojson::object>()) {
        pending.push_back(&entry.second);
      }
    } else if (value->is<picojson::array>()) {
      for (auto const& element : value->get<picojson::array>()) {
        pending.push_back(&element);
      }
    } else if (value->is<std::string>()) {
      // Most strings are not paths at all; those that do not resolve are skipped, and an empty
      // string resolves to nothing.
      auto const candidate =
          TryResolveBotPath(value->get<std::string>(), paramsFile, kBotPathMaxParentDepth);
      if (candidate.has_value() && !candidate->empty() &&
          std::filesystem::is_regular_file(*candidate)) {
        collectedFiles.insert(*candidate);
      }
    }
  }
}

/* Collect a file a bot names, other than a bot file. A missing file is skipped with a warning:
 * the archive mirrors the assets that exist, and a reference to a file missing from the source tree
 * is equally missing from the archive, so both fail the same way when something needs it. The open-
 * source export, for example, strips internal sensors' params but keeps the bots that name them.
 * A file the field could have held inline is JSON: its companion assets are collected too. */
static void CollectAsset(
    DynamicString const& file,
    SReflect::FieldTypeInfo const& field,
    std::set<std::filesystem::path>& collectedFiles,
    DynamicArray<DynamicString>& warnings,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const path = NormalizeBotPath(std::string(file));
  if (!std::filesystem::exists(path)) {
    NoteMissingAsset(
        warnings,
        std::string(field._name) + " '" + path.generic_string() +
            "' does not exist; archived without it");
    return;
  }
  collectedFiles.insert(path);
  if (auto const* fp = field.GetAttribute<mochi::attribute::FilePath>();
      fp != nullptr && fp->_allowsInlineJson) {
    CollectParamsReferences(path, collectedFiles, warnings, error);
  }
}

static void CollectBotDependencies(
    std::string_view path,
    FileBotLoader const& loader,
    std::set<std::filesystem::path>& collectedFiles,
    DynamicArray<DynamicString>& warnings,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!collectedFiles.insert(NormalizeBotPath(std::string(path))).second) {
    return;
  }
  BotFileContent content = loader.LoadBotFile(path, error, nullptr);
  MOCHI_ERROR_RETURN(error);
  auto const collect = [&](DynamicString const& file, SReflect::FieldTypeInfo const& field) {
    if (IsBotPath(file)) {
      CollectBotDependencies(file, loader, collectedFiles, warnings, error);
    } else {
      CollectAsset(file, field, collectedFiles, warnings, error);
    }
  };
  std::visit(
      [&](auto& bot) {
        ForEachFilePath(
            bot, [&](DynamicString& file, SReflect::FieldTypeInfo const& field, void const*) {
              collect(file, field);
            });
      },
      content);
  // Override values hold file paths as written, relative to this file.
  auto const* modBot = std::get_if<ModBotPrefab>(&content);
  auto const* block = modBot && !modBot->modifications.empty()
      ? std::get_if<Override>(&modBot->modifications.back())
      : nullptr;
  if (block == nullptr) {
    return;
  }
  for (auto const& entry : block->entries) {
    superdex::robotics::ForEachOverrideFilePath(
        entry, [&](std::string const& file, SReflect::FieldTypeInfo const& field) {
          DynamicString resolved(file);
          MakePathAbsolute(
              resolved, std::filesystem::path(std::string(path)), kBotPathMaxParentDepth, error);
          collect(resolved, field);
        });
  }
}

// Compute the deepest common ancestor (by path components) of a non-empty
// set of absolute paths. Returns an empty path when no common ancestor
// exists (e.g. paths on different Windows drive letters).
//
// std::set orders std::filesystem::path lexicographically by component, so
// every element lies between *paths.begin() and *paths.rbegin() under that
// same ordering. Hence the component-wise longest common prefix of those
// two extremes is a common prefix of every element
static std::filesystem::path DeepestCommonAncestor(std::set<std::filesystem::path> const& paths) {
  if (paths.empty()) {
    return {};
  }
  auto const& first = *paths.begin();
  auto const& last = *paths.rbegin();
  std::filesystem::path result;
  auto itA = first.begin();
  auto itB = last.begin();
  for (; itA != first.end() && itB != last.end() && *itA == *itB; ++itA, ++itB) {
    result /= *itA;
  }
  return result;
}

static std::string JoinArchivePath(
    std::filesystem::path const& rootArchiveRel,
    std::string_view sub) {
  if (rootArchiveRel.empty() || rootArchiveRel == std::filesystem::path(".")) {
    return std::string(sub);
  }
  return rootArchiveRel.generic_string() + "/" + std::string(sub);
}

void superdex::robotics::ArchiveBot(ArchiveParams const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);
  // An archive stores each file at the path it was collected from, but a remapped (pinned) file
  // still names its siblings by their unremapped paths, so the archive would not load.
  MOCHI_ERROR_IF(
      IsPathRemapActive(),
      error,
      "Cannot archive while a path remap (such as an asset snapshot) is applied.");
  MOCHI_ERROR_IF(!IsBotPath(params.src), error, "Source must be a .superdex_bot file.");
  MOCHI_ERROR_IF(
      !params.dst.ends_with(kBotArchiveExtension),
      error,
      "Destination must end with .superdex_bot_archive.");
  auto const srcCanonical = std::filesystem::weakly_canonical(std::string(params.src));
  MOCHI_ERROR_IF(!std::filesystem::exists(srcCanonical), error, "Source bot file does not exist.");
  auto const botsRoot = FindBotsRoot(srcCanonical);
  MOCHI_ERROR_IF(!botsRoot.has_value(), error, "No .superdex_root file found.");
  MOCHI_ERROR_RETURN(error);
  auto const dstPath = std::filesystem::path(std::string(params.dst));
  // Ensure the parent of the destination archive exists.
  EnsureDirectoriesCreated(dstPath, error);
  MOCHI_ERROR_RETURN(error);
  // Collect all transitive dependencies from the source bot.
  FileBotLoader loader;
  std::set<std::filesystem::path> collectedFiles;
  DynamicArray<DynamicString> warnings;
  CollectBotDependencies(srcCanonical.generic_string(), loader, collectedFiles, warnings, error);
  MOCHI_ERROR_RETURN(error);
  // Attribute every collected file to its owning .superdex_root and accumulate
  // the set of distinct roots involved in the archive.
  std::map<std::filesystem::path, std::filesystem::path> fileToRoot;
  std::set<std::filesystem::path> roots;
  for (auto const& file : collectedFiles) {
    auto rootOpt = FindBotsRoot(file);
    MOCHI_ERROR_IF(
        !rootOpt.has_value(), error, "Collected dependency has no .superdex_root ancestor.");
    MOCHI_ERROR_RETURN(error);
    fileToRoot.emplace(file, *rootOpt);
    roots.insert(*rootOpt);
  }
  // The archive's top folder is the deepest common ancestor of all involved
  // roots. Each root is laid out inside it at its on-disk relative offset.
  auto const archiveTop = DeepestCommonAncestor(roots);
  if (archiveTop.empty()) {
    MOCHI_LOG_ERROR(
        "Cannot archive '%s': the %zu referenced .superdex_root directories share no common ancestor:",
        srcCanonical.generic_string().c_str(),
        roots.size());
    for (auto const& root : roots) {
      MOCHI_LOG_ERROR("  - %s", root.generic_string().c_str());
    }
  }
  MOCHI_ERROR_IF(
      archiveTop.empty(),
      error,
      "Cannot archive: referenced .superdex_root directories share no common ancestor.");
  MOCHI_ERROR_RETURN(error);
  // Map each root to its archive-relative directory.
  std::map<std::filesystem::path, std::filesystem::path> rootToArchiveRel;
  for (auto const& root : roots) {
    rootToArchiveRel.emplace(root, std::filesystem::relative(root, archiveTop));
  }
  // Zip entries and record of seen paths.
  std::vector<ZipEntry> entries;
  std::set<std::string> seenArchivePaths;
  // Helper to add a file entry not seen yet.
  auto const AddFileEntry = [&](std::string archivePath, std::filesystem::path srcFile) {
    if (!seenArchivePaths.insert(archivePath).second) {
      return;
    }
    entries.push_back({std::move(archivePath), std::move(srcFile), {}});
  };
  // Helper to add a data entry not seen yet.
  auto const AddDataEntry = [&](std::string archivePath, std::string data) {
    if (!seenArchivePaths.insert(archivePath).second) {
      return;
    }
    entries.push_back({std::move(archivePath), {}, std::move(data)});
  };
  // For each archived root, write a (possibly rewritten) .superdex_root.
  // Tags whose target is not in the archived root set are dropped; surviving
  // tags are rewritten as the relative path from this root's archive directory
  // to the target root's archive directory.
  for (auto const& root : roots) {
    auto const& thisArchiveRel = rootToArchiveRel.at(root);
    auto const parsed = ParseRootFile(*FindRootMarker(root), error);
    MOCHI_ERROR_RETURN(error);
    std::unordered_map<std::string, std::string> rewrittenTags;
    for (auto const& [tagName, tagTarget] : parsed.tags) {
      auto it = rootToArchiveRel.find(tagTarget);
      if (it == rootToArchiveRel.end()) {
        /* The tag points at a root outside this archive, so it cannot be rewritten and is dropped.
         * Recorded rather than dropped silently: a reference of the form "@tag/..." resolves in the
         * source tree and simply will not in the archive, which is a gap of the same kind as a
         * missing file and just as invisible at extraction time. */
        NoteMissingAsset(
            warnings,
            "tag '" + std::string(tagName) + "' targets '" + tagTarget.generic_string() +
                "', a root outside this archive; dropped, so '@" + std::string(tagName) +
                "/...' references will not resolve from the archive");
        continue;
      }
      auto rel = std::filesystem::relative(it->second, thisArchiveRel);
      rewrittenTags.emplace(tagName, rel.empty() ? std::string(".") : rel.generic_string());
    }
    // ParseRootFile accepts `{}` (and an empty file) as a valid empty tag table.
    auto rootJson = SReflect::ToJsonString(rewrittenTags, true);
    AddDataEntry(JoinArchivePath(thisArchiveRel, kRootMarkerFile), std::move(rootJson));
  }
  // Add every collected file at its root-relative position inside the archive.
  for (auto const& [file, root] : fileToRoot) {
    auto const rel = file.lexically_relative(root).generic_string();
    AddFileEntry(JoinArchivePath(rootToArchiveRel.at(root), rel), file);
  }
  // Compute the archive-relative path of the source .mochi_bot file for the
  // metadata target. No "//" prefix: it is just an archive-root-relative path
  // that GetExtractedBotArchiveTarget joins with the extracted directory.
  auto const& srcRoot = fileToRoot.at(srcCanonical);
  auto const srcArchivePath = JoinArchivePath(
      rootToArchiveRel.at(srcRoot),
      std::filesystem::relative(srcCanonical, srcRoot).generic_string());
  // Add archive metadata.
  BotArchiveMetadata metadata;
  metadata.date = GetCurrentDateString();
  metadata.botHash = HashBotFile(srcCanonical.generic_string(), error);
  metadata.commitHash = GetSourceCommitHash();
  metadata.target = DynamicString{srcArchivePath};
  metadata.comment = params.comment;
  /* Carried into the archive so the gaps are discoverable later, not only by whoever watched the
   * build. An archive mirrors its source tree, and this is the account of what that tree lacked. */
  metadata.warnings = warnings;
  auto const metadataJson = SReflect::ToJsonString(metadata, true);
  AddDataEntry(std::string(kArchiveMetadataFile), metadataJson);
  // Zip up all entries.
  ZipEntries(entries, dstPath, error);
}

// The archive metadata file in `dir`: the first of `metadataFiles` present there, else the first of
// `metadataFiles`.
static std::filesystem::path FindArchiveMetadata(
    std::filesystem::path const& dir,
    Span<std::string_view const> metadataFiles) {
  for (auto const metadataFile : metadataFiles) {
    auto path = dir / metadataFile;
    if (std::filesystem::exists(path)) {
      return path;
    }
  }
  return dir / metadataFiles[0];
}

// Shared implementation for content-hash-keyed archive extraction with atomic rename.
// `metadataFiles` lists the names the archive's metadata file may have.
static DynamicString ExtractArchiveToCacheImpl(
    std::string_view archiveFile,
    std::string_view cacheSubdir,
    Span<std::string_view const> metadataFiles,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  // The archive path is user-supplied and may be unreadable (e.g. a macOS privacy-protected
  // folder); the throwing overloads would abort the caller instead of reporting an error.
  std::error_code accessError;
  auto const canonical = std::filesystem::weakly_canonical(archiveFile, accessError);
  bool const archiveExists = !accessError && std::filesystem::exists(canonical, accessError);
  if (accessError) {
    MOCHI_ERROR_SET(error, "Archive file cannot be accessed.");
    return {};
  }
  if (!archiveExists) {
    MOCHI_ERROR_SET(error, "Archive file does not exist.");
    return {};
  }
  auto const archiveHash = HashGenericFile(canonical.generic_string(), error);
  MOCHI_ERROR_RETURN(error, {});
  auto const dirName = canonical.stem().string() + "_" + std::string(archiveHash);
  auto const cacheRoot = std::filesystem::temp_directory_path() / "superdex_robotics" / cacheSubdir;
  auto const dstDir = cacheRoot / dirName;
  // Cache hit: a complete extraction already exists for this exact content.
  // The metadata file is the publish sentinel — it is bundled into the archive
  // last and only appears at dstDir via the atomic rename below, so its presence
  // means the extraction is complete. The recovery logic in tryRename relies on
  // this: a dstDir without metadata is always safe to discard and re-publish.
  if (std::filesystem::exists(FindArchiveMetadata(dstDir, metadataFiles))) {
    return DynamicString(dstDir.generic_string());
  }
  // Cache miss. Extract into a unique sibling temp dir, then atomically rename.
  std::random_device rd;
  std::uniform_int_distribution<uint64_t> dist;
  auto const ns =
      static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
  auto const aslr = reinterpret_cast<uint64_t>(&ns);
  auto const tempDir = cacheRoot / (dirName + ".tmp." + std::to_string(dist(rd) ^ ns ^ aslr));
  MOCHI_DEFER({
    std::error_code cleanupEc;
    std::filesystem::remove_all(tempDir, cleanupEc);
  });
  UnzipToDirectory(canonical.generic_string(), tempDir.generic_string(), error);
  MOCHI_ERROR_RETURN(error, {});
  // Tracks the last failure to remove a stale destination, so an undeletable
  // cache directory (e.g. a file inside it held open by another process) is
  // reported as the cause rather than an opaque publish failure.
  std::error_code lastStaleEc;
  auto const tryRename = [&](std::error_code& ec) {
    constexpr int kMaxAttempts = 6;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
      if (attempt > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50 << (attempt - 1)));
      }
      std::filesystem::rename(tempDir, dstDir, ec);
      if (!ec) {
        return true;
      }
      // A peer process may have concurrently published a complete extraction
      // (metadata present means complete, per the sentinel invariant above);
      // accept it as a cache hit.
      if (std::filesystem::exists(FindArchiveMetadata(dstDir, metadataFiles))) {
        return true;
      }
      // Otherwise the destination is occupied by a stale or incomplete
      // extraction with no metadata file (e.g. left by an interrupted run or an
      // older in-place extractor). std::filesystem::rename cannot replace a
      // non-empty directory on Windows, so clear it before the next attempt.
      if (std::filesystem::exists(dstDir)) {
        std::filesystem::remove_all(dstDir, lastStaleEc);
      }
    }
    return false;
  };
  std::error_code ec;
  if (tryRename(ec)) {
    return DynamicString(dstDir.generic_string());
  }
  if (lastStaleEc) {
    MOCHI_ERROR_SET(
        error,
        "Failed to publish extracted archive cache: could not remove stale cache directory.");
    return {};
  }
  MOCHI_ERROR_SET(error, "Failed to publish extracted archive cache.");
  return {};
}

// Shared implementation for reading the target path from an extracted archive's metadata.
template <typename MetadataT>
static DynamicString GetExtractedArchiveTargetImpl(
    std::string_view extractedDir,
    Span<std::string_view const> metadataFiles,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::filesystem::path extractedDirPath(extractedDir);
  std::string const metadataPath = FindArchiveMetadata(extractedDirPath, metadataFiles).string();
  MetadataT metadata;
  SReflect::IssueList issues;
  bool const parsed = SReflect::LoadFromJsonFile(
      metadata, metadataPath.c_str(), SReflect::DeserializeFlags::Default, &issues);
  if (!issues.empty()) {
    LogDeserializationWarnings(
        Format(
            "Issues detected while loading archive metadata from JSON file '%s':",
            metadataPath.c_str()),
        issues);
  }
  MOCHI_ERROR_IF(!parsed, error, "Failed to load archive metadata file.");
  MOCHI_ERROR_RETURN(error, {});
  std::string const targetPath = (extractedDirPath / metadata.target.c_str()).generic_string();
  return DynamicString(targetPath);
}

DynamicString superdex::robotics::ExtractBotArchiveToCache(
    std::string_view archiveFile,
    Error& error) {
  return ExtractArchiveToCacheImpl(
      archiveFile, "bot_archive_cache", MakeSingletonConstSpan(kArchiveMetadataFile), error);
}

[[nodiscard]] DynamicString superdex::robotics::GetExtractedBotArchiveTarget(
    std::string_view extractedDir,
    Error& error) {
  return GetExtractedArchiveTargetImpl<BotArchiveMetadata>(
      extractedDir, MakeSingletonConstSpan(kArchiveMetadataFile), error);
}

BotArchiveMetadata superdex::robotics::ReadBotArchiveMetadata(
    std::string_view extractedDir,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  auto const metadataPath = (std::filesystem::path(extractedDir) / kArchiveMetadataFile).string();
  BotArchiveMetadata metadata;
  SReflect::IssueList issues;
  bool const parsed = SReflect::LoadFromJsonFile(
      metadata, metadataPath.c_str(), SReflect::DeserializeFlags::Default, &issues);
  if (!issues.empty()) {
    LogDeserializationWarnings(
        Format(
            "Issues detected while loading bot archive metadata from JSON file '%s':",
            metadataPath.c_str()),
        issues);
  }
  MOCHI_ERROR_IF(!parsed, error, "Failed to load archive metadata file.");
  MOCHI_ERROR_RETURN(error, {});
  return metadata;
}

// ---------------------------------------------------------------------------
// Bot scene archives (.superdex_scene_archive)
// ---------------------------------------------------------------------------

bool superdex::robotics::IsSceneArchivePath(std::string_view path) {
  if (path.ends_with(kSceneArchiveExtension)) {
    return true;
  }
#if MOCHI_INTERNAL
  if (path.ends_with(kSceneArchiveExtensionLegacy)) {
    return true;
  }
#endif
  return false;
}

// The names a scene archive's metadata file may have, newest first.
constexpr std::array kSceneArchiveMetadataFiles{
    kSceneArchiveMetadataFile,
#if MOCHI_INTERNAL
    kSceneArchiveMetadataFileLegacy,
#endif
};

/* Collect `scenePath` and everything it references, resolving each reference exactly as
 * prefab::AddToScene will when the scene loads: `./` from the referencing prefab's directory,
 * absolute as-is, anything else from `rootPath` (shared by the whole nested tree). */
static void CollectScenePrefabDependencies(
    std::filesystem::path const& scenePath,
    std::string const& rootPath,
    std::set<std::filesystem::path>& collectedFiles,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const normalized = NormalizeBotPath(scenePath);
  auto [iter, inserted] = collectedFiles.insert(normalized);
  if (!inserted) {
    return; // Already visited (handles circular refs).
  }
  auto prefab = mochi::prefab::ShallowLoadFromFile(normalized.generic_string(), error);
  MOCHI_ERROR_RETURN(error);
  auto const prefabFile = normalized.generic_string();
  auto const Resolve = [&](DynamicString const& asset) {
    return NormalizeBotPath(
        std::string(
            mochi::prefab::GetPrefabFullPath(
                std::string_view(asset.c_str(), asset.size()), rootPath, prefabFile)));
  };
  auto const CollectAsset = [&](DynamicString const& asset) {
    if (asset.empty()) {
      return;
    }
    collectedFiles.insert(Resolve(asset));
  };
  auto const CollectArticulatedAssets = [&](mochi::prefab::ArticulatedActorPrefab const& actor) {
    for (auto const& link : actor.links) {
      CollectAsset(link.shapeFile);
      CollectAsset(link.renderModelFile);
    }
    if (actor.skin.has_value()) {
      CollectAsset(actor.skin->shapeFile);
      CollectAsset(actor.skin->renderModelFile);
    }
  };
  // Rigid actors.
  for (auto const& actor : prefab.actors.rigid) {
    CollectAsset(actor.shapeFile);
    CollectAsset(actor.renderModelFile);
  }
  // Soft actors.
  for (auto const& actor : prefab.actors.soft) {
    CollectAsset(actor.shapeFile);
    CollectAsset(actor.renderModelFile);
    CollectAsset(actor.flowFile);
  }
  // Articulated actors.
  for (auto const& actor : prefab.actors.articulated) {
    CollectArticulatedAssets(actor);
  }
  // Soft-skinned actors (skeleton + soft bodies).
  for (auto const& actor : prefab.actors.softSkinned) {
    CollectArticulatedAssets(actor.skeletonParams);
    for (auto const& soft : actor.softParams) {
      CollectAsset(soft.shapeFile);
      CollectAsset(soft.renderModelFile);
      CollectAsset(soft.flowFile);
    }
  }
  // Rod actors.
  for (auto const& actor : prefab.actors.rod) {
    CollectAsset(actor.shapeFile);
    CollectAsset(actor.renderModelFile);
  }
  // Shell actors.
  for (auto const& actor : prefab.actors.shell) {
    CollectAsset(actor.shapeFile);
    CollectAsset(actor.renderModelFile);
  }
  // Nested prefabs.
  for (auto const& nested : prefab.prefabs) {
    if (!nested.path.empty()) {
      CollectScenePrefabDependencies(Resolve(nested.path), rootPath, collectedFiles, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
}

std::set<std::filesystem::path> superdex::robotics::CollectPrefabFiles(
    std::filesystem::path const& prefabPath,
    Error& error) {
  std::set<std::filesystem::path> files;
  // A prefab collected on its own is rooted at its own directory, the same way
  // BotScene::SpawnPrefabInstance roots a spawnable.
  auto const canonical = std::filesystem::weakly_canonical(prefabPath);
  CollectScenePrefabDependencies(canonical, canonical.parent_path().generic_string(), files, error);
  if (!error.IsOK()) {
    files.clear();
  }
  return files;
}

namespace {

// Where the archive of a raw bot would sit: beside it, with the bot archive extension.
std::filesystem::path ToBotArchivePath(std::filesystem::path botPath) {
  return botPath.replace_extension(kBotArchiveExtension);
}

// The archive of a raw bot path as written in a scene: only the extension changes, as text. A
// std::filesystem round trip would collapse the "//" root prefix into an absolute "/" path.
std::string ToBotArchivePathText(std::string const& botPath) {
  auto const extension = std::filesystem::path(botPath).extension().string();
  return botPath.substr(0, botPath.size() - extension.size()) + std::string(kBotArchiveExtension);
}

/* Points raw bot paths in `entries[].path` at their generated archive, skipping any path that
 * stayed raw (e.g. a bot entry carrying enabled `replace`/`with` overrides whose base chain must
 * stay inspectable as raw `.superdex_bot` files). */
void RewriteRawBotPathsIn(
    picojson::object& parent,
    std::string const& entries,
    std::filesystem::path const& sceneFile,
    std::map<std::filesystem::path, std::filesystem::path> const& generatedArchives) {
  auto const list = parent.find(entries);
  if (list == parent.end() || !list->second.is<picojson::array>()) {
    return;
  }
  for (auto& item : list->second.get<picojson::array>()) {
    if (!item.is<picojson::object>()) {
      continue;
    }
    auto& entry = item.get<picojson::object>();
    auto const path = entry.find("path");
    if (path != entry.end() && path->second.is<std::string>() &&
        IsBotPath(path->second.get<std::string>())) {
      Error resolveErr;
      DynamicString resolved(path->second.get<std::string>());
      MakePathAbsolute(resolved, sceneFile, kBotPathMaxParentDepth, resolveErr);
      if (resolveErr.IsOK() &&
          generatedArchives.contains(ToBotArchivePath(NormalizeBotPath(std::string(resolved))))) {
        path->second = picojson::value(ToBotArchivePathText(path->second.get<std::string>()));
      }
    }
  }
}

/* Points every archived raw bot path in a .superdex_scene JSON document -- scene bots, bot
 * spawnables, and derived scene override values naming archived bots -- at its generated archive.
 */
void RewriteRawBotPaths(
    picojson::value& sceneJson,
    std::filesystem::path const& sceneFile,
    std::map<std::filesystem::path, std::filesystem::path> const& generatedArchives) {
  if (!sceneJson.is<picojson::object>()) {
    return;
  }
  auto& root = sceneJson.get<picojson::object>();
  RewriteRawBotPathsIn(root, "bots", sceneFile, generatedArchives);
  auto const scene = root.find("scene");
  if (scene != root.end() && scene->second.is<picojson::object>()) {
    RewriteRawBotPathsIn(
        scene->second.get<picojson::object>(), "spawnablePrefabs", sceneFile, generatedArchives);
  }
  // Reuse the canonical SReflect::ParsePath + typed FilePath walker for derived scene overrides
  // (handles quoted keys like bots/"left/arm"/path, whole-array bots replacements, and ignores
  // non-FilePath text such as metadata/description).
  if (auto const ovIt = root.find("overrides");
      ovIt != root.end() && ovIt->second.is<picojson::array>()) {
    for (auto& item : ovIt->second.get<picojson::array>()) {
      if (!item.is<picojson::object>()) {
        continue;
      }
      auto& entry = item.get<picojson::object>();
      auto const atIt = entry.find("at");
      auto const valIt = entry.find("value");
      if (atIt == entry.end() || !atIt->second.is<std::string>() || valIt == entry.end()) {
        continue;
      }
      BotOverrideEntry ov;
      ov.at = DynamicString(atIt->second.get<std::string>());
      ov.value.text = DynamicString(valIt->second.serialize());
      bool rewritten = false;
      RewriteOverrideFilePaths(
          ov,
          SReflect::GetTypeInfo<BotScenePrefab>(),
          [&](std::string const& rawPath, SReflect::FieldTypeInfo const&) -> std::string {
            if (!IsBotPath(rawPath)) {
              return {};
            }
            Error resolveErr;
            DynamicString resolved(rawPath);
            MakePathAbsolute(resolved, sceneFile, kBotPathMaxParentDepth, resolveErr);
            if (resolveErr.IsOK() &&
                generatedArchives.contains(
                    ToBotArchivePath(NormalizeBotPath(std::string(resolved))))) {
              rewritten = true;
              return ToBotArchivePathText(rawPath);
            }
            return {};
          });
      if (rewritten) {
        picojson::value updated;
        std::string parseErr;
        picojson::parse(updated, ov.value.text.begin(), ov.value.text.end(), &parseErr);
        if (parseErr.empty()) {
          valIt->second = std::move(updated);
        }
      }
    }
  }
}

bool BotEntryHasEnabledReplacements(BotEntry const& bot) {
  return std::ranges::any_of(bot.overrides, [](BotOverrideEntry const& ov) {
    return ov.enabled && (!ov.replace.empty() || !ov.with.empty());
  });
}

/* Collect every raw .superdex_bot file in a scene and its base chain that must stay raw (not be
 * collapsed into an opaque .superdex_bot_archive) because an enabled bot-entry or scene-level
 * replace/with override depends on its raw inheritance graph. */
void CollectRawPreservedBots(
    std::filesystem::path const& sceneCanonical,
    BotScenePrefab const& prefab,
    std::set<std::filesystem::path>& rawPreservedBots,
    std::set<std::filesystem::path>& extraRawSceneOverrideBots,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  for (auto const& bot : prefab.bots) {
    if (!IsBotArchivePath(bot.path) && BotEntryHasEnabledReplacements(bot)) {
      rawPreservedBots.insert(NormalizeBotPath(std::string(bot.path)));
    }
    for (auto const& ov : bot.overrides) {
      if (!ov.enabled) {
        continue;
      }
      for (DynamicString const* ref : {&ov.replace, &ov.with}) {
        if (!ref->empty() && IsBotPath(*ref)) {
          rawPreservedBots.insert(NormalizeBotPath(std::string(*ref)));
        }
      }
    }
  }
  // Walk scene and inherited base scenes for scene-level replace/with entries.
  std::filesystem::path cur = sceneCanonical;
  std::set<std::filesystem::path> seenScenes;
  for (int depth = 0; depth < kMaxBotSceneNesting && seenScenes.insert(cur).second; ++depth) {
    Error readErr;
    picojson::value const raw = ParseJsonFromFile(cur.generic_string(), readErr);
    if (!readErr.IsOK() || !raw.is<picojson::object>()) {
      break;
    }
    auto const& obj = raw.get<picojson::object>();
    if (auto const ovIt = obj.find("overrides");
        ovIt != obj.end() && ovIt->second.is<picojson::array>()) {
      for (auto const& item : ovIt->second.get<picojson::array>()) {
        if (!item.is<picojson::object>()) {
          continue;
        }
        auto const& entry = item.get<picojson::object>();
        if (auto const enIt = entry.find("enabled");
            enIt != entry.end() && enIt->second.is<bool>() && !enIt->second.get<bool>()) {
          continue;
        }
        bool hasRep = false;
        for (char const* key : {"replace", "with"}) {
          if (auto const it = entry.find(key); it != entry.end() && it->second.is<std::string>() &&
              !it->second.get<std::string>().empty()) {
            hasRep = true;
            auto const resolved = NormalizeBotPath(ResolveBotPath(
                                                       it->second.get<std::string>(),
                                                       cur.generic_string(),
                                                       kBotPathMaxParentDepth,
                                                       error)
                                                       .generic_string());
            MOCHI_ERROR_RETURN(error);
            if (IsBotPath(resolved.generic_string())) {
              rawPreservedBots.insert(resolved);
              extraRawSceneOverrideBots.insert(resolved);
            }
          }
        }
        // Any scene-level replacement can target any bot entry built from it: preserve all raw
        // bots in the scene whose inheritance chain may reference the replaced file.
        if (hasRep) {
          for (auto const& bot : prefab.bots) {
            if (!IsBotArchivePath(bot.path) && IsBotPath(bot.path)) {
              rawPreservedBots.insert(NormalizeBotPath(std::string(bot.path)));
            }
          }
        }
      }
    }
    auto const baseIt = obj.find("base");
    if (baseIt == obj.end() || !baseIt->second.is<std::string>() ||
        baseIt->second.get<std::string>().empty()) {
      break;
    }
    cur = NormalizeBotPath(
        ResolveBotPath(
            baseIt->second.get<std::string>(), cur.generic_string(), kBotPathMaxParentDepth, error)
            .generic_string());
    MOCHI_ERROR_RETURN(error);
  }
}

} // namespace

/* How CollectBotSceneDependencies treats a raw .superdex_bot named by a scene. */
enum class RawBotHandling {
  /* As the bot archive ArchiveBotScene generates for it, which sits beside the raw bot. */
  AsGeneratedArchive,
  /* Walked down to the files it loads, like ArchiveBot walks a bot. */
  Walk,
};

/* Collect `sceneCanonical` (already loaded as `prefab`, paths absolute) and every file it
 * references: the base scene's prefab tree, spawnables, bots, controller params, and scene sensor
 * params with their companion assets. Bot archives are opaque; raw bots follow `rawBots`. Only the
 * bots in `bots` are collected, with their controller params; all of them without `bots`. */
static void CollectBotSceneDependencies(
    std::filesystem::path const& sceneCanonical,
    BotScenePrefab const& prefab,
    RawBotHandling rawBots,
    std::optional<Span<std::string_view const>> bots,
    std::set<std::filesystem::path>& collectedFiles,
    DynamicArray<DynamicString>& warnings,
    Error& error,
    std::set<std::filesystem::path> const* rawPreservedBots = nullptr,
    std::set<std::filesystem::path> const* extraRawSceneOverrideBots = nullptr) {
  MOCHI_ERROR_RETURN(error);
  FileBotLoader const loader;
  auto const isCollected = [&](BotEntry const& bot) {
    return !bots.has_value() ||
        std::find(bots->begin(), bots->end(), std::string_view{bot.name.c_str()}) != bots->end();
  };
  auto const collectRawBot = [&](std::filesystem::path const& botPath) {
    if (rawBots == RawBotHandling::Walk) {
      CollectBotDependencies(botPath.generic_string(), loader, collectedFiles, warnings, error);
    } else {
      collectedFiles.insert(ToBotArchivePath(botPath));
    }
  };

  // 1. The .superdex_scene file itself and any inherited parent .superdex_scene chain.
  collectedFiles.insert(sceneCanonical);
  {
    std::filesystem::path cur = sceneCanonical;
    for (int depth = 0; depth < kMaxBotSceneNesting; ++depth) {
      Error readErr;
      picojson::value const raw = ParseJsonFromFile(cur.generic_string(), readErr);
      if (!readErr.IsOK() || !raw.is<picojson::object>()) {
        break;
      }
      auto const& obj = raw.get<picojson::object>();
      auto const it = obj.find("base");
      if (it == obj.end() || !it->second.is<std::string>() ||
          it->second.get<std::string>().empty()) {
        break;
      }
      auto const basePath = NormalizeBotPath(
          ResolveBotPath(
              it->second.get<std::string>(), cur.generic_string(), kBotPathMaxParentDepth, error)
              .generic_string());
      MOCHI_ERROR_RETURN(error);
      if (!collectedFiles.insert(basePath).second) {
        break;
      }
      cur = basePath;
    }
  }

  // 2. Base scene and its transitive shape/prefab dependencies, resolved against the same root
  //    BotScene loads them with.
  if (!prefab.scene.baseScene.empty()) {
    auto const baseScenePath = NormalizeBotPath(std::string(prefab.scene.baseScene));
    auto const baseRoot = GetBotSceneBaseRoot(
        sceneCanonical.generic_string(),
        std::string_view(prefab.scene.baseScene.c_str(), prefab.scene.baseScene.size()));
    CollectScenePrefabDependencies(baseScenePath, baseRoot, collectedFiles, error);
    MOCHI_ERROR_RETURN(error);
  }

  // 3. Spawnable prefab dependencies. BotScene::SpawnPrefabInstance roots each spawnable at its
  //    own directory.
  for (auto const& spawnPrefab : prefab.scene.spawnablePrefabs) {
    auto const spawnPath = NormalizeBotPath(std::string(spawnPrefab.path));
    auto const spawnPathString = spawnPath.generic_string();
    if (IsBotArchivePath(spawnPathString)) {
      collectedFiles.insert(spawnPath);
    } else if (IsBotPath(spawnPathString)) {
      if (rawPreservedBots != nullptr && rawPreservedBots->contains(spawnPath)) {
        CollectBotDependencies(spawnPathString, loader, collectedFiles, warnings, error);
      } else {
        collectRawBot(spawnPath);
      }
      MOCHI_ERROR_RETURN(error);
    } else {
      CollectScenePrefabDependencies(
          spawnPath, spawnPath.parent_path().string(), collectedFiles, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
  if (extraRawSceneOverrideBots != nullptr) {
    for (auto const& rawRef : *extraRawSceneOverrideBots) {
      CollectBotDependencies(rawRef.generic_string(), loader, collectedFiles, warnings, error);
      MOCHI_ERROR_RETURN(error);
    }
  }

  // 4. Bots and their instance override dependencies. Archives are opaque blobs — we do not walk
  //    their dependency trees.
  for (auto const& bot : prefab.bots) {
    if (!isCollected(bot)) {
      continue;
    }
    auto const botPath = NormalizeBotPath(std::string(bot.path));
    bool const keepRaw = BotEntryHasEnabledReplacements(bot) ||
        (rawPreservedBots != nullptr && rawPreservedBots->contains(botPath));
    if (IsBotArchivePath(bot.path)) {
      collectedFiles.insert(botPath);
    } else if (keepRaw) {
      // Bots participating in enabled replace/with overrides keep raw .superdex_bot subgraphs so
      // descendant checks and mixed instances stay consistent after extraction.
      CollectBotDependencies(botPath.generic_string(), loader, collectedFiles, warnings, error);
      MOCHI_ERROR_RETURN(error);
    } else {
      collectRawBot(botPath);
      MOCHI_ERROR_RETURN(error);
    }
    for (auto const& ov : bot.overrides) {
      if (!ov.enabled) {
        continue;
      }
      for (DynamicString const* ref : {&ov.replace, &ov.with}) {
        if (ref->empty()) {
          continue;
        }
        auto const refPath = NormalizeBotPath(std::string(*ref));
        if (IsBotArchivePath(*ref)) {
          collectedFiles.insert(refPath);
        } else if (IsBotPath(refPath.generic_string())) {
          CollectBotDependencies(refPath.generic_string(), loader, collectedFiles, warnings, error);
          MOCHI_ERROR_RETURN(error);
        }
      }
      ForEachOverrideFilePath(
          ov, [&](std::string const& filePath, SReflect::FieldTypeInfo const& field) {
            if (!error.IsOK()) {
              return;
            }
            DynamicString resolved(filePath);
            bool const isOsAbs = !filePath.starts_with("//") && !filePath.starts_with("@") &&
                std::filesystem::path(filePath).is_absolute();
            if (!isOsAbs) {
              MakePathAbsolute(resolved, sceneCanonical, kBotPathMaxParentDepth, error);
              if (!error.IsOK()) {
                return;
              }
            }
            auto const assetPath = NormalizeBotPath(std::string(resolved));
            if (IsBotArchivePath(resolved)) {
              collectedFiles.insert(assetPath);
            } else if (IsBotPath(assetPath.generic_string())) {
              collectRawBot(assetPath);
            } else {
              CollectAsset(resolved, field, collectedFiles, warnings, error);
            }
          });
      MOCHI_ERROR_RETURN(error);
    }
  }

  // 5. Controller param files and their companion assets, handled like sensor params.
  for (auto const& bot : prefab.bots) {
    if (!isCollected(bot)) {
      continue;
    }
    for (auto const& ctrl : bot.controllers) {
      if (ctrl.params.empty() ||
          IsInlineJson(std::string_view(ctrl.params.c_str(), ctrl.params.size()))) {
        // Inline JSON has no backing file to archive.
        continue;
      }
      auto const paramsPath = NormalizeBotPath(std::string(ctrl.params));
      if (std::filesystem::is_regular_file(paramsPath)) {
        collectedFiles.insert(paramsPath);
        CollectParamsReferences(paramsPath, collectedFiles, warnings, error);
        MOCHI_ERROR_RETURN(error);
      }
    }
  }

  // 6. Scene-level sensor param files and their companion assets, handled like link sensors.
  for (auto const& sensor : prefab.sensors) {
    if (sensor.params.empty() ||
        IsInlineJson(std::string_view(sensor.params.c_str(), sensor.params.size()))) {
      continue;
    }
    auto const paramsPath = NormalizeBotPath(std::string(sensor.params));
    if (!std::filesystem::exists(paramsPath)) {
      NoteMissingAsset(
          warnings,
          "scene sensor params '" + paramsPath.generic_string() + "' on sensor '" +
              std::string(sensor.name) + "' do not exist; archived without them");
      continue;
    }
    collectedFiles.insert(paramsPath);
    CollectParamsReferences(paramsPath, collectedFiles, warnings, error);
    MOCHI_ERROR_RETURN(error);
  }
}

/* CollectBotSceneFiles, with only the bots in `bots`, or all of them without `bots`. */
static std::set<std::filesystem::path> CollectSceneFiles(
    std::filesystem::path const& scenePath,
    std::optional<Span<std::string_view const>> bots,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(
      !IsBotScenePath(scenePath.generic_string()), error, "Source must be a .superdex_scene file.");
  MOCHI_ERROR_RETURN(error, {});
  auto const scene = NormalizeBotPath(std::string(RemapPath(scenePath.generic_string())));
  auto const prefab = LoadBotScenePrefabFromFile(scene.generic_string(), error);
  MOCHI_ERROR_RETURN(error, {});
  if (bots.has_value()) {
    for (std::string_view const name : *bots) {
      MOCHI_ERROR_IF(
          std::none_of(
              prefab.bots.begin(),
              prefab.bots.end(),
              [name](BotEntry const& bot) { return std::string_view{bot.name.c_str()} == name; }),
          error,
          "The scene declares no bot of that name.");
    }
    MOCHI_ERROR_RETURN(error, {});
  }
  std::set<std::filesystem::path> files;
  DynamicArray<DynamicString> warnings;
  CollectBotSceneDependencies(scene, prefab, RawBotHandling::Walk, bots, files, warnings, error);
  // An archive records missing assets as warnings; a closure missing a file is incomplete.
  MOCHI_ERROR_IF(
      !warnings.empty(), error, "The scene references files that are missing or cannot be read.");
  if (!error.IsOK()) {
    files.clear();
  }
  return files;
}

std::set<std::filesystem::path> superdex::robotics::CollectBotSceneFiles(
    std::filesystem::path const& scenePath,
    Error& error) {
  return CollectSceneFiles(scenePath, std::nullopt, error);
}

std::set<std::filesystem::path> superdex::robotics::CollectBotSceneFiles(
    std::filesystem::path const& scenePath,
    Span<std::string_view const> bots,
    Error& error) {
  return CollectSceneFiles(scenePath, bots, error);
}

std::set<std::filesystem::path> superdex::robotics::CollectBotFiles(
    std::filesystem::path const& botPath,
    Error& error,
    DynamicArray<DynamicString>* missingFiles) {
  MOCHI_ERROR_RETURN(error, {});
  if (missingFiles != nullptr) {
    missingFiles->clear();
  }
  auto const name = botPath.generic_string();
  MOCHI_ERROR_IF(
      !IsBotPath(name) && !IsBotArchivePath(name),
      error,
      "Source must be a .superdex_bot or .superdex_bot_archive file.");
  MOCHI_ERROR_RETURN(error, {});
  auto const path = NormalizeBotPath(std::string(RemapPath(name)));
  MOCHI_ERROR_IF(!std::filesystem::is_regular_file(path), error, "The bot file does not exist.");
  MOCHI_ERROR_RETURN(error, {});
  std::set<std::filesystem::path> files;
  if (IsBotArchivePath(name)) {
    files.insert(path);
    return files;
  }
  FileBotLoader const loader;
  DynamicArray<DynamicString> warnings;
  CollectBotDependencies(path.generic_string(), loader, files, warnings, error);
  if (missingFiles != nullptr) {
    *missingFiles = warnings;
  }
  // An archive records missing/unreadable assets as warnings; a closure missing a file is
  // incomplete. Keep the error description a static literal (mochi::Error stores char const*).
  MOCHI_ERROR_IF(
      !warnings.empty(), error, "The bot references files that are missing or cannot be read.");
  if (!error.IsOK()) {
    files.clear();
  }
  return files;
}

std::set<std::filesystem::path> superdex::robotics::CollectRootMarkers(
    std::set<std::filesystem::path> const& files,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::set<std::filesystem::path> roots;
  for (auto const& file : files) {
    if (auto const root = FindBotsRoot(file)) {
      roots.insert(*root);
    }
  }
  std::set<std::filesystem::path> markers;
  for (auto const& root : roots) {
    auto const marker = *FindRootMarker(root);
    markers.insert(marker);
    // Parsing a marker checks that each tag's directory has one. A file under a tag's directory is
    // in the list itself, so the marker it resolves its own paths through is found above.
    for (auto const& [tag, directory] : ParseRootFile(marker, error).tags) {
      if (auto const target = FindRootMarker(directory)) {
        markers.insert(*target);
      }
    }
  }
  if (!error.IsOK()) {
    markers.clear();
  }
  return markers;
}

void superdex::robotics::ArchiveBotScene(ArchiveParams const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!IsBotScenePath(params.src), error, "Source must be a .superdex_scene file.");
  MOCHI_ERROR_IF(
      !IsSceneArchivePath(params.dst), error, "Destination must end with .superdex_scene_archive.");
  MOCHI_ERROR_RETURN(error);

  // Refused for the same reason as ArchiveBot.
  MOCHI_ERROR_IF(
      IsPathRemapActive(),
      error,
      "Cannot archive while a path remap (such as an asset snapshot) is applied.");
  MOCHI_ERROR_RETURN(error);

  auto const sceneCanonical = std::filesystem::weakly_canonical(std::string(params.src));
  MOCHI_ERROR_IF(
      !std::filesystem::exists(sceneCanonical),
      error,
      "Source .superdex_scene file does not exist.");
  MOCHI_ERROR_RETURN(error);

  // Load the scene prefab (paths resolved to absolute).
  auto const prefab = LoadBotScenePrefabFromFile(sceneCanonical.generic_string(), error);
  MOCHI_ERROR_RETURN(error);

  // Raw bots without replacement overrides are archived on the fly; bots participating in enabled
  // bot-entry or scene-level replace/with overrides stay as raw .superdex_bot subgraphs across all
  // instances so CheckDescends and mixed scenes stay consistent after extraction.
  std::set<std::filesystem::path> rawPreservedBots;
  std::set<std::filesystem::path> extraRawSceneOverrideBots;
  CollectRawPreservedBots(
      sceneCanonical, prefab, rawPreservedBots, extraRawSceneOverrideBots, error);
  MOCHI_ERROR_RETURN(error);
  std::set<std::filesystem::path> rawBotPaths;
  for (auto const& bot : prefab.bots) {
    if (IsBotArchivePath(bot.path)) {
      continue;
    }
    MOCHI_ERROR_IF(
        !IsBotPath(bot.path),
        error,
        "bots[].path entries must be .superdex_bot or .superdex_bot_archive files.");
    MOCHI_ERROR_RETURN(error);
    auto const norm = NormalizeBotPath(std::string(bot.path));
    if (!rawPreservedBots.contains(norm)) {
      rawBotPaths.insert(norm);
    }
  }
  for (auto const& spawnPrefab : prefab.scene.spawnablePrefabs) {
    if (IsBotPath(spawnPrefab.path)) {
      auto const norm = NormalizeBotPath(std::string(spawnPrefab.path));
      if (!rawPreservedBots.contains(norm)) {
        rawBotPaths.insert(norm);
      }
    }
  }
  std::optional<mochi::TempDirCleanup> generatedDir;
  std::map<std::filesystem::path, std::filesystem::path> generatedArchives;
  for (auto const& botPath : rawBotPaths) {
    if (!generatedDir.has_value()) {
      generatedDir.emplace(mochi::CreateTempDirectory("superdex_scene_archive", error));
      MOCHI_ERROR_RETURN(error);
    }
    auto const generated = generatedDir->Path() /
        (std::to_string(generatedArchives.size()) + std::string(kBotArchiveExtension));
    ArchiveParams botParams;
    botParams.src = botPath.generic_string();
    botParams.dst = generated.generic_string();
    botParams.comment = params.comment;
    ArchiveBot(botParams, error);
    MOCHI_ERROR_RETURN(error);
    generatedArchives.emplace(ToBotArchivePath(botPath), generated);
  }

  auto const dstPath = std::filesystem::path(std::string(params.dst));
  EnsureDirectoriesCreated(dstPath, error);
  MOCHI_ERROR_RETURN(error);

  // Collect all transitive dependencies.
  std::set<std::filesystem::path> collectedFiles;
  DynamicArray<DynamicString> warnings;
  CollectBotSceneDependencies(
      sceneCanonical,
      prefab,
      RawBotHandling::AsGeneratedArchive,
      std::nullopt,
      collectedFiles,
      warnings,
      error,
      &rawPreservedBots,
      &extraRawSceneOverrideBots);
  MOCHI_ERROR_RETURN(error);

  // Map files to roots and compute deepest common ancestor (same logic as ArchiveBot).
  std::map<std::filesystem::path, std::filesystem::path> fileToRoot;
  std::set<std::filesystem::path> roots;
  for (auto const& file : collectedFiles) {
    auto rootOpt = FindBotsRoot(file);
    MOCHI_ERROR_IF(
        !rootOpt.has_value(), error, "Collected dependency has no .superdex_root ancestor.");
    MOCHI_ERROR_RETURN(error);
    fileToRoot.emplace(file, *rootOpt);
    roots.insert(*rootOpt);
  }

  auto const archiveTop = DeepestCommonAncestor(roots);
  if (archiveTop.empty()) {
    MOCHI_LOG_ERROR(
        "Cannot archive '%s': the %zu referenced .superdex_root directories share no common ancestor.",
        sceneCanonical.generic_string().c_str(),
        roots.size());
  }
  MOCHI_ERROR_IF(
      archiveTop.empty(),
      error,
      "Cannot archive: referenced .superdex_root directories share no common ancestor.");
  MOCHI_ERROR_RETURN(error);

  // Map each root to its archive-relative directory.
  std::map<std::filesystem::path, std::filesystem::path> rootToArchiveRel;
  for (auto const& root : roots) {
    rootToArchiveRel.emplace(root, std::filesystem::relative(root, archiveTop));
  }

  // Build zip entries.
  std::vector<ZipEntry> entries;
  std::set<std::string> seenArchivePaths;

  auto const AddFileEntry = [&](std::string archPath, std::filesystem::path srcFile) {
    if (!seenArchivePaths.insert(archPath).second) {
      return;
    }
    entries.push_back({std::move(archPath), std::move(srcFile), {}});
  };
  auto const AddDataEntry = [&](std::string archPath, std::string data) {
    if (!seenArchivePaths.insert(archPath).second) {
      return;
    }
    entries.push_back({std::move(archPath), {}, std::move(data)});
  };

  // Rewrite .superdex_root tag tables (same logic as ArchiveBot lines 340-357).
  for (auto const& root : roots) {
    auto const& thisArchiveRel = rootToArchiveRel.at(root);
    auto const parsed = ParseRootFile(*FindRootMarker(root), error);
    MOCHI_ERROR_RETURN(error);
    std::unordered_map<std::string, std::string> rewrittenTags;
    for (auto const& [tagName, tagTarget] : parsed.tags) {
      auto it = rootToArchiveRel.find(tagTarget);
      if (it == rootToArchiveRel.end()) {
        continue; // Tag points to a root not present in the archive; drop.
      }
      auto rel = std::filesystem::relative(it->second, thisArchiveRel);
      rewrittenTags.emplace(tagName, rel.empty() ? std::string(".") : rel.generic_string());
    }
    auto rootJson = SReflect::ToJsonString(rewrittenTags, true);
    AddDataEntry(JoinArchivePath(thisArchiveRel, kRootMarkerFile), std::move(rootJson));
  }

  // Compute the archive-relative path of the source .superdex_scene.
  auto const& srcRoot = fileToRoot.at(sceneCanonical);
  auto const srcArchivePath = JoinArchivePath(
      rootToArchiveRel.at(srcRoot),
      std::filesystem::relative(sceneCanonical, srcRoot).generic_string());

  // Rewrite every scene file in the archive (child and any inherited base scenes) before copying
  // collected files so each takes its original file's place with generated archive paths.
  if (!generatedArchives.empty()) {
    for (auto const& [file, root] : fileToRoot) {
      if (!IsBotScenePath(file.generic_string())) {
        continue;
      }
      auto sceneJson = mochi::ParseJsonFromFile(file.generic_string(), error);
      MOCHI_ERROR_RETURN(error);
      RewriteRawBotPaths(sceneJson, file, generatedArchives);
      auto const rel = file.lexically_relative(root).generic_string();
      AddDataEntry(JoinArchivePath(rootToArchiveRel.at(root), rel), sceneJson.serialize(true));
    }
  }

  // Add every collected file at its root-relative position inside the archive.
  for (auto const& [file, root] : fileToRoot) {
    auto const rel = file.lexically_relative(root).generic_string();
    auto const generated = generatedArchives.find(file);
    AddFileEntry(
        JoinArchivePath(rootToArchiveRel.at(root), rel),
        generated != generatedArchives.end() ? generated->second : file);
  }

  // Write metadata.
  BotSceneArchiveMetadata metadata;
  metadata.date = GetCurrentDateString();
  metadata.sceneHash = HashGenericFile(sceneCanonical.generic_string(), error);
  MOCHI_ERROR_RETURN(error);
  metadata.commitHash = GetSourceCommitHash();
  metadata.target = DynamicString{srcArchivePath};
  metadata.comment = params.comment;
  auto const metadataJson = SReflect::ToJsonString(metadata, true);
  AddDataEntry(std::string(kSceneArchiveMetadataFile), metadataJson);
#if MOCHI_INTERNAL
  AddDataEntry(std::string(kSceneArchiveMetadataFileLegacy), metadataJson);
#endif

  // Zip up all entries.
  ZipEntries(entries, dstPath, error);
}

DynamicString superdex::robotics::ExtractBotSceneArchiveToCache(
    std::string_view archiveFile,
    Error& error) {
  return ExtractArchiveToCacheImpl(
      archiveFile, "scene_archive_cache", kSceneArchiveMetadataFiles, error);
}

DynamicString superdex::robotics::GetExtractedBotSceneArchiveTarget(
    std::string_view extractedDir,
    Error& error) {
  return GetExtractedArchiveTargetImpl<BotSceneArchiveMetadata>(
      extractedDir, kSceneArchiveMetadataFiles, error);
}

BotSceneArchiveMetadata superdex::robotics::ReadBotSceneArchiveMetadata(
    std::string_view extractedDir,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  auto const metadataPath =
      FindArchiveMetadata(std::filesystem::path(extractedDir), kSceneArchiveMetadataFiles).string();
  BotSceneArchiveMetadata metadata;
  SReflect::IssueList issues;
  bool const parsed = SReflect::LoadFromJsonFile(
      metadata, metadataPath.c_str(), SReflect::DeserializeFlags::Default, &issues);
  if (!issues.empty()) {
    LogDeserializationWarnings(
        Format(
            "Issues detected while loading scene archive metadata from JSON file '%s':",
            metadataPath.c_str()),
        issues);
  }
  MOCHI_ERROR_IF(!parsed, error, "Failed to load scene archive metadata file.");
  MOCHI_ERROR_RETURN(error, {});
  return metadata;
}
