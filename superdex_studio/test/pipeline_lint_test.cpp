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

// Every pipeline file in the repository -- each asset's `*.StudioProcessing.json` under
// SUPERDEX_ASSETS_PATH and the presets under SUPERDEX_STUDIO_PRESETS_PATH -- loads with nothing
// left unread: no unknown field, enum value, modifier or method. Studio loads such a file anyway,
// falling back to defaults and placeholders, so a typo or a later rename would go unnoticed.

#include "meshing/processing_modifiers/processing_serialization.h"

#include <mochi_core/utils/path.h>

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

using namespace superdex::studio;
namespace fs = std::filesystem;

namespace {

fs::path DirFromEnv(char const* variable) {
  char const* const dir = std::getenv(variable);
  return dir != nullptr ? fs::path(dir) : fs::path();
}

std::vector<fs::path> FindFiles(fs::path const& dir, char const* suffix, bool recursive) {
  std::vector<fs::path> files;
  if (dir.empty() || !fs::is_directory(dir)) {
    return files;
  }
  mochi::Error error;
  for (fs::path const& file : mochi::path::ScanDirectoryForFiles(dir, suffix, recursive, error)) {
    files.push_back(dir / file);
  }
  return files;
}

void CheckPipelinesLoadCleanly(std::vector<fs::path> const& files) {
  ASSERT_FALSE(files.empty());
  std::ostringstream failures;
  int failedCount = 0;
  for (fs::path const& path : files) {
    // The reader names each unknown field and enum value only on stdout.
    testing::internal::CaptureStdout();
    LoadedPipeline loaded;
    mochi::Error error;
    bool const read = LoadProcessingPipeline(path.string(), path, loaded, error);
    std::string const log = testing::internal::GetCapturedStdout();
    if (!read) {
      ++failedCount;
      failures << "\n" << path << ": " << error.GetDescription();
      continue;
    }
    if (!loaded.issues.empty()) {
      ++failedCount;
      failures << "\n" << path << " holds what Studio cannot read:";
      for (std::string const& issue : loaded.issues) {
        failures << "\n  " << issue;
      }
      if (!log.empty()) {
        failures << "\n" << log;
      }
    }
  }
  EXPECT_EQ(failedCount, 0)
      << failedCount << " of " << files.size() << " pipeline file(s) failed:" << failures.str()
      << "\nFix the file, or teach the loader the old name if a field or value was renamed.";
}

} // namespace

TEST(PipelineLintTest, AssetPipelinesLoadWithNothingLeftUnread) {
  CheckPipelinesLoadCleanly(
      FindFiles(DirFromEnv("SUPERDEX_ASSETS_PATH"), ".StudioProcessing.json", /*recursive=*/true));
}

TEST(PipelineLintTest, PresetsLoadWithNothingLeftUnread) {
  CheckPipelinesLoadCleanly(
      FindFiles(DirFromEnv("SUPERDEX_STUDIO_PRESETS_PATH"), ".json", /*recursive=*/false));
}
