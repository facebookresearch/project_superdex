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

#include <superdex_lab/task_env_config.h>

#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace superdex::lab {

/// What an observation reads under an official name.
struct OfficialReading {
  /// A sentence that says what it is.
  std::string what;
  /// Whether new labs should use another name for it. Labs that have it keep it.
  bool older = false;
};

/// Per official name, what it may read, by FeatureReading::feature.
using OfficialReadings = std::map<std::string, std::map<std::string, OfficialReading>, std::less<>>;

/// The official names ("Official names" in README.md).
struct OfficialNames {
  OfficialReadings policy;
  /// What a critic reads under names that no policy of the same labs has.
  OfficialReadings critic;
};

/// Adds the list in the JSON file `path` to `names`. Returns what is wrong with the file, or "".
/// Then `names` stays as it is.
[[nodiscard]] std::string ReadOfficialNames(
    std::filesystem::path const& path,
    OfficialNames& names);

/// Every observation_names.json in a folder of one of `files` or above it, or in the `internal`
/// folder of such a folder.
[[nodiscard]] std::vector<std::filesystem::path> OfficialNameLists(
    std::vector<std::string> const& files);

/// What `spec` reads, as the lists write it.
[[nodiscard]] std::string OfficialReadingOf(FeatureSpec const& spec, LabConfig const& config);

/// A line for each observation of `config` that has an official name but reads something else, or
/// whose name is a letter or two off the official one for what it reads.
[[nodiscard]] std::vector<std::string> NameWarnings(
    LabConfig const& config,
    OfficialNames const& names);

} // namespace superdex::lab
