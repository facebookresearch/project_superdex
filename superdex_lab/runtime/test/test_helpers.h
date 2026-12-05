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

#include "superdex_assets.h"

#include <superdex_lab/task_env.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/file_utils.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace superdex::lab::test {

/// `path` under SuperDex's assets; empty when they cannot be found.
inline std::filesystem::path Assets(std::string const& path) {
  mochi::Error error;
  std::filesystem::path const assets = SuperdexAssets(error);
  return error.IsOK() ? assets / path : std::filesystem::path{};
}

/// The env's observation.
inline std::vector<float> Observe(TaskEnv const& env) {
  std::vector<float> obs(env.Spec().observation.Dim());
  env.WriteObservation({obs.data(), obs.size()}, mochi::ErrorAssert{});
  return obs;
}

/// The env's record features.
inline std::vector<float> Record(TaskEnv const& env) {
  std::vector<float> values(env.Spec().record.Dim());
  env.WriteRecord({values.data(), values.size()}, mochi::ErrorAssert{});
  return values;
}

/* Writes `json` to `name` under this process's own temp directory (removed at exit), so that
 * test processes running at once never share a file. */
inline std::filesystem::path WriteLabFile(std::string const& name, std::string const& json) {
  static mochi::TempDirCleanup const directory =
      mochi::CreateTempDirectory("superdex_lab_test", mochi::ErrorAssert{});
  std::filesystem::path const path = directory.Path() / name;
  std::filesystem::create_directories(path.parent_path());
  std::ofstream{path} << json;
  return path;
}

} // namespace superdex::lab::test
