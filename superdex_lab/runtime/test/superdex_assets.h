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

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/path.h>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace superdex::lab::test {

/// SuperDex's assets: $MOCHI_ASSETS_PATH (the test runner sets it), else the nearest `assets`
/// folder with bots above the working directory.
inline std::filesystem::path SuperdexAssets(mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  if (char const* assets = std::getenv("MOCHI_ASSETS_PATH")) {
    return std::filesystem::absolute(assets);
  }
  std::string const root = mochi::path::FindParentDirectoryWithChild("assets/bots", error);
  MOCHI_ERROR_RETURN(error, {});
  return std::filesystem::path{root} / "assets";
}

} // namespace superdex::lab::test
