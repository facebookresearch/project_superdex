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

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/path.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <variant>

namespace mochi::test {

// Collect all .superdex_bot files under the bots/ assets directory, sorted alphabetically.
inline DynamicArray<std::filesystem::path> FindAllBotFiles(bool returnAbsolutePaths = true) {
  std::filesystem::path const botsDir = std::filesystem::path(GetAssetsDir()) / "bots";
  DynamicArray<std::filesystem::path> files =
      mochi::path::ScanDirectoryForFiles(botsDir, ".superdex_bot", true, ExpectOK{});
  if (returnAbsolutePaths) {
    for (auto& f : files) {
      f = botsDir / f;
    }
  }
  std::ranges::sort(files);
  return files;
}

// An IBotLoader that serves flat and mod bots from memory, keyed by path, and counts how often each
// file is loaded.
struct MemoryBotLoader : superdex::robotics::IBotLoader {
  std::map<std::string, superdex::robotics::BotFileContent, std::less<>> files;
  mutable std::map<std::string, int, std::less<>> loadCounts;

  superdex::robotics::BotFileType GetBotFileType(std::string_view path, Error& error)
      const override {
    auto const* content = Find(path, error);
    return content && std::holds_alternative<superdex::robotics::ModBotPrefab>(*content)
        ? superdex::robotics::BotFileType::ModBotPrefab
        : superdex::robotics::BotFileType::BotPrefab;
  }
  superdex::robotics::BotPrefab LoadBotPrefab(std::string_view path, Error& error) const override {
    auto const* content = Find(path, error);
    MOCHI_ERROR_RETURN(error, {});
    ++loadCounts[std::string(path)];
    auto botPrefab = std::get<superdex::robotics::BotPrefab>(*content);
    superdex::robotics::RebuildBotData(botPrefab, error);
    return botPrefab;
  }
  superdex::robotics::ModBotPrefab LoadModBotPrefab(std::string_view path, Error& error)
      const override {
    auto const* content = Find(path, error);
    MOCHI_ERROR_RETURN(error, {});
    ++loadCounts[std::string(path)];
    return std::get<superdex::robotics::ModBotPrefab>(*content);
  }
  ShapeHandle LoadShape(
      std::string_view /*path*/,
      Real3 const& /*bakeScale*/,
      TransformRT const& /*bakeTransform*/,
      Context* /*context*/,
      Error& /*error*/) const override {
    return {};
  }

 private:
  superdex::robotics::BotFileContent const* Find(std::string_view path, Error& error) const {
    auto const it = files.find(path);
    MOCHI_ERROR_IF(it == files.end(), error, "No such bot file");
    return it == files.end() ? nullptr : &it->second;
  }
};

} // namespace mochi::test
