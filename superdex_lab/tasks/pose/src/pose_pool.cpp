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

#include <superdex_lab/tasks/pose_pool.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>

namespace superdex::lab {

std::string Fnv1a64Hex(mochi::Span<char const> bytes) {
  uint64_t hash = 14695981039346656037ull;
  for (char const c : bytes) {
    hash ^= static_cast<uint8_t>(c);
    hash *= 1099511628211ull;
  }
  char text[17];
  std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
  return text;
}

std::shared_ptr<PosePool const>
LoadPosePool(std::string const& path, std::string const& fnv1a64, int columns, std::string& error) {
  struct Cached {
    std::weak_ptr<PosePool const> pool;
    std::string hash;
  };
  static std::mutex mutex;
  static std::map<std::string, Cached> cache;
  std::scoped_lock const lock{mutex};
  Cached& cached = cache[path];
  std::shared_ptr<PosePool const> pool = cached.pool.lock();
  if (pool == nullptr) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
      error = "cannot read pose pool " + path +
          ": pose pools are generated, not shipped; README.md in its folder gives the "
          "superdex_pose_pools command that builds it";
      return nullptr;
    }
    std::string const bytes{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    auto const newline = bytes.find('\n');
    picojson::value header;
    std::string parseError = "no header";
    if (newline != std::string::npos) {
      parseError.clear();
      picojson::parse(
          header, bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(newline), &parseError);
    }
    auto loaded = std::make_shared<PosePool>();
    if (parseError.empty() && header.is<picojson::object>()) {
      loaded->header = header.get<picojson::object>();
    }
    auto const number = [&](char const* key) {
      auto const found = loaded->header.find(key);
      return found != loaded->header.end() && found->second.is<double>()
          ? static_cast<int64_t>(found->second.get<double>())
          : int64_t{-1};
    };
    auto const format = loaded->header.find("format");
    int64_t const c = number("columns");
    int64_t const rows = number("rows");
    if (!parseError.empty() || format == loaded->header.end() ||
        !format->second.is<std::string>() ||
        format->second.get<std::string>() != "superdex_pose_pool/1" || c < 1 || rows < 1 ||
        bytes.size() != newline + 1 + static_cast<std::size_t>(c * rows) * sizeof(float)) {
      error = "pose pool " + path + " is malformed (a superdex_pose_pool/1 header, then rows x " +
          "columns float32 values)";
      return nullptr;
    }
    loaded->columns = static_cast<int>(c);
    loaded->values.resize(static_cast<std::size_t>(c * rows));
    std::memcpy(
        loaded->values.data(), bytes.data() + newline + 1, loaded->values.size() * sizeof(float));
    pool = loaded;
    cached = {pool, Fnv1a64Hex({bytes.data(), bytes.size()})};
  }
  if (!fnv1a64.empty() && cached.hash != fnv1a64) {
    error = "pose pool " + path + " hashes to " + cached.hash + ", not the " + fnv1a64 +
        " the lab pins: README.md in its folder says how to build the pools it was trained with";
    return nullptr;
  }
  if (columns > 0 && pool->columns != columns) {
    error = "pose pool " + path + " has " + std::to_string(pool->columns) + " columns, not " +
        std::to_string(columns);
    return nullptr;
  }
  return pool;
}

std::string WritePosePool(std::string const& path, PosePool const& pool, std::string& error) {
  picojson::object header = pool.header;
  header["format"] = picojson::value{"superdex_pose_pool/1"};
  header["columns"] = picojson::value{static_cast<double>(pool.columns)};
  header["rows"] = picojson::value{static_cast<double>(pool.Rows())};
  std::string bytes = picojson::value{header}.serialize() + "\n";
  std::size_t const offset = bytes.size();
  bytes.resize(offset + pool.values.size() * sizeof(float));
  std::copy_n(
      reinterpret_cast<char const*>(pool.values.data()),
      pool.values.size() * sizeof(float),
      bytes.begin() + static_cast<std::ptrdiff_t>(offset));
  std::ofstream file{path, std::ios::binary};
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!file) {
    error = "cannot write pose pool " + path;
    return {};
  }
  return Fnv1a64Hex({bytes.data(), bytes.size()});
}

bool LoadGoalBank(
    std::string const& file,
    std::string const& name,
    GoalBank& bank,
    std::string& error) {
  std::ifstream in{file, std::ios::binary};
  if (!in.is_open()) {
    error = "goal bank file " + file + " does not open";
    return false;
  }
  std::string const text{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
  picojson::value parsed;
  std::string parseError;
  picojson::parse(parsed, text.begin(), text.end(), &parseError);
  picojson::object const* entryObject = nullptr;
  if (parseError.empty() && parsed.is<picojson::object>()) {
    auto const banks = parsed.get<picojson::object>().find("banks");
    if (banks != parsed.get<picojson::object>().end() && banks->second.is<picojson::object>()) {
      auto const found = banks->second.get<picojson::object>().find(name);
      if (found != banks->second.get<picojson::object>().end() &&
          found->second.is<picojson::object>()) {
        entryObject = &found->second.get<picojson::object>();
      }
    }
  }
  if (entryObject == nullptr) {
    error = "goal bank file " + file + " has no bank '" + name + "'";
    return false;
  }
  picojson::object const& entry = *entryObject;
  std::filesystem::path const directory =
      std::filesystem::absolute(std::filesystem::path{file}).parent_path();
  auto const textOf = [&entry](char const* key) {
    auto const it = entry.find(key);
    return it != entry.end() && it->second.is<std::string>() ? it->second.get<std::string>()
                                                             : std::string{};
  };
  auto const pathOf = [&](char const* key) {
    std::string const value = textOf(key);
    return value.empty() ? value : (directory / value).string();
  };
  bank = {};
  bank.goals = pathOf("goals");
  bank.goalsFnv1a64 = textOf("goalsFnv1a64");
  bank.goalJoints = pathOf("goalJoints");
  bank.goalJointsFnv1a64 = textOf("goalJointsFnv1a64");
  bank.evalTasks = pathOf("evalTasks");
  bank.evalTasksFnv1a64 = textOf("evalTasksFnv1a64");
  auto const margin = entry.find("goalJointMargin");
  if (margin != entry.end() && margin->second.is<double>()) {
    bank.goalJointMargin = margin->second.get<double>();
  }
  if (bank.goals.empty() || bank.goalsFnv1a64.empty() || bank.evalTasks.empty() ||
      bank.evalTasksFnv1a64.empty() ||
      (!bank.goalJoints.empty() && bank.goalJointsFnv1a64.empty()) ||
      (bank.goalJointMargin && bank.goalJoints.empty()) ||
      (margin != entry.end() && !bank.goalJointMargin)) {
    error = "goal bank '" + name + "' of " + file +
        " needs goals and evalTasks with their FNV-1a hashes, a hash with goalJoints, and "
        "goalJoints with a numeric goalJointMargin";
    return false;
  }
  return true;
}

} // namespace superdex::lab
