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

#include "robot_setup.h"
#include "superdex_assets.h"

#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/error.h>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace superdex::lab {
namespace {

void SetEnv(char const* name, std::optional<std::string> const& value) {
#ifdef _WIN32
  _putenv_s(name, value ? value->c_str() : "");
#else
  if (value) {
    setenv(name, value->c_str(), 1);
  } else {
    unsetenv(name);
  }
#endif
}

std::string Bytes(std::filesystem::path const& path) {
  std::ifstream in{path, std::ios::binary};
  return {std::istreambuf_iterator<char>{in}, {}};
}

/* The public FR3's nominal model, cached under a fresh SUPERDEX_LAB_CACHE. */
class ControllerModelCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::error_code noTemporary;
    _cache = std::filesystem::temp_directory_path(noTemporary) /
        ("superdex_lab_model_cache_" + std::to_string(std::random_device{}()));
    ASSERT_FALSE(noTemporary) << noTemporary.message();
    if (char const* const value = std::getenv("SUPERDEX_LAB_CACHE")) {
      _saved = value;
    }
    SetEnv("SUPERDEX_LAB_CACHE", _cache.string());
    mochi::Error error;
    std::filesystem::path const bot =
        test::SuperdexAssets(error) / "bots" / "arms" / "fr3_v2" / "fr3_v2.superdex_bot";
    ASSERT_TRUE(error.IsOK()) << error.GetDescription();
    superdex::Error status;
    _prefab = robotics::LoadBotPrefabFromFile(bot.string(), status);
    ASSERT_TRUE(status.IsOK()) << status.GetDescription();
    _urdf = BoundedUrdf(std::string{robotics::SaveToUrdfString(_prefab, status).c_str()});
    ASSERT_TRUE(status.IsOK()) << status.GetDescription();
  }

  void TearDown() override {
    SetEnv("SUPERDEX_LAB_CACHE", _saved);
    std::error_code ignored;
    std::filesystem::remove_all(_cache, ignored);
  }

  std::optional<std::string> _saved;
  std::filesystem::path _cache;
  robotics::BotPrefab _prefab;
  std::string _urdf;
};

// The file holds the exported URDF byte for byte, so the next env finds it written and leaves it
// alone (a Windows text-mode file, CRLF, would be rewritten by every env).
TEST_F(ControllerModelCacheTest, TheFileHoldsTheExportedBytes) {
  std::string error;
  std::string const path = NominalModelPath(_prefab, error);
  ASSERT_FALSE(path.empty()) << error;
  EXPECT_EQ(Bytes(path), _urdf);
  auto const written = std::filesystem::last_write_time(path);
  EXPECT_EQ(NominalModelPath(_prefab, error), path) << error;
  EXPECT_EQ(std::filesystem::last_write_time(path), written);
}

// A file with other bytes under the model's name (cut short, or an older build's) is refused, not
// trusted, and stays as it was.
TEST_F(ControllerModelCacheTest, AFileWithOtherBytesIsRefused) {
  std::string error;
  std::string const path = NominalModelPath(_prefab, error);
  ASSERT_FALSE(path.empty()) << error;
  std::string const cut = _urdf.substr(0, _urdf.size() / 2);
  {
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    out << cut;
  }
  EXPECT_TRUE(NominalModelPath(_prefab, error).empty());
  EXPECT_NE(error.find(path), std::string::npos) << error;
  EXPECT_EQ(Bytes(path), cut);
}

// Envs built on many threads at once all read the one complete file.
TEST_F(ControllerModelCacheTest, EnvsBuiltAtOnceReadOneCompleteFile) {
  constexpr int kThreads = 16;
  std::vector<int> bad(kThreads, 0);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 20; ++i) {
        std::string error;
        std::string const path = NominalModelPath(_prefab, error);
        bad[t] += path.empty() || Bytes(path) != _urdf ? 1 : 0;
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(bad, std::vector<int>(kThreads, 0));
}

/* Clears the variables ControllerModelCache reads for a test, and puts them back after it. */
class ControllerModelCacheRootTest : public ::testing::Test {
 protected:
  void SetUp() override {
    for (char const* name : kVariables) {
      char const* const value = std::getenv(name);
      _saved.push_back(value != nullptr ? std::optional<std::string>{value} : std::nullopt);
      SetEnv(name, std::nullopt);
    }
  }

  void TearDown() override {
    for (std::size_t i = 0; i < _saved.size(); ++i) {
      SetEnv(kVariables[i], _saved[i]);
    }
  }

  static constexpr std::array<char const*, 4> kVariables{
      "SUPERDEX_LAB_CACHE",
      "LOCALAPPDATA",
      "XDG_CACHE_HOME",
      "HOME"};
  std::vector<std::optional<std::string>> _saved;
};

TEST_F(ControllerModelCacheRootTest, SuperdexLabCacheComesFirst) {
  SetEnv("SUPERDEX_LAB_CACHE", "/given/cache");
  SetEnv("LOCALAPPDATA", "/local");
  SetEnv("XDG_CACHE_HOME", "/xdg");
  SetEnv("HOME", "/home/user");
  EXPECT_EQ(std::filesystem::path{ControllerModelCache()}, std::filesystem::path{"/given/cache"});
}

// Without it, the platform's cache directory holds the models.
TEST_F(ControllerModelCacheRootTest, TheDefaultIsThePlatformCacheDirectory) {
  SetEnv("LOCALAPPDATA", "/local");
  SetEnv("XDG_CACHE_HOME", "/xdg");
  SetEnv("HOME", "/home/user");
#if defined(_WIN32)
  std::filesystem::path const expected = std::filesystem::path{"/local"} / "superdex_lab";
#elif defined(__APPLE__)
  std::filesystem::path const expected =
      std::filesystem::path{"/home/user"} / "Library" / "Caches" / "superdex_lab";
#else
  std::filesystem::path const expected = std::filesystem::path{"/xdg"} / "superdex_lab";
#endif
  EXPECT_EQ(std::filesystem::path{ControllerModelCache()}, expected);
}

#if !defined(_WIN32) && !defined(__APPLE__)
TEST_F(ControllerModelCacheRootTest, WithoutXdgCacheHomeItIsUnderDotCache) {
  SetEnv("HOME", "/home/user");
  EXPECT_EQ(
      std::filesystem::path{ControllerModelCache()},
      std::filesystem::path{"/home/user"} / ".cache" / "superdex_lab");
}

// The XDG spec has a relative XDG_CACHE_HOME ignored.
TEST_F(ControllerModelCacheRootTest, ARelativeXdgCacheHomeIsIgnored) {
  SetEnv("XDG_CACHE_HOME", "relative/cache");
  SetEnv("HOME", "/home/user");
  EXPECT_EQ(
      std::filesystem::path{ControllerModelCache()},
      std::filesystem::path{"/home/user"} / ".cache" / "superdex_lab");
}
#endif

TEST_F(ControllerModelCacheRootTest, WithNothingSetItIsInTheTemporaryDirectory) {
  EXPECT_EQ(
      std::filesystem::path{ControllerModelCache()},
      std::filesystem::temp_directory_path() / "superdex_lab");
}

} // namespace
} // namespace superdex::lab
