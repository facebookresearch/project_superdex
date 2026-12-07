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

#include <superdex_lab/standard_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_lab/tasks/pose_pool.h>
#include <superdex_lab/tasks/pose_pools_cli.h>

#include <superdex_robotics/utils/file_utils.h>

#include "test_helpers.h"

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_physics/mochi_physics.h>

#include <gtest/gtest.h>
#include <picojson/picojson.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace superdex::lab;

namespace {

/* superdex_lab/release_labs.txt: $SUPERDEX_RELEASE_LABS when the test runner sets it, else beside
   the assets. */
std::filesystem::path ReleaseLabsFile() {
  if (char const* file = std::getenv("SUPERDEX_RELEASE_LABS")) {
    return file;
  }
  return test::Assets("../superdex_lab/release_labs.txt");
}

/* The file's lines as their whitespace-separated names, without blank lines and # comments. */
std::vector<std::vector<std::string>> ReleaseLabLines() {
  std::vector<std::vector<std::string>> lines;
  std::ifstream in{ReleaseLabsFile()};
  for (std::string line; std::getline(in, line);) {
    std::istringstream words{line};
    std::vector<std::string> names;
    for (std::string name; words >> name;) {
      names.push_back(name);
    }
    if (!names.empty() && names.front().front() != '#') {
      lines.push_back(names);
    }
  }
  return lines;
}

std::string ReadFile(std::filesystem::path const& path) {
  std::ifstream in{path, std::ios::binary};
  return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

/* The superdex_pose_pools command README.md in `folder` gives (backslash-continued lines), split at
   spaces; empty when it gives none. */
std::vector<std::string> PosePoolsCommand(std::filesystem::path const& folder) {
  std::ifstream in{folder / "README.md"};
  std::string command;
  for (std::string line; std::getline(in, line);) {
    if (command.empty() && line.rfind("superdex_pose_pools ", 0) != 0) {
      continue;
    }
    bool const continued = !line.empty() && line.back() == '\\';
    command += line.substr(0, line.size() - (continued ? 1 : 0)) + " ";
    if (!continued) {
      break;
    }
  }
  std::istringstream words{command};
  std::vector<std::string> args;
  for (std::string word; words >> word;) {
    args.push_back(word);
  }
  return args;
}

/* The release ships no pose pools (see the error a missing one gives). Where a lab's pose pools are
   missing, builds small ones into `out`, with the command README.md in their folder gives at a few
   draws, and points the lab at them and their hashes: its starts pool and its goal banks' files. */
class SmallPosePools {
 public:
  explicit SmallPosePools(std::filesystem::path out) : _out(std::move(out)) {}

  /* A problem, or empty. */
  std::string Use(LabConfig& config) {
    for (std::vector<CommandSpec>* specs : {&config.events, &config.commands}) {
      for (CommandSpec& spec : *specs) {
        if (std::string const problem = Use(config.directory, spec); !problem.empty()) {
          return spec.name + ": " + problem;
        }
      }
    }
    return {};
  }

 private:
  std::string Use(std::filesystem::path const& directory, CommandSpec& spec) {
    picojson::value params;
    if (!Parse(spec.params, params)) {
      return {};
    }
    picojson::object& fields = params.get<picojson::object>();
    std::string problem;
    if (auto const pool = fields.find("pool");
        pool != fields.end() && pool->second.is<std::string>()) {
      std::filesystem::path const path = directory / pool->second.get<std::string>();
      if (!std::filesystem::exists(path)) {
        std::filesystem::path const built = Build(path.parent_path(), problem) / path.filename();
        pool->second = picojson::value{built.string()};
        fields["poolFnv1a64"] = picojson::value{Hash(built)};
      }
    }
    if (auto const banks = fields.find("goalBanks");
        banks != fields.end() && banks->second.is<std::string>()) {
      std::filesystem::path const path = directory / banks->second.get<std::string>();
      picojson::value json;
      bool rewritten = false;
      if (Parse(ReadFile(path), json) &&
          json.get<picojson::object>()["banks"].is<picojson::object>()) {
        for (auto& [name, bank] : json.get<picojson::object>()["banks"].get<picojson::object>()) {
          if (!bank.is<picojson::object>()) {
            continue;
          }
          picojson::object& entry = bank.get<picojson::object>();
          for (std::string const key : {"goals", "goalJoints", "evalTasks"}) {
            auto const file = entry.find(key);
            if (file == entry.end() || !file->second.is<std::string>()) {
              continue;
            }
            std::filesystem::path const original =
                path.parent_path() / file->second.get<std::string>();
            if (std::filesystem::exists(original)) {
              // The copy lives elsewhere: it names the pools that are there by their path.
              file->second = picojson::value{original.string()};
              continue;
            }
            std::filesystem::path const built =
                Build(path.parent_path(), problem) / file->second.get<std::string>();
            entry[key + "Fnv1a64"] = picojson::value{Hash(built)};
            rewritten = true;
          }
        }
      }
      if (rewritten) {
        std::filesystem::path const copy = _out / path.filename();
        std::ofstream{copy} << json.serialize();
        banks->second = picojson::value{copy.string()};
      }
    }
    spec.params = params.serialize();
    return problem;
  }

  static bool Parse(std::string const& text, picojson::value& json) {
    std::string error;
    picojson::parse(json, text.begin(), text.end(), &error);
    return error.empty() && json.is<picojson::object>();
  }

  /* `_out`, holding the pools README.md in `folder` builds, small; sets `problem` when it cannot.
   */
  std::filesystem::path const& Build(std::filesystem::path const& folder, std::string& problem) {
    if (_built.insert(folder.string()).second) {
      std::vector<std::string> args = PosePoolsCommand(folder);
      if (args.size() < 3) {
        problem = "no superdex_pose_pools command in " + (folder / "README.md").string();
        return _out;
      }
      // The command's paths are relative to the repository root, whose assets/ these are.
      std::string const lab = args[1];
      args[1] = test::Assets(lab.substr(lab.rfind("assets/", 0) == 0 ? 7 : 0)).string();
      args[2] = _out.string();
      for (char const* arg : {"--n", "1000", "--goals", "64", "--starts", "64", "--eval", "16"}) {
        args.emplace_back(arg);
      }
      args.insert(args.end(), {"--threads", "4"});
      std::vector<char const*> argv;
      for (std::string const& arg : args) {
        argv.push_back(arg.c_str());
      }
      if (RunPosePools(static_cast<int>(argv.size()), argv.data()) != 0) {
        problem = "superdex_pose_pools failed for " + folder.string();
      }
    }
    return _out;
  }

  static std::string Hash(std::filesystem::path const& path) {
    std::string const bytes = ReadFile(path);
    return Fnv1a64Hex({bytes.data(), bytes.size()});
  }

  std::filesystem::path _out;
  std::set<std::string> _built;
};

/* Whether `path` is a plain relative path under the assets with no internal/ directory. */
bool IsPublicAssetPath(std::filesystem::path const& path) {
  if (path.empty() || path.is_absolute()) {
    return false;
  }
  for (std::filesystem::path const& part : path) {
    if (part == "internal" || part == ".." || part == ".") {
      return false;
    }
  }
  return true;
}

// Every line names a lab file and at most a learn file, both public assets that exist; the lab
// file names differ up to their first '.', as the training smoke names a lab.
TEST(ReleaseLabsTest, EveryLineNamesPublicLabAndLearnFiles) {
  std::vector<std::vector<std::string>> const lines = ReleaseLabLines();
  ASSERT_FALSE(lines.empty()) << ReleaseLabsFile();
  std::set<std::string> names;
  for (std::vector<std::string> const& line : lines) {
    SCOPED_TRACE(line.front());
    EXPECT_LE(line.size(), 2u);
    std::filesystem::path const lab = line.front();
    EXPECT_EQ(lab.extension(), ".superdex_lab");
    EXPECT_TRUE(IsPublicAssetPath(lab));
    EXPECT_TRUE(std::filesystem::is_regular_file(test::Assets(lab.string())));
    std::string const fileName = lab.filename().string();
    EXPECT_TRUE(names.insert(fileName.substr(0, fileName.find('.'))).second);
    if (line.size() > 1) {
      std::filesystem::path const learn = line[1];
      EXPECT_EQ(learn.extension(), ".superdex_learn");
      EXPECT_TRUE(IsPublicAssetPath(learn));
      EXPECT_TRUE(std::filesystem::is_regular_file(test::Assets(learn.string())));
    }
  }
}

/* `file` relative to `root`; empty when it is not under it. */
std::filesystem::path Relative(
    std::filesystem::path const& file,
    std::filesystem::path const& root) {
  std::filesystem::path const relative = file.lexically_relative(root);
  return relative.empty() || *relative.begin() == ".." ? std::filesystem::path{} : relative;
}

/* `files` relative to `root` where they are under it, absolute otherwise. */
std::set<std::string> UnderRoot(
    std::vector<std::string> const& files,
    std::filesystem::path const& root) {
  std::set<std::string> paths;
  for (std::string const& file : files) {
    std::filesystem::path const relative = Relative(file, root);
    paths.insert(relative.empty() ? file : relative.generic_string());
  }
  return paths;
}

// Every lab loads and takes a few zero-action decisions without going non-finite, with the standard
// kinds alone, which in a public build is everything a lab can name. It does so from a copy of the
// files its env lists (TaskEnv::InputFiles) alone, at their paths under the assets, and lists the
// same files there. A lab whose pose pools are not there runs on small ones that the command its
// pools' README.md gives builds, which stay where they are built.
TEST(ReleaseLabsTest, EveryLabStepsWithTheStandardKinds) {
  std::vector<std::vector<std::string>> const lines = ReleaseLabLines();
  ASSERT_FALSE(lines.empty()) << ReleaseLabsFile();
  // The pools first: superdex_pose_pools runs on a Mochi context of its own.
  mochi::TempDirCleanup const directory =
      mochi::CreateTempDirectory("superdex_lab_release_labs_test", mochi::ErrorAssert{});
  SmallPosePools pools{directory.Path()};
  std::vector<LabConfig> configs(lines.size());
  for (size_t index = 0; index < lines.size(); ++index) {
    SCOPED_TRACE(lines[index].front());
    std::string problem;
    ASSERT_TRUE(LoadLabFile(test::Assets(lines[index].front()).string(), configs[index], problem))
        << problem;
    problem = pools.Use(configs[index]);
    ASSERT_TRUE(problem.empty()) << problem;
  }
  std::filesystem::path const assets = superdex::robotics::NormalizeBotPath(test::Assets(""));
  std::filesystem::path const pooled = superdex::robotics::NormalizeBotPath(directory.Path());
  LabKinds kinds;
  RegisterStandardKinds(kinds);
  std::unique_ptr<mochi::Context, void (*)(mochi::Context*)> const context{
      mochi::CreateContext(0), mochi::DestroyContext};
  for (size_t index = 0; index < lines.size(); ++index) {
    SCOPED_TRACE(lines[index].front());
    mochi::Error error;
    std::set<std::string> files;
    {
      std::unique_ptr<TaskEnv> const env =
          TaskEnv::Create(context.get(), configs[index], kinds, error);
      ASSERT_TRUE(error.IsOK()) << error.ToString();
      files = UnderRoot(env->InputFiles(error), assets);
      ASSERT_TRUE(error.IsOK()) << error.ToString();
    }
    std::filesystem::path const copy = directory.Path() / ("copy_" + std::to_string(index));
    for (std::string const& file : files) {
      if (std::filesystem::path{file}.is_absolute()) {
        EXPECT_FALSE(Relative(file, pooled).empty()) << file << " is neither an asset nor a pool";
        continue;
      }
      std::filesystem::create_directories((copy / file).parent_path());
      std::filesystem::copy_file(assets / file, copy / file);
    }
    LabConfig config;
    std::string problem;
    ASSERT_TRUE(LoadLabFile((copy / lines[index].front()).string(), config, problem)) << problem;
    // As the pools rewrote them.
    config.events = configs[index].events;
    config.commands = configs[index].commands;
    std::unique_ptr<TaskEnv> const env = TaskEnv::Create(context.get(), config, kinds, error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    EXPECT_EQ(UnderRoot(env->InputFiles(error), superdex::robotics::NormalizeBotPath(copy)), files);
    env->Reset(0, error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    std::vector<float> const action(env->Spec().action.Dim(), 0.0f);
    for (int step = 0; step < 3; ++step) {
      ASSERT_FALSE(env->Done()) << "ended after " << step << " decisions";
      env->Step({action.data(), action.size()}, error);
      ASSERT_TRUE(error.IsOK()) << error.ToString();
    }
    EXPECT_NE(env->Result().outcome, TaskOutcome::NonFinite);
  }
}

} // namespace
