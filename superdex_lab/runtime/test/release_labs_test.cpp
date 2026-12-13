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

#include <superdex_lab/eval_runner.h>
#include <superdex_lab/standard_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/utils/file_utils.h>

#include "test_helpers.h"

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_physics/mochi_physics.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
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
// same files there, so it resets from a fresh checkout. A lab with a goal bank also resets on the
// bank's held-out eval tasks, as superdex_eval runs it by default, from the file the bank pins.
TEST(ReleaseLabsTest, EveryLabStepsWithTheStandardKinds) {
  std::vector<std::vector<std::string>> const lines = ReleaseLabLines();
  ASSERT_FALSE(lines.empty()) << ReleaseLabsFile();
  mochi::TempDirCleanup const directory =
      mochi::CreateTempDirectory("superdex_lab_release_labs_test", mochi::ErrorAssert{});
  std::filesystem::path const assets = superdex::robotics::NormalizeBotPath(test::Assets(""));
  LabKinds kinds;
  RegisterStandardKinds(kinds);
  std::unique_ptr<mochi::Context, void (*)(mochi::Context*)> const context{
      mochi::CreateContext(0), mochi::DestroyContext};
  for (size_t index = 0; index < lines.size(); ++index) {
    SCOPED_TRACE(lines[index].front());
    LabConfig original;
    std::string problem;
    ASSERT_TRUE(LoadLabFile(test::Assets(lines[index].front()).string(), original, problem))
        << problem;
    mochi::Error error;
    std::set<std::string> files;
    {
      std::unique_ptr<TaskEnv> const env = TaskEnv::Create(context.get(), original, kinds, error);
      ASSERT_TRUE(error.IsOK()) << error.ToString();
      files = UnderRoot(env->InputFiles(error), assets);
      ASSERT_TRUE(error.IsOK()) << error.ToString();
    }
    std::string tasks;
    ASSERT_TRUE(GoalBankTasks(original, "", tasks, problem)) << problem;
    if (!tasks.empty()) {
      LabConfig eval = original;
      int64_t rows = 0;
      ASSERT_TRUE(UseEvalTasks(eval, tasks, rows, problem)) << problem;
      std::unique_ptr<TaskEnv> const env = TaskEnv::Create(context.get(), eval, kinds, error);
      ASSERT_TRUE(error.IsOK()) << error.ToString();
      env->Reset(0, error);
      ASSERT_TRUE(error.IsOK()) << error.ToString();
    }
    std::filesystem::path const copy = directory.Path() / ("copy_" + std::to_string(index));
    for (std::string const& file : files) {
      if (std::filesystem::path{file}.is_absolute()) {
        ADD_FAILURE() << file << " is not under the assets";
        continue;
      }
      std::filesystem::create_directories((copy / file).parent_path());
      std::filesystem::copy_file(assets / file, copy / file);
    }
    LabConfig config;
    ASSERT_TRUE(LoadLabFile((copy / lines[index].front()).string(), config, problem)) << problem;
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
